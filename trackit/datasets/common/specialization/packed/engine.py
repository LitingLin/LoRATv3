"""
Storage engine of the packed dataset format: two files per dataset.

* ``<stem>.meta``, the metadata file: small items (pickled objects / numpy arrays) addressed by index, the same
  item model as the plain memory_mapped format. Among them the *blob locators*: int64 (n, 2) tables of
  [offset, length] rows addressing files inside the data section of the blob file.
* ``<base stem>.blob``, the blob file: the original encoded image files of the whole, unfiltered dataset split,
  back to back, followed by an index ([offset, length] and the key of every entry: the file's path relative to
  the dataset root as the tuple of parts the base dataset joins, e.g. (sequence path, frame file)) and the
  attributes identifying the split. It is built once per split and shared by every
  metadata file built from a filtered view of that split; a metadata file records the fingerprint of the blob
  file it was built against.

Metadata file layout (all integers little endian)

    [header, 64 bytes]
        0    4  magic  b"trkm"
        4    4  uint32 format version (META_FORMAT_VERSION)
        8    8  uint64 offset of the metadata section (= 64)
        16   8  uint64 size of the metadata section
        24   8  uint64 number of items
        32  32  reserved, zero
    [metadata section]
        int64[num_items + 1]   item boundaries, relative to the start of the item area that follows
        items                  every item starts at an 8-byte aligned position
            uint32 type        ITEM_TYPE_PICKLE or ITEM_TYPE_NUMPY
            pickle item:       the pickled bytes
            numpy item:        uint32 size of the pickled (dtype, shape) descriptor, the descriptor,
                               zero padding up to the next 8-byte boundary, the raw C-order array bytes

Blob file layout

    [header, 64 bytes]
        0    4  magic  b"trkb"
        4    4  uint32 format version (BLOB_FORMAT_VERSION)
        8    8  uint64 number of entries
        16   8  uint64 offset of the data section (= DATA_ALIGNMENT)
        24   8  uint64 size of the data section
        32   8  uint64 offset of the index section (8-byte aligned, right after the data section)
        40   8  uint64 size of the index section
        48   8  uint64 size of the pickled key list inside the index section
        56   8  reserved, zero
    [zero padding up to the data section]
    [data section]       the files, back to back, in entry order
    [index section]
        int64[num_entries, 2]    [offset within the data section, length] of every entry
        keys                     pickled list of the keys (tuples of path parts), in entry order
        attributes               pickled dict: name, split, extra_flags, version (the base data version),
                                 num_entries, data_size, fingerprint, built_at

The fingerprint is the md5 over (key, length) of every entry in order: two blob files with the same fingerprint
have the same data layout, so the [offset, length] rows of a metadata file are valid for either.

Reading maps each file once; items, index tables and embedded files are sliced out of the mappings as zero-copy
memoryviews, pages are loaded on demand and shared between processes through the page cache. The metadata
storage can pin the tables every access starts from (the item boundaries and, through the dataset layer, the
index matrix) with mlock(); where that is not permitted (RLIMIT_MEMLOCK) they are only warmed up. The blob
file's data section is read with os.pread() (one request per file, the GIL released meanwhile; where os.pread is
missing, as on Windows, the range is copied out of the mapping) and carries MADV_RANDOM / POSIX_FADV_RANDOM, so a
read fetches exactly the requested range. Its key list and entry table are only touched by the metadata builder
(locate()); the attributes after them are read when the file is opened. Pickling a storage or a blob store only
carries the file path (see __getstate__), so DataLoader workers started with 'spawn' re-open the files instead of
receiving a copy of their contents.
"""
import ctypes
import ctypes.util
import hashlib
import mmap
import operator
import os
import pickle
import shutil
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

META_MAGIC = b'trkm'
META_FORMAT_VERSION = 1
BLOB_MAGIC = b'trkb'
BLOB_FORMAT_VERSION = 1
HEADER_SIZE = 64
ITEM_ALIGNMENT = 8
DATA_ALIGNMENT = 4096
ITEM_TYPE_PICKLE = 0
ITEM_TYPE_NUMPY = 1

_META_HEADER = struct.Struct('<4sIQQQ32x')
_BLOB_HEADER = struct.Struct('<4sIQQQQQQ8x')
assert _META_HEADER.size == HEADER_SIZE and _BLOB_HEADER.size == HEADER_SIZE
_U32 = struct.Struct('<I')
_I64 = struct.Struct('<q')

BlobSource = Union[str, 'os.PathLike[str]', bytes, bytearray, memoryview]
BlobKey = Tuple[str, ...]  # the parts of the file's path relative to the dataset root, as the base dataset keeps them
BlobEntry = Tuple[BlobKey, BlobSource]  # (key, file path or in-memory bytes)


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _encode_item(object_: Any) -> bytes:
    if isinstance(object_, np.ndarray):
        object_ = np.ascontiguousarray(object_)
        descriptor = pickle.dumps((object_.dtype, object_.shape))
        head = _U32.pack(ITEM_TYPE_NUMPY) + _U32.pack(len(descriptor)) + descriptor
        payload_offset = _align(len(head), ITEM_ALIGNMENT)
        return head + bytes(payload_offset - len(head)) + object_.tobytes()
    return _U32.pack(ITEM_TYPE_PICKLE) + pickle.dumps(object_)


def _decode_item(raw: memoryview) -> Any:
    type_ = _U32.unpack_from(raw, 0)[0]
    if type_ == ITEM_TYPE_PICKLE:
        return pickle.loads(raw[4:])
    if type_ == ITEM_TYPE_NUMPY:
        descriptor_size = _U32.unpack_from(raw, 4)[0]
        dtype, shape = pickle.loads(raw[8: 8 + descriptor_size])
        payload_offset = _align(8 + descriptor_size, ITEM_ALIGNMENT)
        count = int(np.prod(shape, dtype=np.int64))
        return np.frombuffer(raw, dtype=dtype, count=count, offset=payload_offset).reshape(shape)
    raise ValueError(f'unknown item type {type_}')


_LIBC = None


def _libc():
    """libc with mlock / munlock / mincore bound, or None where unavailable (e.g. Windows)."""
    global _LIBC
    if _LIBC is None:
        try:
            lib = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
            for name in ('mlock', 'munlock'):
                getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                getattr(lib, name).restype = ctypes.c_int
            lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            lib.mincore.restype = ctypes.c_int
            _LIBC = lib
        except (OSError, AttributeError, TypeError):
            _LIBC = False
    return _LIBC or None


def _mlock(address: int, length: int) -> bool:
    lib = _libc()
    return lib is not None and lib.mlock(ctypes.c_void_p(address), ctypes.c_size_t(length)) == 0


def _munlock(address: int, length: int):
    lib = _libc()
    if lib is not None:
        lib.munlock(ctypes.c_void_p(address), ctypes.c_size_t(length))


def _resident_fraction(address: int, length: int) -> Optional[float]:
    """Share of the pages of [address, address + length) that are resident, via mincore(); None if unavailable."""
    lib = _libc()
    if lib is None:
        return None
    num_pages = (length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vector = (ctypes.c_ubyte * num_pages)()
    if lib.mincore(ctypes.c_void_p(address), ctypes.c_size_t(length), vector) != 0:
        return None
    return float(np.count_nonzero(np.frombuffer(vector, dtype=np.uint8) & 1)) / num_pages


class _MappedFile:
    """A file mapped read-only as a whole (mapping from an offset would need the offset to be a multiple of
    mmap.ALLOCATIONGRANULARITY, 16 KiB on Apple silicon); pages are only loaded when touched."""

    def __init__(self, path: str):
        self.path = path
        self._file = open(path, 'rb')
        self._size = os.fstat(self._file.fileno()).st_size
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._view = memoryview(self._mmap)
        self._locked_ranges = []  # (start, length) of the page ranges pinned with mlock

    @property
    def view(self) -> memoryview:
        """Read-only view of the whole file."""
        return self._view

    @property
    def size(self) -> int:
        return self._size

    def _base_address(self) -> int:
        # ctypes.c_char.from_buffer refuses read-only buffers; numpy gives the address of the mapping
        return np.frombuffer(self._mmap, dtype=np.uint8, count=1).ctypes.data

    def _page_range(self, begin: int, end: int):
        """(start, length) of the whole pages covering file offsets [begin, end)."""
        page = mmap.PAGESIZE
        start = begin // page * page
        stop = min(_align(end, page), len(self._mmap))
        return start, max(stop - start, 0)

    def _advise_random(self, begin: int, end: int):
        """No readahead for [begin, end): the range is read at random (madvise on the mapping, fadvise for
        read() / pread() calls on the descriptor)."""
        if end <= begin:
            return
        if hasattr(self._mmap, 'madvise') and hasattr(mmap, 'MADV_RANDOM'):
            start, length = self._page_range(begin, end)
            try:
                self._mmap.madvise(mmap.MADV_RANDOM, start, length)
            except (OSError, ValueError):
                pass
        if hasattr(os, 'posix_fadvise'):
            try:
                os.posix_fadvise(self._file.fileno(), begin, end - begin, os.POSIX_FADV_RANDOM)
            except OSError:
                pass

    def lock_range(self, begin: int, end: int) -> str:
        """Keeps the pages covering file offsets [begin, end) in memory. mlock() faults them in and pins them (file
        backed, so one physical copy serves every process mapping the file); where that is not permitted
        (RLIMIT_MEMLOCK) or unavailable they are warmed up with MADV_WILLNEED plus a touch instead.
        Returns 'locked' or 'warmed'."""
        start, length = self._page_range(begin, end)
        if length == 0:
            return 'warmed'
        if _mlock(self._base_address() + start, length):
            self._locked_ranges.append((start, length))
            return 'locked'
        if hasattr(self._mmap, 'madvise') and hasattr(mmap, 'MADV_WILLNEED'):
            try:
                self._mmap.madvise(mmap.MADV_WILLNEED, start, length)
            except (OSError, ValueError):
                pass
        np.frombuffer(self._mmap, dtype=np.uint8, count=length, offset=start)[:: mmap.PAGESIZE].sum()
        return 'warmed'

    def resident_fraction(self, begin: int, end: int) -> Optional[float]:
        """Share of the pages covering file offsets [begin, end) that are resident."""
        start, length = self._page_range(begin, end)
        return _resident_fraction(self._base_address() + start, length) if length else None

    def close(self):
        self._view = None
        if self._mmap is not None:
            for start, length in self._locked_ranges:
                try:
                    _munlock(self._base_address() + start, length)
                except Exception:
                    pass
            self._locked_ranges = []
            try:
                self._mmap.close()
            except BufferError:
                pass  # a caller still holds a slice; the mapping goes away with the last reference
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def closed(self) -> bool:
        return self._file is None


# ---------------------------------------------------------------------------------------------------------------
# metadata file
# ---------------------------------------------------------------------------------------------------------------
class MetadataStorage(_MappedFile):
    """Read side of a metadata file: items addressed by index, decoded as Python objects or as read-only numpy
    arrays viewing the mapping (no copy)."""

    def __init__(self, path: str):
        self.path = path
        self._open()

    def _open(self):
        super().__init__(self.path)
        header = bytes(self._view[: HEADER_SIZE]) if self._size >= HEADER_SIZE else b''
        if len(header) != HEADER_SIZE:
            raise ValueError(f'{self.path}: truncated header')
        magic, version, metadata_offset, metadata_size, num_items = _META_HEADER.unpack(header)
        if magic != META_MAGIC:
            raise ValueError(f'{self.path}: not a metadata file of the packed dataset format')
        if version != META_FORMAT_VERSION:
            raise ValueError(f'{self.path}: metadata format version {version} is not supported '
                             f'(expected {META_FORMAT_VERSION})')
        if metadata_offset + metadata_size > self._size:
            raise ValueError(f'{self.path}: truncated file')
        self._num_items = num_items
        # int64[num_items + 1], a view over the mapping; followed by the item area
        self._item_boundaries = np.frombuffer(self._view, dtype=np.int64, count=num_items + 1, offset=metadata_offset)
        self._item_boundaries_span = (metadata_offset, metadata_offset + (num_items + 1) * 8)
        self._item_area_offset = self._item_boundaries_span[1]

    # ---- residency ----
    def lock_item(self, index: int) -> str:
        """lock_range() over item `index`."""
        return self.lock_range(*self.get_item_span(index))

    def lock_item_boundaries(self) -> str:
        """lock_range() over the int64[num_items + 1] item boundary table that every item lookup reads."""
        return self.lock_range(*self._item_boundaries_span)

    def item_boundaries_resident_fraction(self) -> Optional[float]:
        return self.resident_fraction(*self._item_boundaries_span)

    def item_resident_fraction(self, index: int) -> Optional[float]:
        """Share of the pages holding item `index` that are resident (None where mincore is unavailable)."""
        return self.resident_fraction(*self.get_item_span(index))

    # ---- items ----
    def __len__(self) -> int:
        return self._num_items

    def get_item_span(self, index: int):
        """(begin, end) file offsets of an item."""
        if not 0 <= index < self._num_items:
            raise IndexError(index)
        return (self._item_area_offset + int(self._item_boundaries[index]),
                self._item_area_offset + int(self._item_boundaries[index + 1]))

    def get_item_raw(self, index: int) -> memoryview:
        begin, end = self.get_item_span(index)
        return self._view[begin: end]

    def __getitem__(self, index: int) -> Any:
        """Decoded item: a Python object, or a read-only numpy array viewing the mapping (no copy)."""
        return _decode_item(self.get_item_raw(index))

    def close(self):
        self._item_boundaries = None
        super().close()

    # ---- pickling: only the path travels, the file is re-opened on the other side ----
    def __getstate__(self):
        return {'path': self.path}

    def __setstate__(self, state):
        self.path = state['path']
        self._open()

    def __repr__(self):
        return f'MetadataStorage({self.path!r}, items={self._num_items})'


class MetadataStorageConstructor:
    """Write side of a metadata file. Items are kept as Python objects until construct(), so an appended dict may
    still be modified (e.g. the dataset attributes)."""

    def __init__(self, path: str):
        self.path = path
        self._items: List[Any] = []

    def __len__(self) -> int:
        return len(self._items)

    def append(self, object_: Any) -> int:
        """Appends an item (numpy array or picklable object), returns its item index."""
        self._items.append(object_)
        return len(self._items) - 1

    def get_item(self, index: int) -> Any:
        return self._items[index]

    def construct(self) -> MetadataStorage:
        """Writes the file (<path>.lock first, renamed into place at the end, so a readable file is complete)."""
        chunks: List[bytes] = []
        boundaries = [0]
        position = 0
        for item in self._items:
            encoded = _encode_item(item)
            chunks.append(encoded)
            position += len(encoded)
            padding = _align(position, ITEM_ALIGNMENT) - position
            if padding:
                chunks.append(bytes(padding))
                position += padding
            boundaries.append(position)
        boundaries = np.asarray(boundaries, dtype=np.int64)
        metadata_size = boundaries.nbytes + position

        temporary_path = self.path + '.lock'
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        try:
            with open(temporary_path, 'wb') as f:
                f.write(_META_HEADER.pack(META_MAGIC, META_FORMAT_VERSION, HEADER_SIZE, metadata_size, len(self._items)))
                f.write(boundaries.tobytes())
                for chunk in chunks:
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
            raise
        os.replace(temporary_path, self.path)
        self._items = []
        return MetadataStorage(self.path)


# ---------------------------------------------------------------------------------------------------------------
# blob file
# ---------------------------------------------------------------------------------------------------------------
_TRANSIENT_READ_RETRY_DELAYS = (0.01, 0.05, 0.2, 1.0, 2.0, 5.0)  # seconds, ~8 s in total before falling back
_transient_read_failure_reported = False
_HAS_PREAD = hasattr(os, 'pread')  # os.pread is missing on Windows


def _warn_transient_read_failure(path: str, error: BaseException):
    global _transient_read_failure_reported
    if not _transient_read_failure_reported:
        _transient_read_failure_reported = True
        print(f'Warning: reading {path} kept failing with {error.strerror} (errno {error.errno}) for '
              f'{sum(_TRANSIENT_READ_RETRY_DELAYS):.0f} s; copying out of the mapping instead (reported once per process)',
              flush=True)


class BlobStore(_MappedFile):
    """Read side of a blob file. Embedded files are addressed by (offset, length) within the data section, the
    rows the metadata file's blob locators hold; get() reads one with os.pread (on Windows a copy out of the
    mapping), get_view() is the zero-copy view. The index (keys, per-entry table) and the attributes identify the
    file and serve the metadata builder."""

    def __init__(self, path: str):
        self.path = path
        self._open()

    def _open(self):
        super().__init__(self.path)
        header = bytes(self._view[: HEADER_SIZE]) if self._size >= HEADER_SIZE else b''
        if len(header) != HEADER_SIZE:
            raise ValueError(f'{self.path}: truncated header')
        magic, version, num_entries, data_offset, data_size, index_offset, index_size, keys_size = _BLOB_HEADER.unpack(header)
        if magic != BLOB_MAGIC:
            raise ValueError(f'{self.path}: not a blob file of the packed dataset format')
        if version != BLOB_FORMAT_VERSION:
            raise ValueError(f'{self.path}: blob format version {version} is not supported (expected {BLOB_FORMAT_VERSION})')
        if data_offset + data_size > self._size or index_offset + index_size > self._size:
            raise ValueError(f'{self.path}: truncated file')
        self._num_entries = num_entries
        self._data_offset = data_offset
        self._data_size = data_size
        self._table_span = (index_offset, index_offset + num_entries * 16)
        self._keys_span = (self._table_span[1], self._table_span[1] + keys_size)
        self.attributes: dict = pickle.loads(self._view[self._keys_span[1]: index_offset + index_size])
        self._key_index: Optional[Dict[BlobKey, int]] = None
        self._advise_random(data_offset, data_offset + data_size)

    # ---- identity ----
    @property
    def num_entries(self) -> int:
        return self._num_entries

    @property
    def fingerprint(self) -> str:
        """md5 over (key, length) of every entry: equal fingerprints mean an identical data layout."""
        return self.attributes['fingerprint']

    @property
    def data_offset(self) -> int:
        return self._data_offset

    @property
    def data_size(self) -> int:
        return self._data_size

    def __len__(self) -> int:
        return self._num_entries

    # ---- index (metadata builder side) ----
    @property
    def table(self) -> np.ndarray:
        """int64 (num_entries, 2) [offset, length] view over the mapping."""
        return np.frombuffer(self._view, dtype=np.int64, count=self._num_entries * 2,
                             offset=self._table_span[0]).reshape(self._num_entries, 2)

    def keys(self) -> List[BlobKey]:
        """Every key, in entry order (unpickled into process memory: for the builder, not for the data pipeline)."""
        return pickle.loads(self._view[self._keys_span[0]: self._keys_span[1]])

    def locate(self, keys: Sequence[BlobKey]) -> np.ndarray:
        """int64 (len(keys), 2) [offset, length] rows of the entries with these keys, in the given order: the
        blob locator table a metadata file stores. KeyError for a key the blob file does not hold."""
        if self._key_index is None:
            self._key_index = {key: entry for entry, key in enumerate(self.keys())}
        try:
            entries = np.fromiter((self._key_index[tuple(key)] for key in keys), dtype=np.int64, count=len(keys))
        except KeyError as e:
            raise KeyError(f'{self.path}: no entry for key {e.args[0]!r}') from None
        return np.ascontiguousarray(self.table[entries])

    # ---- data (data pipeline side) ----
    def _check_range(self, offset: int, length: int):
        if offset < 0 or length < 0 or offset + length > self._data_size:
            raise IndexError(f'range [{offset}, {offset + length}) is outside the data section of size {self._data_size}')

    def get_view(self, offset: int, length: int) -> memoryview:
        """Zero-copy view of [offset, offset + length) of the data section."""
        self._check_range(offset, length)
        begin = self._data_offset + offset
        return self._view[begin: begin + length]

    def get(self, offset: int, length: int) -> bytes:
        """[offset, offset + length) of the data section as bytes, read with os.pread: one request for the whole
        range (a cold mapping faults it in page by page) and no GIL held while the kernel reads. pread has no file
        position, so one descriptor serves every thread of the process; a process that got the store through
        pickling or fork has its own descriptor.
        A network file system may answer a read with EAGAIN while its transport reconnects (seen on CIFS over SMB
        Direct); that is retried with growing delays, and if it persists the range is copied out of the mapping
        instead, whose page faults the kernel retries itself. Where os.pread is missing (Windows) the range is
        always copied out of the mapping."""
        self._check_range(offset, length)
        if self._file is None:
            raise ValueError(f'{self.path}: blob store is closed')
        begin = self._data_offset + offset
        if not _HAS_PREAD:
            return bytes(self._view[begin: begin + length])
        fd = self._file.fileno()
        pieces = []
        read = 0
        retries = iter(_TRANSIENT_READ_RETRY_DELAYS)
        while read < length:
            try:
                piece = os.pread(fd, length - read, begin + read)
            except BlockingIOError as e:  # EAGAIN: transient on a network file system
                delay = next(retries, None)
                if delay is None:
                    _warn_transient_read_failure(self.path, e)
                    return bytes(self._view[begin: begin + length])
                time.sleep(delay)
                continue
            if not piece:  # end of file inside the range: the file got shorter after it was opened
                raise EOFError(f'{self.path}: short read of range [{offset}, {offset + length}): got {read} bytes')
            pieces.append(piece)
            read += len(piece)
        return pieces[0] if len(pieces) == 1 else b''.join(pieces)

    def close(self):
        self._key_index = None
        super().close()

    # ---- pickling: only the path travels, the file is re-opened on the other side ----
    def __getstate__(self):
        return {'path': self.path}

    def __setstate__(self, state):
        self.path = state['path']
        self._open()

    def __repr__(self):
        return f'BlobStore({self.path!r}, entries={self._num_entries}, data_size={self._data_size})'


def _copy_source(destination, source: BlobSource) -> int:
    """Appends one source to the open destination file, returns the number of bytes written."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        destination.write(source)
        return len(source)
    begin = destination.tell()
    with open(source, 'rb') as f:
        shutil.copyfileobj(f, destination, 1 << 20)
    return destination.tell() - begin


def write_blob(path: str, attributes: dict, entries: Sequence[BlobEntry],
               progress_callback: Optional[Callable[[int, int], None]] = None) -> BlobStore:
    """Writes a blob file: the sources of `entries` ((key, file path or bytes), keys unique tuples of path parts)
    streamed one by one into the data section, then the index. attributes (name, split, extra_flags, version, ...) are completed
    with num_entries, data_size, fingerprint and built_at. The file is written as <path>.lock and renamed into
    place at the end; a failed build leaves nothing behind. progress_callback(done, total) counts the files."""
    num_entries = len(entries)
    temporary_path = path + '.lock'
    if os.path.exists(temporary_path):
        os.remove(temporary_path)
    try:
        with open(temporary_path, 'wb') as f:
            f.write(bytes(DATA_ALIGNMENT))  # header (written at the end) and padding
            table = np.empty((num_entries, 2), dtype=np.int64)
            keys = []
            digest = hashlib.md5()
            position = 0
            for entry, (key, source) in enumerate(entries):
                length = _copy_source(f, source)
                table[entry, 0] = position
                table[entry, 1] = length
                position += length
                key = tuple(key)
                keys.append(key)
                for part in key:
                    digest.update(part.encode('utf-8'))
                    digest.update(b'\0')
                digest.update(_I64.pack(length))
                if progress_callback is not None and ((entry + 1) % 1000 == 0 or entry + 1 == num_entries):
                    progress_callback(entry + 1, num_entries)
            data_size = position
            f.write(bytes(_align(f.tell(), ITEM_ALIGNMENT) - f.tell()))
            index_offset = f.tell()
            f.write(table.tobytes())
            pickled_keys = pickle.dumps(keys)
            f.write(pickled_keys)
            attributes = dict(attributes)
            attributes.update(num_entries=num_entries, data_size=data_size, fingerprint=digest.hexdigest(),
                              built_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            f.write(pickle.dumps(attributes))
            index_size = f.tell() - index_offset
            f.seek(0)
            f.write(_BLOB_HEADER.pack(BLOB_MAGIC, BLOB_FORMAT_VERSION, num_entries, DATA_ALIGNMENT, data_size,
                                      index_offset, index_size, len(pickled_keys)))
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)  # a failed build (e.g. a missing image file) leaves nothing behind
        raise
    os.replace(temporary_path, path)
    return BlobStore(path)


# ---------------------------------------------------------------------------------------------------------------
# blob locator: the bridge between the two files
# ---------------------------------------------------------------------------------------------------------------
class BlobLocator:
    """Lazy view of a blob locator item of the metadata file (int64 (n, 2) [offset, length] rows addressing the
    blob file's data section). Only the item header is parsed when created; each lookup reads one 16-byte row
    from the mapping, so the table is never materialized in process memory however large the dataset is."""
    __slots__ = ('_storage', '_blob', '_payload_offset', '_length')
    _ROW = struct.Struct('<qq')

    def __init__(self, storage: MetadataStorage, item_index: int, blob: BlobStore):
        begin, end = storage.get_item_span(item_index)
        view = storage.view
        if _U32.unpack_from(view, begin)[0] != ITEM_TYPE_NUMPY:
            raise ValueError(f'item {item_index} is not a numpy item')
        descriptor_size = _U32.unpack_from(view, begin + 4)[0]
        dtype, shape = pickle.loads(view[begin + 8: begin + 8 + descriptor_size])
        if np.dtype(dtype) != np.int64 or len(shape) != 2 or shape[1] != 2:
            raise ValueError(f'item {item_index} is not a blob locator (int64 (n, 2)), got {dtype} {shape}')
        self._storage = storage
        self._blob = blob
        self._payload_offset = begin + _align(8 + descriptor_size, ITEM_ALIGNMENT)
        self._length = int(shape[0])

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, row: int):
        """(offset within the data section, length) of one embedded file; negative rows count from the end."""
        row = operator.index(row)  # a plain int: a numpy scalar would carry its dtype into the offset arithmetic
        if row < 0:
            row += self._length
        if not 0 <= row < self._length:
            raise IndexError(row)
        return self._ROW.unpack_from(self._storage.view, self._payload_offset + 16 * row)

    def get_blob(self, row: int) -> bytes:
        """The embedded file of one row as bytes, read by BlobStore.get (os.pread; on Windows a copy out of the
        mapping)."""
        offset, length = self[row]
        return self._blob.get(offset, length)

    def get_blob_view(self, row: int) -> memoryview:
        """Zero-copy view of the embedded file of one row (see BlobStore.get_view)."""
        offset, length = self[row]
        return self._blob.get_view(offset, length)

    def to_array(self) -> np.ndarray:
        """The whole table as a read-only (n, 2) view over the mapping (for bulk operations)."""
        return np.frombuffer(self._storage.view, dtype=np.int64, count=self._length * 2,
                             offset=self._payload_offset).reshape(self._length, 2)
