from __future__ import annotations
import time
import ctypes
import ctypes.util
import io
import multiprocessing
import os
import struct
import sys
import warnings
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import torch
    import torchvision
except ImportError:  # pragma: no cover
    torch = torchvision = None

_JPEG_SIG = b"\xff\xd8\xff"
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_ORIENTATION_TAG = 0x0112
_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}  # SOFn (C4 DHT, C8 JPG, CC DAC are not frames)


# --------------------------------------------------------------------------- #
# 1. JPEG / PNG header scanners (EXIF orientation: replaces exifread; JPEG frame header)
# --------------------------------------------------------------------------- #

def _as_byte_view(data) -> memoryview:
    """Any bytes-like input (bytes, bytearray, memoryview, mmap slice, uint8 ndarray) as a flat byte view, without
    copying: slices compare with bytes literals, struct.unpack_from and item access work on it, which is not the
    case for a numpy array (elementwise ==)."""
    view = memoryview(data)
    return view if view.ndim == 1 and view.format == 'B' else view.cast('B')


def _parse_tiff_orientation(data, tiff: int, end: int) -> int:
    """Parse the TIFF structure at data[tiff:end], look only at Orientation in IFD0. Returns 1 if absent or corrupt."""
    if tiff + 8 > end:
        return 1
    byte_order = data[tiff:tiff + 2]
    if byte_order == b"II":
        e = "<"
    elif byte_order == b"MM":
        e = ">"
    else:
        return 1
    ifd = tiff + struct.unpack_from(e + "I", data, tiff + 4)[0]
    if ifd < tiff or ifd + 2 > end:
        return 1
    count = struct.unpack_from(e + "H", data, ifd)[0]
    entry = ifd + 2
    for _ in range(count):
        if entry + 12 > end:
            break
        tag, typ = struct.unpack_from(e + "HH", data, entry)
        if tag == _ORIENTATION_TAG:
            # Values of <= 4 bytes are stored inline, left-justified, in the last 4 bytes of the entry.
            if typ == 3:    # SHORT (the type the spec requires)
                val = struct.unpack_from(e + "H", data, entry + 8)[0]
            elif typ == 4:  # LONG (some writers)
                val = struct.unpack_from(e + "I", data, entry + 8)[0]
            elif typ == 1:  # BYTE (some writers)
                val = data[entry + 8]
            else:
                return 1
            return val if 1 <= val <= 8 else 1
        entry += 12
    return 1


def read_jpeg_orientation(data) -> int:
    """
    Read the EXIF Orientation (1-8) from JPEG bytes. Returns 1 when there is no EXIF, no such tag,
    or the data is corrupt; never raises. Only walks the segment headers, never decodes pixels;
    an image without APP1 returns as soon as SOS is reached.
    """
    data = _as_byte_view(data)
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return 1
    pos = 2
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            return 1
        # The spec allows any number of 0xFF fill bytes before a marker.
        while data[pos + 1] == 0xFF:
            pos += 1
            if pos + 4 > n:
                return 1
        marker = data[pos + 1]
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            pos += 2  # SOI / TEM / RSTn carry no length field
            continue
        if marker == 0xDA or marker == 0xD9:
            return 1  # SOS / EOI: no APPn segments can follow
        seg_len = (data[pos + 2] << 8) | data[pos + 3]
        if seg_len < 2:
            return 1
        seg_start = pos + 4
        seg_end = pos + 2 + seg_len
        if marker == 0xE1 and data[seg_start:seg_start + 4] == b"Exif":
            return _parse_tiff_orientation(data, seg_start + 6, min(seg_end, n))
        pos = seg_end
    return 1


def find_jpeg_frame_header(data) -> int:
    """
    Offset of the frame header (the 0xFF of the SOFn marker) in JPEG bytes; -1 when SOS / EOI comes before it or the
    data is corrupt; never raises. Only walks the segment headers, like read_jpeg_orientation.
    """
    data = _as_byte_view(data)
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return -1
    pos = 2
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            return -1
        while data[pos + 1] == 0xFF:  # fill bytes
            pos += 1
            if pos + 4 > n:
                return -1
        marker = data[pos + 1]
        if marker in _SOF_MARKERS:
            return pos
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            pos += 2  # SOI / TEM / RSTn carry no length field
            continue
        if marker == 0xDA or marker == 0xD9:
            return -1
        seg_len = (data[pos + 2] << 8) | data[pos + 3]
        if seg_len < 2:
            return -1
        pos += 2 + seg_len
    return -1


def read_png_orientation(data) -> int:
    """Read Orientation (1-8) from a PNG eXIf chunk; 1 if absent. Only skips over chunk headers, never inflates pixels."""
    data = _as_byte_view(data)
    n = len(data)
    if n < 16 or data[:8] != _PNG_SIG:
        return 1
    pos = 8
    while pos + 8 <= n:
        length = struct.unpack_from(">I", data, pos)[0]
        ctype = data[pos + 4:pos + 8]
        start = pos + 8
        if ctype == b"eXIf":
            end = min(start + length, n)
            if data[start:start + 6] == b"Exif\x00\x00":  # some writers wrongly include the JPEG-style prefix
                start += 6
            return _parse_tiff_orientation(data, start, end)
        if ctype == b"IEND":
            return 1
        pos = start + length + 4  # skip data + CRC
    return 1


def read_orientation(data) -> int:
    """Dispatch on the file signature to the JPEG / PNG scanner; other formats return 1."""
    data = _as_byte_view(data)
    head = data[:8]
    if head[:3] == _JPEG_SIG:
        return read_jpeg_orientation(data)
    if head == _PNG_SIG:
        return read_png_orientation(data)
    return 1


# https://github.com/lilohuang/PyTurboJPEG/blob/master/README.md
def _transpose_image(image: np.ndarray, orientation: int) -> np.ndarray:
    """
    Rotate / flip a numpy image according to the EXIF Orientation (1-8).
    See Orientation in https://www.exif.org/Exif2-2.PDF. The result may be a (non-contiguous) view.
    """
    if orientation == 1:  # 1: Normal
        return image
    elif orientation == 2:
        return np.fliplr(image)
    elif orientation == 3:
        return np.rot90(image, 2)
    elif orientation == 4:
        return np.flipud(image)
    elif orientation == 5:
        return np.rot90(np.flipud(image), -1)
    elif orientation == 6:
        return np.rot90(image, -1)
    elif orientation == 7:
        return np.rot90(np.flipud(image))
    elif orientation == 8:
        return np.rot90(image)
    return image


def _orient_image(image: np.ndarray, orientation: int) -> np.ndarray:
    """
    Materialised version of _transpose_image: returns a C-contiguous array, matching the PIL / torchvision paths.
    numpy's rot90 / fliplr only change strides; copying a 1080p view into contiguous memory costs ~5 ms
    (transposed access is cache-hostile), and a negative-stride view cannot be given to torch.from_numpy or cv2.
    With cv2 available use cv2.rotate / flip / transpose (SIMD, 0.5-2 ms); otherwise numpy + ascontiguousarray.
    """
    if orientation == 1:
        return image
    if cv2 is None:
        return np.ascontiguousarray(_transpose_image(image, orientation))
    if orientation == 2:
        return cv2.flip(image, 1)
    elif orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif orientation == 4:
        return cv2.flip(image, 0)
    elif orientation == 5:
        return cv2.transpose(image)
    elif orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == 7:
        return cv2.flip(cv2.transpose(image), -1)
    elif orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _apply_exif_orientation(image: np.ndarray, image_bytes) -> np.ndarray:
    """For decoders that do not handle EXIF themselves (libjpeg-turbo / cv2): read the orientation, transform, return C-contiguous."""
    return _orient_image(image, read_orientation(image_bytes))


# --------------------------------------------------------------------------- #
# Decoder backends
# --------------------------------------------------------------------------- #
def _decode_image_with_pil(image_bytes, handle_exif_orientation: bool = False) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes))
    if handle_exif_orientation:
        image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    return np.array(image, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# 5. JPEG: ctypes bindings to the libjpeg-turbo 3.x TurboJPEG (tj3) API, or to the TurboJPEG 2 API of 2.x
# --------------------------------------------------------------------------- #
class TJ3Unsupported(ValueError):
    """A JPEG libjpeg-turbo cannot or should not decode here (CMYK, YCCK, 12/16-bit); the caller falls back to PIL."""


class _ScalingFactor(ctypes.Structure):
    _fields_ = [("num", ctypes.c_int), ("denom", ctypes.c_int)]


def _iter_turbojpeg_candidates():
    """Possible libturbojpeg locations, most trustworthy first. Duplicates are not filtered."""
    env = os.environ.get("TURBOJPEG_LIB") or os.environ.get("LIBTURBOJPEG")
    if env:
        yield env
    # The dynamic loader's own resolution (LD_LIBRARY_PATH / ldconfig cache / DYLD paths): it sees a library
    # installed to /usr/local/lib before the distribution's copy in /usr/lib, which the fixed list below does not.
    found = ctypes.util.find_library("turbojpeg")
    if found:
        yield found
    if sys.platform == "darwin":
        names = ("libturbojpeg.dylib", "libturbojpeg.0.dylib")
    elif sys.platform == "win32":
        names = ("turbojpeg.dll",)
    else:
        names = ("libturbojpeg.so", "libturbojpeg.so.0")
    dirs = [
        os.path.join(sys.prefix, "lib"),             # libjpeg-turbo shipped with conda / venv
        os.path.join(sys.prefix, "Library", "bin"),  # conda on Windows
        "/opt/homebrew/opt/jpeg-turbo/lib", "/usr/local/opt/jpeg-turbo/lib",
        "/opt/libjpeg-turbo/lib64", "/opt/libjpeg-turbo/lib",
        "/usr/local/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/lib",
        "C:/libjpeg-turbo64/bin",
    ]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                yield p


def _find_turbojpeg_library() -> str:
    """
    Path (or bare soname) of a libturbojpeg that has the 3.x tj3 API. Several copies with the same soname
    libturbojpeg.so.0 can coexist (e.g. the distribution's 2.x in /usr/lib and a 3.x built into /usr/local/lib),
    so every candidate is loaded and checked; the first one with tj3Init wins. Without any 3.x library the
    first candidate with the TurboJPEG 2.0 API (tjGetErrorCode) is returned, for _TJ2, else the first loadable
    one, and _TJ3 / _TJ2 report the version problem.
    """
    first_tj2 = first_loadable = None
    for candidate in _iter_turbojpeg_candidates():
        try:
            lib = ctypes.CDLL(candidate)
        except OSError:
            continue
        if hasattr(lib, "tj3Init"):
            return candidate
        if first_tj2 is None and hasattr(lib, "tjGetErrorCode"):
            first_tj2 = candidate
        if first_loadable is None:
            first_loadable = candidate
    if first_loadable is not None:
        return first_tj2 or first_loadable
    raise FileNotFoundError("libturbojpeg not found; set the TURBOJPEG_LIB environment variable to its path")


def _new_frame_buffer(height: int, width: int) -> np.ndarray:
    """Uninitialized RGB HWC uint8 array for a decoded frame, from torch's CPU allocator when torch is available.
    NumPy marks every new buffer of >= 4 MiB MADV_HUGEPAGE (unless NUMPY_MADVISE_HUGEPAGE=0; a 1080p frame is 6.2 MB),
    and with transparent hugepages in defrag=madvise mode (the kernel default) the first write into such a buffer, here
    the decode, runs direct compaction: on a host with fragmented memory that stalls each frame for up to seconds and
    the data loader with it. torch's allocator gives no madvise hint (unless THP_MEM_ALLOC_ENABLE is set); the array
    keeps the tensor alive through .base."""
    if torch is not None:
        return torch.empty((height, width, 3), dtype=torch.uint8).numpy()
    return np.empty((height, width, 3), np.uint8)


class _TJ3:
    """
    Minimal ctypes wrapper around the libjpeg-turbo 3.x TurboJPEG API, decode only.

    - The cheap calls (tj3Init / tj3DecompressHeader / tj3Get / tj3Destroy) go through ctypes.PyDLL and keep
      the GIL; only the real decode, tj3Decompress8, goes through ctypes.CDLL and releases it. A thread pool
      therefore still runs in parallel without paying for several GIL round trips per image.
    - A handle is created / destroyed per decode (~1 us); there is no shared state, so it is thread-safe.
    - strict=False (default): truncated or slightly corrupt files decode as far as possible and only emit a
      warning, matching the libjpeg / PyTurboJPEG defaults. strict=True: any libjpeg warning raises ValueError.
    - CMYK / YCCK / non-8-bit input raises TJ3Unsupported.
    """

    TJINIT_DECOMPRESS = 1
    TJPARAM_STOPONWARNING, TJPARAM_JPEGWIDTH, TJPARAM_JPEGHEIGHT = 0, 5, 6
    TJPARAM_PRECISION, TJPARAM_COLORSPACE = 7, 8
    TJCS_CMYK, TJCS_YCCK = 3, 4
    TJPF_RGB = 0
    TJERR_WARNING = 0

    def __init__(self, path: Optional[str] = None):
        self.path = path or _find_turbojpeg_library()
        self._gil = ctypes.PyDLL(self.path)   # holds the GIL during the call
        self._nogil = ctypes.CDLL(self.path)  # releases the GIL during the call
        if not hasattr(self._nogil, "tj3Init"):
            raise RuntimeError(f"{self.path} is not libjpeg-turbo 3.x (no tj3 API)")
        for lib in (self._gil, self._nogil):
            lib.tj3Init.argtypes, lib.tj3Init.restype = [ctypes.c_int], ctypes.c_void_p
            lib.tj3Destroy.argtypes, lib.tj3Destroy.restype = [ctypes.c_void_p], None
            lib.tj3Set.argtypes, lib.tj3Set.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], ctypes.c_int
            lib.tj3Get.argtypes, lib.tj3Get.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
            lib.tj3SetScalingFactor.argtypes = [ctypes.c_void_p, _ScalingFactor]
            lib.tj3SetScalingFactor.restype = ctypes.c_int
            lib.tj3DecompressHeader.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.tj3DecompressHeader.restype = ctypes.c_int
            lib.tj3Decompress8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                           ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.tj3Decompress8.restype = ctypes.c_int
            lib.tj3GetErrorStr.argtypes, lib.tj3GetErrorStr.restype = [ctypes.c_void_p], ctypes.c_char_p
            lib.tj3GetErrorCode.argtypes, lib.tj3GetErrorCode.restype = [ctypes.c_void_p], ctypes.c_int

    def _error(self, handle) -> str:
        msg = self._gil.tj3GetErrorStr(handle)
        return msg.decode(errors="replace") if msg else "unknown libjpeg-turbo error"

    def _check(self, handle, status: int, strict: bool) -> None:
        """
        The TurboJPEG API also returns -1 when libjpeg only emitted a warning (truncated or slightly corrupt data,
        image decoded as far as possible), so tj3GetErrorCode is needed to tell a warning from a real error.
        In strict mode any -1 counts as failure.
        """
        if status == 0:
            return
        if strict or self._gil.tj3GetErrorCode(handle) != self.TJERR_WARNING:
            raise ValueError(self._error(handle))
        warnings.warn(self._error(handle))

    def _read_header(self, handle, addr: int, size: int, strict: bool = False):
        self._check(handle, self._gil.tj3DecompressHeader(handle, addr, size), strict)
        get = self._gil.tj3Get
        return (get(handle, self.TJPARAM_JPEGWIDTH), get(handle, self.TJPARAM_JPEGHEIGHT),
                get(handle, self.TJPARAM_PRECISION), get(handle, self.TJPARAM_COLORSPACE))

    def header(self, data):
        """(width, height, precision, colorspace); colorspace: 0 RGB, 1 YCbCr, 2 Gray, 3 CMYK, 4 YCCK."""
        src = np.frombuffer(data, np.uint8)
        handle = self._gil.tj3Init(self.TJINIT_DECOMPRESS)
        try:
            return self._read_header(handle, src.ctypes.data, src.size)
        finally:
            self._gil.tj3Destroy(handle)

    def decode(self, data, scaling_factor=None, strict: bool = False, dst: Optional[np.ndarray] = None) -> np.ndarray:
        src = np.frombuffer(data, np.uint8)  # zero copy: bytes / bytearray / memoryview / mmap all work
        addr, size = src.ctypes.data, src.size
        handle = self._gil.tj3Init(self.TJINIT_DECOMPRESS)
        if not handle:
            raise MemoryError("tj3Init failed")
        try:
            if strict:
                self._gil.tj3Set(handle, self.TJPARAM_STOPONWARNING, 1)
            width, height, precision, colorspace = self._read_header(handle, addr, size, strict)
            if colorspace in (self.TJCS_CMYK, self.TJCS_YCCK):
                raise TJ3Unsupported("CMYK/YCCK JPEG")
            if precision != 8:
                raise TJ3Unsupported(f"{precision}-bit JPEG")
            if scaling_factor is not None:
                num, denom = scaling_factor
                if self._gil.tj3SetScalingFactor(handle, _ScalingFactor(num, denom)) != 0:
                    raise ValueError(self._error(handle))
                width = (width * num + denom - 1) // denom
                height = (height * num + denom - 1) // denom
            if dst is None:
                dst = _new_frame_buffer(height, width)
            elif dst.shape != (height, width, 3) or dst.dtype != np.uint8 or not dst.flags.c_contiguous:
                raise ValueError(f"dst must be a C-contiguous uint8 array of shape {(height, width, 3)}")
            status = self._nogil.tj3Decompress8(handle, addr, size, dst.ctypes.data, width * 3, self.TJPF_RGB)
            self._check(handle, status, strict)
            return dst
        finally:
            self._gil.tj3Destroy(handle)


class _TJ2:
    """
    _TJ3 on the TurboJPEG 2 API, for a host whose libjpeg-turbo is 2.x (2.0 or later, which added tjGetErrorCode;
    Ubuntu 20.04 / 22.04 / 24.04 ship 2.0 / 2.1). Same handles, GIL split, output buffer and strict / warning rules;
    both APIs decompress with the accurate integer IDCT and fancy upsampling by default, so on the same library the
    pixels are those of _TJ3. Where the API differs:
    - strict=True is the TJFLAG_STOPONWARNING flag of tjDecompress2;
    - tjDecompressHeader3 does not report the precision, which is read from the frame header (2.x decodes 8-bit JPEG
      only), and fails, after filling in width and height, on chroma sampling factors TurboJPEG 2 has no TJSAMP for
      (e.g. 2x2,1x2,2x1); tjDecompress2 decodes such images, as tj3 does;
    - tjDecompress2 takes the output size instead of a scaling factor and uses the largest factor that fits it: the
      requested one, except for images smaller than 8 pixels on both sides, where several factors give the same size;
    - 2.0.0 - 2.0.4 (Ubuntu 20.04: 2.0.3) keep libjpeg's message text in one buffer per process (per thread from
      2.0.5), so with concurrent decodes a warning or error text can be another frame's; the pixels and whether a
      call failed or only warned are per handle.
    """

    TJFLAG_STOPONWARNING = 8192
    TJCS_CMYK, TJCS_YCCK = 3, 4
    TJPF_RGB = 0
    TJERR_WARNING = 0

    def __init__(self, path: Optional[str] = None):
        self.path = path or _find_turbojpeg_library()
        self._gil = ctypes.PyDLL(self.path)   # holds the GIL during the call
        self._nogil = ctypes.CDLL(self.path)  # releases the GIL during the call
        if not hasattr(self._nogil, "tjGetErrorCode"):
            raise RuntimeError(f"{self.path} is older than libjpeg-turbo 2.0 (no tjGetErrorCode)")
        int_p = ctypes.POINTER(ctypes.c_int)
        for lib in (self._gil, self._nogil):
            lib.tjInitDecompress.argtypes, lib.tjInitDecompress.restype = [], ctypes.c_void_p
            lib.tjDestroy.argtypes, lib.tjDestroy.restype = [ctypes.c_void_p], ctypes.c_int
            lib.tjDecompressHeader3.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                                                int_p, int_p, int_p, int_p]
            lib.tjDecompressHeader3.restype = ctypes.c_int
            lib.tjDecompress2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.tjDecompress2.restype = ctypes.c_int
            lib.tjGetErrorStr2.argtypes, lib.tjGetErrorStr2.restype = [ctypes.c_void_p], ctypes.c_char_p
            lib.tjGetErrorCode.argtypes, lib.tjGetErrorCode.restype = [ctypes.c_void_p], ctypes.c_int
            lib.tjGetScalingFactors.argtypes = [int_p]
            lib.tjGetScalingFactors.restype = ctypes.POINTER(_ScalingFactor)
        count = ctypes.c_int()
        factors = self._gil.tjGetScalingFactors(ctypes.byref(count))
        self._scaling_factors = frozenset((factors[i].num, factors[i].denom) for i in range(count.value))

    def _error(self, handle) -> str:
        msg = self._gil.tjGetErrorStr2(handle)
        return msg.decode(errors="replace") if msg else "unknown libjpeg-turbo error"

    def _check(self, handle, status: int, strict: bool) -> None:
        """As _TJ3._check: -1 can be a warning only, which tjGetErrorCode tells; in strict mode any -1 is a failure."""
        if status == 0:
            return
        if strict or self._gil.tjGetErrorCode(handle) != self.TJERR_WARNING:
            raise ValueError(self._error(handle))
        warnings.warn(self._error(handle))

    def _read_header(self, handle, src: np.ndarray, strict: bool = False):
        width, height, subsamp, colorspace = (ctypes.c_int(-1) for _ in range(4))
        status = self._gil.tjDecompressHeader3(handle, src.ctypes.data, src.size, ctypes.byref(width),
                                               ctypes.byref(height), ctypes.byref(subsamp), ctypes.byref(colorspace))
        if status == 0 and strict and self._gil.tjGetErrorCode(handle) == self.TJERR_WARNING:
            status = -1  # header cut short: libjpeg warned, then tjDecompressHeader3 returned 0 as for tables only
        sof = find_jpeg_frame_header(src)
        precision = int(src[sof + 4]) if 0 <= sof < src.size - 4 else 8
        # 2.x fails on the header of a non-8-bit JPEG (TJ3Unsupported in decode) and, after filling in width and
        # height, on chroma sampling factors it has no TJSAMP for (decoded by tjDecompress2): neither counts here.
        if precision == 8 and not (subsamp.value == -1 and width.value > 0):
            self._check(handle, status, strict)
        return width.value, height.value, precision, colorspace.value

    def header(self, data):
        """(width, height, precision, colorspace) as _TJ3.header; -1 for what a 2.x library cannot read (12-bit)."""
        src = np.frombuffer(data, np.uint8)
        handle = self._gil.tjInitDecompress()
        try:
            return self._read_header(handle, src)
        finally:
            self._gil.tjDestroy(handle)

    def decode(self, data, scaling_factor=None, strict: bool = False, dst: Optional[np.ndarray] = None) -> np.ndarray:
        src = np.frombuffer(data, np.uint8)  # zero copy: bytes / bytearray / memoryview / mmap all work
        addr, size = src.ctypes.data, src.size
        handle = self._gil.tjInitDecompress()
        if not handle:
            raise MemoryError("tjInitDecompress failed")
        try:
            width, height, precision, colorspace = self._read_header(handle, src, strict)
            if colorspace in (self.TJCS_CMYK, self.TJCS_YCCK):
                raise TJ3Unsupported("CMYK/YCCK JPEG")
            if precision != 8:
                raise TJ3Unsupported(f"{precision}-bit JPEG")
            if scaling_factor is not None:
                num, denom = scaling_factor
                if (num, denom) not in self._scaling_factors:
                    raise ValueError(f"Unsupported scaling factor {num}/{denom}")
                width = (width * num + denom - 1) // denom
                height = (height * num + denom - 1) // denom
            if dst is None:
                dst = _new_frame_buffer(height, width)
            elif dst.shape != (height, width, 3) or dst.dtype != np.uint8 or not dst.flags.c_contiguous:
                raise ValueError(f"dst must be a C-contiguous uint8 array of shape {(height, width, 3)}")
            flags = self.TJFLAG_STOPONWARNING if strict else 0
            status = self._nogil.tjDecompress2(handle, addr, size, dst.ctypes.data, width, width * 3, height,
                                               self.TJPF_RGB, flags)
            self._check(handle, status, strict)
            return dst
        finally:
            self._gil.tjDestroy(handle)


try:
    _tj3: Optional[_TJ3 | _TJ2] = _TJ3()
    _TJ3_UNAVAILABLE_REASON = ""
except Exception:  # no libjpeg-turbo 3.x: the TurboJPEG 2 API of a 2.x library
    try:
        _tj3 = _TJ2()
        _TJ3_UNAVAILABLE_REASON = ""
    except Exception as _e:  # no libjpeg-turbo 2.0 or later either: JPEG falls back to PIL
        _tj3 = None
        _TJ3_UNAVAILABLE_REASON = f"{type(_e).__name__}: {_e}"
        if multiprocessing.parent_process() is None:  # once, not again in every spawned data worker
            print(f"No usable libjpeg-turbo 2.0 or later found ({_TJ3_UNAVAILABLE_REASON}), "
                  "falling back to PIL for JPEG frames.")

# True: truncated / corrupt JPEGs raise (and then fall back to PIL).
# False: libjpeg default behaviour, decode as much as possible and emit a warning.
JPEG_STRICT = False


def decode_jpeg(image_bytes, scaling_factor=None, strict: bool = False) -> np.ndarray:
    """
    Decode a JPEG straight through libjpeg-turbo into RGB HWC uint8 (C-contiguous). EXIF orientation is not applied.
    scaling_factor=(num, denom) decodes a scaled image directly in the DCT domain (libjpeg-turbo supports a fixed set
    of ratios between 1/8 and 2/1, e.g. (1, 2), (1, 4), (1, 8)); when the target is smaller than the source this is
    much faster than decoding at full size and resizing. CMYK / YCCK / non-8-bit input raises TJ3Unsupported.
    """
    if _tj3 is None:
        raise RuntimeError(f"libjpeg-turbo 2.0 or later is not available: {_TJ3_UNAVAILABLE_REASON}")
    return _tj3.decode(image_bytes, scaling_factor=scaling_factor, strict=strict)


def _decode_image_with_tj3(image_bytes, handle_exif_orientation: bool = False) -> np.ndarray:
    try:
        image = _tj3.decode(image_bytes, strict=JPEG_STRICT)
    except TJ3Unsupported:  # CMYK / YCCK / 12-bit: same as the original, silently use PIL
        return _decode_image_with_pil(image_bytes, handle_exif_orientation)
    except Exception as e:  # too damaged to decode: fall back to PIL (it will most likely raise too, with a clearer message)
        print(f"Failed to decode image with libjpeg-turbo: {e}")
        return _decode_image_with_pil(image_bytes, handle_exif_orientation)
    if handle_exif_orientation:
        image = _apply_exif_orientation(image, image_bytes)
    return image


# 2. Zero-copy input: bytes are read-only and torch warns once about that; the decoder never writes, so ignore it.
warnings.filterwarnings("ignore", message="The given buffer is not writable", category=UserWarning)


def _bytes_to_tensor(image_bytes):
    """Build a uint8 tensor directly on bytes / bytearray / memoryview without copying."""
    return torch.frombuffer(image_bytes, dtype=torch.uint8)


def _decode_image_with_torchvision(image_bytes, handle_exif_orientation: bool = False) -> np.ndarray:
    chw = torchvision.io.decode_image(
        _bytes_to_tensor(image_bytes),
        torchvision.io.ImageReadMode.RGB,
        apply_exif_orientation=handle_exif_orientation,
    )
    # decode_image decodes into HWC memory and returns a permuted CHW view; permuting back is contiguous, so .contiguous() does not copy.
    return chw.permute(1, 2, 0).contiguous().numpy()


# 3. PNG via cv2
if cv2 is not None:
    _CV2_NATIVE_RGB = hasattr(cv2, "IMREAD_COLOR_RGB")  # OpenCV >= 4.11 can output RGB directly and skip a cvtColor
    _CV2_FLAGS = (cv2.IMREAD_COLOR_RGB if _CV2_NATIVE_RGB else cv2.IMREAD_COLOR) | cv2.IMREAD_IGNORE_ORIENTATION


def _decode_image_with_cv2(image_bytes, handle_exif_orientation: bool = False) -> np.ndarray:
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buf, _CV2_FLAGS)
    if image is None:  # cv2 rejected it (corrupt file, unusual PNG variant): fall back to PIL
        return _decode_image_with_pil(image_bytes, handle_exif_orientation)
    if not _CV2_NATIVE_RGB:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if handle_exif_orientation:
        image = _apply_exif_orientation(image, image_bytes)
    return image


def _decode_jpeg(image_bytes, handle_exif_orientation: bool = False) -> np.ndarray:
    if _tj3 is not None:
        return _decode_image_with_tj3(image_bytes, handle_exif_orientation)
    return _decode_image_with_pil(image_bytes, handle_exif_orientation)


def decode_image(image_bytes, handle_exif_orientation: bool = False) -> np.ndarray:
    """
    Image bytes -> RGB uint8 HWC numpy array (C-contiguous).
    JPEG -> libjpeg-turbo directly, 3.x or 2.x (PIL without either; CMYK / 12-bit or failures fall back to PIL);
    PNG -> cv2 (PIL when not installed); everything else -> PIL.
    With handle_exif_orientation=True the image is rotated upright according to its EXIF Orientation.
    """
    head = bytes(image_bytes[:8])
    if head[:3] == _JPEG_SIG:
        return _decode_jpeg(image_bytes, handle_exif_orientation)
    if head == _PNG_SIG and cv2 is not None:
        return _decode_image_with_cv2(image_bytes, handle_exif_orientation)
    return _decode_image_with_pil(image_bytes, handle_exif_orientation)


def decode_image_with_auto_retry(prefetched_image_bytes: bytes, image_path: str, handle_exif_orientation: bool = False, retry_times: int = 2) -> np.ndarray:
    for i in range(retry_times):
        try:
            if prefetched_image_bytes is None:
                with open(image_path, 'rb') as f:
                    prefetched_image_bytes = f.read()
            image = decode_image(prefetched_image_bytes, handle_exif_orientation)
            return image
        except Exception as e:
            print(f'Failed to decode image {image_path}')
            if i == retry_times - 1:
                raise e
            time.sleep(0.1)
            print(f'Retry {i + 1}/{retry_times}')
            prefetched_image_bytes = None


def read_image_with_auto_retry(image_path: str, retry_count=3) -> np.ndarray:
    for index in range(retry_count):
        try:
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
            return decode_image(image_bytes)
        except (RuntimeError, FileNotFoundError, OSError) as e:
            if index + 1 == retry_count:
                raise RuntimeError(f"Failed to read image file {image_path}.\nException: {str(e)}")
            time.sleep(0.1)


def read_file_with_auto_retry(file_path: str, retry_count=3) -> bytes:
    for i in range(retry_count):
        try:
            with open(file_path, 'rb') as f:
                return f.read()
        except Exception as e:
            print(e)
            print('Retry {}/{}'.format(i+1, retry_count))
            time.sleep(0.1)
            if i == retry_count-1:
                raise e


# https://stackoverflow.com/questions/50134468/convert-boolean-numpy-array-to-pillow-image
def _img_frombytes(data):
    size = data.shape[::-1]
    databytes = np.packbits(data, axis=1)
    return Image.frombytes(mode='1', size=size, data=databytes)


def write_image(image: np.ndarray, image_path: str, jpeg_quality: int = 95):
    if image.dtype == np.bool_:
        image = _img_frombytes(image)
    else:
        image = Image.fromarray(image)
    if image_path.endswith('.jpg') or image_path.endswith('.jpeg'):
        with open(image_path, 'wb') as f:
            image.save(f, format='jpeg', quality=jpeg_quality)
    elif image_path.endswith('.png'):
        with open(image_path, 'wb') as f:
            image.save(f, format='png')
    else:
        raise ValueError(f"Unsupported image format: {image_path}")
