import numpy as np
from .. import TrackingDataset_RawFrame

from trackit.miscellanies.image.io import decode_image, decode_image_with_auto_retry


class ImageDcoder(TrackingDataset_RawFrame):
    """Raw frame backed by an image file on disk (memory-mapped datasets)."""
    def __init__(self, frame):
        self._frame = frame
        self._raw_bytes = None

    def prefetch(self):
        if self._raw_bytes is not None:
            return
        file_path = self._frame.get_image_path()
        try:
            with open(file_path, 'rb') as f:
                self._raw_bytes = f.read()
        except OSError:
            print(f"Prefetch: Failed to read file {file_path}.")

    def get(self) -> np.ndarray:
        return decode_image_with_auto_retry(self._raw_bytes, self._frame.get_image_path())

    def get_raw_bytes(self) -> bytes:
        if self._raw_bytes is None:
            self.prefetch()
        return self._raw_bytes


class PackedDatasetImageDecoder(TrackingDataset_RawFrame):
    """Raw frame of a packed dataset (.meta + .blob). The encoded image is read with frame.get_image_bytes():
    one pread of the whole file out of the blob file, no GIL held while the kernel reads (see BlobStore.get). That beats decoding
    from the zero-copy view of the mapping (frame.get_image_bytes_view()) even when the pages are cached: the
    view has to be faulted into this process page by page, the pread is one copy. After prefetch() the object
    carries only the bytes and pickles cheaply between processes."""
    def __init__(self, frame):
        self._frame = frame
        self._raw_bytes = None

    def prefetch(self):
        if self._raw_bytes is None:
            self._raw_bytes = self._frame.get_image_bytes()
            self._frame = None

    def get(self) -> np.ndarray:
        if self._raw_bytes is None:
            return decode_image(self._frame.get_image_bytes())
        return decode_image(self._raw_bytes)

    def get_raw_bytes(self) -> bytes:
        if self._raw_bytes is None:
            return self._frame.get_image_bytes()
        return self._raw_bytes
