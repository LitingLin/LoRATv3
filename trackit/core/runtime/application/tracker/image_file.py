"""Image files as the frames of a video. They are decoded in the same way as the images of datasets
(trackit.miscellanies.image.io.decode_image), and rotated according to their EXIF orientation."""
import concurrent.futures
import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from trackit.miscellanies.image.io import decode_image
from trackit.miscellanies.natural_keys import natural_keys

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')


def read_image_file(path: str) -> np.ndarray:
    """a C-contiguous (H, W, 3) uint8 RGB array, in the image's display orientation"""
    with open(path, 'rb') as f:
        return decode_image(f.read(), handle_exif_orientation=True)


def list_image_files(folder: str, use_natural_keys: bool) -> List[str]:
    """the files in a folder with an extension in IMAGE_EXTENSIONS (upper or lower case), in the order of
    sort_by_file_name; subfolders are not searched, and names starting with a dot are skipped"""
    paths = [os.path.join(folder, name) for name in os.listdir(folder)
             if not name.startswith('.') and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS]
    return sort_by_file_name(paths, use_natural_keys)


def sort_by_file_name(paths: Iterable[str], use_natural_keys: bool) -> List[str]:
    """sorts paths by file name: with natural_keys as in Windows File Explorer (2.jpg before 10.jpg), otherwise
    character by character (10.jpg before 2.jpg)"""
    if use_natural_keys:
        return sorted(paths, key=lambda path: natural_keys(os.path.basename(path)))
    return sorted(paths, key=os.path.basename)


class ImageSequence:
    """Image files in the given order, with the same interface as VideoFile (video_file.py): read() gives the next frame
    (see read_image_file) with None as its presentation time, or None after the last frame. A thread decodes the next
    image while the caller works on the current one."""

    def __init__(self, paths: Sequence[str]):
        self.fps, self.frame_count, self.rotation = None, len(paths), None
        self._paths = iter(paths)
        self._decoder = concurrent.futures.ThreadPoolExecutor(1)
        self._next = self._decode_next()

    def read(self) -> Optional[Tuple[np.ndarray, None]]:
        if self._next is None:
            return None
        image, self._next = self._next.result(), self._decode_next()
        return image, None

    def __iter__(self):
        return iter(self.read, None)

    def close(self):
        self._decoder.shutdown(cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _decode_next(self) -> Optional[concurrent.futures.Future]:
        path = next(self._paths, None)
        return None if path is None else self._decoder.submit(read_image_file, path)
