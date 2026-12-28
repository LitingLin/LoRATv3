"""Frames of a video file in display order and orientation, decoded with PyAV >= 17 (pip install av; earlier versions
convert BT.709 video with BT.601 coefficients). open_video opens a video file, images or a camera."""
import collections
import os
import threading
import weakref
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from trackit.data.source.camera.camera import Camera
from .image_file import ImageSequence, list_image_files

_HDR_TRANSFER_CHARACTERISTICS = {16: 'PQ', 18: 'HLG'}
_CV2_ROTATIONS = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
SOURCE_TYPES = ('video', 'image_folder', 'image_list', 'camera')


def open_video(source_type: str, paths: Sequence[str], use_natural_keys: bool):
    """Opens paths according to source_type:
    video: a video file, returns a VideoFile;
    image_folder: a folder of images, sorted by list_image_files, returns an ImageSequence;
    image_list: image files, in the given order, returns an ImageSequence;
    camera: a camera index, returns a Camera"""
    if source_type == 'image_list':
        return ImageSequence(paths)
    path, = paths
    if source_type == 'image_folder':
        return ImageSequence(list_image_files(path, use_natural_keys))
    if source_type == 'camera':
        return Camera(cv2.VideoCapture(int(path)))
    return VideoFile(path)


def describe_video(source_type: str, paths: Sequence[str], video, image: np.ndarray) -> str:
    """one line of text about a video from open_video: its name, the size of its first frame (image), fps, frame count
    and rotation, as far as they are known"""
    if source_type == 'image_list':
        name = f'{len(paths)} images'
    elif source_type == 'camera':
        name = f'camera {paths[0]}'
    else:
        name = os.path.basename(os.path.normpath(paths[0]))
    parts = [f'{name}: {image.shape[1]}x{image.shape[0]}']
    if video.fps:
        parts.append(f'{video.fps:.4g} fps')
    if video.frame_count:
        parts.append(('about ' if source_type == 'video' else '') + f'{video.frame_count} frames')
    if video.rotation:
        parts.append(f'rotated {video.rotation} degrees')
    return ', '.join(parts)


class VideoFile:
    """read() gives the next frame, a C-contiguous (H, W, 3) uint8 RGB array, with its presentation time in seconds
    (None when unknown), or None after the last frame; a for loop gives the same frames. Frames are rotated
    according to the display matrix of the file.

    A thread decodes up to prefetch frames ahead of read(); with prefetch 0, read() decodes each frame itself."""

    def __init__(self, path: str, prefetch: int = 1):
        decoder = _Decoder(path)
        self.fps, self.frame_count = decoder.fps, decoder.frame_count
        self.rotation = None  # counter-clockwise degrees, from the first frame
        self._source, self._stop = decoder, None
        if prefetch > 0:
            ahead = _DecodeAhead(decoder, prefetch)
            self._source, self._stop = ahead, weakref.finalize(self, ahead.close)  # also stops a dropped reader

    def read(self) -> Optional[Tuple[np.ndarray, Optional[float]]]:
        frame = self._source.read()
        if self.rotation is None and self._source.rotation is not None:  # the first frame
            self.rotation = self._source.rotation
            if self._source.hdr is not None:
                print(f'warning: {self._source.hdr} HDR video, frames are used without tone mapping')
        return frame

    def __iter__(self):
        return iter(self.read, None)

    def close(self):
        if self._stop is None:
            self._source.close()
            return
        stop = self._stop.detach()  # calling a finalizer does nothing once Python is exiting
        if stop is not None:
            stop[1]()  # the thread closes the decoder

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class _DecodeAhead:
    """decodes frames in a thread, up to size ahead of read(); rotation and hdr are the decoder's as of the frame that
    read() gave last"""

    def __init__(self, decoder: '_Decoder', size: int):
        self.rotation = self.hdr = None
        self._items = collections.deque()  # (decoder.read() result or error, rotation, hdr)
        self._size = size
        self._condition = threading.Condition()
        self._stopped = self._finished = False
        self._thread = threading.Thread(target=self._decode, args=(decoder,), daemon=True)
        self._thread.start()

    def read(self) -> Optional[Tuple[np.ndarray, Optional[float]]]:
        with self._condition:
            while not self._items and not self._finished:
                self._condition.wait()
            if not self._items:
                return None
            item, self.rotation, self.hdr = self._items[0]
            if item is not None:  # the end stays for every later read()
                self._items.popleft()
                self._condition.notify_all()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        with self._condition:
            self._stopped = True
            self._items.clear()
            self._condition.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=1)  # a stalled input (a pipe): the thread closes the file later

    def _decode(self, decoder: '_Decoder'):
        try:
            while True:
                with self._condition:
                    while len(self._items) >= self._size and not self._stopped:
                        self._condition.wait(1)  # the GC can run close() on this thread right before it waits
                    if self._stopped:
                        return
                try:
                    item = decoder.read()
                except Exception as error:  # raised by the read() that takes it
                    item = error
                with self._condition:
                    if self._stopped:
                        return
                    self._items.append((item, decoder.rotation, decoder.hdr))
                    self._condition.notify_all()
                if item is None or isinstance(item, Exception):
                    return
        finally:
            decoder.close()
            with self._condition:
                self._finished = True
                self._condition.notify_all()


class _Decoder:
    def __init__(self, path: str):
        import av
        self._container = av.open(path)
        cover = av.stream.Disposition.attached_pic  # a picture attached to the file is not its video
        self._stream = [stream for stream in self._container.streams.video if not stream.disposition & cover][0]
        self._stream.codec_context.thread_type = 'AUTO'
        self.fps = float(self._stream.average_rate) if self._stream.average_rate else None
        self.frame_count = self._stream.frames or self._estimate_frame_count()  # may be off for some containers
        self.rotation = self.hdr = None  # set by the first frame
        self._frames = self._container.decode(self._stream)

    def read(self) -> Optional[Tuple[np.ndarray, Optional[float]]]:
        try:
            frame = next(self._frames)
        except StopIteration:
            return None
        if self.rotation is None:
            self.hdr = _HDR_TRANSFER_CHARACTERISTICS.get(int(frame.color_trc))
            self.rotation = round(frame.rotation) % 360
        image = frame.to_ndarray(format='rgb24')
        if self.rotation:
            image = cv2.rotate(image, _CV2_ROTATIONS[self.rotation])
        return np.ascontiguousarray(image), frame.time

    def close(self):
        try:  # finish the frames in flight first: freeing busy decoding threads can hang once PyAV logging is on
            for _ in self._stream.codec_context.decode(None):
                pass
        except Exception:  # e.g. a damaged stream
            pass
        finally:
            self._container.close()

    def _estimate_frame_count(self) -> Optional[int]:
        if self.fps is None:
            return None
        if self._stream.duration is not None and self._stream.time_base is not None:
            seconds = float(self._stream.duration * self._stream.time_base)
        elif self._container.duration is not None:
            seconds = self._container.duration / 1e6
        else:
            return None
        return round(seconds * self.fps)
