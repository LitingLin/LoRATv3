import threading
from typing import Optional, Tuple

import cv2
import numpy as np


class Camera:
    """Reads a cv2.VideoCapture in a thread and keeps only the newest frame. The interface is the same as VideoFile's
    (trackit/data/source/file/video_file.py): read() waits for a new frame and gives the newest one, with None as its
    presentation time. There is no last frame."""

    def __init__(self, capture: cv2.VideoCapture):
        self.fps = self.frame_count = self.rotation = None
        self._capture = capture
        self._condition = threading.Condition()
        self._newest = None  # (rgb, index)
        self._error = None
        self._closing = False
        self._last_read = -1  # the index of the frame that read() gave last
        self._thread = threading.Thread(target=self._grab, daemon=True)
        self._thread.start()

    def read(self) -> Tuple[np.ndarray, None]:
        rgb, self._last_read = self.newest(self._last_read, timeout=None)
        return rgb, None

    def __iter__(self):
        return iter(self.read, None)

    def newest(self, after: int, timeout: Optional[float]):
        """the newest frame, (rgb, index), once its index is above after; None if none comes within timeout seconds"""
        with self._condition:
            if not self._condition.wait_for(
                    lambda: self._error is not None or self._newest is not None and self._newest[1] > after, timeout):
                return None
            if self._error is not None:
                raise self._error
            return self._newest

    def close(self):
        self._closing = True
        self._thread.join()
        self._capture.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _grab(self):
        index = failures = 0
        try:
            while not self._closing:
                ok, bgr = self._capture.read()
                if not ok:
                    failures += 1
                    if failures == 30:
                        raise RuntimeError('the camera stopped delivering frames')
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self._condition:
                    self._newest = (rgb, index)
                    self._condition.notify()
                index, failures = index + 1, 0
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify()
