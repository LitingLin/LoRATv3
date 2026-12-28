"""A camera as a data source with one sequence. The sequence has one target (object id 0), and its box is given on frame
0. See DATASET.md for a config."""
import itertools
from typing import Iterator, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from trackit.data.source import IterableTrackingDataset, IterableTrackingDataset_Sequence, TrackingDataset_Frame
from trackit.data.source.image_frame import ImageFrame
from .camera import Camera


class CameraTrackingDataset(IterableTrackingDataset):
    """camera_index: see cv2.VideoCapture; box: the target's box in frame 0, [x1, y1, x2, y2]. The sequence ends after
    number_of_frames frames. Each step waits for a new frame and takes the newest one, frames in between are skipped.
    The camera is open while an evaluation reads the sequence."""
    live_fed = True

    def __init__(self, camera_index: int, number_of_frames: int, box: Sequence[float]):
        self._camera_index = camera_index
        self._length = number_of_frames
        self._box = np.array(box, dtype=np.float64)

    def get_name(self) -> str:
        return 'camera'

    def get_full_name(self) -> str:
        return 'camera'

    def get_data_split(self) -> Optional[Tuple[str, ...]]:
        return None

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        return None

    def __iter__(self) -> Iterator[IterableTrackingDataset_Sequence]:
        with Camera(cv2.VideoCapture(self._camera_index)) as camera:
            yield _CameraSequence(f'camera_{self._camera_index}', camera, self._length, self._box)


class _CameraSequence(IterableTrackingDataset_Sequence):
    def __init__(self, name: str, camera: Camera, length: int, box: np.ndarray):
        self._name = name
        self._camera = camera
        self._length = length
        self._box = box

    def get_name(self) -> str:
        return self._name

    def get_fps(self) -> Optional[float]:
        return None

    def __iter__(self) -> Iterator[TrackingDataset_Frame]:
        for index, (image, _) in enumerate(itertools.islice(self._camera, self._length)):
            yield ImageFrame(index, torch.from_numpy(image).permute(2, 0, 1), self._box if index == 0 else None)
