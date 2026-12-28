"""The frame class of the data sources that are read forward (trackit/data/source/file, camera, live)"""
from typing import Optional, Tuple

import numpy as np
import torch

from . import TrackingDataset_Frame, TrackingDataset_Object, TrackingDataset_RawFrame


class ImageFrame(TrackingDataset_Frame):
    """index: the frame index in the sequence; image: (3, H, W) uint8 RGB tensor, on any device; box: the target's box
    (object id 0), [x1, y1, x2, y2], or None if the frame has none"""
    def __init__(self, index: int, image: torch.Tensor, box: Optional[np.ndarray] = None):
        self._index = index
        self._image = image
        self._objects = () if box is None else (_Object(box),)

    def get_frame_index(self) -> int:
        return self._index

    def get_frame_size(self) -> np.ndarray:
        return np.array((self._image.shape[2], self._image.shape[1]))

    def get_frame(self) -> TrackingDataset_RawFrame:
        return _RawFrame(self._image)

    def get_number_of_objects(self) -> int:
        return len(self._objects)

    def get_all_object_id(self) -> Tuple[int, ...]:
        return tuple(range(len(self._objects)))

    def get_object_by_index(self, index: int) -> TrackingDataset_Object:
        return self._objects[index]

    def get_object_by_id(self, id_: int) -> TrackingDataset_Object:
        return self._objects[id_]


class _RawFrame(TrackingDataset_RawFrame):
    def __init__(self, image: torch.Tensor):
        self._image = image

    def get(self) -> np.ndarray:
        return self._image.permute(1, 2, 0).cpu().numpy()

    def get_tensor(self) -> torch.Tensor:
        return self._image


class _Object(TrackingDataset_Object):
    def __init__(self, box: np.ndarray):
        self._box = box

    def get_object_id(self) -> int:
        return 0

    def get_category_id(self) -> Optional[int]:
        return None

    def get_bounding_box(self) -> np.ndarray:
        return self._box.copy()

    def get_existence_flag(self) -> bool:
        return True
