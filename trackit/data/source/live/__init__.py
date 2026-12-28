"""Frames that the caller gives one at a time (trackit/core/runtime/application/tracker)"""
import collections
from typing import Iterator, Optional, Tuple

import numpy as np
import torch

from trackit.data.source import IterableTrackingDataset, IterableTrackingDataset_Sequence, TrackingDataset_Frame
from trackit.data.source.image_frame import ImageFrame


class LiveTrackingDataset(IterableTrackingDataset):
    """Call begin_sequence(), add_frame() for each frame, and end_sequence(). A frame must be added before the step that
    reads it, and a sequence must begin before the step that reads its first frame. Frames are not copied."""
    live_fed = True

    def __init__(self):
        self._sequences = collections.deque()  # not read yet
        self._open_sequence: Optional[_LiveSequence] = None
        self._number_of_sequences = 0

    def begin_sequence(self) -> None:
        self._open_sequence = _LiveSequence(str(self._number_of_sequences))
        self._number_of_sequences += 1
        self._sequences.append(self._open_sequence)

    def add_frame(self, image: torch.Tensor, box: Optional[np.ndarray] = None) -> None:
        """image, box: see ImageFrame"""
        self._open_sequence.add_frame(image, box)

    def end_sequence(self) -> None:
        self._open_sequence.end()
        self._open_sequence = None

    def get_name(self) -> str:
        return 'live'

    def get_full_name(self) -> str:
        return 'live'

    def get_data_split(self) -> Optional[Tuple[str, ...]]:
        return None

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        return None

    def __iter__(self) -> Iterator[IterableTrackingDataset_Sequence]:
        while True:
            yield self._sequences.popleft()


class _LiveSequence(IterableTrackingDataset_Sequence):
    def __init__(self, name: str):
        self._name = name
        self._frames = collections.deque()  # not read yet
        self._length = 0
        self._ended = False

    def add_frame(self, image: torch.Tensor, box: Optional[np.ndarray]) -> None:
        self._frames.append(ImageFrame(self._length, image, box))
        self._length += 1

    def end(self) -> None:
        self._ended = True

    def get_name(self) -> str:
        return self._name

    def get_fps(self) -> Optional[float]:
        return None

    def __iter__(self) -> Iterator[TrackingDataset_Frame]:
        while self._frames or not self._ended:
            yield self._frames.popleft()
