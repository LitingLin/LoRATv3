"""Frames given one at a time (trackit/core/runtime/application/tracker): begin_sequence() with frame 0 and the
target's box, add_frame() for each later frame, end_sequence(). A sequence has one track, object id 0, whose box is on
frame 0."""
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
import torch

from trackit.data.source import (TrackingDataset, TrackingDataset_Sequence, TrackingDataset_Track,
                                 TrackingDataset_FrameInTrack, TrackingDataset_RawFrame)


@dataclass
class _Sequence:
    box: np.ndarray
    frames: Dict[int, torch.Tensor]  # the frames not read yet
    length: int = 1
    ended: bool = False


_ENDED_SEQUENCE = _Sequence(np.full(4, float('nan')), {}, 0, True)


class LiveTrackingDataset(TrackingDataset):
    """A frame is handed over once (track[k]) and kept as given until then; the frames not read when a sequence ends
    are dropped. Only the last sequence is kept: the ones before it have ended."""
    live_fed = True

    def __init__(self):
        self._sequence: Optional[_Sequence] = None
        self._number_of_sequences = 0
        self._closed = False

    def begin_sequence(self, frame: torch.Tensor, box: np.ndarray) -> None:
        """frame: (3, H, W) uint8 RGB tensor, on any device; box: (4,) float64 [x1, y1, x2, y2]"""
        self._sequence = _Sequence(box, {0: frame})
        self._number_of_sequences += 1

    def add_frame(self, frame: torch.Tensor) -> None:
        self._sequence.frames[self._sequence.length] = frame
        self._sequence.length += 1

    def end_sequence(self) -> None:
        self._sequence.ended = True
        self._sequence.frames.clear()

    def close(self) -> None:
        self._closed = True

    def is_closed(self) -> bool:
        return self._closed

    def is_sequence_ended(self, index: int) -> bool:
        return index < self._number_of_sequences - 1 or self._sequence.ended

    def get_name(self) -> str:
        return 'live'

    def get_full_name(self) -> str:
        return 'live'

    def get_data_split(self) -> Optional[Tuple[str, ...]]:
        return None

    def __len__(self) -> int:
        return self._number_of_sequences

    def __getitem__(self, index: int) -> TrackingDataset_Sequence:
        if not 0 <= index < self._number_of_sequences:
            raise IndexError(index)
        return _LiveSequence(index, self._sequence if index == self._number_of_sequences - 1 else _ENDED_SEQUENCE)

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        return None


class _LiveSequence(TrackingDataset_Sequence):
    def __init__(self, index: int, sequence: _Sequence):
        self._index = index
        self._sequence = sequence

    def get_name(self) -> str:
        return str(self._index)

    def get_fps(self) -> Optional[float]:
        return None

    def get_number_of_tracks(self) -> int:
        return 1

    def __len__(self) -> int:
        return self._sequence.length

    def get_track_by_index(self, index: int) -> TrackingDataset_Track:
        return _LiveTrack(self._index, self._sequence)

    def get_track_by_id(self, id_: int) -> TrackingDataset_Track:
        return _LiveTrack(self._index, self._sequence)

    def get_all_object_id(self) -> Tuple[int, ...]:
        return 0,


class _LiveTrack(TrackingDataset_Track):
    def __init__(self, index: int, sequence: _Sequence):
        self._index = index
        self._sequence = sequence

    def get_name(self) -> str:
        return str(self._index)

    def get_object_id(self) -> int:
        return 0

    def get_category_id(self) -> Optional[int]:
        return None

    def __len__(self) -> int:
        return self._sequence.length

    def __getitem__(self, index: int) -> TrackingDataset_FrameInTrack:
        box = self._sequence.box if index == 0 else None
        return _LiveFrame(index, box, self._sequence.frames.pop(index))


class _LiveFrame(TrackingDataset_FrameInTrack):
    def __init__(self, index: int, box: Optional[np.ndarray], frame: torch.Tensor):
        self._index = index
        self._box = box
        self._frame = frame

    def get_frame_index(self) -> int:
        return self._index

    def get_frame_index_in_sequence(self) -> int:
        return self._index

    def get_object_id(self) -> int:
        return 0

    def get_category_id(self) -> Optional[int]:
        return None

    def get_existence_flag(self) -> bool:
        return self._box is not None

    def get_bounding_box(self) -> np.ndarray:
        return self._box.copy() if self._box is not None else np.full(4, float('nan'), dtype=np.float64)

    def get_frame_size(self) -> np.ndarray:
        return np.array((self._frame.shape[2], self._frame.shape[1]))

    def get_frame(self) -> TrackingDataset_RawFrame:
        return _LiveRawFrame(self._frame)


class _LiveRawFrame(TrackingDataset_RawFrame):
    def __init__(self, frame: torch.Tensor):
        self._frame = frame

    def get(self) -> np.ndarray:
        return self._frame.permute(1, 2, 0).cpu().numpy()

    def get_tensor(self) -> torch.Tensor:
        return self._frame
