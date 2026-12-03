from enum import Enum, auto
from dataclasses import dataclass
from typing import Sequence, Optional

class TupletSamplingMethod(Enum):
    interval = auto()


class TupletNegativeSamplingMethod(Enum):
    target_absent = auto()     # same track, a frame where the target is absent, cropped at its last visible box
    target_displaced = auto()  # same frame as a positive, a crop next to the target (target fully outside)
    other_object = auto()      # same image (single-image sequences), a crop centered on another object


@dataclass(frozen=True)
class SamplingResult_Element:
    dataset_index: int
    sequence_index: int
    track_id: int
    frame_index: int


@dataclass(frozen=True)
class TupletSamplingResult:
    z: Sequence[SamplingResult_Element]
    x: Sequence[SamplingResult_Element]
    is_positive: bool
    negative_type: Optional[TupletNegativeSamplingMethod] = None  # negatives only
    # per search frame: the frame whose box the search crop is centered on, when it is not the search frame's own
    # (target_absent: the target's last visible frame), else None
    x_anchor: Optional[Sequence[Optional[SamplingResult_Element]]] = None
