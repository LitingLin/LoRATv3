import numpy as np
from dataclasses import dataclass
from typing import Callable, Sequence, Optional
from trackit.data.source import TrackingDataset_Sequence, TrackingDataset_Track, TrackingDataset_FrameInTrack
from .training_tuplet_sampling._types import TupletNegativeSamplingMethod


@dataclass(frozen=True)
class SOTFrameInfo:
    image: Callable[[], np.ndarray]
    object_bbox: np.ndarray
    object_exists: bool
    sequence: TrackingDataset_Sequence
    track: TrackingDataset_Track
    frame: TrackingDataset_FrameInTrack


@dataclass(frozen=True)
class TrainingTuplet:
    is_positive: bool
    template: Sequence[SOTFrameInfo]
    search: Sequence[SOTFrameInfo]
    negative_type: Optional[TupletNegativeSamplingMethod] = None
    search_anchor: Optional[Sequence[Optional[SOTFrameInfo]]] = None  # see TupletSamplingResult.x_anchor
