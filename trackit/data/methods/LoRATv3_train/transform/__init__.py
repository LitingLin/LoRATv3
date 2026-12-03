import numpy as np
from typing import Any, Protocol

from .._types import TrainingTuplet


class TrackerTrain_DataTransform(Protocol):
    def __call__(self, training_tuplet: TrainingTuplet, rng_engine: np.random.Generator) -> Any:
        ...
