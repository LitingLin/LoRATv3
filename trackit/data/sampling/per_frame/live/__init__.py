from typing import Optional, Tuple

from trackit.data.source.live import LiveTrackingDataset
from ..distributed_dynamic_eval_task_scheduling.distributed_evaluation_task_scheduler import EvaluationTask


class LiveEvaluationTaskScheduler:
    """One step per call, in the order the frames came: the first step of a sequence creates its task, initializes on
    frame 0 and tracks frame 1; each later step tracks one frame; a tracked sequence that has ended gets a step that
    only finalizes its task. Returns None once the source is closed and every sequence is done."""
    def __init__(self, source: LiveTrackingDataset):
        self._source = source
        self._sequence_index = 0
        self._next_frame_index = 1

    def get_next_batch(self, rank_id: int, rank_iteration: int) -> Optional[Tuple[EvaluationTask, ...]]:
        while self._sequence_index < len(self._source):
            index = self._sequence_index
            if self._source.is_sequence_ended(index):
                tracked = self._next_frame_index > 1
                self._sequence_index += 1
                self._next_frame_index = 1
                if tracked:
                    return EvaluationTask(index, 0, index, 0, False, None, None, True),
                continue
            if self._next_frame_index < len(self._source[index]):
                frame_index = self._next_frame_index
                self._next_frame_index += 1
                first = frame_index == 1
                return EvaluationTask(index, 0, index, 0, first, 0 if first else None, frame_index, False),
            break
        if self._source.is_closed():
            return None
        raise RuntimeError('live data source: no frame to track')
