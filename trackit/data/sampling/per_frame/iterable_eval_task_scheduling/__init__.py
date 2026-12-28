from typing import Iterator, NamedTuple, Optional

from trackit.data.protocol import SequenceInfo
from trackit.data.source import IterableTrackingDataset, TrackingDataset_Frame


class IterableEvaluationTask(NamedTuple):
    task_index: int
    track_id: int
    do_task_creation: Optional[SequenceInfo]
    do_init_frame: Optional[TrackingDataset_Frame]
    do_track_frame: Optional[TrackingDataset_Frame]
    do_task_finalization: bool


class IterableTrackerEvaluationTaskScheduler:
    """Schedules the evaluation of a source that is read forward, one task at a time. It reads the source itself, in one
    process, so the tasks contain their frames. The target of a sequence is the object in its first frame. The first
    step of a sequence creates the task, initializes on frame 0 and tracks frame 1. Each later step tracks one frame.
    The last step only finalizes the task, because the end of a sequence is not known before reading past its last
    frame."""
    def __init__(self, dataset: IterableTrackingDataset):
        self._dataset = dataset

    def __iter__(self) -> Iterator[IterableEvaluationTask]:
        dataset = self._dataset
        for index, sequence in enumerate(dataset):
            frames = iter(sequence)
            init_frame, frame = next(frames, None), next(frames, None)
            assert frame is not None, f'{sequence.get_name()}: tracking takes at least 2 frames'
            track_id, = init_frame.get_all_object_id()
            sequence_info = SequenceInfo(dataset.get_name(), dataset.get_data_split(), dataset.get_full_name(),
                                         sequence.get_name(), None, sequence.get_fps())
            yield IterableEvaluationTask(index, track_id, sequence_info, init_frame, frame, False)
            for frame in frames:
                yield IterableEvaluationTask(index, track_id, None, None, frame, False)
            yield IterableEvaluationTask(index, track_id, None, None, None, True)
