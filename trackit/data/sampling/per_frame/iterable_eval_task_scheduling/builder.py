from typing import Sequence

from trackit.core.runtime.build_context import BuildContext
from trackit.data.source import IterableTrackingDataset
from trackit.miscellanies.torch.distributed import get_world_size
from . import IterableTrackerEvaluationTaskScheduler


def build_iterable_tracker_evaluation_task_scheduler(datasets: Sequence[IterableTrackingDataset], sampler_config: dict,
                                                     number_of_workers: int, build_context: BuildContext):
    assert sampler_config['type'] in ('iterable_scheduling', 'live')
    dataset, = datasets
    assert number_of_workers == 1, 'iterable_scheduling reads its source in one process, set num_workers to 0 or 1'
    if sampler_config['type'] == 'iterable_scheduling':  # live: every rank can have a Tracker of its own
        assert get_world_size() == 1, 'iterable_scheduling supports only one rank'
    build_context.variables['batch_size'] = 1
    build_context.variables['number_of_evaluation_tasks'] = None
    build_context.variables['number_of_evaluation_frames'] = None
    if dataset.live_fed:
        build_context.variables['live_source'] = dataset
    return IterableTrackerEvaluationTaskScheduler(dataset)
