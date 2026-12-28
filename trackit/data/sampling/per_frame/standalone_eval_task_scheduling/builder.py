from typing import Sequence

from tabulate import tabulate

from trackit.core.runtime.build_context import BuildContext
from trackit.data.source import TrackingDataset
from trackit.miscellanies.torch.distributed import get_world_size
from ..distributed_dynamic_eval_task_scheduling.builder import \
    _get_dataset_repeat_times, _build_eval_task_context_variable, _print_summary_stat, adjust_max_batch_size
from ..distributed_dynamic_eval_task_scheduling.distributed_evaluation_task_scheduler import \
    DistributedTrackerEvaluationTaskDynamicScheduler, SequenceOrder
from . import StandaloneEvaluationTaskScheduler


def build_standalone_tracker_evaluation_task_scheduler(datasets: Sequence[TrackingDataset], sampler_config: dict,
                                                       max_batch_size: int, number_of_workers: int,
                                                       build_context: BuildContext):
    """same tasks and build context variables as distributed_dynamic_scheduling, for a run with one rank"""
    assert sampler_config['type'] == 'standalone_scheduling'
    assert get_world_size() == 1, 'standalone_scheduling supports only one rank'

    repeat_times = _get_dataset_repeat_times(sampler_config.get('repeat_times', None), datasets)
    print('standalone evaluation task scheduler:\n' +
          tabulate(((dataset.get_full_name(), len(dataset), repeat_time)
                    for dataset, repeat_time in zip(datasets, repeat_times)),
                   headers=('dataset', 'num_sequence', 'repeat_times')))

    order = SequenceOrder.random if sampler_config['shuffle'] else SequenceOrder.sequential
    scheduler = DistributedTrackerEvaluationTaskDynamicScheduler(datasets, repeat_times, 1, order, build_context.seed)

    max_batch_size = adjust_max_batch_size(scheduler.get_number_of_tasks(), max_batch_size, 1, number_of_workers)
    build_context.variables['batch_size'] = max_batch_size
    build_context.variables['number_of_evaluation_tasks'] = scheduler.get_number_of_tasks()
    build_context.variables['evaluation_task_desc'] = _build_eval_task_context_variable(datasets, repeat_times)
    build_context.variables['number_of_evaluation_frames'] = scheduler.get_number_of_frames()

    _print_summary_stat(scheduler.get_number_of_tasks(), scheduler.get_number_of_frames(), max_batch_size)

    return StandaloneEvaluationTaskScheduler(scheduler, max_batch_size)
