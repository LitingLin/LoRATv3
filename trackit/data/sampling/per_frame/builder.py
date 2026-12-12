from typing import Sequence
from trackit.data.source import TrackingDataset
from trackit.core.runtime.build_context import BuildContext


def build_per_frame_sampler(datasets: Sequence[TrackingDataset], sampler_config: dict, max_batch_size: int,
                            number_of_workers: int, build_context: BuildContext):
    if sampler_config['type'] == 'distributed_dynamic_scheduling':
        from .distributed_dynamic_eval_task_scheduling.builder import build_distributed_tracker_evaluation_task_dynamic_scheduler
        return build_distributed_tracker_evaluation_task_dynamic_scheduler(datasets, sampler_config, max_batch_size,
                                                                           number_of_workers, build_context)
    elif sampler_config['type'] == 'live':
        from .live.builder import build_live_evaluation_task_scheduler
        return build_live_evaluation_task_scheduler(datasets, sampler_config, build_context)
    else:
        raise NotImplementedError('Unknown per-frame sampler type: {}'.format(sampler_config['type']))
