from typing import Sequence, Union
from trackit.data.source import TrackingDataset, IterableTrackingDataset
from trackit.core.runtime.build_context import BuildContext


def build_per_frame_sampler(datasets: Sequence[Union[TrackingDataset, IterableTrackingDataset]], sampler_config: dict,
                            max_batch_size: int, number_of_workers: int, build_context: BuildContext):
    iterable = sampler_config['type'] in ('iterable_scheduling', 'live')  # live: its name in the config of a Tracker
    assert all(isinstance(dataset, IterableTrackingDataset if iterable else TrackingDataset) for dataset in datasets), \
        'use the sampler iterable_scheduling for a video file or a camera, and the other samplers for datasets and ' \
        'image files'
    if iterable:
        from .iterable_eval_task_scheduling.builder import build_iterable_tracker_evaluation_task_scheduler
        return build_iterable_tracker_evaluation_task_scheduler(datasets, sampler_config, number_of_workers,
                                                                build_context)
    elif sampler_config['type'] == 'distributed_dynamic_scheduling':
        from .distributed_dynamic_eval_task_scheduling.builder import build_distributed_tracker_evaluation_task_dynamic_scheduler
        return build_distributed_tracker_evaluation_task_dynamic_scheduler(datasets, sampler_config, max_batch_size,
                                                                           number_of_workers, build_context)
    elif sampler_config['type'] == 'standalone_scheduling':
        from .standalone_eval_task_scheduling.builder import build_standalone_tracker_evaluation_task_scheduler
        return build_standalone_tracker_evaluation_task_scheduler(datasets, sampler_config, max_batch_size,
                                                                  number_of_workers, build_context)
    else:
        raise NotImplementedError('Unknown per-frame sampler type: {}'.format(sampler_config['type']))
