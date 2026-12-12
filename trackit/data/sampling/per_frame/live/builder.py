from typing import Sequence
from trackit.data.source import TrackingDataset
from trackit.core.runtime.build_context import BuildContext
from . import LiveEvaluationTaskScheduler


def build_live_evaluation_task_scheduler(datasets: Sequence[TrackingDataset], sampler_config: dict,
                                         build_context: BuildContext):
    assert sampler_config['type'] == 'live'
    build_context.variables['batch_size'] = 1
    build_context.variables['number_of_evaluation_tasks'] = None
    build_context.variables['number_of_evaluation_frames'] = None
    build_context.variables['live_source'] = datasets[0]
    return LiveEvaluationTaskScheduler(datasets[0])
