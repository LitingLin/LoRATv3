import numpy as np
from typing import Sequence
from trackit.data.sampling.per_sequence import RandomAccessiblePerSequenceSampler
from trackit.data.source import TrackingDataset
from trackit.miscellanies.printing import pretty_format
from .worker import TrainingTupletSampler
from ._types import TupletSamplingMethod, TupletNegativeSamplingMethod


def build_training_tuplet_sampler(datasets: Sequence[TrackingDataset], datasets_sampling_weight: np.ndarray,
                                  sequence_picker: RandomAccessiblePerSequenceSampler,
                                  tuplet_sampling_config: dict):
    print('training tuplet sampling:\n' + pretty_format(tuplet_sampling_config))
    # positive training tuplet sampling
    positive_sample_config = tuplet_sampling_config['positive_sample']
    sampling_method = TupletSamplingMethod[positive_sample_config['sample_mode']]
    sampling_frame_range = positive_sample_config['max_gaps']
    if 'auto_extend' in positive_sample_config:
        sampling_frame_range_auto_extend_step = positive_sample_config['auto_extend']['step']
        sampling_frame_range_auto_extend_max_retry_count = positive_sample_config['auto_extend']['max_retry_count']
    else:
        sampling_frame_range_auto_extend_step = 0
        sampling_frame_range_auto_extend_max_retry_count = 0
    positive_sample_weight = positive_sample_config.get('weight', 1.0)

    # negative training tuplet sampling
    negative_sample_weight = 0
    negative_sample_methods = []
    negative_sample_methods_weight = None
    if 'negative_sample' in tuplet_sampling_config:
        negative_sample_weight = tuplet_sampling_config['negative_sample']['weight']

        negative_sample_methods_weight = []

        for negative_sample_generation_rule in tuplet_sampling_config['negative_sample']['methods']:
            assert set(negative_sample_generation_rule.keys()) <= {'type', 'weight'}, \
                f'negative_sample.methods: unknown keys in {negative_sample_generation_rule}'
            negative_sample_methods.append(TupletNegativeSamplingMethod[negative_sample_generation_rule['type']])
            negative_sample_methods_weight.append(negative_sample_generation_rule['weight'])
        assert positive_sample_config['num_search_frames'] == 1, 'negative samples need num_search_frames == 1'

        negative_sample_methods_weight = np.array(negative_sample_methods_weight, dtype=np.float64)
        negative_sample_methods_weight /= negative_sample_methods_weight.sum()

    negative_sample_weight = negative_sample_weight / (positive_sample_weight + negative_sample_weight)

    return TrainingTupletSampler(datasets, datasets_sampling_weight, sequence_picker,
                                 sampling_frame_range=sampling_frame_range,
                                 sampling_method=sampling_method,
                                 sampling_frame_range_auto_extend_step=sampling_frame_range_auto_extend_step,
                                 sampling_frame_range_auto_extend_max_retry_count=sampling_frame_range_auto_extend_max_retry_count,
                                 negative_sample_weight=negative_sample_weight,
                                 negative_sample_generation_methods=negative_sample_methods,
                                 negative_sample_generation_method_weights=negative_sample_methods_weight,
                                 num_template_frames=tuplet_sampling_config['positive_sample']['num_template_frames'],
                                 num_search_frames=tuplet_sampling_config['positive_sample']['num_search_frames'],
                                 max_sample_interval=tuplet_sampling_config['positive_sample']['MAX_SAMPLE_INTERVAL'])