from typing import Sequence, Optional
import numpy as np
from trackit.data.source import TrackingDataset
from trackit.data.sampling.per_sequence import RandomAccessiblePerSequenceSampler

from ._algos import get_random_positive_training_tuplet_from_track, _get_random_track, \
    _absent_frames_in_search_window, _last_visible_frame
from ._types import TupletSamplingMethod, TupletNegativeSamplingMethod, TupletSamplingResult, SamplingResult_Element


class TrainingTupletSampler:
    def __init__(self, datasets: Sequence[TrackingDataset],
                 dataset_weights: np.ndarray,
                 sequence_picker: Optional[RandomAccessiblePerSequenceSampler],
                 sampling_frame_range: int,
                 sampling_method: TupletSamplingMethod,
                 sampling_frame_range_auto_extend_step: int,
                 sampling_frame_range_auto_extend_max_retry_count: int,
                 negative_sample_weight: float,
                 negative_sample_generation_methods: Sequence[TupletNegativeSamplingMethod],
                 negative_sample_generation_method_weights: Optional[np.ndarray],
                 num_template_frames: int,
                 num_search_frames: int,
                 max_sample_interval: int):
        self.datasets = datasets

        dataset_weights = np.array(dataset_weights, dtype=np.float64)
        dataset_weights /= dataset_weights.sum()
        self.dataset_weights = dataset_weights

        self.sequence_picker = sequence_picker
        self.sampling_frame_range = sampling_frame_range
        self.sampling_method = sampling_method
        self.sampling_frame_range_auto_extend_step = sampling_frame_range_auto_extend_step
        self.sampling_frame_range_auto_extend_max_retry_count = sampling_frame_range_auto_extend_max_retry_count
        self.negative_sample_weight = negative_sample_weight
        self.negative_sample_generation_methods = negative_sample_generation_methods
        self.negative_sample_generation_method_weights = negative_sample_generation_method_weights
        self.max_sample_interval = max_sample_interval
        self.num_template_frames = num_template_frames
        self.num_search_frames = num_search_frames

    def __call__(self, index: Optional[int], rng_engine: np.random.Generator,
                 is_positive: Optional[bool] = None) -> TupletSamplingResult:
        """is_positive: None draws positive / negative with the configured weights; given (the redraw after a sample
        the transform could not crop), the sample keeps that class, so the realized negative share is the configured
        one (no effect without negative samples)"""
        if index is not None:
            assert self.sequence_picker is not None, 'Sequence picker is required for indexed sampling'
            dataset_index, sequence_index = self.sequence_picker[index]
            dataset = self.datasets[dataset_index]
            sequence = dataset[sequence_index]
        else:
            dataset_index = rng_engine.choice(np.arange(len(self.datasets)), p=self.dataset_weights)
            dataset = self.datasets[dataset_index]
            sequence_index = rng_engine.integers(0, len(dataset))
            sequence = dataset[sequence_index]

        if self.negative_sample_weight > 0:
            # every draw of a negative sample comes from a child generator: rng_engine makes the same draws as without
            # negatives, so a positive sample is exactly the sample the job gives without negatives (spawn() does not
            # advance rng_engine)
            negative_rng = rng_engine.spawn(1)[0]
            coin = negative_rng.random() > self.negative_sample_weight
            is_positive = coin if is_positive is None else is_positive
        else:
            is_positive = True
        track = _get_random_track(sequence, rng_engine) # 以SOTTrack为单位获取帧
        # negatives too: the templates of a negative are the ones its positive would have
        template_indices, search_indices = get_random_positive_training_tuplet_from_track(
            track, self.sampling_frame_range, self.sampling_method, rng_engine,
            self.sampling_frame_range_auto_extend_step,
            self.sampling_frame_range_auto_extend_max_retry_count,
            self.num_template_frames, self.num_search_frames, self.max_sample_interval
        )
        z = [SamplingResult_Element(dataset_index, sequence_index, track.get_object_id(), frame_indices) for frame_indices in template_indices]
        x = [SamplingResult_Element(dataset_index, sequence_index, track.get_object_id(), frame_indices) for frame_indices in search_indices]
        if is_positive:
            return TupletSamplingResult(z, x, True)
        return self._negative(dataset_index, sequence_index, sequence, track, z, x, template_indices, search_indices[0],
                              negative_rng)

    def _negative(self, dataset_index: int, sequence_index: int, sequence, track, z, x, template_indices,
                  search_index: int, rng: np.random.Generator) -> TupletSamplingResult:
        """A negative sample: the positive's templates, a search frame or crop the target is not in (see
        TupletNegativeSamplingMethod); the method is drawn with the configured weights renormalized over the
        methods available for this target (target_absent: an absent frame in the search window; other_object: a
        single-image track in a sequence with other tracks; target_displaced: always)"""
        absent_frames = None
        available = []
        for method, weight in zip(self.negative_sample_generation_methods,
                                  self.negative_sample_generation_method_weights):
            if method == TupletNegativeSamplingMethod.target_absent:
                absent_frames = _absent_frames_in_search_window(track, template_indices, search_index,
                                                                self.max_sample_interval)
                if absent_frames is None:
                    continue
            elif method == TupletNegativeSamplingMethod.other_object:
                if len(track) != 1 or sequence.get_number_of_tracks() < 2:
                    continue
            available.append((method, weight))
        assert len(available) > 0, 'negative_sample.methods: none available for this target (target_displaced always is)'
        weights = np.array([weight for _, weight in available], dtype=np.float64)
        method, _ = available[rng.choice(len(available), p=weights / weights.sum())]
        anchor = None
        if method == TupletNegativeSamplingMethod.target_absent:
            frame_index = int(rng.choice(absent_frames))
            x = [SamplingResult_Element(dataset_index, sequence_index, track.get_object_id(), frame_index)]
            anchor = SamplingResult_Element(dataset_index, sequence_index, track.get_object_id(),
                                            _last_visible_frame(track, frame_index, template_indices))
        # target_displaced, other_object: the positive's search frame (the transform places the crop)
        return TupletSamplingResult(z, x, False, method, (anchor,))
