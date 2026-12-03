import torch.utils.data
import numpy as np
import time
import concurrent.futures
from typing import Sequence, Optional

from trackit.core.runtime.metric_logger import get_current_local_metric_logger, get_current_metric_logger
from trackit.data.source import TrackingDataset
from trackit.data.context.worker import get_current_worker_info
from trackit.data.protocol.train_input import TrainData
from ... import MainProcessDataPipeline
from ._types import TrainingTuplet, SOTFrameInfo
from .transform import TrackerTrain_DataTransform
from .training_tuplet_sampling import SamplingResult_Element, TrainingTupletSampler
from .training_tuplet_sampling._types import TupletNegativeSamplingMethod


def _decode(to_decode: SamplingResult_Element, datasets: Sequence[TrackingDataset], prefetch: bool):
    sequence = datasets[to_decode.dataset_index][to_decode.sequence_index]
    track = sequence.get_track_by_id(to_decode.track_id)
    frame = track[to_decode.frame_index]
    image = frame.get_frame()
    if prefetch:
        image.prefetch()
    object_exists = frame.get_existence_flag()
    if object_exists:
        object_bbox = frame.get_bounding_box().astype(np.float64)
    else:  # the search frame of a target_absent negative: no box
        object_bbox = np.full(4, np.nan)
    return SOTFrameInfo(image.get, object_bbox, object_exists, sequence, track, frame)


def _decode_with_cache(name: str, to_decode: Sequence[SamplingResult_Element], datasets: Sequence[TrackingDataset],
                       cache: dict, result: dict, prefetch: bool):
    for i, element in enumerate(to_decode):
        if element not in cache:
            cache[element] = _decode(element, datasets, prefetch)
        result[f"{name}-{i}"] = cache[element]


def _prepare_training_tuplet(sampler_index: Optional[int],
                             datasets: Sequence[TrackingDataset],
                             training_tuplet_sampler: TrainingTupletSampler,
                             rng_engine: np.random.Generator, prefetch: bool,
                             global_job_index: Optional[int] = None, batch_element_index: Optional[int] = None,
                             is_positive: Optional[bool] = None):
    # is_positive: the class of the sample the transform could not crop (a redraw keeps it)
    training_tuplet = training_tuplet_sampler(sampler_index, rng_engine, is_positive)

    result = {}
    cache = {}
    _decode_with_cache('z', training_tuplet.z, datasets, cache, result, prefetch)
    _decode_with_cache('x', training_tuplet.x, datasets, cache, result, prefetch)
    search_anchor = None
    if training_tuplet.x_anchor is not None:  # the box is read, the image is not: no prefetch
        search_anchor = tuple(_decode(element, datasets, False) if element is not None else None
                              for element in training_tuplet.x_anchor)
    decoded_training_tuplet = TrainingTuplet(training_tuplet.is_positive,
                                                       [result[key] for key in result.keys() if 'z' in key],
                                                       [result[key] for key in result.keys() if 'x' in key],
                                                       training_tuplet.negative_type, search_anchor)
    # bug check
    for item in decoded_training_tuplet.template:
        assert item.object_exists
    if decoded_training_tuplet.is_positive:
        for item in decoded_training_tuplet.search:
            assert item.object_exists
    elif decoded_training_tuplet.negative_type == TupletNegativeSamplingMethod.target_absent:
        for item, anchor in zip(decoded_training_tuplet.search, decoded_training_tuplet.search_anchor):
            assert not item.object_exists and anchor.object_exists
    else:
        for item in decoded_training_tuplet.search:
            assert item.object_exists

    if global_job_index is not None:
        return global_job_index, batch_element_index, decoded_training_tuplet
    else:
        return decoded_training_tuplet

class TrackerTrainingDataWorker(torch.utils.data.Dataset):
    def __init__(self, datasets: Sequence[TrackingDataset],
                 num_samples_per_epoch: int,
                 training_tuplet_sampler: TrainingTupletSampler,
                 data_transform: TrackerTrain_DataTransform,
                 num_io_threads: int):
        self.datasets = datasets
        self.num_samples_per_epoch = num_samples_per_epoch
        self.training_tuplet_sampler = training_tuplet_sampler
        self.num_io_threads = num_io_threads
        self.background_io_threads: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self.transform = data_transform

    def worker_shutdown(self):
        if self.background_io_threads is not None:
            self.background_io_threads.shutdown()
            self.background_io_threads = None

    def __getitems__(self, job_indices: Sequence[int]):
        # (seed, rank, epoch, is_train), read on every call: with num_workers 0 the main process keeps this object
        # for the whole run and sets its worker info again at every epoch begin
        rng_seed = get_current_worker_info().rng_seed

        if self.num_io_threads > 0:
            if self.background_io_threads is None:
                self.background_io_threads = concurrent.futures.ThreadPoolExecutor(self.num_io_threads)
            io_wait_time = 0
            begin_time = time.perf_counter()
            batch_element_rng = tuple(np.random.Generator(np.random.PCG64(rng_seed + (job_index,))) for job_index in job_indices)
            jobs = tuple(self.background_io_threads.submit(_prepare_training_tuplet,
                                                           job_index,
                                                           self.datasets, self.training_tuplet_sampler,
                                                           batch_element_rng[batch_element_index], True,
                                                           job_index, batch_element_index)
                         for batch_element_index, job_index in enumerate(job_indices))
            batch = {}
            while len(jobs) > 0:
                io_begin_time = time.perf_counter()
                done_jobs, unfinished_jobs = concurrent.futures.wait(jobs, return_when=concurrent.futures.FIRST_COMPLETED)
                io_wait_time += time.perf_counter() - io_begin_time
                for job_future in done_jobs:
                    job_index, batch_element_index, training_tuplet = job_future.result()
                    data = self.transform(training_tuplet, batch_element_rng[batch_element_index])
                    if data is None:  # a new sample of the same class (positive / negative)
                        job = self.background_io_threads.submit(_prepare_training_tuplet,
                                                                None,
                                                                self.datasets, self.training_tuplet_sampler,
                                                                batch_element_rng[batch_element_index], True,
                                                                job_index, batch_element_index,
                                                                training_tuplet.is_positive)
                        unfinished_jobs = list(unfinished_jobs)
                        unfinished_jobs.append(job)
                    else:
                        batch[job_index] = data

                jobs = unfinished_jobs
            batch = tuple(batch[index] for index in sorted(batch.keys()))
            total_time = time.perf_counter() - begin_time
            io_wait = io_wait_time / total_time
            return batch, io_wait
        else:
            batch = []
            for job_index in job_indices:
                rng = np.random.Generator(np.random.PCG64(rng_seed + (job_index,)))
                training_tuplet = _prepare_training_tuplet(job_index,
                                                           self.datasets, self.training_tuplet_sampler,
                                                           rng, False)
                data = self.transform(training_tuplet, rng)
                while data is None:  # a new sample of the same class (positive / negative)
                    training_tuplet = _prepare_training_tuplet(None,
                                                               self.datasets, self.training_tuplet_sampler,
                                                               rng, False, is_positive=training_tuplet.is_positive)
                    data = self.transform(training_tuplet, rng)
                batch.append(data)
            return batch, None

    def __len__(self):
        return self.num_samples_per_epoch

class TrackerTrainingDataCollator:
    def __init__(self, transform_data_collator):
        self.transform_data_collator = transform_data_collator

    def __call__(self, data):
        batch, io_wait = data
        collated = TrainData(len(batch))
        self.transform_data_collator(batch, collated)
        if io_wait is not None:
            collated.miscellanies['io_wait'] = io_wait
        return collated


class TrackerTrainingHostLoggingHook(MainProcessDataPipeline):
    def __init__(self, num_io_threads: int, negative_kinds: Sequence[str] = ()):
        self._num_io_threads = num_io_threads
        self._negative_kinds = tuple(negative_kinds)  # the configured negative sample methods: their batch shares

    def on_epoch_begin(self):
        if self._num_io_threads > 0:
            get_current_local_metric_logger().set_metric_format('io_wait', no_prefix=True)

    def pre_process(self, input_data: TrainData) -> TrainData:
        if 'io_wait' in input_data.miscellanies:
            get_current_local_metric_logger().log({'io_wait': input_data.miscellanies['io_wait']})
        if len(self._negative_kinds) > 0:
            # the kind actually used (other_object falls back to target_displaced in the transform)
            negative_type = input_data.miscellanies['negative_type']
            get_current_metric_logger().log({f'negative_{kind}': sum(t == kind for t in negative_type) / len(negative_type)
                                             for kind in self._negative_kinds})
        return input_data
