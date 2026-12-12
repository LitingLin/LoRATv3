import numpy as np
from typing import Optional
from trackit.data.source import TrackingDataset_Sequence, TrackingDataset_Track
from ._types import TupletSamplingMethod

def _get_random_track(sequence: TrackingDataset_Sequence, rng_engine: np.random.Generator):
    number_of_tracks = sequence.get_number_of_tracks()
    assert number_of_tracks > 0
    if number_of_tracks == 1:
        index_of_track = 0
    else:
        index_of_track = rng_engine.integers(0, number_of_tracks)
    track = sequence.get_track_by_index(index_of_track)
    return track


def _get_random_index(length, mask, rng_engine: np.random.Generator):
    if mask is None:
        if length == 1:
            return 0
        return rng_engine.integers(0, length)
    else:
        assert length == len(mask)
        assert mask.dtype == np.bool_
        indices = np.arange(0, len(mask))
        indices = indices[mask]
        assert len(indices) > 0
        return rng_engine.choice(indices)


def _get_search_frame_candidates(z_index: int, length: int, frame_range: Optional[int], mask: Optional[np.ndarray],
                                 sampling_method: TupletSamplingMethod) -> np.ndarray:
    """The frames within frame_range of z_index (the whole track if frame_range is None) that mask marks visible,
    z_index excluded; the array is empty if there are none"""
    if sampling_method == TupletSamplingMethod.interval:
        if frame_range is not None:
            x_frame_begin = z_index - frame_range
            if x_frame_begin <= 0:
                x_frame_begin = 0
            x_frame_end = z_index + frame_range + 1
            if x_frame_end >= length:
                x_frame_end = length
        else:
            x_frame_begin = 0
            x_frame_end = length
    else:
        raise NotImplementedError

    x_candidate_indices = np.arange(x_frame_begin, x_frame_end)

    if sampling_method == TupletSamplingMethod.interval:
        if mask is not None:
            x_candidate_indices_mask = np.copy(mask[x_frame_begin: x_frame_end])
            x_candidate_indices_mask[z_index - x_frame_begin] = False
            x_candidate_indices = x_candidate_indices[x_candidate_indices_mask]
        else:
            x_candidate_indices = np.delete(x_candidate_indices, z_index - x_frame_begin)
    else:
        raise NotImplementedError

    return x_candidate_indices


def _has_template_window(length: int, frame_range: int, mask: Optional[np.ndarray], num_template_frames: int) -> bool:
    """Whether some visible frame has num_template_frames other visible frames within frame_range of it (the interval
    window of _get_search_frame_candidates)"""
    visible = np.arange(length) if mask is None else np.flatnonzero(mask)
    others = (np.searchsorted(visible, visible + frame_range, 'right') -
              np.searchsorted(visible, visible - frame_range, 'left') - 1)
    return bool((others >= num_template_frames).any())


def _do_tuplet_sampling(length: int, frame_range: Optional[int], mask: np.ndarray,
                        sampling_method: TupletSamplingMethod,
                        rng_engine: np.random.Generator = np.random.default_rng(),
                        frame_range_auto_extend_step: int = 5,
                        frame_range_auto_extend_max_retry_count: int = 20,
                        num_template_frames: int = 1,
                        num_search_frames: int = 1,
                        max_sample_interval: int = 1):
    '''
    The frames of a positive sample. The templates: a random visible frame and num_template_frames - 1 frames drawn
    (with replacement) from the other visible frames within frame_range of it; a first frame with fewer than
    num_template_frames of them is drawn again, or, when no visible frame has that many (a track of one frame, a
    target visible in num_template_frames frames or fewer), used for all the frames. The search frames: drawn (with
    replacement) from the visible frames within max_sample_interval beyond the outermost template, on one side (by a
    coin flip when both sides have num_search_frames of them); when neither side has, frame_range grows by
    frame_range_auto_extend_step and the templates are drawn again. cnt counts both kinds of redraw (not a first frame
    without any other visible frame within frame_range of it), and a search-side redraw that brings it to
    frame_range_auto_extend_max_retry_count uses that round's first frame for all the frames. All frames are then
    sorted in a random direction: the first num_template_frames are returned as the templates, the rest as the search
    frames. With num_search_frames 1 and frame_range <= max_sample_interval (config/LoRATv3/run.yaml) the redraws
    end: a round whose first frame has num_template_frames others within the given frame_range can draw the nearest
    of them as every other template, which leaves another for the search frame.
    :param length: the number of frames of the track
    :param frame_range: the template window, in frames on each side of the first frame drawn
    :param mask: the visibility flag of every frame (None: all visible)
    :param sampling_method: interval
    :param rng_engine: random number generator (numpy)
    :return: (template frame indices, search frame indices), lists of num_template_frames and num_search_frames
        indices
    '''
    assert frame_range > 0 or frame_range is None
    cnt = 0
    while True:
        base_z_index = _get_random_index(length, mask, rng_engine)
        if length == 1:
            return [base_z_index]*num_template_frames, [base_z_index]*num_search_frames

        z_candidate_indices = _get_search_frame_candidates(base_z_index, length, frame_range, mask, sampling_method) # 要选剩余的templates

        if len(z_candidate_indices) < num_template_frames and \
                not _has_template_window(length, frame_range, mask, num_template_frames):
            return [base_z_index]*num_template_frames, [base_z_index]*num_search_frames  # drawing again never ends

        if len(z_candidate_indices) == 0:
            print("z_candidate_indices is empty! Try again.")
            continue

        if len(z_candidate_indices) < num_template_frames:
            cnt += 1
            continue
        z_indexes = rng_engine.choice(z_candidate_indices, size=num_template_frames - 1)

        z_indexes = list(z_indexes) + [base_z_index]
        z_indexes.sort(reverse=False)

        # template 获取完毕

        left_candidate_indices = _get_search_frame_candidates(z_indexes[0], length, max_sample_interval, mask, sampling_method)
        left_candidate_indices = left_candidate_indices[left_candidate_indices < z_indexes[0]]
        right_candidate_indices = _get_search_frame_candidates(z_indexes[-1], length, max_sample_interval, mask, sampling_method)
        right_candidate_indices = right_candidate_indices[right_candidate_indices > z_indexes[-1]]

        if len(left_candidate_indices) < num_search_frames and len(right_candidate_indices) < num_search_frames:
            cnt += 1
            frame_range += frame_range_auto_extend_step
            if cnt == frame_range_auto_extend_max_retry_count:
                return [base_z_index]*num_template_frames, [base_z_index]*num_search_frames
            continue
        elif len(left_candidate_indices) < num_search_frames:
            x_indexes = list(rng_engine.choice(right_candidate_indices, size=num_search_frames))
        elif len(right_candidate_indices) < num_search_frames:
            x_indexes = list(rng_engine.choice(left_candidate_indices, size=num_search_frames))
        else:
            # 随机
            if rng_engine.random() < 0.5:  # the per-sample generator, as the temporal samplers do: reproducible for a seed
                x_indexes = list(rng_engine.choice(left_candidate_indices, size=num_search_frames))
            else:
                x_indexes = list(rng_engine.choice(right_candidate_indices, size=num_search_frames))

        indexes = z_indexes + x_indexes
        if rng_engine.random() < 0.5:
            indexes.sort(reverse=False)
        else:
            indexes.sort(reverse=True)
        return indexes[:num_template_frames], indexes[num_template_frames:]


def get_random_positive_training_tuplet_from_track(
        track: TrackingDataset_Track,
        frame_range: Optional[int], sampling_method: TupletSamplingMethod,
        rng_engine: np.random.Generator,
        frame_range_auto_extend_step: int = 5,
        frame_range_auto_extend_max_retry_count: int = 20,
        num_template_frames: int = 1,
        num_search_frames: int = 1,
        max_sample_interval: int = 1
):
    return _do_tuplet_sampling(len(track), frame_range, track.get_all_object_existence_flag(), sampling_method,
                               rng_engine, frame_range_auto_extend_step, frame_range_auto_extend_max_retry_count,
                               num_template_frames, num_search_frames, max_sample_interval)


def _absent_frames_in_search_window(track: TrackingDataset_Track, template_indices, search_index: int,
                                    max_sample_interval: int) -> Optional[np.ndarray]:
    """The frames where the target is absent in the positive sampler's search window on the side of the search
    frame (beyond the last template in the sampled direction), or None"""
    flags = track.get_all_object_existence_flag()
    if flags is None or len(track) == 1:
        return None
    lo, hi = min(template_indices), max(template_indices)
    if search_index >= hi:  # the search frame is the extreme of the 5 sorted frames
        begin, end = hi + 1, min(hi + max_sample_interval + 1, len(track))
    else:
        begin, end = max(lo - max_sample_interval, 0), lo
    frames = np.arange(begin, end)[~flags[begin: end]]
    return frames if len(frames) > 0 else None


def _last_visible_frame(track: TrackingDataset_Track, frame_index: int, template_indices) -> int:
    """The visible frame nearest to frame_index on the side of the templates (the target's last visible box for a
    tracker running from the templates to frame_index)"""
    flags = track.get_all_object_existence_flag()
    if frame_index > max(template_indices):
        return int(np.flatnonzero(flags[: frame_index])[-1])
    return int(frame_index + 1 + np.flatnonzero(flags[frame_index + 1:])[0])
