import numpy as np
import torch

from trackit.core.operator.numpy.bbox.format import bbox_get_center_point, bbox_get_width_and_height
from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary_
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.region import Region, FoveatedRegion
from trackit.core.utils.siamfc_cropping import estimate_image_mean, _get_jittered_scale, _get_jittered_translation
from trackit.core.operator.numpy.bbox.scale_and_translate import bbox_scale_and_translate
from trackit.core.operator.numpy.bbox.utility.image import get_image_center_point, is_bbox_intersecting_image
from typing import Optional, Sequence, Mapping, Tuple
from trackit.data.utils.collation_helper import collate_element_as_torch_tensor, collate_element_as_np_array
from trackit.data.protocol.train_input import TrainData
from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.data import MainProcessDataPipeline
from trackit.core.runtime.metric_logger import get_current_metric_logger
from trackit.core.runtime.context.epoch import get_current_epoch_context

from ..._types import TrainingTuplet, SOTFrameInfo
from ...training_tuplet_sampling._types import TupletNegativeSamplingMethod
from .. import TrackerTrain_DataTransform
# the tensor DeiT-3 augmentation of the siamese tracker transform (no PIL round trip); the label / mask plugins
from trackit.data.methods.siamese_tracker_train.transform.default.augmentation import AugmentationPipeline
from .plugin import ExtraTransform, ExtraTransform_DataCollector


class DataProcessor(TrackerTrain_DataTransform):
    def __init__(self,
                 template_cropping: 'RegionCropping | Sequence[RegionCropping]',
                 search_region_cropping: 'RegionCropping | Sequence[RegionCropping]',
                 augmentation_pipeline: AugmentationPipeline,
                 norm_stats_dataset_name: str,
                 additional_processors: Optional[Sequence[ExtraTransform]] = None):
        self.template_cropping = template_cropping \
            if isinstance(template_cropping, RegionCropping) else tuple(template_cropping)

        self.search_region_cropping = search_region_cropping \
            if isinstance(search_region_cropping, RegionCropping) else tuple(search_region_cropping)

        self.augmentation_pipeline = augmentation_pipeline
        self.additional_processors = additional_processors

        self.image_normalize_transform_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.norm_stats_dataset_name = norm_stats_dataset_name

    def __call__(self, training_tuplet: TrainingTuplet, rng_engine: np.random.Generator):
        context = {'is_positive': training_tuplet.is_positive, 'negative_type': training_tuplet.negative_type}
        for i, template in enumerate(training_tuplet.template):
            context[f'z_{i}_bbox'] = template.object_bbox
        for i, search in enumerate(training_tuplet.search):
            context[f'x_{i}_bbox'] = search.object_bbox
        if isinstance(self.template_cropping, RegionCropping):
            template_cropping = [self.template_cropping for _ in range(len(training_tuplet.template))]
        else:
            template_cropping = self.template_cropping
        if isinstance(self.search_region_cropping, RegionCropping):
            search_region_cropping = [self.search_region_cropping for _ in range(len(training_tuplet.search))]
        else:
            search_region_cropping = self.search_region_cropping
        for i in range(len(training_tuplet.template)):
            if not template_cropping[i].prepare(f'z_{i}', rng_engine, context):
                return None
        for i in range(len(training_tuplet.search)):  # after every template: the template draws are the positive's
            if training_tuplet.is_positive:
                is_success = search_region_cropping[i].prepare(f'x_{i}', rng_engine, context)
            else:
                is_success = self._prepare_negative_search(i, training_tuplet, search_region_cropping[i],
                                                           rng_engine, context)
            if not is_success:
                return None

        is_positive = training_tuplet.is_positive

        image_decoding_cache = {}
        for i in range(len(training_tuplet.template)):
            _decode_image_with_cache(f'z_{i}', training_tuplet.template[i], image_decoding_cache, context)
        for i in range(len(training_tuplet.search)):
            _decode_image_with_cache(f'x_{i}', training_tuplet.search[i], image_decoding_cache, context)
        del image_decoding_cache
        for i in range(len(training_tuplet.template)):
            template_cropping[i].do(f'z_{i}', context)
        for i in range(len(training_tuplet.search)):
            search_region_cropping[i].do(f'x_{i}', context)
        self._do_augmentation(context, rng_engine, len(training_tuplet.template), len(training_tuplet.search))

        for i in range(len(training_tuplet.template)):
            _bbox_clip_to_image_boundary_(context[f'z_{i}_cropped_bbox'], context[f'z_{i}_cropped_image'])
            self.image_normalize_transform_(context[f'z_{i}_cropped_image'])
        for i in range(len(training_tuplet.search)):
            if is_positive:  # a negative's box is outside its crop (target_displaced) or not the target: no label
                context[f'x_{i}_target_center_in_crop'] = _bbox_center_in_image(context[f'x_{i}_cropped_bbox'],
                                                                               context[f'x_{i}_cropped_image'])
                _bbox_clip_to_image_boundary_(context[f'x_{i}_cropped_bbox'], context[f'x_{i}_cropped_image'])
            self.image_normalize_transform_(context[f'x_{i}_cropped_image'])

        data = {}

        if self.additional_processors is not None:
            for processor in self.additional_processors:
                processor(training_tuplet, context, data, rng_engine, len(training_tuplet.template), len(training_tuplet.search))

        for i in range(len(training_tuplet.template)):
            data[f'z_{i}_cropped_image'] = context[f'z_{i}_cropped_image']
        for i in range(len(training_tuplet.search)):
            data[f'x_{i}_cropped_image'] = context[f'x_{i}_cropped_image']

        data['is_positive'] = is_positive
        data['negative_type'] = None if is_positive else context['negative_type'].name

        return data

    def _prepare_negative_search(self, index: int, training_tuplet: TrainingTuplet,
                                 cropping: 'RegionCropping', rng_engine: np.random.Generator,
                                 context: dict) -> bool:
        """The search region crop of a negative sample (context['negative_type'] becomes the kind actually used)"""
        name = f'x_{index}'
        method = context['negative_type']
        search = training_tuplet.search[index]
        if method == TupletNegativeSamplingMethod.target_absent:
            context[f'{name}_bbox'] = training_tuplet.search_anchor[index].object_bbox  # the last visible box
            return cropping.prepare(name, rng_engine, context)
        if method == TupletNegativeSamplingMethod.other_object:
            if cropping.prepare_on_other_object(name, rng_engine, context, search):
                return True
            # no other object whose crop leaves the target outside: a displaced crop of the same image
            context['negative_type'] = method = TupletNegativeSamplingMethod.target_displaced
        assert method == TupletNegativeSamplingMethod.target_displaced, method
        return cropping.prepare_displaced(name, rng_engine, context, search.frame.get_frame_size())

    def _do_augmentation(self, context: dict, rng_engine: np.random.Generator, template_count: int, search_count: int):
        from trackit.data.methods.siamese_tracker_train.transform.default.augmentation import AnnotatedImage
        augmentation_context = {}

        for i in range(template_count):
            augmentation_context[f'template_{i}'] = [AnnotatedImage(context[f'z_{i}_cropped_image'], context[f'z_{i}_cropped_bbox'])]
        for i in range(search_count):
            augmentation_context[f'search_region_{i}'] = [AnnotatedImage(context[f'x_{i}_cropped_image'], context[f'x_{i}_cropped_bbox'])]
        self.augmentation_pipeline(augmentation_context, rng_engine)

        for i in range(template_count):
            context[f'z_{i}_cropped_image'] = augmentation_context[f'template_{i}'][0].image
            context[f'z_{i}_cropped_bbox'] = augmentation_context[f'template_{i}'][0].bbox

        for i in range(search_count):
            context[f'x_{i}_cropped_image'] = augmentation_context[f'search_region_{i}'][0].image
            context[f'x_{i}_cropped_bbox'] = augmentation_context[f'search_region_{i}'][0].bbox


def _bbox_center_in_image(bbox: np.ndarray, image: torch.Tensor) -> bool:
    h, w = image.shape[-2:]
    center = (bbox[:2] + bbox[2:]) / 2
    return bool(np.all(center >= 0) and center[0] <= w and center[1] <= h)


def _bbox_clip_to_image_boundary_(bbox: np.ndarray, image: torch.Tensor):
    h, w = image.shape[-2:]
    bbox_clip_to_image_boundary_(bbox, np.array((w, h)))
    assert bbox_is_valid(bbox), f'bbox:\n{bbox}\nimage_size:\n{image.shape}'


class RegionCropping:
    """A template or search region of a training sample (core/utils/region.py): jittered around the box, the box in the
    region within the size limits. A search region may also be moved to place the target in its periphery, or be
    drawn as a negative. periphery_reference (uniform regions): the foveated region covering the same region, whose
    periphery positions the placement then takes"""
    retry_count = 10  # retries of the jitter loop and of the other-object draw

    def __init__(self, region: Region, scale_jitter: float, translation_jitter: float,
                 min_object_size: np.ndarray, max_object_size: np.ndarray, min_object_ratio: float,
                 max_object_ratio: float, periphery_placement_probability: float = 0.,
                 periphery_reference: Optional[FoveatedRegion] = None):
        self.region = region
        self.scale_jitter = scale_jitter
        self.translation_jitter = translation_jitter
        self.min_object_size = min_object_size
        self.max_object_size = max_object_size
        self.min_object_ratio = min_object_ratio
        self.max_object_ratio = max_object_ratio
        self.periphery_placement_probability = periphery_placement_probability
        self.periphery_reference = periphery_reference

    def prepare(self, name: str, rng_engine: np.random.Generator, context: dict) -> bool:
        box = context[f'{name}_bbox']
        cropping_parameter, is_success = self._jittered_cropping_parameter(box, rng_engine)
        if is_success and self.periphery_placement_probability > 0 and \
                rng_engine.random() < self.periphery_placement_probability:
            cropping_parameter = self._periphery_placement(box, cropping_parameter, rng_engine)
        if is_success:
            context[f'{name}_cropping_parameter'] = cropping_parameter
        return is_success

    def _jittered_cropping_parameter(self, box: np.ndarray, rng_engine: np.random.Generator,
                                     area_factor: Optional[float] = None) -> Tuple[np.ndarray, bool]:
        """The loop of siamfc_cropping.prepare_siamfc_cropping_with_augmentation with the region's scale factor: up to
        retry_count + 2 draws of the scale and translation jitter until the box in the region intersects it and meets
        the size limits; area_factor: the region's center_area_factor when None"""
        size = self.region.size
        is_success = True
        count = -1
        while True:
            count += 1
            scale = self.region.scale_factor(box, area_factor)
            if self.scale_jitter == 0 and self.translation_jitter == 0:
                translation = get_image_center_point(size) - bbox_get_center_point(box) * scale
                break
            scale = _get_jittered_scale(scale, self.scale_jitter, rng_engine)
            translation = get_image_center_point(size) - bbox_get_center_point(box) * scale
            translation = _get_jittered_translation(scale, translation, self.translation_jitter, box, rng_engine)

            output_bbox = bbox_scale_and_translate(box, scale, translation)
            if not is_bbox_intersecting_image(output_bbox, size):
                if count > self.retry_count:
                    is_success = False
                    break
                continue

            bbox_clip_to_image_boundary_(output_bbox, size)
            bbox_wh = bbox_get_width_and_height(output_bbox)
            if np.any(bbox_wh < self.min_object_size) or \
                    np.any(bbox_wh > self.max_object_size) or \
                    (np.prod(bbox_wh) > (size.prod() * self.max_object_ratio)) or \
                    (np.prod(bbox_wh) < (size.prod() * self.min_object_ratio)):
                if count > self.retry_count:
                    is_success = False
                    break
                continue
            break
        return np.stack((scale, translation)), is_success

    def _periphery_placement(self, box: np.ndarray, cropping_parameter: np.ndarray,
                             rng_engine: np.random.Generator) -> np.ndarray:
        """The region moved (same scale factor) to place the target center at the position u, uniform over the ring
        0.5 <= max |u| <= 0.9; with periphery_reference at the reference's frame offset at u, in units of this region's
        half side"""
        while True:
            u = rng_engine.uniform(-0.9, 0.9, 2)
            if np.abs(u).max() >= 0.5:
                break
        if self.periphery_reference is not None:
            u = self.periphery_reference.coordinate_mapping(u) / self.periphery_reference.side_factor
        return self.region.place_target(box, cropping_parameter, u)

    def prepare_displaced(self, name: str, rng_engine: np.random.Generator, context: dict,
                          frame_size: np.ndarray) -> bool:
        """A region next to the box (context[f'{name}_bbox']) at its scale factor, scale jitter included, the box
        outside all of it: the covering uniform region's center is uniform on the ring of one side around the centers
        that overlap the box, inside the frame (frame_size: W, H). False: the ring has no point in the frame"""
        region, box = self.region, context[f'{name}_bbox']
        scale = region.scale_factor(box, region.covering_area_factor)
        if self.scale_jitter > 0:
            scale = _get_jittered_scale(scale, self.scale_jitter, rng_engine)
        crop_size = region.size / scale
        center, wh = bbox_get_center_point(box), bbox_get_width_and_height(box)
        # a crop centered strictly inside (inner_lo, inner_hi) overlaps the box
        inner_lo, inner_hi = center - (crop_size + wh) / 2, center + (crop_size + wh) / 2
        lo = np.maximum(inner_lo - crop_size, 0.)
        hi = np.minimum(inner_hi + crop_size, np.asarray(frame_size, dtype=np.float64))
        # the ring inside the frame as 4 disjoint rectangles: left and right (full height), above and below (between)
        mid_lo, mid_hi = max(inner_lo[0], lo[0]), min(inner_hi[0], hi[0])
        pieces = (((lo[0], lo[1]), (min(inner_lo[0], hi[0]), hi[1])),
                  ((max(inner_hi[0], lo[0]), lo[1]), (hi[0], hi[1])),
                  ((mid_lo, lo[1]), (mid_hi, min(inner_lo[1], hi[1]))),
                  ((mid_lo, max(inner_hi[1], lo[1])), (mid_hi, hi[1])))
        areas = np.array([max(b[0] - a[0], 0.) * max(b[1] - a[1], 0.) for a, b in pieces])
        if areas.sum() <= 0:
            return False
        a, b = pieces[rng_engine.choice(4, p=areas / areas.sum())]
        point = rng_engine.uniform(a, b)
        cropping_parameter = np.stack((scale, get_image_center_point(region.size) - point * scale))
        context[f'{name}_cropping_parameter'] = region.from_covering(cropping_parameter)
        return True

    def prepare_on_other_object(self, name: str, rng_engine: np.random.Generator, context: dict,
                                search: SOTFrameInfo) -> bool:
        """A region around another object of the frame (of the target's category when there is one) that leaves the
        target (context[f'{name}_bbox']) outside all of it: up to retry_count + 1 draws of the covering uniform region
        with the jitter of prepare; on success context[f'{name}_bbox'] becomes the object's box. False: no such object
        or draw"""
        region = self.region
        area_factor = region.covering_area_factor  # the target outside all of the region
        target_box = context[f'{name}_bbox']
        target_id, target_category = search.track.get_object_id(), search.track.get_category_id()
        candidates, same_category = [], []
        for k in range(search.sequence.get_number_of_tracks()):
            track = search.sequence.get_track_by_index(k)
            if track.get_object_id() == target_id:
                continue
            frame = track[0]
            if not frame.get_existence_flag():
                continue
            box = frame.get_bounding_box().astype(np.float64)
            # the unjittered region must leave the target outside (else the jittered retries rarely succeed)
            scale, translation = region.get_cropping_params(box, area_factor)
            if is_bbox_intersecting_image(bbox_scale_and_translate(target_box, scale, translation), region.size):
                continue
            candidates.append(box)
            if target_category is not None and track.get_category_id() == target_category:
                same_category.append(box)
        pool = same_category if len(same_category) > 0 else candidates
        if len(pool) == 0:
            return False
        box = pool[rng_engine.integers(len(pool))]
        for _ in range(self.retry_count + 1):
            cropping_parameter, is_success = self._jittered_cropping_parameter(box, rng_engine, area_factor)
            if not is_success:
                return False
            if not is_bbox_intersecting_image(bbox_scale_and_translate(target_box, cropping_parameter[0],
                                                                       cropping_parameter[1]), region.size):
                context[f'{name}_bbox'] = box
                context[f'{name}_cropping_parameter'] = region.from_covering(cropping_parameter)
                return True
        return False

    def do(self, name: str, context: dict, normalized: bool = True):
        cropping_parameter = context[f'{name}_cropping_parameter']
        image = context[f'{name}_image']  # the frame is the decoder's (H, W, C) uint8 array
        image_cropped, cropping_parameter = self.region.crop_cv2(image, cropping_parameter,
                                                                 context[f'{name}_image_mean'])
        # (out_h, out_w, C) uint8 -> (C, out_h, out_w) float32, once, on the crop
        image_cropped = torch.from_numpy(image_cropped).permute(2, 0, 1).to(torch.float32,
                                                                           memory_format=torch.contiguous_format)
        if normalized:
            image_cropped.div_(255.)
        context[f'{name}_cropping_parameter'] = cropping_parameter
        context[f'{name}_cropped_image'] = image_cropped
        context[f'{name}_cropped_bbox'] = self.region.boxes_from_frame(context[f'{name}_bbox'], cropping_parameter)


def _decode_image_with_cache(name: str, frame: SOTFrameInfo, cache: dict, context: dict):
    """Decodes the frame into context[f'{name}_image'] and its padding color into context[f'{name}_image_mean'],
    once per distinct frame. The frame stays the decoder's uint8 array, untouched (H, W, C), for Region.crop_cv2. The
    full frame is never converted."""
    if frame.image in cache:
        context[f'{name}_image'], context[f'{name}_image_mean'] = cache[frame.image]
        return
    image = frame.image()
    image_mean = estimate_image_mean(image)

    cache[frame.image] = image, image_mean
    context[f'{name}_image'] = image
    context[f'{name}_image_mean'] = image_mean


class DataProcessorBatchCollator:
    def __init__(self, dtype: torch.dtype, additional_collators: Optional[Sequence[ExtraTransform_DataCollector]] = None):
        self.dtype = dtype
        self.additional_collators = additional_collators

    def __call__(self, batch: Sequence[Mapping], collated: TrainData):
        max_x = 0
        max_z = 0
        for k in batch[0].keys():
            parts = k.split('_')
            if parts[0] == 'z':
                max_z = max(max_z, int(parts[1]))
            if parts[0] == 'x':
                max_x = max(max_x, int(parts[1]))
        data_dict = {}
        for i in range(max_x + 1):
            data_dict[f'x_{i}'] = collate_element_as_torch_tensor(batch, f'x_{i}_cropped_image').to(self.dtype)
        for i in range(max_z + 1):
            data_dict[f'z_{i}'] = collate_element_as_torch_tensor(batch, f'z_{i}_cropped_image').to(self.dtype)
        collated.input.update(data_dict)
        collated.miscellanies.update({'is_positive': collate_element_as_np_array(batch, 'is_positive'),
                                      'negative_type': tuple(data['negative_type'] for data in batch)})

        if self.additional_collators is not None:
            for additional_collator in self.additional_collators:
                additional_collator(batch, collated, max_z, max_x)


class DataProcessorLoggingHook(MainProcessDataPipeline):
    def pre_process(self, input_data: TrainData) -> TrainData:
        input_data.target['epoch'] = get_current_epoch_context().epoch
        is_positive = input_data.miscellanies['is_positive']
        positive_sample_ratio = (np.sum(is_positive) / len(is_positive)).item()
        get_current_metric_logger().log({'positive_tuplet': positive_sample_ratio})
        return input_data
