import torch
import numpy as np

from trackit.core.operator.numpy.bbox.format import bbox_get_width_and_height, bbox_get_center_point
from trackit.core.operator.numpy.bbox.utility.image import get_image_center_point
from trackit.core.operator.numpy.bbox.scale_and_translate import bbox_scale_and_translate
from trackit.core.operator.numpy.bbox.utility.image import is_bbox_intersecting_image, \
    bbox_clip_to_image_boundary_
from trackit.core.operator.scale_and_translate import scale_and_translate_subpixel, \
    reverse_scale_and_translation_parameters, compute_scale_and_translate_boxes, crop_and_resize_pixel_aligned_
from typing import Optional, Tuple, Union


def _get_jittered_scale(scale: np.ndarray, scaling_jitter_factor: float, rng_engine: np.random.Generator):
    return scale / np.exp(rng_engine.standard_normal(2, dtype=np.float64) * scaling_jitter_factor)


def _get_jittered_translation(scale: np.ndarray, translation: np.ndarray, translation_jitter_factor: float,
                              bbox: np.ndarray, rng_engine: np.random.Generator):
    assert bbox.ndim == 1
    wh = bbox_get_width_and_height(bbox)
    max_translate = (wh * scale).sum() * 0.5 * translation_jitter_factor
    return rng_engine.uniform(low=-1, high=1, size=2) * max_translate + translation


def _get_scale_from_area_factor(bbox: np.ndarray, area_factor: float, output_size: np.ndarray):
    wh = bbox_get_width_and_height(bbox)
    area = wh + (area_factor - 1) * (wh.sum() * 0.5)
    scale = np.sqrt(output_size.prod() / area.prod())
    return scale.repeat(2)


def get_scale_and_translation_factors(bbox: np.ndarray, area_factor: float, output_size: np.ndarray):
    scale = _get_scale_from_area_factor(bbox, area_factor, output_size)

    source_center = bbox_get_center_point(bbox)
    target_center = get_image_center_point(output_size)
    return scale, target_center - source_center * scale


def get_jittered_scale_and_translation_factors(bbox: np.ndarray, area_factor: float, output_size: np.ndarray,
                                               scale_jitter_factor: float, translation_jitter_factor: float,
                                               rng_engine: np.random.Generator):
    scale = _get_scale_from_area_factor(bbox, area_factor, output_size)
    scale = _get_jittered_scale(scale, scale_jitter_factor, rng_engine)

    source_center = bbox_get_center_point(bbox)
    target_center = get_image_center_point(output_size)
    translation = target_center - source_center * scale

    translation = _get_jittered_translation(scale, translation, translation_jitter_factor, bbox, rng_engine)
    return scale, translation


def get_siamfc_cropping_params(bbox: np.ndarray, area_factor: float, output_size: np.ndarray) -> np.ndarray:
    scale, translation = get_scale_and_translation_factors(bbox, area_factor, output_size)
    return np.stack((scale, translation), axis=0)


def estimate_image_mean(image: Union[torch.Tensor, np.ndarray], stride: int = 8) -> Union[torch.Tensor, np.ndarray]:
    """Per-channel mean of an image taken on a stride x stride subsample: the padding colour for the SiamFC crop
    when a pass over the whole frame is not worth its cost (for a uint8 frame the exact mean costs as much as
    converting the frame). Within about one intensity level of the exact mean on natural images.
    A (C, H, W) tensor gives a (C) tensor (float32 for integer images, the image's dtype otherwise), for
    apply_siamfc_cropping; a (H, W, C) array gives a (C) float32 array, for apply_siamfc_cropping_cv2."""
    if isinstance(image, np.ndarray):
        subsample = image[::stride, ::stride]
        return subsample.reshape(-1, subsample.shape[-1]).mean(axis=0, dtype=np.float64).astype(np.float32)
    subsample = image[..., ::stride, ::stride]
    if not subsample.is_floating_point():
        subsample = subsample.to(torch.float32)
    return subsample.mean(dim=(-2, -1))


def apply_siamfc_cropping(
        image: torch.Tensor, output_size: np.ndarray, curation_parameter: np.ndarray,
        interpolation_mode: str, align_corners: bool = False, image_mean: Optional[torch.Tensor] = None,
        out_image: Optional[torch.Tensor] = None, out_image_mean: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """SiamFC crop of one (C, H, W) image: the pixel-aligned source region (compute_scale_and_translate_boxes) is
    resized into the output image (crop_and_resize_pixel_aligned_), the rest of the output is filled with image_mean.
    Only the source region is converted to the compute dtype, so a uint8 frame straight from the decoder is cropped
    without converting the whole frame; a floating point image is processed exactly as before.
    The batched form of the same crop, for a pipeline that curates many frames per step, is
    compute_siamfc_cropping_boxes + one crop_and_resize_pixel_aligned_ per frame.

    Args:
        image: (C, H, W), any dtype
        output_size: (2) in (w, h)
        curation_parameter: (2, 2) [scale (2), translation (2)]
        image_mean: (C) padding colour, or None for the exact mean over the whole image (torch.mean, converted on
            the fly; for an integer image that is a full pass over the frame, estimate_image_mean() is the cheap
            alternative)
        out_image: (C, out_h, out_w) tensor to write into, of any floating dtype (e.g. half); otherwise a new tensor
            of the image's floating dtype (float32 for an integer image) on the image's device
        out_image_mean: (C) tensor to write image_mean into
    Returns:
        (cropped image, image_mean, adjusted curation parameter: (2, 2) float32 [scale, translation] as realized by
        the pixel-aligned crop)
    """
    assert image.ndim == 3, f'expected a (C, H, W) image, got shape {tuple(image.shape)}'
    channels, height, width = image.shape
    compute_dtype = image.dtype if image.is_floating_point() else torch.float32
    if image_mean is None:
        image_mean = torch.mean(image, dim=(-2, -1), dtype=compute_dtype, out=out_image_mean)
    elif out_image_mean is not None:
        out_image_mean[:] = image_mean
    scale, translation = curation_parameter

    output_bbox, input_bbox, validity, adjusted_scale, adjusted_translation = compute_scale_and_translate_boxes(
        np.array(((width, height),), dtype=np.float64), output_size, scale[None, :], translation[None, :])

    if out_image is None:
        output = torch.empty((channels, int(output_size[1]), int(output_size[0])), dtype=compute_dtype,
                             device=image.device)
    else:
        assert out_image.ndim in (3, 4)
        output = out_image.squeeze(0) if out_image.ndim == 4 else out_image
    output[:] = image_mean.view(-1, 1, 1)
    if validity[0]:
        crop_and_resize_pixel_aligned_(image, input_bbox[0].tolist(), output_bbox[0].tolist(), output,
                                       interpolation_mode, align_corners)

    adjusted_curation_parameter = np.stack((adjusted_scale[0], adjusted_translation[0]), axis=-2)
    return output, image_mean, adjusted_curation_parameter


_CV2_INTERPOLATION = {'bilinear': 1, 'nearest': 0, 'bicubic': 2, 'area': 3}  # cv2.INTER_LINEAR / NEAREST / CUBIC / AREA


def siamfc_cropping_affine_matrix_cv2(scale: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """The 2x3 matrix that makes cv2.warpAffine realise the SiamFC curation parameter exactly.
    The parameter maps pixel edges (pixel i spans [i, i + 1)): dst_edge = scale * src_edge + translation; cv2
    addresses pixel centres (pixel i is at coordinate i), hence dst_centre = scale * src_centre + translation
    + 0.5 * scale - 0.5."""
    return np.array(((scale[0], 0., translation[0] + 0.5 * scale[0] - 0.5),
                     (0., scale[1], translation[1] + 0.5 * scale[1] - 0.5)), dtype=np.float64)


def apply_siamfc_cropping_cv2(image: np.ndarray, output_size: np.ndarray, curation_parameter: np.ndarray,
                              interpolation_mode: str = 'bilinear', image_mean: Optional[np.ndarray] = None
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SiamFC crop of a (H, W, C) uint8 image with cv2.warpAffine: crop, scale and padding in one pass over the
    8-bit frame, with the exact scale and translation (no pixel alignment). Works in cv2's own layout: the input
    is the array the image decoder produces and the output is the (out_h, out_w, C) uint8 array warpAffine
    produces; the caller converts the crop to whatever it needs.
    The returned curation parameter is the input one (float64, as given) and describes the crop's geometry
    exactly: apply_siamfc_cropping_to_boxes with it is exact, and the image content sits where it says up to
    cv2's 1/32-pixel sample quantisation. The pixel values differ from apply_siamfc_cropping's (sub-pixel
    placement, 8-bit rounding, the frame border blending with the padding colour).

    Args:
        image: (H, W, C) uint8
        output_size: (2) in (w, h)
        curation_parameter: (2, 2) [scale (2), translation (2)]
        interpolation_mode: 'bilinear', 'bicubic', 'nearest' or 'area'
        image_mean: (C) padding colour on the 0-255 scale, or None for the exact per-channel mean of the whole
            image (float32), as apply_siamfc_cropping does; estimate_image_mean() is the cheap alternative
    Returns:
        ((out_h, out_w, C) uint8 array, image_mean, the curation parameter as given)
    """
    import cv2
    assert image.ndim == 3 and image.dtype == np.uint8, f'expected a (H, W, C) uint8 image, got {image.shape} {image.dtype}'
    if image_mean is None:
        image_mean = image.reshape(-1, image.shape[2]).mean(axis=0, dtype=np.float64).astype(np.float32)
    scale, translation = curation_parameter
    matrix = siamfc_cropping_affine_matrix_cv2(scale, translation)
    out_w, out_h = int(output_size[0]), int(output_size[1])
    border = tuple(float(v) for v in image_mean)
    if np.all(np.isfinite(matrix)):
        warped = cv2.warpAffine(image, matrix, (out_w, out_h), flags=_CV2_INTERPOLATION[interpolation_mode],
                                borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    else:  # degenerate parameters (a box without area): nothing of the image lands in the output
        warped = np.empty((out_h, out_w, image.shape[2]), dtype=np.uint8)
        warped[:] = np.clip(np.rint(border), 0, 255).astype(np.uint8)
    return warped, image_mean, np.stack((scale, translation), axis=0)


def compute_siamfc_cropping_boxes(image_sizes: np.ndarray, output_size: np.ndarray, curation_parameters: np.ndarray) \
        -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''
    Batched counterpart of the box arithmetic in apply_siamfc_cropping, for images of different sizes.
    Use with `crop_and_resize_pixel_aligned_` to do the pixel work per sample.

    image_sizes: (N, 2) in (w, h)
    output_size: (2,) in (w, h)
    curation_parameters: (N, 2, 2)
    returns: output_bbox (N, 4) int64, input_bbox (N, 4) int64, validity (N,) bool,
             adjusted_curation_parameters (N, 2, 2) float32
    '''
    assert curation_parameters.ndim == 3 and curation_parameters.shape[1:] == (2, 2)
    output_bbox, input_bbox, validity, adjusted_scale, adjusted_translation = compute_scale_and_translate_boxes(
        image_sizes, output_size, curation_parameters[:, 0], curation_parameters[:, 1])
    adjusted_curation_parameters = np.stack((adjusted_scale, adjusted_translation), axis=1)
    return output_bbox, input_bbox, validity, adjusted_curation_parameters


def apply_siamfc_cropping_subpixel(
        image: torch.Tensor, output_size: np.ndarray, curation_parameter: np.ndarray,
        interpolation_mode: str, align_corners: bool = False, padding_mode: str = 'zeros'
) -> torch.Tensor:
    assert image.dtype in (torch.float32, torch.float64), \
        "image.dtype must be float32 or float64, but got {}".format(image.dtype)
    if curation_parameter.ndim == 3:
        scale, translation = (np.squeeze(p, axis=1) for p in np.split(curation_parameter, 2, axis=1))
    else:
        scale, translation = curation_parameter
    cropped_image = scale_and_translate_subpixel(
        image, output_size.tolist(), scale, translation,
        interpolation_mode, align_corners, padding_mode)
    return cropped_image


def prepare_siamfc_cropping_with_augmentation(
        box: np.ndarray, area_factor: float, output_size: np.ndarray,
        scale_jitter_factor: float, translation_jitter_factor: float,
        rng_engine: np.random.Generator = np.random.default_rng(),
        min_object_size: np.ndarray = np.array((1., 1.)),
        max_object_size: np.ndarray = np.array((np.inf, np.inf)),
        min_object_ratio: float = 0.0,
        max_object_ratio: float = 1.0,
        retry_count: int = 10):
    is_positive = True
    count = -1
    while True:
        count += 1
        if scale_jitter_factor == 0 and translation_jitter_factor == 0:
            scale, translation = get_scale_and_translation_factors(box, area_factor, output_size)
            break

        scale, translation = get_jittered_scale_and_translation_factors(
            box, area_factor, output_size,
            scale_jitter_factor, translation_jitter_factor,
            rng_engine)

        output_bbox = bbox_scale_and_translate(box, scale, translation)

        if not is_bbox_intersecting_image(output_bbox, output_size):
            if count > retry_count:
                is_positive = False
                break
            continue

        bbox_clip_to_image_boundary_(output_bbox, output_size)
        bbox_wh = bbox_get_width_and_height(output_bbox)

        if np.any(bbox_wh < min_object_size) or \
                np.any(bbox_wh > max_object_size) or \
                (np.prod(bbox_wh) > (output_size.prod() * max_object_ratio)) or \
                (np.prod(bbox_wh) < (output_size.prod() * min_object_ratio)):
            if count > retry_count:
                is_positive = False
                break
            continue
        break

    cropping_params = np.stack((scale, translation))

    return cropping_params, is_positive


def apply_siamfc_cropping_to_boxes(boxes: np.ndarray, cropping_params: np.ndarray):
    '''
    boxes: (4,) or (N,4)
    cropping_params: (2,2) or (N,2,2)
    '''
    if boxes.ndim == 1:
        assert cropping_params.ndim == 2
        scale, translation = cropping_params
    elif boxes.ndim == 2:
        if cropping_params.ndim == 2:
            cropping_params = np.tile(np.expand_dims(cropping_params, axis=0), (boxes.shape[0], 1, 1))
        else:
            assert cropping_params.ndim == 3
        scale, translation = (np.squeeze(p, axis=1) for p in np.split(cropping_params, 2, axis=1))
    else:
        raise ValueError(f"Invalid boxes shape: {boxes.shape}")
    return bbox_scale_and_translate(boxes, scale, translation)


def reverse_siamfc_cropping_params(cropping_params: np.ndarray) -> np.ndarray:
    if cropping_params.ndim == 2:
        scale, translation = cropping_params
    else:
        scale, translation = (np.squeeze(p, axis=1) for p in np.split(cropping_params, 2, axis=-2))
    return np.stack(reverse_scale_and_translation_parameters(scale, translation), axis=-2)


def scale_siamfc_cropping_params(cropping_params: np.ndarray, old_output_size: np.ndarray, new_output_size: np.ndarray):
    '''
    cropping_params: (2, 2) or (N, 2, 2)
    old_output_size: (2,) or (N, 2)
    new_output_size: (2,) or (N, 2)
    '''
    scale_factor = new_output_size / old_output_size
    if cropping_params.ndim == 2:
        assert scale_factor.ndim == 1
        return cropping_params * np.expand_dims(scale_factor, axis=0)
    elif cropping_params.ndim == 3:
        if scale_factor.ndim == 1:
            return cropping_params * np.expand_dims(scale_factor, axis=(0, 1))
        elif scale_factor.ndim == 2:
            return cropping_params * np.expand_dims(scale_factor, axis=1)
        else:
            raise ValueError(f"Invalid scale_factor shape: {scale_factor.shape}")
    else:
        raise ValueError(f"Invalid cropping_params shape: {cropping_params.shape}")
