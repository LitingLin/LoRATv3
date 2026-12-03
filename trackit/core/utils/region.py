"""Regions cropped from the frame around a box, for tracking and training: the templates and the search region.

A region has N x N patches of size P: size = (NP, NP) pixels as (W, H). Around a box of width w, height h and center c,
the side S follows the size formula with the area factor a:
- 'sqrt_area': S = a sqrt(w h) (Eq. 1), the search region and its relocation views;
- 'context': S = sqrt((w + p) (h + p)) with the context p = (a - 1) (w + h) / 2 (SiamFC), the templates.
The frame is scaled by the scale factor s = NP / S. Cropping parameters (2, 2): [s, t] per axis (x, y) with
t = NP / 2 - s c, so that a frame coordinate x lands at s x + t in the uniform region (the SiamFC cropping).

The paper's uniform and foveated search regions (Sec. 3.3) are a UniformRegion and a FoveatedRegion used as the search
region. Under 'sqrt_area', the search region's size formula, the area factor a of a foveated region is its extent: its
N x N patches cover the side S of a large image, which the warp crops and downsamples in one step. The patch-level warp
downsamples patch k by its patch size d_k along the patch edges, and the smooth warp downsamples continuously. Both keep
the resolution of the large image at the center: the region's scale factor and cropping parameters are those of the
uniform region at the center area factor a / side_factor, of side S / side_factor, where the side factor is the mean of
the d_k (the smooth warp takes it as given). Along each axis, the coordinate mapping f gives T_x of Eq. 3 and 4 at the
pixel coordinate u in [0, NP): f(u_bar) = (T_x(u) - c_x) / (S / (2 side_factor)) at the normalized position
u_bar = 2 u / NP - 1 in [-1, 1], with c the center of the region (T_y alike):
- patch-level warp: f is piecewise linear with the slope d_k in patch k, which covers d_k P pixels of the large image
  (the patch sizes of Eq. 2);
- smooth warp: f(u_bar) = u_bar (1 + (side_factor - 1) u_bar^2).
"""
from typing import Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from trackit.core.operator.numpy.bbox.format import bbox_get_width_and_height, bbox_get_center_point, \
    bbox_xyxy_to_cxcywh, bbox_cxcywh_to_xyxy
from trackit.core.operator.numpy.bbox.utility.image import get_image_center_point
from trackit.core.utils.siamfc_cropping import apply_siamfc_cropping, apply_siamfc_cropping_cv2, \
    apply_siamfc_cropping_to_boxes, reverse_siamfc_cropping_params, _CV2_INTERPOLATION


class Region:
    """The geometry shared by the uniform and the foveated region. State: the size, the area factor a, the size
    formula ('sqrt_area' or 'context'), the interpolation and center_area_factor, the area factor of the region's
    cropping parameters (a / side_factor; a for the uniform region); the box and the cropping parameters are
    arguments"""
    side_factor = 1.  # the side in units of the side at center_area_factor

    def __init__(self, size: Sequence[int], area_factor: float, size_formula: str,
                 interpolation_mode: str = 'bilinear', align_corners: bool = False):
        assert size_formula in ('sqrt_area', 'context'), \
            f"region: size_formula 'sqrt_area' or 'context', got {size_formula}"
        self.size = np.array(size)  # (W, H), int64 from the config list
        self.size.flags.writeable = False
        self.area_factor = area_factor
        self.center_area_factor = area_factor
        self.size_formula = size_formula
        self.interpolation_mode = interpolation_mode
        self.align_corners = align_corners

    def scale_factor(self, box: np.ndarray, area_factor: Optional[float] = None) -> np.ndarray:
        """(2,) s = NP / S of the box (xyxy) under the size formula; area_factor: a, center_area_factor when None"""
        a = self.center_area_factor if area_factor is None else area_factor
        wh = bbox_get_width_and_height(box)
        if self.size_formula == 'sqrt_area':
            return np.sqrt(self.size.prod() / (a * a * wh.prod())).repeat(2)
        area = wh + (a - 1) * (wh.sum() * 0.5)  # 'context': (w + p, h + p)
        return np.sqrt(self.size.prod() / area.prod()).repeat(2)

    def get_cropping_params(self, box: np.ndarray, area_factor: Optional[float] = None,
                            min_object_size: Optional[np.ndarray] = None) -> np.ndarray:
        """(2, 2) cropping parameters of the region centered on the box (xyxy), at area_factor (center_area_factor
        when None); min_object_size (2,): the sides of the box are first raised to it around its center (the tracking
        clamp of the previous box)"""
        if min_object_size is not None:
            box = bbox_xyxy_to_cxcywh(box)
            box[2:4] = np.maximum(box[2:4], min_object_size)
            box = bbox_cxcywh_to_xyxy(box)
        scale = self.scale_factor(box, area_factor)
        return np.stack((scale, get_image_center_point(self.size) - bbox_get_center_point(box) * scale), axis=0)

    def place_target(self, box: np.ndarray, cropping_params: np.ndarray, u_bar: np.ndarray) -> np.ndarray:
        """(2, 2) cropping parameters with the scale factor of cropping_params that place the box center at the
        normalized position u_bar (2,)"""
        size = np.asarray(self.size, dtype=np.float64)
        scale = np.asarray(cropping_params[0], dtype=np.float64)
        center = (box[:2] + box[2:]) / 2 - size / 2 / scale * self.coordinate_mapping(u_bar)
        return np.stack((scale, size / 2 - center * scale))

    @property
    def covering_area_factor(self) -> float:
        """the area factor of the uniform region covering the same region: a, the extent, which needs 'sqrt_area'
        when side_factor > 1 (the context side does not scale with a)"""
        assert self.side_factor == 1. or self.size_formula == 'sqrt_area', \
            f"region: no covering area factor for side_factor {self.side_factor} with size_formula {self.size_formula}"
        return self.area_factor

    def coordinate_mapping(self, u_bar: np.ndarray) -> np.ndarray:
        """the frame offset from the center in units of the half side at center_area_factor, at the normalized position
        u_bar in [-1, 1]"""
        raise NotImplementedError

    def from_covering(self, cropping_params: np.ndarray) -> np.ndarray:
        """(..., 2, 2) cropping parameters of this region from those of the uniform region covering the same region"""
        raise NotImplementedError

    def crop(self, image: torch.Tensor, cropping_params: np.ndarray, image_mean: Optional[torch.Tensor] = None,
             out: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, np.ndarray]:
        """(C, H, W) frame of any dtype, on its device -> (the (C, NP, NP) region, in out or a new float tensor; the
        cropping parameters as realized); outside the frame: image_mean, the exact mean when None"""
        raise NotImplementedError

    def crop_cv2(self, image: np.ndarray, cropping_params: np.ndarray, image_mean: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """(H, W, C) uint8 frame -> ((NP, NP, C) uint8 region, the cropping parameters as given); outside the frame:
        image_mean, the exact mean when None"""
        raise NotImplementedError

    def boxes_to_frame(self, boxes: np.ndarray, cropping_params: np.ndarray) -> np.ndarray:
        """boxes (4,) or (n, 4) xyxy in region pixels -> frame pixels; cropping_params (2, 2) or (n, 2, 2)"""
        raise NotImplementedError

    def boxes_from_frame(self, boxes: np.ndarray, cropping_params: np.ndarray) -> np.ndarray:
        """boxes (4,) or (n, 4) xyxy in frame pixels -> region pixels; cropping_params (2, 2) or (n, 2, 2)"""
        raise NotImplementedError


class UniformRegion(Region):
    """The uniform region: the crop-and-resize operation of the SiamFC cropping, core/utils/siamfc_cropping.py"""
    def coordinate_mapping(self, u_bar):
        return np.asarray(u_bar, dtype=np.float64)

    def from_covering(self, cropping_params):
        return cropping_params

    def crop(self, image, cropping_params, image_mean=None, out=None):
        """the pixel-aligned crop: the realized cropping parameters are float32"""
        output, _, cropping_params = apply_siamfc_cropping(image, self.size, cropping_params, self.interpolation_mode,
                                                           self.align_corners, image_mean, out_image=out)
        return output, cropping_params

    def crop_cv2(self, image, cropping_params, image_mean=None):
        """cv2.warpAffine with the cropping parameters as given"""
        output, _, cropping_params = apply_siamfc_cropping_cv2(image, self.size, cropping_params,
                                                               self.interpolation_mode, image_mean)
        return output, cropping_params

    def boxes_to_frame(self, boxes, cropping_params):
        return apply_siamfc_cropping_to_boxes(boxes, reverse_siamfc_cropping_params(cropping_params))

    def boxes_from_frame(self, boxes, cropping_params):
        return apply_siamfc_cropping_to_boxes(boxes, cropping_params)


class FoveatedRegion(Region):
    """The foveated region: N x N patches that, under 'sqrt_area', cover the extent area_factor of a large image, which
    the warp downsamples, keeping its resolution at the center; the cropping parameters are those of the uniform region
    at the center area factor area_factor / side_factor. warp 'patch_level': patch k downsamples by its patch size d_k;
    patch_sizes holds the N patch sizes in units of P (Eq. 2), taken as given: positive, symmetric and 1 at the center;
    num_patches (N, N) checks their number, and side_factor is their mean. warp 'smooth': side_factor (the mapping of
    the module docstring), no patch sizes"""
    def __init__(self, size: Sequence[int], area_factor: float, size_formula: str, warp: str = 'patch_level',
                 patch_sizes: Optional[Sequence[float]] = None, side_factor: Optional[float] = None,
                 num_patches: Optional[Sequence[int]] = None, interpolation_mode: str = 'bilinear',
                 align_corners: bool = False):
        super().__init__(size, area_factor, size_formula, interpolation_mode, align_corners)
        assert warp in ('patch_level', 'smooth'), f'foveated region: unknown warp {warp}'
        assert not align_corners, 'foveated region: align_corners must be false (pixel-edge coordinates)'
        self.warp = warp
        self.patch_sizes = None
        if warp == 'smooth':
            assert patch_sizes is None and side_factor is not None, \
                'foveated region: the smooth warp takes side_factor and no patch sizes'
            self.side_factor = float(side_factor)
        else:
            assert side_factor is None, \
                'foveated region: the patch-level warp takes the patch sizes, and its side factor is their mean'
            d = np.array(patch_sizes, dtype=np.float64)
            assert d.ndim == 1 and len(d) > 0 and np.all(d > 0) and np.allclose(d, d[::-1]) and \
                d[len(d) // 2] == 1., f'patch sizes: positive, symmetric and 1 at the center, got {patch_sizes}'
            assert num_patches is None or len(d) == num_patches[0] == num_patches[1], \
                f'{len(d)} patch sizes on {num_patches[0]} x {num_patches[1]} patches'
            d.flags.writeable = False
            self.patch_sizes = d
            self.side_factor = float(d.mean())
            n = len(d)
            self._boundaries = np.linspace(-1., 1., n + 1)  # u_bar at the patch boundaries
            # f at the patch boundaries
            self._boundary_offsets = np.concatenate(([0.], np.cumsum(d * (2. / n)))) - d.sum() / n
        assert self.side_factor > 1., f'foveated region: side_factor must be > 1, got {self.side_factor}'
        self.center_area_factor = area_factor / self.side_factor

    def coordinate_mapping(self, u_bar):
        u_bar = np.asarray(u_bar, dtype=np.float64)
        if self.patch_sizes is None:
            return u_bar * (1. + (self.side_factor - 1.) * u_bar * u_bar)
        d = self.patch_sizes
        k = np.clip(np.nan_to_num(np.floor((u_bar + 1.) * (len(d) / 2.))), 0, len(d) - 1).astype(np.int64)  # patch
        return self._boundary_offsets[k] + d[k] * (u_bar - self._boundaries[k])

    def inverse_coordinate_mapping(self, offset: np.ndarray) -> np.ndarray:
        """u_bar with coordinate_mapping(u_bar) = offset (smooth warp: the real root of the cubic, Cardano)"""
        offset = np.asarray(offset, dtype=np.float64)
        if self.patch_sizes is None:
            p = 1. / (self.side_factor - 1.)
            q = -offset / (self.side_factor - 1.)
            disc = np.sqrt(q * q / 4. + p ** 3 / 27.)
            return np.cbrt(-q / 2. + disc) + np.cbrt(-q / 2. - disc)
        d = self.patch_sizes
        k = np.clip(np.searchsorted(self._boundary_offsets, offset, side='right') - 1, 0, len(d) - 1)
        return self._boundaries[k] + (offset - self._boundary_offsets[k]) / d[k]

    def _center_and_half_side(self, cropping_params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(..., 2) the frame point at the region center and (..., 2) the half side at center_area_factor in frame
        pixels"""
        scale, translation = cropping_params[..., 0, :], cropping_params[..., 1, :]
        half = np.asarray(self.size, dtype=np.float64) / 2.
        return (half - translation) / scale, half / scale

    def from_covering(self, cropping_params):
        """the same center, side_factor x the scale factor"""
        center, _ = self._center_and_half_side(np.asarray(cropping_params, dtype=np.float64))
        scale = cropping_params[..., 0, :] * self.side_factor
        translation = np.asarray(self.size, dtype=np.float64) / 2. - center * scale
        return np.stack((scale, translation), axis=-2)

    def frame_coordinates(self, cropping_params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """T_x (W,) and T_y (H,) at the pixel centers of the region, in frame coordinates (pixel i spans [i, i + 1))"""
        out_w, out_h = int(self.size[0]), int(self.size[1])
        center, half_side = self._center_and_half_side(np.asarray(cropping_params, dtype=np.float64))
        xs = center[0] + half_side[0] * self.coordinate_mapping(((np.arange(out_w) + 0.5) - out_w / 2.) / (out_w / 2.))
        ys = center[1] + half_side[1] * self.coordinate_mapping(((np.arange(out_h) + 0.5) - out_h / 2.) / (out_h / 2.))
        return xs, ys

    def crop(self, image, cropping_params, image_mean=None, out=None):
        """the patch-level (or smooth) warp with grid_sample on the part of the frame the samples touch: the cropping
        parameters are returned as given"""
        assert image.ndim == 3
        channels, height, width = image.shape
        compute_dtype = image.dtype if image.is_floating_point() else torch.float32
        if image_mean is None:
            image_mean = torch.mean(image, dim=(-2, -1), dtype=compute_dtype)
        xs, ys = self.frame_coordinates(cropping_params)
        out_w, out_h = len(xs), len(ys)
        if out is None:
            out = torch.empty((channels, out_h, out_w), dtype=compute_dtype, device=image.device)
        output = out.squeeze(0) if out.ndim == 4 else out
        # the frame pixels the samples touch (bilinear: the neighbors of each sample)
        x0, x1 = int(np.clip(np.floor(xs.min() - 1), 0, width)), int(np.clip(np.ceil(xs.max() + 1), 0, width))
        y0, y1 = int(np.clip(np.floor(ys.min() - 1), 0, height)), int(np.clip(np.ceil(ys.max() + 1), 0, height))
        output[:] = image_mean.view(-1, 1, 1).to(output.dtype)
        if x1 <= x0 or y1 <= y0:
            return output, cropping_params
        frame_part = image[:, y0: y1, x0: x1].to(compute_dtype) - image_mean.view(-1, 1, 1).to(compute_dtype)
        gx = torch.as_tensor((xs - x0) / (x1 - x0) * 2. - 1., dtype=compute_dtype, device=image.device)
        gy = torch.as_tensor((ys - y0) / (y1 - y0) * 2. - 1., dtype=compute_dtype, device=image.device)
        grid = torch.stack(torch.meshgrid(gy, gx, indexing='ij')[::-1], dim=-1).unsqueeze(0)  # (1, H, W, 2) as (x, y)
        sampled = F.grid_sample(frame_part.unsqueeze(0), grid, mode=self.interpolation_mode, padding_mode='zeros',
                                align_corners=False)[0]
        output.add_(sampled.to(output.dtype))
        return output, cropping_params

    def crop_cv2(self, image, cropping_params, image_mean=None):
        """the warp with cv2.remap"""
        import cv2
        assert image.ndim == 3 and image.dtype == np.uint8
        if image_mean is None:
            image_mean = image.reshape(-1, image.shape[2]).mean(axis=0, dtype=np.float64).astype(np.float32)
        xs, ys = self.frame_coordinates(cropping_params)
        # cv2 addresses pixel centers: pixel i is at i, its edges at i +- 0.5
        map_x = np.broadcast_to((xs - 0.5).astype(np.float32)[None, :], (len(ys), len(xs)))
        map_y = np.broadcast_to((ys - 0.5).astype(np.float32)[:, None], (len(ys), len(xs)))
        output = cv2.remap(image, np.ascontiguousarray(map_x), np.ascontiguousarray(map_y),
                           interpolation=_CV2_INTERPOLATION[self.interpolation_mode], borderMode=cv2.BORDER_CONSTANT,
                           borderValue=tuple(float(v) for v in image_mean))
        return output, cropping_params

    def boxes_to_frame(self, boxes, cropping_params):
        """each edge on its own axis (the warp is separable and monotone)"""
        boxes = np.asarray(boxes, dtype=np.float64)
        center, half_side = self._center_and_half_side(np.asarray(cropping_params, dtype=np.float64))
        half = np.asarray(self.size, dtype=np.float64) / 2.
        out = np.empty_like(boxes)
        for k in range(2):  # x, then y: the edges k and k + 2
            for j in (k, k + 2):
                out[..., j] = center[..., k] + half_side[..., k] * self.coordinate_mapping(
                    (boxes[..., j] - half[k]) / half[k])
        return out

    def boxes_from_frame(self, boxes, cropping_params):
        boxes = np.asarray(boxes, dtype=np.float64)
        center, half_side = self._center_and_half_side(np.asarray(cropping_params, dtype=np.float64))
        half = np.asarray(self.size, dtype=np.float64) / 2.
        out = np.empty_like(boxes)
        for k in range(2):
            for j in (k, k + 2):
                out[..., j] = half[k] + half[k] * self.inverse_coordinate_mapping(
                    (boxes[..., j] - center[..., k]) / half_side[..., k])
        return out


_FOVEATED_KEYS = {'patch_level': {'warp', 'patch_sizes'}, 'smooth': {'warp', 'side_factor'}}  # the keys of each warp


def build_region(config: dict, size: Sequence[int], num_patches: Optional[Sequence[int]] = None,
                 interpolation_mode: str = 'bilinear', align_corners: bool = False) -> Region:
    """config {area_factor, size_formula} and optionally foveated, exactly {warp: 'patch_level', patch_sizes} or
    {warp: 'smooth', side_factor}; without foveated a uniform region. size (W, H) in pixels; num_patches (N, N):
    checks the number of patch sizes"""
    keys, required = set(config), {'area_factor', 'size_formula'}
    assert required <= keys <= required | {'foveated'}, \
        f'region: missing keys {sorted(required - keys)}, unknown keys {sorted(keys - required - {"foveated"})}'
    foveated = config.get('foveated', None)
    if foveated is None:
        return UniformRegion(size, config['area_factor'], config['size_formula'], interpolation_mode, align_corners)
    keys, warp = set(foveated), foveated.get('warp', None)
    expected = _FOVEATED_KEYS.get(warp, {'warp'})
    assert warp in _FOVEATED_KEYS and keys == expected, \
        f"region: foveated is {{warp: 'patch_level', patch_sizes}} or {{warp: 'smooth', side_factor}}; warp {warp}, " \
        f"missing keys {sorted(expected - keys)}, unknown keys {sorted(keys - expected)}"
    return FoveatedRegion(size, config['area_factor'], config['size_formula'], warp, foveated.get('patch_sizes'),
                          foveated.get('side_factor'), num_patches, interpolation_mode, align_corners)


def describe_search_region(region: Region) -> str:
    """the search region as the training transform and the tracking pipeline print it"""
    text = f'area factor {region.area_factor}, size formula {region.size_formula}'
    if not isinstance(region, FoveatedRegion):
        return f'uniform search region, {text}'
    if region.patch_sizes is None:
        return f'foveated search region, {text}, side factor {region.side_factor}, smooth warp'
    return f'foveated search region, {text}, patch sizes {np.round(region.patch_sizes, 3).tolist()}'
