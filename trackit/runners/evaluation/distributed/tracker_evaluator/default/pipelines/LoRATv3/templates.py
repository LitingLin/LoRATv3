import bisect
from typing import Dict, Hashable, Optional, Set, Tuple
import numpy as np
import torch

from trackit.core.operator.numpy.bbox.rasterize import bbox_rasterize
from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary_
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.core.utils.region import UniformRegion


def _generate_mask(region: UniformRegion, box: np.ndarray, cropping_params: np.ndarray,
                   feat_size: Tuple[int, int]) -> torch.Tensor:
    """the foreground mask of a template crop (cropping_params: of the region) on its token grid (feat_size: W, H),
    (H, W) long: 1 on the tokens of the box (xyxy in the frame), 0 elsewhere"""
    mask = torch.full((feat_size[1], feat_size[0]), 0, dtype=torch.long)
    width, height = region.size.tolist()
    stride = width / feat_size[0], height / feat_size[1]
    cropped_box = region.boxes_from_frame(box, cropping_params)
    bbox_clip_to_image_boundary_(cropped_box, region.size)
    cropped_box[0] /= stride[0]
    cropped_box[1] /= stride[1]
    cropped_box[2] /= stride[0]
    cropped_box[3] /= stride[1]
    cropped_box = bbox_rasterize(cropped_box, dtype=np.int64)
    if bbox_is_valid(cropped_box):
        cropped_box = torch.from_numpy(cropped_box)
        mask[cropped_box[1]: cropped_box[3], cropped_box[0]: cropped_box[2]] = 1
    return mask


class _SequenceTemplates:
    def __init__(self, z_0: torch.Tensor, z_0_feat_mask: torch.Tensor):
        self.crops: Dict[int, torch.Tensor] = {0: z_0}  # frame index -> template crop
        self.frame_indices = [0]  # of the crops, ascending; kept for get() under capacity None
        self.z_0_feat_mask = z_0_feat_mask


class Templates:
    """The template crops of the tracked sequences, on the host in the model's dtype: z_0 (the LoRATv3_eval data
    pipeline's crop of frame 0) with its foreground mask on the template's token grid, and the crops of confident
    frames. region: the uniform region of the templates (SiamFC's context formula at the template area factor), which
    maps z_0's box and crops each confident frame around its box.
    capacity (TemplateSelection.capacity): release() keeps frame 0 and the frames the rule retains, at most capacity + 1
    crops; None: every confident frame stays, and the template at frame index p is the crop of the latest confident
    frame <= p."""
    def __init__(self, region: UniformRegion, norm_stats_dataset_name: str, capacity: Optional[int]):
        self.region = region
        self.normalize_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.capacity = capacity

    def start(self, dtype: torch.dtype, template_feat_size: Tuple[int, int]):
        """dtype: the model's; template_feat_size: (W, H) of the template's token grid"""
        self.dtype = dtype
        self.template_feat_size = template_feat_size
        self.sequences: Dict[Hashable, _SequenceTemplates] = {}

    def stop(self):
        assert len(self.sequences) == 0, 'bug check: templates of unfinished sequences'
        del self.sequences

    def new_sequence(self, task_id: Hashable, init_crop: torch.Tensor, init_box: np.ndarray,
                     init_cropping_params: np.ndarray):
        """init_crop: z_0, normalized, in the model's dtype; init_box (xyxy, frame 0) and init_cropping_params: its box
        and the cropping parameters of the crop"""
        self.sequences[task_id] = _SequenceTemplates(
            torch.as_tensor(init_crop).cpu(),
            _generate_mask(self.region, init_box, init_cropping_params, self.template_feat_size))

    def add(self, task_id: Hashable, frame_index: int, image: torch.Tensor, box: np.ndarray):
        """the crop of the confident frame frame_index ((C, H, W) image; box: xyxy in the frame): cropped on the image's
        device (padded with the frame's mean), divided by 255, normalized and cast to the model's dtype there, then
        moved to the host"""
        sequence = self.sequences[task_id]
        crop, _ = self.region.crop(image, self.region.get_cropping_params(box))
        crop.div_(255.)
        self.normalize_(crop)
        sequence.crops[frame_index] = crop.to(self.dtype).cpu()
        if self.capacity is None:
            sequence.frame_indices.append(frame_index)

    def release(self, task_id: Hashable, retained: Set[int]):
        """keeps the crops of frame 0 and of the retained frames"""
        sequence = self.sequences[task_id]
        held = set(sequence.crops)
        assert retained <= held, f'bug check: the template rule retains frames without a crop {sorted(retained - held)}'
        for frame_index in [i for i in sequence.crops if i != 0 and i not in retained]:
            del sequence.crops[frame_index]
        assert len(sequence.crops) <= self.capacity + 1, \
            f'bug check: {len(sequence.crops)} template crops held, capacity {self.capacity}'

    def holds(self, task_id: Hashable, frame_index: int) -> bool:
        """capacity None: always (a crop of a frame <= frame_index is held)"""
        return self.capacity is None or frame_index in self.sequences[task_id].crops

    def get(self, task_id: Hashable, frame_index: int) -> torch.Tensor:
        sequence = self.sequences[task_id]
        if self.capacity is None:  # the latest confident frame <= frame_index
            frame_index = sequence.frame_indices[bisect.bisect_right(sequence.frame_indices, frame_index) - 1]
        assert frame_index in sequence.crops, f'bug check: frame {frame_index} holds no template crop'
        return sequence.crops[frame_index]

    def z_0_feat_mask(self, task_id: Hashable) -> torch.Tensor:
        return self.sequences[task_id].z_0_feat_mask

    def finish(self, task_id: Hashable):
        del self.sequences[task_id]
