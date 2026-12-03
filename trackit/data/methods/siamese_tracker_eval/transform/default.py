import torch
import numpy as np
from typing import Tuple, Optional

from trackit.data.protocol.eval_input import TrackerEvalData_TaskDesc, TrackerEvalData_FrameData
from trackit.core.utils.siamfc_cropping import get_siamfc_cropping_params, apply_siamfc_cropping
from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.miscellanies.image.pil_interop import from_pil_image
from trackit.miscellanies.image.io import find_jpeg_frame_header

from .. import SiameseTrackerEvalDataWorker_Task
from . import SiameseTrackerEval_DataTransform


class SiameseTrackerEval_DefaultDataTransform(SiameseTrackerEval_DataTransform):
    def __init__(self, template_size: Tuple[int, int], template_area_factor: float,
                 with_full_template_image: bool,
                 interpolation_mode: str, interpolation_align_corners: bool,
                 norm_stats_dataset_name: str,
                 device: torch.device = torch.device('cpu'),
                 dtype: torch.dtype = torch.float32,
                 decode_on_device: bool = False):
        self.template_size = np.array(template_size)
        self.template_area_factor = template_area_factor
        self.with_full_template_image = with_full_template_image
        self.interpolation_mode = interpolation_mode
        self.interpolation_align_corners = interpolation_align_corners
        self.image_normalize_transform_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.device = device
        self.dtype = dtype
        # The tracked frame travels as its JPEG file bytes (input_data['image_bytes'], tens of KB) instead of a decoded
        # (C, H, W) uint8 tensor (megabytes copied worker -> shared memory -> pinned memory -> GPU); the data loader
        # decodes it on the GPU (nvjpeg, see pipelines/utils/image_bytes.py). Frames that are not JPEG, or whose source
        # does not keep the file bytes, are decoded here as usual. The init frame is unaffected.
        self.decode_on_device = decode_on_device

    def __call__(self, task: SiameseTrackerEvalDataWorker_Task) -> TrackerEvalData_TaskDesc:
        dtype = self.dtype
        init_frame_data = None
        if task.do_tracker_init is not None:
            z_image = task.do_tracker_init.get_image()
            z_image = torch.from_numpy(z_image)
            z_image = torch.permute(z_image, (2, 0, 1))
            z_image = z_image.to(self.device)

            z_bbox = task.do_tracker_init.gt_bbox

            template_curation_parameter = get_siamfc_cropping_params(z_bbox, self.template_area_factor, self.template_size)

            z, z_image_mean, template_curation_parameter = apply_siamfc_cropping(
                z_image.to(torch.float32), self.template_size, template_curation_parameter,
                self.interpolation_mode, self.interpolation_align_corners)

            z.div_(255.)
            self.image_normalize_transform_(z)

            input_data = {'curated_image': z.to(dtype), 'image_mean': z_image_mean,
                          'curation_parameter': template_curation_parameter}
            if self.with_full_template_image:
                input_data['image'] = z_image
            if task.do_tracker_init.gt_mask is not None:
                input_data['mask'] = torch.from_numpy(from_pil_image(task.do_tracker_init.gt_mask))
            init_frame_data = TrackerEvalData_FrameData(task.do_tracker_init.frame_index,
                                                        task.do_tracker_init.gt_bbox,
                                                        task.do_tracker_init.gt_mask,
                                                        input_data)

        track_frame_data = None
        if task.do_tracker_track is not None:
            frame = task.do_tracker_track
            image_bytes = _get_jpeg_bytes(frame) if self.decode_on_device else None
            if image_bytes is not None:
                input_data = {'image_bytes': image_bytes}
            else:
                x_image = frame.get_image()
                x_image = torch.from_numpy(x_image)
                x_image = torch.permute(x_image, (2, 0, 1))
                x_image = x_image.to(self.device)
                input_data = {'image': x_image}
            track_frame_data = TrackerEvalData_FrameData(frame.frame_index, frame.gt_bbox, frame.gt_mask, input_data)
        return TrackerEvalData_TaskDesc(task.task_index, task.do_task_creation,
                                        init_frame_data, track_frame_data,
                                        task.do_task_finalization)


_JPEG_SIGNATURE = b'\xff\xd8\xff'


def _get_jpeg_bytes(frame_context) -> Optional[bytes]:
    """The frame's file bytes when the source keeps them and they are JPEG (what the device-side decoder handles).
    A sequential (SOF0 / SOF1) grayscale JPEG gets its sampling factor set to 1x1: nvjpeg decodes a 2x2 factor to
    misplaced 8x8 blocks (the frames of 19 OTB100 sequences), while a single-component scan is coded one 8x8 block per
    MCU whatever the factor (T.81 A.2.2), so no pixel changes. Progressive files (decoded correctly), invalid factors
    and bytes whose frame header does not parse are shipped as they are."""
    if frame_context.get_raw_bytes is None:
        return None
    raw_bytes = frame_context.get_raw_bytes()
    if raw_bytes is None or bytes(raw_bytes[:3]) != _JPEG_SIGNATURE:
        return None
    image_bytes = bytes(raw_bytes)
    sof = find_jpeg_frame_header(image_bytes)
    # frame header: FF Cn, length (2), precision, height (2), width (2), Nf, then per component Ci, Hi << 4 | Vi, Tqi
    if sof >= 0 and sof + 13 <= len(image_bytes) and image_bytes[sof + 1] in (0xC0, 0xC1) and image_bytes[sof + 9] == 1:
        h, v = image_bytes[sof + 11] >> 4, image_bytes[sof + 11] & 15
        if (h, v) != (1, 1) and 1 <= h <= 4 and 1 <= v <= 4:
            image_bytes = image_bytes[:sof + 11] + b'\x11' + image_bytes[sof + 12:]
    return image_bytes
