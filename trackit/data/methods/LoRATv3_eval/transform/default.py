import torch
from typing import Optional

from trackit.data.protocol.eval_input import TrackerEvalData_TaskDesc, TrackerEvalData_FrameData
from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.core.utils.region import UniformRegion
from trackit.miscellanies.image.io import find_jpeg_frame_header

from .. import TrackerEvalDataWorker_Task
from . import TrackerEval_DataTransform


class TrackerEval_DefaultDataTransform(TrackerEval_DataTransform):
    """LoRATv3's evaluation input. A frame on the host is moved to the transform's device; a frame on a device stays
    there. Frame 0: z_0, the template region's crop at the ground-truth box from the float32 frame, padded with the
    frame's exact mean, divided by 255, normalized and cast to the data dtype; handed over with that mean (the padding
    of the sequence's search regions) and the cropping parameters as realized. A tracked frame: its JPEG bytes when
    decode_on_device is set and the source keeps them (decoded by pipelines/utils/image_bytes.py, in the data loader on
    CUDA), else the (C, H, W) uint8 frame."""
    def __init__(self, template_region: UniformRegion, norm_stats_dataset_name: str,
                 device: torch.device = torch.device('cpu'),
                 dtype: torch.dtype = torch.float32,
                 decode_on_device: bool = False):
        self.template_region = template_region
        self.image_normalize_transform_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.device = device
        self.dtype = dtype
        self.decode_on_device = decode_on_device

    def __call__(self, task: TrackerEvalDataWorker_Task) -> TrackerEvalData_TaskDesc:
        init_frame_data = None
        if task.do_tracker_init is not None:
            frame = task.do_tracker_init
            image = self._to_device(frame.get_image()).to(torch.float32)
            image_mean = torch.mean(image, dim=(-2, -1), dtype=torch.float32)  # apply_siamfc_cropping's exact mean
            cropping_params = self.template_region.get_cropping_params(frame.gt_bbox)
            z_0, cropping_params = self.template_region.crop(image, cropping_params, image_mean)
            z_0.div_(255.)
            self.image_normalize_transform_(z_0)
            input_data = {'z_0': z_0.to(self.dtype), 'image_mean': image_mean, 'cropping_params': cropping_params}
            init_frame_data = TrackerEvalData_FrameData(frame.frame_index, frame.gt_bbox, frame.gt_mask, input_data)

        track_frame_data = None
        if task.do_tracker_track is not None:
            frame = task.do_tracker_track
            image_bytes = _get_jpeg_bytes(frame) if self.decode_on_device else None
            if image_bytes is not None:
                input_data = {'image_bytes': image_bytes}
            else:
                input_data = {'image': self._to_device(frame.get_image())}
            track_frame_data = TrackerEvalData_FrameData(frame.frame_index, frame.gt_bbox, frame.gt_mask, input_data)
        return TrackerEvalData_TaskDesc(task.task_index, task.do_task_creation,
                                        init_frame_data, track_frame_data,
                                        task.do_task_finalization)

    def _to_device(self, image: torch.Tensor) -> torch.Tensor:
        return image.to(self.device) if image.device.type == 'cpu' else image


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
