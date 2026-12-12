from dataclasses import dataclass
import numpy as np
import torch
from PIL import Image
from typing import Callable, Optional
from trackit.data.protocol.eval_input import SequenceInfo


@dataclass(frozen=True)
class SiameseTrackerEvalDataWorker_FrameContext:
    frame_index: int
    get_image: Callable[[], torch.Tensor]  # (C, H, W) uint8 RGB
    gt_bbox: Optional[np.ndarray]
    gt_mask: Optional[Image.Image]
    get_raw_bytes: Optional[Callable[[], Optional[bytes]]] = None  # the image file (encoded), when the source keeps it


@dataclass(frozen=True)
class SiameseTrackerEvalDataWorker_Task:
    task_index: int
    do_task_creation: Optional[SequenceInfo]
    do_tracker_init: Optional[SiameseTrackerEvalDataWorker_FrameContext]
    do_tracker_track: Optional[SiameseTrackerEvalDataWorker_FrameContext]
    do_task_finalization: bool
