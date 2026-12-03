import numpy as np
import torch

from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.core.utils.region import Region


class SearchRegionBatch:
    """The search region crops of one model call, row by row: the crops ((rows, 3, H, W) float32 on the device) and
    their cropping parameters (float64). Every row, a tracked frame or a relocation view, is cropped with the one
    search region"""
    def __init__(self, region: Region, max_rows: int, device: torch.device, norm_stats_dataset_name: str):
        self.region = region
        self.images = torch.full((max_rows, 3, int(region.size[1]), int(region.size[0])), float('nan'),
                                 dtype=torch.float, device=device)
        self.cropping_params = np.full((max_rows, 2, 2), float('nan'), dtype=np.float64)
        self.normalize_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)

    def crop(self, row: int, image: torch.Tensor, cropping_params: np.ndarray, image_mean: torch.Tensor):
        """crops the (C, H, W) frame into row, padded with image_mean; keeps the cropping parameters as realized"""
        self.cropping_params[row] = self.region.crop(image, cropping_params, image_mean, out=self.images[row])[1]

    def take(self, row: int, view_row: int):
        """an accepted view: its cropping parameters map the frame's output"""
        self.cropping_params[row] = self.cropping_params[view_row]

    def model_input(self, num_rows: int, dtype: torch.dtype) -> torch.Tensor:
        """the first num_rows crops divided by 255 and normalized in float32, then in dtype"""
        x = self.images[: num_rows] / 255.
        self.normalize_(x)
        return x.to(dtype)

    def boxes_to_frame(self, boxes: np.ndarray, num_rows: int) -> np.ndarray:
        """(num_rows, 4) float64 boxes (xyxy) in the first num_rows crops -> frame pixels"""
        return self.region.boxes_to_frame(boxes, self.cropping_params[: num_rows])
