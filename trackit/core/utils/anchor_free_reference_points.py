import torch
from typing import Tuple, Optional


def get_anchor_free_reference_points(map_size: Tuple[int, int], normalized: bool = True,
                                     device: Optional[torch.device] = None):
    '''
        Args:
            map_size (Tuple[int, int]): (W, H) feature map size
            normalized (bool): whether to normalize the reference points to (0, 1)
            device (torch.device): where to create them (default: CPU)
        Returns:
            torch.Tensor: (H, W, 2) reference points
    '''
    w_ref_points = torch.linspace(0.5, map_size[0] - 0.5, map_size[0], device=device)
    h_ref_points = torch.linspace(0.5, map_size[1] - 0.5, map_size[1], device=device)
    if normalized:
        w_ref_points /= map_size[0]
        h_ref_points /= map_size[1]
    # generate response map reference points
    w_ref_points, h_ref_points = torch.meshgrid(w_ref_points, h_ref_points, indexing='xy')
    ref_points = torch.stack((w_ref_points, h_ref_points), dim=-1)
    return ref_points  # (H, W, 2)
