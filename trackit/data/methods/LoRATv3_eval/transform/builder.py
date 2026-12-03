import torch

from trackit.core.utils.region import build_region
from trackit.miscellanies.printing import pretty_format


def build_data_transform(transform_config: dict, config: dict,
                         device: torch.device = torch.device('cpu'),
                         dtype: torch.dtype = torch.float32):
    """transform {type: 'default', decode_on_device (optional, False)}; z_0 is cropped with common.template_region
    {area_factor, size_formula} (core/utils/region.py) on common.template_size"""
    common_config = config['common']
    print('transform config:\n' + pretty_format(transform_config, indent_level=1))
    if transform_config['type'] == 'default':
        from .default import TrackerEval_DefaultDataTransform
        unknown_keys = set(transform_config) - {'type', 'decode_on_device'}
        assert len(unknown_keys) == 0, f'LoRATv3_eval transform: unknown keys {sorted(unknown_keys)}'
        template_region = build_region(common_config['template_region'], common_config['template_size'], None,
                                       common_config['interpolation_mode'],
                                       common_config['interpolation_align_corners'])
        return TrackerEval_DefaultDataTransform(template_region, common_config['normalization'], device, dtype,
                                                transform_config.get('decode_on_device', False))
    else:
        raise ValueError(f"Unsupported transform type: {transform_config['type']}")
