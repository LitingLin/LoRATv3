import numpy as np
import torch
from timm.layers import to_2tuple

from trackit.core.utils.region import build_region, describe_search_region
from trackit.miscellanies.printing import pretty_format
from ....components.post_process.builder import build_post_process
from .relocation import TargetRelocation
from .template_selection import build_template_selection
from .templates import Templates
from .tracking_pipeline import LoRATv3_TrackingPipeline

_KEYS = {'type', 'num_templates', 'iou_score_threshold', 'min_object_size', 'post_process', 'template_selection'}
_OPTIONAL_KEYS = {'relocation'}
_RELOCATION_KEYS = {'presence_score_threshold', 'history'}


def build_LoRATv3_tracking_pipeline(pipeline_config: dict, config: dict, device: torch.device):
    common_config = config['common']
    print('pipeline: LoRATv3')
    print(pretty_format(pipeline_config, indent_level=1))
    keys = set(pipeline_config)
    assert _KEYS <= keys <= _KEYS | _OPTIONAL_KEYS, \
        f'pipeline: missing keys {sorted(_KEYS - keys)}, unknown keys {sorted(keys - _KEYS - _OPTIONAL_KEYS)}'

    # the search region of training and evaluation (common.search_region); min_object_size: the previous box's sides
    # are raised to it first
    interpolation = common_config['interpolation_mode'], common_config['interpolation_align_corners']
    search_region = build_region(common_config['search_region'], common_config['search_region_size'],
                                 common_config['search_region_feat_size'], *interpolation)
    print(f'pipeline: {describe_search_region(search_region)}')
    min_object_size = np.array(to_2tuple(pipeline_config['min_object_size']), dtype=float)

    relocation = view_post_process = None
    if 'relocation' in pipeline_config:
        assert pipeline_config['relocation'] is not None, \
            'relocation: null; leave the key out to track without relocation'
        relocation_config = pipeline_config['relocation']
        assert set(relocation_config) <= _RELOCATION_KEYS, \
            f'relocation: unknown keys {sorted(set(relocation_config) - _RELOCATION_KEYS)}'
        relocation = TargetRelocation(search_region, min_object_size, pipeline_config['iou_score_threshold'],
                                      **relocation_config)
        view_post_process = build_post_process(dict(pipeline_config['post_process'], window_penalty=0.), common_config,
                                               device)

    template_selection = build_template_selection(pipeline_config['template_selection'],
                                                  pipeline_config['num_templates'])
    # the online templates: common.template_region, as in training
    template_region = build_region(common_config['template_region'], common_config['template_size'], None,
                                   *interpolation)
    templates = Templates(template_region, common_config['normalization'], template_selection.capacity)
    return LoRATv3_TrackingPipeline(device, search_region, min_object_size, templates, template_selection,
                                    pipeline_config['iou_score_threshold'],
                                    build_post_process(pipeline_config['post_process'], common_config, device),
                                    common_config['normalization'], relocation, view_post_process)
