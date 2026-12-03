from typing import Callable, Optional, Sequence
import numpy as np
import torch
from timm.layers import to_2tuple

from trackit.core.runtime.build_context import BuildContext
from trackit.core.utils.region import Region, UniformRegion, build_region, describe_search_region
from trackit.miscellanies.printing import pretty_format
from .plugin.builder import build_plugins
from trackit.data.methods.siamese_tracker_train.transform.default.augmentation.builder import build_augmentation_pipeline
from .processor import DataProcessor, DataProcessorBatchCollator, DataProcessorLoggingHook, RegionCropping

# the keys of the cropping blocks: a template block holds the jitter and size limits of its crop, the search region
# block also the periphery placement (the regions are common.template_region and common.search_region)
_JITTER_KEYS = {'scale_jitter', 'translation_jitter', 'min_object_size', 'max_object_size', 'min_object_ratio',
                'max_object_ratio'}
_SEARCH_REGION_KEYS = _JITTER_KEYS | {'periphery_placement_probability', 'periphery_reference'}


def _check_keys(config: dict, required: set, allowed: set, where: str):
    keys = set(config)
    assert required <= keys <= allowed, \
        f'{where}: missing keys {sorted(required - keys)}, unknown keys {sorted(keys - allowed)}'


def _region_cropping(region: Region, config: dict, periphery_placement_probability: float = 0.,
                     periphery_reference: Optional[Region] = None) -> RegionCropping:
    """the cropping of the region with the jitter and the size limits of the config block"""
    return RegionCropping(region, config.get('scale_jitter', 0.), config.get('translation_jitter', 0.),
                          np.array(to_2tuple(config.get('min_object_size', (0., 0.)))),
                          np.array(to_2tuple(config.get('max_object_size', (float("inf"), float("inf"))))),
                          config.get('min_object_ratio', 0.), config.get('max_object_ratio', 1.),
                          periphery_placement_probability, periphery_reference)


def _build_template_cropping(config: dict, common_config: dict) -> RegionCropping:
    """cropping.template: the region common.template_region {area_factor, size_formula} of the template size, with the
    jitter and size limits of the block"""
    _check_keys(config, set(), _JITTER_KEYS, 'cropping.template')
    region = build_region(common_config['template_region'], common_config['template_size'], None,
                          common_config['interpolation_mode'], common_config['interpolation_align_corners'])
    return _region_cropping(region, config)


def _build_search_region_cropping(config: dict, search_region: Region, num_patches: Sequence[int]) -> RegionCropping:
    """cropping.search_region: the jitter and size limits of the search region, the periphery placement
    probability and periphery_reference (uniform search regions: the foveated block of the region at the search
    region's extent whose periphery positions the placement takes)"""
    _check_keys(config, set(), _SEARCH_REGION_KEYS, 'cropping.search_region')
    periphery_reference = config.get('periphery_reference', None)
    if periphery_reference is not None:
        assert isinstance(search_region, UniformRegion), 'periphery_reference: uniform search regions only'
        periphery_reference = build_region(
            {'area_factor': search_region.area_factor, 'size_formula': search_region.size_formula,
             'foveated': periphery_reference}, search_region.size, num_patches, search_region.interpolation_mode,
            search_region.align_corners)
    return _region_cropping(search_region, config, float(config.get('periphery_placement_probability', 0.)),
                            periphery_reference)


def _build_croppings(config: list | dict, build: Callable[[dict], RegionCropping]
                     ) -> RegionCropping | Sequence[RegionCropping]:
    """the cropping of a config block, or a tuple of them for a list of blocks (one per frame)"""
    if isinstance(config, dict):
        return build(config)
    return tuple(build(sub_config) for sub_config in config)


def build_data_processing_components(transform_config: dict, config: dict, build_context: BuildContext,
                                     dtype: torch.dtype):
    additional_processors, additional_data_collators, additional_host_data_pipelines = (
        build_plugins(transform_config, config, build_context, dtype))

    common_config = config['common']
    cropping_config = transform_config['cropping']
    _check_keys(cropping_config, set(), {'template', 'search_region'}, 'cropping')

    template_cropping = _build_croppings(
        cropping_config['template'], lambda block: _build_template_cropping(block, common_config))
    # the search region of training and evaluation
    num_patches = common_config['search_region_feat_size']
    search_region = build_region(common_config['search_region'], common_config['search_region_size'], num_patches,
                                 common_config['interpolation_mode'], common_config['interpolation_align_corners'])
    search_region_cropping = _build_croppings(
        cropping_config['search_region'],
        lambda block: _build_search_region_cropping(block, search_region, num_patches))

    processor = DataProcessor(
        template_cropping,
        search_region_cropping,
        build_augmentation_pipeline(transform_config['augmentation']),
        common_config['normalization'],
        additional_processors)

    batch_collator = DataProcessorBatchCollator(dtype, additional_data_collators)
    print('transform config:\n', pretty_format(transform_config))
    print('transform: ' + describe_search_region(search_region))
    return processor, batch_collator, (
        DataProcessorLoggingHook(), *additional_host_data_pipelines)
