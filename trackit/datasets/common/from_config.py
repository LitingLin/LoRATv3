"""Shared yaml (dataset list) -> dataset spec parsing.

Used by both the training-side data source builder
(trackit/data/source/dataset/builder.py) and the packed dataset
build CLI, so that both resolve the same yaml entry to the same
(seeds, filters) pair and hence the same cache file stem.

Every entry of config['datasets'] becomes one DatasetSpec holding the
instantiated seeds and the resolved filters; the factory of either format
(memory-mapped .np caches, or packed .meta / .blob files) is built from
it on request.

This module must stay free of torch imports.
"""
import importlib
from typing import Iterator, Tuple, Optional, List

__all__ = ['parse_filters', 'DatasetSpec', 'iter_dataset_specs', 'iter_dataset_factories',
           'parse_constructor_params']

_SUPPORTED_DATASET_TYPES = ('SOT', 'MOT', 'DET', 'CLS')


def parse_filters(config: list):
    filters = []
    for filter_config in config:
        filter_type = filter_config['type']
        filter_module_path_components = filter_type.split('.')
        module = importlib.import_module('trackit.datasets.common.filter.' + '.'.join(filter_module_path_components))
        filter_class_name_components = (''.join(c.title() for c in component.split('_')) for component in filter_module_path_components)
        filter_class = getattr(module, '_'.join(filter_class_name_components))
        filters.append(filter_class() if 'parameters' not in filter_config else filter_class(**filter_config['parameters']))
    return filters


def _check_dataset_type(dataset_type: str):
    if dataset_type not in _SUPPORTED_DATASET_TYPES:
        raise Exception('Unsupported dataset type {}'.format(dataset_type))


def _get_seed_class(dataset_type: str, dataset_name: str):
    _check_dataset_type(dataset_type)
    module = importlib.import_module('trackit.datasets.{}.datasets.{}'.format(dataset_type, dataset_name))
    return getattr(module, '{}_Seed'.format(dataset_name))


def _get_memory_mapped_factory_class(dataset_type: str):
    if dataset_type == 'SOT':
        from trackit.datasets.SOT.factory import SingleObjectTrackingDatasetFactory
        return SingleObjectTrackingDatasetFactory
    elif dataset_type == 'MOT':
        from trackit.datasets.MOT.factory import MultipleObjectTrackingDatasetFactory
        return MultipleObjectTrackingDatasetFactory
    elif dataset_type == 'DET':
        from trackit.datasets.DET.factory import DetectionDatasetFactory
        return DetectionDatasetFactory
    elif dataset_type == 'CLS':
        from trackit.datasets.CLS.factory import ImageClassificationDatasetFactory
        return ImageClassificationDatasetFactory
    _check_dataset_type(dataset_type)


def _get_packed_factory_class(dataset_type: str):
    if dataset_type == 'SOT':
        from trackit.datasets.SOT.factory_packed import SingleObjectTrackingDatasetFactory_Packed
        return SingleObjectTrackingDatasetFactory_Packed
    elif dataset_type == 'MOT':
        from trackit.datasets.MOT.factory_packed import MultipleObjectTrackingDatasetFactory_Packed
        return MultipleObjectTrackingDatasetFactory_Packed
    elif dataset_type == 'DET':
        from trackit.datasets.DET.factory_packed import DetectionDatasetFactory_Packed
        return DetectionDatasetFactory_Packed
    elif dataset_type == 'CLS':
        from trackit.datasets.CLS.factory_packed import ImageClassificationDatasetFactory_Packed
        return ImageClassificationDatasetFactory_Packed
    _check_dataset_type(dataset_type)


class DatasetSpec:
    """One entry of a dataset list yaml, resolved: the seeds it instantiates (one per split) and the filters that
    apply to it (the entry's own filters followed by the yaml's global filters; None when there are none).

    The factories are created lazily and cached: memory_mapped_factory() gives the original typed DatasetFactory
    (.np caches), packed_factory() the typed *_Packed factory (.meta / .blob files). Both expand the seeds
    the same way, so factory.factories[i] of either refers to the same (seed, split)."""

    def __init__(self, dataset_type: str, name: str, seeds: List, filters: Optional[list], entry: dict):
        self.dataset_type = dataset_type
        self.name = name
        self.seeds = seeds
        self.filters = filters
        self.entry = entry
        self._memory_mapped_factory = None
        self._packed_factory = None

    def memory_mapped_factory(self):
        if self._memory_mapped_factory is None:
            self._memory_mapped_factory = _get_memory_mapped_factory_class(self.dataset_type)(self.seeds)
        return self._memory_mapped_factory

    def packed_factory(self):
        if self._packed_factory is None:
            self._packed_factory = _get_packed_factory_class(self.dataset_type)(self.seeds)
        return self._packed_factory

    def __repr__(self):
        return f'DatasetSpec({self.dataset_type}, {self.name!r}, {len(self.seeds)} seed(s), filters={self.filters})'


def iter_dataset_specs(config: dict) -> Iterator[DatasetSpec]:
    """Yield one DatasetSpec for every entry of config['datasets'].

    spec.filters is the entry's own filters followed by the global config['filters'], or None when there are none.
    """
    filters = []
    if 'filters' in config:
        filters.extend(parse_filters(config['filters']))

    for dataset_building_parameter in config['datasets']:
        dataset_name = dataset_building_parameter['name']
        dataset_type = dataset_building_parameter['type']

        seed_class = _get_seed_class(dataset_type, dataset_name)

        seeds = []
        seed_parameters = {}

        if 'path' in dataset_building_parameter:
            seed_parameters['root_path'] = dataset_building_parameter['path']

        if 'parameters' in dataset_building_parameter:
            seed_parameters.update(dataset_building_parameter['parameters'])

        data_splits = []
        if 'splits' in dataset_building_parameter:
            if isinstance(dataset_building_parameter['splits'], str):
                data_splits.append(dataset_building_parameter['splits'])
            else:
                data_splits.extend(dataset_building_parameter['splits'])

        if len(data_splits) == 0:
            seeds.append(seed_class(**seed_parameters))
        else:
            for data_split in data_splits:
                seeds.append(seed_class(data_split=data_split, **seed_parameters))

        if 'filters' in dataset_building_parameter:
            dataset_filters = parse_filters(dataset_building_parameter['filters'])
            dataset_filters.extend(filters)
        else:
            dataset_filters = list(filters)

        if len(dataset_filters) == 0:
            dataset_filters = None

        yield DatasetSpec(dataset_type, dataset_name, seeds, dataset_filters, dataset_building_parameter)


def iter_dataset_factories(config: dict) -> Iterator[Tuple[object, Optional[list], dict]]:
    """Compatibility shim: (memory-mapped DatasetFactory, filters, entry) per entry, see iter_dataset_specs."""
    for spec in iter_dataset_specs(config):
        yield spec.memory_mapped_factory(), spec.filters, spec.entry


def parse_constructor_params(config: dict) -> dict:
    """Keyword arguments for DatasetFactory.construct from config['config'].

    'cache_base_format' and 'dump_human_readable' pass through: the yaml keys are the argument names.
    """
    constructor_params = {}
    if 'config' in config:
        dataset_building_config = config['config']
        if 'dump_human_readable' in dataset_building_config:
            constructor_params['dump_human_readable'] = dataset_building_config['dump_human_readable']
        if 'cache_base_format' in dataset_building_config:
            constructor_params['cache_base_format'] = dataset_building_config['cache_base_format']
    return constructor_params
