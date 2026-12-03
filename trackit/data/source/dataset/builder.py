import os
from datetime import timedelta
from typing import Tuple
from trackit.miscellanies.torch.distributed.barrier import torch_distributed_zero_first
from trackit.core.runtime.global_constant import get_global_constant, get_project_root_path
from trackit.datasets.DET.specialization.memory_mapped.dataset import DetectionDataset_MemoryMapped
from trackit.datasets.SOT.specialization.memory_mapped.dataset import SingleObjectTrackingDataset_MemoryMapped
from trackit.datasets.MOT.specialization.memory_mapped.dataset import MultipleObjectTrackingDataset_MemoryMapped
from trackit.datasets.DET.specialization.packed.dataset import DetectionDataset_Packed
from trackit.datasets.SOT.specialization.packed.dataset import SingleObjectTrackingDataset_Packed
from trackit.datasets.MOT.specialization.packed.dataset import MultipleObjectTrackingDataset_Packed
from trackit.datasets.common.from_config import iter_dataset_specs, parse_constructor_params

from .SOT import SOTDataset
from .MOT import MOTDataset
from .DET import DETDataset
from .image_decoder import PackedDatasetImageDecoder


_warned_missing_search_dirs = set()


def _get_packed_dataset_search_dirs() -> Tuple[str, ...]:
    """consts.yaml `dataset_paths`, the directories searched for <stem>.meta and <base stem>.blob files,
    normalized: a string counts as one entry, empty entries are ignored, ~ is expanded, relative paths are taken
    from the repository root, duplicates are dropped; a directory that does not exist is kept (it may appear
    later) but warned about once per process."""
    value = get_global_constant('dataset_paths', default=())
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    root = get_project_root_path()
    search_dirs = []
    for entry in value:
        if not isinstance(entry, str):
            raise TypeError(f'consts.yaml dataset_paths: expected directory strings, got {entry!r}')
        if not entry:
            continue
        path = os.path.expanduser(entry)
        if not os.path.isabs(path):
            path = os.path.join(root, path)
        path = os.path.abspath(path)
        if path in search_dirs:
            continue
        if not os.path.isdir(path) and path not in _warned_missing_search_dirs:
            _warned_missing_search_dirs.add(path)
            print(f'Warning: consts.yaml dataset_paths entry {path} is not an existing directory', flush=True)
        search_dirs.append(path)
    return tuple(search_dirs)


def _raise_no_dataset(packed_factory, filters, search_dirs):
    searched = ', '.join(search_dirs) if search_dirs else '(none)'
    raise RuntimeError(f'dataset {packed_factory.get_dataset_name()}: raw dataset path is not configured '
                       f'(consts.yaml) and no packed dataset was found: expected '
                       f'{packed_factory.get_meta_file_name(filters)} and '
                       f'{packed_factory.get_blob_file_name()} in {searched}')


def build_datasets_from_config(config: dict, **extra_constructor_params):
    """One dataset per (entry, split) of the dataset list yaml.

    For every split a prebuilt packed dataset (<stem>.meta plus the <base stem>.blob it refers to, both
    looked up in consts.yaml `dataset_paths`) is tried first; when there is none the original memory-mapped
    factory is used exactly as before (.np cache / raw data). When neither is available (raw path not
    configured) a RuntimeError names the expected files and the searched directories. extra_constructor_params are forwarded to the memory-mapped factory
    (cache_base_format=..., dump_human_readable=...); cache_base_format defaults to True like the typed
    DatasetFactory.construct the original builder went through, so a build from raw data still writes the
    unfiltered / filtered base .pkl caches."""
    constructor_params = parse_constructor_params(config)
    constructor_params.update(extra_constructor_params)
    cache_meta_data = constructor_params.pop('cache_base_format', True)
    dump_human_readable = constructor_params.pop('dump_human_readable', False)
    # an explicit packed_dataset_search_dirs= (tests, tools) replaces the consts.yaml dataset_paths lookup
    explicit_search_dirs = constructor_params.pop('packed_dataset_search_dirs', None)
    if constructor_params:
        raise TypeError(f'unknown dataset constructor parameters: {", ".join(constructor_params)}')

    if explicit_search_dirs is None:
        search_dirs = _get_packed_dataset_search_dirs()
    else:
        if isinstance(explicit_search_dirs, str):
            explicit_search_dirs = (explicit_search_dirs,)
        search_dirs = tuple(os.path.abspath(os.path.expanduser(path)) for path in explicit_search_dirs)

    datasets = []
    for spec in iter_dataset_specs(config):
        sc = spec.packed_factory()
        mm = None  # the original memory-mapped factory is only created when a split has no packed dataset
        print(f'Loading {", ".join(factory.get_dataset_name() for factory in sc.factories)}...', end='')
        for index, sc_factory in enumerate(sc.factories):
            dataset = sc_factory.try_load(spec.filters, search_dirs) if search_dirs else None
            if dataset is None:
                if sc_factory.seed.root_path is None:
                    _raise_no_dataset(sc_factory, spec.filters, search_dirs)
                if mm is None:
                    mm = spec.memory_mapped_factory()
                    assert len(mm.factories) == len(sc.factories)
                dataset = mm.factories[index].construct(spec.filters, cache_meta_data, dump_human_readable)
            datasets.append(dataset)
        print('Done\n', end='')

    return datasets


def _build_dataset(data_source_config: dict):
    assert data_source_config['type'] == 'dataset'
    dataset_configs = data_source_config['parameters']

    with torch_distributed_zero_first(on_local_master=not get_global_constant('on_shared_file_system'), timeout=timedelta(hours=5)):
        return build_datasets_from_config(dataset_configs)


def build_dataset_as_data_source(data_source_config: dict):
    datasets = _build_dataset(data_source_config)
    wrapped_datasets = []
    for dataset in datasets:
        if isinstance(dataset, DetectionDataset_MemoryMapped):
            wrapped_datasets.append(DETDataset(dataset))
        elif isinstance(dataset, SingleObjectTrackingDataset_MemoryMapped):
            wrapped_datasets.append(SOTDataset(dataset))
        elif isinstance(dataset, MultipleObjectTrackingDataset_MemoryMapped):
            wrapped_datasets.append(MOTDataset(dataset))
        elif isinstance(dataset, DetectionDataset_Packed):
            wrapped_datasets.append(DETDataset(dataset, image_decoder=PackedDatasetImageDecoder))
        elif isinstance(dataset, SingleObjectTrackingDataset_Packed):
            wrapped_datasets.append(SOTDataset(dataset, image_decoder=PackedDatasetImageDecoder))
        elif isinstance(dataset, MultipleObjectTrackingDataset_Packed):
            wrapped_datasets.append(MOTDataset(dataset, image_decoder=PackedDatasetImageDecoder))
        else:
            raise NotImplementedError(f'Unknown dataset type: {type(dataset)}')
    return wrapped_datasets
