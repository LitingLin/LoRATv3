"""Factories for the packed dataset format (<stem>.meta + <base stem>.blob).

An independent copy of trackit/datasets/common/factory.py (DatasetFactory / _DatasetFactory) that builds and
looks up metadata / blob file pairs instead of the memory-mapped (.np) caches. It does not inherit from the
original classes, so the memory_mapped factory can be retired without touching this module.

Shared with the original factory: the seed / split expansion and the base dataset construction (the same
filtered / unfiltered .pkl caches under the dataset attributes cache path, the same filter application), so the
metadata file of (seed, filters) is named by the very stem the .np / .pkl caches of that pair use, and the blob
file by the stem of the unfiltered (seed) alone.
"""
import os
import copy
from typing import Sequence, List, Optional, Tuple

from trackit.datasets.common.cache_path import prepare_dataset_cache_path, get_dataset_cache_file_stem
from trackit.datasets.common.types.exception import IncompatibleError
from trackit.datasets.common.utils.filter import filter_list_deserialize
from trackit.datasets.common.seed import BaseSeed
from trackit.datasets.common.specialization.packed.engine import MetadataStorage, BlobStore
from trackit.datasets.common.specialization.packed.constructor import build_blob_from_base_dataset


__all__ = ['PackedDatasetFactory', 'META_FILE_EXTENSION', 'BLOB_FILE_EXTENSION']

_base_impl_cache_file_extension = '.pkl'
_base_impl_cache_file_extension_yaml = '.yaml'
META_FILE_EXTENSION = '.meta'
BLOB_FILE_EXTENSION = '.blob'


class _PackedDatasetFactory:
    """One (seed with a single split, or no split) -> one <stem>.meta file per filter list, one <base stem>.blob
    file shared by all of them. try_load / load look the files up (never build), build / build_blob write them,
    get_base_dataset gives the base dataset they are built from (its .pkl cache, else the raw data)."""

    def __init__(self, seed: BaseSeed, base_dataset_class, base_dataset_constructor, filter_func,
                 packed_dataset_class, metadata_constructor):
        """metadata_constructor(base_dataset_dict, blob, path): the typed construct_*_packed_from_base_* function
        writing the metadata file; packed_dataset_class: the typed *_Packed class loading a (metadata, blob) pair."""
        self.seed = seed
        self.base_dataset_class = base_dataset_class
        self.base_dataset_constructor = base_dataset_constructor
        self.filter_func = filter_func
        self.packed_dataset_class = packed_dataset_class
        self.metadata_constructor = metadata_constructor

    def get_dataset_name(self):
        if len(self.seed.data_split) == 0:
            return self.seed.name
        else:
            return self.seed.name + '-' + '+'.join(self.seed.data_split)

    # ---- naming ----
    def get_cache_file_stem(self, filters) -> str:
        """File name stem shared by the .pkl / .np caches and the metadata file of (seed, filters)."""
        return get_dataset_cache_file_stem(self.seed.name, self.seed.data_split, self.seed.extra_flags, filters)

    def get_meta_file_name(self, filters) -> str:
        return self.get_cache_file_stem(filters) + META_FILE_EXTENSION

    def get_blob_file_stem(self) -> str:
        """Stem of the blob file: that of the unfiltered seed, so every filter list shares it."""
        return get_dataset_cache_file_stem(self.seed.name, self.seed.data_split, self.seed.extra_flags, None)

    def get_blob_file_name(self) -> str:
        return self.get_blob_file_stem() + BLOB_FILE_EXTENSION

    # ---- identity checks ----
    def _check_identity(self, name, data_split, extra_flags, version) -> Optional[str]:
        if name != self.seed.name:
            return f'name mismatch: file has {name!r}, expected {self.seed.name!r}'
        data_split = tuple(data_split)
        if data_split != tuple(self.seed.data_split):
            return f'split mismatch: file has {data_split}, expected {tuple(self.seed.data_split)}'
        extra_flags = tuple(extra_flags)
        if extra_flags != tuple(self.seed.extra_flags):
            return f'extra_flags mismatch: file has {extra_flags}, expected {tuple(self.seed.extra_flags)}'
        if version != self.seed.version:
            return f'version mismatch: file has {version}, expected {self.seed.version}'
        return None

    def _check_meta_identity(self, attributes: dict, filters) -> Optional[str]:
        """None when the dataset attributes of a metadata file are those of (seed, filters), else the reason."""
        reason = self._check_identity(attributes['name'], attributes['split'], attributes['extra_flags'],
                                      attributes['version'][1])
        if reason is not None:
            return reason
        applied_filters = list(filter_list_deserialize(attributes['filters']) if attributes.get('filters') else [])
        expected_filters = list(filters or [])
        if applied_filters != expected_filters:
            return f'filters mismatch: file has {applied_filters}, expected {expected_filters}'
        if 'blob' not in attributes:
            return 'no blob file reference'
        return None

    def _check_blob_identity(self, blob: BlobStore) -> Optional[str]:
        """None when a blob file is the one of this (unfiltered) seed, else the reason."""
        attributes = blob.attributes
        return self._check_identity(attributes['name'], attributes['split'], attributes['extra_flags'],
                                    attributes['version'])

    # ---- lookup ----
    @staticmethod
    def _candidates(file_name: str, search_dirs: Sequence[str]) -> List[str]:
        candidates = [os.path.join(search_dir, file_name) for search_dir in dict.fromkeys(search_dirs)]
        candidates = [path for path in candidates if os.path.isfile(path)]
        if len(candidates) > 1:
            print(f'Warning: {file_name} exists in several directories, trying in order: {", ".join(candidates)}',
                  flush=True)
        return candidates

    @staticmethod
    def _find_blob(blob_file_name: str, fingerprint: str, search_dirs: Sequence[str]) -> Optional[BlobStore]:
        """The first blob file named blob_file_name in search_dirs whose fingerprint is the expected one."""
        for path in _PackedDatasetFactory._candidates(blob_file_name, search_dirs):
            try:
                blob = BlobStore(path)
            except Exception as e:
                print(f'Skipping blob file {path}: failed to load ({type(e).__name__}: {e})', flush=True)
                continue
            if blob.fingerprint != fingerprint:
                print(f'Skipping blob file {path}: fingerprint {blob.fingerprint} is not the expected {fingerprint} '
                      f'(built from other data; rebuild the metadata file against it)', flush=True)
                blob.close()
                continue
            return blob
        return None

    def try_load(self, filters, search_dirs: Sequence[str], resident_index_tables: bool = True,
                 announce: bool = True):
        """Look for <stem>.meta in search_dirs (in order), then for the blob file it names (also in search_dirs,
        in order, so the two may live in different directories) and return the first pair that loads and matches
        (name, split, extra_flags, version, filters; blob fingerprint); None when there is none. Read-only: a file
        that fails is reported, closed and skipped, never removed. announce=False silences the success line
        (verification loads); problems are always printed."""
        if filters is not None and len(filters) == 0:
            filters = None
        if isinstance(search_dirs, str):
            search_dirs = (search_dirs,)
        for meta_path in self._candidates(self.get_meta_file_name(filters), search_dirs):
            # a stale or damaged file must never abort the build: besides IncompatibleError / ValueError / OSError
            # the engine raises IndexError / struct.error / TypeError on corrupt metadata, and the stored filters
            # raise ModuleNotFoundError / TypeError / Exception when their class or signature changed
            try:
                storage = MetadataStorage(meta_path)
                attributes = storage[0]
            except Exception as e:
                print(f'Skipping metadata file {meta_path}: failed to load ({type(e).__name__}: {e})', flush=True)
                continue
            try:
                reason = self._check_meta_identity(attributes, filters)
            except Exception as e:
                reason = f'identity check failed ({type(e).__name__}: {e})'
            if reason is None:
                reference = attributes['blob']
                blob_file_name = reference['stem'] + BLOB_FILE_EXTENSION
                blob = self._find_blob(blob_file_name, reference['fingerprint'], search_dirs)
                if blob is None:
                    searched = ', '.join(search_dirs) if search_dirs else '(none)'
                    reason = f'its blob file {blob_file_name} (fingerprint {reference["fingerprint"]}) was not found in {searched}'
                else:
                    try:
                        dataset = self.packed_dataset_class(storage, blob, resident_index_tables)
                    except Exception as e:
                        reason = f'failed to load ({type(e).__name__}: {e})'
                        blob.close()
                    else:
                        if announce:
                            print(f'\n  {self.get_cache_file_stem(filters)}: metadata file {meta_path}, blob file {blob.path}',
                                  flush=True)
                        return dataset
            print(f'Skipping metadata file {meta_path}: {reason}', flush=True)
            try:
                storage.close()
            except Exception:
                pass
        return None

    def load(self, filters=None, search_dirs: Sequence[str] = (), resident_index_tables: bool = True):
        """The packed dataset of (seed, filters) found in search_dirs: try_load, raising RuntimeError when no pair
        matches. Lookup only: nothing is built and there is no fallback to another format here (the caller decides)."""
        if filters is not None and len(filters) == 0:
            filters = None
        if isinstance(search_dirs, str):
            search_dirs = (search_dirs,)
        dataset = self.try_load(filters, search_dirs, resident_index_tables)
        if dataset is not None:
            return dataset
        searched = ', '.join(search_dirs) if search_dirs else '(none)'
        raise RuntimeError(f'dataset {self.get_dataset_name()}: no packed dataset was found: expected '
                           f'{self.get_meta_file_name(filters)} and {self.get_blob_file_name()} in {searched}')

    # ---- building ----
    def build_blob(self, blob_dir: str, progress_callback=None, make_cache: bool = True,
                   rebuild: bool = False) -> str:
        """<blob_dir>/<base stem>.blob of the unfiltered seed, built from the raw dataset unless a file that
        loads and matches the seed (name, split, extra_flags, version) is already there (or rebuild is set).
        Returns its path."""
        path = os.path.join(blob_dir, self.get_blob_file_name())
        if not rebuild and os.path.isfile(path):
            try:
                blob = BlobStore(path)
            except Exception as e:
                print(f'{path}: failed to load ({type(e).__name__}: {e}), rebuilding', flush=True)
            else:
                reason = self._check_blob_identity(blob)
                blob.close()
                if reason is None:
                    return path
                print(f'{path}: {reason}, rebuilding', flush=True)
        self.seed.require_root_path()
        os.makedirs(blob_dir, exist_ok=True)  # before the (possibly long) base build, so a typo fails fast
        base_dataset = self._get_base_dataset_unfiltered(make_cache)
        build_blob_from_base_dataset(base_dataset.dataset, base_dataset.root_path, path, progress_callback).close()
        return path

    def build(self, filters, meta_dir: str, blob_dir: Optional[str] = None, progress_callback=None,
              make_cache: bool = True, overwrite: bool = False, rebuild_blob: bool = False) -> Tuple[str, str]:
        """Build <meta_dir>/<stem>.meta for (seed, filters) against <blob_dir>/<base stem>.blob (blob_dir
        defaults to meta_dir; the blob file is built first when missing, see build_blob) and return
        (metadata path, blob path). An existing metadata file that passes try_load against that blob file is
        kept unless overwrite is set. progress_callback(done, total) counts the files embedded into a blob file."""
        if filters is not None and len(filters) == 0:
            filters = None
        if blob_dir is None:
            blob_dir = meta_dir
        blob_path = self.build_blob(blob_dir, progress_callback, make_cache, rebuild_blob)
        meta_path = os.path.join(meta_dir, self.get_meta_file_name(filters))
        if not overwrite and os.path.isfile(meta_path):
            dataset = self.try_load(filters, (meta_dir, blob_dir), resident_index_tables=False, announce=False)
            if dataset is not None:
                dataset.close()
                return meta_path, blob_path
        os.makedirs(meta_dir, exist_ok=True)
        base_dataset = self.get_base_dataset(filters, make_cache)
        blob = BlobStore(blob_path)
        try:
            self.metadata_constructor(base_dataset.dataset, blob, meta_path).close()
        finally:
            blob.close()
        return meta_path, blob_path

    # ---- base dataset (.pkl caches), the same files the memory_mapped factory writes ----
    @staticmethod
    def _dump_base_dataset(dataset, path):
        # the temporary file is private to this process: several processes may build the same base dataset at
        # once (build_packed_datasets.py --jobs N, two runs sharing a cache dir); each writes its own
        # temporary file and the atomic replace lets the last writer win without anyone seeing a partial file
        temp_file_path = f'{path}.{os.getpid()}.tmp'
        try:
            dataset.dump(temp_file_path)
            os.replace(temp_file_path, path)
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

    @staticmethod
    def _dump_base_dataset_yaml(dataset, path):
        if not os.path.exists(path):
            temp_file_path = f'{path}.{os.getpid()}.tmp'
            try:
                dataset.dump_yaml(temp_file_path)
                os.replace(temp_file_path, path)
            finally:
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)

    @staticmethod
    def _dump(dataset, cache_path_prefix, dump, dump_human_readable):
        if dump:
            _PackedDatasetFactory._dump_base_dataset(dataset, cache_path_prefix + _base_impl_cache_file_extension)
        if dump_human_readable:
            _PackedDatasetFactory._dump_base_dataset_yaml(dataset, cache_path_prefix + _base_impl_cache_file_extension_yaml)

    def _get_base_dataset_unfiltered(self, make_cache=False, dump_human_readable=False):
        dataset, cache_file_prefix = _try_load_base_from_cache(self.seed, self.base_dataset_class, None)
        if dataset is not None:
            self._dump(dataset, cache_file_prefix, False, dump_human_readable)
            return dataset

        self.seed.require_root_path()
        dataset = self.base_dataset_class(self.seed.root_path)
        with self.base_dataset_constructor(dataset.dataset, dataset.root_path, self.seed.version) as constructor:
            constructor.set_name(self.seed.name)
            constructor.set_split(self.seed.data_split)
            constructor.set_extra_flags(self.seed.extra_flags)
            self.seed.construct(constructor)
        self._dump(dataset, cache_file_prefix, make_cache, dump_human_readable)
        return dataset

    def get_base_dataset(self, filters=None, make_cache=False, dump_human_readable=False):
        """The (filtered) base dataset of the seed: from its .pkl cache, else built from the raw data (and cached
        when make_cache is set), exactly like the memory-mapped factory's construct_base_interface."""
        if filters is not None and len(filters) == 0:
            filters = None

        dataset, cache_file_prefix = _try_load_base_from_cache(self.seed, self.base_dataset_class, filters)
        if dataset is not None:
            return dataset
        dataset = self._get_base_dataset_unfiltered(make_cache, dump_human_readable)
        if filters is None:
            return dataset
        self.filter_func(dataset.dataset, filters)
        self._dump(dataset, cache_file_prefix, make_cache, dump_human_readable)
        return dataset


class PackedDatasetFactory:
    """Wraps a list of seeds: a seed listing several splits becomes one _PackedDatasetFactory per split
    (self.factories), exactly like DatasetFactory does for the memory-mapped format."""

    def __init__(self, seeds, base_dataset_class, base_dataset_constructor, filter_func,
                 packed_dataset_class, metadata_constructor):
        expanded_seeds = []
        for seed in seeds:
            assert seed.data_split is None or isinstance(seed.data_split, Sequence)
            if seed.data_split is None or len(seed.data_split) == 0:
                expanded_seeds.append(seed)
            else:
                for data_split in seed.data_split:
                    new_seed = copy.copy(seed)
                    new_seed.data_split = (data_split,)
                    expanded_seeds.append(new_seed)

        self.factories = [_PackedDatasetFactory(seed, base_dataset_class, base_dataset_constructor,
                                                       filter_func, packed_dataset_class,
                                                       metadata_constructor)
                          for seed in expanded_seeds]

    def load(self, filters=None, search_dirs: Sequence[str] = (), resident_index_tables: bool = True):
        """One loaded packed dataset per split (lookup only, see _PackedDatasetFactory.load)."""
        dataset_names = [factory.get_dataset_name() for factory in self.factories]
        print(f'Loading {", ".join(dataset_names)}...', end='')

        datasets = [factory.load(filters, search_dirs, resident_index_tables) for factory in self.factories]

        print('Done\n', end='')
        return datasets

    def build_blobs(self, blob_dir: str, progress_callback=None, make_cache: bool = True,
                    rebuild: bool = False) -> List[str]:
        return [factory.build_blob(blob_dir, progress_callback, make_cache, rebuild) for factory in self.factories]

    def build(self, filters, meta_dir: str, blob_dir: Optional[str] = None, progress_callback=None,
              make_cache: bool = True, overwrite: bool = False, rebuild_blob: bool = False) -> List[Tuple[str, str]]:
        """One (metadata path, blob path) per split, see _PackedDatasetFactory.build."""
        return [factory.build(filters, meta_dir, blob_dir, progress_callback, make_cache, overwrite, rebuild_blob)
                for factory in self.factories]

    def get_base_datasets(self, filters=None, make_cache=False, dump_human_readable=False):
        return [factory.get_base_dataset(filters, make_cache, dump_human_readable) for factory in self.factories]


def _try_load_base_from_cache(seed: BaseSeed, base_dataset_class, filters):
    """(dataset, cache file prefix): the base dataset from its .pkl cache when present and of the seed's version
    (a stale cache file is removed), else (None, prefix)."""
    cache_folder_path, cache_file_name = prepare_dataset_cache_path(base_dataset_class.__name__,
                                                                    seed.name,
                                                                    seed.data_split,
                                                                    seed.extra_flags,
                                                                    filters)
    cache_file_path = os.path.join(cache_folder_path, cache_file_name + _base_impl_cache_file_extension)
    if os.path.exists(cache_file_path):
        try:
            dataset = base_dataset_class.load(seed.root_path, cache_file_path)
            if dataset.get_version() == seed.version:
                return dataset, os.path.join(cache_folder_path, cache_file_name)
            del dataset
        except IncompatibleError:
            pass
        os.remove(cache_file_path)
    return None, os.path.join(cache_folder_path, cache_file_name)
