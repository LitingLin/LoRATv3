"""Build packed dataset files (<stem>.meta + <base stem>.blob) from a dataset list yaml.

    python build_packed_datasets.py <dataset_list.yaml> <output_dir> [--blob-dir DIR]
        [--only NAME[:SPLIT]]... [--overwrite] [--rebuild-blob] [--skip-missing] [--jobs N]
        [--cache-dir DIR] [--no-base-cache]

Run from the repository root (cwd = repository root). The yaml is the same
dataset list used for training / evaluation (config/_dataset/*.yaml). Every (dataset, split) it lists gets one
<base stem>.blob in --blob-dir (default: <output_dir>): the image files of the whole, unfiltered split, built
once and shared by every filter list; every entry gets one <stem>.meta in <output_dir>: the filtered metadata,
whose <stem> is the cache file stem the training side computes for the same entry (same name as the .np / .pkl
caches). Both are found again through consts.yaml `dataset_paths`, which may list the two directories
separately. A <stem>.json manifest is written next to every file.

An existing blob file that loads and matches (name, split, extra flags, version) is reused (--rebuild-blob
rebuilds it from the raw data); an existing metadata file that loads, matches (..., filters) and refers to that
blob file is skipped (--overwrite rebuilds it; a metadata build reads no image, it takes seconds). One item
failing (unreadable image, ...) is reported and the others continue; the exit code is the number of failed
items. This script never initializes torch.distributed, the random seeds or wandb.
"""
import argparse
import datetime
import gc
import json
import multiprocessing
import os
import sys
import time
import traceback
from typing import List, Optional, Sequence, Tuple

from tqdm import tqdm

from trackit.core.runtime.global_constant import get_global_constant
from trackit.core.runtime.utils.custom_yaml_loader import load_yaml
from trackit.datasets.common.from_config import iter_dataset_specs
from trackit.datasets.common.cache_path import set_dataset_attributes_cache_path, get_dataset_attributes_cache_path
from trackit.datasets.common.specialization.packed.engine import BlobStore

MANIFEST_FILE_EXTENSION = '.json'
MANIFEST_SCHEMA_VERSION = 2

STATUS_BUILT = 'built'
STATUS_SKIPPED = 'skipped'
STATUS_FAILED = 'failed'
STATUS_MISSING = 'missing'
STATUS_DUPLICATE = 'duplicate'


class BlobItem:
    """One blob file to have: the unfiltered (dataset, split) of a single-split _PackedDatasetFactory."""

    def __init__(self, factory, entry: dict, yaml_path: str):
        self.factory = factory
        self.yaml_path = yaml_path
        self.dataset_type = str(entry['type'])
        self.stem = factory.get_blob_file_stem()

    @property
    def seed(self):
        return self.factory.seed

    @property
    def label(self) -> str:
        return self.factory.get_dataset_name() + ' (blob)'

    def file_path(self, blob_dir: str) -> str:
        return os.path.join(blob_dir, self.factory.get_blob_file_name())

    def manifest_path(self, blob_dir: str) -> str:
        return os.path.join(blob_dir, self.stem + MANIFEST_FILE_EXTENSION)


class BuildItem:
    """One metadata file to build: a single-split _PackedDatasetFactory (spec.packed_factory().factories[i]),
    its filters and the yaml entry it came from."""

    def __init__(self, factory, filters, entry: dict, entry_index: int, yaml_path: str):
        self.factory = factory
        self.filters = filters
        self.entry = entry
        self.entry_index = entry_index
        self.yaml_path = yaml_path
        self.yaml_name = str(entry['name'])
        self.dataset_type = str(entry['type'])
        self.stem = factory.get_cache_file_stem(filters)
        self.blob_stem = factory.get_blob_file_stem()

    @property
    def seed(self):
        return self.factory.seed

    @property
    def split(self) -> Optional[str]:
        data_split = self.seed.data_split
        return data_split[0] if data_split else None

    @property
    def label(self) -> str:
        return self.yaml_name + (':' + self.split if self.split is not None else '')

    def file_path(self, output_dir: str) -> str:
        return os.path.join(output_dir, self.factory.get_meta_file_name(self.filters))

    def manifest_path(self, output_dir: str) -> str:
        return os.path.join(output_dir, self.stem + MANIFEST_FILE_EXTENSION)


def collect_items(config: dict, yaml_path: str) -> List[BuildItem]:
    """Expand the yaml into one item per (spec.packed_factory().factories[i], spec.filters, spec.entry)."""
    items = []
    for entry_index, spec in enumerate(iter_dataset_specs(config)):
        for single_factory in spec.packed_factory().factories:
            items.append(BuildItem(single_factory, spec.filters, spec.entry, entry_index, yaml_path))
    return items


def collect_blobs(items: List[BuildItem]) -> List[BlobItem]:
    """The distinct blob files the items need, in first-use order."""
    blobs = {}
    for item in items:
        if item.blob_stem not in blobs:
            blobs[item.blob_stem] = BlobItem(item.factory, item.entry, item.yaml_path)
    return list(blobs.values())


def parse_only_selectors(values: Optional[Sequence[str]]) -> List[Tuple[str, Optional[str]]]:
    """'NAME' -> (name, None): every split of NAME; 'NAME:SPLIT' -> (name, split)."""
    selectors = []
    for value in values or ():
        value = value.strip()
        if not value:
            continue
        if ':' in value:
            name, split = value.split(':', 1)
            selectors.append((name.strip(), split.strip()))
        else:
            selectors.append((value, None))
    return selectors


def item_matches_selector(item: BuildItem, selector: Tuple[str, Optional[str]]) -> bool:
    name, split = selector
    name = name.lower()
    if name not in (item.yaml_name.lower(), item.seed.name.lower()):
        return False
    if split is None:
        return True
    return (item.split or '') == split


def select_items(items: List[BuildItem], selectors: List[Tuple[str, Optional[str]]]) -> List[BuildItem]:
    if not selectors:
        return items
    selected = []
    for selector in selectors:
        matched = [item for item in items if item_matches_selector(item, selector)]
        if not matched:
            available = ', '.join(item.label for item in items)
            raise SystemExit(f'--only {selector[0]}{":" + selector[1] if selector[1] is not None else ""}: '
                             f'no matching dataset in the yaml (available: {available})')
        for item in matched:
            if item not in selected:
                selected.append(item)
    # keep yaml order
    return [item for item in items if item in selected]


def mark_duplicates(items: List[BuildItem]) -> List[BuildItem]:
    """Two yaml entries resolving to the same stem would build the same file; only the first is built."""
    seen = set()
    duplicates = []
    for item in items:
        if item.stem in seen:
            duplicates.append(item)
        seen.add(item.stem)
    return duplicates


def raw_dataset_path_problem(seed) -> Optional[str]:
    root_path = seed.root_path
    if root_path is None:
        return 'raw dataset path is not configured (consts.yaml)'
    if not os.path.exists(root_path):
        return f'raw dataset path does not exist: {root_path}'
    return None


class _ProgressBar:
    """progress_callback(done, total) -> tqdm. The total is only known at the first call."""

    def __init__(self, description: str, position: Optional[int] = None):
        self._description = description
        self._position = position
        self._bar = None

    def __call__(self, done: int, total: int):
        if self._bar is None:
            self._bar = tqdm(total=total, desc=self._description, unit='file', dynamic_ncols=True,
                             position=self._position, leave=self._position is None, mininterval=0.5)
        if self._bar.total != total:
            self._bar.total = total
        self._bar.update(done - self._bar.n)

    def close(self):
        if self._bar is not None:
            self._bar.close()
            self._bar = None


def _serialize_filters(filters) -> list:
    return [filter_.serialize() for filter_ in (filters or [])]


def _json_default(value):
    if isinstance(value, (tuple, set)):
        return list(value)
    if hasattr(value, 'tolist'):  # numpy scalars / arrays
        return value.tolist()
    return str(value)


def _write_json(path: str, manifest: dict):
    temporary_path = path + '.tmp'
    with open(temporary_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write('\n')
    os.replace(temporary_path, path)


def write_blob_manifest(blob_item: BlobItem, blob_dir: str, blob: BlobStore, built_at: datetime.datetime,
                        build_seconds: Optional[float]) -> str:
    seed = blob_item.seed
    path = blob_item.file_path(blob_dir)
    manifest = {
        'manifest_schema_version': MANIFEST_SCHEMA_VERSION,
        'kind': 'blob',
        'file': os.path.basename(path),
        'stem': blob_item.stem,
        'dataset_type': blob_item.dataset_type,
        'name': seed.name,
        'split': list(seed.data_split),
        'extra_flags': list(seed.extra_flags),
        'seed_version': seed.version,
        'num_entries': blob.num_entries,
        'data_size': blob.data_size,
        'fingerprint': blob.fingerprint,
        'file_size': os.path.getsize(path),
        'built_at': built_at.isoformat(timespec='seconds'),
        'build_seconds': None if build_seconds is None else round(build_seconds, 3),
        'source': {'yaml': os.path.abspath(blob_item.yaml_path), 'root_path': seed.root_path},
        'built_by': os.path.basename(__file__),
    }
    manifest_path = blob_item.manifest_path(blob_dir)
    _write_json(manifest_path, manifest)
    return manifest_path


def write_meta_manifest(item: BuildItem, output_dir: str, blob_path: str, dataset, built_at: datetime.datetime,
                        build_seconds: Optional[float]) -> str:
    seed = item.seed
    path = item.file_path(output_dir)
    reference = dataset.get_blob_reference()
    manifest = {
        'manifest_schema_version': MANIFEST_SCHEMA_VERSION,
        'kind': 'meta',
        'file': os.path.basename(path),
        'stem': item.stem,
        'dataset_type': item.dataset_type,
        'name': seed.name,
        'split': list(seed.data_split),
        'extra_flags': list(seed.extra_flags),
        'filters': _serialize_filters(item.filters),
        'seed_version': seed.version,
        'format_schema_version': dataset.dataset_attributes['version'][0],
        'num_items': len(dataset),
        'file_size': os.path.getsize(path),
        'blob': {'file': os.path.basename(blob_path), 'stem': reference['stem'], 'fingerprint': reference['fingerprint'],
                 'num_entries': reference['num_entries']},
        'built_at': built_at.isoformat(timespec='seconds'),
        'build_seconds': None if build_seconds is None else round(build_seconds, 3),
        'source': {
            'yaml': os.path.abspath(item.yaml_path),
            'entry_index': item.entry_index,
            'entry': item.entry,
            'root_path': seed.root_path,
        },
        'built_by': os.path.basename(__file__),
    }
    manifest_path = item.manifest_path(output_dir)
    _write_json(manifest_path, manifest)
    return manifest_path


def _load_blob(blob_item: BlobItem, blob_dir: str) -> Optional[BlobStore]:
    """The blob store when <blob_dir>/<base stem>.blob loads and matches the seed, else None (reasons printed)."""
    path = blob_item.file_path(blob_dir)
    if not os.path.isfile(path):
        return None
    try:
        blob = BlobStore(path)
    except Exception as e:
        print(f'{blob_item.label}: existing {path} failed to load ({type(e).__name__}: {e})', flush=True)
        return None
    reason = blob_item.factory._check_blob_identity(blob)
    if reason is not None:
        print(f'{blob_item.label}: existing {path} does not match: {reason}', flush=True)
        blob.close()
        return None
    return blob


def has_valid_blob(blob_item: BlobItem, blob_dir: str) -> bool:
    blob = _load_blob(blob_item, blob_dir)
    if blob is None:
        return False
    blob.close()
    return True


def _try_load(item: BuildItem, output_dir: str, blob_dir: str):
    """The dataset when <output_dir>/<stem>.meta loads, matches the item and refers to <blob_dir>/<base stem>.blob,
    else None (reasons are printed)."""
    return item.factory.try_load(item.filters, (output_dir, blob_dir), resident_index_tables=False, announce=False)


def has_valid_output(item: BuildItem, output_dir: str, blob_dir: str) -> bool:
    if not os.path.isfile(item.file_path(output_dir)):
        return False
    dataset = _try_load(item, output_dir, blob_dir)
    if dataset is None:
        return False
    dataset.close()
    return True


def _result(label: str, stem: str, path: str) -> dict:
    return {'label': label, 'stem': stem, 'path': path, 'status': STATUS_FAILED, 'file_size': None, 'num_items': None,
            'seconds': 0.0, 'error': None}


def build_blob_item(blob_item: BlobItem, blob_dir: str, rebuild: bool, make_cache: bool,
                    progress_position: Optional[int] = None) -> dict:
    """Build (or reuse) one blob file, self-check it and write its manifest. Never raises on a build failure: the
    outcome is returned as a dict with 'status' in (built, skipped, failed)."""
    path = blob_item.file_path(blob_dir)
    result = _result(blob_item.label, blob_item.stem, path)
    started = time.monotonic()
    try:
        blob = None if rebuild else _load_blob(blob_item, blob_dir)
        rebuild = blob is None
        if rebuild:
            progress = _ProgressBar(blob_item.label, progress_position)
            try:
                built_path = blob_item.factory.build_blob(blob_dir, progress_callback=progress, make_cache=make_cache,
                                                          rebuild=True)
            finally:
                progress.close()
                gc.collect()  # the base dataset dict can be large; release it before the next item
            if os.path.abspath(built_path) != os.path.abspath(path):
                raise RuntimeError(f'built file name mismatch: expected {path}, got {built_path}')
            build_seconds = time.monotonic() - started
            built_at = datetime.datetime.now().astimezone()
            blob = _load_blob(blob_item, blob_dir)
            if blob is None:
                raise RuntimeError(f'self-check failed: {path} does not load or does not match the dataset seed '
                                   f'(see the messages above)')
        else:
            build_seconds = None
            built_at = datetime.datetime.fromtimestamp(os.path.getmtime(path)).astimezone()
        try:
            num_entries = blob.num_entries
            if num_entries <= 0:
                raise RuntimeError(f'self-check failed: {path} holds no files')
            if rebuild or not os.path.isfile(blob_item.manifest_path(blob_dir)):
                write_blob_manifest(blob_item, blob_dir, blob, built_at, build_seconds)
        finally:
            blob.close()
        file_size = os.path.getsize(path)
        result.update(status=STATUS_BUILT if rebuild else STATUS_SKIPPED, file_size=file_size, num_items=num_entries)
        if rebuild:
            print(f'{blob_item.label}: built {path} ({_format_size(file_size)}, {num_entries} files)', flush=True)
        else:
            print(f'{blob_item.label}: reuse: {path}', flush=True)
    except Exception as e:
        traceback.print_exc()
        result['error'] = f'{type(e).__name__}: {e}'
        print(f'{blob_item.label}: FAILED: {result["error"]}', flush=True)
        lock_path = path + '.lock'
        if os.path.exists(lock_path):
            print(f'Warning: {lock_path} was left behind by the failed build', flush=True)
    result['seconds'] = time.monotonic() - started
    return result


def build_item(item: BuildItem, output_dir: str, blob_dir: str, overwrite: bool, make_cache: bool) -> dict:
    """Build (or skip) one metadata file against the blob file in blob_dir (which must exist by now), self-check
    it and write its manifest. Never raises on a build failure: the outcome is returned as a dict with 'status'
    in (built, skipped, failed)."""
    path = item.file_path(output_dir)
    result = _result(item.label, item.stem, path)
    started = time.monotonic()
    try:
        dataset = None
        if os.path.isfile(path) and not overwrite:
            dataset = _try_load(item, output_dir, blob_dir)
            if dataset is None:
                print(f'{item.label}: existing {path} does not match, rebuilding', flush=True)

        rebuild = dataset is None
        if rebuild:
            try:
                built_path, blob_path = item.factory.build(
                    item.filters, output_dir, blob_dir, make_cache=make_cache, overwrite=True)
            finally:
                gc.collect()
            if os.path.abspath(built_path) != os.path.abspath(path):
                raise RuntimeError(f'built file name mismatch: expected {path}, got {built_path}')
            build_seconds = time.monotonic() - started
            built_at = datetime.datetime.now().astimezone()
            # self-check: the file loads, matches the seed / filters and refers to the blob file
            dataset = _try_load(item, output_dir, blob_dir)
            if dataset is None:
                raise RuntimeError(f'self-check failed: {path} does not load or does not match the dataset seed / '
                                   f'filters / blob file (see the messages above)')
        else:
            blob_path = dataset.blob.path
            build_seconds = None
            built_at = datetime.datetime.fromtimestamp(os.path.getmtime(path)).astimezone()

        try:
            num_items = len(dataset)
            version = dataset.get_version()
            if num_items <= 0:
                raise RuntimeError(f'self-check failed: {path} holds no items')
            if version != item.seed.version:
                raise RuntimeError(f'self-check failed: {path} has version {version}, expected {item.seed.version}')
            if rebuild or not os.path.isfile(item.manifest_path(output_dir)):
                write_meta_manifest(item, output_dir, blob_path, dataset, built_at, build_seconds)
        finally:
            dataset.close()

        file_size = os.path.getsize(path)
        result.update(status=STATUS_BUILT if rebuild else STATUS_SKIPPED, file_size=file_size, num_items=num_items)
        if rebuild:
            print(f'{item.label}: built {path} ({_format_size(file_size)}, {num_items} items) against {blob_path}', flush=True)
        else:
            print(f'{item.label}: skip (up to date): {path}', flush=True)
    except Exception as e:
        traceback.print_exc()
        result['error'] = f'{type(e).__name__}: {e}'
        print(f'{item.label}: FAILED: {result["error"]}', flush=True)
        lock_path = path + '.lock'
        if os.path.exists(lock_path):
            print(f'Warning: {lock_path} was left behind by the failed build', flush=True)
    result['seconds'] = time.monotonic() - started
    return result


# ---- --jobs N: one task per blob file in a pool of N spawned worker processes ----
def _pool_initializer(cache_dir: Optional[str]):
    if cache_dir is not None:
        set_dataset_attributes_cache_path(cache_dir)


def _worker_slot() -> int:
    """0-based index of this pool worker (from its name, e.g. SpawnPoolWorker-3), for the tqdm row."""
    name = multiprocessing.current_process().name
    try:
        return int(name.rsplit('-', 1)[1]) - 1
    except (IndexError, ValueError):
        return 0


def _pool_task(args) -> dict:
    blob_item, blob_dir, rebuild, make_cache = args
    return build_blob_item(blob_item, blob_dir, rebuild, make_cache, progress_position=_worker_slot())


def _format_size(size: Optional[int]) -> str:
    if size is None:
        return '-'
    value = float(size)
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if value < 1024 or unit == 'TB':
            return f'{value:.0f} {unit}' if unit == 'B' else f'{value:.1f} {unit}'
        value /= 1024
    return str(size)


def _format_seconds(seconds: Optional[float]) -> str:
    if seconds is None:
        return '-'
    return str(datetime.timedelta(seconds=round(seconds)))


def print_summary(results: List[dict]):
    rows = [('status', 'dataset', 'items', 'size', 'time', 'file', 'reason')]
    for result in results:
        rows.append((result['status'], result['label'],
                     '-' if result['num_items'] is None else str(result['num_items']),
                     _format_size(result['file_size']), _format_seconds(result['seconds']),
                     os.path.basename(result['path']), result['error'] or ''))
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]) - 1)]
    print('\nSummary:', flush=True)
    for row in rows:
        print('  ' + '  '.join(cell.ljust(width) for cell, width in zip(row, widths)) + '  ' + row[-1], flush=True)
    counts = {}
    for result in results:
        counts[result['status']] = counts.get(result['status'], 0) + 1
    print('  ' + ', '.join(f'{count} {status}' for status, count in counts.items()), flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0] + ' See the module docstring for details.',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset_list', help='dataset list yaml (e.g. config/_dataset/train.yaml); !include and !const are supported')
    parser.add_argument('output_dir', help='directory receiving the <stem>.meta files (and their <stem>.json manifests)')
    parser.add_argument('--blob-dir', default=None, metavar='DIR',
                        help='directory receiving the <base stem>.blob files (default: output_dir); they are shared by '
                             'every filter list of a dataset, so one directory can serve several yamls')
    parser.add_argument('--only', action='append', metavar='NAME[:SPLIT]', default=None,
                        help='build only this dataset (NAME = yaml name or dataset name, case-insensitive; '
                             'NAME alone selects all its splits); repeat the flag for several')
    parser.add_argument('--overwrite', action='store_true', help='rebuild metadata files that exist and are up to date')
    parser.add_argument('--rebuild-blob', action='store_true',
                        help='rebuild blob files that exist and match (reads every image again)')
    parser.add_argument('--skip-missing', action='store_true',
                        help='skip datasets whose raw path is unset or missing instead of aborting')
    parser.add_argument('--jobs', type=int, default=1, metavar='N',
                        help='build up to N blob files in parallel in spawned worker processes (default: 1, serial)')
    parser.add_argument('--cache-dir', default=None, metavar='DIR',
                        help='directory for the intermediate base dataset (.pkl) cache '
                             f'(default: {get_dataset_attributes_cache_path()})')
    parser.add_argument('--no-base-cache', action='store_true',
                        help='do not write the intermediate base dataset (.pkl) cache')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be >= 1')
    args.only = list(args.only or [])
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    yaml_path = args.dataset_list
    output_dir = os.path.abspath(args.output_dir)
    blob_dir = os.path.abspath(args.blob_dir) if args.blob_dir is not None else output_dir
    cache_dir = os.path.abspath(args.cache_dir) if args.cache_dir is not None else None
    if cache_dir is not None:
        set_dataset_attributes_cache_path(cache_dir)

    config = load_yaml(yaml_path, get_global_constant())
    items = collect_items(config, yaml_path)
    if not items:
        print(f'{yaml_path}: no datasets listed', flush=True)
        return 2
    items = select_items(items, parse_only_selectors(args.only))
    duplicates = mark_duplicates(items)
    items_to_consider = [item for item in items if item not in duplicates]
    blobs = collect_blobs(items_to_consider)

    # what has to be built: a blob file that is missing or does not match (or --rebuild-blob), a metadata file
    # that is missing, does not match or whose blob file is rebuilt (or --overwrite)
    blobs_to_build = [blob for blob in blobs if args.rebuild_blob or not has_valid_blob(blob, blob_dir)]
    rebuilt_blob_stems = {blob.stem for blob in blobs_to_build}
    items_to_build = [item for item in items_to_consider
                      if args.overwrite or item.blob_stem in rebuilt_blob_stems or not has_valid_output(item, output_dir, blob_dir)]

    # the raw dataset is needed to build a blob file, and (unless its base .pkl cache exists) a metadata file
    missing = []
    for blob in blobs_to_build:
        reason = raw_dataset_path_problem(blob.seed)
        if reason is not None:
            missing.append((blob, reason))
    for item in items_to_build:
        reason = raw_dataset_path_problem(item.seed)
        if reason is not None:
            missing.append((item, reason))

    print(f'Datasets from {yaml_path} -> metadata files in {output_dir}, blob files in {blob_dir}:', flush=True)
    for item in items:
        note = ''
        if item in duplicates:
            note = '  [duplicate of an earlier entry, skipped]'
        print(f'  {item.label:<32} {os.path.basename(item.file_path(output_dir))}  <-  '
              f'{os.path.basename(item.factory.get_blob_file_name())}{note}', flush=True)

    if missing:
        print('\nRaw dataset path missing for:', flush=True)
        for item, reason in missing:
            print(f'  {item.label:<32} {reason}', flush=True)
        if not args.skip_missing:
            print('Configure the paths in consts.yaml (or the yaml entry\'s `path`), or pass --skip-missing.', flush=True)
            return 2
        print('--skip-missing: these datasets are skipped.', flush=True)

    excluded = {id(item) for item, _ in missing}
    blobs_to_build = [blob for blob in blobs_to_build if id(blob) not in excluded]
    excluded_blob_stems = {blob.stem for blob, _ in missing if isinstance(blob, BlobItem)}
    items_to_build = [item for item in items_to_build
                      if id(item) not in excluded and item.blob_stem not in excluded_blob_stems]

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(blob_dir, exist_ok=True)
    make_cache = not args.no_base_cache
    print(f'\nBuilding {len(blobs_to_build)} blob file(s)'
          f'{f" with {args.jobs} worker processes" if args.jobs > 1 else ""} and {len(items_to_build)} metadata file(s); '
          f'base cache: {"off" if args.no_base_cache else get_dataset_attributes_cache_path()}', flush=True)

    blob_results = {}
    item_results = {}
    try:
        if args.jobs == 1 or len(blobs_to_build) <= 1:
            for index, blob in enumerate(blobs_to_build):
                print(f'\n[blob {index + 1}/{len(blobs_to_build)}] {blob.label} -> {blob.file_path(blob_dir)}', flush=True)
                blob_results[id(blob)] = build_blob_item(blob, blob_dir, args.rebuild_blob, make_cache)
        else:
            context = multiprocessing.get_context('spawn')
            tasks = [(blob, blob_dir, args.rebuild_blob, make_cache) for blob in blobs_to_build]
            with context.Pool(min(args.jobs, len(tasks)), initializer=_pool_initializer, initargs=(cache_dir,)) as pool:
                for task, result in zip(tasks, pool.imap(_pool_task, tasks)):
                    blob_results[id(task[0])] = result
        for blob in blobs:  # reused blob files: checked once more, a missing manifest is written
            if id(blob) not in blob_results and id(blob) not in excluded:
                blob_results[id(blob)] = build_blob_item(blob, blob_dir, False, make_cache)
        failed_blob_stems = {blob.stem for blob in blobs
                             if blob_results.get(id(blob), {}).get('status') not in (STATUS_BUILT, STATUS_SKIPPED)}
        for index, item in enumerate(items_to_build):
            print(f'\n[meta {index + 1}/{len(items_to_build)}] {item.label} -> {item.file_path(output_dir)}', flush=True)
            if item.blob_stem in failed_blob_stems:
                result = _result(item.label, item.stem, item.file_path(output_dir))
                result['error'] = f'blob file {item.factory.get_blob_file_name()} was not built'
                print(f'{item.label}: FAILED: {result["error"]}', flush=True)
                item_results[id(item)] = result
                continue
            item_results[id(item)] = build_item(item, output_dir, blob_dir, args.overwrite, make_cache)
    except KeyboardInterrupt:
        print('\nInterrupted.', flush=True)

    ordered = []
    for blob in blobs:
        if id(blob) in blob_results:
            ordered.append(blob_results[id(blob)])
        else:
            reason = dict((id(i), r) for i, r in missing).get(id(blob), 'not built (interrupted)')
            status = STATUS_MISSING if id(blob) in excluded else STATUS_FAILED
            ordered.append(dict(_result(blob.label, blob.stem, blob.file_path(blob_dir)), status=status, seconds=None, error=reason))
    for item in items:
        if id(item) in item_results:
            ordered.append(item_results[id(item)])
        elif item in duplicates:
            ordered.append(dict(_result(item.label, item.stem, item.file_path(output_dir)), status=STATUS_DUPLICATE,
                                seconds=None, error=f'same file as an earlier entry ({item.stem})'))
        elif id(item) in excluded or item.blob_stem in excluded_blob_stems:
            reason = dict((id(i), r) for i, r in missing).get(id(item), 'its blob file could not be built')
            ordered.append(dict(_result(item.label, item.stem, item.file_path(output_dir)), status=STATUS_MISSING,
                                seconds=None, error=reason))
        elif item in items_to_build:
            ordered.append(dict(_result(item.label, item.stem, item.file_path(output_dir)), status=STATUS_FAILED,
                                seconds=None, error='not built (interrupted)'))
        else:
            path = item.file_path(output_dir)
            ordered.append(dict(_result(item.label, item.stem, path), status=STATUS_SKIPPED, seconds=None,
                                file_size=os.path.getsize(path)))
    print_summary(ordered)
    failures = sum(1 for result in ordered if result['status'] == STATUS_FAILED)
    return min(failures, 255)


if __name__ == '__main__':
    sys.exit(main())
