# Packed dataset format (`.meta` + `.blob`)

A dataset is shipped as two files that can be copied anywhere:

* `<base stem>.blob`: the original encoded image files of the whole, **unfiltered** dataset split, back to back,
  plus an index (the `[offset, length]` and the key of every file) and the attributes identifying the split. It is
  built once per split and shared by every filter list.
* `<stem>.meta`: the metadata of one **filtered** view of that split, the same items the plain `memory_mapped`
  format stores (dataset attributes, index matrix, per sequence / per image attribute dicts, bounding box
  matrices, ...), where the images are addressed by `[offset, length]` tables into the data section of the blob
  file. It records the fingerprint of the blob file it was built against; a metadata build reads no image and takes
  seconds, so new filters only cost a new `.meta`.

The two files are looked up independently (consts.yaml `dataset_paths`), so they may live in different
directories, e.g. the small `.meta` files on local disk and the `.blob` files on a shared volume.

## Layout

```
<stem>.meta
offset  size      content
0       64        header: magic "trkm", format version, metadata offset/size, item count
64      M         metadata section
                    int64[n + 1]   item boundaries (relative to the item area)
                    items          8-byte aligned; uint32 type, then either a pickle or
                                   uint32 descriptor size + pickled (dtype, shape) + padding + raw array bytes

<base stem>.blob
offset  size      content
0       64        header: magic "trkb", format version, entry count, data offset/size, index offset/size
64      pad       zero padding up to 4096
4096    S         data section: the files, back to back, in entry order
                  index section (8-byte aligned, right after the data)
                    int64[N, 2]    [offset within the data section, length] of every entry
                    pickle         the keys (tuples of path parts), in entry order
                    pickle         attributes: name, split, extra_flags, version (base data version),
                                   num_entries, data_size, fingerprint, built_at
```

A metadata file references files of the blob file through *blob locators*: `int64` items of shape `(n, 2)` holding
`[offset within the data section, length]` per file. A locator can be per sequence (row = frame index) or
dataset-wide (row = image index; the same table object placed in every row of the data matrix is stored once).
Which one a dataset type uses is listed under [Variants](#variants).

### Keys and fingerprint

The **key** of a file is the tuple of the parts of its path relative to the dataset root, exactly the strings the
base dataset joins with the root to open it: `(sequence path, frame file)` for video datasets, `(image path,)` for
image datasets (`constructor.frame_blob_key` / `image_blob_key`). Filters only drop, reorder or annotate
sequences, frames and images and never touch their paths, so a frame of any filtered view of the split finds its
file in the blob file by key (`BlobStore.locate(keys)` at metadata build time). A file referenced several times
by the base dataset is stored once. Entries are in dataset order: image order, or sequence then frame order, so
the frames of a sequence are contiguous.

The **fingerprint** is the md5 over `(key parts, length)` of every entry in order. Two blob files with the same
fingerprint have the same data layout (same files, same sizes, same order), so the `[offset, length]` rows of a
metadata file are valid for either; a blob file built from changed data gets a different fingerprint and is
rejected by every metadata file built against the old one (`blob fingerprint mismatch`), never read wrongly.

## Why the images are kept apart from the attributes

* Attributes are scanned in bulk (filters, samplers, `get_all_*`) and are tiny; images are read one at a time
  and are large. Keeping them in separate files (and, inside the blob file, apart from its index) means an
  attribute scan never pulls image pages into memory.
* Each file is memory mapped once; metadata items, index tables and embedded files are zero-copy `memoryview`
  slices of the mappings, loaded on demand and shared between worker processes through the page cache. Only the
  two index tables of the metadata file are pinned (see below); image pages are read with readahead turned off.
  A blob locator is read one 16-byte row at a time (`BlobLocator`), so even a dataset-wide table for millions
  of images is never copied into process memory. The blob file's own index (keys, table) is only touched by the
  metadata builder.
* Metadata can be rebuilt (new filters, schema bumps) without rewriting the images, and several filtered views
  share one copy of the images.
* Construction streams the images one by one into the blob file and writes the index after them, so peak memory
  does not grow with the dataset size.

## Index table residency

Every access starts from two tables of the metadata file: the storage's item boundaries (`int64[num_items + 1]`,
read by every item lookup) and the dataset's index matrix (item 1). `PackedDataset(...,
resident_index_tables=True)` pins exactly these two through `storage.lock_item_boundaries()` and
`storage.lock_item(1)`, which `mlock()` the pages holding them. They are faulted in once and can not be evicted,
and since they are file backed there is one physical copy for all processes using the file (about 8 bytes per
item plus 8 bytes per index matrix column per row: 24 / 48 / 48 / 72 bytes for CLS / DET / SOT / MOT, pinned
once per host rather than copied per worker). When locking is not permitted
(`RLIMIT_MEMLOCK`, commonly 64 KB in containers) or `mlock` is unavailable, the pages are only warmed up with
`MADV_WILLNEED` and a touch. `dataset.index_tables_residency` tells which happened per table (`'locked'`,
`'warmed'`, `'none'`) and `dataset.index_tables_resident_fraction()` reports the share of resident pages through
`mincore()`. Attribute dicts, bounding boxes, locator tables and the blob file are not pinned; they stay demand
paged.

## Reading images

`frame.get_image_bytes()` reads one locator row (16 bytes of the metadata file) and then the file with
`os.pread()` on the blob file's descriptor: one request for the whole file, no GIL held while the kernel reads,
and `POSIX_FADV_RANDOM` / `MADV_RANDOM` on the data section so exactly the requested range is fetched. A network
file system may answer a read with `EAGAIN` while its transport reconnects (seen on CIFS over SMB Direct); that is
retried with growing delays and, if it persists, the range is copied out of the mapping instead. Where `os.pread`
is missing (Windows) the range is always copied out of the mapping.
`frame.get_image_bytes_view()` is the zero-copy view of the same file inside the blob file's mapping.

## Pickling

`MetadataStorage.__getstate__` and `BlobStore.__getstate__` keep only the file path, and dataset objects drop their
array views (index matrix) when pickled and re-create (and re-pin) them afterwards. A dataset pickled into a
DataLoader worker (e.g. with the `spawn` start method) is a few KB and re-opens the two files instead of copying
their contents.

## Variants

Four dataset types have a packed variant, each in
`trackit/datasets/<TYPE>/specialization/packed/` (`constructor.py` and `dataset.py`).
All of them share the same skeleton:

* metadata item 0: the dataset attributes dict (`name`, `split`, `extra_flags`, `version = [schema version,
  base data version]`, `filters`, `type`, `blob = {'stem', 'fingerprint', 'num_entries'}` of the blob file,
  `built_at`, optional `context` and `category_id_name_map`, plus any extra base dataset keys), written by
  `packed_constructor_common_preliminary_works` (which also checks that the blob file is the one of the
  same unfiltered split: name, split, extra flags, base data version);
* metadata item 1: the `int64` index matrix, one row per image (CLS, DET) or per non-empty sequence (SOT, MOT;
  sequences without frames are skipped as in the plain variant), one column per cell, `-1` = absent. The cells
  follow as items in row order (`packed_constructor_commit_data`); an object shared between rows (the
  dataset-wide locator table) becomes a single item;
* a constructor `construct_*_packed_from_base_*_dataset(base_dataset, blob, path)` writing the metadata
  file `path` of a (filtered) base dataset against the `BlobStore` `blob` and returning the `MetadataStorage`, and
  a loader `<Dataset>.load(meta_path, blob_path, resident_index_tables=True)` that takes no root path.

| Type | Constructor | Dataset class | `type` / schema `__version__` | Row | Blob locator |
| --- | --- | --- | --- | --- | --- |
| CLS | `construct_image_classification_dataset_packed_from_base_image_dataset` | `ImageClassificationDataset_Packed` | `ImageClassification` / 1 | image | dataset-wide, column 2 |
| DET | `construct_detection_dataset_packed_from_base_image_dataset` | `DetectionDataset_Packed` | `Detection` / 1 | image | dataset-wide, column 5 |
| SOT | `construct_single_object_tracking_dataset_packed_from_base_video_dataset` | `SingleObjectTrackingDataset_Packed` | `SingleObjectTracking` / 1 | non-empty sequence | one per sequence, column 5 |
| MOT | `construct_multiple_object_tracking_dataset_packed_from_base_video_dataset` | `MultipleObjectTrackingDataset_Packed` | `MultipleObjectTracking` / 2 | non-empty sequence | one per sequence, column 8 |

### Locator granularity

* **Dataset-wide (CLS, DET)**: one `int64 (num_images, 2)` table; row *i* belongs to image *i*. The constructor
  places the same array in every row, so it is stored once and every row of the locator column holds the same
  item index. `__init__` checks `index_matrix[0, col] == index_matrix[-1, col]` (`ValueError` otherwise) and wraps
  the item in a single `BlobLocator` (`dataset.image_locator`, `None` for an empty dataset); the row is read
  inside `image.get_image_bytes()` / `get_image_bytes_view()`, so attribute-only scans never touch the table.
* **Per sequence (SOT, MOT)**: one `int64 (number_of_frames, 2)` table per sequence, row = frame index.
  `dataset[i]` wraps the sequence's item in a `BlobLocator` (header parse only, like the other per-sequence
  items); the row is read inside `frame.get_image_bytes()` / `get_image_bytes_view()`. Negative frame indices
  count from the end, as in the plain variant.

### Index matrix columns

Columns before the locator column are those of the plain `memory_mapped` variant, in the same order; a `-1` cell
means the item is absent. Bounding box matrices are `int64` or `float64` following the dataset context; an object
or frame without a box has validity flag `False` and a `-1` row (`NaN` in a `float64` SOT or DET matrix).

**CLS** (`ImageClassificationDataset_Packed`)

| Column | Content |
| --- | --- |
| 0 | image attributes dict `{'size': int (2,) (w, h), 'category_id'}` |
| 1 | optional image attributes dict, or `-1` |
| 2 | dataset-wide blob locator, `int64 (num_images, 2)`, row *i* = image *i* |

**DET** (`DetectionDataset_Packed`)

| Column | Content |
| --- | --- |
| 0 | image attributes dict `{'size': int (2,) (w, h), 'number_of_objects'}` |
| 1 | bounding box matrix `(num_objects, 4)`, or `-1` when no object has a box |
| 2 | bounding box validity flag vector `bool (num_objects,)`, or `-1` |
| 3 | object category id vector `int64 (num_objects,)`, `-1` entries mean no category (returned as `None`), or `-1` |
| 4 | optional image attributes dict, incl. `'objects': {object_index: {...}}` for optional object attributes, or `-1` |
| 5 | dataset-wide blob locator, `int64 (num_images, 2)`, row *i* = image *i* |

**SOT** (`SingleObjectTrackingDataset_Packed`)

| Column | Content |
| --- | --- |
| 0 | sequence attributes dict: `'name'`, `'number_of_frames'`, optional `'fps'`, `'category_id'`, `'frame_size'` (`int (2,)`, when all frames share a size) |
| 1 | image size matrix `int (number_of_frames, 2)`, only when the frame sizes differ, else `-1` |
| 2 | bounding box matrix `(number_of_frames, 4)`, or `-1` |
| 3 | bounding box validity flag vector `bool (number_of_frames,)`, or `-1` |
| 4 | optional sequence attributes dict `{'object': {...}, 'frames': {frame_index: {..., 'object': {...}}}, ...}`, or `-1` |
| 5 | blob locator of the sequence, `int64 (number_of_frames, 2)`, row = frame index |

**MOT** (`MultipleObjectTrackingDataset_Packed`)

| Column | Content |
| --- | --- |
| 0 | sequence attributes dict: `'name'`, optional `'fps'`, `'objects': {object_id: {optional 'category_id', 'object_attributes_index_range'}}`, `'frames': [{'object_attributes_index_range'}, ...]` (one dict per frame), `'frame_size'` (`int (2,)`, when all frames share a size) |
| 1 | per-frame image size matrix `int (num_frames, 2)`, or `-1` when `frame_size` is set |
| 2 | frame object -> object annotation index vector (`int32`), or `-1` |
| 3 | frame object id vector, or `-1` |
| 4 | object frame index vector, or `-1` |
| 5 | object bounding box matrix `(num_annotations, 4)`, or `-1` when nothing is annotated |
| 6 | object bounding box validity flag vector `bool`, or `-1` when no flag was ever set |
| 7 | additional sequence / object / frame / frame-object attributes dict, or `-1` |
| 8 | blob locator of the sequence, `int64 (num_frames, 2)`, row = frame index |

### Dropped versus the plain `memory_mapped` variant, and what replaced it

Everything about paths is gone from the stored metadata and from the API; the image bytes are addressed through
the locator column instead.

| Type | Dropped from the metadata | Added |
| --- | --- | --- |
| CLS | `image_attributes['path']` | locator column 2 |
| DET | `image_attributes['path']` | locator column 5 |
| SOT | `sequence_attributes['path']` and the per-frame `sequence_attributes['frames']` list of `{'path'}` dicts | `sequence_attributes['number_of_frames']` (what `len(sequence)` reads), locator column 5 |
| MOT | `sequence_attributes['path']` and the `'path'` key of every `sequence_attributes['frames'][i]` dict (the dicts stay, holding only `object_attributes_index_range`) | locator column 8 |

On the API side, for all four types:

* dropped: the `root_path` argument of `load`, `get_root_path()` / `set_root_path()` on the dataset and
  `get_image_path()` on the image (CLS, DET) / frame (SOT, MOT) objects;
* added: `get_image_bytes() -> bytes` on the image / frame objects (the encoded file read out of the blob file with
  `os.pread`) and `get_image_bytes_view() -> memoryview` (a zero-copy, read-only view of the same file inside the
  blob file's mapping; `len(view)` is the encoded size), `dataset.get_blob_reference()` and `dataset.blob` (the
  `BlobStore`). Nothing is decoded here; `get_image_size()` keeps returning the `(w, h)` recorded at build time,
  and decoding is done by the data pipeline (`PackedDatasetImageDecoder` in `trackit/data/source/dataset/image_decoder.py`);
* unchanged: every other item, the column order and the accessor names and semantics of the plain variant.

## API

* `engine.MetadataStorage(path)`: items by index (`storage[i]`, a Python object or a read-only numpy array viewing
  the mapping), `lock_item(i)` / `lock_item_boundaries()` / residency queries; `engine.MetadataStorageConstructor(path)`:
  `append(obj)`, `construct()`.
* `engine.BlobStore(path)`: `attributes`, `num_entries`, `fingerprint`, `get(offset, length)` (bytes via `os.pread`;
  on Windows a copy out of the mapping), `get_view(offset, length)` (zero-copy view), and for builders `keys()`
  (the pickled key list), `table` (the `(N, 2)` view) and `locate(keys) -> int64 (n, 2)`;
  `engine.write_blob(path, attributes, entries, progress_callback)` streams `(key, file path or bytes)` entries
  into a new blob file.
* `engine.BlobLocator(storage, item_index, blob)`: lazy view of a locator item; `locator[row]` -> `(offset, length)`,
  `locator.get_blob(row)`, `locator.get_blob_view(row)`, `locator.to_array()` for bulk use.
* `constructor.build_blob_from_base_dataset(base_dataset, root_path, path, progress_callback)`: the blob file of an
  unfiltered base dataset (`iter_base_dataset_blob_entries` lists its `(key, file path)` entries);
  `constructor.packed_constructor_common_preliminary_works` / `packed_constructor_commit_data`: the
  drop-in counterparts of the plain memory mapped helpers for the metadata file; `frame_blob_key` / `image_blob_key`.
* `dataset.PackedDataset(storage, blob, ...)`: base class holding the metadata storage, the blob store, the
  dataset attributes and the index matrix (a view over the mapping, pinned by default); it rejects a blob store whose
  fingerprint is not the recorded one. A concrete dataset wraps its locator item(s) in `BlobLocator` (dataset-wide:
  one at load time; per sequence: when the sequence is accessed, see [Variants](#variants)).
* `trackit/datasets/{CLS,DET,SOT,MOT}/specialization/packed`: the concrete datasets.
  Constructor functions, dataset classes and the per type index matrix columns are listed under
  [Variants](#variants); every dataset is loaded with `<Dataset>.load(meta_path, blob_path, resident_index_tables=True)`.

## Building and using the files

The files are built once on a machine that has the raw dataset (`build_packed_datasets.py`), copied
anywhere, and found again by the training / evaluation side through the `dataset_paths` list of `consts.yaml`.
The raw dataset paths (`*_PATH` in `consts.yaml`) may stay empty on the consuming machine. The training command
line and the dataset list yamls (`config/_dataset/*.yaml`) are the same in both cases; with `dataset_paths` empty,
nothing changes compared to the plain `memory_mapped` path.

### File names

```
meta stem = get_dataset_cache_file_stem(name, splits, extra_flags, filters)   # trackit/datasets/common/cache_path.py
          = slugify(generate_dataset_unique_id(name, splits, extra_flags, filters if filters else None))
blob stem = get_dataset_cache_file_stem(name, splits, extra_flags, None)      # the same seed without filters
```

`_PackedDatasetFactory.get_meta_file_name(filters)` / `get_blob_file_name()`
(`trackit/datasets/common/factory_packed.py`) compute them for a seed. The meta stem is the very stem the
`.pkl` / `.np` caches use (`trackit/datasets/cache/<Type>/filtered/<stem>.np`), so the `.meta` of a yaml entry has
the same name as its `.np` cache. A stem reads `<name>[-<split>][-<extra flags joined by +>]-<md5>`, slugified
(lower case, `+` and every other non `[a-z0-9_-]` character removed, runs of `-` / spaces collapsed to one `-`);
the md5 covers `name`, `str(filters)` (when there are any) and `str(extra_flags)` (a tuple, `()` for a seed
without flags).

| Changing ... | Effect |
| --- | --- |
| the dataset name | both stems |
| the split (`splits:` in the yaml) | the prefix of both stems |
| extra flags (seed parameters that add a flag, e.g. GOT10k `data_specs`, COCO `version`) | both stems: a flag that selects other data gets its own blob file |
| the filters: class, parameters, or their order (the entry's own `filters:` come first, the yaml's global `filters:` after them; `None` and `[]` are the same) | the meta stem only; the blob file is shared |
| `seed.version` (the `version=` of the Seed, i.e. the Impl data version), the file schema versions, the raw dataset path, the yaml file the entry came from | nothing: not part of the names. `seed.version` and the schema versions are checked when the files are loaded instead |

One (dataset, split) therefore shows up under several meta stems when yamls apply different filters to it
(`got-10k-val-8968742d…` for `val.yaml`, which has the filters of `train.yaml`, `got-10k-val-efc28e66…` for
`test-got10k-val.yaml`, which has the filters of `test.yaml`), all of them
referring to the one `got-10k-val-<md5 without filters>.blob`. The `<stem>.json` manifests written next to the
files tell which entry a stem belongs to.

### Building: `build_packed_datasets.py`

Run from the repository root, on a machine where the raw datasets of the yaml are configured in `consts.yaml`:

```
python build_packed_datasets.py <dataset_list.yaml> <output_dir> [--blob-dir DIR]
        [--only NAME[:SPLIT] ...] [--overwrite] [--rebuild-blob] [--skip-missing] [--jobs N]
        [--cache-dir DIR] [--no-base-cache]

python build_packed_datasets.py config/_dataset/train.yaml /data/meta --blob-dir /data/blob
python build_packed_datasets.py config/_dataset/test.yaml  /data/meta --blob-dir /data/blob --only GOT10k:test
```

| Option | Meaning |
| --- | --- |
| `<dataset_list.yaml>` | the same yaml the training / evaluation side uses (`!include` / `!const` are resolved against `consts.yaml`); every (dataset, split) entry becomes one `<stem>.meta`, every distinct (dataset, split) one `<base stem>.blob` |
| `<output_dir>` | created if missing; receives `<stem>.meta` and `<stem>.json` (flat) |
| `--blob-dir DIR` | receives `<base stem>.blob` and `<base stem>.json` (default: `<output_dir>`); one blob directory can serve the metadata files of several yamls |
| `--only NAME[:SPLIT]` | build only these entries; `NAME` is the yaml `name` or the seed name, case-insensitive, `NAME` alone selects all its splits; repeatable; an unknown name lists the available `NAME:SPLIT` labels and exits |
| `--overwrite` | rebuild metadata files that exist and are up to date (seconds each) |
| `--rebuild-blob` | rebuild blob files that exist and match (reads every image again) |
| `--skip-missing` | skip entries whose raw dataset path is unset or does not exist instead of aborting |
| `--jobs N` | build up to N blob files in parallel, one spawned worker process per blob file (memory: N times the largest base dataset dict) |
| `--cache-dir DIR` | put the intermediate base dataset cache (`.pkl`, the same files the training side writes under `trackit/datasets/cache`) into `DIR` |
| `--no-base-cache` | do not write the intermediate `.pkl` cache at all |

What one run does:

1. resolves the yaml with `trackit.datasets.common.from_config.iter_dataset_specs` (the function the training
   side uses too, so the stems agree), prints every entry with its `.meta` and `.blob` file names, and decides what
   has to be built: a blob file that is missing or does not match its seed (or `--rebuild-blob`), a metadata file
   that is missing, does not match or refers to another blob file (or `--overwrite`). Entries whose raw path is
   needed for that but unset or missing are listed under `Raw dataset path missing for:`; without `--skip-missing`
   the run stops there with exit code 2 and nothing is written. Entries resolving to the same stem are built once
   (`duplicate` in the summary).
2. builds the blob files (`_PackedDatasetFactory.build_blob`): the unfiltered base dataset (from the
   `.pkl` cache when present) lists the files, which are streamed into `<base stem>.blob.lock` with a tqdm bar and
   renamed into place at the end, so a readable blob file is always complete; a failed build removes its `.lock`.
3. builds the metadata files (`build`): the filtered base dataset (from the `.pkl` cache when
   present) is written against the blob file's index; no image is read. The new file is loaded back (identity
   check, blob fingerprint, `len > 0`, `get_version() == seed.version`) and `<stem>.json` is written.
4. a failing item (unreadable image, ...) is reported with its traceback and the others continue (a metadata file
   whose blob file failed is reported as failed too); the summary table lists every blob and metadata file as
   `built`, `skipped`, `failed`, `missing` or `duplicate`, and the exit code is the number of failed items (0 when
   all succeeded). Ctrl-C prints the summary with the unbuilt items as failed.

The CLI does not initialise torch, `torch.distributed`, the random seeds or wandb. The base dataset is built the way
the training side builds it (`PackedDatasetFactory.get_base_datasets`, the same filtered / unfiltered
`.pkl` caches the memory-mapped `DatasetFactory` reads and writes), so without `--cache-dir` /
`--no-base-cache` the intermediate `.pkl` caches land in `trackit/datasets/cache` like a training run's would.

The manifests are informational (the lookup never reads them). `<stem>.json` of a metadata file holds
`manifest_schema_version`, `kind: meta`, `file`, `stem`, `dataset_type`, `name`, `split`, `extra_flags`, `filters`,
`seed_version`, `format_schema_version`, `num_items`, `file_size`, `blob` (`file`, `stem`, `fingerprint`,
`num_entries`), `built_at`, `build_seconds`, `source` (`yaml`, `entry_index`, `entry`, `root_path`) and `built_by`;
`<base stem>.json` of a blob file holds `kind: blob`, `name`, `split`, `extra_flags`, `seed_version`, `num_entries`,
`data_size`, `fingerprint`, `file_size`, `built_at`, `build_seconds` and `source`.

Programmatically: `PackedDatasetFactory.build(filters, meta_dir, blob_dir=None,
progress_callback=None, make_cache=True, overwrite=False, rebuild_blob=False) -> List[(meta path, blob path)]`
(one pair per split; the blob file is built first when missing) and `build_blobs(blob_dir, ...)`, or the same
methods on a single `_PackedDatasetFactory` (`factory.factories[i]`). The typed factories are
`SingleObjectTrackingDatasetFactory_Packed`, `DetectionDatasetFactory_Packed`,
`MultipleObjectTrackingDatasetFactory_Packed` and `ImageClassificationDatasetFactory_Packed`
(`trackit/datasets/<TYPE>/factory_packed.py`), or `DatasetSpec.packed_factory()` for a yaml entry.
They are independent copies of the memory-mapped factories (no inheritance), so `trackit/datasets/common/factory.py`
and the typed `factory.py` modules are untouched by the packed support and can be retired on their own.

### Using: `dataset_paths` in `consts.yaml`

```yaml
# directories searched (in order) for the <stem>.meta and <base stem>.blob files; the two may live in different directories
dataset_paths: ['/data/meta', '/data/blob']
```

`trackit/data/source/dataset/builder.py` (`_get_packed_dataset_search_dirs`) normalises the value once per
`build_datasets_from_config` call and passes it as `search_dirs` to
`_PackedDatasetFactory.try_load(filters, search_dirs)` of every split of every entry:

* the list order is the search order: the first metadata file that loads and passes the identity check wins, then
  the first blob file (looked up by the name the metadata file records) with the recorded fingerprint;
* a plain string is one directory; `~` is expanded; a relative entry is resolved against the repository root
  (`get_project_root_path()`, the directory holding `consts.yaml`), not against the current directory;
* a directory that does not exist is kept in its position and reported once per process
  (`Warning: consts.yaml dataset_paths entry <abs path> is not an existing directory`);
* `dataset_paths: []`, `null` or no key at all means no lookup: the `.np` cache / raw data path is taken exactly as
  before.

#### Lookup and identity check

`_PackedDatasetFactory.try_load(filters, search_dirs, resident_index_tables=True, announce=True)` is a pure
lookup: it returns the loaded `*_Packed` dataset or `None`, never builds anything, never deletes a file and
never falls back to another format itself (the caller decides, see 6.). The builder calls it for every split before
anything else, inside the DDP barrier that already guards cache construction; `load(filters, search_dirs)` is
the programmatic form, raising `RuntimeError: dataset <name>: no packed dataset was found: expected
<stem>.meta and <base stem>.blob in <dirs | (none)>` instead of returning `None`. The lookup goes:

1. `<dir>/<stem>.meta` is looked up in every search directory. When several directories hold the file,
   `Warning: <stem>.meta exists in several directories, trying in order: ...` is printed and they are tried in order.
2. a candidate's attributes are read; any failure (damaged file, other schema version, a stored filter whose class
   or parameters no longer exist, ...) prints `Skipping metadata file <path>: failed to load (<Type>: <message>)` and
   the next candidate is tried.
3. the file must match the seed and filters the yaml asks for: `name == seed.name`, `split == seed.data_split`,
   `extra_flags == seed.extra_flags`, `version == seed.version` and `filters == (filters or [])` (filters compare by
   class and `__dict__`). A mismatch prints `Skipping metadata file <path>: <reason>` (`name mismatch`,
   `split mismatch`, `extra_flags mismatch`, `version mismatch`, `filters mismatch`, each with the file's and the
   expected value) and continues.
4. the blob file the metadata file names (`attributes['blob']['stem'] + '.blob'`) is looked up in every search
   directory; a candidate that fails to load or whose fingerprint is not the recorded one is skipped
   (`Skipping blob file <path>: fingerprint ... is not the expected ...`). Without a usable blob file the metadata
   file is skipped (`its blob file <name> (fingerprint ...) was not found in <dirs>`).
5. a hit prints `<stem>: metadata file <path>, blob file <path>` and the `*_Packed` dataset is returned;
   `build_dataset_as_data_source` wraps it in the same `SOTDataset` / `DETDataset` / `MOTDataset` classes as a
   memory-mapped dataset, and frames are decoded from the embedded bytes by `PackedDatasetImageDecoder`
   (`trackit/data/source/dataset/image_decoder.py`, built on `frame.get_image_bytes()`). CLS files can be built but
   have no data-source wrapper.
6. no hit (`try_load` returns `None`): the fallback is the builder's decision. When the raw dataset path is
   configured (`seed.root_path` is not `None`) it uses the original memory-mapped `_DatasetFactory.construct`
   (`.np` cache / raw data) as before (a `.meta` + `.blob` pair takes precedence over an existing `.np`); when it is
   not, the training / evaluation run stops with

   ```
   RuntimeError: dataset GOT-10k-train: raw dataset path is not configured (consts.yaml) and no packed
   dataset was found: expected got-10k-train-got10k_vot_train_split-ab8493caa04a469c3cbc30710b189f0d.meta and
   got-10k-train-got10k_vot_train_split-7c99ed5ed8b6d798a9b114c262a0761c.blob in /data/meta, /data/blob
   ```

   listing the expected file names and the searched directories (`(none)` when `dataset_paths` is empty).

Because the seed no longer needs the raw path (`BaseSeed` accepts `root_path=None`, `require_root_path()` is only
called when a base dataset or a blob file has to be built), the `*_PATH` entries of the consuming machine's
`consts.yaml` can stay `''`.

To see which file names a yaml expects without building anything, run the CLI on the consuming machine: it prints
every entry with its `.meta` and `.blob` names and then stops at the raw path pre-check.

### When a file has to be rebuilt

* new or changed filters, parameters or order: a new meta stem; only a new `.meta` is built (seconds, from the
  base `.pkl` cache or the raw annotations), the blob file is reused;
* changed extra flags: both stems change; a new blob file is built from the raw data;
* a `version=` bump of the Seed: same stems; the blob file is rejected with `version mismatch` and rebuilt by the
  CLI on the next run (then the metadata files, whose recorded fingerprint no longer matches if the data changed);
* a schema bump of the metadata format (`IncompatibleError`) or of the blob format: rebuilt by the CLI on the next
  run (`--rebuild-blob` is not needed for a format bump, the file simply fails to load);
* a change inside a filter's implementation that keeps its class name and parameters, or in a dataset Impl without
  a version bump: undetectable by name or identity check, rebuild with `--overwrite` / `--rebuild-blob`.
