import os
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from trackit.miscellanies.system.operating_system.path import join_paths
from .engine import MetadataStorage, MetadataStorageConstructor, BlobStore, BlobKey, write_blob
# the bounding box / category helpers are format independent, share them with the plain memory mapped format
from trackit.datasets.common.specialization.memory_mapped.constructor import (
    memory_mapped_constructor_get_bounding_box,
    memory_mapped_constructor_generate_bounding_box_matrix,
    memory_mapped_constructor_generate_bounding_box_validity_flag_vector,
    memory_mapped_constructor_generate_object_category_id_vector,
)

__all__ = ['packed_constructor_common_preliminary_works', 'packed_constructor_commit_data',
           'image_blob_key', 'frame_blob_key', 'blob_reference', 'blob_attributes_of_base_dataset',
           'iter_base_dataset_blob_entries', 'build_blob_from_base_dataset',
           'memory_mapped_constructor_get_bounding_box', 'memory_mapped_constructor_generate_bounding_box_matrix',
           'memory_mapped_constructor_generate_bounding_box_validity_flag_vector',
           'memory_mapped_constructor_generate_object_category_id_vector']


# ---- blob keys: a file is identified by the parts of its path relative to the dataset root, as the base dataset
# keeps them (the same strings the base dataset joins with the root to open the file) ----
def image_blob_key(base_image: dict) -> BlobKey:
    """Key of an image of a base image dataset (CLS, DET)."""
    return (base_image['path'],)


def frame_blob_key(base_sequence: dict, base_frame: dict) -> BlobKey:
    """Key of a frame of a base video dataset (SOT, MOT): the sequence directory and the frame file."""
    return (base_sequence['path'], base_frame['path'])


def blob_reference(blob: BlobStore) -> dict:
    """What a metadata file records about the blob file it was built against (dataset attributes key 'blob'):
    the file name stem to look it up by and the fingerprint to accept it by."""
    stem = os.path.splitext(os.path.basename(blob.path))[0]
    return {'stem': stem, 'fingerprint': blob.fingerprint, 'num_entries': blob.num_entries}


# ---- blob file of a base dataset ----
def blob_attributes_of_base_dataset(base_dataset: dict) -> dict:
    return {'name': base_dataset['name'], 'split': tuple(base_dataset['split']),
            'extra_flags': tuple(base_dataset.get('extra_flags', ())), 'version': base_dataset['version'][1]}


def iter_base_dataset_blob_entries(base_dataset: dict, root_path: str) -> List[Tuple[BlobKey, str]]:
    """(key, file path) of every image file of a base dataset, in dataset order (image order, or sequence then
    frame order so the frames of a sequence are contiguous in the blob file); a file referenced twice is listed
    once. The base dataset must be the unfiltered one, so that every filtered view of it finds its files."""
    if 'sequences' in base_dataset:
        keys = [frame_blob_key(base_sequence, base_frame)
                for base_sequence in base_dataset['sequences'] for base_frame in base_sequence['frames']]
    elif 'images' in base_dataset:
        keys = [image_blob_key(base_image) for base_image in base_dataset['images']]
    else:
        raise ValueError('base dataset holds neither sequences nor images')
    return [(key, join_paths(root_path, *key)) for key in dict.fromkeys(keys)]


def build_blob_from_base_dataset(base_dataset: dict, root_path: str, path: str,
                                 progress_callback: Optional[Callable[[int, int], None]] = None) -> BlobStore:
    """Writes <path> (a .blob file) holding every image file of the unfiltered base dataset, read from root_path.
    progress_callback(done, total) counts the files."""
    if base_dataset.get('filters'):
        raise ValueError('a blob file is built from the unfiltered base dataset, '
                         f'got one with filters {base_dataset["filters"]}')
    return write_blob(path, blob_attributes_of_base_dataset(base_dataset),
                      iter_base_dataset_blob_entries(base_dataset, root_path), progress_callback)


# ---- metadata file of a (filtered) base dataset ----
def packed_constructor_common_preliminary_works(base_dataset: dict, base_dataset_type: str, blob: BlobStore,
                                                        path: str, scheme_version: int,
                                                        target_dataset_type_name: str, dataset_key_exclude_list: list):
    """Creates the metadata constructor and appends the dataset attributes as item 0, including under 'blob' the
    reference to the blob file the locators of this metadata file address (blob must be the blob file of the
    same, unfiltered dataset split). The attributes dict stays mutable until construct(): constructor.get_item(0)
    returns it."""
    assert base_dataset['type'] == base_dataset_type
    expected = blob_attributes_of_base_dataset(base_dataset)
    actual = {key: blob.attributes.get(key) for key in expected}
    actual['split'] = tuple(actual['split'] or ())
    actual['extra_flags'] = tuple(actual['extra_flags'] or ())
    if actual != expected:
        raise ValueError(f'{blob.path} is the blob file of {actual}, the dataset is {expected}')

    base_dataset_filters = base_dataset['filters'] if 'filters' in base_dataset else []

    constructor = MetadataStorageConstructor(path)

    dataset_attributes = {'name': base_dataset['name'], 'split': base_dataset['split'],
                          'extra_flags': base_dataset['extra_flags'],
                          'version': [scheme_version, base_dataset['version'][1]],
                          'filters': base_dataset_filters, 'type': target_dataset_type_name,
                          'blob': blob_reference(blob), 'built_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}

    if 'context' in base_dataset:
        dataset_attributes['context'] = base_dataset['context']

        bounding_box_data_type = base_dataset['context']['bounding_box_data_type']
        if bounding_box_data_type == 'int':
            bounding_box_data_type = np.int64
        elif bounding_box_data_type == 'float':
            bounding_box_data_type = np.float64
        else:
            raise RuntimeError(f"Unknown value {bounding_box_data_type}")
    else:
        bounding_box_data_type = None

    if 'category_id_name_map' in base_dataset:
        dataset_attributes['category_id_name_map'] = base_dataset['category_id_name_map']

    for dataset_attribute_key, dataset_attribute_value in base_dataset.items():
        if dataset_attribute_key in dataset_key_exclude_list:
            continue
        dataset_attributes[dataset_attribute_key] = dataset_attribute_value

    constructor.append(dataset_attributes)

    return constructor, bounding_box_data_type


def packed_constructor_commit_data(data_matrix, constructor: MetadataStorageConstructor) -> MetadataStorage:
    """data_matrix: one row per sequence / image, one cell per column. A cell is None (stored as -1 in the index
    matrix) or any item (dict, numpy array, a blob locator table from BlobStore.locate()); the same object placed
    in several rows is stored once, so a dataset-wide table whose row i belongs to row i of the index matrix is
    possible. The index matrix is appended as item 1, the cells follow in row order."""
    index_matrix = []
    cell_indices = {}   # id(cell) -> item index, for cells shared between rows (all cells stay alive in data_matrix)
    ordered_cells = []
    first_index = len(constructor) + 1  # the index matrix itself is appended first

    for data_row in data_matrix:
        indices_row = []
        for data in data_row:
            if data is None:
                indices_row.append(-1)
                continue
            index = cell_indices.get(id(data))
            if index is None:
                index = first_index + len(ordered_cells)
                cell_indices[id(data)] = index
                ordered_cells.append(data)
            indices_row.append(index)
        index_matrix.append(indices_row)

    constructor.append(np.asarray(index_matrix, dtype=np.int64))
    for cell in ordered_cells:
        constructor.append(cell)

    return constructor.construct()
