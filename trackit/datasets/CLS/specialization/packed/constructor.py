import numpy as np

from trackit.datasets.common.specialization.packed.engine import BlobStore
from trackit.datasets.common.specialization.packed.constructor import \
    packed_constructor_common_preliminary_works, packed_constructor_commit_data, image_blob_key
from trackit.datasets.base.common.constructor import image_dataset_key_exclude_list, image_dataset_image_key_exclude_list


def construct_image_classification_dataset_packed_from_base_image_dataset(base_dataset: dict, blob: BlobStore,
                                                                                  path: str):
    """Builds the metadata file <path> of a (filtered) base image dataset: the image attributes plus one
    dataset-wide [offset, length] table of the images inside `blob`, the blob file of the unfiltered split
    (looked up by key, so no image is read here)."""
    from .dataset import __version__ as scheme_version
    constructor, _ = packed_constructor_common_preliminary_works(
        base_dataset, 'image', blob,
        path,
        scheme_version,
        'ImageClassification',
        image_dataset_key_exclude_list)

    # one dataset-wide [offset, length] table: row i of the table belongs to image i
    image_keys = []
    images_list = []

    for base_image in base_dataset['images']:
        image_attributes = {
            'size': np.asarray(base_image['size']),
            'category_id': base_image['category_id']
        }

        optional_image_attributes = {}

        for base_image_key, base_image_value in base_image.items():
            if base_image_key in image_dataset_image_key_exclude_list:
                continue
            optional_image_attributes[base_image_key] = base_image_value

        if len(optional_image_attributes) == 0:
            optional_image_attributes = None

        image_keys.append(image_blob_key(base_image))
        images_list.append((image_attributes, optional_image_attributes))

    image_locator = blob.locate(image_keys)  # the same object in every row: stored once
    return packed_constructor_commit_data([row + (image_locator,) for row in images_list], constructor)
