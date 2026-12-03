import numpy as np

from trackit.datasets.common.specialization.packed.engine import BlobStore
from trackit.datasets.common.specialization.packed.constructor import \
    packed_constructor_common_preliminary_works, packed_constructor_commit_data, image_blob_key, \
    memory_mapped_constructor_get_bounding_box, memory_mapped_constructor_generate_bounding_box_matrix, \
    memory_mapped_constructor_generate_bounding_box_validity_flag_vector, \
    memory_mapped_constructor_generate_object_category_id_vector
from trackit.datasets.base.common.constructor import image_dataset_key_exclude_list, image_dataset_image_key_exclude_list, \
    image_dataset_object_key_exclude_list


def construct_detection_dataset_packed_from_base_image_dataset(base_dataset: dict, blob: BlobStore, path: str):
    """Builds the metadata file <path> of a (filtered) base image dataset: the image / object annotations plus one
    dataset-wide [offset, length] table of the images inside `blob`, the blob file of the unfiltered split
    (looked up by key, so no image is read here)."""
    from .dataset import __version__ as scheme_version
    constructor, bounding_box_data_type = packed_constructor_common_preliminary_works(
        base_dataset, 'image', blob,
        path,
        scheme_version,
        'Detection',
        image_dataset_key_exclude_list)

    # one dataset-wide [offset, length] table: row i of the table belongs to image i
    image_keys = []
    images_list = []

    for base_image in base_dataset['images']:
        image_attributes = {
            'size': np.asarray(base_image['size']),
        }
        bounding_box_matrix = []
        bounding_box_validity_flag_vector = []
        object_category_id_vector = []

        optional_image_attributes = {}
        optional_object_attributes = {}

        for base_image_key, base_image_value in base_image.items():
            if base_image_key in image_dataset_image_key_exclude_list:
                continue
            optional_image_attributes[base_image_key] = base_image_value

        number_of_objects = 0
        if 'objects' in base_image:
            number_of_objects = len(base_image['objects'])
            for index_of_base_object, base_object in enumerate(base_image['objects']):
                if 'category_id' in base_object:
                    object_category_id_vector.append(base_object['category_id'])
                else:
                    object_category_id_vector.append(None)

                current_optional_object_attributes = {}
                if 'bounding_box' in base_object:
                    object_bounding_box, object_bounding_box_validity = memory_mapped_constructor_get_bounding_box(
                        base_object)
                    bounding_box_matrix.append(object_bounding_box)
                    bounding_box_validity_flag_vector.append(object_bounding_box_validity)
                else:
                    bounding_box_matrix.append(None)
                    bounding_box_validity_flag_vector.append(None)

                for base_object_key, base_object_value in base_object.items():
                    if base_object_key in image_dataset_object_key_exclude_list:
                        continue
                    current_optional_object_attributes[base_object_key] = base_object_value

                if len(current_optional_object_attributes) > 0:
                    optional_object_attributes[index_of_base_object] = current_optional_object_attributes

        image_attributes['number_of_objects'] = number_of_objects

        bounding_box_matrix, additional_bounding_box_validity_flag_vector = memory_mapped_constructor_generate_bounding_box_matrix(
            bounding_box_matrix, bounding_box_data_type)
        bounding_box_validity_flag_vector = memory_mapped_constructor_generate_bounding_box_validity_flag_vector(
            bounding_box_validity_flag_vector, additional_bounding_box_validity_flag_vector)
        object_category_id_vector = memory_mapped_constructor_generate_object_category_id_vector(object_category_id_vector)

        if len(optional_object_attributes) > 0:
            optional_image_attributes['objects'] = optional_object_attributes

        if len(optional_image_attributes) == 0:
            optional_image_attributes = None

        image_keys.append(image_blob_key(base_image))
        images_list.append(
            (image_attributes, bounding_box_matrix, bounding_box_validity_flag_vector, object_category_id_vector,
             optional_image_attributes))

    image_locator = blob.locate(image_keys)  # the same object in every row: stored once
    return packed_constructor_commit_data([row + (image_locator,) for row in images_list], constructor)
