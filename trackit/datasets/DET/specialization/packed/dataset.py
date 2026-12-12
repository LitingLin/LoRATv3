import numpy as np
from typing import Optional
from trackit.datasets.common.specialization.packed.engine import MetadataStorage, BlobStore, BlobLocator
from trackit.datasets.common.specialization.packed.dataset import \
    PackedDataset, LazyAttributesLoader, DummyAttributesLoader

__version__ = 1
__all__ = ['DetectionDataset_Packed']


class DetectionDatasetObject_Packed:
    def __init__(self, object_index: int, bounding_box: Optional[np.ndarray],
                 bounding_box_validity_flag: Optional[np.ndarray], object_category_id: Optional[int],
                 image_additional_attributes: LazyAttributesLoader):
        self.object_index = object_index
        self.bounding_box = bounding_box
        self.bounding_box_validity_flag = bounding_box_validity_flag
        self.object_category_id = object_category_id
        self.image_additional_attributes = image_additional_attributes

    def has_bounding_box(self):
        return self.bounding_box is not None

    def has_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag is not None

    def has_category_id(self):
        return self.object_category_id is not None

    def get_bounding_box(self):
        return self.bounding_box

    def get_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag

    def get_category_id(self):
        return self.object_category_id

    def get_attribute(self, name: str):
        return self.image_additional_attributes.get_attribute_tree_query(('objects', self.object_index, name))

    def has_attribute(self, name: str):
        return self.image_additional_attributes.has_attribute_tree_query(('objects', self.object_index, name))

    def get_all_attribute_name(self):
        return self.image_additional_attributes.get_all_attribute_name_tree_query(('objects', self.object_index))


class DetectionDatasetImage_Packed:
    def __init__(self, image_attributes: dict, storage: MetadataStorage, image_locator: BlobLocator, index: int,
                 bounding_box_matrix: Optional[np.ndarray],
                 bounding_box_validity_flag_matrix: Optional[np.ndarray],
                 object_category_id_vector: Optional[np.ndarray],
                 image_additional_attributes_loader: LazyAttributesLoader):
        self.image_attributes = image_attributes
        self.storage = storage
        self.image_locator = image_locator
        self.index = index
        self.bounding_box_matrix = bounding_box_matrix
        self.bounding_box_validity_flag_vector = bounding_box_validity_flag_matrix
        self.object_category_id_vector = object_category_id_vector
        self.image_additional_attributes = image_additional_attributes_loader

    def get_image_bytes(self) -> bytes:
        """The encoded image file as bytes, read with os.pread (one request for the whole file, no GIL held while
        the kernel reads; on Windows a copy out of the mapping): what the data pipeline's prefetch uses.
        get_image_bytes_view() is the zero-copy view."""
        return self.image_locator.get_blob(self.index)

    def get_image_bytes_view(self) -> memoryview:
        """Zero-copy view of the encoded image file inside the mapping; decoding is left to the data pipeline.
        The locator row is read here, so attribute-only access never touches the locator table."""
        return self.image_locator.get_blob_view(self.index)

    def get_image_size(self):
        return self.image_attributes['size']

    def __getitem__(self, index: int):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        if index < 0:
            index += len(self)
        bounding_box = self.bounding_box_matrix[index, :] if self.bounding_box_matrix is not None else None
        bounding_box_validity_flag = self.bounding_box_validity_flag_vector[index] if self.bounding_box_validity_flag_vector is not None else None
        object_category_id = self.object_category_id_vector[index].item() if self.object_category_id_vector is not None else None
        if object_category_id == -1:
            object_category_id = None

        return DetectionDatasetObject_Packed(index, bounding_box,
                                                    bounding_box_validity_flag, object_category_id,
                                                    self.image_additional_attributes)

    def __len__(self):
        return self.image_attributes['number_of_objects']

    def get_all_bounding_box(self):
        return self.bounding_box_matrix

    def get_all_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag_vector

    def get_all_category_id(self):
        return self.object_category_id_vector

    def has_category_id(self):
        return self.object_category_id_vector is not None

    def has_bounding_box(self):
        return self.bounding_box_matrix is not None

    def has_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag_vector is not None

    def has_attribute(self, name: str):
        return self.image_additional_attributes.has_attribute(name)

    def get_attribute(self, name: str):
        return self.image_additional_attributes.get_attribute(name)

    def get_all_attribute_name(self):
        return self.image_additional_attributes.get_all_attribute_name()


class DetectionDataset_Packed(PackedDataset):
    # index matrix columns (one row per image, -1 = absent):
    #   0 image attributes dict {'size', 'number_of_objects'}
    #   1 bounding box matrix (num_objects, 4) or -1
    #   2 bounding box validity flag vector (num_objects,) bool or -1
    #   3 object category id vector (num_objects,) int64 (-1 = no category) or -1
    #   4 optional image attributes dict (incl. 'objects': {object_index: {...}}) or -1
    #   5 the dataset-wide blob locator item (int64 (num_images, 2) [offset, length] into the blob file); row i = image i
    def __init__(self, storage: MetadataStorage, blob: BlobStore, resident_index_tables: bool = True):
        super(DetectionDataset_Packed, self).__init__(storage, blob, __version__, 'Detection', resident_index_tables)
        # one int64 (num_images, 2) [offset, length] table for the whole dataset; BlobLocator reads a row per access
        if len(self) > 0:
            if self.index_matrix[0, 5] != self.index_matrix[-1, 5]:
                raise ValueError('expected a single dataset-wide blob locator item')
            self.image_locator = BlobLocator(self.storage, int(self.index_matrix[0, 5]), self.blob)
        else:
            self.image_locator = None

    @staticmethod
    def load(meta_path: str, blob_path: str, resident_index_tables: bool = True):
        return DetectionDataset_Packed(MetadataStorage(meta_path), BlobStore(blob_path), resident_index_tables)

    def __getitem__(self, index: int):
        # normalize once (Python / numpy integers, negative wrap-around, IndexError on both out-of-range directions)
        # so the index matrix and the blob locator see the same plain int, matching the plain variant's semantics
        index = range(len(self))[index]
        image_attribute = self.storage[self.index_matrix[index, 0]]

        bounding_box_matrix_index = self.index_matrix[index, 1]
        bounding_box_matrix = self.storage[bounding_box_matrix_index] if bounding_box_matrix_index != -1 else None

        bounding_box_validity_flag_vector_index = self.index_matrix[index, 2]
        bounding_box_validity_flag_vector = self.storage[
            bounding_box_validity_flag_vector_index] if bounding_box_validity_flag_vector_index != -1 else None

        object_category_id_vector_index = self.index_matrix[index, 3]
        object_category_id_vector = self.storage[
            object_category_id_vector_index] if object_category_id_vector_index != -1 else None

        image_additional_attributes_index = self.index_matrix[index, 4]

        if image_additional_attributes_index != -1:
            image_additional_attributes_loader = LazyAttributesLoader(self.storage, image_additional_attributes_index)
        else:
            image_additional_attributes_loader = DummyAttributesLoader()

        return DetectionDatasetImage_Packed(image_attribute, self.storage, self.image_locator, index,
                                                   bounding_box_matrix,
                                                   bounding_box_validity_flag_vector,
                                                   object_category_id_vector,
                                                   image_additional_attributes_loader)
