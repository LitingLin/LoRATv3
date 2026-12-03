import numpy as np
from typing import Optional
from trackit.datasets.common.specialization.packed.engine import MetadataStorage, BlobStore, BlobLocator
from trackit.datasets.common.specialization.packed.dataset import \
    PackedDataset, LazyAttributesLoader, DummyAttributesLoader

__all__ = ['SingleObjectTrackingDataset_Packed']
__version__ = 1


class SingleObjectTrackingDatasetFrame_Packed:
    def __init__(self, storage: MetadataStorage,
                 frame_index: int, image_size,
                 bounding_box: Optional[np.ndarray], bounding_box_validity_flag: Optional[np.ndarray],
                 image_locator: BlobLocator,
                 sequence_additional_attributes_loader: LazyAttributesLoader):
        self.storage = storage
        self.frame_index = frame_index
        self.image_size = image_size
        self.bounding_box = bounding_box
        self.bounding_box_validity_flag = bounding_box_validity_flag
        self.image_locator = image_locator
        self.sequence_additional_attributes_loader = sequence_additional_attributes_loader

    def get_frame_index(self):
        return self.frame_index

    def get_bounding_box(self):
        return self.bounding_box

    def get_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag

    def get_image_size(self):
        return self.image_size

    def get_image_bytes(self) -> bytes:
        """The encoded image file as bytes, read with os.pread (one request for the whole file, no GIL held while
        the kernel reads; on Windows a copy out of the mapping): what the data pipeline's prefetch uses.
        get_image_bytes_view() is the zero-copy view."""
        return self.image_locator.get_blob(self.frame_index)

    def get_image_bytes_view(self) -> memoryview:
        """Zero-copy view of the encoded image file inside the mapping; decoding is left to the data pipeline.
        The locator row of this frame is read here (negative frame indices count from the end), nothing is copied."""
        return self.image_locator.get_blob_view(self.frame_index)

    def has_bounding_box(self):
        return self.bounding_box is not None

    def has_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag is not None

    def get_all_frame_attribute_names(self):
        return self.sequence_additional_attributes_loader.get_all_attribute_name_tree_query(('frames', self.frame_index))

    def get_frame_attribute(self, name: str):
        return self.sequence_additional_attributes_loader.get_attribute_tree_query(('frames', self.frame_index, name))

    def has_frame_attribute(self, name: str):
        return self.sequence_additional_attributes_loader.has_attribute_tree_query(('frames', self.frame_index, name))

    def get_all_object_attribute_names(self):
        return self.sequence_additional_attributes_loader.get_all_attribute_name_tree_query(('frames', self.frame_index, 'object'))

    def get_object_attribute(self, name: str):
        return self.sequence_additional_attributes_loader.get_attribute_tree_query(('frames', self.frame_index, 'object', name))

    def has_object_attribute(self, name: str):
        return self.sequence_additional_attributes_loader.has_attribute_tree_query(('frames', self.frame_index, 'object', name))


class SingleObjectTrackingDatasetSequence_Packed:
    def __init__(self, storage: MetadataStorage, sequence_attributes: dict,
                 image_size_matrix: Optional[np.ndarray],
                 bounding_box_matrix: Optional[np.ndarray], bounding_box_validity_flag_vector: Optional[np.ndarray],
                 image_locator: BlobLocator,
                 sequence_additional_attributes_loader: LazyAttributesLoader):
        self.storage = storage
        self.sequence_attributes = sequence_attributes
        self.image_size_matrix = image_size_matrix
        self.bounding_box_matrix = bounding_box_matrix
        self.bounding_box_validity_flag_vector = bounding_box_validity_flag_vector
        # int64 (number_of_frames, 2) [offset, length] table of this sequence (addressing the blob file); a row is read per frame access
        self.image_locator = image_locator
        self.sequence_additional_attributes = sequence_additional_attributes_loader

    def get_name(self):
        return self.sequence_attributes['name']

    def has_fps(self):
        return 'fps' in self.sequence_attributes

    def get_fps(self):
        return self.sequence_attributes['fps']

    def has_bounding_box(self):
        return self.bounding_box_matrix is not None

    def has_category_id(self):
        return 'category_id' in self.sequence_attributes

    def has_bounding_box_validity_flag(self):
        return self.bounding_box_validity_flag_vector is not None

    def has_sequence_attribute(self, name: str):
        return self.sequence_additional_attributes.has_attribute(name)

    def get_sequence_attribute(self, name: str):
        return self.sequence_additional_attributes.get_attribute(name)

    def get_all_frame_sizes(self):
        if self.image_size_matrix is None:
            return self.sequence_attributes['frame_size'][None, :].repeat(len(self), axis=0)
        return self.image_size_matrix

    def get_all_sequence_attribute_names(self):
        return self.sequence_additional_attributes.get_all_attribute_name()

    def get_object_attribute(self, name: str):
        return self.sequence_additional_attributes.get_attribute_tree_query(('object', name))

    def has_object_attribute(self, name: str):
        return self.sequence_additional_attributes.has_attribute_tree_query(('object', name))

    def get_all_object_attribute_names(self):
        return self.sequence_additional_attributes.get_all_attribute_name_tree_query(('object',))

    def get_all_bounding_boxes(self):
        return self.bounding_box_matrix

    def get_all_bounding_box_validity_flags(self):
        return self.bounding_box_validity_flag_vector

    def get_category_id(self):
        return self.sequence_attributes['category_id']

    def __getitem__(self, index: int):
        # same range as the plain variant's list indexing of the per-frame attributes: negative indices count
        # from the end, anything else out of range raises
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        if self.image_size_matrix is not None:
            image_size = self.image_size_matrix[index, :]
        else:
            image_size = self.sequence_attributes['frame_size']

        bounding_box = self.bounding_box_matrix[index, :] if self.bounding_box_matrix is not None else None

        bounding_box_validity_flag = self.bounding_box_validity_flag_vector[index] if self.bounding_box_validity_flag_vector is not None else None

        return SingleObjectTrackingDatasetFrame_Packed(self.storage, index, image_size,
                                                              bounding_box, bounding_box_validity_flag,
                                                              self.image_locator,
                                                              self.sequence_additional_attributes)

    def __len__(self):
        return self.sequence_attributes['number_of_frames']


class SingleObjectTrackingDataset_Packed(PackedDataset):
    # index matrix columns (one row per sequence, -1 = absent):
    #   0 sequence attributes dict: 'name', 'number_of_frames', optional 'fps', 'category_id',
    #     'frame_size' (int array (2,), when all frames share a size); no paths
    #   1 image size matrix, int (number_of_frames, 2), only when the frame sizes differ
    #   2 bounding box matrix (number_of_frames, 4), int64 or float64 following the dataset context
    #   3 bounding box validity flag vector, bool (number_of_frames,)
    #   4 optional sequence attributes dict ('object': {...}, 'frames': {frame index: {..., 'object': {...}}}, ...)
    #   5 blob locator of the sequence: int64 (number_of_frames, 2) [offset, length] rows into the blob file, row = frame index
    def __init__(self, storage: MetadataStorage, blob: BlobStore, resident_index_tables: bool = True):
        super(SingleObjectTrackingDataset_Packed, self).__init__(storage, blob, __version__, 'SingleObjectTracking',
                                                                        resident_index_tables)

    @staticmethod
    def load(meta_path: str, blob_path: str, resident_index_tables: bool = True):
        return SingleObjectTrackingDataset_Packed(MetadataStorage(meta_path), BlobStore(blob_path), resident_index_tables)

    def __getitem__(self, index: int):
        sequence_attribute = self.storage[self.index_matrix[index, 0]]

        image_size_matrix_index = self.index_matrix[index, 1]
        image_size_matrix = self.storage[image_size_matrix_index] if image_size_matrix_index != -1 else None

        bounding_box_matrix_index = self.index_matrix[index, 2]
        bounding_box_matrix = self.storage[bounding_box_matrix_index] if bounding_box_matrix_index != -1 else None

        bounding_box_validity_flag_vector_index = self.index_matrix[index, 3]
        bounding_box_validity_flag_vector = self.storage[
            bounding_box_validity_flag_vector_index] if bounding_box_validity_flag_vector_index != -1 else None

        sequence_additional_attributes_index = self.index_matrix[index, 4]

        if sequence_additional_attributes_index != -1:
            sequence_additional_attributes = LazyAttributesLoader(self.storage,
                                                                  sequence_additional_attributes_index)
        else:
            sequence_additional_attributes = DummyAttributesLoader()

        # header parse only; the [offset, length] rows are read when frames are accessed
        image_locator = BlobLocator(self.storage, int(self.index_matrix[index, 5]), self.blob)

        return SingleObjectTrackingDatasetSequence_Packed(self.storage,
                                                                 sequence_attribute, image_size_matrix,
                                                                 bounding_box_matrix,
                                                                 bounding_box_validity_flag_vector,
                                                                 image_locator,
                                                                 sequence_additional_attributes)
