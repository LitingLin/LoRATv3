from trackit.datasets.common.specialization.packed.engine import MetadataStorage, BlobStore, BlobLocator
from trackit.datasets.common.specialization.packed.dataset import \
    PackedDataset, LazyAttributesLoader, DummyAttributesLoader

__version__ = 1
__all__ = ['ImageClassificationDataset_Packed']


class ImageClassificationDatasetImage_Packed:
    def __init__(self, image_attributes: dict, storage: MetadataStorage, image_locator: BlobLocator, index: int,
                 image_additional_attributes_loader: LazyAttributesLoader):
        self.image_attributes = image_attributes
        self.storage = storage
        self.image_locator = image_locator
        self.index = index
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

    def get_category_id(self):
        return self.image_attributes['category_id']

    def has_attribute(self, name: str):
        return self.image_additional_attributes.has_attribute(name)

    def get_attribute(self, name: str):
        return self.image_additional_attributes.get_attribute(name)

    def get_all_attribute_name(self):
        return self.image_additional_attributes.get_all_attribute_name()


class ImageClassificationDataset_Packed(PackedDataset):
    # index matrix columns (one row per image, -1 = absent):
    #   0 image attributes dict {'size', 'category_id'}
    #   1 optional image attributes dict or -1
    #   2 the dataset-wide blob locator item (int64 (num_images, 2) [offset, length] into the blob file); row i = image i
    def __init__(self, storage: MetadataStorage, blob: BlobStore, resident_index_tables: bool = True):
        super(ImageClassificationDataset_Packed, self).__init__(storage, blob, __version__, 'ImageClassification',
                                                                       resident_index_tables)
        # one int64 (num_images, 2) [offset, length] table for the whole dataset; BlobLocator reads a row per access
        if len(self) > 0:
            if self.index_matrix[0, 2] != self.index_matrix[-1, 2]:
                raise ValueError('expected a single dataset-wide blob locator item')
            self.image_locator = BlobLocator(self.storage, int(self.index_matrix[0, 2]), self.blob)
        else:
            self.image_locator = None

    @staticmethod
    def load(meta_path: str, blob_path: str, resident_index_tables: bool = True):
        return ImageClassificationDataset_Packed(MetadataStorage(meta_path), BlobStore(blob_path), resident_index_tables)

    def __getitem__(self, index: int):
        # normalize once (Python / numpy integers, negative wrap-around, IndexError on both out-of-range directions)
        # so the index matrix and the blob locator see the same plain int, matching the plain variant's semantics
        index = range(len(self))[index]
        image_attribute = self.storage[self.index_matrix[index, 0]]

        image_additional_attributes_index = self.index_matrix[index, 1]

        if image_additional_attributes_index != -1:
            image_additional_attributes_loader = LazyAttributesLoader(self.storage, image_additional_attributes_index)
        else:
            image_additional_attributes_loader = DummyAttributesLoader()

        return ImageClassificationDatasetImage_Packed(image_attribute, self.storage, self.image_locator, index,
                                                             image_additional_attributes_loader)
