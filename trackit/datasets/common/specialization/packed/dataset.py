from typing import Tuple, Mapping, Dict, Optional

from trackit.datasets.common.types.exception import IncompatibleError
from trackit.datasets.common.utils.filter import filter_list_deserialize
from trackit.datasets.common.dataset_context_dao import DatasetContextDAO
from trackit.datasets.common.unique_id import generate_dataset_unique_id
# attribute loaders are format independent
from trackit.datasets.common.specialization.memory_mapped.dataset import LazyAttributesLoader, DummyAttributesLoader
from .engine import MetadataStorage, BlobStore

__all__ = ['PackedDataset', 'LazyAttributesLoader', 'DummyAttributesLoader']


class PackedDataset:
    def __init__(self, storage: MetadataStorage, blob: BlobStore, schema_version, dataset_type_name,
                 resident_index_tables: bool = True):
        """storage: the metadata file; blob: the blob file its locators address (its fingerprint must be the one
        the metadata file records). resident_index_tables: pin the two tables every access starts from, the
        storage's item boundaries and the index matrix (item 1), in memory, shared between processes through the
        page cache; the rest of the metadata stays demand paged."""
        self.storage = storage
        self.blob = blob
        '''
        dataset_attributes:
            {
                'name': str
                'category_id_name_map': dict[nullable], mapping category_id => category_name, null means no category info
                'blob': {'stem', 'fingerprint', 'num_entries'} of the blob file
                ...
            }
        '''
        self.dataset_attributes: dict = self.storage[0]
        if self.dataset_attributes['version'][0] != schema_version or self.dataset_attributes['type'] != dataset_type_name:
            del self.dataset_attributes
            del self.storage
            raise IncompatibleError()
        expected = self.dataset_attributes['blob']['fingerprint']
        if blob.fingerprint != expected:
            raise ValueError(f'{blob.path} (fingerprint {blob.fingerprint}) is not the blob file {storage.path} was '
                             f'built against (expected fingerprint {expected})')
        self.index_matrix = self.storage[1]  # view over the mapping, every access starts here
        self.resident_index_tables = resident_index_tables
        self.index_tables_residency = self._pin_index_tables()
        self.context = DatasetContextDAO(self.dataset_attributes)

    def _pin_index_tables(self) -> Dict[str, str]:
        """{'item_boundaries': mode, 'index_matrix': mode} with mode 'locked' | 'warmed' | 'none'."""
        if not self.resident_index_tables:
            return {'item_boundaries': 'none', 'index_matrix': 'none'}
        return {'item_boundaries': self.storage.lock_item_boundaries(), 'index_matrix': self.storage.lock_item(1)}

    def index_tables_resident_fraction(self) -> Dict[str, Optional[float]]:
        return {'item_boundaries': self.storage.item_boundaries_resident_fraction(),
                'index_matrix': self.storage.item_resident_fraction(1)}

    # views over the mapping are not pickled; they are re-created (and re-pinned) from the path-only storage
    def __getstate__(self):
        state = self.__dict__.copy()
        del state['index_matrix']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.index_matrix = self.storage[1]
        self.index_tables_residency = self._pin_index_tables()

    def close(self):
        """Releases both mappings. The dataset drops its own views first; arrays handed out earlier through
        storage[...] keep the mapping alive until their last reference goes away."""
        self.index_matrix = None
        self.storage.close()
        self.blob.close()

    def get_blob_reference(self) -> dict:
        """{'stem', 'fingerprint', 'num_entries'} of the blob file this metadata file was built against."""
        return self.dataset_attributes['blob']

    def has_category_id_name_map(self):
        return 'category_id_name_map' in self.dataset_attributes

    def get_category_id_name_map(self) -> Mapping[int, str]:
        return self.dataset_attributes['category_id_name_map']

    def get_category_name_by_id(self, id_: int) -> str:
        return self.dataset_attributes['category_id_name_map'][id_]

    def get_data_split(self) -> Tuple[str, ...]:
        return self.dataset_attributes['split']

    def get_extra_flags(self) -> Tuple[str, ...]:
        return self.dataset_attributes['extra_flags']

    def get_version(self) -> int:
        return self.dataset_attributes['version'][1]

    def get_applied_filter_list(self):
        if 'filters' in self.dataset_attributes:
            return filter_list_deserialize(self.dataset_attributes['filters'])
        return None

    def get_attribute(self, name):
        return self.dataset_attributes[name]

    def has_attribute(self, name):
        return name in self.dataset_attributes

    def get_all_attribute_name(self):
        return self.dataset_attributes.keys()

    def get_name(self):
        return self.dataset_attributes['name']

    def __len__(self):
        return self.index_matrix.shape[0]

    def get_bounding_box_format(self):
        return self.context.get_bounding_box_format()

    def get_bounding_box_coordinate_system(self):
        return self.context.get_bounding_box_coordinate_system()

    def get_bounding_box_data_type(self):
        return self.context.get_bounding_box_data_type()

    def get_full_name(self):
        return generate_dataset_unique_id(self.get_name(), self.get_data_split(), self.get_extra_flags(), self.get_applied_filter_list(), False)

    def get_unique_id(self):
        return generate_dataset_unique_id(self.get_name(), self.get_data_split(), self.get_extra_flags(), self.get_applied_filter_list(), True)
