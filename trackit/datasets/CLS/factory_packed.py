from trackit.datasets.common.factory_packed import PackedDatasetFactory
from trackit.datasets.base.image.dataset import ImageDataset
from trackit.datasets.base.image.filter.func import apply_filters_on_image_dataset_
from .constructor import ImageClassificationDatasetConstructorGenerator
from .specialization.packed.dataset import ImageClassificationDataset_Packed
from .specialization.packed.constructor import construct_image_classification_dataset_packed_from_base_image_dataset
from typing import List, Sequence, Optional, Tuple

__all__ = ['ImageClassificationDatasetFactory_Packed']


class ImageClassificationDatasetFactory_Packed(PackedDatasetFactory):
    def __init__(self, seeds: list):
        super(ImageClassificationDatasetFactory_Packed, self).__init__(seeds, ImageDataset,
                                                                              ImageClassificationDatasetConstructorGenerator,
                                                                              apply_filters_on_image_dataset_,
                                                                              ImageClassificationDataset_Packed,
                                                                              construct_image_classification_dataset_packed_from_base_image_dataset)

    def load(self, filters: list = None, search_dirs: Sequence[str] = (),
                  resident_index_tables: bool = True) -> List[ImageClassificationDataset_Packed]:
        return super(ImageClassificationDatasetFactory_Packed, self).load(filters, search_dirs, resident_index_tables)

    def build(self, filters, meta_dir: str, blob_dir: Optional[str] = None, progress_callback=None,
              make_cache: bool = True, overwrite: bool = False, rebuild_blob: bool = False) -> List[Tuple[str, str]]:
        return super(ImageClassificationDatasetFactory_Packed, self).build(filters, meta_dir, blob_dir, progress_callback, make_cache, overwrite, rebuild_blob)

    def get_base_datasets(self, filters=None, make_cache=False, dump_human_readable=False) -> List[ImageDataset]:
        return super(ImageClassificationDatasetFactory_Packed, self).get_base_datasets(filters, make_cache, dump_human_readable)
