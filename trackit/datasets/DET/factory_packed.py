from trackit.datasets.common.factory_packed import PackedDatasetFactory
from trackit.datasets.base.image.dataset import ImageDataset
from trackit.datasets.base.image.filter.func import apply_filters_on_image_dataset_
from .constructor import DetectionDatasetConstructorGenerator
from .specialization.packed.dataset import DetectionDataset_Packed
from .specialization.packed.constructor import construct_detection_dataset_packed_from_base_image_dataset
from typing import List, Sequence, Optional, Tuple

__all__ = ['DetectionDatasetFactory_Packed']


class DetectionDatasetFactory_Packed(PackedDatasetFactory):
    def __init__(self, seeds: list):
        super(DetectionDatasetFactory_Packed, self).__init__(seeds, ImageDataset,
                                                                    DetectionDatasetConstructorGenerator,
                                                                    apply_filters_on_image_dataset_,
                                                                    DetectionDataset_Packed,
                                                                    construct_detection_dataset_packed_from_base_image_dataset)

    def load(self, filters: list = None, search_dirs: Sequence[str] = (),
                  resident_index_tables: bool = True) -> List[DetectionDataset_Packed]:
        return super(DetectionDatasetFactory_Packed, self).load(filters, search_dirs, resident_index_tables)

    def build(self, filters, meta_dir: str, blob_dir: Optional[str] = None, progress_callback=None,
              make_cache: bool = True, overwrite: bool = False, rebuild_blob: bool = False) -> List[Tuple[str, str]]:
        return super(DetectionDatasetFactory_Packed, self).build(filters, meta_dir, blob_dir, progress_callback, make_cache, overwrite, rebuild_blob)

    def get_base_datasets(self, filters=None, make_cache=False, dump_human_readable=False) -> List[ImageDataset]:
        return super(DetectionDatasetFactory_Packed, self).get_base_datasets(filters, make_cache, dump_human_readable)
