from trackit.datasets.common.factory_packed import PackedDatasetFactory
from trackit.datasets.base.video.dataset import VideoDataset
from trackit.datasets.base.video.filter.func import apply_filters_on_video_dataset_
from .constructor import MultipleObjectTrackingDatasetConstructorGenerator
from .specialization.packed.dataset import MultipleObjectTrackingDataset_Packed
from .specialization.packed.constructor import construct_multiple_object_tracking_dataset_packed_from_base_video_dataset
from typing import List, Iterable, Optional, Sequence, Tuple

__all__ = ['MultipleObjectTrackingDatasetFactory_Packed']


class MultipleObjectTrackingDatasetFactory_Packed(PackedDatasetFactory):
    def __init__(self, seeds: list):
        super(MultipleObjectTrackingDatasetFactory_Packed, self).__init__(seeds, VideoDataset,
                                                                                 MultipleObjectTrackingDatasetConstructorGenerator,
                                                                                 apply_filters_on_video_dataset_,
                                                                                 MultipleObjectTrackingDataset_Packed,
                                                                                 construct_multiple_object_tracking_dataset_packed_from_base_video_dataset)

    def load(self, filters: Optional[Iterable] = None, search_dirs: Sequence[str] = (),
                  resident_index_tables: bool = True) -> List[MultipleObjectTrackingDataset_Packed]:
        return super(MultipleObjectTrackingDatasetFactory_Packed, self).load(filters, search_dirs, resident_index_tables)

    def build(self, filters, meta_dir: str, blob_dir: Optional[str] = None, progress_callback=None,
              make_cache: bool = True, overwrite: bool = False, rebuild_blob: bool = False) -> List[Tuple[str, str]]:
        return super(MultipleObjectTrackingDatasetFactory_Packed, self).build(filters, meta_dir, blob_dir, progress_callback, make_cache, overwrite, rebuild_blob)

    def get_base_datasets(self, filters=None, make_cache=False, dump_human_readable=False) -> List[VideoDataset]:
        return super(MultipleObjectTrackingDatasetFactory_Packed, self).get_base_datasets(filters, make_cache, dump_human_readable)
