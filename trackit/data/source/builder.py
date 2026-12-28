from typing import Sequence, Union
from . import IterableTrackingDataset, TrackingDataset


def build_data_source(data_source_config: dict) -> Sequence[Union[TrackingDataset, IterableTrackingDataset]]:
    if data_source_config['type'] == 'dataset':
        from .dataset.builder import build_dataset_as_data_source
        datasets = build_dataset_as_data_source(data_source_config)
    elif data_source_config['type'] == 'live':
        from .live import LiveTrackingDataset
        datasets = (LiveTrackingDataset(),)
    elif data_source_config['type'] == 'file':
        from .file import build_file_tracking_dataset
        datasets = (build_file_tracking_dataset(**data_source_config['parameters']),)
    elif data_source_config['type'] == 'camera':
        from .camera import CameraTrackingDataset
        datasets = (CameraTrackingDataset(**data_source_config['parameters']),)
    else:
        raise NotImplementedError(f'Unknown data source type: {data_source_config["type"]}')
    return datasets
