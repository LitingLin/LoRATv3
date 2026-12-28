from __future__ import annotations
from typing import Optional, Tuple, Mapping, Any, Iterator
import numpy as np
import torch


class TrackingDataset_RawFrame:
    # (H, W, C)
    # C=3, RGB
    def get(self) -> np.ndarray:
        raise NotImplementedError()

    def get_tensor(self) -> torch.Tensor:
        """(C, H, W) uint8 RGB on the frame's device, not necessarily contiguous; by default a view of get()"""
        return torch.from_numpy(self.get()).permute(2, 0, 1)

    def prefetch(self):
        pass

    def get_raw_bytes(self) -> Optional[bytes]:
        """The frame's image file as encoded (JPEG / PNG) bytes when the source keeps it, else None: lets a consumer
        decode elsewhere (e.g. the evaluation pipeline on the GPU) instead of calling get()."""
        return None


class TrackingDataset:
    """A data source with known sizes: len() gives the number of sequences, and the number of frames in a sequence or
    track. Both can be read by index, in any order. For sizes not known in advance, see IterableTrackingDataset."""
    live_fed = False  # see IterableTrackingDataset

    def get_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_full_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_data_split(self) -> Tuple[str, ...]:
        raise NotImplementedError()

    def __len__(self) -> int:
        raise NotImplementedError()

    def __getitem__(self, index: int) -> TrackingDataset_Sequence:
        raise NotImplementedError()

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        raise NotImplementedError()

    def get_all_category_id_name_map(self) -> Optional[Mapping[int, str]]:
        raise NotImplementedError()

    def get_attribute(self, name: str) -> Any:
        raise NotImplementedError()

    def get_all_attribute_name(self) -> Tuple[str, ...]:
        raise NotImplementedError()


class TrackingDataset_Sequence:
    def get_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_fps(self) -> Optional[float]:
        raise NotImplementedError()

    def get_number_of_tracks(self) -> int:
        raise NotImplementedError()

    def __getitem__(self, index: int) -> TrackingDataset_Frame:
        raise NotImplementedError()

    def __len__(self) -> int:
        raise NotImplementedError()

    def get_track_by_index(self, index: int) -> TrackingDataset_Track:
        raise NotImplementedError()

    def get_track_by_id(self, id_: int) -> TrackingDataset_Track:
        raise NotImplementedError()

    def get_all_object_id(self) -> Tuple[int, ...]:
        raise NotImplementedError()

    def get_attribute(self, name: str) -> Any:
        raise NotImplementedError()

    def get_all_attribute_name(self) -> Tuple[str, ...]:
        raise NotImplementedError()

    def get_track_iterator(self):
        for i in range(self.get_number_of_tracks()):
            yield self.get_track_by_index(i)


class TrackingDataset_Track:
    def get_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_object_id(self) -> int:
        raise NotImplementedError()

    def get_category_id(self) -> Optional[int]:
        raise NotImplementedError()

    def get_all_frame_size(self) -> TrackingDataset_RawFrame:
        raise NotImplementedError()

    def get_all_object_bounding_box(self) -> np.ndarray:
        '''
        :return: bounding box should be with dtype np.float64
        '''
        raise NotImplementedError()

    def get_all_object_existence_flag(self) -> Optional[np.ndarray]:
        '''
        :return: optional, None indicates the object exists in all frames
        '''
        raise NotImplementedError()

    def __len__(self) -> int:
        raise NotImplementedError()

    def __getitem__(self, index: int) -> TrackingDataset_FrameInTrack:
        raise NotImplementedError()

    def get_attribute(self, name: str) -> Any:
        raise NotImplementedError()

    def get_all_attribute_name(self) -> Tuple[str, ...]:
        raise NotImplementedError()


class _TrackingDataset_BaseFrame:
    def get_frame_size(self) -> np.ndarray:
        raise NotImplementedError()

    def get_frame(self) -> TrackingDataset_RawFrame:
        raise NotImplementedError()

    def get_frame_index(self) -> int:
        raise NotImplementedError()

    def get_frame_attribute(self, name: str) -> Any:
        raise NotImplementedError()

    def get_all_frame_attribute_name(self) -> Tuple[str, ...]:
        raise NotImplementedError()


class TrackingDataset_Frame(_TrackingDataset_BaseFrame):
    def get_number_of_objects(self) -> int:
        raise NotImplementedError()

    def get_all_object_id(self) -> Tuple[int, ...]:
        raise NotImplementedError()

    def get_object_by_index(self, index: int) -> TrackingDataset_Object:
        raise NotImplementedError()

    def get_object_by_id(self, id_) -> TrackingDataset_Object:
        raise NotImplementedError()


class TrackingDataset_Object:
    def get_object_id(self) -> int:
        raise NotImplementedError()

    def get_category_id(self) -> Optional[int]:
        raise NotImplementedError()

    def get_bounding_box(self) -> np.ndarray:
        '''
        :return: bounding box should be with dtype np.float64
        '''
        raise NotImplementedError()

    def get_existence_flag(self) -> bool:
        raise NotImplementedError()

    def get_object_attribute(self, name: str) -> Any:
        raise NotImplementedError()

    def get_all_object_attribute_name(self) -> Tuple[str, ...]:
        raise NotImplementedError()


class TrackingDataset_FrameInTrack(_TrackingDataset_BaseFrame, TrackingDataset_Object):
    def get_frame_index_in_sequence(self) -> int:
        raise NotImplementedError()


class IterableTrackingDataset:
    """A data source that can only be read forward, and whose sizes are not known in advance: a video file, a camera, or
    frames that the caller gives one at a time (trackit/data/source/live). iter() starts from the beginning (for live
    frames, from the first sequence not read yet) and gives the sequences in order; read each one before the next. Use
    it with the sampler iterable_scheduling."""
    # True: do not read ahead, the next frame may not exist yet (trackit/data/source/live) or would get old while it
    # waits (a camera)
    live_fed = False

    def get_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_full_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_data_split(self) -> Optional[Tuple[str, ...]]:
        raise NotImplementedError()

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        raise NotImplementedError()

    def __iter__(self) -> Iterator[IterableTrackingDataset_Sequence]:
        raise NotImplementedError()


class IterableTrackingDataset_Sequence:
    """The objects of a sequence are only known from its frames"""
    def get_name(self) -> Optional[str]:
        raise NotImplementedError()

    def get_fps(self) -> Optional[float]:
        raise NotImplementedError()

    def __iter__(self) -> Iterator[TrackingDataset_Frame]:
        """the frames in order, each once"""
        raise NotImplementedError()
