"""A video file or image files as a data source with one sequence. The sequence has one target (object id 0), and its
box is given on frame 0. The number of images is known, so ImageFileTrackingDataset is a TrackingDataset. The number of
frames of a video is only known after decoding all of it, so VideoFileTrackingDataset is an IterableTrackingDataset. See
DATASET.md for a config."""
from __future__ import annotations

import os
from typing import Iterator, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from trackit.data.source import (TrackingDataset, TrackingDataset_Sequence, TrackingDataset_Track,
                                 IterableTrackingDataset, IterableTrackingDataset_Sequence, TrackingDataset_Frame,
                                 TrackingDataset_FrameInTrack, TrackingDataset_RawFrame)
from trackit.data.source.image_frame import ImageFrame
from .image_file import list_image_files, read_image_file
from .video_file import VideoFile


def build_file_tracking_dataset(source_type: str, paths: Sequence[str], box: Sequence[float],
                                use_natural_keys: bool = True) \
        -> Union[ImageFileTrackingDataset, VideoFileTrackingDataset]:
    """source_type (video, image_folder or image_list), paths and use_natural_keys: see open_video (video_file.py);
    box: the target's box in frame 0, [x1, y1, x2, y2]"""
    name = os.path.basename(os.path.normpath(paths[0]))  # of the video file, the folder or the first image
    box = np.array(box, dtype=np.float64)
    if source_type == 'image_list':
        return ImageFileTrackingDataset(list(paths), name, box)
    path, = paths
    if source_type == 'image_folder':
        return ImageFileTrackingDataset(list_image_files(path, use_natural_keys), name, box)
    elif source_type == 'video':
        return VideoFileTrackingDataset(path, name, box)
    else:
        raise NotImplementedError(f'Unknown source type: {source_type}')


class ImageFileTrackingDataset(TrackingDataset):
    """The frames of the sequence are the image files in the given order, decoded by read_image_file"""
    def __init__(self, paths: Sequence[str], name: str, box: np.ndarray):
        assert len(paths) > 1, f'{name}: {len(paths)} image files, tracking takes at least 2'
        self._paths = paths
        self._name = name
        self._box = box

    def get_name(self) -> str:
        return 'file'

    def get_full_name(self) -> str:
        return 'file'

    def get_data_split(self) -> Optional[Tuple[str, ...]]:
        return None

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> TrackingDataset_Sequence:
        if index != 0:
            raise IndexError(index)
        return _ImageFileSequence(self)

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        return None

    def _read(self, index: int) -> TrackingDataset_FrameInTrack:
        if not 0 <= index < len(self._paths):
            raise IndexError(index)
        return _ImageFileFrame(index, self._box if index == 0 else None, _ImageFileRawFrame(self._paths[index]))


class _ImageFileSequence(TrackingDataset_Sequence):
    def __init__(self, dataset: ImageFileTrackingDataset):
        self._dataset = dataset

    def get_name(self) -> str:
        return self._dataset._name

    def get_fps(self) -> Optional[float]:
        return None

    def get_number_of_tracks(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self._dataset._paths)

    def get_track_by_index(self, index: int) -> TrackingDataset_Track:
        return _ImageFileTrack(self._dataset)

    def get_track_by_id(self, id_: int) -> TrackingDataset_Track:
        return _ImageFileTrack(self._dataset)

    def get_all_object_id(self) -> Tuple[int, ...]:
        return 0,


class _ImageFileTrack(TrackingDataset_Track):
    def __init__(self, dataset: ImageFileTrackingDataset):
        self._dataset = dataset

    def get_name(self) -> str:
        return self._dataset._name

    def get_object_id(self) -> int:
        return 0

    def get_category_id(self) -> Optional[int]:
        return None

    def __len__(self) -> int:
        return len(self._dataset._paths)

    def __getitem__(self, index: int) -> TrackingDataset_FrameInTrack:
        return self._dataset._read(index)


class VideoFileTrackingDataset(IterableTrackingDataset):
    """The frames of the sequence are read from a video file with VideoFile. An evaluation reads the file once from the
    beginning, so the file can be a pipe."""
    def __init__(self, path: str, name: str, box: np.ndarray):
        self._path = path
        self._name = name
        self._box = box

    def get_name(self) -> str:
        return 'file'

    def get_full_name(self) -> str:
        return 'file'

    def get_data_split(self) -> Optional[Tuple[str, ...]]:
        return None

    def get_category_name_by_id(self, id_: int) -> Optional[str]:
        return None

    def __iter__(self) -> Iterator[IterableTrackingDataset_Sequence]:
        with VideoFile(self._path) as video:
            yield _VideoFileSequence(self._name, video, self._box)


class _VideoFileSequence(IterableTrackingDataset_Sequence):
    def __init__(self, name: str, video: VideoFile, box: np.ndarray):
        self._name = name
        self._video = video
        self._box = box

    def get_name(self) -> str:
        return self._name

    def get_fps(self) -> Optional[float]:
        return self._video.fps

    def __iter__(self) -> Iterator[TrackingDataset_Frame]:
        for index, (image, _) in enumerate(self._video):
            yield ImageFrame(index, torch.from_numpy(image).permute(2, 0, 1), self._box if index == 0 else None)


class _ImageFileFrame(TrackingDataset_FrameInTrack):
    def __init__(self, index: int, box: Optional[np.ndarray], frame: TrackingDataset_RawFrame):
        self._index = index
        self._box = box
        self._frame = frame

    def get_frame_index(self) -> int:
        return self._index

    def get_frame_index_in_sequence(self) -> int:
        return self._index

    def get_object_id(self) -> int:
        return 0

    def get_category_id(self) -> Optional[int]:
        return None

    def get_existence_flag(self) -> bool:
        return self._box is not None

    def get_bounding_box(self) -> np.ndarray:
        return self._box.copy() if self._box is not None else np.full(4, float('nan'), dtype=np.float64)

    def get_frame_size(self) -> np.ndarray:
        image = self._frame.get()
        return np.array((image.shape[1], image.shape[0]))

    def get_frame(self) -> TrackingDataset_RawFrame:
        return self._frame


class _ImageFileRawFrame(TrackingDataset_RawFrame):
    """the first get() reads the image and keeps it"""
    def __init__(self, path: str):
        self._path = path
        self._image: Optional[np.ndarray] = None

    def get(self) -> np.ndarray:
        if self._image is None:
            self._image = read_image_file(self._path)
        return self._image
