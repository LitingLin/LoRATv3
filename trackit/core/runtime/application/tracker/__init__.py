"""Frame-by-frame tracking with a trackit model, through the data pipeline (run.data) and the runner (run.runner) of
its config.

    tracker = Tracker.from_pretrained('l-lt/LoRATv3-B224')  # a Hugging Face Hub repository or a local folder
    tracker = Tracker.from_config('LoRATv3', 'B-224', '/path/to/model.safetensors')  # a config of this repository
    tracker.init(image, np.array([x, y, w, h]))  # the first frame and the target's box
    x, y, w, h = tracker.track(image)  # every later frame, in order
    tracker.close()  # releases the model (or: with Tracker... as tracker:)

image: a (3, H, W) torch.uint8 RGB tensor, on any device. Boxes: [x, y, w, h] in pixels, (x, y) the top-left corner,
pixel i covering [i, i + 1). track() returns the box clipped to the frame.

Tracker.from_config loads a config of this repository as main.py does, with the mixin config tracker last:
config/_mixin/tracker.yaml sets run.type to tracker and takes the evaluation data branch (run.data.eval) as run.data,
given the frames one at a time, and the test runner (run.runner.test) as run.runner. A method or a config can have its
own tracker.yaml, found first as for every mixin.

A frame on the tracker's device is used there, without a copy to the host. SPMTrack and DTPTrack keep a template crop of
every tracked frame in host memory until the next init(). LoRATv2 on CUDA needs flash_attn, or the mixin
disable_flashattn. Trackers share trackit's process-wide state: call them from one thread at a time.
"""
import contextlib
import json
import os
from typing import Optional, Sequence, Union

import numpy as np
import torch

from trackit.data import MainProcessDataPipeline

_NAME = 'tracker'


def load_tracker_config(method_name: str, config_name: str, mixin_config: Union[str, Sequence[str]] = (),
                        tracker_mixin_config: str = 'tracker', config_path: Optional[str] = None) -> dict:
    """config/<method_name>/<config_name> as main.py loads it, with the mixins in mixin_config, then
    tracker_mixin_config, which makes it the config of a Tracker"""
    from types import SimpleNamespace
    from trackit.core.boot.funcs.main.load_config import load_config
    from trackit.core.runtime.global_constant import get_project_root_path
    if config_path is None:
        config_path = os.path.join(get_project_root_path(), 'config')
    if isinstance(mixin_config, str):
        mixin_config = (mixin_config,)
    return load_config(SimpleNamespace(config_path=config_path, method_name=method_name, config_name=config_name,
                                       mixin_config=[*mixin_config, tracker_mixin_config]))


class _ResultSink(MainProcessDataPipeline):
    def __init__(self):
        self.box: Optional[np.ndarray] = None

    def post_process(self, outputs):
        if outputs is not None:
            for frame in outputs['evaluated_frames']:
                if frame.output_box is not None:
                    self.box = np.array(frame.output_box, dtype=np.float64)
        return outputs


def _get_current_task_context():
    from trackit.core.runtime.context.task import get_current_task_context
    try:
        return get_current_task_context()
    except NameError:  # never set
        return None


class _Session:
    """The model, the data pipeline and the runner in one evaluation epoch, from creation to close(). Its contexts are
    the current ones only while it runs."""
    def __init__(self, config: dict, model_manager, device: torch.device, seed: int):
        from types import MappingProxyType
        from trackit.core.runtime.build_context import BuildContext
        from trackit.core.runtime.context.epoch import EpochContext
        from trackit.core.runtime.context.task import TaskContext
        from trackit.core.runtime.services.batch_collective_communication import \
            BatchCollectiveCommunication_FixedStepInterval
        from trackit.core.runtime.utils.execution_trigger.builder import build_execution_trigger
        from trackit.data.builder import build_data_pipeline
        from trackit.data.context import DataContext
        from trackit.runners.builder import build_runner
        from trackit.runners.context import RunnerContext

        data_config, runner_config = config['run']['data'], config['run']['runner']
        self._model_manager = model_manager
        rngs = (np.random.Generator(np.random.PCG64(seed)), np.random.Generator(np.random.PCG64(seed)),
                np.random.Generator(np.random.PCG64(0)))

        def build_context():
            return BuildContext(_NAME, self._model_manager, device, seed, False, '127.0.0.1', _NAME, 1, *rngs, None)

        data_build_context = build_context()
        data_pipeline = build_data_pipeline(_NAME, data_config, data_build_context, config)
        self._data_context = DataContext(_NAME, MappingProxyType(data_build_context.variables),
                                         data_build_context.variables['dtype'])
        self._task_context = TaskContext(_NAME, False, None, _NAME, _NAME, build_execution_trigger(None, 1),
                                         MappingProxyType({}),
                                         BatchCollectiveCommunication_FixedStepInterval(step_interval=1))
        runner_build_context = build_context()
        self._runner = build_runner(_NAME, runner_config, runner_build_context, {_NAME: self._task_context},
                                    {_NAME: self._data_context}, config)
        for pipeline in data_pipeline.on_main_process or ():
            self._runner.register_data_pipeline(_NAME, pipeline)
        self._sink = _ResultSink()
        self._runner.register_data_pipeline(_NAME, self._sink)
        self._runner_context = RunnerContext(_NAME, MappingProxyType(runner_build_context.variables))
        self._epoch_context = EpochContext(0)
        self._worker_info = None
        self._registries = (data_build_context.services.event, runner_build_context.services.event)
        self.source = data_build_context.variables['live_source']

        from trackit.core.runtime.services.event import emit_start_event, emit_epoch_begin_event
        with self._activated():
            emit_start_event(self._registries)
            self._runner.epoch_begin(0, _NAME, False, self._model_manager, self._data_context)
            emit_epoch_begin_event(reversed(self._registries), 0, False)
            self._iterator = iter(data_pipeline.input)

    def step(self) -> Optional[np.ndarray]:
        """the next step of the data pipeline; the box of its tracked frame (xyxy), if it has one"""
        from trackit.core.runtime.services.event import emit_iteration_begin_event, emit_iteration_end_event
        self._sink.box = None
        with self._activated():
            emit_iteration_begin_event(reversed(self._registries), False)
            self._runner.run(next(self._iterator))
            emit_iteration_end_event(self._registries, False)
        return self._sink.box

    def close(self):
        from trackit.core.runtime.services.event import emit_epoch_end_event, emit_stop_event
        self.source.close()
        with self._activated():
            emit_epoch_end_event(self._registries, 0, False)
            self._runner.epoch_end(0, _NAME, False, self._model_manager, self._data_context)
            emit_stop_event(reversed(self._registries))

    @contextlib.contextmanager
    def _activated(self):
        from trackit.core.runtime.context.epoch import get_current_epoch_context, set_current_epoch_context
        from trackit.core.runtime.context.task import set_current_task_context
        from trackit.data.context import get_current_data_context, set_current_data_context
        from trackit.data.context.worker import get_current_worker_info, set_current_worker_info
        from trackit.runners.context import get_current_runner_context, set_current_runner_context
        previous = (get_current_data_context(), get_current_runner_context(), _get_current_task_context(),
                    get_current_epoch_context(), get_current_worker_info())
        set_current_data_context(self._data_context)
        set_current_runner_context(self._runner_context)
        set_current_task_context(self._task_context)
        set_current_epoch_context(self._epoch_context)
        set_current_worker_info(self._worker_info)
        try:
            yield
        finally:
            self._worker_info = get_current_worker_info()
            set_current_data_context(previous[0])
            set_current_runner_context(previous[1])
            set_current_task_context(previous[2])
            set_current_epoch_context(previous[3])
            set_current_worker_info(previous[4])


class Tracker:
    def __init__(self, config: dict, weight_paths: Union[str, Sequence[str]],
                 device: Union[str, torch.device] = 'cuda', seed: int = 42):
        """config: as load_tracker_config returns it (an exported model's config.json); weight_paths: the model's
        weight files, loaded in order; seed: as main.py's --seed"""
        device = torch.device(device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            print('Tracker: CUDA is not available, falling back to the CPU.')
            device = torch.device('cpu')
        from trackit.models import ModelManager
        from trackit.models.methods.builder import create_model_build_context
        model_manager = ModelManager(create_model_build_context(config), seed)
        for weight_path in ((weight_paths,) if isinstance(weight_paths, (str, os.PathLike)) else weight_paths):
            model_manager.load_state_dict_from_file(weight_path, print_missing=False)
        self._device = device
        self._session = _Session(config, model_manager, device, seed)
        self._sequence_open = self._sequence_tracked = False

    @classmethod
    def from_config(cls, method_name: str, config_name: str, weight_path: Union[str, Sequence[str]],
                    mixin_config: Union[str, Sequence[str]] = (), tracker_mixin_config: str = 'tracker',
                    device: Union[str, torch.device] = 'cuda', seed: int = 42) -> 'Tracker':
        """config/<method_name>/<config_name> with the mixins in mixin_config, as main.py takes them, then
        tracker_mixin_config (load_tracker_config); weight_path: one or several weight files, loaded in order"""
        return cls(load_tracker_config(method_name, config_name, mixin_config, tracker_mixin_config), weight_path,
                   device, seed)

    @classmethod
    def from_pretrained(cls, name_or_path: str, device: Union[str, torch.device] = 'cuda',
                        seed: int = 42) -> 'Tracker':
        """name_or_path: a Hugging Face Hub repository or a local folder with config.json and model.safetensors"""
        path = os.path.expanduser(name_or_path)
        if os.path.isdir(path):
            config_path, weight_path = (os.path.join(path, name) for name in ('config.json', 'model.safetensors'))
        else:
            from huggingface_hub import hf_hub_download
            config_path, weight_path = (hf_hub_download(name_or_path, name)
                                        for name in ('config.json', 'model.safetensors'))
        with open(config_path) as f:
            config = json.load(f)
        return cls(config, weight_path, device, seed)

    def init(self, image: torch.Tensor, bbox: np.ndarray) -> None:
        """starts tracking the target in bbox from this frame on; a running sequence ends"""
        x, y, w, h = np.asarray(bbox, dtype=np.float64)
        # a copy, which the first track() reads, in (H, W, 3) memory as decoded frames
        frame = image.permute(1, 2, 0).to(self._frame_device(image), copy=True,
                                          memory_format=torch.contiguous_format).permute(2, 0, 1)
        self._end_sequence()
        self._session.source.begin_sequence(frame, np.array((x, y, x + w, y + h)))
        self._sequence_open = True

    def track(self, image: torch.Tensor) -> np.ndarray:
        """the target's box in the next frame: (4,) float64 [x, y, w, h]"""
        self._session.source.add_frame(image.to(self._frame_device(image)))
        self._sequence_tracked = True
        x1, y1, x2, y2 = self._session.step()
        return np.array((x1, y1, x2 - x1, y2 - y1))

    def _frame_device(self, image: torch.Tensor) -> torch.device:
        """a frame on the host stays there, as in main.py; a frame on a device goes to the tracker's"""
        return image.device if image.device.type == 'cpu' else self._device

    def close(self) -> None:
        """ends the running sequence and frees the model; the tracker is not used after it"""
        self._end_sequence()
        self._session.close()
        self._session = None

    def __enter__(self) -> 'Tracker':
        return self

    def __exit__(self, *_):
        self.close()

    def _end_sequence(self):
        if not self._sequence_open:
            return
        self._session.source.end_sequence()
        self._sequence_open = False
        if self._sequence_tracked:
            self._sequence_tracked = False
            self._session.step()
