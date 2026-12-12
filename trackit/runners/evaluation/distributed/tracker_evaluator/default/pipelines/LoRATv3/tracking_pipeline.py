from dataclasses import dataclass
from typing import Dict, Hashable, Optional
import numpy as np
import torch
from torch import nn

from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary, \
    bbox_clip_to_image_boundary_, is_bbox_intersecting_image
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.region import Region
from trackit.data.protocol.eval_input import TrackerEvalData
from trackit.runners.evaluation.distributed import EvaluatorContext
from ....components.post_process import TrackerOutputPostProcess
from ...types import TrackerEvaluationPipeline_Context, TrackingPipeline_ResultHolder
from ..interface import TrackingPipeline
from .relocation import TargetRelocation
from .search_region_batch import SearchRegionBatch
from .template_kv_cache import TemplateKVCache
from .template_selection import TemplateSelection
from .templates import Templates


@dataclass
class _Sequence:
    previous_box: np.ndarray  # (4,) float64, xyxy in the frame: the search region of the next frame is cropped at it
    template_image_mean: torch.Tensor  # (3,) float32 on the device: the padding of the search region crops
    frame_index: int = 0  # the last tracked frame

    def update_previous_box(self, box: np.ndarray, frame_size: np.ndarray):
        """the output box (xyxy; frame_size: W, H) clipped to the frame, when it is valid and intersects the frame"""
        assert frame_size[0] > 0 and frame_size[1] > 0
        box = bbox_clip_to_image_boundary(box, frame_size)
        if bbox_is_valid(box) and is_bbox_intersecting_image(box, frame_size):
            self.previous_box[:] = box


class LoRATv3_TrackingPipeline(TrackingPipeline):
    """LoRATv3 tracking with the template KV cache: each step tracks its frames in one model call. The rows of the
    call: [0, n) the tracked frames in data.tasks order, [n, n + v) the relocation views, frame by frame in that order.
    A frame's search region is cropped at its sequence's previous box (the sides raised to min_object_size). After
    the call, a frame is confident when its IoU score reaches iou_score_threshold and its box is valid: the template
    rule (template_selection) then takes it, and its template crop is held (templates)."""
    def __init__(self, device: torch.device, search_region: Region, min_object_size: np.ndarray,
                 templates: Templates, template_selection: TemplateSelection, iou_score_threshold: float,
                 post_process: TrackerOutputPostProcess, norm_stats_dataset_name: str,
                 relocation: Optional[TargetRelocation] = None,
                 view_post_process: Optional[TrackerOutputPostProcess] = None):
        assert (relocation is None) == (view_post_process is None)
        self.device = device
        self.search_region = search_region
        self.min_object_size = min_object_size
        self.templates = templates
        self.template_selection = template_selection
        self.iou_score_threshold = iou_score_threshold
        self.post_process = post_process
        self.norm_stats_dataset_name = norm_stats_dataset_name
        self.relocation = relocation
        self.view_post_process = view_post_process  # the views': without the window penalty
        self.kv_cache = TemplateKVCache(device, template_selection.num_templates)

    def start(self, context: EvaluatorContext, global_objects: dict):
        # float32, or full float16 inference (the evaluation data and the model in float16): the crops and their
        # normalization stay float32, the model's inputs are cast to its dtype and its outputs back to float32
        assert context.dtype in (torch.float32, torch.float16), f'LoRATv3 pipeline: unsupported dtype {context.dtype}'
        model = context.model
        assert getattr(model, 'template_token_type_embed', None) is not None, \
            'LoRATv3 pipeline: the foreground mask of z_0 needs a model with template_token_type_embed'
        self.dtype = context.dtype
        max_views = self.relocation.max_views() if self.relocation is not None else 0
        self.batch = SearchRegionBatch(self.search_region, context.max_batch_size * (1 + max_views), self.device,
                                       self.norm_stats_dataset_name)
        self.sequences: Dict[Hashable, _Sequence] = {}
        self.post_process.start()
        self.templates.start(context.dtype, tuple(model.z_size))
        self.kv_cache.start(context)
        self.template_selection.start()
        if self.relocation is not None:
            assert getattr(model, 'presence_head', None) is not None, 'relocation needs a model with presence_head'
            self.relocation.start()
            self.view_post_process.start()

    def stop(self, context: EvaluatorContext, global_objects: dict):
        self.kv_cache.stop()
        self.template_selection.stop()
        if self.relocation is not None:
            self.relocation.stop()
            self.view_post_process.stop()
        self.templates.stop()
        self.post_process.stop()
        assert len(self.sequences) == 0, 'bug check: some tracking sequences are not finished'
        del self.batch, self.sequences, self.dtype

    def initialize(self, data: TrackerEvalData, model, context: TrackerEvaluationPipeline_Context,
                   raw_model: nn.Module):
        for task in data.tasks:
            init_context = task.tracker_do_init_context
            if init_context is None:
                continue
            # the evaluation scheduler and the VOT integrator initialize a sequence once, at frame 0, at its creation
            assert task.task_creation_context is not None and init_context.frame_index == 0 and \
                task.id not in self.sequences, 'LoRATv3 pipeline: a sequence is initialized once, at frame 0'
            assert bbox_is_valid(init_context.gt_bbox)
            previous_box = np.empty((4,), dtype=np.float64)
            previous_box[:] = init_context.gt_bbox
            input_data = init_context.input_data
            assert all(key in input_data for key in ('z_0', 'image_mean', 'cropping_params')), \
                f'LoRATv3 pipeline: frame 0 needs the z_0, image_mean and cropping_params of the LoRATv3_eval data ' \
                f'pipeline, got {sorted(input_data)}'
            self.sequences[task.id] = _Sequence(previous_box, input_data['image_mean'].to(
                device=self.device, dtype=torch.float32, copy=True))
            self.templates.new_sequence(task.id, input_data['z_0'], init_context.gt_bbox,
                                        input_data['cropping_params'])
            self.template_selection.new_task(task.id)
            if self.relocation is not None:
                self.relocation.new_task(task.id, init_context.gt_bbox)

    def track(self, data: TrackerEvalData, model, context: TrackerEvaluationPipeline_Context,
              result: TrackingPipeline_ResultHolder, raw_model: nn.Module):
        batch = self.batch
        task_ids, frame_indices, images, frame_sizes, selections = [], [], [], [], []
        views = []  # (row, frame image, template image mean, [cropping parameters]) of the triggered frames
        for task in data.tasks:
            track_context = task.tracker_do_tracking_context
            if track_context is None:
                continue
            sequence = self.sequences[task.id]
            frame_index = track_context.frame_index
            assert frame_index == sequence.frame_index + 1, \
                f'bug check: frame {frame_index} after frame {sequence.frame_index}: the frames are tracked in order'
            sequence.frame_index = frame_index
            image = track_context.input_data['image']  # uint8: the crop converts only its source region
            H, W = image.shape[-2:]
            row = len(task_ids)
            if self.relocation is not None:
                frame_views = self.relocation.plan(task.id)
                if len(frame_views) > 0:
                    views.append((row, image, sequence.template_image_mean, frame_views))
            cropping_params = self.search_region.get_cropping_params(sequence.previous_box,
                                                                     min_object_size=self.min_object_size)
            batch.crop(row, image, cropping_params, sequence.template_image_mean)
            selection = self.template_selection.select(task.id, frame_index)
            assert all(self.templates.holds(task.id, index) for index in selection), \
                f'bug check: the template selection {selection} names a frame without a crop (frame {frame_index})'
            task_ids.append(task.id)
            frame_indices.append(frame_index)
            images.append(image)
            frame_sizes.append(np.array((W, H), dtype=np.int32))
            selections.append(selection)
        n = len(task_ids)
        view_rows = []  # the frame's row of each view row
        for row, image, image_mean, frame_views in views:
            for cropping_params in frame_views:
                batch.crop(n + len(view_rows), image, cropping_params, image_mean)
                view_rows.append(row)

        if n > 0:
            outputs = self.kv_cache.track(task_ids + [task_ids[row] for row in view_rows],
                                          selections + [selections[row] for row in view_rows], self.templates,
                                          batch.model_input(n + len(view_rows), self.dtype))
            if self.dtype != torch.float32:  # the post-processing in float32
                outputs = {name: value.float() if torch.is_tensor(value) and value.is_floating_point() else value
                           for name, value in outputs.items()}
            post_processed = self.post_process(outputs)
            box, iou_score = post_processed['box'].cpu(), post_processed['confidence'].cpu()
            presence_score = None
            if self.relocation is not None:
                presence_score = outputs['presence_logit'].float().sigmoid().cpu().numpy()
                if len(view_rows) > 0:
                    self._accept_views(outputs, n, view_rows, task_ids, box, iou_score, presence_score)
            box, iou_score = box[: n], iou_score[: n]
            assert box.shape == (n, 4) and iou_score.shape == (n,)
            assert torch.all(torch.isfinite(iou_score)) and torch.all(torch.isfinite(box))
            boxes = batch.boxes_to_frame(box.to(torch.float64).numpy(), n)
            iou_scores = iou_score.numpy()
            for k, task_id in enumerate(task_ids):
                frame_box = boxes[k]
                bbox_clip_to_image_boundary_(frame_box, frame_sizes[k])
                frame_iou_score = iou_scores[k].item()
                self.sequences[task_id].update_previous_box(frame_box, frame_sizes[k])
                result.submit(task_id, frame_box, frame_iou_score)
                if self.relocation is not None:
                    self.relocation.update(task_id, frame_iou_score, frame_box, float(presence_score[k]))
                confident = frame_iou_score >= self.iou_score_threshold and bool(bbox_is_valid(frame_box))
                self.template_selection.update(task_id, frame_indices[k], confident)
                if confident:
                    self.templates.add(task_id, frame_indices[k], images[k], frame_box)
                retained = self.template_selection.retained_indices(task_id)
                if retained is not None:
                    self.templates.release(task_id, retained)
            assert result.is_all_submitted()

        for task in data.tasks:
            if task.do_task_finalization:
                del self.sequences[task.id]
                self.templates.finish(task.id)
                self.kv_cache.free(task.id)
                if self.relocation is not None:
                    self.relocation.finish_task(task.id)
                self.template_selection.finish_task(task.id)

    def _accept_views(self, outputs: dict, n: int, view_rows: list, task_ids: list, box: torch.Tensor,
                      iou_score: torch.Tensor, presence_score: np.ndarray):
        """the views of each triggered frame go to the accept rule (relocation.accept); an accepted view's box, IoU
        score, presence score and cropping parameters replace the frame's, in place"""
        post_processed = self.view_post_process(outputs)
        view_box, view_iou_score = post_processed['box'].cpu(), post_processed['confidence'].cpu()
        view_rows = np.asarray(view_rows)
        for row in np.unique(view_rows):  # the views of a frame are consecutive rows
            candidates = n + np.flatnonzero(view_rows == row)
            chosen = self.relocation.accept(task_ids[row], float(presence_score[row]), presence_score[candidates])
            if chosen is not None:
                view_row = candidates[chosen]
                box[row] = view_box[view_row]
                iou_score[row] = view_iou_score[view_row]
                presence_score[row] = presence_score[view_row]
                self.batch.take(row, view_row)
