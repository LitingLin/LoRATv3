from typing import Dict, Hashable, Sequence, Tuple
import torch

from trackit.miscellanies.torch.amp_autocast import get_torch_amp_autocast_fn
from trackit.runners.evaluation.distributed import EvaluatorContext
from ....components.tensor_cache import IndexAllocator
from .templates import Templates


class TemplateKVCache:
    """Per-sequence cache of the template keys/values of a model with causal template streams (LoRATv3): the model
    provides get_template_kv_cache_shape(num_slots), encode_templates(z_0, ..., z_{n-1}, cache, slot_index,
    first_chunk=k, z_0_feat_mask=...) and track_with_template_kv(x, cache, slot_index). encode_templates with
    first_chunk k encodes the streams z_k.. only, reading the keys/values of the streams before z_k from the cache.

    A sequence's templates are encoded only when its selected frame indices change (the staleness key), and then only
    the streams from the earliest changed template on; every tracked frame runs only the search region through the
    model. The model is called directly (the raw module of the evaluator context) under inference mode and the
    evaluation's autocast."""
    def __init__(self, device: torch.device, num_templates: int):
        self.device = device
        self.num_templates = num_templates

    def start(self, context: EvaluatorContext):
        model = context.model
        for name in ('get_template_kv_cache_shape', 'encode_templates', 'track_with_template_kv'):
            assert hasattr(model, name), f'template KV cache: the model ({type(model).__name__}) has no {name}()'
        max_num_concurrent = context.max_batch_size * context.num_input_data_streams
        cache_dtype = context.auto_mixed_precision_dtype if context.auto_mixed_precision_dtype is not None \
            else context.dtype
        # allocated outside inference mode, so the in-place writes under inference mode are allowed
        self.cache = torch.empty(model.get_template_kv_cache_shape(max_num_concurrent), dtype=cache_dtype,
                                 device=self.device)
        self.slots = IndexAllocator(max_num_concurrent)
        self.keys: Dict[Hashable, Tuple[int, ...]] = {}  # task id -> the selection its cached keys/values encode
        self.autocast = get_torch_amp_autocast_fn(self.device.type, context.auto_mixed_precision_dtype is not None,
                                                  context.auto_mixed_precision_dtype)
        self._encode = model.encode_templates
        self._track = model.track_with_template_kv

    def stop(self):
        assert self.slots.empty(), 'bug check: template key/value cache slots of unfinished sequences'
        del self.cache, self.slots, self.keys, self._encode, self._track

    def track(self, row_task_ids: Sequence[Hashable], row_selections: Sequence[Tuple[int, ...]], templates: Templates,
              x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (rows, C, H, W) normalized search regions; row_selections: each row's selected frame indices. The rows of
        a sequence (its relocation views) have the same selection: its templates are encoded once, at the first of
        them. Returns the model's tracking output"""
        slot_index = [self.slots.allocate(task_id) for task_id in row_task_ids]
        first = {}
        for i, (task_id, selection) in enumerate(zip(row_task_ids, row_selections)):
            assert first.setdefault(task_id, (i, selection))[1] == selection, \
                'bug check: the rows of a sequence must have the same template selection'
        stale = [i for i, (task_id, selection) in enumerate(zip(row_task_ids, row_selections))
                 if self.keys.get(task_id) != selection and first[task_id][0] == i]
        slot_index_tensor = torch.tensor(slot_index, dtype=torch.long).to(self.device)
        with torch.inference_mode(), self.autocast():
            groups = {}
            for i in stale:
                groups.setdefault(self._earliest_changed_template(row_task_ids[i], row_selections[i]), []).append(i)
            for first_chunk, rows in sorted(groups.items()):  # z_0_feat_mask with the stream of z_0 only
                z = tuple(torch.stack([templates.get(row_task_ids[i], row_selections[i][j]) for i in rows])
                          .to(self.device) if j >= first_chunk else None for j in range(self.num_templates))
                masks = {} if first_chunk > 0 else {'z_0_feat_mask': torch.stack(
                    [templates.z_0_feat_mask(row_task_ids[i]) for i in rows]).to(self.device)}
                rows_slot_index = torch.tensor([slot_index[i] for i in rows], dtype=torch.long).to(self.device)
                self._encode(*z, self.cache, rows_slot_index, first_chunk=first_chunk, **masks)
            for i in stale:
                self.keys[row_task_ids[i]] = row_selections[i]
            return self._track(x, self.cache, slot_index_tensor)

    def _earliest_changed_template(self, task_id: Hashable, selection: Tuple[int, ...]) -> int:
        """the first template whose frame is not the one the cached keys/values encode (0: none cached)"""
        cached = self.keys.get(task_id)
        if cached is None:
            return 0
        return next(j for j, (index, old) in enumerate(zip(selection, cached)) if index != old)

    def free(self, task_id: Hashable):
        if self.slots.has(task_id):
            self.slots.free(task_id)
        self.keys.pop(task_id, None)
