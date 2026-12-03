"""Stream-specific LoRA (as LoRATv2's stream-specific LoRA): the tokens of an input sequence form contiguous streams
(LoRATv3: the initial template, the three further templates and the search region, one chunk each), and each stream
adapts every frozen pretrained linear W with its own low-rank update: a token of stream s computes
x (W + (alpha / r) B_s A_s)^T + b. The stream of a token is fixed by its chunk (no router). The stream argument of the
forward() methods is the stream index (int) of all the input tokens.

Training form: StreamSpecificLoRALinear / StreamSpecificLoRAQKV (q, k and v of a fused qkv as three
StreamSpecificLoRALinear), the parameters weight, bias (frozen), lora_A (num_streams, r, in) and lora_B (num_streams,
out, r); A is kaiming-uniform, B zero.

Inference form (the model built for inference): StreamSpecificLoRALinearMerged / StreamSpecificLoRAQKVMerged hold one
plain weight per stream, W + (alpha / r) B_s A_s ((num_streams, out, in); q, k and v fused), so a chunk costs one
matmul and no LoRA matmuls. A load_state_dict pre-hook merges a training state dict into it: with the state dict's
base weight when it has one (a full state dict), else with the pretrained W the module keeps (a checkpoint of the
trainable parameters only), so loading again merges from the base again."""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class StreamSpecificLoRALinear(nn.Module):
    """training form; weight (out, in), bias: a pretrained linear's, frozen"""
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], num_streams: int, r: int, alpha: float):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.scaling = alpha / r
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        # Two uniform draws of the weight's shape (and the bias's) are made and discarded before lora_A: the draws of
        # the first implementation, an nn.Linear subclass that initialized its frozen weight and bias twice, so that a
        # seed gives the same lora_A as for the checkpoints trained with it.
        for _ in range(2):
            torch.empty(self.out_features, self.in_features).uniform_()
            if bias is not None:
                torch.empty(self.out_features).uniform_()
        lora_A = torch.empty(num_streams, r, self.in_features)
        for a in lora_A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A = nn.Parameter(lora_A)
        self.lora_B = nn.Parameter(torch.zeros(num_streams, self.out_features, r))

    def forward(self, x: torch.Tensor, stream: int) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias) + x @ self.lora_A[stream].T @ self.lora_B[stream].T * self.scaling


class StreamSpecificLoRAQKV(nn.Module):
    """training form of a fused qkv linear: q, k and v as three StreamSpecificLoRALinear"""
    def __init__(self, qkv: nn.Linear, num_streams: int, r: int, alpha: float):
        super().__init__()
        d = qkv.out_features // 3
        for i, name in enumerate(('q', 'k', 'v')):
            rows = slice(i * d, (i + 1) * d)
            bias = None if qkv.bias is None else qkv.bias[rows]
            setattr(self, name, StreamSpecificLoRALinear(qkv.weight[rows], bias, num_streams, r, alpha))

    def forward(self, x: torch.Tensor, stream: int) -> torch.Tensor:
        return torch.cat([self.q(x, stream), self.k(x, stream), self.v(x, stream)], dim=-1)


def _merged_weights(base: torch.Tensor, lora_A: Optional[torch.Tensor], lora_B: Optional[torch.Tensor],
                    scaling: float, num_streams: int) -> torch.Tensor:
    """(num_streams, out, in): base + scaling B_s A_s in float32 (no LoRA: the base), in base's dtype"""
    if lora_A is None and lora_B is None:
        return base.unsqueeze(0).expand(num_streams, -1, -1).clone()
    assert lora_A is not None and lora_B is not None, 'LoRA merge: lora_A without lora_B or the other way round'
    assert len(lora_A) == len(lora_B) == num_streams, \
        f'LoRA merge: lora_A {tuple(lora_A.shape)} and lora_B {tuple(lora_B.shape)} for {num_streams} streams'
    delta = torch.matmul(lora_B.to(base.device, torch.float32), lora_A.to(base.device, torch.float32)) * scaling
    return (base.float() + delta).to(base.dtype)


class StreamSpecificLoRALinearMerged(nn.Module):
    """inference form; weight (out, in), bias: a pretrained linear's"""
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], num_streams: int, r: int, alpha: float):
        super().__init__()
        self.scaling = alpha / r
        self.register_buffer('base_weight', weight.detach().clone(), persistent=False)
        self.weight = nn.Parameter(_merged_weights(self.base_weight, None, None, self.scaling, num_streams),
                                   requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self._register_load_state_dict_pre_hook(self._merge_state)

    def forward(self, x: torch.Tensor, stream: int) -> torch.Tensor:
        return F.linear(x, self.weight[stream], self.bias)

    def _merge_state(self, state_dict, prefix, *_):
        base = state_dict.get(prefix + 'weight')
        if base is not None and base.dim() == 3:  # merged already
            return
        lora_A, lora_B = state_dict.pop(prefix + 'lora_A', None), state_dict.pop(prefix + 'lora_B', None)
        if base is None and lora_A is None:
            return
        if base is not None:
            with torch.no_grad():
                self.base_weight.copy_(base)
        state_dict[prefix + 'weight'] = _merged_weights(self.base_weight, lora_A, lora_B, self.scaling, len(self.weight))


class StreamSpecificLoRAQKVMerged(nn.Module):
    """inference form of a fused qkv linear: q, k and v merged per stream and fused into one weight (num_streams,
    3 out, in); k() / v() project one of them (the key / value-only path); the pre-hook merges a training state dict's
    q.*, k.*, v.*"""
    def __init__(self, qkv: nn.Linear, num_streams: int, r: int, alpha: float):
        super().__init__()
        self.scaling = alpha / r
        self.out_features = qkv.out_features // 3
        self.register_buffer('base_weight', qkv.weight.detach().clone(), persistent=False)  # (3 out, in)
        self.weight = nn.Parameter(_merged_weights(self.base_weight, None, None, self.scaling, num_streams),
                                   requires_grad=False)
        self.bias = None if qkv.bias is None else nn.Parameter(qkv.bias.detach().clone(), requires_grad=False)
        self._register_load_state_dict_pre_hook(self._merge_state)

    def forward(self, x: torch.Tensor, stream: int) -> torch.Tensor:
        return F.linear(x, self.weight[stream], self.bias)

    def _project(self, x: torch.Tensor, stream: int, which: int) -> torch.Tensor:
        rows = slice(which * self.out_features, (which + 1) * self.out_features)
        return F.linear(x, self.weight[stream, rows], None if self.bias is None else self.bias[rows])

    def k(self, x: torch.Tensor, stream: int) -> torch.Tensor:
        return self._project(x, stream, 1)

    def v(self, x: torch.Tensor, stream: int) -> torch.Tensor:
        return self._project(x, stream, 2)

    def _merge_state(self, state_dict, prefix, *_):
        fused = state_dict.get(prefix + 'weight')
        if fused is not None and fused.dim() == 3:  # merged already
            return
        if not any(key.startswith((prefix + 'q.', prefix + 'k.', prefix + 'v.')) for key in state_dict):
            return
        d = self.out_features
        merged, biases = [], []
        for i, name in enumerate(('q', 'k', 'v')):
            rows = slice(i * d, (i + 1) * d)
            base = state_dict.pop(f'{prefix}{name}.weight', None)
            if base is not None:
                with torch.no_grad():
                    self.base_weight[rows].copy_(base)
            lora_A, lora_B = state_dict.pop(f'{prefix}{name}.lora_A', None), state_dict.pop(f'{prefix}{name}.lora_B', None)
            merged.append(_merged_weights(self.base_weight[rows], lora_A, lora_B, self.scaling, len(self.weight)))
            biases.append(state_dict.pop(f'{prefix}{name}.bias', None))
        state_dict[prefix + 'weight'] = torch.cat(merged, dim=1)
        if self.bias is not None and any(b is not None for b in biases):
            state_dict[prefix + 'bias'] = torch.cat([self.bias.detach()[i * d: (i + 1) * d] if b is None else b
                                                     for i, b in enumerate(biases)])
