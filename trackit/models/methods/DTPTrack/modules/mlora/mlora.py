#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
import math

import torch
import torch.nn.functional as F
from torch import nn


class mLoRALinear(nn.Linear):
    # LoRA implemented in a dense layer: the frozen weight and bias plus (lora_alpha / r) B A, B initialized to zero
    def __init__(self, in_features: int, out_features: int, r: int, lora_alpha: float, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
        self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
        self.scaling = lora_alpha / r
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False
        # weight and bias are drawn a second time, as DTPTrack's original layer did, so that a seed gives the same
        # lora_A and the same random numbers to the modules built after this one
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, 'lora_A'):  # not yet when nn.Linear.__init__ calls this
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, bias=self.bias)
        result += ((x @ self.lora_A.transpose(-2, -1)) @ self.lora_B.transpose(-2, -1)) * self.scaling
        return result

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints of DTPTrack's original layer hold one B per expert, (num_experts, out_features, r), of which
        # the model used the first one only
        lora_B = state_dict.get(prefix + 'lora_B')
        if lora_B is not None and lora_B.dim() == 3:
            state_dict[prefix + 'lora_B'] = lora_B[0]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
