from typing import Sequence

import torch
import torch.nn as nn
from timm.layers.mlp import Mlp
from .lora import StreamSpecificLoRALinear, StreamSpecificLoRALinearMerged


class ChunkedMlp(nn.Module):
    """the MLP of a ViT block with stream-specific LoRA (lora.py); built from a pretrained timm Mlp
    (copy_from_std_block)"""
    def forward(self, x: torch.Tensor, streams: Sequence[int] | int, chunk_sizes: Sequence[int] | None = None):
        if chunk_sizes is not None:
            x_chunks = x.split(chunk_sizes, dim=1)
            x_out = []
            for i, x_chunk in enumerate(x_chunks):
                chunk_stream = streams if isinstance(streams, int) else streams[i]
                x_chunk = self.fc1(x_chunk, chunk_stream)
                x_chunk = self.act(x_chunk)
                x_chunk = self.drop1(x_chunk)
                x_chunk = self.norm(x_chunk)
                x_chunk = self.fc2(x_chunk, chunk_stream)
                x_chunk = self.drop2(x_chunk)
                x_out.append(x_chunk)
            return torch.cat(x_out, dim=1)
        else:
            # assert isinstance(streams, int)
            x = self.fc1(x, streams)
            x = self.act(x)
            x = self.drop1(x)
            x = self.norm(x)
            x = self.fc2(x, streams)
            x = self.drop2(x)
            return x

    @staticmethod
    def copy_from_std_block(other: Mlp, num_streams: int, r: int, alpha: float, merged: bool = False):
        """the MLP of a pretrained timm block with stream-specific LoRA on fc1 and fc2 (lora.py); merged: the inference
        form (per-stream merged weights)"""
        mlp = ChunkedMlp.__new__(ChunkedMlp)
        nn.Module.__init__(mlp)
        mlp.act = other.act
        if merged:
            mlp.fc1 = StreamSpecificLoRALinearMerged(other.fc1.weight, other.fc1.bias, num_streams, r, alpha)
            mlp.fc2 = StreamSpecificLoRALinearMerged(other.fc2.weight, other.fc2.bias, num_streams, r, alpha)
        else:
            mlp.fc1 = StreamSpecificLoRALinear(other.fc1.weight, other.fc1.bias, num_streams, r, alpha)
            mlp.fc2 = StreamSpecificLoRALinear(other.fc2.weight, other.fc2.bias, num_streams, r, alpha)
        mlp.norm = other.norm
        mlp.drop1 = other.drop1
        mlp.drop2 = other.drop2
        return mlp
