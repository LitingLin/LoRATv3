from typing import Callable, Optional, Tuple, Sequence

import torch
from torch import nn, Tensor

from timm.layers import Mlp
from timm.models.vision_transformer import DropPath, Block
from .attention import ChunkedCausalAttention
from .mlp import ChunkedMlp


class ChunkedCausalBlock(nn.Module):
    """a ViT block with chunk-causal attention and stream-specific LoRA (lora.py); built from a pretrained timm Block
    (copy_from_std_block)"""
    def forward(self, x: torch.Tensor, streams: Sequence[int] | int, chunk_sizes: None | Sequence[int],
                past_kv_enable_bits: Optional[Sequence[bool]] = None,
                ) -> Tensor:
        def attn_residual_func(x: Tensor) -> Tensor:
            return self.ls1(self.attn(self.norm1(x), streams, chunk_sizes, past_kv_enable_bits))

        def ffn_residual_func(x: Tensor) -> Tensor:
            return self.ls2(self.mlp(self.norm2(x), streams, chunk_sizes))

        if self.training and isinstance(self.drop_path1, DropPath) and self.drop_path1.drop_prob > 0.1:
            # the overhead is compensated only for a drop path rate larger than 0.1
            x = drop_add_residual_stochastic_depth(
                x, (),
                residual_func=attn_residual_func,
                sample_drop_ratio=self.drop_path1.drop_prob,
            )
            x = drop_add_residual_stochastic_depth(
                x, (),
                residual_func=ffn_residual_func,
                sample_drop_ratio=self.drop_path2.drop_prob,
            )
        elif self.training and isinstance(self.drop_path1, DropPath):
            x = x + self.drop_path1(attn_residual_func(x))
            x = x + self.drop_path2(ffn_residual_func(x))
        else:
            x = x + attn_residual_func(x)
            x = x + ffn_residual_func(x)

        return x

    def forward_and_get_kv(self, x: torch.Tensor, streams: Sequence[int] | int, chunk_sizes: Sequence[int],
                           past_kv_enable_bits: Optional[Sequence[bool]], kv_only: bool,
                           past_k: Optional[torch.Tensor] = None, past_v: Optional[torch.Tensor] = None):
        """Evaluation forward that also returns this block's keys and values, (B, num_heads, N, head_dim) each.
        kv_only: compute only the keys and values (the block output is not needed), returns (None, k, v).
        past_k, past_v: the keys and values of the chunks before those of x."""
        x_norm = self.norm1(x)
        if kv_only:
            k, v = self.attn.compute_kv(x_norm, streams, chunk_sizes)
            return None, k, v
        h, k, v = self.attn(x_norm, streams, chunk_sizes, past_kv_enable_bits, return_kv=True,
                            past_k=past_k, past_v=past_v)
        x = x + self.ls1(h)
        x = x + self.ls2(self.mlp(self.norm2(x), streams, chunk_sizes))
        return x, k, v

    def forward_with_past_kv(self, x: torch.Tensor, stream: int,
                             past_k: torch.Tensor, past_v: torch.Tensor) -> Tensor:
        """Evaluation forward of one chunk that attends to the cached keys/values of the chunks before it"""
        x = x + self.ls1(self.attn.forward_with_past_kv(self.norm1(x), stream, past_k, past_v))
        x = x + self.ls2(self.mlp(self.norm2(x), stream))
        return x

    @staticmethod
    def copy_from_std_block(other: Block, **kwargs):
        if not isinstance(other.mlp, Mlp):
            raise NotImplementedError(
                f'the stream-specific LoRA MLP is built from a timm Mlp, got {type(other.mlp).__name__}')
        block = ChunkedCausalBlock.__new__(ChunkedCausalBlock)
        nn.Module.__init__(block)
        block.norm1 = other.norm1
        block.attn = ChunkedCausalAttention.copy_from_std_attn(other.attn, **kwargs)
        block.ls1 = other.ls1
        block.drop_path1 = other.drop_path1
        block.norm2 = other.norm2
        block.mlp = ChunkedMlp.copy_from_std_block(other.mlp, **kwargs)
        block.ls2 = other.ls2
        block.drop_path2 = other.drop_path2
        return block


def drop_add_residual_stochastic_depth(
    x: Tensor, args: Tuple,
    residual_func: Callable[..., Tensor],
    sample_drop_ratio: float = 0.0,
) -> Tensor:
    # 1) extract subset using permutation
    b, n, d = x.shape
    sample_subset_size = max(int(b * (1 - sample_drop_ratio)), 1)
    brange = (torch.randperm(b, device=x.device))[:sample_subset_size]
    x_subset = x[brange]

    # 2) apply residual_func to get residual
    residual = residual_func(x_subset, *args)

    x_flat = x.flatten(1)
    residual = residual.flatten(1)

    residual_scale_factor = b / sample_subset_size

    # 3) add the residual
    x_plus_residual = torch.index_add(x_flat, 0, brange, residual.to(dtype=x.dtype), alpha=residual_scale_factor)
    return x_plus_residual.view_as(x)
