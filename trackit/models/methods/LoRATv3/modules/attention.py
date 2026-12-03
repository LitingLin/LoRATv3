from typing import Tuple, Sequence, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.vision_transformer import Attention

from .lora import (StreamSpecificLoRALinear, StreamSpecificLoRALinearMerged, StreamSpecificLoRAQKV,
                   StreamSpecificLoRAQKVMerged)


class ChunkedCausalAttention(nn.Module):
    """chunk-causal attention with stream-specific LoRA (lora.py); built from a pretrained timm attention
    (copy_from_std_attn)"""
    def forward(self, x: torch.Tensor, streams: Sequence[int] | int, chunk_sizes: Sequence[int],
                past_kv_enable_bits: Optional[Sequence[bool]] = None,
                return_kv: bool = False, past_k: Optional[torch.Tensor] = None, past_v: Optional[torch.Tensor] = None,
                ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """return_kv: also return the keys and values of the chunks of x, (B, num_heads, N, head_dim) each. past_k, past_v:
        the keys and values of the chunks before those of x, which x attends to and which are not returned"""
        x_chunks = x.split(chunk_sizes, dim=1)
        num_past = int(past_k is not None)
        k_list = [past_k] if num_past else []
        v_list = [past_v] if num_past else []

        x_out = []
        for i in range(len(chunk_sizes)):
            x = x_chunks[i]
            B, N, C = x.shape
            chunk_stream = streams if isinstance(streams, int) else streams[i]
            qkv = self.qkv(x, chunk_stream).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = self.q_norm(q), self.k_norm(k)
            k_list.append(k)
            v_list.append(v)
            if past_kv_enable_bits is None or past_kv_enable_bits[i]:
                k = torch.cat(k_list, dim=-2)
                v = torch.cat(v_list, dim=-2)

            if self.fused_attn:
                x = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.attn_drop.p if self.training else 0.,
                )
            else:
                q_chunk = q * self.scale
                attn = q_chunk @ k.transpose(-2, -1)
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                x = attn @ v

            x = x.transpose(1, 2).reshape(B, N, C)
            x = self.proj(x, chunk_stream)
            x = self.proj_drop(x)
            x_out.append(x)
        if return_kv:
            return torch.cat(x_out, dim=1), torch.cat(k_list[num_past:], dim=-2), torch.cat(v_list[num_past:], dim=-2)
        return torch.cat(x_out, dim=1)

    def compute_kv(self, x: torch.Tensor, streams: Sequence[int] | int,
                   chunk_sizes: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The keys and values forward() computes for its chunks, (B, num_heads, N, head_dim) each, without the
        queries and the attention"""
        k_list = []
        v_list = []
        for i, x_chunk in enumerate(x.split(chunk_sizes, dim=1)):
            B, N, _ = x_chunk.shape
            chunk_stream = streams if isinstance(streams, int) else streams[i]
            k = self.qkv.k(x_chunk, chunk_stream).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.qkv.v(x_chunk, chunk_stream).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_norm(k)
            k_list.append(k)
            v_list.append(v)
        return torch.cat(k_list, dim=-2), torch.cat(v_list, dim=-2)

    def forward_with_past_kv(self, x: torch.Tensor, stream: int,
                             past_k: torch.Tensor, past_v: torch.Tensor) -> torch.Tensor:
        """forward() of the last chunk alone: x (B, N, C) attends to the cached keys/values of the earlier chunks,
        past_k/past_v (B, num_heads, M, head_dim), and to itself"""
        B, N, C = x.shape
        qkv = self.qkv(x, stream).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        k = torch.cat((past_k, k), dim=-2)
        v = torch.cat((past_v, v), dim=-2)
        if self.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x, stream)
        x = self.proj_drop(x)
        return x

    @staticmethod
    def copy_from_std_attn(other: Attention, num_streams: int, r: int, alpha: float,
                           merged: bool = False) -> 'ChunkedCausalAttention':
        """the attention of a pretrained timm block with stream-specific LoRA on qkv and proj (lora.py); merged: the
        inference form (per-stream merged weights)"""
        attn = ChunkedCausalAttention.__new__(ChunkedCausalAttention)
        nn.Module.__init__(attn)
        attn.num_heads = other.num_heads
        attn.head_dim = other.head_dim
        if merged:
            attn.qkv = StreamSpecificLoRAQKVMerged(other.qkv, num_streams, r, alpha)
        else:
            attn.qkv = StreamSpecificLoRAQKV(other.qkv, num_streams, r, alpha)
        attn.q_norm = other.q_norm
        attn.k_norm = other.k_norm
        if merged:
            attn.proj = StreamSpecificLoRALinearMerged(other.proj.weight, other.proj.bias, num_streams, r, alpha)
        else:
            attn.proj = StreamSpecificLoRALinear(other.proj.weight, other.proj.bias, num_streams, r, alpha)
        attn.fused_attn = True
        attn.attn_drop = other.attn_drop
        attn.proj_drop = other.proj_drop
        attn.scale = other.scale
        return attn
