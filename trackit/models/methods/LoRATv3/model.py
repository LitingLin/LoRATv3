from typing import Tuple, Mapping, Any, Sequence, Optional
import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

from .modules.patch_embed import PatchEmbedNoSizeCheck
from .modules.head import MlpAnchorFreeHead
from trackit.models import ModelInputDataSelfDescriptionMixin_MultiPath




class LoRATCausal_TimmViT_Temporal(nn.Module, ModelInputDataSelfDescriptionMixin_MultiPath):
    def __init__(self, vit: VisionTransformer,
                 template_feat_size: Tuple[int, int],
                 search_region_feat_size: Tuple[int, int],
                 with_cls_token: bool, with_reg_token: bool,
                 enable_aux_output: bool, inference_mode: bool,
                 aux_output_multi_head: bool, lora_r: int, lora_alpha: float, presence_head: bool = False,
                 template_token_type_embed: bool = False, stream_token_type_embed: bool = False):
        super().__init__()
        self.inference_mode = inference_mode
        assert template_feat_size[0] <= search_region_feat_size[0] and template_feat_size[1] <= search_region_feat_size[1]
        self.z_size = template_feat_size
        self.x_size = search_region_feat_size
        self.inter_x_sizes = [template_feat_size, template_feat_size, template_feat_size]

        assert isinstance(vit, VisionTransformer)
        self.patch_embed = PatchEmbedNoSizeCheck.build(vit.patch_embed)
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        from .modules.block import ChunkedCausalBlock
        for param in vit.parameters():
            param.requires_grad = False
        # stream-specific LoRA (modules/lora.py) on every linear of the blocks: the token chunks (the initial template,
        # the three further templates, the search region) are its streams; built for inference: the per-stream merged
        # weights, merged when a training state dict is loaded
        num_streams = 1 + len(self.inter_x_sizes) + 1
        self.blocks = nn.ModuleList(ChunkedCausalBlock.copy_from_std_block(
                                    block, num_streams=num_streams, r=lora_r, alpha=lora_alpha, merged=inference_mode)
                                    for index, block in enumerate(vit.blocks))
        self.embed_dim = vit.embed_dim
        self.norms = nn.ModuleList(nn.LayerNorm(self.embed_dim, eps=1.e-5) for _ in range(len(self.inter_x_sizes) + 1))
        self.pos_drop = vit.pos_drop
        self.norm_pre = vit.norm_pre
        self.grid_size = vit.patch_embed.grid_size
        self.pos_embed = nn.Parameter(torch.empty(1, self.grid_size[0] * self.grid_size[1], self.embed_dim))
        self.pos_embed.data.copy_(vit.pos_embed.data[:, vit.num_prefix_tokens if not vit.no_embed_class else 0:, :])

        multi_head = enable_aux_output and aux_output_multi_head
        self.multi_head = multi_head
        if multi_head:
            self.head = nn.ModuleList(MlpAnchorFreeHead(self.embed_dim) for _ in range(len(self.inter_x_sizes) + 1))
        else:
            self.head = MlpAnchorFreeHead(self.embed_dim)

        self.num_reg_tokens = vit.num_reg_tokens
        self.reg_token = vit.reg_token if with_reg_token else None
        if vit.no_embed_class or self.num_reg_tokens == 0 or not with_reg_token:
            self.reg_token_pos_embed = None
        else:
            self.reg_token_pos_embed = nn.Parameter(torch.empty(1, self.num_reg_tokens, self.embed_dim))
            self.reg_token_pos_embed.data.copy_(vit.pos_embed[:, int(vit.has_class_token): self.num_reg_tokens + int(vit.has_class_token), :])
        self.cls_token = vit.cls_token if with_cls_token else None
        if vit.no_embed_class or not vit.has_class_token or not with_cls_token:
            self.cls_token_pos_embed = None
        else:
            self.cls_token_pos_embed = nn.Parameter(vit.pos_embed[:, 0:1, :])
        self.section_sizes = self._get_token_sections()
        self.enable_aux_output = enable_aux_output

        # presence head (optional, presence_head: true): P(the target is in the search region) from the final search
        # region tokens, as output['presence_logit'] (B,) of the search region's output; built after the other modules,
        # so their initialization draws are unchanged
        assert isinstance(presence_head, bool), f'presence_head: {presence_head!r}, true or false'
        self.presence_head = None
        if presence_head:
            from .modules.head import AttentionPoolingPresenceHead
            self.presence_head = AttentionPoolingPresenceHead(self.embed_dim, vit.blocks[0].attn.num_heads)

        # template token type embedding (LoRATv2's template_token_type_embed): one of two learned vectors added to each
        # token of the initial template z_0, by its foreground mask (z_0_feat_mask, (B, H, W) of the template's token
        # grid, 1 on the tokens inside the target box, 0 outside), as LoRATv2; False (the builder default): no
        # embedding (None), the mask is not read; true in config/LoRATv3/B-224 and every config derived from it.
        # Built after the other modules, so their initialization draws are unchanged
        assert isinstance(template_token_type_embed, bool), \
            f'template_token_type_embed: {template_token_type_embed!r}, true or false'
        self.template_token_type_embed = None
        if template_token_type_embed:
            self.template_token_type_embed = nn.Parameter(torch.empty(2, self.embed_dim))
            nn.init.normal_(self.template_token_type_embed, std=1.e-6)

        # stream token type embeddings: a learned vector for each of the streams z_1, z_2, z_3 and x, added to every
        # token of its stream
        assert isinstance(stream_token_type_embed, bool), f'stream_token_type_embed: {stream_token_type_embed!r}, true or false'
        if stream_token_type_embed:
            self.stream_token_type_embed = nn.ParameterList(nn.Parameter(torch.empty(1, self.embed_dim))
                                                            for _ in range(len(self.inter_x_sizes) + 1))
            for param in self.stream_token_type_embed:
                nn.init.normal_(param, std=1.e-6)
        else:
            self.stream_token_type_embed = None

    def forward(self, z_0: torch.Tensor = None, z_1: torch.Tensor = None, z_2: torch.Tensor = None, z_3: torch.Tensor = None,
                x_0: torch.Tensor = None,
                z_0_feat_mask: torch.Tensor = None,  # read with template_token_type_embed only
                template_kv_cache: torch.Tensor = None, slot_index: torch.Tensor = None):
        # with template_kv_cache: one step of the evaluation with the template key/value cache, the profiler's
        # 'encode' paths (crops, no x_0: encode_templates from the first given crop, the earlier chunks read from the
        # cache) and 'track' path (x_0 only: track_with_template_kv); the evaluation pipeline calls those two methods
        # directly
        if template_kv_cache is not None:
            if x_0 is None:
                templates = (z_0, z_1, z_2, z_3)
                first_chunk = next(i for i, z in enumerate(templates) if z is not None)
                self.encode_templates(*templates, template_kv_cache, slot_index, first_chunk=first_chunk,
                                      z_0_feat_mask=z_0_feat_mask)
                return template_kv_cache
            return self.track_with_template_kv(x_0, template_kv_cache, slot_index)
        z_feat = self._z_feat(z_0, z_0_feat_mask)
        x_feat_list = []
        x_feat_list.append(self._inter_feat(z_1, 0))
        x_feat_list.append(self._inter_feat(z_2, 1))
        x_feat_list.append(self._inter_feat(z_3, 2))
        x_feat = self._x_feat(x_0)
        x_feat_list.append(x_feat)
        x_feats = self._fusion(z_feat, x_feat_list)

        feat_sizes = [self.z_size] + list(self.inter_x_sizes) + [self.x_size]
        if self.enable_aux_output:
            x_feats = x_feats[1:]
            x_feats = tuple(self.norms[i](feat) for i, feat in enumerate(x_feats))
            x_feat_sizes = feat_sizes[1:]
            feats = tuple(feat.reshape(z_feat.shape[0], size[1], size[0], self.embed_dim) for feat, size in zip(x_feats, x_feat_sizes))
            if self.multi_head:
                if self.inference_mode:
                    return self._with_presence(self.head[-1](feats[-1]), x_feats[-1])
                outputs = tuple(self.head[i](feat) for i, feat in enumerate(feats))
            else:
                outputs = tuple(self.head(feat) for feat in feats)
            self._with_presence(outputs[-1], x_feats[-1])
            return outputs
        else:
            x_feat = x_feats[-1]
            x_feat = self.norms[-1](x_feat)
            return self._with_presence(
                self.head(x_feat.reshape(z_feat.shape[0], self.x_size[1], self.x_size[0], self.embed_dim)), x_feat)

    def _with_presence(self, output: dict, x: torch.Tensor) -> dict:
        """output['presence_logit'] (B,) from the normalized search region tokens x (B, L, C), with a presence head"""
        if self.presence_head is not None:
            output['presence_logit'] = self.presence_head(x)
        return output

    def _z_feat(self, z: torch.Tensor, z_feat_mask: torch.Tensor):
        z = self.patch_embed(z)
        z_W, z_H = self.z_size
        z = z + self.pos_embed.view(1, self.grid_size[1], self.grid_size[0], self.embed_dim)[:, : z_H, : z_W, :].reshape(1, z_H * z_W, self.embed_dim)
        z = self.pos_drop(z)
        z = self.norm_pre(z)
        if self.template_token_type_embed is not None:  # by the foreground mask (B, H, W) of each token
            assert z_feat_mask is not None, \
                'template_token_type_embed: the foreground mask of z_0 (z_0_feat_mask) is missing'
            z = z + self.template_token_type_embed[z_feat_mask.flatten(1)]
        return z

    def _x_feat(self, x: torch.Tensor):
        x_feat = self.patch_embed(x)

        N, L, _ = x_feat.shape
        x_W, x_H = self.x_size
        x_feat = x_feat + self.pos_embed.view(1, self.grid_size[1], self.grid_size[0], self.embed_dim)[:, : x_H, : x_W, :].reshape(1, x_H * x_W, self.embed_dim)
        x_feat = self.pos_drop(x_feat)
        x_feat = self.norm_pre(x_feat)
        if self.stream_token_type_embed is not None:  # the search region's: the last stream
            x_feat = x_feat + self.stream_token_type_embed[len(self.inter_x_sizes)]

        return x_feat

    def _inter_feat(self, x: torch.Tensor, index: int):
        x = self.patch_embed(x)
        x_W, x_H = self.inter_x_sizes[index]
        x = x + self.pos_embed.view(1, self.grid_size[1], self.grid_size[0], self.embed_dim)[:, : x_H, : x_W, :].reshape(1, x_H * x_W, self.embed_dim)
        x = self.pos_drop(x)
        x = self.norm_pre(x)
        if self.stream_token_type_embed is not None:  # template z_{index + 1}'s
            x = x + self.stream_token_type_embed[index]
        return x

    def _fusion(self, z_feat: torch.Tensor, x_feat_list: Sequence[torch.Tensor]):
        tokens = self._get_prefix_tokens(z_feat.shape[0])
        tokens.append(z_feat)
        tokens.extend(x_feat_list)
        fusion_feat = torch.cat(tokens, dim=1)
        chunk_sizes = self.section_sizes[: 1 + len(x_feat_list)]
        past_kv_enable_bits = []
        past_kv_enable_bits.append(False)
        for _ in range(len(self.inter_x_sizes)):
            past_kv_enable_bits.append(True)
        past_kv_enable_bits.append(True)
        streams = [0]
        for i in range(len(self.inter_x_sizes)):
            streams.append(i + 1)
        streams.append(len(self.inter_x_sizes) + 1)
        for i in range(len(self.blocks)):
            fusion_feat = self.blocks[i](fusion_feat,  streams=streams, chunk_sizes=chunk_sizes, past_kv_enable_bits=past_kv_enable_bits)
        return torch.split(fusion_feat, chunk_sizes, dim=1)

    # Evaluation with a per-sequence template key/value cache. The chunks are causal (chunk i attends to chunks
    # 0..i), so the template chunks never depend on the search region: their keys/values in every block can be
    # computed once (encode_templates) and reused by every frame tracked with the same templates
    # (track_with_template_kv runs only the search region tokens). Same results as forward().

    def get_template_kv_cache_shape(self, num_slots: int) -> Tuple[int, ...]:
        """(num_blocks, 2 (key, value), num_slots, num_heads, num_template_tokens, head_dim)"""
        attn = self.blocks[0].attn
        return len(self.blocks), 2, num_slots, attn.num_heads, sum(self.section_sizes[:-1]), attn.head_dim

    def encode_templates(self, z_0: torch.Tensor, z_1: torch.Tensor, z_2: torch.Tensor, z_3: torch.Tensor,
                         template_kv_cache: torch.Tensor, slot_index: torch.Tensor, first_chunk: int = 0,
                         z_0_feat_mask: Optional[torch.Tensor] = None) -> None:
        """Writes the template keys/values of every block into template_kv_cache[:, :, slot_index]
        (shape: get_template_kv_cache_shape). first_chunk: only the chunks from this one on are encoded and written, the
        chunks before it are read from the cache (the chunks are causal, so their keys/values do not depend on the later
        chunks) and their crops are not read (may be None). z_0_feat_mask: the initial template's foreground mask, read
        with template_token_type_embed only (as in forward())"""
        templates = (z_0, z_1, z_2, z_3)
        tokens = self._get_prefix_tokens(z_0.shape[0]) if first_chunk == 0 else []
        for i in range(first_chunk, len(templates)):
            tokens.append(self._z_feat(z_0, z_0_feat_mask) if i == 0 else self._inter_feat(templates[i], i - 1))
        x = torch.cat(tokens, dim=1)
        chunk_sizes = self.section_sizes[first_chunk: -1]
        streams = list(range(first_chunk, len(self.section_sizes) - 1))
        past_kv_enable_bits = [first_chunk > 0] + [True] * (len(chunk_sizes) - 1)
        begin = sum(self.section_sizes[: first_chunk])
        past = template_kv_cache[:, :, slot_index, :, : begin] if first_chunk > 0 else None
        kv = []
        for i, block in enumerate(self.blocks):
            # the last block's template outputs are not used by anything, only its keys/values
            x, k, v = block.forward_and_get_kv(x, streams, chunk_sizes, past_kv_enable_bits,
                                               kv_only=i == len(self.blocks) - 1,
                                               past_k=past[i, 0] if past is not None else None,
                                               past_v=past[i, 1] if past is not None else None)
            kv.append(torch.stack((k, v)).to(template_kv_cache.dtype))
        # one write into the cache: under torch.compile, per-block writes into slices of the cache input become
        # copies of the whole cache
        if first_chunk == 0:
            template_kv_cache[:, :, slot_index] = torch.stack(kv)
        else:
            template_kv_cache[:, :, slot_index, :, begin:] = torch.stack(kv)

    def track_with_template_kv(self, x_0: torch.Tensor, template_kv_cache: torch.Tensor, slot_index: torch.Tensor):
        """The inference output of forward() for the search region, with the templates' keys/values read from
        template_kv_cache[:, :, slot_index] (written by encode_templates)"""
        x = self._x_feat(x_0).contiguous()  # the patch embedding is a transposed view (forward() concatenates)
        stream = len(self.section_sizes) - 1
        for i, block in enumerate(self.blocks):
            x = block.forward_with_past_kv(x, stream,
                                           template_kv_cache[i, 0, slot_index], template_kv_cache[i, 1, slot_index])
        x = self.norms[-1](x)
        output = (self.head[-1] if self.multi_head else self.head)(x.reshape(x.shape[0], self.x_size[1], self.x_size[0],
                                                                             self.embed_dim))
        return self._with_presence(output, x)

    def _get_prefix_tokens(self, batch_size: int):
        tokens = []
        num_prefix_tokens = 0
        if self.cls_token is not None:
            tokens.append((self.cls_token + self.cls_token_pos_embed if self.cls_token_pos_embed is not None else self.cls_token).repeat(batch_size, 1, 1))
            num_prefix_tokens += 1
        if self.reg_token is not None:
            tokens.append((self.reg_token + self.reg_token_pos_embed if self.reg_token_pos_embed is not None else self.reg_token).repeat(batch_size, 1, 1))
            num_prefix_tokens += self.num_reg_tokens
        return tokens

    def get_data_path_names(self, with_train: bool = True, with_eval: bool = True) -> Sequence[str]:
        """'full': forward() on the five chunks; 'encode': the four template chunks into the key/value cache
        (encode_templates, a sequence's first frame); 'encode_k' (k = 1, 2, 3): chunks k..3 only, the earlier ones read
        from the cache (encode_templates(first_chunk=k), a template update whose lowest changed slot is k); 'track': the
        search region with the cached template keys/values (track_with_template_kv, the model step of every tracked
        frame)"""
        path_names = []
        if with_train:
            path_names.append('full')
        if with_eval:
            path_names.extend(('full', 'encode', *(f'encode_{k}' for k in range(1, len(self.section_sizes) - 1)), 'track'))
        return tuple(path_names)

    def get_sample_data(self, name: str, batch_size: int,
                        device: torch.device,
                        dtype: torch.dtype, auto_mixed_precision_dtype: Optional[torch.dtype]):
        if name == 'full':
            return self._get_full_sample_data(batch_size, device, dtype)
        assert name in self.get_data_path_names(with_train=False), f'unknown path: {name}'
        # one slot per sample, in the dtype of the evaluation pipeline's cache (template_kv_cache.py: the autocast
        # dtype when autocast is on)
        template_kv_cache = torch.full(self.get_template_kv_cache_shape(batch_size), 0.5, device=device,
                                       dtype=auto_mixed_precision_dtype if auto_mixed_precision_dtype is not None else dtype)
        slot_index = torch.arange(batch_size, dtype=torch.long, device=device)
        full = self._get_full_sample_data(batch_size, device, dtype)
        if name == 'track':
            return {'x_0': full[4], 'template_kv_cache': template_kv_cache, 'slot_index': slot_index}
        first_chunk = 0 if name == 'encode' else int(name[len('encode_'):])
        # the initial template's foreground mask (all foreground), when its chunk is encoded
        feat_masks = {'z_0_feat_mask': full[5]} \
            if self.template_token_type_embed is not None and first_chunk == 0 else {}
        return {**{f'z_{i}': full[i] for i in range(first_chunk, 4)}, **feat_masks,
                'template_kv_cache': template_kv_cache, 'slot_index': slot_index}

    def _get_full_sample_data(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        z_feat_size = self.z_size
        x_feat_size = self.x_size
        z_size = (z_feat_size[0] * self.patch_embed.patch_size[1], z_feat_size[1] * self.patch_embed.patch_size[0])
        x_size = (x_feat_size[0] * self.patch_embed.patch_size[1], x_feat_size[1] * self.patch_embed.patch_size[0])
        inter_x_sizes = tuple((inter_x_feat_size[0] * self.patch_embed.patch_size[1], inter_x_feat_size[1] * self.patch_embed.patch_size[0]) for inter_x_feat_size in self.inter_x_sizes)

        args = []
        args.append(torch.full((batch_size, 3, z_size[1], z_size[0]), 0.5,
                           device=device, dtype=dtype))
        x_s = []
        for i in range(len(self.inter_x_sizes)):
            x_s.append(torch.full((batch_size, 3, inter_x_sizes[i][1], inter_x_sizes[i][0]), 0.5,
                                   device=device, dtype=dtype))
        x_s.append(torch.full((batch_size, 3, x_size[1], x_size[0]), 0.5,
                           device=device, dtype=dtype))
        args.extend(x_s)
        args.append(torch.full(
                    (batch_size, z_feat_size[1], z_feat_size[0]), 1,
                    dtype=torch.long, device=device))
        return tuple(args)

    def _get_number_of_prefix_tokens(self):
        num_prefix_tokens = 0
        if self.cls_token is not None:
            num_prefix_tokens += 1
        if self.reg_token is not None:
            num_prefix_tokens += self.num_reg_tokens
        return num_prefix_tokens

    def _get_token_sections(self):
        token_sections = [self._get_number_of_prefix_tokens() + self.z_size[0] * self.z_size[1]]
        for i in range(len(self.inter_x_sizes)):
            token_sections.append(self.inter_x_sizes[i][0] * self.inter_x_sizes[i][1])
        token_sections.append(self.x_size[0] * self.x_size[1])
        return token_sections
