import torch
from torch import nn
import torch.nn.functional as F
from timm.layers import trunc_normal_
from trackit.core.utils.anchor_free_reference_points import get_anchor_free_reference_points


class Mlp(nn.Module):
    """ Multilayer perceptron."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 num_layers=2,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.layers = nn.ModuleList(
            [nn.Linear(hidden_features if i != 0 else in_features,
                       hidden_features if i != num_layers - 1 else out_features
                       ) for i in range(num_layers)]
        )

        self.act = act_layer()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        for i, linear in enumerate(self.layers):
            x = linear(x)
            if i != len(self.layers) - 1:
                x = self.act(x)
            x = self.drop(x)
        return x


class MlpAnchorFreeHead(nn.Module):
    def __init__(self, dim: int, head_init_scale: float=1.):
        super(MlpAnchorFreeHead, self).__init__()
        self.cls_mlp = Mlp(dim, out_features=1, num_layers=3)
        self.reg_mlp = Mlp(dim, out_features=4, num_layers=3)
        self.head_init_scale = head_init_scale
        self.reset_parameters()

    def reset_parameters(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        self.apply(_init_weights)
        self.cls_mlp.layers[-1].weight.data.mul_(self.head_init_scale)

    def forward(self, x):
        '''
            Args:
                x (torch.Tensor): (B, H, W, C) input feature map
            Returns:
                Dict: {
                    'cls_score' (torch.Tensor): (B, 1, H, W)
                    'bbox' (torch.Tensor): (B, H, W, 4)
                }
        '''
        B, H, W, _ = x.shape
        bbox_offset = get_anchor_free_reference_points((W, H), device=x.device)  # no host op inside a compiled graph

        score_map = self.cls_mlp(x).to(torch.float32)
        box_map = self.reg_mlp(x).to(torch.float32)

        score_map = score_map.view(B, H, W)

        box_map = box_map.sigmoid()
        lt, rb = box_map.chunk(2, -1)
        x1y1 = bbox_offset.unsqueeze(0) - lt
        x2y2 = bbox_offset.unsqueeze(0) + rb
        box_map = torch.cat((x1y1, x2y2), dim=-1)

        return {'score_map': score_map, 'boxes': box_map}


class AttentionPoolingPresenceHead(nn.Module):
    """P(the target is in the search region) from the search region tokens: one learned query attends over the tokens
    (multi-head attention pooling), an MLP gives the logit. The query starts at zero (uniform attention: mean
    pooling)"""
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.query = nn.Parameter(torch.zeros(dim))  # 1-d: no weight decay under the zero-1d rules
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, out_features=1, num_layers=3)
        self.reset_parameters()

    def reset_parameters(self):
        # as MlpAnchorFreeHead: trunc_normal(std .02) weights, zero biases, LayerNorm (1, 0); the query zero
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        self.apply(_init_weights)
        nn.init.zeros_(self.query)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) normalized search region tokens; returns (B,) float32 logits"""
        B, L, C = x.shape
        k, v = self.kv(x).view(B, L, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.query.view(1, self.num_heads, 1, C // self.num_heads).expand(B, -1, -1, -1).to(k.dtype)
        pooled = F.scaled_dot_product_attention(q, k, v)  # (B, num_heads, 1, head_dim)
        pooled = self.proj(pooled.transpose(1, 2).reshape(B, C))
        return self.mlp(self.norm(pooled)).to(torch.float32).view(B)
