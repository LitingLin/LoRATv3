import numpy as np
from timm.layers import DropPath
from trackit.miscellanies.torch.dtype import set_default_dtype
from trackit.models import ModelBuildContext, ModelImplementationSuggestions
from trackit.models.backbone.builder import build_backbone
from trackit.miscellanies.printing import pretty_format


def get_LoRATv3_build_context(config: dict):
    print('LoRAT model config:\n' + pretty_format(config['model'], indent_level=1))
    return ModelBuildContext(lambda impl_advice: build_LoRAT_model(config, impl_advice),
                             lambda impl_advice: get_LoRAT_build_string(config, impl_advice))


def build_LoRAT_model(config: dict, model_impl_suggestions: ModelImplementationSuggestions):
    model_config = config['model']
    common_config = config['common']
    backbone = build_backbone(model_config['backbone'], model_impl_suggestions.load_pretrained,
                              device=model_impl_suggestions.device, dtype=model_impl_suggestions.dtype)
    _set_dinov2_drop_path_rates(backbone, model_config['backbone'].get('parameters', {}).get('drop_path_rate', 0.))
    model_type = model_config['type']
    with model_impl_suggestions.device, set_default_dtype(model_impl_suggestions.dtype):
        if model_type == 'default':
            from .model import LoRATCausal_TimmViT_Temporal
            model = LoRATCausal_TimmViT_Temporal(backbone, common_config['template_feat_size'],
                                                common_config['search_region_feat_size'],
                                                model_config['with_cls_token'], model_config['with_reg_token'],
                                                model_config.get('enable_aux_output', True),
                                                 model_impl_suggestions.optimize_for_inference,
                                                model_config.get('aux_output_multi_head', True),
                                                presence_head=model_config.get('presence_head', False),
                                                template_token_type_embed=model_config.get(
                                                    'template_token_type_embed', False),
                                                stream_token_type_embed=model_config.get(
                                                    'stream_token_type_embed', False),
                                                **_get_lora_config(config),)
        else:
            raise NotImplementedError(f"Model type '{model_type}' is not supported.")
    return model


def get_LoRAT_build_string(config: dict, model_impl_suggestions: ModelImplementationSuggestions):
    model_type = config['model']['type']
    build_string = 'LoRAT_' + model_type
    if model_impl_suggestions.optimize_for_inference:
        build_string += '_inference'
    build_string += '_' + str(model_impl_suggestions.dtype)
    build_string += '_' + str(model_impl_suggestions.device)
    if model_impl_suggestions.load_pretrained:
        build_string += '_pretrained'
    return build_string


def _set_dinov2_drop_path_rates(vit, drop_path_rate: float):
    """The per-block drop path rates as DINOv2 computes them, np.linspace(0, drop_path_rate, depth) in float64. timm
    computes them with torch.linspace in float32, and for a drop_path_rate of 0.1 its last rate, float32(0.1), is just
    above the 0.1 above which ChunkedCausalBlock (as DINOv2's Block) takes the batch-subset stochastic depth"""
    for block, rate in zip(vit.blocks, np.linspace(0, drop_path_rate, len(vit.blocks)).tolist()):
        for drop_path in (block.drop_path1, block.drop_path2):
            if isinstance(drop_path, DropPath):
                drop_path.drop_prob = rate


def _get_lora_config(config: dict):
    """model.stream_specific_LoRA {lora {r, alpha}}: an A and a B per stream"""
    lora_config = config['model']['stream_specific_LoRA']
    unknown = set(lora_config) - {'lora'}
    assert len(unknown) == 0, f'model.stream_specific_LoRA: unknown keys {sorted(unknown)}'
    unknown = set(lora_config['lora']) - {'r', 'alpha'}
    assert len(unknown) == 0, f'model.stream_specific_LoRA.lora: unknown keys {sorted(unknown)}'
    return {
        'lora_r': lora_config['lora']['r'],
        'lora_alpha': lora_config['lora']['alpha'],
    }
