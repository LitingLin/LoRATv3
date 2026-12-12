"""Writes a trained model as a folder for Tracker.from_pretrained (trackit/core/runtime/application/tracker),
track_video_hf.py and track_gui_hf.py, laid out as the models on the Hugging Face Hub: config.json, the config as
Tracker.from_config takes it (load_tracker_config), and model.safetensors, the weight files in one. config.json pins
the backbone's pretrained weights to the current commit of their Hub repository and records the sha256 of
model.safetensors.

    python export_tracker_hf.py LoRATv3 B-224 --weight_path /path/to/model.safetensors --output_dir /path/to/folder

To publish the folder on the Hub: hf auth login, then hf upload your-name/your-model /path/to/folder.
"""
import argparse
import hashlib
import json
import os
import shutil
from typing import Sequence

from trackit.core.runtime.application.tracker import load_tracker_config


def main():
    parser = argparse.ArgumentParser(description='Export a trained model as a folder laid out as the Hugging Face Hub '
                                                 'models.')
    parser.add_argument('method_name', type=str)
    parser.add_argument('config_name', type=str)
    parser.add_argument('--weight_path', type=str, action='append', required=True,
                        help='a weight file; repeat it for several, loaded in order')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--mixin_config', type=str, action='append', default=[])
    parser.add_argument('--tracker_mixin_config', type=str, default='tracker')
    args = parser.parse_args()
    config = load_tracker_config(args.method_name, args.config_name, args.mixin_config, args.tracker_mixin_config)
    backbone_config = config['model'].get('backbone')
    if isinstance(backbone_config, dict):
        _pin_backbone_weights(backbone_config)
    os.makedirs(args.output_dir, exist_ok=True)
    weight_path = os.path.join(args.output_dir, 'model.safetensors')
    _write_weights(args.weight_path, weight_path)
    config['weight_sha256'] = _sha256(weight_path)
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)


def _write_weights(source_paths: Sequence[str], path: str):
    if len(source_paths) == 1 and source_paths[0].endswith(('.safetensors', '.bin')):
        if not (os.path.exists(path) and os.path.samefile(source_paths[0], path)):
            shutil.copyfile(source_paths[0], path)
        return
    import safetensors.torch
    import torch
    state_dict = {}
    for source_path in source_paths:
        if source_path.endswith(('.safetensors', '.bin')):
            state_dict.update(safetensors.torch.load_file(source_path))
        else:
            state_dict.update(torch.load(source_path, map_location='cpu', weights_only=True))
    safetensors.torch.save_file(state_dict, path + '.tmp')
    os.replace(path + '.tmp', path)


def _pin_backbone_weights(backbone_config: dict):
    if backbone_config.get('type') != 'timm':
        return
    from huggingface_hub import model_info
    from timm.models import get_pretrained_cfg
    parameters = backbone_config['parameters']
    repo_id = get_pretrained_cfg(parameters['model_name']).hf_hub_id
    parameters['pretrained_cfg_overlay'] = {'hf_hub_id': f'{repo_id}@{model_info(repo_id).sha}'}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    main()
