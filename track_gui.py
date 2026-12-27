"""Tracks one target in a video file, images or a camera stream, in a window: draw a box around the target and press
Track. The model is one trained with this repository: its config and weights, as main.py takes them. track_gui_hf.py
takes a model from the Hugging Face Hub, or a folder from export_tracker_hf.py, instead.

    python track_gui.py LoRATv3 B-224 --weight_path /path/to/model.safetensors [--device cuda]

Needs PyQt6, and PyAV for video files (pip install PyQt6 av).
"""
import argparse
import sys

from trackit.core.runtime.application.tracker import Tracker, gui


def setup_arg_parser():
    parser = argparse.ArgumentParser(description='Track one target in a video file, images or a camera stream, in a '
                                                 'window, with a model trained with this repository.')
    parser.add_argument('method_name', help='config/{method_name}, as for main.py')
    parser.add_argument('config_name', help='config/{method_name}/{config_name}, as for main.py')
    parser.add_argument('--weight_path', action='append', required=True,
                        help='a weight file, as for main.py; repeat it for several, loaded in order')
    parser.add_argument('--mixin_config', action='append', default=[],
                        help='a mixin config, as for main.py; repeat it for several')
    parser.add_argument('--tracker_config', default='tracker',
                        help="the mixin config applied last, which makes the tracker's config (default: %(default)s)")
    parser.add_argument('--device', default='cuda', help='a torch device (default: %(default)s)')
    parser.add_argument('--seed', default=42, type=int, help='as for main.py (default: %(default)s)')
    parser.add_argument('--disable_natural_keys', action='store_true',
                        help='for Open folder... and Open images...: sort the file names character by character, '
                             '10.jpg before 2.jpg (default: 2.jpg before 10.jpg)')
    return parser


if __name__ == '__main__':
    args = setup_arg_parser().parse_args()
    title = ' '.join([args.method_name, args.config_name] + args.weight_path)
    sys.exit(gui.run(title, lambda: Tracker.from_config(args.method_name, args.config_name, args.weight_path,
                                                        args.mixin_config, args.tracker_config, args.device,
                                                        args.seed),
                     not args.disable_natural_keys))
