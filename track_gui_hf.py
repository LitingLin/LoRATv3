"""As track_gui.py, with a model from the Hugging Face Hub, or a folder from export_tracker_hf.py, instead of a config
of this repository and its weights.

    python track_gui_hf.py l-lt/LoRATv3-B224 [--device cuda]

Needs PyQt6, and PyAV for video files (pip install PyQt6 av).
"""
import argparse
import sys

from trackit.core.runtime.application.tracker import Tracker, gui


def setup_arg_parser():
    parser = argparse.ArgumentParser(description='Track one target in a video file or a camera stream, in a window, '
                                                 'with a model from the Hugging Face Hub.')
    parser.add_argument('model', help='a Hugging Face Hub repository, e.g. l-lt/LoRATv3-B224, or a folder from '
                                      'export_tracker_hf.py')
    parser.add_argument('--device', default='cuda', help='a torch device (default: %(default)s)')
    parser.add_argument('--seed', default=42, type=int, help='as for main.py (default: %(default)s)')
    return parser


if __name__ == '__main__':
    args = setup_arg_parser().parse_args()
    sys.exit(gui.run(args.model, lambda: Tracker.from_pretrained(args.model, args.device, args.seed)))
