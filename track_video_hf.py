"""As track_video.py, with a model from the Hugging Face Hub, or a folder from export_tracker_hf.py, instead of a
config of this repository and its weights.

    python track_video_hf.py l-lt/LoRATv3-B224 cat.mp4 --box=100,200,50,80 --output cat_boxes.txt

Needs PyAV (pip install av).
"""
import argparse

from trackit.core.runtime.application.tracker import Tracker, cli


def setup_arg_parser():
    parser = argparse.ArgumentParser(description='Track one target through a video file, with a model from the '
                                                 'Hugging Face Hub.')
    parser.add_argument('model', help='a Hugging Face Hub repository, e.g. l-lt/LoRATv3-B224, or a folder from '
                                      'export_tracker_hf.py')
    parser.add_argument('video', help='a video file')
    parser.add_argument('--box', required=True, metavar='X,Y,W,H', help='the target in the first frame, in pixels')
    parser.add_argument('--output', required=True, help='the text file for the boxes, one line per frame')
    parser.add_argument('--device', default='cuda', help='a torch device (default: %(default)s)')
    parser.add_argument('--seed', default=42, type=int, help='as for main.py (default: %(default)s)')
    return parser


if __name__ == '__main__':
    args = setup_arg_parser().parse_args()
    cli.run(args, lambda: Tracker.from_pretrained(args.model, args.device, args.seed))
