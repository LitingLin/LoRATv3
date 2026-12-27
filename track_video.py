"""Tracks one target in a video file, images or a camera stream and writes its box in every frame to a text file, with
a model trained with this repository: its config and weights, as main.py takes them. track_video_hf.py takes a model
from the Hugging Face Hub, or a folder from export_tracker_hf.py, instead.

    python track_video.py LoRATv3 B-224 cat.mp4 --weight_path /path/to/model.safetensors --box=100,200,50,80 --output cat_boxes.txt
    python track_video.py LoRATv3 B-224 cat_frames --source_type image_folder --weight_path /path/to/model.safetensors \
        --box=100,200,50,80 --output cat_boxes.txt

For images, use --source_type image_folder with a folder, or --source_type image_list with a list of image files. The
images of a folder are sorted by file name as in Windows File Explorer (trackit.miscellanies.natural_keys), so 2.jpg
comes before 10.jpg; add --disable_natural_keys to compare the names character by character. Files without an image
extension are skipped. Images are decoded in the same way as the images of datasets, and rotated according to their
EXIF orientation.

For a camera, use --source_type camera with its index. The first frame is taken after the model is loaded. The tracker
always takes the newest frame, frames in between are skipped. Press Ctrl-C to stop.

--box is the target in the first frame, x,y,w,h in pixels: (x, y) is the top-left corner, 0-based, and pixel i covers
[i, i + 1), in the video's display orientation. Line i of the output file is the box in frame i, in the same form;
np.loadtxt('cat_boxes.txt', delimiter=',', ndmin=2) reads it. If tracking stops early, the output file has the boxes
of the frames before.

Needs PyAV for video files (pip install av).
"""
import argparse

from trackit.core.runtime.application.tracker import Tracker, cli
from trackit.core.runtime.application.tracker.video_file import SOURCE_TYPES


def setup_arg_parser():
    parser = argparse.ArgumentParser(description='Track one target in a video file, images or a camera stream, with a '
                                                 'model trained with this repository.')
    parser.add_argument('method_name', help='config/{method_name}, as for main.py')
    parser.add_argument('config_name', help='config/{method_name}/{config_name}, as for main.py')
    parser.add_argument('source', nargs='+',
                        help='a video file, a folder of images, image files or a camera index, see '
                             '--source_type')
    parser.add_argument('--source_type', default='video', choices=SOURCE_TYPES,
                        help='video: a video file; image_folder: a folder of images, sorted by file name; '
                             'image_list: image files, in the given order; camera: a camera index, 0 for the '
                             'first camera (default: %(default)s)')
    parser.add_argument('--disable_natural_keys', action='store_true',
                        help='image_folder: sort the file names character by character, 10.jpg before 2.jpg '
                             '(default: 2.jpg before 10.jpg)')
    parser.add_argument('--weight_path', action='append', required=True,
                        help='a weight file, as for main.py; repeat it for several, loaded in order')
    parser.add_argument('--box', required=True, metavar='X,Y,W,H', help='the target in the first frame, in pixels')
    parser.add_argument('--output', required=True, help='the text file for the boxes, one line per frame')
    parser.add_argument('--mixin_config', action='append', default=[],
                        help='a mixin config, as for main.py; repeat it for several')
    parser.add_argument('--tracker_config', default='tracker',
                        help="the mixin config applied last, which makes the tracker's config (default: %(default)s)")
    parser.add_argument('--device', default='cuda', help='a torch device (default: %(default)s)')
    parser.add_argument('--seed', default=42, type=int, help='as for main.py (default: %(default)s)')
    return parser


if __name__ == '__main__':
    args = setup_arg_parser().parse_args()
    cli.run(args, lambda: Tracker.from_config(args.method_name, args.config_name, args.weight_path, args.mixin_config,
                                              args.tracker_config, args.device, args.seed))
