"""The command line of track_video.py and track_video_hf.py: tracks one target in a video file, images or a camera
stream and writes its box in every frame."""
import numpy as np
import torch
from tqdm import tqdm

from trackit.data.source.file.video_file import describe_video, open_video


def run(args, build_tracker):
    """args: source, source_type, disable_natural_keys, box and output, as track_video.py and track_video_hf.py parse
    them. build_tracker() returns an object with the init() and track() of Tracker."""
    box = np.array([float(value) for value in args.box.split(',')])
    x, y, w, h = box
    print(f'box: x {x:g}, y {y:g}, w {w:g}, h {h:g}; right edge {x + w:g}, bottom edge {y + h:g}')
    with open_video(args.source_type, args.source, not args.disable_natural_keys) as video, \
            open(args.output, 'w', newline='') as output:
        tracker = build_tracker()  # before the first frame: a camera's frame would get old meanwhile
        image, _ = video.read()
        print(describe_video(args.source_type, args.source, video, image))
        tracker.init(torch.from_numpy(image).permute(2, 0, 1), box)
        output.write('%.3f,%.3f,%.3f,%.3f\n' % tuple(box))
        for image, _ in tqdm(video, total=video.frame_count, initial=1, unit='frame'):
            box = tracker.track(torch.from_numpy(image).permute(2, 0, 1))
            output.write('%.3f,%.3f,%.3f,%.3f\n' % tuple(box))
