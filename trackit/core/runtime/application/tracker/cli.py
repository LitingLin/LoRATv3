"""The command line of track_video.py and track_video_hf.py: tracks one target through a video file and writes its box
in every frame."""
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from .video_file import VideoFile


def run(args, build_tracker):
    """args: video, box and output, as track_video.py and track_video_hf.py parse them. build_tracker() returns an
    object with the init() and track() of Tracker."""
    with VideoFile(args.video) as video:
        image, _ = video.read()
        height, width = image.shape[:2]
        print(f'{os.path.basename(args.video)}: {width}x{height}' + (f', {video.fps:.4g} fps' if video.fps else '') +
              (f', about {video.frame_count} frames' if video.frame_count else '') +
              (f', rotated {video.rotation} degrees' if video.rotation else ''))
        box = np.array([float(value) for value in args.box.split(',')])
        x, y, w, h = box
        print(f'box: x {x:g}, y {y:g}, w {w:g}, h {h:g}; right edge {x + w:g}, bottom edge {y + h:g}')
        with open(args.output, 'w', newline='') as output:
            tracker = build_tracker()
            done, track_seconds = 0, 0.
            with tqdm(total=video.frame_count, unit='frame') as bar:
                start = time.perf_counter()
                tracker.init(torch.from_numpy(image).permute(2, 0, 1), box)
                while True:
                    output.write('%.3f,%.3f,%.3f,%.3f\n' % tuple(box))
                    done += 1
                    bar.update()
                    frame = video.read()
                    if frame is None:
                        break
                    tick = time.perf_counter()
                    box = tracker.track(torch.from_numpy(frame[0]).permute(2, 0, 1))
                    track_seconds += time.perf_counter() - tick
            seconds = time.perf_counter() - start
    print(f'{done} frames in {seconds:.1f} s ({done / seconds:.1f} frames/s, '
          f'tracker {1000 * track_seconds / max(done - 1, 1):.1f} ms/frame)')
