from typing import Dict, Hashable, List, Optional
import numpy as np

from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.region import Region


def _valid_box(box: Optional[np.ndarray]) -> bool:
    return box is not None and bool(np.all(np.isfinite(box))) and box[2] > box[0] and box[3] > box[1]


class _TaskState:
    def __init__(self, init_box: np.ndarray):
        box = np.asarray(init_box, dtype=np.float64)
        self.low_presence = False  # the presence score of the previous tracked frame was < presence_score_threshold
        self.last_confident_center = (box[:2] + box[2:]) / 2  # of the last confident frame's box (frame 0's first)
        self.last_confident_sizes: List[np.ndarray] = [box[2:] - box[:2]]  # (w, h) of the last `history` of them


class TargetRelocation:
    """Target relocation: a view beyond the search region after a loss, for a model with a presence head (the presence
    score p of the target in a search region).
    Trigger: the presence score of the previous tracked frame was < presence_score_threshold. The view is tracked in
    the same model call as the frame and post-processed without the window penalty.
    The view: a second search region of the tracked kind (search_region) at a box with the median size of the last
    `history` confident boxes (IoU score >= iou_score_threshold and a valid box; frame 0's first) centered at the last
    confident box's center; its sides are raised to min_object_size as for the search region.
    Accept: the view's output replaces the frame's output when its presence score p~ >= presence_score_threshold and
    p~ > the frame's p. The frame's output then updates the search region, the templates and this state as usual."""
    def __init__(self, search_region: Region, min_object_size: np.ndarray, iou_score_threshold: float,
                 presence_score_threshold: float, history: int):
        self.search_region = search_region
        self.min_object_size = min_object_size
        self.iou_score_threshold = iou_score_threshold
        self.presence_score_threshold = float(presence_score_threshold)
        self.history = history

    def max_views(self) -> int:
        """the views of a tracked frame, at most"""
        return 1

    def describe(self) -> str:
        return (f'trigger presence < {self.presence_score_threshold} on the previous frame, one view cropped as the '
                f'normal (foveated) search region at the last confident box, of the history size, history '
                f'{self.history} boxes with conf >= {self.iou_score_threshold}, accept presence >= '
                f'{self.presence_score_threshold} and > the normal region\'s')

    def start(self):
        self.states: Dict[Hashable, _TaskState] = {}
        self._frames = self._triggered = self._views = self._accepted = 0

    def stop(self):
        if self._frames > 0:
            f = self._frames
            print(f'relocation ({self.describe()}): triggered on {self._triggered / f:.2%} of tracked frames, '
                  f'{self._views / f * 100:.2f} views per 100 tracked frames, a view accepted on '
                  f'{self._accepted / f:.2%}')
        del self.states

    def new_task(self, task_id: Hashable, init_box: np.ndarray):
        self.states[task_id] = _TaskState(init_box)

    def finish_task(self, task_id: Hashable):
        self.states.pop(task_id, None)

    def _median_size(self, state: _TaskState) -> np.ndarray:
        return np.maximum(np.median(np.array(state.last_confident_sizes), axis=0), self.min_object_size)

    def plan(self, task_id: Hashable) -> List[np.ndarray]:
        """before tracking a frame: the (2, 2) cropping parameters of the view (in the search region) to track with
        it; [] when not triggered"""
        state = self.states[task_id]
        self._frames += 1
        if not state.low_presence:
            return []
        self._triggered += 1
        size = self._median_size(state)
        box = np.concatenate((state.last_confident_center - size / 2, state.last_confident_center + size / 2))
        assert bbox_is_valid(box), f'bug check: relocation view at an invalid box {box}'
        self._views += 1
        return [self.search_region.get_cropping_params(box, min_object_size=self.min_object_size)]

    def accept(self, task_id: Hashable, presence_score: float, view_presence_scores: np.ndarray) -> Optional[int]:
        """after a frame with views is tracked: the presence scores of the frame and (n,) of its views. Returns the
        index of the view whose output replaces the frame's, or None"""
        best = int(np.argmax(view_presence_scores))
        accepted = view_presence_scores[best] >= self.presence_score_threshold and \
            view_presence_scores[best] > presence_score
        if accepted:
            self._accepted += 1
        return best if accepted else None

    def update(self, task_id: Hashable, iou_score: float, box: np.ndarray, presence_score: float):
        """after a frame is tracked: its output (box: xyxy in the frame)"""
        state = self.states[task_id]
        state.low_presence = presence_score < self.presence_score_threshold
        if iou_score >= self.iou_score_threshold and _valid_box(box):
            state.last_confident_center = (box[:2] + box[2:]) / 2
            state.last_confident_sizes.append(box[2:] - box[:2])
            del state.last_confident_sizes[:-self.history]
