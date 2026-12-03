import bisect
from typing import Dict, Hashable, List, Optional, Set, Tuple


def template_frame_indices(frame_index: int, num_templates: int) -> List[int]:
    """The template positions for frame frame_index, with n = num_templates - 1: frame 0, then the middles k L + L // 2
    (k < n) of n parts of L = frame_index // n frames from frame 0; before frame 2 * n: the frames
    1 .. min(frame_index - 1, n), the first one repeated at the front to fill n positions (all frame 0 at frame 1)"""
    n = num_templates - 1
    if frame_index < 2 * n:
        indices = list(range(1, frame_index))[:n]
        return [0] + [indices[0] if len(indices) > 0 else 0] * (n - len(indices)) + indices
    length = frame_index // n
    return [0] + [i * length + length // 2 for i in range(n)]


class TemplateSelection:
    """Chooses, before each tracked frame, the frames whose crops are the templates (Templates): frame 0 (z_0) first,
    then the online templates, all before the tracked frame. update() gets each tracked frame's decision: confident or
    not. capacity: the size of the buffer of confident frames the rule keeps (retained_indices); None: every confident
    frame. Also counts how often the selection changes and how old the online templates are."""
    capacity: Optional[int] = None

    def __init__(self, num_templates: int):
        self.num_templates = num_templates

    def describe(self) -> str:
        raise NotImplementedError

    def start(self):
        self._last: Dict[Hashable, Tuple[int, ...]] = {}
        self._num_selections = self._num_changes = 0
        self._age_sum = 0
        self._num_dynamic = 0

    def stop(self):
        if self._num_selections > 0:
            print(f'template selection ({self.describe()}): templates changed on '
                  f'{self._num_changes / self._num_selections:.1%} of tracked frames, mean age of the dynamic '
                  f'templates {self._age_sum / max(self._num_dynamic, 1):.1f} frames')
        del self._last

    def new_task(self, task_id: Hashable):
        pass

    def select(self, task_id: Hashable, frame_index: int) -> Tuple[int, ...]:
        selection = tuple(self._select(task_id, frame_index))
        assert len(selection) == self.num_templates and selection[0] == 0 and max(selection) < max(frame_index, 1), \
            f'bug check: invalid template selection {selection} for frame {frame_index}'
        self._num_selections += 1
        self._num_changes += self._last.get(task_id) != selection
        self._last[task_id] = selection
        self._age_sum += sum(frame_index - i for i in selection[1:])
        self._num_dynamic += len(selection) - 1
        return selection

    def _select(self, task_id: Hashable, frame_index: int) -> List[int]:
        raise NotImplementedError

    def update(self, task_id: Hashable, frame_index: int, confident: bool):
        """after frame_index is tracked"""
        pass

    def retained_indices(self, task_id: Hashable) -> Optional[Set[int]]:
        """after update(): the frames select() may still name (frame 0 and the buffer); None: every confident frame"""
        return None

    def finish_task(self, task_id: Hashable):
        self._last.pop(task_id, None)


class SPMTrackTemplateSelection(TemplateSelection):
    """SPMTrack's rule on every confident frame: the template at position p (template_frame_indices) is the crop of the
    latest confident frame <= p (Templates.get)"""
    def describe(self):
        return 'uniform'

    def _select(self, task_id, frame_index):
        return template_frame_indices(frame_index, self.num_templates)


class _BufferState:
    def __init__(self):
        self.bucket_size = 1
        self.buckets: List[int] = []  # the buckets of the buffered frames (frame index // bucket_size), ascending
        self.buffer: List[int] = []  # the latest confident frame of each bucket, ascending


class SPMTrackBufferTemplateSelection(TemplateSelection):
    """SPMTrack's rule constrained to a buffer of at most capacity confident frames. A confident frame f replaces the
    buffered frame of its bucket f // b (b = 1 at first); when the buffer holds more than capacity buckets, b doubles
    and each new bucket keeps its latest frame. Each position p (template_frame_indices) takes the latest buffered
    frame <= p, else frame 0. Templates then holds frame 0 and the buffer: at most capacity + 1 crops."""
    def __init__(self, num_templates: int, capacity: int):
        super().__init__(num_templates)
        assert capacity >= 1, 'spmtrack_buffer: capacity must be positive'
        self.capacity = capacity

    def describe(self):
        return f'spmtrack_buffer, capacity {self.capacity}'

    def start(self):
        super().start()
        self.states: Dict[Hashable, _BufferState] = {}

    def stop(self):
        super().stop()
        del self.states

    def new_task(self, task_id):
        self.states[task_id] = _BufferState()

    def _select(self, task_id, frame_index):
        buffer = self.states[task_id].buffer
        selection = []
        for position in template_frame_indices(frame_index, self.num_templates):
            k = bisect.bisect_right(buffer, position)  # the latest buffered frame <= position
            selection.append(buffer[k - 1] if k > 0 else 0)
        return selection

    def update(self, task_id, frame_index, confident):
        if not confident:
            return
        state = self.states[task_id]
        assert len(state.buffer) == 0 or frame_index > state.buffer[-1], 'bug check: frames must be tracked in order'
        bucket = frame_index // state.bucket_size
        if len(state.buckets) > 0 and state.buckets[-1] == bucket:
            state.buffer[-1] = frame_index
        else:
            state.buckets.append(bucket)
            state.buffer.append(frame_index)
        while len(state.buckets) > self.capacity:  # buckets 2k and 2k + 1 merge, the later frame stays
            state.bucket_size *= 2
            buckets, buffer = [], []
            for bucket, frame in zip(state.buckets, state.buffer):
                if len(buckets) > 0 and buckets[-1] == bucket // 2:
                    buffer[-1] = frame
                else:
                    buckets.append(bucket // 2)
                    buffer.append(frame)
            state.buckets, state.buffer = buckets, buffer

    def retained_indices(self, task_id):
        return {0, *self.states[task_id].buffer}

    def finish_task(self, task_id):
        super().finish_task(task_id)
        del self.states[task_id]


_TEMPLATE_SELECTION_TYPES = {
    'uniform': SPMTrackTemplateSelection,
    'spmtrack_buffer': SPMTrackBufferTemplateSelection,
}


def build_template_selection(config: dict, num_templates: int) -> TemplateSelection:
    """config: {'type': 'spmtrack_buffer' (SPMTrackBufferTemplateSelection, with capacity) or 'uniform'
    (SPMTrackTemplateSelection)}"""
    config = dict(config)
    selection_type = config.pop('type')
    assert selection_type in _TEMPLATE_SELECTION_TYPES, f'unknown template_selection type: {selection_type}'
    return _TEMPLATE_SELECTION_TYPES[selection_type](num_templates, **config)
