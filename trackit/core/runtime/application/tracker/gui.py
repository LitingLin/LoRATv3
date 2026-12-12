"""The window of track_gui.py and track_gui_hf.py: open a video file or a camera, draw a box around the target and
press Track."""
import os
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np
import torch
from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QMainWindow, QPushButton, QSpinBox, QVBoxLayout,
                             QWidget)

from .video_file import VideoFile

_HINTS = {None: 'open a video or a camera',
          'paused': 'drag on the image to draw a box, then press Track',
          'playing': 'press Pause to draw a box',
          'end': 'open another video or a camera',
          'live': 'press on the image to freeze the frame, then drag to draw a box',
          'frozen': 'drag on the image to draw a box, then press Track; Play returns to the live view'}


class FrameView(QWidget):
    """Shows a frame letterboxed with the tracked box (green) on top. Dragging on it draws a candidate box (yellow,
    dashed). Boxes are [x, y, w, h] in image pixels."""
    pressed = pyqtSignal()
    candidate_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.drawing_enabled = False
        self.candidate = None
        self._rgb = self._image = self._box = self._press = None
        self._dragging = False
        self._scaled = self._scaled_key = None

    def set_frame(self, rgb, box):
        """rgb: an (H, W, 3) uint8 RGB array or None, referenced while it is shown; box: the tracked box or None"""
        if rgb is not self._rgb:
            self._rgb, self._scaled_key = rgb, None
            self._image = None if rgb is None else QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                                          QImage.Format.Format_RGB888)
        self._box = box
        self.update()

    def clear_candidate(self):
        self.candidate = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._rgb is None:
            return
        target, scale = self._target()
        ratio = self.devicePixelRatioF()
        key = (round(target.width() * ratio), round(target.height() * ratio), ratio)
        if key != self._scaled_key:  # once per frame and size, so drawing a box repaints only the boxes
            self._scaled = QPixmap.fromImage(self._image.scaled(key[0], key[1], Qt.AspectRatioMode.IgnoreAspectRatio,
                                                                Qt.TransformationMode.SmoothTransformation))
            self._scaled.setDevicePixelRatio(ratio)
            self._scaled_key = key
        painter.drawPixmap(target.topLeft(), self._scaled)
        for box, color, style in ((self._box, Qt.GlobalColor.green, Qt.PenStyle.SolidLine),
                                  (self.candidate, Qt.GlobalColor.yellow, Qt.PenStyle.DashLine)):
            if box is not None:
                pen = QPen(color, 2, style)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawRect(QRectF(target.x() + box[0] * scale, target.y() + box[1] * scale,
                                        box[2] * scale, box[3] * scale))

    def mousePressEvent(self, event):
        if self.drawing_enabled and self._rgb is not None and event.button() == Qt.MouseButton.LeftButton:
            self.pressed.emit()
            self._press, self._dragging = event.position(), False

    def mouseMoveEvent(self, event):
        if not self.drawing_enabled or self._press is None or self._rgb is None:
            return
        if not self._dragging and \
                (event.position() - self._press).manhattanLength() < QApplication.startDragDistance():
            return  # a click so far, not a box
        self._dragging = True
        (x0, x1), (y0, y1) = (sorted(values) for values in zip(self._to_image(self._press),
                                                                self._to_image(event.position())))
        self.candidate = np.array((x0, y0, x1 - x0, y1 - y0)) if x0 < x1 and y0 < y1 else None
        self.candidate_changed.emit()
        self.update()

    def mouseReleaseEvent(self, event):
        self._press = None

    def _target(self):
        """the rectangle the frame is drawn in, aspect ratio kept and centered, and its scale"""
        height, width = self._rgb.shape[:2]
        scale = min(self.width() / width, self.height() / height)
        return QRectF((self.width() - width * scale) / 2, (self.height() - height * scale) / 2,
                      width * scale, height * scale), scale

    def _to_image(self, point):
        """a widget point in image pixels, clamped to the frame"""
        target, scale = self._target()
        height, width = self._rgb.shape[:2]
        return (min(max((point.x() - target.x()) / scale, 0.), width),
                min(max((point.y() - target.y()) / scale, 0.), height))


class _Camera:
    """A cv2.VideoCapture read on its own thread, which keeps only the newest frame."""

    def __init__(self, capture):
        self._capture = capture
        self._condition = threading.Condition()
        self._newest = None  # (rgb, index)
        self._error = None
        self._closing = False
        self._thread = threading.Thread(target=self._grab, daemon=True)
        self._thread.start()

    def newest(self, after: int, timeout: float):
        """the newest frame, (rgb, index), once its index is above after; None if none comes within timeout seconds"""
        with self._condition:
            if not self._condition.wait_for(
                    lambda: self._error is not None or self._newest is not None and self._newest[1] > after, timeout):
                return None
            if self._error is not None:
                raise self._error
            return self._newest

    def close(self):
        self._closing = True
        self._thread.join()
        self._capture.release()

    def _grab(self):
        index = failures = 0
        try:
            while not self._closing:
                ok, bgr = self._capture.read()
                if not ok:
                    failures += 1
                    if failures == 30:
                        raise RuntimeError('the camera stopped delivering frames')
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self._condition:
                    self._newest = (rgb, index)
                    self._condition.notify()
                index, failures = index + 1, 0
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify()


class TrackingWorker(QThread):
    """Owns the video file or camera and makes every tracker call. post() queues a command with its epoch number. The
    newest frame waits in a single slot as (epoch, rgb, frame index, box or None, state) until take(); frame_ready is
    emitted when the slot was empty, so the display may skip frames while tracking never skips a video frame."""
    frame_ready = pyqtSignal()

    def __init__(self, tracker):
        super().__init__()
        self._tracker = tracker
        self._commands = queue.Queue()
        self._lock = threading.Lock()
        self._slot = None
        self._epoch = 0
        self._source = self._state = self._rgb = self._index = self._time = self._box = self._next = None
        self._clock = None  # while playing: the monotonic time at which presentation time 0 is due

    def post(self, epoch: int, command: tuple):
        self._commands.put((epoch, command))

    def take(self):
        with self._lock:
            payload, self._slot = self._slot, None
        return payload

    def run(self):
        try:
            while True:
                command = self._next_command()
                if command is None:
                    self._advance()
                elif command[1][0] == 'quit':
                    break
                else:
                    self._epoch = command[0]
                    self._handle(*command[1])
        finally:
            self._close_source()

    def _next_command(self):
        """waits for a command: while idle until one comes, while playing until the next frame is due"""
        if self._state not in ('playing', 'tracking', 'live'):
            timeout = None
        elif self._state == 'playing' and self._next is not None:
            timeout = max(self._delay(self._next), 0)
        else:
            timeout = 0
        try:
            return self._commands.get(timeout=timeout)
        except queue.Empty:
            return None

    def _handle(self, name, *values):
        if name == 'open':
            self._close_source()
            if not isinstance(values[0], VideoFile):
                self._source, self._state, self._index = _Camera(values[0]), 'live', -1
                return  # nothing to show before the first camera frame
            self._source = values[0]
            (self._rgb, self._time), self._index, self._state = self._source.read(), 0, 'paused'
        elif name == 'play' and self._state == 'paused':
            self._state = 'playing'
            self._clock = None if self._time is None else time.monotonic() - self._time
        elif name == 'play' and self._state == 'frozen':
            self._state = 'live'
        elif name == 'pause' and self._state == 'playing':
            self._state = 'paused'
        elif name == 'freeze' and self._state == 'live':
            self._state = 'frozen'
            self._rgb, self._index = values  # the frame the window shows
        elif name == 'track':
            self._tracker.init(torch.from_numpy(self._rgb).permute(2, 0, 1), values[0])
            self._state, self._box = 'tracking', values[0]
        elif name == 'stop' and self._state == 'tracking':
            if isinstance(self._source, VideoFile):
                self._state = 'paused'
            else:
                self._state, self._box = 'live', None
        self._publish()

    def _advance(self):
        """the next frame of a video, the newest frame of a camera"""
        if isinstance(self._source, VideoFile):
            frame, self._next = self._next or self._source.read(), None
            if frame is None:
                self._state = 'end'
                self._publish()
                return
            if self._state == 'playing' and self._delay(frame) > 0:
                self._next = frame
                return
            (self._rgb, self._time), self._index = frame, self._index + 1
        else:
            frame = self._source.newest(self._index, timeout=0.05)
            if frame is None:
                return
            self._rgb, self._index = frame
        self._box = None
        if self._state == 'tracking':
            self._box = self._tracker.track(torch.from_numpy(self._rgb).permute(2, 0, 1))
        self._publish()

    def _delay(self, frame) -> float:
        """seconds until a video frame is due while playing, 0 when presentation times are unknown"""
        if self._clock is None or frame[1] is None:
            return 0
        return self._clock + frame[1] - time.monotonic()

    def _publish(self):
        with self._lock:
            empty = self._slot is None
            self._slot = (self._epoch, self._rgb, self._index, self._box, self._state)
        if empty:
            self.frame_ready.emit()

    def _close_source(self):
        source = self._source
        self._source = self._state = self._rgb = self._index = self._time = self._box = self._next = None
        if source is not None:
            source.close()


class TrackingWindow(QMainWindow):
    """A FrameView, a row of controls and a status bar. Each button posts a command to the TrackingWorker; frames
    answering an earlier command are dropped."""

    def __init__(self, title: str, tracker):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(960, 640)
        self._view = FrameView()
        self._open_video_button = QPushButton('Open video...')
        self._camera_index = QSpinBox()
        self._camera_index.setRange(0, 9)
        self._camera_index.setPrefix('camera ')
        self._open_camera_button = QPushButton('Open camera')
        self._play_button = QPushButton()
        self._track_button = QPushButton()
        controls = QHBoxLayout()
        for widget in (self._open_video_button, self._camera_index, self._open_camera_button, self._play_button,
                       self._track_button):
            controls.addWidget(widget)
        controls.addStretch()
        layout = QVBoxLayout()
        layout.addWidget(self._view, 1)
        layout.addLayout(controls)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        self._open_video_button.clicked.connect(self._open_video)
        self._open_camera_button.clicked.connect(self._open_camera)
        self._play_button.clicked.connect(self._play_or_pause)
        self._track_button.clicked.connect(self._track_or_stop)
        self._view.pressed.connect(self._on_press)
        self._view.candidate_changed.connect(self._update)
        self._epoch = 0
        self._pending = False  # a posted command waits for its answer
        self._source = self._frame_count = self._state = self._rgb = self._index = None
        self._camera = False
        self._worker = TrackingWorker(tracker)
        self._worker.frame_ready.connect(self._show_frame)
        self._worker.start()
        self._update()

    def closeEvent(self, event):
        self._post('quit')
        self._worker.wait()  # at most one tracker call
        super().closeEvent(event)

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open video')
        if not path:
            return
        video = VideoFile(path)
        self._open(video, os.path.basename(path), video.frame_count)

    def _open_camera(self):
        index = self._camera_index.value()
        if self._camera and self._source == f'camera {index}':
            return  # already open
        capture = cv2.VideoCapture(index)  # on this thread: macOS asks for the camera permission here
        self._open(capture, f'camera {index}', None)

    def _open(self, source, name: str, frame_count):
        self._source, self._frame_count, self._camera = name, frame_count, not isinstance(source, VideoFile)
        self._state, self._rgb, self._index = 'opening', None, None
        self._view.set_frame(None, None)
        self._post('open', source)

    def _play_or_pause(self):
        self._post('pause' if self._state == 'playing' else 'play')

    def _on_press(self):
        if self._state == 'live':
            self._post('freeze', self._rgb, self._index)  # the frame shown

    def _track_or_stop(self):
        if self._state == 'tracking':
            self._post('stop')
        else:
            self._post('track', self._view.candidate)

    def _post(self, *command):
        self._epoch += 1
        self._worker.post(self._epoch, command)
        self._pending = True
        self._view.clear_candidate()
        self._update()

    def _show_frame(self):
        payload = self._worker.take()
        if payload is None or payload[0] != self._epoch:
            return
        _, self._rgb, self._index, box, self._state = payload
        self._pending = False
        if self._state is None:
            self._source = None
        self._view.set_frame(self._rgb, box)
        self._update()

    def _update(self):
        state, ready = self._state, not self._pending
        self._play_button.setText('Pause' if state == 'playing' else 'Play')
        self._play_button.setEnabled(ready and state in ('paused', 'playing', 'frozen'))
        self._track_button.setText('Stop' if state == 'tracking' else 'Track')
        self._track_button.setEnabled(ready and (state == 'tracking' or self._view.candidate is not None and
                                                 state in ('paused', 'end', 'frozen')))
        # a press on the live view freezes the frame and starts the box at once
        self._view.drawing_enabled = state == 'live' or ready and state in ('paused', 'end', 'frozen')
        if not ready:
            hint = ''
        elif state == 'tracking':
            hint = ('tracking the newest frames, the frames in between are dropped; Stop returns to the live view'
                    if self._camera else 'tracking every frame; press Stop to end')
        else:
            hint = _HINTS.get(state, '')
        frame = None if self._index is None else \
            f'frame {self._index}' + (f' / {self._frame_count}' if self._frame_count else '')
        parts = (self._source or 'no source', frame, {'end': 'end of video'}.get(state, state), hint)
        self.statusBar().showMessage(' | '.join(part for part in parts if part))


def run(title: str, build_tracker) -> int:
    """builds the tracker, then shows the window, with this title, until it is closed; returns the exit code"""
    tracker = build_tracker()
    app = QApplication(sys.argv)
    window = TrackingWindow(title, tracker)
    window.show()
    signal.signal(signal.SIGINT, lambda *_: window.close())  # Ctrl-C in the terminal
    timer = QTimer()  # Python runs signal handlers only when it gets control
    timer.timeout.connect(lambda: None)
    timer.start(200)
    return app.exec()
