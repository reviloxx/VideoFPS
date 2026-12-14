from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from video_fps.analyzer import MotionSegment
from video_fps.transcoder import map_source_time_to_result
from video_fps.ui.player import format_timecode


# Result pane is OpenCV-driven; keep updates modest to avoid decoder thrash.
_RESULT_FPS_MS = 50  # ~20 Hz while playing
_SCRUB_DEBOUNCE_MS = 80
_SEEK_EPSILON_S = 0.04
_FORWARD_GRAB_WINDOW_S = 0.85


class ComparePlayer(QWidget):
    """Side-by-side original | result player. Original clock drives sync.

    Original uses QMediaPlayer (with audio). Result is decoded via OpenCV so we
    never run a second Qt multimedia pipeline or seek it from position callbacks.
    """

    position_changed = Signal(float)
    duration_changed = Signal(float)
    playback_state_changed = Signal(bool)
    exit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._kept_segments: list[MotionSegment] = []
        self._duration_seconds = 0.0
        self._seeking = False
        self._in_cut = False
        self._pending_seek: float | None = None
        self._result_cap: cv2.VideoCapture | None = None
        self._result_duration_s = 0.0
        self._last_result_time = -1.0
        self._last_frame: np.ndarray | None = None
        self._showing_black = True
        self._scrub_target: float | None = None

        self._original = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._original.setAudioOutput(self._audio)

        self._original_video = QVideoWidget(self)
        self._original_video.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._original_video.setMinimumHeight(280)
        self._original.setVideoOutput(self._original_video)

        self._result_label = QLabel(self)
        self._result_label.setObjectName("compareResultFrame")
        self._result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._result_label.setMinimumHeight(280)
        self._result_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._result_label.setStyleSheet(
            "QLabel#compareResultFrame { background-color: #000000; }"
        )
        self._show_result_black()

        original_label = QLabel("Original", self)
        original_label.setObjectName("comparePaneLabel")
        original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        result_label = QLabel("Result", self)
        result_label.setObjectName("comparePaneLabel")
        result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(6)
        left.addWidget(original_label)
        left.addWidget(self._original_video, stretch=1)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(6)
        right.addWidget(result_label)
        right.addWidget(self._result_label, stretch=1)

        panes = QHBoxLayout()
        panes.setContentsMargins(0, 0, 0, 0)
        panes.setSpacing(10)
        panes.addLayout(left, stretch=1)
        panes.addLayout(right, stretch=1)

        self._play_button = QPushButton("Play", self)
        self._play_button.setObjectName("playButton")
        self._play_button.setFixedWidth(88)
        self._play_button.setEnabled(False)
        self._play_button.clicked.connect(self.toggle_playback)

        self._exit_button = QPushButton("Exit compare", self)
        self._exit_button.setObjectName("secondaryButton")
        self._exit_button.clicked.connect(self._on_exit_clicked)

        self._time_label = QLabel("0:00.000 / 0:00.000", self)
        self._time_label.setObjectName("timeLabel")
        self._meta_label = QLabel("", self)
        self._meta_label.setObjectName("metaLabel")

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(12)
        controls.addWidget(self._play_button)
        controls.addWidget(self._time_label)
        controls.addStretch(1)
        controls.addWidget(self._meta_label)
        controls.addWidget(self._exit_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(panes, stretch=1)
        layout.addLayout(controls)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(_RESULT_FPS_MS)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(_SCRUB_DEBOUNCE_MS)
        self._scrub_timer.timeout.connect(self._flush_scrub)

        self._original.positionChanged.connect(self._on_original_position_changed)
        self._original.durationChanged.connect(self._on_original_duration_changed)
        self._original.playbackStateChanged.connect(self._on_playback_state_changed)

    def load(
        self,
        original: Path,
        result: Path,
        kept_segments: list[MotionSegment] | None,
    ) -> None:
        self.pause()
        self._close_result_cap()
        self._kept_segments = list(kept_segments or [])
        self._in_cut = False
        self._pending_seek = None
        self._duration_seconds = 0.0
        self._last_result_time = -1.0
        self._last_frame = None
        self._scrub_target = None
        self._show_result_black()

        self._original.stop()
        self._original.setSource(QUrl.fromLocalFile(str(original)))

        cap = cv2.VideoCapture(str(result))
        if not cap.isOpened():
            self._result_cap = None
            self._result_duration_s = 0.0
            self._meta_label.setText(f"{original.name}  →  (could not open result)")
        else:
            self._result_cap = cap
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            self._result_duration_s = (frames / fps) if fps > 1e-6 else 0.0
            self._meta_label.setText(f"{original.name}  →  {result.name}")

        self._play_button.setEnabled(True)
        self._play_button.setText("Play")
        self._update_result_at(0.0, force=True)

    def set_meta(self, text: str) -> None:
        self._meta_label.setText(text)

    @property
    def duration_seconds(self) -> float:
        return self._duration_seconds

    def play(self) -> None:
        if self._original.source().isEmpty():
            return
        self._original.play()
        self._play_timer.start()

    def pause(self) -> None:
        self._play_timer.stop()
        self._original.pause()

    @Slot()
    def toggle_playback(self) -> None:
        if self._original.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.pause()
        else:
            self.play()

    def seek_seconds(self, seconds: float) -> None:
        if self._duration_seconds <= 0:
            self._pending_seek = max(0.0, seconds)
            return
        clamped = max(0.0, min(seconds, self._duration_seconds))
        self._pending_seek = None
        self._seeking = True
        self._original.setPosition(int(clamped * 1000))
        self._update_time_label(clamped)
        # Debounce OpenCV seeks while dragging the timeline.
        self._scrub_target = clamped
        self._scrub_timer.start()
        self._seeking = False
        # Overlay can update immediately without touching the decoder.
        self._update_cut_overlay(clamped)

    def current_seconds(self) -> float:
        return self._original.position() / 1000.0

    def is_playing(self) -> bool:
        return self._original.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def stop(self) -> None:
        self._play_timer.stop()
        self._scrub_timer.stop()
        self._original.stop()
        self._close_result_cap()
        self._show_result_black()

    @Slot()
    def _on_exit_clicked(self) -> None:
        self.pause()
        self.exit_requested.emit()

    @Slot(int)
    def _on_original_position_changed(self, position_ms: int) -> None:
        seconds = position_ms / 1000.0
        self._update_time_label(seconds)
        # While playing, the result timer owns frame updates (avoids double paint).
        if not self.is_playing() and not self._scrub_timer.isActive():
            in_cut, _ = map_source_time_to_result(
                seconds, self._kept_segments or None
            )
            if in_cut:
                self._in_cut = True
                self._show_result_black()
        if not self._seeking:
            self.position_changed.emit(seconds)

    @Slot(int)
    def _on_original_duration_changed(self, duration_ms: int) -> None:
        self._duration_seconds = max(0.0, duration_ms / 1000.0)
        self._update_time_label(self.current_seconds())
        self.duration_changed.emit(self._duration_seconds)
        if self._pending_seek is not None and self._duration_seconds > 0:
            pending = self._pending_seek
            self._pending_seek = None
            self.seek_seconds(pending)

    @Slot(QMediaPlayer.PlaybackState)
    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self._play_button.setText("Pause" if playing else "Play")
        if playing:
            self._play_timer.start()
        else:
            self._play_timer.stop()
            self._update_result_at(self.current_seconds(), force=True)
        self.playback_state_changed.emit(playing)

    @Slot()
    def _on_play_tick(self) -> None:
        if not self.is_playing():
            return
        self._update_result_at(self.current_seconds(), force=False)

    @Slot()
    def _flush_scrub(self) -> None:
        if self._scrub_target is None:
            return
        target = self._scrub_target
        self._scrub_target = None
        self._update_result_at(target, force=True)

    def _update_cut_overlay(self, source_seconds: float) -> None:
        in_cut, _ = map_source_time_to_result(
            source_seconds, self._kept_segments or None
        )
        if in_cut == self._in_cut:
            return
        self._in_cut = in_cut
        if in_cut:
            self._show_result_black()

    def _update_result_at(self, source_seconds: float, *, force: bool) -> None:
        in_cut, result_seconds = map_source_time_to_result(
            source_seconds, self._kept_segments or None
        )
        self._in_cut = in_cut

        if in_cut:
            self._show_result_black()
            return

        if self._result_cap is None:
            self._show_result_black()
            return

        if not force and abs(result_seconds - self._last_result_time) < _SEEK_EPSILON_S:
            # Already showing the right moment — hold the last frame.
            if self._showing_black and self._last_frame is not None:
                self._show_result_frame(self._last_frame)
            return

        duration = self._result_duration_s
        if duration > 0:
            result_seconds = min(result_seconds, max(0.0, duration - 0.05))
        result_seconds = max(0.0, result_seconds)

        frame = self._read_result_frame(
            self._result_cap, result_seconds, force=force
        )
        if frame is None:
            # Never flash black on a missed read — keep whatever is on screen.
            if self._showing_black and self._last_frame is not None:
                self._show_result_frame(self._last_frame)
            return

        self._last_result_time = result_seconds
        # Same ndarray as last paint — skip re-scale/setPixmap (flicker source).
        if frame is self._last_frame and not self._showing_black and not force:
            return
        self._last_frame = frame
        self._show_result_frame(frame)

    def _read_result_frame(
        self,
        cap: cv2.VideoCapture,
        result_seconds: float,
        *,
        force: bool,
    ) -> np.ndarray | None:
        """Read the frame at result_seconds; prefer sequential grabs while playing."""
        delta = result_seconds - self._last_result_time
        if (
            not force
            and self._last_result_time >= 0
            and 0 <= delta <= _FORWARD_GRAB_WINDOW_S
        ):
            frame: np.ndarray | None = None
            guard = 0
            while guard < 60:
                pos_s = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if pos_s >= result_seconds - _SEEK_EPSILON_S:
                    # Already at/past target. Keep previous picture if we
                    # didn't grab a new frame this tick (avoids black flashes).
                    return frame if frame is not None else self._last_frame
                ok, next_frame = cap.read()
                guard += 1
                if not ok or next_frame is None:
                    return frame if frame is not None else self._last_frame
                frame = next_frame
            return frame if frame is not None else self._last_frame

        cap.set(cv2.CAP_PROP_POS_MSEC, result_seconds * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return self._last_frame
        return frame

    def _show_result_black(self) -> None:
        if self._showing_black:
            return
        self._showing_black = True
        self._result_label.setPixmap(QPixmap())

    def _show_result_frame(self, frame: np.ndarray) -> None:
        self._showing_black = False
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image)
        target = self._result_label.size()
        if target.width() > 1 and target.height() > 1:
            pixmap = pixmap.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        self._result_label.setPixmap(pixmap)

    def _close_result_cap(self) -> None:
        if self._result_cap is not None:
            self._result_cap.release()
            self._result_cap = None

    def _update_time_label(self, current: float) -> None:
        self._time_label.setText(
            f"{format_timecode(current)} / {format_timecode(self._duration_seconds)}"
        )

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            self.toggle_playback()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop()
        super().closeEvent(event)
