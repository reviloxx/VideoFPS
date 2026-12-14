from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal, Slot
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget


def format_timecode(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:  # NaN
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}.{ms:03d}"
    return f"{minutes:d}:{secs:02d}.{ms:03d}"


class VideoPlayer(QWidget):
    position_changed = Signal(float)
    duration_changed = Signal(float)
    playback_state_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._player = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._player.setAudioOutput(self._audio)

        self._video = QVideoWidget(self)
        self._video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._video.setMinimumHeight(280)
        self._player.setVideoOutput(self._video)

        self._play_button = QPushButton("Play", self)
        self._play_button.setObjectName("playButton")
        self._play_button.setFixedWidth(88)
        self._play_button.setEnabled(False)
        self._play_button.clicked.connect(self.toggle_playback)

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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self._video, stretch=1)
        layout.addLayout(controls)

        self._player.positionChanged.connect(self._on_position_changed)
        self._player.durationChanged.connect(self._on_duration_changed)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)

        self._duration_seconds = 0.0
        self._seeking = False

    @property
    def duration_seconds(self) -> float:
        return self._duration_seconds

    def load(self, path: Path) -> None:
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(str(path)))
        self._play_button.setEnabled(True)
        self._play_button.setText("Play")
        self._meta_label.setText(path.name)

    def set_meta(self, text: str) -> None:
        self._meta_label.setText(text)

    def play(self) -> None:
        if self._player.source().isEmpty():
            return
        self._player.play()

    def pause(self) -> None:
        self._player.pause()

    @Slot()
    def toggle_playback(self) -> None:
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.pause()
        else:
            self.play()

    def seek_seconds(self, seconds: float) -> None:
        if self._duration_seconds <= 0:
            return
        clamped = max(0.0, min(seconds, self._duration_seconds))
        self._seeking = True
        self._player.setPosition(int(clamped * 1000))
        self._update_time_label(clamped)
        self._seeking = False

    def current_seconds(self) -> float:
        return self._player.position() / 1000.0

    def is_playing(self) -> bool:
        return self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def stop(self) -> None:
        self._player.stop()

    @Slot(int)
    def _on_position_changed(self, position_ms: int) -> None:
        seconds = position_ms / 1000.0
        self._update_time_label(seconds)
        if not self._seeking:
            self.position_changed.emit(seconds)

    @Slot(int)
    def _on_duration_changed(self, duration_ms: int) -> None:
        self._duration_seconds = max(0.0, duration_ms / 1000.0)
        self._update_time_label(self.current_seconds())
        self.duration_changed.emit(self._duration_seconds)

    @Slot(QMediaPlayer.PlaybackState)
    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self._play_button.setText("Pause" if playing else "Play")
        self.playback_state_changed.emit(playing)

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
