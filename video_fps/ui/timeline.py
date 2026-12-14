from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from video_fps.analyzer import MotionSegment
from video_fps.ui.player import format_timecode


@dataclass(slots=True)
class CutCandidate:
    segment: MotionSegment
    selected: bool = True


# Timeline palette — cool slate editor, teal/amber accents (not purple).
COLOR_BG = QColor("#14181f")
COLOR_TRACK = QColor("#1e2630")
COLOR_TRACK_BORDER = QColor("#2c3644")
COLOR_KEEP = QColor("#2a3544")
COLOR_CUT = QColor(196, 92, 62, 200)
COLOR_CUT_DISABLED = QColor(90, 98, 110, 140)
COLOR_PLAYHEAD = QColor("#f2f4f7")
COLOR_FPS_CONTAINER = QColor("#6ea8d8")
COLOR_FPS_REAL = QColor("#5ec4a8")
COLOR_FPS_OUTPUT = QColor("#e0b15a")
COLOR_TEXT = QColor("#c5ced8")
COLOR_TEXT_DIM = QColor("#7a8796")


class TimelineWidget(QWidget):
    """LosslessCut-style timeline with no-motion cut overlays and FPS metrics strip."""

    position_seeked = Signal(float)
    candidates_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(132)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._duration = 0.0
        self._position = 0.0
        self._candidates: list[CutCandidate] = []
        self._container_fps = 0.0
        self._real_fps = 0.0
        self._output_fps = 0
        self._scanning = False
        self._drag_scrubbing = False
        self._hover_index: int | None = None

        self._margin_x = 14
        self._metrics_height = 34
        self._track_top = 46
        self._track_height = 48
        self._label_band = 22

    def set_duration(self, seconds: float) -> None:
        self._duration = max(0.0, seconds)
        self.update()

    def set_position(self, seconds: float) -> None:
        if self._duration <= 0:
            self._position = 0.0
        else:
            self._position = max(0.0, min(seconds, self._duration))
        self.update()

    def set_fps_metrics(
        self,
        *,
        container_fps: float,
        real_fps: float,
        output_fps: int,
    ) -> None:
        self._container_fps = container_fps
        self._real_fps = real_fps
        self._output_fps = output_fps
        self.update()

    def clear_fps_metrics(self) -> None:
        self._container_fps = 0.0
        self._real_fps = 0.0
        self._output_fps = 0
        self.update()

    def set_scanning(self, scanning: bool) -> None:
        self._scanning = scanning
        self.update()

    def set_candidates(self, segments: list[MotionSegment], *, selected: bool = True) -> None:
        self._candidates = [CutCandidate(segment=seg, selected=selected) for seg in segments]
        self._hover_index = None
        self.candidates_changed.emit()
        self.update()

    def clear_candidates(self) -> None:
        self._candidates = []
        self._hover_index = None
        self.candidates_changed.emit()
        self.update()

    def selected_removals(self) -> list[MotionSegment]:
        return [c.segment for c in self._candidates if c.selected]

    def candidate_count(self) -> int:
        return len(self._candidates)

    def selected_count(self) -> int:
        return sum(1 for c in self._candidates if c.selected)

    def select_all_cuts(self, selected: bool = True) -> None:
        for candidate in self._candidates:
            candidate.selected = selected
        self.candidates_changed.emit()
        self.update()

    def _track_rect(self) -> QRectF:
        width = max(1.0, self.width() - 2 * self._margin_x)
        return QRectF(self._margin_x, self._track_top, width, self._track_height)

    def _time_to_x(self, seconds: float) -> float:
        track = self._track_rect()
        if self._duration <= 0:
            return track.left()
        ratio = max(0.0, min(seconds / self._duration, 1.0))
        return track.left() + ratio * track.width()

    def _x_to_time(self, x: float) -> float:
        track = self._track_rect()
        if self._duration <= 0 or track.width() <= 0:
            return 0.0
        ratio = (x - track.left()) / track.width()
        return max(0.0, min(ratio, 1.0)) * self._duration

    def _candidate_at(self, pos: QPointF) -> int | None:
        track = self._track_rect()
        if not track.adjusted(0, -4, 0, 4).contains(pos):
            return None
        for index, candidate in enumerate(self._candidates):
            left = self._time_to_x(candidate.segment.start_time)
            right = self._time_to_x(candidate.segment.end_time)
            if left <= pos.x() <= max(right, left + 3):
                return index
        return None

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(self.rect(), COLOR_BG)
        self._paint_metrics(painter)
        self._paint_track(painter)
        self._paint_candidates(painter)
        self._paint_playhead(painter)
        self._paint_time_ruler(painter)

    def _paint_metrics(self, painter: QPainter) -> None:
        font = QFont(self.font())
        font.setPointSize(10)
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)

        y = 8
        x = self._margin_x
        items: list[tuple[str, QColor, str]] = []

        if self._container_fps > 0:
            items.append(("container", COLOR_FPS_CONTAINER, f"{self._container_fps:.2f}"))
        if self._real_fps > 0:
            items.append(("real", COLOR_FPS_REAL, f"{self._real_fps:.2f}"))
        if self._output_fps > 0:
            items.append(("output", COLOR_FPS_OUTPUT, f"{self._output_fps}"))

        if not items:
            if self._scanning:
                painter.setPen(COLOR_TEXT_DIM)
                painter.drawText(x, y + 16, "Scanning…")
            return

        for name, color, value in items:
            painter.setPen(QPen(color, 3))
            painter.drawLine(int(x), y + 2, int(x), y + 20)
            painter.setPen(COLOR_TEXT)
            text = f"{name} {value} fps"
            painter.drawText(int(x + 8), y + 16, text)
            metrics = painter.fontMetrics()
            x += 8 + metrics.horizontalAdvance(text) + 22

    def _paint_track(self, painter: QPainter) -> None:
        track = self._track_rect()
        painter.setPen(QPen(COLOR_TRACK_BORDER, 1))
        painter.setBrush(COLOR_TRACK)
        painter.drawRoundedRect(track, 6, 6)

        if self._duration > 0 and self._candidates:
            # Base keep fill under cut overlays.
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(COLOR_KEEP)
            painter.drawRoundedRect(track.adjusted(1, 1, -1, -1), 5, 5)

    def _paint_candidates(self, painter: QPainter) -> None:
        track = self._track_rect()
        for index, candidate in enumerate(self._candidates):
            left = self._time_to_x(candidate.segment.start_time)
            right = self._time_to_x(candidate.segment.end_time)
            width = max(3.0, right - left)
            rect = QRectF(left, track.top() + 2, width, track.height() - 4)

            color = COLOR_CUT if candidate.selected else COLOR_CUT_DISABLED
            if self._hover_index == index:
                color = QColor(color)
                color.setAlpha(min(255, color.alpha() + 40))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(rect, 3, 3)

    def _paint_playhead(self, painter: QPainter) -> None:
        if self._duration <= 0:
            return
        x = self._time_to_x(self._position)
        top = self._track_top - 6
        bottom = self._track_top + self._track_height + 6
        painter.setPen(QPen(COLOR_PLAYHEAD, 2))
        painter.drawLine(int(x), int(top), int(x), int(bottom))
        painter.setBrush(COLOR_PLAYHEAD)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(x, top), 4, 4)

    def _paint_time_ruler(self, painter: QPainter) -> None:
        painter.setPen(COLOR_TEXT_DIM)
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        y = self._track_top + self._track_height + 16

        if self._duration <= 0:
            painter.drawText(self._margin_x, y, "—")
            return

        painter.drawText(self._margin_x, y, format_timecode(0))
        end_label = format_timecode(self._duration)
        metrics = painter.fontMetrics()
        painter.drawText(
            int(self.width() - self._margin_x - metrics.horizontalAdvance(end_label)),
            y,
            end_label,
        )

        if self._candidates:
            selected = self.selected_count()
            total = self.candidate_count()
            mid = f"{selected}/{total} cuts"
            mid_width = metrics.horizontalAdvance(mid)
            painter.drawText(int((self.width() - mid_width) / 2), y, mid)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        index = self._candidate_at(pos)
        if index is not None:
            self._candidates[index].selected = not self._candidates[index].selected
            self.candidates_changed.emit()
            self.update()
            event.accept()
            return

        if self._track_rect().adjusted(0, -8, 0, 8).contains(pos):
            self._drag_scrubbing = True
            seconds = self._x_to_time(pos.x())
            self.set_position(seconds)
            self.position_seeked.emit(seconds)
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._drag_scrubbing:
            seconds = self._x_to_time(pos.x())
            self.set_position(seconds)
            self.position_seeked.emit(seconds)
            event.accept()
            return

        hover = self._candidate_at(pos)
        if hover != self._hover_index:
            self._hover_index = hover
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_scrubbing = False
            event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_index = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self._duration <= 0:
            return
        delta = event.angleDelta().y()
        step = max(0.05, self._duration * 0.01)
        if delta > 0:
            seconds = self._position - step
        else:
            seconds = self._position + step
        self.set_position(seconds)
        self.position_seeked.emit(self._position)
        event.accept()
