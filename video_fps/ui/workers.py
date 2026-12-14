from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from video_fps.analyzer import (
    DEFAULT_MIN_STATIC_SECONDS,
    DEFAULT_RESIZE_WIDTH,
    DEFAULT_THRESHOLD,
    MotionSegment,
    ScanResult,
    scan_video,
)
from video_fps.rife.weights import DEFAULT_RIFE_MODEL
from video_fps.transcoder import (
    DEFAULT_VIDEO_CODEC,
    reduce_video_fps,
    suggest_output_path,
)


class _Cancelled(Exception):
    """Internal signal that a background scan was cancelled."""


class ScanWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        path: Path,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        resize_width: int = DEFAULT_RESIZE_WIDTH,
        min_static_seconds: float = DEFAULT_MIN_STATIC_SECONDS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._path = path
        self._threshold = threshold
        self._resize_width = resize_width
        self._min_static_seconds = min_static_seconds
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        try:

            def scan_progress(current: int, total: int) -> None:
                if self._cancelled:
                    raise _Cancelled()
                self.progress.emit(current, max(total, 1), "Scanning…")

            result = scan_video(
                self._path,
                threshold=self._threshold,
                resize_width=self._resize_width,
                min_static_seconds=self._min_static_seconds,
                progress_callback=scan_progress,
            )
            if self._cancelled:
                return
            self.finished.emit(result)
        except _Cancelled:
            return
        except Exception as exc:  # noqa: BLE001 — surface to UI
            if not self._cancelled:
                self.failed.emit(str(exc))


class ExportWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        path: Path,
        *,
        target_fps: float,
        threshold: float,
        resize_width: int,
        overwrite: bool,
        output_path: Path | None,
        removed_segments: list[MotionSegment],
        unique_indices: list[int] | None,
        interpolate: bool = False,
        rife_model: str = DEFAULT_RIFE_MODEL,
        video_codec: str = DEFAULT_VIDEO_CODEC,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._path = path
        self._target_fps = target_fps
        self._threshold = threshold
        self._resize_width = resize_width
        self._overwrite = overwrite
        self._output_path = output_path
        self._removed_segments = removed_segments
        self._unique_indices = unique_indices
        self._interpolate = interpolate
        self._rife_model = rife_model
        self._video_codec = video_codec
        self._status_label = "Exporting…"

    @Slot()
    def run(self) -> None:
        try:

            def export_progress(current: int, total: int) -> None:
                self.progress.emit(current, max(total, 1), self._status_label)

            def set_status(message: str) -> None:
                self._status_label = message
                self.progress.emit(0, 1, message)

            result = reduce_video_fps(
                self._path,
                self._target_fps,
                overwrite=self._overwrite,
                output_path=self._output_path,
                threshold=self._threshold,
                resize_width=self._resize_width,
                removed_segments=self._removed_segments or None,
                unique_indices=self._unique_indices,
                interpolate=self._interpolate,
                rife_model=self._rife_model,
                video_codec=self._video_codec,
                progress_callback=export_progress,
                status_callback=set_status,
            )
            self.finished.emit(result)
        except Exception as exc:  # noqa: BLE001 — surface to UI
            self.failed.emit(str(exc))


def default_output_path(
    source: Path,
    target_fps: float,
    *,
    interpolate: bool = False,
    video_codec: str = DEFAULT_VIDEO_CODEC,
) -> Path:
    return suggest_output_path(
        source,
        target_fps,
        interpolate=interpolate,
        video_codec=video_codec,
    )


def scan_summary(result: ScanResult) -> str:
    removed = len(result.removed_segments)
    if abs(result.estimated_fps - result.average_fps) > 0.5:
        real_part = (
            f"Real {result.estimated_fps:.2f} fps "
            f"(avg {result.average_fps:.2f})"
        )
    else:
        real_part = f"Real {result.estimated_fps:.2f} fps"
    return (
        f"{real_part} · "
        f"container {result.container_fps:.2f} · "
        f"output {result.optimal_fps} · "
        f"{removed} no-motion section{'s' if removed != 1 else ''}"
    )
