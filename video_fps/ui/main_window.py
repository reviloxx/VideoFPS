from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QThread, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from video_fps.analyzer import (
    DEFAULT_MIN_STATIC_SECONDS,
    DEFAULT_RESIZE_WIDTH,
    DEFAULT_THRESHOLD,
    MotionSegment,
    ScanResult,
    kept_segments_after_removals,
    list_output_fps_options,
)
from video_fps.rife.weights import DEFAULT_RIFE_MODEL, RIFE_MODELS
from video_fps.transcoder import DEFAULT_VIDEO_CODEC, VIDEO_CODEC_CHOICES
from video_fps.ui.compare_player import ComparePlayer
from video_fps.ui.player import VideoPlayer
from video_fps.ui.timeline import TimelineWidget
from video_fps.ui.workers import ExportWorker, ScanWorker, default_output_path, scan_summary


DEFAULT_VIDEO_DIRECTORY = Path.home() / "Videos"


def _probe_nvidia_label() -> str:
    """Lightweight GPU hint for Advanced settings (no torch import in the GUI)."""
    if not Path("/dev/nvidia0").exists():
        return "CPU (no NVIDIA device detected)"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return "CUDA available (NVIDIA device present)"
    try:
        completed = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "CUDA available (NVIDIA device present)"
    name = (completed.stdout or "").strip().splitlines()
    if completed.returncode == 0 and name:
        return f"CUDA · {name[0].strip()} (FP16)"
    return "CUDA available (NVIDIA device present)"
VIDEO_FILTER = "Video files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All files (*)"


class MainWindow(QMainWindow):
    def __init__(self, initial_path: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Video FPS Analyzer")
        self.setWindowRole("VideoFPSAnalyzer")
        self.setMinimumSize(1100, 720)
        self.resize(1280, 860)

        self._source_path: Path | None = None
        self._result_path: Path | None = None
        self._compare_kept_segments: list[MotionSegment] = []
        self._pending_compare = False
        self._scan: ScanResult | None = None
        self._scan_thread: QThread | None = None
        self._scan_worker: ScanWorker | None = None
        self._export_thread: QThread | None = None
        self._export_worker: ExportWorker | None = None

        self._build_ui()
        self._build_menu()
        self._apply_style()

        if initial_path:
            self.open_path(Path(initial_path))

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        self._player_stack = QStackedWidget()
        self._player = VideoPlayer()
        self._player.position_changed.connect(self._on_player_position)
        self._player.duration_changed.connect(self._on_player_duration)
        self._compare = ComparePlayer()
        self._compare.position_changed.connect(self._on_player_position)
        self._compare.duration_changed.connect(self._on_player_duration)
        self._compare.exit_requested.connect(self._exit_compare)
        self._player_stack.addWidget(self._player)
        self._player_stack.addWidget(self._compare)
        self._player_stack.setCurrentWidget(self._player)
        splitter.addWidget(self._player_stack)

        timeline_panel = QFrame()
        timeline_panel.setObjectName("timelinePanel")
        timeline_layout = QVBoxLayout(timeline_panel)
        timeline_layout.setContentsMargins(12, 10, 12, 10)
        timeline_layout.setSpacing(8)

        timeline_header = QHBoxLayout()
        timeline_title = QLabel("Timeline")
        timeline_title.setObjectName("sectionTitle")
        self._cut_hint = QLabel("")
        self._cut_hint.setObjectName("hintLabel")

        self._select_all_button = QToolButton()
        self._select_all_button.setText("Select all cuts")
        self._select_all_button.setEnabled(False)
        self._select_all_button.clicked.connect(lambda: self._timeline.select_all_cuts(True))

        self._clear_cuts_button = QToolButton()
        self._clear_cuts_button.setText("Keep all")
        self._clear_cuts_button.setEnabled(False)
        self._clear_cuts_button.clicked.connect(lambda: self._timeline.select_all_cuts(False))

        timeline_header.addWidget(timeline_title)
        timeline_header.addWidget(self._cut_hint, stretch=1)
        timeline_header.addWidget(self._select_all_button)
        timeline_header.addWidget(self._clear_cuts_button)
        timeline_layout.addLayout(timeline_header)

        self._timeline = TimelineWidget()
        self._timeline.position_seeked.connect(self._on_timeline_seek)
        self._timeline.candidates_changed.connect(self._on_candidates_changed)
        timeline_layout.addWidget(self._timeline)

        splitter.addWidget(timeline_panel)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        outer.addWidget(splitter, stretch=1)

        export_bar = QFrame()
        export_bar.setObjectName("exportBar")
        export_row = QHBoxLayout(export_bar)
        export_row.setContentsMargins(12, 10, 12, 10)
        export_row.setSpacing(12)

        output_label = QLabel("Output FPS")
        output_label.setObjectName("sectionTitle")
        self._output_fps_combo = QComboBox()
        self._output_fps_combo.setMinimumWidth(100)
        self._output_fps_combo.setEnabled(False)
        self._output_fps_combo.currentIndexChanged.connect(self._on_output_fps_changed)

        self._interpolate_check = QCheckBox("Increase with interpolation")
        self._interpolate_check.setChecked(False)
        self._interpolate_check.setEnabled(False)
        self._interpolate_check.toggled.connect(self._on_interpolate_toggled)

        self._open_button = QPushButton("Open…")
        self._open_button.setObjectName("secondaryButton")
        self._open_button.clicked.connect(self.browse_open)

        self._export_button = QPushButton("Export")
        self._export_button.setObjectName("accentButton")
        self._export_button.setEnabled(False)
        self._export_button.clicked.connect(self.start_export)

        export_row.addWidget(output_label)
        export_row.addWidget(self._output_fps_combo)
        export_row.addWidget(self._interpolate_check)
        export_row.addStretch(1)
        export_row.addWidget(self._open_button)
        export_row.addWidget(self._export_button)
        outer.addWidget(export_bar)

        # Advanced drawer
        self._advanced_toggle = QToolButton()
        self._advanced_toggle.setText("Advanced settings")
        self._advanced_toggle.setCheckable(True)
        self._advanced_toggle.setObjectName("advancedToggle")
        self._advanced_toggle.toggled.connect(self._toggle_advanced)
        outer.addWidget(self._advanced_toggle)

        self._advanced_panel = QFrame()
        self._advanced_panel.setObjectName("advancedPanel")
        self._advanced_panel.setVisible(False)
        form = QFormLayout(self._advanced_panel)
        form.setContentsMargins(12, 10, 12, 10)
        form.setSpacing(8)

        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(0.05, 50.0)
        self._threshold_spin.setSingleStep(0.1)
        self._threshold_spin.setDecimals(2)
        self._threshold_spin.setValue(DEFAULT_THRESHOLD)

        self._width_spin = QSpinBox()
        self._width_spin.setRange(64, 1920)
        self._width_spin.setSingleStep(32)
        self._width_spin.setValue(DEFAULT_RESIZE_WIDTH)

        self._min_static_spin = QDoubleSpinBox()
        self._min_static_spin.setRange(0.1, 60.0)
        self._min_static_spin.setSingleStep(0.05)
        self._min_static_spin.setDecimals(2)
        self._min_static_spin.setValue(DEFAULT_MIN_STATIC_SECONDS)
        self._min_static_spin.setSuffix(" s")

        self._rife_model_combo = QComboBox()
        for version in sorted(RIFE_MODELS.keys()):
            label = f"{version}" + (" (recommended)" if version == DEFAULT_RIFE_MODEL else "")
            self._rife_model_combo.addItem(label, version)
        default_index = self._rife_model_combo.findData(DEFAULT_RIFE_MODEL)
        if default_index >= 0:
            self._rife_model_combo.setCurrentIndex(default_index)

        self._video_codec_combo = QComboBox()
        for codec_id, label in VIDEO_CODEC_CHOICES:
            self._video_codec_combo.addItem(label, codec_id)
        codec_index = self._video_codec_combo.findData(DEFAULT_VIDEO_CODEC)
        if codec_index >= 0:
            self._video_codec_combo.setCurrentIndex(codec_index)

        self._compute_device_label = QLabel(_probe_nvidia_label())
        self._compute_device_label.setWordWrap(True)

        self._overwrite_check = QCheckBox("Overwrite original file")
        self._rescan_button = QPushButton("Re-scan")
        self._rescan_button.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )
        self._rescan_button.clicked.connect(self._rescan_with_advanced)

        form.addRow("Difference threshold", self._threshold_spin)
        form.addRow("Comparison width", self._width_spin)
        form.addRow("Min still duration", self._min_static_spin)
        form.addRow("Video codec", self._video_codec_combo)
        form.addRow("RIFE model", self._rife_model_combo)
        form.addRow("RIFE compute", self._compute_device_label)
        form.addRow("", self._overwrite_check)
        rescan_row = QHBoxLayout()
        rescan_row.setContentsMargins(0, 0, 0, 0)
        rescan_row.addWidget(self._rescan_button)
        rescan_row.addStretch(1)
        form.addRow("", rescan_row)
        outer.addWidget(self._advanced_panel)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        self._status = QLabel("")
        self._status.setObjectName("statusLabel")
        footer.addWidget(self._progress, stretch=1)
        footer.addWidget(self._status, stretch=2)
        outer.addLayout(footer)

    def _build_menu(self) -> None:
        open_action = QAction("Open…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.browse_open)

        export_action = QAction("Export", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self.start_export)

        play_action = QAction("Play / Pause", self)
        play_action.setShortcut(QKeySequence(Qt.Key.Key_Space))
        play_action.triggered.connect(self._toggle_active_playback)

        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(open_action)
        file_menu.addAction(export_action)

        edit_menu = self.menuBar().addMenu("&Edit")
        edit_menu.addAction(play_action)

    def _toggle_advanced(self, checked: bool) -> None:
        self._advanced_panel.setVisible(checked)
        self._advanced_toggle.setText(
            "Hide advanced settings" if checked else "Advanced settings"
        )

    def _set_progress_visible(self, busy: bool) -> None:
        self._progress.setVisible(busy)
        if not busy:
            self._progress.setRange(0, 100)
            self._progress.setValue(0)

    def _selected_output_fps(self) -> int:
        data = self._output_fps_combo.currentData()
        if data is None:
            return 1
        return int(data)

    def _refresh_output_fps_options(self, *, prefer: int | None = None) -> None:
        real_fps = self._scan.estimated_fps if self._scan is not None else 0.0
        up_options = list_output_fps_options(real_fps, interpolate=True, max_fps=60.0)
        reduce_options = list_output_fps_options(real_fps, interpolate=False, max_fps=60.0)
        # True when at least one rate requires RIFE (strictly above reduce headroom).
        can_interpolate = any(rate > real_fps * 1.15 + 1e-9 for rate in up_options)

        if not can_interpolate and self._interpolate_check.isChecked():
            self._interpolate_check.blockSignals(True)
            self._interpolate_check.setChecked(False)
            self._interpolate_check.blockSignals(False)

        self._interpolate_check.setEnabled(self._scan is not None and can_interpolate)

        interpolate = self._interpolate_check.isChecked()
        options = up_options if interpolate else reduce_options
        if prefer is None:
            prefer = self._selected_output_fps() if self._output_fps_combo.count() else None

        self._output_fps_combo.blockSignals(True)
        self._output_fps_combo.clear()
        for rate in options:
            self._output_fps_combo.addItem(f"{rate} fps", rate)

        if prefer is not None and prefer in options:
            self._output_fps_combo.setCurrentIndex(options.index(prefer))
        elif options:
            # Reduce: largest below real. Interpolate: smallest step up.
            self._output_fps_combo.setCurrentIndex(
                0 if interpolate else len(options) - 1
            )
        self._output_fps_combo.blockSignals(False)
        self._sync_timeline_output_fps()

    def _sync_timeline_output_fps(self) -> None:
        if self._scan is None:
            return
        self._timeline.set_fps_metrics(
            container_fps=self._scan.container_fps,
            real_fps=self._scan.estimated_fps,
            output_fps=self._selected_output_fps(),
        )

    @Slot(bool)
    def _on_interpolate_toggled(self, checked: bool) -> None:
        self._refresh_output_fps_options(prefer=None)

    @Slot(int)
    def _on_output_fps_changed(self, _index: int) -> None:
        self._sync_timeline_output_fps()

    @Slot()
    def browse_open(self) -> None:
        start_dir = str(DEFAULT_VIDEO_DIRECTORY if DEFAULT_VIDEO_DIRECTORY.exists() else Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Open video", start_dir, VIDEO_FILTER)
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> None:
        path = path.expanduser().resolve()
        if not path.exists():
            QMessageBox.critical(self, "Missing file", f"Video file not found:\n{path}")
            return

        self._cancel_scan()
        self._exit_compare()
        self._source_path = path
        self._scan = None
        self._threshold_spin.setValue(DEFAULT_THRESHOLD)
        self._width_spin.setValue(DEFAULT_RESIZE_WIDTH)
        self._export_button.setEnabled(False)
        self._output_fps_combo.setEnabled(False)
        self._interpolate_check.setEnabled(False)
        self._interpolate_check.setChecked(False)
        self._timeline.clear_candidates()
        self._timeline.clear_fps_metrics()
        self._timeline.set_scanning(True)
        self._cut_hint.setText("")
        self._select_all_button.setEnabled(False)
        self._clear_cuts_button.setEnabled(False)

        # Instant open: probe metadata + start playback immediately.
        meta = self._probe_meta(path)
        self._player.load(path)
        if meta["duration"] > 0:
            self._timeline.set_duration(meta["duration"])
        if meta["container_fps"] > 0:
            self._timeline.set_fps_metrics(
                container_fps=meta["container_fps"],
                real_fps=0.0,
                output_fps=0,
            )
        self._player.set_meta(
            f"{path.name}  ·  {meta['width']}×{meta['height']}  ·  "
            f"{meta['container_fps']:.2f} container fps"
        )
        self._status.setText("Scanning…")
        self._set_progress_visible(True)
        self._progress.setRange(0, 0)

        self._start_scan(
            threshold=self._threshold_spin.value(),
            resize_width=self._width_spin.value(),
            min_static_seconds=self._min_static_spin.value(),
        )

    def _probe_meta(self, path: Path) -> dict:
        capture = cv2.VideoCapture(str(path))
        meta = {
            "width": 0,
            "height": 0,
            "container_fps": 0.0,
            "duration": 0.0,
            "frames": 0,
        }
        if not capture.isOpened():
            return meta
        try:
            meta["width"] = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            meta["height"] = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            meta["container_fps"] = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            meta["frames"] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if meta["container_fps"] > 0 and meta["frames"] > 0:
                meta["duration"] = meta["frames"] / meta["container_fps"]
        finally:
            capture.release()
        return meta

    def _start_scan(
        self,
        *,
        threshold: float,
        resize_width: int,
        min_static_seconds: float,
    ) -> None:
        if self._source_path is None:
            return

        self._cancel_scan()
        self._timeline.set_scanning(True)
        self._set_progress_visible(True)
        self._progress.setRange(0, 0)

        thread = QThread(self)
        worker = ScanWorker(
            self._source_path,
            threshold=threshold,
            resize_width=resize_width,
            min_static_seconds=min_static_seconds,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_scan_progress)
        worker.finished.connect(self._on_scan_finished)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_scan_thread)

        self._scan_thread = thread
        self._scan_worker = worker
        thread.start()

    def _cancel_scan(self) -> None:
        if self._scan_worker is not None:
            self._scan_worker.cancel()
        if self._scan_thread is not None and self._scan_thread.isRunning():
            self._scan_thread.quit()
            self._scan_thread.wait(1500)
        self._scan_thread = None
        self._scan_worker = None

    @Slot()
    def _clear_scan_thread(self) -> None:
        self._scan_thread = None
        self._scan_worker = None

    @Slot(int, int, str)
    def _on_scan_progress(self, current: int, total: int, label: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(current)
        self._status.setText(label)

    @Slot(object)
    def _on_scan_finished(self, result: object) -> None:
        assert isinstance(result, ScanResult)
        self._scan = result
        self._timeline.set_scanning(False)
        self._set_progress_visible(False)

        self._threshold_spin.setValue(result.threshold)
        self._width_spin.setValue(result.resize_width)

        if result.duration_seconds > 0:
            self._timeline.set_duration(result.duration_seconds)

        self._output_fps_combo.setEnabled(True)
        self._interpolate_check.setEnabled(True)
        self._refresh_output_fps_options(prefer=result.optimal_fps)
        self._timeline.set_candidates(result.removed_segments, selected=True)

        has_cuts = bool(result.removed_segments)
        self._select_all_button.setEnabled(has_cuts)
        self._clear_cuts_button.setEnabled(has_cuts)
        self._export_button.setEnabled(True)

        if self._source_path is not None:
            self._player.set_meta(
                f"{self._source_path.name}  ·  "
                f"{result.frame_width}×{result.frame_height}  ·  "
                f"{scan_summary(result)}"
            )
        self._on_candidates_changed()
        self._status.setText("Ready")

    @Slot(str)
    def _on_scan_failed(self, message: str) -> None:
        self._timeline.set_scanning(False)
        self._set_progress_visible(False)
        self._status.setText("Scan failed")
        QMessageBox.critical(self, "Scan failed", message)

    @Slot()
    def _rescan_with_advanced(self) -> None:
        if self._source_path is None:
            return
        self._export_button.setEnabled(False)
        self._output_fps_combo.setEnabled(False)
        self._interpolate_check.setEnabled(False)
        self._timeline.clear_candidates()
        self._cut_hint.setText("")
        self._status.setText("Scanning…")
        self._start_scan(
            threshold=self._threshold_spin.value(),
            resize_width=self._width_spin.value(),
            min_static_seconds=self._min_static_spin.value(),
        )

    @Slot()
    def _on_candidates_changed(self) -> None:
        total = self._timeline.candidate_count()
        selected = self._timeline.selected_count()
        if total == 0:
            self._cut_hint.setText("")
        else:
            self._cut_hint.setText(f"{selected}/{total} cuts")

    def _active_player(self) -> VideoPlayer | ComparePlayer:
        if self._player_stack.currentWidget() is self._compare:
            return self._compare
        return self._player

    @Slot()
    def _toggle_active_playback(self) -> None:
        self._active_player().toggle_playback()

    @Slot()
    def _exit_compare(self) -> None:
        if self._player_stack.currentWidget() is self._compare:
            self._compare.stop()
            self._player_stack.setCurrentWidget(self._player)
        self._result_path = None
        self._compare_kept_segments = []
        self._pending_compare = False

    def _enter_compare(self, result: Path) -> None:
        if self._source_path is None:
            return
        position = self._player.current_seconds()
        self._player.pause()
        self._result_path = result
        self._compare.load(
            self._source_path,
            result,
            self._compare_kept_segments or None,
        )
        self._player_stack.setCurrentWidget(self._compare)
        if position > 0:
            self._compare.seek_seconds(position)
        self._status.setText(f"Comparing · {result.name}")

    @Slot(float)
    def _on_player_position(self, seconds: float) -> None:
        self._timeline.set_position(seconds)

    @Slot(float)
    def _on_player_duration(self, seconds: float) -> None:
        if seconds > 0:
            self._timeline.set_duration(seconds)

    @Slot(float)
    def _on_timeline_seek(self, seconds: float) -> None:
        self._active_player().seek_seconds(seconds)

    @Slot()
    def start_export(self) -> None:
        if self._source_path is None or self._scan is None:
            QMessageBox.information(self, "Export", "Wait for the scan to finish.")
            return

        if self._export_thread is not None and self._export_thread.isRunning():
            QMessageBox.information(self, "Export", "Export already running.")
            return

        target_fps = float(self._selected_output_fps())
        overwrite = self._overwrite_check.isChecked()
        removed = self._timeline.selected_removals()
        interpolate = self._interpolate_check.isChecked()
        rife_model = str(self._rife_model_combo.currentData() or DEFAULT_RIFE_MODEL)
        video_codec = str(self._video_codec_combo.currentData() or DEFAULT_VIDEO_CODEC)

        output_path: Path | None = None
        if overwrite:
            answer = QMessageBox.question(
                self,
                "Overwrite original?",
                f"Replace the original file?\n{self._source_path}",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        else:
            suggested = default_output_path(
                self._source_path,
                target_fps,
                interpolate=interpolate,
                video_codec=video_codec,
            )
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Export video",
                str(suggested),
                "MP4 video (*.mp4);;Matroska (*.mkv);;QuickTime (*.mov);;All files (*)",
            )
            if not chosen:
                return
            output_path = Path(chosen)

        if removed:
            self._compare_kept_segments = kept_segments_after_removals(
                total_frames=self._scan.total_frames,
                container_fps=self._scan.container_fps,
                removed_segments=removed,
            )
        else:
            self._compare_kept_segments = []
        self._pending_compare = not overwrite

        self._export_button.setEnabled(False)
        self._set_progress_visible(True)
        self._progress.setRange(0, 0)
        self._status.setText("Exporting…")

        thread = QThread(self)
        worker = ExportWorker(
            self._source_path,
            target_fps=target_fps,
            threshold=self._scan.threshold,
            resize_width=self._scan.resize_width,
            overwrite=overwrite,
            output_path=output_path,
            removed_segments=removed,
            unique_indices=self._scan.unique_indices,
            interpolate=interpolate,
            rife_model=rife_model,
            video_codec=video_codec,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_export_progress)
        worker.finished.connect(self._on_export_finished)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_export_thread)

        self._export_thread = thread
        self._export_worker = worker
        thread.start()

    @Slot()
    def _clear_export_thread(self) -> None:
        self._export_thread = None
        self._export_worker = None

    @Slot(int, int, str)
    def _on_export_progress(self, current: int, total: int, label: str) -> None:
        if total > 1:
            self._progress.setRange(0, total)
            self._progress.setValue(current)
        self._status.setText(label)

    @Slot(object)
    def _on_export_finished(self, result: object) -> None:
        path = Path(str(result)).expanduser().resolve()
        self._set_progress_visible(False)
        self._export_button.setEnabled(True)

        source = self._source_path.resolve() if self._source_path else None
        can_compare = (
            self._pending_compare
            and source is not None
            and path.exists()
            and path != source
        )
        self._pending_compare = False

        if can_compare:
            self._enter_compare(path)
            return

        self._status.setText(f"Saved {path.name}")
        QMessageBox.information(self, "Export complete", f"Saved:\n{path}")

    @Slot(str)
    def _on_export_failed(self, message: str) -> None:
        self._pending_compare = False
        self._compare_kept_segments = []
        self._set_progress_visible(False)
        self._export_button.setEnabled(self._scan is not None)
        self._status.setText("Export failed")
        QMessageBox.critical(self, "Export failed", message)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cancel_scan()
        if self._export_thread is not None and self._export_thread.isRunning():
            self._export_thread.quit()
            self._export_thread.wait(2000)
        self._player.stop()
        self._compare.stop()
        super().closeEvent(event)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0f1318;
                color: #d7dee7;
                font-family: "IBM Plex Sans", "Segoe UI", "Noto Sans", sans-serif;
                font-size: 13px;
            }
            QMenuBar {
                background-color: #0f1318;
                color: #d7dee7;
                border-bottom: 1px solid #222a34;
            }
            QMenuBar::item:selected { background: #1c2430; }
            QMenu {
                background-color: #161c24;
                border: 1px solid #2a3442;
            }
            QMenu::item:selected { background: #243041; }
            #sectionTitle {
                font-size: 12px;
                font-weight: 600;
                letter-spacing: 0.8px;
                text-transform: uppercase;
                color: #9aa6b5;
            }
            #hintLabel, #statusLabel, #metaLabel, #timeLabel {
                color: #8b97a6;
            }
            #comparePaneLabel {
                font-size: 12px;
                font-weight: 600;
                letter-spacing: 0.6px;
                text-transform: uppercase;
                color: #9aa6b5;
            }
            #timelinePanel, #advancedPanel, #exportBar {
                background-color: #141a22;
                border: 1px solid #243041;
                border-radius: 10px;
            }
            QPushButton {
                background-color: #1d2631;
                border: 1px solid #324053;
                border-radius: 8px;
                padding: 8px 14px;
                color: #e8eef5;
            }
            QPushButton:hover { background-color: #253141; }
            QPushButton:disabled {
                color: #667384;
                border-color: #2a3340;
                background-color: #171d26;
            }
            #accentButton {
                background-color: #d98b4c;
                border: 1px solid #d98b4c;
                color: #1a120c;
                font-weight: 600;
                min-width: 96px;
            }
            #accentButton:hover { background-color: #e49a5d; }
            #accentButton:disabled {
                background-color: #4a3a2c;
                border-color: #4a3a2c;
                color: #9a8774;
            }
            #secondaryButton { min-width: 88px; }
            #playButton {
                background-color: #243041;
                font-weight: 600;
            }
            QToolButton {
                background: transparent;
                border: 1px solid #324053;
                border-radius: 6px;
                padding: 4px 10px;
                color: #c5ced8;
            }
            QToolButton:hover { background: #1d2631; }
            QToolButton:disabled { color: #5c6878; border-color: #2a3340; }
            #advancedToggle {
                border: none;
                color: #8b97a6;
                text-align: left;
                padding: 2px 0;
            }
            QProgressBar {
                background-color: #1a222c;
                border: none;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #5ec4a8;
                border-radius: 3px;
            }
            QDoubleSpinBox, QSpinBox {
                background-color: #10161e;
                border: 1px solid #324053;
                border-radius: 6px;
                padding: 4px 8px;
                color: #e8eef5;
            }
            QCheckBox { spacing: 8px; }
            QSplitter::handle {
                background: #222a34;
                height: 2px;
                margin: 4px 0;
            }
            """
        )
