from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


ProgressCallback = Callable[[int, int], None]
PIXEL_CHANGE_THRESHOLD = 4
DEFAULT_THRESHOLD = 2.0
DEFAULT_RESIZE_WIDTH = 512
DEFAULT_MIN_STATIC_SECONDS = 5.0
MOTION_TRIM_PADDING_SECONDS = 0.25
MOTION_TRIM_MIN_KEEP_SECONDS = 0.2
DEFAULT_FPS_WINDOW_SECONDS = 1.0
DEFAULT_FPS_PERCENTILE = 90.0


@dataclass(slots=True)
class AnalysisResult:
    path: Path
    container_fps: float
    estimated_fps: float
    average_fps: float
    duration_seconds: float
    total_frames: int
    unique_frames: int
    duplicate_frames: int
    duplicate_ratio: float
    threshold: float
    resize_width: int


@dataclass(slots=True)
class MotionSegment:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float


@dataclass(slots=True)
class MotionTrimPlan:
    path: Path
    container_fps: float
    total_frames: int
    threshold: float
    resize_width: int
    min_static_seconds: float
    kept_segments: list[MotionSegment]
    removed_segments: list[MotionSegment]
    kept_duration_seconds: float
    removed_duration_seconds: float

    @property
    def removed_segment_count(self) -> int:
        return len(self.removed_segments)


@dataclass(slots=True)
class ScanResult:
    """Combined unique-frame analysis and no-motion trim plan from one decode pass."""

    path: Path
    container_fps: float
    estimated_fps: float
    average_fps: float
    optimal_fps: int
    duration_seconds: float
    total_frames: int
    unique_frames: int
    duplicate_frames: int
    duplicate_ratio: float
    threshold: float
    resize_width: int
    frame_width: int
    frame_height: int
    unique_indices: list[int]
    kept_segments: list[MotionSegment]
    removed_segments: list[MotionSegment]
    kept_duration_seconds: float
    removed_duration_seconds: float
    min_static_seconds: float

    def to_analysis_result(self) -> AnalysisResult:
        return AnalysisResult(
            path=self.path,
            container_fps=self.container_fps,
            estimated_fps=self.estimated_fps,
            average_fps=self.average_fps,
            duration_seconds=self.duration_seconds,
            total_frames=self.total_frames,
            unique_frames=self.unique_frames,
            duplicate_frames=self.duplicate_frames,
            duplicate_ratio=self.duplicate_ratio,
            threshold=self.threshold,
            resize_width=self.resize_width,
        )

    def to_motion_trim_plan(self) -> MotionTrimPlan:
        return MotionTrimPlan(
            path=self.path,
            container_fps=self.container_fps,
            total_frames=self.total_frames,
            threshold=self.threshold,
            resize_width=self.resize_width,
            min_static_seconds=self.min_static_seconds,
            kept_segments=list(self.kept_segments),
            removed_segments=list(self.removed_segments),
            kept_duration_seconds=self.kept_duration_seconds,
            removed_duration_seconds=self.removed_duration_seconds,
        )


# Exact divisors of 60 Hz — clean on typical 60 Hz displays (no 24 fps pulldown).
HZ60_OUTPUT_RATES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60)


def list_output_fps_options(
    estimated_fps: float,
    *,
    interpolate: bool = False,
    max_fps: float = 60.0,
) -> list[int]:
    """Return 60 Hz-friendly output rates for reduce-only or interpolate-up export."""
    cap = 60.0 if max_fps <= 0 else min(60.0, float(max_fps))
    rates = [rate for rate in HZ60_OUTPUT_RATES if rate <= cap + 1e-9]
    if not rates:
        return [1]

    if estimated_fps <= 0:
        return rates if interpolate else [rates[0]]

    # Match the transcoder guard: unique-frame export allows ~15% above estimated.
    reduce_cap = estimated_fps * 1.15

    if interpolate:
        above = [rate for rate in rates if rate > reduce_cap + 1e-9]
        return above if above else [rates[-1]]

    below = [rate for rate in rates if rate <= reduce_cap + 1e-9]
    return below if below else [rates[0]]


def suggest_target_fps(estimated_fps: float, container_fps: float = 0.0) -> int | None:
    """Pick the largest 60 Hz-friendly rate at or below estimated FPS."""
    if estimated_fps <= 0:
        return None

    effective_fps = estimated_fps
    if container_fps > 0:
        effective_fps = min(estimated_fps, container_fps)

    options = list_output_fps_options(effective_fps, interpolate=False, max_fps=60.0)
    return options[-1] if options else 1


def estimate_content_fps(
    unique_indices: list[int],
    *,
    total_frames: int,
    container_fps: float,
    window_seconds: float = DEFAULT_FPS_WINDOW_SECONDS,
    percentile: float = DEFAULT_FPS_PERCENTILE,
) -> tuple[float, float]:
    """Return ``(average_fps, robust_fps)`` from unique-frame indices.

    ``robust_fps`` is a high percentile of per-window rates after dropping
    near-static windows, so a local freeze does not drag the content-rate
    estimate (and output suggestion) down. Falls back to the global average
    when the clip is too short or has no active windows.
    """
    if total_frames <= 0 or container_fps <= 0 or not unique_indices:
        return 0.0, 0.0

    duration_seconds = total_frames / container_fps
    average_fps = len(unique_indices) / duration_seconds
    if average_fps <= 0:
        return 0.0, 0.0

    window_frames = max(1, int(round(container_fps * max(window_seconds, 1e-6))))
    if total_frames < window_frames * 2:
        return average_fps, min(average_fps, container_fps)

    indices = np.asarray(unique_indices, dtype=np.int64)
    window_rates: list[float] = []
    start_frame = 0
    while start_frame < total_frames:
        end_frame = min(total_frames, start_frame + window_frames)
        span = end_frame - start_frame
        # Skip a short trailing stub; it is unreliable as its own window.
        if span < max(1, window_frames // 2) and window_rates:
            break

        left = int(np.searchsorted(indices, start_frame, side="left"))
        right = int(np.searchsorted(indices, end_frame, side="left"))
        unique_count = right - left
        local_fps = unique_count / (span / container_fps)
        # Near-static: ignore freezes / held frames when estimating content rate.
        if unique_count >= 2 and local_fps >= 1.0:
            window_rates.append(local_fps)
        start_frame = end_frame

    if not window_rates:
        return average_fps, min(average_fps, container_fps)

    robust_fps = float(np.percentile(window_rates, percentile))
    robust_fps = min(max(robust_fps, 0.0), container_fps)
    return average_fps, robust_fps


def _prepare_frame(frame: np.ndarray, resize_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width > resize_width:
        scale = resize_width / float(width)
        target_size = (resize_width, max(1, int(height * scale)))
        frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray_frame, (5, 5), 0)


def _frame_difference_score(left: np.ndarray, right: np.ndarray) -> float:
    difference = cv2.absdiff(left, right)

    # Use changed-area ratio rather than whole-frame average difference.
    # This is much less likely to miss real new frames when only part of the
    # image moves and most pixels stay static.
    changed_ratio = float(np.mean(difference > PIXEL_CHANGE_THRESHOLD))
    return changed_ratio * 1000.0


@dataclass(slots=True)
class UniqueFrameSelection:
    path: Path
    container_fps: float
    total_frames: int
    unique_indices: list[int]
    threshold: float
    resize_width: int
    frame_width: int
    frame_height: int

    @property
    def unique_frames(self) -> int:
        return len(self.unique_indices)

    @property
    def duplicate_frames(self) -> int:
        return max(self.total_frames - self.unique_frames, 0)

    @property
    def duration_seconds(self) -> float:
        if self.container_fps <= 0:
            return 0.0
        return self.total_frames / self.container_fps

    @property
    def average_fps(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return self.unique_frames / self.duration_seconds

    @property
    def estimated_fps(self) -> float:
        """Robust content FPS (windowed percentile); falls back to average."""
        _, robust_fps = estimate_content_fps(
            self.unique_indices,
            total_frames=self.total_frames,
            container_fps=self.container_fps,
        )
        return robust_fps

    @property
    def duplicate_ratio(self) -> float:
        if self.total_frames <= 0:
            return 0.0
        return self.duplicate_frames / self.total_frames


def scan_video(
    video_path: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    resize_width: int = DEFAULT_RESIZE_WIDTH,
    min_static_seconds: float = DEFAULT_MIN_STATIC_SECONDS,
    progress_callback: ProgressCallback | None = None,
) -> ScanResult:
    """One decode pass: unique-frame FPS estimate plus no-motion removable segments."""
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    if min_static_seconds < 0:
        raise ValueError("Minimum static duration must be zero or greater.")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {path}")

    try:
        container_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("The selected video contains no readable frames.")

        if frame_width <= 0 or frame_height <= 0:
            frame_height, frame_width = frame.shape[:2]

        previous_frame = _prepare_frame(frame, resize_width)
        unique_indices = [0]
        motion_frame_indices: list[int] = []
        processed_frames = 1

        if progress_callback is not None:
            progress_callback(processed_frames, total_frames)

        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            current_frame = _prepare_frame(frame, resize_width)
            score = _frame_difference_score(previous_frame, current_frame)

            if score >= threshold:
                unique_indices.append(processed_frames)
                motion_frame_indices.append(processed_frames)

            previous_frame = current_frame
            processed_frames += 1

            if progress_callback is not None and (
                processed_frames == total_frames or processed_frames % 10 == 0
            ):
                progress_callback(processed_frames, total_frames)

        processed_frames = max(processed_frames, 1)
        if container_fps > 0:
            min_static_frames = max(1, int(round(container_fps * min_static_seconds)))
            trim_padding_frames = max(1, int(round(container_fps * MOTION_TRIM_PADDING_SECONDS)))
            duration_seconds = processed_frames / container_fps
        else:
            min_static_frames = max(1, int(round(24.0 * min_static_seconds)))
            trim_padding_frames = max(1, int(round(24.0 * MOTION_TRIM_PADDING_SECONDS)))
            duration_seconds = 0.0

        removable_ranges = _build_removable_ranges(
            processed_frames=processed_frames,
            motion_frame_indices=motion_frame_indices,
            padding_frames=trim_padding_frames,
            min_static_frames=min_static_frames,
        )
        kept_segments, removed_segments = _segments_from_removable_ranges(
            removable_ranges=removable_ranges,
            processed_frames=processed_frames,
            container_fps=container_fps,
        )

        unique_frames = len(unique_indices)
        duplicate_frames = max(processed_frames - unique_frames, 0)
        average_fps, estimated_fps = estimate_content_fps(
            unique_indices,
            total_frames=processed_frames,
            container_fps=container_fps,
        )
        optimal = suggest_target_fps(estimated_fps, container_fps) or 1

        return ScanResult(
            path=path,
            container_fps=container_fps,
            estimated_fps=estimated_fps,
            average_fps=average_fps,
            optimal_fps=optimal,
            duration_seconds=duration_seconds,
            total_frames=processed_frames,
            unique_frames=unique_frames,
            duplicate_frames=duplicate_frames,
            duplicate_ratio=(duplicate_frames / processed_frames) if processed_frames else 0.0,
            threshold=threshold,
            resize_width=resize_width,
            frame_width=frame_width,
            frame_height=frame_height,
            unique_indices=unique_indices,
            kept_segments=kept_segments,
            removed_segments=removed_segments,
            kept_duration_seconds=sum(s.end_time - s.start_time for s in kept_segments),
            removed_duration_seconds=sum(s.end_time - s.start_time for s in removed_segments),
            min_static_seconds=min_static_seconds,
        )
    finally:
        capture.release()


def select_unique_frames(
    video_path: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    resize_width: int = DEFAULT_RESIZE_WIDTH,
    progress_callback: ProgressCallback | None = None,
) -> UniqueFrameSelection:
    """Return 0-based indices of visually unique frames using the analysis heuristic."""
    scan = scan_video(
        video_path,
        threshold=threshold,
        resize_width=resize_width,
        progress_callback=progress_callback,
    )
    return UniqueFrameSelection(
        path=scan.path,
        container_fps=scan.container_fps,
        total_frames=scan.total_frames,
        unique_indices=scan.unique_indices,
        threshold=scan.threshold,
        resize_width=scan.resize_width,
        frame_width=scan.frame_width,
        frame_height=scan.frame_height,
    )


def subsample_unique_indices(unique_indices: list[int], keep_count: int) -> list[int]:
    """Evenly subsample unique frame indices down to keep_count entries."""
    if keep_count <= 0:
        raise ValueError("keep_count must be greater than zero.")
    if keep_count >= len(unique_indices):
        return list(unique_indices)
    if keep_count == 1:
        return [unique_indices[0]]

    positions = np.linspace(0, len(unique_indices) - 1, num=keep_count)
    selected = [unique_indices[int(round(position))] for position in positions]
    # linspace rounding can repeat an index; keep order and uniqueness.
    deduped: list[int] = []
    seen: set[int] = set()
    for index in selected:
        if index in seen:
            continue
        seen.add(index)
        deduped.append(index)

    if len(deduped) < keep_count:
        for index in unique_indices:
            if index in seen:
                continue
            seen.add(index)
            deduped.append(index)
            if len(deduped) >= keep_count:
                break
        deduped.sort()

    return deduped[:keep_count]


def analyze_video(
    video_path: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    resize_width: int = DEFAULT_RESIZE_WIDTH,
    progress_callback: ProgressCallback | None = None,
) -> AnalysisResult:
    return scan_video(
        video_path,
        threshold=threshold,
        resize_width=resize_width,
        progress_callback=progress_callback,
    ).to_analysis_result()


def build_motion_trim_plan(
    video_path: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    resize_width: int = DEFAULT_RESIZE_WIDTH,
    min_static_seconds: float = DEFAULT_MIN_STATIC_SECONDS,
    progress_callback: ProgressCallback | None = None,
) -> MotionTrimPlan:
    return scan_video(
        video_path,
        threshold=threshold,
        resize_width=resize_width,
        min_static_seconds=min_static_seconds,
        progress_callback=progress_callback,
    ).to_motion_trim_plan()


def kept_segments_after_removals(
    *,
    total_frames: int,
    container_fps: float,
    removed_segments: list[MotionSegment],
) -> list[MotionSegment]:
    """Invert selected removals into the kept timeline segments for export."""
    removable_ranges = [
        (segment.start_frame, segment.end_frame) for segment in removed_segments
    ]
    removable_ranges = _merge_frame_ranges(sorted(removable_ranges))
    kept_segments, _ = _segments_from_removable_ranges(
        removable_ranges=removable_ranges,
        processed_frames=total_frames,
        container_fps=container_fps,
    )
    return kept_segments


def _frame_to_time(frame_index: int, fps: float) -> float:
    if fps <= 0:
        return float(frame_index)

    return frame_index / fps


def _segments_from_removable_ranges(
    *,
    removable_ranges: list[tuple[int, int]],
    processed_frames: int,
    container_fps: float,
) -> tuple[list[MotionSegment], list[MotionSegment]]:
    kept_segments: list[MotionSegment] = []
    removed_segments: list[MotionSegment] = []
    cursor = 0

    for start_frame, end_frame in removable_ranges:
        if start_frame > cursor:
            kept_segments.append(
                MotionSegment(
                    start_frame=cursor,
                    end_frame=start_frame,
                    start_time=_frame_to_time(cursor, container_fps),
                    end_time=_frame_to_time(start_frame, container_fps),
                )
            )
        removed_segments.append(
            MotionSegment(
                start_frame=start_frame,
                end_frame=end_frame,
                start_time=_frame_to_time(start_frame, container_fps),
                end_time=_frame_to_time(end_frame, container_fps),
            )
        )
        cursor = max(cursor, end_frame)

    if cursor < processed_frames:
        kept_segments.append(
            MotionSegment(
                start_frame=cursor,
                end_frame=processed_frames,
                start_time=_frame_to_time(cursor, container_fps),
                end_time=_frame_to_time(processed_frames, container_fps),
            )
        )

    return kept_segments, removed_segments


def _build_removable_ranges(
    *,
    processed_frames: int,
    motion_frame_indices: list[int],
    padding_frames: int,
    min_static_frames: int,
) -> list[tuple[int, int]]:
    if processed_frames <= 0:
        return []

    if not motion_frame_indices:
        return [(0, processed_frames)] if processed_frames >= min_static_frames else []

    keep_delta = np.zeros(processed_frames + 1, dtype=np.int32)
    for frame_index in motion_frame_indices:
        start_frame = max(0, frame_index - padding_frames)
        end_frame = min(processed_frames, frame_index + padding_frames + 1)
        keep_delta[start_frame] += 1
        keep_delta[end_frame] -= 1

    keep_mask = np.cumsum(keep_delta[:-1]) > 0
    min_keep_frames = max(1, int(round(min_static_frames * (MOTION_TRIM_MIN_KEEP_SECONDS / max(DEFAULT_MIN_STATIC_SECONDS, 0.1)))))
    keep_mask = _suppress_short_keep_runs(keep_mask, min_keep_frames)

    removable_ranges: list[tuple[int, int]] = []
    frame_index = 0
    while frame_index < processed_frames:
        if keep_mask[frame_index]:
            frame_index += 1
            continue

        start_frame = frame_index
        while frame_index < processed_frames and not keep_mask[frame_index]:
            frame_index += 1

        if frame_index - start_frame >= min_static_frames:
            removable_ranges.append((start_frame, frame_index))

    return removable_ranges


def _suppress_short_keep_runs(keep_mask: np.ndarray, min_keep_frames: int) -> np.ndarray:
    if min_keep_frames <= 1 or keep_mask.size == 0:
        return keep_mask

    filtered_mask = keep_mask.copy()
    frame_index = 0
    while frame_index < filtered_mask.size:
        if not filtered_mask[frame_index]:
            frame_index += 1
            continue

        start_frame = frame_index
        while frame_index < filtered_mask.size and filtered_mask[frame_index]:
            frame_index += 1

        if frame_index - start_frame < min_keep_frames:
            filtered_mask[start_frame:frame_index] = False

    return filtered_mask


def _merge_frame_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []

    merged_ranges = [ranges[0]]
    for start_frame, end_frame in ranges[1:]:
        previous_start, previous_end = merged_ranges[-1]
        if start_frame <= previous_end:
            merged_ranges[-1] = (previous_start, max(previous_end, end_frame))
            continue

        merged_ranges.append((start_frame, end_frame))

    return merged_ranges