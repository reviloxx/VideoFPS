"""Integration tests: scan_video recovers real FPS from synthetic clips."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.synthetic_video import (
    make_hold_pattern_clip,
    make_near_threshold_clip,
    make_static_then_change_clip,
    reencode_h264,
)
from video_fps.analyzer import DEFAULT_THRESHOLD, scan_video


def _assert_fps_close(actual: float, expected: float, *, tol: float = 0.5) -> None:
    assert abs(actual - expected) <= tol, f"estimated_fps={actual:.4f} expected={expected:.4f} tol={tol}"


def _assert_unique_count(actual: int, expected: int, *, slack: int = 0) -> None:
    assert abs(actual - expected) <= slack, f"unique_frames={actual} expected={expected} slack={slack}"


@pytest.mark.parametrize(
    ("container_fps", "real_fps", "change_mode"),
    [
        (30.0, 30.0, "full"),
        (60.0, 30.0, "full"),
        (30.0, 29.0, "full"),
        (60.0, 59.0, "full"),
        (60.0, 30.0, "patch"),
        (30.0, 15.0, "patch"),
    ],
)
def test_scan_recovers_real_fps(
    tmp_path: Path,
    container_fps: float,
    real_fps: float,
    change_mode: str,
) -> None:
    clip = make_hold_pattern_clip(
        tmp_path / f"{int(container_fps)}_{int(real_fps)}_{change_mode}.avi",
        container_fps=container_fps,
        real_fps=real_fps,
        duration_seconds=2.0,
        change_mode=change_mode,
        patch_fraction=0.02,
    )
    result = scan_video(clip.path)

    assert result.container_fps == pytest.approx(container_fps, abs=0.01)
    _assert_unique_count(result.unique_frames, clip.unique_count, slack=1)
    _assert_fps_close(result.estimated_fps, clip.real_fps, tol=0.49)


def test_off_by_one_does_not_collapse_to_container(tmp_path: Path) -> None:
    """29 unique/sec in a 30 container must not round up to container FPS."""
    clip = make_hold_pattern_clip(
        tmp_path / "off_by_one.avi",
        container_fps=30.0,
        real_fps=29.0,
        duration_seconds=2.0,
        change_mode="full",
    )
    result = scan_video(clip.path)
    assert result.estimated_fps < 29.5
    assert abs(result.estimated_fps - 30.0) > 0.5
    _assert_fps_close(result.estimated_fps, clip.real_fps, tol=0.49)


def test_static_hold_then_change(tmp_path: Path) -> None:
    clip = make_static_then_change_clip(
        tmp_path / "static_then_change.avi",
        container_fps=30.0,
        static_frames=45,
    )
    result = scan_video(clip.path)
    assert result.unique_indices == list(clip.unique_indices)
    _assert_fps_close(result.estimated_fps, clip.real_fps, tol=0.49)


def test_near_threshold_large_patch_is_unique(tmp_path: Path) -> None:
    # ~1% of pixels >> DEFAULT_THRESHOLD/1000 (0.2%) after blur.
    clip = make_near_threshold_clip(
        tmp_path / "above_threshold.avi",
        changed_pixel_ratio=0.01,
        pixel_delta=80,
    )
    result = scan_video(clip.path, threshold=DEFAULT_THRESHOLD)
    assert result.unique_frames == 2


def test_near_threshold_tiny_patch_is_duplicate(tmp_path: Path) -> None:
    # Far below 0.2% of pixels.
    clip = make_near_threshold_clip(
        tmp_path / "below_threshold.avi",
        changed_pixel_ratio=0.0001,
        pixel_delta=80,
        width=200,
        height=200,
    )
    result = scan_video(clip.path, threshold=DEFAULT_THRESHOLD)
    assert result.unique_frames == 1


def test_mild_lossy_round_trip_keeps_real_fps(tmp_path: Path) -> None:
    lossless = make_hold_pattern_clip(
        tmp_path / "lossy_src.avi",
        container_fps=60.0,
        real_fps=30.0,
        duration_seconds=2.0,
        change_mode="full",
    )
    lossy_path = reencode_h264(lossless.path, tmp_path / "lossy.mp4", crf=28)
    result = scan_video(lossy_path)
    # Compression can invent tiny diffs; allow a slightly looser unique slack.
    _assert_fps_close(result.estimated_fps, lossless.real_fps, tol=1.0)
    assert abs(result.unique_frames - lossless.unique_count) <= max(2, lossless.unique_count // 10)
