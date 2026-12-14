"""Unit and integration tests for robust windowed content FPS."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.synthetic_video import make_hiccup_clip, make_hold_pattern_clip
from video_fps.analyzer import estimate_content_fps, scan_video


def test_estimate_content_fps_uniform_matches_average() -> None:
    # 2s @ 30fps, every frame unique.
    unique = list(range(60))
    average, robust = estimate_content_fps(
        unique, total_frames=60, container_fps=30.0
    )
    assert average == pytest.approx(30.0)
    assert robust == pytest.approx(30.0, abs=0.5)


def test_estimate_content_fps_ignores_middle_freeze() -> None:
    # 60 unique, 30 held, 60 unique over 150 frames @ 30fps → avg 24, robust ~30.
    unique = list(range(60)) + list(range(90, 150))
    average, robust = estimate_content_fps(
        unique, total_frames=150, container_fps=30.0
    )
    assert average == pytest.approx(24.0)
    assert robust == pytest.approx(30.0, abs=0.5)
    assert robust > average + 2.0


def test_estimate_content_fps_short_clip_falls_back_to_average() -> None:
    unique = list(range(20))
    average, robust = estimate_content_fps(
        unique, total_frames=20, container_fps=30.0
    )
    assert average == pytest.approx(30.0)
    assert robust == pytest.approx(average)


def test_scan_hiccup_uses_robust_not_average(tmp_path: Path) -> None:
    clip = make_hiccup_clip(
        tmp_path / "hiccup.avi",
        container_fps=30.0,
        content_fps=30.0,
        good_seconds=2.0,
        freeze_seconds=1.0,
    )
    result = scan_video(clip.path)

    assert result.average_fps == pytest.approx(clip.real_fps, abs=0.5)
    assert result.average_fps < 26.0
    assert result.estimated_fps == pytest.approx(30.0, abs=0.5)
    assert result.estimated_fps > result.average_fps + 2.0
    assert result.optimal_fps == 30


def test_scan_uniform_still_reports_matching_rates(tmp_path: Path) -> None:
    clip = make_hold_pattern_clip(
        tmp_path / "uniform.avi",
        container_fps=60.0,
        real_fps=30.0,
        duration_seconds=3.0,
        change_mode="full",
    )
    result = scan_video(clip.path)
    assert result.average_fps == pytest.approx(30.0, abs=0.5)
    assert result.estimated_fps == pytest.approx(30.0, abs=0.5)
    assert abs(result.estimated_fps - result.average_fps) < 0.5
