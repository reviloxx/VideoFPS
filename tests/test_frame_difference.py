"""Unit tests for frame-difference scoring and unique-index subsampling."""

from __future__ import annotations

import numpy as np
import pytest

from video_fps.analyzer import (
    DEFAULT_THRESHOLD,
    PIXEL_CHANGE_THRESHOLD,
    _frame_difference_score,
    _prepare_frame,
    subsample_unique_indices,
)


def _gray_pair(left: np.ndarray, right: np.ndarray, resize_width: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """BGR solid/patch frames → prepared grayscale for scoring."""
    return _prepare_frame(left, resize_width), _prepare_frame(right, resize_width)


def test_identical_frames_score_zero() -> None:
    frame = np.full((120, 160, 3), 77, dtype=np.uint8)
    left, right = _gray_pair(frame, frame.copy())
    assert _frame_difference_score(left, right) == 0.0


def test_full_frame_large_change_scores_high() -> None:
    left_bgr = np.full((120, 160, 3), 20, dtype=np.uint8)
    right_bgr = np.full((120, 160, 3), 200, dtype=np.uint8)
    left, right = _gray_pair(left_bgr, right_bgr)
    score = _frame_difference_score(left, right)
    assert score >= DEFAULT_THRESHOLD
    assert score > 900.0


def test_small_patch_change_above_default_threshold() -> None:
    """~2% of pixels with a strong delta should clear DEFAULT_THRESHOLD (2.0)."""
    width, height = 200, 200
    left_bgr = np.full((height, width, 3), 40, dtype=np.uint8)
    right_bgr = left_bgr.copy()
    # 28x28 ≈ 1.96% of 200x200
    right_bgr[0:28, 0:28] = 200
    left, right = _gray_pair(left_bgr, right_bgr, resize_width=512)
    score = _frame_difference_score(left, right)
    assert score >= DEFAULT_THRESHOLD


def test_tiny_patch_below_default_threshold() -> None:
    """A few pixels should stay under DEFAULT_THRESHOLD after blur."""
    width, height = 200, 200
    left_bgr = np.full((height, width, 3), 40, dtype=np.uint8)
    right_bgr = left_bgr.copy()
    right_bgr[0:2, 0:2] = 200
    left, right = _gray_pair(left_bgr, right_bgr, resize_width=512)
    score = _frame_difference_score(left, right)
    assert score < DEFAULT_THRESHOLD


def test_pixel_change_threshold_ignores_small_deltas() -> None:
    left = np.full((40, 40), 50, dtype=np.uint8)
    right = left.copy()
    right[:, :] = 50 + max(1, PIXEL_CHANGE_THRESHOLD - 1)
    # No blur/prepare — direct score on gray arrays of equal shape.
    assert _frame_difference_score(left, right) == 0.0


def test_prepare_frame_resizes_and_grayscales() -> None:
    frame = np.zeros((240, 640, 3), dtype=np.uint8)
    prepared = _prepare_frame(frame, resize_width=160)
    assert prepared.ndim == 2
    assert prepared.shape[1] == 160
    assert prepared.shape[0] == 60


@pytest.mark.parametrize(
    ("unique_indices", "keep_count", "expected_len"),
    [
        ([0, 2, 4, 6, 8], 5, 5),
        ([0, 2, 4, 6, 8], 3, 3),
        ([0, 2, 4, 6, 8], 1, 1),
        ([0], 1, 1),
    ],
)
def test_subsample_unique_indices_lengths(
    unique_indices: list[int], keep_count: int, expected_len: int
) -> None:
    result = subsample_unique_indices(unique_indices, keep_count)
    assert len(result) == expected_len
    assert result == sorted(result)
    assert set(result).issubset(set(unique_indices))


def test_subsample_rejects_non_positive_keep_count() -> None:
    with pytest.raises(ValueError):
        subsample_unique_indices([0, 1, 2], 0)
