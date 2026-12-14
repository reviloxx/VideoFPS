"""Runtime synthetic clips with known unique-frame ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class SyntheticClip:
    path: Path
    container_fps: float
    total_frames: int
    unique_indices: tuple[int, ...]
    width: int
    height: int

    @property
    def unique_count(self) -> int:
        return len(self.unique_indices)

    @property
    def duration_seconds(self) -> float:
        if self.container_fps <= 0:
            return 0.0
        return self.total_frames / self.container_fps

    @property
    def real_fps(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return self.unique_count / self.duration_seconds


def _solid_frame(width: int, height: int, value: int) -> np.ndarray:
    tone = int(np.clip(value, 0, 255))
    return np.full((height, width, 3), tone, dtype=np.uint8)


def _patch_frame(
    width: int,
    height: int,
    *,
    background: int,
    patch_value: int,
    patch_xy: tuple[int, int],
    patch_size: tuple[int, int],
) -> np.ndarray:
    frame = _solid_frame(width, height, background)
    x0, y0 = patch_xy
    pw, ph = patch_size
    x1 = min(width, x0 + pw)
    y1 = min(height, y0 + ph)
    if x0 < width and y0 < height and x1 > x0 and y1 > y0:
        frame[y0:y1, x0:x1] = int(np.clip(patch_value, 0, 255))
    return frame


def write_frame_sequence(
    path: Path,
    frames: list[np.ndarray],
    *,
    container_fps: float,
) -> None:
    """Write BGR frames with a lossless AVI codec when available."""
    if not frames:
        raise ValueError("frames must not be empty")
    if container_fps <= 0:
        raise ValueError("container_fps must be positive")

    height, width = frames[0].shape[:2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(str(path), fourcc, float(container_fps), (width, height))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"HFYU")
        writer = cv2.VideoWriter(str(path), fourcc, float(container_fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open VideoWriter for {path}")

    try:
        for frame in frames:
            if frame.shape[0] != height or frame.shape[1] != width:
                raise ValueError("All frames must share the same resolution")
            writer.write(frame)
    finally:
        writer.release()


def _content_index(frame_index: int, container_fps: float, real_fps: float) -> int:
    """Map container frame index → unique content id (classic pulldown-style hold)."""
    return int(np.floor(frame_index * real_fps / container_fps))


def _unique_indices_from_rates(
    total_frames: int, container_fps: float, real_fps: float
) -> tuple[int, ...]:
    indices: list[int] = []
    previous: int | None = None
    for frame_index in range(total_frames):
        content = _content_index(frame_index, container_fps, real_fps)
        if previous is None or content != previous:
            indices.append(frame_index)
            previous = content
    return tuple(indices)


def make_hold_pattern_clip(
    path: Path,
    *,
    container_fps: float,
    real_fps: float,
    duration_seconds: float = 1.0,
    width: int = 160,
    height: int = 120,
    change_mode: str = "full",
    patch_fraction: float = 0.02,
    background: int = 40,
    delta: int = 80,
) -> SyntheticClip:
    """Build a clip whose unique content advances at real_fps inside container_fps.

    Uses content_index = floor(i * real_fps / container_fps) so near-equal rates
    (e.g. 29 in 30) insert sparse duplicates instead of collapsing to hold=1.

    change_mode:
      - "full": whole-frame tone steps
      - "patch": small moving rectangle (fraction of frame area ≈ patch_fraction)
    """
    if real_fps <= 0 or container_fps <= 0:
        raise ValueError("fps values must be positive")
    if real_fps > container_fps + 1e-9:
        raise ValueError("real_fps cannot exceed container_fps for hold patterns")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")

    total_frames = max(1, int(round(container_fps * duration_seconds)))
    unique_indices = _unique_indices_from_rates(total_frames, container_fps, real_fps)

    frames: list[np.ndarray] = []
    for index in range(total_frames):
        unique_ordinal = _content_index(index, container_fps, real_fps)
        tone = background + (unique_ordinal * delta) % (256 - background - 1)
        if change_mode == "full":
            frames.append(_solid_frame(width, height, tone))
        elif change_mode == "patch":
            area = max(1, int(round(width * height * patch_fraction)))
            side = max(1, int(round(np.sqrt(area))))
            # Nudge the patch so consecutive uniques differ in the same region.
            x0 = (unique_ordinal * 3) % max(1, width - side)
            y0 = (unique_ordinal * 5) % max(1, height - side)
            frames.append(
                _patch_frame(
                    width,
                    height,
                    background=background,
                    patch_value=min(255, background + delta + (unique_ordinal % 40)),
                    patch_xy=(x0, y0),
                    patch_size=(side, side),
                )
            )
        else:
            raise ValueError(f"Unknown change_mode: {change_mode}")

    write_frame_sequence(path, frames, container_fps=container_fps)
    return SyntheticClip(
        path=Path(path),
        container_fps=float(container_fps),
        total_frames=total_frames,
        unique_indices=unique_indices,
        width=width,
        height=height,
    )


def make_hiccup_clip(
    path: Path,
    *,
    container_fps: float = 30.0,
    content_fps: float = 30.0,
    good_seconds: float = 2.0,
    freeze_seconds: float = 1.0,
    width: int = 160,
    height: int = 120,
    background: int = 40,
    delta: int = 80,
) -> SyntheticClip:
    """Full-rate content, a middle freeze (held frame), then full-rate again.

    Global average FPS drops because of the freeze; robust windowed FPS should
    stay near ``content_fps``.
    """
    if content_fps > container_fps + 1e-9:
        raise ValueError("content_fps cannot exceed container_fps")

    good_frames = max(1, int(round(container_fps * good_seconds)))
    freeze_frames = max(1, int(round(container_fps * freeze_seconds)))
    total_frames = good_frames + freeze_frames + good_frames

    frames: list[np.ndarray] = []
    unique_indices: list[int] = []
    previous_content: int | None = None

    for index in range(total_frames):
        if index < good_frames:
            # First good section.
            content = _content_index(index, container_fps, content_fps)
        elif index < good_frames + freeze_frames:
            # Hold the last content id from the first section.
            content = _content_index(good_frames - 1, container_fps, content_fps)
        else:
            # Resume after freeze with fresh content ids so frames change again.
            resume_index = index - (good_frames + freeze_frames)
            content = (
                _content_index(good_frames - 1, container_fps, content_fps)
                + 1
                + _content_index(resume_index, container_fps, content_fps)
            )

        if previous_content is None or content != previous_content:
            unique_indices.append(index)
            previous_content = content

        tone = background + (content * delta) % (256 - background - 1)
        frames.append(_solid_frame(width, height, tone))

    write_frame_sequence(path, frames, container_fps=container_fps)
    return SyntheticClip(
        path=Path(path),
        container_fps=float(container_fps),
        total_frames=total_frames,
        unique_indices=tuple(unique_indices),
        width=width,
        height=height,
    )


def make_static_then_change_clip(
    path: Path,
    *,
    container_fps: float = 30.0,
    static_frames: int = 45,
    width: int = 160,
    height: int = 120,
) -> SyntheticClip:
    """Long identical run, then one clearly different frame."""
    total_frames = static_frames + 1
    frames = [_solid_frame(width, height, 50) for _ in range(static_frames)]
    frames.append(_solid_frame(width, height, 200))
    write_frame_sequence(path, frames, container_fps=container_fps)
    return SyntheticClip(
        path=Path(path),
        container_fps=float(container_fps),
        total_frames=total_frames,
        unique_indices=(0, static_frames),
        width=width,
        height=height,
    )


def make_near_threshold_clip(
    path: Path,
    *,
    container_fps: float = 30.0,
    width: int = 200,
    height: int = 200,
    changed_pixel_ratio: float,
    pixel_delta: int = 30,
    background: int = 40,
) -> SyntheticClip:
    """Two frames: frame 0 solid, frame 1 with a patch covering `changed_pixel_ratio` of pixels.

    After analyzer prep (blur), the score is approximate; callers should pick ratios
    clearly above/below DEFAULT_THRESHOLD / 1000 when asserting uniqueness.
    """
    if not 0.0 < changed_pixel_ratio <= 1.0:
        raise ValueError("changed_pixel_ratio must be in (0, 1]")

    area = max(1, int(round(width * height * changed_pixel_ratio)))
    side = max(1, int(round(np.sqrt(area))))
    # Grow side until area coverage meets the requested ratio.
    while side * side < area and side < max(width, height):
        side += 1
    side = min(side, width, height)

    frame0 = _solid_frame(width, height, background)
    frame1 = _patch_frame(
        width,
        height,
        background=background,
        patch_value=min(255, background + pixel_delta),
        patch_xy=(0, 0),
        patch_size=(side, side),
    )
    write_frame_sequence(path, [frame0, frame1], container_fps=container_fps)

    # Ground-truth uniqueness is decided by the detector threshold in the test,
    # but the clip always has exactly one content change between the two frames.
    actual_ratio = (side * side) / float(width * height)
    unique_indices: tuple[int, ...] = (0, 1) if actual_ratio > 0 else (0,)
    return SyntheticClip(
        path=Path(path),
        container_fps=float(container_fps),
        total_frames=2,
        unique_indices=unique_indices,
        width=width,
        height=height,
    )


def reencode_h264(
    source: Path,
    destination: Path,
    *,
    crf: int = 28,
) -> Path:
    """Re-encode with ffmpeg H.264 for a mild lossy round-trip."""
    import subprocess

    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"ffmpeg re-encode failed ({completed.returncode}): {completed.stderr[-500:]}"
        )
    return destination
