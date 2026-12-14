"""Standalone RIFE job process — keeps torch out of the Qt GUI process.

Run as: python -m video_fps.rife.job_worker /path/to/job.json

Raw BGR24 frames are written to stdout. Progress/status/errors go to stderr as:
  PROGRESS <current> <total>
  STATUS <message>
  ERROR <message>
"""

from __future__ import annotations

import bisect
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from video_fps.rife.runtime import (
    configure_compute_threads,
    lower_process_priority,
)

# Cap threads before numpy/OpenCV/torch pull in OpenBLAS/OpenMP.
configure_compute_threads()
lower_process_priority()


class _VideoFrameSource:
    """Decode unique source frames on demand with a small LRU (forward-only)."""

    def __init__(
        self,
        source: Path,
        frame_indices: list[int],
        *,
        width: int,
        height: int,
        cache_size: int = 6,
    ) -> None:
        self._source = source
        self._frame_indices = frame_indices
        self._width = width
        self._height = height
        self._cache_size = max(2, cache_size)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._capture = cv2.VideoCapture(str(source))
        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open video in RIFE worker: {source}")
        self._next_index = 0

    def close(self) -> None:
        self._capture.release()

    def _read_until(self, target_index: int) -> np.ndarray:
        if target_index < self._next_index:
            # Rare rewind: reopen and scan from the start.
            self._capture.release()
            self._capture = cv2.VideoCapture(str(self._source))
            if not self._capture.isOpened():
                raise RuntimeError(f"Unable to reopen video in RIFE worker: {self._source}")
            self._next_index = 0

        frame: np.ndarray | None = None
        while self._next_index <= target_index:
            ok, decoded = self._capture.read()
            if not ok or decoded is None:
                raise RuntimeError(
                    f"Failed to decode source frame {target_index} for RIFE export."
                )
            if self._next_index == target_index:
                frame = decoded
            self._next_index += 1

        assert frame is not None
        if frame.shape[1] != self._width or frame.shape[0] != self._height:
            frame = cv2.resize(
                frame, (self._width, self._height), interpolation=cv2.INTER_AREA
            )
        return np.ascontiguousarray(frame, dtype=np.uint8)

    def get(self, order_index: int) -> np.ndarray:
        cached = self._cache.get(order_index)
        if cached is not None:
            self._cache.move_to_end(order_index)
            return cached

        source_index = self._frame_indices[order_index]
        frame = self._read_until(source_index)
        self._cache[order_index] = frame
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame


def _emit_progress(current: int, total: int) -> None:
    print(f"PROGRESS {current} {total}", file=sys.stderr, flush=True)


def _emit_status(message: str) -> None:
    print(f"STATUS {message}", file=sys.stderr, flush=True)


def _write_frame(frame: np.ndarray) -> None:
    try:
        sys.stdout.buffer.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    except BrokenPipeError as exc:
        raise RuntimeError("FFmpeg pipe closed while writing RIFE frames.") from exc


def run_job(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))

    model = str(job["model"])
    scale = float(job["scale"])
    times = [float(value) for value in job["times"]]
    frame_indices = [int(value) for value in job["frame_indices"]]
    source = Path(job["source"])
    output_count = int(job["output_count"])
    target_fps = float(job["target_fps"])
    duration_seconds = float(job["duration_seconds"])
    width = int(job["width"])
    height = int(job["height"])

    if len(times) != len(frame_indices) or not frame_indices:
        raise RuntimeError("RIFE job is missing unique-frame inputs.")
    if not source.is_file():
        raise RuntimeError(f"RIFE source video missing: {source}")

    _emit_status(f"Starting RIFE {model} worker…")
    # Import torch only inside this child process.
    from video_fps.rife.interpolator import RifeInterpolator
    from video_fps.rife.runtime import describe_torch_device, ensure_torch

    ensure_torch()
    _emit_status(f"Compute device: {describe_torch_device()}")

    interpolator = RifeInterpolator(
        model,
        scale=scale,
        progress_callback=_emit_status,
    )
    frames = _VideoFrameSource(
        source,
        frame_indices,
        width=width,
        height=height,
    )

    try:
        _emit_status("Interpolating…")
        pair: tuple[int, int] | None = None
        prepared0: Any | None = None
        prepared1: Any | None = None
        frame_count = len(frame_indices)

        for out_index in range(output_count):
            t = min(out_index / target_fps, duration_seconds)

            if frame_count == 1 or t <= times[0]:
                _write_frame(frames.get(0))
            elif t >= times[-1]:
                _write_frame(frames.get(frame_count - 1))
            else:
                right = bisect.bisect_right(times, t)
                left = max(0, right - 1)
                right = min(right, frame_count - 1)
                t0 = times[left]
                t1 = times[right]
                if right == left or t1 <= t0:
                    _write_frame(frames.get(left))
                else:
                    timestep = (t - t0) / (t1 - t0)
                    if timestep <= 0.001:
                        _write_frame(frames.get(left))
                    elif timestep >= 0.999:
                        _write_frame(frames.get(right))
                    else:
                        if pair != (left, right):
                            prepared0 = interpolator.prepare(frames.get(left))
                            prepared1 = interpolator.prepare(frames.get(right))
                            pair = (left, right)
                        assert prepared0 is not None and prepared1 is not None
                        _write_frame(
                            interpolator.infer_prepared(
                                prepared0,
                                prepared1,
                                timestep,
                                height=height,
                                width=width,
                            )
                        )

            if out_index + 1 == output_count or (out_index + 1) % 5 == 0:
                _emit_progress(out_index + 1, output_count)
                sys.stdout.buffer.flush()

        _emit_status("RIFE job complete")
    finally:
        frames.close()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Usage: python -m video_fps.rife.job_worker JOB.json", file=sys.stderr)
        return 2
    try:
        run_job(Path(args[0]))
    except Exception as exc:  # noqa: BLE001 — surface to parent process
        print(f"ERROR {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
