"""Run RIFE interpolation in an isolated subprocess (no torch in the GUI)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .weights import DEFAULT_RIFE_MODEL, ensure_rife_model

ProgressCallback = Callable[[int, int], None]
StatusCallback = Callable[[str], None]


def _auto_scale(width: int, height: int) -> float:
    return 0.5 if max(width, height) >= 1920 else 1.0


def _cache_root() -> Path:
    root = Path.home() / ".cache" / "video-fps"
    root.mkdir(parents=True, exist_ok=True)
    return root


def cleanup_stale_rife_work(*, max_age_seconds: float = 6 * 3600) -> None:
    """Remove abandoned RIFE temp dirs so failed jobs do not fill the disk."""
    root = _cache_root()
    now = time.time()
    for path in root.glob("video_fps_rife_*"):
        if not path.is_dir():
            continue
        try:
            age = now - path.stat().st_mtime
        except OSError:
            continue
        # Legacy jobs dumped thousands of .npy frames; reclaim those immediately.
        legacy_dump = (path / "frames").is_dir() or (path / "unique.raw").is_file()
        if legacy_dump or age >= max_age_seconds:
            shutil.rmtree(path, ignore_errors=True)


def cleanup_rife_work(work_dir: Path | None) -> None:
    """Delete a RIFE temp work directory."""
    if work_dir is None:
        return
    if work_dir.name.startswith("video_fps_rife_") and work_dir.is_dir():
        shutil.rmtree(work_dir, ignore_errors=True)


def cleanup_rife_raw(output_raw: Path) -> None:
    """Backward-compatible cleanup for older callers that tracked output.raw."""
    cleanup_rife_work(output_raw.parent)


def interpolate_timeline_subprocess(
    *,
    source: Path,
    timed_indices: list[tuple[float, int]],
    target_fps: float,
    duration_seconds: float,
    width: int,
    height: int,
    total_frames: int,
    ffmpeg_command: list[str],
    model: str = DEFAULT_RIFE_MODEL,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
) -> Path:
    """Interpolate via a child process and pipe frames straight into ffmpeg.

    Returns the temp work directory (caller should clean it up).
    """
    del total_frames  # reserved for progress UI compatibility with older call sites

    if not timed_indices:
        raise RuntimeError("No unique frames available for RIFE subprocess export.")
    if not ffmpeg_command:
        raise RuntimeError("RIFE export is missing an ffmpeg command.")

    scale = _auto_scale(width, height)
    output_count = max(1, int(round(duration_seconds * target_fps)))

    def status(message: str) -> None:
        if status_callback is not None:
            status_callback(message)

    cleanup_stale_rife_work()
    # Weights only — must not import torch in the GUI process.
    ensure_rife_model(model, progress_callback=status)

    work_dir = Path(tempfile.mkdtemp(prefix="video_fps_rife_", dir=str(_cache_root())))
    job_path = work_dir / "job.json"

    try:
        times = [float(time_value) for time_value, _ in timed_indices]
        frame_indices = [int(frame_index) for _, frame_index in timed_indices]
        job = {
            "model": model,
            "scale": scale,
            "times": times,
            "frame_indices": frame_indices,
            "source": str(source),
            "output_count": output_count,
            "target_fps": target_fps,
            "duration_seconds": duration_seconds,
            "width": width,
            "height": height,
        }
        job_path.write_text(json.dumps(job), encoding="utf-8")

        status(f"Running RIFE {model} worker…")
        project_root = Path(__file__).resolve().parents[2]
        worker_command = [
            sys.executable,
            "-m",
            "video_fps.rife.job_worker",
            str(job_path),
        ]

        worker = subprocess.Popen(
            worker_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(project_root),
        )
        assert worker.stdout is not None
        assert worker.stderr is not None

        def _nice_child() -> None:
            try:
                os.nice(5)
            except OSError:
                pass

        encoder = subprocess.Popen(
            ffmpeg_command,
            stdin=worker.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            preexec_fn=_nice_child,
        )
        # Close our copy so the worker sees SIGPIPE if ffmpeg dies.
        worker.stdout.close()

        stderr_chunks: list[str] = []
        progress_done = threading.Event()

        def _read_worker_stderr() -> None:
            assert worker.stderr is not None
            for raw_line in iter(worker.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("PROGRESS "):
                    parts = line.split()
                    if len(parts) == 3 and progress_callback is not None:
                        try:
                            progress_callback(int(parts[1]), int(parts[2]))
                        except ValueError:
                            pass
                elif line.startswith("STATUS "):
                    status(line[7:])
                elif line.startswith("ERROR "):
                    stderr_chunks.append(line[6:])
                else:
                    stderr_chunks.append(line)
            progress_done.set()

        reader = threading.Thread(
            target=_read_worker_stderr, name="rife-stderr", daemon=True
        )
        reader.start()

        assert encoder.stderr is not None
        encoder_stderr = encoder.stderr.read()
        encoder_code = encoder.wait()
        worker_code = worker.wait()
        progress_done.wait(timeout=5)
        reader.join(timeout=5)

        if worker_code != 0 or encoder_code != 0:
            detail_parts = [part for part in stderr_chunks if part]
            ffmpeg_text = encoder_stderr.decode("utf-8", errors="replace").strip()
            if ffmpeg_text:
                detail_parts.append(ffmpeg_text)
            detail = "\n".join(detail_parts).strip()
            raise RuntimeError(
                detail
                or (
                    f"RIFE pipeline failed (worker={worker_code}, ffmpeg={encoder_code})."
                )
            )

        return work_dir
    except Exception:
        cleanup_rife_work(work_dir)
        raise
