from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
from imageio_ffmpeg import get_ffmpeg_exe

from .analyzer import (
    DEFAULT_MIN_STATIC_SECONDS,
    DEFAULT_RESIZE_WIDTH,
    DEFAULT_THRESHOLD,
    MotionSegment,
    ProgressCallback,
    build_motion_trim_plan,
    estimate_content_fps,
    kept_segments_after_removals,
    select_unique_frames,
    subsample_unique_indices,
)
from .rife.weights import DEFAULT_RIFE_MODEL

StatusCallback = Callable[[str], None]


def _format_fps_label(target_fps: float) -> str:
    if target_fps <= 0:
        return "1"

    return f"{target_fps:.3f}".rstrip("0").rstrip(".")


VIDEO_CODEC_H264 = "h264"
VIDEO_CODEC_H265 = "h265"
DEFAULT_VIDEO_CODEC = VIDEO_CODEC_H265
VIDEO_CODEC_CHOICES: tuple[tuple[str, str], ...] = (
    (VIDEO_CODEC_H265, "H.265 (HEVC) high quality"),
    (VIDEO_CODEC_H264, "H.264 (AVC)"),
)

# Containers that work poorly with modern H.264/H.265 — prefer MP4 for those sources.
_LEGACY_SUFFIXES = {".avi", ".mpg", ".mpeg", ".wmv", ".flv"}


def _preferred_output_suffix(source_suffix: str, video_codec: str) -> str:
    suffix = (source_suffix or "").lower()
    codec = (video_codec or DEFAULT_VIDEO_CODEC).lower()
    if codec in {VIDEO_CODEC_H264, VIDEO_CODEC_H265}:
        if suffix in _LEGACY_SUFFIXES or suffix in {"", ".webm"}:
            return ".mp4"
        if suffix in {".mp4", ".m4v", ".mov", ".mkv"}:
            return suffix
        return ".mp4"
    return suffix or ".mp4"


def suggest_output_path(
    source_path: str | Path,
    target_fps: float,
    *,
    interpolate: bool = False,
    video_codec: str = DEFAULT_VIDEO_CODEC,
) -> Path:
    source = Path(source_path).expanduser().resolve()
    label = _format_fps_label(target_fps)
    tag = "rife" if interpolate else "reduced"
    suffix = _preferred_output_suffix(source.suffix, video_codec)
    candidate = source.with_name(f"{source.stem}_{tag}_{label}fps{suffix}")

    counter = 2
    while candidate.exists():
        candidate = source.with_name(
            f"{source.stem}_{tag}_{label}fps_{counter}{suffix}"
        )
        counter += 1

    return candidate


def _video_encoding_args(
    output_path: Path,
    *,
    video_codec: str = DEFAULT_VIDEO_CODEC,
) -> list[str]:
    suffix = output_path.suffix.lower()

    # WebM is VP9-only here; the UI codec choice does not apply.
    if suffix == ".webm":
        return [
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "0",
            "-crf",
            "30",
            "-deadline",
            "good",
        ]

    codec = (video_codec or DEFAULT_VIDEO_CODEC).lower()
    if codec == VIDEO_CODEC_H264:
        return [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]

    # H.265 / HEVC — aim near typical source bitrates, not "visually lossless".
    # CRF 23 is a solid delivery default; SAO off avoids the soft look.
    # (CRF 17 was ~2–3× larger than already-compressed inputs with no real gain.)
    args = [
        "-c:v",
        "libx265",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-x265-params",
        "log-level=error:sao=0:strong-intra-smoothing=0",
    ]
    # Apple/QuickTime-friendly tag for MP4/MOV; skip for MKV/AVI.
    if suffix in {".mp4", ".m4v", ".mov"}:
        args.extend(["-tag:v", "hvc1"])
    return args


def _filtered_audio_encoding_args(output_path: Path) -> list[str]:
    suffix = output_path.suffix.lower()

    if suffix == ".webm":
        return ["-c:a", "libopus", "-b:a", "160k"]

    if suffix == ".avi":
        return ["-c:a", "libmp3lame", "-q:a", "2"]

    return ["-c:a", "aac", "-b:a", "192k"]


def _source_has_audio(ffmpeg_path: Path, source: Path) -> bool:
    probe = subprocess.run(
        [str(ffmpeg_path), "-hide_banner", "-i", str(source)],
        check=False,
        capture_output=True,
        text=True,
    )
    probe_output = "\n".join(part for part in (probe.stdout, probe.stderr) if part)
    return "Audio:" in probe_output


def _build_motion_trim_filter(
    segments: list[MotionSegment],
    target_fps: float,
    include_audio: bool,
) -> tuple[str, list[str]]:
    filter_parts: list[str] = []

    for index, segment in enumerate(segments):
        filter_parts.append(
            "".join(
                [
                    f"[0:v:0]trim=start={segment.start_time:.6f}:end={segment.end_time:.6f},",
                    "setpts=PTS-STARTPTS",
                    f"[v{index}]",
                ]
            )
        )
        if include_audio:
            filter_parts.append(
                "".join(
                    [
                        f"[0:a:0]atrim=start={segment.start_time:.6f}:end={segment.end_time:.6f},",
                        "asetpts=PTS-STARTPTS",
                        f"[a{index}]",
                    ]
                )
            )

    if len(segments) == 1:
        video_label = "[v0]"
        audio_label = "[a0]" if include_audio else ""
    else:
        video_inputs = "".join(f"[v{index}]" for index in range(len(segments)))
        filter_parts.append(f"{video_inputs}concat=n={len(segments)}:v=1:a=0[vcat]")
        video_label = "[vcat]"

        audio_label = ""
        if include_audio:
            audio_inputs = "".join(f"[a{index}]" for index in range(len(segments)))
            filter_parts.append(f"{audio_inputs}concat=n={len(segments)}:v=0:a=1[acat]")
            audio_label = "[acat]"

    filter_parts.append(f"{video_label}fps={target_fps:.6f}[vout]")
    maps = ["-map", "[vout]"]
    if include_audio:
        filter_parts.append(f"{audio_label}anull[aout]")
        maps.extend(["-map", "[aout]"])

    return ";".join(filter_parts), maps


def _run_ffmpeg(command: list[str], temporary_output: Path, overwrite: bool) -> None:
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        if overwrite and temporary_output.exists():
            temporary_output.unlink(missing_ok=True)

        error_output = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(error_output or "FFmpeg failed to create the reduced-FPS video.")


def _resolve_unique_export_indices(
    unique_indices: list[int],
    *,
    estimated_fps: float,
    duration_seconds: float,
    target_fps: float,
) -> tuple[list[int], float]:
    """Pick which unique frames to keep and the effective output FPS."""
    if not unique_indices:
        raise RuntimeError("No unique frames were detected for export.")

    if estimated_fps > 0 and target_fps > estimated_fps * 1.15:
        raise ValueError(
            f"Target FPS ({target_fps:.2f}) is much higher than the estimated effective "
            f"FPS ({estimated_fps:.2f}). Lower the target or re-analyze with a different threshold."
        )

    selected = list(unique_indices)
    if duration_seconds > 0:
        desired_count = max(1, int(round(duration_seconds * target_fps)))
        if desired_count < len(unique_indices):
            selected = subsample_unique_indices(unique_indices, desired_count)

    return selected, target_fps


def _even_dimensions(width: int, height: int) -> tuple[int, int]:
    return max(2, width - (width % 2)), max(2, height - (height % 2))


def _frame_in_kept_segments(frame_index: int, kept_segments: list[MotionSegment]) -> bool:
    return any(
        segment.start_frame <= frame_index < segment.end_frame
        for segment in kept_segments
    )


def _filter_unique_indices_to_kept(
    unique_indices: list[int],
    kept_segments: list[MotionSegment],
) -> list[int]:
    return [
        index
        for index in unique_indices
        if _frame_in_kept_segments(index, kept_segments)
    ]


def map_source_time_to_result(
    source_time: float,
    kept_segments: list[MotionSegment] | None,
) -> tuple[bool, float]:
    """Map original timeline time onto the exported result timeline.

    Returns ``(in_cut, result_seconds)``. When ``in_cut`` is True the result has
    no picture at that source time (segment was spliced out); ``result_seconds``
    is the splice point to hold. With no kept segments, maps 1:1 and never cuts.
    """
    t = max(0.0, source_time)
    if not kept_segments:
        return False, t

    collapsed = 0.0
    for segment in kept_segments:
        segment_duration = max(0.0, segment.end_time - segment.start_time)
        if t < segment.start_time:
            return True, collapsed
        if t >= segment.end_time:
            collapsed += segment_duration
            continue
        return False, collapsed + max(0.0, t - segment.start_time)

    return True, collapsed


def _collapsed_timeline_seconds(
    frame_index: int,
    *,
    container_fps: float,
    kept_segments: list[MotionSegment] | None,
) -> float:
    """Map a source frame index onto the output timeline (cuts removed)."""
    if container_fps <= 0:
        return float(frame_index)

    source_time = frame_index / container_fps
    _in_cut, collapsed = map_source_time_to_result(source_time, kept_segments)
    return collapsed


def _kept_duration_seconds(kept_segments: list[MotionSegment]) -> float:
    return sum(max(0.0, segment.end_time - segment.start_time) for segment in kept_segments)


def _build_kept_audio_filter(
    segments: list[MotionSegment],
    *,
    input_index: int = 1,
) -> tuple[str, list[str]]:
    """Build atrim/concat filtergraph for audio from kept segments on input N."""
    if not segments:
        raise RuntimeError("No kept segments available for audio trimming.")

    filter_parts: list[str] = []
    for index, segment in enumerate(segments):
        filter_parts.append(
            "".join(
                [
                    f"[{input_index}:a:0]atrim=start={segment.start_time:.6f}:",
                    f"end={segment.end_time:.6f},",
                    "asetpts=PTS-STARTPTS",
                    f"[a{index}]",
                ]
            )
        )

    if len(segments) == 1:
        filter_parts.append("[a0]anull[aout]")
    else:
        audio_inputs = "".join(f"[a{index}]" for index in range(len(segments)))
        filter_parts.append(f"{audio_inputs}concat=n={len(segments)}:v=0:a=1[aout]")

    return ";".join(filter_parts), ["-map", "[aout]"]


def _export_via_rife_unique_frames(
    source: Path,
    temporary_output: Path,
    *,
    ffmpeg_path: Path,
    target_fps: float,
    threshold: float,
    resize_width: int,
    overwrite: bool,
    rife_model: str,
    unique_indices: list[int] | None = None,
    kept_segments: list[MotionSegment] | None = None,
    video_codec: str = DEFAULT_VIDEO_CODEC,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
) -> None:
    def status(message: str) -> None:
        if status_callback is not None:
            status_callback(message)

    if unique_indices is None:
        status("Scanning unique frames…")
        selection = select_unique_frames(
            source,
            threshold=threshold,
            resize_width=resize_width,
            progress_callback=progress_callback,
        )
        indices = selection.unique_indices
        container_fps = selection.container_fps
        duration_seconds = selection.duration_seconds
        frame_width = selection.frame_width
        frame_height = selection.frame_height
        total_frames = selection.total_frames
    else:
        capture_probe = cv2.VideoCapture(str(source))
        if not capture_probe.isOpened():
            raise ValueError(f"Unable to open video: {source}")
        try:
            container_fps = float(capture_probe.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(capture_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frame_width = int(capture_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            frame_height = int(capture_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        finally:
            capture_probe.release()

        indices = list(unique_indices)
        duration_seconds = (total_frames / container_fps) if container_fps > 0 else 0.0

    if kept_segments is not None:
        if not kept_segments:
            raise RuntimeError(
                "No sections remain to export. Keep at least one timeline region."
            )
        indices = _filter_unique_indices_to_kept(indices, kept_segments)
        duration_seconds = _kept_duration_seconds(kept_segments)

    if not indices:
        raise RuntimeError("No unique frames remain for RIFE export after applying cuts.")

    if container_fps <= 0 or duration_seconds <= 0:
        raise RuntimeError("Unable to determine timeline timing for RIFE export.")

    estimated_fps = len(indices) / duration_seconds
    if target_fps <= estimated_fps * 1.001:
        raise ValueError(
            f"RIFE interpolation requires a target FPS above the estimated effective "
            f"FPS ({estimated_fps:.2f})."
        )

    width, height = _even_dimensions(frame_width, frame_height)
    timed_indices = [
        (
            _collapsed_timeline_seconds(
                index,
                container_fps=container_fps,
                kept_segments=kept_segments,
            ),
            index,
        )
        for index in indices
    ]
    timed_indices.sort(key=lambda item: (item[0], item[1]))

    # Torch/CUDA segfaults inside the Qt+OpenCV process; run RIFE out-of-process
    # and pipe frames straight into ffmpeg (avoids a multi-GB raw dump + double RAM).
    from .rife.process import cleanup_rife_work, interpolate_timeline_subprocess

    output_count = max(1, int(round(duration_seconds * target_fps)))
    has_audio = _source_has_audio(ffmpeg_path, source)
    video_duration = output_count / target_fps

    command = [
        str(ffmpeg_path),
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{target_fps:.6f}",
        "-i",
        "pipe:0",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map_metadata",
        "1",
        *(_video_encoding_args(temporary_output, video_codec=video_codec)),
    ]

    filter_script_path: Path | None = None
    work_dir: Path | None = None
    try:
        if has_audio and kept_segments:
            audio_filter, audio_maps = _build_kept_audio_filter(
                kept_segments, input_index=1
            )
            with tempfile.NamedTemporaryFile(
                prefix=f"{source.stem}_audio_",
                suffix=".ffmpeg",
                dir=source.parent,
                mode="w",
                encoding="utf-8",
                delete=False,
            ) as handle:
                filter_script_path = Path(handle.name)
                handle.write(audio_filter)
            command.extend(
                [
                    "-filter_complex_script",
                    str(filter_script_path),
                    *audio_maps,
                    *(_filtered_audio_encoding_args(temporary_output)),
                ]
            )
        elif has_audio:
            command.extend(["-map", "1:a:0", "-c:a", "copy"])
        else:
            command.append("-an")

        command.extend(["-t", f"{video_duration:.6f}", str(temporary_output)])
        status("Interpolating and encoding…")
        work_dir = interpolate_timeline_subprocess(
            source=source,
            timed_indices=timed_indices,
            target_fps=target_fps,
            duration_seconds=duration_seconds,
            width=width,
            height=height,
            total_frames=total_frames,
            ffmpeg_command=command,
            model=rife_model,
            progress_callback=progress_callback,
            status_callback=status,
        )
        if not temporary_output.exists() or temporary_output.stat().st_size <= 0:
            raise RuntimeError("FFmpeg did not produce an output file.")
    finally:
        if filter_script_path is not None:
            filter_script_path.unlink(missing_ok=True)
        cleanup_rife_work(work_dir)


def _reduce_via_unique_frames(
    source: Path,
    temporary_output: Path,
    *,
    ffmpeg_path: Path,
    target_fps: float,
    threshold: float,
    resize_width: int,
    overwrite: bool,
    unique_indices: list[int] | None = None,
    video_codec: str = DEFAULT_VIDEO_CODEC,
    progress_callback: ProgressCallback | None = None,
) -> None:
    if unique_indices is None:
        selection = select_unique_frames(
            source,
            threshold=threshold,
            resize_width=resize_width,
            progress_callback=progress_callback,
        )
        indices = selection.unique_indices
        estimated_fps = selection.estimated_fps
        duration_seconds = selection.duration_seconds
        frame_width = selection.frame_width
        frame_height = selection.frame_height
        total_frames = selection.total_frames
    else:
        capture_probe = cv2.VideoCapture(str(source))
        if not capture_probe.isOpened():
            raise ValueError(f"Unable to open video: {source}")
        try:
            container_fps = float(capture_probe.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(capture_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frame_width = int(capture_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            frame_height = int(capture_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        finally:
            capture_probe.release()

        indices = list(unique_indices)
        duration_seconds = (total_frames / container_fps) if container_fps > 0 else 0.0
        estimated_fps = _estimate_export_fps(
            unique_indices=indices,
            duration_seconds=duration_seconds,
            total_frames=total_frames,
            container_fps=container_fps,
        )

    selected_indices, effective_fps = _resolve_unique_export_indices(
        indices,
        estimated_fps=estimated_fps,
        duration_seconds=duration_seconds,
        target_fps=target_fps,
    )
    selected_set = set(selected_indices)

    width, height = _even_dimensions(frame_width, frame_height)
    has_audio = _source_has_audio(ffmpeg_path, source)
    video_duration = len(selected_indices) / effective_fps

    command = [
        str(ffmpeg_path),
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{effective_fps:.6f}",
        "-i",
        "pipe:0",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map_metadata",
        "1",
        *(_video_encoding_args(temporary_output, video_codec=video_codec)),
    ]
    if has_audio:
        command.extend(
            [
                "-map",
                "1:a:0",
                "-c:a",
                "copy",
            ]
        )
    else:
        command.append("-an")
    command.extend(["-t", f"{video_duration:.6f}", str(temporary_output)])

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        process.kill()
        raise ValueError(f"Unable to open video: {source}")

    write_error: Exception | None = None
    try:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            if frame_index in selected_set:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                try:
                    process.stdin.write(frame.tobytes())
                except BrokenPipeError as exc:
                    write_error = exc
                    break

            frame_index += 1
            if progress_callback is not None and (
                frame_index == total_frames or frame_index % 10 == 0
            ):
                progress_callback(frame_index, max(total_frames, 1))
    finally:
        capture.release()
        if process.stdin is not None:
            process.stdin.close()

    stderr_data = b""
    if process.stderr is not None:
        stderr_data = process.stderr.read()
    if process.stdout is not None:
        process.stdout.read()
    process.wait()

    if write_error is not None:
        error_output = stderr_data.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            error_output or "FFmpeg pipe closed while writing unique frames."
        ) from write_error

    if process.returncode != 0:
        if overwrite and temporary_output.exists():
            temporary_output.unlink(missing_ok=True)
        error_output = stderr_data.decode("utf-8", errors="replace").strip()
        raise RuntimeError(error_output or "FFmpeg failed to create the reduced-FPS video.")


def _reduce_via_kept_segments(
    source: Path,
    temporary_output: Path,
    *,
    ffmpeg_path: Path,
    target_fps: float,
    kept_segments: list[MotionSegment],
    overwrite: bool,
    video_codec: str = DEFAULT_VIDEO_CODEC,
    progress_callback: ProgressCallback | None = None,
) -> None:
    if not kept_segments:
        raise RuntimeError(
            "No sections remain to export. Keep at least one timeline region."
        )

    has_audio = _source_has_audio(ffmpeg_path, source)
    filter_complex, maps = _build_motion_trim_filter(
        kept_segments,
        target_fps,
        include_audio=has_audio,
    )

    if progress_callback is not None:
        progress_callback(0, 1)

    with tempfile.NamedTemporaryFile(
        prefix=f"{source.stem}_filter_",
        suffix=".ffmpeg",
        dir=source.parent,
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as handle:
        filter_script_path = Path(handle.name)
        handle.write(filter_complex)

    try:
        command = [
            str(ffmpeg_path),
            "-y",
            "-i",
            str(source),
            "-map_metadata",
            "0",
            "-filter_complex_script",
            str(filter_script_path),
            *maps,
            *(_video_encoding_args(temporary_output, video_codec=video_codec)),
            *(_filtered_audio_encoding_args(temporary_output) if has_audio else ["-an"]),
            str(temporary_output),
        ]
        _run_ffmpeg(command, temporary_output, overwrite)
    finally:
        filter_script_path.unlink(missing_ok=True)

    if progress_callback is not None:
        progress_callback(1, 1)


def _probe_video_timing(source: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {source}")
    try:
        container_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()
    return container_fps, total_frames, frame_width, frame_height


def _estimate_export_fps(
    *,
    unique_indices: list[int],
    duration_seconds: float,
    total_frames: int = 0,
    container_fps: float = 0.0,
) -> float:
    """Prefer robust content FPS when timing metadata is available."""
    if not unique_indices:
        return 0.0
    if total_frames > 0 and container_fps > 0:
        _, robust_fps = estimate_content_fps(
            unique_indices,
            total_frames=total_frames,
            container_fps=container_fps,
        )
        if robust_fps > 0:
            return robust_fps
    if duration_seconds <= 0:
        return 0.0
    return len(unique_indices) / duration_seconds


def reduce_video_fps(
    source_path: str | Path,
    target_fps: float,
    *,
    overwrite: bool = False,
    output_path: str | Path | None = None,
    remove_static_sections: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
    trim_threshold: float | None = None,
    resize_width: int = DEFAULT_RESIZE_WIDTH,
    min_static_seconds: float = DEFAULT_MIN_STATIC_SECONDS,
    kept_segments: list[MotionSegment] | None = None,
    removed_segments: list[MotionSegment] | None = None,
    unique_indices: list[int] | None = None,
    interpolate: bool = False,
    rife_model: str = DEFAULT_RIFE_MODEL,
    video_codec: str = DEFAULT_VIDEO_CODEC,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
) -> Path:
    source = Path(source_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Video file not found: {source}")

    if target_fps <= 0:
        raise ValueError("Target FPS must be greater than zero.")

    resolved_kept: list[MotionSegment] | None = kept_segments
    container_fps = 0.0
    total_frames = 0
    if resolved_kept is None and removed_segments:
        container_fps, total_frames, _, _ = _probe_video_timing(source)
        resolved_kept = kept_segments_after_removals(
            total_frames=total_frames,
            container_fps=container_fps,
            removed_segments=removed_segments,
        )

    use_rife = False
    rife_indices = unique_indices
    rife_duration = 0.0
    if interpolate:
        if rife_indices is None:
            selection = select_unique_frames(
                source,
                threshold=threshold,
                resize_width=resize_width,
                progress_callback=progress_callback,
            )
            rife_indices = selection.unique_indices
            container_fps = selection.container_fps
            total_frames = selection.total_frames
            rife_duration = selection.duration_seconds
        else:
            if container_fps <= 0 or total_frames <= 0:
                container_fps, total_frames, _, _ = _probe_video_timing(source)
            rife_duration = (
                (total_frames / container_fps) if container_fps > 0 else 0.0
            )

        working_indices = list(rife_indices)
        if resolved_kept is not None:
            working_indices = _filter_unique_indices_to_kept(
                working_indices, resolved_kept
            )
            rife_duration = _kept_duration_seconds(resolved_kept)

        estimated_fps = _estimate_export_fps(
            unique_indices=working_indices,
            duration_seconds=rife_duration,
            total_frames=total_frames,
            container_fps=container_fps,
        )
        use_rife = estimated_fps > 0 and target_fps > estimated_fps * 1.001
        rife_indices = working_indices

    if overwrite:
        final_output = source
    else:
        final_output = (
            Path(output_path).expanduser().resolve()
            if output_path is not None
            else suggest_output_path(source, target_fps, interpolate=use_rife)
        )

        if final_output == source:
            raise ValueError("Choose overwrite mode or select a different output file.")

    ffmpeg_path = Path(get_ffmpeg_exe())
    if not ffmpeg_path.exists():
        raise RuntimeError("FFmpeg executable was not found in the Python environment.")

    temporary_output = final_output
    if overwrite:
        with tempfile.NamedTemporaryFile(
            prefix=f"{source.stem}_reduced_",
            suffix=source.suffix,
            dir=source.parent,
            delete=False,
        ) as handle:
            temporary_output = Path(handle.name)

    temporary_output.parent.mkdir(parents=True, exist_ok=True)

    if use_rife:
        _export_via_rife_unique_frames(
            source,
            temporary_output,
            ffmpeg_path=ffmpeg_path,
            target_fps=target_fps,
            threshold=threshold,
            resize_width=resize_width,
            overwrite=overwrite,
            rife_model=rife_model,
            unique_indices=rife_indices,
            kept_segments=resolved_kept,
            video_codec=video_codec,
            progress_callback=progress_callback,
            status_callback=status_callback,
        )
    elif resolved_kept is not None:
        _reduce_via_kept_segments(
            source,
            temporary_output,
            ffmpeg_path=ffmpeg_path,
            target_fps=target_fps,
            kept_segments=resolved_kept,
            overwrite=overwrite,
            video_codec=video_codec,
            progress_callback=progress_callback,
        )
    elif remove_static_sections:
        effective_trim_threshold = trim_threshold if trim_threshold is not None else threshold
        trim_plan = build_motion_trim_plan(
            source,
            threshold=effective_trim_threshold,
            resize_width=resize_width,
            min_static_seconds=min_static_seconds,
            progress_callback=progress_callback,
        )

        if trim_plan.container_fps <= 0:
            raise RuntimeError(
                "The video container FPS could not be read, so motion-based trimming is unavailable."
            )

        if not trim_plan.kept_segments:
            raise RuntimeError(
                "No moving sections were detected with the current trim threshold. "
                "Lower it or disable motion trimming."
            )

        _reduce_via_kept_segments(
            source,
            temporary_output,
            ffmpeg_path=ffmpeg_path,
            target_fps=target_fps,
            kept_segments=trim_plan.kept_segments,
            overwrite=overwrite,
            video_codec=video_codec,
            progress_callback=progress_callback,
        )
    else:
        _reduce_via_unique_frames(
            source,
            temporary_output,
            ffmpeg_path=ffmpeg_path,
            target_fps=target_fps,
            threshold=threshold,
            resize_width=resize_width,
            overwrite=overwrite,
            unique_indices=unique_indices,
            video_codec=video_codec,
            progress_callback=progress_callback,
        )

    if overwrite:
        temporary_output.replace(source)
        return source

    return final_output
