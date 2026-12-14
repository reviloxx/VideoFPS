# Video FPS Analyzer

Desktop Python application that estimates the effective framerate of a video by comparing consecutive frames, then exports a reduced-FPS copy. No-motion stretches can be reviewed on a timeline and cut selectively before export. Optionally, unique frames can be upsampled to a higher output FPS with Practical-RIFE (PyTorch).

The UI is a LosslessCut-style player and timeline built with PySide6. Opening a file starts playback immediately; a full-frame analysis / no-motion scan runs in the background using fixed defaults (difference threshold 2, comparison width 512), which you can change in Advanced settings.

## What it does

- Opens a video for instant preview and scrubbing.
- Runs one full-frame pass that:
  - estimates **real** (effective) FPS from visually unique frames using a windowed high-percentile rate so a short freeze does not drag the suggestion down (footer also shows global average when it differs)
  - reads **container** FPS from file metadata
  - suggests an **output** FPS from 60 Hz-friendly rates (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60)
  - marks no-motion sections as cut candidates on the timeline
- Lets you toggle which no-motion sections to remove.
- Exports at the chosen output FPS, applying only the cuts you kept selected.
- Optional **Increase with interpolation**: raise output above real FPS; RIFE synthesizes in-between frames (arbitrary ratios such as 8→10, not only 2×/4×). Works with or without cuts.

## Limitations

This is an estimate, not a codec-level truth source.

- Noise, grain, subtitles, or compression artifacts can make duplicate frames look different.
- Fast flashes or very small motion can make genuinely repeated content look unique.
- Whole-frame comparison can miss a small webcam picture-in-picture or over-count when the cursor or UI changes every container frame.
- Duration currently relies on the container FPS reported by the file.
- FPS reduction re-encodes video. Default codec is **H.265 (HEVC)** (`libx265`, CRF 23, medium, SAO off); switch to H.264 in Advanced settings if needed. WebM still uses VP9. Re-encoding cannot add real detail beyond the source — very low CRF mostly inflates file size.
- Exports that apply timeline cuts also re-encode audio; unique-frame-only exports try to copy audio unchanged.
- RIFE exports re-encode video; cut + RIFE exports also rebuild/re-encode trimmed audio.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Tests

Distinct-frame / real-FPS detection is covered by pytest with synthetic clips generated at runtime (no committed video fixtures).

```bash
pip install -r requirements-dev.txt
pytest
```

RIFE uses **NVIDIA CUDA** automatically when a CUDA build of PyTorch can see your GPU (shown under Advanced → RIFE compute). Install a CUDA wheel if `torch.cuda.is_available()` is false:

```bash
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
```

See https://pytorch.org/get-started/locally/ for the current CUDA index if that URL is outdated.

You can also pass a video path:

```bash
python app.py /path/to/video.mp4
```

## Workflow

1. **Open** a video — preview starts right away.
2. Wait for the background scan (progress in the footer). The timeline FPS strip shows container / real / output FPS; no-motion regions appear as orange cut markers.
3. **Review cuts** — click a marker to include or exclude it. Use Select all cuts / Keep all as needed.
4. Choose **Output FPS** (60 Hz-friendly rates only). Optionally enable **Increase with interpolation** to pick a rate above real FPS.
5. **Export** — reduced export uses `{stem}_reduced_{fps}fps…`; interpolated export uses `{stem}_rife_{fps}fps…`. First RIFE run downloads weights into `~/.cache/video-fps/rife/` (default model **4.25**; **4.26** in Advanced). Interpolation runs in a separate worker process so PyTorch never loads into the Qt UI (avoids CUDA/Qt crashes).

## Linux Mint integration

To install a normal desktop launcher for your current user, run:

```bash
python install_linux_desktop.py
```

This installs:

- a launcher script in `~/.local/bin/video-fps-analyzer`
- a desktop entry in `~/.local/share/applications/video-fps-analyzer.desktop`
- an icon in `~/.local/share/icons/hicolor/scalable/apps/video-fps-analyzer.svg`

The app will appear in the start menu under the Multimedia section using the name `Video FPS Analyzer`.

To remove the launcher later:

```bash
python install_linux_desktop.py --remove
```

## Shortcuts

- `Ctrl+O` — Open
- `Ctrl+E` — Export
- `Space` — Play / Pause
