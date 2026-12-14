"""Download and cache Practical-RIFE model packages."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Callable

ProgressCallback = Callable[[str], None]

# Official Practical-RIFE Google Drive IDs (MIT, same as upstream).
RIFE_MODELS: dict[str, str] = {
    "4.25": "1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg",
    "4.26": "1gViYvvQrtETBgU1w8axZSsr7YUuw31uy",
}

DEFAULT_RIFE_MODEL = "4.25"


def rife_cache_root() -> Path:
    return Path.home() / ".cache" / "video-fps" / "rife"


def model_dir(version: str) -> Path:
    return rife_cache_root() / version / "train_log"


def _is_ready(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_weights = (path / "flownet.pkl").is_file()
    has_model = (path / "RIFE_HDv3.py").is_file()
    return has_weights and has_model


def _find_train_log_source(extract_root: Path) -> Path | None:
    """Locate a directory that contains flownet.pkl after extraction."""
    direct = extract_root / "flownet.pkl"
    if direct.is_file():
        return extract_root

    nested = extract_root / "train_log"
    if (nested / "flownet.pkl").is_file():
        return nested

    matches = list(extract_root.rglob("flownet.pkl"))
    if not matches:
        return None
    return matches[0].parent


def _install_from_extract(extract_root: Path, destination: Path) -> None:
    source = _find_train_log_source(extract_root)
    if source is None:
        raise RuntimeError(
            "Downloaded RIFE archive did not contain flownet.pkl. "
            "Try another model version or re-download."
        )

    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)

    if not _is_ready(destination):
        raise RuntimeError(
            f"RIFE model install incomplete at {destination}. "
            "Expected RIFE_HDv3.py and flownet.pkl."
        )


def ensure_rife_model(
    version: str = DEFAULT_RIFE_MODEL,
    *,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Ensure model files exist under the cache; download on first use.

    Returns the train_log directory path suitable for Model.load_model().
    """
    if version not in RIFE_MODELS:
        known = ", ".join(sorted(RIFE_MODELS))
        raise ValueError(f"Unknown RIFE model '{version}'. Choose one of: {known}")

    destination = model_dir(version)
    if _is_ready(destination):
        return destination

    file_id = RIFE_MODELS[version]
    cache_root = rife_cache_root() / version
    cache_root.mkdir(parents=True, exist_ok=True)
    archive_path = cache_root / f"rife-{version}.zip"
    extract_root = cache_root / "_extract"

    def report(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "Downloading RIFE models requires the 'gdown' package. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    report(f"Downloading RIFE {version}…")
    url = f"https://drive.google.com/uc?id={file_id}"
    try:
        # quiet=True avoids tqdm console hooks that can misbehave under Qt.
        gdown.download(url, str(archive_path), quiet=True, fuzzy=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download RIFE {version} weights from Google Drive: {exc}"
        ) from exc
    if not archive_path.is_file() or archive_path.stat().st_size < 1024:
        raise RuntimeError(
            f"Failed to download RIFE {version} weights from Google Drive."
        )

    report(f"Extracting RIFE {version}…")
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(extract_root)

    _install_from_extract(extract_root, destination)

    shutil.rmtree(extract_root, ignore_errors=True)
    report(f"RIFE {version} ready")
    return destination
