from __future__ import annotations

import argparse
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

APP_ID = "video-fps-analyzer"
APP_NAME = "Video FPS Analyzer"
APP_COMMENT = "Estimate effective video FPS and write lower-FPS copies"
APP_WM_CLASS = "VideoFPSAnalyzer"
VIDEO_MIME_TYPES = [
    "video/mp4",
    "video/x-matroska",
    "video/x-msvideo",
    "video/quicktime",
    "video/webm",
    "video/x-m4v",
]


def build_launcher_script(repo_root: Path, python_path: Path) -> str:
    app_path = repo_root / "app.py"
    return "\n".join(
        [
            "#!/usr/bin/env sh",
            "set -eu",
            f"cd {shlex.quote(str(repo_root))}",
            f"exec {shlex.quote(str(python_path))} {shlex.quote(str(app_path))} \"$@\"",
            "",
        ]
    )


def build_desktop_entry(launcher_path: Path) -> str:
    mime_types = ";".join(VIDEO_MIME_TYPES) + ";"
    return "\n".join(
        [
            "[Desktop Entry]",
            "Version=1.0",
            "Type=Application",
            f"Name={APP_NAME}",
            f"Comment={APP_COMMENT}",
            f"Exec={launcher_path} %F",
            f"TryExec={launcher_path}",
            f"Icon={APP_ID}",
            "Terminal=false",
            "StartupNotify=true",
            f"StartupWMClass={APP_WM_CLASS}",
            "Categories=AudioVideo;Video;",
            "Keywords=video;fps;frame rate;analysis;multimedia;",
            f"MimeType={mime_types}",
            "",
        ]
    )


def detect_python(repo_root: Path) -> Path:
    venv_python = repo_root / ".venv" / "bin" / "python"
    if venv_python.exists():
        return venv_python
    return Path(sys.executable)


def refresh_desktop_database(applications_dir: Path, icon_theme_dir: Path) -> None:
    update_desktop_database = shutil.which("update-desktop-database")
    if update_desktop_database:
        subprocess.run([update_desktop_database, str(applications_dir)], check=False)

    gtk_update_icon_cache = shutil.which("gtk-update-icon-cache")
    if gtk_update_icon_cache and icon_theme_dir.exists():
        subprocess.run([gtk_update_icon_cache, "-q", "-t", str(icon_theme_dir)], check=False)


def install() -> None:
    repo_root = Path(__file__).resolve().parent
    python_path = detect_python(repo_root)
    home = Path.home()

    launcher_dir = home / ".local" / "bin"
    applications_dir = home / ".local" / "share" / "applications"
    icon_dir = home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps"
    icon_theme_dir = home / ".local" / "share" / "icons" / "hicolor"

    launcher_dir.mkdir(parents=True, exist_ok=True)
    applications_dir.mkdir(parents=True, exist_ok=True)
    icon_dir.mkdir(parents=True, exist_ok=True)

    launcher_path = launcher_dir / APP_ID
    desktop_path = applications_dir / f"{APP_ID}.desktop"
    source_icon_path = repo_root / "video_fps" / "assets" / f"{APP_ID}.svg"
    target_icon_path = icon_dir / f"{APP_ID}.svg"

    if not source_icon_path.exists():
        raise FileNotFoundError(f"Missing icon asset: {source_icon_path}")

    launcher_path.write_text(build_launcher_script(repo_root, python_path), encoding="utf-8")
    launcher_path.chmod(
        stat.S_IRUSR
        | stat.S_IWUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )

    desktop_path.write_text(build_desktop_entry(launcher_path), encoding="utf-8")
    desktop_path.chmod(
        stat.S_IRUSR
        | stat.S_IWUSR
        | stat.S_IRGRP
        | stat.S_IROTH
    )

    shutil.copy2(source_icon_path, target_icon_path)
    refresh_desktop_database(applications_dir, icon_theme_dir)

    print(f"Installed launcher: {launcher_path}")
    print(f"Installed desktop entry: {desktop_path}")
    print(f"Installed icon: {target_icon_path}")
    print("You may need to log out and back in if Linux Mint does not refresh the menu immediately.")


def remove() -> None:
    home = Path.home()
    launcher_path = home / ".local" / "bin" / APP_ID
    desktop_path = home / ".local" / "share" / "applications" / f"{APP_ID}.desktop"
    icon_path = home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / f"{APP_ID}.svg"
    applications_dir = home / ".local" / "share" / "applications"
    icon_theme_dir = home / ".local" / "share" / "icons" / "hicolor"

    removed_any = False
    for path in (launcher_path, desktop_path, icon_path):
        if path.exists():
            path.unlink()
            print(f"Removed: {path}")
            removed_any = True

    refresh_desktop_database(applications_dir, icon_theme_dir)

    if not removed_any:
        print("Nothing to remove.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install or remove the Linux desktop integration for Video FPS Analyzer."
    )
    parser.add_argument(
        "--remove",
        action="store_true",
        help="Remove the user-level launcher, desktop file, and icon.",
    )
    args = parser.parse_args()

    if args.remove:
        remove()
    else:
        install()


if __name__ == "__main__":
    main()
