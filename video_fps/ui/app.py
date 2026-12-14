from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from video_fps.ui.main_window import MainWindow


def main(initial_path: str | None = None) -> None:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Video FPS Analyzer")
    app.setOrganizationName("Video FPS")

    font = QFont("IBM Plex Sans")
    if not font.exactMatch():
        font = QFont("Noto Sans")
    font.setPointSize(11)
    app.setFont(font)

    window = MainWindow(initial_path=initial_path)
    window.showMaximized()
    sys.exit(app.exec())
