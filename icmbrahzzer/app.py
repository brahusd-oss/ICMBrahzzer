"""Start the ICMBrahzzer desktop app."""

import sys
from pathlib import Path


def _asset(name: str) -> Path:
    """Path of a bundled asset, both from source and inside the PyInstaller .exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / "assets" / name


def main() -> int:
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from .ui.main_window import APP, MainWindow
    from .ui.theme import STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    app.setOrganizationName("Brah Studios")
    app.setStyle("Fusion")
    font = QFont("Segoe UI", 9)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)
    icon = _asset("icon.ico")
    if icon.exists():
        from PySide6.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon)))
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
