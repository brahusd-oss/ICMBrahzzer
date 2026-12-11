"""Start the ICMBrahzzer desktop app."""

import sys
from pathlib import Path


def _asset(name: str) -> Path:
    """Path of a bundled asset, both from source and inside the PyInstaller build."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / "assets" / name


def main() -> int:
    from .ui.tk_app import run

    return run()


if __name__ == "__main__":
    sys.exit(main())
