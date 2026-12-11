"""Entry point used by PyInstaller to build ICMBrahzzer.exe."""

import sys

from icmbrahzzer.app import main

if __name__ == "__main__":
    sys.exit(main())
