"""Entry point used by PyInstaller to build ICMBrahzzer Leak Finder.exe."""

import sys

from icmbrahzzer.leaks.app import main

if __name__ == "__main__":
    sys.exit(main())
