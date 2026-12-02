"""Shortcut: `python maca.py <perintah>` (tanpa perlu `pip install -e .`)."""
import sys

from backend.cli import main

if __name__ == "__main__":
    sys.exit(main())
