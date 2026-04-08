#!/usr/bin/env python3
"""Generate synthetic document images for OCR testing.

Thin wrapper around ``synthetic_data/generate_images.py``.  Run with no args to
generate all configured document images, or pass ``--help`` for options.

Usage:
    python scripts/create_ocr_sample.py                  # all documents & variants
    python scripts/create_ocr_sample.py --type invoice   # invoices only
    python scripts/create_ocr_sample.py --variant clean  # clean variants only
    python scripts/create_ocr_sample.py --list           # list available options
"""

import subprocess
import sys
from pathlib import Path

GENERATOR = Path(__file__).resolve().parent.parent / "synthetic_data" / "generate_images.py"


def main():
    args = [sys.executable, str(GENERATOR)] + sys.argv[1:]
    sys.exit(subprocess.call(args))


if __name__ == "__main__":
    main()
