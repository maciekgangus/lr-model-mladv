#!/usr/bin/env python3
"""Pobierz korpus treningowy P0 dla LR model (entry point w rootcie repo).

Użycie:
    uv run --with huggingface_hub --with datasets python download.py
    uv run --with huggingface_hub --with datasets python download.py -- --list
    # tylko wybrane źródło + budżet:
    uv run --with huggingface_hub --with datasets python download.py -- --only iam_line

To cienki wrapper na scripts/download_p0.py — szczegóły (źródła, licencje,
statusy, blockery): data/raw/REGISTRY.md.
Wymaga HF_TOKEN, żeby odblokować gated repos.
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "scripts" / "download_p0.py"
    args = sys.argv[1:]
    if args[:1] == ["--"]:  # allow `download.py -- --list` (uv-style passthrough)
        args = args[1:]
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name="__main__")
