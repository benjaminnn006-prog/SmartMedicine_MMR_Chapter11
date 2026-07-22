#!/usr/bin/env python3
"""Run both Chapter 11 practices with one command."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT / "source_archive" / "MMR.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run both Chapter 11 practices.")
    parser.add_argument(
        "--zip",
        type=Path,
        default=DEFAULT_ZIP,
        help="Path to the legally obtained MMR.zip course archive.",
    )
    return parser.parse_args()


def run(script: Path, archive: Path) -> None:
    command = [sys.executable, str(script), "--zip", str(archive)]
    print(f"\n>>> {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=script.parents[1], check=True)


def main() -> None:
    args = parse_args()
    archive = args.zip.expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(
            f"MMR.zip was not found at {archive}. "
            "See source_archive/README.md for placement and checksum details."
        )

    run(ROOT / "01_Basic_Practice" / "scripts" / "run_all.py", archive)
    run(ROOT / "02_Advanced_Practice" / "scripts" / "run_all.py", archive)
    print("\nBoth Chapter 11 practices completed and verified.")


if __name__ == "__main__":
    main()

