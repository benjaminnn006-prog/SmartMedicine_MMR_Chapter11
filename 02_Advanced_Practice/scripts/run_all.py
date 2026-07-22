"""Run data preparation, training, reloaded inference, and verification."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_ROOT / "scripts"


def run(command: list[str]) -> None:
    print(f"\n> {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete advanced practice.")
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "source_archive" / "MMR.zip",
        help="Path to the supplied MMR.zip archive",
    )
    args = parser.parse_args()

    run(
        [
            sys.executable,
            str(SCRIPT_DIR / "prepare_advanced_data.py"),
            "--zip",
            str(args.zip),
        ]
    )
    run([sys.executable, str(SCRIPT_DIR / "train_advanced_model.py")])
    run([sys.executable, str(SCRIPT_DIR / "run_advanced_inference.py")])
    run([sys.executable, str(SCRIPT_DIR / "audit_overfitting.py")])
    run([sys.executable, str(SCRIPT_DIR / "verify_advanced_experiment.py")])
    print("\nThe complete advanced practice finished successfully.")


if __name__ == "__main__":
    main()
