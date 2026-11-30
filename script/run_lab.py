"""Run a repository Lab pipeline from a single entry point."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VALID_LABS = {"01", "02", "03", "04"}


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a Lab pipeline.")
    parser.add_argument("--lab", required=True, choices=sorted(VALID_LABS), help="Lab number")
    parser.add_argument("--fast", action="store_true", help="Use fast smoke settings when supported")
    parser.add_argument("--no-cv", action="store_true", help="Skip cross-validation for Lab 03")
    parser.add_argument("--run-id", default=None, help="Use an explicit run id")
    parser.add_argument("--dataset", choices=["dataset1", "dataset2", "all"], default="all")
    parser.add_argument("--mode", choices=["full", "standard", "quick"], default="full")
    parser.add_argument("--bundle-docs", action="store_true", help="Synchronize standalone documentation assets")
    return parser


def main() -> int:
    parser = parse_args()
    args = parser.parse_args()
    lab_dir = ROOT / "script" / f"lab{args.lab}"

    if args.lab == "03":
        command = [sys.executable, str(lab_dir / "run_lab03.py")]
        if args.fast:
            command.append("--fast")
        if args.no_cv:
            command.append("--no-cv")
        if args.run_id:
            command.extend(["--run-id", args.run_id])
    elif args.lab == "01":
        command = [sys.executable, str(lab_dir / "run_lab01.py")]
        if args.bundle_docs:
            command.append("--bundle-docs")
    elif args.lab == "02":
        command = [sys.executable, str(lab_dir / "run_lab02.py"),
                   "--dataset", args.dataset, "--mode", args.mode]
        if args.bundle_docs:
            command.append("--bundle-docs")
    else:
        command = [sys.executable, str(lab_dir / "run_lab04.py")]
        if args.bundle_docs:
            command.append("--bundle-docs")

    return subprocess.call(command, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
