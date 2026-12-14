"""End-to-end training entry point for the v21 Predictor and Loop seed pool."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from course_repro import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.json")
    parser.add_argument("--dry-run", action="store_true", help="Print reproduction pipeline without executing")
    args = parser.parse_args()

    settings = json.loads(args.config.read_text(encoding="utf-8"))
    seed = settings["seed"]
    if os.environ.get("PYTHONHASHSEED") and os.environ.get("PYTHONHASHSEED") != str(seed):
        raise ValueError(f"Expected PYTHONHASHSEED={seed}")
    versions = seed_all(seed, deterministic=settings.get("deterministic", False))

    root = Path(__file__).resolve().parents[1]
    script = root / "training" / "run_train_v21.sh"
    if args.dry_run:
        print(json.dumps({"status": "dry_run", "script": str(script), "environment": versions}, indent=2))
        return

    subprocess.run(["bash", str(script)], cwd=str(root), check=True)
    print(json.dumps({"status": "completed", "script": str(script), "environment": versions}))


if __name__ == "__main__":
    main()
