from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    # Allow direct execution via `python experiments/probe/scripts/...py`
    # by explicitly exposing the repository root as an import root.
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.tasks.existence import run_existence_eval
from experiments.probe.utils import load_yaml, prepare_runtime_config, write_run_metadata


def main() -> None:
    """CLI entry point for the training-free existence evaluation."""
    parser = argparse.ArgumentParser(description="Run existence metrics on cached probe features")
    parser.add_argument("--config", default="experiments/probe/configs/default_probe.yaml")
    parser.add_argument("--split", default=None)
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    prepare_runtime_config(config, args.config, run_tag=args.run_tag)
    write_run_metadata(config)
    run_existence_eval(config, split=args.split)


if __name__ == "__main__":
    main()
