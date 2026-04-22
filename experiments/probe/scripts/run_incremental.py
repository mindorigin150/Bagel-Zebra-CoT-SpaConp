from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    # Allow direct execution via `python experiments/probe/scripts/...py`
    # by explicitly exposing the repository root as an import root.
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.adapters.encoder import ProbeBackboneAdapter
from experiments.probe.adapters.loader import load_probe_model_bundle
from experiments.probe.tasks.incremental import run_incremental_eval
from experiments.probe.utils import load_yaml, prepare_runtime_config, write_run_metadata


def main() -> None:
    """CLI entry point for incremental cache-based probe experiments."""
    parser = argparse.ArgumentParser(description="Run incremental cache probe experiments")
    parser.add_argument("--config", default="experiments/probe/configs/default_probe.yaml")
    parser.add_argument("--split", default=None)
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    prepare_runtime_config(config, args.config, run_tag=args.run_tag)
    write_run_metadata(config)
    bundle = load_probe_model_bundle(**config["model"])
    adapter = ProbeBackboneAdapter(bundle)
    run_incremental_eval(config, adapter, split=args.split)


if __name__ == "__main__":
    main()
