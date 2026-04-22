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
from experiments.probe.tasks.extraction import extract_incremental_features, extract_joint_features, extract_static_features
from experiments.probe.utils import load_yaml, prepare_runtime_config, write_run_metadata


def main() -> None:
    """CLI entry point for static and joint feature extraction."""
    parser = argparse.ArgumentParser(description="Extract static or joint probe features")
    parser.add_argument("--config", default="experiments/probe/configs/default_probe.yaml")
    parser.add_argument("--mode", choices=("static", "joint", "incremental"), default="static")
    parser.add_argument("--split", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--context-size", type=int, default=None)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    prepare_runtime_config(config, args.config, run_tag=args.run_tag)
    write_run_metadata(config)
    bundle = load_probe_model_bundle(**config["model"])
    adapter = ProbeBackboneAdapter(bundle)

    if args.mode == "static":
        extract_static_features(
            config,
            adapter,
            splits=(args.split,) if args.split else tuple(config["data"].get("splits", [])),
            overwrite=args.overwrite,
            shard_rank=args.shard_rank,
            shard_count=args.shard_count,
        )
    elif args.mode == "joint":
        split = args.split or config["existence"]["split"]
        extract_joint_features(
            config,
            adapter,
            split=split,
            context_size=args.context_size,
            overwrite=args.overwrite,
            shard_rank=args.shard_rank,
            shard_count=args.shard_count,
        )
    else:
        extract_incremental_features(
            config,
            adapter,
            splits=(args.split,) if args.split else tuple(config["data"].get("splits", [])),
            overwrite=args.overwrite,
            shard_rank=args.shard_rank,
            shard_count=args.shard_count,
        )


if __name__ == "__main__":
    main()
