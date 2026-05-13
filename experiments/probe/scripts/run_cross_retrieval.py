from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.tasks.cross_retrieval import run_cross_retrieval_eval
from experiments.probe.utils import load_yaml, prepare_runtime_config, write_run_metadata


def main() -> None:
    """CLI entry point for directed cross-modal retrieval on cached features."""
    parser = argparse.ArgumentParser(description="Run cross-modal retrieval metrics on cached probe features")
    parser.add_argument("--query-config", required=True)
    parser.add_argument("--gallery-config", required=True)
    parser.add_argument("--query-token-group", choices=("vit", "vae"), required=True)
    parser.add_argument("--gallery-token-group", choices=("vit", "vae"), required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    query_config = load_yaml(args.query_config)
    gallery_config = load_yaml(args.gallery_config)
    prepare_runtime_config(query_config, args.query_config, run_tag=args.run_tag)
    write_run_metadata(query_config)

    run_cross_retrieval_eval(
        query_config=query_config,
        gallery_config=gallery_config,
        query_token_group=args.query_token_group,
        gallery_token_group=args.gallery_token_group,
        split=args.split,
        name=args.name,
        query_config_path=args.query_config,
        gallery_config_path=args.gallery_config,
    )


if __name__ == "__main__":
    main()
