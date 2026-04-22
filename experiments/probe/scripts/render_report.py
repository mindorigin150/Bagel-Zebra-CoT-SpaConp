from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    # Allow direct execution via `python experiments/probe/scripts/...py`
    # by explicitly exposing the repository root as an import root.
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.reports.summary import render_summary
from experiments.probe.utils import load_yaml, prepare_runtime_config, write_run_metadata


def main() -> None:
    """CLI entry point for report aggregation."""
    parser = argparse.ArgumentParser(description="Aggregate probe reports into one summary JSON")
    parser.add_argument("--config", default="experiments/probe/configs/default_probe.yaml")
    parser.add_argument("--report-root", default=None)
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    if args.report_root is not None:
        render_summary(args.report_root)
        return

    prepare_runtime_config(config, args.config, run_tag=args.run_tag)
    write_run_metadata(config)
    render_summary(config["report"]["output_dir"])


if __name__ == "__main__":
    main()
