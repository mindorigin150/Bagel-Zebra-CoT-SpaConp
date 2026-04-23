from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.plots.stage1_protocols import DEFAULT_METRICS, render_stage1_protocol_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Render stage-1 protocol comparison plots")
    parser.add_argument("--reports-root", default="experiments/probe/reports")
    parser.add_argument("--split", default="test")
    parser.add_argument("--variants", nargs="+", default=["image", "object_only"])
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    manifest = render_stage1_protocol_plots(
        reports_root=args.reports_root,
        split=args.split,
        variants=args.variants,
        metrics=args.metrics,
        output_dir=args.output_dir,
        formats=args.formats,
    )
    print(f"[plot_stage1_protocols] wrote figures to {manifest['output_dir']}")


if __name__ == "__main__":
    main()
