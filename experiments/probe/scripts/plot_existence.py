from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    # Allow direct execution via `python experiments/probe/scripts/...py`
    # by explicitly exposing the repository root as an import root.
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.plots.existence import DEFAULT_METRICS, render_existence_plots


def main() -> None:
    """CLI entry point for existence plotting."""
    parser = argparse.ArgumentParser(description="Render publication-style existence probe plots")
    parser.add_argument("--report-root-image", required=True, help="Run directory for the image variant")
    parser.add_argument(
        "--report-root-object-only",
        default=None,
        help="Optional run directory for the object_only variant",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    args = parser.parse_args()

    manifest = render_existence_plots(
        report_root_image=args.report_root_image,
        report_root_object_only=args.report_root_object_only,
        split=args.split,
        metrics=args.metrics,
        output_dir=args.output_dir,
        formats=args.formats,
    )
    print(f"[plot_existence] wrote figures to {manifest['output_dir']}")


if __name__ == "__main__":
    main()
