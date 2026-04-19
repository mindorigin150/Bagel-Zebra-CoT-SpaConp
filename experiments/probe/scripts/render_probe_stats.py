#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from build_probe_dataset import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SOURCE_ROOT,
    build_original_category_stats_payload,
    build_selected_category_stats_payload,
    load_json,
    resolve_dataset_root,
    write_category_stats_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render probe dataset statistics for an existing co3d layout.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Source dataset root: /data1/interleaved-umm/original",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Dataset root or its parent directory. If a parent is given, /co3d is appended automatically.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    dataset_root = resolve_dataset_root(args.dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    split_metadata_path = dataset_root / "split_metadata.json"
    split_metadata = load_json(split_metadata_path) if split_metadata_path.is_file() else None
    selected_stats = build_selected_category_stats_payload(dataset_root, split_metadata)
    categories = sorted(selected_stats["categories"])
    original_stats = build_original_category_stats_payload(source_root, categories)
    write_category_stats_artifacts(dataset_root, original_stats, selected_stats)
    print(f"Rendered stats under {dataset_root}")


if __name__ == "__main__":
    main()
