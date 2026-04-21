#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Image, Value
from tqdm import tqdm

from build_probe_dataset import (
    DEFAULT_OUTPUT_ROOT,
    IMAGE_SUFFIXES,
    DEPTH_SUFFIXES,
    is_sequence_dir,
    iter_media_files,
    load_json,
    resolve_dataset_root,
    utc_now,
    write_category_stats_artifacts,
)


DEFAULT_PARQUET_ROOT = Path("experiments/probe/datasets/co3d_parquet")
SPLITS = ("train", "val", "test")
FRAME_COUNT = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the probe co3d layout into Parquet shards.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Input dataset root, or its parent directory if you pass experiments/probe/datasets.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_PARQUET_ROOT,
        help="Output parquet root, or its parent directory if you pass experiments/probe/datasets.",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category subset for export and validation.",
    )
    parser.add_argument(
        "--rows-per-shard",
        type=int,
        default=64,
        help="Maximum number of sequence rows stored in each parquet shard.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove the output root before exporting.",
    )
    return parser.parse_args()


def resolve_parquet_root(output_root: Path) -> Path:
    resolved = output_root.resolve()
    if resolved.name == "co3d_parquet":
        return resolved
    return resolved / "co3d_parquet"


def ensure_clean_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"{output_root} already exists. Use --overwrite to rebuild.")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


def compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def parquet_features() -> Features:
    feature_dict: dict[str, Any] = {
        "split": Value("string"),
        "category": Value("string"),
        "sequence_name": Value("string"),
        "camera_source": Value("string"),
        "available_frame_count": Value("int32"),
        "selected_frame_count": Value("int32"),
        "quality_score": Value("float32"),
        "total_span_deg": Value("float32"),
        "max_slot_error_deg": Value("float32"),
        "rmse_slot_error_deg": Value("float32"),
        "sweep_deg": Value("float32"),
        "monotonicity": Value("float32"),
        "frame_annotations_available": Value("bool"),
        "sequence_annotations_available": Value("bool"),
        "camera_poses_available": Value("bool"),
    }
    for prefix in ("image", "mask", "depth", "object_only"):
        for idx in range(FRAME_COUNT):
            feature_dict[f"{prefix}_{idx}"] = Image()
    feature_dict.update(
        {
            "camera_poses_npz": Value("binary"),
            "selected_frames_json": Value("string"),
            "trajectory_metrics_json": Value("string"),
            "sequence_annotation_json": Value("string"),
            "frame_annotations_json": Value("string"),
        }
    )
    return Features(feature_dict)


def load_category_annotation_maps(category_root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    frame_annotations_path = category_root / "frame_annotations.json"
    sequence_annotations_path = category_root / "sequence_annotations.json"

    frame_annotations_by_sequence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sequence_annotations_by_sequence: dict[str, dict[str, Any]] = {}

    if frame_annotations_path.is_file():
        for item in load_json(frame_annotations_path):
            frame_annotations_by_sequence[item["sequence_name"]].append(item)

    if sequence_annotations_path.is_file():
        for item in load_json(sequence_annotations_path):
            sequence_annotations_by_sequence[item["sequence_name"]] = item

    return frame_annotations_by_sequence, sequence_annotations_by_sequence


def collect_split_items(
    dataset_root: Path,
    categories_filter: set[str] | None,
) -> tuple[dict[str, list[tuple[str, Path]]], dict[tuple[str, str], tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]]]:
    split_items: dict[str, list[tuple[str, Path]]] = {split: [] for split in SPLITS}
    annotation_cache: dict[tuple[str, str], tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]] = {}

    for split in SPLITS:
        split_root = dataset_root / split
        if not split_root.is_dir():
            continue
        category_dirs = sorted(path for path in split_root.iterdir() if path.is_dir())
        for category_dir in category_dirs:
            if categories_filter and category_dir.name not in categories_filter:
                continue
            annotation_cache[(split, category_dir.name)] = load_category_annotation_maps(category_dir)
            sequence_dirs = sorted(
                path for path in category_dir.iterdir() if is_sequence_dir(path)
            )
            split_items[split].extend((category_dir.name, path) for path in sequence_dirs)

    return split_items, annotation_cache


def resolve_media_bundle(sequence_dir: Path) -> dict[str, dict[str, Path]]:
    return {
        "image": iter_media_files(sequence_dir / "images", IMAGE_SUFFIXES),
        "mask": iter_media_files(sequence_dir / "masks", IMAGE_SUFFIXES),
        "depth": iter_media_files(sequence_dir / "depth", DEPTH_SUFFIXES),
        "object_only": iter_media_files(sequence_dir / "object_only", IMAGE_SUFFIXES),
    }


def encode_image_column(path: Path, logical_path: str) -> dict[str, Any]:
    return {
        "bytes": path.read_bytes(),
        "path": logical_path,
    }


def build_sequence_row(
    split: str,
    category: str,
    sequence_dir: Path,
    frame_annotations_by_sequence: dict[str, list[dict[str, Any]]],
    sequence_annotations_by_sequence: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    sequence_name = sequence_dir.name
    selected_payload = load_json(sequence_dir / "selected_frames.json")
    media_bundle = resolve_media_bundle(sequence_dir)
    selected_frames = selected_payload["selected_frames"]
    if len(selected_frames) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} frames for {sequence_dir}, got {len(selected_frames)}")

    row: dict[str, Any] = {
        "split": split,
        "category": category,
        "sequence_name": sequence_name,
        "camera_source": str(selected_payload["camera_source"]),
        "available_frame_count": int(selected_payload["available_frame_count"]),
        "selected_frame_count": int(selected_payload["selected_frame_count"]),
        "quality_score": float(selected_payload["quality_score"]),
        "total_span_deg": float(selected_payload["total_span_deg"]),
        "max_slot_error_deg": float(selected_payload["max_slot_error_deg"]),
        "rmse_slot_error_deg": float(selected_payload["rmse_slot_error_deg"]),
        "sweep_deg": float(selected_payload["sweep_deg"]),
        "monotonicity": float(selected_payload["monotonicity"]),
        "frame_annotations_available": bool(selected_payload.get("frame_annotations_available", False)),
        "sequence_annotations_available": bool(selected_payload.get("sequence_annotations_available", False)),
    }

    for idx, frame_item in enumerate(selected_frames):
        frame_name = frame_item["frame_name"]
        image_path = media_bundle["image"][frame_name]
        mask_path = media_bundle["mask"][frame_name]
        depth_path = media_bundle["depth"][frame_name]
        object_only_path = media_bundle["object_only"][frame_name]
        base_rel = f"{split}/{category}/{sequence_name}"
        row[f"image_{idx}"] = encode_image_column(image_path, f"{base_rel}/images/{image_path.name}")
        row[f"mask_{idx}"] = encode_image_column(mask_path, f"{base_rel}/masks/{mask_path.name}")
        row[f"depth_{idx}"] = encode_image_column(depth_path, f"{base_rel}/depth/{depth_path.name}")
        row[f"object_only_{idx}"] = encode_image_column(
            object_only_path,
            f"{base_rel}/object_only/{object_only_path.name}",
        )

    camera_pose_path = sequence_dir / "camera_poses.npz"
    row["camera_poses_available"] = camera_pose_path.is_file()
    row["camera_poses_npz"] = camera_pose_path.read_bytes() if camera_pose_path.is_file() else b""

    row["selected_frames_json"] = compact_json(selected_payload)
    row["trajectory_metrics_json"] = compact_json(selected_payload.get("trajectory_metrics", {}))
    row["sequence_annotation_json"] = compact_json(sequence_annotations_by_sequence.get(sequence_name))
    row["frame_annotations_json"] = compact_json(frame_annotations_by_sequence.get(sequence_name, []))
    return row


def filter_original_stats_payload(payload: dict[str, Any], categories: set[str] | None) -> dict[str, Any]:
    selected_categories = categories or set(payload["categories"])
    filtered_categories = {
        category: value
        for category, value in payload["categories"].items()
        if category in selected_categories
    }
    total_sequences = sum(int(item["sequences_on_disk"]) for item in filtered_categories.values())
    return {
        "created_at_utc": utc_now(),
        "source_root": payload.get("source_root"),
        "summary": {
            "num_categories": len(filtered_categories),
            "total_sequences_on_disk": total_sequences,
        },
        "categories": dict(sorted(filtered_categories.items())),
    }


def filter_selected_stats_payload(
    payload: dict[str, Any],
    categories: set[str] | None,
    dataset_root: Path,
) -> dict[str, Any]:
    selected_categories = categories or set(payload["categories"])
    filtered_categories = {
        category: value
        for category, value in payload["categories"].items()
        if category in selected_categories
    }
    summary: dict[str, Any] = {
        "num_categories": len(filtered_categories),
        "total_selected_sequences": sum(int(item["selected_sequences"]) for item in filtered_categories.values()),
    }
    if filtered_categories and all("total_sequences_on_disk" in item for item in filtered_categories.values()):
        summary["total_sequences_on_disk"] = sum(
            int(item["total_sequences_on_disk"]) for item in filtered_categories.values()
        )
    if filtered_categories and all("valid_sequences" in item for item in filtered_categories.values()):
        summary["total_valid_sequences"] = sum(
            int(item["valid_sequences"]) for item in filtered_categories.values()
        )
    return {
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "summary": summary,
        "categories": dict(sorted(filtered_categories.items())),
    }


def write_parquet_readme(
    output_root: Path,
    original_stats: dict[str, Any],
    selected_stats: dict[str, Any],
    shard_counts: dict[str, int],
    rows_per_shard: int,
) -> None:
    summary = selected_stats["summary"]
    readme_text = f"""---
configs:
  - config_name: default
    data_files:
      - split: train
        path: train-*.parquet
      - split: validation
        path: val-*.parquet
      - split: test
        path: test-*.parquet
---

# Probe CO3D Parquet Export

This directory contains a Parquet export of the probe-ready CO3D subset.

## Summary

- Source layout: `experiments/probe/datasets/co3d`
- Export layout: `experiments/probe/datasets/co3d_parquet`
- Row unit: one sequence with exactly 8 selected frames
- Categories: {summary["num_categories"]}
- Selected sequences: {summary["total_selected_sequences"]}
- Original on-disk sequences: {original_stats["summary"]["total_sequences_on_disk"]}
- Valid sequences before per-category truncation: {summary.get("total_valid_sequences", "N/A")}
- Rows per shard: {rows_per_shard}
- Shards: train={shard_counts.get("train", 0)}, val={shard_counts.get("val", 0)}, test={shard_counts.get("test", 0)}

## Column Overview

- Scalar metadata:
  `split`, `category`, `sequence_name`, `camera_source`,
  `available_frame_count`, `selected_frame_count`, `quality_score`,
  `total_span_deg`, `max_slot_error_deg`, `rmse_slot_error_deg`,
  `sweep_deg`, `monotonicity`
- Frame media columns:
  `image_0..7`, `mask_0..7`, `depth_0..7`, `object_only_0..7`
- Additional metadata:
  `camera_poses_npz`, `selected_frames_json`,
  `trajectory_metrics_json`, `sequence_annotation_json`,
  `frame_annotations_json`

## Loading Example

```python
from io import BytesIO
import json
import numpy as np
from datasets import load_dataset

ds = load_dataset(
    "parquet",
    data_files={{
        "train": "train-*.parquet",
        "validation": "val-*.parquet",
        "test": "test-*.parquet",
    }},
)

sample = ds["train"][0]
image0 = sample["image_0"]
mask0 = sample["mask_0"]
depth0 = sample["depth_0"]
object_only0 = sample["object_only_0"]

selected_frames = json.loads(sample["selected_frames_json"])
sequence_annotation = json.loads(sample["sequence_annotation_json"])
frame_annotations = json.loads(sample["frame_annotations_json"])
camera_poses = np.load(BytesIO(sample["camera_poses_npz"]))
```

## Notes

- All media columns are embedded in the Parquet shards, so the export is self-contained.
- `selected_frames_json` is the exact per-sequence metadata produced by the probe builder.
- `assets/` contains the category distribution figures copied from the source export.
- Verify the upstream dataset redistribution terms and set the final Hugging Face metadata before publishing.
"""
    (output_root / "README.md").write_text(readme_text, encoding="utf-8")


def export_split_to_parquet(
    split: str,
    items: list[tuple[str, Path]],
    annotation_cache: dict[tuple[str, str], tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]],
    output_root: Path,
    rows_per_shard: int,
    features: Features,
) -> int:
    if not items:
        return 0

    num_shards = int(math.ceil(len(items) / rows_per_shard))
    shard_width = max(5, len(str(max(num_shards - 1, 0))))
    split_bar = tqdm(total=len(items), desc=f"Export {split}", dynamic_ncols=True, mininterval=1.0)
    try:
        for shard_idx in range(num_shards):
            start = shard_idx * rows_per_shard
            end = min(start + rows_per_shard, len(items))
            shard_rows: list[dict[str, Any]] = []
            for category, sequence_dir in items[start:end]:
                frame_annotations_by_sequence, sequence_annotations_by_sequence = annotation_cache[(split, category)]
                shard_rows.append(
                    build_sequence_row(
                        split=split,
                        category=category,
                        sequence_dir=sequence_dir,
                        frame_annotations_by_sequence=frame_annotations_by_sequence,
                        sequence_annotations_by_sequence=sequence_annotations_by_sequence,
                    )
                )
                split_bar.update(1)

            dataset = Dataset.from_list(shard_rows, features=features)
            shard_name = f"{split}-{shard_idx:0{shard_width}d}-of-{num_shards:0{shard_width}d}.parquet"
            dataset.to_parquet(str(output_root / shard_name))
    finally:
        split_bar.close()
    return num_shards


def main() -> None:
    args = parse_args()
    dataset_root = resolve_dataset_root(args.dataset_root)
    output_root = resolve_parquet_root(args.output_root)
    if args.rows_per_shard <= 0:
        raise ValueError("--rows-per-shard must be positive")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    categories_filter = set(args.categories) if args.categories else None
    ensure_clean_output_root(output_root, overwrite=args.overwrite)

    split_items, annotation_cache = collect_split_items(dataset_root, categories_filter)
    features = parquet_features()
    shard_counts: dict[str, int] = {}
    for split in SPLITS:
        shard_counts[split] = export_split_to_parquet(
            split=split,
            items=split_items[split],
            annotation_cache=annotation_cache,
            output_root=output_root,
            rows_per_shard=args.rows_per_shard,
            features=features,
        )

    original_stats_payload = load_json(dataset_root / "original_category_stats.json")
    selected_stats_payload = load_json(dataset_root / "selected_category_stats.json")
    original_stats = filter_original_stats_payload(original_stats_payload, categories_filter)
    selected_stats = filter_selected_stats_payload(selected_stats_payload, categories_filter, output_root)
    write_category_stats_artifacts(output_root, original_stats, selected_stats)
    write_parquet_readme(
        output_root=output_root,
        original_stats=original_stats,
        selected_stats=selected_stats,
        shard_counts=shard_counts,
        rows_per_shard=args.rows_per_shard,
    )
    print(f"Exported parquet dataset to {output_root}")


if __name__ == "__main__":
    main()
