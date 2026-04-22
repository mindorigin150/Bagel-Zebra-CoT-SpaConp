from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

from experiments.probe.data.parquet_backend import load_parquet_dataset_index
from experiments.probe.schemas import DataBackend, DatasetIndex, IndexedFrame, IndexedPair


def _bucketize_gap(view_gap_deg: float) -> str:
    """Map relative yaw difference into the coarse probe buckets."""
    if view_gap_deg <= 55.0:
        return "small"
    if view_gap_deg <= 105.0:
        return "medium"
    return "large"


def infer_data_backend(dataset_root: Path, backend: str | None = None) -> DataBackend:
    """Resolve which dataset reader should back the probe pipeline."""
    if backend is not None:
        normalized = str(backend)
        if normalized not in {"co3d", "co3d_parquet"}:
            raise ValueError(f"Unsupported probe data backend: {backend}")
        return normalized  # type: ignore[return-value]

    has_parquet_shards = (
        any(dataset_root.glob("train-*.parquet"))
        or any(dataset_root.glob("val-*.parquet"))
        or any(dataset_root.glob("test-*.parquet"))
    )
    if has_parquet_shards:
        return "co3d_parquet"
    return "co3d"


def load_directory_dataset_index(dataset_root: Path, splits: Iterable[str]) -> DatasetIndex:
    """Read the directory-form probe dataset into an in-memory index."""
    frames = {}
    frames_by_split = defaultdict(list)
    frames_by_sequence = defaultdict(list)
    frames_by_category = defaultdict(list)

    split_metadata_path = dataset_root / "split_metadata.json"
    split_metadata = {}
    if split_metadata_path.is_file():
        split_metadata = json.loads(split_metadata_path.read_text())

    for split in splits:
        split_root = dataset_root / split
        if not split_root.is_dir():
            continue
        for category_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
            for sequence_dir in sorted(path for path in category_dir.iterdir() if path.is_dir()):
                selected_frames_path = sequence_dir / "selected_frames.json"
                if not selected_frames_path.is_file():
                    continue
                selected_payload = json.loads(selected_frames_path.read_text())
                for frame_item in selected_payload["selected_frames"]:
                    frame_name = frame_item["frame_name"]
                    suffix = Path(frame_name).suffix or ".jpg"
                    image_path = sequence_dir / "images" / f"{frame_name}{suffix}"
                    if not image_path.is_file():
                        image_candidates = list((sequence_dir / "images").glob(f"{frame_name}.*"))
                        if not image_candidates:
                            continue
                        image_path = image_candidates[0]

                    mask_candidates = list((sequence_dir / "masks").glob(f"{frame_name}.*"))
                    depth_candidates = list((sequence_dir / "depth").glob(f"{frame_name}.*"))
                    object_only_path = sequence_dir / "object_only" / f"{frame_name}.png"
                    if not object_only_path.is_file():
                        object_candidates = list((sequence_dir / "object_only").glob(f"{frame_name}.*"))
                        object_only_path = object_candidates[0] if object_candidates else image_path

                    indexed_frame = IndexedFrame(
                        backend="co3d",
                        split=split,
                        category=category_dir.name,
                        sequence_name=sequence_dir.name,
                        frame_name=frame_name,
                        slot_index=int(frame_item["slot_index"]),
                        relative_yaw_deg=float(frame_item["relative_yaw_deg"]),
                        target_yaw_deg=float(frame_item["target_yaw_deg"]),
                        image_path=image_path,
                        object_only_path=object_only_path,
                        mask_path=mask_candidates[0] if mask_candidates else image_path,
                        depth_path=depth_candidates[0] if depth_candidates else image_path,
                        selected_frames_path=selected_frames_path,
                        sequence_dir=sequence_dir,
                        camera_source=str(selected_payload["camera_source"]),
                        frame_annotations_available=bool(selected_payload.get("frame_annotations_available", False)),
                        sequence_annotations_available=bool(selected_payload.get("sequence_annotations_available", False)),
                    )
                    frames[indexed_frame.frame_id] = indexed_frame
                    frames_by_split[split].append(indexed_frame.frame_id)
                    frames_by_sequence[indexed_frame.sequence_id].append(indexed_frame.frame_id)
                    frames_by_category[indexed_frame.category].append(indexed_frame.frame_id)

    return DatasetIndex(
        backend="co3d",
        dataset_root=dataset_root,
        frames=frames,
        frames_by_split={key: tuple(value) for key, value in frames_by_split.items()},
        frames_by_sequence={key: tuple(value) for key, value in frames_by_sequence.items()},
        frames_by_category={key: tuple(value) for key, value in frames_by_category.items()},
        split_metadata=split_metadata,
    )


def load_dataset_index(
    dataset_root: str | Path,
    splits: Optional[Iterable[str]] = None,
    backend: str | None = None,
) -> DatasetIndex:
    """Read the prepared probe dataset into an in-memory index."""
    dataset_root = Path(dataset_root).resolve()
    splits = tuple(splits or ("train", "val", "test"))
    resolved_backend = infer_data_backend(dataset_root, backend=backend)

    if resolved_backend == "co3d":
        return load_directory_dataset_index(dataset_root, splits)
    return load_parquet_dataset_index(dataset_root, splits)


def build_same_different_pairs(
    dataset_index: DatasetIndex,
    split: str,
    hard_negative_limit: int = 8,
) -> list[IndexedPair]:
    """Build same-instance positives and same-category hard negatives."""
    pairs = []
    split_frame_ids = dataset_index.frames_by_split.get(split, ())
    frames = [dataset_index.frames[frame_id] for frame_id in split_frame_ids]
    category_groups = defaultdict(list)
    sequence_groups = defaultdict(list)
    for frame in frames:
        category_groups[frame.category].append(frame)
        sequence_groups[frame.sequence_id].append(frame)

    for sequence_frames in sequence_groups.values():
        for query in sequence_frames:
            for candidate in sequence_frames:
                if query.frame_id == candidate.frame_id:
                    continue
                gap = abs(query.relative_yaw_deg - candidate.relative_yaw_deg)
                pairs.append(
                    IndexedPair(
                        query_frame_id=query.frame_id,
                        candidate_frame_id=candidate.frame_id,
                        label=1,
                        query_sequence_name=query.sequence_name,
                        candidate_sequence_name=candidate.sequence_name,
                        query_category=query.category,
                        candidate_category=candidate.category,
                        view_gap_deg=gap,
                        bucket=_bucketize_gap(gap),
                        is_hard_negative=False,
                    )
                )

            hard_negative_count = 0
            for candidate in category_groups[query.category]:
                if candidate.sequence_id == query.sequence_id:
                    continue
                gap = abs(query.relative_yaw_deg - candidate.relative_yaw_deg)
                pairs.append(
                    IndexedPair(
                        query_frame_id=query.frame_id,
                        candidate_frame_id=candidate.frame_id,
                        label=0,
                        query_sequence_name=query.sequence_name,
                        candidate_sequence_name=candidate.sequence_name,
                        query_category=query.category,
                        candidate_category=candidate.category,
                        view_gap_deg=gap,
                        bucket=_bucketize_gap(gap),
                        is_hard_negative=True,
                    )
                )
                hard_negative_count += 1
                if hard_negative_count >= hard_negative_limit:
                    break
    return pairs
