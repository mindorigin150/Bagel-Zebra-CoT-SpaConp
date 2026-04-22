from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from experiments.probe.schemas import DatasetIndex, IndexedFrame


def _load_pyarrow_parquet():
    """Import pyarrow lazily so the directory backend still works without it."""
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Probe parquet backend requires `pyarrow`. Please install the repo "
            "requirements before reading `co3d_parquet`."
        ) from error

    return pq


def iter_split_shards(dataset_root: Path, split: str) -> list[Path]:
    """Return the parquet shards that belong to one split."""
    return sorted(path.resolve() for path in dataset_root.glob(f"{split}-*.parquet"))


def load_parquet_dataset_index(dataset_root: Path, splits: Iterable[str]) -> DatasetIndex:
    """Build the probe `DatasetIndex` from embedded-media parquet shards.

    Each parquet row stores one full sequence. This loader expands every row
    into eight `IndexedFrame` entries so the rest of the probe code can stay
    frame-centric.
    """
    pq = _load_pyarrow_parquet()

    frames = {}
    frames_by_split: dict[str, list[str]] = {}
    frames_by_sequence: dict[str, list[str]] = {}
    frames_by_category: dict[str, list[str]] = {}

    metadata_columns = [
        "split",
        "category",
        "sequence_name",
        "camera_source",
        "frame_annotations_available",
        "sequence_annotations_available",
        "selected_frames_json",
    ]

    for split in splits:
        frames_by_split.setdefault(split, [])
        for shard_path in iter_split_shards(dataset_root, split):
            parquet_file = pq.ParquetFile(str(shard_path))
            for row_group_index in range(parquet_file.metadata.num_row_groups):
                table = parquet_file.read_row_group(row_group_index, columns=metadata_columns)
                rows = table.to_pylist()
                for row_index, row in enumerate(rows):
                    selected_payload = json.loads(row["selected_frames_json"])
                    sequence_id = f"{split}/{row['category']}/{row['sequence_name']}"
                    frames_by_sequence.setdefault(sequence_id, [])
                    frames_by_category.setdefault(str(row["category"]), [])

                    for frame_slot, frame_item in enumerate(selected_payload["selected_frames"]):
                        # `frame_slot` follows the parquet media column index,
                        # while `slot_index` preserves the semantic yaw bucket
                        # recorded in `selected_frames_json`.
                        indexed_frame = IndexedFrame(
                            backend="co3d_parquet",
                            split=split,
                            category=str(row["category"]),
                            sequence_name=str(row["sequence_name"]),
                            frame_name=str(frame_item["frame_name"]),
                            slot_index=int(frame_item["slot_index"]),
                            relative_yaw_deg=float(frame_item["relative_yaw_deg"]),
                            target_yaw_deg=float(frame_item["target_yaw_deg"]),
                            image_path=None,
                            object_only_path=None,
                            mask_path=None,
                            depth_path=None,
                            selected_frames_path=None,
                            sequence_dir=None,
                            camera_source=str(row["camera_source"]),
                            frame_annotations_available=bool(row.get("frame_annotations_available", False)),
                            sequence_annotations_available=bool(row.get("sequence_annotations_available", False)),
                            parquet_path=shard_path,
                            parquet_row_group=row_group_index,
                            parquet_row_index_in_group=row_index,
                            parquet_frame_slot=frame_slot,
                        )
                        frames[indexed_frame.frame_id] = indexed_frame
                        frames_by_split[split].append(indexed_frame.frame_id)
                        frames_by_sequence[sequence_id].append(indexed_frame.frame_id)
                        frames_by_category[indexed_frame.category].append(indexed_frame.frame_id)

    return DatasetIndex(
        backend="co3d_parquet",
        dataset_root=dataset_root,
        frames=frames,
        frames_by_split={key: tuple(value) for key, value in frames_by_split.items()},
        frames_by_sequence={key: tuple(value) for key, value in frames_by_sequence.items()},
        frames_by_category={key: tuple(value) for key, value in frames_by_category.items()},
        split_metadata={},
    )
