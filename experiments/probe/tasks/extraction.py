from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from tqdm import tqdm

from experiments.probe.adapters.encoder import ProbeBackboneAdapter
from experiments.probe.data.index import load_dataset_index
from experiments.probe.features.pooling import build_pooled_feature_map
from experiments.probe.tasks.common import (
    build_extraction_spec,
    build_feature_key,
    ensure_token_groups,
    get_cache,
    grouped_sequence_frames,
    ordered_split_frames,
    save_encoded_feature,
)
from experiments.probe.utils import dump_json


def _shard_sequence(items: Sequence[Any], shard_rank: int, shard_count: int) -> list[Any]:
    """Return one deterministic shard from an ordered sequence."""
    if shard_count <= 1:
        return list(items)
    if shard_rank < 0 or shard_rank >= shard_count:
        raise ValueError(f"Invalid shard rank {shard_rank} for shard_count={shard_count}")
    return list(items[shard_rank::shard_count])


def _select_incremental_state(outputs, context_size: int, modality: str):
    """Pick the latest incremental state matching one context size and modality."""
    for encoded in reversed(outputs):
        if encoded.metadata.get("context_size") == context_size and encoded.metadata.get("modality") == modality:
            return encoded
    return None


def extract_static_features(
    config: dict[str, Any],
    adapter: ProbeBackboneAdapter,
    splits: Iterable[str] | None = None,
    overwrite: bool = False,
    shard_rank: int = 0,
    shard_count: int = 1,
) -> dict[str, Any]:
    """Extract single-view static features for the requested splits."""
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=splits or config["data"].get("splits"),
        backend=config["data"].get("backend"),
    )
    spec = build_extraction_spec(config, forward_semantics="single_view_static")
    cache = get_cache(config)
    token_groups = ensure_token_groups(spec)

    manifest: dict[str, Any] = {
        "task": "extract_static_features",
        "forward_semantics": spec.forward_semantics,
        "splits": list(splits or config["data"].get("splits", [])),
        "shard_rank": shard_rank,
        "shard_count": shard_count,
        "num_saved": 0,
        "cache_dir": str(cache.cache_root),
        "records": [],
    }

    for split in splits or config["data"].get("splits", []):
        frames = ordered_split_frames(dataset_index, split)
        frames = _shard_sequence(frames, shard_rank=shard_rank, shard_count=shard_count)
        desc = f"extract-static:{split}"
        if shard_count > 1:
            desc = f"{desc}:rank{shard_rank}/{shard_count}"
        for frame in tqdm(frames, desc=desc):
            feature_key = build_feature_key(
                frame.frame_id,
                spec,
                data_backend=dataset_index.backend,
            )
            if cache.exists(feature_key) and not overwrite:
                continue
            # The adapter returns the raw hidden-state payload; the cache writer
            # turns it into the pooled representation requested by the config.
            encoded = adapter.encode_static(frame, spec)
            path = save_encoded_feature(
                cache=cache,
                feature_key=feature_key,
                frame=frame,
                encoded=encoded,
                token_groups=token_groups,
            )
            manifest["num_saved"] += 1
            manifest["records"].append({"frame_id": frame.frame_id, "path": str(path)})

    if shard_count > 1:
        manifest_name = f"static_manifest.rank{shard_rank:02d}-of-{shard_count:02d}.json"
    else:
        manifest_name = "static_manifest.json"
    manifest_path = Path(config["report"]["output_dir"]) / "extraction" / manifest_name
    dump_json(manifest_path, manifest)
    return manifest


def extract_joint_features(
    config: dict[str, Any],
    adapter: ProbeBackboneAdapter,
    split: str,
    context_size: int | None = None,
    overwrite: bool = False,
    shard_rank: int = 0,
    shard_count: int = 1,
) -> dict[str, Any]:
    """Extract one pooled joint-context feature per sequence."""
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=(split,),
        backend=config["data"].get("backend"),
    )
    spec = build_extraction_spec(
        config,
        forward_semantics="joint_multiview",
        overrides={"context_size": context_size or config["extraction"].get("context_size")},
    )
    cache = get_cache(config)
    token_groups = ensure_token_groups(spec)
    sequence_groups = grouped_sequence_frames(dataset_index, split)

    manifest: dict[str, Any] = {
        "task": "extract_joint_features",
        "split": split,
        "context_size": spec.context_size,
        "shard_rank": shard_rank,
        "shard_count": shard_count,
        "num_saved": 0,
        "cache_dir": str(cache.cache_root),
        "records": [],
    }

    sequence_items = sorted(sequence_groups.items(), key=lambda item: item[0])
    sequence_items = _shard_sequence(sequence_items, shard_rank=shard_rank, shard_count=shard_count)
    desc = f"extract-joint:{split}"
    if shard_count > 1:
        desc = f"{desc}:rank{shard_rank}/{shard_count}"
    for sequence_id, frames in tqdm(sequence_items, desc=desc):
        selected_frames = frames[: spec.context_size] if spec.context_size else frames
        if len(selected_frames) < 2:
            continue
        feature_key = build_feature_key(
            sequence_id,
            spec,
            data_backend=dataset_index.backend,
            suffix="joint",
        )
        if cache.exists(feature_key) and not overwrite:
            continue
        # Joint features are cached under the sequence id because one forward
        # pass consumes multiple views at once.
        encoded = adapter.encode_joint(selected_frames, spec)
        path = cache.save(
            feature_key,
            {
                "frame_id": sequence_id,
                "data_backend": dataset_index.backend,
                "sequence_id": sequence_id,
                "split": split,
                "category": selected_frames[0].category,
                "frame_ids": [frame.frame_id for frame in selected_frames],
                "pooled_features": {
                    token_group: {
                        str(layer_idx): tensor.detach().cpu()
                        for layer_idx, tensor in build_pooled_feature_map(encoded, token_group).items()
                    }
                    for token_group in token_groups
                },
                "intermediate_hidden_layers": tuple(int(item) for item in encoded.intermediate_hidden_layers),
                "pooling": spec.pooling,
            },
        )
        manifest["num_saved"] += 1
        manifest["records"].append({"sequence_id": sequence_id, "path": str(path)})

    if shard_count > 1:
        manifest_name = f"joint_manifest_{split}.rank{shard_rank:02d}-of-{shard_count:02d}.json"
    else:
        manifest_name = f"joint_manifest_{split}.json"
    manifest_path = Path(config["report"]["output_dir"]) / "extraction" / manifest_name
    dump_json(manifest_path, manifest)
    return manifest


def extract_incremental_features(
    config: dict[str, Any],
    adapter: ProbeBackboneAdapter,
    splits: Iterable[str] | None = None,
    overwrite: bool = False,
    shard_rank: int = 0,
    shard_count: int = 1,
) -> dict[str, Any]:
    """Extract one incremental probe state per frame.

    The current stage-1 experiments use `context_size=1`, so each frame is
    treated as one single-view context whose final query state is selected by
    `query_modality`.
    """
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=splits or config["data"].get("splits"),
        backend=config["data"].get("backend"),
    )
    spec = build_extraction_spec(config, forward_semantics="incremental_cache")
    if not spec.query_modality:
        raise ValueError("Incremental extraction requires extraction.query_modality to be set")
    cache = get_cache(config)
    token_groups = ensure_token_groups(spec)

    manifest: dict[str, Any] = {
        "task": "extract_incremental_features",
        "forward_semantics": spec.forward_semantics,
        "protocol_name": spec.protocol_name,
        "query_modality": spec.query_modality,
        "splits": list(splits or config["data"].get("splits", [])),
        "shard_rank": shard_rank,
        "shard_count": shard_count,
        "num_saved": 0,
        "cache_dir": str(cache.cache_root),
        "records": [],
    }

    target_context_size = int(spec.context_size or 1)
    for split in splits or config["data"].get("splits", []):
        frames = ordered_split_frames(dataset_index, split)
        frames = _shard_sequence(frames, shard_rank=shard_rank, shard_count=shard_count)
        desc = f"extract-incremental:{split}"
        if shard_count > 1:
            desc = f"{desc}:rank{shard_rank}/{shard_count}"
        for frame in tqdm(frames, desc=desc):
            feature_key = build_feature_key(
                frame.frame_id,
                spec,
                data_backend=dataset_index.backend,
            )
            if cache.exists(feature_key) and not overwrite:
                continue

            encoded_outputs = adapter.encode_incremental([frame], spec)
            encoded = _select_incremental_state(
                encoded_outputs,
                context_size=target_context_size,
                modality=spec.query_modality,
            )
            if encoded is None:
                continue
            path = save_encoded_feature(
                cache=cache,
                feature_key=feature_key,
                frame=frame,
                encoded=encoded,
                token_groups=token_groups,
            )
            manifest["num_saved"] += 1
            manifest["records"].append({"frame_id": frame.frame_id, "path": str(path)})

    if shard_count > 1:
        manifest_name = f"incremental_manifest.rank{shard_rank:02d}-of-{shard_count:02d}.json"
    else:
        manifest_name = "incremental_manifest.json"
    manifest_path = Path(config["report"]["output_dir"]) / "extraction" / manifest_name
    dump_json(manifest_path, manifest)
    return manifest
