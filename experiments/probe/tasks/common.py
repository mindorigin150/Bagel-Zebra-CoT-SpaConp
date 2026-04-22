from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from experiments.probe.features.cache import FeatureCache
from experiments.probe.features.pooling import build_pooled_feature_map
from experiments.probe.schemas import DatasetIndex, EncodedStates, ExtractionSpec, FeatureKey, IndexedFrame
from experiments.probe.utils import ensure_tuple


def build_extraction_spec(
    config: dict[str, Any],
    forward_semantics: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> ExtractionSpec:
    """Build a concrete `ExtractionSpec` from config plus local overrides."""
    extraction_cfg = dict(config.get("extraction", {}))
    if overrides:
        extraction_cfg.update(overrides)

    resolved_forward_semantics = str(
        extraction_cfg.get("forward_semantics", forward_semantics or "single_view_static")
    )
    return ExtractionSpec(
        forward_semantics=resolved_forward_semantics,
        layer_indices=tuple(int(item) for item in extraction_cfg.get("layer_indices", [])),
        token_groups=tuple(str(item) for item in extraction_cfg.get("token_groups", ("vit", "vae"))),
        timestep=extraction_cfg.get("timestep", 0.0),
        pooling=str(extraction_cfg.get("pooling", "mean")),
        prompt=str(extraction_cfg.get("prompt", "")),
        protocol_name=str(extraction_cfg.get("protocol_name", resolved_forward_semantics)),
        context_size=extraction_cfg.get("context_size"),
        use_vit=bool(extraction_cfg.get("use_vit", True)),
        use_vae=bool(extraction_cfg.get("use_vae", True)),
        vae_attn_mode=extraction_cfg.get("vae_attn_mode"),
        image_variant=str(extraction_cfg.get("image_variant", config.get("data", {}).get("image_variant", "image"))),
        incremental_order=tuple(str(item) for item in extraction_cfg.get("incremental_order", ("vit", "vae"))),
        query_modality=(
            str(extraction_cfg.get("query_modality"))
            if extraction_cfg.get("query_modality") is not None
            else None
        ),
    )


def build_feature_key(
    frame_id: str,
    spec: ExtractionSpec,
    data_backend: str,
    suffix: str = "default",
    context_size: int | None = None,
) -> FeatureKey:
    """Construct a cache key that fully identifies one extraction request."""
    prompt_hash = "none"
    if spec.prompt:
        prompt_hash = hashlib.sha1(spec.prompt.encode("utf-8")).hexdigest()[:10]
    return FeatureKey(
        frame_id=frame_id,
        data_backend=str(data_backend),
        protocol_name=spec.protocol_name,
        forward_semantics=spec.forward_semantics,
        image_variant=spec.image_variant,
        timestep=spec.timestep,
        layer_indices=spec.layer_indices,
        token_groups=spec.token_groups,
        use_vit=spec.use_vit,
        use_vae=spec.use_vae,
        vae_attn_mode=spec.vae_attn_mode,
        incremental_order=spec.incremental_order,
        query_modality=spec.query_modality,
        prompt_hash=prompt_hash,
        pooling=spec.pooling,
        context_size=context_size if context_size is not None else spec.context_size,
        suffix=suffix,
    )


def get_cache(config: dict[str, Any], override_dir: str | Path | None = None) -> FeatureCache:
    """Create the feature cache object for this experiment run."""
    cache_dir = Path(override_dir or config.get("extraction", {}).get("cache_dir", "experiments/probe/cache/features"))
    return FeatureCache(cache_dir)


def ordered_split_frames(dataset_index: DatasetIndex, split: str) -> list[IndexedFrame]:
    """Return split frames in a deterministic order for reproducible extraction."""
    frame_ids = dataset_index.frames_by_split.get(split, ())
    frames = [dataset_index.frames[frame_id] for frame_id in frame_ids]
    return sorted(frames, key=lambda frame: (frame.category, frame.sequence_name, frame.slot_index, frame.frame_name))


def grouped_sequence_frames(dataset_index: DatasetIndex, split: str) -> dict[str, list[IndexedFrame]]:
    """Group frames by sequence while preserving a stable per-sequence order."""
    grouped = {}
    for sequence_id, frame_ids in dataset_index.frames_by_sequence.items():
        frames = [dataset_index.frames[frame_id] for frame_id in frame_ids]
        if not frames or frames[0].split != split:
            continue
        grouped[sequence_id] = sorted(frames, key=lambda frame: (frame.slot_index, frame.frame_name))
    return grouped


def pose_bin_index(frame: IndexedFrame, num_bins: int) -> int:
    """Discretize target yaw into the configured number of pose bins."""
    yaw_deg = float(frame.target_yaw_deg) % 360.0
    return int(np.floor(yaw_deg / (360.0 / num_bins))) % num_bins


def to_numpy_feature(feature: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert a cached feature tensor into a float32 numpy array."""
    if isinstance(feature, np.ndarray):
        return feature.astype(np.float32, copy=False)
    return feature.detach().cpu().float().numpy()


def save_encoded_feature(
    cache: FeatureCache,
    feature_key: FeatureKey,
    frame: IndexedFrame,
    encoded: EncodedStates,
    token_groups: Sequence[str],
) -> Path:
    """Serialize one encoded sample into the feature cache.

    The payload always includes frame metadata. When `pooling == "mean"`, the
    raw hidden states are replaced by per-layer pooled vectors computed
    directly from the selected token groups, so downstream tasks can run
    without loading full token grids.
    """
    payload: dict[str, Any] = {
        "frame_id": frame.frame_id,
        "data_backend": frame.backend,
        "sequence_id": frame.sequence_id,
        "split": frame.split,
        "category": frame.category,
        "sequence_name": frame.sequence_name,
        "frame_name": frame.frame_name,
        "slot_index": frame.slot_index,
        "relative_yaw_deg": frame.relative_yaw_deg,
        "target_yaw_deg": frame.target_yaw_deg,
        "protocol_name": feature_key.protocol_name,
        "forward_semantics": encoded.forward_semantics,
        "mode": encoded.mode,
        "layer_module": encoded.layer_module,
        "intermediate_hidden_layers": tuple(int(item) for item in encoded.intermediate_hidden_layers),
        "token_groups": tuple(token_groups),
        "pooling": feature_key.pooling,
        "use_vit": feature_key.use_vit,
        "use_vae": feature_key.use_vae,
        "vae_attn_mode": feature_key.vae_attn_mode,
        "incremental_order": tuple(feature_key.incremental_order),
        "query_modality": feature_key.query_modality,
        "prompt_hash": feature_key.prompt_hash,
    }

    if feature_key.pooling == "mean":
        pooled_features = {}
        for token_group in token_groups:
            pooled_map = build_pooled_feature_map(encoded, token_group)
            pooled_features[token_group] = {
                str(layer_idx): tensor.detach().cpu()
                for layer_idx, tensor in pooled_map.items()
            }
        payload["pooled_features"] = pooled_features
    else:
        payload["last_hidden_state"] = encoded.last_hidden_state.detach().cpu()
        payload["intermediate_hidden_states"] = tuple(
            hidden_state.detach().cpu() for hidden_state in encoded.intermediate_hidden_states
        )
        payload["token_index_map"] = {
            key: value.detach().cpu() if torch.is_tensor(value) else value
            for key, value in encoded.token_index_map.items()
        }

    return cache.save(feature_key, payload)


def load_pooled_records(
    dataset_index: DatasetIndex,
    cache: FeatureCache,
    spec: ExtractionSpec,
    split: str,
    token_group: str,
    layer_index: int | str,
    frame_ids: Iterable[str] | None = None,
    suffix: str = "default",
) -> list[dict[str, Any]]:
    """Load pooled features for one split / token-group / layer combination."""
    records = []
    selected_frame_ids = tuple(frame_ids) if frame_ids is not None else dataset_index.frames_by_split.get(split, ())
    for frame_id in selected_frame_ids:
        frame = dataset_index.frames.get(frame_id)
        if frame is None or frame.split != split:
            continue
        feature_key = build_feature_key(
            frame.frame_id,
            spec,
            data_backend=dataset_index.backend,
            suffix=suffix,
        )
        if not cache.exists(feature_key):
            continue
        payload = cache.load(feature_key)
        pooled_features = payload.get("pooled_features", {})
        if token_group not in pooled_features:
            continue
        layer_feature = pooled_features[token_group].get(str(layer_index))
        if layer_feature is None:
            continue
        records.append(
            {
                "frame": frame,
                "frame_id": frame.frame_id,
                "sequence_id": frame.sequence_id,
                "category": frame.category,
                "slot_index": frame.slot_index,
                "feature": to_numpy_feature(layer_feature),
                "payload": payload,
            }
        )
    return records


def stack_record_features(records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Stack record dictionaries into one feature matrix."""
    if not records:
        return np.zeros((0, 0), dtype=np.float32)
    return np.stack([record["feature"] for record in records], axis=0).astype(np.float32, copy=False)


def sequence_positive_mask(
    query_records: Sequence[dict[str, Any]],
    gallery_records: Sequence[dict[str, Any]],
    require_future_slot: bool = False,
) -> np.ndarray:
    """Build the same-sequence positive mask used by retrieval metrics."""
    positive_mask = np.zeros((len(query_records), len(gallery_records)), dtype=bool)
    for query_index, query in enumerate(query_records):
        for gallery_index, gallery in enumerate(gallery_records):
            if query["sequence_id"] != gallery["sequence_id"]:
                continue
            if query["frame_id"] == gallery["frame_id"]:
                continue
            if require_future_slot and gallery["slot_index"] <= query["slot_index"]:
                continue
            positive_mask[query_index, gallery_index] = True
    return positive_mask


def category_negative_mask(
    query_records: Sequence[dict[str, Any]],
    gallery_records: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Build a same-category, different-instance negative mask."""
    negative_mask = np.zeros((len(query_records), len(gallery_records)), dtype=bool)
    for query_index, query in enumerate(query_records):
        for gallery_index, gallery in enumerate(gallery_records):
            same_category = query["category"] == gallery["category"]
            same_sequence = query["sequence_id"] == gallery["sequence_id"]
            negative_mask[query_index, gallery_index] = same_category and not same_sequence
    return negative_mask


def filter_rows_with_positives(similarity: np.ndarray, positive_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop query rows that have no positives in the current evaluation setup."""
    keep = positive_mask.any(axis=1)
    return similarity[keep], positive_mask[keep]


def ensure_token_groups(spec: ExtractionSpec, token_groups: Sequence[str] | None = None) -> tuple[str, ...]:
    """Resolve token-group overrides while preserving tuple semantics."""
    if token_groups is None:
        return spec.token_groups
    return tuple(str(item) for item in ensure_tuple(token_groups))
