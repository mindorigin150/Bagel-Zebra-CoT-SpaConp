from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from experiments.probe.schemas import FeatureKey


def _feature_key_signature(feature_key: FeatureKey) -> str:
    """Build one short deterministic signature for the full cache identity."""
    payload = {
        "frame_id": feature_key.frame_id,
        "data_backend": feature_key.data_backend,
        "protocol_name": feature_key.protocol_name,
        "forward_semantics": feature_key.forward_semantics,
        "image_variant": feature_key.image_variant,
        "timestep": feature_key.timestep,
        "layer_indices": list(feature_key.layer_indices),
        "token_groups": list(feature_key.token_groups),
        "use_vit": feature_key.use_vit,
        "use_vae": feature_key.use_vae,
        "vae_attn_mode": feature_key.vae_attn_mode,
        "incremental_order": list(feature_key.incremental_order),
        "query_modality": feature_key.query_modality,
        "prompt_hash": feature_key.prompt_hash,
        "pooling": feature_key.pooling,
        "context_size": feature_key.context_size,
        "suffix": feature_key.suffix,
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return digest[:16]


def _safe_component(value: str) -> str:
    normalized = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in value.strip())
    normalized = normalized.strip("-_.")
    return normalized or "item"


def _semantic_short_name(forward_semantics: str) -> str:
    mapping = {
        "single_view_static": "static",
        "joint_multiview": "joint",
        "incremental_cache": "incr",
    }
    return mapping.get(forward_semantics, _safe_component(forward_semantics))


def feature_key_to_stem(feature_key: FeatureKey) -> str:
    """Convert one cache key into a short per-file stem.

    Directory levels already encode the long semantic fields. The filename only
    keeps a few local hints plus the stable hash suffix.
    """
    groups = "-".join(feature_key.token_groups) if feature_key.token_groups else "none"
    timestep = "none" if feature_key.timestep is None else str(feature_key.timestep).replace(".", "p")
    context = "none" if feature_key.context_size is None else str(feature_key.context_size)
    frame_parts = [_safe_component(part) for part in feature_key.frame_id.split("/") if part]
    leaf_id = frame_parts[-1] if frame_parts else "item"
    signature = _feature_key_signature(feature_key)
    suffix = _safe_component(feature_key.suffix)
    semantics = _semantic_short_name(feature_key.forward_semantics)
    return f"{leaf_id}__sem-{semantics}__grp-{groups}__t-{timestep}__ctx-{context}__tag-{suffix}__h-{signature}"


def feature_key_to_relative_path(feature_key: FeatureKey) -> Path:
    """Map one cache key to a human-readable nested relative path."""
    frame_parts = [_safe_component(part) for part in feature_key.frame_id.split("/") if part]
    if not frame_parts:
        frame_parts = ["unknown"]
    parent_parts = frame_parts[:-1]
    return Path(
        f"backend-{_safe_component(feature_key.data_backend)}",
        f"proto-{_safe_component(feature_key.protocol_name)}",
        f"variant-{_safe_component(feature_key.image_variant)}",
        *parent_parts,
        f"{feature_key_to_stem(feature_key)}.pt",
    )


class FeatureCache:
    """Simple filesystem cache for extracted probe payloads."""
    def __init__(self, cache_root: str | Path):
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def path_for(self, feature_key: FeatureKey) -> Path:
        return self.cache_root / feature_key_to_relative_path(feature_key)

    def save(self, feature_key: FeatureKey, payload: dict[str, Any]) -> Path:
        """Persist one payload under the feature key."""
        path = self.path_for(feature_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        return path

    def load(self, feature_key: FeatureKey) -> dict[str, Any]:
        """Load a previously cached payload onto CPU memory."""
        return torch.load(self.path_for(feature_key), map_location="cpu")

    def exists(self, feature_key: FeatureKey) -> bool:
        return self.path_for(feature_key).is_file()
