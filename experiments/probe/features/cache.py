from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from experiments.probe.schemas import FeatureKey


def feature_key_to_stem(feature_key: FeatureKey) -> str:
    """Convert the structured cache key into a readable filename stem."""
    layers = "-".join(str(item) for item in feature_key.layer_indices)
    groups = "-".join(feature_key.token_groups)
    timestep = "none" if feature_key.timestep is None else str(feature_key.timestep).replace(".", "p")
    context = "none" if feature_key.context_size is None else str(feature_key.context_size)
    safe_frame_id = feature_key.frame_id.replace("/", "__")
    return (
        f"{safe_frame_id}__backend-{feature_key.data_backend}"
        f"__{feature_key.forward_semantics}__{feature_key.image_variant}"
        f"__t-{timestep}__layers-{layers}__groups-{groups}__pool-{feature_key.pooling}"
        f"__ctx-{context}__{feature_key.suffix}"
    )


class FeatureCache:
    """Simple filesystem cache for extracted probe payloads."""
    def __init__(self, cache_root: str | Path):
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def path_for(self, feature_key: FeatureKey) -> Path:
        return self.cache_root / f"{feature_key_to_stem(feature_key)}.pt"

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
