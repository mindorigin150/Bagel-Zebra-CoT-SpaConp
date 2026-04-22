from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple


DataBackend = Literal["co3d", "co3d_parquet"]
ForwardSemantics = Literal["single_view_static", "joint_multiview", "incremental_cache"]
TokenGroup = Literal["text", "vit", "vae"]
PoolingType = Literal["none", "mean"]


@dataclass(frozen=True)
class ExtractionSpec:
    """One compact description of how a probe feature should be extracted.

    This object is the contract shared by adapters, cache writers, and task
    runners. Keeping the semantics explicit here avoids hidden assumptions such
    as "this feature came from a joint forward" or "this feature used VAE only".
    """
    forward_semantics: ForwardSemantics
    layer_indices: Tuple[int, ...]
    token_groups: Tuple[TokenGroup, ...] = ("vit", "vae")
    timestep: Optional[float] = 0.0
    pooling: PoolingType = "mean"
    prompt: str = ""
    protocol_name: str = "default"
    context_size: Optional[int] = None
    use_vit: bool = True
    use_vae: bool = True
    vae_attn_mode: Optional[str] = None
    image_variant: str = "image"
    incremental_order: Tuple[str, ...] = ("vit", "vae")
    query_modality: Optional[str] = None


@dataclass(frozen=True)
class IndexedFrame:
    """Metadata for one selected CO3D frame used by probe experiments."""
    backend: DataBackend
    split: str
    category: str
    sequence_name: str
    frame_name: str
    slot_index: int
    relative_yaw_deg: float
    target_yaw_deg: float
    image_path: Optional[Path]
    object_only_path: Optional[Path]
    mask_path: Optional[Path]
    depth_path: Optional[Path]
    selected_frames_path: Optional[Path]
    sequence_dir: Optional[Path]
    camera_source: str
    frame_annotations_available: bool
    sequence_annotations_available: bool
    # Directory-backed frames use the path fields above.
    # Parquet-backed frames use the coordinates below to reopen the sequence row
    # and recover the requested media column lazily.
    parquet_path: Optional[Path] = None
    parquet_row_group: Optional[int] = None
    parquet_row_index_in_group: Optional[int] = None
    parquet_frame_slot: Optional[int] = None

    @property
    def frame_id(self) -> str:
        """Globally unique frame identifier inside the probe dataset."""
        return f"{self.split}/{self.category}/{self.sequence_name}/{self.frame_name}"

    @property
    def sequence_id(self) -> str:
        """Globally unique sequence identifier used for same-instance grouping."""
        return f"{self.split}/{self.category}/{self.sequence_name}"


@dataclass(frozen=True)
class IndexedPair:
    """Pair metadata for same/different evaluations."""
    query_frame_id: str
    candidate_frame_id: str
    label: int
    query_sequence_name: str
    candidate_sequence_name: str
    query_category: str
    candidate_category: str
    view_gap_deg: float
    bucket: str
    is_hard_negative: bool


@dataclass
class DatasetIndex:
    """In-memory index over the probe dataset layout."""
    backend: DataBackend
    dataset_root: Path
    frames: Dict[str, IndexedFrame]
    frames_by_split: Dict[str, Tuple[str, ...]]
    frames_by_sequence: Dict[str, Tuple[str, ...]]
    frames_by_category: Dict[str, Tuple[str, ...]]
    split_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EncodedStates:
    """Standardized hidden-state payload emitted by the model adapters."""
    last_hidden_state: Any
    intermediate_hidden_states: Tuple[Any, ...]
    intermediate_hidden_layers: Tuple[int, ...]
    token_index_map: Dict[str, Any]
    forward_semantics: str
    layer_module: str
    mode: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeModelBundle:
    """Loaded model objects and transforms needed by probe code."""
    model: Any
    vae_model: Any
    vae_device: str
    tokenizer: Any
    vit_transform: Any
    vae_transform: Any
    new_token_ids: Dict[str, int]
    model_path: Path
    weights_path: Path
    layer_module: str
    num_hidden_layers: int
    hidden_size: int


@dataclass(frozen=True)
class FeatureKey:
    """Cache key for one extracted feature payload.

    The full extraction spec is encoded here so cached results from different
    semantics, timesteps, or token groups cannot silently collide.
    """
    frame_id: str
    # The backend is part of the cache identity so directory-backed and
    # parquet-backed features for the same logical frame never collide.
    data_backend: DataBackend
    protocol_name: str
    forward_semantics: str
    image_variant: str
    timestep: Optional[float]
    layer_indices: Tuple[int, ...]
    token_groups: Tuple[str, ...]
    use_vit: bool
    use_vae: bool
    vae_attn_mode: Optional[str]
    incremental_order: Tuple[str, ...]
    query_modality: Optional[str]
    prompt_hash: str
    pooling: str
    context_size: Optional[int] = None
    suffix: str = "default"


@dataclass
class RetrievalMetrics:
    """Structured container for retrieval-style summary metrics."""
    recall_at_1: float                  # R@1
    recall_at_5: float                  # R@5
    mean_ap: float
    pair_auc: float
    positive_negative_gap: float
    num_queries: int
    num_pairs: int
