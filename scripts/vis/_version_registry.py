"""
Shared version registry and config parser for visualization scripts.

All vis scripts import from here. To add a new experiment version,
append one tuple to VERSION_CHAIN below.
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Project root (two levels up from scripts/vis/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Make train/ importable so we can reuse config_loader
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.config_loader import load_yaml  # noqa: E402

# ---------------------------------------------------------------------------
# Version registry — add one line per new version
# ---------------------------------------------------------------------------
VERSION_CHAIN: list[tuple[str, str]] = [
    ("v8",        "configs/experiments/v8.yaml"),
    ("v8b",       "configs/experiments/v8b.yaml"),
    ("v8b-wd005", "configs/experiments/v8b-wd005.yaml"),
    ("v8b.1",     "configs/experiments/v8b.1-wd005-co3d-64views-bagel.yaml"),
]

# ---------------------------------------------------------------------------
# Display names & colors
# ---------------------------------------------------------------------------
DISPLAY_NAMES: dict[str, str] = {
    "think_trace":            "CO3D Interleaved CoT",
    "co3d_qa_jsonl":          "CO3D QA",
    "mindcube_text_cot_jsonl":"MindCube Spatial Reasoning",
    "objaverse_cond_gen":     "Objaverse Conditional Generation",
    "objaverse_gen_corr":     "Objaverse Correspondence (Gen)",
    "smm_semantic":           "SMM Semantic",
}

SHORT_NAMES: dict[str, str] = {
    "think_trace":            "CO3D CoT",
    "co3d_qa_jsonl":          "CO3D QA",
    "mindcube_text_cot_jsonl":"MindCube",
    "objaverse_cond_gen":     "Objaverse\nCondGen",
    "objaverse_gen_corr":     "Objaverse\nCorr (Gen)",
    "smm_semantic":           "SMM",
}

COLOR_PALETTE: dict[str, str] = {
    "think_trace":            "#4C72B0",
    "co3d_qa_jsonl":          "#55A868",
    "mindcube_text_cot_jsonl":"#C44E52",
    "objaverse_cond_gen":     "#8172B2",
    "objaverse_gen_corr":     "#64B5CD",
    "smm_semantic":           "#DA8BC3",
}

LOSS_DISPLAY_NAMES: dict[str, str] = {
    "cross_entropy": "Cross-Entropy",
    "mse":           "MSE (VAE Latent)",
    "gen_smoothap":  "GenSmoothAP (Gen)",
}

LOSS_COLORS: dict[str, str] = {
    "cross_entropy": "#E24A33",
    "mse":           "#348ABD",
    "gen_smoothap":  "#FBC15E",
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class DatasetGroup:
    name: str
    display_name: str
    weight: float
    is_mandatory: bool = False
    num_jsonl_files: int = 0
    num_used_data: int | None = None
    sample_count: int | None = None
    has_vae_transform: bool = False
    has_vit_transform: bool = False
    extra: dict = field(default_factory=dict)


@dataclass
class LossConfig:
    name: str
    display_name: str
    enabled: bool
    weight: float
    params: dict = field(default_factory=dict)


@dataclass
class VersionInfo:
    label: str
    experiment_yaml: str
    description: str
    tags: list[str]
    datasets: list[DatasetGroup]
    losses: list[LossConfig]
    training_params: dict


# ---------------------------------------------------------------------------
# Sample counting helpers
# ---------------------------------------------------------------------------
# Dataset names that use JSONL files for their samples.
_JSONL_DATASET_NAMES = {"think_trace", "co3d_qa_jsonl", "mindcube_text_cot_jsonl"}
# Dataset names that are objaverse-based.
_OBJAVERSE_DATASET_NAMES = {"objaverse_cond_gen", "objaverse_gen_corr"}


def _count_nonempty_lines(file_path: Path) -> int:
    """Count non-empty lines in a file efficiently (no JSON parsing)."""
    count = 0
    with open(file_path, "rb") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _count_jsonl_samples(
    jsonl_path_list: list[str],
    project_root: Path,
) -> int | None:
    """Count total non-empty lines across all JSONL files.

    Returns the total count, or None if *no* files could be read.
    Files that don't exist are silently skipped (the result is partial
    but still useful).
    """
    total = 0
    any_found = False
    for raw_path in jsonl_path_list:
        p = Path(raw_path)
        if not p.is_absolute():
            p = project_root / p
        try:
            total += _count_nonempty_lines(p)
            any_found = True
        except FileNotFoundError:
            continue
    return total if any_found else None


def _count_objaverse_samples(
    cfg: dict,
    num_used_data: int | None,
    project_root: Path,
) -> int | None:
    """Return sample count for an objaverse dataset.

    Uses ``num_used_data`` when available; otherwise falls back to
    counting lines in the ``obj_list_path`` file.
    """
    if num_used_data is not None:
        return num_used_data

    obj_list = cfg.get("obj_list_path", "")
    if not obj_list:
        return None
    p = Path(obj_list)
    if not p.is_absolute():
        p = project_root / p
    try:
        return _count_nonempty_lines(p)
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _parse_data_config(
    data_config_path: Path,
    count_samples: bool = True,
) -> list[DatasetGroup]:
    """Parse a flat data config YAML into a list of DatasetGroup."""
    with open(data_config_path) as f:
        raw = yaml.safe_load(f)
    if raw is None:
        return []

    groups = []
    for name, cfg in raw.items():
        if not isinstance(cfg, dict):
            continue

        # Count JSONL files
        jsonl_paths = cfg.get("jsonl_path_list", [])
        num_jsonl = len(jsonl_paths) if isinstance(jsonl_paths, list) else 0

        # num_used_data
        num_used = cfg.get("num_used_data")
        if num_used is not None and str(num_used).lower() == "none":
            num_used = None
        elif num_used is not None:
            num_used = int(num_used)

        # Extra info worth showing
        extra = {}
        for key in ("num_cond_views", "num_gen_views", "num_keypoints",
                     "num_views", "pose_sampling", "poses_path",
                     "obj_list_path", "enable_gen_smoothap",
                     "image_prefix_dir"):
            if key in cfg:
                extra[key] = cfg[key]

        # Derive object count from obj_list_path or dataset_names
        dataset_names = cfg.get("dataset_names", [])
        if isinstance(dataset_names, list):
            for dn in dataset_names:
                if "100k" in str(dn).lower():
                    extra["object_scale"] = "100K"
                elif "10k" in str(dn).lower():
                    extra["object_scale"] = "10K"

        # Derive view count from poses_path
        poses_path = cfg.get("poses_path", "")
        if "64" in str(poses_path):
            extra["num_total_views"] = 64
        elif poses_path:
            extra["num_total_views"] = 42

        # Count actual samples if requested
        sample_count: int | None = None
        if count_samples:
            if name in _JSONL_DATASET_NAMES and isinstance(jsonl_paths, list):
                sample_count = _count_jsonl_samples(jsonl_paths, PROJECT_ROOT)
            elif name in _OBJAVERSE_DATASET_NAMES:
                sample_count = _count_objaverse_samples(
                    cfg, num_used, PROJECT_ROOT,
                )

        groups.append(DatasetGroup(
            name=name,
            display_name=DISPLAY_NAMES.get(name, name),
            weight=float(cfg.get("weight", 1.0)),
            is_mandatory=bool(cfg.get("is_mandatory", False)),
            num_jsonl_files=num_jsonl,
            num_used_data=num_used,
            sample_count=sample_count,
            has_vae_transform="image_transform_args" in cfg,
            has_vit_transform="vit_image_transform_args" in cfg,
            extra=extra,
        ))
    return groups


def _parse_losses(loss_cfg: dict) -> list[LossConfig]:
    """Parse the loss section of a resolved experiment config."""
    losses = []
    for name in ("cross_entropy", "mse", "gen_smoothap"):
        cfg = loss_cfg.get(name, {})
        if not isinstance(cfg, dict):
            continue
        params = {k: v for k, v in cfg.items() if k not in ("enabled", "weight")}
        losses.append(LossConfig(
            name=name,
            display_name=LOSS_DISPLAY_NAMES.get(name, name),
            enabled=bool(cfg.get("enabled", False)),
            weight=float(cfg.get("weight", 0.0)),
            params=params,
        ))
    return losses


def _parse_version(
    label: str,
    yaml_rel_path: str,
    count_samples: bool = True,
) -> VersionInfo:
    """Parse one experiment version into a VersionInfo."""
    yaml_abs = PROJECT_ROOT / yaml_rel_path
    cfg = load_yaml(str(yaml_abs))

    # Meta
    meta = cfg.get("meta", {})
    description = meta.get("description", "")
    tags = meta.get("tags", [])

    # Data config
    data_cfg_rel = cfg.get("data", {}).get("dataset_config_file", "")
    data_cfg_path = (PROJECT_ROOT / data_cfg_rel).resolve()
    datasets = (
        _parse_data_config(data_cfg_path, count_samples=count_samples)
        if data_cfg_path.exists()
        else []
    )

    # Losses
    losses = _parse_losses(cfg.get("loss", {}))

    # Training params (subset worth displaying)
    training = cfg.get("training", {})
    training_params = {}
    for key in ("lr", "weight_decay", "total_steps", "warmup_steps",
                "freeze_vit", "lora_r", "lora_num_layers", "num_shard"):
        if key in training:
            training_params[key] = training[key]
    # Also grab cot_loss_weight from loss config
    ce_cfg = cfg.get("loss", {}).get("cross_entropy", {})
    if "cot_loss_weight" in ce_cfg:
        training_params["cot_loss_weight"] = ce_cfg["cot_loss_weight"]

    return VersionInfo(
        label=label,
        experiment_yaml=yaml_rel_path,
        description=description,
        tags=tags,
        datasets=datasets,
        losses=losses,
        training_params=training_params,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def get_all_labels() -> list[str]:
    """Return all registered version labels."""
    return [label for label, _ in VERSION_CHAIN]


def get_versions(
    labels: list[str] | None = None,
    count_samples: bool = True,
) -> list[VersionInfo]:
    """Parse and return requested versions. None = all registered.

    Args:
        labels: Version labels to include, or None for all registered.
        count_samples: If True (default), count actual samples for each
            dataset. Set to False to skip counting (faster startup).
    """
    chain = VERSION_CHAIN
    if labels is not None:
        label_set = set(labels)
        chain = [(l, p) for l, p in VERSION_CHAIN if l in label_set]
        # Warn about unknown labels
        known = {l for l, _ in VERSION_CHAIN}
        unknown = label_set - known
        if unknown:
            print(f"Warning: unknown version(s): {unknown}. Known: {known}",
                  file=sys.stderr)
    return [
        _parse_version(label, path, count_samples=count_samples)
        for label, path in chain
    ]


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add --versions and --output to an argparse parser."""
    parser.add_argument(
        "--versions", nargs="*", default=None,
        help=f"Version labels to include. Default: all ({', '.join(get_all_labels())})",
    )
    parser.add_argument(
        "--output", type=str,
        default=str(PROJECT_ROOT / "scripts" / "vis" / "output"),
        help="Output directory (default: scripts/vis/output/)",
    )


def get_color(dataset_name: str) -> str:
    """Return a consistent color for a dataset name."""
    return COLOR_PALETTE.get(dataset_name, "#999999")


def get_loss_color(loss_name: str) -> str:
    """Return a consistent color for a loss name."""
    return LOSS_COLORS.get(loss_name, "#999999")
