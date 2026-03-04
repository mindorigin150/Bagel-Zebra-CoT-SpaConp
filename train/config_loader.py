"""
YAML configuration loader with inheritance support.

This module provides a thin wrapper on top of the existing HfArgumentParser CLI system.
It loads YAML configs (with __base__ inheritance), merges them, and converts them to
CLI argument lists that pretrain_unified_navit.py already understands.

Usage:
    from train.config_loader import load_yaml, deep_merge, yaml_to_cli_args

    cfg = load_yaml("configs/experiments/v6_co3d.yaml")
    cli_args = yaml_to_cli_args(cfg)
"""

import copy
from pathlib import Path

import yaml


def load_yaml(path: str) -> dict:
    """Load a YAML file, recursively resolving ``__base__`` inheritance.

    If the YAML contains a top-level ``__base__`` key, the referenced file is
    loaded first and then the current file's values are deep-merged on top.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Fully resolved configuration dictionary.
    """
    path = Path(path).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        cfg = {}

    if "__base__" in cfg:
        base_path = (path.parent / cfg.pop("__base__")).resolve()
        base_cfg = load_yaml(str(base_path))
        cfg = deep_merge(base_cfg, cfg)

    return cfg


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*.

    - Dictionaries are merged recursively.
    - All other types (scalars, lists, …) are replaced wholesale.

    Neither *base* nor *override* is mutated.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def yaml_to_cli_args(cfg: dict) -> list:
    """Convert the ``model``, ``data``, and ``training`` sections to a CLI arg list.

    The returned list can be passed directly to ``sys.argv`` or
    ``HfArgumentParser.parse_args_into_dataclasses(args=...)``.

    Handles:
    - ``None`` values are skipped.
    - Booleans are emitted as ``"True"`` / ``"False"`` strings.
    - Lists are expanded inline (``--key v1 v2 v3``).
    - Everything else is stringified.
    """
    args: list[str] = []
    for section in ("model", "data", "training"):
        for key, value in cfg.get(section, {}).items():
            if value is None:
                continue
            if isinstance(value, bool):
                args.extend([f"--{key}", str(value)])
            elif isinstance(value, list):
                args.append(f"--{key}")
                args.extend(str(v) for v in value)
            else:
                args.extend([f"--{key}", str(value)])
    return args


def parse_overrides(overrides: list[str]) -> dict:
    """Parse ``key=value`` override strings with dot-notation into a nested dict.

    Example::

        parse_overrides(["training.lr=1e-4", "data.num_workers=16"])
        # => {"training": {"lr": "1e-4"}, "data": {"num_workers": "16"}}
    """
    result: dict = {}
    for item in overrides:
        key, _, value = item.partition("=")
        if not value:
            raise ValueError(f"Override must be in key=value format, got: {item!r}")
        parts = key.split(".")
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        # Try to convert to int / float / bool for friendlier YAML semantics
        d[parts[-1]] = _smart_cast(value)
    return result


def _smart_cast(value: str):
    """Best-effort cast of a string to int, float, or bool."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
