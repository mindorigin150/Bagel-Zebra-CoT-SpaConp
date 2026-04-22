from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def ensure_tuple(values: Any) -> tuple[Any, ...]:
    if values is None:
        return tuple()
    if isinstance(values, tuple):
        return values
    if isinstance(values, list):
        return tuple(values)
    return (values,)


def _slugify(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    normalized = normalized.strip("-_.")
    return normalized or "default"


def build_run_tag(
    config: dict[str, Any],
    config_path: str | Path,
    run_tag: str | None = None,
) -> str:
    """Build a unique run tag for one probe execution tree.

    The tag contains the config file stem and the selected image variant so
    report directories remain self-describing even when many runs coexist.
    """
    if run_tag:
        return _slugify(run_tag)

    config_stem = Path(config_path).stem
    extraction_cfg = config.get("extraction", {})
    data_cfg = config.get("data", {})
    image_variant = str(extraction_cfg.get("image_variant", data_cfg.get("image_variant", "image")))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return f"{timestamp}__cfg-{_slugify(config_stem)}__variant-{_slugify(image_variant)}"


def prepare_runtime_config(
    config: dict[str, Any],
    config_path: str | Path,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Attach per-run metadata and rewrite report root to a unique subdirectory."""
    report_cfg = config.setdefault("report", {})
    base_output_dir = Path(report_cfg.get("output_dir", "experiments/probe/reports"))
    resolved_run_tag = build_run_tag(config, config_path, run_tag=run_tag)
    run_output_dir = base_output_dir / resolved_run_tag

    runtime = config.setdefault("_runtime", {})
    runtime["config_path"] = str(Path(config_path))
    runtime["config_stem"] = Path(config_path).stem
    runtime["run_tag"] = resolved_run_tag
    runtime["base_output_dir"] = str(base_output_dir)
    runtime["report_root"] = str(run_output_dir)
    runtime["created_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    report_cfg["base_output_dir"] = str(base_output_dir)
    report_cfg["output_dir"] = str(run_output_dir)
    return config


def write_run_metadata(config: dict[str, Any]) -> Path:
    """Persist one small metadata file under the per-run report directory."""
    runtime = config.get("_runtime", {})
    report_root = Path(config["report"]["output_dir"])
    metadata = {
        "run_tag": runtime.get("run_tag"),
        "config_path": runtime.get("config_path"),
        "config_stem": runtime.get("config_stem"),
        "base_output_dir": runtime.get("base_output_dir"),
        "report_root": runtime.get("report_root"),
        "created_at_utc": runtime.get("created_at_utc"),
    }
    output_path = report_root / "run_info.json"
    dump_json(output_path, metadata)
    return output_path
