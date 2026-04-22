from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments.probe.utils import dump_json

DEFAULT_METRICS = (
    "recall_at_1",
    "recall_at_5",
    "mean_ap",
    "pair_auc",
    "positive_negative_gap",
)

METRIC_LABELS = {
    "recall_at_1": "R@1",
    "recall_at_5": "R@5",
    "mean_ap": "mAP",
    "pair_auc": "Same/Diff AUC",
    "positive_negative_gap": "Positive-Negative Gap Δ",
}

SCOPE_LABELS = {
    "overall": "Overall",
    "small": "Small (<=55°)",
    "medium": "Medium (<=105°)",
    "large": "Large (>105°)",
}

VARIANT_LABELS = {
    "image": "With Background",
    "object_only": "Object Only",
}

TOKEN_STYLES = {
    "vit": {"color": "#1f77b4", "marker": "o", "label": "ViT Tokens"},
    "vae": {"color": "#d62728", "marker": "s", "label": "VAE Tokens"},
}

VARIANT_STYLES = {
    "image": {"color": "#4c78a8", "label": "With Background"},
    "object_only": {"color": "#f58518", "label": "Object Only"},
}

BOUNDED_METRICS = {"recall_at_1", "recall_at_5", "mean_ap", "pair_auc"}
PLOT_SCOPES = ("overall", "small", "medium", "large")


@dataclass(frozen=True)
class LoadedExistenceRun:
    report_root: Path
    report_path: Path
    run_info: dict[str, Any]
    report: dict[str, Any]
    image_variant: str
    config_stem: str
    run_tag: str


def _slugify(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    normalized = normalized.strip("-_.")
    return normalized or "default"


def _canonical_variant_label(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant.replace("_", " ").title())


def _layer_sort_key(layer_key: str) -> tuple[int, int]:
    if layer_key == "last":
        return (10_000, 0)
    return (int(layer_key), 0)


def _format_layer_label(layer_key: str) -> str:
    return "Last" if layer_key == "last" else layer_key


def _format_metric_value(metric: str, value: float) -> str:
    if metric in BOUNDED_METRICS:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "grid.color": "#d8dbe2",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.65,
            "lines.linewidth": 2.2,
            "lines.markersize": 6.0,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "savefig.dpi": 300,
        }
    )


def load_existence_run(
    report_root: str | Path,
    split: str,
    expected_variant: str | None = None,
) -> LoadedExistenceRun:
    """Load one run directory and its existence report."""
    report_root = Path(report_root)
    run_info_path = report_root / "run_info.json"
    if not run_info_path.exists():
        raise FileNotFoundError(f"Missing run_info.json under {report_root}")

    candidates = sorted((report_root / "existence").glob(f"{split}__*.json"))
    if not candidates:
        raise FileNotFoundError(f"Missing existence report for split={split} under {report_root}")
    if len(candidates) > 1:
        raise ValueError(
            f"Expected exactly one existence report for split={split} under {report_root}, found {len(candidates)}"
        )

    with run_info_path.open("r", encoding="utf-8") as handle:
        run_info = json.load(handle)
    with candidates[0].open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    if report.get("task") != "existence":
        raise ValueError(f"Report {candidates[0]} is not an existence report")
    if str(report.get("split")) != split:
        raise ValueError(f"Report {candidates[0]} has split={report.get('split')}, expected {split}")

    image_variant = str(report.get("image_variant", "")).strip()
    if expected_variant is not None and image_variant != expected_variant:
        raise ValueError(
            f"Run {report_root} has image_variant={image_variant}, but {expected_variant} was expected"
        )

    return LoadedExistenceRun(
        report_root=report_root,
        report_path=candidates[0],
        run_info=run_info,
        report=report,
        image_variant=image_variant,
        config_stem=str(run_info.get("config_stem", "unknown")),
        run_tag=str(run_info.get("run_tag", report_root.name)),
    )


def _collect_available_sets(runs: list[LoadedExistenceRun]) -> dict[str, Any]:
    per_run = []
    all_variants = []
    for run in runs:
        results = run.report.get("results", {})
        tokens = sorted(results.keys())
        layers_by_token = {token: sorted(results[token].keys(), key=_layer_sort_key) for token in tokens}
        per_run.append(
            {
                "run_tag": run.run_tag,
                "variant": run.image_variant,
                "tokens": tokens,
                "layers_by_token": layers_by_token,
            }
        )
        all_variants.append(run.image_variant)

    common_tokens = sorted(set.intersection(*(set(item["tokens"]) for item in per_run))) if per_run else []
    common_layers = None
    for item in per_run:
        for token in common_tokens:
            token_layers = set(item["layers_by_token"].get(token, []))
            if common_layers is None:
                common_layers = token_layers
            else:
                common_layers &= token_layers
    common_layers = sorted(common_layers or set(), key=_layer_sort_key)

    return {
        "per_run": per_run,
        "available_variants": all_variants,
        "common_tokens": common_tokens,
        "common_layers": common_layers,
    }


def collect_plot_rows(
    runs: list[LoadedExistenceRun],
    metrics: Iterable[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert existence JSON files into one tidy list of plotting rows."""
    metrics = tuple(metrics)
    metadata = _collect_available_sets(runs)
    common_tokens = metadata["common_tokens"]
    common_layers = metadata["common_layers"]

    if not common_tokens:
        raise ValueError("No common token groups were found across the provided runs")
    if not common_layers:
        raise ValueError("No common layer set was found across the provided runs")

    rows: list[dict[str, Any]] = []
    for run in runs:
        run_results = run.report.get("results", {})
        for token_group in common_tokens:
            token_result = run_results.get(token_group, {})
            for layer_key in common_layers:
                layer_result = token_result.get(layer_key)
                if layer_result is None:
                    continue
                for scope in PLOT_SCOPES:
                    scope_payload = layer_result["overall"] if scope == "overall" else layer_result["by_bucket"][scope]
                    baseline_payload = scope_payload.get("baseline", {})
                    for metric in metrics:
                        rows.append(
                            {
                                "source_variant": run.image_variant,
                                "token_group": token_group,
                                "layer_key": str(layer_key),
                                "layer_order": _layer_sort_key(str(layer_key))[0],
                                "scope": scope,
                                "metric": metric,
                                "value": float(scope_payload[metric]),
                                "baseline": float(baseline_payload[metric]),
                                "run_tag": run.run_tag,
                                "config_stem": run.config_stem,
                            }
                        )

    metadata["metrics"] = list(metrics)
    return rows, metadata


def _baseline_for_subplot(rows: list[dict[str, Any]], variant: str, scope: str, metric: str) -> float:
    baseline_values = [
        row["baseline"]
        for row in rows
        if row["source_variant"] == variant and row["scope"] == scope and row["metric"] == metric
    ]
    if not baseline_values:
        raise ValueError(f"Missing baseline for variant={variant}, scope={scope}, metric={metric}")
    baseline = baseline_values[0]
    for value in baseline_values[1:]:
        if not np.isclose(value, baseline, atol=1e-8, rtol=1e-6):
            raise ValueError(
                f"Inconsistent baseline detected for variant={variant}, scope={scope}, metric={metric}: "
                f"{baseline_values}"
            )
    return float(baseline)


def build_best_layers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract the best layer for each variant / token / scope / metric slice."""
    best_records = []
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["source_variant"], row["token_group"], row["scope"], row["metric"])
        grouped.setdefault(key, []).append(row)

    for (variant, token_group, scope, metric), group_rows in sorted(grouped.items()):
        best_row = max(group_rows, key=lambda item: item["value"])
        best_records.append(
            {
                "variant": variant,
                "token_group": token_group,
                "scope": scope,
                "metric": metric,
                "best_layer": best_row["layer_key"],
                "best_value": best_row["value"],
                "baseline": best_row["baseline"],
                "delta_over_baseline": best_row["value"] - best_row["baseline"],
                "run_tag": best_row["run_tag"],
                "config_stem": best_row["config_stem"],
            }
        )

    return {"records": best_records}


def _rows_for_slice(
    rows: list[dict[str, Any]],
    *,
    variant: str,
    scope: str,
    metric: str,
    token_group: str,
) -> list[dict[str, Any]]:
    return sorted(
        (
            row
            for row in rows
            if row["source_variant"] == variant
            and row["scope"] == scope
            and row["metric"] == metric
            and row["token_group"] == token_group
        ),
        key=lambda item: _layer_sort_key(item["layer_key"]),
    )


def _ordered_variants(rows: list[dict[str, Any]]) -> list[str]:
    preferred_order = ["image", "object_only"]
    variants = sorted({row["source_variant"] for row in rows})
    ordered = [variant for variant in preferred_order if variant in variants]
    ordered.extend(variant for variant in variants if variant not in ordered)
    return ordered


def _ordered_tokens(rows: list[dict[str, Any]]) -> list[str]:
    preferred_order = ["vit", "vae"]
    tokens = sorted({row["token_group"] for row in rows})
    ordered = [token for token in preferred_order if token in tokens]
    ordered.extend(token for token in tokens if token not in ordered)
    return ordered


def _metric_axis_limits(rows: list[dict[str, Any]], metric: str) -> tuple[float, float]:
    values = [row["value"] for row in rows if row["metric"] == metric]
    baselines = [row["baseline"] for row in rows if row["metric"] == metric]
    if not values:
        return 0.0, 1.0
    if metric in BOUNDED_METRICS:
        lower = min(0.0, min(baselines) - 0.02)
        upper = 1.05
        return lower, upper

    lower = min(0.0, min(values + baselines))
    upper = max(values + baselines)
    span = max(upper - lower, 1e-6)
    return lower - 0.08 * span, upper + 0.18 * span


def _build_output_dir(
    runs: list[LoadedExistenceRun],
    split: str,
    output_dir: str | Path | None = None,
) -> Path:
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    variant_part = "-".join(_slugify(run.image_variant) for run in runs)
    config_part = "-".join(sorted({_slugify(run.config_stem) for run in runs}))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = (
        Path("experiments/probe/reports/plots")
        / f"{timestamp}__plot-existence__split-{_slugify(split)}__cfg-{config_part}__variants-{variant_part}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(fig: plt.Figure, output_stem: Path, formats: Iterable[str]) -> list[str]:
    written = []
    for file_format in formats:
        output_path = output_stem.with_suffix(f".{file_format}")
        fig.savefig(output_path)
        written.append(str(output_path))
    plt.close(fig)
    return written


def plot_metric_overview(
    rows: list[dict[str, Any]],
    metric: str,
    output_dir: Path,
    formats: Iterable[str],
) -> list[str]:
    """Draw one multi-panel figure for one metric."""
    variants = _ordered_variants(rows)
    tokens = _ordered_tokens(rows)
    layer_keys = sorted({row["layer_key"] for row in rows if row["metric"] == metric}, key=_layer_sort_key)
    x_positions = np.arange(len(layer_keys))
    layer_labels = [_format_layer_label(layer_key) for layer_key in layer_keys]

    fig_height = 3.2 if len(variants) == 1 else 5.6
    fig, axes = plt.subplots(
        len(variants),
        len(PLOT_SCOPES),
        figsize=(16.0, fig_height),
        sharex=True,
        sharey=True,
    )
    axes = np.asarray(axes, dtype=object).reshape(len(variants), len(PLOT_SCOPES))
    y_min, y_max = _metric_axis_limits(rows, metric)

    for row_index, variant in enumerate(variants):
        for col_index, scope in enumerate(PLOT_SCOPES):
            ax = axes[row_index, col_index]
            ax.grid(axis="y")
            ax.set_ylim(y_min, y_max)
            baseline = _baseline_for_subplot(rows, variant, scope, metric)
            ax.axhline(baseline, color="#7f7f7f", linestyle="--", linewidth=1.4)

            best_point = None
            for token_group in tokens:
                token_rows = _rows_for_slice(
                    rows,
                    variant=variant,
                    scope=scope,
                    metric=metric,
                    token_group=token_group,
                )
                if not token_rows:
                    continue
                style = TOKEN_STYLES[token_group]
                y_values = [row["value"] for row in token_rows]
                x_values = [layer_keys.index(row["layer_key"]) for row in token_rows]
                ax.plot(
                    x_values,
                    y_values,
                    color=style["color"],
                    marker=style["marker"],
                    label=style["label"],
                )
                local_best = max(token_rows, key=lambda item: item["value"])
                if best_point is None or local_best["value"] > best_point["value"]:
                    best_point = local_best

            if best_point is not None:
                best_x = layer_keys.index(best_point["layer_key"])
                best_style = TOKEN_STYLES[best_point["token_group"]]
                ax.scatter(
                    [best_x],
                    [best_point["value"]],
                    marker="*",
                    s=180,
                    color=best_style["color"],
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=5,
                )
                ax.annotate(
                    f"best: {best_point['token_group']}@{_format_layer_label(best_point['layer_key'])}",
                    xy=(best_x, best_point["value"]),
                    xytext=(6, 10),
                    textcoords="offset points",
                    fontsize=8,
                    color=best_style["color"],
                    fontweight="bold",
                )

            if row_index == 0:
                ax.set_title(SCOPE_LABELS[scope], pad=10)
            if col_index == 0:
                ax.set_ylabel(_canonical_variant_label(variant))
            ax.set_xticks(x_positions)
            ax.set_xticklabels(layer_labels, rotation=35, ha="right")

    fig.suptitle(f"Existence Probe: {METRIC_LABELS[metric]}", y=1.03)
    fig.supxlabel("Layer")
    fig.supylabel(METRIC_LABELS[metric])

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=TOKEN_STYLES[token_group]["color"],
            marker=TOKEN_STYLES[token_group]["marker"],
            linewidth=2.2,
        )
        for token_group in tokens
    ]
    legend_labels = [TOKEN_STYLES[token_group]["label"] for token_group in tokens]
    legend_handles.extend(
        [
            Line2D([0], [0], color="#7f7f7f", linestyle="--", linewidth=1.4),
            Line2D([0], [0], color="black", marker="*", linewidth=0, markersize=12),
        ]
    )
    legend_labels.extend(["Baseline", "Best Point"])
    fig.legend(legend_handles, legend_labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()

    output_stem = output_dir / f"layer_bucket_{metric}"
    return _save_figure(fig, output_stem, formats)


def plot_background_effect_summary(
    rows: list[dict[str, Any]],
    best_layers: dict[str, Any],
    output_dir: Path,
    formats: Iterable[str],
) -> list[str]:
    """Compare the best overall layer for image vs object_only."""
    variants = _ordered_variants(rows)
    if not {"image", "object_only"}.issubset(set(variants)):
        return []

    best_lookup = {
        (record["variant"], record["token_group"], record["scope"], record["metric"]): record
        for record in best_layers["records"]
    }

    tokens = _ordered_tokens(rows)
    metrics = [metric for metric in DEFAULT_METRICS if any(row["metric"] == metric for row in rows)]
    fig_height = 3.2 if len(tokens) == 1 else 5.2
    fig, axes = plt.subplots(len(tokens), len(metrics), figsize=(16.0, fig_height), sharey="col")
    axes = np.asarray(axes, dtype=object).reshape(len(tokens), len(metrics))

    for row_index, token_group in enumerate(tokens):
        for col_index, metric in enumerate(metrics):
            ax = axes[row_index, col_index]
            ax.grid(axis="y")

            image_record = best_lookup[( "image", token_group, "overall", metric)]
            object_record = best_lookup[( "object_only", token_group, "overall", metric)]
            baseline_image = image_record["baseline"]
            baseline_object = object_record["baseline"]
            if not np.isclose(baseline_image, baseline_object, atol=1e-8, rtol=1e-6):
                raise ValueError(
                    f"Inconsistent baseline between image and object_only for token={token_group}, metric={metric}"
                )

            y_min, y_max = _metric_axis_limits(rows, metric)
            ax.set_ylim(y_min, y_max)
            ax.axhline(baseline_image, color="#7f7f7f", linestyle="--", linewidth=1.4)

            values = [image_record["best_value"], object_record["best_value"]]
            delta = object_record["best_value"] - image_record["best_value"]
            max_index = int(np.argmax(values))
            edge_widths = [1.2, 1.2]
            edge_widths[max_index] = 2.4

            bars = ax.bar(
                [0, 1],
                values,
                width=0.62,
                color=[VARIANT_STYLES["image"]["color"], VARIANT_STYLES["object_only"]["color"]],
                edgecolor="black",
                linewidth=edge_widths,
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["With\nBackground", "Object\nOnly"])

            for bar, record in zip(bars, (image_record, object_record)):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + (y_max - y_min) * 0.02,
                    f"{_format_metric_value(metric, record['best_value'])}\n@{_format_layer_label(record['best_layer'])}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

            ax.text(
                0.04,
                0.95,
                f"Δ={delta:+.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#333333",
            )

            if row_index == 0:
                ax.set_title(METRIC_LABELS[metric], pad=10)
            if col_index == 0:
                ax.set_ylabel(TOKEN_STYLES[token_group]["label"])

    fig.suptitle("Background Effect on the Best Overall Layer", y=1.03)
    legend_handles = [
        Line2D([0], [0], color=VARIANT_STYLES["image"]["color"], linewidth=8),
        Line2D([0], [0], color=VARIANT_STYLES["object_only"]["color"], linewidth=8),
        Line2D([0], [0], color="#7f7f7f", linestyle="--", linewidth=1.4),
    ]
    legend_labels = ["With Background", "Object Only", "Baseline"]
    fig.legend(legend_handles, legend_labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()

    output_stem = output_dir / "background_effect_best_layer_summary"
    return _save_figure(fig, output_stem, formats)


def render_existence_plots(
    *,
    report_root_image: str | Path,
    split: str = "test",
    report_root_object_only: str | Path | None = None,
    metrics: Iterable[str] = DEFAULT_METRICS,
    output_dir: str | Path | None = None,
    formats: Iterable[str] = ("pdf", "png"),
) -> dict[str, Any]:
    """Render publication-style figures for existence reports."""
    _configure_plot_style()
    metrics = tuple(metrics)
    invalid_metrics = [metric for metric in metrics if metric not in DEFAULT_METRICS]
    if invalid_metrics:
        raise ValueError(f"Unsupported metrics: {invalid_metrics}")

    runs = [load_existence_run(report_root_image, split=split, expected_variant="image")]
    if report_root_object_only is not None:
        runs.append(load_existence_run(report_root_object_only, split=split, expected_variant="object_only"))

    output_root = _build_output_dir(runs, split=split, output_dir=output_dir)
    rows, metadata = collect_plot_rows(runs, metrics)
    best_layers = build_best_layers(rows)

    plot_files = []
    for metric in metrics:
        plot_files.extend(plot_metric_overview(rows, metric, output_root, formats))
    plot_files.extend(plot_background_effect_summary(rows, best_layers, output_root, formats))

    manifest = {
        "task": "plot_existence",
        "split": split,
        "output_dir": str(output_root),
        "input_runs": [
            {
                "report_root": str(run.report_root),
                "report_path": str(run.report_path),
                "run_tag": run.run_tag,
                "config_stem": run.config_stem,
                "image_variant": run.image_variant,
            }
            for run in runs
        ],
        "available_variants": metadata["available_variants"],
        "common_tokens": metadata["common_tokens"],
        "common_layers": metadata["common_layers"],
        "metrics": list(metrics),
        "plots": plot_files,
    }
    dump_json(output_root / "plot_manifest.json", manifest)
    dump_json(output_root / "best_layers.json", best_layers)
    return manifest
