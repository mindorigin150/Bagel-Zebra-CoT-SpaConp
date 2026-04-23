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

from experiments.probe.plots.existence import (
    BOUNDED_METRICS,
    DEFAULT_METRICS,
    METRIC_LABELS,
    SCOPE_LABELS,
    VARIANT_LABELS,
    _configure_plot_style,
    _format_layer_label,
    _format_metric_value,
    _layer_sort_key,
    load_existence_run,
)
from experiments.probe.utils import dump_json

PROTOCOL_ORDER = (
    "v_static",
    "a_static",
    "va_joint",
    "v_to_a_incremental",
    "a_to_v_incremental",
)

PROTOCOL_LABELS = {
    "v_static": "V-static",
    "a_static": "A-static",
    "va_joint": "VA-joint",
    "v_to_a_incremental": "V→A incremental",
    "a_to_v_incremental": "A→V incremental",
}

PROTOCOL_STYLES = {
    "v_static": {"color": "#1f77b4", "marker": "o"},
    "a_static": {"color": "#d62728", "marker": "s"},
    "va_joint": {"color": "#2ca02c", "marker": "^"},
    "v_to_a_incremental": {"color": "#9467bd", "marker": "D"},
    "a_to_v_incremental": {"color": "#ff7f0e", "marker": "P"},
}

TOKEN_ORDER = ("vit", "vae")
TOKEN_LABELS = {"vit": "ViT Tokens", "vae": "VAE Tokens"}
PLOT_SCOPES = ("overall", "small", "medium", "large")


@dataclass(frozen=True)
class Stage1Run:
    protocol_name: str
    variant: str
    report_root: Path
    report: dict[str, Any]
    run_info: dict[str, Any]


def _slugify(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    normalized = normalized.strip("-_.")
    return normalized or "default"


def _discover_stage1_run(
    reports_root: Path,
    protocol_name: str,
    variant: str,
    split: str,
) -> Stage1Run | None:
    run_root = reports_root / f"stage1_{protocol_name}_{variant}"
    if not run_root.is_dir():
        return None
    loaded = load_existence_run(run_root, split=split, expected_variant=variant)
    report_protocol = str(loaded.report.get("protocol_name", "")).strip()
    if report_protocol != protocol_name:
        raise ValueError(
            f"Run {run_root} reports protocol_name={report_protocol}, expected {protocol_name}"
        )
    return Stage1Run(
        protocol_name=protocol_name,
        variant=variant,
        report_root=run_root,
        report=loaded.report,
        run_info=loaded.run_info,
    )


def discover_stage1_runs(
    reports_root: str | Path,
    split: str,
    variants: Iterable[str] | None = None,
    protocols: Iterable[str] | None = None,
) -> list[Stage1Run]:
    reports_root = Path(reports_root)
    selected_variants = tuple(variants or ("image", "object_only"))
    selected_protocols = tuple(protocols or PROTOCOL_ORDER)
    runs: list[Stage1Run] = []
    for variant in selected_variants:
        for protocol_name in selected_protocols:
            run = _discover_stage1_run(reports_root, protocol_name, variant, split)
            if run is not None:
                runs.append(run)
    if not runs:
        raise FileNotFoundError(
            f"No stage1 existence runs were found under {reports_root} for split={split}"
        )
    return runs


def collect_stage1_rows(runs: list[Stage1Run], metrics: Iterable[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        results = run.report.get("results", {})
        for token_group, token_result in results.items():
            for layer_key, layer_result in token_result.items():
                for scope in PLOT_SCOPES:
                    scope_payload = layer_result["overall"] if scope == "overall" else layer_result["by_bucket"][scope]
                    baseline_payload = scope_payload.get("baseline", {})
                    for metric in metrics:
                        rows.append(
                            {
                                "protocol_name": run.protocol_name,
                                "variant": run.variant,
                                "token_group": token_group,
                                "layer_key": str(layer_key),
                                "metric": metric,
                                "scope": scope,
                                "value": float(scope_payload[metric]),
                                "baseline": float(baseline_payload[metric]),
                            }
                        )
    return rows


def _ordered_variants(rows: list[dict[str, Any]]) -> list[str]:
    variants = sorted({row["variant"] for row in rows})
    preferred = ["image", "object_only"]
    return [variant for variant in preferred if variant in variants] + [
        variant for variant in variants if variant not in preferred
    ]


def _rows_for_protocol_slice(
    rows: list[dict[str, Any]],
    *,
    variant: str,
    token_group: str,
    metric: str,
    scope: str,
    protocol_name: str,
) -> list[dict[str, Any]]:
    return sorted(
        (
            row
            for row in rows
            if row["variant"] == variant
            and row["token_group"] == token_group
            and row["metric"] == metric
            and row["scope"] == scope
            and row["protocol_name"] == protocol_name
        ),
        key=lambda item: _layer_sort_key(item["layer_key"]),
    )


def _baseline_for_subplot(rows: list[dict[str, Any]], *, variant: str, token_group: str, metric: str, scope: str) -> float:
    values = [
        row["baseline"]
        for row in rows
        if row["variant"] == variant
        and row["token_group"] == token_group
        and row["metric"] == metric
        and row["scope"] == scope
    ]
    if not values:
        raise ValueError(
            f"Missing baseline for variant={variant}, token_group={token_group}, metric={metric}, scope={scope}"
        )
    baseline = values[0]
    for value in values[1:]:
        if not np.isclose(value, baseline, atol=1e-8, rtol=1e-6):
            raise ValueError(
                "Inconsistent baseline detected for the same subplot slice: "
                f"{values}"
            )
    return float(baseline)


def _metric_limits(rows: list[dict[str, Any]], metric: str) -> tuple[float, float]:
    metric_values = [row["value"] for row in rows if row["metric"] == metric]
    baseline_values = [row["baseline"] for row in rows if row["metric"] == metric]
    if not metric_values:
        return (0.0, 1.0)
    min_value = min(metric_values + baseline_values)
    max_value = max(metric_values + baseline_values)
    if metric in BOUNDED_METRICS:
        lower = max(0.0, min_value - 0.03)
        upper = min(1.0, max_value + 0.03)
        return lower, upper
    margin = max((max_value - min_value) * 0.12, 1e-3)
    return min_value - margin, max_value + margin


def _ensure_output_dir(output_dir: str | Path | None, split: str, variants: Iterable[str]) -> Path:
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    variant_slug = "-".join(_slugify(item) for item in variants)
    path = Path("experiments/probe/reports/plots") / (
        f"{timestamp}__plot-stage1-protocols__split-{_slugify(split)}__variants-{variant_slug}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _figure_title(metric: str, variant: str) -> str:
    return f"Stage-1 Protocol Comparison: {METRIC_LABELS.get(metric, metric)} ({VARIANT_LABELS.get(variant, variant)})"


def render_protocol_layer_grid(
    rows: list[dict[str, Any]],
    *,
    variant: str,
    metric: str,
    output_dir: Path,
    formats: Iterable[str],
) -> list[str]:
    available_tokens = [token for token in TOKEN_ORDER if any(row["variant"] == variant and row["token_group"] == token for row in rows)]
    if not available_tokens:
        return []

    y_min, y_max = _metric_limits([row for row in rows if row["variant"] == variant], metric)
    fig, axes = plt.subplots(
        nrows=len(available_tokens),
        ncols=len(PLOT_SCOPES),
        figsize=(4.1 * len(PLOT_SCOPES), 3.0 * len(available_tokens)),
        squeeze=False,
        sharex=False,
        sharey="row",
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=PROTOCOL_STYLES[protocol]["color"],
            marker=PROTOCOL_STYLES[protocol]["marker"],
            linewidth=2.2,
            markersize=6.0,
            label=PROTOCOL_LABELS.get(protocol, protocol),
        )
        for protocol in PROTOCOL_ORDER
        if any(row["variant"] == variant and row["protocol_name"] == protocol for row in rows)
    ]
    legend_handles.append(
        Line2D([0], [0], color="#7f7f7f", linestyle="--", linewidth=1.5, label="Baseline")
    )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="black",
            marker="*",
            linestyle="None",
            markersize=10,
            markerfacecolor="#f2c14e",
            markeredgecolor="black",
            label="Best",
        )
    )

    for row_index, token_group in enumerate(available_tokens):
        for col_index, scope in enumerate(PLOT_SCOPES):
            ax = axes[row_index][col_index]
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_ylim(y_min, y_max)
            baseline = _baseline_for_subplot(rows, variant=variant, token_group=token_group, metric=metric, scope=scope)
            ax.axhline(baseline, color="#7f7f7f", linestyle="--", linewidth=1.5, alpha=0.95)

            best_row = None
            for protocol_name in PROTOCOL_ORDER:
                slice_rows = _rows_for_protocol_slice(
                    rows,
                    variant=variant,
                    token_group=token_group,
                    metric=metric,
                    scope=scope,
                    protocol_name=protocol_name,
                )
                if not slice_rows:
                    continue
                x = np.arange(len(slice_rows))
                y = np.asarray([item["value"] for item in slice_rows], dtype=np.float32)
                labels = [_format_layer_label(item["layer_key"]) for item in slice_rows]
                style = PROTOCOL_STYLES[protocol_name]
                ax.plot(
                    x,
                    y,
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=2.2,
                    markersize=5.5,
                    alpha=0.95,
                )
                if best_row is None:
                    best_row = max(slice_rows, key=lambda item: item["value"])
                else:
                    candidate = max(slice_rows, key=lambda item: item["value"])
                    if candidate["value"] > best_row["value"]:
                        best_row = candidate
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha="right")

            if best_row is not None:
                best_slice = _rows_for_protocol_slice(
                    rows,
                    variant=variant,
                    token_group=token_group,
                    metric=metric,
                    scope=scope,
                    protocol_name=best_row["protocol_name"],
                )
                best_x = next(
                    idx for idx, item in enumerate(best_slice) if item["layer_key"] == best_row["layer_key"]
                )
                ax.scatter(
                    [best_x],
                    [best_row["value"]],
                    marker="*",
                    s=130,
                    color="#f2c14e",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=6,
                )
                ax.annotate(
                    f"{PROTOCOL_LABELS.get(best_row['protocol_name'], best_row['protocol_name'])}\nL={_format_layer_label(best_row['layer_key'])}",
                    xy=(best_x, best_row["value"]),
                    xytext=(6, 8),
                    textcoords="offset points",
                    fontsize=7.8,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cfcfcf", alpha=0.92),
                )

            if row_index == 0:
                ax.set_title(SCOPE_LABELS[scope])
            if col_index == 0:
                ax.set_ylabel(f"{TOKEN_LABELS[token_group]}\n{METRIC_LABELS.get(metric, metric)}")
            else:
                ax.set_ylabel("")
            if row_index == len(available_tokens) - 1:
                ax.set_xlabel("Layer")
            else:
                ax.set_xlabel("")

    fig.suptitle(_figure_title(metric, variant), y=1.07)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=min(len(legend_handles), 4),
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))

    written_paths = []
    stem = f"stage1_protocol_layer_grid__variant-{_slugify(variant)}__metric-{_slugify(metric)}"
    for fmt in formats:
        output_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(output_path)
        written_paths.append(str(output_path))
    plt.close(fig)
    return written_paths


def render_best_summary(
    rows: list[dict[str, Any]],
    *,
    variants: Iterable[str],
    output_dir: Path,
    formats: Iterable[str],
) -> list[str]:
    selected_variants = [variant for variant in _ordered_variants(rows) if variant in set(variants)]
    if not selected_variants:
        return []
    fig, axes = plt.subplots(
        nrows=len(selected_variants),
        ncols=len(TOKEN_ORDER),
        figsize=(6.2 * len(TOKEN_ORDER), 3.6 * len(selected_variants)),
        squeeze=False,
        sharey=False,
    )
    metric = "mean_ap"
    scope = "overall"
    for row_index, variant in enumerate(selected_variants):
        for col_index, token_group in enumerate(TOKEN_ORDER):
            ax = axes[row_index][col_index]
            slice_rows = [
                row for row in rows
                if row["variant"] == variant
                and row["token_group"] == token_group
                and row["metric"] == metric
                and row["scope"] == scope
            ]
            if not slice_rows:
                ax.axis("off")
                continue
            baseline = _baseline_for_subplot(rows, variant=variant, token_group=token_group, metric=metric, scope=scope)
            per_protocol = []
            for protocol_name in PROTOCOL_ORDER:
                protocol_rows = [row for row in slice_rows if row["protocol_name"] == protocol_name]
                if not protocol_rows:
                    continue
                best_row = max(protocol_rows, key=lambda item: item["value"])
                per_protocol.append(best_row)

            x = np.arange(len(per_protocol))
            values = np.asarray([item["value"] for item in per_protocol], dtype=np.float32)
            colors = [PROTOCOL_STYLES[item["protocol_name"]]["color"] for item in per_protocol]
            ax.bar(x, values, color=colors, alpha=0.92, width=0.72)
            ax.axhline(baseline, color="#7f7f7f", linestyle="--", linewidth=1.5)
            best_index = int(np.argmax(values))
            ax.bar(
                [x[best_index]],
                [values[best_index]],
                color=colors[best_index],
                edgecolor="black",
                linewidth=1.2,
                width=0.72,
            )
            upper = float(max(values.max(), baseline))
            if metric in BOUNDED_METRICS:
                ax.set_ylim(0.0, min(1.0, upper + 0.12))
            else:
                ax.set_ylim(0.0, upper + max(upper * 0.18, 0.08))
            for bar_index, item in enumerate(per_protocol):
                label = f"{_format_metric_value(metric, item['value'])}\nL={_format_layer_label(item['layer_key'])}"
                if item["value"] >= 0.16:
                    ax.text(
                        x[bar_index],
                        item["value"] - 0.025,
                        label,
                        ha="center",
                        va="top",
                        fontsize=7.4,
                        color="white",
                        bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.18), ec="none"),
                    )
                else:
                    ax.text(
                        x[bar_index],
                        item["value"] + 0.01,
                        label,
                        ha="center",
                        va="bottom",
                        fontsize=7.4,
                    )
            ax.set_xticks(x)
            ax.set_xticklabels(
                [PROTOCOL_LABELS[item["protocol_name"]] for item in per_protocol],
                rotation=25,
                ha="right",
            )
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_title(
                f"{VARIANT_LABELS.get(variant, variant)} | {TOKEN_LABELS[token_group]}",
                pad=12,
            )
            ax.set_ylabel("Best overall mAP")

    fig.suptitle("Stage-1 Best-Layer Summary (overall mAP)", y=1.05)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))

    written_paths = []
    stem = "stage1_protocol_best_summary"
    for fmt in formats:
        output_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(output_path)
        written_paths.append(str(output_path))
    plt.close(fig)
    return written_paths


def render_background_delta_summary(
    rows: list[dict[str, Any]],
    *,
    output_dir: Path,
    formats: Iterable[str],
) -> list[str]:
    variants = set(row["variant"] for row in rows)
    if not {"image", "object_only"}.issubset(variants):
        return []

    fig, axes = plt.subplots(
        nrows=len(TOKEN_ORDER),
        ncols=len(DEFAULT_METRICS),
        figsize=(3.2 * len(DEFAULT_METRICS), 3.3 * len(TOKEN_ORDER)),
        squeeze=False,
        sharey=False,
    )

    for row_index, token_group in enumerate(TOKEN_ORDER):
        for col_index, metric in enumerate(DEFAULT_METRICS):
            ax = axes[row_index][col_index]
            protocol_values = []
            protocol_labels = []
            for protocol_name in PROTOCOL_ORDER:
                best_image_rows = [
                    row for row in rows
                    if row["variant"] == "image"
                    and row["token_group"] == token_group
                    and row["metric"] == metric
                    and row["scope"] == "overall"
                    and row["protocol_name"] == protocol_name
                ]
                best_object_rows = [
                    row for row in rows
                    if row["variant"] == "object_only"
                    and row["token_group"] == token_group
                    and row["metric"] == metric
                    and row["scope"] == "overall"
                    and row["protocol_name"] == protocol_name
                ]
                if not best_image_rows or not best_object_rows:
                    continue
                best_image = max(best_image_rows, key=lambda item: item["value"])
                best_object = max(best_object_rows, key=lambda item: item["value"])
                protocol_values.append((best_image, best_object))
                protocol_labels.append(PROTOCOL_LABELS[protocol_name])

            if not protocol_values:
                ax.axis("off")
                continue

            x = np.arange(len(protocol_values))
            width = 0.34
            image_values = np.asarray([item[0]["value"] for item in protocol_values], dtype=np.float32)
            object_values = np.asarray([item[1]["value"] for item in protocol_values], dtype=np.float32)
            ax.bar(x - width / 2, image_values, width=width, color="#4c78a8", label="With Background")
            ax.bar(x + width / 2, object_values, width=width, color="#f58518", label="Object Only")
            for bar_index, (image_row, object_row) in enumerate(protocol_values):
                delta = object_row["value"] - image_row["value"]
                top = max(image_row["value"], object_row["value"])
                ax.text(
                    x[bar_index],
                    top,
                    f"Δ={delta:+.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                )
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_xticks(x)
            ax.set_xticklabels(protocol_labels, rotation=25, ha="right")
            if row_index == 0:
                ax.set_title(METRIC_LABELS[metric])
            if col_index == 0:
                ax.set_ylabel(TOKEN_LABELS[token_group])

    handles = [
        Line2D([0], [0], color="#4c78a8", linewidth=8, label="With Background"),
        Line2D([0], [0], color="#f58518", linewidth=8, label="Object Only"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.suptitle("Stage-1 Background Effect by Protocol (best overall layer)", y=1.07)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))

    written_paths = []
    stem = "stage1_protocol_background_delta_summary"
    for fmt in formats:
        output_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(output_path)
        written_paths.append(str(output_path))
    plt.close(fig)
    return written_paths


def render_stage1_protocol_plots(
    reports_root: str | Path,
    *,
    split: str = "test",
    variants: Iterable[str] | None = None,
    metrics: Iterable[str] = DEFAULT_METRICS,
    output_dir: str | Path | None = None,
    formats: Iterable[str] = ("pdf", "png"),
) -> dict[str, Any]:
    _configure_plot_style()
    runs = discover_stage1_runs(reports_root, split=split, variants=variants)
    rows = collect_stage1_rows(runs, metrics=metrics)
    available_variants = _ordered_variants(rows)
    resolved_output_dir = _ensure_output_dir(output_dir, split=split, variants=available_variants)

    files: list[str] = []
    for variant in available_variants:
        for metric in metrics:
            files.extend(
                render_protocol_layer_grid(
                    rows,
                    variant=variant,
                    metric=metric,
                    output_dir=resolved_output_dir,
                    formats=formats,
                )
            )

    files.extend(
        render_best_summary(
            rows,
            variants=available_variants,
            output_dir=resolved_output_dir,
            formats=formats,
        )
    )
    files.extend(
        render_background_delta_summary(
            rows,
            output_dir=resolved_output_dir,
            formats=formats,
        )
    )

    manifest = {
        "task": "plot_stage1_protocols",
        "split": split,
        "reports_root": str(Path(reports_root)),
        "variants": available_variants,
        "metrics": list(metrics),
        "protocols": list(PROTOCOL_ORDER),
        "output_dir": str(resolved_output_dir),
        "files": files,
        "runs": [
            {
                "protocol_name": run.protocol_name,
                "variant": run.variant,
                "report_root": str(run.report_root),
                "run_tag": run.run_info.get("run_tag"),
                "config_stem": run.run_info.get("config_stem"),
            }
            for run in runs
        ],
    }
    dump_json(resolved_output_dir / "plot_manifest.json", manifest)
    return manifest
