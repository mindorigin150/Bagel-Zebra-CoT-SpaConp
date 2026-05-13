"""Visualize data composition across experiment versions.

Usage:  python scripts/vis/plot_data_overview.py [--versions v8 v8b.1] [--output dir/]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.vis._version_registry import (  # noqa: E402
    get_versions,
    add_common_args,
    get_color,
    DISPLAY_NAMES,
    SHORT_NAMES,
    DatasetGroup,
    VersionInfo,
)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalize(weights: list[float]) -> list[float]:
    """Normalize weights so they sum to 1.0."""
    total = sum(weights)
    if total == 0:
        return [0.0] * len(weights)
    return [w / total for w in weights]


def _format_count(n: int | None) -> str:
    """Format a sample count as a human-readable string (e.g. 60.3K)."""
    if n is None:
        return "?"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _dataset_subtitle(ds: DatasetGroup) -> str:
    """Build a subtitle with sample count and objaverse-specific details."""
    parts: list[str] = []
    if ds.sample_count is not None:
        parts.append(f"{_format_count(ds.sample_count)} samples")
    if "object_scale" in ds.extra:
        parts.append(ds.extra["object_scale"])
    if "num_total_views" in ds.extra:
        parts.append(f"{ds.extra['num_total_views']} views")
    if "pose_sampling" in ds.extra:
        parts.append(ds.extra["pose_sampling"])
    # Distinguish objaverse subtypes by loss composition
    if "objaverse" in ds.name:
        if ds.has_vae_transform:
            parts.append("MSE+GenSmoothAP")
        elif ds.has_vit_transform and not ds.has_vae_transform:
            parts.append("SmoothAP only")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Donut chart (one per version)
# ---------------------------------------------------------------------------
def plot_donut(version: VersionInfo, output_dir: Path) -> Path:
    """Create a donut chart for a single version and save it."""
    datasets = version.datasets
    if not datasets:
        return output_dir  # nothing to draw

    weights = [ds.weight for ds in datasets]
    normed = _normalize(weights)
    colors = [get_color(ds.name) for ds in datasets]

    # Build labels: display_name + count + raw weight + percentage
    labels: list[str] = []
    for ds, w, pct in zip(datasets, weights, normed):
        count_str = _format_count(ds.sample_count)
        line = f"{ds.display_name}\n({count_str}, w={w:.2g}, {pct:.1%})"
        sub = _dataset_subtitle(ds)
        # Remove the "X samples" part from subtitle since it's already in the main label
        sub_parts = [p for p in sub.split(", ") if "samples" not in p]
        if sub_parts:
            line += f"\n[{', '.join(sub_parts)}]"
        labels.append(line)

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        normed,
        labels=labels,
        colors=colors,
        autopct="",
        startangle=90,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=1.5),
        pctdistance=0.78,
    )

    # Style label text
    for t in texts:
        t.set_fontsize(8)

    # Center label
    ax.text(0, 0, version.label, ha="center", va="center",
            fontsize=18, fontweight="bold", color="#333333")

    ax.set_title(f"Data Composition — {version.label}", pad=20)
    fig.tight_layout()

    out_path = output_dir / f"data_overview_{version.label}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved donut chart: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Stacked bar chart (cross-version comparison)
# ---------------------------------------------------------------------------
def plot_comparison(versions: list[VersionInfo], output_dir: Path) -> Path:
    """Create a stacked bar chart comparing data mix across versions."""
    # Collect the union of all dataset names (in encounter order)
    all_names: list[str] = []
    seen: set[str] = set()
    for v in versions:
        for ds in v.datasets:
            if ds.name not in seen:
                all_names.append(ds.name)
                seen.add(ds.name)

    # Build a proportions matrix: rows = datasets, cols = versions
    proportions: dict[str, list[float]] = {name: [] for name in all_names}
    for v in versions:
        weight_map = {ds.name: ds.weight for ds in v.datasets}
        weights = [weight_map.get(n, 0.0) for n in all_names]
        normed = _normalize(weights)
        for name, val in zip(all_names, normed):
            proportions[name].append(val)

    version_labels = [v.label for v in versions]
    x = range(len(version_labels))

    fig, ax = plt.subplots(figsize=(10, 6))

    bottom = [0.0] * len(versions)
    for name in all_names:
        vals = proportions[name]
        display = DISPLAY_NAMES.get(name, name)
        color = get_color(name)
        ax.bar(x, vals, bottom=bottom, label=display, color=color,
               edgecolor="white", linewidth=0.8, width=0.5)
        bottom = [b + v for b, v in zip(bottom, vals)]

    ax.set_xticks(list(x))
    ax.set_xticklabels(version_labels, fontweight="bold")
    ax.set_ylabel("Proportion of Total Weight")
    ax.set_ylim(0, 1.05)
    ax.set_title("Data Mix Evolution Across Versions")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
              frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    out_path = output_dir / "data_overview_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison chart: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Sample count summary table
# ---------------------------------------------------------------------------
def plot_count_table(versions: list[VersionInfo], output_dir: Path) -> Path:
    """Create a table figure showing sample counts per dataset per version."""
    # Collect all dataset names
    all_names: list[str] = []
    seen: set[str] = set()
    for v in versions:
        for ds in v.datasets:
            if ds.name not in seen:
                all_names.append(ds.name)
                seen.add(ds.name)

    col_labels = [SHORT_NAMES.get(n, n) for n in all_names] + ["Total"]
    row_labels = [v.label for v in versions]

    cell_text = []
    cell_colors = []
    for v in versions:
        ds_map = {ds.name: ds for ds in v.datasets}
        row = []
        row_c = []
        total = 0
        for name in all_names:
            ds = ds_map.get(name)
            if ds and ds.sample_count is not None:
                row.append(f"{ds.sample_count:,}")
                total += ds.sample_count
                row_c.append("#f0f7ff")
            elif ds:
                row.append("—")
                row_c.append("#f5f5f5")
            else:
                row.append("")
                row_c.append("#fafafa")
        row.append(f"{total:,}" if total > 0 else "—")
        row_c.append("#e8f0fe")
        cell_text.append(row)
        cell_colors.append(row_c)

    fig, ax = plt.subplots(figsize=(max(10, 1.8 * len(col_labels) + 2), 0.8 * len(row_labels) + 2))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellColours=cell_colors,
        rowColours=["#e3e9f2"] * len(row_labels),
        colColours=["#d6e4f0"] * len(col_labels),
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.auto_set_column_width(list(range(len(col_labels))))
    table.scale(1, 2.0)

    # Bold header row, allow wrapping for multi-line short names
    for (r, c), cell in table.get_celld().items():
        if r == 0 or c == -1:
            cell.set_text_props(fontweight="bold")

    ax.set_title("Sample Counts per Dataset", fontsize=14, fontweight="bold", pad=20)
    fig.tight_layout()

    out_path = output_dir / "data_sample_counts.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved count table: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize data composition across experiment versions.",
    )
    add_common_args(parser)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    versions = get_versions(args.versions)
    if not versions:
        print("No versions matched. Nothing to plot.", file=sys.stderr)
        sys.exit(1)

    for v in versions:
        plot_donut(v, output_dir)

    if len(versions) > 1:
        plot_comparison(versions, output_dir)

    plot_count_table(versions, output_dir)

    print("Done.")


if __name__ == "__main__":
    main()
