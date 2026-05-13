# Visualization Toolkit

Generate charts and interactive HTML pages to showcase data composition, loss architecture, and training configuration across experiment versions.

## Quick Start

```bash
# Generate everything (all registered versions)
python scripts/vis/generate_full_report.py

# Open the report
xdg-open scripts/vis/output/report.html
```

## Individual Scripts

### Data Composition Charts

```bash
# All versions
python scripts/vis/plot_data_overview.py

# Specific versions
python scripts/vis/plot_data_overview.py --versions v8b-wd005 v8b.1
```

Outputs: `data_overview_{version}.png` (donut chart per version) + `data_overview_comparison.png` (stacked bar chart).

### Loss Overview

```bash
python scripts/vis/plot_loss_overview.py --versions v8 v8b v8b-wd005 v8b.1
```

Outputs:
- `loss_heatmap.png` — annotated heatmap of loss weights across versions
- `loss_architecture.html` — interactive SVG flow diagram with version selector and loss detail cards

### Example Browser

```bash
python scripts/vis/generate_example_browser.py --version v8b.1 --max-images 8
```

Output: `example_browser.html` — browse one example per data type with inline images and chat-style rendering.

Note: requires access to data files on the machine. Missing data shows a placeholder instead of crashing.

## Adding a New Version

Edit `scripts/vis/_version_registry.py` and append one tuple to `VERSION_CHAIN`:

```python
VERSION_CHAIN = [
    ("v8",        "configs/experiments/v8.yaml"),
    ("v8b",       "configs/experiments/v8b.yaml"),
    ("v8b-wd005", "configs/experiments/v8b-wd005.yaml"),
    ("v8b.1",     "configs/experiments/v8b.1-wd005-co3d-64views-bagel.yaml"),
    # Add new version here:
    ("v9",        "configs/experiments/v9.yaml"),
]
```

Then re-run any script — no other code changes needed.

## Output Directory

All outputs go to `scripts/vis/output/` by default (overridable with `--output`). This directory is gitignored.
