"""Visualize loss weights and architecture across experiment versions.

Outputs:
  - loss_heatmap.png       Annotated heatmap of loss weights per version
  - loss_architecture.html Self-contained interactive loss architecture page

Usage:  python scripts/vis/plot_loss_overview.py [--versions v8 v8b.1] [--output dir/]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.vis._version_registry import (  # noqa: E402
    get_versions,
    add_common_args,
    get_loss_color,
    LOSS_DISPLAY_NAMES,
    LOSS_COLORS,
    LossConfig,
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

# Column keys for the heatmap (loss names + training params)
LOSS_KEYS = ["cross_entropy", "mse", "gen_smoothap"]
EXTRA_KEYS = ["cot_loss_weight", "weight_decay"]
ALL_COLUMN_KEYS = LOSS_KEYS + EXTRA_KEYS
COLUMN_LABELS = {
    "cross_entropy": "Cross-Entropy",
    "mse": "MSE",
    "gen_smoothap": "GenSmoothAP\n(Gen)",
    "cot_loss_weight": "CoT Loss\nWeight",
    "weight_decay": "Weight\nDecay",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _get_cell_value(version: VersionInfo, col: str):
    """Return (value: float|None, enabled: bool) for a heatmap cell."""
    if col in LOSS_KEYS:
        for lc in version.losses:
            if lc.name == col:
                if not lc.enabled:
                    return None, False
                return lc.weight, True
        return None, False
    # Extra training params
    val = version.training_params.get(col)
    if val is None:
        return None, False
    return float(val), True


def _version_to_dict(v: VersionInfo) -> dict:
    """Serialize a VersionInfo into a JSON-friendly dict for the HTML."""
    losses = []
    for lc in v.losses:
        losses.append({
            "name": lc.name,
            "display_name": lc.display_name,
            "enabled": lc.enabled,
            "weight": lc.weight,
            "params": lc.params,
            "color": get_loss_color(lc.name),
        })
    return {
        "label": v.label,
        "description": v.description,
        "losses": losses,
        "training_params": v.training_params,
    }


# ---------------------------------------------------------------------------
# Output A: Static PNG heatmap
# ---------------------------------------------------------------------------
def plot_heatmap(versions: list[VersionInfo], output_dir: Path) -> Path:
    """Create an annotated heatmap of loss weights and save it as PNG."""
    n_rows = len(versions)
    n_cols = len(ALL_COLUMN_KEYS)

    # Build numeric matrix and annotation matrix
    matrix = np.full((n_rows, n_cols), np.nan)
    annotations = [[""]*n_cols for _ in range(n_rows)]
    enabled_mask = np.zeros((n_rows, n_cols), dtype=bool)

    for i, v in enumerate(versions):
        for j, col in enumerate(ALL_COLUMN_KEYS):
            val, is_enabled = _get_cell_value(v, col)
            if val is not None:
                matrix[i, j] = val
                annotations[i][j] = f"{val:g}"
                enabled_mask[i, j] = True
            else:
                annotations[i][j] = "OFF"

    # Determine a reasonable vmax (ignore NaN)
    valid = matrix[~np.isnan(matrix)]
    vmax = float(valid.max()) if valid.size > 0 else 1.0
    vmin = 0.0

    fig, ax = plt.subplots(figsize=(2.0 * n_cols + 1.5, 1.0 * n_rows + 1.5))

    # Draw cells manually for better control
    cmap = plt.cm.YlOrRd
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for i in range(n_rows):
        for j in range(n_cols):
            if enabled_mask[i, j]:
                color = cmap(norm(matrix[i, j]))
                text_color = "white" if norm(matrix[i, j]) > 0.55 else "#222222"
            else:
                color = "#e0e0e0"
                text_color = "#888888"

            rect = plt.Rectangle((j, i), 1, 1, facecolor=color,
                                 edgecolor="white", linewidth=2)
            ax.add_patch(rect)
            ax.text(j + 0.5, i + 0.5, annotations[i][j],
                    ha="center", va="center", fontsize=11,
                    fontweight="bold", color=text_color)

    # Axes
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)  # top-to-bottom
    ax.set_xticks([k + 0.5 for k in range(n_cols)])
    ax.set_xticklabels([COLUMN_LABELS[c] for c in ALL_COLUMN_KEYS],
                       fontsize=9, fontweight="bold")
    ax.set_yticks([k + 0.5 for k in range(n_rows)])
    ax.set_yticklabels([v.label for v in versions], fontsize=11, fontweight="bold")
    ax.tick_params(length=0)

    # Divider line between losses and extra params
    ax.axvline(x=len(LOSS_KEYS), color="#666666", linewidth=1.5, linestyle="--")

    ax.set_title("Loss Weights Across Versions", pad=14)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Weight Value", fontsize=9)

    fig.tight_layout()

    out_path = output_dir / "loss_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Output B: Self-contained interactive HTML
# ---------------------------------------------------------------------------
LOSS_DESCRIPTIONS = {
    "cross_entropy": {
        "title": "Cross-Entropy",
        "desc": "Standard language modeling loss. Applied to text tokens (both reasoning and QA answers). cot_loss_weight downweights chain-of-thought tokens. Normalized by total CE token count across all ranks.",
        "formula": "L_ce = sum(ce_i) * world_size / total_ce_tokens",
    },
    "mse": {
        "title": "MSE (VAE Latent)",
        "desc": "Reconstruction loss for image generation. Predicts v_t = (x_1 - x_0), the flow direction from data to noise. Only applied to timesteps > 0.",
        "formula": "L_mse = mean(||pred - target||^2) * world_size / total_mse_tokens",
    },
    "gen_smoothap": {
        "title": "GenSmoothAP (Gen)",
        "desc": "Same as SmoothAP but applied to the generation (VAE/LLM) side. Uses descriptors from generated image features. Ensures geometric consistency in generated images.",
        "formula": "L_gen = mean(1 - AP), AP = (AP_fwd + AP_bwd) / 2  (dual-direction)",
    },
}


def _build_html(versions: list[VersionInfo]) -> str:
    """Build the self-contained HTML string."""
    version_data = json.dumps([_version_to_dict(v) for v in versions], separators=(",", ":"))
    loss_desc_json = json.dumps(LOSS_DESCRIPTIONS, separators=(",", ":"))
    loss_colors_json = json.dumps(LOSS_COLORS, separators=(",", ":"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Loss Architecture Overview</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
         margin: 0; padding: 24px 32px; background: #f8f9fa; color: #222; line-height: 1.5; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 4px; }}
  .subtitle {{ color: #666; font-size: 0.9rem; margin-bottom: 20px; }}
  .controls {{ display: flex; align-items: center; gap: 12px; margin-bottom: 24px; }}
  .controls label {{ font-weight: 600; }}
  select {{ padding: 6px 12px; font-size: 0.95rem; border: 1px solid #ccc; border-radius: 6px; background: #fff; }}
  .version-desc {{ font-style: italic; color: #555; font-size: 0.85rem; min-height: 1.3em; }}
  /* SVG flow diagram */
  .diagram-container {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 10px;
                        padding: 20px; margin-bottom: 24px; overflow-x: auto; }}
  svg text {{ font-family: inherit; }}
  .node-box {{ stroke-width: 1.5; rx: 6; ry: 6; }}
  .node-label {{ font-size: 12px; font-weight: 600; fill: #fff; text-anchor: middle;
                 dominant-baseline: central; pointer-events: none; }}
  .arrow {{ stroke-width: 2; fill: none; marker-end: url(#arrowhead); }}
  .loss-box {{ stroke-width: 2; rx: 8; ry: 8; }}
  .loss-label {{ font-size: 11px; font-weight: 700; text-anchor: middle;
                 dominant-baseline: central; pointer-events: none; }}
  /* Cards */
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px;
            margin-bottom: 24px; }}
  .card {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 10px; padding: 16px;
           transition: border-color 0.2s, opacity 0.2s; }}
  .card.disabled {{ opacity: 0.45; border-color: #ddd; }}
  .card-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .card-title {{ font-size: 1rem; font-weight: 700; }}
  .badge {{ font-size: 0.7rem; padding: 2px 8px; border-radius: 10px; font-weight: 600; text-transform: uppercase; }}
  .badge-on {{ background: #d4edda; color: #155724; }}
  .badge-off {{ background: #e2e3e5; color: #6c757d; }}
  .card-desc {{ font-size: 0.82rem; color: #555; margin-bottom: 8px; }}
  .card-formula {{ font-family: "SF Mono", "Fira Code", monospace; font-size: 0.78rem;
                   background: #f4f4f8; border-radius: 4px; padding: 6px 10px; margin-bottom: 8px;
                   word-break: break-all; }}
  .card-params {{ font-size: 0.78rem; color: #444; }}
  .card-params span {{ display: inline-block; background: #eef; border-radius: 3px;
                       padding: 1px 6px; margin: 2px 3px 2px 0; }}
  /* Total loss */
  .total-loss {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 10px; padding: 16px 20px;
                 font-family: "SF Mono", "Fira Code", monospace; font-size: 0.88rem;
                 margin-bottom: 8px; }}
  .total-loss strong {{ font-family: inherit; }}
</style>
</head>
<body>

<h1>Loss Architecture Overview</h1>
<p class="subtitle">Interactive visualization of loss functions across experiment versions</p>

<div class="controls">
  <label for="vsel">Version:</label>
  <select id="vsel"></select>
  <span id="vdesc" class="version-desc"></span>
</div>

<!-- SVG Diagram -->
<div class="diagram-container">
  <svg id="diagram" width="820" height="220" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrowhead" markerWidth="8" markerHeight="6" refX="8" refY="3" orient="auto">
        <polygon points="0 0, 8 3, 0 6" fill="#888"/>
      </marker>
    </defs>
    <!-- Gen path -->
    <rect class="node-box" id="n-input2" x="10" y="60" width="100" height="36" fill="#5a6abf"/>
    <text class="node-label" x="60" y="78">Input Images</text>
    <line class="arrow" x1="110" y1="78" x2="145" y2="78" stroke="#888"/>
    <rect class="node-box" id="n-vae-enc" x="148" y="60" width="100" height="36" fill="#5a6abf"/>
    <text class="node-label" x="198" y="78">VAE encoder</text>
    <line class="arrow" x1="248" y1="78" x2="283" y2="78" stroke="#888"/>
    <rect class="node-box" id="n-llm" x="286" y="60" width="60" height="36" fill="#5a6abf"/>
    <text class="node-label" x="316" y="78">LLM</text>

    <!-- LLM -> gen_refine_conv -> GenSmoothAP -->
    <line class="arrow" x1="346" y1="78" x2="420" y2="78" stroke="#888"/>
    <rect class="node-box" id="n-gen-refine" x="423" y="60" width="130" height="36" fill="#5a6abf"/>
    <text class="node-label" x="488" y="78">gen_refine_conv</text>
    <line class="arrow" x1="553" y1="78" x2="598" y2="78" stroke="#888"/>
    <rect class="loss-box" id="loss-gen_smoothap" x="601" y="52" width="170" height="52" fill="#FBC15E" stroke="#FBC15E"/>
    <text class="loss-label" id="lbl-gen_smoothap" x="686" y="78">GenSmoothAP Loss</text>

    <!-- LLM -> text logits -> CE Loss -->
    <line class="arrow" x1="316" y1="96" x2="316" y2="135" stroke="#888"/>
    <rect class="node-box" id="n-logits" x="266" y="138" width="100" height="36" fill="#5a6abf"/>
    <text class="node-label" x="316" y="156">text logits</text>
    <line class="arrow" x1="366" y1="156" x2="420" y2="156" stroke="#888"/>
    <rect class="loss-box" id="loss-cross_entropy" x="423" y="140" width="140" height="36" fill="#E24A33" stroke="#E24A33"/>
    <text class="loss-label" id="lbl-cross_entropy" x="493" y="158">CE Loss</text>

    <!-- LLM -> VAE latents -> MSE Loss -->
    <line class="arrow" x1="316" y1="96" x2="316" y2="190" stroke="#888"/>
    <polyline class="arrow" points="316,193 490,193" stroke="#888" fill="none" marker-end="url(#arrowhead)"/>
    <rect class="node-box" id="n-latents" x="380" y="180" width="110" height="30" fill="#5a6abf"/>
    <text class="node-label" x="435" y="195">VAE latents</text>
    <line class="arrow" x1="490" y1="195" x2="555" y2="195" stroke="#888"/>
    <rect class="loss-box" id="loss-mse" x="558" y="178" width="130" height="36" fill="#348ABD" stroke="#348ABD"/>
    <text class="loss-label" id="lbl-mse" x="623" y="196">MSE Loss</text>
  </svg>
</div>

<!-- Loss detail cards -->
<div class="cards" id="cards"></div>

<!-- Total loss formula -->
<div class="total-loss" id="total-loss"></div>

<script>
const VERSIONS = {version_data};
const LOSS_DESC = {loss_desc_json};
const LOSS_COLORS = {loss_colors_json};
const DISABLED_FILL = "#d0d0d0";
const DISABLED_STROKE = "#bbb";

const sel = document.getElementById("vsel");
const descEl = document.getElementById("vdesc");
const cardsEl = document.getElementById("cards");
const totalEl = document.getElementById("total-loss");

// Populate selector
VERSIONS.forEach((v, i) => {{
  const o = document.createElement("option");
  o.value = i; o.textContent = v.label;
  sel.appendChild(o);
}});

sel.addEventListener("change", () => render(VERSIONS[sel.value]));

function render(v) {{
  descEl.textContent = v.description || "";

  // Update SVG diagram
  const lossNames = ["cross_entropy", "mse", "gen_smoothap"];
  lossNames.forEach(name => {{
    const box = document.getElementById("loss-" + name);
    const lbl = document.getElementById("lbl-" + name);
    const loss = v.losses.find(l => l.name === name);
    const enabled = loss && loss.enabled;
    if (box) {{
      box.setAttribute("fill", enabled ? (LOSS_COLORS[name] || "#999") : DISABLED_FILL);
      box.setAttribute("stroke", enabled ? (LOSS_COLORS[name] || "#999") : DISABLED_STROKE);
    }}
    if (lbl) {{
      lbl.setAttribute("fill", enabled ? "#fff" : "#999");
    }}
  }});

  // Build cards
  cardsEl.innerHTML = "";
  lossNames.forEach(name => {{
    const loss = v.losses.find(l => l.name === name);
    const info = LOSS_DESC[name] || {{}};
    const enabled = loss && loss.enabled;
    const weight = loss ? loss.weight : 0;
    const params = loss ? loss.params : {{}};

    const card = document.createElement("div");
    card.className = "card" + (enabled ? "" : " disabled");
    card.style.borderLeftColor = enabled ? (LOSS_COLORS[name] || "#999") : "#ddd";
    card.style.borderLeftWidth = "4px";

    let paramsHtml = "";
    const pkeys = Object.keys(params);
    if (pkeys.length > 0) {{
      paramsHtml = '<div class="card-params"><strong>Parameters:</strong> ' +
        pkeys.map(k => "<span>" + k + "=" + JSON.stringify(params[k]) + "</span>").join(" ") +
        "</div>";
    }}

    card.innerHTML =
      '<div class="card-header">' +
        '<span class="card-title">' + (info.title || name) + '</span>' +
        '<span class="badge ' + (enabled ? "badge-on" : "badge-off") + '">' +
          (enabled ? "ON  w=" + weight : "OFF") + '</span>' +
      '</div>' +
      '<div class="card-desc">' + (info.desc || "") + '</div>' +
      '<div class="card-formula">' + (info.formula || "") + '</div>' +
      paramsHtml;

    cardsEl.appendChild(card);
  }});

  // Total loss formula with actual weights
  const parts = [];
  lossNames.forEach(name => {{
    const loss = v.losses.find(l => l.name === name);
    if (loss && loss.enabled) {{
      const short = {{"cross_entropy":"ce","mse":"mse","gen_smoothap":"gen"}}[name] || name;
      parts.push(loss.weight + " * L_" + short);
    }}
  }});
  totalEl.innerHTML = "<strong>L_total = " + (parts.length > 0 ? parts.join(" + ") : "0") + "</strong>";
}}

// Initial render
render(VERSIONS[0]);
</script>
</body>
</html>"""


def write_html(versions: list[VersionInfo], output_dir: Path) -> Path:
    """Generate and save the interactive HTML page."""
    html = _build_html(versions)
    out_path = output_dir / "loss_architecture.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved interactive HTML: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize loss weights and architecture across experiment versions.",
    )
    add_common_args(parser)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    versions = get_versions(args.versions)
    if not versions:
        print("No versions matched. Nothing to plot.", file=sys.stderr)
        sys.exit(1)

    plot_heatmap(versions, output_dir)
    write_html(versions, output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
