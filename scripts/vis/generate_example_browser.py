"""Generate a self-contained HTML page for browsing one example from each data type.

Usage:
    python scripts/vis/generate_example_browser.py --version v8b.1 [--output dir/]

Output:
    {output}/example_browser.html
"""

import argparse
import base64
import html
import io
import json
import os
import re
import sys
from pathlib import Path

import yaml
from PIL import Image

# ---------------------------------------------------------------------------
# Project root and imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.vis._version_registry import (
    get_versions,
    get_all_labels,
    get_color,
    DISPLAY_NAMES,
    PROJECT_ROOT as PROJ_ROOT,
)
from train.config_loader import load_yaml


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def load_and_encode_image(path: str, max_size: int = 400) -> str | None:
    """Load an image, resize to fit max_size, return base64-encoded JPEG string."""
    try:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as e:
        print(f"  Warning: could not load image {path}: {e}", file=sys.stderr)
        return None


def img_tag(b64: str, alt: str = "image", extra_style: str = "") -> str:
    """Return an <img> tag from base64 data."""
    style = "max-width:400px;max-height:400px;border-radius:6px;margin:4px;"
    if extra_style:
        style += extra_style
    return f'<img src="data:image/jpeg;base64,{b64}" alt="{html.escape(alt)}" style="{style}" />'


# ---------------------------------------------------------------------------
# JSONL-based dataset card
# ---------------------------------------------------------------------------
JSONL_DATASET_TYPES = {"think_trace", "co3d_qa_jsonl", "mindcube_text_cot_jsonl"}

# Patterns used in CO3D data for inline image references
IMAGE_REF_PATTERN = re.compile(r'<image_start>\[([^\]]+)\]<image_end>')


def _render_one_example(ds_name: str, data_item: dict, image_prefix: str) -> str:
    """Render one JSONL example as chat HTML, dispatching by dataset type."""
    if ds_name == "think_trace":
        return _render_think_trace(data_item, image_prefix)
    elif ds_name == "co3d_qa_jsonl":
        return _render_co3d_qa(data_item, image_prefix)
    elif ds_name == "mindcube_text_cot_jsonl":
        return _render_mindcube(data_item, image_prefix)
    else:
        return (
            '<div class="chat-bubble user">'
            f'<pre>{html.escape(json.dumps(list(data_item.keys()), indent=2))}</pre>'
            '</div>'
        )


def _short_jsonl_label(path: str) -> str:
    """Extract a short label from a JSONL path, e.g. 'task1_cot_2step_v5.1'."""
    parts = Path(path).parts
    # Try to find the task directory name (e.g. task1_cot_2step_v5.1)
    for p in reversed(parts):
        if p.startswith("task") or p.startswith("MindCube"):
            return p
    # Fallback: parent/filename
    return "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _build_jsonl_card(
    ds_name: str,
    ds_display_name: str,
    ds_raw: dict,
) -> str:
    """Build the HTML card content for a JSONL-based dataset.

    Reads the first valid example from EACH JSONL file in jsonl_path_list.
    """
    jsonl_paths = ds_raw.get("jsonl_path_list", [])
    image_prefix = ds_raw.get("image_prefix_dir", "")
    weight = ds_raw.get("weight", 1.0)
    is_mandatory = ds_raw.get("is_mandatory", False)

    # Build metadata bar
    meta_html = (
        f'<div class="meta-bar">'
        f'Weight: {weight} | JSONL files: {len(jsonl_paths)} | '
        f'Mandatory: {"Yes" if is_mandatory else "No"}'
        f'</div>'
    )

    # Read first example from each JSONL file
    examples_html_parts = []
    any_found = False

    for jp in jsonl_paths:
        short_label = _short_jsonl_label(jp)

        if not os.path.isfile(jp):
            examples_html_parts.append(
                f'<div class="example-card">'
                f'<div class="example-header">{html.escape(short_label)}'
                f' <span style="color:#999;font-size:0.85em">(file not found)</span></div>'
                f'</div>'
            )
            continue

        data_item = None
        try:
            with open(jp) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data_item = json.loads(line)
                    break
        except Exception as e:
            print(f"  Warning: error reading {jp}: {e}", file=sys.stderr)

        if data_item is None:
            examples_html_parts.append(
                f'<div class="example-card">'
                f'<div class="example-header">{html.escape(short_label)}'
                f' <span style="color:#999;font-size:0.85em">(empty)</span></div>'
                f'</div>'
            )
            continue

        any_found = True
        messages_html = _render_one_example(ds_name, data_item, image_prefix)
        examples_html_parts.append(
            f'<div class="example-card">'
            f'<div class="example-header">{html.escape(short_label)}</div>'
            f'<div class="chat-area">{messages_html}</div>'
            f'</div>'
        )

    if not any_found:
        return _unavailable_card(ds_display_name, weight, len(jsonl_paths), is_mandatory)

    examples_html = "\n".join(examples_html_parts)
    return f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}{examples_html}'


def _safe_render_text(
    text: str, data_item: dict, image_prefix: str,
) -> str:
    """Escape plain text and replace <image_start>[key]<image_end> with inline images.

    The key insight: we must match image tokens BEFORE html.escape(),
    because escape turns '<' into '&lt;' which breaks the regex.
    We split on the pattern, escape only the plain-text segments,
    and replace image tokens with <img> tags.
    """
    parts = IMAGE_REF_PATTERN.split(text)
    # split yields: [text, key, text, key, text, ...]
    result = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            result.append(html.escape(part))
        else:
            key = part
            rel_path = data_item.get(key)
            if rel_path is None:
                images_dict = data_item.get("images", {})
                if isinstance(images_dict, dict):
                    rel_path = images_dict.get(key)
            if rel_path is None:
                result.append(f"[{html.escape(key)}]")
                continue
            full_path = os.path.join(image_prefix, rel_path)
            b64 = load_and_encode_image(full_path)
            if b64 is None:
                result.append(f"[{html.escape(key)}: load failed]")
                continue
            result.append(img_tag(b64, alt=key))
    return "".join(result)


def _style_think_blocks(text: str) -> str:
    """Wrap <think>...</think> content in a styled div."""
    def _replacer(m):
        content = m.group(1)
        return (
            '<div class="think-block">'
            f'<span class="think-label">Thinking</span> '
            f'{content}'
            '</div>'
        )
    return re.sub(r'<think>(.*?)</think>', _replacer, text, flags=re.DOTALL)


def _style_answer_blocks(text: str) -> str:
    """Wrap <answer>...</answer> content in a styled span."""
    def _replacer(m):
        content = m.group(1)
        return f'<span class="answer-tag">{content}</span>'
    return re.sub(r'<answer>(.*?)</answer>', _replacer, text, flags=re.DOTALL)


def _render_think_trace(data_item: dict, image_prefix: str) -> str:
    """Render a think_trace sample as chat bubbles."""
    parts = []

    # System prompt
    system_prompt = (
        "You are an AI reasoning assistant capable of step-by-step interleaved "
        "text and visual chain of thought. Wrap your reasoning with "
        "&lt;think&gt;&lt;/think&gt; tokens. Provide your final answer in the "
        "format '&lt;answer&gt;Final Answer: &lt;answer here&gt;&lt;/answer&gt;'."
    )
    parts.append(f'<div class="chat-bubble system"><b>System:</b> {system_prompt}</div>')

    # User question
    question = data_item.get("Question", data_item.get("question", ""))
    if question:
        q_html = _safe_render_text(f"Question: {question}", data_item, image_prefix)
        parts.append(f'<div class="chat-bubble user"><b>User:</b><br>{q_html}</div>')

    # Reasoning trace
    trace = data_item.get("Text Reasoning Trace", "")
    if trace:
        trace = re.sub(r'THOUGHT\s*\d+:\s*', '', trace)
        t_html = _safe_render_text(trace, data_item, image_prefix)
        t_html = f'<div class="think-block"><span class="think-label">Thinking</span><br>{t_html}</div>'
        parts.append(f'<div class="chat-bubble assistant"><b>Assistant:</b><br>{t_html}</div>')

    # Final answer
    final_ans = data_item.get("Final Answer", "")
    if final_ans:
        ans_html = html.escape(f"Final Answer: {final_ans}")
        ans_html = f'<span class="answer-tag">{ans_html}</span>'
        parts.append(f'<div class="chat-bubble assistant"><b>Answer:</b><br>{ans_html}</div>')

    return "\n".join(parts)


def _render_co3d_qa(data_item: dict, image_prefix: str) -> str:
    """Render a co3d_qa_jsonl sample as chat bubbles."""
    parts = []

    system_prompt = (
        "You are a visual question answering assistant. "
        "Answer the question directly in the format "
        "'&lt;answer&gt;Final Answer: &lt;answer here&gt;&lt;/answer&gt;'."
    )
    parts.append(f'<div class="chat-bubble system"><b>System:</b> {system_prompt}</div>')

    question = data_item.get("Question", data_item.get("question", ""))
    if question:
        q_html = _safe_render_text(f"Question: {question}", data_item, image_prefix)
        parts.append(f'<div class="chat-bubble user"><b>User:</b><br>{q_html}</div>')

    final_ans = data_item.get("Final Answer", "")
    if final_ans:
        ans_html = html.escape(f"Final Answer: {final_ans}")
        ans_html = f'<span class="answer-tag">{ans_html}</span>'
        parts.append(f'<div class="chat-bubble assistant"><b>Answer:</b><br>{ans_html}</div>')

    return "\n".join(parts)


def _render_mindcube(data_item: dict, image_prefix: str) -> str:
    """Render a mindcube_text_cot_jsonl sample as chat bubbles."""
    parts = []

    system_prompt = (
        "You are an AI reasoning assistant capable of step-by-step text chain of thought. "
        "Wrap your reasoning with &lt;think&gt;&lt;/think&gt; tokens. "
        "Provide your final answer in the format "
        "'&lt;answer&gt;Final Answer: &lt;answer here&gt;&lt;/answer&gt;'."
    )
    parts.append(f'<div class="chat-bubble system"><b>System:</b> {system_prompt}</div>')

    # Images come as a list in 'images' field
    image_list = data_item.get("images", [])
    if isinstance(image_list, list):
        img_tags = []
        for img_path in image_list:
            full = os.path.join(image_prefix, img_path)
            b64 = load_and_encode_image(full)
            if b64:
                img_tags.append(img_tag(b64, alt=os.path.basename(img_path)))
        if img_tags:
            parts.append(
                '<div class="image-grid">'
                f'<div class="grid-label">Input Images ({len(image_list)} total)</div>'
                f'<div class="grid-images">{"".join(img_tags)}</div>'
                '</div>'
            )

    question = data_item.get("question", "")
    if question:
        q_html = html.escape(f"Question: {question}")
        parts.append(f'<div class="chat-bubble user"><b>User:</b><br>{q_html}</div>')

    reasoning = data_item.get("reasoning_chain", "")
    if reasoning:
        r_html = html.escape(reasoning)
        r_html = f'<div class="think-block"><span class="think-label">Thinking</span><br>{r_html}</div>'
        parts.append(f'<div class="chat-bubble assistant"><b>Assistant:</b><br>{r_html}</div>')

    gt = data_item.get("gt_answer", "")
    if gt:
        ans_html = f'<span class="answer-tag">{html.escape(f"Final Answer: {gt}")}</span>'
        parts.append(f'<div class="chat-bubble assistant"><b>Answer:</b><br>{ans_html}</div>')

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Objaverse dataset card
# ---------------------------------------------------------------------------
OBJAVERSE_TYPES = {"objaverse_cond_gen", "objaverse_gen_corr"}

RENDERING_DIR = PROJECT_ROOT / "reference" / "3DCorrEnhance" / "data" / "objaverse_renderings"


def _build_objaverse_card(
    ds_name: str,
    ds_display_name: str,
    ds_raw: dict,
) -> str:
    """Build the HTML card content for an objaverse dataset."""
    weight = ds_raw.get("weight", 1.0)
    is_mandatory = ds_raw.get("is_mandatory", False)
    num_cond = ds_raw.get("num_cond_views", "?")
    num_gen = ds_raw.get("num_gen_views", "?")
    obj_list_rel = ds_raw.get("obj_list_path", "")
    pose_sampling = ds_raw.get("pose_sampling", "random")
    num_used = ds_raw.get("num_used_data", "all")

    obj_list_path = PROJECT_ROOT / obj_list_rel if obj_list_rel else None

    # Determine loss types for this dataset
    has_vae = "image_transform_args" in ds_raw
    if has_vae:
        loss_info = "MSE + GenSmoothAP"
    else:
        loss_info = "GenSmoothAP"

    meta_html = (
        f'<div class="meta-bar">'
        f'Weight: {weight} | '
        f'Cond views: {num_cond} | Gen views: {num_gen} | '
        f'Sampling: {html.escape(str(pose_sampling))} | '
        f'Objects: {num_used} | '
        f'Losses: <b>{loss_info}</b> | '
        f'Mandatory: {"Yes" if is_mandatory else "No"}'
        f'</div>'
    )

    # Try to find the first object and load its renderings
    if obj_list_path is None or not obj_list_path.is_file():
        return (
            f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}'
            f'<div class="unavailable">Object list not found: '
            f'{html.escape(str(obj_list_path))}</div>'
        )

    first_obj = None
    try:
        with open(obj_list_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    first_obj = line
                    break
    except Exception as e:
        return (
            f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}'
            f'<div class="unavailable">Could not read object list: {html.escape(str(e))}</div>'
        )

    if first_obj is None:
        return (
            f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}'
            f'<div class="unavailable">Object list is empty.</div>'
        )

    obj_render_dir = RENDERING_DIR / first_obj
    if not obj_render_dir.is_dir():
        return (
            f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}'
            f'<div class="unavailable">Rendering directory not found for object: '
            f'{html.escape(first_obj)}</div>'
        )

    # Load color_*.png files
    color_files = sorted(obj_render_dir.glob("color_*.png"))
    if not color_files:
        return (
            f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}'
            f'<div class="unavailable">No color_*.png files found for object: '
            f'{html.escape(first_obj)}</div>'
        )

    # Split into condition and generation views
    try:
        n_cond = int(num_cond)
    except (TypeError, ValueError):
        n_cond = min(4, len(color_files) // 2)
    try:
        n_gen = int(num_gen)
    except (TypeError, ValueError):
        n_gen = min(4, len(color_files) - n_cond)

    n_cond_show = min(n_cond, len(color_files))
    n_gen_show = min(n_gen, len(color_files) - n_cond_show)

    cond_files = color_files[:n_cond_show]
    gen_files = color_files[n_cond_show : n_cond_show + n_gen_show]

    cond_tags = []
    for cf in cond_files:
        b64 = load_and_encode_image(str(cf))
        if b64:
            cond_tags.append(img_tag(b64, alt=cf.name))

    gen_tags = []
    for gf in gen_files:
        b64 = load_and_encode_image(str(gf))
        if b64:
            gen_tags.append(img_tag(b64, alt=gf.name))

    obj_info = (
        f'<div class="meta-bar" style="margin-top:8px;">'
        f'Object: <code>{html.escape(first_obj)}</code> | '
        f'Total renderings: {len(color_files)}'
        f'</div>'
    )

    grids = ""
    if cond_tags:
        grids += (
            '<div class="image-grid">'
            f'<div class="grid-label">Condition Views ({n_cond_show}/{num_cond})</div>'
            f'<div class="grid-images">{"".join(cond_tags)}</div>'
            '</div>'
        )
    if gen_tags:
        grids += (
            '<div class="image-grid">'
            f'<div class="grid-label">Generation Views ({n_gen_show}/{num_gen})</div>'
            f'<div class="grid-images">{"".join(gen_tags)}</div>'
            '</div>'
        )

    return f'<h2>{html.escape(ds_display_name)}</h2>{meta_html}{obj_info}{grids}'


# ---------------------------------------------------------------------------
# Unavailable placeholder
# ---------------------------------------------------------------------------
def _unavailable_card(display_name: str, weight: float, num_jsonl: int, is_mandatory: bool) -> str:
    meta_html = (
        f'<div class="meta-bar">'
        f'Weight: {weight} | JSONL files: {num_jsonl} | '
        f'Mandatory: {"Yes" if is_mandatory else "No"}'
        f'</div>'
    )
    return (
        f'<h2>{html.escape(display_name)}</h2>{meta_html}'
        f'<div class="unavailable">Data not available on this machine</div>'
    )


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------
HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Example Browser &mdash; {version_label}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #f5f5f7;
    color: #1d1d1f;
    line-height: 1.6;
  }}
  .container {{
    max-width: 1200px;
    margin: 0 auto;
    padding: 20px;
  }}
  h1 {{
    text-align: center;
    margin-bottom: 6px;
    font-size: 1.8em;
    color: #1d1d1f;
  }}
  .subtitle {{
    text-align: center;
    color: #6e6e73;
    margin-bottom: 24px;
    font-size: 0.95em;
  }}

  /* Tabs */
  .tab-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 20px;
    border-bottom: 2px solid #d2d2d7;
    padding-bottom: 8px;
  }}
  .tab-btn {{
    padding: 8px 18px;
    border: 1px solid #d2d2d7;
    border-radius: 8px 8px 0 0;
    background: #fff;
    cursor: pointer;
    font-size: 0.9em;
    font-weight: 500;
    color: #6e6e73;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{
    background: #e8e8ed;
  }}
  .tab-btn.active {{
    background: #0071e3;
    color: #fff;
    border-color: #0071e3;
  }}

  /* Tab panels */
  .tab-panel {{
    display: none;
  }}
  .tab-panel.active {{
    display: block;
  }}

  /* Card */
  .card {{
    background: #fff;
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 4px 12px rgba(0,0,0,0.04);
    padding: 24px;
    margin-bottom: 16px;
  }}
  .card h2 {{
    font-size: 1.3em;
    margin-bottom: 12px;
    color: #1d1d1f;
  }}
  .meta-bar {{
    background: #f5f5f7;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 0.85em;
    color: #6e6e73;
    margin-bottom: 16px;
  }}
  .meta-bar code {{
    background: #e8e8ed;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.9em;
  }}

  /* Chat area */
  .chat-area {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}

  /* Chat bubbles */
  .chat-bubble {{
    padding: 14px 18px;
    border-radius: 12px;
    max-width: 90%;
    font-size: 0.92em;
    word-wrap: break-word;
    overflow-wrap: break-word;
    line-height: 1.7;
  }}
  .chat-bubble b {{
    display: inline-block;
    margin-bottom: 4px;
  }}
  .chat-bubble.system {{
    background: #f0f0f5;
    color: #6e6e73;
    align-self: center;
    max-width: 95%;
    font-size: 0.85em;
    text-align: center;
    border: 1px solid #e0e0e5;
  }}
  .chat-bubble.user {{
    background: #e3f2fd;
    align-self: flex-start;
    border: 1px solid #bbdefb;
  }}
  .chat-bubble.assistant {{
    background: #e8f5e9;
    align-self: flex-end;
    border: 1px solid #c8e6c9;
  }}
  .chat-bubble img {{
    display: block;
    margin: 8px 0;
  }}

  /* Think block */
  .think-block {{
    background: #fffde7;
    border-left: 3px solid #ffd54f;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 8px 0;
    font-style: italic;
    font-size: 0.9em;
    color: #5d4037;
    white-space: pre-wrap;
  }}
  .think-label {{
    font-weight: 700;
    font-style: normal;
    color: #f9a825;
    font-size: 0.85em;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}

  /* Answer tag */
  .answer-tag {{
    background: #e8f5e9;
    border: 1px solid #a5d6a7;
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 600;
    color: #2e7d32;
  }}

  /* Image grid */
  .image-grid {{
    margin: 12px 0;
  }}
  .grid-label {{
    font-weight: 600;
    font-size: 0.9em;
    color: #6e6e73;
    margin-bottom: 8px;
  }}
  .grid-images {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .grid-images img {{
    border: 1px solid #e0e0e5;
  }}

  /* Example cards (one per JSONL file) */
  .example-card {{
    border: 1px solid #e0e0e5;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
    background: #fafbfc;
  }}
  .example-header {{
    font-weight: 700;
    font-size: 0.95em;
    color: #333;
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid #e8e8ed;
  }}

  /* Unavailable */
  .unavailable {{
    background: #fff3e0;
    border: 1px solid #ffe0b2;
    border-radius: 8px;
    padding: 20px;
    text-align: center;
    color: #e65100;
    font-weight: 500;
  }}

  /* Footer */
  .footer {{
    text-align: center;
    color: #999;
    font-size: 0.8em;
    margin-top: 30px;
    padding: 12px 0;
  }}
</style>
</head>
<body>
<div class="container">
  <h1>Example Browser</h1>
  <div class="subtitle">Version: {version_label} &mdash; one example per dataset</div>

  <div class="tab-bar" id="tab-bar">
{tab_buttons}
  </div>

{tab_panels}

  <div class="footer">
    Generated by <code>generate_example_browser.py</code> for version <b>{version_label}</b>.
  </div>
</div>

<script>
(function() {{
  var buttons = document.querySelectorAll('.tab-btn');
  var panels = document.querySelectorAll('.tab-panel');
  buttons.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      var target = btn.getAttribute('data-tab');
      buttons.forEach(function(b) {{ b.classList.remove('active'); }});
      panels.forEach(function(p) {{ p.classList.remove('active'); }});
      btn.classList.add('active');
      document.getElementById(target).classList.add('active');
    }});
  }});
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------
def generate_html(version_label: str, output_dir: Path) -> Path:
    """Generate the example browser HTML file."""
    versions = get_versions([version_label])
    if not versions:
        print(f"Error: version '{version_label}' not found.", file=sys.stderr)
        print(f"Available versions: {', '.join(get_all_labels())}", file=sys.stderr)
        sys.exit(1)

    version = versions[0]

    # Load the raw data config YAML to get JSONL paths
    cfg = load_yaml(str(PROJECT_ROOT / version.experiment_yaml))
    data_cfg_rel = cfg.get("data", {}).get("dataset_config_file", "")
    data_cfg_path = (PROJECT_ROOT / data_cfg_rel).resolve()

    data_raw: dict = {}
    if data_cfg_path.is_file():
        with open(data_cfg_path) as f:
            data_raw = yaml.safe_load(f) or {}

    # Build cards for each dataset
    cards: list[tuple[str, str, str]] = []  # (tab_id, tab_label, card_html)

    for i, ds in enumerate(version.datasets):
        tab_id = f"tab-{i}"
        ds_raw = data_raw.get(ds.name, {})

        print(f"Processing dataset: {ds.name} ({ds.display_name})...")

        if ds.name in JSONL_DATASET_TYPES:
            card_html = _build_jsonl_card(ds.name, ds.display_name, ds_raw)
        elif ds.name in OBJAVERSE_TYPES:
            card_html = _build_objaverse_card(ds.name, ds.display_name, ds_raw)
        else:
            # Unknown type — show as unavailable with basic info
            card_html = (
                f'<h2>{html.escape(ds.display_name)}</h2>'
                f'<div class="meta-bar">Weight: {ds.weight}</div>'
                f'<div class="unavailable">Unknown dataset type: {html.escape(ds.name)}</div>'
            )

        cards.append((tab_id, ds.display_name, card_html))

    # Build tab buttons and panels
    tab_buttons_lines = []
    tab_panels_lines = []
    for idx, (tab_id, label, card_html) in enumerate(cards):
        active_cls = " active" if idx == 0 else ""
        tab_buttons_lines.append(
            f'    <button class="tab-btn{active_cls}" data-tab="{tab_id}">'
            f'{html.escape(label)}</button>'
        )
        tab_panels_lines.append(
            f'  <div class="tab-panel{active_cls}" id="{tab_id}">'
            f'<div class="card">{card_html}</div></div>'
        )

    final_html = HTML_TEMPLATE.format(
        version_label=html.escape(version_label),
        tab_buttons="\n".join(tab_buttons_lines),
        tab_panels="\n".join(tab_panels_lines),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "example_browser.html"
    out_path.write_text(final_html, encoding="utf-8")
    print(f"\nSaved: {out_path}  ({out_path.stat().st_size / 1024:.0f} KB)")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a self-contained HTML page for browsing one example from each data type.",
    )
    parser.add_argument(
        "--version", type=str, required=True,
        help=f"Version label to generate examples for. Options: {', '.join(get_all_labels())}",
    )
    parser.add_argument(
        "--output", type=str,
        default=str(PROJECT_ROOT / "scripts" / "vis" / "output"),
        help="Output directory (default: scripts/vis/output/)",
    )
    args = parser.parse_args()

    generate_html(
        version_label=args.version,
        output_dir=Path(args.output),
    )


if __name__ == "__main__":
    main()
