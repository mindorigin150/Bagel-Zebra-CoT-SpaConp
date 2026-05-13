"""Diagnostic visualization: decompose each pose into (az, el, roll) and show
the effect of varying each parameter independently on a single object.

Usage::

    python scripts/vis/vis_angle_diagnostic.py \
        --obj 000-147/a79e589231004a1b85c2b787093cf18a

Requires only numpy and Pillow.
"""

import argparse
import base64
import html
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------------------
# Pose decomposition
# ---------------------------------------------------------------------------

def decompose_pose(pose):
    """Decompose 4x4 obj2cam pose into (azimuth, elevation, roll) in degrees.

    Convention: Z-up, -Y forward (Blender/Objaverse).
    """
    cam_pos = np.linalg.inv(pose)[:3, 3]
    dist = np.linalg.norm(cam_pos)
    el = np.rad2deg(np.arcsin(np.clip(cam_pos[2] / dist, -1, 1)))
    az = np.rad2deg(np.arctan2(cam_pos[0], -cam_pos[1]))

    R = pose[:3, :3]
    # Image up = -camera_Y due to Blender coordinate change ["X", "-Y", "-Z"]
    cam_up_obj = -(R.T @ np.array([0.0, 1.0, 0.0]))
    view_dir = -cam_pos / dist

    # Ideal up: project Z-world onto plane perpendicular to view_dir
    z_world = np.array([0.0, 0.0, 1.0])
    ideal_up = z_world - np.dot(z_world, view_dir) * view_dir
    n = np.linalg.norm(ideal_up)
    if n < 1e-6:  # looking straight up/down
        ideal_up = np.array([0.0, -1.0, 0.0]) - np.dot(np.array([0.0, -1.0, 0.0]), view_dir) * view_dir
        n = np.linalg.norm(ideal_up)
    ideal_up /= n

    actual_up = cam_up_obj - np.dot(cam_up_obj, view_dir) * view_dir
    actual_up /= np.linalg.norm(actual_up)

    cos_r = np.clip(np.dot(ideal_up, actual_up), -1, 1)
    cross = np.cross(ideal_up, actual_up)
    sign = np.sign(np.dot(cross, view_dir))
    roll = sign * np.rad2deg(np.arccos(cos_r))

    return az, el, roll


# ---------------------------------------------------------------------------
# Image helper
# ---------------------------------------------------------------------------

def load_and_encode(path, max_size=250):
    try:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if max(w, h) > max_size:
            s = max_size / max(w, h)
            img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Section definitions
# ---------------------------------------------------------------------------

SECTIONS = [
    {
        "title": "Section 1: Azimuth Sweep",
        "subtitle": "el=0\u00b0, roll=0\u00b0 \u2014 pure horizontal orbit",
        "poses": [25, 24, 23, 22, 21, 20, 19, 18, 17, 16],
        "highlight": "az",
    },
    {
        "title": "Section 2: Elevation Sweep (roll=0\u00b0)",
        "subtitle": "az=0\u00b0, roll=0\u00b0 \u2014 camera moves up/down",
        "poses": [0, 25, 41],
        "highlight": "el",
    },
    {
        "title": "Section 3: Elevation + Roll=\u00b1180\u00b0",
        "subtitle": "az\u224818\u00b0, roll=\u00b1180\u00b0 \u2014 shows image-flip effect of 180\u00b0 roll",
        "poses": [7, 30, 40],
        "highlight": "el",
    },
    {
        "title": "Section 4: Roll Sweep (az\u224890\u00b0, el\u22480\u00b0)",
        "subtitle": "Same viewing direction, varying roll",
        "poses": [22, 42, 62, 46, 59],
        "highlight": "roll",
    },
    {
        "title": "Section 5: Roll Sweep (az\u2248-90\u00b0, el\u22480\u00b0)",
        "subtitle": "Same viewing direction, varying roll (opposite side)",
        "poses": [18, 43, 61, 47, 63],
        "highlight": "roll",
    },
]

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       background: #f5f5f5; margin: 20px; color: #333; }
h1 { color: #1a1a2e; margin-bottom: 4px; }
h1 + p { color: #666; margin-top: 0; }
.section { background: #fff; border-radius: 10px; padding: 18px 20px; margin: 18px 0;
           box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
.section h2 { margin: 0 0 2px 0; font-size: 1.05em; color: #16213e; }
.section .sub { font-size: 0.85em; color: #777; margin: 0 0 10px 0; }
.row { display: flex; gap: 14px; overflow-x: auto; padding: 6px 0; }
.card { min-width: 200px; max-width: 240px; flex-shrink: 0;
        border: 1px solid #ddd; border-radius: 8px; padding: 8px;
        background: #fafafa; text-align: center; }
.card img { width: 100%; border-radius: 4px; }
.card .idx { font-weight: 700; font-size: 0.8em; color: #555; margin-bottom: 4px; }
.card .angles { font-size: 0.78em; color: #444; line-height: 1.5; }
.card .angles .hl { font-weight: 700; color: #d32f2f; }
.card.front { border-color: #4a90d9; background: #eef4fb; }
"""


def build_html(obj_name, sections_data):
    secs = []
    for sec in sections_data:
        cards = []
        for item in sec["items"]:
            b64 = item["b64"]
            img_tag = ('<img src="data:image/jpeg;base64,%s" />' % b64) if b64 else "<p>(n/a)</p>"
            hl = sec["highlight"]

            def fmt(name, val):
                cls = ' class="hl"' if name == hl else ""
                return '<span%s>%s=%.1f\u00b0</span>' % (cls, name, val)

            angles_html = " &nbsp; ".join([
                fmt("az", item["az"]),
                fmt("el", item["el"]),
                fmt("roll", item["roll"]),
            ])
            is_front = "front" if item["idx"] == 25 else ""
            cards.append(
                '<div class="card %s">'
                '<div class="idx">#%d%s</div>'
                '%s'
                '<div class="angles">%s</div>'
                '</div>' % (is_front, item["idx"], " (FRONT)" if is_front else "", img_tag, angles_html)
            )

        secs.append(
            '<div class="section">'
            '<h2>%s</h2>'
            '<p class="sub">%s</p>'
            '<div class="row">%s</div>'
            '</div>' % (html.escape(sec["title"]), html.escape(sec["subtitle"]), "".join(cards))
        )

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Angle Diagnostic: %s</title>"
        "<style>%s</style></head><body>"
        "<h1>Angle Diagnostic</h1>"
        "<p>Object: <code>%s</code></p>"
        "%s"
        "</body></html>" % (html.escape(obj_name), CSS, html.escape(obj_name), "".join(secs))
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obj", default="000-147/a79e589231004a1b85c2b787093cf18a")
    parser.add_argument("--poses_path", default="reference/3DCorrEnhance/data/obj_poses_64.npy")
    parser.add_argument("--data_dir", default="reference/3DCorrEnhance/data/objaverse_renderings")
    parser.add_argument("--output", default="scripts/vis/output/angle_diagnostic.html")
    args = parser.parse_args()

    for attr in ("poses_path", "data_dir", "output"):
        val = getattr(args, attr)
        if not os.path.isabs(val):
            setattr(args, attr, str(PROJECT_ROOT / val))

    poses = np.load(args.poses_path)
    print("Loaded %d poses" % poses.shape[0])

    # Pre-compute decomposition for all poses
    decomp = {}
    for i in range(poses.shape[0]):
        decomp[i] = decompose_pose(poses[i])

    # Build sections
    sections_data = []
    for sec in SECTIONS:
        items = []
        for idx in sec["poses"]:
            az, el, roll = decomp[idx]
            img_path = os.path.join(args.data_dir, args.obj, "color_%06d.png" % idx)
            b64 = load_and_encode(img_path)
            if b64 is None:
                print("  Warning: missing %s" % img_path)
            items.append({"idx": idx, "az": az, "el": el, "roll": roll, "b64": b64})
        sections_data.append({
            "title": sec["title"],
            "subtitle": sec["subtitle"],
            "highlight": sec["highlight"],
            "items": items,
        })

    html_content = build_html(args.obj, sections_data)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        f.write(html_content)
    print("HTML written to %s" % args.output)


if __name__ == "__main__":
    main()
