"""Visualize camera pose natural-language descriptions for Objaverse data.

Shows three interaction modes side by side:
  1. **ref (M=1)**: single reference, each target independently described.
  2. **ref (M=3)**: 3 labeled references, each target paired to one.
  3. **chain (M=1)**: single reference, targets chained in proximity order.

Usage::

    python scripts/vis/vis_camera_descriptions.py
    python scripts/vis/vis_camera_descriptions.py --num_objects 3 --output /tmp/cam.html

Requires only numpy, Pillow, and scipy (for old description comparison).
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
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Camera functions (mirrored from objaverse_cond_gen_dataset.py, pure numpy)
# ---------------------------------------------------------------------------

def _pose_to_spherical(pose):
    cam_pos = np.linalg.inv(pose)[:3, 3]
    dist = np.linalg.norm(cam_pos)
    elevation = np.rad2deg(np.arcsin(np.clip(cam_pos[2] / dist, -1, 1)))
    azimuth = np.rad2deg(np.arctan2(cam_pos[0], -cam_pos[1]))
    return azimuth, elevation, dist

def _normalize_angle(deg):
    return (deg + 180) % 360 - 180

def _elevation_label(el_deg):
    if el_deg > 60:  return "from nearly the top"
    if el_deg > 30:  return "from a high angle"
    if el_deg > 10:  return "from slightly above"
    if el_deg > -10: return "at roughly eye level"
    if el_deg > -30: return "from slightly below"
    if el_deg > -60: return "from a low angle"
    return "from nearly the bottom"

def _horizontal_label(delta_az, ref_label="the reference"):
    a = abs(delta_az)
    side = "to the right" if delta_az >= 0 else "to the left"
    if a < 15:  return f"from a similar horizontal angle as {ref_label}"
    if a < 60:  return f"slightly {side} of {ref_label}"
    if a < 120: return f"{side} of {ref_label}"
    if a < 165: return f"far {side} of {ref_label}"
    return f"from the opposite side of {ref_label}"

def _image_axes(pose):
    R = pose[:3, :3]
    img_right = R.T @ np.array([1.0, 0.0, 0.0])
    img_up = -(R.T @ np.array([0.0, 1.0, 0.0]))
    img_fwd = R.T @ np.array([0.0, 0.0, 1.0])
    return img_right, img_up, img_fwd

def _viewer_local_decompose(pose_ref, pose_tgt):
    pos_ref = np.linalg.inv(pose_ref)[:3, 3]
    pos_tgt = np.linalg.inv(pose_tgt)[:3, 3]
    dist = np.linalg.norm(pos_ref)
    ref_dir, tgt_dir = pos_ref / dist, pos_tgt / dist
    img_right, img_up, _ = _image_axes(pose_ref)
    cos_a = np.clip(np.dot(ref_dir, tgt_dir), -1.0, 1.0)
    arc = np.rad2deg(np.arccos(cos_a))
    tang = tgt_dir - np.dot(tgt_dir, ref_dir) * ref_dir
    tn = np.linalg.norm(tang)
    if tn > 1e-6 and arc > 0.5:
        tang /= tn
        lr = np.dot(tang, img_right) * arc
        ud = np.dot(tang, img_up) * arc
    else:
        lr, ud = 0.0, 0.0
    _, tgt_up, tgt_fwd = _image_axes(pose_tgt)
    ref_up_proj = img_up - np.dot(img_up, tgt_fwd) * tgt_fwd
    tgt_up_proj = tgt_up - np.dot(tgt_up, tgt_fwd) * tgt_fwd
    n1, n2 = np.linalg.norm(ref_up_proj), np.linalg.norm(tgt_up_proj)
    if n1 > 1e-6 and n2 > 1e-6:
        cos_r = np.clip(np.dot(ref_up_proj / n1, tgt_up_proj / n2), -1.0, 1.0)
        d_roll = np.rad2deg(np.arccos(cos_r))
        if np.dot(np.cross(ref_up_proj, tgt_up_proj), tgt_fwd) < 0:
            d_roll = -d_roll
    else:
        d_roll = 0.0
    return lr, ud, d_roll

def _pose_to_natural_text(pose_ref, pose_tgt, ref_label="the reference view"):
    az_tgt, el_tgt, _ = _pose_to_spherical(pose_tgt)
    az_ref, _, _ = _pose_to_spherical(pose_ref)
    el_label = _elevation_label(el_tgt)
    h_label = _horizontal_label(_normalize_angle(az_tgt - az_ref), ref_label)
    lr, ud, d_roll = _viewer_local_decompose(pose_ref, pose_tgt)
    lr_r = round(abs(lr) / 5) * 5
    ud_r = round(abs(ud) / 5) * 5
    roll_r = round(abs(d_roll) / 5) * 5
    parts = []
    if lr_r >= 10:
        parts.append(f"about {lr_r}\u00b0 {'to the right' if lr >= 0 else 'to the left'}")
    if ud_r >= 10:
        parts.append(f"about {ud_r}\u00b0 {'upward' if ud >= 0 else 'downward'}")
    desc = f"Based on {ref_label}, generate a novel view of the object {el_label}, {h_label}."
    if parts:
        desc += f" The camera orbits {' and '.join(parts)} from {ref_label}."
    if roll_r >= 10:
        direction = "clockwise" if d_roll >= 0 else "counterclockwise"
        desc += f" The view tilts about {roll_r}\u00b0 {direction}."
    return desc

def _sort_by_proximity(poses, indices):
    remaining = list(indices)
    ordered = [remaining.pop(0)]
    while remaining:
        last_pos = np.linalg.inv(poses[ordered[-1]])[:3, 3]
        dists = [np.linalg.norm(np.linalg.inv(poses[r])[:3, 3] - last_pos)
                 for r in remaining]
        nearest = remaining.pop(int(np.argmin(dists)))
        ordered.append(nearest)
    return ordered

# ---------------------------------------------------------------------------
# OLD description (for comparison)
# ---------------------------------------------------------------------------
def _old_pose_to_text(pose_ref, pose_tgt):
    from scipy.spatial.transform import Rotation
    R_rel = pose_tgt[:3, :3] @ pose_ref[:3, :3].T
    t_rel = pose_tgt[:3, 3] - pose_ref[:3, 3]
    ax, ay, az = Rotation.from_matrix(R_rel).as_rotvec(degrees=True)
    return (
        f"Generate a novel view. Relative rotation from reference: "
        f"axis_x={ax:.1f}\u00b0, axis_y={ay:.1f}\u00b0, axis_z={az:.1f}\u00b0. "
        f"Translation: x={t_rel[0]:.2f}, y={t_rel[1]:.2f}, z={t_rel[2]:.2f}."
    )

# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def load_and_encode(path, max_size=300):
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

def img_html(b64, alt=""):
    if b64:
        return f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;border-radius:6px" />'
    return "<p>(image not found)</p>"

def coords_html(az, el):
    return f'<div class="coords">az={az:.1f}\u00b0 el={el:.1f}\u00b0</div>'

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       background: #f5f5f5; margin: 20px; color: #333; }
h1 { color: #1a1a2e; }
h2 { margin: 30px 0 10px 0; color: #1a1a2e; border-bottom: 2px solid #ddd; padding-bottom: 6px; }
.mode-badge { display: inline-block; padding: 2px 10px; border-radius: 12px;
              font-size: 0.8em; font-weight: 600; color: #fff; margin-left: 8px; }
.badge-ref1  { background: #2196f3; }
.badge-refn  { background: #9c27b0; }
.badge-chain { background: #ff5722; }
.card { background: #fff; border-radius: 10px; padding: 18px; margin: 14px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
.card h3 { margin: 0 0 10px 0; font-size: 1em; color: #333; }
.views-row { display: flex; gap: 16px; overflow-x: auto; padding: 8px 0; align-items: flex-start; }
.view-box { min-width: 260px; max-width: 300px; flex-shrink: 0;
            border: 1px solid #e0e0e0; border-radius: 8px; padding: 10px; background: #fafafa; }
.view-box.ref { border-color: #4a90d9; background: #eef4fb; }
.view-box .label { font-weight: 600; font-size: 0.85em; margin-bottom: 4px; }
.view-box .coords { font-size: 0.78em; color: #666; margin: 3px 0; }
.desc { font-size: 0.82em; padding: 8px; border-radius: 4px; margin: 5px 0;
        line-height: 1.4; word-break: break-word; }
.desc-new { background: #e8f5e9; border-left: 3px solid #4caf50; }
.desc-old { background: #fff3e0; border-left: 3px solid #ff9800; }
.tag { display: inline-block; font-size: 0.72em; padding: 1px 5px; border-radius: 3px;
       font-weight: 600; margin-right: 3px; color: #fff; }
.tag-new { background: #4caf50; }
.tag-old { background: #ff9800; }
.arrow { font-size: 1.6em; color: #999; align-self: center; flex-shrink: 0; }
"""


def _view_box(label, b64, az, el, descs=None, css_class=""):
    """Render a single view box."""
    parts = [
        f'<div class="view-box {css_class}">',
        f'<div class="label">{html.escape(label)}</div>',
        img_html(b64),
        f'<div class="coords">az={az:.1f}\u00b0 el={el:.1f}\u00b0</div>',
    ]
    if descs:
        for tag, cls, text in descs:
            parts.append(
                f'<div class="desc {cls}"><span class="tag {tag}">'
                f'{"NEW" if "new" in tag else "OLD"}</span> {html.escape(text)}</div>'
            )
    parts.append('</div>')
    return ''.join(parts)


def build_section_ref1(obj_name, poses, data_dir, rng, max_targets=4):
    """Mode: ref, M=1 — single reference, random N targets."""
    num_poses = len(poses)
    N = int(rng.randint(1, max_targets + 1))
    ref_idx = int(rng.randint(num_poses))
    tgt_indices = rng.choice([i for i in range(num_poses) if i != ref_idx],
                             size=min(N, num_poses - 1), replace=False)
    az_r, el_r, _ = _pose_to_spherical(poses[ref_idx])
    ref_b64 = load_and_encode(os.path.join(data_dir, obj_name, f"color_{ref_idx:06d}.png"))

    items = [_view_box(f"Reference view (#{ref_idx})", ref_b64, az_r, el_r, css_class="ref")]
    for t in tgt_indices:
        az_t, el_t, _ = _pose_to_spherical(poses[t])
        t_b64 = load_and_encode(os.path.join(data_dir, obj_name, f"color_{t:06d}.png"))
        new_text = _pose_to_natural_text(poses[ref_idx], poses[t], "the reference view")
        old_text = _old_pose_to_text(poses[ref_idx], poses[t])
        items.append(_view_box(
            f"Target (#{t})", t_b64, az_t, el_t,
            descs=[("tag-new", "desc-new", new_text), ("tag-old", "desc-old", old_text)],
        ))

    return (f'<div class="card"><h3>{html.escape(obj_name)} &mdash; M=1, N={len(tgt_indices)}</h3>'
            f'<div class="views-row">{"".join(items)}</div></div>')


def build_section_refn(obj_name, poses, data_dir, rng, max_M=4, max_N=4):
    """Mode: ref, M>1 — random M refs, random N targets."""
    num_poses = len(poses)
    M = int(rng.randint(2, max_M + 1))  # at least 2 for multi-ref
    N = int(rng.randint(1, max_N + 1))
    all_idx = rng.choice(num_poses, size=min(M + N, num_poses), replace=False)
    ref_indices = all_idx[:M]
    tgt_indices = all_idx[M:]

    items = []
    for i, ri in enumerate(ref_indices):
        az, el, _ = _pose_to_spherical(poses[ri])
        b64 = load_and_encode(os.path.join(data_dir, obj_name, f"color_{ri:06d}.png"))
        items.append(_view_box(f"Reference view {i+1} (#{ri})", b64, az, el, css_class="ref"))

    for t in tgt_indices:
        az_t, el_t, _ = _pose_to_spherical(poses[t])
        t_b64 = load_and_encode(os.path.join(data_dir, obj_name, f"color_{t:06d}.png"))
        ref_k = int(rng.randint(M))
        ref_label = f"reference view {ref_k + 1}"
        new_text = _pose_to_natural_text(poses[ref_indices[ref_k]], poses[t], ref_label)
        old_text = _old_pose_to_text(poses[ref_indices[ref_k]], poses[t])
        items.append(_view_box(
            f"Target (#{t}) \u2190 ref {ref_k+1}", t_b64, az_t, el_t,
            descs=[("tag-new", "desc-new", new_text), ("tag-old", "desc-old", old_text)],
        ))

    return (f'<div class="card"><h3>{html.escape(obj_name)} &mdash; M={M}, N={len(tgt_indices)}</h3>'
            f'<div class="views-row">{"".join(items)}</div></div>')


def build_section_chain(obj_name, poses, data_dir, rng, max_targets=4):
    """Mode: chain, M=1 — random N targets chained in proximity order."""
    num_poses = len(poses)
    N = int(rng.randint(2, max_targets + 1))  # at least 2 for chain to be meaningful
    all_idx = rng.choice(num_poses, size=min(1 + N, num_poses), replace=False)
    ref_idx = int(all_idx[0])
    gen_indices = _sort_by_proximity(poses, [int(x) for x in all_idx[1:]])

    az_r, el_r, _ = _pose_to_spherical(poses[ref_idx])
    ref_b64 = load_and_encode(os.path.join(data_dir, obj_name, f"color_{ref_idx:06d}.png"))

    items = [_view_box(f"Reference view (#{ref_idx})", ref_b64, az_r, el_r, css_class="ref")]

    for j, gi in enumerate(gen_indices):
        if j == 0:
            rp = poses[ref_idx]
            rl = "the reference view"
        else:
            rp = poses[gen_indices[j - 1]]
            rl = "the previous view"

        az_t, el_t, _ = _pose_to_spherical(poses[gi])
        t_b64 = load_and_encode(os.path.join(data_dir, obj_name, f"color_{gi:06d}.png"))
        new_text = _pose_to_natural_text(rp, poses[gi], rl)
        step_label = f"Gen {j} (#{gi})" + (" \u2190 ref" if j == 0 else f" \u2190 gen {j-1}")

        items.append('<div class="arrow">\u2192</div>')
        items.append(_view_box(
            step_label, t_b64, az_t, el_t,
            descs=[("tag-new", "desc-new", new_text)],
        ))

    return (f'<div class="card"><h3>{html.escape(obj_name)} &mdash; M=1, N={len(gen_indices)} (chain)</h3>'
            f'<div class="views-row">{"".join(items)}</div></div>')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses_path", default="reference/3DCorrEnhance/data/obj_poses_64.npy")
    parser.add_argument("--obj_list", default="reference/3DCorrEnhance/data/10k.txt")
    parser.add_argument("--data_dir", default="reference/3DCorrEnhance/data/objaverse_renderings")
    parser.add_argument("--num_objects", type=int, default=3, help="Objects per mode section")
    parser.add_argument("--max_cond", type=int, default=4, help="Max M (cond views)")
    parser.add_argument("--max_gen", type=int, default=4, help="Max N (gen views)")
    parser.add_argument("--output", default="scripts/vis/output/camera_descriptions.html")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for attr in ("poses_path", "obj_list", "data_dir", "output"):
        val = getattr(args, attr)
        if not os.path.isabs(val):
            setattr(args, attr, str(PROJECT_ROOT / val))

    rng = np.random.RandomState(args.seed)
    poses = np.load(args.poses_path)
    print(f"Loaded {len(poses)} poses")

    with open(args.obj_list) as f:
        all_objs = [l.strip() for l in f if l.strip()]
    existing = [o for o in all_objs if os.path.isdir(os.path.join(args.data_dir, o))]
    print(f"Found {len(existing)} objects on disk")
    if not existing:
        print("ERROR: no rendered data. Check --data_dir.", file=sys.stderr)
        sys.exit(1)

    n = args.num_objects
    sampled = rng.choice(existing, size=min(n * 3, len(existing)), replace=False)
    objs_ref1 = sampled[:n]
    objs_refn = sampled[n:2*n]
    objs_chain = sampled[2*n:3*n]

    sections = []

    # Section 1: ref M=1
    sections.append(
        '<h2>Mode: ref (M=1)'
        '<span class="mode-badge badge-ref1">single reference</span></h2>'
        '<p style="color:#666;font-size:0.9em">Each target independently references the single cond view.</p>'
    )
    for obj in objs_ref1:
        sections.append(build_section_ref1(obj, poses, args.data_dir, rng, max_targets=args.max_gen))

    # Section 2: ref M>1 (random M, random N)
    sections.append(
        '<h2>Mode: ref (M&gt;1, random M &amp; N)'
        '<span class="mode-badge badge-refn">multi reference</span></h2>'
        '<p style="color:#666;font-size:0.9em">Each target explicitly paired to one of M labeled references. M and N vary per sample.</p>'
    )
    for obj in objs_refn:
        sections.append(build_section_refn(obj, poses, args.data_dir, rng, max_M=args.max_cond, max_N=args.max_gen))

    # Section 3: chain (M=1, random N)
    sections.append(
        '<h2>Mode: chain (M=1, random N)'
        '<span class="mode-badge badge-chain">sequential chain</span></h2>'
        '<p style="color:#666;font-size:0.9em">'
        'gen\u2080 references the cond view; each subsequent gen references the previous gen. '
        'Sorted by proximity for small incremental steps. N varies per sample.</p>'
    )
    for obj in objs_chain:
        sections.append(build_section_chain(obj, poses, args.data_dir, rng, max_targets=args.max_gen))

    html_content = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Camera Description — Three Modes</title>"
        f"<style>{CSS}</style></head><body>"
        "<h1>Camera Pose Description — Mixed Mode Visualization</h1>"
        f"{''.join(sections)}"
        "</body></html>"
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        f.write(html_content)
    print(f"\nHTML written to {args.output}")
    print(f"  3 modes x {n} objects (M and N randomized per sample)")


if __name__ == "__main__":
    main()
