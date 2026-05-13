#!/usr/bin/env python3
"""
Diagnostic script: Why do toyplane and cake have very few d<0.005 positive
samples compared to stopsign after scene-extent normalization?

For each of the 3 test sequences we:
  a. Raw scene extent (before normalization)
  b. Number of foreground pixels per view (point density)
  c. Normalized kp3d bounding box (min/max per axis) for each view
  d. Overlap counts at multiple distance thresholds
  e. Depth noise estimate via nearest-neighbor matching
  f. Angular separation between the two views
"""

import os
import sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

# ── helpers (copied from test file) ───────────────────────────

PREFIX = "/data2/interleaved-umm"
TEST_SEQUENCES = [
    "data/raw_images_v5/toyplane/380_44927_89783",
    "data/raw_images_v5/stopsign/433_61508_120200",
    "data/raw_images_v5/cake/424_59174_115048",
]
NUM_KEYPOINTS = 3000


def _img_coord_2_obj_coord(kp2d, depth, k, pose_obj2cam):
    inv_k = np.linalg.inv(k[:3, :3])
    kp2d = kp2d[:, :2]
    kp2d = np.concatenate((kp2d, np.ones((kp2d.shape[0], 1))), 1)
    kp2d_int = np.round(kp2d).astype(int)[:, :2]
    kp_depth = depth[kp2d_int[:, 1], kp2d_int[:, 0]]
    kp2d_cam = np.expand_dims(kp_depth, 1) * kp2d
    kp3d_cam = np.dot(inv_k, kp2d_cam.T).T
    kp3d_cam_pad1 = np.concatenate(
        (kp3d_cam, np.ones((kp2d_cam.shape[0], 1))), 1
    ).T
    kp3d_obj = np.dot(np.linalg.inv(pose_obj2cam), kp3d_cam_pad1).T
    return kp3d_obj[:, :3]


def load_seq(rel_seq):
    seq_dir = os.path.join(PREFIX, rel_seq)
    npz = np.load(os.path.join(seq_dir, "camera_poses.npz"), allow_pickle=True)
    extrinsics = npz["extrinsics"]
    intrinsics = npz["intrinsics"]
    filenames = [str(f) for f in npz["filenames"]]
    return seq_dir, extrinsics, intrinsics, filenames


def load_depth(seq_dir, fname):
    stem = os.path.splitext(fname)[0]
    depth_path = os.path.join(seq_dir, "depth", stem + ".png")
    depth = np.array(Image.open(depth_path)).astype(np.float32) / 1000.0
    return depth


def sample_keypoints(depth, num_kp=NUM_KEYPOINTS):
    fg = depth > 0
    kp2d = np.stack(np.where(fg), -1)[:, ::-1].copy().astype(np.float32)
    if len(kp2d) == 0:
        return None, 0
    n_fg = len(kp2d)
    replace = n_fg < num_kp
    chosen = np.random.choice(n_fg, num_kp, replace=replace)
    return kp2d[chosen], n_fg


def backproject(kp2d, depth, K, E_3x4):
    pose_4x4 = np.eye(4, dtype=np.float32)
    pose_4x4[:3, :] = E_3x4
    return _img_coord_2_obj_coord(kp2d, depth, K, pose_4x4)


def camera_position(E_3x4):
    """World-space camera centre: C = -R^T t"""
    R = E_3x4[:3, :3]
    t = E_3x4[:3, 3]
    return -R.T @ t


def optical_axis(E_3x4):
    """World-space optical axis (unit vector along camera Z in world)."""
    R = E_3x4[:3, :3]
    # Camera Z axis in world = R^T @ [0,0,1]
    return R.T @ np.array([0.0, 0.0, 1.0])


def angle_between(v1, v2):
    cos = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12), -1, 1)
    return np.degrees(np.arccos(cos))


# ── main diagnostic ──────────────────────────────────────────

def main():
    np.random.seed(42)

    print("=" * 80)
    print("  DIAGNOSTIC: SmoothAP positive-sample counts after extent normalization")
    print("=" * 80)

    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]
        n = len(filenames)
        idx_a, idx_b = 0, n // 4

        print(f"\n{'=' * 80}")
        print(f"  SEQUENCE: {cat}  ({rel_seq})")
        print(f"  Total frames: {n},  idx_a={idx_a}, idx_b={idx_b}")
        print(f"{'=' * 80}")

        # ---- load data ----
        depth_a = load_depth(seq_dir, filenames[idx_a])
        depth_b = load_depth(seq_dir, filenames[idx_b])
        K_a, E_a = intrinsics[idx_a], extrinsics[idx_a]
        K_b, E_b = intrinsics[idx_b], extrinsics[idx_b]

        kp2d_a, nfg_a = sample_keypoints(depth_a, NUM_KEYPOINTS)
        kp2d_b, nfg_b = sample_keypoints(depth_b, NUM_KEYPOINTS)
        if kp2d_a is None or kp2d_b is None:
            print("  *** No foreground pixels, skipping ***")
            continue

        kp3d_a_raw = backproject(kp2d_a, depth_a, K_a, E_a)
        kp3d_b_raw = backproject(kp2d_b, depth_b, K_b, E_b)

        # ---- (a) Raw scene extent ----
        all_raw = np.concatenate([kp3d_a_raw, kp3d_b_raw], axis=0)
        bbox_min_raw = all_raw.min(axis=0)
        bbox_max_raw = all_raw.max(axis=0)
        bbox_range_raw = bbox_max_raw - bbox_min_raw
        extent_raw = np.linalg.norm(bbox_range_raw)

        print(f"\n  (a) Raw scene extent = {extent_raw:.6f}")
        print(f"      BBox range (x,y,z) = ({bbox_range_raw[0]:.6f}, {bbox_range_raw[1]:.6f}, {bbox_range_raw[2]:.6f})")
        print(f"      BBox min = ({bbox_min_raw[0]:.6f}, {bbox_min_raw[1]:.6f}, {bbox_min_raw[2]:.6f})")
        print(f"      BBox max = ({bbox_max_raw[0]:.6f}, {bbox_max_raw[1]:.6f}, {bbox_max_raw[2]:.6f})")

        # individual view extents
        ext_a = np.linalg.norm(kp3d_a_raw.max(axis=0) - kp3d_a_raw.min(axis=0))
        ext_b = np.linalg.norm(kp3d_b_raw.max(axis=0) - kp3d_b_raw.min(axis=0))
        print(f"      View A extent = {ext_a:.6f},  View B extent = {ext_b:.6f}")

        # depth stats
        valid_da = depth_a[depth_a > 0]
        valid_db = depth_b[depth_b > 0]
        print(f"      Depth A: min={valid_da.min():.4f} max={valid_da.max():.4f} median={np.median(valid_da):.4f}")
        print(f"      Depth B: min={valid_db.min():.4f} max={valid_db.max():.4f} median={np.median(valid_db):.4f}")

        # ---- (b) Foreground pixel count ----
        print(f"\n  (b) Foreground pixels:  view A = {nfg_a:,}   view B = {nfg_b:,}")
        print(f"      Image size: {depth_a.shape[1]}x{depth_a.shape[0]} = {depth_a.shape[0]*depth_a.shape[1]:,} total pixels")

        # ---- normalize (same as test_4) ----
        if extent_raw > 1e-6:
            kp3d_a = kp3d_a_raw / extent_raw
            kp3d_b = kp3d_b_raw / extent_raw
        else:
            kp3d_a = kp3d_a_raw
            kp3d_b = kp3d_b_raw

        # ---- (c) Normalized bounding box ----
        print(f"\n  (c) Normalized kp3d bounding box:")
        for label, pts in [("A", kp3d_a), ("B", kp3d_b)]:
            mn = pts.min(axis=0)
            mx = pts.max(axis=0)
            rng = mx - mn
            print(f"      View {label}: min=({mn[0]:.5f},{mn[1]:.5f},{mn[2]:.5f})  "
                  f"max=({mx[0]:.5f},{mx[1]:.5f},{mx[2]:.5f})  "
                  f"range=({rng[0]:.5f},{rng[1]:.5f},{rng[2]:.5f})")

        # Also show centroid separation in normalized space
        centroid_a = kp3d_a.mean(axis=0)
        centroid_b = kp3d_b.mean(axis=0)
        centroid_dist = np.linalg.norm(centroid_a - centroid_b)
        print(f"      Centroid A = ({centroid_a[0]:.5f},{centroid_a[1]:.5f},{centroid_a[2]:.5f})")
        print(f"      Centroid B = ({centroid_b[0]:.5f},{centroid_b[1]:.5f},{centroid_b[2]:.5f})")
        print(f"      Centroid separation (normalized) = {centroid_dist:.6f}")

        # ---- (d) Overlap at multiple thresholds ----
        print(f"\n  (d) Nearest-neighbor overlap (A->B):")
        tree_b = cKDTree(kp3d_b)
        dists_a2b, _ = tree_b.query(kp3d_a, k=1)

        tree_a = cKDTree(kp3d_a)
        dists_b2a, _ = tree_a.query(kp3d_b, k=1)

        thresholds = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
        print(f"      {'threshold':>10s}  {'A->B count':>10s} {'A->B %':>8s}  {'B->A count':>10s} {'B->A %':>8s}")
        for th in thresholds:
            n_a2b = (dists_a2b < th).sum()
            n_b2a = (dists_b2a < th).sum()
            print(f"      d < {th:<8.4f}  {n_a2b:>10d} {n_a2b/len(kp3d_a)*100:>7.2f}%  "
                  f"{n_b2a:>10d} {n_b2a/len(kp3d_b)*100:>7.2f}%")

        print(f"      NN dist stats A->B: min={dists_a2b.min():.6f} median={np.median(dists_a2b):.6f} "
              f"mean={dists_a2b.mean():.6f} max={dists_a2b.max():.6f}")
        print(f"      NN dist stats B->A: min={dists_b2a.min():.6f} median={np.median(dists_b2a):.6f} "
              f"mean={dists_b2a.mean():.6f} max={dists_b2a.max():.6f}")

        # Also compute pairwise distance matrix stats (same as test_4 does)
        sub = min(1000, NUM_KEYPOINTS)
        diff = kp3d_a[:sub, None, :] - kp3d_b[None, :sub, :]
        dist_mat = np.linalg.norm(diff, axis=2).astype(np.float32)
        for th in [0.005, 0.01, 0.05]:
            n_pos = (dist_mat < th).sum()
            print(f"      Pairwise d < {th}: {n_pos:>8d} / {dist_mat.size} ({n_pos/dist_mat.size*100:.4f}%)")

        # ---- (e) Depth noise estimate ----
        print(f"\n  (e) Depth noise estimate (via NN matching):")
        # Find mutual nearest neighbors in raw 3D space
        tree_b_raw = cKDTree(kp3d_b_raw)
        dists_raw, idx_raw = tree_b_raw.query(kp3d_a_raw, k=1)

        # Take the closest 10% as "same surface" matches
        n_close = max(int(0.1 * len(dists_raw)), 100)
        sorted_idx = np.argsort(dists_raw)[:n_close]
        close_dists_raw = dists_raw[sorted_idx]

        print(f"      Closest 10% raw 3D NN distances ({n_close} pairs):")
        print(f"        min    = {close_dists_raw.min():.6f} m")
        print(f"        median = {np.median(close_dists_raw):.6f} m")
        print(f"        mean   = {close_dists_raw.mean():.6f} m")
        print(f"        max    = {close_dists_raw.max():.6f} m")
        print(f"        p90    = {np.percentile(close_dists_raw, 90):.6f} m")

        # After normalization
        close_dists_norm = close_dists_raw / extent_raw
        print(f"      Same, after extent normalization (/ {extent_raw:.6f}):")
        print(f"        min    = {close_dists_norm.min():.6f}")
        print(f"        median = {np.median(close_dists_norm):.6f}")
        print(f"        mean   = {close_dists_norm.mean():.6f}")
        print(f"        max    = {close_dists_norm.max():.6f}")
        print(f"        p90    = {np.percentile(close_dists_norm, 90):.6f}")

        # What threshold in raw space corresponds to d_norm < 0.005?
        raw_thresh_for_005 = 0.005 * extent_raw
        print(f"      d_norm < 0.005  <=>  d_raw < {raw_thresh_for_005:.6f} m")
        n_under = (close_dists_raw < raw_thresh_for_005).sum()
        print(f"        Matches from closest 10% with d_raw < {raw_thresh_for_005:.6f}: {n_under}/{n_close}")

        # ---- (f) Angular separation ----
        print(f"\n  (f) Angular separation between views:")
        pos_a = camera_position(E_a)
        pos_b = camera_position(E_b)
        baseline = np.linalg.norm(pos_b - pos_a)

        axis_a = optical_axis(E_a)
        axis_b = optical_axis(E_b)
        optical_angle = angle_between(axis_a, axis_b)

        # Angle subtended by baseline at scene center
        scene_center = all_raw.mean(axis=0)
        vec_ca = pos_a - scene_center
        vec_cb = pos_b - scene_center
        position_angle = angle_between(vec_ca, vec_cb)

        print(f"      Camera A position: ({pos_a[0]:.4f}, {pos_a[1]:.4f}, {pos_a[2]:.4f})")
        print(f"      Camera B position: ({pos_b[0]:.4f}, {pos_b[1]:.4f}, {pos_b[2]:.4f})")
        print(f"      Baseline (distance between cameras) = {baseline:.6f} m")
        print(f"      Optical axis angle = {optical_angle:.2f} deg")
        print(f"      Position angle (from scene center) = {position_angle:.2f} deg")
        print(f"      Baseline / scene_extent = {baseline / extent_raw:.4f}")

    # ── Summary comparison table ──
    print(f"\n\n{'=' * 80}")
    print("  SUMMARY COMPARISON")
    print(f"{'=' * 80}")
    print(f"  {'Metric':<45s} {'toyplane':>12s} {'stopsign':>12s} {'cake':>12s}")
    print(f"  {'-'*45} {'-'*12} {'-'*12} {'-'*12}")

    # Re-run quickly for summary
    summaries = {}
    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]
        n = len(filenames)
        idx_a, idx_b = 0, n // 4

        depth_a = load_depth(seq_dir, filenames[idx_a])
        depth_b = load_depth(seq_dir, filenames[idx_b])

        kp2d_a, nfg_a = sample_keypoints(depth_a, NUM_KEYPOINTS)
        kp2d_b, nfg_b = sample_keypoints(depth_b, NUM_KEYPOINTS)

        kp3d_a_raw = backproject(kp2d_a, depth_a, intrinsics[idx_a], extrinsics[idx_a])
        kp3d_b_raw = backproject(kp2d_b, depth_b, intrinsics[idx_b], extrinsics[idx_b])

        all_raw = np.concatenate([kp3d_a_raw, kp3d_b_raw], axis=0)
        extent_raw = np.linalg.norm(all_raw.max(axis=0) - all_raw.min(axis=0))

        kp3d_a = kp3d_a_raw / extent_raw
        kp3d_b = kp3d_b_raw / extent_raw

        tree_b = cKDTree(kp3d_b)
        dists_a2b, _ = tree_b.query(kp3d_a, k=1)

        pos_a = camera_position(extrinsics[idx_a])
        pos_b = camera_position(extrinsics[idx_b])
        baseline = np.linalg.norm(pos_b - pos_a)
        optical_angle = angle_between(optical_axis(extrinsics[idx_a]),
                                       optical_axis(extrinsics[idx_b]))

        # Pairwise for summary
        sub = min(1000, NUM_KEYPOINTS)
        diff = kp3d_a[:sub, None, :] - kp3d_b[None, :sub, :]
        dist_mat = np.linalg.norm(diff, axis=2)

        summaries[cat] = {
            "extent": extent_raw,
            "nn_median": np.median(dists_a2b),
            "n_pos_005": (dist_mat < 0.005).sum(),
            "n_pos_01": (dist_mat < 0.01).sum(),
            "n_pos_05": (dist_mat < 0.05).sum(),
            "baseline": baseline,
            "optical_angle": optical_angle,
            "centroid_sep": np.linalg.norm(kp3d_a.mean(0) - kp3d_b.mean(0)),
            "nfg_a": nfg_a,
            "nfg_b": nfg_b,
        }

    cats = ["toyplane", "stopsign", "cake"]
    metrics = [
        ("Raw scene extent (m)", "extent", ".6f"),
        ("Foreground px view A", "nfg_a", ",d"),
        ("Foreground px view B", "nfg_b", ",d"),
        ("Baseline (m)", "baseline", ".6f"),
        ("Optical axis angle (deg)", "optical_angle", ".2f"),
        ("Normalized centroid sep", "centroid_sep", ".6f"),
        ("Normalized NN median (A->B)", "nn_median", ".6f"),
        ("Pairwise d<0.005 count", "n_pos_005", ",d"),
        ("Pairwise d<0.01 count", "n_pos_01", ",d"),
        ("Pairwise d<0.05 count", "n_pos_05", ",d"),
    ]

    for label, key, fmt in metrics:
        vals = []
        for c in cats:
            v = summaries[c][key]
            vals.append(format(v, fmt))
        print(f"  {label:<45s} {vals[0]:>12s} {vals[1]:>12s} {vals[2]:>12s}")

    print()
    print("  KEY INSIGHT: If extent is large, normalizing by it compresses all points,")
    print("  but the depth noise floor is also compressed, making it harder for NN")
    print("  distances to fall below a fixed threshold like 0.005.")
    print()


if __name__ == "__main__":
    main()
