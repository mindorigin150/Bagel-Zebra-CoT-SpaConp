#!/usr/bin/env python3
"""
SmoothAP 逐步 Pipeline 诊断可视化脚本。

每场景生成 6 个 PNG + 1 个 PLY 点云 + 1 个汇总图，
逐步检查 pipeline 各环节是否正确。

Pipeline:
  mask (.jpg) 采样前景像素 → 查深度 depth[y,x] → K^{-1} 反投影到相机坐标系
  → pose^{-1} 变换到世界坐标系 → extent 归一化 → cKDTree NN 匹配

Usage:
    python tests/visualize_data_quality.py --output-dir tests/viz_output
"""
import os
import sys
import argparse

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors

# ── Constants ──────────────────────────────────────────────────

PREFIX = "/data2/interleaved-umm"

TEST_SEQUENCES = [
    "data/raw_images_v5/toyplane/380_44927_89783",
    "data/raw_images_v5/stopsign/433_61508_120200",
    "data/raw_images_v5/cake/424_59174_115048",
]

NUM_KEYPOINTS = 3000
POS_THRESH = 0.005
NEG_THRESH = 0.1


# ── Utility functions (preserved) ─────────────────────────────

def _img_coord_2_obj_coord(kp2d, depth, k, pose_obj2cam):
    """Back-project 2-D keypoints to 3-D object coordinates."""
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
    extrinsics = npz["extrinsics"]  # (N, 3, 4)
    intrinsics = npz["intrinsics"]  # (N, 3, 3)
    filenames = [str(f) for f in npz["filenames"]]
    return seq_dir, extrinsics, intrinsics, filenames


def load_depth(seq_dir, fname):
    stem = os.path.splitext(fname)[0]
    depth_path = os.path.join(seq_dir, "depth", stem + ".png")
    depth = np.array(Image.open(depth_path)).astype(np.float32) / 1000.0
    return depth


def load_rgb(seq_dir, fname):
    rgb_path = os.path.join(seq_dir, "images", fname)
    if not os.path.exists(rgb_path):
        rgb_path = os.path.join(seq_dir, fname)
    return np.array(Image.open(rgb_path))


def load_mask(seq_dir, fname):
    """Load mask, auto-finding .jpg or .png extension."""
    stem = os.path.splitext(fname)[0]
    for ext in ['.jpg', '.png']:
        mask_path = os.path.join(seq_dir, "masks", stem + ext)
        if os.path.isfile(mask_path):
            mask = np.array(Image.open(mask_path).convert('L'))
            return mask
    return None


def sample_keypoints(depth, num_kp=NUM_KEYPOINTS, mask=None):
    if mask is not None:
        fg = mask > 0
    else:
        fg = depth > 0
    kp2d = np.stack(np.where(fg), -1)[:, ::-1].copy().astype(np.float32)
    if len(kp2d) == 0:
        return None
    replace = len(kp2d) < num_kp
    chosen = np.random.choice(len(kp2d), num_kp, replace=replace)
    return kp2d[chosen]


def scale_intrinsics(K, depth_shape):
    """Scale K from DA3 process_res=504 calibration to actual depth resolution."""
    actual_h, actual_w = depth_shape[:2]
    calib_w = K[0, 2] * 2   # cx ≈ w/2 at calibration res
    calib_h = K[1, 2] * 2   # cy ≈ h/2 at calibration res
    scale_x = actual_w / calib_w
    scale_y = actual_h / calib_h
    K_scaled = K.copy()
    K_scaled[0, 0] *= scale_x  # fx
    K_scaled[0, 2] *= scale_x  # cx
    K_scaled[1, 1] *= scale_y  # fy
    K_scaled[1, 2] *= scale_y  # cy
    return K_scaled


def backproject(kp2d, depth, K, E_3x4):
    pose_4x4 = np.eye(4, dtype=np.float32)
    pose_4x4[:3, :] = E_3x4
    return _img_coord_2_obj_coord(kp2d, depth, K, pose_4x4)


def backproject_to_cam(kp2d, depth, K):
    """Back-project 2D keypoints to camera coordinates only (no pose transform)."""
    inv_k = np.linalg.inv(K[:3, :3])
    kp2d_h = np.concatenate((kp2d[:, :2], np.ones((len(kp2d), 1))), axis=1)
    kp2d_int = np.round(kp2d).astype(int)[:, :2]
    kp_depth = depth[kp2d_int[:, 1], kp2d_int[:, 0]]
    kp2d_cam = np.expand_dims(kp_depth, 1) * kp2d_h
    kp3d_cam = (inv_k @ kp2d_cam.T).T
    return kp3d_cam


def project_3d_to_2d(kp3d, K, E_3x4):
    """3D world coords -> 2D pixel coords."""
    R, t = E_3x4[:3, :3], E_3x4[:3, 3]
    kp3d_cam = (R @ kp3d.T).T + t
    kp2d_proj = (K @ kp3d_cam.T).T
    kp2d_proj = kp2d_proj[:, :2] / kp2d_proj[:, 2:3]
    return kp2d_proj, kp3d_cam[:, 2]


def normalize_kp3d(kp3d_a, kp3d_b):
    """Normalize using unified extent, matching parse_row logic."""
    all_kp3d = np.concatenate([kp3d_a, kp3d_b], axis=0)
    extent = np.linalg.norm(all_kp3d.max(axis=0) - all_kp3d.min(axis=0))
    if extent > 1e-6:
        return kp3d_a / extent, kp3d_b / extent, extent
    return kp3d_a, kp3d_b, extent


# ── Data loading helper ───────────────────────────────────────

def load_scene_data(rel_seq):
    """Load all data needed for a single scene's steps."""
    seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
    cat = rel_seq.split("/")[2]
    n = len(filenames)

    idx_a, idx_b = 0, n // 4

    depth_a = load_depth(seq_dir, filenames[idx_a])
    depth_b = load_depth(seq_dir, filenames[idx_b])
    rgb_a = load_rgb(seq_dir, filenames[idx_a])
    rgb_b = load_rgb(seq_dir, filenames[idx_b])

    mask_a = load_mask(seq_dir, filenames[idx_a])
    mask_b = load_mask(seq_dir, filenames[idx_b])

    K_a, E_a = intrinsics[idx_a], extrinsics[idx_a]
    K_b, E_b = intrinsics[idx_b], extrinsics[idx_b]

    # Scale intrinsics from DA3 process_res to actual depth resolution
    K_a = scale_intrinsics(K_a, depth_a.shape)
    K_b = scale_intrinsics(K_b, depth_b.shape)

    # Count foreground pixels
    fg_count_mask_a = int((mask_a > 0).sum()) if mask_a is not None else 0
    fg_count_mask_b = int((mask_b > 0).sum()) if mask_b is not None else 0
    fg_count_depth_a = int((depth_a > 0).sum())
    fg_count_depth_b = int((depth_b > 0).sum())

    # Sample with mask when available, otherwise depth>0
    kp2d_a = sample_keypoints(depth_a, NUM_KEYPOINTS, mask=mask_a)
    kp2d_b = sample_keypoints(depth_b, NUM_KEYPOINTS, mask=mask_b)

    # Also sample with depth>0 for comparison in step1
    kp2d_depth_a = sample_keypoints(depth_a, NUM_KEYPOINTS, mask=None)
    kp2d_depth_b = sample_keypoints(depth_b, NUM_KEYPOINTS, mask=None)

    # Camera-frame 3D points
    kp3d_cam_a = backproject_to_cam(kp2d_a, depth_a, K_a)
    kp3d_cam_b = backproject_to_cam(kp2d_b, depth_b, K_b)

    # World-frame 3D points
    kp3d_a_raw = backproject(kp2d_a, depth_a, K_a, E_a)
    kp3d_b_raw = backproject(kp2d_b, depth_b, K_b, E_b)

    kp3d_a, kp3d_b, extent = normalize_kp3d(kp3d_a_raw, kp3d_b_raw)

    return {
        'cat': cat,
        'rel_seq': rel_seq,
        'seq_dir': seq_dir,
        'idx_a': idx_a, 'idx_b': idx_b,
        'depth_a': depth_a, 'depth_b': depth_b,
        'rgb_a': rgb_a, 'rgb_b': rgb_b,
        'mask_a': mask_a, 'mask_b': mask_b,
        'fg_count_mask_a': fg_count_mask_a, 'fg_count_mask_b': fg_count_mask_b,
        'fg_count_depth_a': fg_count_depth_a, 'fg_count_depth_b': fg_count_depth_b,
        'K_a': K_a, 'E_a': E_a, 'K_b': K_b, 'E_b': E_b,
        'kp2d_a': kp2d_a, 'kp2d_b': kp2d_b,
        'kp2d_depth_a': kp2d_depth_a, 'kp2d_depth_b': kp2d_depth_b,
        'kp3d_cam_a': kp3d_cam_a, 'kp3d_cam_b': kp3d_cam_b,
        'kp3d_a': kp3d_a, 'kp3d_b': kp3d_b,
        'kp3d_a_raw': kp3d_a_raw, 'kp3d_b_raw': kp3d_b_raw,
        'extent': extent,
        'extrinsics': extrinsics,
        'intrinsics': intrinsics,
        'filenames': filenames,
    }


# ── Step 1: Sampling ─────────────────────────────────────────

def step1_sampling(data, output_dir):
    """Step 1: Are sampling points correct? Compare mask vs depth>0 sampling."""
    cat = data['cat']
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    items = [
        (data['rgb_a'], data['kp2d_a'], data['kp2d_depth_a'],
         data['mask_a'], data['fg_count_mask_a'], data['fg_count_depth_a'],
         f"View A (frame {data['idx_a']})"),
        (data['rgb_b'], data['kp2d_b'], data['kp2d_depth_b'],
         data['mask_b'], data['fg_count_mask_b'], data['fg_count_depth_b'],
         f"View B (frame {data['idx_b']})"),
    ]

    for col, (rgb, kp_mask, kp_depth, mask, fg_mask, fg_depth, label) in enumerate(items):
        # Row 0: mask sampling
        axes[0, col].imshow(rgb)
        if kp_mask is not None:
            axes[0, col].scatter(kp_mask[:, 0], kp_mask[:, 1],
                                 s=8, alpha=0.6, c='cyan', edgecolors='navy',
                                 linewidths=0.3, zorder=5)
        mask_status = f"mask fg={fg_mask}" if mask is not None else "NO MASK"
        axes[0, col].set_title(f"{label} - Mask sampling\n{mask_status}, sampled={NUM_KEYPOINTS}", fontsize=10)
        axes[0, col].axis('off')

        # Row 1: depth>0 sampling
        axes[1, col].imshow(rgb)
        if kp_depth is not None:
            axes[1, col].scatter(kp_depth[:, 0], kp_depth[:, 1],
                                 s=8, alpha=0.6, c='magenta', zorder=5)
        axes[1, col].set_title(f"{label} - Depth>0 sampling\ndepth fg={fg_depth}, sampled={NUM_KEYPOINTS}", fontsize=10)
        axes[1, col].axis('off')

    fig.suptitle(f"[{cat}] Step 1: Sampling — mask vs depth>0", fontsize=13, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, f"{cat}_step1_sampling.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")


# ── Step 2: Depth quality ────────────────────────────────────

def step2_depth_quality(data, output_dir):
    """Step 2: Is depth data reasonable?"""
    cat = data['cat']
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    depths = [data['depth_a'], data['depth_b']]
    rgbs = [data['rgb_a'], data['rgb_b']]
    kp2ds = [data['kp2d_a'], data['kp2d_b']]
    labels = [f"View A (frame {data['idx_a']})", f"View B (frame {data['idx_b']})"]

    for col, (depth, rgb, kp2d, label) in enumerate(zip(depths, rgbs, kp2ds, labels)):
        # Row 0: depth map
        depth_vis = depth.copy().astype(np.float64)
        depth_vis[depth == 0] = np.nan
        im = axes[0, col].imshow(depth_vis, cmap='turbo')
        axes[0, col].set_title(f"{label} - Depth map", fontsize=10)
        axes[0, col].axis('off')
        plt.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.04, label='meters')

        # Row 1: sampling points colored by depth
        axes[1, col].imshow(rgb, alpha=0.4)
        if kp2d is not None:
            kp_int = np.round(kp2d).astype(int)[:, :2]
            kp_depths = depth[kp_int[:, 1], kp_int[:, 0]]
            sc = axes[1, col].scatter(kp2d[:, 0], kp2d[:, 1],
                                       c=kp_depths, cmap='turbo', s=12, alpha=0.8,
                                       zorder=5)
            plt.colorbar(sc, ax=axes[1, col], fraction=0.046, pad=0.04, label='depth (m)')
        axes[1, col].set_title(f"{label} - Samples by depth", fontsize=10)
        axes[1, col].axis('off')

    # Row 0, col 2: depth histogram (both views overlaid)
    valid_a = data['depth_a'][data['depth_a'] > 0]
    valid_b = data['depth_b'][data['depth_b'] > 0]
    axes[0, 2].hist(valid_a, bins=100, alpha=0.6, color='tab:blue', label='View A')
    axes[0, 2].hist(valid_b, bins=100, alpha=0.6, color='tab:orange', label='View B')
    for vd, color, name in [(valid_a, 'tab:blue', 'A'), (valid_b, 'tab:orange', 'B')]:
        p5, p50, p95 = np.percentile(vd, [5, 50, 95])
        axes[0, 2].axvline(p50, color=color, linestyle='--', linewidth=1.5,
                            label=f'{name} p50={p50:.2f}')
    axes[0, 2].set_xlabel('Depth (m)')
    axes[0, 2].set_ylabel('Count')
    axes[0, 2].set_title('Depth histogram (both views)', fontsize=10)
    axes[0, 2].legend(fontsize=7)

    # Row 1, col 2: depth statistics text
    axes[1, 2].axis('off')
    stats_lines = []
    for vd, name in [(valid_a, 'View A'), (valid_b, 'View B')]:
        pct_zero = (1 - len(vd) / data['depth_a'].size) * 100 if name == 'View A' else (1 - len(vd) / data['depth_b'].size) * 100
        stats_lines.append(f"── {name} ──")
        stats_lines.append(f"  min:    {vd.min():.4f} m")
        stats_lines.append(f"  max:    {vd.max():.4f} m")
        stats_lines.append(f"  median: {np.median(vd):.4f} m")
        stats_lines.append(f"  std:    {vd.std():.4f} m")
        stats_lines.append(f"  %zero:  {pct_zero:.1f}%")
        stats_lines.append(f"  p5/p50/p95: {np.percentile(vd,5):.3f} / {np.percentile(vd,50):.3f} / {np.percentile(vd,95):.3f}")
        stats_lines.append("")
    axes[1, 2].text(0.1, 0.95, '\n'.join(stats_lines), transform=axes[1, 2].transAxes,
                     fontsize=9, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 2].set_title('Depth statistics', fontsize=10)

    fig.suptitle(f"[{cat}] Step 2: Depth Quality", fontsize=13, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, f"{cat}_step2_depth_quality.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")


# ── Step 3: Camera frame ────────────────────────────────────

def step3_camera_frame(data, output_dir):
    """Step 3: Are back-projected camera-frame coordinates correct?"""
    cat = data['cat']
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    cam_pts = [data['kp3d_cam_a'], data['kp3d_cam_b']]
    labels = [f"View A (frame {data['idx_a']})", f"View B (frame {data['idx_b']})"]

    for row, (pts, label) in enumerate(zip(cam_pts, labels)):
        # XZ plane (top-down)
        sc = axes[row, 0].scatter(pts[:, 0], pts[:, 2], c=pts[:, 2],
                                   cmap='viridis', s=4, alpha=0.5, rasterized=True)
        axes[row, 0].set_xlabel('X (cam)')
        axes[row, 0].set_ylabel('Z (cam, depth)')
        axes[row, 0].set_title(f"{label} — XZ (top-down)", fontsize=10)
        axes[row, 0].set_aspect('equal')
        plt.colorbar(sc, ax=axes[row, 0], fraction=0.046, pad=0.04, label='Z')

        # YZ plane (side view)
        sc = axes[row, 1].scatter(pts[:, 1], pts[:, 2], c=pts[:, 2],
                                   cmap='viridis', s=4, alpha=0.5, rasterized=True)
        axes[row, 1].set_xlabel('Y (cam)')
        axes[row, 1].set_ylabel('Z (cam, depth)')
        axes[row, 1].set_title(f"{label} — YZ (side)", fontsize=10)
        axes[row, 1].set_aspect('equal')
        plt.colorbar(sc, ax=axes[row, 1], fraction=0.046, pad=0.04, label='Z')

    fig.suptitle(f"[{cat}] Step 3: Camera Frame Back-projection", fontsize=13, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, f"{cat}_step3_camera_frame.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")


# ── Step 4: World alignment ─────────────────────────────────

def step4_world_alignment(data, output_dir):
    """Step 4: Do both views' point clouds align in world coordinates?"""
    cat = data['cat']
    kp3d_a, kp3d_b = data['kp3d_a'], data['kp3d_b']

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Row 0: three orthographic projections
    proj_planes = [
        (0, 1, 'XY', 'X', 'Y'),
        (0, 2, 'XZ', 'X', 'Z'),
        (1, 2, 'YZ', 'Y', 'Z'),
    ]
    for col, (i, j, name, xlabel, ylabel) in enumerate(proj_planes):
        axes[0, col].scatter(kp3d_a[:, i], kp3d_a[:, j], s=3, alpha=0.35,
                              c='#1f77b4', label='View A', rasterized=True)
        axes[0, col].scatter(kp3d_b[:, i], kp3d_b[:, j], s=3, alpha=0.35,
                              c='#ff7f0e', label='View B', rasterized=True)
        axes[0, col].set_xlabel(xlabel)
        axes[0, col].set_ylabel(ylabel)
        axes[0, col].set_title(f"{name} projection", fontsize=10)
        axes[0, col].set_aspect('equal')
        axes[0, col].legend(fontsize=8, markerscale=3)

    # Row 1, col 0: centroid + bounding box overlay
    ax = axes[1, 0]
    centroid_a = kp3d_a.mean(axis=0)
    centroid_b = kp3d_b.mean(axis=0)
    ax.scatter(kp3d_a[:, 0], kp3d_a[:, 1], s=2, alpha=0.2, c='#1f77b4', rasterized=True)
    ax.scatter(kp3d_b[:, 0], kp3d_b[:, 1], s=2, alpha=0.2, c='#ff7f0e', rasterized=True)
    ax.plot(*centroid_a[:2], 'bx', markersize=12, markeredgewidth=3, label='Centroid A')
    ax.plot(*centroid_b[:2], 'rx', markersize=12, markeredgewidth=3, label='Centroid B')
    # Bounding boxes
    for pts, color in [(kp3d_a, '#1f77b4'), (kp3d_b, '#ff7f0e')]:
        mn, mx = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
        rect = plt.Rectangle(mn, mx[0]-mn[0], mx[1]-mn[1],
                              linewidth=1.5, edgecolor=color, facecolor='none', linestyle='--')
        ax.add_patch(rect)
    ax.set_aspect('equal')
    ax.set_title('Centroid + BBox (XY)', fontsize=10)
    ax.legend(fontsize=8)

    # Row 1, col 1: per-axis distribution histograms
    ax = axes[1, 1]
    for dim, dim_name in enumerate(['X', 'Y', 'Z']):
        ax.hist(kp3d_a[:, dim], bins=60, alpha=0.4, color=f'C{dim}',
                label=f'A-{dim_name}', density=True)
        ax.hist(kp3d_b[:, dim], bins=60, alpha=0.3, color=f'C{dim}',
                linestyle='--', histtype='step', linewidth=1.5,
                label=f'B-{dim_name}', density=True)
    ax.set_xlabel('Normalized coordinate')
    ax.set_ylabel('Density')
    ax.set_title('Per-axis distributions', fontsize=10)
    ax.legend(fontsize=7, ncol=2)

    # Row 1, col 2: alignment metrics text
    ax = axes[1, 2]
    ax.axis('off')
    centroid_dist = np.linalg.norm(centroid_a - centroid_b)
    # Overlap: fraction of A points with NN in B < median NN dist
    tree_b = cKDTree(kp3d_b)
    nn_dists, _ = tree_b.query(kp3d_a)
    overlap_tight = (nn_dists < POS_THRESH).sum() / len(nn_dists) * 100
    overlap_loose = (nn_dists < 0.02).sum() / len(nn_dists) * 100

    lines = [
        f"Extent: {data['extent']:.4f} m",
        f"",
        f"Centroid A: [{centroid_a[0]:.4f}, {centroid_a[1]:.4f}, {centroid_a[2]:.4f}]",
        f"Centroid B: [{centroid_b[0]:.4f}, {centroid_b[1]:.4f}, {centroid_b[2]:.4f}]",
        f"Centroid dist: {centroid_dist:.5f}",
        f"",
        f"NN dist: min={nn_dists.min():.5f}, median={np.median(nn_dists):.4f}",
        f"Overlap (d<{POS_THRESH}): {overlap_tight:.1f}%",
        f"Overlap (d<0.02): {overlap_loose:.1f}%",
        f"",
        f"BBox A: [{kp3d_a.min(0)[0]:.3f}..{kp3d_a.max(0)[0]:.3f}] x"
        f" [{kp3d_a.min(0)[1]:.3f}..{kp3d_a.max(0)[1]:.3f}] x"
        f" [{kp3d_a.min(0)[2]:.3f}..{kp3d_a.max(0)[2]:.3f}]",
        f"BBox B: [{kp3d_b.min(0)[0]:.3f}..{kp3d_b.max(0)[0]:.3f}] x"
        f" [{kp3d_b.min(0)[1]:.3f}..{kp3d_b.max(0)[1]:.3f}] x"
        f" [{kp3d_b.min(0)[2]:.3f}..{kp3d_b.max(0)[2]:.3f}]",
    ]
    ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax.set_title('Alignment metrics', fontsize=10)

    fig.suptitle(f"[{cat}] Step 4: World Alignment (normalized)", fontsize=13, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, f"{cat}_step4_world_alignment.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")

    return nn_dists


# ── Step 5: Positive pairs ──────────────────────────────────

def step5_positive_pairs(data, nn_dists_precomputed, output_dir):
    """Step 5: Positive sample matching analysis."""
    cat = data['cat']
    kp3d_a, kp3d_b = data['kp3d_a'], data['kp3d_b']
    kp2d_a, kp2d_b = data['kp2d_a'], data['kp2d_b']
    rgb_a, rgb_b = data['rgb_a'], data['rgb_b']

    tree_b = cKDTree(kp3d_b)
    dists, idxs = tree_b.query(kp3d_a)

    pos_mask = dists < POS_THRESH
    n_pos = int(pos_mask.sum())

    # Fallback threshold for visualization
    fallback = False
    vis_thresh = POS_THRESH
    vis_mask = pos_mask
    if n_pos == 0:
        vis_thresh = 0.02
        vis_mask = dists < vis_thresh
        fallback = True
    n_vis = int(vis_mask.sum())

    fig = plt.figure(figsize=(18, 10))

    # Row 1: side-by-side RGB + match lines
    ax_match = fig.add_subplot(2, 1, 1)
    h_a, w_a = rgb_a.shape[:2]
    h_b, w_b = rgb_b.shape[:2]
    h_max = max(h_a, h_b)
    canvas = np.ones((h_max, w_a + w_b, 3), dtype=np.uint8) * 255
    canvas[:h_a, :w_a] = rgb_a
    canvas[:h_b, w_a:w_a + w_b] = rgb_b
    ax_match.imshow(canvas)

    match_indices = np.where(vis_mask)[0]
    max_lines = 150
    if len(match_indices) > max_lines:
        match_indices = np.random.choice(match_indices, max_lines, replace=False)

    # Color lines by distance using RdYlGn_r
    cmap = plt.cm.RdYlGn_r
    if len(match_indices) > 0:
        match_dists = dists[match_indices]
        norm = mcolors.Normalize(vmin=match_dists.min(), vmax=max(match_dists.max(), 1e-8))

        for mi in match_indices:
            x_a, y_a = kp2d_a[mi, 0], kp2d_a[mi, 1]
            j = idxs[mi]
            x_b, y_b = kp2d_b[j, 0] + w_a, kp2d_b[j, 1]
            color = cmap(norm(dists[mi]))
            ax_match.plot([x_a, x_b], [y_a, y_b], color=color, alpha=0.5, linewidth=1.0)

        ax_match.scatter(kp2d_a[match_indices, 0], kp2d_a[match_indices, 1],
                          s=15, c='lime', edgecolors='white', linewidths=0.5, zorder=5)
        ax_match.scatter(kp2d_b[idxs[match_indices], 0] + w_a,
                          kp2d_b[idxs[match_indices], 1],
                          s=15, c='lime', edgecolors='white', linewidths=0.5, zorder=5)

    thresh_label = f"d<{vis_thresh} (fallback)" if fallback else f"d<{POS_THRESH}"
    ax_match.set_title(
        f"Positive matches ({thresh_label}): {n_vis}/{NUM_KEYPOINTS} "
        f"({n_vis / NUM_KEYPOINTS * 100:.1f}%)",
        fontsize=11)
    ax_match.axis('off')

    # Row 2: distance histogram (zoomed), spatial coverage heatmap, stats
    ax_hist = fig.add_subplot(2, 3, 4)
    zoomed = dists[dists < 0.03]
    bins = np.linspace(0, 0.03, 80)
    pos_dists = dists[dists < POS_THRESH]
    if len(pos_dists) > 0:
        ax_hist.hist(pos_dists, bins=bins, color='green', alpha=0.6,
                      label=f'pos (d<{POS_THRESH}): {len(pos_dists)}')
    amb_dists = dists[(dists >= POS_THRESH) & (dists < 0.03)]
    if len(amb_dists) > 0:
        ax_hist.hist(amb_dists, bins=bins, color='gold', alpha=0.4,
                      label=f'ambiguous: {len(amb_dists)}')
    ax_hist.axvline(POS_THRESH, color='green', linewidth=2, linestyle='--',
                     label=f'thresh={POS_THRESH}')
    ax_hist.set_xlabel('NN 3D distance')
    ax_hist.set_ylabel('Count')
    ax_hist.set_title('Distance (zoomed [0, 0.03])', fontsize=10)
    ax_hist.legend(fontsize=7)

    # Spatial coverage heatmap
    ax_heat = fig.add_subplot(2, 3, 5)
    if n_vis > 0:
        heatmap, xedges, yedges = np.histogram2d(
            kp2d_a[vis_mask, 0], kp2d_a[vis_mask, 1],
            bins=20, range=[[0, w_a], [0, h_a]])
        ax_heat.imshow(heatmap.T, origin='lower', cmap='hot', interpolation='nearest',
                        extent=[0, w_a, 0, h_a], aspect='auto')
        ax_heat.set_title('Match spatial coverage (View A)', fontsize=10)
    else:
        ax_heat.text(0.5, 0.5, 'No matches', ha='center', va='center',
                      transform=ax_heat.transAxes, fontsize=12)
        ax_heat.set_title('Match spatial coverage', fontsize=10)
    ax_heat.set_xlabel('x')
    ax_heat.set_ylabel('y')

    # Match statistics text
    ax_stats = fig.add_subplot(2, 3, 6)
    ax_stats.axis('off')
    n_neg = (dists > NEG_THRESH).sum()
    lines = [
        f"Total keypoints: {NUM_KEYPOINTS}",
        f"Positives (d<{POS_THRESH}): {n_pos} ({n_pos/NUM_KEYPOINTS*100:.1f}%)",
        f"Negatives (d>{NEG_THRESH}): {n_neg} ({n_neg/NUM_KEYPOINTS*100:.1f}%)",
        f"",
        f"NN dist min: {dists.min():.6f}",
        f"NN dist median: {np.median(dists):.5f}",
        f"NN dist max: {dists.max():.5f}",
        f"",
        f"Extent: {data['extent']:.4f} m",
    ]
    if n_pos > 0:
        pos_d = dists[pos_mask]
        lines.append(f"Pos dist mean: {pos_d.mean():.6f}")
        lines.append(f"Pos dist std:  {pos_d.std():.6f}")
    ax_stats.text(0.05, 0.95, '\n'.join(lines), transform=ax_stats.transAxes,
                   fontsize=9, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax_stats.set_title('Match statistics', fontsize=10)

    fig.suptitle(f"[{cat}] Step 5: Positive Pair Analysis", fontsize=13, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, f"{cat}_step5_positive_pairs.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")

    return dists


# ── Step 6: Reprojection ────────────────────────────────────

def step6_reprojection(data, output_dir):
    """Step 6: Reprojection depth consistency (both directions)."""
    cat = data['cat']
    kp3d_a_raw, kp3d_b_raw = data['kp3d_a_raw'], data['kp3d_b_raw']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    directions = [
        (kp3d_a_raw, data['K_b'], data['E_b'], data['depth_b'], data['rgb_b'], 'A→B'),
        (kp3d_b_raw, data['K_a'], data['E_a'], data['depth_a'], data['rgb_a'], 'B→A'),
    ]

    all_rel_errors = []
    for col, (kp3d_src, K_tgt, E_tgt, depth_tgt, rgb_tgt, direction) in enumerate(directions):
        kp2d_proj, cam_z = project_3d_to_2d(kp3d_src, K_tgt, E_tgt)
        h_t, w_t = depth_tgt.shape

        in_bounds = (
            (kp2d_proj[:, 0] >= 0) & (kp2d_proj[:, 0] < w_t) &
            (kp2d_proj[:, 1] >= 0) & (kp2d_proj[:, 1] < h_t) &
            (cam_z > 0)
        )
        pts = kp2d_proj[in_bounds].astype(int)
        pts[:, 0] = np.clip(pts[:, 0], 0, w_t - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h_t - 1)
        depth_at_proj = depth_tgt[pts[:, 1], pts[:, 0]]
        cam_z_valid = cam_z[in_bounds]

        valid = depth_at_proj > 0
        rel_error = np.abs(depth_at_proj[valid] - cam_z_valid[valid]) / (cam_z_valid[valid] + 1e-6)
        all_rel_errors.append(rel_error)

        axes[col].imshow(rgb_tgt, alpha=0.7)
        if valid.sum() > 0:
            pts_valid = pts[valid]
            sc = axes[col].scatter(
                pts_valid[:, 0], pts_valid[:, 1],
                c=rel_error, cmap='RdYlGn_r', s=3, vmin=0, vmax=0.5, alpha=0.6
            )
            plt.colorbar(sc, ax=axes[col], fraction=0.046, pad=0.04, label='Rel error')
        pct5 = (rel_error < 0.05).mean() * 100 if len(rel_error) > 0 else 0
        pct20 = (rel_error < 0.20).mean() * 100 if len(rel_error) > 0 else 0
        axes[col].set_title(
            f"{direction}: in_bounds={in_bounds.sum()}, valid={valid.sum()}\n"
            f"<5%: {pct5:.0f}%, <20%: {pct20:.0f}%",
            fontsize=10)
        axes[col].axis('off')

    # Col 2: error histogram for both directions
    axes[2].clear()
    for i, (rel_error, direction) in enumerate(zip(all_rel_errors, ['A→B', 'B→A'])):
        if len(rel_error) > 0:
            axes[2].hist(rel_error, bins=80, range=(0, 1.0), alpha=0.5,
                          color=f'C{i}', label=f'{direction} (med={np.median(rel_error):.3f})')
    axes[2].axvline(0.05, color='green', linestyle='--', linewidth=1.5, label='5% error')
    axes[2].axvline(0.20, color='orange', linestyle='--', linewidth=1.5, label='20% error')
    axes[2].set_xlabel('Relative depth error')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Error distribution (both directions)', fontsize=10)
    axes[2].legend(fontsize=8)

    fig.suptitle(f"[{cat}] Step 6: Reprojection Depth Consistency", fontsize=13, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(output_dir, f"{cat}_step6_reprojection.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")


# ── PLY export ───────────────────────────────────────────────

def export_pointcloud(data, output_dir):
    """Export PLY point cloud with View A (blue), View B (orange), positives (red/green)."""
    cat = data['cat']
    kp3d_a, kp3d_b = data['kp3d_a'], data['kp3d_b']

    tree_b = cKDTree(kp3d_b)
    dists, idxs = tree_b.query(kp3d_a)
    pos_mask = dists < POS_THRESH
    pos_idx_a = np.where(pos_mask)[0]
    pos_idx_b = idxs[pos_mask]

    # Collect all points with colors
    points = []

    # View A: blue (0, 0, 255)
    for p in kp3d_a:
        points.append((p[0], p[1], p[2], 0, 0, 255))

    # View B: orange (255, 165, 0)
    for p in kp3d_b:
        points.append((p[0], p[1], p[2], 255, 165, 0))

    # Positive A side: red (255, 0, 0)
    for i in pos_idx_a:
        p = kp3d_a[i]
        points.append((p[0], p[1], p[2], 255, 0, 0))

    # Positive B side: green (0, 255, 0)
    for i in pos_idx_b:
        p = kp3d_b[i]
        points.append((p[0], p[1], p[2], 0, 255, 0))

    # Write PLY
    path = os.path.join(output_dir, f"{cat}_pointcloud.ply")
    with open(path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for x, y, z, r, g, b in points:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")

    n_pos = int(pos_mask.sum())
    print(f"  Saved {path} ({len(points)} vertices, {n_pos} positive pairs)")


# ── Pipeline summary ────────────────────────────────────────

def pipeline_summary(all_data, all_nn_dists, output_dir):
    """Traffic-light dashboard summarizing all scenes."""
    cats = [d['cat'] for d in all_data]
    n_cats = len(cats)

    fig, axes = plt.subplots(3, max(n_cats, 2), figsize=(6 * max(n_cats, 2), 14))
    if n_cats == 1:
        axes = axes[:, np.newaxis]

    def traffic_light(val, thresholds, higher_is_better=True):
        """Return color: green/yellow/red based on thresholds."""
        t_good, t_warn = thresholds
        if higher_is_better:
            if val >= t_good:
                return '#4caf50'
            elif val >= t_warn:
                return '#ff9800'
            else:
                return '#f44336'
        else:
            if val <= t_good:
                return '#4caf50'
            elif val <= t_warn:
                return '#ff9800'
            else:
                return '#f44336'

    for i, (d, nn_dists) in enumerate(zip(all_data, all_nn_dists)):
        cat = d['cat']

        # Row 0: NN distance histogram
        ax = axes[0, i] if n_cats > 1 else axes[0, 0]
        ax.hist(nn_dists, bins=150, color='steelblue', alpha=0.7, log=True)
        ax.axvline(POS_THRESH, color='green', linewidth=2, linestyle='--', label=f'pos={POS_THRESH}')
        ax.axvline(NEG_THRESH, color='red', linewidth=2, linestyle='--', label=f'neg={NEG_THRESH}')
        ax.set_xlim(0, 0.3)
        ax.set_xlabel('NN Distance')
        ax.set_ylabel('Count (log)')
        ax.set_title(f'{cat}', fontsize=11)
        ax.legend(fontsize=7)

        # Row 1: bar chart of positive counts at different thresholds
        ax = axes[1, i] if n_cats > 1 else axes[1, 0]
        thresholds = [0.005, 0.01, 0.02, 0.05]
        counts = [(nn_dists < t).sum() for t in thresholds]
        colors = [traffic_light(c, (100, 10)) for c in counts]
        bars = ax.bar(range(len(thresholds)), counts, color=colors, alpha=0.8)
        ax.set_xticks(range(len(thresholds)))
        ax.set_xticklabels([f'd<{t}' for t in thresholds])
        ax.set_ylabel('Count')
        ax.set_title(f'{cat} — pos counts', fontsize=10)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                    str(count), ha='center', va='bottom', fontsize=8)

        # Row 2: key metrics text with traffic lights
        ax = axes[2, i] if n_cats > 1 else axes[2, 0]
        ax.axis('off')

        n_pos = (nn_dists < POS_THRESH).sum()
        n_neg = (nn_dists > NEG_THRESH).sum()
        mask_found = d['mask_a'] is not None and d['mask_b'] is not None

        metrics = [
            ('Mask files', 'FOUND' if mask_found else 'MISSING',
             '#4caf50' if mask_found else '#f44336'),
            ('Mask fg A', str(d['fg_count_mask_a']),
             traffic_light(d['fg_count_mask_a'], (1000, 100))),
            ('Mask fg B', str(d['fg_count_mask_b']),
             traffic_light(d['fg_count_mask_b'], (1000, 100))),
            ('Extent', f"{d['extent']:.4f}m", '#4caf50'),
            (f'Pos (d<{POS_THRESH})', str(n_pos),
             traffic_light(n_pos, (50, 5))),
            (f'Neg (d>{NEG_THRESH})', str(n_neg),
             traffic_light(n_neg, (100, 10))),
            ('NN min', f"{nn_dists.min():.5f}",
             traffic_light(nn_dists.min(), (POS_THRESH, 0.02), higher_is_better=False)),
            ('NN median', f"{np.median(nn_dists):.4f}", '#888888'),
            ('Pos %', f"{n_pos/len(nn_dists)*100:.1f}%",
             traffic_light(n_pos/len(nn_dists)*100, (3, 0.5))),
        ]

        table_data = [[m[0], m[1]] for m in metrics]
        table_colors = [[m[2], m[2]] for m in metrics]

        table = ax.table(cellText=table_data, colLabels=['Metric', 'Value'],
                          loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.4)
        for row_idx, row_colors in enumerate(table_colors):
            for col_idx, color in enumerate(row_colors):
                table[row_idx + 1, col_idx].set_facecolor(color + '33')  # add alpha
        ax.set_title(f'{cat} — metrics', fontsize=10)

    # Hide unused subplot columns
    for j in range(n_cats, axes.shape[1]):
        for row in range(3):
            axes[row, j].axis('off')

    fig.suptitle('Pipeline Summary — Cross-Scene Diagnostics', fontsize=14, fontweight='bold')
    fig.subplots_adjust(top=0.93, hspace=0.4, wspace=0.3)
    path = os.path.join(output_dir, "pipeline_summary.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")


# ── Main ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='SmoothAP pipeline diagnostics')
    parser.add_argument('--output-dir', default='tests/viz_output', help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    np.random.seed(42)

    all_data = []
    all_nn_dists = []

    for rel_seq in TEST_SEQUENCES:
        cat = rel_seq.split("/")[2]
        print(f"\n{'=' * 60}")
        print(f"Processing: {cat} ({rel_seq})")
        print('=' * 60)

        data = load_scene_data(rel_seq)
        all_data.append(data)

        # Step 1: Sampling
        step1_sampling(data, args.output_dir)

        # Step 2: Depth quality
        step2_depth_quality(data, args.output_dir)

        # Step 3: Camera frame
        step3_camera_frame(data, args.output_dir)

        # Step 4: World alignment
        nn_dists = step4_world_alignment(data, args.output_dir)
        all_nn_dists.append(nn_dists)

        # Step 5: Positive pairs
        step5_positive_pairs(data, nn_dists, args.output_dir)

        # Step 6: Reprojection
        step6_reprojection(data, args.output_dir)

        # PLY export
        export_pointcloud(data, args.output_dir)

    # Pipeline summary
    print(f"\n{'=' * 60}")
    print("Generating pipeline summary...")
    print('=' * 60)
    pipeline_summary(all_data, all_nn_dists, args.output_dir)

    # Final report
    print(f"\n{'=' * 60}")
    print("Done! Generated files:")
    print('=' * 60)
    for f in sorted(os.listdir(args.output_dir)):
        if f.endswith(('.png', '.ply')):
            print(f"  {os.path.join(args.output_dir, f)}")
    n_png = len([f for f in os.listdir(args.output_dir) if f.endswith('.png')])
    n_ply = len([f for f in os.listdir(args.output_dir) if f.endswith('.ply')])
    print(f"\nTotal: {n_png} PNG files, {n_ply} PLY files")


if __name__ == '__main__':
    main()
