#!/usr/bin/env python3
"""
真实数据验证脚本 — 按计划中的验证 1-5 依次执行。

验证 1: 单视角 round-trip 重投影（自洽性检验）
验证 5: 深度图与相机参数的尺度一致性
验证 3: 多视角 3D 点云对齐（可视化）
验证 2: 跨视角投影一致性（定量+可视化）
验证 4: SmoothAP 正负样本质量检验
"""
import os
import sys
import json
import re

import numpy as np
from PIL import Image
from data.interleave_datasets.objaverse_geometry import img_coord_to_obj_coord

PREFIX = "/data2/interleaved-umm"

# ── 选取测试序列 ──────────────────────────────────────────────

TEST_SEQUENCES = [
    "data/raw_images_v5/toyplane/380_44927_89783",
    "data/raw_images_v5/stopsign/433_61508_120200",
    "data/raw_images_v5/cake/424_59174_115048",
]

NUM_KEYPOINTS = 3000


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


def sample_keypoints(depth, num_kp=NUM_KEYPOINTS, mask=None):
    if mask is not None:
        fg = mask > 0
    else:
        fg = depth > 0
    kp2d = np.stack(np.where(fg), -1)[:, ::-1].copy().astype(np.float32)  # (N,2) as (x,y)
    if len(kp2d) == 0:
        return None
    replace = len(kp2d) < num_kp
    chosen = np.random.choice(len(kp2d), num_kp, replace=replace)
    return kp2d[chosen]


def backproject(kp2d, depth, K, E_3x4):
    pose_4x4 = np.eye(4, dtype=np.float32)
    pose_4x4[:3, :] = E_3x4
    return img_coord_to_obj_coord(kp2d, depth, K, pose_4x4)


def project_3d_to_2d(kp3d, K, E_3x4):
    """3D 世界坐标 → 2D 像素坐标"""
    R, t = E_3x4[:3, :3], E_3x4[:3, 3]
    kp3d_cam = (R @ kp3d.T).T + t
    kp2d_proj = (K @ kp3d_cam.T).T
    kp2d_proj = kp2d_proj[:, :2] / kp2d_proj[:, 2:3]
    return kp2d_proj, kp3d_cam[:, 2]  # 2D coords, camera-frame Z


# ══════════════════════════════════════════════════════════════
# 验证 5: 深度图与相机参数的尺度一致性
# ══════════════════════════════════════════════════════════════
def test_5_depth_scale():
    print("\n" + "=" * 70)
    print("验证 5: 深度图与相机参数的尺度一致性")
    print("=" * 70)
    ok = True
    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]

        # 相机平移量
        t_norms = [np.linalg.norm(extrinsics[i, :, 3]) for i in range(len(extrinsics))]

        # 抽第一帧的深度
        depth = load_depth(seq_dir, filenames[0])
        valid_depth = depth[depth > 0]

        depth_med = np.median(valid_depth)
        t_mean = np.mean(t_norms)
        ratio = depth_med / t_mean if t_mean > 0 else float("inf")

        print(f"\n  [{cat}] {rel_seq.split('/')[-1]}")
        print(f"    深度: min={valid_depth.min():.3f}m, max={valid_depth.max():.3f}m, "
              f"median={depth_med:.3f}m")
        print(f"    ||t||: min={min(t_norms):.3f}m, max={max(t_norms):.3f}m, "
              f"mean={t_mean:.3f}m")
        print(f"    ratio depth_median / ||t||_mean = {ratio:.2f}")

        # 检查: 比值不应差几个数量级
        if ratio < 0.01 or ratio > 100:
            print(f"    ⚠ 警告: 比值异常，可能深度单位或外参尺度不匹配")
            ok = False
        else:
            print(f"    ✓ 尺度合理")

    return ok


# ══════════════════════════════════════════════════════════════
# 验证 1: 单视角 round-trip 重投影
# ══════════════════════════════════════════════════════════════
def test_1_roundtrip():
    print("\n" + "=" * 70)
    print("验证 1: 单视角 round-trip 重投影（自洽性检验）")
    print("=" * 70)
    ok = True

    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]

        # 测试 3 个视角
        test_indices = [0, len(filenames) // 2, len(filenames) - 1]
        for idx in test_indices:
            depth = load_depth(seq_dir, filenames[idx])
            K = intrinsics[idx]
            E = extrinsics[idx]

            kp2d = sample_keypoints(depth, NUM_KEYPOINTS)
            if kp2d is None:
                print(f"  [{cat}] frame {idx}: 无前景像素，跳过")
                continue

            # 2D → 3D
            kp3d = backproject(kp2d, depth, K, E)

            # 3D → 2D
            kp2d_reproj, _ = project_3d_to_2d(kp3d, K, E)

            error = np.linalg.norm(kp2d - kp2d_reproj, axis=1)
            mean_err = error.mean()
            max_err = error.max()
            med_err = np.median(error)

            pass_ok = mean_err < 1.0 and max_err < 3.0
            status = "✓" if pass_ok else "✗"
            print(f"  {status} [{cat}] frame {idx:3d}: "
                  f"mean={mean_err:.3f}px, median={med_err:.3f}px, max={max_err:.3f}px")

            if not pass_ok:
                ok = False

    return ok


# ══════════════════════════════════════════════════════════════
# 验证 3: 多视角 3D 点云对齐
# ══════════════════════════════════════════════════════════════
def test_3_multiview_alignment():
    print("\n" + "=" * 70)
    print("验证 3: 多视角 3D 点云对齐（定量检验）")
    print("=" * 70)
    ok = True

    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]
        n = len(filenames)

        # 选 4 个均匀分布的视角
        view_indices = [0, n // 4, n // 2, 3 * n // 4]
        centroids = []

        for idx in view_indices:
            depth = load_depth(seq_dir, filenames[idx])
            kp2d = sample_keypoints(depth, 5000)
            if kp2d is None:
                continue
            kp3d = backproject(kp2d, depth, intrinsics[idx], extrinsics[idx])
            centroids.append(kp3d.mean(axis=0))

        if len(centroids) < 2:
            print(f"  [{cat}]: 有效视角不足，跳过")
            continue

        centroids = np.array(centroids)
        # 检查各视角点云质心的离散程度
        centroid_mean = centroids.mean(axis=0)
        centroid_spread = np.linalg.norm(centroids - centroid_mean, axis=1)
        max_spread = centroid_spread.max()

        # 同时计算整体场景尺度（用第一视角点云的范围）
        depth0 = load_depth(seq_dir, filenames[0])
        kp2d0 = sample_keypoints(depth0, 5000)
        kp3d0 = backproject(kp2d0, depth0, intrinsics[0], extrinsics[0])
        scene_extent = np.linalg.norm(kp3d0.max(axis=0) - kp3d0.min(axis=0))

        relative_spread = max_spread / scene_extent if scene_extent > 0 else float("inf")

        pass_ok = relative_spread < 0.5  # 质心偏移不超过场景尺度50%
        status = "✓" if pass_ok else "✗"
        print(f"  {status} [{cat}] 质心最大偏移={max_spread:.4f}m, "
              f"场景尺度={scene_extent:.4f}m, "
              f"相对偏移={relative_spread:.2%}")

        if not pass_ok:
            ok = False

    return ok


# ══════════════════════════════════════════════════════════════
# 验证 2: 跨视角投影一致性
# ══════════════════════════════════════════════════════════════
def test_2_cross_view():
    print("\n" + "=" * 70)
    print("验证 2: 跨视角投影一致性（深度一致性检验）")
    print("=" * 70)
    ok = True

    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]
        n = len(filenames)

        # 选两对视角测试
        pairs = [(0, n // 4), (n // 4, n // 2)]

        for idx_a, idx_b in pairs:
            depth_a = load_depth(seq_dir, filenames[idx_a])
            depth_b = load_depth(seq_dir, filenames[idx_b])
            K_a, E_a = intrinsics[idx_a], extrinsics[idx_a]
            K_b, E_b = intrinsics[idx_b], extrinsics[idx_b]

            # A: 2D → 3D
            kp2d_a = sample_keypoints(depth_a, NUM_KEYPOINTS)
            if kp2d_a is None:
                continue
            kp3d = backproject(kp2d_a, depth_a, K_a, E_a)

            # 3D → B: 投影到视角 B
            kp2d_b, cam_dist_b = project_3d_to_2d(kp3d, K_b, E_b)

            # 检查投影点是否在图像范围内
            h_b, w_b = depth_b.shape
            in_bounds = ((kp2d_b[:, 0] >= 0) & (kp2d_b[:, 0] < w_b) &
                         (kp2d_b[:, 1] >= 0) & (kp2d_b[:, 1] < h_b) &
                         (cam_dist_b > 0))  # 在相机前方
            n_in = in_bounds.sum()

            if n_in < 10:
                print(f"  [{cat}] {idx_a}→{idx_b}: 仅 {n_in} 点在视角B内，跳过")
                continue

            # 深度一致性: 投影点处查视角B深度 vs 3D点到相机B距离
            valid_pts = kp2d_b[in_bounds].astype(int)
            valid_pts[:, 0] = np.clip(valid_pts[:, 0], 0, w_b - 1)
            valid_pts[:, 1] = np.clip(valid_pts[:, 1], 0, h_b - 1)
            depth_at_proj = depth_b[valid_pts[:, 1], valid_pts[:, 0]]
            cam_z = cam_dist_b[in_bounds]

            # 只看深度>0的位置（深度图可能有空洞）
            valid_depth = depth_at_proj > 0
            if valid_depth.sum() < 10:
                print(f"  [{cat}] {idx_a}→{idx_b}: 投影处深度为0的点太多，跳过")
                continue

            rel_error = np.abs(depth_at_proj[valid_depth] - cam_z[valid_depth]) / (cam_z[valid_depth] + 1e-6)
            med_rel_err = np.median(rel_error)
            pct_below_5 = (rel_error < 0.05).mean() * 100
            pct_below_20 = (rel_error < 0.20).mean() * 100

            # 放宽标准：单目深度估计精度有限
            pass_ok = med_rel_err < 0.3
            status = "✓" if pass_ok else "✗"
            print(f"  {status} [{cat}] {idx_a}→{idx_b}: "
                  f"在B内={n_in}/{NUM_KEYPOINTS}, "
                  f"median_rel_err={med_rel_err:.3f}, "
                  f"<5%: {pct_below_5:.0f}%, <20%: {pct_below_20:.0f}%")
            if not pass_ok:
                ok = False

    return ok


# ══════════════════════════════════════════════════════════════
# 验证 4: SmoothAP 正负样本质量检验
# ══════════════════════════════════════════════════════════════
def test_4_smoothap_quality():
    print("\n" + "=" * 70)
    print("验证 4: SmoothAP 正负样本质量检验")
    print("=" * 70)
    ok = True

    for rel_seq in TEST_SEQUENCES:
        seq_dir, extrinsics, intrinsics, filenames = load_seq(rel_seq)
        cat = rel_seq.split("/")[2]
        n = len(filenames)

        idx_a, idx_b = 0, n // 4

        depth_a = load_depth(seq_dir, filenames[idx_a])
        depth_b = load_depth(seq_dir, filenames[idx_b])

        kp2d_a = sample_keypoints(depth_a, NUM_KEYPOINTS)
        kp2d_b = sample_keypoints(depth_b, NUM_KEYPOINTS)
        if kp2d_a is None or kp2d_b is None:
            print(f"  [{cat}]: 无前景像素，跳过")
            continue

        kp3d_a = backproject(kp2d_a, depth_a, intrinsics[idx_a], extrinsics[idx_a])
        kp3d_b = backproject(kp2d_b, depth_b, intrinsics[idx_b], extrinsics[idx_b])

        # Normalize kp3d: compute unified extent across both views (same as parse_row)
        all_kp3d = np.concatenate([kp3d_a, kp3d_b], axis=0)
        extent = np.linalg.norm(all_kp3d.max(axis=0) - all_kp3d.min(axis=0))
        if extent > 1e-6:
            kp3d_a = kp3d_a / extent
            kp3d_b = kp3d_b / extent

        # 计算距离矩阵 (采样子集以免内存爆)
        sub = min(1000, NUM_KEYPOINTS)
        kp3d_a_sub = kp3d_a[:sub]
        kp3d_b_sub = kp3d_b[:sub]
        diff = kp3d_a_sub[:, None, :] - kp3d_b_sub[None, :, :]  # (sub, sub, 3)
        dist = np.linalg.norm(diff, axis=2).astype(np.float32)

        thresholds = [0.005, 0.01, 0.05, 0.1]
        print(f"\n  [{cat}] view {idx_a} vs view {idx_b}:")
        print(f"    3D距离: min={dist.min():.5f}, median={np.median(dist):.4f}, "
              f"max={dist.max():.4f}")

        for pos_thresh in thresholds:
            n_pos = (dist < pos_thresh).sum()
            pct = n_pos / dist.size * 100
            print(f"    d < {pos_thresh}: {n_pos:>8d} ({pct:.3f}%)")

        n_neg = (dist > 0.1).sum()
        print(f"    d > 0.1:  {n_neg:>8d} ({n_neg / dist.size * 100:.1f}%)")

        # 检查: 至少在某个阈值下有正样本
        n_pos_005 = (dist < 0.005).sum()
        n_pos_01 = (dist < 0.01).sum()
        n_pos_05 = (dist < 0.05).sum()

        if n_pos_05 == 0:
            print(f"    ⚠ 警告: d<0.05 正样本为0，3D对齐可能有问题")
            ok = False
        elif n_pos_005 < 50:
            print(f"    ⓘ 提示: d<0.005 正样本={n_pos_005}，可能需要放大 pos_thresh")
        else:
            print(f"    ✓ 正负样本充足")

    return ok


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    np.random.seed(42)

    print("=" * 70)
    print(" 真实数据验证 — Gen SmoothAP Think-Trace")
    print("=" * 70)

    results = []

    # 按建议顺序执行
    results.append(("验证5: 深度尺度一致性", test_5_depth_scale()))
    results.append(("验证1: round-trip 重投影", test_1_roundtrip()))
    results.append(("验证3: 多视角点云对齐", test_3_multiview_alignment()))
    results.append(("验证2: 跨视角投影一致性", test_2_cross_view()))
    results.append(("验证4: SmoothAP 正负样本", test_4_smoothap_quality()))

    print("\n" + "=" * 70)
    print(" 总结")
    print("=" * 70)
    all_pass = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}  {name}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("所有验证通过。")
    else:
        print("部分验证失败，请检查上方输出。")

    sys.exit(0 if all_pass else 1)
