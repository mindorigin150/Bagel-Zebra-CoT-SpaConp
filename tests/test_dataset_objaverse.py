#!/usr/bin/env python3
"""Level 1: Dataset unit tests for ObjaverseCorrIterableDataset.

Requires real data at reference/3DCorrEnhance/data/objaverse_renderings/.

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_dataset_objaverse.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import cv2
import torch

# Paths
DATA_DIR = "reference/3DCorrEnhance/data/objaverse_renderings"
POSES_PATH = "reference/3DCorrEnhance/data/obj_poses.npy"
OBJ_LIST_PATH = "reference/3DCorrEnhance/data/10k.txt"

# Reference implementation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference", "3DCorrEnhance"))
from utils.functions import img_coord_2_obj_coord as ref_img_coord_2_obj_coord
sys.path.pop(0)

from data.interleave_datasets.objaverse_corr_dataset import (
    _img_coord_2_obj_coord,
    ObjaverseCorrIterableDataset,
)


# ---------------------------------------------------------------------------
# Minimal mocks
# ---------------------------------------------------------------------------
class _MockTokenizer:
    def encode(self, text):
        return [1, 2, 3]


class _MockVitTransform:
    """Mimics real vit_transform: 512x512 Objaverse → (3, 504, 504) tensor."""
    def __call__(self, pil_image):
        return torch.randn(3, 504, 504)


def _make_dataset(num_used=5, num_kp=100):
    return ObjaverseCorrIterableDataset(
        dataset_name="test_objaverse",
        tokenizer=_MockTokenizer(),
        vit_transform=_MockVitTransform(),
        data_dir_list=[DATA_DIR],
        num_used_data=num_used,
        num_keypoints=num_kp,
        poses_path=POSES_PATH,
        obj_list_path=OBJ_LIST_PATH,
    )


# ---------------------------------------------------------------------------
# Test 1a: _img_coord_2_obj_coord consistency with reference
# ---------------------------------------------------------------------------
def test_1a_img_coord_2_obj_coord():
    """Our _img_coord_2_obj_coord matches the reference implementation."""
    print("\n" + "=" * 60)
    print("TEST 1a: _img_coord_2_obj_coord vs reference")
    print("=" * 60)

    poses = np.load(POSES_PATH)
    intrinsic = np.array([
        [35 * 512 / 32., 0., 256],
        [0., 35 * 512 / 32., 256],
        [0., 0., 1.],
    ])

    # Load a real depth + mask for the first object
    with open(OBJ_LIST_PATH) as f:
        obj_name = f.readline().strip()

    pose_idx = 0
    depth_path = os.path.join(DATA_DIR, obj_name, f"depth_{pose_idx:06d}.png")
    mask_path = os.path.join(DATA_DIR, obj_name, f"mask_{pose_idx:06d}.png")

    depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH) / 1000.0
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    kp2d = np.stack(np.where(mask > 0), -1)[:, ::-1].astype(np.float32)
    np.random.seed(42)
    chosen = np.random.choice(len(kp2d), min(500, len(kp2d)), replace=False)
    kp2d = kp2d[chosen]

    pose = poses[pose_idx]

    ref_kp3d = ref_img_coord_2_obj_coord(kp2d, depth, intrinsic, pose)
    our_kp3d = _img_coord_2_obj_coord(kp2d, depth, intrinsic, pose)

    diff = np.abs(ref_kp3d - our_kp3d).max()
    ok = diff < 1e-6
    print(f"  {'✓' if ok else '✗'} max_diff = {diff:.2e} (threshold 1e-6)")
    print(f"  kp3d shape: {our_kp3d.shape}")
    return ok


# ---------------------------------------------------------------------------
# Test 1b: parse_row output format
# ---------------------------------------------------------------------------
def test_1b_parse_row_format():
    """parse_row returns a dict with all required keys and correct shapes."""
    print("\n" + "=" * 60)
    print("TEST 1b: parse_row output format")
    print("=" * 60)

    ds = _make_dataset(num_used=5, num_kp=100)

    # Try until we get a non-empty result
    np.random.seed(42)
    data = {}
    for _ in range(20):
        data = ds.parse_row(0)
        if len(data) > 0:
            break

    if len(data) == 0:
        print("  ✗ Could not get a valid sample in 20 tries")
        return False

    ok = True

    # Check top-level keys
    required_keys = ['sequence_plan', 'text_ids_list', 'image_tensor_list',
                     'num_tokens', 'smoothap_data']
    for k in required_keys:
        present = k in data
        print(f"  {'✓' if present else '✗'} key '{k}' present")
        ok = ok and present

    # sequence_plan: at least 3 items (text + 2 vit_image)
    sp = data['sequence_plan']
    sp_ok = len(sp) >= 3
    print(f"  {'✓' if sp_ok else '✗'} sequence_plan length = {len(sp)} (>= 3)")
    ok = ok and sp_ok

    # text_ids_list
    tid_ok = len(data['text_ids_list']) >= 1
    print(f"  {'✓' if tid_ok else '✗'} text_ids_list length = {len(data['text_ids_list'])} (>= 1)")
    ok = ok and tid_ok

    # image_tensor_list: 2 tensors
    itl = data['image_tensor_list']
    itl_ok = len(itl) == 2 and all(isinstance(t, torch.Tensor) for t in itl)
    print(f"  {'✓' if itl_ok else '✗'} image_tensor_list: {len(itl)} tensors")
    ok = ok and itl_ok

    # num_tokens > 0
    nt_ok = data['num_tokens'] > 0
    print(f"  {'✓' if nt_ok else '✗'} num_tokens = {data['num_tokens']} (> 0)")
    ok = ok and nt_ok

    # smoothap_data
    sd = data['smoothap_data']
    sd_keys = ['pts2d_1', 'pts2d_2', 'pts3d_1', 'pts3d_2',
               'patch_h_1', 'patch_w_1', 'patch_h_2', 'patch_w_2']
    for k in sd_keys:
        present = k in sd
        print(f"  {'✓' if present else '✗'} smoothap_data['{k}'] present")
        ok = ok and present

    K = sd['pts2d_1'].shape[0]
    shape_ok = (sd['pts2d_1'].shape == (K, 2) and sd['pts2d_2'].shape == (K, 2) and
                sd['pts3d_1'].shape == (K, 3) and sd['pts3d_2'].shape == (K, 3))
    print(f"  {'✓' if shape_ok else '✗'} tensor shapes: pts2d=(K,2), pts3d=(K,3) with K={K}")
    ok = ok and shape_ok

    ph_ok = sd['patch_h_1'] > 0 and sd['patch_w_1'] > 0
    print(f"  {'✓' if ph_ok else '✗'} patch_h/w positive: h={sd['patch_h_1']}, w={sd['patch_w_1']}")
    ok = ok and ph_ok

    return ok


# ---------------------------------------------------------------------------
# Test 1c: keypoint coordinate scaling
# ---------------------------------------------------------------------------
def test_1c_keypoint_scaling():
    """pts2d values are within [0, patch_dim * 14] range."""
    print("\n" + "=" * 60)
    print("TEST 1c: keypoint coordinate scaling")
    print("=" * 60)

    ds = _make_dataset(num_used=5, num_kp=100)

    np.random.seed(123)
    data = {}
    for _ in range(20):
        data = ds.parse_row(0)
        if len(data) > 0:
            break

    if len(data) == 0:
        print("  ✗ Could not get a valid sample")
        return False

    sd = data['smoothap_data']
    # MockVitTransform returns (3, 504, 504) → patch_h = patch_w = 504//14 = 36
    # pts2d should be in [0, 36*14] = [0, 504]
    max_coord_1 = max(sd['patch_w_1'] * 14, sd['patch_h_1'] * 14)
    max_coord_2 = max(sd['patch_w_2'] * 14, sd['patch_h_2'] * 14)

    ok = True
    for name, pts, max_c in [('pts2d_1', sd['pts2d_1'], max_coord_1),
                              ('pts2d_2', sd['pts2d_2'], max_coord_2)]:
        in_range = pts.min().item() >= 0 and pts.max().item() <= max_c
        print(f"  {'✓' if in_range else '✗'} {name} range: [{pts.min().item():.1f}, {pts.max().item():.1f}] (expected [0, {max_c}])")
        ok = ok and in_range

    return ok


# ---------------------------------------------------------------------------
# Test 1d: multiple calls robustness
# ---------------------------------------------------------------------------
def test_1d_robustness():
    """parse_row is robust across multiple calls."""
    print("\n" + "=" * 60)
    print("TEST 1d: multiple calls robustness")
    print("=" * 60)

    ds = _make_dataset(num_used=5, num_kp=100)

    np.random.seed(0)
    successes = 0
    total = 10
    for _ in range(total):
        data = ds.parse_row(0)
        if len(data) > 0:
            successes += 1

    rate = successes / total
    ok = rate > 0.3  # at least 30% success (120° filter is not too strict)
    print(f"  {'✓' if ok else '✗'} success rate: {successes}/{total} = {rate:.0%} (expected > 30%)")
    return ok


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Level 1: Dataset Unit Tests (ObjaverseCorrIterableDataset)")
    print("=" * 60)

    # Check data exists
    if not os.path.isdir(DATA_DIR):
        print(f"\n  SKIP: Real data not found at {DATA_DIR}")
        print("  Level 1 tests require Objaverse renderings.")
        sys.exit(0)

    results = []
    results.append(("1a: _img_coord_2_obj_coord", test_1a_img_coord_2_obj_coord()))
    results.append(("1b: parse_row format", test_1b_parse_row_format()))
    results.append(("1c: keypoint scaling", test_1c_keypoint_scaling()))
    results.append(("1d: robustness", test_1d_robustness()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    all_pass = True
    for name, ok in results:
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  {name}")
        if not ok:
            all_pass = False

    print()
    if all_pass:
        print("All Level 1 tests passed ✓")
    else:
        print("Some Level 1 tests failed ✗")
    sys.exit(0 if all_pass else 1)
