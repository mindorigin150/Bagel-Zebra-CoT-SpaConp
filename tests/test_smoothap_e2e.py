#!/usr/bin/env python3
"""Level 5: End-to-end small-scale training smoke test.

Tests the full SmoothAP training loop: refine_conv + LoRA → interpolate →
SmoothAP loss → backward → optimizer.step, verifying loss decreases and
correct parameters update.

Falls back to CPU + synthetic features if no GPU is available.

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_smoothap_e2e.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling.bagel.interpolate_features import interpolate_features
from modeling.bagel.lora_siglip import LoRALinear
from train.losses.smoothap_loss import SmoothAPLoss


def test_e2e_training_loop():
    """Run 10 steps of SmoothAP training, verify loss decreases and params update."""
    print("\n" + "=" * 60)
    print("TEST 5: End-to-end training loop (CPU, synthetic features)")
    print("=" * 60)

    torch.manual_seed(42)
    C = 256  # smaller for CPU speed
    H, W = 16, 16
    K = 200
    num_steps = 10

    # Build modules
    frozen_linear = nn.Linear(C, C)
    frozen_linear_init = frozen_linear.weight.data.clone()
    for p in frozen_linear.parameters():
        p.requires_grad = False

    lora_linear = LoRALinear(frozen_linear, r=4)
    refine_conv = nn.Conv2d(C, C, 3, 1, 1)

    refine_conv_init = refine_conv.weight.data.clone()
    lora_a_init = lora_linear.lora_a.weight.data.clone()
    lora_b_init = lora_linear.lora_b.weight.data.clone()

    # Optimizer: only LoRA + refine_conv
    trainable = list(lora_linear.lora_a.parameters()) + \
                list(lora_linear.lora_b.parameters()) + \
                list(refine_conv.parameters())
    optimizer = torch.optim.Adam(trainable, lr=1e-3)

    loss_fn = SmoothAPLoss(temperature=0.01, pos_thresh=0.005, neg_thresh=0.1)

    losses = []
    for step in range(num_steps):
        optimizer.zero_grad()

        # Synthetic ViT features
        x = torch.randn(H * W, C)
        y = lora_linear(x)

        feat = y.reshape(1, H, W, C).permute(0, 3, 1, 2)
        feat = refine_conv(feat)

        # Two "views" from same features with slight perturbation
        feat2_input = x + torch.randn_like(x) * 0.1
        y2 = lora_linear(feat2_input)
        feat2 = y2.reshape(1, H, W, C).permute(0, 3, 1, 2)
        feat2 = refine_conv(feat2)

        # Keypoints + 3D points
        pts2d_1 = torch.rand(1, K, 2) * (W * 14)
        pts2d_2 = torch.rand(1, K, 2) * (W * 14)

        desc_1 = interpolate_features(feat, pts2d_1, H * 14, W * 14, normalize=True)
        desc_2 = interpolate_features(feat2, pts2d_2, H * 14, W * 14, normalize=True)
        desc_1 = desc_1.permute(0, 2, 1)  # (1, K, C)
        desc_2 = desc_2.permute(0, 2, 1)

        # 3D points: first 50 are close (positives), rest are far
        pts3d = torch.randn(1, K, 3) * 0.5
        pts3d_2 = pts3d.clone()
        pts3d_2[:, :50, :] += torch.randn(1, 50, 3) * 0.001
        pts3d_2[:, 50:, :] += torch.randn(1, K - 50, 3) * 2.0

        loss_raw = {
            "smoothap": {
                "desc_1": desc_1, "desc_2": desc_2,
                "pts3d_1": pts3d, "pts3d_2": pts3d_2,
            }
        }
        loss = loss_fn.compute(loss_raw, {})

        if loss is None or loss.item() == 0.0:
            print(f"  step {step}: loss=0 (no positives), skipping")
            continue

        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        print(f"  step {step}: loss = {loss.item():.6f}")

    ok = True

    # Check we got enough valid steps
    enough = len(losses) >= 5
    print(f"\n  {'✓' if enough else '✗'} valid steps: {len(losses)} (>= 5)")
    ok = ok and enough

    if enough:
        # No NaN
        no_nan = all(not torch.isnan(torch.tensor(l)) for l in losses)
        print(f"  {'✓' if no_nan else '✗'} no NaN losses")
        ok = ok and no_nan

        # Loss trend: last half average < first half average
        mid = len(losses) // 2
        first_half = sum(losses[:mid]) / mid
        second_half = sum(losses[mid:]) / (len(losses) - mid)
        trend_ok = second_half < first_half
        print(f"  {'✓' if trend_ok else '✗'} loss trend: first_half={first_half:.6f} > second_half={second_half:.6f}")
        ok = ok and trend_ok

    # Parameter changes
    lora_a_changed = (lora_linear.lora_a.weight.data - lora_a_init).abs().sum().item() > 0
    lora_b_changed = (lora_linear.lora_b.weight.data - lora_b_init).abs().sum().item() > 0
    rc_changed = (refine_conv.weight.data - refine_conv_init).abs().sum().item() > 0
    frozen_unchanged = (frozen_linear.weight.data - frozen_linear_init).abs().sum().item() == 0

    print(f"  {'✓' if lora_a_changed else '✗'} lora_a params changed")
    print(f"  {'✓' if lora_b_changed else '✗'} lora_b params changed")
    print(f"  {'✓' if rc_changed else '✗'} refine_conv params changed")
    print(f"  {'✓' if frozen_unchanged else '✗'} frozen_linear params unchanged")
    ok = ok and lora_a_changed and lora_b_changed and rc_changed and frozen_unchanged

    return ok


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Level 5: End-to-End SmoothAP Training Smoke Test")
    print("=" * 60)

    results = []
    results.append(("5: e2e training loop", test_e2e_training_loop()))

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
        print("All Level 5 tests passed ✓")
    else:
        print("Some Level 5 tests failed ✗")
    sys.exit(0 if all_pass else 1)
