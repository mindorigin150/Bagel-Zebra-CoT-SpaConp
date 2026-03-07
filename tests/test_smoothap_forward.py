#!/usr/bin/env python3
"""Level 3: Model forward + gradient isolation tests.

Tests _compute_smoothap logic, refine_conv, gradient isolation, and multi-pair
handling using synthetic data on CPU. No real model or data needed.

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_smoothap_forward.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling.bagel.interpolate_features import interpolate_features
from modeling.bagel.lora_siglip import LoRALinear


def _compute_smoothap_standalone(refine_conv, packed_vit_features, vit_token_seqlens, smoothap_pairs):
    """Standalone replica of Bagel._compute_smoothap for testing without full model."""
    features_per_image = packed_vit_features.split(vit_token_seqlens.tolist())
    results = []
    for pair in smoothap_pairs:
        idx1, idx2 = pair['vit_image_idx_1'], pair['vit_image_idx_2']
        h1, w1 = pair['patch_h_1'], pair['patch_w_1']
        h2, w2 = pair['patch_h_2'], pair['patch_w_2']
        feat1 = features_per_image[idx1].reshape(1, h1, w1, -1).permute(0, 3, 1, 2)
        feat1 = refine_conv(feat1)
        feat2 = features_per_image[idx2].reshape(1, h2, w2, -1).permute(0, 3, 1, 2)
        feat2 = refine_conv(feat2)
        pts2d_1 = pair['pts2d_1'].unsqueeze(0)
        pts2d_2 = pair['pts2d_2'].unsqueeze(0)
        desc_1 = interpolate_features(feat1, pts2d_1, h1 * 14, w1 * 14, normalize=True)
        desc_2 = interpolate_features(feat2, pts2d_2, h2 * 14, w2 * 14, normalize=True)
        results.append({
            'desc_1': desc_1.permute(0, 2, 1),
            'desc_2': desc_2.permute(0, 2, 1),
            'pts3d_1': pair['pts3d_1'].unsqueeze(0),
            'pts3d_2': pair['pts3d_2'].unsqueeze(0),
        })
    return {
        'desc_1': torch.cat([r['desc_1'] for r in results], 0),
        'desc_2': torch.cat([r['desc_2'] for r in results], 0),
        'pts3d_1': torch.cat([r['pts3d_1'] for r in results], 0),
        'pts3d_2': torch.cat([r['pts3d_2'] for r in results], 0),
    }

def test_3a_compute_smoothap_output_shape():
    """_compute_smoothap produces correctly shaped, L2-normalized descriptors."""
    print("\n" + "=" * 60)
    print("TEST 3a: _compute_smoothap output shape + normalization")
    print("=" * 60)

    C = 1152
    H, W = 36, 36
    K = 100

    feat1 = torch.randn(H * W, C)
    feat2 = torch.randn(H * W, C)
    packed = torch.cat([feat1, feat2], dim=0)
    packed.requires_grad_(True)

    vit_token_seqlens = torch.tensor([H * W, H * W])
    smoothap_pairs = [{
        'vit_image_idx_1': 0, 'vit_image_idx_2': 1,
        'pts2d_1': torch.rand(K, 2) * (W * 14),
        'pts2d_2': torch.rand(K, 2) * (W * 14),
        'pts3d_1': torch.randn(K, 3),
        'pts3d_2': torch.randn(K, 3),
        'patch_h_1': H, 'patch_w_1': W,
        'patch_h_2': H, 'patch_w_2': W,
    }]

    refine_conv = nn.Conv2d(C, C, 3, 1, 1)
    out = _compute_smoothap_standalone(refine_conv, packed, vit_token_seqlens, smoothap_pairs)

    ok = True
    for key, expected in [('desc_1', (1, K, C)), ('desc_2', (1, K, C)),
                          ('pts3d_1', (1, K, 3)), ('pts3d_2', (1, K, 3))]:
        shape = tuple(out[key].shape)
        match = shape == expected
        print(f"  {'✓' if match else '✗'} {key}.shape = {shape} (expected {expected})")
        ok = ok and match

    # Check L2 normalization
    norms_1 = out['desc_1'].norm(dim=-1)
    norms_2 = out['desc_2'].norm(dim=-1)
    norm_ok = (norms_1 - 1.0).abs().max().item() < 1e-5 and (norms_2 - 1.0).abs().max().item() < 1e-5
    print(f"  {'✓' if norm_ok else '✗'} L2 norm ≈ 1.0 (max dev: {max((norms_1-1).abs().max().item(), (norms_2-1).abs().max().item()):.2e})")
    ok = ok and norm_ok
    return ok


def test_3b_refine_conv_shape():
    """refine_conv preserves spatial dimensions."""
    print("\n" + "=" * 60)
    print("TEST 3b: refine_conv output shape")
    print("=" * 60)

    refine_conv = nn.Conv2d(1152, 1152, 3, 1, 1)
    x = torch.randn(1, 1152, 36, 36)
    y = refine_conv(x)
    ok = y.shape == (1, 1152, 36, 36)
    print(f"  {'✓' if ok else '✗'} output shape = {tuple(y.shape)} (expected (1, 1152, 36, 36))")
    return ok


def test_3c_gradient_isolation():
    """SmoothAP gradients flow only to LoRA + refine_conv, not frozen weights or connector."""
    print("\n" + "=" * 60)
    print("TEST 3c: gradient isolation")
    print("=" * 60)

    C = 1152
    H, W = 36, 36
    K = 50

    # 1. Frozen linear (simulates frozen ViT layer)
    frozen_linear = nn.Linear(C, C)
    for p in frozen_linear.parameters():
        p.requires_grad = False

    # 2. LoRA wrapper
    lora_linear = LoRALinear(frozen_linear, r=4)

    # 3. refine_conv
    refine_conv = nn.Conv2d(C, C, 3, 1, 1)

    # 4. Connector (should NOT get gradients from SmoothAP)
    connector = nn.Linear(C, 4096)

    # Forward: input → lora → reshape → refine_conv → interpolate → loss
    x = torch.randn(H * W, C)
    y = lora_linear(x)  # through LoRA

    feat = y.reshape(1, H, W, C).permute(0, 3, 1, 2)
    feat = refine_conv(feat)

    pts2d = torch.rand(1, K, 2) * (W * 14)
    desc = interpolate_features(feat, pts2d, H * 14, W * 14, normalize=True)
    desc = desc.permute(0, 2, 1)  # (1, K, C)

    # Simple loss: just sum of descriptors
    loss = desc.sum()
    loss.backward()

    ok = True
    # LoRA should have gradients
    lora_a_grad = lora_linear.lora_a.weight.grad is not None
    lora_b_grad = lora_linear.lora_b.weight.grad is not None
    print(f"  {'✓' if lora_a_grad else '✗'} lora_a.weight.grad exists: {lora_a_grad}")
    print(f"  {'✓' if lora_b_grad else '✗'} lora_b.weight.grad exists: {lora_b_grad}")
    ok = ok and lora_a_grad and lora_b_grad

    # refine_conv should have gradients
    rc_grad = refine_conv.weight.grad is not None
    print(f"  {'✓' if rc_grad else '✗'} refine_conv.weight.grad exists: {rc_grad}")
    ok = ok and rc_grad

    # Frozen linear should NOT have gradients
    frozen_no_grad = frozen_linear.weight.grad is None
    print(f"  {'✓' if frozen_no_grad else '✗'} frozen_linear.weight.grad is None: {frozen_no_grad}")
    ok = ok and frozen_no_grad

    # Connector should NOT have gradients (not in SmoothAP path)
    conn_no_grad = connector.weight.grad is None
    print(f"  {'✓' if conn_no_grad else '✗'} connector.weight.grad is None: {conn_no_grad}")
    ok = ok and conn_no_grad

    return ok


def test_3d_multi_pair():
    """Multiple smoothap_pairs produce correctly batched output."""
    print("\n" + "=" * 60)
    print("TEST 3d: multi-pair batching")
    print("=" * 60)

    C = 256  # smaller for speed
    H, W = 16, 16
    K = 50  # same K for both pairs (required by torch.cat)

    feat1 = torch.randn(H * W, C)
    feat2 = torch.randn(H * W, C)
    feat3 = torch.randn(H * W, C)
    feat4 = torch.randn(H * W, C)
    packed = torch.cat([feat1, feat2, feat3, feat4], dim=0)

    vit_token_seqlens = torch.tensor([H * W] * 4)
    smoothap_pairs = [
        {
            'vit_image_idx_1': 0, 'vit_image_idx_2': 1,
            'pts2d_1': torch.rand(K, 2) * (W * 14),
            'pts2d_2': torch.rand(K, 2) * (W * 14),
            'pts3d_1': torch.randn(K, 3),
            'pts3d_2': torch.randn(K, 3),
            'patch_h_1': H, 'patch_w_1': W,
            'patch_h_2': H, 'patch_w_2': W,
        },
        {
            'vit_image_idx_1': 2, 'vit_image_idx_2': 3,
            'pts2d_1': torch.rand(K, 2) * (W * 14),
            'pts2d_2': torch.rand(K, 2) * (W * 14),
            'pts3d_1': torch.randn(K, 3),
            'pts3d_2': torch.randn(K, 3),
            'patch_h_1': H, 'patch_w_1': W,
            'patch_h_2': H, 'patch_w_2': W,
        },
    ]

    refine_conv = nn.Conv2d(C, C, 3, 1, 1)
    out = _compute_smoothap_standalone(refine_conv, packed, vit_token_seqlens, smoothap_pairs)

    ok = True
    # Batch dim should be 2
    batch_ok = out['desc_1'].shape[0] == 2
    print(f"  {'✓' if batch_ok else '✗'} batch dim = {out['desc_1'].shape[0]} (expected 2)")
    ok = ok and batch_ok

    shape_ok = out['desc_1'].shape == (2, K, C) and out['pts3d_1'].shape == (2, K, 3)
    print(f"  {'✓' if shape_ok else '✗'} desc_1.shape = {tuple(out['desc_1'].shape)} (expected (2, {K}, {C}))")
    print(f"  {'✓' if shape_ok else '✗'} pts3d_1.shape = {tuple(out['pts3d_1'].shape)} (expected (2, {K}, 3))")
    ok = ok and shape_ok
    return ok


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Level 3: Model Forward + Gradient Isolation Tests")
    print("=" * 60)

    torch.manual_seed(42)
    results = []
    results.append(("3a: _compute_smoothap output shape", test_3a_compute_smoothap_output_shape()))
    results.append(("3b: refine_conv shape", test_3b_refine_conv_shape()))
    results.append(("3c: gradient isolation", test_3c_gradient_isolation()))
    results.append(("3d: multi-pair batching", test_3d_multi_pair()))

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
        print("All Level 3 tests passed ✓")
    else:
        print("Some Level 3 tests failed ✗")
    sys.exit(0 if all_pass else 1)
