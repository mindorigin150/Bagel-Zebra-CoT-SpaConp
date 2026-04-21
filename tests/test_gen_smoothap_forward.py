#!/usr/bin/env python3
"""Tests for generation-side SmoothAP (v8).

Covers:
  1. _compute_gen_smoothap output shape + normalization
  2. gen_refine_conv bottleneck shape (3584 -> 256)
  3. Gradient flow: gen_refine_conv receives gradients
  4. Gradient flow: simulated vae2llm / LLM layers receive gradients
  5. compute_smoothap returns non-zero scalar
  6. compute_smoothap returns zero when no positives exist
  7. Multi-pair batching
  8. E2E training loop: loss decreases over steps

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_gen_smoothap_forward.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling.bagel.interpolate_features import interpolate_features
from train.losses.smoothap_loss import compute_smoothap


def _build_gen_refine_conv(hidden_size=3584, dim=256):
    """Build the same bottleneck conv used in Bagel."""
    return nn.Sequential(
        nn.Conv2d(hidden_size, dim, kernel_size=1),
        nn.GELU(),
        nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1),
    )


def _compute_gen_smoothap_standalone(gen_refine_conv, vae_hidden, vae_latent_shapes, gen_smoothap_pairs):
    """Standalone replica of Bagel._compute_gen_smoothap for testing without full model."""
    seqlens = [h * w for h, w in vae_latent_shapes]
    features_per_image = vae_hidden.split(seqlens)

    results = []
    for pair in gen_smoothap_pairs:
        idx1, idx2 = pair['vae_image_idx_1'], pair['vae_image_idx_2']
        h1, w1 = pair['latent_h_1'], pair['latent_w_1']
        h2, w2 = pair['latent_h_2'], pair['latent_w_2']

        feat1 = features_per_image[idx1].reshape(1, h1, w1, -1).permute(0, 3, 1, 2)
        feat1 = gen_refine_conv(feat1)
        feat2 = features_per_image[idx2].reshape(1, h2, w2, -1).permute(0, 3, 1, 2)
        feat2 = gen_refine_conv(feat2)

        pts2d_1 = pair['pts2d_1'].unsqueeze(0)
        pts2d_2 = pair['pts2d_2'].unsqueeze(0)
        desc_1 = interpolate_features(feat1, pts2d_1, h1, w1, normalize=True, patch_size=1, stride=1)
        desc_2 = interpolate_features(feat2, pts2d_2, h2, w2, normalize=True, patch_size=1, stride=1)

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


# ------------------------------------------------------------------
# Test 1: Output shape + normalization
# ------------------------------------------------------------------
def test_1_output_shape():
    """_compute_gen_smoothap produces correctly shaped, L2-normalized descriptors."""
    print("\n" + "=" * 60)
    print("TEST 1: output shape + normalization")
    print("=" * 60)

    C_hidden = 512  # smaller than 3584 for CPU speed
    C_out = 64
    H, W = 16, 16
    K = 100

    feat1 = torch.randn(H * W, C_hidden)
    feat2 = torch.randn(H * W, C_hidden)
    vae_hidden = torch.cat([feat1, feat2], dim=0)
    vae_hidden.requires_grad_(True)

    vae_latent_shapes = [(H, W), (H, W)]
    gen_smoothap_pairs = [{
        'vae_image_idx_1': 0, 'vae_image_idx_2': 1,
        'pts2d_1': torch.rand(K, 2) * W * 0.9,  # latent grid coords
        'pts2d_2': torch.rand(K, 2) * W * 0.9,
        'pts3d_1': torch.randn(K, 3),
        'pts3d_2': torch.randn(K, 3),
        'latent_h_1': H, 'latent_w_1': W,
        'latent_h_2': H, 'latent_w_2': W,
    }]

    gen_refine_conv = _build_gen_refine_conv(C_hidden, C_out)
    out = _compute_gen_smoothap_standalone(gen_refine_conv, vae_hidden, vae_latent_shapes, gen_smoothap_pairs)

    ok = True
    for key, expected in [('desc_1', (1, K, C_out)), ('desc_2', (1, K, C_out)),
                          ('pts3d_1', (1, K, 3)), ('pts3d_2', (1, K, 3))]:
        shape = tuple(out[key].shape)
        match = shape == expected
        print(f"  {'✓' if match else '✗'} {key}.shape = {shape} (expected {expected})")
        ok = ok and match

    norms_1 = out['desc_1'].norm(dim=-1)
    norms_2 = out['desc_2'].norm(dim=-1)
    norm_ok = (norms_1 - 1.0).abs().max().item() < 1e-4 and (norms_2 - 1.0).abs().max().item() < 1e-4
    print(f"  {'✓' if norm_ok else '✗'} L2 norm ≈ 1.0 (max dev: {max((norms_1-1).abs().max().item(), (norms_2-1).abs().max().item()):.2e})")
    ok = ok and norm_ok
    return ok


# ------------------------------------------------------------------
# Test 2: gen_refine_conv bottleneck shape
# ------------------------------------------------------------------
def test_2_bottleneck_shape():
    """gen_refine_conv reduces 3584 -> 256 while preserving spatial dims."""
    print("\n" + "=" * 60)
    print("TEST 2: gen_refine_conv bottleneck shape")
    print("=" * 60)

    conv = _build_gen_refine_conv(3584, 256)
    x = torch.randn(1, 3584, 32, 32)
    y = conv(x)
    ok = y.shape == (1, 256, 32, 32)
    print(f"  {'✓' if ok else '✗'} output shape = {tuple(y.shape)} (expected (1, 256, 32, 32))")

    # Count params
    n_params = sum(p.numel() for p in conv.parameters())
    param_ok = 1_000_000 < n_params < 2_000_000
    print(f"  {'✓' if param_ok else '✗'} param count = {n_params:,} (expected ~1.5M)")
    ok = ok and param_ok
    return ok


# ------------------------------------------------------------------
# Test 3: Gradient flow to gen_refine_conv
# ------------------------------------------------------------------
def test_3_grad_gen_refine_conv():
    """gen_refine_conv receives gradients from the SmoothAP path."""
    print("\n" + "=" * 60)
    print("TEST 3: gradient flow to gen_refine_conv")
    print("=" * 60)

    C_hidden = 512
    C_out = 64
    H, W = 16, 16
    K = 50

    gen_refine_conv = _build_gen_refine_conv(C_hidden, C_out)
    vae_hidden = torch.randn(2 * H * W, C_hidden, requires_grad=True)
    vae_latent_shapes = [(H, W), (H, W)]
    gen_smoothap_pairs = [{
        'vae_image_idx_1': 0, 'vae_image_idx_2': 1,
        'pts2d_1': torch.rand(K, 2) * W * 0.9,
        'pts2d_2': torch.rand(K, 2) * W * 0.9,
        'pts3d_1': torch.randn(K, 3),
        'pts3d_2': torch.randn(K, 3),
        'latent_h_1': H, 'latent_w_1': W,
        'latent_h_2': H, 'latent_w_2': W,
    }]

    out = _compute_gen_smoothap_standalone(gen_refine_conv, vae_hidden, vae_latent_shapes, gen_smoothap_pairs)
    loss = out['desc_1'].sum() + out['desc_2'].sum()
    loss.backward()

    ok = True
    for i, layer in enumerate(gen_refine_conv):
        if hasattr(layer, 'weight'):
            has_grad = layer.weight.grad is not None and layer.weight.grad.abs().sum().item() > 0
            print(f"  {'✓' if has_grad else '✗'} gen_refine_conv[{i}].weight.grad exists and non-zero")
            ok = ok and has_grad
    return ok


# ------------------------------------------------------------------
# Test 4: Gradient flow through simulated LLM / vae2llm
# ------------------------------------------------------------------
def test_4_grad_through_llm():
    """Gradients flow from gen_smoothap through hidden states to upstream layers."""
    print("\n" + "=" * 60)
    print("TEST 4: gradient flow through simulated LLM / vae2llm")
    print("=" * 60)

    C_hidden = 512
    C_out = 64
    H, W = 16, 16
    K = 50

    # Simulate: latent -> vae2llm -> "LLM" -> hidden_state -> gen_refine_conv
    vae2llm = nn.Linear(128, C_hidden)
    fake_llm_layer = nn.Linear(C_hidden, C_hidden)
    gen_refine_conv = _build_gen_refine_conv(C_hidden, C_out)

    # Forward
    packed_latent = torch.randn(2 * H * W, 128)  # simulated VAE latent
    x = vae2llm(packed_latent)
    hidden_state = fake_llm_layer(x)  # simulated LLM

    vae_latent_shapes = [(H, W), (H, W)]
    gen_smoothap_pairs = [{
        'vae_image_idx_1': 0, 'vae_image_idx_2': 1,
        'pts2d_1': torch.rand(K, 2) * W * 0.9,
        'pts2d_2': torch.rand(K, 2) * W * 0.9,
        'pts3d_1': torch.randn(K, 3),
        'pts3d_2': torch.randn(K, 3),
        'latent_h_1': H, 'latent_w_1': W,
        'latent_h_2': H, 'latent_w_2': W,
    }]

    out = _compute_gen_smoothap_standalone(gen_refine_conv, hidden_state, vae_latent_shapes, gen_smoothap_pairs)
    loss = out['desc_1'].sum() + out['desc_2'].sum()
    loss.backward()

    ok = True
    vae2llm_grad = vae2llm.weight.grad is not None and vae2llm.weight.grad.abs().sum().item() > 0
    print(f"  {'✓' if vae2llm_grad else '✗'} vae2llm.weight.grad exists and non-zero")
    ok = ok and vae2llm_grad

    llm_grad = fake_llm_layer.weight.grad is not None and fake_llm_layer.weight.grad.abs().sum().item() > 0
    print(f"  {'✓' if llm_grad else '✗'} fake_llm_layer.weight.grad exists and non-zero")
    ok = ok and llm_grad

    conv_grad = gen_refine_conv[0].weight.grad is not None
    print(f"  {'✓' if conv_grad else '✗'} gen_refine_conv[0].weight.grad exists")
    ok = ok and conv_grad
    return ok


# ------------------------------------------------------------------
# Test 5: compute_smoothap returns non-zero scalar
# ------------------------------------------------------------------
def test_5_loss_compute():
    """compute_smoothap returns a non-zero scalar with valid data."""
    print("\n" + "=" * 60)
    print("TEST 5: compute_smoothap returns non-zero scalar")
    print("=" * 60)

    torch.manual_seed(42)
    B, K, C = 1, 50, 64
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)
    pts3d = torch.randn(B, K, 3) * 0.1
    pts3d_2 = pts3d.clone() + torch.randn_like(pts3d) * 0.001  # close -> positives

    val, pos_reg, infonce_loss, _ = compute_smoothap(
        desc_1, desc_2, pts3d, pts3d_2,
        temperature=0.1,
        pos_thresh=0.005,
        neg_thresh=0.1,
        max_pos_per_chunk=128,
        max_neg_per_pos=500,
    )

    ok = True
    not_none = val is not None
    print(f"  {'✓' if not_none else '✗'} loss is not None")
    ok = ok and not_none

    if not_none:
        is_scalar = val.dim() == 0
        print(f"  {'✓' if is_scalar else '✗'} loss is scalar (dim={val.dim()})")
        ok = ok and is_scalar

        is_positive = val.item() > 0
        print(f"  {'✓' if is_positive else '✗'} loss > 0: {val.item():.6f}")
        ok = ok and is_positive

        no_nan = not torch.isnan(val)
        print(f"  {'✓' if no_nan else '✗'} loss is not NaN")
        ok = ok and no_nan

        reg_zero = pos_reg.item() == 0.0
        infonce_zero = infonce_loss.item() == 0.0
        print(f"  {'✓' if reg_zero else '✗'} pos_reg = 0 when disabled")
        print(f"  {'✓' if infonce_zero else '✗'} infonce = 0 when disabled")
        ok = ok and reg_zero and infonce_zero
    return ok


# ------------------------------------------------------------------
# Test 6: compute_smoothap with no positives
# ------------------------------------------------------------------
def test_6_loss_none():
    """compute_smoothap returns zero loss when no positives exist."""
    print("\n" + "=" * 60)
    print("TEST 6: compute_smoothap returns zero for missing positives")
    print("=" * 60)

    torch.manual_seed(0)
    B, K, C = 1, 50, 64
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)
    pts3d_1 = torch.randn(B, K, 3)
    pts3d_2 = pts3d_1 + 10.0  # far apart -> no positives

    val, pos_reg, infonce_loss, _ = compute_smoothap(
        desc_1, desc_2, pts3d_1, pts3d_2,
        temperature=0.1,
        pos_thresh=0.005,
        neg_thresh=0.1,
    )

    ok = val.item() == 0.0 and pos_reg.item() == 0.0 and infonce_loss.item() == 0.0
    print(f"  {'✓' if ok else '✗'} all returned losses are zero when no positives exist")
    return ok


# ------------------------------------------------------------------
# Test 7: Multi-pair batching
# ------------------------------------------------------------------
def test_7_multi_pair():
    """Multiple gen_smoothap_pairs produce correctly batched output."""
    print("\n" + "=" * 60)
    print("TEST 7: multi-pair batching")
    print("=" * 60)

    C_hidden = 256
    C_out = 64
    H, W = 8, 8
    K = 30

    vae_hidden = torch.randn(4 * H * W, C_hidden)
    vae_latent_shapes = [(H, W)] * 4
    gen_smoothap_pairs = [
        {
            'vae_image_idx_1': 0, 'vae_image_idx_2': 1,
            'pts2d_1': torch.rand(K, 2) * W * 0.9,
            'pts2d_2': torch.rand(K, 2) * W * 0.9,
            'pts3d_1': torch.randn(K, 3),
            'pts3d_2': torch.randn(K, 3),
            'latent_h_1': H, 'latent_w_1': W,
            'latent_h_2': H, 'latent_w_2': W,
        },
        {
            'vae_image_idx_1': 2, 'vae_image_idx_2': 3,
            'pts2d_1': torch.rand(K, 2) * W * 0.9,
            'pts2d_2': torch.rand(K, 2) * W * 0.9,
            'pts3d_1': torch.randn(K, 3),
            'pts3d_2': torch.randn(K, 3),
            'latent_h_1': H, 'latent_w_1': W,
            'latent_h_2': H, 'latent_w_2': W,
        },
    ]

    gen_refine_conv = _build_gen_refine_conv(C_hidden, C_out)
    out = _compute_gen_smoothap_standalone(gen_refine_conv, vae_hidden, vae_latent_shapes, gen_smoothap_pairs)

    ok = True
    batch_ok = out['desc_1'].shape[0] == 2
    print(f"  {'✓' if batch_ok else '✗'} batch dim = {out['desc_1'].shape[0]} (expected 2)")
    ok = ok and batch_ok

    shape_ok = out['desc_1'].shape == (2, K, C_out)
    print(f"  {'✓' if shape_ok else '✗'} desc_1.shape = {tuple(out['desc_1'].shape)} (expected (2, {K}, {C_out}))")
    ok = ok and shape_ok
    return ok


# ------------------------------------------------------------------
# Test 8: E2E training loop
# ------------------------------------------------------------------
def test_8_e2e_training():
    """Run 10 steps of gen_smoothap training, verify loss decreases and params update."""
    print("\n" + "=" * 60)
    print("TEST 8: E2E training loop")
    print("=" * 60)

    torch.manual_seed(42)
    C_hidden = 256
    C_out = 64
    H, W = 8, 8
    K = 100
    num_steps = 10

    # Simulate: vae2llm -> LLM -> gen_refine_conv -> interpolate -> loss
    vae2llm = nn.Linear(64, C_hidden)
    fake_llm = nn.Linear(C_hidden, C_hidden)
    gen_refine_conv = _build_gen_refine_conv(C_hidden, C_out)

    vae2llm_init = vae2llm.weight.data.clone()
    conv_init = gen_refine_conv[0].weight.data.clone()

    trainable = list(vae2llm.parameters()) + list(fake_llm.parameters()) + list(gen_refine_conv.parameters())
    optimizer = torch.optim.Adam(trainable, lr=1e-3)
    losses = []
    for step in range(num_steps):
        optimizer.zero_grad()

        packed_latent = torch.randn(2 * H * W, 64)
        x = vae2llm(packed_latent)
        hidden = fake_llm(x)

        vae_latent_shapes = [(H, W), (H, W)]
        # 3D points: first 30 are close (positives), rest are far
        pts3d = torch.randn(K, 3) * 0.5
        pts3d_2 = pts3d.clone()
        pts3d_2[:30] += torch.randn(30, 3) * 0.001
        pts3d_2[30:] += torch.randn(K - 30, 3) * 2.0

        gen_smoothap_pairs = [{
            'vae_image_idx_1': 0, 'vae_image_idx_2': 1,
            'pts2d_1': torch.rand(K, 2) * W * 0.9,
            'pts2d_2': torch.rand(K, 2) * W * 0.9,
            'pts3d_1': pts3d, 'pts3d_2': pts3d_2,
            'latent_h_1': H, 'latent_w_1': W,
            'latent_h_2': H, 'latent_w_2': W,
        }]

        out = _compute_gen_smoothap_standalone(gen_refine_conv, hidden, vae_latent_shapes, gen_smoothap_pairs)
        loss, _, _, _ = compute_smoothap(
            out["desc_1"], out["desc_2"], out["pts3d_1"], out["pts3d_2"],
            temperature=0.1,
            pos_thresh=0.005,
            neg_thresh=0.1,
            max_pos_per_chunk=128,
            max_neg_per_pos=500,
        )

        if loss is None or loss.item() == 0.0:
            print(f"  step {step}: loss=0 (no positives), skipping")
            continue

        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        print(f"  step {step}: loss = {loss.item():.6f}")

    ok = True
    enough = len(losses) >= 5
    print(f"\n  {'✓' if enough else '✗'} valid steps: {len(losses)} (>= 5)")
    ok = ok and enough

    if enough:
        no_nan = all(not torch.isnan(torch.tensor(l)) for l in losses)
        print(f"  {'✓' if no_nan else '✗'} no NaN losses")
        ok = ok and no_nan

        mid = len(losses) // 2
        first_half = sum(losses[:mid]) / mid
        second_half = sum(losses[mid:]) / (len(losses) - mid)
        trend_ok = second_half < first_half
        print(f"  {'✓' if trend_ok else '✗'} loss trend: first_half={first_half:.6f} > second_half={second_half:.6f}")
        ok = ok and trend_ok

    vae2llm_changed = (vae2llm.weight.data - vae2llm_init).abs().sum().item() > 0
    conv_changed = (gen_refine_conv[0].weight.data - conv_init).abs().sum().item() > 0
    print(f"  {'✓' if vae2llm_changed else '✗'} vae2llm params changed")
    print(f"  {'✓' if conv_changed else '✗'} gen_refine_conv params changed")
    ok = ok and vae2llm_changed and conv_changed
    return ok


# PLACEHOLDER_TESTS_3_TO_8


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Gen SmoothAP (v8) Tests")
    print("=" * 60)

    torch.manual_seed(42)
    results = []
    results.append(("1: output shape + normalization", test_1_output_shape()))
    results.append(("2: bottleneck shape", test_2_bottleneck_shape()))
    results.append(("3: grad gen_refine_conv", test_3_grad_gen_refine_conv()))
    results.append(("4: grad through LLM/vae2llm", test_4_grad_through_llm()))
    results.append(("5: compute_smoothap", test_5_loss_compute()))
    results.append(("6: no-positive loss", test_6_loss_none()))
    results.append(("7: multi-pair batching", test_7_multi_pair()))
    results.append(("8: E2E training loop", test_8_e2e_training()))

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
        print("All gen_smoothap tests passed ✓")
    else:
        print("Some gen_smoothap tests failed ✗")
    sys.exit(0 if all_pass else 1)
