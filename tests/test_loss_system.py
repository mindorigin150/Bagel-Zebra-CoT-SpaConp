#!/usr/bin/env python3
"""Level 4: Loss system integration tests.

Verifies loss registration, build_losses, compute_total_loss, disabled handling,
and None-data handling for the SmoothAP loss within the modular loss system.

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_loss_system.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from train.losses import LOSS_REGISTRY, build_losses, compute_total_loss


def test_4a_registry_and_build():
    """SmoothAP is registered and build_losses correctly parses config."""
    print("\n" + "=" * 60)
    print("TEST 4a: build_losses parses SmoothAP config")
    print("=" * 60)

    ok = True

    # Check registration
    reg_ok = "smoothap" in LOSS_REGISTRY
    print(f"  {'✓' if reg_ok else '✗'} 'smoothap' in LOSS_REGISTRY")
    ok = ok and reg_ok

    # Build with all three losses
    config = {
        "cross_entropy": {"enabled": True, "weight": 1.0, "reweighting": False},
        "mse": {"enabled": True, "weight": 1.0},
        "smoothap": {"enabled": True, "weight": 0.1, "temperature": 0.01,
                     "pos_thresh": 0.005, "neg_thresh": 0.1},
    }
    losses = build_losses(config)
    count_ok = len(losses) == 3
    print(f"  {'✓' if count_ok else '✗'} len(losses) = {len(losses)} (expected 3)")
    ok = ok and count_ok

    names = [name for name, _, _ in losses]
    names_ok = "smoothap" in names
    print(f"  {'✓' if names_ok else '✗'} 'smoothap' in loss names: {names}")
    ok = ok and names_ok

    # Check hyperparams
    smoothap_instance = [inst for name, _, inst in losses if name == "smoothap"][0]
    temp_ok = smoothap_instance.temperature == 0.01
    pos_ok = smoothap_instance.pos_thresh == 0.005
    neg_ok = smoothap_instance.neg_thresh == 0.1
    print(f"  {'✓' if temp_ok else '✗'} temperature = {smoothap_instance.temperature} (expected 0.01)")
    print(f"  {'✓' if pos_ok else '✗'} pos_thresh = {smoothap_instance.pos_thresh} (expected 0.005)")
    print(f"  {'✓' if neg_ok else '✗'} neg_thresh = {smoothap_instance.neg_thresh} (expected 0.1)")
    ok = ok and temp_ok and pos_ok and neg_ok

    return ok


def test_4b_compute_total_loss():
    """compute_total_loss correctly weights SmoothAP."""
    print("\n" + "=" * 60)
    print("TEST 4b: compute_total_loss weighting")
    print("=" * 60)

    weight = 0.1
    config = {
        "smoothap": {"enabled": True, "weight": weight, "temperature": 0.01,
                     "pos_thresh": 0.005, "neg_thresh": 0.1},
    }
    losses = build_losses(config)

    # Construct synthetic data that will produce positive pairs
    torch.manual_seed(42)
    B, K, C = 1, 50, 128
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)
    pts3d = torch.randn(B, K, 3) * 0.1
    pts3d_2 = pts3d.clone() + torch.randn_like(pts3d) * 0.001  # very close → positives

    loss_raw = {
        "ce": None,
        "mse": None,
        "smoothap": {
            "desc_1": desc_1,
            "desc_2": desc_2,
            "pts3d_1": pts3d,
            "pts3d_2": pts3d_2,
        },
    }

    total, log_dict = compute_total_loss(losses, loss_raw, {"device": "cpu"})

    ok = True
    # smoothap should be in log_dict
    in_log = "smoothap" in log_dict
    print(f"  {'✓' if in_log else '✗'} 'smoothap' in log_dict")
    ok = ok and in_log

    # total > 0
    pos_ok = total.item() > 0
    print(f"  {'✓' if pos_ok else '✗'} total > 0: {total.item():.6f}")
    ok = ok and pos_ok

    # total ≈ weight * raw_value
    raw_val = log_dict["smoothap"].item()
    expected = weight * raw_val
    close_ok = abs(total.item() - expected) < 1e-6
    print(f"  {'✓' if close_ok else '✗'} total ≈ {weight} * {raw_val:.6f} = {expected:.6f} (actual {total.item():.6f})")
    ok = ok and close_ok

    return ok


def test_4c_disabled_not_built():
    """Disabled SmoothAP is not included in built losses."""
    print("\n" + "=" * 60)
    print("TEST 4c: disabled SmoothAP not built")
    print("=" * 60)

    config = {
        "smoothap": {"enabled": False, "weight": 0.1},
    }
    losses = build_losses(config)
    ok = len(losses) == 0
    print(f"  {'✓' if ok else '✗'} len(losses) = {len(losses)} (expected 0)")
    return ok


def test_4d_none_data_no_effect():
    """When smoothap data is None, total_loss is unaffected."""
    print("\n" + "=" * 60)
    print("TEST 4d: smoothap=None does not affect total_loss")
    print("=" * 60)

    config = {
        "smoothap": {"enabled": True, "weight": 0.1},
    }
    losses = build_losses(config)

    loss_raw = {"ce": None, "mse": None, "smoothap": None}
    total, log_dict = compute_total_loss(losses, loss_raw, {"device": "cpu"})

    ok = True
    total_zero = total.item() == 0.0
    print(f"  {'✓' if total_zero else '✗'} total = {total.item()} (expected 0.0)")
    ok = ok and total_zero

    no_smoothap = "smoothap" not in log_dict
    print(f"  {'✓' if no_smoothap else '✗'} 'smoothap' not in log_dict: {no_smoothap}")
    ok = ok and no_smoothap

    return ok


def test_4e_mixed_losses():
    """SmoothAP coexists correctly with CE loss in compute_total_loss."""
    print("\n" + "=" * 60)
    print("TEST 4e: mixed CE + SmoothAP losses")
    print("=" * 60)

    config = {
        "cross_entropy": {"enabled": True, "weight": 1.0, "reweighting": False},
        "smoothap": {"enabled": True, "weight": 0.1, "temperature": 0.01,
                     "pos_thresh": 0.005, "neg_thresh": 0.1},
    }
    losses = build_losses(config)

    torch.manual_seed(42)
    B, K, C = 1, 50, 128
    desc_1 = F.normalize(torch.randn(B, K, C), dim=-1)
    desc_2 = F.normalize(torch.randn(B, K, C), dim=-1)
    pts3d = torch.randn(B, K, 3) * 0.1
    pts3d_2 = pts3d.clone() + torch.randn_like(pts3d) * 0.001

    ce_value = torch.tensor([2.5])  # CE is reduction="none", so it's a 1-d tensor
    loss_raw = {
        "ce": ce_value,
        "mse": None,
        "smoothap": {
            "desc_1": desc_1, "desc_2": desc_2,
            "pts3d_1": pts3d, "pts3d_2": pts3d_2,
        },
    }

    total, log_dict = compute_total_loss(losses, loss_raw, {
        "device": "cpu",
        "total_ce_tokens": 1,
        "world_size": 1,
    })

    ok = True
    both_present = "cross_entropy" in log_dict and "smoothap" in log_dict
    print(f"  {'✓' if both_present else '✗'} both CE and SmoothAP in log_dict")
    ok = ok and both_present

    expected = 1.0 * log_dict.get("cross_entropy", torch.tensor(0)).item() + \
               0.1 * log_dict.get("smoothap", torch.tensor(0)).item()
    close = abs(total.item() - expected) < 1e-5
    print(f"  {'✓' if close else '✗'} total = {total.item():.6f} ≈ 1.0*CE + 0.1*SmoothAP = {expected:.6f}")
    ok = ok and close

    return ok


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Level 4: Loss System Integration Tests")
    print("=" * 60)

    results = []
    results.append(("4a: registry and build", test_4a_registry_and_build()))
    results.append(("4b: compute_total_loss weighting", test_4b_compute_total_loss()))
    results.append(("4c: disabled not built", test_4c_disabled_not_built()))
    results.append(("4d: None data no effect", test_4d_none_data_no_effect()))
    results.append(("4e: mixed CE + SmoothAP", test_4e_mixed_losses()))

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
        print("All Level 4 tests passed ✓")
    else:
        print("Some Level 4 tests failed ✗")
    sys.exit(0 if all_pass else 1)
