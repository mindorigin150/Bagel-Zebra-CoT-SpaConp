#!/usr/bin/env python3
"""Level 2: Data pipeline integration tests.

Verifies that smoothap_data flows correctly through:
    dataset sample → pack_sequence → to_tensor → SimpleCustomBatch → to_dict

Uses synthetic data — no real images or model needed.

Run:
    cd /data1/Bagel-Zebra-CoT-SpaConp
    python tests/test_smoothap_pipeline.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from data.dataset_base import SimpleCustomBatch


# ---------------------------------------------------------------------------
# Test 2a: SimpleCustomBatch picks up smoothap_pairs from data dict
# ---------------------------------------------------------------------------
def _make_batch_data(num_pairs=1, K=100):
    """Create a minimal data dict that SimpleCustomBatch can consume."""
    # We need to provide all fields that the constructor reads
    smoothap_pairs = []
    for _ in range(num_pairs):
        smoothap_pairs.append({
            'pts2d_1': torch.randn(K, 2),
            'pts2d_2': torch.randn(K, 2),
            'pts3d_1': torch.randn(K, 3),
            'pts3d_2': torch.randn(K, 3),
            'patch_h_1': 36, 'patch_w_1': 36,
            'patch_h_2': 36, 'patch_w_2': 36,
            'vit_image_idx_1': 0,
            'vit_image_idx_2': 1,
        })

    data = {
        'batch_data_indexes': [{'data_indexes': 0, 'worker_id': 0, 'dataset_name': 'test'}],
        'sequence_length': 100,
        'sample_lens': [100],
        'packed_text_ids': torch.tensor([1, 2, 3]),
        'packed_text_indexes': torch.tensor([0, 1, 2]),
        'packed_position_ids': torch.tensor([0, 1, 2]),
        # Use flex attention (no nested_attention_masks)
        'split_lens': [100],
        'attn_modes': ['causal'],
        # ViT fields
        'packed_vit_tokens': torch.randn(2 * 36 * 36, 3, 14, 14),
        'packed_vit_position_ids': torch.arange(2 * 36 * 36),
        'packed_vit_token_indexes': torch.arange(2 * 36 * 36),
        'vit_token_seqlens': torch.tensor([36 * 36, 36 * 36]),
        # SmoothAP
        'smoothap_pairs': smoothap_pairs,
    }
    return data


def test_2a_simple_custom_batch():
    """SimpleCustomBatch correctly stores smoothap_pairs."""
    print("\n" + "=" * 60)
    print("TEST 2a: SimpleCustomBatch stores smoothap_pairs")
    print("=" * 60)

    data = _make_batch_data(num_pairs=1, K=100)
    batch = SimpleCustomBatch([data])

    ok = True
    has_attr = hasattr(batch, 'smoothap_pairs')
    print(f"  {'✓' if has_attr else '✗'} batch.smoothap_pairs exists")
    ok = ok and has_attr

    if has_attr:
        len_ok = len(batch.smoothap_pairs) == 1
        print(f"  {'✓' if len_ok else '✗'} len(smoothap_pairs) = {len(batch.smoothap_pairs)} (expected 1)")
        ok = ok and len_ok

        shape_ok = batch.smoothap_pairs[0]['pts2d_1'].shape == (100, 2)
        print(f"  {'✓' if shape_ok else '✗'} pts2d_1.shape = {tuple(batch.smoothap_pairs[0]['pts2d_1'].shape)}")
        ok = ok and shape_ok

    return ok


# ---------------------------------------------------------------------------
# Test 2b: to_dict preserves smoothap_pairs
# ---------------------------------------------------------------------------
def test_2b_to_dict():
    """to_dict preserves smoothap_pairs."""
    print("\n" + "=" * 60)
    print("TEST 2b: to_dict preserves smoothap_pairs")
    print("=" * 60)

    data = _make_batch_data(num_pairs=2, K=50)
    batch = SimpleCustomBatch([data])
    d = batch.to_dict()

    ok = True
    in_dict = 'smoothap_pairs' in d
    print(f"  {'✓' if in_dict else '✗'} 'smoothap_pairs' in to_dict()")
    ok = ok and in_dict

    if in_dict:
        len_ok = len(d['smoothap_pairs']) == 2
        print(f"  {'✓' if len_ok else '✗'} len = {len(d['smoothap_pairs'])} (expected 2)")
        ok = ok and len_ok

        shape_ok = d['smoothap_pairs'][0]['pts2d_1'].shape == (50, 2)
        print(f"  {'✓' if shape_ok else '✗'} pts2d_1.shape = {tuple(d['smoothap_pairs'][0]['pts2d_1'].shape)}")
        ok = ok and shape_ok

    return ok


# ---------------------------------------------------------------------------
# Test 2c: pin_memory does not lose smoothap_pairs
# ---------------------------------------------------------------------------
def test_2c_pin_memory():
    """pin_memory preserves smoothap_pairs and pins tensors."""
    print("\n" + "=" * 60)
    print("TEST 2c: pin_memory preserves smoothap_pairs")
    print("=" * 60)

    data = _make_batch_data(num_pairs=1, K=50)
    batch = SimpleCustomBatch([data])
    batch.pin_memory()

    ok = True
    has_attr = hasattr(batch, 'smoothap_pairs')
    print(f"  {'✓' if has_attr else '✗'} smoothap_pairs still exists after pin_memory")
    ok = ok and has_attr

    if has_attr:
        # Check that tensor fields are pinned
        pair = batch.smoothap_pairs[0]
        tensor_fields = ['pts2d_1', 'pts2d_2', 'pts3d_1', 'pts3d_2']
        for field in tensor_fields:
            if isinstance(pair[field], torch.Tensor):
                pinned = pair[field].is_pinned()
                print(f"  {'✓' if pinned else '✗'} {field}.is_pinned() = {pinned}")
                ok = ok and pinned

    return ok


# ---------------------------------------------------------------------------
# Test 2d: no smoothap_pairs → batch still works
# ---------------------------------------------------------------------------
def test_2d_no_smoothap():
    """Batch without smoothap_pairs works fine."""
    print("\n" + "=" * 60)
    print("TEST 2d: batch without smoothap_pairs")
    print("=" * 60)

    data = {
        'batch_data_indexes': [{'data_indexes': 0, 'worker_id': 0, 'dataset_name': 'test'}],
        'sequence_length': 10,
        'sample_lens': [10],
        'packed_text_ids': torch.tensor([1, 2, 3]),
        'packed_text_indexes': torch.tensor([0, 1, 2]),
        'packed_position_ids': torch.tensor([0, 1, 2]),
        'split_lens': [10],
        'attn_modes': ['causal'],
    }
    batch = SimpleCustomBatch([data])

    ok = not hasattr(batch, 'smoothap_pairs')
    print(f"  {'✓' if ok else '✗'} no smoothap_pairs attr when not in data")

    d = batch.to_dict()
    ok2 = 'smoothap_pairs' not in d
    print(f"  {'✓' if ok2 else '✗'} 'smoothap_pairs' not in to_dict()")

    return ok and ok2


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Level 2: Data Pipeline Integration Tests")
    print("=" * 60)

    results = []
    results.append(("2a: SimpleCustomBatch stores smoothap_pairs", test_2a_simple_custom_batch()))
    results.append(("2b: to_dict preserves smoothap_pairs", test_2b_to_dict()))
    results.append(("2c: pin_memory preserves smoothap_pairs", test_2c_pin_memory()))
    results.append(("2d: batch without smoothap_pairs", test_2d_no_smoothap()))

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
        print("All Level 2 tests passed ✓")
    else:
        print("Some Level 2 tests failed ✗")
    sys.exit(0 if all_pass else 1)
