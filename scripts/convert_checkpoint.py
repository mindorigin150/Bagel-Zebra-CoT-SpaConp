#!/usr/bin/env python3
"""
Convert a training checkpoint (model.safetensors, fp32) into a complete
inference-ready directory with model_bf16.safetensors + all config/tokenizer files.

Usage:
    python scripts/convert_checkpoint.py \
        --ckpt_dir results/checkpoints_v8b/0000500 \
        --origin_model_dir /data2/models/BAGEL-7B-MoT \
        --output_dir results/export_v8b

What it does:
    1. Load model.safetensors (fp32) from ckpt_dir
    2. Cast all tensors to bfloat16 → save as model_bf16.safetensors
    3. Copy config.json, llm_config.json, vit_config.json, preprocessor_config.json,
       generation_config.json, ae.safetensors from origin_model_dir
    4. Copy tokenizer files unchanged from origin_model_dir
"""

import os
import sys
import json
import shutil
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Convert training checkpoint to inference-ready directory")
    parser.add_argument("--ckpt_dir", required=True, help="Path to training checkpoint dir (contains model.safetensors)")
    parser.add_argument("--origin_model_dir", default="/data2/models/BAGEL-7B-MoT",
                        help="Path to original pretrained model dir (for config/tokenizer files)")
    parser.add_argument("--output_dir", required=True, help="Output directory for the converted model")
    parser.add_argument("--ckpt_file", default="model.safetensors",
                        help="Checkpoint filename inside ckpt_dir (default: model.safetensors)")
    args = parser.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    ckpt_path = os.path.join(args.ckpt_dir, args.ckpt_file)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ================================================================
    # Step 1: Load fp32 checkpoint → cast to bf16 → save
    # ================================================================
    print(f"[1/3] Loading checkpoint: {ckpt_path}")
    state_dict = load_file(ckpt_path, device="cpu")

    print(f"       Loaded {len(state_dict)} tensors")
    print(f"[2/3] Casting to bfloat16 and saving...")

    bf16_state_dict = {}
    for k, v in state_dict.items():
        if v.is_floating_point():
            bf16_state_dict[k] = v.to(torch.bfloat16)
        else:
            bf16_state_dict[k] = v

    bf16_path = os.path.join(args.output_dir, "model_bf16.safetensors")
    save_file(bf16_state_dict, bf16_path)
    del state_dict, bf16_state_dict
    print(f"       Saved: {bf16_path}")

    # Also create ema.safetensors symlink (matches original model structure)
    ema_link = os.path.join(args.output_dir, "ema.safetensors")
    if not os.path.exists(ema_link):
        os.symlink("model_bf16.safetensors", ema_link)
        print(f"       Created symlink: ema.safetensors -> model_bf16.safetensors")

    # If ckpt_dir also has ema.safetensors, convert that too
    ema_ckpt = os.path.join(args.ckpt_dir, "ema.safetensors")
    if os.path.exists(ema_ckpt) and not os.path.islink(ema_ckpt):
        print(f"       Also converting ema.safetensors...")
        ema_state = load_file(ema_ckpt, device="cpu")
        ema_bf16 = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in ema_state.items()}
        # Remove the symlink first, save real file
        os.remove(ema_link)
        save_file(ema_bf16, ema_link)
        del ema_state, ema_bf16
        print(f"       Saved: {ema_link}")

    # ================================================================
    # Step 2: Copy config files from origin model
    # ================================================================
    print(f"[3/3] Copying config and tokenizer files from {args.origin_model_dir}")

    config_files = [
        "config.json",
        "llm_config.json",
        "vit_config.json",
        "preprocessor_config.json",
        "generation_config.json",
        "ae.safetensors",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "tokenizer.json",
    ]
    for fname in config_files:
        src = os.path.join(args.origin_model_dir, fname)
        dst = os.path.join(args.output_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"       Copied: {fname}")
        else:
            print(f"       Skip (not found): {fname}")

    # ================================================================
    # Summary
    # ================================================================
    print(f"\nDone! Inference-ready model saved to: {args.output_dir}")
    print("Contents:")
    for f in sorted(os.listdir(args.output_dir)):
        size_mb = os.path.getsize(os.path.join(args.output_dir, f)) / 1e6
        print(f"  {f:40s}  {size_mb:8.1f} MB")


if __name__ == "__main__":
    main()
