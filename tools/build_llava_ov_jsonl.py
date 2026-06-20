"""Convert downloaded LLaVA-OneVision-Data (parquet) to Bagel VLM JSONL + images.

HF parquet schema (per row):
    id: str
    image: {"bytes": binary (JPEG/PNG), "path": str|None}
    conversations: list[{"from": "human"|"gpt", "value": str}]
    data_source: str

Bagel SftJSONLIterableDataset (data/vlm_dataset.py) expects JSONL lines like:
    {"image": "000114119.jpg",
     "conversations": [{"from":"human","value":"..."},{"from":"gpt","value":"..."}]}
and an accompanying image directory whose files match the `image` field.

Sampling strategy (chosen to maximize subset coverage and randomness):
  1. By default discover ALL subset subdirs that contain *.parquet (--use-all-subsets).
     Override with --subsets to limit.
  2. Per-subset cap = ceil(max_samples / N_subsets), so no single subset dominates.
  3. Within a subset, use reservoir sampling over a single streaming pass through
     all parquet row groups → uniform random subset, no bias toward early files.

Usage:
    python tools/build_llava_ov_jsonl.py \\
        --root datasets/LLaVA-OneVision-Data \\
        --out-dir datasets/replay_processed/llava_ov_si \\
        --max-samples 100000
"""
import argparse
import glob
import io
import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def discover_subsets(root):
    """Return list of subdir names that contain at least one .parquet file."""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.parquet")):
            out.append(name)
    return out


def stream_subset(parquet_paths, rng):
    """Yield rows from a subset's parquet files in shuffled file order
    and shuffled row-group order, so the iterator output is approximately random.
    """
    paths = list(parquet_paths)
    rng.shuffle(paths)
    for p in paths:
        try:
            pf = pq.ParquetFile(p)
        except Exception as e:
            print(f"  skip unreadable {p}: {e}")
            continue
        rg_ids = list(range(pf.num_row_groups))
        rng.shuffle(rg_ids)
        for rg_i in rg_ids:
            try:
                df = pf.read_row_group(rg_i).to_pandas()
            except Exception as e:
                print(f"  skip rg{rg_i} of {p}: {e}")
                continue
            # shuffle within the row group too
            df = df.sample(frac=1.0, random_state=rng.randint(0, 2**31 - 1))
            for _, row in df.iterrows():
                yield row


def reservoir_sample(iterator, k, rng):
    """Standard Algorithm-R reservoir sampling: uniform random k items from a stream."""
    reservoir = []
    for i, item in enumerate(iterator):
        if i < k:
            reservoir.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                reservoir[j] = item
    return reservoir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="Path to LLaVA-OneVision-Data root (with subset subdirs).")
    ap.add_argument("--subsets", nargs="*", default=None,
                    help="Explicit subset names to use. If unset, auto-discover all "
                         "subdirs that contain *.parquet.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-samples", type=int, default=100_000)
    ap.add_argument("--per-subset-cap", type=int, default=None,
                    help="Hard cap per subset. Default = ceil(max_samples / N_subsets).")
    ap.add_argument("--image-ext", default=".jpg")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir).resolve()
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "llava_ov_si.jsonl"

    subsets = args.subsets if args.subsets else discover_subsets(args.root)
    if not subsets:
        raise SystemExit(f"No parquet subsets found under {args.root}")
    per_cap = args.per_subset_cap or max(1, -(-args.max_samples // len(subsets)))  # ceil-div
    print(f"[vlm] {len(subsets)} subset(s); per-subset cap = {per_cap}; total cap = {args.max_samples}")
    for s in subsets:
        print(f"  - {s}")

    written = 0
    with open(jsonl_path, "w") as fout:
        for subset in subsets:
            if written >= args.max_samples:
                break
            sd = os.path.join(args.root, subset)
            if not os.path.isdir(sd):
                print(f"[vlm] subset {subset!r} not found at {sd}, skip")
                continue
            pqs = sorted(glob.glob(os.path.join(sd, "*.parquet")))
            print(f"[vlm] {subset}: {len(pqs)} parquet files")

            this_cap = min(per_cap, args.max_samples - written)
            sampled = reservoir_sample(stream_subset(pqs, rng), this_cap, rng)
            print(f"[vlm] {subset}: reservoir produced {len(sampled)} samples")

            cnt = 0
            for row in sampled:
                try:
                    rid = str(row["id"])
                    img_obj = row["image"]
                    jpg_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else None
                    if not jpg_bytes:
                        continue
                    try:
                        im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
                    except Exception:
                        continue
                    # sanitize: HF ids may be path-like (e.g. "cauldron/websight/images/x.png"),
                    # and subset names may contain "/" or "(" / ")"
                    safe_subset = subset.replace('/', '_')
                    safe_rid = rid.replace('/', '_').replace('\\', '_').replace(' ', '_')
                    fname = f"{safe_subset}__{safe_rid}{args.image_ext}"
                    out_img = images_dir / fname
                    # If a same-name file exists from a previous run/collision, skip
                    # writing this row entirely (avoids JSONL → image mismatch)
                    if out_img.exists():
                        continue
                    im.save(out_img, "JPEG", quality=90)
                    conv = [
                        {"from": c["from"], "value": c["value"]}
                        for c in row["conversations"]
                    ]
                    fout.write(json.dumps({"image": fname, "conversations": conv},
                                          ensure_ascii=False) + "\n")
                    cnt += 1
                    written += 1
                    if written % 2000 == 0:
                        print(f"[vlm] written={written}")
                except Exception as e:
                    print(f"[vlm] error on row: {e}")
                    continue
            print(f"[vlm] {subset}: wrote {cnt} samples (running total = {written})")

    print(f"[vlm] DONE total written = {written} -> {jsonl_path}")


if __name__ == "__main__":
    main()
