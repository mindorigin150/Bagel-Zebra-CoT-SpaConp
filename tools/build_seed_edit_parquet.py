"""Convert SEED-Data-Edit-Part2-3 (real_editing + multi_turn_editing) to Bagel parquet.

Bagel's UnifiedEditIterableDataset.parse_row expects:
    row["image_list"]:        list[bytes]    # ordered: src, tgt1, tgt2, ...
    row["instruction_list"]:  list[list[str]] # list of [instruction] per edit step

See data/interleave_datasets/edit_dataset.py.

Real-editing JSONL record:
    {"source_image": "images/0_0.jpg",
     "target_image": "images/0_1.jpg",
     "instruction":  "Delete the person ..."}

Multi-turn JSONL record:
    {"source_image": "<...>/abc.jpg",
     "edit_image_1":   "<...>/abc-edit1.JPG",
     "instruction_1":  "Remove the light bulb",
     "edit_image_2":   "<...>/abc-edit2.JPG",
     "instruction_2":  "Change the yellow text to red",
     ...}

Usage:
    python tools/build_seed_edit_parquet.py \
        --real-ann datasets/SEED-Data-Edit-Part2-3/real_editing/annotations \
        --real-root datasets/SEED-Data-Edit-Part2-3/real_editing/images \
        --mt-ann datasets/SEED-Data-Edit-Part2-3/multi_turn_editing/annotations \
        --mt-root datasets/SEED-Data-Edit-Part2-3/multi_turn_editing/images \
        --out-dir datasets/replay_processed/seed_edit \
        --rows-per-group 200
"""
import argparse
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def try_paths(root, rel):
    """Return absolute path that exists, trying a few common tar layouts.

    Observed so far:
      real_editing:   tar held "images/*.jpg" -> unpacks to <root>/images/*.jpg
                      JSONL refers to "images/0_0.jpg" -> need <root>/images/0_0.jpg
      multi_turn:     tar held "data/.../*.jpg" -> unpacks to <root>/data/.../*.jpg
                      JSONL refers to "20240407.../xxx.jpg" -> need <root>/data/20240407.../xxx.jpg
    """
    rel = rel.lstrip("/")
    for cand in (
        os.path.join(root, rel),
        os.path.join(root, "images", rel),
        os.path.join(root, "data", rel),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def iter_real(ann_dir, img_root):
    for fn in sorted(os.listdir(ann_dir)):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(ann_dir, fn)) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                src = try_paths(img_root, d["source_image"])
                tgt = try_paths(img_root, d["target_image"])
                if not (src and tgt):
                    continue
                yield {
                    "image_list": [read_bytes(src), read_bytes(tgt)],
                    "instruction_list": [[d["instruction"]]],
                }


def iter_multi_turn(ann_dir, img_root):
    for fn in sorted(os.listdir(ann_dir)):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(ann_dir, fn)) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                src_p = try_paths(img_root, d["source_image"])
                if not src_p:
                    continue
                image_list = [read_bytes(src_p)]
                instruction_list = []
                ok = True
                # instructions & edits are 1-indexed and may run up to N turns
                for i in range(1, 10):
                    ek = f"edit_image_{i}"
                    ik = f"instruction_{i}"
                    if ek not in d or ik not in d:
                        break
                    ep = try_paths(img_root, d[ek])
                    if not ep:
                        ok = False
                        break
                    image_list.append(read_bytes(ep))
                    instruction_list.append([d[ik]])
                if not ok or len(instruction_list) == 0:
                    continue
                yield {
                    "image_list": image_list,
                    "instruction_list": instruction_list,
                }


def flush_to_parquet(rows, out_path, writer, schema, rows_per_group):
    if not rows:
        return writer
    img = [r["image_list"] for r in rows]
    ins = [r["instruction_list"] for r in rows]
    table = pa.table({"image_list": img, "instruction_list": ins}, schema=schema)
    if writer is None:
        writer = pq.ParquetWriter(out_path, schema, compression="zstd")
    writer.write_table(table, row_group_size=rows_per_group)
    return writer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-ann", required=False)
    ap.add_argument("--real-root", required=False)
    ap.add_argument("--mt-ann", required=False)
    ap.add_argument("--mt-root", required=False)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows-per-group", type=int, default=200)
    ap.add_argument("--rows-per-file", type=int, default=5000,
                    help="How many rows per output parquet file (for parallel reads)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema([
        pa.field("image_list", pa.list_(pa.binary())),
        pa.field("instruction_list", pa.list_(pa.list_(pa.string()))),
    ])

    sources = []
    if args.real_ann and args.real_root:
        sources.append(("real", iter_real(args.real_ann, args.real_root)))
    if args.mt_ann and args.mt_root:
        sources.append(("mt", iter_multi_turn(args.mt_ann, args.mt_root)))

    grand = 0
    for tag, it in sources:
        buf = []
        file_idx = 0
        writer = None
        cur_rows_in_file = 0
        out_path = str(out_dir / f"{tag}_{file_idx:04d}.parquet")
        for row in it:
            buf.append(row)
            if len(buf) >= args.rows_per_group:
                writer = flush_to_parquet(buf, out_path, writer, schema, args.rows_per_group)
                cur_rows_in_file += len(buf)
                grand += len(buf)
                buf = []
                # rotate file once we've written rows_per_file rows
                if cur_rows_in_file >= args.rows_per_file:
                    writer.close()
                    print(f"[seed_edit/{tag}] {out_path} rows={cur_rows_in_file}")
                    file_idx += 1
                    out_path = str(out_dir / f"{tag}_{file_idx:04d}.parquet")
                    writer = None
                    cur_rows_in_file = 0
        if buf:
            writer = flush_to_parquet(buf, out_path, writer, schema, args.rows_per_group)
            cur_rows_in_file += len(buf)
            grand += len(buf)
        if writer is not None:
            writer.close()
            print(f"[seed_edit/{tag}] {out_path} final rows={cur_rows_in_file}")

    # parquet_info
    info = {}
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".parquet"):
            p = str(out_dir / f)
            pf = pq.ParquetFile(p)
            info[p] = {"num_row_groups": pf.num_row_groups}
    with open(out_dir / "parquet_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[seed_edit] grand total = {grand} sequences, parquet_info.json written")


if __name__ == "__main__":
    main()
