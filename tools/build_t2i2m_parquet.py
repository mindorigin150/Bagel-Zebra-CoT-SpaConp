"""Convert jackyhate/text-to-image-2M webdataset tars to Bagel T2I parquet.

Input  layout (per tar):
    flux_512_100k_00000000.jpg   # JPEG bytes
    flux_512_100k_00000000.json  # {"prompt": "...", ...}
    ...

Output layout:
    <OUT>/shard_<i>.parquet      # columns: image (binary), captions (utf8, json str)
    <OUT>/parquet_info.json      # {abs_path: {"num_row_groups": N}} for Bagel

Bagel T2IIterableDataset expects:
    row["image"]    -> raw bytes
    row["captions"] -> str, will be json.loads()-ed, and then one of its values is
                       picked as the caption (see data/t2i_dataset.py:79-90).

Usage:
    python tools/build_t2i2m_parquet.py \
        --in-dirs datasets/text-to-image-2M/data_512_2M datasets/text-to-image-2M/data_1024_10K \
        --out-dir datasets/replay_processed/text_to_image_2m \
        --rows-per-group 500
"""
import argparse
import io
import json
import os
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def iter_tar_pairs(tar_path):
    """Yield (name, jpg_bytes, prompt) from a webdataset tar file."""
    pending = {}
    with tarfile.open(tar_path, mode="r|") as tf:  # streaming
        for member in tf:
            if not member.isfile():
                continue
            stem, ext = os.path.splitext(member.name)
            f = tf.extractfile(member)
            if f is None:
                continue
            data = f.read()
            if stem not in pending:
                pending[stem] = {}
            pending[stem][ext.lower()] = data
            if ".jpg" in pending[stem] and ".json" in pending[stem]:
                try:
                    meta = json.loads(pending[stem][".json"].decode("utf-8"))
                    prompt = meta.get("prompt") or meta.get("caption") or ""
                    if prompt:
                        yield stem, pending[stem][".jpg"], prompt
                except Exception as e:
                    print(f"  skip {stem}: {e}")
                del pending[stem]


def convert_one_tar(tar_path, out_path, rows_per_group):
    rows_img, rows_cap = [], []
    total = 0
    writer = None
    schema = pa.schema([
        pa.field("image", pa.binary()),
        pa.field("captions", pa.string()),
    ])

    def flush():
        nonlocal rows_img, rows_cap, writer
        if not rows_img:
            return
        table = pa.table({"image": rows_img, "captions": rows_cap}, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(out_path, schema, compression="zstd")
        writer.write_table(table, row_group_size=rows_per_group)
        rows_img, rows_cap = [], []

    for _stem, jpg, prompt in iter_tar_pairs(tar_path):
        rows_img.append(jpg)
        # Bagel t2i_dataset.py does json.loads(captions) then iterates dict values.
        # Store as {"caption": prompt} so a single string value comes out.
        rows_cap.append(json.dumps({"caption": prompt}, ensure_ascii=False))
        total += 1
        if len(rows_img) >= rows_per_group:
            flush()
    flush()
    if writer is not None:
        writer.close()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dirs", nargs="+", required=True,
                    help="Directories that contain *.tar (e.g. data_512_2M and/or data_1024_10K)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows-per-group", type=int, default=500)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tars = []
    for d in args.in_dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".tar"):
                tars.append(os.path.join(d, f))
    print(f"[t2i2m] found {len(tars)} tars")

    grand = 0
    for i, tar_path in enumerate(tars):
        stem = Path(tar_path).parent.name + "__" + Path(tar_path).stem
        out_path = str(out_dir / f"{stem}.parquet")
        print(f"[t2i2m] ({i+1}/{len(tars)}) {tar_path} -> {out_path}")
        n = convert_one_tar(tar_path, out_path, args.rows_per_group)
        print(f"        wrote {n} rows")
        grand += n

    # Build parquet_info.json for ParquetStandardIterableDataset
    info = {}
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".parquet"):
            p = str(out_dir / f)
            pf = pq.ParquetFile(p)
            info[p] = {"num_row_groups": pf.num_row_groups}
    with open(out_dir / "parquet_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[t2i2m] grand total = {grand} rows, parquet_info.json written")


if __name__ == "__main__":
    main()
