"""将 objaverse_renderings 目录打包为 WebDataset tar 分片。

用法:
    # 打包所有 shard
    python scripts/pack_webdataset.py \
        --src reference/3DCorrEnhance/data/objaverse_renderings \
        --dst /path/to/output

    # 只打包指定 shard（测试用）
    python scripts/pack_webdataset.py \
        --src reference/3DCorrEnhance/data/objaverse_renderings \
        --dst /tmp/wds_test \
        --shards 000-000 000-001

    # 多进程并行打包
    python scripts/pack_webdataset.py \
        --src reference/3DCorrEnhance/data/objaverse_renderings \
        --dst /path/to/output \
        --num-workers 8

输出结构:
    output_dir/
        000-000.tar
        000-001.tar
        ...
    每个 tar 内部:
        {object_id}/{view_idx:06d}.color.png
        {object_id}/{view_idx:06d}.depth.png
        {object_id}/{view_idx:06d}.mask.png
"""

import argparse
import os
import tarfile
from multiprocessing import Pool
from pathlib import Path


def pack_shard(args):
    shard_dir, dst_dir = args
    shard_name = shard_dir.name
    tar_path = dst_dir / f"{shard_name}.tar"

    if tar_path.exists():
        print(f"[跳过] {shard_name}.tar 已存在")
        return shard_name, 0

    object_dirs = sorted([d for d in shard_dir.iterdir() if d.is_dir()])
    sample_count = 0

    with tarfile.open(tar_path, "w") as tar:
        for obj_dir in object_dirs:
            obj_id = obj_dir.name
            # 找出所有视角索引
            view_indices = set()
            for f in obj_dir.iterdir():
                if f.suffix == ".png" and f.stem.startswith(("color_", "depth_", "mask_")):
                    idx = f.stem.split("_", 1)[1]
                    view_indices.add(idx)

            for idx in sorted(view_indices):
                for typ in ("color", "depth", "mask"):
                    src_file = obj_dir / f"{typ}_{idx}.png"
                    if src_file.exists():
                        arcname = f"{obj_id}/{idx}.{typ}.png"
                        tar.add(str(src_file), arcname=arcname)
                sample_count += 1

    print(f"[完成] {shard_name}.tar — {len(object_dirs)} objects, {sample_count} samples")
    return shard_name, sample_count


def main():
    parser = argparse.ArgumentParser(description="将 objaverse_renderings 打包为 WebDataset tar 分片")
    parser.add_argument("--src", type=Path, required=True, help="objaverse_renderings 目录路径")
    parser.add_argument("--dst", type=Path, required=True, help="输出目录路径")
    parser.add_argument("--shards", nargs="*", default=None, help="指定要打包的 shard 名称（默认全部）")
    parser.add_argument("--num-workers", type=int, default=1, help="并行 worker 数量")
    args = parser.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)

    # 收集要处理的 shard 目录
    if args.shards:
        shard_dirs = [args.src / s for s in args.shards]
        for d in shard_dirs:
            if not d.is_dir():
                raise FileNotFoundError(f"Shard 目录不存在: {d}")
    else:
        shard_dirs = sorted([d for d in args.src.iterdir() if d.is_dir()])

    print(f"共 {len(shard_dirs)} 个 shard 待打包，输出到 {args.dst}")

    tasks = [(d, args.dst) for d in shard_dirs]

    if args.num_workers > 1:
        with Pool(args.num_workers) as pool:
            results = pool.map(pack_shard, tasks)
    else:
        results = [pack_shard(t) for t in tasks]

    total_samples = sum(r[1] for r in results)
    print(f"\n全部完成！共 {len(results)} 个 tar，{total_samples} 个 samples")


if __name__ == "__main__":
    main()
