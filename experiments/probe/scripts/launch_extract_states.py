from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.probe.utils import dump_json, load_yaml, prepare_runtime_config, write_run_metadata


def _parse_gpus(gpus: str | None) -> list[str]:
    if not gpus:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            return [item.strip() for item in visible.split(",") if item.strip()]
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("Unable to infer GPUs automatically; please pass --gpus") from exc
        return [str(idx) for idx in range(torch.cuda.device_count())]
    return [item.strip() for item in gpus.split(",") if item.strip()]


def _merge_manifests(report_root: Path, mode: str, split: str | None, shard_count: int) -> None:
    extraction_root = report_root / "extraction"
    if mode == "static":
        shard_paths = [
            extraction_root / f"static_manifest.rank{rank:02d}-of-{shard_count:02d}.json"
            for rank in range(shard_count)
        ]
        merged_path = extraction_root / "static_manifest.json"
    elif mode == "joint":
        if split is None:
            raise ValueError("split is required when merging joint manifests")
        shard_paths = [
            extraction_root / f"joint_manifest_{split}.rank{rank:02d}-of-{shard_count:02d}.json"
            for rank in range(shard_count)
        ]
        merged_path = extraction_root / f"joint_manifest_{split}.json"
    elif mode == "incremental":
        shard_paths = [
            extraction_root / f"incremental_manifest.rank{rank:02d}-of-{shard_count:02d}.json"
            for rank in range(shard_count)
        ]
        merged_path = extraction_root / "incremental_manifest.json"
    else:
        raise ValueError(f"Unsupported extraction mode: {mode}")

    merged_records = []
    num_saved = 0
    payload_template: dict | None = None
    for shard_path in shard_paths:
        if not shard_path.is_file():
            continue
        with shard_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload_template is None:
            payload_template = {key: value for key, value in payload.items() if key != "records"}
        merged_records.extend(payload.get("records", []))
        num_saved += int(payload.get("num_saved", 0))

    if payload_template is None:
        return
    payload_template["num_saved"] = num_saved
    payload_template["records"] = merged_records
    payload_template["shard_rank"] = "merged"
    payload_template["shard_count"] = shard_count
    dump_json(merged_path, payload_template)


def _stream_process_output(
    rank: int,
    process: subprocess.Popen,
    log_path: Path,
) -> None:
    """Mirror one worker's stdout to both console and its per-rank log file."""
    assert process.stdout is not None
    with log_path.open("w", encoding="utf-8") as handle:
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(f"[rank {rank}] {line}", end="")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch multi-GPU sharded extraction workers")
    parser.add_argument("--config", default="experiments/probe/configs/default_probe.yaml")
    parser.add_argument("--mode", choices=("static", "joint", "incremental"), default="static")
    parser.add_argument("--split", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--context-size", type=int, default=None)
    parser.add_argument("--gpus", default=None, help="Comma-separated GPU ids, for example 0,1,2,3,4,5,6,7")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--no-stream-logs", action="store_true")
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    gpu_ids = _parse_gpus(args.gpus)
    if not gpu_ids:
        raise RuntimeError("No GPUs were selected for launch")

    config = load_yaml(args.config)
    prepare_runtime_config(config, args.config, run_tag=args.run_tag)
    write_run_metadata(config)
    run_tag = config["_runtime"]["run_tag"]
    report_root = Path(config["report"]["output_dir"])

    worker_script = PROJECT_ROOT / "experiments/probe/scripts/extract_states.py"
    extraction_root = report_root / "extraction"
    extraction_root.mkdir(parents=True, exist_ok=True)

    processes: list[tuple[int, Path, subprocess.Popen, threading.Thread | None]] = []
    for rank, gpu_id in enumerate(gpu_ids):
        cmd = [
            args.python_bin,
            str(worker_script),
            "--config",
            args.config,
            "--mode",
            args.mode,
            "--shard-rank",
            str(rank),
            "--shard-count",
            str(len(gpu_ids)),
            "--run-tag",
            run_tag,
        ]
        if args.split is not None:
            cmd.extend(["--split", args.split])
        if args.overwrite:
            cmd.append("--overwrite")
        if args.context_size is not None:
            cmd.extend(["--context-size", str(args.context_size)])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_path = extraction_root / f"launch_extract_states.rank{rank:02d}.log"
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        log_thread: threading.Thread | None = None
        if not args.no_stream_logs:
            log_thread = threading.Thread(
                target=_stream_process_output,
                args=(rank, process, log_path),
                daemon=True,
            )
            log_thread.start()
        else:
            # Keep the previous behavior available for quiet runs.
            def _drain_to_file(proc: subprocess.Popen, path: Path) -> None:
                assert proc.stdout is not None
                with path.open("w", encoding="utf-8") as handle:
                    for line in proc.stdout:
                        handle.write(line)
                        handle.flush()

            log_thread = threading.Thread(
                target=_drain_to_file,
                args=(process, log_path),
                daemon=True,
            )
            log_thread.start()
        processes.append((rank, log_path, process, log_thread))
        print(f"[launcher] started rank={rank} gpu={gpu_id} pid={process.pid} log={log_path}")

    failed = False
    for rank, log_path, process, log_thread in processes:
        return_code = process.wait()
        if log_thread is not None:
            log_thread.join()
        print(f"[launcher] finished rank={rank} code={return_code} log={log_path}")
        if return_code != 0:
            failed = True

    if failed:
        raise SystemExit("One or more extraction workers failed. Please inspect the per-rank log files.")

    _merge_manifests(
        report_root=report_root,
        mode=args.mode,
        split=args.split,
        shard_count=len(gpu_ids),
    )


if __name__ == "__main__":
    main()
