#!/usr/bin/env python3
"""
Experiment launcher — translates a YAML config into a ``torchrun`` command.

Usage::

    # Launch an experiment
    python launch.py configs/experiments/v6_co3d.yaml

    # Override parameters on the fly (highest priority)
    python launch.py configs/experiments/v6_co3d.yaml \\
        --override training.lr=2e-5 training.total_steps=5000

    # Dry-run: print resolved config and command without launching
    python launch.py configs/experiments/v6_co3d.yaml --dry-run

    # Override GPU count
    python launch.py configs/experiments/v6_co3d.yaml --num-gpus 4
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from train.config_loader import deep_merge, load_yaml, parse_overrides, yaml_to_cli_args


def run_with_tee(cmd: list, env: dict, log_path: str) -> int:
    """Run *cmd*, teeing all output (stdout + stderr) to both terminal and *log_path*.

    Uses ``os.read()`` on the pipe fd for real-time, unbuffered output so that
    progress bars and partial lines display correctly.

    Returns the process exit code.
    """
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            while True:
                data = os.read(proc.stdout.fileno(), 4096)
                if not data:
                    break
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
                log_file.write(data)
                log_file.flush()
        except KeyboardInterrupt:
            proc.terminate()
        proc.wait()
    return proc.returncode


def create_experiment_dir(config_path: str, cfg: dict) -> str:
    """Create an experiment directory under ``logs/`` with config and notes template.

    Directory layout::

        logs/{config_stem}_{timestamp}/
            config.yaml   — resolved config
            notes.md      — experiment notes template
            log.txt       — (created later by run_with_tee)

    Returns the experiment directory path.
    """
    config_stem = Path(config_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join("logs", f"{config_stem}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)

    # Save resolved config
    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

    # Create notes template
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(exp_dir, "notes.md"), "w") as f:
        f.write(f"# {config_stem}\n\n")
        f.write(f"- **日期**: {date_str}\n")
        f.write(f"- **配置**: {config_path}\n\n")
        f.write("## 实验目的\n\n\n")
        f.write("## 观察记录\n\n\n")
        f.write("## 结果\n\n\n")

    return exp_dir


def main():
    parser = argparse.ArgumentParser(
        description="Launch an experiment from a YAML config.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="Path to the experiment YAML config file")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Override parameters, format: section.key=value  (e.g. training.lr=1e-4)",
    )
    parser.add_argument("--num-gpus", type=int, default=None, help="Override number of GPUs")
    parser.add_argument("--num-nodes", type=int, default=None, help="Override number of nodes")
    parser.add_argument("--master-port", type=int, default=None, help="Override master port")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config and torchrun command without launching",
    )
    args = parser.parse_args()

    # 1. Load YAML (with inheritance)
    cfg = load_yaml(args.config)

    # 2. Apply CLI overrides
    if args.override:
        overrides = parse_overrides(args.override)
        cfg = deep_merge(cfg, overrides)

    # 3. Determine distributed parameters
    dist_cfg = cfg.get("distributed", {})
    num_gpus = args.num_gpus or dist_cfg.get("num_gpus", 8)
    num_nodes = args.num_nodes or dist_cfg.get("num_nodes", 1)
    master_port = args.master_port or dist_cfg.get("master_port", 29500)

    # 4. Convert model / data / training sections to CLI args
    cli_args = yaml_to_cli_args(cfg)

    # 5. Assemble torchrun command
    cmd = [
        "torchrun",
        f"--nproc_per_node={num_gpus}",
        f"--nnodes={num_nodes}",
        f"--master_port={master_port}",
        "train/pretrain_unified_navit.py",
    ] + cli_args

    # 6. Set up environment variables
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", os.getcwd())

    meta = cfg.get("meta", {})
    if meta.get("tags"):
        env["WANDB_TAGS"] = ",".join(meta["tags"])

    # Pass loss config to training script via environment variable
    loss_config = cfg.get("loss")
    if loss_config:
        env["LOSS_CONFIG"] = json.dumps(loss_config)

    # Pass bench config (nested list of tasks) the same way; HfArgumentParser
    # cannot round-trip List[Dict] via CLI flags.
    bench_config = cfg.get("bench")
    if bench_config:
        env["BENCH_CONFIG"] = json.dumps(bench_config)

    # Pass fixed debug-eval config via environment variable; this section is
    # intentionally kept out of the CLI dataclasses because it is only used by
    # the training script to build an auxiliary deterministic evaluation loader.
    debug_eval_config = cfg.get("debug_eval")
    if debug_eval_config:
        env["DEBUG_EVAL_CONFIG"] = json.dumps(debug_eval_config)

    # Generate wandb_name with timestamp if not overridden
    training_cfg = cfg.get("training", {})
    wandb_name = training_cfg.get("wandb_name")
    if wandb_name and "$(date" not in wandb_name:
        # Append timestamp to make wandb names unique
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_wandb_name = f"{wandb_name}-{timestamp}"
        # Replace --wandb_name in cli_args
        for i, arg in enumerate(cli_args):
            if arg == "--wandb_name" and i + 1 < len(cli_args):
                cli_args[i + 1] = final_wandb_name
                break

    if args.dry_run:
        print("=" * 60)
        print("Resolved config:")
        print("=" * 60)
        print(yaml.dump(cfg, allow_unicode=True, default_flow_style=False))
        print("=" * 60)
        print("Launch command:")
        print("=" * 60)
        print(" \\\n  ".join(cmd))
        print()
        if loss_config:
            print(f"LOSS_CONFIG={json.dumps(loss_config, indent=2)}")
        if bench_config:
            print(f"BENCH_CONFIG={json.dumps(bench_config, indent=2)}")
        if debug_eval_config:
            print(f"DEBUG_EVAL_CONFIG={json.dumps(debug_eval_config, indent=2)}")
        return

    # 7. Create experiment directory with config and notes
    exp_dir = create_experiment_dir(args.config, cfg)
    log_path = os.path.join(exp_dir, "log.txt")

    print(f"Experiment dir: {exp_dir}")
    print(f"Launching: {' '.join(cmd[:5])} ...")

    exit_code = run_with_tee(cmd, env, log_path)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
