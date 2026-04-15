"""External benchmark hook — drives Spatial-Consistency-Bench from training.

Call sites (rank0 only):

* :func:`populate_ckpt_for_bench` — after ``FSDPCheckpoint.fsdp_save_ckpt`` so
  the ckpt dir becomes self-contained for the bench CLI.
* :func:`run_external_benchmarks` — spawns ``run_benchmark.py`` once per
  configured benchmark, collects the results JSONs and returns a flat
  ``{wandb_key: float}`` dict.
* :func:`maybe_resume_missing_bench` — invoked once before the main training
  loop. Finds the newest ckpt lacking ``.bench_done`` and re-runs bench on it.

Config is passed in via the ``BENCH_CONFIG`` env var (JSON-encoded, see
``launch.py``). Missing / disabled config is treated as a no-op.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

BENCH_DONE_MARKER = ".bench_done"

# Files copied from base model so a ckpt dir can be loaded by the bench CLI
# without ``--base_model_path``. ``model.safetensors.index.json`` is
# intentionally excluded: the base model is sharded but training writes a
# single-file safetensors, and an orphan index would confuse the loader.
_BENCH_REQUIRED_FILES = (
    "config.json",
    "llm_config.json",
    "vit_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "ae.safetensors",
)


def load_bench_config() -> dict | None:
    raw = os.environ.get("BENCH_CONFIG")
    if not raw:
        return None
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not cfg.get("enabled"):
        return None
    return cfg


def populate_ckpt_for_bench(ckpt_dir: str, base_model_path: str, logger=None) -> int:
    """Symlink base-model config/tokenizer/VAE into ``ckpt_dir``.

    Idempotent: skips names that already exist. Returns the number of new
    symlinks created.
    """
    ckpt_dir = os.path.abspath(ckpt_dir)
    base_model_path = os.path.abspath(base_model_path)
    if not os.path.isdir(ckpt_dir):
        return 0

    created = 0
    for name in _BENCH_REQUIRED_FILES:
        src = os.path.join(base_model_path, name)
        dst = os.path.join(ckpt_dir, name)
        if os.path.lexists(dst):
            continue
        if not os.path.exists(src):
            if logger is not None:
                logger.warning(f"[bench] base-model file missing, skipped: {src}")
            continue
        try:
            os.symlink(src, dst)
            created += 1
        except OSError as e:
            if logger is not None:
                logger.warning(f"[bench] failed to symlink {src} -> {dst}: {e}")
    if logger is not None and created > 0:
        logger.info(f"[bench] populated {ckpt_dir} with {created} symlinks")
    return created


def _flatten_metrics(prefix: str, node: Any, out: dict[str, float]) -> None:
    """Recursively flatten a nested mapping of numeric leaves into ``out``.

    Non-numeric leaves (lists, strings, bools, None) are skipped. Keys are
    joined with ``/`` so wandb UI groups them naturally.
    """
    if isinstance(node, dict):
        for k, v in node.items():
            _flatten_metrics(f"{prefix}/{k}" if prefix else str(k), v, out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out[prefix] = float(node)


def _parse_bench_result(
    result_path: str, benchmark_name: str
) -> tuple[dict[str, float], list[float]]:
    """Read one ``<benchmark>.json`` and flatten its task metrics.

    Returns (flat metrics, list of per-task scores for macro mean).
    """
    flat: dict[str, float] = {}
    task_scores: list[float] = []
    try:
        with open(result_path) as f:
            summary = json.load(f)
    except (OSError, json.JSONDecodeError):
        return flat, task_scores

    for task_name, task_entry in (summary.get("tasks") or {}).items():
        if not isinstance(task_entry, dict):
            continue
        score = task_entry.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            flat[f"bench/{benchmark_name}/{task_name}/score"] = float(score)
            task_scores.append(float(score))
        _flatten_metrics(
            f"bench/{benchmark_name}/{task_name}/metrics",
            task_entry.get("metrics") or {},
            flat,
        )
    return flat, task_scores


def _experiment_tag(step: int) -> str:
    return f"step_{step:07d}"


def _outputs_dir(results_root: str) -> str:
    return os.path.join(os.path.abspath(results_root), "outputs")


def _results_dir(results_root: str) -> str:
    return os.path.join(os.path.abspath(results_root), "results")


def _build_cmd(bench_cfg: dict, ckpt_dir: str, step: int, task: dict) -> list[str]:
    repo = bench_cfg["repo_path"]
    results_root = bench_cfg["_results_root"]
    outputs_dir = _outputs_dir(results_root)
    results_dir = _results_dir(results_root)
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    cmd = [
        "python",
        os.path.join(repo, "run_benchmark.py"),
        "--model", ckpt_dir,
        "--engine", "bagel",
        "--model-config", bench_cfg.get("model_config", "config/model/bagel_easi.yaml"),
        "--tasks", task["yaml"],
        "--benchmark-filter", task["name"],
        "--outputs-dir", outputs_dir,
        "--results-dir", results_dir,
        "--experiment-tag", _experiment_tag(step),
    ]
    extra = bench_cfg.get("extra_args")
    if extra:
        cmd.extend(extra.split())
    return cmd


def _results_json_path(bench_cfg: dict, step: int, ckpt_dir: str, benchmark: str) -> str:
    """``<results_root>/results/<model>/step_<step>/<benchmark>.json``."""
    model_name = os.path.basename(os.path.normpath(ckpt_dir))
    return os.path.join(
        _results_dir(bench_cfg["_results_root"]),
        model_name, _experiment_tag(step), f"{benchmark}.json",
    )


def run_external_benchmarks(
    ckpt_dir: str,
    step: int,
    bench_cfg: dict,
    results_root: str,
    logger=None,
) -> dict[str, float]:
    """Spawn bench CLI once per configured benchmark. rank0 only. Never raises."""
    tasks = bench_cfg.get("tasks") or []
    if not tasks:
        if logger is not None:
            logger.warning("[bench] no tasks configured, skipping")
        return {}

    # Thread results_root through the helpers.
    bench_cfg = dict(bench_cfg)
    bench_cfg["_results_root"] = results_root

    repo = bench_cfg.get("repo_path")
    timeout = int(bench_cfg.get("timeout_sec", 3600))

    flat: dict[str, float] = {}
    all_task_scores: list[float] = []
    per_bench_scores: dict[str, list[float]] = {}

    for task in tasks:
        name = task.get("name")
        if not name or not task.get("yaml"):
            if logger is not None:
                logger.warning(f"[bench] malformed task entry, skipping: {task}")
            continue

        cmd = _build_cmd(bench_cfg, ckpt_dir, step, task)
        if logger is not None:
            logger.info(f"[bench] running {name}: {' '.join(cmd)}")
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=repo,
                timeout=timeout,
                check=False,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            if logger is not None:
                logger.warning(f"[bench] {name} timed out after {timeout}s")
            continue
        except Exception as e:
            if logger is not None:
                logger.warning(f"[bench] {name} failed to spawn: {e}")
            continue
        dt = time.time() - t0
        if proc.returncode != 0 and logger is not None:
            tail = (proc.stdout or "")[-2000:] + "\n" + (proc.stderr or "")[-2000:]
            logger.warning(
                f"[bench] {name} returned code={proc.returncode} after {dt:.1f}s\n{tail}"
            )

        result_json = _results_json_path(bench_cfg, step, ckpt_dir, name)
        if not os.path.exists(result_json):
            if logger is not None:
                logger.warning(f"[bench] {name} produced no results at {result_json}")
            continue

        bench_flat, bench_task_scores = _parse_bench_result(result_json, name)
        flat.update(bench_flat)
        if bench_task_scores:
            per_bench_scores[name] = bench_task_scores
            all_task_scores.extend(bench_task_scores)
        if logger is not None:
            logger.info(
                f"[bench] {name} done in {dt:.1f}s, {len(bench_flat)} metrics, "
                f"{len(bench_task_scores)} task scores"
            )

    # Macro aggregates
    for bench_name, scores in per_bench_scores.items():
        flat[f"bench/{bench_name}/_macro/score_mean"] = sum(scores) / len(scores)
    if all_task_scores:
        flat["bench/_macro/score_mean"] = sum(all_task_scores) / len(all_task_scores)

    return flat


def write_bench_marker(ckpt_dir: str, step: int, flat_metrics: dict[str, float]) -> None:
    """Write ``.bench_done`` so resume logic knows not to re-run."""
    marker = os.path.join(ckpt_dir, BENCH_DONE_MARKER)
    payload = {
        "step": step,
        "timestamp": time.time(),
        "metrics": {k: v for k, v in flat_metrics.items() if k.endswith("/score")
                    or "_macro" in k},
    }
    try:
        with open(marker, "w") as f:
            json.dump(payload, f, indent=2)
    except OSError:
        pass


def _find_latest_missing_ckpt(checkpoint_dir: str) -> tuple[str, int] | None:
    """Return (path, step) of the newest step-numbered ckpt lacking marker."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if not child.is_dir() or not child.name.isdigit():
            continue
        if not (child / "model.safetensors").exists():
            continue
        if (child / BENCH_DONE_MARKER).exists():
            continue
        candidates.append((int(child.name), child))
    if not candidates:
        return None
    step, path = max(candidates, key=lambda x: x[0])
    return str(path), step


def maybe_resume_missing_bench(
    checkpoint_dir: str,
    results_root: str,
    bench_cfg: dict,
    logger=None,
) -> dict[str, float] | None:
    """Scan ``checkpoint_dir`` for the newest ckpt missing a bench marker and run once.

    Returns the flat metrics dict (for caller to ``wandb.log`` at that step), or
    ``None`` when nothing to do.
    """
    if not bench_cfg.get("resume_missing", True):
        return None
    found = _find_latest_missing_ckpt(checkpoint_dir)
    if found is None:
        if logger is not None:
            logger.info("[bench] resume scan: no ckpts need bench catch-up")
        return None
    ckpt_path, step = found
    if logger is not None:
        logger.info(f"[bench] resume scan: catching up bench for {ckpt_path} (step={step})")
    populate_ckpt_for_bench(ckpt_path, bench_cfg["base_model_path"], logger=logger)
    flat = run_external_benchmarks(ckpt_path, step, bench_cfg, results_root, logger=logger)
    if flat:
        write_bench_marker(ckpt_path, step, flat)
    return {"step": step, "metrics": flat}
