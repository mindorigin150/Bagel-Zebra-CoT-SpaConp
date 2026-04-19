#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib
import numpy as np
from PIL import Image
from tqdm import tqdm
from matplotlib import colors as mcolors
from matplotlib import rcParams

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# path to root of CO3D
DEFAULT_SOURCE_ROOT = Path("/data1/interleaved-umm/original")
DEFAULT_OUTPUT_ROOT = Path("experiments/probe/datasets/co3d")
NUM_SELECTED_FRAMES = 8
TARGET_INTERVAL_DEG = 45.0
TARGET_TOTAL_SPAN_DEG = TARGET_INTERVAL_DEG * (NUM_SELECTED_FRAMES - 1)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
DEPTH_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".exr", ".npy"}
FRAME_NAME_RE = re.compile(r"(\d+)")
MASK_NOISE_FLOOR = 32


@dataclass
class SequenceCandidate:
    category: str
    sequence_name: str
    source_name: str
    quality_score: float
    available_frame_count: int
    total_span_deg: float
    max_slot_error_deg: float
    rmse_slot_error_deg: float
    sweep_deg: float
    monotonicity: float
    trajectory_metrics: dict[str, float]
    selection_score: tuple[float, ...]
    selected_frames: list[dict[str, Any]]
    selected_frame_numbers: list[int]
    selected_frame_names: list[str]
    disk_frame_map: dict[str, dict[str, Any]]
    frame_annotation_available: bool
    sequence_annotation_available: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build probe dataset subsets.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Source dataset root: /data1/interleaved-umm/original",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root for the co3d-style dataset layout",
    )
    parser.add_argument("--per-category", type=int, default=100, help="Sequences per category")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split assignment")
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category subset. Defaults to all categories under source root.",
    )
    parser.add_argument(
        "--min-step",
        type=float,
        default=30.0,
        help="Minimum adjacent angular interval in degrees.",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=60.0,
        help="Maximum adjacent angular interval in degrees.",
    )
    parser.add_argument(
        "--min-total-span",
        type=float,
        default=280.0,
        help="Minimum total angular span across the selected 8 frames.",
    )
    parser.add_argument(
        "--max-slot-error",
        type=float,
        default=18.0,
        help="Maximum allowed deviation from the ideal 45-degree slots.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove the output root before rebuilding.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def frame_number_from_name(name: str) -> int:
    match = FRAME_NAME_RE.search(name)
    if not match:
        raise ValueError(f"Unable to extract frame number from {name}")
    return int(match.group(1))


def stem_sort_key(stem: str) -> tuple[int, str]:
    return frame_number_from_name(stem), stem


def is_sequence_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "images").is_dir()
        and (path / "masks").is_dir()
        and (path / "depth").is_dir()
    )


def ensure_clean_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"{output_root} already exists. Use --overwrite to rebuild.")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


def resolve_dataset_root(output_root: Path) -> Path:
    resolved = output_root.resolve()
    if resolved.name == "co3d":
        return resolved
    return resolved / "co3d"


def iter_media_files(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    items: dict[str, Path] = {}
    if not directory.is_dir():
        return items
    for file_path in directory.iterdir():
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in suffixes:
            continue
        items[file_path.stem] = file_path
    return items


def build_disk_frame_map(sequence_dir: Path) -> dict[str, dict[str, Any]]:
    image_map = iter_media_files(sequence_dir / "images", IMAGE_SUFFIXES)
    mask_map = iter_media_files(sequence_dir / "masks", IMAGE_SUFFIXES)
    depth_map = iter_media_files(sequence_dir / "depth", DEPTH_SUFFIXES)
    common_stems = sorted(set(image_map) & set(mask_map) & set(depth_map), key=stem_sort_key)

    disk_frame_map: dict[str, dict[str, Any]] = {}
    for stem in common_stems:
        disk_frame_map[stem] = {
            "frame_name": stem,
            "frame_number": frame_number_from_name(stem),
            "image_path": image_map[stem],
            "mask_path": mask_map[stem],
            "depth_path": depth_map[stem],
        }
    return disk_frame_map


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_category_annotations(
    category_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    frame_annotations_path = category_dir / "frame_annotations.json"
    sequence_annotations_path = category_dir / "sequence_annotations.json"

    frame_annotations: list[dict[str, Any]] = []
    sequence_annotations: list[dict[str, Any]] = []
    frames_by_sequence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sequence_by_name: dict[str, dict[str, Any]] = {}

    if frame_annotations_path.is_file():
        frame_annotations = load_json(frame_annotations_path)
        for item in frame_annotations:
            frames_by_sequence[item["sequence_name"]].append(item)

    if sequence_annotations_path.is_file():
        sequence_annotations = load_json(sequence_annotations_path)
        for item in sequence_annotations:
            sequence_by_name[item["sequence_name"]] = item

    return frame_annotations, frames_by_sequence, sequence_annotations, sequence_by_name


def get_camera_center(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    return -R.T @ T


def estimate_ground_normal_pca(R_list: list[np.ndarray], T_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    centers = []
    up_vectors = []
    for R, T in zip(R_list, T_list):
        centers.append(get_camera_center(R, T))
        up_vectors.append(-R[1, :])

    centers_arr = np.asarray(centers, dtype=float)
    up_arr = np.asarray(up_vectors, dtype=float)
    mean_center = centers_arr.mean(axis=0)
    centered = centers_arr - mean_center

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    avg_up = up_arr.mean(axis=0)
    if float(np.dot(normal, avg_up)) > 0.0:
        normal = -normal
    return normal, mean_center


def get_sequence_geometry_pca(seq_data: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    R_list = [item["R"] for item in seq_data]
    T_list = [item["T"] for item in seq_data]
    normal, mean_center = estimate_ground_normal_pca(R_list, T_list)
    normal = normal / np.linalg.norm(normal)

    arbitrary = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = arbitrary - np.dot(arbitrary, normal) * normal
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    v = v / np.linalg.norm(v)
    basis = np.stack([u, v, normal], axis=0)
    return mean_center, basis


def calculate_jitter_score(coords: np.ndarray) -> float:
    if len(coords) < 3:
        return 0.0
    vecs = np.diff(coords, axis=0)
    norms = np.linalg.norm(vecs, axis=1)
    valid_mask = norms > 1e-6
    if int(valid_mask.sum()) < 2:
        return 0.0
    vecs = vecs[valid_mask]
    norms = norms[valid_mask]
    vecs_normalized = vecs / norms[:, None]
    dot_products = np.sum(vecs_normalized[:-1] * vecs_normalized[1:], axis=1)
    bad_turns = int(np.sum(dot_products < 0.8))
    return bad_turns / max(len(dot_products), 1)


def calculate_trajectory_metrics(projected_coords: np.ndarray, angles_deg_unwrapped: np.ndarray) -> dict[str, float]:
    sweep_deg = float(angles_deg_unwrapped.max() - angles_deg_unwrapped.min())
    diffs = np.diff(angles_deg_unwrapped)
    valid_diffs = diffs[np.abs(diffs) > 0.5]
    if len(valid_diffs) == 0:
        monotonicity = 0.0
    else:
        monotonicity = float(
            max(np.sum(valid_diffs > 0), np.sum(valid_diffs < 0)) / len(valid_diffs)
        )

    axis_ratio = 999.0
    if len(projected_coords) >= 3:
        centered = projected_coords - projected_coords.mean(axis=0)
        cov = np.cov(centered.T)
        eigenvalues, _ = np.linalg.eig(cov)
        eigenvalues = np.sort(np.real(eigenvalues))[::-1]
        if eigenvalues[1] >= 1e-6:
            axis_ratio = float(np.sqrt(eigenvalues[0]) / np.sqrt(eigenvalues[1]))

    radii = np.linalg.norm(projected_coords, axis=1)
    mean_radius = float(np.mean(radii))
    r_min = float(np.percentile(radii, 5))
    r_max = float(np.percentile(radii, 95))
    radius_ratio = r_min / (r_max + 1e-6)
    radius_cv = float(np.std(radii) / (mean_radius + 1e-6))
    n_sample = max(5, int(len(radii) * 0.1))
    radius_drift = float(
        abs(np.mean(radii[:n_sample]) - np.mean(radii[-n_sample:])) / (mean_radius + 1e-6)
    )
    steps = np.linalg.norm(np.diff(projected_coords, axis=0), axis=1)
    jump_factor = float(np.max(steps) / (np.median(steps) + 1e-6)) if len(steps) else 0.0
    sweep_rad = math.radians(max(sweep_deg, 0.0))
    ideal_path_length = sweep_rad * mean_radius
    total_path_length = float(np.sum(steps))
    sinuosity = (
        total_path_length / (ideal_path_length + 1e-3)
        if ideal_path_length > 1e-3
        else 999.0
    )

    return {
        "sweep_deg": sweep_deg,
        "monotonicity": monotonicity,
        "axis_ratio": float(axis_ratio),
        "radius_ratio": float(radius_ratio),
        "radius_cv": float(radius_cv),
        "radius_drift": float(radius_drift),
        "jump_factor": float(jump_factor),
        "sinuosity": float(sinuosity),
        "jitter_score": float(calculate_jitter_score(projected_coords)),
        "mean_radius": mean_radius,
    }


def build_annotation_frames(
    sequence_name: str,
    disk_frame_map: dict[str, dict[str, Any]],
    frame_annotations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    frames = []
    for item in frame_annotations:
        frame_name = f"frame{int(item['frame_number']):06d}"
        disk_info = disk_frame_map.get(frame_name)
        if not disk_info:
            continue
        viewpoint = item.get("viewpoint")
        if not viewpoint:
            continue
        frames.append(
            {
                "sequence_name": sequence_name,
                "frame_name": frame_name,
                "frame_number": int(item["frame_number"]),
                "image_path": disk_info["image_path"],
                "mask_path": disk_info["mask_path"],
                "depth_path": disk_info["depth_path"],
                "R": np.asarray(viewpoint["R"], dtype=float),
                "T": np.asarray(viewpoint["T"], dtype=float),
            }
        )
    return sorted(frames, key=lambda item: item["frame_number"])


def build_camera_pose_frames(
    sequence_name: str,
    sequence_dir: Path,
    disk_frame_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    camera_pose_path = sequence_dir / "camera_poses.npz"
    if not camera_pose_path.is_file():
        return []

    payload = np.load(camera_pose_path, allow_pickle=True)
    extrinsics = payload["extrinsics"]
    filenames = payload["filenames"]
    frames = []
    for idx, filename in enumerate(filenames):
        frame_name = Path(str(filename)).stem
        disk_info = disk_frame_map.get(frame_name)
        if not disk_info:
            continue
        extrinsic = np.asarray(extrinsics[idx], dtype=float)
        frames.append(
            {
                "sequence_name": sequence_name,
                "frame_name": frame_name,
                "frame_number": disk_info["frame_number"],
                "image_path": disk_info["image_path"],
                "mask_path": disk_info["mask_path"],
                "depth_path": disk_info["depth_path"],
                "R": extrinsic[:, :3],
                "T": extrinsic[:, 3],
            }
        )
    return sorted(frames, key=lambda item: item["frame_number"])


def choose_chain_for_signed_angles(
    frames: list[dict[str, Any]],
    signed_angles_raw: np.ndarray,
    min_step: float,
    max_step: float,
    min_total_span: float,
) -> dict[str, Any] | None:
    if len(frames) < NUM_SELECTED_FRAMES:
        return None

    angles_for_search = np.maximum.accumulate(signed_angles_raw)
    best_result: dict[str, Any] | None = None

    for start_idx in range(len(frames) - NUM_SELECTED_FRAMES + 1):
        if angles_for_search[-1] - angles_for_search[start_idx] < min_total_span:
            continue

        chosen_indices = [start_idx]
        prev_idx = start_idx
        prev_angle = angles_for_search[start_idx]
        slot_errors_search: list[float] = []
        valid = True

        for slot_idx in range(1, NUM_SELECTED_FRAMES):
            target_angle = angles_for_search[start_idx] + TARGET_INTERVAL_DEG * slot_idx
            lower_angle = prev_angle + min_step
            upper_angle = prev_angle + max_step
            left = max(prev_idx + 1, int(np.searchsorted(angles_for_search, lower_angle, side="left")))
            right = int(np.searchsorted(angles_for_search, upper_angle, side="right")) - 1
            if left > right:
                valid = False
                break

            target_pos = int(np.searchsorted(angles_for_search, target_angle, side="left"))
            candidate_indices = {left, right}
            for probe in range(target_pos - 2, target_pos + 3):
                if left <= probe <= right:
                    candidate_indices.add(probe)

            best_idx = min(
                candidate_indices,
                key=lambda idx: (
                    abs(angles_for_search[idx] - target_angle),
                    abs((angles_for_search[idx] - prev_angle) - TARGET_INTERVAL_DEG),
                    idx,
                ),
            )
            chosen_indices.append(best_idx)
            slot_errors_search.append(abs(angles_for_search[best_idx] - target_angle))
            prev_idx = best_idx
            prev_angle = angles_for_search[best_idx]

        if not valid:
            continue

        relative_angles_raw = signed_angles_raw[chosen_indices] - signed_angles_raw[start_idx]
        step_angles_raw = np.diff(relative_angles_raw)
        if np.any(step_angles_raw < min_step) or np.any(step_angles_raw > max_step):
            continue

        slot_targets = np.arange(NUM_SELECTED_FRAMES, dtype=float) * TARGET_INTERVAL_DEG
        slot_errors_raw = np.abs(relative_angles_raw - slot_targets)
        max_slot_error = float(np.max(slot_errors_raw))
        rmse_slot_error = float(np.sqrt(np.mean(np.square(slot_errors_raw))))
        total_span = float(relative_angles_raw[-1])

        result = {
            "chosen_indices": chosen_indices,
            "relative_angles_raw": relative_angles_raw,
            "step_angles_raw": step_angles_raw,
            "slot_errors_raw": slot_errors_raw,
            "slot_errors_search": slot_errors_search,
            "max_slot_error_deg": max_slot_error,
            "rmse_slot_error_deg": rmse_slot_error,
            "total_span_deg": total_span,
            "score_tuple": (
                max_slot_error,
                rmse_slot_error,
                abs(total_span - TARGET_TOTAL_SPAN_DEG),
                float(np.max(slot_errors_search) if slot_errors_search else 0.0),
                frames[start_idx]["frame_number"],
            ),
        }
        if best_result is None or result["score_tuple"] < best_result["score_tuple"]:
            best_result = result

    return best_result


def select_best_frame_chain(
    frames: list[dict[str, Any]],
    min_step: float,
    max_step: float,
    min_total_span: float,
    max_slot_error: float,
) -> dict[str, Any] | None:
    if len(frames) < NUM_SELECTED_FRAMES:
        return None

    mean_center, basis = get_sequence_geometry_pca(frames)
    centers = np.asarray([get_camera_center(item["R"], item["T"]) for item in frames], dtype=float)
    projected = (centers - mean_center) @ basis.T
    projected_plane = projected[:, :2]
    raw_angles = np.degrees(np.unwrap(np.arctan2(projected_plane[:, 1], projected_plane[:, 0])))
    trajectory_metrics = calculate_trajectory_metrics(projected_plane, raw_angles)

    best_result: dict[str, Any] | None = None
    for sign in (1.0, -1.0):
        signed_angles = raw_angles * sign
        result = choose_chain_for_signed_angles(
            frames=frames,
            signed_angles_raw=signed_angles,
            min_step=min_step,
            max_step=max_step,
            min_total_span=min_total_span,
        )
        if result is None:
            continue
        if best_result is None or result["score_tuple"] < best_result["score_tuple"]:
            best_result = {
                **result,
                "sign": sign,
                "projected_angles_raw": raw_angles,
                "projected_angles_signed": signed_angles,
                "trajectory_metrics": trajectory_metrics,
            }

    if not best_result:
        return None
    if best_result["max_slot_error_deg"] > max_slot_error:
        return None
    return best_result


def build_candidate(
    category: str,
    sequence_name: str,
    source_name: str,
    frames: list[dict[str, Any]],
    disk_frame_map: dict[str, dict[str, Any]],
    quality_score: float,
    frame_annotation_available: bool,
    sequence_annotation_available: bool,
    min_step: float,
    max_step: float,
    min_total_span: float,
    max_slot_error: float,
) -> SequenceCandidate | None:
    selection = select_best_frame_chain(
        frames=frames,
        min_step=min_step,
        max_step=max_step,
        min_total_span=min_total_span,
        max_slot_error=max_slot_error,
    )
    if selection is None:
        return None

    chosen_indices = selection["chosen_indices"]
    relative_angles_raw = selection["relative_angles_raw"]
    step_angles_raw = selection["step_angles_raw"]
    slot_errors_raw = selection["slot_errors_raw"]
    trajectory_metrics = selection["trajectory_metrics"]

    selected_frames: list[dict[str, Any]] = []
    selected_frame_numbers: list[int] = []
    selected_frame_names: list[str] = []
    for slot_idx, frame_idx in enumerate(chosen_indices):
        frame = frames[frame_idx]
        selected_frame_numbers.append(frame["frame_number"])
        selected_frame_names.append(frame["frame_name"])
        selected_frames.append(
            {
                "slot_index": slot_idx,
                "frame_number": frame["frame_number"],
                "frame_name": frame["frame_name"],
                "relative_yaw_deg": round(float(relative_angles_raw[slot_idx]), 6),
                "target_yaw_deg": round(float(TARGET_INTERVAL_DEG * slot_idx), 6),
                "target_error_deg": round(float(slot_errors_raw[slot_idx]), 6),
                "step_from_previous_deg": None
                if slot_idx == 0
                else round(float(step_angles_raw[slot_idx - 1]), 6),
            }
        )

    return SequenceCandidate(
        category=category,
        sequence_name=sequence_name,
        source_name=source_name,
        quality_score=quality_score,
        available_frame_count=len(frames),
        total_span_deg=round(float(selection["total_span_deg"]), 6),
        max_slot_error_deg=round(float(selection["max_slot_error_deg"]), 6),
        rmse_slot_error_deg=round(float(selection["rmse_slot_error_deg"]), 6),
        sweep_deg=round(float(trajectory_metrics["sweep_deg"]), 6),
        monotonicity=round(float(trajectory_metrics["monotonicity"]), 6),
        trajectory_metrics={k: round(float(v), 6) for k, v in trajectory_metrics.items()},
        selection_score=(
            0.0 if source_name == "frame_annotations" else 1.0,
            float(selection["max_slot_error_deg"]),
            float(selection["rmse_slot_error_deg"]),
            abs(float(selection["total_span_deg"]) - TARGET_TOTAL_SPAN_DEG),
            -float(quality_score),
            -float(len(frames)),
            float(trajectory_metrics["jitter_score"]),
        ),
        selected_frames=selected_frames,
        selected_frame_numbers=selected_frame_numbers,
        selected_frame_names=selected_frame_names,
        disk_frame_map=disk_frame_map,
        frame_annotation_available=frame_annotation_available,
        sequence_annotation_available=sequence_annotation_available,
    )


def evaluate_sequence(
    category: str,
    sequence_dir: Path,
    disk_frame_map: dict[str, dict[str, Any]],
    frame_annotations_by_sequence: dict[str, list[dict[str, Any]]],
    sequence_annotation_by_name: dict[str, dict[str, Any]],
    min_step: float,
    max_step: float,
    min_total_span: float,
    max_slot_error: float,
) -> tuple[SequenceCandidate | None, str]:
    sequence_name = sequence_dir.name
    if len(disk_frame_map) < NUM_SELECTED_FRAMES:
        return None, "too_few_common_frames"

    frame_annotation_items = frame_annotations_by_sequence.get(sequence_name, [])
    sequence_annotation = sequence_annotation_by_name.get(sequence_name)
    quality_score = (
        float(sequence_annotation.get("viewpoint_quality_score", 0.0))
        if sequence_annotation
        else 0.0
    )

    annotation_frames = build_annotation_frames(sequence_name, disk_frame_map, frame_annotation_items)
    if annotation_frames:
        candidate = build_candidate(
            category=category,
            sequence_name=sequence_name,
            source_name="frame_annotations",
            frames=annotation_frames,
            disk_frame_map=disk_frame_map,
            quality_score=quality_score,
            frame_annotation_available=True,
            sequence_annotation_available=sequence_annotation is not None,
            min_step=min_step,
            max_step=max_step,
            min_total_span=min_total_span,
            max_slot_error=max_slot_error,
        )
        if candidate:
            return candidate, "frame_annotations"

    camera_pose_frames = build_camera_pose_frames(sequence_name, sequence_dir, disk_frame_map)
    if camera_pose_frames:
        candidate = build_candidate(
            category=category,
            sequence_name=sequence_name,
            source_name="camera_poses",
            frames=camera_pose_frames,
            disk_frame_map=disk_frame_map,
            quality_score=quality_score,
            frame_annotation_available=bool(frame_annotation_items),
            sequence_annotation_available=sequence_annotation is not None,
            min_step=min_step,
            max_step=max_step,
            min_total_span=min_total_span,
            max_slot_error=max_slot_error,
        )
        if candidate:
            return candidate, "camera_poses"

    if frame_annotation_items:
        return None, "no_valid_chain"
    if (sequence_dir / "camera_poses.npz").is_file():
        return None, "camera_poses_only_no_valid_chain"
    return None, "no_camera_source"


def split_counts(n_items: int) -> dict[str, int]:
    if n_items <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if n_items == 1:
        return {"train": 1, "val": 0, "test": 0}
    if n_items == 2:
        return {"train": 1, "val": 1, "test": 0}
    if n_items < 10:
        return {"train": n_items - 2, "val": 1, "test": 1}

    raw_counts = {
        "train": n_items * 0.8,
        "val": n_items * 0.1,
        "test": n_items * 0.1,
    }
    counts = {split: int(math.floor(value)) for split, value in raw_counts.items()}
    remainder = n_items - sum(counts.values())
    order = sorted(raw_counts, key=lambda split: (raw_counts[split] - counts[split], split), reverse=True)
    for split in order[:remainder]:
        counts[split] += 1
    return counts


def assign_splits(sequence_names: list[str], seed: int, category: str) -> dict[str, list[str]]:
    shuffled = list(sequence_names)
    rng = random.Random(f"{seed}:{category}")
    rng.shuffle(shuffled)
    counts = split_counts(len(shuffled))

    train_end = counts["train"]
    val_end = train_end + counts["val"]
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def plot_category_distribution(
    counts_by_category: dict[str, int],
    assets_dir: Path,
    stem: str,
    title_prefix: str,
) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    if not counts_by_category:
        return

    rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    sorted_items = sorted(counts_by_category.items(), key=lambda item: (-item[1], item[0]))
    categories = [item[0] for item in sorted_items]
    total_counts = [int(item[1]) for item in sorted_items]
    max_count = max(total_counts)

    bar_height = max(10, len(categories) * 0.28)
    fig, ax = plt.subplots(figsize=(12, bar_height))
    y = np.arange(len(categories))
    base_color = "#4C78A8"
    highlight_color = "#1F4E79"
    bar_colors = [highlight_color if idx < 5 else base_color for idx in range(len(categories))]
    bars = ax.barh(y, total_counts, color=bar_colors, edgecolor="none", height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(categories)
    ax.invert_yaxis()
    ax.set_xlabel("Sequence Count")
    ax.set_title(f"{title_prefix} Sequence Counts Per Category", pad=14, weight="bold")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.8, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max_count * 1.12)

    for bar, value in zip(bars, total_counts):
        ax.text(
            bar.get_width() + max_count * 0.01,
            bar.get_y() + bar.get_height() / 2.0,
            f"{value}",
            va="center",
            ha="left",
            fontsize=9,
            color="#303030",
        )

    fig.tight_layout()
    fig.savefig(assets_dir / f"{stem}_bar.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    palette = []
    for cmap_name in ("tab20", "tab20b", "tab20c"):
        cmap = plt.get_cmap(cmap_name)
        palette.extend([mcolors.to_hex(cmap(i)) for i in range(cmap.N)])
    colors = palette[: len(categories)]

    total = sum(total_counts)
    legend_labels = [
        f"{category}  {value} ({value / total * 100:.1f}%)"
        for category, value in zip(categories, total_counts)
    ]
    fig, ax = plt.subplots(figsize=(18, 11))
    wedges, _ = ax.pie(
        total_counts,
        labels=None,
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 0.8},
    )
    ax.text(
        0,
        0,
        f"{title_prefix}\n{len(categories)} categories\n{total} sequences",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        linespacing=1.4,
        color="#202020",
    )
    ax.set_title(f"{title_prefix} Category Distribution", pad=18, weight="bold")
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        ncol=2,
        handlelength=1.2,
        handletextpad=0.6,
        columnspacing=1.2,
        borderaxespad=0.0,
        labelspacing=0.8,
    )
    fig.tight_layout()
    fig.savefig(assets_dir / f"{stem}_pie.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_original_category_stats_payload(source_root: Path, categories: list[str]) -> dict[str, Any]:
    categories_payload: dict[str, dict[str, int]] = {}
    total_sequences = 0
    for category in categories:
        category_dir = source_root / category
        if not category_dir.is_dir():
            continue
        sequence_count = len(scan_category_sequences(category_dir))
        categories_payload[category] = {
            "sequences_on_disk": sequence_count,
        }
        total_sequences += sequence_count

    return {
        "created_at_utc": utc_now(),
        "source_root": str(source_root),
        "summary": {
            "num_categories": len(categories_payload),
            "total_sequences_on_disk": total_sequences,
        },
        "categories": categories_payload,
    }


def count_selected_sequences_for_category(split_category_root: Path) -> int:
    if not split_category_root.is_dir():
        return 0
    return sum(1 for path in split_category_root.iterdir() if is_sequence_dir(path))


def build_selected_category_stats_payload(
    dataset_root: Path,
    split_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    split_names = ("train", "val", "test")
    counts_by_category: dict[str, dict[str, Any]] = {}
    discovered_categories: set[str] = set()
    metadata_categories = (
        split_metadata.get("categories", {})
        if isinstance(split_metadata, dict)
        else {}
    )

    for split_name in split_names:
        split_root = dataset_root / split_name
        if not split_root.is_dir():
            continue
        for category_dir in split_root.iterdir():
            if not category_dir.is_dir():
                continue
            discovered_categories.add(category_dir.name)
            category_payload = counts_by_category.setdefault(
                category_dir.name,
                {
                    "selected_sequences": 0,
                    "splits": {name: 0 for name in split_names},
                },
            )
            count = count_selected_sequences_for_category(category_dir)
            category_payload["splits"][split_name] = count
            category_payload["selected_sequences"] += count

    discovered_categories.update(metadata_categories.keys())

    total_selected = 0
    total_valid = 0
    total_sequences_on_disk = 0
    for category in sorted(discovered_categories):
        category_payload = counts_by_category.setdefault(
            category,
            {
                "selected_sequences": 0,
                "splits": {name: 0 for name in split_names},
            },
        )
        metadata_payload = metadata_categories.get(category, {})
        if metadata_payload:
            if "total_sequences_on_disk" in metadata_payload:
                category_payload["total_sequences_on_disk"] = int(metadata_payload["total_sequences_on_disk"])
                total_sequences_on_disk += int(metadata_payload["total_sequences_on_disk"])
            if "valid_sequences" in metadata_payload:
                category_payload["valid_sequences"] = int(metadata_payload["valid_sequences"])
                total_valid += int(metadata_payload["valid_sequences"])
            if "shortfall" in metadata_payload:
                category_payload["shortfall"] = int(metadata_payload["shortfall"])
        total_selected += int(category_payload["selected_sequences"])

    summary: dict[str, Any] = {
        "num_categories": len(discovered_categories),
        "total_selected_sequences": total_selected,
    }
    if metadata_categories:
        summary["total_sequences_on_disk"] = total_sequences_on_disk
        summary["total_valid_sequences"] = total_valid

    return {
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "summary": summary,
        "categories": {
            category: counts_by_category[category]
            for category in sorted(discovered_categories)
        },
    }


def write_category_stats_artifacts(
    dataset_root: Path,
    original_stats: dict[str, Any],
    selected_stats: dict[str, Any],
) -> None:
    assets_dir = dataset_root / "assets"
    write_json(dataset_root / "original_category_stats.json", original_stats)
    write_json(dataset_root / "selected_category_stats.json", selected_stats)

    original_counts = {
        category: int(payload["sequences_on_disk"])
        for category, payload in original_stats["categories"].items()
    }
    selected_counts = {
        category: int(payload["selected_sequences"])
        for category, payload in selected_stats["categories"].items()
    }
    plot_category_distribution(
        counts_by_category=original_counts,
        assets_dir=assets_dir,
        stem="original_category_counts",
        title_prefix="Original Source",
    )
    plot_category_distribution(
        counts_by_category=selected_counts,
        assets_dir=assets_dir,
        stem="selected_category_counts",
        title_prefix="Selected Output",
    )


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def progress_enabled() -> bool:
    return sys.stderr.isatty()


def progress_bar(*args: Any, **kwargs: Any) -> tqdm:
    kwargs.setdefault("disable", not progress_enabled())
    kwargs.setdefault("dynamic_ncols", True)
    kwargs.setdefault("mininterval", 1.0)
    return tqdm(*args, **kwargs)


def progress_log(message: str) -> None:
    if progress_enabled():
        tqdm.write(message)
    else:
        print(message)


def write_split_annotations(
    split_root: Path,
    split_sequences: list[str],
    frame_annotations: list[dict[str, Any]],
    sequence_annotation_by_name: dict[str, dict[str, Any]],
    selected_candidates: dict[str, SequenceCandidate],
) -> None:
    selected_sequence_set = set(split_sequences)
    selected_frame_numbers = {
        seq_name: set(selected_candidates[seq_name].selected_frame_numbers)
        for seq_name in split_sequences
        if seq_name in selected_candidates
    }

    filtered_frame_annotations = [
        item
        for item in frame_annotations
        if item["sequence_name"] in selected_sequence_set
        and int(item["frame_number"]) in selected_frame_numbers.get(item["sequence_name"], set())
    ]
    filtered_sequence_annotations = [
        sequence_annotation_by_name[seq_name]
        for seq_name in split_sequences
        if seq_name in sequence_annotation_by_name
    ]

    write_json(split_root / "frame_annotations.json", filtered_frame_annotations)
    write_json(split_root / "sequence_annotations.json", filtered_sequence_annotations)


def write_selected_frames_json(candidate: SequenceCandidate, destination: Path) -> None:
    payload = {
        "category": candidate.category,
        "sequence_name": candidate.sequence_name,
        "camera_source": candidate.source_name,
        "available_frame_count": candidate.available_frame_count,
        "selected_frame_count": len(candidate.selected_frames),
        "quality_score": candidate.quality_score,
        "total_span_deg": candidate.total_span_deg,
        "target_interval_deg": TARGET_INTERVAL_DEG,
        "max_slot_error_deg": candidate.max_slot_error_deg,
        "rmse_slot_error_deg": candidate.rmse_slot_error_deg,
        "sweep_deg": candidate.sweep_deg,
        "monotonicity": candidate.monotonicity,
        "frame_annotations_available": candidate.frame_annotation_available,
        "sequence_annotations_available": candidate.sequence_annotation_available,
        "trajectory_metrics": candidate.trajectory_metrics,
        "selected_frames": candidate.selected_frames,
    }
    write_json(destination, payload)


def mask_background_to_black(src_image: Path, src_mask: Path, dst_image: Path) -> None:
    image = Image.open(src_image).convert("RGB")
    mask = Image.open(src_mask).convert("L")
    image_arr = np.asarray(image, dtype=np.uint8)
    mask_arr = np.asarray(mask, dtype=np.uint8)
    alpha = mask_arr.astype(np.float32) / 255.0
    alpha[mask_arr < MASK_NOISE_FLOOR] = 0.0
    result = np.round(image_arr.astype(np.float32) * alpha[..., None]).clip(0, 255).astype(np.uint8)
    dst_image.parent.mkdir(parents=True, exist_ok=True)
    output = Image.fromarray(result)
    suffix = dst_image.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        output.save(dst_image, quality=100, subsampling=0, optimize=True)
    else:
        output.save(dst_image)


def copy_sequence_outputs(
    source_sequence_dir: Path,
    candidate: SequenceCandidate,
    sequence_output_dir: Path,
) -> None:
    selected_frame_names = candidate.selected_frame_names
    selected_frame_set = set(selected_frame_names)
    object_only_dir = sequence_output_dir / "object_only"

    for frame_name in selected_frame_names:
        disk_info = candidate.disk_frame_map[frame_name]
        copy_file(disk_info["image_path"], sequence_output_dir / "images" / disk_info["image_path"].name)
        copy_file(disk_info["mask_path"], sequence_output_dir / "masks" / disk_info["mask_path"].name)
        copy_file(disk_info["depth_path"], sequence_output_dir / "depth" / disk_info["depth_path"].name)

        mask_background_to_black(
            src_image=disk_info["image_path"],
            src_mask=disk_info["mask_path"],
            dst_image=object_only_dir / f"{Path(disk_info['image_path'].name).stem}.png",
        )

    camera_pose_path = source_sequence_dir / "camera_poses.npz"
    if camera_pose_path.is_file():
        copy_file(camera_pose_path, sequence_output_dir / "camera_poses.npz")

    write_selected_frames_json(candidate, sequence_output_dir / "selected_frames.json")

    if not selected_frame_set:
        raise RuntimeError(f"No selected frames written for {candidate.sequence_name}")


def scan_category_sequences(category_dir: Path) -> list[Path]:
    return sorted(
        [path for path in category_dir.iterdir() if is_sequence_dir(path)],
        key=lambda path: path.name,
    )


def build_dataset(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve()
    dataset_root = resolve_dataset_root(args.output_root)

    ensure_clean_output_root(dataset_root, overwrite=args.overwrite)
    dataset_root.mkdir(parents=True, exist_ok=True)

    categories = args.categories or [
        path.name for path in sorted(source_root.iterdir()) if path.is_dir()
    ]
    original_stats = build_original_category_stats_payload(source_root, categories)

    split_metadata: dict[str, Any] = {
        "created_at_utc": utc_now(),
        "source_root": str(source_root),
        "output_root": str(dataset_root),
        "selection_config": {
            "per_category": args.per_category,
            "seed": args.seed,
            "num_selected_frames": NUM_SELECTED_FRAMES,
            "target_interval_deg": TARGET_INTERVAL_DEG,
            "target_total_span_deg": TARGET_TOTAL_SPAN_DEG,
            "min_step_deg": args.min_step,
            "max_step_deg": args.max_step,
            "min_total_span_deg": args.min_total_span,
            "max_slot_error_deg": args.max_slot_error,
        },
        "categories": {},
    }

    with progress_bar(categories, desc="Categories", leave=True) as categories_bar:
        for category in categories_bar:
            category_dir = source_root / category
            categories_bar.set_postfix_str(category)
            if not category_dir.is_dir():
                progress_log(f"[skip] category not found: {category}")
                continue

            progress_log(f"[build] category={category}")
            sequence_dirs = scan_category_sequences(category_dir)
            frame_annotations, frames_by_sequence, _, sequence_annotation_by_name = load_category_annotations(category_dir)

            candidates: list[SequenceCandidate] = []
            reject_reasons: dict[str, int] = defaultdict(int)
            source_counts: dict[str, int] = defaultdict(int)
            sequence_dir_by_name = {path.name: path for path in sequence_dirs}

            select_desc = f"Select {category}"
            with progress_bar(sequence_dirs, desc=select_desc, leave=False) as select_bar:
                for sequence_dir in select_bar:
                    disk_frame_map = build_disk_frame_map(sequence_dir)
                    candidate, reason = evaluate_sequence(
                        category=category,
                        sequence_dir=sequence_dir,
                        disk_frame_map=disk_frame_map,
                        frame_annotations_by_sequence=frames_by_sequence,
                        sequence_annotation_by_name=sequence_annotation_by_name,
                        min_step=args.min_step,
                        max_step=args.max_step,
                        min_total_span=args.min_total_span,
                        max_slot_error=args.max_slot_error,
                    )
                    if candidate:
                        candidates.append(candidate)
                        source_counts[candidate.source_name] += 1
                    else:
                        reject_reasons[reason] += 1

            candidates.sort(key=lambda item: item.selection_score + (item.sequence_name,))
            selected_candidates = candidates[: args.per_category]
            selected_by_name = {item.sequence_name: item for item in selected_candidates}
            selected_names = [item.sequence_name for item in selected_candidates]
            split_assignments = assign_splits(selected_names, seed=args.seed, category=category)
            total_to_write = sum(len(sequence_names) for sequence_names in split_assignments.values())

            write_desc = f"Write {category}"
            with progress_bar(total=total_to_write, desc=write_desc, leave=False) as write_bar:
                for split_name, split_sequence_names in split_assignments.items():
                    split_category_root = dataset_root / split_name / category
                    split_category_root.mkdir(parents=True, exist_ok=True)

                    write_split_annotations(
                        split_root=split_category_root,
                        split_sequences=split_sequence_names,
                        frame_annotations=frame_annotations,
                        sequence_annotation_by_name=sequence_annotation_by_name,
                        selected_candidates=selected_by_name,
                    )

                    for sequence_name in split_sequence_names:
                        candidate = selected_by_name[sequence_name]
                        source_sequence_dir = sequence_dir_by_name[sequence_name]
                        copy_sequence_outputs(
                            source_sequence_dir=source_sequence_dir,
                            candidate=candidate,
                            sequence_output_dir=split_category_root / sequence_name,
                        )
                        write_bar.update(1)

            split_metadata["categories"][category] = {
                "total_sequences_on_disk": len(sequence_dirs),
                "valid_sequences": len(candidates),
                "selected_sequences": len(selected_candidates),
                "shortfall": max(args.per_category - len(selected_candidates), 0),
                "camera_source_counts": dict(source_counts),
                "reject_reasons": dict(sorted(reject_reasons.items())),
                "splits": {split_name: len(sequence_names) for split_name, sequence_names in split_assignments.items()},
                "selected_sequence_names": selected_names,
                "split_assignments": split_assignments,
                "selection_summary": [
                    {
                        "sequence_name": item.sequence_name,
                        "camera_source": item.source_name,
                        "quality_score": item.quality_score,
                        "available_frame_count": item.available_frame_count,
                        "total_span_deg": item.total_span_deg,
                        "max_slot_error_deg": item.max_slot_error_deg,
                        "rmse_slot_error_deg": item.rmse_slot_error_deg,
                    }
                    for item in selected_candidates
                ],
            }

            progress_log(
                f"[done] category={category} total={len(sequence_dirs)} "
                f"valid={len(candidates)} selected={len(selected_candidates)}"
            )

    write_json(dataset_root / "split_metadata.json", split_metadata)
    selected_stats = build_selected_category_stats_payload(dataset_root, split_metadata)
    write_category_stats_artifacts(dataset_root, original_stats, selected_stats)


def main() -> None:
    args = parse_args()
    build_dataset(args)


if __name__ == "__main__":
    main()
