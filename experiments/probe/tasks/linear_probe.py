from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.probe.data.index import build_same_different_pairs, load_dataset_index
from experiments.probe.metrics.existence import binary_auc
from experiments.probe.tasks.common import (
    build_extraction_spec,
    get_cache,
    load_pooled_records,
    pose_bin_index,
)
from experiments.probe.utils import dump_json


class ProbeClassifier(nn.Module):
    """Small classifier used for both binary matching and pose probes."""
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim and hidden_dim > 0:
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, output_dim),
            )
        else:
            self.network = nn.Linear(input_dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def _train_classifier(
    model: nn.Module,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    num_classes: int,
) -> nn.Module:
    """Train a lightweight classifier on frozen cached features."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    dataset = TensorDataset(
        torch.from_numpy(train_features).float(),
        torch.from_numpy(train_labels),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss() if num_classes > 1 else nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        model.train()
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            if num_classes > 1:
                loss = criterion(logits, batch_labels.long())
            else:
                loss = criterion(logits.squeeze(-1), batch_labels.float())
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def _predict_classifier(model: nn.Module, features: np.ndarray) -> np.ndarray:
    """Run classifier inference on a feature matrix."""
    device = next(model.parameters()).device
    logits = model(torch.from_numpy(features).float().to(device)).detach().cpu().numpy()
    return logits


def train_multiclass_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    eval_features: np.ndarray,
    eval_labels: np.ndarray,
    *,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    num_classes: int,
) -> dict[str, float]:
    """Train and evaluate a multiclass pose probe."""
    model = ProbeClassifier(train_features.shape[1], num_classes, hidden_dim=hidden_dim)
    model = _train_classifier(
        model,
        train_features,
        train_labels.astype(np.int64),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_classes=num_classes,
    )
    logits = _predict_classifier(model, eval_features)
    predictions = logits.argmax(axis=1)
    return {
        "accuracy": float(np.mean(predictions == eval_labels)),
    }


def train_binary_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    eval_features: np.ndarray,
    eval_labels: np.ndarray,
    *,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
) -> dict[str, float]:
    """Train and evaluate a binary same/different probe."""
    model = ProbeClassifier(train_features.shape[1], 1, hidden_dim=hidden_dim)
    model = _train_classifier(
        model,
        train_features,
        train_labels.astype(np.float32),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_classes=1,
    )
    logits = _predict_classifier(model, eval_features).reshape(-1)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    predictions = (probabilities >= 0.5).astype(np.int64)
    return {
        "accuracy": float(np.mean(predictions == eval_labels)),
        "auc": binary_auc(probabilities, eval_labels),
    }


def _build_pair_features(
    feature_map: dict[str, np.ndarray],
    pairs,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a frame-level feature map into pairwise matching features."""
    features = []
    labels = []
    for pair in pairs:
        query_feature = feature_map.get(pair.query_frame_id)
        candidate_feature = feature_map.get(pair.candidate_frame_id)
        if query_feature is None or candidate_feature is None:
            continue
        pair_feature = np.concatenate(
            [
                np.abs(query_feature - candidate_feature),
                query_feature * candidate_feature,
            ],
            axis=0,
        )
        features.append(pair_feature.astype(np.float32, copy=False))
        labels.append(int(pair.label))
    if not features:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(features, axis=0), np.asarray(labels, dtype=np.int64)


def _build_pose_features(records: list[dict[str, Any]], num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract frame-level features and discretized pose labels."""
    features = np.stack([record["feature"] for record in records], axis=0).astype(np.float32, copy=False)
    labels = np.asarray([pose_bin_index(record["frame"], num_bins) for record in records], dtype=np.int64)
    return features, labels


def run_linear_probe(
    config: dict[str, Any],
    train_split: str | None = None,
    eval_split: str | None = None,
) -> dict[str, Any]:
    """Train diagnostic probes on frozen cached features."""
    train_split = train_split or config["linear_probe"]["split"]
    eval_split = eval_split or config["linear_probe"]["eval_split"]
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=(train_split, eval_split),
        backend=config["data"].get("backend"),
    )
    spec = build_extraction_spec(config, forward_semantics="single_view_static")
    cache = get_cache(config)
    probe_cfg = config["linear_probe"]

    results: dict[str, Any] = {
        "task": "linear_probe",
        "train_split": train_split,
        "eval_split": eval_split,
        "results": {},
    }

    train_pairs = build_same_different_pairs(
        dataset_index,
        split=train_split,
        hard_negative_limit=int(config["existence"].get("hard_negative_limit", 8)),
    )
    eval_pairs = build_same_different_pairs(
        dataset_index,
        split=eval_split,
        hard_negative_limit=int(config["existence"].get("hard_negative_limit", 8)),
    )

    for token_group in spec.token_groups:
        token_group_results = {}
        for layer_index in spec.layer_indices:
            train_records = load_pooled_records(dataset_index, cache, spec, train_split, token_group, layer_index)
            eval_records = load_pooled_records(dataset_index, cache, spec, eval_split, token_group, layer_index)
            if not train_records or not eval_records:
                continue

            train_feature_map = {record["frame_id"]: record["feature"] for record in train_records}
            eval_feature_map = {record["frame_id"]: record["feature"] for record in eval_records}
            pair_train_x, pair_train_y = _build_pair_features(train_feature_map, train_pairs)
            pair_eval_x, pair_eval_y = _build_pair_features(eval_feature_map, eval_pairs)
            if pair_train_x.size == 0 or pair_eval_x.size == 0:
                continue

            # Same-instance probe answers whether the frozen feature already
            # exposes pairwise identity information to a small classifier.
            same_instance_metrics = train_binary_probe(
                pair_train_x,
                pair_train_y,
                pair_eval_x,
                pair_eval_y,
                hidden_dim=int(probe_cfg.get("hidden_dim", 0)),
                epochs=int(probe_cfg["epochs"]),
                batch_size=int(probe_cfg["batch_size"]),
                learning_rate=float(probe_cfg["learning_rate"]),
                weight_decay=float(probe_cfg["weight_decay"]),
            )

            # Pose probe measures how much view information remains linearly
            # readable in the same cached representation.
            num_pose_bins = int(config["decoupling"].get("num_pose_bins", 8))
            pose_train_x, pose_train_y = _build_pose_features(train_records, num_pose_bins)
            pose_eval_x, pose_eval_y = _build_pose_features(eval_records, num_pose_bins)
            pose_metrics = train_multiclass_probe(
                pose_train_x,
                pose_train_y,
                pose_eval_x,
                pose_eval_y,
                hidden_dim=int(probe_cfg.get("hidden_dim", 0)),
                epochs=int(probe_cfg["epochs"]),
                batch_size=int(probe_cfg["batch_size"]),
                learning_rate=float(probe_cfg["learning_rate"]),
                weight_decay=float(probe_cfg["weight_decay"]),
                num_classes=num_pose_bins,
            )

            token_group_results[str(layer_index)] = {
                "same_instance": same_instance_metrics,
                "pose": pose_metrics,
                "num_train_frames": len(train_records),
                "num_eval_frames": len(eval_records),
                "num_train_pairs": int(pair_train_y.size),
                "num_eval_pairs": int(pair_eval_y.size),
            }
        if token_group_results:
            results["results"][token_group] = token_group_results

    output_path = Path(config["report"]["output_dir"]) / "linear_probe" / f"{train_split}_to_{eval_split}.json"
    dump_json(output_path, results)
    return results
