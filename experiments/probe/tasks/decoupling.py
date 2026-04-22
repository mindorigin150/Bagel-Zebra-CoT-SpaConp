from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.probe.data.index import build_same_different_pairs, load_dataset_index
from experiments.probe.metrics.decoupling import compute_decoupling_gaps
from experiments.probe.metrics.existence import cosine_similarity_matrix, mean_average_precision, recall_at_k
from experiments.probe.modeling.decoupler import TransformerDecoupler
from experiments.probe.tasks.common import build_extraction_spec, get_cache, load_pooled_records, pose_bin_index
from experiments.probe.tasks.linear_probe import train_multiclass_probe
from experiments.probe.utils import dump_json


@torch.no_grad()
def _encode_branch_embeddings(
    decoupler: TransformerDecoupler,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode frozen features into the learned content / pose branches."""
    device = next(decoupler.parameters()).device
    input_tensor = torch.from_numpy(features).float().to(device)
    content, pose = decoupler(input_tensor)
    return (
        content.detach().cpu().numpy().astype(np.float32, copy=False),
        pose.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def _retrieval_summary(embeddings: np.ndarray, records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute retrieval metrics for one learned branch embedding."""
    similarity = cosine_similarity_matrix(embeddings, embeddings)
    np.fill_diagonal(similarity, -np.inf)
    positive_mask = np.zeros_like(similarity, dtype=bool)
    for query_index, query in enumerate(records):
        for gallery_index, gallery in enumerate(records):
            if query["frame_id"] == gallery["frame_id"]:
                continue
            positive_mask[query_index, gallery_index] = query["sequence_id"] == gallery["sequence_id"]
    return {
        "recall_at_1": recall_at_k(similarity, positive_mask, k=1),
        "recall_at_5": recall_at_k(similarity, positive_mask, k=min(5, similarity.shape[1])),
        "mean_ap": mean_average_precision(similarity, positive_mask),
    }


def run_decoupling(
    config: dict[str, Any],
    train_split: str | None = None,
    eval_split: str | None = None,
) -> dict[str, Any]:
    """Train the transformer decoupler on frozen pooled features.

    The current implementation deliberately uses pooled features only. The root
    model interfaces already expose token-level states, but switching the task
    to sequence-level decoupling should be a separate experiment-side change.
    """
    decouple_cfg = config["decoupling"]
    if str(decouple_cfg.get("input_type", "pooled")) != "pooled":
        raise NotImplementedError("The current decoupling task expects decoupling.input_type=pooled")
    train_split = train_split or decouple_cfg["train_split"]
    eval_split = eval_split or decouple_cfg["eval_split"]
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=(train_split, eval_split),
        backend=config["data"].get("backend"),
    )
    spec = build_extraction_spec(config, forward_semantics="single_view_static")
    token_group = str(decouple_cfg["token_group"])
    layer_index = int(decouple_cfg["layer_index"])
    cache = get_cache(config)

    train_records = load_pooled_records(dataset_index, cache, spec, train_split, token_group, layer_index)
    eval_records = load_pooled_records(dataset_index, cache, spec, eval_split, token_group, layer_index)
    if not train_records or not eval_records:
        raise RuntimeError("Decoupling requires cached pooled features for the configured token group and layer")

    train_feature_map = {record["frame_id"]: record for record in train_records}
    # Only positive pairs supervise the content branch alignment objective.
    train_pairs = [
        pair
        for pair in build_same_different_pairs(
            dataset_index,
            split=train_split,
            hard_negative_limit=int(config["existence"].get("hard_negative_limit", 8)),
        )
        if pair.label == 1
    ]

    pair_features_a = []
    pair_features_b = []
    pair_pose_a = []
    pair_pose_b = []
    for pair in train_pairs:
        query_record = train_feature_map.get(pair.query_frame_id)
        candidate_record = train_feature_map.get(pair.candidate_frame_id)
        if query_record is None or candidate_record is None:
            continue
        pair_features_a.append(query_record["feature"])
        pair_features_b.append(candidate_record["feature"])
        pair_pose_a.append(pose_bin_index(query_record["frame"], int(decouple_cfg["num_pose_bins"])))
        pair_pose_b.append(pose_bin_index(candidate_record["frame"], int(decouple_cfg["num_pose_bins"])))

    if not pair_features_a:
        raise RuntimeError("No positive training pairs were available for decoupling")

    train_tensor_a = torch.from_numpy(np.stack(pair_features_a, axis=0)).float()
    train_tensor_b = torch.from_numpy(np.stack(pair_features_b, axis=0)).float()
    pose_tensor_a = torch.from_numpy(np.asarray(pair_pose_a, dtype=np.int64))
    pose_tensor_b = torch.from_numpy(np.asarray(pair_pose_b, dtype=np.int64))
    dataset = TensorDataset(train_tensor_a, train_tensor_b, pose_tensor_a, pose_tensor_b)
    loader = DataLoader(dataset, batch_size=int(decouple_cfg["batch_size"]), shuffle=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = train_tensor_a.shape[1]
    decoupler = TransformerDecoupler(
        input_dim=input_dim,
        model_dim=int(decouple_cfg["model_dim"]),
        num_heads=int(decouple_cfg["num_heads"]),
        num_layers=int(decouple_cfg["num_layers"]),
        mlp_ratio=float(decouple_cfg["mlp_ratio"]),
        output_dim=int(decouple_cfg["output_dim"]),
    ).to(device)
    pose_classifier = nn.Linear(int(decouple_cfg["output_dim"]), int(decouple_cfg["num_pose_bins"])).to(device)
    optimizer = torch.optim.AdamW(
        list(decoupler.parameters()) + list(pose_classifier.parameters()),
        lr=float(decouple_cfg["learning_rate"]),
        weight_decay=float(decouple_cfg["weight_decay"]),
    )

    for _ in range(int(decouple_cfg["epochs"])):
        decoupler.train()
        pose_classifier.train()
        for batch_a, batch_b, pose_a, pose_b in loader:
            batch_a = batch_a.to(device)
            batch_b = batch_b.to(device)
            pose_a = pose_a.to(device)
            pose_b = pose_b.to(device)

            optimizer.zero_grad(set_to_none=True)
            content_a, pose_repr_a = decoupler(batch_a)
            content_b, pose_repr_b = decoupler(batch_b)
            # `content_a` and `content_b` should stay close for two views of the
            # same instance, while the separate pose branch is supervised with
            # the discretized yaw labels.
            align_loss = (1.0 - F.cosine_similarity(content_a, content_b, dim=-1)).mean()
            pose_loss = 0.5 * (
                F.cross_entropy(pose_classifier(pose_repr_a), pose_a)
                + F.cross_entropy(pose_classifier(pose_repr_b), pose_b)
            )
            loss = float(decouple_cfg["align_weight"]) * align_loss + float(decouple_cfg["pose_weight"]) * pose_loss
            loss.backward()
            optimizer.step()

    train_features = np.stack([record["feature"] for record in train_records], axis=0).astype(np.float32, copy=False)
    eval_features = np.stack([record["feature"] for record in eval_records], axis=0).astype(np.float32, copy=False)
    train_content, train_pose = _encode_branch_embeddings(decoupler.eval(), train_features)
    eval_content, eval_pose = _encode_branch_embeddings(decoupler.eval(), eval_features)

    num_pose_bins = int(decouple_cfg["num_pose_bins"])
    train_pose_labels = np.asarray([pose_bin_index(record["frame"], num_pose_bins) for record in train_records], dtype=np.int64)
    eval_pose_labels = np.asarray([pose_bin_index(record["frame"], num_pose_bins) for record in eval_records], dtype=np.int64)

    # Evaluate branch specialization by asking what each branch still exposes to
    # a small downstream pose probe and to a retrieval metric.
    pose_metrics_s = train_multiclass_probe(
        train_content,
        train_pose_labels,
        eval_content,
        eval_pose_labels,
        hidden_dim=0,
        epochs=max(5, int(config["linear_probe"]["epochs"]) // 2),
        batch_size=int(config["linear_probe"]["batch_size"]),
        learning_rate=float(config["linear_probe"]["learning_rate"]),
        weight_decay=float(config["linear_probe"]["weight_decay"]),
        num_classes=num_pose_bins,
    )
    pose_metrics_r = train_multiclass_probe(
        train_pose,
        train_pose_labels,
        eval_pose,
        eval_pose_labels,
        hidden_dim=0,
        epochs=max(5, int(config["linear_probe"]["epochs"]) // 2),
        batch_size=int(config["linear_probe"]["batch_size"]),
        learning_rate=float(config["linear_probe"]["learning_rate"]),
        weight_decay=float(config["linear_probe"]["weight_decay"]),
        num_classes=num_pose_bins,
    )

    retrieval_s = _retrieval_summary(eval_content, eval_records)
    retrieval_r = _retrieval_summary(eval_pose, eval_records)
    gaps = compute_decoupling_gaps(
        retrieval_s=retrieval_s["recall_at_1"],
        retrieval_r=retrieval_r["recall_at_1"],
        pose_acc_r=pose_metrics_r["accuracy"],
        pose_acc_s=pose_metrics_s["accuracy"],
    )

    model_dir = Path(config["report"]["output_dir"]) / "decoupling"
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "decoupler.pt"
    # Save the learned head so later analyses can reuse the same split without
    # retraining when only evaluation code changes.
    torch.save(
        {
            "decoupler": decoupler.state_dict(),
            "pose_classifier": pose_classifier.state_dict(),
            "config": decouple_cfg,
        },
        checkpoint_path,
    )

    results = {
        "task": "decoupling",
        "train_split": train_split,
        "eval_split": eval_split,
        "token_group": token_group,
        "layer_index": layer_index,
        "retrieval_s": retrieval_s,
        "retrieval_r": retrieval_r,
        "pose_s": pose_metrics_s,
        "pose_r": pose_metrics_r,
        "gaps": gaps,
        "checkpoint_path": str(checkpoint_path),
        "num_train_pairs": len(pair_features_a),
    }
    output_path = model_dir / f"{train_split}_to_{eval_split}.json"
    dump_json(output_path, results)
    return results
