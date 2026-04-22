from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.probe.adapters.encoder import ProbeBackboneAdapter
from experiments.probe.data.index import load_dataset_index
from experiments.probe.features.pooling import build_pooled_feature_map
from experiments.probe.metrics.existence import (
    binary_auc,
    cosine_similarity_matrix,
    mean_average_precision,
    positive_negative_gap,
    recall_at_k,
)
from experiments.probe.tasks.common import (
    build_extraction_spec,
    get_cache,
    grouped_sequence_frames,
    load_pooled_records,
)
from experiments.probe.utils import dump_json


def _select_incremental_state(outputs, context_size: int, modality: str):
    """Pick the last state corresponding to one context size and modality."""
    for encoded in reversed(outputs):
        if encoded.metadata.get("context_size") == context_size and encoded.metadata.get("modality") == modality:
            return encoded
    return None


def _flatten_mask_scores(similarity: np.ndarray, positive_mask: np.ndarray, negative_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten positive and negative entries into pairwise scores and labels."""
    positive_scores = similarity[positive_mask]
    negative_scores = similarity[negative_mask]
    scores = np.concatenate([positive_scores, negative_scores], axis=0)
    labels = np.concatenate(
        [
            np.ones_like(positive_scores, dtype=np.int64),
            np.zeros_like(negative_scores, dtype=np.int64),
        ],
        axis=0,
    )
    return scores.astype(np.float32, copy=False), labels.astype(np.int64, copy=False)


def run_incremental_eval(
    config: dict[str, Any],
    adapter: ProbeBackboneAdapter,
    split: str | None = None,
    orders: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate how cache-based representations change with more context views."""
    incremental_cfg = config["incremental"]
    split = split or incremental_cfg["split"]
    orders = orders or incremental_cfg["orders"]
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=(split,),
        backend=config["data"].get("backend"),
    )
    static_spec = build_extraction_spec(config, forward_semantics="single_view_static")
    cache = get_cache(config)
    sequence_groups = grouped_sequence_frames(dataset_index, split)

    results: dict[str, Any] = {
        "task": "incremental",
        "split": split,
        "results": {},
    }

    for order in orders:
        order_tuple = tuple(order)
        final_modality = order_tuple[-1]
        order_key = "->".join(order_tuple)
        order_results = {}
        for layer_index in static_spec.layer_indices:
            gallery_records = load_pooled_records(
                dataset_index=dataset_index,
                cache=cache,
                spec=static_spec,
                split=split,
                token_group=final_modality,
                layer_index=layer_index,
            )
            if not gallery_records:
                continue

            gallery_features = np.stack([record["feature"] for record in gallery_records], axis=0).astype(np.float32, copy=False)
            max_context_size = int(incremental_cfg["max_context_size"])
            context_results = {}

            for context_size in range(1, max_context_size + 1):
                query_records = []
                query_features = []
                incremental_spec = build_extraction_spec(
                    config,
                    forward_semantics="incremental_cache",
                    overrides={
                        "token_groups": [final_modality],
                        "incremental_order": list(order_tuple),
                        "context_size": context_size,
                    },
                )

                for sequence_id, frames in sequence_groups.items():
                    if len(frames) <= context_size:
                        continue
                    # Use the first `context_size` frames as support context and
                    # compare the resulting query state against the static
                    # gallery of future views from the same sequence.
                    context_frames = frames[:context_size]
                    encoded_outputs = adapter.encode_incremental(context_frames, incremental_spec)
                    encoded = _select_incremental_state(encoded_outputs, context_size, final_modality)
                    if encoded is None:
                        continue
                    pooled = build_pooled_feature_map(
                        encoded,
                        final_modality,
                    )
                    feature = pooled.get(layer_index)
                    if feature is None:
                        continue
                    query_records.append(
                        {
                            "sequence_id": sequence_id,
                            "category": frames[0].category,
                            "context_size": context_size,
                            "slot_index": context_frames[-1].slot_index,
                        }
                    )
                    query_features.append(feature.detach().cpu().float().numpy())

                if not query_features:
                    continue

                query_matrix = np.stack(query_features, axis=0).astype(np.float32, copy=False)
                similarity = cosine_similarity_matrix(query_matrix, gallery_features)
                positive_mask = np.zeros_like(similarity, dtype=bool)
                negative_mask = np.zeros_like(similarity, dtype=bool)
                for query_index, query in enumerate(query_records):
                    for gallery_index, gallery in enumerate(gallery_records):
                        if query["sequence_id"] == gallery["sequence_id"] and gallery["slot_index"] > context_size:
                            positive_mask[query_index, gallery_index] = True
                        elif query["category"] == gallery["category"] and query["sequence_id"] != gallery["sequence_id"]:
                            negative_mask[query_index, gallery_index] = True

                keep_rows = positive_mask.any(axis=1)
                if not np.any(keep_rows):
                    continue
                similarity = similarity[keep_rows]
                positive_mask = positive_mask[keep_rows]
                negative_mask = negative_mask[keep_rows]
                scores, labels = _flatten_mask_scores(similarity, positive_mask, negative_mask)

                context_results[str(context_size)] = {
                    "recall_at_1": recall_at_k(similarity, positive_mask, k=1),
                    "recall_at_5": recall_at_k(similarity, positive_mask, k=min(5, similarity.shape[1])),
                    "mean_ap": mean_average_precision(similarity, positive_mask),
                    "pair_auc": binary_auc(scores, labels),
                    "positive_negative_gap": positive_negative_gap(scores[labels == 1], scores[labels == 0]),
                    "num_queries": int(similarity.shape[0]),
                }
            if context_results:
                order_results[str(layer_index)] = context_results
        if order_results:
            results["results"][order_key] = order_results

    output_path = Path(config["report"]["output_dir"]) / "incremental" / f"{split}.json"
    dump_json(output_path, results)
    return results
