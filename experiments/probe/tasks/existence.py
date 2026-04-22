from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.probe.data.index import _bucketize_gap, build_same_different_pairs, load_dataset_index
from experiments.probe.metrics.existence import (
    binary_auc,
    cosine_similarity_matrix,
    mean_average_precision,
    positive_negative_gap,
    random_average_precision_baseline,
    random_recall_at_k_baseline,
    recall_at_k,
)
from experiments.probe.tasks.common import (
    build_extraction_spec,
    filter_rows_with_positives,
    get_cache,
    load_pooled_records,
    stack_record_features,
)
from experiments.probe.utils import dump_json


def _compute_bucket_retrieval(
    similarity: np.ndarray,
    records: list[dict[str, Any]],
    bucket: str,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute retrieval metrics restricted to one view-gap bucket."""
    positive_mask = np.zeros_like(similarity, dtype=bool)
    for query_index, query in enumerate(records):
        query_frame = query["frame"]
        for gallery_index, gallery in enumerate(records):
            gallery_frame = gallery["frame"]
            if query_frame.frame_id == gallery_frame.frame_id:
                continue
            if query_frame.sequence_id != gallery_frame.sequence_id:
                continue
            gap = abs(query_frame.relative_yaw_deg - gallery_frame.relative_yaw_deg)
            if _bucketize_gap(gap) != bucket:
                continue
            positive_mask[query_index, gallery_index] = True

    bucket_similarity, bucket_positive_mask = filter_rows_with_positives(similarity, positive_mask)
    if bucket_similarity.size == 0:
        return {
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "mean_ap": 0.0,
            "num_queries": 0,
        }, {
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "mean_ap": 0.0,
        }
    return {
        "recall_at_1": recall_at_k(bucket_similarity, bucket_positive_mask, k=1),
        "recall_at_5": recall_at_k(bucket_similarity, bucket_positive_mask, k=min(5, bucket_similarity.shape[1])),
        "mean_ap": mean_average_precision(bucket_similarity, bucket_positive_mask),
        "num_queries": int(bucket_similarity.shape[0]),
    }, _compute_retrieval_baseline(bucket_positive_mask)


def _compute_retrieval_baseline(positive_mask: np.ndarray) -> dict[str, float]:
    """Compute random-ranking baselines for retrieval metrics.

    Each query row uses its own number of positives because CO3D sequences can
    contribute different positive counts per query after bucket filtering.
    """
    if positive_mask.size == 0:
        return {
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "mean_ap": 0.0,
        }

    recall_at_1 = []
    recall_at_5 = []
    mean_ap = []
    for row in positive_mask:
        num_candidates = max(int(row.shape[0]) - 1, 0)
        num_positives = int(row.sum())
        recall_at_1.append(random_recall_at_k_baseline(num_candidates, num_positives, k=1))
        recall_at_5.append(random_recall_at_k_baseline(num_candidates, num_positives, k=5))
        mean_ap.append(random_average_precision_baseline(num_candidates, num_positives))

    return {
        "recall_at_1": float(np.mean(recall_at_1)) if recall_at_1 else 0.0,
        "recall_at_5": float(np.mean(recall_at_5)) if recall_at_5 else 0.0,
        "mean_ap": float(np.mean(mean_ap)) if mean_ap else 0.0,
    }


def _compute_pair_metrics(
    split_pairs,
    similarity: np.ndarray,
    frame_index_map: dict[str, int],
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Compute same-vs-different metrics from the curated pair list."""
    scores = []
    labels = []
    bucket_scores = defaultdict(list)
    bucket_labels = defaultdict(list)
    positive_scores = defaultdict(list)
    negative_scores = defaultdict(list)

    for pair in split_pairs:
        query_index = frame_index_map.get(pair.query_frame_id)
        candidate_index = frame_index_map.get(pair.candidate_frame_id)
        if query_index is None or candidate_index is None:
            continue
        score = float(similarity[query_index, candidate_index])
        scores.append(score)
        labels.append(pair.label)
        bucket_scores[pair.bucket].append(score)
        bucket_labels[pair.bucket].append(pair.label)
        if pair.label == 1:
            positive_scores[pair.bucket].append(score)
        else:
            negative_scores[pair.bucket].append(score)

    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float32)
    overall = {
        "pair_auc": binary_auc(scores_array, labels_array),
        "positive_negative_gap": positive_negative_gap(
            scores_array[labels_array == 1],
            scores_array[labels_array == 0],
        ),
        "num_pairs": int(labels_array.size),
    }
    overall_baseline = {
        "pair_auc": 0.5,
        "positive_negative_gap": 0.0,
    }

    by_bucket = {}
    by_bucket_baseline = {}
    for bucket in ("small", "medium", "large"):
        bucket_score_array = np.asarray(bucket_scores.get(bucket, []), dtype=np.float32)
        bucket_label_array = np.asarray(bucket_labels.get(bucket, []), dtype=np.int64)
        by_bucket[bucket] = {
            "pair_auc": binary_auc(bucket_score_array, bucket_label_array),
            "positive_negative_gap": positive_negative_gap(
                positive_scores.get(bucket, []),
                negative_scores.get(bucket, []),
            ),
            "num_pairs": int(bucket_label_array.size),
        }
        by_bucket_baseline[bucket] = {
            "pair_auc": 0.5,
            "positive_negative_gap": 0.0,
        }
    return overall, overall_baseline, by_bucket, by_bucket_baseline


def run_existence_eval(
    config: dict[str, Any],
    split: str | None = None,
) -> dict[str, Any]:
    """Run the training-free existence evaluation on cached features."""
    eval_split = split or config["existence"]["split"]
    dataset_index = load_dataset_index(
        config["data"]["dataset_root"],
        splits=(eval_split,),
        backend=config["data"].get("backend"),
    )
    spec = build_extraction_spec(config)
    cache = get_cache(config)
    split_pairs = build_same_different_pairs(
        dataset_index,
        split=eval_split,
        hard_negative_limit=int(config["existence"].get("hard_negative_limit", 8)),
    )

    results: dict[str, Any] = {
        "task": "existence",
        "split": eval_split,
        "protocol_name": spec.protocol_name,
        "forward_semantics": spec.forward_semantics,
        "image_variant": spec.image_variant,
        "gallery_protocol": {
            "type": "full_split_gallery",
            "description": (
                "Each query ranks against every other frame in the same eval split. "
                "Positives are same-sequence frames excluding self."
            ),
        },
        "results": {},
    }
    evaluation_layers: list[int | str] = list(spec.layer_indices) + ["last"]

    for token_group in spec.token_groups:
        token_group_results = {}
        for layer_index in evaluation_layers:
            records = load_pooled_records(
                dataset_index=dataset_index,
                cache=cache,
                spec=spec,
                split=eval_split,
                token_group=token_group,
                layer_index=layer_index,
            )
            if not records:
                continue
            # Retrieval uses all frames in the split as both query and gallery.
            features = stack_record_features(records)
            similarity = cosine_similarity_matrix(features, features)
            np.fill_diagonal(similarity, -np.inf)

            positive_mask = np.zeros_like(similarity, dtype=bool)
            for query_index, query in enumerate(records):
                for gallery_index, gallery in enumerate(records):
                    if query["frame_id"] == gallery["frame_id"]:
                        continue
                    positive_mask[query_index, gallery_index] = query["sequence_id"] == gallery["sequence_id"]

            retrieval_baseline = _compute_retrieval_baseline(positive_mask)
            frame_index_map = {record["frame_id"]: index for index, record in enumerate(records)}
            # Pair metrics reuse the same similarity matrix but only score the
            # prebuilt positive / hard-negative evaluation pairs.
            pair_metrics, pair_baseline, pair_by_bucket, pair_by_bucket_baseline = _compute_pair_metrics(
                split_pairs,
                similarity,
                frame_index_map,
            )

            layer_result = {
                "overall": {
                    "recall_at_1": recall_at_k(similarity, positive_mask, k=1),
                    "recall_at_5": recall_at_k(similarity, positive_mask, k=min(5, similarity.shape[1])),
                    "mean_ap": mean_average_precision(similarity, positive_mask),
                    "num_queries": len(records),
                    **pair_metrics,
                    "baseline": {
                        **retrieval_baseline,
                        **pair_baseline,
                    },
                },
                "by_bucket": {
                    bucket: {
                        **bucket_metrics,
                        **pair_by_bucket[bucket],
                        "baseline": {
                            **bucket_baseline,
                            **pair_by_bucket_baseline[bucket],
                        },
                    }
                    for bucket, (bucket_metrics, bucket_baseline) in {
                        bucket: _compute_bucket_retrieval(similarity, records, bucket)
                        for bucket in ("small", "medium", "large")
                    }.items()
                },
            }
            token_group_results[str(layer_index)] = layer_result
        if token_group_results:
            results["results"][token_group] = token_group_results

    output_path = Path(config["report"]["output_dir"]) / "existence" / f"{eval_split}__{spec.image_variant}.json"
    dump_json(output_path, results)
    return results
