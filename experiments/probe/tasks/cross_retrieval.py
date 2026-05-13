from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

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
    get_cache,
    load_pooled_records,
    stack_record_features,
)
from experiments.probe.utils import dump_json


BUCKETS = ("small", "medium", "large")


def _common_eval_layers(query_layers: Sequence[int], gallery_layers: Sequence[int]) -> list[int | str]:
    """Use same-index layers for cross-modal retrieval, plus final states."""
    gallery_set = set(int(item) for item in gallery_layers)
    layers: list[int | str] = [int(item) for item in query_layers if int(item) in gallery_set]
    layers.append("last")
    return layers


def _candidate_mask(
    query_records: Sequence[dict[str, Any]],
    gallery_records: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Build the valid gallery mask, excluding exact same-frame matches."""
    mask = np.ones((len(query_records), len(gallery_records)), dtype=bool)
    for query_index, query in enumerate(query_records):
        for gallery_index, gallery in enumerate(gallery_records):
            if query["frame_id"] == gallery["frame_id"]:
                mask[query_index, gallery_index] = False
    return mask


def _sequence_positive_mask(
    query_records: Sequence[dict[str, Any]],
    gallery_records: Sequence[dict[str, Any]],
    candidate_mask: np.ndarray,
) -> np.ndarray:
    """Mark same-instance, non-self query/gallery pairs as positives."""
    positive_mask = np.zeros_like(candidate_mask, dtype=bool)
    for query_index, query in enumerate(query_records):
        for gallery_index, gallery in enumerate(gallery_records):
            if not candidate_mask[query_index, gallery_index]:
                continue
            positive_mask[query_index, gallery_index] = query["sequence_id"] == gallery["sequence_id"]
    return positive_mask


def _bucket_positive_mask(
    query_records: Sequence[dict[str, Any]],
    gallery_records: Sequence[dict[str, Any]],
    candidate_mask: np.ndarray,
    bucket: str,
) -> np.ndarray:
    """Restrict positives to one view-gap bucket while keeping the full gallery."""
    positive_mask = np.zeros_like(candidate_mask, dtype=bool)
    for query_index, query in enumerate(query_records):
        query_frame = query["frame"]
        for gallery_index, gallery in enumerate(gallery_records):
            if not candidate_mask[query_index, gallery_index]:
                continue
            gallery_frame = gallery["frame"]
            if query_frame.sequence_id != gallery_frame.sequence_id:
                continue
            gap = abs(query_frame.relative_yaw_deg - gallery_frame.relative_yaw_deg)
            positive_mask[query_index, gallery_index] = _bucketize_gap(gap) == bucket
    return positive_mask


def _mask_invalid_candidates(similarity: np.ndarray, candidate_mask: np.ndarray) -> np.ndarray:
    """Keep metric functions from ranking invalid self matches."""
    masked = similarity.copy()
    masked[~candidate_mask] = -np.inf
    return masked


def _filter_rows_with_positives(
    similarity: np.ndarray,
    positive_mask: np.ndarray,
    candidate_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep_rows = positive_mask.any(axis=1)
    return similarity[keep_rows], positive_mask[keep_rows], candidate_mask[keep_rows]


def _compute_retrieval_baseline(
    positive_mask: np.ndarray,
    candidate_mask: np.ndarray,
) -> dict[str, float]:
    """Compute random-ranking baselines with per-row valid candidate counts."""
    if positive_mask.size == 0:
        return {
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "mean_ap": 0.0,
        }

    recall_at_1 = []
    recall_at_5 = []
    mean_ap = []
    for positives, candidates in zip(positive_mask, candidate_mask):
        num_candidates = int(candidates.sum())
        num_positives = int(positives.sum())
        recall_at_1.append(random_recall_at_k_baseline(num_candidates, num_positives, k=1))
        recall_at_5.append(random_recall_at_k_baseline(num_candidates, num_positives, k=5))
        mean_ap.append(random_average_precision_baseline(num_candidates, num_positives))

    return {
        "recall_at_1": float(np.mean(recall_at_1)) if recall_at_1 else 0.0,
        "recall_at_5": float(np.mean(recall_at_5)) if recall_at_5 else 0.0,
        "mean_ap": float(np.mean(mean_ap)) if mean_ap else 0.0,
    }


def _compute_retrieval_metrics(
    similarity: np.ndarray,
    positive_mask: np.ndarray,
    candidate_mask: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute retrieval metrics and matching random baselines."""
    if similarity.size == 0:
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

    masked_similarity = _mask_invalid_candidates(similarity, candidate_mask)
    return {
        "recall_at_1": recall_at_k(masked_similarity, positive_mask, k=1),
        "recall_at_5": recall_at_k(masked_similarity, positive_mask, k=min(5, masked_similarity.shape[1])),
        "mean_ap": mean_average_precision(masked_similarity, positive_mask),
        "num_queries": int(masked_similarity.shape[0]),
    }, _compute_retrieval_baseline(positive_mask, candidate_mask)


def _compute_bucket_retrieval(
    similarity: np.ndarray,
    query_records: Sequence[dict[str, Any]],
    gallery_records: Sequence[dict[str, Any]],
    candidate_mask: np.ndarray,
    bucket: str,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute retrieval metrics restricted to one positive view-gap bucket."""
    positive_mask = _bucket_positive_mask(query_records, gallery_records, candidate_mask, bucket)
    bucket_similarity, bucket_positive_mask, bucket_candidate_mask = _filter_rows_with_positives(
        similarity,
        positive_mask,
        candidate_mask,
    )
    return _compute_retrieval_metrics(bucket_similarity, bucket_positive_mask, bucket_candidate_mask)


def _compute_pair_metrics(
    split_pairs,
    similarity: np.ndarray,
    query_frame_index_map: dict[str, int],
    gallery_frame_index_map: dict[str, int],
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Compute same-vs-different pair metrics for a directed query/gallery setup."""
    scores = []
    labels = []
    bucket_scores = defaultdict(list)
    bucket_labels = defaultdict(list)
    positive_scores = defaultdict(list)
    negative_scores = defaultdict(list)

    for pair in split_pairs:
        query_index = query_frame_index_map.get(pair.query_frame_id)
        candidate_index = gallery_frame_index_map.get(pair.candidate_frame_id)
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
    for bucket in BUCKETS:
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


def _source_summary(
    config: dict[str, Any],
    token_group: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    spec = build_extraction_spec(config)
    summary = {
        "token_group": token_group,
        "protocol_name": spec.protocol_name,
        "forward_semantics": spec.forward_semantics,
        "image_variant": spec.image_variant,
        "timestep": spec.timestep,
        "context_size": spec.context_size,
        "use_vit": spec.use_vit,
        "use_vae": spec.use_vae,
        "incremental_order": list(spec.incremental_order),
        "query_modality": spec.query_modality,
        "cache_dir": str(config.get("extraction", {}).get("cache_dir", "")),
        "layer_indices": list(spec.layer_indices),
    }
    if config_path is not None:
        summary["config_path"] = str(config_path)
    return summary


def run_cross_retrieval_eval(
    query_config: dict[str, Any],
    gallery_config: dict[str, Any],
    *,
    query_token_group: str,
    gallery_token_group: str,
    split: str | None = None,
    name: str | None = None,
    query_config_path: str | Path | None = None,
    gallery_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run directed cross-modal retrieval on cached pooled features."""
    eval_split = (
        split
        or query_config.get("existence", {}).get("split")
        or gallery_config.get("existence", {}).get("split")
    )
    if not eval_split:
        raise ValueError("cross retrieval requires a split")

    query_dataset_index = load_dataset_index(
        query_config["data"]["dataset_root"],
        splits=(eval_split,),
        backend=query_config["data"].get("backend"),
    )
    gallery_dataset_index = load_dataset_index(
        gallery_config["data"]["dataset_root"],
        splits=(eval_split,),
        backend=gallery_config["data"].get("backend"),
    )
    query_spec = build_extraction_spec(query_config)
    gallery_spec = build_extraction_spec(gallery_config)
    query_cache = get_cache(query_config)
    gallery_cache = get_cache(gallery_config)
    split_pairs = build_same_different_pairs(
        query_dataset_index,
        split=eval_split,
        hard_negative_limit=int(query_config.get("existence", {}).get("hard_negative_limit", 8)),
    )

    direction_key = f"{query_token_group}_to_{gallery_token_group}"
    report_name = name or direction_key
    results: dict[str, Any] = {
        "task": "cross_retrieval",
        "name": report_name,
        "split": eval_split,
        "direction": direction_key,
        "query": _source_summary(query_config, query_token_group, query_config_path),
        "gallery": _source_summary(gallery_config, gallery_token_group, gallery_config_path),
        "gallery_protocol": {
            "type": "full_split_cross_gallery",
            "description": (
                "Each query ranks against every gallery frame from the configured split. "
                "Positives are same-sequence frames, and exact same-frame matches are excluded by frame_id."
            ),
        },
        "results": {},
    }

    for layer_index in _common_eval_layers(query_spec.layer_indices, gallery_spec.layer_indices):
        query_records = load_pooled_records(
            dataset_index=query_dataset_index,
            cache=query_cache,
            spec=query_spec,
            split=eval_split,
            token_group=query_token_group,
            layer_index=layer_index,
        )
        gallery_records = load_pooled_records(
            dataset_index=gallery_dataset_index,
            cache=gallery_cache,
            spec=gallery_spec,
            split=eval_split,
            token_group=gallery_token_group,
            layer_index=layer_index,
        )
        if not query_records or not gallery_records:
            continue

        query_features = stack_record_features(query_records)
        gallery_features = stack_record_features(gallery_records)
        if query_features.shape[1] != gallery_features.shape[1]:
            raise ValueError(
                "Query and gallery feature dimensions do not match: "
                f"{query_features.shape[1]} vs {gallery_features.shape[1]}"
            )

        similarity = cosine_similarity_matrix(query_features, gallery_features)
        candidate_mask = _candidate_mask(query_records, gallery_records)
        positive_mask = _sequence_positive_mask(query_records, gallery_records, candidate_mask)
        retrieval_metrics, retrieval_baseline = _compute_retrieval_metrics(
            similarity,
            positive_mask,
            candidate_mask,
        )

        query_frame_index_map = {record["frame_id"]: index for index, record in enumerate(query_records)}
        gallery_frame_index_map = {record["frame_id"]: index for index, record in enumerate(gallery_records)}
        pair_metrics, pair_baseline, pair_by_bucket, pair_by_bucket_baseline = _compute_pair_metrics(
            split_pairs,
            similarity,
            query_frame_index_map,
            gallery_frame_index_map,
        )

        layer_result = {
            "overall": {
                **retrieval_metrics,
                "num_gallery": len(gallery_records),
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
                    bucket: _compute_bucket_retrieval(
                        similarity,
                        query_records,
                        gallery_records,
                        candidate_mask,
                        bucket,
                    )
                    for bucket in BUCKETS
                }.items()
            },
        }
        results["results"][str(layer_index)] = layer_result

    output_path = (
        Path(query_config["report"]["output_dir"])
        / "cross_retrieval"
        / f"{report_name}__{eval_split}.json"
    )
    dump_json(output_path, results)
    return results
