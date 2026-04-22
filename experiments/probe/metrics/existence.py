from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Normalize feature vectors row-wise before cosine similarity."""
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True) + 1e-8
    return matrix / norms


def cosine_similarity_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Compute all-pairs cosine similarity between query and gallery features."""
    return l2_normalize(query) @ l2_normalize(gallery).T


def recall_at_k(similarity: np.ndarray, positive_mask: np.ndarray, k: int) -> float:
    """Compute retrieval recall given a boolean positive mask."""
    topk = np.argsort(-similarity, axis=1)[:, :k]
    hits = []
    for row_index, candidates in enumerate(topk):
        hits.append(np.any(positive_mask[row_index, candidates]))
    return float(np.mean(hits)) if hits else 0.0


def mean_average_precision(similarity: np.ndarray, positive_mask: np.ndarray) -> float:
    """Compute mean average precision for retrieval rankings."""
    ap_scores = []
    rankings = np.argsort(-similarity, axis=1)
    for row_index, ranking in enumerate(rankings):
        positives = positive_mask[row_index, ranking].astype(np.float32)
        total_positives = positives.sum()
        if total_positives == 0:
            continue
        precision = np.cumsum(positives) / (np.arange(len(positives)) + 1)
        ap_scores.append(float((precision * positives).sum() / total_positives))
    return float(np.mean(ap_scores)) if ap_scores else 0.0


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute ROC-AUC from binary labels without external dependencies."""
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return 0.5
    wins = 0.0
    total = 0.0
    for positive in positives:
        wins += np.sum(positive > negatives)
        wins += 0.5 * np.sum(positive == negatives)
        total += len(negatives)
    return float(wins / total) if total > 0 else 0.5


def positive_negative_gap(positive_scores: Iterable[float], negative_scores: Iterable[float]) -> float:
    """Return the mean similarity gap between positives and negatives."""
    positive_scores = np.asarray(list(positive_scores), dtype=np.float32)
    negative_scores = np.asarray(list(negative_scores), dtype=np.float32)
    if positive_scores.size == 0 or negative_scores.size == 0:
        return 0.0
    return float(positive_scores.mean() - negative_scores.mean())


def random_recall_at_k_baseline(
    num_candidates: int,
    num_positives: int,
    k: int,
) -> float:
    """Return the expected R@k under a random ranking.

    The gallery is treated as `num_candidates` exchangeable items that contain
    `num_positives` positives. The self-match is assumed to be removed already.
    """
    if num_candidates <= 0 or num_positives <= 0 or k <= 0:
        return 0.0
    k = min(k, num_candidates)
    if num_positives >= num_candidates:
        return 1.0
    negative_candidates = num_candidates - num_positives
    if negative_candidates < k:
        return 1.0
    return float(1.0 - (math.comb(negative_candidates, k) / math.comb(num_candidates, k)))


def random_average_precision_baseline(
    num_candidates: int,
    num_positives: int,
) -> float:
    """Return the expected AP under a random ranking.

    This is the exact expectation for a random permutation with
    `num_positives` positives among `num_candidates` gallery items.
    """
    if num_candidates <= 0 or num_positives <= 0:
        return 0.0
    if num_candidates == 1:
        return 1.0

    harmonic = sum(1.0 / index for index in range(1, num_candidates + 1))
    expected_ap = (
        harmonic
        + ((num_positives - 1) / (num_candidates - 1)) * (num_candidates - harmonic)
    ) / num_candidates
    return float(expected_ap)
