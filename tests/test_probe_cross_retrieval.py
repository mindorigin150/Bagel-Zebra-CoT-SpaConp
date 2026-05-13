from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from experiments.probe.tasks.cross_retrieval import (
    _candidate_mask,
    _compute_retrieval_metrics,
    _sequence_positive_mask,
)


def _record(frame_id: str, sequence_id: str, yaw: float = 0.0) -> dict:
    return {
        "frame_id": frame_id,
        "sequence_id": sequence_id,
        "frame": SimpleNamespace(
            frame_id=frame_id,
            sequence_id=sequence_id,
            relative_yaw_deg=yaw,
        ),
    }


def test_cross_retrieval_masks_same_frame_by_frame_id() -> None:
    query_records = [
        _record("test/cat/seq-a/frame-1", "test/cat/seq-a"),
        _record("test/cat/seq-b/frame-1", "test/cat/seq-b"),
    ]
    gallery_records = [
        _record("test/cat/seq-a/frame-2", "test/cat/seq-a"),
        _record("test/cat/seq-a/frame-1", "test/cat/seq-a"),
        _record("test/cat/seq-b/frame-2", "test/cat/seq-b"),
    ]

    candidates = _candidate_mask(query_records, gallery_records)
    positives = _sequence_positive_mask(query_records, gallery_records, candidates)

    assert candidates.tolist() == [
        [True, False, True],
        [True, True, True],
    ]
    assert positives.tolist() == [
        [True, False, False],
        [False, False, True],
    ]


def test_cross_retrieval_metrics_ignore_high_scoring_self_match() -> None:
    query_records = [_record("q0", "s0"), _record("q1", "s1")]
    gallery_records = [_record("g0", "s0"), _record("q0", "s0"), _record("g1", "s1")]
    candidates = _candidate_mask(query_records, gallery_records)
    positives = _sequence_positive_mask(query_records, gallery_records, candidates)
    similarity = np.asarray(
        [
            [0.2, 100.0, 0.1],
            [0.0, 0.1, 0.9],
        ],
        dtype=np.float32,
    )

    metrics, baseline = _compute_retrieval_metrics(similarity, positives, candidates)

    assert metrics["recall_at_1"] == 1.0
    assert metrics["mean_ap"] == 1.0
    assert baseline["recall_at_1"] < 1.0
