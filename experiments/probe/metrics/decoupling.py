from __future__ import annotations


def compute_decoupling_gaps(
    retrieval_s: float,
    retrieval_r: float,
    pose_acc_r: float,
    pose_acc_s: float,
) -> dict[str, float]:
    """Compute the two headline decoupling gaps used by the probe write-up."""
    return {
        "content_gap": float(retrieval_s - retrieval_r),
        "pose_gap": float(pose_acc_r - pose_acc_s),
    }
