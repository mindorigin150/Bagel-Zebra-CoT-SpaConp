"""Generation-side SmoothAP loss.

Inherits from :class:`SmoothAPLoss` and reuses all chunking, temperature
scheduling, and AP computation logic.  The only difference is the data source:
reads from ``loss_raw["gen_smoothap"]`` instead of ``loss_raw["smoothap"]``.
"""

from train.losses import register_loss
from train.losses.smoothap_loss import SmoothAPLoss


@register_loss("gen_smoothap")
class GenSmoothAPLoss(SmoothAPLoss):
    """Smooth Average-Precision loss applied to generation-side features.

    Config keys are identical to ``SmoothAPLoss`` (temperature, pos_thresh,
    neg_thresh, chunk_size, max_pos_per_chunk, max_neg_per_pos, temp_schedule,
    etc.).
    """

    def compute(self, loss_raw: dict, context: dict):
        gen_data = loss_raw.get("gen_smoothap")
        if gen_data is None:
            return None
        # Reuse parent's compute by swapping the data source key
        modified_raw = {**loss_raw, 'smoothap': gen_data}
        return super().compute(modified_raw, context)
