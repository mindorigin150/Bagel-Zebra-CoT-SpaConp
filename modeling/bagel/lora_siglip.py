"""LoRA wrappers for SigLIP ViT — applied to the last *num_layers* encoder layers.

Only the LoRA parameters (lora_a, lora_b) are trainable; the original weights
remain frozen.  This lets the SmoothAP gradient flow through LoRA → ViT while
the rest of the ViT stays fixed.
"""

import math
import torch.nn as nn


class LoRALinear(nn.Module):
    """Standard LoRA wrapper around an existing ``nn.Linear``."""

    def __init__(self, original: nn.Linear, r: int = 4):
        super().__init__()
        self.original = original
        self.lora_a = nn.Linear(original.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, original.in_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.original(x) + self.lora_b(self.lora_a(x))


def apply_lora_to_siglip(vit_model, r: int = 4, num_layers: int = 4):
    """Replace ``q_proj`` and ``v_proj`` in the last *num_layers* SigLIP
    encoder layers with :class:`LoRALinear` wrappers.

    After calling this function the LoRA parameters will have
    ``requires_grad=True`` even when the rest of the ViT is frozen.
    """
    encoder_layers = vit_model.vision_model.encoder.layers  # nn.ModuleList
    for layer in encoder_layers[-num_layers:]:
        attn = layer.self_attn  # SiglipFlashAttention2, inherits SiglipAttention
        attn.q_proj = LoRALinear(attn.q_proj, r=r)
        attn.v_proj = LoRALinear(attn.v_proj, r=r)
