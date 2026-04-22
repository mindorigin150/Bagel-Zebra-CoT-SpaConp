from __future__ import annotations

import torch
from torch import nn


class TransformerDecoupler(nn.Module):
    """Tiny transformer head that splits a frozen feature into content / pose."""
    def __init__(
        self,
        input_dim: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float,
        output_dim: int,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=int(model_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.content_token = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
        self.pose_token = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
        self.content_head = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, output_dim))
        self.pose_head = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, output_dim))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(content_repr, pose_repr)` for one batch of frozen features."""
        if features.dim() == 2:
            # Pooled features arrive as `(batch, dim)`. Converting them to a
            # single-token sequence lets the same module later support token
            # sequences with the exact same forward signature.
            features = features.unsqueeze(1)
        tokens = self.input_proj(features)
        batch_size = tokens.size(0)
        content_token = self.content_token.expand(batch_size, -1, -1)
        pose_token = self.pose_token.expand(batch_size, -1, -1)
        hidden = torch.cat([content_token, pose_token, tokens], dim=1)
        hidden = self.encoder(hidden)
        content = self.content_head(hidden[:, 0])
        pose = self.pose_head(hidden[:, 1])
        return content, pose
