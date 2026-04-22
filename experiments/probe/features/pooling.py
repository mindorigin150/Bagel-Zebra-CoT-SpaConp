from __future__ import annotations

from typing import Dict

import torch

from experiments.probe.schemas import EncodedStates


def _iter_layer_states(encoded: EncodedStates) -> Dict[int, torch.Tensor]:
    """Create a layer-id to hidden-state mapping for one encoded sample."""
    layer_map = {}
    for layer_idx, hidden_state in zip(
        encoded.intermediate_hidden_layers,
        encoded.intermediate_hidden_states,
    ):
        layer_map[int(layer_idx)] = hidden_state
    return layer_map


def mean_pool_hidden_state(hidden_state: torch.Tensor, token_indexes: torch.Tensor) -> torch.Tensor:
    """Average selected token states into one fixed-width feature vector."""
    if token_indexes.numel() == 0:
        raise ValueError("Cannot pool an empty token index set")
    return hidden_state[token_indexes].mean(dim=0)


def build_pooled_feature_map(
    encoded: EncodedStates,
    token_group: str,
    include_last_hidden_state: bool = True,
) -> Dict[int | str, torch.Tensor]:
    """Pool one token group across all captured layers.

    Probe experiments now operate directly on intermediate hidden states.
    That means the token group must correspond to a real token family already
    present in `encoded.token_index_map`, such as `text`, `vit`, or `vae`.
    """
    if token_group not in encoded.token_index_map:
        raise KeyError(f"Token group {token_group} not present in encoded states")

    token_indexes = encoded.token_index_map[token_group]
    pooled = {}
    layer_map = _iter_layer_states(encoded)
    for layer_idx, hidden_state in layer_map.items():
        pooled[layer_idx] = hidden_state[token_indexes].mean(dim=0)

    if include_last_hidden_state:
        pooled["last"] = encoded.last_hidden_state[token_indexes].mean(dim=0)

    return pooled
