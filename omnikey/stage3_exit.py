"""OmniKey Stage III: Late Audiovisual Exit (X_{l_exit+1} = T_{l_exit})."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .stage2_progressive import apply_token_dropping


@torch.no_grad()
def stage3_late_audiovisual_exit(
    hidden_states: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    cache_position: torch.Tensor,
    past_key_values,
    layer_idx: int,
    text_token_mask: torch.Tensor,
    prune_kv_on_exit: bool = True,
):
    """Remove all remaining audiovisual states after exit_layer, keeping text tokens only."""
    global_keep_mask = text_token_mask
    if bool(global_keep_mask.all()):
        return (
            hidden_states,
            causal_mask,
            position_ids,
            position_embeddings,
            cache_position,
            past_key_values,
            global_keep_mask,
        )

    (
        hidden_states,
        causal_mask,
        position_ids,
        position_embeddings,
        cache_position,
        past_key_values,
    ) = apply_token_dropping(
        hidden_states=hidden_states,
        keep_mask=global_keep_mask,
        causal_mask=causal_mask,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
        cache_position=cache_position,
        past_key_values=past_key_values,
        num_layers_to_prune=layer_idx,
        prune_kv_cache=prune_kv_on_exit,
    )
    return (
        hidden_states,
        causal_mask,
        position_ids,
        position_embeddings,
        cache_position,
        past_key_values,
        global_keep_mask,
    )
