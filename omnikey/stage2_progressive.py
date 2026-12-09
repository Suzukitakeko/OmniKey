"""OmniKey Stage II: Progressive Lifecycle Selection (Middle Layers L16-L20).

Reads current-layer keys directly from DynamicCache and recovers pre-M-RoPE keys via exact
orthogonal M-RoPE inversion with zero attention-map materialization (100% FlashAttention-2 native):
  1. Reconstruct active synchronized audiovisual chunks C_{l,t} = V_{l,t} U A_{l,t}.
  2. Compute Layer-16 per-chunk audio-visual pre-M-RoPE key alignment q_{16,t} averaged across KV heads.
  3. Allocate exact integer per-chunk budgets M_{l,t} via temperature-scaled softmax.
  4. Rank tokens within each chunk by inverse L2 key norm (1 / ||k_i||_2) and compact
     hidden states, M-RoPE embeddings, and KV cache in lockstep.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ._compat import import_qwen2_5_omni
from .stage1_chunk_pruning import _find_contiguous_segments

_CHUNK_ALIGNMENT_SCORES_CACHE = "_omnikey_cached_chunk_alignment_scores"
_TOKEN_CHUNK_IDS_CACHE = "_omnikey_cached_token_chunk_ids"
_NUM_CHUNKS_CACHE = "_omnikey_num_chunks"


def apply_token_dropping(
    hidden_states: torch.Tensor,
    keep_mask: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    cache_position: torch.Tensor,
    past_key_values,
    num_layers_to_prune: int,
    prune_kv_cache: bool = True,
):
    """Compact hidden states, M-RoPE embeddings, causal mask, and KV cache via keep_mask."""
    keep_indices = keep_mask.nonzero(as_tuple=True)[0]

    hidden_states = hidden_states[:, keep_indices, :]
    position_ids = position_ids[:, :, keep_indices]
    cos, sin = position_embeddings
    position_embeddings = (cos[:, :, keep_indices, :], sin[:, :, keep_indices, :])
    cache_position = cache_position[keep_indices]

    if causal_mask is not None:
        if isinstance(causal_mask, dict):
            pruned_map = {}
            for k, m in causal_mask.items():
                if m is None:
                    pruned_map[k] = None
                elif m.dim() == 4:
                    pruned_map[k] = m[:, :, keep_indices, :][:, :, :, keep_indices]
                elif m.dim() == 2:
                    pruned_map[k] = m[:, keep_indices]
                else:
                    pruned_map[k] = m
            causal_mask = pruned_map
        elif causal_mask.dim() == 4:
            causal_mask = causal_mask[:, :, keep_indices, :][:, :, :, keep_indices]
        elif causal_mask.dim() == 2:
            causal_mask = causal_mask[:, keep_indices]

    if prune_kv_cache and past_key_values is not None:
        if hasattr(past_key_values, "layers"):
            max_layers = min(num_layers_to_prune + 1, len(past_key_values.layers))
            for i in range(max_layers):
                layer_cache = past_key_values.layers[i]
                if layer_cache.get_seq_length() == 0:
                    continue
                layer_cache.keys = layer_cache.keys[:, :, keep_indices, :]
                layer_cache.values = layer_cache.values[:, :, keep_indices, :]
        elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            max_layers = min(num_layers_to_prune + 1, len(past_key_values.key_cache))
            for i in range(max_layers):
                if past_key_values.key_cache[i] is None:
                    continue
                past_key_values.key_cache[i] = past_key_values.key_cache[i][:, :, keep_indices, :]
                past_key_values.value_cache[i] = past_key_values.value_cache[i][:, :, keep_indices, :]
            if hasattr(past_key_values, "_seen_tokens"):
                n_dropped = int((~keep_mask).sum().item())
                past_key_values._seen_tokens = max(0, past_key_values._seen_tokens - n_dropped)

    return hidden_states, causal_mask, position_ids, position_embeddings, cache_position, past_key_values


def _get_cache_layer_keys(past_key_values, layer_idx: int) -> Optional[torch.Tensor]:
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "layers"):
        if layer_idx < len(past_key_values.layers):
            keys = getattr(past_key_values.layers[layer_idx], "keys", None)
            if keys is not None and keys.numel() > 0:
                return keys
        return None
    if hasattr(past_key_values, "key_cache"):
        if layer_idx < len(past_key_values.key_cache):
            keys = past_key_values.key_cache[layer_idx]
            if keys is not None and keys.numel() > 0:
                return keys
    return None


def _get_mrope_section(decoder_layer) -> List[int]:
    attn = decoder_layer.self_attn
    rope_scaling = getattr(attn, "rope_scaling", None) or getattr(
        getattr(attn, "config", None), "rope_scaling", None
    )
    return rope_scaling["mrope_section"]


def get_current_layer_keys(
    hidden_states: torch.Tensor,
    decoder_layer,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    past_key_values,
    layer_idx: int,
) -> Tuple[torch.Tensor, int]:
    """Read current-layer post-M-RoPE keys from KV cache (shape: [seq_len, kv_heads, head_dim])."""
    seq_len = hidden_states.shape[1]
    cached = _get_cache_layer_keys(past_key_values, layer_idx)
    if cached is not None and cached.dim() == 4 and cached.shape[0] == 1 and cached.shape[-2] == seq_len:
        return cached[0].transpose(0, 1).contiguous().float(), int(cached.shape[1])

    # Fallback when use_cache=False
    _, _, _, _, apply_multimodal_rotary_pos_emb = import_qwen2_5_omni()
    attn = decoder_layer.self_attn
    normed = decoder_layer.input_layernorm(hidden_states)
    bsz, slen, _ = normed.shape
    k = attn.k_proj(normed).view(bsz, slen, -1, attn.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    _, k = apply_multimodal_rotary_pos_emb(k, k, cos, sin, _get_mrope_section(decoder_layer))
    return k[0].transpose(0, 1).contiguous().float(), int(k.shape[1])


def _keep_count(n_tokens: int, keep_ratio: float) -> int:
    if n_tokens <= 0:
        return 0
    return max(1, min(int(n_tokens), round(float(keep_ratio) * int(n_tokens))))


def build_temporal_chunks(
    video_token_mask: torch.Tensor,
    audio_token_mask: torch.Tensor,
) -> List[Dict[str, Optional[torch.Tensor]]]:
    v_segs = _find_contiguous_segments(video_token_mask.nonzero(as_tuple=True)[0])
    a_segs = _find_contiguous_segments(audio_token_mask.nonzero(as_tuple=True)[0])
    chunks: List[Dict[str, Optional[torch.Tensor]]] = []
    n_pair = min(len(v_segs), len(a_segs))
    for i in range(n_pair):
        chunks.append({"video_positions": v_segs[i], "audio_positions": a_segs[i]})
    for i in range(n_pair, len(v_segs)):
        chunks.append({"video_positions": v_segs[i], "audio_positions": None})
    for i in range(n_pair, len(a_segs)):
        chunks.append({"video_positions": None, "audio_positions": a_segs[i]})
    return chunks


def unapply_mrope_keys(
    keys_by_head: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    mrope_section: List[int],
) -> torch.Tensor:
    """Invert Qwen2.5-Omni 3D M-RoPE rotation on post-M-RoPE keys [seq_len, kv_heads, head_dim]."""
    cos, sin = position_embeddings
    mrope_sec = list(mrope_section) * 2
    cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_sec, dim=-1))], dim=-1)[0].unsqueeze(1).float()
    sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_sec, dim=-1))], dim=-1)[0].unsqueeze(1).float()
    k = keys_by_head.float()
    half = k.shape[-1] // 2
    rot_half_k = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (k * cos_m) - (rot_half_k * sin_m)


def compute_chunk_alignment_scores(
    keys_by_head: torch.Tensor,
    token_chunk_ids: torch.Tensor,
    video_token_mask: torch.Tensor,
    audio_token_mask: torch.Tensor,
    num_chunks: int,
) -> torch.Tensor:
    """Compute per-chunk audio-visual key cosine alignment q_{l,t} averaged across KV heads."""
    device = keys_by_head.device
    if num_chunks <= 0:
        return torch.empty(0, device=device, dtype=torch.float32)

    v_pos = video_token_mask.nonzero(as_tuple=True)[0]
    a_pos = audio_token_mask.nonzero(as_tuple=True)[0]
    if v_pos.numel() == 0 or a_pos.numel() == 0:
        return torch.zeros(num_chunks, device=device, dtype=torch.float32)

    num_kv_heads, head_dim = keys_by_head.shape[1], keys_by_head.shape[2]

    def modality_means(positions: torch.Tensor):
        cids = token_chunk_ids[positions]
        sums = torch.zeros((num_chunks, num_kv_heads, head_dim), device=device, dtype=torch.float32)
        sums.index_add_(0, cids, keys_by_head.index_select(0, positions))
        counts = torch.bincount(cids, minlength=num_chunks).float()
        return sums / counts.clamp_min(1.0).view(-1, 1, 1), counts

    v_means, v_counts = modality_means(v_pos)
    a_means, a_counts = modality_means(a_pos)
    scores = F.cosine_similarity(v_means, a_means, dim=-1, eps=1e-6).mean(dim=-1)

    both_present = (v_counts > 0) & (a_counts > 0)
    if both_present.any():
        fallback = scores[both_present].mean()
        return torch.where(both_present, scores, fallback.expand_as(scores))
    return torch.zeros_like(scores)


def allocate_chunk_budgets(
    scores: torch.Tensor,
    capacities: torch.Tensor,
    total_budget: int,
    *,
    temp: float = 0.1,
    alignment_mode: str = "proportional",
) -> torch.Tensor:
    """Softmax alignment allocation with exact integer conservation and score-ordered spillover."""
    capacities = capacities.long()
    total_cap = int(capacities.sum().item())
    total_budget = max(0, min(int(total_budget), total_cap))
    budgets = torch.zeros_like(capacities)
    if total_budget <= 0 or capacities.numel() == 0:
        return budgets

    valid = capacities > 0
    if int(valid.sum().item()) == 0:
        return budgets

    s = torch.where(torch.isnan(scores.float()), torch.zeros_like(scores.float()), scores.float())
    if alignment_mode == "uniform":
        s = torch.zeros_like(s)
    elif alignment_mode == "inverse":
        s = -s
    elif alignment_mode != "proportional":
        raise ValueError(f"Unknown alignment_mode: {alignment_mode}")

    weights = torch.zeros_like(s, dtype=torch.float32)
    weights[valid] = F.softmax(s[valid] / max(float(temp), 1e-4), dim=0)

    raw = weights * total_budget
    add = torch.minimum(torch.floor(raw).long(), capacities)
    remaining = total_budget - int(add.sum().item())

    if remaining > 0:
        can_add = add < capacities
        frac = raw - add.float()
        positive = can_add & (frac > 0)
        first_round = min(remaining, int(positive.sum().item()))
        if first_round > 0:
            prio = frac.masked_fill(~positive, float("-inf"))
            order = torch.argsort(prio, descending=True, stable=True)
            add[order[:first_round]] += 1
            remaining -= first_round

    if remaining > 0:
        res_cap = capacities - add
        score_order = torch.argsort(s, descending=True, stable=True)
        res_ordered = res_cap[score_order]
        cap_before = res_ordered.cumsum(dim=0) - res_ordered
        bulk = torch.minimum((remaining - cap_before).clamp_min(0), res_ordered)
        add.scatter_add_(0, score_order, bulk)

    return budgets + add


def compute_inverse_key_norm_scores(keys_by_head: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute per-token inverse L2 key norm importance 1 / ||k_i||_2."""
    flat_k = keys_by_head.reshape(keys_by_head.shape[0], -1)
    return 1.0 / flat_k.norm(p=2, dim=-1).clamp(min=eps)


def _select_topk_stable(positions: torch.Tensor, scores: torch.Tensor, k: int) -> torch.Tensor:
    k = max(0, min(int(k), int(positions.numel())))
    if k <= 0:
        return positions.new_empty(0)
    if k >= positions.numel():
        return positions
    adjusted = scores.double() - positions.double() * 1e-9
    idx = torch.topk(adjusted, k=k, largest=True, sorted=False).indices
    return positions[idx]


@torch.no_grad()
def stage2_progressive_selection(
    hidden_states: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    cache_position: torch.Tensor,
    past_key_values,
    layer_idx: int,
    decoder_layers,
    state_cfg: Dict,
    audio_token_mask: torch.Tensor,
    video_token_mask: torch.Tensor,
    text_token_mask: torch.Tensor,
):
    """Execute one OmniKey Stage II progressive selection step at `layer_idx` (0-based)."""
    drop_step = state_cfg["drop_layers"].index(layer_idx + 1)
    v_ratio = float(state_cfg["video_keep_ratio_list"][drop_step])
    a_ratio = float(state_cfg["audio_keep_ratio_list"][drop_step])

    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    global_keep_mask = torch.ones(seq_len, dtype=torch.bool, device=device)

    n_video = int(video_token_mask.sum().item())
    n_audio = int(audio_token_mask.sum().item())
    total_av_keep = _keep_count(n_video, v_ratio) + _keep_count(n_audio, a_ratio)
    if n_video + n_audio == 0 or total_av_keep >= n_video + n_audio:
        return (
            hidden_states,
            causal_mask,
            position_ids,
            position_embeddings,
            cache_position,
            past_key_values,
            global_keep_mask,
        )

    keys_by_head, _ = get_current_layer_keys(
        hidden_states=hidden_states,
        decoder_layer=decoder_layers[layer_idx],
        position_embeddings=position_embeddings,
        past_key_values=past_key_values,
        layer_idx=layer_idx,
    )

    temp = float(state_cfg.get("alignment_temp", 0.1))
    key_space = str(state_cfg.get("alignment_key_space", "pre_rope"))
    alignment_mode = str(state_cfg.get("alignment_mode", "proportional"))
    prune_kv = bool(state_cfg.get("prune_kv_stage2", True))

    cached_scores = state_cfg.get(_CHUNK_ALIGNMENT_SCORES_CACHE)
    token_chunk_ids = state_cfg.get(_TOKEN_CHUNK_IDS_CACHE)
    num_chunks_total = state_cfg.get(_NUM_CHUNKS_CACHE, 0)

    if token_chunk_ids is None:
        chunks = build_temporal_chunks(video_token_mask, audio_token_mask)
        if not chunks:
            return (
                hidden_states,
                causal_mask,
                position_ids,
                position_embeddings,
                cache_position,
                past_key_values,
                global_keep_mask,
            )
        num_chunks_total = len(chunks)
        token_chunk_ids = torch.full((seq_len,), -1, dtype=torch.long, device=device)
        for cid, ch in enumerate(chunks):
            if ch["video_positions"] is not None:
                token_chunk_ids[ch["video_positions"]] = cid
            if ch["audio_positions"] is not None:
                token_chunk_ids[ch["audio_positions"]] = cid
        state_cfg[_TOKEN_CHUNK_IDS_CACHE] = token_chunk_ids
        state_cfg[_NUM_CHUNKS_CACHE] = num_chunks_total
        active_chunk_ids = torch.arange(num_chunks_total, device=device, dtype=torch.long)
    else:
        modal_mask = video_token_mask | audio_token_mask
        active_chunk_ids = torch.unique(token_chunk_ids[modal_mask], sorted=True)
        chunks = []
        for cid in active_chunk_ids.unbind():
            cm = token_chunk_ids == cid
            vp = (cm & video_token_mask).nonzero(as_tuple=True)[0]
            ap = (cm & audio_token_mask).nonzero(as_tuple=True)[0]
            chunks.append(
                {
                    "video_positions": vp if vp.numel() > 0 else None,
                    "audio_positions": ap if ap.numel() > 0 else None,
                }
            )

    if cached_scores is None:
        if key_space == "pre_rope":
            align_keys = unapply_mrope_keys(
                keys_by_head, position_embeddings, _get_mrope_section(decoder_layers[layer_idx])
            )
        elif key_space == "post_rope":
            align_keys = keys_by_head
        else:
            raise ValueError(f"Unknown alignment_key_space: {key_space}")
        cached_scores = compute_chunk_alignment_scores(
            keys_by_head=align_keys,
            token_chunk_ids=token_chunk_ids,
            video_token_mask=video_token_mask,
            audio_token_mask=audio_token_mask,
            num_chunks=num_chunks_total,
        )
        state_cfg[_CHUNK_ALIGNMENT_SCORES_CACHE] = cached_scores

    scores_active = cached_scores.index_select(0, active_chunk_ids)
    token_scores = compute_inverse_key_norm_scores(keys_by_head)

    av_caps = torch.tensor(
        [
            (int(ch["video_positions"].numel()) if ch["video_positions"] is not None else 0)
            + (int(ch["audio_positions"].numel()) if ch["audio_positions"] is not None else 0)
            for ch in chunks
        ],
        dtype=torch.long,
        device=device,
    )
    chunk_budgets = allocate_chunk_budgets(
        scores_active, av_caps, total_av_keep, temp=temp, alignment_mode=alignment_mode
    )

    selected_parts: List[torch.Tensor] = []
    for ch, budget in zip(chunks, chunk_budgets.tolist()):
        if budget <= 0:
            continue
        parts = [p for p in (ch["video_positions"], ch["audio_positions"]) if p is not None]
        if not parts:
            continue
        cpos = torch.cat(parts, dim=0)
        selected_parts.append(_select_topk_stable(cpos, token_scores.index_select(0, cpos), budget))

    av_positions = (video_token_mask | audio_token_mask).nonzero(as_tuple=True)[0]
    av_keep_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    if selected_parts:
        av_keep_mask[torch.cat(selected_parts, dim=0)] = True
    global_keep_mask[av_positions[~av_keep_mask[av_positions]]] = False
    state_cfg[_TOKEN_CHUNK_IDS_CACHE] = token_chunk_ids[global_keep_mask]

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
        prune_kv_cache=prune_kv,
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
