"""OmniKey Stage I: Conservative Intra-Chunk Multimodal Pruning (Pre-LLM).

Removes short-range spatial, temporal, and acoustic redundancy independently within
each synchronized 2-second chunk C_t = [Z_v^(t); Z_a^(t)] without touching attention
maps or requiring training:
  - Video anchor frame F_1: hybrid global-mean + top-k local density + 2D 4-neighbor
    spatial smoothness redundancy score.
  - Video follow-up frame F_2: frame-aligned cosine temporal redundancy against F_1.
  - Residual-evidence cross-allocation distributes deletions between F_1 and F_2.
  - Audio: min-max normalized global mean + local temporal neighborhood redundancy.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def _find_contiguous_segments(positions: torch.Tensor) -> List[torch.Tensor]:
    if positions.numel() == 0:
        return []
    breaks = (positions[1:] - positions[:-1] > 1).nonzero(as_tuple=True)[0] + 1
    starts = torch.cat([positions.new_tensor([0]), breaks])
    ends = torch.cat([breaks, positions.new_tensor([positions.numel()])])
    return [positions[int(s) : int(e)] for s, e in zip(starts, ends)]


def _minmax_normalize_1d(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.numel() <= 1:
        return torch.zeros_like(x)
    lo = x.min()
    hi = x.max()
    span = hi - lo
    if float(span.item()) < eps:
        return torch.zeros_like(x)
    return (x - lo) / (span + eps)


def _spatial_local_neighbor_max_cos(frame_norm: torch.Tensor, h_m: int, w_m: int) -> torch.Tensor:
    """Maximum cosine similarity of each patch to its 4-connected 2D spatial neighbors."""
    n_p, d = frame_norm.shape
    if h_m * w_m != n_p or h_m < 2 or w_m < 2:
        if n_p <= 1:
            return torch.zeros(n_p, device=frame_norm.device, dtype=frame_norm.dtype)
        adj = (frame_norm[:-1] * frame_norm[1:]).sum(dim=-1)
        out = torch.full((n_p,), -1.0, device=frame_norm.device, dtype=frame_norm.dtype)
        out[:-1] = torch.maximum(out[:-1], adj)
        out[1:] = torch.maximum(out[1:], adj)
        return out

    grid = frame_norm.view(h_m, w_m, d)
    max_sim = torch.full((h_m, w_m), -1.0, device=frame_norm.device, dtype=frame_norm.dtype)

    v_sim = (grid[:-1, :, :] * grid[1:, :, :]).sum(dim=-1)
    max_sim[:-1, :] = torch.maximum(max_sim[:-1, :], v_sim)
    max_sim[1:, :] = torch.maximum(max_sim[1:, :], v_sim)

    h_sim = (grid[:, :-1, :] * grid[:, 1:, :]).sum(dim=-1)
    max_sim[:, :-1] = torch.maximum(max_sim[:, :-1], h_sim)
    max_sim[:, 1:] = torch.maximum(max_sim[:, 1:], h_sim)

    return max_sim.reshape(n_p)


def _spatial_topk_density(frame_norm: torch.Tensor, k: int = 4) -> torch.Tensor:
    """Mean top-k cosine similarity of each patch to all other patches in anchor frame F_1."""
    n_p = frame_norm.shape[0]
    if n_p <= 1:
        return torch.zeros(n_p, device=frame_norm.device, dtype=frame_norm.dtype)
    sim = frame_norm @ frame_norm.T
    sim.fill_diagonal_(-2.0)
    kk = min(max(1, int(k)), n_p - 1)
    return torch.topk(sim, k=kk, dim=-1, largest=True).values.mean(dim=-1)


def _prune_video_chunk(
    chunk_embeds: torch.Tensor,
    n_p: int,
    h_m: int,
    w_m: int,
    keep_count: int,
    *,
    spatial_topk: int = 4,
    spatial_local_weight: float = 0.25,
    min_frame_keep: int = 1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Conservative chunk-local video pruning returning keep_mask[n_v]."""
    n_v = chunk_embeds.shape[0]
    device = chunk_embeds.device
    keep_count = max(1, min(int(keep_count), n_v))
    if keep_count >= n_v:
        return torch.ones(n_v, dtype=torch.bool, device=device)

    delete_total = n_v - keep_count
    feats = chunk_embeds.float()
    feats_norm = F.normalize(feats, p=2, dim=-1, eps=eps)

    # Standard 2-frame chunk: Z_v^(t) = [F_1^(t); F_2^(t)]
    if n_p > 0 and n_v == 2 * n_p:
        f1 = feats[:n_p]
        f1_n = feats_norm[:n_p]
        f2_n = feats_norm[n_p:]

        v1_bar = F.normalize(f1.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        c_s_mean = (f1_n * v1_bar).sum(dim=-1)
        c_tau = (f2_n * f1_n).sum(dim=-1)

        # Hybrid spatial redundancy: global frame mean + top-k local density + 2D neighbor smoothness
        dens = _spatial_topk_density(f1_n, k=spatial_topk)
        c_s = 0.5 * c_s_mean + 0.5 * dens
        if spatial_local_weight > 0.0:
            local_s = _spatial_local_neighbor_max_cos(f1_n, h_m, w_m)
            c_s_rank = (1.0 - spatial_local_weight) * c_s + spatial_local_weight * local_s
        else:
            c_s_rank = c_s

        # Residual-evidence cross-allocation (more deletions to the lower-evidence branch)
        e_s = (1.0 - c_s_mean).mean().clamp(min=eps)
        e_tau = (1.0 - c_tau).mean().clamp(min=eps)
        b_s = int(round(delete_total * float((e_tau / (e_s + e_tau + eps)).item())))
        b_tau = delete_total - b_s

        max_del_per_frame = max(0, n_p - min(min_frame_keep, n_p))
        if b_s > max_del_per_frame:
            b_tau += b_s - max_del_per_frame
            b_s = max_del_per_frame
        if b_tau > max_del_per_frame:
            b_s += b_tau - max_del_per_frame
            b_tau = max_del_per_frame
        b_s = max(0, min(b_s, n_p))
        b_tau = max(0, min(b_tau, n_p))
        rem = delete_total - (b_s + b_tau)
        if rem > 0:
            add_tau = min(rem, n_p - b_tau)
            b_tau += add_tau
            rem -= add_tau
            b_s += min(rem, n_p - b_s)

        keep_f1 = torch.ones(n_p, dtype=torch.bool, device=device)
        keep_f2 = torch.ones(n_p, dtype=torch.bool, device=device)
        if b_s > 0:
            drop_s = torch.topk(c_s_rank, k=b_s, largest=True, sorted=False).indices
            keep_f1[drop_s] = False
        if b_tau > 0:
            drop_tau = torch.topk(c_tau, k=b_tau, largest=True, sorted=False).indices
            keep_f2[drop_tau] = False

        return torch.cat([keep_f1, keep_f2], dim=0)

    # Fallback for 1-frame or m-frame trailing chunks
    if n_p > 0 and n_v > n_p and n_v % n_p == 0:
        n_frames = n_v // n_p
        frames_n = feats_norm.view(n_frames, n_p, -1)
        v1_bar = F.normalize(feats[:n_p].mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        c_s = (frames_n[0] * v1_bar).sum(dim=-1)
        c_tau_all = (frames_n[1:] * frames_n[:-1]).sum(dim=-1).reshape(-1)
        scores = torch.cat([c_s, c_tau_all], dim=0)
    else:
        v_bar = F.normalize(feats.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        scores = (feats_norm * v_bar).sum(dim=-1)

    keep_mask = torch.ones(n_v, dtype=torch.bool, device=device)
    drop_idx = torch.topk(scores, k=delete_total, largest=True, sorted=False).indices
    keep_mask[drop_idx] = False
    return keep_mask


def _prune_audio_chunk(
    chunk_embeds: torch.Tensor,
    keep_count: int,
    *,
    radius: int = 1,
    local_weight: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Conservative chunk-local audio pruning combining global and local temporal redundancy."""
    n_a = chunk_embeds.shape[0]
    device = chunk_embeds.device
    keep_count = max(1, min(int(keep_count), n_a))
    if keep_count >= n_a:
        return torch.ones(n_a, dtype=torch.bool, device=device)

    feats = chunk_embeds.float()
    a_norm = F.normalize(feats, p=2, dim=-1, eps=eps)
    a_bar = F.normalize(feats.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)

    sim_global = (a_norm * a_bar).sum(dim=-1)
    r = max(1, int(radius))
    sim_local = torch.full((n_a,), -1.0, device=device, dtype=torch.float32)
    for offset in range(1, min(r, n_a - 1) + 1):
        pair_sim = (a_norm[:-offset] * a_norm[offset:]).sum(dim=-1)
        sim_local[:-offset] = torch.maximum(sim_local[:-offset], pair_sim)
        sim_local[offset:] = torch.maximum(sim_local[offset:], pair_sim)

    redundancy = _minmax_normalize_1d(sim_global, eps=eps) + float(local_weight) * _minmax_normalize_1d(
        sim_local, eps=eps
    )
    keep_idx = torch.topk(redundancy, k=keep_count, largest=False, sorted=False).indices
    keep_mask = torch.zeros(n_a, dtype=torch.bool, device=device)
    keep_mask[keep_idx] = True
    return keep_mask


@torch.no_grad()
def stage1_conservative_chunk_pruning(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    video_token_id: int,
    audio_token_id: int,
    video_grid_thw: Optional[torch.Tensor],
    spatial_merge_unit: int,
    alpha_v: float,
    alpha_a: float,
    *,
    video_spatial_topk: int = 4,
    video_spatial_local_weight: float = 0.25,
    video_min_frame_keep: int = 1,
    audio_radius: int = 1,
    audio_local_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Stage I pre-LLM conservative multimodal chunk pruning (batch_size == 1)."""
    assert inputs_embeds.dim() == 3 and inputs_embeds.shape[0] == 1, "Stage I expects batch_size=1"
    seq_len = input_ids.shape[1]
    device = inputs_embeds.device
    ids = input_ids[0]
    embeds_2d = inputs_embeds[0]
    global_mask = torch.ones(seq_len, dtype=torch.bool, device=device)

    # Video chunk pruning
    if alpha_v < 1.0:
        v_pos = (ids == video_token_id).nonzero(as_tuple=True)[0]
        if v_pos.numel() > 0:
            v_segs = _find_contiguous_segments(v_pos)
            h_m = w_m = n_p = 0
            if video_grid_thw is not None and video_grid_thw.numel() >= 3:
                merge_side = int(round(spatial_merge_unit ** 0.5))
                h_m = int(video_grid_thw[0, 1].item()) // merge_side
                w_m = int(video_grid_thw[0, 2].item()) // merge_side
                n_p = h_m * w_m

            for seg in v_segs:
                keep_n = max(1, min(seg.numel(), round(alpha_v * seg.numel())))
                global_mask[seg] = _prune_video_chunk(
                    embeds_2d.index_select(0, seg),
                    n_p=n_p,
                    h_m=h_m,
                    w_m=w_m,
                    keep_count=keep_n,
                    spatial_topk=video_spatial_topk,
                    spatial_local_weight=video_spatial_local_weight,
                    min_frame_keep=video_min_frame_keep,
                )

    # Audio chunk pruning
    if alpha_a < 1.0:
        a_pos = (ids == audio_token_id).nonzero(as_tuple=True)[0]
        if a_pos.numel() > 0:
            for seg in _find_contiguous_segments(a_pos):
                keep_n = max(1, min(seg.numel(), round(alpha_a * seg.numel())))
                global_mask[seg] = _prune_audio_chunk(
                    embeds_2d.index_select(0, seg),
                    keep_count=keep_n,
                    radius=audio_radius,
                    local_weight=audio_local_weight,
                )

    return inputs_embeds, global_mask
