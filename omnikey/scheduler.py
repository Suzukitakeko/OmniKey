"""Exact layer-weighted token budget scheduler for OmniKey."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

_MODEL_NUM_LAYERS = {
    "Qwen2.5-Omni-7B": 28,
    "Qwen2.5-Omni-3B": 36,
}


def get_num_layers(model_name_or_path: str, default: int = 28) -> int:
    for key, n in _MODEL_NUM_LAYERS.items():
        if key in str(model_name_or_path):
            return n
    return default


def _decay_weights(n_steps: int, schedule: str) -> List[float]:
    if n_steps <= 0:
        return []
    if schedule == "linear":
        return [float(i + 1) for i in range(n_steps)]
    if schedule == "uniform":
        return [1.0 for _ in range(n_steps)]
    if schedule == "exp":
        return [math.exp(i) for i in range(n_steps)]
    if schedule == "sqrt":
        return [math.sqrt(i + 1) for i in range(n_steps)]
    if schedule == "rev_linear":
        return [float(n_steps - i) for i in range(n_steps)]
    if schedule == "concave":
        return [float((i + 1) ** 2) for i in range(n_steps)]
    raise ValueError(f"Unknown decay schedule: {schedule}")


def solve_modality_schedule(
    num_layers: int,
    target_avg_ratio: float,
    stage1_ratio: float,
    drop_layers: List[int],
    exit_layer: Optional[int],
    decay_schedule: str = "linear",
    min_post_stage2_ratio: float = 0.02,
) -> Tuple[List[float], List[float], float]:
    """Solve Stage II conditional keep ratios so the exact L-layer average matches target_avg_ratio.

    Layer indexing convention (1-based):
      - Layers 1..d_0 run at `stage1_ratio`.
      - After layer d_i (1-based), tokens are pruned to level_{i+1}.
      - After `exit_layer` (1-based), all remaining AV tokens exit (level = 0).
      - Remaining layers (exit_layer+1 .. num_layers) execute on text tokens only.
    """
    L = int(num_layers)
    remove_layer = min(int(exit_layer), L) if exit_layer is not None else L
    filtered_drops = sorted(d for d in drop_layers if 1 <= int(d) < remove_layer)
    n_drops = len(filtered_drops)

    boundaries = [0] + filtered_drops + [remove_layer]
    seg_lens = [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)]
    target_sum = float(target_avg_ratio) * L
    enc = min(1.0, max(1e-4, float(stage1_ratio)))

    if n_drops == 0:
        achieved = (seg_lens[0] * enc) / L
        return [], [], achieved

    if decay_schedule == "geometric":
        def eval_geo(k: float) -> float:
            rem = enc
            total = seg_lens[0] * rem
            for i in range(n_drops):
                rem = max(rem * k, min_post_stage2_ratio)
                total += seg_lens[i + 1] * rem
            return total

        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if eval_geo(mid) < target_sum:
                lo = mid
            else:
                hi = mid
        k_opt = 0.5 * (lo + hi)
        levels = [enc]
        rem = enc
        for _ in range(n_drops):
            rem = max(rem * k_opt, min_post_stage2_ratio)
            levels.append(rem)
    else:
        raw_w = _decay_weights(n_drops, decay_schedule)
        w_sum = sum(raw_w)
        delta_norm = [w / w_sum for w in raw_w]
        max_drop = max(0.0, enc - min_post_stage2_ratio)

        def eval_additive(total_drop: float) -> float:
            rem = enc
            total = seg_lens[0] * rem
            for i in range(n_drops):
                rem = max(rem - total_drop * delta_norm[i], min_post_stage2_ratio)
                total += seg_lens[i + 1] * rem
            return total

        f0 = eval_additive(0.0)
        fmax = eval_additive(max_drop)
        if target_sum >= f0:
            total_drop = 0.0
        elif target_sum <= fmax:
            total_drop = max_drop
        else:
            lo, hi = 0.0, max_drop
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if eval_additive(mid) > target_sum:
                    lo = mid
                else:
                    hi = mid
            total_drop = 0.5 * (lo + hi)

        levels = [enc]
        rem = enc
        for i in range(n_drops):
            rem = max(rem - total_drop * delta_norm[i], min_post_stage2_ratio)
            levels.append(rem)

    cond_keep = [
        levels[i + 1] / levels[i] if levels[i] > 1e-12 else 0.0
        for i in range(n_drops)
    ]
    achieved_sum = sum(seg_lens[i] * levels[i] for i in range(len(seg_lens)))
    return cond_keep, levels[1:], achieved_sum / L


def build_omnikey_schedule(
    num_layers: int,
    target_video_ratio: float,
    target_audio_ratio: float,
    stage1_video_ratio: Optional[float] = None,
    stage1_audio_ratio: Optional[float] = None,
    video_encoder_scale: float = 1.45,
    audio_encoder_scale: float = 1.40,
    drop_layers: Optional[List[int]] = None,
    exit_layer: Optional[int] = 23,
    decay_schedule: str = "linear",
    min_post_stage2_ratio: float = 0.02,
) -> Dict:
    """Build complete OmniKey lifecycle schedule for a given target budget."""
    if drop_layers is None:
        drop_layers = [16, 17, 18, 19, 20]

    alpha_v = (
        float(stage1_video_ratio)
        if stage1_video_ratio is not None
        else min(1.0, float(target_video_ratio) * float(video_encoder_scale))
    )
    alpha_a = (
        float(stage1_audio_ratio)
        if stage1_audio_ratio is not None
        else min(1.0, float(target_audio_ratio) * float(audio_encoder_scale))
    )

    v_cond, v_levels, v_avg = solve_modality_schedule(
        num_layers=num_layers,
        target_avg_ratio=target_video_ratio,
        stage1_ratio=alpha_v,
        drop_layers=drop_layers,
        exit_layer=exit_layer,
        decay_schedule=decay_schedule,
        min_post_stage2_ratio=min_post_stage2_ratio,
    )
    a_cond, a_levels, a_avg = solve_modality_schedule(
        num_layers=num_layers,
        target_avg_ratio=target_audio_ratio,
        stage1_ratio=alpha_a,
        drop_layers=drop_layers,
        exit_layer=exit_layer,
        decay_schedule=decay_schedule,
        min_post_stage2_ratio=min_post_stage2_ratio,
    )

    remove_layer = min(int(exit_layer), int(num_layers)) if exit_layer is not None else int(num_layers)
    active_drops = sorted(d for d in drop_layers if 1 <= int(d) < remove_layer)

    return {
        "num_layers": int(num_layers),
        "target_video_ratio": float(target_video_ratio),
        "target_audio_ratio": float(target_audio_ratio),
        "stage1_video_ratio": float(alpha_v),
        "stage1_audio_ratio": float(alpha_a),
        "drop_layers": active_drops,
        "exit_layer": int(exit_layer) if exit_layer is not None else None,
        "decay_schedule": decay_schedule,
        "video_keep_ratio_list": v_cond,
        "audio_keep_ratio_list": a_cond,
        "video_abs_levels": v_levels,
        "audio_abs_levels": a_levels,
        "planned_video_avg_ratio": float(v_avg),
        "planned_audio_avg_ratio": float(a_avg),
    }
