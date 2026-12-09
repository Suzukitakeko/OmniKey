"""OmniKey: Lifecycle-Aware Audiovisual Token Compression for Omni-Modal LLMs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from torch import nn

from ._compat import import_qwen2_5_omni
from .scheduler import build_omnikey_schedule, get_num_layers, solve_modality_schedule

# Standard 28-layer modality retention presets evaluated on Qwen2.5-Omni-7B
BUDGET_PRESETS: Dict[int, Tuple[float, float]] = {
    35: (0.30, 0.65),
    25: (0.20, 0.55),
}


@dataclass
class OmniKeyConfig:
    """Configuration for OmniKey three-stage lifecycle-aware compression."""

    # Target L-layer average retention ratios: (0.30, 0.65) for 35% budget; (0.20, 0.55) for 25% budget
    target_video_ratio: float = 0.20
    target_audio_ratio: float = 0.55

    # Stage I conservative retention ratios (derived from target * scale when None)
    stage1_video_ratio: Optional[float] = None
    stage1_audio_ratio: Optional[float] = None
    video_encoder_scale: float = 1.45
    audio_encoder_scale: float = 1.40

    # Stage II & Stage III lifecycle boundaries (1-based decoder layer indices, Qwen2.5-Omni-7B)
    drop_layers: List[int] = field(default_factory=lambda: [16, 17, 18, 19, 20])
    exit_layer: Optional[int] = 23
    decay_schedule: str = "linear"
    min_post_stage2_ratio: float = 0.02

    # Solved per-step Stage II conditional keep ratios (populated by apply_omnikey)
    video_keep_ratio_list: List[float] = field(default_factory=list)
    audio_keep_ratio_list: List[float] = field(default_factory=list)

    # Stage I intra-chunk spatial-temporal video redundancy parameters
    video_spatial_topk: int = 4
    video_spatial_local_weight: float = 0.25
    video_min_frame_keep: int = 1

    # Stage I intra-chunk audio redundancy parameters
    audio_radius: int = 1
    audio_local_weight: float = 1.0

    # Stage II cross-modal key alignment
    alignment_temp: float = 0.1
    alignment_key_space: str = "pre_rope"   # "pre_rope" | "post_rope"
    alignment_mode: str = "proportional"    # "proportional" | "uniform" | "inverse"

    # Dynamic KV-cache compaction
    prune_kv_stage2: bool = True
    prune_kv_on_exit: bool = True

    @classmethod
    def from_budget(cls, budget: int = 25, **overrides) -> "OmniKeyConfig":
        """Build an OmniKeyConfig for a standard overall AV token budget (25 or 35)."""
        if budget not in BUDGET_PRESETS:
            raise ValueError(
                f"Unsupported budget={budget}; choose from {sorted(BUDGET_PRESETS)} or set explicit ratios."
            )
        vr, ar = BUDGET_PRESETS[budget]
        return cls(target_video_ratio=vr, target_audio_ratio=ar, **overrides)

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


def apply_omnikey(
    model: nn.Module,
    cfg: Optional[OmniKeyConfig] = None,
    pretrained: str = "Qwen2.5-Omni-7B",
) -> Dict:
    """Attach OmniKey lifecycle compression to Qwen2.5-Omni and solve its exact layer schedule."""
    if cfg is None:
        cfg = OmniKeyConfig.from_budget(25)

    (
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniThinkerForConditionalGeneration,
        Qwen2_5OmniThinkerTextModel,
        _,
        _,
    ) = import_qwen2_5_omni()
    from .modeling_qwen2_5_omni import (
        Qwen2_5OmniThinkerForConditionalGeneration_forward_omnikey,
        Qwen2_5OmniThinkerTextModel_forward_omnikey,
    )

    if not isinstance(model, Qwen2_5OmniForConditionalGeneration):
        raise TypeError(f"Expected Qwen2_5OmniForConditionalGeneration, got {type(model).__name__}")

    num_layers = len(model.thinker.model.layers) or get_num_layers(pretrained)
    sched = build_omnikey_schedule(
        num_layers=num_layers,
        target_video_ratio=cfg.target_video_ratio,
        target_audio_ratio=cfg.target_audio_ratio,
        stage1_video_ratio=cfg.stage1_video_ratio,
        stage1_audio_ratio=cfg.stage1_audio_ratio,
        video_encoder_scale=cfg.video_encoder_scale,
        audio_encoder_scale=cfg.audio_encoder_scale,
        drop_layers=cfg.drop_layers,
        exit_layer=cfg.exit_layer,
        decay_schedule=cfg.decay_schedule,
        min_post_stage2_ratio=cfg.min_post_stage2_ratio,
    )
    cfg.stage1_video_ratio = sched["stage1_video_ratio"]
    cfg.stage1_audio_ratio = sched["stage1_audio_ratio"]
    cfg.drop_layers = sched["drop_layers"]
    cfg.video_keep_ratio_list = sched["video_keep_ratio_list"]
    cfg.audio_keep_ratio_list = sched["audio_keep_ratio_list"]

    Qwen2_5OmniThinkerTextModel.forward = Qwen2_5OmniThinkerTextModel_forward_omnikey
    Qwen2_5OmniThinkerForConditionalGeneration.forward = Qwen2_5OmniThinkerForConditionalGeneration_forward_omnikey
    setattr(model.thinker, "omnikey_config", cfg)
    return sched


__all__ = [
    "BUDGET_PRESETS",
    "OmniKeyConfig",
    "apply_omnikey",
    "build_omnikey_schedule",
    "get_num_layers",
    "solve_modality_schedule",
]
