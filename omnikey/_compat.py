"""Compatibility layer for importing Qwen2.5-Omni classes from Transformers or custom modules."""
from __future__ import annotations


def import_qwen2_5_omni():
    """Import Qwen2.5-Omni modeling symbols from HuggingFace Transformers (with local fallback)."""
    try:
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniThinkerCausalLMOutputWithPast,
            Qwen2_5OmniThinkerForConditionalGeneration,
            Qwen2_5OmniThinkerTextModel,
            apply_multimodal_rotary_pos_emb,
        )
    except ImportError:
        from models.qwen2_5_omni.modeling_qwen2_5_omni import (
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniThinkerCausalLMOutputWithPast,
            Qwen2_5OmniThinkerForConditionalGeneration,
            Qwen2_5OmniThinkerTextModel,
            apply_multimodal_rotary_pos_emb,
        )
    return (
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniThinkerForConditionalGeneration,
        Qwen2_5OmniThinkerTextModel,
        Qwen2_5OmniThinkerCausalLMOutputWithPast,
        apply_multimodal_rotary_pos_emb,
    )
