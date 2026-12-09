"""Qwen2.5-Omni Thinker & TextModel forward patches for OmniKey.

100% FlashAttention-2 native: never materializes quadratic attention maps in the vision
encoder, audio encoder, or LLM decoder. Compatible with both HuggingFace Transformers
4.51 (`_update_causal_mask`) and 4.53+ (`create_causal_mask`). Records exact per-layer
token retention traces in `model.thinker.model._omnikey_last_trace`.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast

from ._compat import import_qwen2_5_omni
from .stage1_chunk_pruning import stage1_conservative_chunk_pruning
from .stage2_progressive import stage2_progressive_selection
from .stage3_exit import stage3_late_audiovisual_exit


def _build_causal_mask(
    model,
    attention_mask: Optional[torch.Tensor],
    inputs_embeds: torch.Tensor,
    cache_position: torch.Tensor,
    past_key_values,
    position_ids: torch.Tensor,
    output_attentions: bool,
):
    """Build causal mask cleanly across Transformers 4.51 and 4.53+ APIs."""
    if hasattr(model, "_update_causal_mask"):
        return model._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

    if isinstance(attention_mask, dict):
        return attention_mask

    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
    mask_kwargs = {
        "config": model.config,
        "input_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache_position": cache_position,
        "past_key_values": past_key_values,
        "position_ids": text_position_ids,
    }
    causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
    if getattr(model, "has_sliding_layers", False):
        causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    return causal_mask_mapping


def Qwen2_5OmniThinkerTextModel_forward_omnikey(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Union[Tuple, BaseModelOutputWithPast]:
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if self.gradient_checkpointing and self.training and use_cache:
        use_cache = False

    if use_cache and past_key_values is None and not torch.jit.is_tracing():
        past_key_values = DynamicCache()

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    elif position_ids.dim() == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        position_ids = position_ids[1:]

    causal_mask = _build_causal_mask(
        self,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        past_key_values=past_key_values,
        position_ids=position_ids,
        output_attentions=output_attentions,
    )

    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = past_key_values

    state_cfg = getattr(self, "_omnikey_state", None)
    is_prefill = state_cfg is not None and (cache_position is not None and int(cache_position[0].item()) == 0)

    layer_v_counts: List[int] = []
    layer_a_counts: List[int] = []
    layer_t_counts: List[int] = []
    drop_events: List[Tuple[int, int]] = []

    if is_prefill and cache_position.numel() != hidden_states.shape[1]:
        cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device, dtype=cache_position.dtype)

    for layer_idx, decoder_layer in enumerate(self.layers):
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if is_prefill:
            layer_v_counts.append(int(self._omnikey_video_mask.sum().item()))
            layer_a_counts.append(int(self._omnikey_audio_mask.sum().item()))
            layer_t_counts.append(int(self._omnikey_text_mask.sum().item()))

        if isinstance(causal_mask, dict):
            layer_attn_mask = causal_mask[getattr(decoder_layer, "attention_type", "full_attention")]
            layer_pos_ids = position_ids[0]
        else:
            layer_attn_mask = causal_mask
            layer_pos_ids = position_ids

        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=layer_attn_mask,
            position_ids=layer_pos_ids,
            past_key_value=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = layer_outputs[0]

        if use_cache:
            cache_idx = 2 if output_attentions else 1
            if len(layer_outputs) > cache_idx:
                next_decoder_cache = layer_outputs[cache_idx]
            else:
                next_decoder_cache = past_key_values
        if output_attentions and len(layer_outputs) > 1:
            all_self_attns += (layer_outputs[1],)

        if is_prefill:
            seq_before = hidden_states.shape[1]
            keep_mask = None

            # Stage II: Progressive lifecycle selection (L16..L20)
            if (layer_idx + 1) in state_cfg["drop_layers"]:
                (
                    hidden_states,
                    causal_mask,
                    position_ids,
                    position_embeddings,
                    cache_position,
                    past_key_values,
                    keep_mask,
                ) = stage2_progressive_selection(
                    hidden_states=hidden_states,
                    causal_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    layer_idx=layer_idx,
                    decoder_layers=self.layers,
                    state_cfg=state_cfg,
                    audio_token_mask=self._omnikey_audio_mask,
                    video_token_mask=self._omnikey_video_mask,
                    text_token_mask=self._omnikey_text_mask,
                )

            # Stage III: Late audiovisual exit (L23)
            exit_layer = state_cfg.get("exit_layer")
            if exit_layer is not None and (layer_idx + 1) == exit_layer:
                if keep_mask is not None and hidden_states.shape[1] < seq_before:
                    self._omnikey_audio_mask = self._omnikey_audio_mask[keep_mask]
                    self._omnikey_video_mask = self._omnikey_video_mask[keep_mask]
                    self._omnikey_text_mask = self._omnikey_text_mask[keep_mask]
                    drop_events.append((layer_idx, hidden_states.shape[1]))
                    seq_before = hidden_states.shape[1]
                (
                    hidden_states,
                    causal_mask,
                    position_ids,
                    position_embeddings,
                    cache_position,
                    past_key_values,
                    keep_mask,
                ) = stage3_late_audiovisual_exit(
                    hidden_states=hidden_states,
                    causal_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    layer_idx=layer_idx,
                    text_token_mask=self._omnikey_text_mask,
                    prune_kv_on_exit=bool(state_cfg.get("prune_kv_on_exit", True)),
                )

            if keep_mask is not None and hidden_states.shape[1] < seq_before:
                self._omnikey_audio_mask = self._omnikey_audio_mask[keep_mask]
                self._omnikey_video_mask = self._omnikey_video_mask[keep_mask]
                self._omnikey_text_mask = self._omnikey_text_mask[keep_mask]
                drop_events.append((layer_idx, hidden_states.shape[1]))

    if is_prefill:
        self._omnikey_last_trace = {
            "layer_v_counts": layer_v_counts,
            "layer_a_counts": layer_a_counts,
            "layer_t_counts": layer_t_counts,
            "drop_events": drop_events,
        }

    hidden_states = self.norm(hidden_states)
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = next_decoder_cache if use_cache else None
    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )


def Qwen2_5OmniThinkerForConditionalGeneration_forward_omnikey(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    input_features: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    feature_attention_mask: Optional[torch.Tensor] = None,
    audio_feature_lengths: Optional[torch.LongTensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    rope_deltas: Optional[torch.LongTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    use_audio_in_video: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    video_second_per_grid: Optional[torch.LongTensor] = None,
    **kwargs,
):
    _, _, _, Qwen2_5OmniThinkerCausalLMOutputWithPast, _ = import_qwen2_5_omni()

    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    is_prefill = input_ids is not None and input_ids.shape[1] != 1

    if is_prefill:
        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            audio_mask_emb = (
                (input_ids == self.config.audio_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask_emb, audio_features)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_mask_emb = (
                (input_ids == self.config.image_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask_emb, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_mask_emb = (
                (input_ids == self.config.video_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask_emb, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

    if feature_attention_mask is not None:
        audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
    else:
        audio_feature_lengths = None

    if attention_mask is not None and position_ids is None:
        if (
            cache_position is None
            or (cache_position is not None and cache_position[0] == 0)
            or self.rope_deltas is None
        ):
            delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
                use_audio_in_video,
                audio_feature_lengths,
                video_second_per_grid,
            )
            rope_deltas = rope_deltas - delta0
            self.rope_deltas = rope_deltas
        else:
            batch_size, seq_length = input_ids.shape
            delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
            position_ids = torch.arange(seq_length, device=input_ids.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    cfg = getattr(self, "omnikey_config", None)
    if is_prefill and cfg is not None and inputs_embeds is not None:
        init_ids = input_ids[0]
        init_v = int((init_ids == self.config.video_token_id).sum().item())
        init_a = int((init_ids == self.config.audio_token_id).sum().item())
        init_t = int(init_ids.numel()) - init_v - init_a

        spatial_merge_unit = self.config.vision_config.spatial_merge_size ** 2
        inputs_embeds, global_mask = stage1_conservative_chunk_pruning(
            inputs_embeds=inputs_embeds,
            input_ids=input_ids,
            video_token_id=self.config.video_token_id,
            audio_token_id=self.config.audio_token_id,
            video_grid_thw=video_grid_thw,
            spatial_merge_unit=spatial_merge_unit,
            alpha_v=cfg.stage1_video_ratio,
            alpha_a=cfg.stage1_audio_ratio,
            video_spatial_topk=cfg.video_spatial_topk,
            video_spatial_local_weight=cfg.video_spatial_local_weight,
            video_min_frame_keep=cfg.video_min_frame_keep,
            audio_radius=cfg.audio_radius,
            audio_local_weight=cfg.audio_local_weight,
        )

        inputs_embeds = inputs_embeds[:, global_mask, :]
        if attention_mask is not None:
            attention_mask = attention_mask[..., global_mask]
        if position_ids is not None:
            position_ids = position_ids[..., global_mask]

        kept_ids = init_ids[global_mask]
        audio_token_mask = kept_ids == self.config.audio_token_id
        video_token_mask = kept_ids == self.config.video_token_id
        self.model._omnikey_audio_mask = audio_token_mask
        self.model._omnikey_video_mask = video_token_mask
        self.model._omnikey_text_mask = (~audio_token_mask) & (~video_token_mask)
        self.model._omnikey_state = {
            "drop_layers": list(cfg.drop_layers),
            "video_keep_ratio_list": list(cfg.video_keep_ratio_list),
            "audio_keep_ratio_list": list(cfg.audio_keep_ratio_list),
            "exit_layer": cfg.exit_layer,
            "alignment_temp": cfg.alignment_temp,
            "alignment_key_space": cfg.alignment_key_space,
            "alignment_mode": cfg.alignment_mode,
            "prune_kv_stage2": cfg.prune_kv_stage2,
            "prune_kv_on_exit": cfg.prune_kv_on_exit,
        }
        self._omnikey_init_counts = {"init_v": init_v, "init_a": init_a, "init_t": init_t}
    else:
        self.model._omnikey_state = None

    outputs = self.model(
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
        **kwargs,
    )

    hidden_states = outputs[0]
    logits = self.lm_head(hidden_states)

    loss = None
    if labels is not None:
        loss = self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.get_text_config().vocab_size
        )

    if not return_dict:
        output = (logits,) + outputs
        return (loss,) + output if loss is not None else output

    return Qwen2_5OmniThinkerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=self.rope_deltas,
    )
