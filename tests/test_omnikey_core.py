"""Unit tests for OmniKey scheduler, Stage I, Stage II, and Stage III."""
from __future__ import annotations

import unittest

import torch

from omnikey import OmniKeyConfig, build_omnikey_schedule
from omnikey.stage1_chunk_pruning import stage1_conservative_chunk_pruning
from omnikey.stage2_progressive import (
    allocate_chunk_budgets,
    compute_chunk_alignment_scores,
    compute_inverse_key_norm_scores,
    stage2_progressive_selection,
    unapply_mrope_keys,
)
from omnikey.stage3_exit import stage3_late_audiovisual_exit


class DummyLayerCache:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor):
        self.keys = keys
        self.values = values

    def get_seq_length(self) -> int:
        return int(self.keys.shape[-2])


class DummyDynamicCache:
    def __init__(self, n_layers: int, seq_len: int, kv_heads: int = 4, head_dim: int = 16):
        self.layers = [
            DummyLayerCache(
                torch.randn(1, kv_heads, seq_len, head_dim),
                torch.randn(1, kv_heads, seq_len, head_dim),
            )
            for _ in range(n_layers)
        ]


class TestOmniKeyCore(unittest.TestCase):
    def test_budget_presets_and_exact_schedule(self):
        for budget, (vr, ar) in [(35, (0.30, 0.65)), (25, (0.20, 0.55))]:
            cfg = OmniKeyConfig.from_budget(budget)
            for sch in ("linear", "uniform", "rev_linear"):
                sched = build_omnikey_schedule(
                    num_layers=28,
                    target_video_ratio=cfg.target_video_ratio,
                    target_audio_ratio=cfg.target_audio_ratio,
                    video_encoder_scale=cfg.video_encoder_scale,
                    audio_encoder_scale=cfg.audio_encoder_scale,
                    drop_layers=cfg.drop_layers,
                    exit_layer=cfg.exit_layer,
                    decay_schedule=sch,
                )
                self.assertAlmostEqual(sched["planned_video_avg_ratio"], vr, places=3)
                self.assertAlmostEqual(sched["planned_audio_avg_ratio"], ar, places=3)
                self.assertEqual(sched["drop_layers"], [16, 17, 18, 19, 20])
                self.assertEqual(sched["exit_layer"], 23)

    def test_stage1_chunk_pruning_preserves_text_and_respects_budget(self):
        torch.manual_seed(0)
        vid_id, aud_id, txt_id = 1001, 1002, 42
        # 2 synchronized chunks: each 2 frames of 3x4=12 patches (24 video) + 10 audio
        tokens = [txt_id] * 4 + [vid_id] * 24 + [aud_id] * 10 + [vid_id] * 24 + [aud_id] * 10 + [txt_id] * 6
        input_ids = torch.tensor([tokens], dtype=torch.long)
        embeds = torch.randn(1, len(tokens), 32)
        video_grid_thw = torch.tensor([[4, 6, 8]], dtype=torch.long)  # merge_side=2 -> 3x4

        out_embeds, keep_mask = stage1_conservative_chunk_pruning(
            inputs_embeds=embeds,
            input_ids=input_ids,
            video_token_id=vid_id,
            audio_token_id=aud_id,
            video_grid_thw=video_grid_thw,
            spatial_merge_unit=4,
            alpha_v=0.35,
            alpha_a=0.75,
        )
        self.assertEqual(out_embeds.shape, embeds.shape)
        self.assertTrue(bool(keep_mask[:4].all()))
        self.assertTrue(bool(keep_mask[-6:].all()))
        kept_ids = input_ids[0][keep_mask]
        self.assertEqual(int((kept_ids == vid_id).sum().item()), 2 * round(0.35 * 24))
        self.assertEqual(int((kept_ids == aud_id).sum().item()), 2 * round(0.75 * 10))

    def test_stage2_alignment_allocation_and_dropping(self):
        torch.manual_seed(1)
        seq_len, hidden, kv_heads, head_dim = 48, 32, 4, 8
        v_mask = torch.zeros(seq_len, dtype=torch.bool)
        a_mask = torch.zeros(seq_len, dtype=torch.bool)
        # 2 interleaved chunks + 8 text tokens
        v_mask[4:16] = True
        a_mask[16:22] = True
        v_mask[22:34] = True
        a_mask[34:40] = True
        t_mask = (~v_mask) & (~a_mask)

        cache = DummyDynamicCache(n_layers=24, seq_len=seq_len, kv_heads=kv_heads, head_dim=head_dim)
        # Make chunk 0 keys highly aligned between V and A
        aligned_dir = torch.randn(1, kv_heads, 1, head_dim)
        cache.layers[15].keys[:, :, 4:22, :] = aligned_dir + 0.05 * torch.randn(1, kv_heads, 18, head_dim)

        scores = compute_chunk_alignment_scores(
            cache.layers[15].keys[0].transpose(0, 1).float(),
            torch.tensor([-1] * 4 + [0] * 18 + [1] * 18 + [-1] * 8, dtype=torch.long),
            v_mask,
            a_mask,
            num_chunks=2,
        )
        self.assertGreater(float(scores[0]), float(scores[1]))

        budgets = allocate_chunk_budgets(scores, torch.tensor([18, 18]), total_budget=20, temp=0.1)
        self.assertEqual(int(budgets.sum().item()), 20)
        self.assertGreater(int(budgets[0]), int(budgets[1]))

        inv_scores = compute_inverse_key_norm_scores(cache.layers[15].keys[0].transpose(0, 1).float())
        self.assertEqual(inv_scores.shape, (seq_len,))

        hidden_states = torch.randn(1, seq_len, hidden)
        pos_ids = torch.arange(seq_len).view(1, 1, -1).expand(3, 1, -1).clone()
        half_angles = torch.randn(3, 1, seq_len, head_dim // 2)
        angles = torch.cat([half_angles, half_angles], dim=-1)
        pos_emb = (torch.cos(angles), torch.sin(angles))
        cache_pos = torch.arange(seq_len)
        dummy_layer = type(
            "DummyLayer",
            (),
            {"self_attn": type("DummyAttn", (), {"rope_scaling": {"mrope_section": [1, 1, 2]}})()},
        )()
        state_cfg = {
            "drop_layers": [16, 17, 18, 19, 20],
            "video_keep_ratio_list": [0.75] * 5,
            "audio_keep_ratio_list": [0.75] * 5,
            "alignment_temp": 0.1,
            "prune_kv_stage2": True,
        }

        h2, _, p2, _, _, cache2, keep_mask = stage2_progressive_selection(
            hidden_states=hidden_states,
            causal_mask=None,
            position_ids=pos_ids,
            position_embeddings=pos_emb,
            cache_position=cache_pos,
            past_key_values=cache,
            layer_idx=15,
            decoder_layers=[dummy_layer] * 28,
            state_cfg=state_cfg,
            audio_token_mask=a_mask,
            video_token_mask=v_mask,
            text_token_mask=t_mask,
        )
        self.assertEqual(h2.shape[1], int(keep_mask.sum().item()))
        self.assertEqual(p2.shape[-1], h2.shape[1])
        self.assertEqual(cache2.layers[15].get_seq_length(), h2.shape[1])
        self.assertTrue(bool(keep_mask[t_mask].all()))

        # Stage III exit removes all remaining AV tokens, leaving exact 12 text tokens
        t_mask_after = t_mask[keep_mask]
        h3, _, _, _, _, cache3, exit_mask = stage3_late_audiovisual_exit(
            hidden_states=h2,
            causal_mask=None,
            position_ids=p2,
            position_embeddings=(pos_emb[0][:, :, keep_mask, :], pos_emb[1][:, :, keep_mask, :]),
            cache_position=cache_pos[keep_mask],
            past_key_values=cache2,
            layer_idx=22,
            text_token_mask=t_mask_after,
            prune_kv_on_exit=True,
        )
        self.assertEqual(h3.shape[1], int(t_mask.sum().item()))
        self.assertEqual(cache3.layers[15].get_seq_length(), int(t_mask.sum().item()))
        self.assertEqual(int(exit_mask.sum().item()), int(t_mask.sum().item()))

    def test_pre_mrope_inversion_and_alignment_modes(self):
        torch.manual_seed(7)
        seq_len, kv_heads, head_dim = 24, 4, 16
        mrope_section = [2, 3, 3]  # sum=8 -> *2 = 16 = head_dim
        k_orig = torch.randn(seq_len, kv_heads, head_dim)
        half_angles = torch.randn(3, 1, seq_len, head_dim // 2)
        angles = torch.cat([half_angles, half_angles], dim=-1)
        cos, sin = torch.cos(angles), torch.sin(angles)

        # Forward M-RoPE rotation
        mrope_sec = mrope_section * 2
        cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_sec, dim=-1))], dim=-1)[0].unsqueeze(1)
        sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_sec, dim=-1))], dim=-1)[0].unsqueeze(1)
        half = head_dim // 2
        rot_half = torch.cat((-k_orig[..., half:], k_orig[..., :half]), dim=-1)
        k_rot = (k_orig * cos_m) + (rot_half * sin_m)

        k_rec = unapply_mrope_keys(k_rot, (cos, sin), mrope_section)
        self.assertLess(float((k_rec - k_orig).abs().max().item()), 1e-5)

        scores = torch.tensor([0.85, 0.45])
        caps = torch.tensor([20, 20])
        b_prop = allocate_chunk_budgets(scores, caps, 20, temp=0.1, alignment_mode="proportional")
        b_unif = allocate_chunk_budgets(scores, caps, 20, temp=0.1, alignment_mode="uniform")
        b_inv = allocate_chunk_budgets(scores, caps, 20, temp=0.1, alignment_mode="inverse")
        self.assertEqual(int(b_prop.sum()), 20)
        self.assertEqual(int(b_unif.sum()), 20)
        self.assertEqual(int(b_inv.sum()), 20)
        self.assertGreater(int(b_prop[0]), int(b_prop[1]))
        self.assertEqual(int(b_unif[0]), int(b_unif[1]))
        self.assertLess(int(b_inv[0]), int(b_inv[1]))


if __name__ == "__main__":
    unittest.main()
