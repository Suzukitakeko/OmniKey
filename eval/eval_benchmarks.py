"""Benchmark evaluation & efficiency profiling utilities for OmniKey on Qwen2.5-Omni-7B."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import zstandard as zstd
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from omnikey import OmniKeyConfig, apply_omnikey


def estimate_layer_flops(seq_len: int, hidden: int, inter: int, heads: int, kv_heads: int) -> float:
    head_dim = hidden // heads
    q_proj = 2.0 * seq_len * hidden * (heads * head_dim)
    kv_proj = 4.0 * seq_len * hidden * (kv_heads * head_dim)
    o_proj = 2.0 * seq_len * hidden * hidden
    attn_qk = 2.0 * heads * seq_len * seq_len * head_dim
    attn_av = 2.0 * heads * seq_len * seq_len * head_dim
    mlp = 6.0 * seq_len * hidden * inter
    return q_proj + kv_proj + o_proj + attn_qk + attn_av + mlp


def compute_flops_ratio(layer_lens: List[int], full_len: int, text_cfg) -> float:
    h = int(text_cfg.hidden_size)
    inter = int(text_cfg.intermediate_size)
    heads = int(text_cfg.num_attention_heads)
    kv_heads = int(text_cfg.num_key_value_heads)
    full_flops = len(layer_lens) * estimate_layer_flops(full_len, h, inter, heads, kv_heads)
    comp_flops = sum(estimate_layer_flops(l, h, inter, heads, kv_heads) for l in layer_lens)
    return float(comp_flops / max(full_flops, 1.0))


def load_cached_inputs(cache_dir: Path, row_index: int) -> Dict[str, torch.Tensor]:
    path = cache_dir / f"{row_index:06d}.pt.zst"
    raw = zstd.ZstdDecompressor().decompress(path.read_bytes())
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def prefetch_rows(cache_dir: Path, rows: List[Dict], workers: int = 2, lookahead: int = 6):
    it = iter(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for _ in range(lookahead):
            try:
                r = next(it)
            except StopIteration:
                break
            pending.append((r, pool.submit(load_cached_inputs, cache_dir, r["row_index"])))
        while pending:
            row, fut = pending.pop(0)
            inputs = fut.result()
            try:
                nxt = next(it)
            except StopIteration:
                pass
            else:
                pending.append((nxt, pool.submit(load_cached_inputs, cache_dir, nxt["row_index"])))
            yield row, inputs


def main():
    parser = argparse.ArgumentParser(description="Evaluate OmniKey or Full Tokens on pre-cached benchmark inputs.")
    parser.add_argument("--model-path", type=str, required=True, help="Local path or HuggingFace ID of Qwen2.5-Omni-7B.")
    parser.add_argument("--rows-json", type=str, required=True, help="Path to eval_rows.json metadata.")
    parser.add_argument("--cache-dir", type=str, required=True, help="Directory containing <row_index:06d>.pt.zst tensors.")
    parser.add_argument("--budget", type=int, default=25, choices=[100, 35, 25], help="100=Full Tokens, 35/25=OmniKey.")
    parser.add_argument(
        "--decay-schedule",
        type=str,
        default="linear",
        choices=["linear", "uniform", "rev_linear"],
        help="Stage II progressive decay schedule.",
    )
    parser.add_argument(
        "--alignment-key-space",
        type=str,
        default="pre_rope",
        choices=["pre_rope", "post_rope"],
        help="Key space used for Layer-16 audiovisual chunk alignment.",
    )
    parser.add_argument(
        "--alignment-mode",
        type=str,
        default="proportional",
        choices=["proportional", "uniform", "inverse"],
        help="Chunk budget allocation strategy at Stage II.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--output-jsonl", type=str, required=True)
    args = parser.parse_args()

    rows = json.loads(Path(args.rows_json).read_text())
    shard_rows = [r for i, r in enumerate(rows) if i % args.world_size == args.rank]
    cache_dir = Path(args.cache_dir)

    cfg = Qwen2_5OmniConfig.from_pretrained(args.model_path)
    cfg.enable_audio_output = False
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        config=cfg,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="flash_attention_2",
    ).eval()
    model.disable_talker()

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path, use_fast=False)
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    thinker = model.thinker
    text_cfg = thinker.config.text_config
    num_layers = len(thinker.model.layers)

    if args.budget in (25, 35):
        ok_cfg = OmniKeyConfig.from_budget(
            args.budget,
            decay_schedule=args.decay_schedule,
            alignment_key_space=args.alignment_key_space,
            alignment_mode=args.alignment_mode,
        )
        sched = apply_omnikey(model, ok_cfg, pretrained=args.model_path)
        if args.rank == 0:
            print(
                f"[OmniKey] budget={args.budget}% | schedule={args.decay_schedule} | "
                f"key_space={args.alignment_key_space} | alignment={args.alignment_mode} | "
                f"stage1=({sched['stage1_video_ratio']:.3f}, {sched['stage1_audio_ratio']:.3f}) | "
                f"drops={sched['drop_layers']} | exit=L{sched['exit_layer']}",
                flush=True,
            )

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vid_id = thinker.config.video_token_id
    aud_id = thinker.config.audio_token_id

    with out_path.open("w") as fout:
        for row, inputs in prefetch_rows(cache_dir, shard_rows):
            thinker.rope_deltas = None
            gpu_in = {
                k: (v.to("cuda:0", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v)
                for k, v in inputs.items()
            }
            ids = gpu_in["input_ids"][0]
            init_v = int((ids == vid_id).sum().item())
            init_a = int((ids == aud_id).sum().item())
            init_t = int(ids.numel()) - init_v - init_a

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **gpu_in,
                    return_audio=False,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=args.max_new_tokens,
                    thinker_max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    use_audio_in_video=True,
                    thinker_do_sample=False,
                )
            torch.cuda.synchronize()
            e2e_ms = (time.perf_counter() - t0) * 1000.0

            gen_tokens = out_ids[:, gpu_in["input_ids"].shape[1] :]
            raw_resp = processor.batch_decode(gen_tokens, skip_special_tokens=True)[0].strip()

            trace = getattr(thinker.model, "_omnikey_last_trace", None)
            if args.budget in (25, 35) and trace is not None:
                lv, la, lt = trace["layer_v_counts"], trace["layer_a_counts"], trace["layer_t_counts"]
            else:
                lv, la, lt = [init_v] * num_layers, [init_a] * num_layers, [init_t] * num_layers

            layer_lens = [v + a + t for v, a, t in zip(lv, la, lt)]
            trr_v = (sum(lv) / len(lv)) / max(init_v, 1)
            trr_a = (sum(la) / len(la)) / max(init_a, 1)
            trr_av = (sum(v + a for v, a in zip(lv, la)) / len(lv)) / max(init_v + init_a, 1)
            flops_r = compute_flops_ratio(layer_lens, init_v + init_a + init_t, text_cfg)

            rec = {
                "uid": row.get("uid"),
                "row_index": row["row_index"],
                "answer": row.get("answer") if row.get("answer") is not None else row.get("Answer"),
                "raw_response": raw_resp,
                "e2e_ms": round(e2e_ms, 2),
                "init_v": init_v,
                "init_a": init_a,
                "init_t": init_t,
                "trr_v_28l": round(trr_v, 5),
                "trr_a_28l": round(trr_a, 5),
                "trr_av_28l": round(trr_av, 5),
                "llm_flops_ratio": round(flops_r, 5),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
