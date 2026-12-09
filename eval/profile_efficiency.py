"""Isolated single-GPU efficiency profiler (Latency, TTFT, LLM Prefill, Peak VRAM)."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import zstandard as zstd
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from omnikey import OmniKeyConfig, apply_omnikey


def main():
    parser = argparse.ArgumentParser(description="Profile single-GPU latency and peak VRAM for OmniKey.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--rows-json", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, required=True)
    parser.add_argument("--budget", type=int, default=25, choices=[100, 35, 25])
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--output-json", type=str, required=True)
    args = parser.parse_args()

    rows = json.loads(Path(args.rows_json).read_text())
    step = max(1, len(rows) // (args.num_samples + args.warmup))
    chosen = rows[::step][: args.num_samples + args.warmup]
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

    if args.budget in (25, 35):
        apply_omnikey(model, OmniKeyConfig.from_budget(args.budget), pretrained=args.model_path)

    orig_model_fwd = thinker.model.forward
    timings = {"prefill_ms": 0.0, "ttft_end_t": 0.0, "seen_prefill": False}

    def timed_model_fwd(*m_args, **m_kwargs):
        inp_e = m_kwargs.get("inputs_embeds")
        is_pf = inp_e is not None and inp_e.shape[1] > 1
        if is_pf:
            torch.cuda.synchronize()
            s = time.perf_counter()
            out = orig_model_fwd(*m_args, **m_kwargs)
            torch.cuda.synchronize()
            e = time.perf_counter()
            timings["prefill_ms"] = (e - s) * 1000.0
            timings["ttft_end_t"] = e
            timings["seen_prefill"] = True
            return out
        return orig_model_fwd(*m_args, **m_kwargs)

    thinker.model.forward = timed_model_fwd

    e2e_list, ttft_list, prefill_list, peak_mem_list = [], [], [], []
    for idx, row in enumerate(chosen):
        raw = zstd.ZstdDecompressor().decompress((cache_dir / f"{row['row_index']:06d}.pt.zst").read_bytes())
        inputs = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        thinker.rope_deltas = None
        gpu_in = {
            k: (v.to("cuda:0", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v)
            for k, v in inputs.items()
        }
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        timings["seen_prefill"] = False
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model.generate(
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
        t1 = time.perf_counter()
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

        if idx >= args.warmup:
            e2e_list.append(t1 - t0)
            ttft_list.append((timings["ttft_end_t"] - t0) if timings["seen_prefill"] else (t1 - t0))
            prefill_list.append(timings["prefill_ms"] / 1000.0)
            peak_mem_list.append(peak_gib)

    res = {
        "method": "full_tokens" if args.budget == 100 else "omnikey",
        "budget": args.budget,
        "num_samples": len(e2e_list),
        "gpu": torch.cuda.get_device_name(0),
        "latency_s": round(sum(e2e_list) / len(e2e_list), 4),
        "ttft_s": round(sum(ttft_list) / len(ttft_list), 4),
        "llm_prefill_s": round(sum(prefill_list) / len(prefill_list), 4),
        "peak_memory_gib_mean": round(sum(peak_mem_list) / len(peak_mem_list), 3),
        "peak_memory_gib_max": round(max(peak_mem_list), 3),
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
