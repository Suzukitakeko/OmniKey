"""Standalone video+audio inference with Qwen2.5-Omni-7B + OmniKey.

Example:
    python examples/infer_video.py \
        --model-path Qwen/Qwen2.5-Omni-7B \
        --video path/to/video.mp4 \
        --question "What visual element appears when the speaker greets the audience?" \
        --budget 25
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from omnikey import OmniKeyConfig, apply_omnikey


def main():
    parser = argparse.ArgumentParser(description="Run Qwen2.5-Omni-7B inference with OmniKey compression.")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--video", type=str, required=True, help="Path to an audiovisual .mp4 video clip.")
    parser.add_argument("--question", type=str, required=True, help="Prompt or multiple-choice question.")
    parser.add_argument("--budget", type=int, default=25, choices=[25, 35, 100], help="AV token budget (100 = uncompressed).")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--attn-impl", type=str, default="flash_attention_2")
    args = parser.parse_args()

    cfg = Qwen2_5OmniConfig.from_pretrained(args.model_path)
    cfg.enable_audio_output = False

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        config=cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=args.attn_impl,
    ).eval()
    model.disable_talker()

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path, use_fast=False)

    if args.budget in (25, 35):
        ok_cfg = OmniKeyConfig.from_budget(args.budget)
        sched = apply_omnikey(model, ok_cfg, pretrained=args.model_path)
        print(
            f"[OmniKey] budget={args.budget}% | "
            f"Stage I: V={sched['stage1_video_ratio']:.3f}, A={sched['stage1_audio_ratio']:.3f} | "
            f"Stage II drops={sched['drop_layers']} | Stage III exit=L{sched['exit_layer']}"
        )

    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}],
        },
        {
            "role": "user",
            "content": [
                {"type": "video", "video": args.video},
                {"type": "text", "text": args.question},
            ],
        },
    ]

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=True,
    )
    inputs = {
        k: (v.to(model.device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v)
        for k, v in inputs.items()
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.inference_mode():
        text_ids = model.generate(
            **inputs,
            return_audio=False,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            use_audio_in_video=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prompt_len = inputs["input_ids"].shape[1]
    answer = processor.batch_decode(text_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()
    print(f"\nAnswer: {answer}")
    print(f"Latency: {elapsed_ms:.1f} ms")
    if torch.cuda.is_available():
        print(f"Peak GPU VRAM: {torch.cuda.max_memory_allocated() / (1024 ** 3):.3f} GiB")

    trace = getattr(model.thinker.model, "_omnikey_last_trace", None)
    init_counts = getattr(model.thinker, "_omnikey_init_counts", None)
    if trace and init_counts:
        init_av = max(1, init_counts["init_v"] + init_counts["init_a"])
        avg_av = (
            sum(v + a for v, a in zip(trace["layer_v_counts"], trace["layer_a_counts"]))
            / len(trace["layer_v_counts"])
        )
        print(
            f"Input AV Tokens: {init_counts['init_v']}V + {init_counts['init_a']}A = {init_av} | "
            f"28-Layer Avg AV Retention: {avg_av / init_av * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
