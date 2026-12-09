"""Reproduce the Daily-Omni 35% Layer-16 AV alignment ablation across Stage II decay schedules.

Uses video-grouped, shared Vision+Audio encoder caching so each unique video is encoded once
across all (schedule, alignment_mode) configurations, and supports multi-GPU or multi-worker
execution via `--gpus` (e.g., `--gpus 0,1,2,3` or `--gpus 0,0,0`).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from eval.eval_benchmarks import compute_flops_ratio, prefetch_rows
from omnikey import OmniKeyConfig, apply_omnikey, build_omnikey_schedule

DAILYOMNI_CATEGORIES = [
    "AV Event Alignment",
    "Event Sequence",
    "Inference",
    "Reasoning",
    "Context understanding",
    "Comparative",
]


def extract_mcq_choice(text: str) -> Optional[str]:
    """Extract a single A/B/C/D answer letter from greedy model output."""
    if not text:
        return None
    s = text.strip()
    m = re.match(r"^\(?([A-D])\)?(?:[\.\)\:\s]|$)", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?:answer|choice|option)\s*(?:is|:)?\s*\(?([A-D])\)?\b", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", s)
    return m.group(1).upper() if m else None


def group_rows_by_video(rows: List[Dict], world_size: int, rank: int) -> List[Dict]:
    """Assign whole video groups round-robin across workers for shared-encoder reuse."""
    groups: OrderedDict[str, List[Dict]] = OrderedDict()
    for r in rows:
        key = str(r.get("video_path") or r.get("video_id") or r["row_index"])
        groups.setdefault(key, []).append(r)
    sorted_groups = sorted(groups.values(), key=lambda g: (-len(g), g[0]["row_index"]))
    shard: List[Dict] = []
    for idx, g in enumerate(sorted_groups):
        if idx % world_size == rank:
            shard.extend(g)
    return shard


def build_ablation_specs(
    budget: int,
    schedules: List[str],
    modes: List[str],
    alignment_key_space: str,
) -> List[Dict]:
    specs: List[Dict] = []
    for sch in schedules:
        for mode in modes:
            specs.append(
                {
                    "name": f"{sch}_{mode}_r{budget}",
                    "budget": budget,
                    "decay_schedule": sch,
                    "alignment_key_space": alignment_key_space,
                    "alignment_mode": mode,
                }
            )
    return specs


def summarize_records(records: List[Dict]) -> Dict:
    total = len(records)
    correct = sum(1 for r in records if r["correct"])
    by_cat: Dict[str, List[Dict]] = {}
    for r in records:
        cat = str(r.get("Type") or "Unknown")
        by_cat.setdefault(cat, []).append(r)
    cat_acc = {
        cat: round(100.0 * sum(1 for r in grp if r["correct"]) / max(len(grp), 1), 2)
        for cat, grp in by_cat.items()
    }
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(100.0 * correct / max(total, 1), 2),
        "category_accuracy": cat_acc,
        "mean_trr_av_28l_pct": round(100.0 * sum(r["trr_av_28l"] for r in records) / max(total, 1), 2),
        "mean_trr_v_28l_pct": round(100.0 * sum(r["trr_v_28l"] for r in records) / max(total, 1), 2),
        "mean_trr_a_28l_pct": round(100.0 * sum(r["trr_a_28l"] for r in records) / max(total, 1), 2),
        "mean_llm_flops_pct": round(100.0 * sum(r["llm_flops_ratio"] for r in records) / max(total, 1), 2),
    }


def run_worker(args: argparse.Namespace) -> None:
    schedules = [s.strip() for s in args.schedules.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    specs = build_ablation_specs(args.budget, schedules, modes, args.alignment_key_space)

    all_rows = json.loads(Path(args.rows_json).read_text())
    if args.type_filter:
        all_rows = [r for r in all_rows if r.get("Type") == args.type_filter]
    shard_rows = group_rows_by_video(all_rows, args.world_size, args.rank)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)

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
    vid_id = thinker.config.video_token_id
    aud_id = thinker.config.audio_token_id

    # Patch Thinker once, then swap OmniKeyConfig per spec
    apply_omnikey(model, OmniKeyConfig.from_budget(args.budget), pretrained=args.model_path)
    prepared: List[Dict] = []
    for sp in specs:
        ok_cfg = OmniKeyConfig.from_budget(
            sp["budget"],
            decay_schedule=sp["decay_schedule"],
            alignment_key_space=sp["alignment_key_space"],
            alignment_mode=sp["alignment_mode"],
        )
        sched = build_omnikey_schedule(
            num_layers=num_layers,
            target_video_ratio=ok_cfg.target_video_ratio,
            target_audio_ratio=ok_cfg.target_audio_ratio,
            video_encoder_scale=ok_cfg.video_encoder_scale,
            audio_encoder_scale=ok_cfg.audio_encoder_scale,
            drop_layers=ok_cfg.drop_layers,
            exit_layer=ok_cfg.exit_layer,
            decay_schedule=ok_cfg.decay_schedule,
            min_post_stage2_ratio=ok_cfg.min_post_stage2_ratio,
        )
        ok_cfg.stage1_video_ratio = sched["stage1_video_ratio"]
        ok_cfg.stage1_audio_ratio = sched["stage1_audio_ratio"]
        ok_cfg.drop_layers = sched["drop_layers"]
        ok_cfg.video_keep_ratio_list = sched["video_keep_ratio_list"]
        ok_cfg.audio_keep_ratio_list = sched["audio_keep_ratio_list"]
        prepared.append({"spec": sp, "cfg": ok_cfg})

    # Share Vision and Audio encodings across specs on the same video
    orig_get_video = thinker.get_video_features
    orig_get_audio = thinker.get_audio_features
    media_cache: Dict[str, object] = {"v_key": None, "v_feat": None, "a_key": None, "a_feat": None}
    cur_vid = {"key": None}

    def cached_get_video(pixel_values_videos, video_grid_thw):
        key = (cur_vid["key"], tuple(video_grid_thw.reshape(-1).tolist()), tuple(pixel_values_videos.shape))
        if media_cache["v_key"] != key:
            media_cache["v_feat"] = orig_get_video(pixel_values_videos, video_grid_thw)
            media_cache["v_key"] = key
        return media_cache["v_feat"]

    def cached_get_audio(input_features, feature_attention_mask=None, audio_feature_lengths=None):
        key = (cur_vid["key"], tuple(input_features.shape))
        if media_cache["a_key"] != key:
            media_cache["a_feat"] = orig_get_audio(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            media_cache["a_key"] = key
        return media_cache["a_feat"]

    thinker.get_video_features = cached_get_video
    thinker.get_audio_features = cached_get_audio

    handles = {}
    for item in prepared:
        d = out_dir / item["spec"]["name"]
        d.mkdir(parents=True, exist_ok=True)
        handles[item["spec"]["name"]] = (d / f"shard_{args.rank}.jsonl").open("w")

    try:
        for row, inputs in prefetch_rows(cache_dir, shard_rows):
            cur_vid["key"] = str(row.get("video_path") or row.get("video_id") or row["row_index"])
            gpu_in = {
                k: (v.to("cuda:0", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v)
                for k, v in inputs.items()
            }
            ids = gpu_in["input_ids"][0]
            init_v = int((ids == vid_id).sum().item())
            init_a = int((ids == aud_id).sum().item())
            init_t = int(ids.numel()) - init_v - init_a
            gold = str(row.get("Answer") or row.get("answer") or "").strip().upper()

            for item in prepared:
                sp = item["spec"]
                thinker.omnikey_config = item["cfg"]
                thinker.rope_deltas = None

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
                gen = out_ids[:, gpu_in["input_ids"].shape[1] :]
                raw = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                pred = extract_mcq_choice(raw)

                trace = getattr(thinker.model, "_omnikey_last_trace", None)
                lv, la, lt = trace["layer_v_counts"], trace["layer_a_counts"], trace["layer_t_counts"]
                layer_lens = [v + a + t for v, a, t in zip(lv, la, lt)]
                rec = {
                    "uid": row.get("uid"),
                    "row_index": row["row_index"],
                    "Type": row.get("Type"),
                    "answer": gold,
                    "raw_response": raw,
                    "prediction": pred,
                    "correct": bool(pred is not None and pred == gold),
                    "trr_v_28l": round((sum(lv) / len(lv)) / max(init_v, 1), 5),
                    "trr_a_28l": round((sum(la) / len(la)) / max(init_a, 1), 5),
                    "trr_av_28l": round((sum(v + a for v, a in zip(lv, la)) / len(lv)) / max(init_v + init_a, 1), 5),
                    "llm_flops_ratio": round(compute_flops_ratio(layer_lens, init_v + init_a + init_t, text_cfg), 5),
                }
                handles[sp["name"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        for fh in handles.values():
            fh.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Daily-Omni Layer-16 AV alignment ablation.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--rows-json", type=str, required=True, help="Path to Daily-Omni eval_rows.json.")
    parser.add_argument("--cache-dir", type=str, required=True, help="Directory of pre-cached <row_index:06d>.pt.zst inputs.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--budget", type=int, default=35, choices=[25, 35])
    parser.add_argument("--schedules", type=str, default="uniform,rev_linear,linear")
    parser.add_argument("--modes", type=str, default="proportional,uniform,inverse")
    parser.add_argument("--alignment-key-space", type=str, default="pre_rope", choices=["pre_rope", "post_rope"])
    parser.add_argument("--type-filter", type=str, default="", help="Optional Daily-Omni Type filter (e.g. 'AV Event Alignment').")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (duplicates allowed for multi-worker sharing).")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--world-size", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        run_worker(args)
        return

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    world_size = len(gpu_list)
    out_dir = Path(args.output_dir)
    log_dir = out_dir / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    procs = []
    for rank, gpu_id in enumerate(gpu_list):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--_worker",
            "--model-path",
            args.model_path,
            "--rows-json",
            args.rows_json,
            "--cache-dir",
            args.cache_dir,
            "--output-dir",
            str(out_dir),
            "--budget",
            str(args.budget),
            "--schedules",
            args.schedules,
            "--modes",
            args.modes,
            "--alignment-key-space",
            args.alignment_key_space,
            "--type-filter",
            args.type_filter,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--rank",
            str(rank),
            "--world-size",
            str(world_size),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["TOKENIZERS_PARALLELISM"] = "false"
        lf = (log_dir / f"worker_{rank}.log").open("w")
        procs.append((rank, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf))

    failed = []
    for rank, proc, lf in procs:
        rc = proc.wait()
        lf.close()
        if rc != 0:
            failed.append((rank, rc))
    if failed:
        for rank, rc in failed:
            print(f"=== Worker {rank} failed (rc={rc}) ===")
            print((log_dir / f"worker_{rank}.log").read_text()[-2000:])
        sys.exit(1)

    schedules = [s.strip() for s in args.schedules.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    specs = build_ablation_specs(args.budget, schedules, modes, args.alignment_key_space)
    summaries = {}
    wall = round(time.monotonic() - t0, 1)
    print(f"\n=== Alignment Ablation Complete ({len(specs)} configs in {wall}s) ===")
    for sp in specs:
        d = out_dir / sp["name"]
        records = []
        for rank in range(world_size):
            with (d / f"shard_{rank}.jsonl").open() as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
        records.sort(key=lambda r: r["row_index"])
        with (d / "predictions.jsonl").open("w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = summarize_records(records)
        s.update(sp)
        (d / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        summaries[sp["name"]] = s
        av = s["category_accuracy"].get("AV Event Alignment", 0.0)
        print(
            f"  {sp['name']:28s} | Avg={s['accuracy']:6.2f}% ({s['correct']:4d}/{s['total']}) | "
            f"AVAlign={av:6.2f}% | AV28L={s['mean_trr_av_28l_pct']:5.2f}%"
        )

    (out_dir / "ablation_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
