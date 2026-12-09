# OmniKey: Lifecycle-Aware Audiovisual Token Compression for Omni-Modal LLMs

<p align="center">
  <img src="https://img.shields.io/badge/AAAI%202027-Accepted-2563EB?style=for-the-badge&logo=googlescholar&logoColor=white" alt="AAAI 2027 Accepted" />
  <img src="https://img.shields.io/badge/arXiv-Coming%20Soon-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Coming Soon" />
  <a href="assets/omnikey_demo.mp4">
    <img src="https://img.shields.io/badge/Demo-1080p%20Video-10B981?style=for-the-badge&logo=youtube&logoColor=white" alt="1080p Demo Video" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-475569?style=for-the-badge" alt="MIT License" />
  </a>
</p>

<p align="center">
  <a href="assets/omnikey_demo.mp4">
    <img src="assets/omnikey_teaser.gif" alt="OmniKey 28-Layer Lifecycle Token Flow Demo" width="100%" />
  </a>
</p>

<p align="center">
  <a href="assets/omnikey_demo.mp4"><b>▶ Watch Full 1080p Demo Video with Audio (44s, MP4)</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#verified-benchmark-results"><b>Benchmark Results</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#efficiency-on-a100-80gb"><b>Latency &amp; VRAM</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#quickstart"><b>Quickstart</b></a>
</p>

> **News:** 🎉 **OmniKey** has been accepted to **AAAI 2027**! Paper on arXiv is coming soon.

**OmniKey** is a training-free, **FlashAttention-2-native** audiovisual token compression framework for **Qwen2.5-Omni-7B**. Instead of aggressively discarding multimodal tokens before the language model sees cross-modal context, OmniKey aligns compression with the decoder's three-stage representation lifecycle—preserving **97.87%** of uncompressed accuracy at **25% token budget**, outperforming **OmniZip** by **+3.00%** across **6,103 samples** (WorldSense, Daily-Omni, AVUT), cutting peak GPU memory by **4.48 GiB**, and accelerating LLM prefill by **2.94×** (**1.56×** end-to-end).

---

## Live Real-Trace Demo (`Daily-Omni #45`)

Every spatial patch mask, temporal chunk allocation bar, Layer-16 alignment curve $q_{16,t}$, inverse key norm $1/\|\mathbf{k}\|_2$, probability bar, and latency/VRAM metric in [`assets/omnikey_demo.mp4`](assets/omnikey_demo.mp4) is recorded directly from real `Qwen2.5-Omni-7B` runs on `NVIDIA A100-SXM4-80GB`:

| Method (Daily-Omni #45) | Prediction | Target Prob $P(\text{B})$ | Prefill Latency | Peak GPU VRAM | Banner Patches (`C1-F0`) | Distractor `C7` Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Tokens (100%)** | **B ✓** | 64.8% | 1,653 ms (1.00×) | 18.57 GiB | 14 / 14 | 288 |
| **OmniZip (25%)** | **D ✗** | 16.1% *(D: 67.8%)* | 436 ms (3.79×) | 17.74 GiB | 4 / 14 *(shredded)* | 142 *(distractor)* |
| **OmniKey (25%)** | **B ✓** | **64.7%** | **451 ms (3.67×)** | **17.26 GiB (-1.32)** | **14 / 14 (100%)** | **3 (47× cleaner)** |

<p align="center">
  <img src="assets/demo_act2_compare.jpg" alt="Full vs OmniZip vs OmniKey Spatial and Temporal Selection" width="49%" />
  <img src="assets/demo_act3_flow.jpg" alt="OmniKey 28-Layer Lifecycle Token Flow" width="49%" />
</p>

---

## Method Overview: Three-Stage Lifecycle Compression

OmniKey operates cleanly inside `Qwen2.5-Omni-7B` without modifying weights or materializing quadratic attention maps:

1. **Stage I — Conservative Intra-Chunk Pruning (Pre-LLM)** ([`omnikey/stage1_chunk_pruning.py`](omnikey/stage1_chunk_pruning.py)):
   - Removes short-range redundancy independently inside every synchronized 2-second audiovisual chunk while maintaining a balanced shallow budget across time.
   - Scores anchor-frame video patches via **hybrid global-mean + top-$k$ local feature density + 2D 4-neighbor spatial smoothness**, pairs follow-up frames via aligned temporal cosine redundancy, cross-allocates deletions by residual evidence, and prunes audio via combined global + local temporal redundancy.
2. **Stage II — Cross-Modal Alignment & Progressive Funnel (`L16 → L20`)** ([`omnikey/stage2_progressive.py`](omnikey/stage2_progressive.py)):
   - Reads current-layer keys directly from `DynamicCache` and recovers **pre-M-RoPE** keys via exact orthogonal M-RoPE inversion (zero extra projection, 100% FlashAttention-2 native).
   - Computes per-chunk audio-visual key cosine alignment $q_{16,t}$ in the pre-M-RoPE key space at Layer 16, allocates exact integer per-chunk budgets via softmax weighting, and progressively selects the highest-salience tokens using **inverse L2 key norm** ($1/\|\mathbf{k}_i\|_2$) while compacting hidden states, M-RoPE embeddings, and KV cache in lockstep.
3. **Stage III — Late Audiovisual Exit (`L23`)** ([`omnikey/stage3_exit.py`](omnikey/stage3_exit.py)):
   - Once cross-modal semantics are consolidated into text representations, removes all remaining audiovisual states and KV entries after Layer 23 so Layers 24–28 execute purely on text tokens.

---

## Verified Benchmark Results

All results below are measured end-to-end on **`Qwen2.5-Omni-7B`** (`bfloat16`, `flash_attention_2`, deterministic greedy decoding, `batch_size = 1`) across all **6,103 samples** of **WorldSense** (3,172), **Daily-Omni** (1,197), and **AVUT** (1,734).

### Main Accuracy Across 3 Benchmarks

| Method | Budget | WorldSense (3,172) | Daily-Omni (1,197) | AVUT (1,734) | **3-Bench Mean** | Retention | Avg 28L AV | Prefill FLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Tokens** | 100% | 46.66 | 63.66 | 63.44 | **57.92** | 100.00% | 100.00% | 100.00% |
| OmniZip | 35% | 45.02 | 60.82 | 61.59 | 55.81 | 96.36% | 36.40% | 32.65% |
| **OmniKey (Ours)** | **35%** | **46.34** *(+1.32)* | **62.24** *(+1.42)* | **63.15** *(+1.56)* | **57.24** *(**+1.43**)* | **98.83%** | 36.41% | 33.67% |
| OmniZip | 25% | 43.82 | 58.31 | 58.94 | 53.69 | 92.70% | 26.79% | 23.90% |
| **OmniKey (Ours)** | **25%** | **45.90** *(+2.08)* | **61.82** *(+3.51)* | **62.34** *(+3.40)* | **56.69** *(**+3.00**)* | **97.87%** | **26.55%** | 24.23% |

> **Key takeaway:** At **25% budget**, **OmniKey (`56.69%`)** outperforms OmniZip 25% by **+3.00%** and even surpasses **OmniZip 35% (`55.81%`)** on all three benchmarks simultaneously.

<p align="center">
  <img src="assets/demo_act4_results.jpg" alt="OmniKey Sample Scorecard and 3-Benchmark Evaluation" width="92%" />
</p>

### Efficiency on A100-80GB

Measured on 100 evenly spaced **WorldSense** clips (`NVIDIA A100-SXM4-80GB`, `bfloat16`, `flash_attention_2`, 5 warmup runs):

| Method | Budget | E2E Latency | Speedup | TTFT | LLM Prefill | Prefill Speedup | Peak VRAM (Max) | Peak VRAM (Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Tokens** | 100% | 1.777 s | 1.00× | 1.582 s | 0.945 s | 1.00× | 22.77 GiB | 21.06 GiB |
| OmniZip | 35% | 1.241 s | 1.43× | 1.079 s | 0.358 s | 2.64× | 19.58 GiB (-3.19) | 18.54 GiB |
| **OmniKey (Ours)** | **35%** | **1.235 s** | **1.44×** | 1.085 s | 0.431 s | 2.19× | **18.68 GiB (-4.09)** | **17.99 GiB** |
| OmniZip | 25% | 1.153 s | 1.54× | 0.989 s | 0.268 s | 3.53× | 19.04 GiB (-3.72) | 18.14 GiB |
| **OmniKey (Ours)** | **25%** | **1.136 s** | **1.56×** | **0.976 s** | **0.321 s** | **2.94×** | **18.29 GiB (-4.48)** | **17.83 GiB** |

### Fine-Grained Breakdowns

<details>
<summary><b>Daily-Omni (1,197 samples) — 6-Category Breakdown</b></summary>

| Method | Avg | Event Seq. | AV Alignment | Inference | Reasoning | Context | Comparative |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Tokens (100%) | 63.66 | 57.52 | 50.42 | 77.92 | 80.00 | 59.59 | 69.47 |
| OmniZip (35%) | 60.82 | 53.92 | 49.16 | 79.22 | 75.43 | 53.89 | 67.18 |
| **OmniKey (35%)** | **62.24** | **56.54** | 47.90 | **79.87** | **76.57** | **57.51** | **68.70** |
| OmniZip (25%) | 58.31 | 51.63 | 46.22 | 78.57 | 72.57 | 48.19 | 67.94 |
| **OmniKey (25%)** | **61.82** | **55.56** | **46.22** | **81.17** | **76.00** | **58.55** | **67.94** |

</details>

<details>
<summary><b>AVUT (1,734 samples) — 6-Subtask Breakdown</b></summary>

| Method | Avg | EL | OR | OM | IE | CC | CM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Tokens (100%) | 63.44 | 31.18 | 68.49 | 57.14 | 86.20 | 44.07 | 66.43 |
| OmniZip (35%) | 61.59 | 30.00 | 67.20 | 55.87 | 84.66 | 41.53 | 63.31 |
| **OmniKey (35%)** | **63.15** | **33.53** | **70.10** | **55.87** | **85.28** | **43.22** | **65.23** |
| OmniZip (25%) | 58.94 | 30.00 | 62.38 | 52.81 | 82.52 | 40.68 | 60.67 |
| **OmniKey (25%)** | **62.34** | **35.88** | **68.49** | **54.59** | **86.20** | **41.53** | **63.07** |

</details>

### Ablation: Audio-Visual Alignment Budget Allocation (`Daily-Omni`, 35% Budget)

Evaluated end-to-end on all **1,197 samples** of **Daily-Omni** (`Qwen2.5-Omni-7B`, `NVIDIA A100-SXM4-80GB`, 35% budget) using **pre-M-RoPE** Layer-16 audio-visual key alignment ($q_{16,t}$) across three Stage II decay schedules (`uniform`, `rev_linear`, and `linear`):

| Stage II Schedule | Budget Allocation Strategy | AV Event Alignment (238) | Daily-Omni Avg (1,197) | Correct | $\Delta$ Avg |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`uniform`** (`[1,1,1,1,1]`) | **Alignment-proportional (Ours)** | **47.48** | **61.90** | **741 / 1,197** | — |
| | Uniform | 47.06 *(-0.42)* | 61.57 | 737 / 1,197 | -0.33 |
| | Alignment-inverse | 46.22 *(-1.26)* | 61.24 | 733 / 1,197 | -0.66 |
| **`rev_linear`** (`[5,4,3,2,1]`) | **Alignment-proportional (Ours)** | **48.74** | **61.74** | **739 / 1,197** | — |
| | Uniform | 47.06 *(-1.68)* | **61.74** | 739 / 1,197 | 0.00 |
| | Alignment-inverse | 47.90 *(-0.84)* | 61.49 | 736 / 1,197 | -0.25 |
| **`linear`** (`[1,2,3,4,5]`) | **Alignment-proportional (Ours)** | **47.90** | **62.24** | **745 / 1,197** | — |
| | Uniform | **47.90** *(0.00)* | 61.82 | 740 / 1,197 | -0.42 |
| | Alignment-inverse | 47.48 *(-0.42)* | 61.82 | 740 / 1,197 | -0.42 |
| **3-Schedule Mean** | **Alignment-proportional (Ours)** | **48.04** | **61.96** | **741.7 / 1,197** | — |
| | Uniform | 47.34 *(-0.70)* | 61.71 | 738.7 / 1,197 | -0.25 |
| | Alignment-inverse | 47.20 *(-0.84)* | 61.52 | 736.3 / 1,197 | -0.44 |

<details>
<summary><b>Ablation 6-Category Breakdown on Daily-Omni (1,197 samples, 35% Budget)</b></summary>

| Schedule & Strategy | Avg | AV Alignment | Event Seq. | Inference | Reasoning | Context | Comparative |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`uniform` — Alignment-proportional** | **61.90** | **47.48** | **55.88** | **80.52** | **76.57** | **56.48** | **68.70** |
| `uniform` — Uniform | 61.57 | 47.06 | 55.56 | **80.52** | 76.00 | 55.96 | **68.70** |
| `uniform` — Alignment-inverse | 61.24 | 46.22 | **55.88** | 78.57 | 75.43 | **56.48** | **68.70** |
| **`rev_linear` — Alignment-proportional** | **61.74** | **48.74** | **55.56** | 79.87 | **76.00** | 55.44 | **68.70** |
| `rev_linear` — Uniform | **61.74** | 47.06 | **55.56** | **81.17** | **76.00** | **56.99** | 67.94 |
| `rev_linear` — Alignment-inverse | 61.49 | 47.90 | 55.23 | 78.57 | 75.43 | **56.99** | **68.70** |
| **`linear` — Alignment-proportional** | **62.24** | **47.90** | **56.54** | 79.87 | **76.57** | **57.51** | **68.70** |
| `linear` — Uniform | 61.82 | **47.90** | 55.88 | **80.52** | 76.00 | 55.96 | **68.70** |
| `linear` — Alignment-inverse | 61.82 | 47.48 | 55.88 | 79.22 | **76.57** | 56.99 | **68.70** |

</details>

---

## Quickstart

### Installation

```bash
git clone https://github.com/Suzukitakeko/OmniKey.git
cd OmniKey
pip install -e .
```

### Drop-in Usage with `Qwen2.5-Omni-7B`

```python
import torch
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration
from omnikey import OmniKeyConfig, apply_omnikey

model_path = "Qwen/Qwen2.5-Omni-7B"
cfg = Qwen2_5OmniConfig.from_pretrained(model_path)
cfg.enable_audio_output = False

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    model_path,
    config=cfg,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="flash_attention_2",
).eval()
model.disable_talker()

# Enable OmniKey at 25% (or 35%) audiovisual token budget
schedule = apply_omnikey(model, OmniKeyConfig.from_budget(25), pretrained=model_path)
```

### Run on a Video Clip

```bash
python examples/infer_video.py \
  --model-path Qwen/Qwen2.5-Omni-7B \
  --video path/to/video.mp4 \
  --question "Which visual element was displayed when the speaker began greeting the audience?" \
  --budget 25
```

### Benchmark Evaluation & Efficiency Profiling

```bash
# Evaluate OmniKey at 25% or 35% budget (or 100 for Full Tokens)
python eval/eval_benchmarks.py \
  --model-path Qwen/Qwen2.5-Omni-7B \
  --rows-json /path/to/eval_rows.json \
  --cache-dir /path/to/input_cache \
  --budget 25 \
  --output-jsonl outputs/omnikey_25.jsonl

# Profile single-GPU latency, TTFT, LLM prefill, and peak VRAM
python eval/profile_efficiency.py \
  --model-path Qwen/Qwen2.5-Omni-7B \
  --rows-json /path/to/worldsense/eval_rows.json \
  --cache-dir /path/to/worldsense/input_cache \
  --budget 25 \
  --num-samples 100 \
  --output-json outputs/efficiency_25.json

# Reproduce the 35% Daily-Omni Layer-16 pre-M-RoPE alignment ablation across 3 schedules
python eval/run_alignment_ablation.py \
  --model-path Qwen/Qwen2.5-Omni-7B \
  --rows-json /path/to/dailyomni/eval_rows.json \
  --cache-dir /path/to/dailyomni/input_cache \
  --budget 35 \
  --schedules uniform,rev_linear,linear \
  --modes proportional,uniform,inverse \
  --alignment-key-space pre_rope \
  --gpus 0,1,2,3 \
  --output-dir outputs/ablation_dailyomni_r35
```

---

## Repository Structure

```text
OmniKey/
├── assets/
│   ├── omnikey_demo.mp4            # 44s 1080p@30fps real-trace demo video with audio
│   ├── omnikey_teaser.gif          # Lightweight looping preview of 28-layer token flow
│   ├── demo_act2_compare.jpg       # Full vs. OmniZip vs. OmniKey spatial & temporal mask still
│   ├── demo_act3_flow.jpg          # Stage II funnel & 28-layer lifecycle river still
│   └── demo_act4_results.jpg       # Sample scorecard & 3-benchmark evaluation still
├── omnikey/
│   ├── __init__.py                 # OmniKeyConfig (with .from_budget) & apply_omnikey
│   ├── _compat.py                  # Transformers Qwen2.5-Omni import adapter
│   ├── scheduler.py                # Exact layer-weighted 28-layer token budget solver
│   ├── stage1_chunk_pruning.py     # Stage I: Conservative intra-chunk multimodal pruning
│   ├── stage2_progressive.py       # Stage II: L16 AV key alignment & inverse key norm funnel
│   ├── stage3_exit.py              # Stage III: Late audiovisual exit (L23 -> text-only)
│   └── modeling_qwen2_5_omni.py    # FlashAttention-2-native Qwen2.5-Omni forward patches
├── examples/
│   └── infer_video.py              # Single-command audiovisual video inference CLI
├── eval/
│   ├── eval_benchmarks.py          # Benchmark evaluation runner with 28L token & FLOPs tracing
│   ├── run_alignment_ablation.py   # Multi-GPU shared-encoder AV alignment ablation runner
│   └── profile_efficiency.py       # Isolated single-GPU latency / TTFT / peak VRAM profiler
├── results/
│   └── benchmark_summary.json      # Machine-readable verified Qwen2.5-Omni-7B results
└── tests/
    └── test_omnikey_core.py        # Self-contained unit tests for all 3 stages & scheduler
```

---

## Acknowledgements

We sincerely thank the authors of [OmniZip](https://github.com/KD-TAO/OmniZip) for open-sourcing their audiovisual token compression framework and evaluation setup, which served as an important baseline and reference for our work. We also thank the [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni) team and the creators of the WorldSense, Daily-Omni, and AVUT benchmarks for their valuable open-source models and datasets.

---

## License

Released under the [MIT License](LICENSE).
