# qwen38-flash-next-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Qwen 3.8 Flash Next](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It serves the model's full native **262,144-token (256K)** context window, **3D M-RoPE multi-image vision & video**, native **4.7-bit quantized** weights, and built-in multi-token predictor for fast single-user generation, rapid long-context reading, and high throughput for up to 64 simultaneous users — with 100% mathematically lossless output parity.

## Performance at a Glance

![Qwen 3.8 Flash Next Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock `mlx-serve` baseline server (running on Apple's MLX machine learning framework):

| Benchmark | Stock `mlx-serve` | `qwen38-flash-next-metal` | Improvement / Status |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 174.1 tokens/s | **205.5 tokens/s** (240.4 peak) | **+18% faster** (47–71 ms time to first token) |
| **Single-User Creative (temperature 0.6)** | 150.0 tokens/s (175.5 peak) | **206.2 tokens/s** (232.2 peak) | **+37% faster** (**+32%** peak; lossless sampling) |
| **Long-Context Decode (at 16K length)** | 22.4 tokens/s | **144.1 tokens/s** | **6.4× faster** (50.1 ms time to first token) |
| **Native 256K Context (256.6K needle)** | Supported (262,144 ctx) | **4,764 tokens/s** prefill · **125.3 tokens/s** decode | **PASS** (verbatim recall, 77.2 GiB peak w/ sidecar, **0.00 MB swap**) |
| **Code & File Editing (prompt-lookup)** | 204.2 decode (112.3 e2e) | **737.0 tokens/s** | **3.6× faster** decode (**100% identical output**) |
| **4 Simultaneous Users (end-to-end)** | 181.8 tokens/s | **321.8 tokens/s** (385.1 combined decode) | **1.77× faster** |
| **64 Simultaneous Users (combined peak)** | 1,295.2 combined (580.6 e2e) | **1,443.0 tokens/s** (1,111.4 end-to-end) | **1.91×** end-to-end (**+11%** combined; 1,355.6 at T=0.6) |
| **4K / 16K Cold Prompt Reading** | 3,264 / 5,150 tokens/s | **5,763 / 5,516 tokens/s** | **1.77× faster** at 4K (+7.1% at 16K) |
| **4K / 16K Repeat Prompt Latency** | 276.8 / 62.0 ms exact (195.8 / 87.9 ms tail) | **2.24 ms / 2.43 ms** exact (**41.1 / 42.9 ms** tail-edit) | **124× / 25.5×** exact (**4.8× / 2.0×** tail-edit) |
| **Cold Start / Cold & Peak Memory / Swap** | 9.0–19.0 s / 67.6 GiB | **2.5–4.4 s / 69.5 GiB cold · 77.2 GiB @ 256K / 0.00 MB swap** | **Flat cold RSS** via tiered elastic KV, zero GPU errors |

Back-to-back A/B verification against the pre-upgrade 24K engine confirms **zero short-context regression** after adding 256K context and multimodal vision/video: **100.1%** c1 greedy (`175.5 tok/s`), **99.8%** c1 T=0.6 (`167.7 tok/s`), **95.5–106.2%** c4–c64 (`1,082.6 tok/s` c64), **100.0–100.3%** 4K/16K cold prefill, and **0.00 MB** swap growth.

## Quality, Multimodal & API Verification

Evaluated live over HTTP on the local `gBench` suite and end-to-end multimodal/long-context verification tests:

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **71.9%** raw overall | **71.9%** nuanced adjusted (`gsm8k` **100.0%**, `seal_tools` **95.2%**, `mmlu_redux` **90.0%**, `amc_aime` **80.0%**)
- **256K Long Context:** **PASS** verbatim needle-in-a-haystack at `256,620` prompt tokens (`4,764 tok/s` prefill, `125.3 tok/s` decode, 10 SSE keepalives, `0.00 MB` swap), plus clean HTTP `400` overflow guards (`>= 262,144`) and `max_tokens` clamping.
- **Vision & Video (Qwen3.8-VL 3D M-RoPE):** **PASS** single-image OpenAI `image_url`, single-image Anthropic `/v1/messages` streaming `image` blocks, 10-image multi-image batches, raw MP4 base64 `video_url`, and pre-extracted `video_url.frames`.
- **Tool Calling & Reasoning:** Verified structured OpenAI `tool_calls` (streaming, non-streaming, and multi-turn `role: "tool"`), `reasoning_effort` (`low`, `medium`, `xhigh` default), and `enable_thinking: false` parity.

## What This Engine Accomplishes

- **Full Native 262,144 Context with Flat Cold Memory:** Long-context slots start at 24K (`69.5 GiB` cold server RSS) and grow lazily across tiers (`24K → 64K → 128K → 262K`) with GPU-blitted live KV migration, exact FP32 RoPE tables, a permanent 192 MiB sub-batched sparse-indexer buffer, and 5-second SSE keepalives — keeping 256K peak memory at **77.2 GiB** with **0.00 MB swap**.
- **Native 3D M-RoPE Multi-Image Vision & Video (`0 ms` / `0 GiB` Text-Only Overhead):** Integrates a standalone, lazy-spawned persistent MLX multimodal encoder (`mm_sidecar/`) for Qwen3.8-VL images and MP4/frame-list videos. Text-only requests bypass the sidecar completely (0 ms boot penalty, 0 GiB cold RSS, untouched Metal decode loop), while vision/video requests run exact 3D interleaved M-RoPE (`mrope_section = [11, 11, 10]`) across sparse attention, compressed indexer groups, and the built-in multi-token predictor.
- **100% Lossless Precision & High-Concurrency Serving:** Preserves native 8-bit trunk weights, 4-bit 512-expert Mixture-of-Experts weights, and full 32-bit recurrent state while scaling smoothly from 1 user to 64 simultaneous streaming users (**1,443 tokens/s** combined peak).
- **Near-Instant Repeated Prompts:** Reuses saved conversation memory and final-layer state so exact repeated 4K and 16K prompts respond in **under 2.5 ms**, and follow-up questions on a cached 16K document respond in **43 ms**.
- **Drop-In API Compatibility & Zero Full-Xcode Requirement:** Serves OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) endpoints (up to 256 MiB request payloads for base64 MP4 videos and 256K prompts) and compiles Metal 4.1 shaders automatically at runtime if precompiled `.metallib` binaries are absent.

## How We Achieved These Improvements

- **Custom Apple M5 Matrix-Accelerated Kernels:** Hand-tuned Apple Metal 4.1 kernels tailored to the M5 Ultra's 80-core GPU and hardware matrix accelerators — including direct-gather Mixture-of-Experts kernels and compact 9 KB tiled matrix multiplications — triple GPU occupancy and push cold prompt reading past **5,700 tokens/s**.
- **On-Chip Cache Draft Head & Lossless Speculative Decoding:** Packs the 100,000 most frequent vocabulary rows (plus all special tokens) of the built-in multi-token predictor into a **144 MB** 4-bit draft head resident in the M5 Ultra's system-level cache, cutting draft latency by 2.4× while verifying every token against the exact 8-bit output head. For multi-user batches, an adaptive Bayesian packer selects optimal per-user speculation depths.
- **Tiered Elastic 256K Sparse Attention & Linear Recurrence:** Pairs chunked recurrence kernels for the 36 linear-attention layers with exact FP32 RoPE (`ROPE_INV_FREQ_1E7` + `precise::sincos`), sub-batched sparse indexing, and tiered growable QSA KV pools for the 12 sparse-attention layers — sustaining **125+ tokens/s** decode even at **256K** context.
- **Zero-Overhead 3D Interleaved M-RoPE Prefill + `mrope_delta` Decode:** Applies 3D `(T, H, W)` interleaved M-RoPE during multimodal prefill via dedicated Metal kernels (`scatter_mm_embeds_to_hc`, `qsa_qkv_rope_write_mrope`, `qsa_idx_compress_groups_mrope`, `qsa_kv_only_rope_write_mrope`), then transitions seamlessly to a single per-slot `rope_pos_offset = mrope_delta` integer during decode (`0` for text-only slots, zero decode overhead).
- **Escalating Prompt-Lookup Decoding & Native C++20 Server:** A zero-allocation suffix matcher proposes up to 127 draft tokens per pass on verbatim code/file edits (**737 tokens/s** lossless), backed by a native C++20 HTTP/SSE server, an 8-worker byte-budgeted tokenizer pool, and GPU event chaining.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a structured engineering workflow rather than ad-hoc trial and error:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces hardware roofline modeling first, an honest stock baseline, noise-controlled A/B experiments, and strict output-equivalence and memory gates.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Used when incremental tuning hits a plateau to design structural breakthroughs — such as the cache-resident 4-bit draft head, direct-gather MoE tiling, tiered 256K KV pools, and deferred post-TTFT exact-repeat caching.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

The checkpoint includes the built-in multi-token predictor and Qwen3.8-VL vision tower (~70 GB on disk; no separate draft or vision download needed):

```bash
hf download ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw \
  --local-dir "$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
```

### Build & Run

```bash
# 1. Build Metal 4.1 shaders and the C++20 engine + HTTP server (100% standalone)
make -j4 metallib && make -j4 all

# 2. Set up the isolated Python environment for the prompt tokenizer helper
uv sync

# 3. (Optional) Enable multi-image vision & MP4/frame-list video support
(cd mm_sidecar && uv sync)

# 4. Start the server on port 8114 (defaults to MAX_CTX=262144; waits until healthy)
MODEL_DIR="$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw" ./start.sh start

# Check status, inspect health, or stop the server
./start.sh status
curl -s http://127.0.0.1:8114/health | python3 -m json.tool
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API (text, reasoning_effort: low|medium|xhigh, or image_url/video_url)
curl -s http://127.0.0.1:8114/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic Messages API (supports text, thinking toggle, and image blocks)
curl -s http://127.0.0.1:8114/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Dan Alcu (`ddalcu`) & `mlx-serve`** — [GitHub (`ddalcu/mlx-serve`)](https://github.com/ddalcu/mlx-serve) and [Hugging Face checkpoint](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw) for the native 4.7-bit quantized checkpoint, reference accuracy baseline, and prefill architecture benchmarks.
- **Sebastian Christiansen (`@CerebralCoding_`)** — [X analysis on 8-user scaling](https://x.com/CerebralCoding_/status/2131674515080122457) and [GitHub (`CerebralCoding`)](https://github.com/CerebralCoding) for concurrent throughput scaling insights on Apple M5 Ultra.
- **Alex Cheema (`@alexocheema`) & EXO Labs (`@exolabs`)** — [X benchmark post](https://x.com/alexocheema/status/2131391422276477385) ([follow-up](https://x.com/alexocheema/status/2131393920009703665)) and [GitHub (`exo-explore/exo`)](https://github.com/exo-explore/exo) for reference multi-user M5 Ultra throughput targets.
- **`bleugreen` & `jundot` (`oMLX`)** — [oMLX PR #6203](https://github.com/jundot/omlx/pull/6203), [PR #6059](https://github.com/jundot/omlx/pull/6059), and [GitHub (`jundot/omlx`)](https://github.com/jundot/omlx) for GPU top-k candidate sampling and Apple Silicon batching ideas.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for mathematically lossless speculative rejection sampling.
- **Tri Dao & Songlin Yang (`fla-org`)** — [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) ([GitHub](https://github.com/Dao-AILab/flash-attention)) and [*Gated Delta Networks*](https://arxiv.org/abs/2412.06464) ([GitHub](https://github.com/fla-org/flash-linear-attention)) for online-softmax tiled attention and chunked linear-attention recurrence algorithms.
- **Apoorv Saxena (`apoorvumang`)** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) ([GitHub](https://github.com/apoorvumang)) for zero-cost prompt n-gram drafting extended here with escalating multi-token verification.
- **Agentic Optimization Playbooks:** [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
