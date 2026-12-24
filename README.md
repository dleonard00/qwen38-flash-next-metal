# qwen38-flash-next-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Qwen 3.8 Flash Next](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's native 4.7-bit quantized checkpoint with its built-in multi-token predictor to deliver fast single-user generation, rapid long-context reading, and high throughput for up to 64 simultaneous users — with 100% mathematically identical output to the stock reference server.

## Performance at a Glance

![Qwen 3.8 Flash Next Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock `mlx-serve` baseline server (running on Apple's MLX machine learning framework):

| Benchmark | Stock `mlx-serve` | `qwen38-flash-next-metal` | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 174.1 tokens/s | **205.5 tokens/s** (240.4 peak) | **+18% faster** (50–71 ms time to first token) |
| **Single-User Creative (temperature 0.6)** | 150.0 tokens/s (175.5 peak) | **206.2 tokens/s** (232.2 peak) | **+37% faster** (**+32%** peak; exact lossless sampling) |
| **Long-Context Decode (at 16K length)** | 22.4 tokens/s | **144.1 tokens/s** | **6.4× faster** (50.1 ms time to first token) |
| **Code & File Editing (prompt-lookup)** | 204.2 decode (112.3 e2e) | **737.0 tokens/s** | **3.6× faster** decode (**100% identical output**) |
| **4 Simultaneous Users (end-to-end)** | 181.8 tokens/s | **321.8 tokens/s** (385.1 combined decode) | **1.77× faster** |
| **64 Simultaneous Users (combined peak)** | 1,295.2 combined (580.6 e2e) | **1,443.0 tokens/s** (1,111.4 end-to-end) | **1.91×** end-to-end (**+11%** combined; 1,355.6 at T=0.6) |
| **4K / 16K Cold Prompt Reading** | 3,264 / 5,150 tokens/s | **5,733 / 5,582 tokens/s** | **1.76× faster** at 4K (+8.4% at 16K) |
| **4K / 16K Repeat Prompt Latency** | 276.8 / 62.0 ms exact (195.8 / 87.9 ms tail) | **2.24 ms / 2.43 ms** exact (**49.2 / 43.6 ms** tail-edit) | **124× / 25.5×** exact (**4.0× / 2.0×** tail-edit) |
| **Cold Start / Peak Memory / Swap** | 9.0–19.0 s / 67.6 GB | **2.53 s / 75.9 GB / 0 MB swap** | **3.6×–7.5× faster start**, zero GPU errors |

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **71.9%** raw overall | **71.9%** nuanced adjusted (+0.0)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **95.2%**, `mmlu_redux` **90.0%**, `amc_aime` **80.0%** (`nexusraven_api_eval` 50.0%, `arc_agi` 40.0%)
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **100% Identical Output Precision:** Preserves the exact native 8-bit trunk weights, 4-bit 512-expert Mixture-of-Experts weights, and full 32-bit recurrent state with bit-exact greedy parity, unbiased creative sampling, and 3/3 recall on 16K needle-in-a-haystack tests.
- **High-Concurrency Serving on One Mac:** Scales smoothly from a single interactive user up to 64 simultaneous streaming users at **1,443 tokens/s** combined throughput while staying under **76 GB** of memory with zero swap growth.
- **Near-Instant Repeated Prompts:** Reuses saved conversation memory and final-layer state so exact repeated 4K and 16K prompts respond in **under 2.5 ms**, while follow-up questions on a cached 16K document respond in **43.6 ms**.
- **Drop-In API Compatibility:** Exposes OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) endpoints with both streaming and non-streaming responses and native reasoning/thinking output blocks.
- **Zero Full-Xcode Requirement:** Ships with a native C++20 HTTP server and automatically compiles Apple Metal 4.1 GPU shaders at startup if precompiled shader binaries are not present.

## How We Achieved These Improvements

- **Custom Apple M5 Matrix-Accelerated Kernels:** Replaced generic framework dispatches with hand-tuned Apple Metal 4.1 kernels tailored to the M5 Ultra's 80-core GPU and hardware matrix accelerators. Direct-gather Mixture-of-Experts kernels and compact 9 KB tiled matrix multiplications triple GPU occupancy and eliminate intermediate memory copies, pushing cold prompt reading past **5,700 tokens/s**.
- **On-Chip Cache Draft Head & Lossless Speculative Decoding:** Packed the most frequent 100,000 vocabulary rows (plus all special tokens) of the built-in multi-token predictor into a **144 MB** 4-bit draft head that fits inside the M5 Ultra's on-chip system cache, cutting draft latency by 2.4× while verifying every candidate against the full exact 8-bit output head. For multi-user batches, an adaptive Bayesian packer chooses optimal per-user speculation depths to maximize combined throughput.
- **Fast Sparse Attention & Linear-Attention Recurrence:** Built custom chunked recurrence kernels for the model's 36 linear-attention layers and compact tiled sparse-attention kernels for its 12 sparse-attention layers, keeping long-context decoding **6.4× faster** than the stock baseline at 16K context length.
- **Escalating Prompt-Lookup Decoding for Code Edits:** For deterministic editing workflows where large spans of code or text repeat verbatim from the prompt, a zero-allocation suffix matcher proposes up to 127 draft tokens in a single verification pass with exact state rollback on any mismatch — reaching **737 tokens/s** with zero quality loss.
- **Native C++20 Server, Elastic Memory Pool & Async GPU Chaining:** Removed Python from the per-token decode loop using a native C++20 HTTP server, an 8-worker prompt tokenizer pool, an elastic 64-slot lazy conversation memory arena, and GPU-side event chaining that overlaps state resets and prefix-cache snapshots after the first token is sent.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a structured engineering workflow rather than ad-hoc trial and error:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces hardware roofline modeling first (calculating theoretical memory-bandwidth and compute ceilings on Apple M5 Ultra), establishing an honest stock baseline, running noise-controlled A/B experiments, and gating every change on strict output-equivalence and multi-regime benchmarks.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Used whenever incremental kernel tuning hits a plateau to step back, challenge hidden assumptions, and design structural breakthroughs — such as the on-chip cache-resident 4-bit draft head, direct-gather Mixture-of-Experts tiling, and deferred post-first-token exact-repeat caching.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

The checkpoint includes the built-in multi-token predictor (~70 GB on disk; no separate draft model needed):

```bash
hf download ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw \
  --local-dir "$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
```

### Build & Run

```bash
# 1. Build Metal 4.1 shaders and the C++20 engine + HTTP server
make metallib && make all

# 2. Set up the isolated Python environment (prompt tokenizer helper)
uv sync

# 3. Start the server on port 8114 (auto-builds if needed and waits until healthy)
MODEL_DIR="$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw" ./start.sh start

# Check status, inspect health, or stop the server
./start.sh status
curl -s http://127.0.0.1:8114/health | python3 -m json.tool
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API
curl -s http://127.0.0.1:8114/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic Messages API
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
