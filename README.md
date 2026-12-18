# qwen38-flash-next-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw`](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)** (`Qwen4ExpForConditionalGeneration`: 48 layers = 36 Gated DeltaNet + 12 QSA with 4× compressed sparse indexer, 512-expert top-10 MoE, `hc_mult=4` Dynamic Hyper-Connections, 30 GiB mmap Per-Layer N-gram Embedding table, and built-in 1-layer MTP) on Apple Silicon.

**100% Mathematically Lossless:** Native MLX Q8 (`g=64`) trunk + Q4 (`g=64`) 512-expert MoE + FP32 GDN recurrent state + exact greedy (`T=0`) and Leviathan/Chen (`T>0`) MTP speculative tree decoding.

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R2)

| Metric | Control 0 (`mlx-serve 26.12.4`) | Move 37 R1 | **Move 37 R2 Winner** | Gain |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `9.0 – 19.0 s` | `8.65 s` | **`3.03 s`** (`2.38 s` load) | **3.0 – 6.3× vs C0** (`2.85×` vs R1) |
| **Memory RSS / Swap Delta** | `67.55 GiB` / `0 MB` | `78.41 GiB` / `0 MB` | **`70.08 GiB` cold (`76.57 GiB` post-16K) / `0.0 MB`** | Stock `wired_limit_mb=0` |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `174.13 tok/s` mean | `119.06` med / `140.50` peak | **`193.48 tok/s` med / `228.14 tok/s` peak** | **+62.5% vs R1** (`228.1` JSON, `209.3` code) |
| **`c1 T=0.6` Mean (Lossless Spec)** | — | `145.67 tok/s` | **`185.53 tok/s`** (`78.22%` MTP acc) | **+27.4% vs R1** |
| **Thinking Mode (`T=0.0` / `T=0.6`)** | `182.88 tok/s` | `141.57` / `185.51 tok/s` | **`220.23` / `207.36 tok/s`** | **+55.6% / +11.8% vs R1** |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | `181.75 tok/s` agg | `230.65` e2e / `262.28` sum | **`283.57 tok/s` agg e2e / `323.39 tok/s` sum** | **1.56× vs C0** (`431.3 tok/s` C++) |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `202.66` e2e / `234.31` sum | **`274.93 tok/s` agg e2e / `312.32 tok/s` sum** | **+35.7% vs R1** |
| **`4K` Cold Prefill** | `3,264.0 tok/s` | `2,744.8 tok/s` | **`3,791.5 tok/s`** (`1.083 s` TTFT) | **1.16× vs C0** (`+38.1%` vs R1) |
| **`4K` Warm Prefix Cache TTFT** | `290.3 ms` (`5.21×`) | `146.2 ms` (`10.23×`) | **`131.3 ms`** (`8.25×` cold, `4,032` cached) | **2.21× faster than C0** |
| **`16K` Cold Prefill** | `5,150.2 tok/s` | `3,352.1 tok/s` | **`3,973.7 tok/s`** (`4.12 s` TTFT) | **+18.5% vs R1** (`4,498 tok/s` C++ `B=2048`) |
| **`16K` Warm Prefix Cache TTFT** | — | `176.0 ms` | **`172.6 ms`** (`23.92×` cold, `16,320` cached) | 64-aligned auto-snapshot |
| **`16K` Decode (`19.6K` ctx)** | `22.36 tok/s` | `139.8 – 165.6 tok/s` | **`139.8 – 165.6 tok/s`** | **6.25× – 7.41× faster than C0** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | `3/3 PASS` | `3/3 PASS` | **`3/3 PASS`** (`AMBER-3194`, `QUARTZ-4827`, `ZIRCON-9052`) | Exact sparse indexer parity |
| **Anthropic `/v1/messages` (Sync & SSE)** | `2/2 PASS` | `2/2 PASS` | **`2/2 PASS`** (`391` / `391`) | Full `thinking` + `text` blocks |

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU with Hardware NAX (`120.8 TFLOPS` BF16 NAX, `990.7 GB/s` measured DRAM bandwidth, `192 MB` SLC), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Also Compatible With:** Any Apple Silicon Mac with Metal 4.0/4.1 + Hardware NAX and **≥ 96 GB unified memory** (128 GB M5 Max fits comfortably at `~70–77 GiB` RSS with `0 MB` swap).
- **Toolchain:** Xcode Command Line Tools (`xcrun metal`, `xcrun metallib`, `clang++` C++20) and [`uv`](https://docs.astral.sh/uv/) for isolated Python environment management.

---

## Intended Model Weights

This engine runs the native MLX quantized checkpoint (which already includes the built-in 1-layer MTP speculative head — no separate drafter download required):

- **Target + Built-in MTP:** [`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw`](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw) (`~70 GiB` on disk)

Download with the Hugging Face CLI (`hf`):

```bash
hf download ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw \
  --local-dir "$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
```

---

## What Changes Were Made & Metrics Optimized

### Move 37 R1 Foundations
- **144 MB SLC-Resident Q4 `g=64` Draft LM Head (`0.352 ms -> 0.147 ms`, `2.4×` faster):** Packs the top 100,000 frequent vocabulary rows + all 64 special tokens (`248,044..248,107`) into `144.1 MB <= 192 MB` M5 Ultra SLC while verifying against the exact full `248,320`-row Q8 LM head — 100% mathematically lossless for both `T=0` and `T>0`.
- **Single-Command-Buffer Multi-Step MTP & Zero-Replay Ring Snapshots:** Chains `d=3` MTP steps in a single GPU submission with 7-slot ring buffers on all 36 GDN recurrent states, 36 conv states, and PLE history for O(1) rollback on mismatch.
- **Batched Concurrent `K=3` MTP (`--batch-k 3`):** Speculates and verifies all 4 concurrent streams simultaneously (`B=16` verify).
- **16 KB 2-TG/core Sparse QSA + Hardware NAX Compressed Indexer (`qsa_idx_score_groups_nax`):** Overlays `smS` on `smKV` and keeps softmax weights in registers via `simd_shuffle`, delivering **`6.25× – 7.41×`** faster decode at `19.6K` context than `mlx-serve`.
- **GPU Sparse Candidate Extractor (`topk_candidates_f32`):** Extracts top candidates directly on GPU for lossless `T>0` Leviathan/Chen rejection sampling.

### Move 37 R2 Breakthroughs (`119 -> 193.5 tok/s` c1, `230.7 -> 283.6 tok/s` c4, `2,745 -> 3,792 tok/s` 4K prefill)
- **Background PLE `mmap` Warmup + 16-Thread GCD Page-Fault Overlap:** Eliminated cold-start stall (`8.65 s -> 3.03 s`) and boosted pure AR `B=1` from `80.1 -> 101.2 tok/s` (`+26%`).
- **Single-Shot `32×128` WY GDN Recurrence:** Cut GDN state prefill cost by `-42%` (`54.4 -> 43.15 ms` at `B=2048`).
- **Move 37 Stacked Gate+Up Single-NAX `64×64` + Zero-`smA` Direct-Device Sorted MoE:** Reuses free scratch memory to gather sorted tokens and packs Gate+Up into a single `8 KB` `smW[64][64]` tile (`4 TGs/core`), cutting `B=2048` MoE prefill from `196.3 -> 161.7 ms` and pushing `B=2048` prefill to **`4,497.6 tok/s`** (`4K` HTTP `2,744.8 -> 3,791.5 tok/s`, `16K` HTTP `3,352.1 -> 3,973.7 tok/s`).
- **Double-Buffered Single-Accumulator `64×64` Q8 NAX Trunk:** Improved `HC` and `GDN in+out` projection throughput across both prefill and `B=5..16` batched verification.
- **Move 37 Adaptive Tree + Confidence-Gated Speculation (`p=0.94`):** Combines adaptive depth selection with bit-exact speculative tree verification (`13/13 PASS(-1)` parity), pushing `c1 T=0.0` median to **`193.48 tok/s`** (peak **`228.14 tok/s`**) and `c4` to **`283.57 tok/s`** agg e2e (`323.39 tok/s` sum decode).

---

## How We Did It & Skills Used

This engine was built and iteratively hill-climbed from a roofline analysis up through Move 37 R1 and R2 using two open-source agentic engineering skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Theoretical DRAM/compute roofline calculation first, strict bit-exact Control-0 parity gates, noise-controlled A/B experiments, experiment ledger discipline, and full multi-regime qualification (`c1`, `c4`, `T=0`, `T=0.6`, `4K`/`16K` cold & warm prefill, 16K 3-depth needle-in-a-haystack, thinking mode, and Anthropic `/v1/messages`).
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Reframing bottlenecks instead of accepting incremental local optima, yielding non-obvious structural wins like the 144 MB SLC-resident Q4 draft head, Zero-`smA` stacked Gate+Up NAX tiles, single-shot WY GDN recurrence, and O(1) ring-buffered speculative tree verification.

---

## Self-Contained Recreation Prompt

If you prefer not to run third-party binaries or want an AI coding agent to recreate and tune this exact bare-metal engine from scratch on your own Apple Silicon Mac, copy and paste the prompt below:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MTL4CommandBuffer + Hardware NAX) inference engine and FastAPI OpenAI/Anthropic HTTP server for `ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw` (Qwen4ExpForConditionalGeneration: 48 layers = 36 Gated DeltaNet + 12 QSA with 4x compressed sparse indexer, 512-expert top-10 MoE, hc_mult=4 Dynamic Hyper-Connections, 30 GiB mmap Per-Layer N-gram Embedding table, and built-in 1-layer MTP) on Apple Silicon.

Follow these strict engineering rules:
1. Establish Control 0 first: measure reference decode/prefill speeds and capture greedy top-5 logits + golden token IDs from the reference checkpoint so every optimization stays 100% mathematically lossless.
2. Compute the hardware roofline first (active bytes/token / measured DRAM bandwidth for decode; FLOPs / NAX TFLOPS for prefill).
3. Load native MLX Q8 (g=64) trunk and Q4 (g=64) 512E MoE safetensors via multi-threaded sorted pread into Metal residency sets, with background mmap warmup for the 30 GiB PLE table so cold start stays under 4s with 0 MB swap growth.
4. Implement custom Metal 4.1 kernels:
   - Zero-smA Direct-Device double-buffered Hardware NAX GEMMs for Q8 trunk and stacked Gate+Up Q4 MoE (8 KB threadgroup memory, 4 TGs/core).
   - Single-shot 32x128 WY Gated DeltaNet prefill recurrence + FP32 recurrent state decode with 7-slot O(1) ring-buffer snapshots for zero-replay speculative rollback.
   - 16 KB 2-TG/core Sparse QSA + Hardware NAX compressed indexer (topk selection + FlashAttention prefill/decode).
   - 144 MB SLC-resident Q4 (g=64) draft LM head (top-100K tokens + special tokens) paired with full exact 248,320-row Q8 verification.
   - Single-command-buffer multi-step MTP + confidence-gated adaptive speculative tree (exact greedy T=0 and Leviathan/Chen T>0 via GPU sparse top-k extractor) + batched concurrent K=3 MTP across 4 slots.
5. Expose OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, and Anthropic `/v1/messages` (sync + SSE with thinking/text content blocks) via FastAPI + uv-managed `.venv`.
6. Hill-climb in noise-controlled A/B waves using `inference-optimisation-skill` and `move-37`, verifying 100% greedy parity, c1/c4 T=0 & T=0.6 throughput, 4K/16K cold & warm prefix-cache TTFT, and 3/3 16K needle-in-a-haystack recall.
```

---

## Build, CLI Flags & Environment Variables

### Build

```bash
# 1. Compile Metal 4.1 shaders and C++20 engine + shared library
make metallib && make all

# 2. Create isolated Python environment with uv
uv sync
```

### CLI Flags (`server.py` / `./start.sh`)

| Flag | Default | Env Var | Description |
| --- | --- | --- | --- |
| `--model-dir` | `$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw` | `MODEL_DIR` / `QWEN38_MODEL_DIR` | Path to model weights directory |
| `--host` | `0.0.0.0` | `HOST` | HTTP bind host |
| `--port` | `8114` | `PORT` | HTTP bind port |
| `--max-ctx` | `24576` | `MAX_CTX` | Maximum context length per slot |
| `--max-concurrent` | `4` | `MAX_CONCURRENT` | Number of concurrent KV/GDN slots |
| `--mtp-depth` | `3` | `MTP_DEPTH` | Built-in MTP speculative draft depth |
| `--batch-k` | `3` | `BATCH_K` | Concurrent batched MTP steps per cycle (`B=(K+1)*slots`) |
| `--no-draft-q4` | `false` | — | Disable 144 MB SLC-resident Q4 draft head (use full Q8 LM head) |
| `--enable-pld` | `false` | — | Enable Prompt Lookup Decoding (PLD) |
| `--no-prefix-cache` | `false` | — | Disable KV/GDN prefix caching |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `QWEN38_NO_PLE_WARMUP` | unset (`0`) | Set to `1` to disable background PLE `mmap` page-fault warmup on machines with ≥192 GiB RAM |

---

## Run & API Usage

```bash
# Start in background (auto-builds if needed and waits for /health)
MODEL_DIR="$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw" ./start.sh start

# Check status / health / stop
./start.sh status
curl -s http://127.0.0.1:8114/health | python3 -m json.tool
./start.sh stop
```

### OpenAI `/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8114/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'
```

### Anthropic `/v1/messages`

```bash
curl -s http://127.0.0.1:8114/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## License

MIT — see [LICENSE](LICENSE).
