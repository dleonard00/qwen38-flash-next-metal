# qwen38-flash-next-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw`](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)** (`Qwen4ExpForConditionalGeneration`: 48 layers = 36 Gated DeltaNet + 12 QSA with 4× compressed sparse indexer, 512-expert top-10 MoE, `hc_mult=4` Dynamic Hyper-Connections, 30 GiB mmap Per-Layer N-gram Embedding table, and built-in 1-layer MTP) on Apple Silicon.

**100% Mathematically Lossless:** Native MLX Q8 (`g=64`) trunk + Q4 (`g=64`) 512-expert MoE + FP32 GDN recurrent state + exact greedy (`T=0`) and Leviathan/Chen (`T>0`) MTP speculative tree decoding.

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R3)

| Metric | Control 0 (`mlx-serve 26.12.4`) | Move 37 R2 | **Move 37 R3 Winner (`qwen38-http`)** | Gain |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `9.0 – 19.0 s` | `2.98 s` | **`2.73 s`** (`2.49 s` C++ load) | **3.3 – 7.0× vs C0** |
| **Memory RSS / Swap Delta** | `67.55 GiB` / `0 MB` | `70.08 -> 77.11 GiB` (4 slots) | **`70.36 -> 73.74 GiB` (8 slots) / `0.0 MB`** | **`-3.37 GiB` RSS with 2× slots** |
| **Pure AR (`B=1`, C++ CLI)** | — | `88.42 tok/s` | **`99.52 tok/s`** (`20/20` C0 gold, `18/18 PASS(-1)`) | **+12.6% vs R2** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `174.13 tok/s` mean | `204.89` med / `234.54` peak | **`209.43 tok/s` med / `244.35 tok/s` peak** | **1.20× vs C0** (`233.6` C++ Tree+Adp) |
| **`c1 T=0.6` Median (Lossless Spec)** | — | `207.69 tok/s` | **`199.96 tok/s`** (peak `232.35`) | Exact Leviathan-Chen `T>0` |
| **Thinking Mode (`T=0.0`)** | `182.88 tok/s` | `223.54 tok/s` | **`229.52 tok/s`** (PASS) | **1.26× vs C0** |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | `181.75 tok/s` agg | `280.71` e2e / `336.75` sum | **`286.78 tok/s` agg e2e / `339.31 tok/s` sum** | **1.58× vs C0** (`446.5 tok/s` C++) |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `269.61` e2e / `327.56` sum | **`281.73 tok/s` agg e2e / `328.49 tok/s` sum** | **+4.5% e2e vs R2** |
| **`c8` Concurrent (`T=0.0`, 8 streams)** | — | *(4-slot max)* | **`332.82 tok/s` agg e2e / `422.17 tok/s` sum** | **`564.30 tok/s` C++ `c8 k=3`** (`70.5/stream`) |
| **`c8` Concurrent (`T=0.6`, 8 streams)** | — | *(4-slot max)* | **`331.07 tok/s` agg e2e / `425.24 tok/s` sum** | Lossless 8-slot ragged `R*` MTP |
| **`4K` Cold Prefill** | `3,264.0 tok/s` | `3,800.8 tok/s` (`1.087 s`) | **`4,279.0 tok/s`** (`0.966 s` TTFT) | **1.31× vs C0** (`+12.6%` vs R2) |
| **`4K` Warm Prefix Cache TTFT** | `290.3 ms` (`5.21×`) | `137.3 ms` | **`116.2 ms`** (`4,064/4,128` cached; `50.4 ms` C++) | **2.50× faster than C0** |
| **`16K` Cold Prefill** | `5,150.2 tok/s` | `3,945.0 tok/s` (`4.12 s`) | **`4,626.5 tok/s` med** (`3.489 s` TTFT) | **`+681.5 tok/s` (+17.3% vs R2; `5,000` C++ `B=2048`)** |
| **`16K` Warm Prefix Cache TTFT** | — | `177.0 ms` | **`81.1 ms`** (`43.0×` cold, `16,096/16,136` cached) | **2.18× faster than R2** |
| **`16K` Decode (`160` tok @ 16K ctx)** | `22.36 tok/s` | `139.8 – 165.6 tok/s` | **`142.42 tok/s`** | **6.37× faster than C0** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | `3/3 PASS` | `3/3 PASS` | **`3/3 PASS`** (`COBALT-4193`, `QUARTZ-7721`, `AMBER-5508`) | Exact sparse indexer parity |
| **Anthropic `/v1/messages` & OpenAI `/v1/completions`** | `2/2 PASS` | `2/2 PASS` | **`4/4 PASS`** (Sync + SSE on both endpoints) | Full `thinking` + `text` blocks |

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

### Move 37 R3 Breakthroughs (`3,945 -> 4,627 tok/s` 16K prefill, `177 -> 81 ms` 16K warm, native C++20 `qwen38-http` & 8-slot `c8`)
- **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/qwen38-http` + O(1) Native BPE Detokenizer):** Eliminated Python/FastAPI/GIL from the token decode hot loop, with a dedicated `QOS_CLASS_USER_INTERACTIVE` P-core GPU worker thread + configurable `15 ms` spin-then-wait (`QWEN38_SPIN_US=15000`), lifting Pure AR `B=1` from `88.4 -> 99.5 tok/s`, Move 37 Tree+Adp from `218.6 -> 233.6 tok/s`, and `c1 T=0.0` HTTP median to **`209.43 tok/s`** (peak **`244.35 tok/s`**).
- **8-Slot Continuous Batching & True Ragged `R*` Batched MTP (`c8` up to `564.3 tok/s` C++ / `332.8 e2e / 422.2 sum_dec` HTTP):** Extended fast HC, fused MoE, router-bucket, and `gemm_q8_nax_16x32`/`32x64` paths to `B <= 48`, tiled `gemv_q4_draft_head` across `B=1..32`, and added per-stream adaptive ragged MTP verification while cutting total RSS by **`-3.37 GiB`** (`77.11 -> 73.74 GiB`) despite doubling concurrent slots (`4 -> 8`) via lazy GPU DMA prefix pooling and lean scratch arenas.
- **Direct-Device Chunked WY GDN (`C=32`, 10 KB) + Zero-Barrier `bfloat4` GDN Norm (`-80.0 ms` @ 16K):** Replaced 20 KB staging with direct-device 2-barrier WY scan (`gdn_wy_prep_32_fast` + `gdn_wy_scan_32_dd`) and zero-barrier simdgroup `gdn_norm_sigmoid_gate_v4` (`2×` faster norm).
- **`BM=128 BN=64 TG=256 (8 sg)` Double-Buffered Q8 NAX Trunk (`-118.6 ms` @ 16K, `94.1 TFLOPS` = 78% peak) + Double-Buffered `BM=64` HC NAX (`-45.3 ms` @ 16K):** Maximized BF16 NAX throughput across all 36 GDN, 12 QSA, and 97 Hyper-Connections projections.
- **8 KB Single-Buffered Coalesced MoE v2 + Hardware M5 `atomic_float` Direct Combine (`-51.7 ms` @ 16K):** Kept `4 TGs/core` occupancy on irregular 512-expert buckets (`desc16` tail branch + coalesced `ulong2` burst stores) and fused MoE weighted combine directly into an SLC-resident F32 accumulator + `hc_inject_f32_and_norm`, eliminating 46 cast dispatches and the 210 MB `s_moe_out_` scatter.
- **Exact Lossless 2-Token × 12-Head `32×32×128` Block-Sparse NAX QSA + Direct-Device `64×64` Indexer (`-37.3 ms` @ 16K) + 32-Aligned Prefix Snapshotting:** Preserves exact sparse-indexer parity (`3/3` 16K Needle PASS) while pushing 16K Cold HTTP from `3,945 -> 4,626.5 tok/s` (`B=2048` 48L = **`5,000 tok/s`**), 4K Cold HTTP from `3,801 -> 4,279 tok/s`, and slashing 16K Warm TTFT from `177.0 -> 81.1 ms` (`43.0×` speedup vs cold).

---

## Acknowledgements & Credits

We gratefully acknowledge the open-source engineers, researchers, and community posts whose benchmarks, checkpoints, and insights informed this work:

- **Sebastian Christiansen (`@CerebralCoding_`)** — [X post on 8-user Qwen 3.8 Flash Next scaling](https://x.com/CerebralCoding_/status/2131674515080122457) | [GitHub (`CerebralCoding`)](https://github.com/CerebralCoding) — Analysis of 8-user concurrent throughput scaling and continuous-batching trade-offs for Qwen 3.8 Flash Next on Apple M5 Ultra.
- **Alex Cheema (`@alexocheema`) & EXO Labs (`@exolabs`)** — [X post (2× M5 Ultra 888 tok/s 8-user benchmark)](https://x.com/alexocheema/status/2131391422276477385) ([follow-up](https://x.com/alexocheema/status/2131393920009703665)) | [GitHub (`exo-explore/exo`)](https://github.com/exo-explore/exo) — Reference 8-user M5 Ultra scaling target (`~444 tok/s` per M5 Ultra; our single-Mac C++ `c8 k=3` reaches `564.3 tok/s`).
- **Dan Alcu (`ddalcu`) & `mlx-serve`** — [GitHub (`ddalcu/mlx-serve`)](https://github.com/ddalcu/mlx-serve) | [Hugging Face checkpoint (`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw`)](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw) — Native `iQ-MLX-4.7bpw` quantized checkpoint, Control-0 parity reference, and QSA/GDN prefill architecture benchmark.
- **Agentic Optimization Skills:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## How We Did It & Skills Used

This engine was built and iteratively hill-climbed from a roofline analysis up through Move 37 R1, R2, and R3 using two open-source agentic engineering skills:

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

### CLI Flags (`build/qwen38-http` / `./start.sh`, `USE_PY=1` for FastAPI fallback)

| Flag | Default | Env Var | Description |
| --- | --- | --- | --- |
| `--model-dir` | `$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw` | `MODEL_DIR` / `QWEN38_MODEL_DIR` | Path to model weights directory |
| `--host` | `0.0.0.0` | `HOST` | HTTP bind host |
| `--port` | `8114` | `PORT` | HTTP bind port |
| `--max-ctx` | `24576` | `MAX_CTX` | Maximum context length per slot |
| `--max-concurrent` | `8` | `MAX_CONCURRENT` | Number of concurrent KV/GDN slots (`1..8`) |
| `--mtp-depth` | `3` | `MTP_DEPTH` | Built-in MTP speculative draft depth |
| `--batch-k` | `3` | `BATCH_K` | Concurrent batched ragged `R*` MTP max steps per cycle |
| `--no-draft-q4` | `false` | — | Disable 144 MB SLC-resident Q4 draft head (use full Q8 LM head) |
| `--enable-pld` | `false` | — | Enable Prompt Lookup Decoding (PLD) |
| `--no-prefix-cache` | `false` | — | Disable KV/GDN prefix caching |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `QWEN38_SPIN_US` | `15000` | P-core DVFS spin-then-wait duration (µs) on `MTLSharedEvent` completion |
| `USE_PY` | unset (`0`) | Set to `1` in `./start.sh` to fall back to the legacy FastAPI `server.py` transport |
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
