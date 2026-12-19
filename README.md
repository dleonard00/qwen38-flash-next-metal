# qwen38-flash-next-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw`](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)** (`Qwen4ExpForConditionalGeneration`: 48 layers = 36 Gated DeltaNet + 12 QSA with 4× compressed sparse indexer, 512-expert top-10 MoE, `hc_mult=4` Dynamic Hyper-Connections, 30 GiB mmap Per-Layer N-gram Embedding table, and built-in 1-layer MTP) on Apple Silicon.

**100% Mathematically Lossless:** Native MLX Q8 (`g=64`) trunk + Q4 (`g=64`) 512-expert MoE + FP32 GDN recurrent state + exact greedy (`T=0`) and Leviathan/Chen (`T>0`) MTP speculative tree decoding.

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R7)

| Metric | Control 0 (`mlx-serve 26.12.4`) | Move 37 R6 (`e4f194a`) | **Move 37 R7 Winner (`qwen38-http`)** | Gain |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `9.0 – 19.0 s` | `2.47 – 2.52 s` | **`2.82 s`** (`2.31 s` C++ load, 32 lazy slots, Zero-Xcode fallback) | **3.2 – 6.7× vs C0** |
| **Memory RSS / Swap Delta** | `67.55 GiB` / `0 MB` | `69.50 -> 74.09 GiB` (`c16`) | **`69.50 -> 73.90 GiB` (`c16`) / `75.40 GiB` (`c32`) / `0.0 MB`** | **`-0.19 GiB` @ `c16` with `2×` max slots** |
| **Pure AR (`B=1`, C++ CLI)** | — | `99.52 tok/s` | **`99.52 tok/s`** (`20/20` C0 gold, `PASS(-1)`) | Exact lossless parity |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `174.13 tok/s` mean | `209.48` med / `236.30` peak | **`211.40` med / `239.75` peak** | **1.21× vs C0 (`+0.9%` med / `+1.5%` pk)** |
| **`c1 T=0.6` Median (Lossless Spec)** | — | `196.72` med / `232.24` peak | **`195.46` med / `234.54` peak** | Exact Leviathan-Chen `T>0` |
| **`file_edit` Verbatim Edit (Escalating PLD)** | — | `336.46 tok/s` (`B=6→16`) | **`495.59 tok/s`** (`1,145` tok, `B=6→16→32→64`, `PASS`) | **`+47.3%` vs R6 (100% bit-exact)** |
| **Thinking Mode (`T=0.0` / `T=0.6`)** | `182.88 tok/s` | `224.22` / `215.44 tok/s` | **`219.16` (`T=0`) / `222.31` (`T=0.6`) tok/s** (PASS) | **1.20× vs C0 (`+3.2%` `T=0.6` vs R6)** |
| **`c4` Concurrent (`T=0.0` / `T=0.6`, 4 streams)** | `181.75 tok/s` agg | `319.8 / 394.5` (`T=0`) | **`308.6 / 394.9` (`T=0`), `295.7 / 378.2` (`T=0.6`)** (`451.2` C++) | **1.70× agg / 2.17× sum vs C0** |
| **`c8` Concurrent (`T=0.0` / `T=0.6`, 8 streams)** | — | `381.8 / 450.9` (`555.1` C++) | **`352.5 / 462.6` (`T=0`), `359.6 / 448.6` (`T=0.6`)** (**`678.0` C++**) | **`+22.1%` C++ / `+2.6%` sum vs R6** |
| **`c16` Concurrent (`T=0.0`, 16 diverse streams)** | — | `486.6 / 545.3` (`638.4` C++) | **`461.6` agg / `534.2` sum** (**`842.8` C++**, `222.7 ms` TTFT) | **`+32.0%` C++ vs R6 (16 distinct prompts)** |
| **`c16` Concurrent (`T=0.6`, 16 diverse streams)** | — | `474.8 / 529.1` (`563.0` C++) | **`463.4` agg / `525.1` sum** (**`590.1` C++**, `217.9 ms` TTFT) | **`+4.8%` C++ vs R6 (exact Leviathan-Chen)** |
| **`c32` Concurrent (`T=0.0`, 32 streams — NEW!)** | — | *(16-slot max)* | **`604.5` agg / `744.0` sum** (**`1,155.0` C++**, `75.40 GiB` RSS) | **NEW! Beats 2× M5 Ultra `888` on 1 Mac!** |
| **`c32` Concurrent (`T=0.6`, 32 streams — NEW!)** | — | *(16-slot max)* | **`637.9` agg / `771.5` sum** (**`936.9` C++**, `372.8 ms` TTFT) | **NEW! Exact Leviathan-Chen `c32`!** |
| **`4K` Cold Prefill** | `3,264.0 tok/s` | `4,808.2` HTTP / `5,037.2` C++ | **`5,075.7 tok/s`** (`0.814 s` HTTP; **`5,263.3` C++**) | **1.56× vs C0 (`+5.6%` HTTP / `+4.5%` C++)** |
| **`4K` Warm Prefix Cache (`sys+new Q`)** | `290.3 ms` (`5.21×`) | `49.6 ms` (`4,105/4,128`) | **`49.7 ms`** (`4,105/4,128` cached, **`16.4×` cold**) | **`5.84×` vs C0 (`PASS`)** |
| **`8K` Cold Prefill** | — | `4,980.5` HTTP / `5,010.1` C++ | **`5,187.2 tok/s`** (`1.556 s` HTTP; **`5,227.4` C++**) | **`+4.1%` HTTP / `+4.3%` C++ vs R6** |
| **`16K` Cold Prefill** | `5,150.2 tok/s` | `4,911.2` HTTP / `4,940.3` C++ | **`5,107.2` med / `5,109.0` pk** (`3.160 s` HTTP; **`5,152.3` C++**) | **Beats C0 `5,150.2` in C++ (`+4.3%` C++ / `+4.0%` HTTP)!** |
| **`16K` Warm Prefix Cache (`sys+new Q`)** | — | `44.2 ms` (`16,116/16,136`) | **`43.5 ms`** (`16,116/16,136` cached, **`72.6×` cold**) | **`-1.6%` vs R6 (`PASS`)** |
| **`16K` Decode (`160` tok @ 16K ctx)** | `22.36 tok/s` | `146.62 tok/s` (`65.5 ms` TTFT) | **`141.04 tok/s`** (`60.3 ms` TTFT) | **`6.31×` vs C0 (`-7.9%` TTFT vs R6)** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | `3/3 PASS` | `3/3 PASS` | **`3/3 PASS`** (`COBALT-4193`, `QUARTZ-7721`, `AMBER-5508`) | Exact sparse indexer parity |
| **Anthropic `/v1/messages` & OpenAI `/v1/completions`** | `2/2 PASS` | `4/4 PASS` | **`4/4 PASS`** (Sync + SSE on both endpoints) | Full `thinking` + `text` blocks |

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU with Hardware NAX (`120.8 TFLOPS` BF16 NAX, `990.7 GB/s` measured DRAM bandwidth, `192 MB` SLC), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Also Compatible With:** Any Apple Silicon Mac with Metal 4.0/4.1 + Hardware NAX and **≥ 96 GB unified memory** (128 GB M5 Max fits comfortably at `~70–77 GiB` RSS with `0 MB` swap).
- **Toolchain:** Xcode Command Line Tools (`clang++` C++20; **Zero-Xcode runtime Metal 4.1 compilation** automatically compiles `metal/*.metal` at startup if full Xcode `xcrun metal`/`metallib` is absent!) and [`uv`](https://docs.astral.sh/uv/) for isolated Python environment management.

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

### Move 37 R5 Breakthroughs (16-Slot Hetero Bayes Packing, `c8` `+12.3%`, NEW `c16` `431/526 tok/s`, `4K` Warm `2.04×`, `5,003` C++ 4K)
- **Move 37 Heterogeneous Per-Stream Marginal-Gain Bayes Packing (`QWEN38_HETERO_BATCH=1`, `max_b=64`):** Drafts up to `K=3` batched MTP steps while capturing exact GPU `Top2` softmax probabilities (`encode_top2_conf` + parallel `p_argmax2_`, `+0.002 ms`) for `T=0` and exact `SparseDist` probabilities for `T>0`, applies an unbiased Wald/martingale calibration EMA (`cal_ema >= 0.30f` cold-spike-proof clamp), and greedily packs per-stream verify depths `k_i ∈ {0..3}` maximizing `E[emitted] / (T_draft + T_ver(B_tot))` (`0.00000000` Uniform vs Hetero logit diff). Lifts live HTTP `c4` by **`+16.9%` `T=0` / `+15.0%` `T=0.6` sum_dec**, `c8` by **`+12.3%` agg / `+11.0%` sum_dec**, and unlocks **`c16`** at **`431.23 agg / 526.25 sum_dec`** (`703.82 tok/s` C++ CLI)!
- **Batched Zero-Barrier GDN & Dense QSA + Multi-Slot `prefill_batch_cold` + Zero-Penalty `TokGuard`:** Splits multi-slot GDN `conv1d`/`delta` and dense QSA `prep`/`idx_comp`/`sdpa` into 2–3 cross-slot passes (eliminating **`504` barriers/step on `c8` and `1,080` barriers/step on `c16`**!), coalesces simultaneous HTTP bursts with `0.000 ms` `c1` penalty (`TokGuard`), and runs shared-weight `prefill_batch_cold` across all cold prompts in ONE command buffer (`217–225 ms` median TTFT for 16 simultaneous prompts; `0.00000000` repeat determinism via deterministic `B < 256` MoE).
- **Split Lazy 16-Slot `gdn_arena_` / `qsa_kv_arena_` + Dual-Die GPU `zero_u32` Reset (`-0.96 GiB` RSS with `2×` slots!):** Allocates only slot 0 eagerly at cold start (`1.46 GiB` vs `11.67 GiB` upfront KV, dropping C++ init to `2.30 s` and cold RSS to `69.50 GiB`!) and replaces `113 MB` CPU `memset` resets with `0.15 ms` dual-die GPU `zero_u32` (`990 GB/s`), preventing M5 Ultra Die-0 page pinning.
- **8 KB Single-Buffered 8-SG NAX Prefill (`gemm_q8_nax_128x64_sb8`, `hc_mix_up_reduce_nax_64_sb`), In-Place `gdn_wy_prep_32_v2` + `fast::exp2`, `moe_nax_min_b=48`, & Penultimate `<|im_end|>` Turn-Boundary Caching (`4K` Warm `2.04×`, `16K` Warm `1.34×`):** Pushes 4K C++ prefill past **`5,002.8 tok/s`** (`4,506.6 tok/s` live HTTP with `MAX_CHUNK=4160`), 16K C++ to **`4,844.2 tok/s`** (`4,634.1` HTTP), and slashes `sys + new Q` warm TTFT to **`57.1 ms`** (`4K`, `16.1×` cold) and **`60.6 ms`** (`16K`, `57.5×` cold), paired with a 64-entry `45×` faster turn-boundary LRU cache in `tokenizer_helper.py`.
- **Strict 8-Gram/6-Gram Zero-Cost PLD (`cooldown=24`) + 3-Way Parallel Startup + System Hardening:** Delivers **`262.52 tok/s`** (`+26%` over `c1` median) on verbatim `file_edit` tasks with zero regressions on general prose/code, launches `detok.load || tok_client.start || eng.init` in 3-way parallel, and guards against macOS App Nap / GPU throttling via `NSActivityLatencyCritical` + `caffeinate -dims`.

### Move 37 R6 Breakthroughs (`4,808` 4K / `4,980` 8K / `4,914` 16K HTTP Prefill, `44.2 ms` 16K Warm, `486.6 / 545.3` `c16`, `336.5` `file_edit`, `146.6` 16K Decode, Zero-Xcode Metal 4.1)
- **Zero-Split Inline Prefix Checkpoint + Deferred Save After Token 0 (`+302 tok/s` 4K HTTP, `+279 tok/s` 16K HTTP, `-27.1%` 16K Warm TTFT!):** Previously, auto-snapshotting at the penultimate `<|im_end|>` split off a tiny ~20-token trailing chunk (forcing an extra `69.4 GiB` weight DRAM pass) and executed `prefix_cache_.save()` synchronously before emitting token 0. Move 37 R6 captures `s_snap_ple_conv_`/`s_snap_gdn_conv_`/`s_snap_gdn_state_`/`s_snap_mtp_hc_` (`111 MiB` scratch) via `mm_enc_copy_buf` **inline inside the single prefill chunk**, streams `first_tok` to the HTTP client immediately, and commits `PrefixCache::save_from_snap()` AFTER token 0 is pushed — lifting live HTTP `4K` from `4,506.6 -> 4,808.2 tok/s`, `16K` from `4,632.1 -> 4,911.2–4,913.8 tok/s`, and slashing warm TTFT to **`49.6 ms`** (`4K`, `17.3×`) and **`44.2 ms`** (`16K`, `74.3×`)!
- **`MAX_CHUNK=8192` + `16 KB` `BK=128` Hardware NAX Q8 Dense & Q4 MoE Prefill (`gemm_q8_nax_128x64_bk128`, `moe_q4_bucket_gu_swiglu_nax_bk128`, `moe_q4_bucket_down_nax_bk128_atomic`):** Halves 16K weight passes (`4 -> 2` chunks, `-139 GiB` DRAM) and 8K (`2 -> 1` chunk), doubles NAX K-depth (`BK=64 -> 128`, halving threadgroup barriers `80 -> 40` in MoE `gu` and `20 -> 10` in `down`) with coalesced `ulong2` 16B epilogues through dead `smW` and zero register spill (`<= 8,192` floats/TG), pushing raw C++ prefill to **`5,037.2 tok/s` (4K)**, **`5,010.1 tok/s` (8K)**, and **`4,940.3 tok/s` (16K)**!
- **Diverse-Prompt `c8`/`c16` MoE Crossover & Birthday-Paradox Budget (`moe_nax_min_b=96`, `B<=64` Fused Router/MoE, `C16_MAX_B=48`, `C16_HI_K=2`, `TokGuard 16ms/4096`):** Eliminates `p_moe_gather_`, separate `moe_combine`, and `cnt<=3` stack-spilling NAX fallback at `B=48..64` while cutting redundant MTP drafts by 33% and avoiding 512-expert birthday-paradox explosion on 16 diverse HTTP prompts — boosting live HTTP `c4` to **`319.8 / 313.8 agg`** (`+7.0% / +6.3%`), `c8 T=0.6` to **`378.6 agg`** (`+11.7%`), and `c16` to **`486.6 / 545.3` (`T=0`, `+12.8%`)** and **`474.8 / 529.1` (`T=0.6`, `+20.5%`)** while lowering peak `c16` RSS by **`-0.80 GiB`** (`74.89 -> 74.09 GiB`)!
- **Escalating 8-Gram PLD (`B=6 -> B=16`, `0.00 MB` Extra Ring RAM, Exact Rollback+Replay):** On `streak >= 2` verbatim matches, snapshots PLE+36 GDN states into `s_snap_*` (`0.11 ms` GPU DMA), verifies up to `15` draft tokens in ONE GPU pass, and rolls back + replays `n_acc + 1` on any mismatch — rocketing verbatim `file_edit` from `262.52 -> 336.18–336.46 tok/s` (`+28.1%`, 100% bit-exact)!
- **Zero-Xcode Runtime Metal 4.1 Fallback (`native/metal_bridge.mm`, `src/http_server.cpp`, `start.sh`):** Automatically compiles `metal/{common,kernels_qwen38,kernels_prefill}.metal` with `MTLLanguageVersion4_1` at startup when precompiled `build/qwen38.metallib` is absent — verified `20/20` C0 Gold, `0.00000000` repeat determinism, and `0.00000000` Uniform vs Hetero parity on CommandLineTools-only Macs!

### Move 37 R7 Breakthroughs (Beats `mlx-serve` 16K Prefill `5,152.3` C++ / `5,109` HTTP, `5,187` 8K / `5,076` 4K HTTP, `c32` `637.9 / 771.5` HTTP & `1,155` C++, `file_edit` `495.6` `+47.3%`)
- **Bank-Conflict-Free `LDS=136`/`72` Software-Pipelined Hardware NAX Prefill Stack (`-134.9 ms` @ 16K, Beats `mlx-serve 26.12.4`'s `5,150.2`!):** Eliminated Apple GPU 32-bank threadgroup memory conflicts and overlapped Q8/Q4 DRAM dequantization with NAX `matmul2d` execution across all 5 prefill bottlenecks:
  - `gemm_q8_nax_128x64_bk128_p136` (`smW[64][136]` padded + pipelined Q8 loads: `-67.7 ms` @ 16K),
  - `moe_q4_bucket_gu_swiglu_nax_bk128_p136` + `moe_q4_bucket_down_nax_bk128_atomic_p136` (`LDS=136` + pipelined Q4 loads: `-33.9 ms` @ 16K),
  - `gdn_wy_prep_32_v2_p136` + `gdn_wy_scan_32_dd_p136` (`11.26 KiB` padded `smS[32][136]` + `smV[32][40]`: `-10.7 ms` @ 16K),
  - `qsa_sdpa_prefill_nax_2tok_sp_p136` (`smK[32][136]` + 1-time `smP[24..31]` zeroing: `-4.6 ms` @ 16K),
  - `hc_mix_up_reduce_nax_64_sb_p72` + `hc_inject_norm_proj_1tg` (`B >= 128`, fuses HC inject + grouped RMSNorm + `block_inject_proj`, eliminating 192 dispatches & `46.7 GB` DRAM traffic/16K: `-9.3 ms` @ 16K) — pushing raw C++ prefill to **`5,263.3` (4K)**, **`5,227.4` (8K)**, and **`5,152.3` (16K)**, and live HTTP to **`5,075.7` (4K)**, **`5,187.2` (8K)**, and **`5,107.2–5,109.0` (16K)** (`43.5 ms` 16K warm)!
- **2-Bucket Concurrent Wave MoE (`router_topk_and_bucket_512_2b` + Direct-Gather `moe_q4_hot_{gu,dn}_nax16_p136`) + `MAX_SLOTS=32` Lazy KV (`c32` `604.5/744.0` `T=0`, `637.9/771.5` `T=0.6` HTTP, `1,155.0` C++!):** Routes cold experts (`c <= 4`) to 0-KB zero-barrier `moe_q4_verify_*` and hot experts (`c >= 5`) to `BM=16, BN=64, BK=128, LDS=136` direct-gather NAX **concurrently in ONE wave** (zero `moe_gather`, compatible with fused `hc_inject_moe_and_norm`), jumping C++ `c8` `+22.1%` (`678.0`), `c16` `+32.0%` (`842.8`), and unlocking **`c32`** at **`1,155.0 tok/s` C++ / `637.9 agg / 771.5 sum` live HTTP** at only **`75.40 GiB` RSS** (`0.0 MB` swap)!
- **Move 37 4-Regime Per-Slot-Class Latency EMA (`t_ver_ms_ema_[4][8]` + `c32_hi_k=3`):** Eliminates cross-regime MoE birthday-paradox poisoning (where `c4`'s `B=16` latency previously misled `c16`'s Bayes packer into collapsing to `K=0`), lifting diverse-prompt live HTTP `c16 T=0.0` **`+19.7%`** (`385.5 -> 461.6 agg / 534.2 sum`) and `c32` **`+12.9%` sum** (`653.0 -> 744.0 / 771.5 sum`)!
- **Zero-Allocation Flat Open-Addressed Longest-Suffix (`16→12→8→6`-Gram) Escalating `K=5→15→31→63` PLD (`+47.3%` `file_edit` to `495.6 tok/s`, `0.0 ms` 16K overhead):** Replaces 8 `std::unordered_map` hash maps with flat open-addressed tables (`MAX_INGEST_LEN=4096`) and escalates verbatim matches up to `64` tokens/verify step with `0.11 ms` exact PLE/GDN rollback+replay — rocketing `file_edit` from **`336.5 -> 495.6 tok/s`** (`1,145` tok, 100% bit-exact)!

---

## Acknowledgements & Credits

We gratefully acknowledge the open-source engineers, researchers, and community posts whose benchmarks, checkpoints, and insights informed this work:

- **Sebastian Christiansen (`@CerebralCoding_`)** — [X post on 8-user Qwen 3.8 Flash Next scaling](https://x.com/CerebralCoding_/status/2131674515080122457) | [GitHub (`CerebralCoding`)](https://github.com/CerebralCoding) — Analysis of 8-user concurrent throughput scaling and continuous-batching trade-offs for Qwen 3.8 Flash Next on Apple M5 Ultra.
- **Alex Cheema (`@alexocheema`) & EXO Labs (`@exolabs`)** — [X post (2× M5 Ultra 888 tok/s 8-user benchmark)](https://x.com/alexocheema/status/2131391422276477385) ([follow-up](https://x.com/alexocheema/status/2131393920009703665)) | [GitHub (`exo-explore/exo`)](https://github.com/exo-explore/exo) — Reference 8-user M5 Ultra scaling target (`~444 tok/s` per M5 Ultra; our single-Mac C++ `c8` reaches `678.0 tok/s`, `c16` reaches `842.8 tok/s`, and `c32` reaches **`1,155.0 tok/s`**!).
- **Dan Alcu (`ddalcu`) & `mlx-serve`** — [GitHub (`ddalcu/mlx-serve`)](https://github.com/ddalcu/mlx-serve) | [Hugging Face checkpoint (`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw`)](https://huggingface.co/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw) — Native `iQ-MLX-4.7bpw` quantized checkpoint, Control-0 parity reference, and QSA/GDN prefill architecture benchmark.
- **`bleugreen` & `jundot` (`oMLX`)** — [oMLX PR `#6203` (GPU Top-K / sparse candidate sampling)](https://github.com/jundot/omlx/pull/6203) & [PR `#6059`](https://github.com/jundot/omlx/pull/6059) | [GitHub (`jundot/omlx`)](https://github.com/jundot/omlx) — Inspiration for zero-extra-RAM GPU Top-K/candidate sampling and Apple Silicon batching optimizations.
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
| `--max-concurrent` | `32` (≥256 GiB) / `16` | `MAX_CONCURRENT` | Number of lazy concurrent KV/GDN slots (`1..32`) |
| `--mtp-depth` | `3` | `MTP_DEPTH` | Built-in MTP speculative draft depth |
| `--batch-k` | `3` | `BATCH_K` | Concurrent batched Hetero Bayes MTP max steps per cycle |
| `--no-draft-q4` | `false` | — | Disable 144 MB SLC-resident Q4 draft head (use full Q8 LM head) |
| `--no-pld` | `false` | `QWEN38_USE_PLD` | Disable Zero-Alloc Longest-Suffix (`16→8→6`-gram) escalating PLD (enabled by default) |
| `--no-prefix-cache` | `false` | — | Disable KV/GDN prefix caching |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `QWEN38_HETERO_BATCH` | `1` | Enable Move 37 4-Regime Heterogeneous Per-Stream Marginal-Gain Bayes Packing (`0` = uniform/EMA) |
| `QWEN38_HETERO_MAX_B` | `64` | Maximum packed verification tokens per batch step for `c<=8` (`16..128`) |
| `QWEN38_C16_MAX_B` | `48` | Packed verify token cap when `9..16` concurrent streams are active |
| `QWEN38_C16_HI_K` | `2` | Max MTP draft steps when `9..16` concurrent streams are active (`0..3`) |
| `QWEN38_C32_MAX_B` | `128` | Packed verify token cap when `17..32` concurrent streams are active (`32..128`) |
| `QWEN38_C32_HI_K` | `3` | Max MTP draft steps when `17..32` concurrent streams are active (`0..3`) |
| `QWEN38_MOE_2B` | `1` | Enable 2-Bucket Concurrent Wave MoE (`c<=4` zero-barrier ver + `c>=5` direct-gather `nax16_p136`) |
| `QWEN38_MOE_2B_MIN_B` | `24` | Minimum verify batch `B` to enable 2-Bucket Concurrent Wave MoE (`8..128`) |
| `QWEN38_MOE_2B_SPLIT` | `4` | Expert count threshold `c` splitting Bucket A (GEMV) vs Bucket B (direct-gather NAX16) |
| `QWEN38_MOE_NAX_MIN_B` | `96` | Batch threshold switching from zero-gather fused Q4 MoE to bucketed prefill NAX MoE |
| `QWEN38_MAX_CHUNK` | `8192` | Maximum prefill chunk size (`4160`..`8192`, halves 8K/16K weight DRAM passes) |
| `QWEN38_Q8_P136` | `1` | Enable bank-conflict-free `LDS=136` software-pipelined Q8 NAX prefill (`gemm_q8_nax_128x64_bk128_p136`) |
| `QWEN38_MOE_P136` | `1` | Enable `LDS=136` software-pipelined Q4 MoE prefill (`moe_q4_bucket_*_bk128*_p136`) |
| `QWEN38_GDN_P136` | `1` | Enable `LDS=136` padded Direct-Device WY NAX GDN prefill (`gdn_wy_{prep,scan}_32*_p136`) |
| `QWEN38_QSA_R7` | `1` | Enable `LDS=136` padded 2-token sparse NAX QSA prefill (`qsa_sdpa_prefill_nax_2tok_sp_p136`) |
| `QWEN38_HC_FUSE_INJ` | `1` | Enable fused 1-TG `hc_inject_norm_proj_1tg` for prefill (`B >= 128`) |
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
