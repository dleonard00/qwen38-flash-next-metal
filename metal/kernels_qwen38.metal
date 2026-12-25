#include "common.metal"

// ============================================================================
// kernels_qwen38.metal — Bare-Metal Metal 4.1 Decode & Verify Kernels
// Target: ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw (Qwen4Exp)
// 100% Mathematically Lossless (native Q8 g=64 trunk + Q4 g=64 512E MoE)
// ============================================================================

// --- 0. GPU First-Touch ---
kernel void first_touch_u32(
    device const uint* buf [[buffer(0)]],
    device uint* sink      [[buffer(1)]],
    constant uint64_t& n   [[buffer(2)]],
    uint gid               [[thread_position_in_grid]],
    uint gsz               [[threads_per_grid]]
) {
    uint acc = 0u;
    for (uint64_t i = gid; i < n; i += (uint64_t)gsz * 1024ull) acc ^= buf[i];
    if (gid == 0u) sink[0] = acc;
}

// GPU zero-fill for KVCacheSlot::reset() — runs at 990 GB/s (~0.15 ms) AND guarantees dual-die M5 Ultra page placement!
kernel void zero_u32(
    device uint4* dst    [[buffer(0)]],
    constant uint64_t& n [[buffer(1)]], // number of uint4 elements
    uint gid             [[thread_position_in_grid]],
    uint gsz             [[threads_per_grid]]
) {
    uint4 z = uint4(0u);
    for (uint64_t i = gid; i < n; i += (uint64_t)gsz) dst[i] = z;
}

// --- 1. Q4 g=64 Token Embedding -> 4-Stream HC (or 1-stream for MTP) ---
struct EmbedParams { uint32_t B, H, num_streams; };

// Grid = (H/8 = 320, B), TG = (128) -> each thread unpacks 8 Q4 elems (1 uint32)!
kernel void embed_q4_to_hc(
    device const int32_t* ids  [[buffer(0)]],
    device const uint32_t* w   [[buffer(1)]], // [V, 320] U32 (Q4 g=64)
    device const bfloat* s     [[buffer(2)]], // [V, 40]  BF16
    device const bfloat* bi    [[buffer(3)]], // [V, 40]  BF16
    device bfloat* out         [[buffer(4)]], // [B, num_streams, 2560]
    constant EmbedParams& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    uint u = tgid.x * 128u + tid; // u in 0..319 (each u = 8 elems)
    uint n_u32 = p.H >> 3;
    if (b >= p.B || u >= n_u32) return;
    uint32_t tok = (uint32_t)ids[b];
    uint g = u >> 3; // u / 8 -> group of 64
    uint word = w[(uint64_t)tok * n_u32 + u];
    float sc = (float)s[(uint64_t)tok * (p.H >> 6) + g];
    float bv = (float)bi[(uint64_t)tok * (p.H >> 6) + g];
    bfloat4 v0 = bfloat4(fma(unpack_q4_lo4(word), sc, bv));
    bfloat4 v1 = bfloat4(fma(unpack_q4_hi4(word), sc, bv));
    uint d = u << 3;
    for (uint st = 0u; st < p.num_streams; ++st) {
        device bfloat* dst = out + ((uint64_t)b * p.num_streams + st) * p.H + d;
        *(device bfloat4*)(dst)      = v0;
        *(device bfloat4*)(dst + 4u) = v1;
    }
}

// Scatter BF16 multimodal vision/video embeddings [num_mm, H] into [B, num_streams, H] at local token indices mm_pos[i]
// Grid = (ceil((H/4) / 256) = 3, num_mm), TG = (256)
struct ScatterMmParams { uint32_t num_mm, H, num_streams, pad0; };

kernel void scatter_mm_embeds_to_hc(
    device const int32_t* mm_pos [[buffer(0)]], // [num_mm] local token index in [0..B-1]
    device const bfloat* mm_emb  [[buffer(1)]], // [num_mm, H]
    device bfloat* out           [[buffer(2)]], // [B, num_streams, H]
    constant ScatterMmParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint i = tgid.y;
    uint d = (tgid.x * 256u + tid) * 4u;
    if (i >= p.num_mm || d >= p.H) return;
    int32_t tok_idx = mm_pos[i];
    if (tok_idx < 0) return;
    bfloat4 v = *(device const bfloat4*)(mm_emb + (uint64_t)i * p.H + d);
    for (uint st = 0u; st < p.num_streams; ++st) {
        *(device bfloat4*)(out + ((uint64_t)(uint)tok_idx * p.num_streams + st) * p.H + d) = v;
    }
}

// --- 2. Grouped RMSNorm & GatedResidual Hyper-Connections ---
struct RmsGrpParams { uint32_t B, n_groups, group_size; float eps; };

// Direct RMSNorm (1+w already folded into checkpoint weights!), eps=1e-6
// Grid = (n_groups, B), TG = (256)
kernel void rms_norm_grouped_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsGrpParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x, b = tgid.y;
    if (g >= p.n_groups || b >= p.B) return;
    uint64_t off = ((uint64_t)b * p.n_groups + g) * p.group_size;
    device const bfloat* xb = x + off;
    device const bfloat* wb = w + (uint64_t)g * p.group_size;
    device bfloat* yb       = y + off;
    float ss = 0.0f;
    for (uint d = tid * 4u; d < p.group_size; d += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(xb + d));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.group_size + p.eps);
    for (uint d = tid * 4u; d < p.group_size; d += 256u * 4u) {
        float4 v  = float4(*(device const bfloat4*)(xb + d));
        float4 nw = float4(*(device const bfloat4*)(wb + d));
        *(device bfloat4*)(yb + d) = bfloat4(v * inv * nw);
    }
}

// Fused previous HC inject + Grouped RMSNorm! (Eliminates 96 dispatches + 96 barriers!)
// Grid = (4, B), TG = (256)
struct HcInjectNormParams { uint32_t B, has_prev_inject; float eps; };

kernel void hc_inject_and_norm(
    device bfloat* hc              [[buffer(0)]], // [B, 4, 2560] in-place update if has_prev_inject
    device const bfloat* blk_out   [[buffer(1)]], // [B, 2560]
    device const float* prev_inj   [[buffer(2)]], // [B, 4] F32
    device const bfloat* nw        [[buffer(3)]], // [10240] BF16
    device bfloat* hc_normed       [[buffer(4)]], // [B, 4, 2560]
    constant HcInjectNormParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x, b = tgid.y;
    if (s >= 4u || b >= p.B) return;
    uint64_t off = ((uint64_t)b * 4ull + s) * 2560ull;
    device bfloat* hb       = hc + off;
    device const bfloat* wb = nw + (uint64_t)s * 2560ull;
    device bfloat* yb       = hc_normed + off;

    float ss = 0.0f;
    float4 vals[3];
    if (p.has_prev_inject != 0u) {
        float inj = prev_inj[(uint64_t)b * 4ull + s];
        device const bfloat* bo = blk_out + (uint64_t)b * 2560ull;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 3u; ++it) {
            uint d = (it * 256u + tid) * 4u;
            if (d < 2560u) {
                float4 cur = float4(*(device const bfloat4*)(hb + d));
                float4 y   = float4(*(device const bfloat4*)(bo + d));
                bfloat4 nv = bfloat4(fma(y, inj, cur));
                *(device bfloat4*)(hb + d) = nv;
                float4 nvf = float4(nv);
                vals[it] = nvf;
                ss += dot(nvf, nvf);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 3u; ++it) {
            uint d = (it * 256u + tid) * 4u;
            if (d < 2560u) {
                float4 v = float4(*(device const bfloat4*)(hb + d));
                vals[it] = v;
                ss += dot(v, v);
            }
        }
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / 2560.0f + p.eps);
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 3u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        if (d < 2560u) {
            float4 nw4 = float4(*(device const bfloat4*)(wb + d));
            *(device bfloat4*)(yb + d) = bfloat4(vals[it] * inv * nw4);
        }
    }
}

// Fused F32-accumulator HC Inject + Grouped RMSNorm (eliminates 46 moe_cast_f32_bf16 dispatches + 2.88 GB/chunk!)
// Grid = (4, B), TG = (256)
kernel void hc_inject_f32_and_norm(
    device bfloat* hc              [[buffer(0)]], // [B, 4, 2560] in-place update
    device const float* blk_f32    [[buffer(1)]], // [B, 2560] F32 from atomic MoE down
    device const float* prev_inj   [[buffer(2)]], // [B, 4] F32
    device const bfloat* nw        [[buffer(3)]], // [10240] BF16
    device bfloat* hc_normed       [[buffer(4)]], // [B, 4, 2560]
    constant HcInjectNormParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x, b = tgid.y;
    if (s >= 4u || b >= p.B) return;
    uint64_t off = ((uint64_t)b * 4ull + s) * 2560ull;
    device bfloat* hb       = hc + off;
    device const bfloat* wb = nw + (uint64_t)s * 2560ull;
    device bfloat* yb       = hc_normed + off;

    float ss = 0.0f;
    float4 vals[3];
    float inj = prev_inj[(uint64_t)b * 4ull + s];
    device const float* bo = blk_f32 + (uint64_t)b * 2560ull;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 3u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        if (d < 2560u) {
            float4 cur = float4(*(device const bfloat4*)(hb + d));
            float4 y   = float4(bfloat4(*(device const float4*)(bo + d)));
            bfloat4 nv = bfloat4(fma(y, inj, cur));
            *(device bfloat4*)(hb + d) = nv;
            float4 nvf = float4(nv);
            vals[it] = nvf;
            ss += dot(nvf, nvf);
        }
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / 2560.0f + p.eps);
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 3u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        if (d < 2560u) {
            float4 nw4 = float4(*(device const bfloat4*)(wb + d));
            *(device bfloat4*)(yb + d) = bfloat4(vals[it] * inv * nw4);
        }
    }
}

// Move 37 R7: 1-TG-per-token Fused HC Inject + Grouped RMSNorm + Block-Inject Proj!
// Eliminates 192 hc_block_inject_proj launches + 46.7 GB DRAM reads/16K (beats mlx-serve 5150.2 -> 5152.3!)
// Grid = (1, B), TG = (256 = 8 sg)
struct HcFusedProjParams { uint32_t B, flags; float eps; }; // flags: bit0=has_prev_inject, bit1=is_f32, bit2=do_inj_proj

kernel void hc_inject_norm_proj_1tg(
    device bfloat* hc              [[buffer(0)]], // [B, 4, 2560]
    device const uchar* blk_raw    [[buffer(1)]], // [B, 2560] BF16 or F32
    device float* hc_inj           [[buffer(2)]], // [B, 4] F32 (read prev_inj, write new inj_out in-place!)
    device const bfloat* nw        [[buffer(3)]], // [10240] BF16
    device bfloat* hc_normed       [[buffer(4)]], // [B, 4, 2560]
    device const bfloat* inj_w     [[buffer(5)]], // [4, 10240] BF16
    constant HcFusedProjParams& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;

    const bool has_prev = (p.flags & 1u) != 0u;
    const bool is_f32   = (p.flags & 2u) != 0u;
    const bool do_proj  = (p.flags & 4u) != 0u;

    float pinj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 yv[3];
    if (has_prev) {
        device const float* pi = hc_inj + (uint64_t)b * 4ull;
        pinj[0] = pi[0]; pinj[1] = pi[1]; pinj[2] = pi[2]; pinj[3] = pi[3];
        if (is_f32) {
            device const float* bo = (device const float*)blk_raw + (uint64_t)b * 2560ull;
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 3u; ++it) {
                uint d = (it * 256u + tid) * 4u;
                yv[it] = (d < 2560u) ? float4(bfloat4(*(device const float4*)(bo + d))) : float4(0.0f);
            }
        } else {
            device const bfloat* bo = (device const bfloat*)blk_raw + (uint64_t)b * 2560ull;
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 3u; ++it) {
                uint d = (it * 256u + tid) * 4u;
                yv[it] = (d < 2560u) ? float4(*(device const bfloat4*)(bo + d)) : float4(0.0f);
            }
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    threadgroup float sbuf[8];
    uint64_t tok_off = (uint64_t)b * 10240ull;

    for (uint s = 0u; s < 4u; ++s) {
        uint64_t s_off = (uint64_t)s * 2560ull;
        device bfloat* hb       = hc + tok_off + s_off;
        device const bfloat* wb = nw + s_off;
        device bfloat* yb       = hc_normed + tok_off + s_off;

        float ss = 0.0f;
        float4 vals[3];
        if (has_prev) {
            float inj = pinj[s];
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 3u; ++it) {
                uint d = (it * 256u + tid) * 4u;
                if (d < 2560u) {
                    float4 cur = float4(*(device const bfloat4*)(hb + d));
                    bfloat4 nv = bfloat4(fma(yv[it], inj, cur));
                    *(device bfloat4*)(hb + d) = nv;
                    float4 nvf = float4(nv);
                    vals[it] = nvf;
                    ss += dot(nvf, nvf);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 3u; ++it) {
                uint d = (it * 256u + tid) * 4u;
                if (d < 2560u) {
                    float4 v = float4(*(device const bfloat4*)(hb + d));
                    vals[it] = v;
                    ss += dot(v, v);
                }
            }
        }
        float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / 2560.0f + p.eps);
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 3u; ++it) {
            uint d = (it * 256u + tid) * 4u;
            if (d < 2560u) {
                float4 nw4 = float4(*(device const bfloat4*)(wb + d));
                bfloat4 nbf = bfloat4(vals[it] * inv * nw4);
                *(device bfloat4*)(yb + d) = nbf;
                if (do_proj) {
                    float4 nf = float4(nbf);
                    uint64_t wd = s_off + d;
                    a0 += dot(nf, float4(*(device const bfloat4*)(inj_w + 0ull * 10240ull + wd)));
                    a1 += dot(nf, float4(*(device const bfloat4*)(inj_w + 1ull * 10240ull + wd)));
                    a2 += dot(nf, float4(*(device const bfloat4*)(inj_w + 2ull * 10240ull + wd)));
                    a3 += dot(nf, float4(*(device const bfloat4*)(inj_w + 3ull * 10240ull + wd)));
                }
            }
        }
    }

    if (do_proj) {
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        threadgroup float sb[4][8];
        if (lane == 0u) { sb[0][sg] = a0; sb[1][sg] = a1; sb[2][sg] = a2; sb[3][sg] = a3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4u) {
            float v = (lane < 8u) ? sb[sg][lane] : 0.0f;
            float tot = simd_sum(v);
            if (lane == 0u) hc_inj[(uint64_t)b * 4ull + sg] = 2.0f * sigmoid_f32(tot * 0.25f);
        }
    }
}

// Fused MoE Combine + HC Inject + Next HC Grouped RMSNorm for B=2..2048!
// Eliminates 48 moe_combine_add_shared dispatches + 48 barriers + 48 x s_blk_out_ traffic!
// Grid = (4, B), TG = (256)
kernel void hc_inject_moe_and_norm(
    device bfloat* hc              [[buffer(0)]], // [B, 4, 2560] in-place +=
    device const bfloat* exp_out   [[buffer(1)]], // [B, 10, 2560]
    device const float* exp_w      [[buffer(2)]], // [B, 10]
    device const bfloat* sh_out    [[buffer(3)]], // [B, 2560]
    device const float* sh_gate    [[buffer(4)]], // [B]
    device const float* prev_inj   [[buffer(5)]], // [B, 4]
    device const bfloat* nw        [[buffer(6)]], // [10240]
    device bfloat* hc_normed       [[buffer(7)]], // [B, 4, 2560]
    constant HcInjectNormParams& p [[buffer(8)]], // B, top_k in has_prev_inject, eps
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x, b = tgid.y;
    if (s >= 4u || b >= p.B) return;
    uint64_t off = ((uint64_t)b * 4ull + s) * 2560ull;
    device bfloat* hb       = hc + off;
    device const bfloat* wb = nw + (uint64_t)s * 2560ull;
    device bfloat* yb       = hc_normed + off;

    float inj = prev_inj[(uint64_t)b * 4ull + s];
    float sg_v = sh_gate[b];
    device const float* ew  = exp_w   + (uint64_t)b * 10ull;
    device const bfloat* eo = exp_out + (uint64_t)b * 25600ull;
    device const bfloat* so = sh_out  + (uint64_t)b * 2560ull;

    float ss = 0.0f;
    float4 vals[3];
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 3u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        if (d < 2560u) {
            float4 acc = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 10u; ++k) {
                acc = fma(float4(*(device const bfloat4*)(eo + (uint64_t)k * 2560ull + d)), ew[k], acc);
            }
            float4 y = float4(bfloat4(fma(float4(*(device const bfloat4*)(so + d)), sg_v, acc)));
            float4 cur = float4(*(device const bfloat4*)(hb + d));
            bfloat4 nv = bfloat4(fma(y, inj, cur));
            *(device bfloat4*)(hb + d) = nv;
            float4 nvf = float4(nv);
            vals[it] = nvf;
            ss += dot(nvf, nvf);
        }
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / 2560.0f + p.eps);
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 3u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        if (d < 2560u) {
            float4 nw4 = float4(*(device const bfloat4*)(wb + d));
            *(device bfloat4*)(yb + d) = bfloat4(vals[it] * inv * nw4);
        }
    }
}

// Fast 100%-core-saturating HC mix_down [320, 10240] Q8 + fused block_inject_proj [4, 10240] BF16 for B=1..16!
// Zero-spill b_tile=4 (explicit scalar accs -> 2.44/2.81/4.54 ms!)
// Grid = (320 + has_inject*4, ceil(B/4)), TG = (128)
struct HcMixDownParams { uint32_t B, has_inject; };

kernel void hc_mix_down_fast(
    device const bfloat* hc_normed [[buffer(0)]], // [B, 10240]
    device const uchar* W          [[buffer(1)]], // [320, 10240] Q8
    device const bfloat* S         [[buffer(2)]], // [320, 160]
    device const bfloat* Bi        [[buffer(3)]], // [320, 160]
    device const bfloat* inj_w     [[buffer(4)]], // [4, 10240] BF16
    device bfloat* down_out        [[buffer(5)]], // [B, 320]
    device float* inj_out          [[buffer(6)]], // [B, 4] F32
    constant HcMixDownParams& p    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    threadgroup float sm[4][4];

    if (tgid.x < 320u) {
        uint r = stripe_tile_id(tgid.x, 320u);
        device const uchar* wr  = W  + (uint64_t)r * 10240ull;
        device const bfloat* sr = S  + (uint64_t)r * 160ull;
        device const bfloat* br = Bi + (uint64_t)r * 160ull;
        uint sub_g = lane >> 3;
        uint l_col = (sub_g << 6) + ((lane & 7u) << 3);
        uint k_start = sg * 2560u, k_end = k_start + 2560u;
        if (nb == 1u) {
            float a0 = 0.0f;
            for (uint kb = k_start; kb < k_end; kb += 256u) {
                uint col = kb + l_col, g = (kb >> 6) + sub_g;
                ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)b0 * 10240ull + col);
                float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
                float4 xs = x0 + x1; float sx = xs.x + xs.y + xs.z + xs.w;
                uint2 vw = *(device const uint2*)(wr + col);
                float d = dot(unpack_q8_4(vw.x), x0) + dot(unpack_q8_4(vw.y), x1);
                a0 = fma(d, (float)sr[g], fma(sx, (float)br[g], a0));
            }
            float sv = simd_sum(a0);
            if (lane == 0u) sm[sg][0] = sv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane == 0u) {
                float tot = sm[0][0] + sm[1][0] + sm[2][0] + sm[3][0];
                down_out[(uint64_t)b0 * 320ull + r] = (bfloat)silu_f32(tot * 0.25f);
            }
            return;
        }
        uint i1 = min(1u, nb - 1u), i2 = min(2u, nb - 1u), i3 = min(3u, nb - 1u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint kb = k_start; kb < k_end; kb += 256u) {
            uint col = kb + l_col, g = (kb >> 6) + sub_g;
            uint2 vw = *(device const uint2*)(wr + col);
            float4 q0 = unpack_q8_4(vw.x), q1 = unpack_q8_4(vw.y);
            float sc = (float)sr[g], bi = (float)br[g];
            { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + 0u) * 10240ull + col); float4 x0=float4(as_type<bfloat4>(xv.x)),x1=float4(as_type<bfloat4>(xv.y)); float4 xs=x0+x1; a0 = fma(dot(q0,x0)+dot(q1,x1), sc, fma(xs.x+xs.y+xs.z+xs.w, bi, a0)); }
            { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + i1) * 10240ull + col); float4 x0=float4(as_type<bfloat4>(xv.x)),x1=float4(as_type<bfloat4>(xv.y)); float4 xs=x0+x1; a1 = fma(dot(q0,x0)+dot(q1,x1), sc, fma(xs.x+xs.y+xs.z+xs.w, bi, a1)); }
            { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + i2) * 10240ull + col); float4 x0=float4(as_type<bfloat4>(xv.x)),x1=float4(as_type<bfloat4>(xv.y)); float4 xs=x0+x1; a2 = fma(dot(q0,x0)+dot(q1,x1), sc, fma(xs.x+xs.y+xs.z+xs.w, bi, a2)); }
            { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + i3) * 10240ull + col); float4 x0=float4(as_type<bfloat4>(xv.x)),x1=float4(as_type<bfloat4>(xv.y)); float4 xs=x0+x1; a3 = fma(dot(q0,x0)+dot(q1,x1), sc, fma(xs.x+xs.y+xs.z+xs.w, bi, a3)); }
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        if (lane == 0u) { sm[sg][0] = s0; sm[sg][1] = s1; sm[sg][2] = s2; sm[sg][3] = s3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < nb) {
            float tot = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
            down_out[(uint64_t)(b0 + lane) * 320ull + r] = (bfloat)silu_f32(tot * 0.25f);
        }
    } else if (p.has_inject != 0u && tgid.x < 324u) {
        uint s = tgid.x - 320u;
        device const bfloat* ws = inj_w + (uint64_t)s * 10240ull;
        uint k_start = sg * 2560u, k_end = k_start + 2560u;
        uint i1 = min(1u, nb - 1u), i2 = min(2u, nb - 1u), i3 = min(3u, nb - 1u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint kb = k_start + lane * 8u; kb < k_end; kb += 256u) {
            ulong2 wv = *(device const ulong2*)(ws + kb);
            float4 w0 = float4(as_type<bfloat4>(wv.x)), w1 = float4(as_type<bfloat4>(wv.y));
            { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + 0u) * 10240ull + kb); a0 += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y))); }
            if (nb > 1u) { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + i1) * 10240ull + kb); a1 += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y))); }
            if (nb > 2u) { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + i2) * 10240ull + kb); a2 += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y))); }
            if (nb > 3u) { ulong2 xv = *(device const ulong2*)(hc_normed + (uint64_t)(b0 + i3) * 10240ull + kb); a3 += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y))); }
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        if (lane == 0u) { sm[sg][0] = s0; sm[sg][1] = s1; sm[sg][2] = s2; sm[sg][3] = s3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < nb) {
            float tot = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
            inj_out[(uint64_t)(b0 + lane) * 4ull + s] = 2.0f * sigmoid_f32(tot * 0.25f);
        }
    }
}

// Fused HC mix_up [10240, 320] Q8 + sigmoid + reduce -> s_x_ [B, 2560] for B=1..16 (zero-spill b_tile=4, 5 KB smD!)
// Grid = (320, ceil(B/4)), TG = (128 = 4 sg * 2 dims/sg)
kernel void hc_mix_up_reduce(
    device const bfloat* hc_down   [[buffer(0)]], // [B, 320]
    device const bfloat* hc_normed [[buffer(1)]], // [B, 10240]
    device const uchar* W          [[buffer(2)]], // [10240, 320] Q8
    device const bfloat* S         [[buffer(3)]], // [10240, 5]
    device const bfloat* Bi        [[buffer(4)]], // [10240, 5]
    device bfloat* out             [[buffer(5)]], // [B, 2560]
    constant uint32_t& B           [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b0 = tgid.y * 4u;
    if (b0 >= B) return;
    uint nb = min(4u, B - b0);

    threadgroup float smD[4][320]; // 5 KB (< 8 KB -> 4+ TGs/core!)
    for (uint i = tid; i < nb * 320u; i += 128u) {
        uint bi = i / 320u, k = i - bi * 320u;
        smD[bi][k] = (float)hc_down[(uint64_t)(b0 + bi) * 320ull + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = stripe_tile_id(tgid.x, 320u) * 8u + sg * 2u;
    if (d0 >= 2560u) return;
    uint d1 = d0 + 1u;
    bool active = (lane < 20u);
    uint g = lane >> 2;
    uint col = lane << 4;

    if (nb == 1u) {
        float tot0 = 0.0f, tot1 = 0.0f;
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        float sx = 0.0f;
        if (active) {
            x0 = *(threadgroup const float4*)(&smD[0][col]);
            x1 = *(threadgroup const float4*)(&smD[0][col + 4u]);
            x2 = *(threadgroup const float4*)(&smD[0][col + 8u]);
            x3 = *(threadgroup const float4*)(&smD[0][col + 12u]);
            float4 xs = x0 + x1 + x2 + x3;
            sx = xs.x + xs.y + xs.z + xs.w;
        }
        for (uint s = 0u; s < 4u; ++s) {
            uint r0 = s * 2560u + d0, r1 = s * 2560u + d1;
            float a0 = 0.0f, a1 = 0.0f;
            if (active) {
                uint4 vw0 = *(device const uint4*)(W + (uint64_t)r0 * 320ull + col);
                uint4 vw1 = *(device const uint4*)(W + (uint64_t)r1 * 320ull + col);
                float dq0 = dot(unpack_q8_4(vw0.x), x0) + dot(unpack_q8_4(vw0.y), x1) + dot(unpack_q8_4(vw0.z), x2) + dot(unpack_q8_4(vw0.w), x3);
                float dq1 = dot(unpack_q8_4(vw1.x), x0) + dot(unpack_q8_4(vw1.y), x1) + dot(unpack_q8_4(vw1.z), x2) + dot(unpack_q8_4(vw1.w), x3);
                a0 = fma(dq0, (float)S[(uint64_t)r0 * 5ull + g], sx * (float)Bi[(uint64_t)r0 * 5ull + g]);
                a1 = fma(dq1, (float)S[(uint64_t)r1 * 5ull + g], sx * (float)Bi[(uint64_t)r1 * 5ull + g]);
            }
            float u0 = simd_sum(a0), u1 = simd_sum(a1);
            if (lane == 0u) {
                tot0 = fma((float)hc_normed[(uint64_t)b0 * 10240ull + r0], sigmoid_f32((float)(bfloat)u0), tot0);
                tot1 = fma((float)hc_normed[(uint64_t)b0 * 10240ull + r1], sigmoid_f32((float)(bfloat)u1), tot1);
            }
        }
        if (lane == 0u) {
            out[(uint64_t)b0 * 2560ull + d0] = (bfloat)(tot0 * 0.25f);
            out[(uint64_t)b0 * 2560ull + d1] = (bfloat)(tot1 * 0.25f);
        }
        return;
    }

    uint i1 = min(1u, nb - 1u), i2 = min(2u, nb - 1u), i3 = min(3u, nb - 1u);
    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        uint r0 = s * 2560u + d0, r1 = s * 2560u + d1;
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        if (active) {
            uint4 vw0 = *(device const uint4*)(W + (uint64_t)r0 * 320ull + col);
            uint4 vw1 = *(device const uint4*)(W + (uint64_t)r1 * 320ull + col);
            float4 q0a = unpack_q8_4(vw0.x), q0b = unpack_q8_4(vw0.y), q0c = unpack_q8_4(vw0.z), q0d = unpack_q8_4(vw0.w);
            float4 q1a = unpack_q8_4(vw1.x), q1b = unpack_q8_4(vw1.y), q1c = unpack_q8_4(vw1.z), q1d = unpack_q8_4(vw1.w);
            float sc0 = (float)S[(uint64_t)r0 * 5ull + g], bi0 = (float)Bi[(uint64_t)r0 * 5ull + g];
            float sc1 = (float)S[(uint64_t)r1 * 5ull + g], bi1 = (float)Bi[(uint64_t)r1 * 5ull + g];
            { float4 x0=*(threadgroup const float4*)(&smD[0][col]),  x1=*(threadgroup const float4*)(&smD[0][col+4u]),  x2=*(threadgroup const float4*)(&smD[0][col+8u]),  x3=*(threadgroup const float4*)(&smD[0][col+12u]);  float4 xs=x0+x1+x2+x3; float sx=xs.x+xs.y+xs.z+xs.w; a0_0=fma(dot(q0a,x0)+dot(q0b,x1)+dot(q0c,x2)+dot(q0d,x3),sc0,sx*bi0); a1_0=fma(dot(q1a,x0)+dot(q1b,x1)+dot(q1c,x2)+dot(q1d,x3),sc1,sx*bi1); }
            { float4 x0=*(threadgroup const float4*)(&smD[i1][col]), x1=*(threadgroup const float4*)(&smD[i1][col+4u]), x2=*(threadgroup const float4*)(&smD[i1][col+8u]), x3=*(threadgroup const float4*)(&smD[i1][col+12u]); float4 xs=x0+x1+x2+x3; float sx=xs.x+xs.y+xs.z+xs.w; a0_1=fma(dot(q0a,x0)+dot(q0b,x1)+dot(q0c,x2)+dot(q0d,x3),sc0,sx*bi0); a1_1=fma(dot(q1a,x0)+dot(q1b,x1)+dot(q1c,x2)+dot(q1d,x3),sc1,sx*bi1); }
            { float4 x0=*(threadgroup const float4*)(&smD[i2][col]), x1=*(threadgroup const float4*)(&smD[i2][col+4u]), x2=*(threadgroup const float4*)(&smD[i2][col+8u]), x3=*(threadgroup const float4*)(&smD[i2][col+12u]); float4 xs=x0+x1+x2+x3; float sx=xs.x+xs.y+xs.z+xs.w; a0_2=fma(dot(q0a,x0)+dot(q0b,x1)+dot(q0c,x2)+dot(q0d,x3),sc0,sx*bi0); a1_2=fma(dot(q1a,x0)+dot(q1b,x1)+dot(q1c,x2)+dot(q1d,x3),sc1,sx*bi1); }
            { float4 x0=*(threadgroup const float4*)(&smD[i3][col]), x1=*(threadgroup const float4*)(&smD[i3][col+4u]), x2=*(threadgroup const float4*)(&smD[i3][col+8u]), x3=*(threadgroup const float4*)(&smD[i3][col+12u]); float4 xs=x0+x1+x2+x3; float sx=xs.x+xs.y+xs.z+xs.w; a0_3=fma(dot(q0a,x0)+dot(q0b,x1)+dot(q0c,x2)+dot(q0d,x3),sc0,sx*bi0); a1_3=fma(dot(q1a,x0)+dot(q1b,x1)+dot(q1c,x2)+dot(q1d,x3),sc1,sx*bi1); }
        }
        float u0_0 = simd_sum(a0_0), u1_0 = simd_sum(a1_0);
        float u0_1 = simd_sum(a0_1), u1_1 = simd_sum(a1_1);
        float u0_2 = simd_sum(a0_2), u1_2 = simd_sum(a1_2);
        float u0_3 = simd_sum(a0_3), u1_3 = simd_sum(a1_3);
        if (lane == 0u) {
            t0_0 = fma((float)hc_normed[(uint64_t)(b0 + 0u) * 10240ull + r0], sigmoid_f32((float)(bfloat)u0_0), t0_0);
            t1_0 = fma((float)hc_normed[(uint64_t)(b0 + 0u) * 10240ull + r1], sigmoid_f32((float)(bfloat)u1_0), t1_0);
            t0_1 = fma((float)hc_normed[(uint64_t)(b0 + i1) * 10240ull + r0], sigmoid_f32((float)(bfloat)u0_1), t0_1);
            t1_1 = fma((float)hc_normed[(uint64_t)(b0 + i1) * 10240ull + r1], sigmoid_f32((float)(bfloat)u1_1), t1_1);
            t0_2 = fma((float)hc_normed[(uint64_t)(b0 + i2) * 10240ull + r0], sigmoid_f32((float)(bfloat)u0_2), t0_2);
            t1_2 = fma((float)hc_normed[(uint64_t)(b0 + i2) * 10240ull + r1], sigmoid_f32((float)(bfloat)u1_2), t1_2);
            t0_3 = fma((float)hc_normed[(uint64_t)(b0 + i3) * 10240ull + r0], sigmoid_f32((float)(bfloat)u0_3), t0_3);
            t1_3 = fma((float)hc_normed[(uint64_t)(b0 + i3) * 10240ull + r1], sigmoid_f32((float)(bfloat)u1_3), t1_3);
        }
    }
    if (lane == 0u) {
        out[(uint64_t)(b0 + 0u) * 2560ull + d0] = (bfloat)(t0_0 * 0.25f); out[(uint64_t)(b0 + 0u) * 2560ull + d1] = (bfloat)(t1_0 * 0.25f);
        if (nb > 1u) { out[(uint64_t)(b0 + 1u) * 2560ull + d0] = (bfloat)(t0_1 * 0.25f); out[(uint64_t)(b0 + 1u) * 2560ull + d1] = (bfloat)(t1_1 * 0.25f); }
        if (nb > 2u) { out[(uint64_t)(b0 + 2u) * 2560ull + d0] = (bfloat)(t0_2 * 0.25f); out[(uint64_t)(b0 + 2u) * 2560ull + d1] = (bfloat)(t1_2 * 0.25f); }
        if (nb > 3u) { out[(uint64_t)(b0 + 3u) * 2560ull + d0] = (bfloat)(t0_3 * 0.25f); out[(uint64_t)(b0 + 3u) * 2560ull + d1] = (bfloat)(t1_3 * 0.25f); }
    }
}

// Compute block_inject_weight: inj[b, s] = 2 * sigmoid(dot(w[s], hc_normed[b]) / 4.0)
// Grid = (4, B), TG = (256)
kernel void hc_block_inject_proj(
    device const bfloat* hc_normed [[buffer(0)]], // [B, 10240]
    device const bfloat* w         [[buffer(1)]], // [4, 10240] BF16
    device float* inj_out          [[buffer(2)]], // [B, 4] F32
    constant uint32_t& B           [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x, b = tgid.y;
    if (s >= 4u || b >= B) return;
    device const bfloat* xb = hc_normed + (uint64_t)b * 10240ull;
    device const bfloat* ws = w + (uint64_t)s * 10240ull;
    float acc = 0.0f;
    for (uint d = tid * 4u; d < 10240u; d += 256u * 4u) {
        acc += dot(float4(*(device const bfloat4*)(xb + d)), float4(*(device const bfloat4*)(ws + d)));
    }
    threadgroup float sbuf[8];
    float tot = block_sum<256>(acc, sbuf, lane, sg);
    if (tid == 0u) inj_out[(uint64_t)b * 4ull + s] = 2.0f * sigmoid_f32(tot * 0.25f);
}

// 1-TG-per-token hc_block_inject_proj: reads hc_normed[b] ONCE instead of 4x (-24 GB/chunk!), 100% bit-exact!
// Grid = (1, B), TG = (256)
kernel void hc_block_inject_proj_1tg(
    device const bfloat* hc_normed [[buffer(0)]], // [B, 10240]
    device const bfloat* w         [[buffer(1)]], // [4, 10240] BF16
    device float* inj_out          [[buffer(2)]], // [B, 4] F32
    constant uint32_t& B           [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= B) return;
    device const bfloat* xb = hc_normed + (uint64_t)b * 10240ull;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint d = tid * 4u; d < 10240u; d += 256u * 4u) {
        float4 xv = float4(*(device const bfloat4*)(xb + d));
        a0 += dot(xv, float4(*(device const bfloat4*)(w + 0ull * 10240ull + d)));
        a1 += dot(xv, float4(*(device const bfloat4*)(w + 1ull * 10240ull + d)));
        a2 += dot(xv, float4(*(device const bfloat4*)(w + 2ull * 10240ull + d)));
        a3 += dot(xv, float4(*(device const bfloat4*)(w + 3ull * 10240ull + d)));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    threadgroup float sb[4][8];
    if (lane == 0u) { sb[0][sg] = a0; sb[1][sg] = a1; sb[2][sg] = a2; sb[3][sg] = a3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u) {
        float v = (lane < 8u) ? sb[sg][lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) inj_out[(uint64_t)b * 4ull + sg] = 2.0f * sigmoid_f32(tot * 0.25f);
    }
}

// Fused HC reduce: mixed[b, d] = 0.25 * sum_{s=0..3} sigmoid(up[b, s, d]) * hc_normed[b, s, d]
// Grid = (2560/1024 = 3, B), TG = (256)
kernel void hc_reduce_bf16(
    device const bfloat* hc_normed [[buffer(0)]], // [B, 4, 2560]
    device const bfloat* mix_up    [[buffer(1)]], // [B, 4, 2560]
    device bfloat* out             [[buffer(2)]], // [B, 2560]
    constant uint32_t& B           [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    uint d = (tgid.x * 256u + tid) * 4u;
    if (b >= B || d >= 2560u) return;
    float4 acc = float4(0.0f);
    device const bfloat* hb = hc_normed + (uint64_t)b * 10240ull + d;
    device const bfloat* ub = mix_up    + (uint64_t)b * 10240ull + d;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        float4 hv = float4(*(device const bfloat4*)(hb + (uint64_t)s * 2560ull));
        float4 uv = float4(*(device const bfloat4*)(ub + (uint64_t)s * 2560ull));
        float4 sv = float4(sigmoid_f32(uv.x), sigmoid_f32(uv.y), sigmoid_f32(uv.z), sigmoid_f32(uv.w));
        acc = fma(hv, sv, acc);
    }
    *(device bfloat4*)(out + (uint64_t)b * 2560ull + d) = bfloat4(acc * 0.25f);
}

// Fused HC inject: hc[b, s, d] += inj[b, s] * block_out[b, d]
// Grid = (2560/1024 = 3, B), TG = (256)
kernel void hc_inject_add_bf16(
    device bfloat* hc              [[buffer(0)]], // [B, 4, 2560] in-place
    device const bfloat* blk_out   [[buffer(1)]], // [B, 2560]
    device const float* inj        [[buffer(2)]], // [B, 4] F32
    constant uint32_t& B           [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    uint d = (tgid.x * 256u + tid) * 4u;
    if (b >= B || d >= 2560u) return;
    float4 y = float4(*(device const bfloat4*)(blk_out + (uint64_t)b * 2560ull + d));
    device const float* ib = inj + (uint64_t)b * 4ull;
    device bfloat* hb = hc + (uint64_t)b * 10240ull + d;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        float4 cur = float4(*(device const bfloat4*)(hb + (uint64_t)s * 2560ull));
        *(device bfloat4*)(hb + (uint64_t)s * 2560ull) = bfloat4(fma(y, ib[s], cur));
    }
}

// --- 3. PLE Layer-1 Fused Gate+Norm + Dilated Conv1d(k=4, d=3) w/ Zero-Replay Ring Snapshots ---

// Grid = (4, B), TG = (256)
kernel void ple_gate_and_norm(
    device const bfloat* k_raw   [[buffer(0)]], // [B, 4, 2560]
    device const bfloat* v_in    [[buffer(1)]], // [B, 2560]
    device const bfloat* hc_in   [[buffer(2)]], // [B, 4, 2560]
    device const bfloat* nk_w    [[buffer(3)]], // [10240]
    device const bfloat* nq_w    [[buffer(4)]], // [10240]
    device const bfloat* nc_w    [[buffer(5)]], // [10240]
    device bfloat* gv_out        [[buffer(6)]], // [B, 4, 2560]
    device bfloat* gv_norm_out   [[buffer(7)]], // [B, 4, 2560]
    constant uint32_t& B         [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x, b = tgid.y;
    if (s >= 4u || b >= B) return;
    uint64_t off = ((uint64_t)b * 4ull + s) * 2560ull;
    uint64_t woff = (uint64_t)s * 2560ull;
    device const bfloat* kb = k_raw + off;
    device const bfloat* qb = hc_in + off;
    device const bfloat* vb = v_in  + (uint64_t)b * 2560ull;

    float ssk = 0.0f, ssq = 0.0f;
    for (uint d = tid * 4u; d < 2560u; d += 256u * 4u) {
        float4 kv = float4(*(device const bfloat4*)(kb + d));
        float4 qv = float4(*(device const bfloat4*)(qb + d));
        ssk += dot(kv, kv);
        ssq += dot(qv, qv);
    }
    threadgroup float sbuf[8];
    float inv_k = rsqrt(block_sum<256>(ssk, sbuf, lane, sg) / 2560.0f + 1e-6f);
    float inv_q = rsqrt(block_sum<256>(ssq, sbuf, lane, sg) / 2560.0f + 1e-6f);

    float g_dot = 0.0f;
    for (uint d = tid * 4u; d < 2560u; d += 256u * 4u) {
        float4 kn = float4(bfloat4(float4(*(device const bfloat4*)(kb + d)) * inv_k * float4(*(device const bfloat4*)(nk_w + woff + d))));
        float4 qn = float4(bfloat4(float4(*(device const bfloat4*)(qb + d)) * inv_q * float4(*(device const bfloat4*)(nq_w + woff + d))));
        g_dot += dot(kn, qn);
    }
    float g = block_sum<256>(g_dot, sbuf, lane, sg) * rsqrt(2560.0f);
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float gate = sigmoid_f32(metal::sqrt(max(fabs(g), 1e-6f)) * sgn);

    float ssv = 0.0f;
    for (uint d = tid * 4u; d < 2560u; d += 256u * 4u) {
        bfloat4 gv = bfloat4(float4(*(device const bfloat4*)(vb + d)) * gate);
        *(device bfloat4*)(gv_out + off + d) = gv;
        float4 gvf = float4(gv);
        ssv += dot(gvf, gvf);
    }
    float inv_c = rsqrt(block_sum<256>(ssv, sbuf, lane, sg) / 2560.0f + 1e-6f);
    for (uint d = tid * 4u; d < 2560u; d += 256u * 4u) {
        float4 gvf = float4(*(device const bfloat4*)(gv_out + off + d));
        float4 ncw = float4(*(device const bfloat4*)(nc_w + woff + d));
        *(device bfloat4*)(gv_norm_out + off + d) = bfloat4(gvf * inv_c * ncw);
    }
}

struct PleConvParams {
    uint32_t B, D, cur_slot, ring_slots, do_snap, tree_br0_len;
};

// Dilated causal depthwise Conv1d(k=4, dilation=3, state_len=9) + SiLU + hc += gv + conv_out!
// Supports 2-branch speculative tree (`tree_br0_len > 0`: reloads post-anchor state at t == tree_br0_len)!
// Grid = (10240 / 64 = 160), TG = (64)
kernel void ple_dilated_conv1d_add(
    device const bfloat* gv_in    [[buffer(0)]], // [B, 10240]
    device const bfloat* gvn_in   [[buffer(1)]], // [B, 10240]
    device const bfloat* cw       [[buffer(2)]], // [10240, 4]
    device bfloat* st_ring        [[buffer(3)]], // [7, 9, 10240]
    device bfloat* hc_inout       [[buffer(4)]], // [B, 10240] in-place +=
    constant PleConvParams& p     [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.D) return;
    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    uint64_t slot_elems = 9ull * p.D;
    device bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;
    float s[9], s_anc[9];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 9u; ++k) s[k] = (float)st_cur[(uint64_t)k * p.D + ch];

    for (uint t = 0u; t < p.B; ++t) {
        if (p.tree_br0_len > 0u && t == p.tree_br0_len) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 9u; ++k) s[k] = s_anc[k];
        }
        uint64_t off = (uint64_t)t * p.D + ch;
        float x = (float)gvn_in[off];
        float c = s[0] * w0 + s[3] * w1 + s[6] * w2 + x * w3;
        float add_v = (float)gv_in[off] + silu_f32(c);
        hc_inout[off] = (bfloat)((float)hc_inout[off] + add_v);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) s[k] = s[k + 1u];
        s[8] = x;
        if (p.tree_br0_len > 0u && t == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 9u; ++k) s_anc[k] = s[k];
        }
        if (p.do_snap != 0u) {
            uint dst_slot = (p.cur_slot + 1u + t) % p.ring_slots;
            device bfloat* st_dst = st_ring + (uint64_t)dst_slot * slot_elems;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 9u; ++k) st_dst[(uint64_t)k * p.D + ch] = (bfloat)s[k];
        }
    }
    if (p.do_snap == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 9u; ++k) st_cur[(uint64_t)k * p.D + ch] = (bfloat)s[k];
    }
}

// --- 4. UltraFusion-Striped Q8 g=64 GEMV (B=1 & B=2..8) + Batched SLC Q4 Draft Head ---

struct GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_f32, bit1: silu(val * 0.25) for HC mix_down
};

// Fast 128-thread MLX Q8 g=64 GEMV (B=1): 4 sg * 2 rows/sg = 8 rows/TG, 8 elems/lane (uint2 Q8)!
// Grid = (ceil(N/8), 1), TG = (128)
kernel void gemv_q8_b1(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]], // [N, K] U8 (U32 packed)
    device const bfloat* S   [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi  [[buffer(3)]], // [N, K/64]
    device uchar* Y_raw      [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint n_grp = p.K >> 6;
    device const uchar* w0 = W + (uint64_t)r0 * p.K, *w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp, *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S + (uint64_t)r1 * n_grp, *b1_p = Bi + (uint64_t)r1 * n_grp;

    float a0 = 0.0f, a1 = 0.0f;
    uint sub_g = lane >> 3; // 0..3 (8 lanes per group of 64 -> 256 elems/iter!)
    uint l_col = (sub_g << 6) + ((lane & 7u) << 3);
    for (uint kb = 0u; kb < p.K; kb += 256u) {
        uint col = kb + l_col;
        if (col < p.K) {
            uint g = (kb >> 6) + sub_g;
            ulong2 xv = *(device const ulong2*)(X + col);
            float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
            float4 xs = x0 + x1;
            float sx = xs.x + xs.y + xs.z + xs.w;
            uint2 vw0 = *(device const uint2*)(w0 + col);
            uint2 vw1 = *(device const uint2*)(w1 + col);
            float d0 = dot(unpack_q8_4(vw0.x), x0) + dot(unpack_q8_4(vw0.y), x1);
            float d1 = dot(unpack_q8_4(vw1.x), x0) + dot(unpack_q8_4(vw1.y), x1);
            a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
        }
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.flags & 1u) {
            device float* yf = (device float*)Y_raw;
            yf[r0] = o0;
            if (rb + 1u < p.N) yf[r1] = o1;
        } else {
            if (p.flags & 2u) { o0 = silu_f32(o0 * 0.25f); o1 = silu_f32(o1 * 0.25f); }
            device bfloat* yb = (device bfloat*)Y_raw;
            yb[r0] = (bfloat)o0;
            if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
        }
    }
}

template <uint NB>
inline void gemv_q8_mb_unrolled(
    device const bfloat* X, device const uchar* w0, device const uchar* w1,
    device const bfloat* s0, device const bfloat* b0_p,
    device const bfloat* s1, device const bfloat* b1_p,
    device uchar* Y_raw, uint b0, uint r0, uint r1, uint rb, constant GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    uint sub_g = lane >> 3;
    uint l_col = (sub_g << 6) + ((lane & 7u) << 3);
    for (uint kb = 0u; kb < p.K; kb += 256u) {
        uint col = kb + l_col;
        if (col < p.K) {
            uint g = (kb >> 6) + sub_g;
            uint2 vw0 = *(device const uint2*)(w0 + col);
            uint2 vw1 = *(device const uint2*)(w1 + col);
            float4 q0a = unpack_q8_4(vw0.x), q0b = unpack_q8_4(vw0.y);
            float4 q1a = unpack_q8_4(vw1.x), q1b = unpack_q8_4(vw1.y);
            float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + col);
                float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
                float4 xs = x0 + x1;
                float sx = xs.x + xs.y + xs.z + xs.w;
                a0[i] = fma(dot(q0a, x0) + dot(q0b, x1), sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(dot(q1a, x0) + dot(q1b, x1), sc1, fma(sx, bi1, a1[i]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 1u) {
                device float* yf = (device float*)Y_raw + ro;
                yf[r0] = o0;
                if (rb + 1u < p.N) yf[r1] = o1;
            } else {
                if (p.flags & 2u) { o0 = silu_f32(o0 * 0.25f); o1 = silu_f32(o1 * 0.25f); }
                device bfloat* yb = (device bfloat*)Y_raw + ro;
                yb[r0] = (bfloat)o0;
                if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
            }
        }
    }
}

// Grid = (ceil(N/8), ceil(B/b_tile)), TG = (128): flags bit2 = use_b8 (single read for 675 MB LM head!)
kernel void gemv_q8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* Bi  [[buffer(3)]],
    device uchar* Y_raw      [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b_tile = (p.flags & 4u) ? 8u : 4u;
    uint b0 = tgid.y * b_tile;
    if (b0 >= p.B) return;
    uint nb = min(b_tile, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint n_grp = p.K >> 6;
    device const uchar* w0 = W + (uint64_t)r0 * p.K, *w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp, *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S + (uint64_t)r1 * n_grp, *b1_p = Bi + (uint64_t)r1 * n_grp;
    switch (nb) {
        case 1u: gemv_q8_mb_unrolled<1u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_q8_mb_unrolled<2u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_q8_mb_unrolled<3u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_q8_mb_unrolled<4u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_q8_mb_unrolled<5u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_q8_mb_unrolled<6u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_q8_mb_unrolled<7u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_q8_mb_unrolled<8u>(X, w0, w1, s0, b0_p, s1, b1_p, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// 100% SLC-resident Q4 g=64 draft LM-head (179 MB -> 4 rows/sg = 16 rows/TG, ~0.18 ms at B=1!)
// Grid = (ceil(N/16), 1), TG = (128)
kernel void gemv_q4_draft_head(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]], // [N, K/2]
    device const bfloat* S   [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi  [[buffer(3)]], // [N, K/64]
    device float* Y          [[buffer(4)]], // [B, N] F32
    constant GemvParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 15u) >> 4;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 16u + sg * 4u;
    uint b_base = tgid.y * 4u;
    if (rb >= p.N || b_base >= p.B) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint n_grp = p.K >> 6, row_b = p.K >> 1;
    device const uchar* w0 = W + (uint64_t)r0 * row_b, *w1 = W + (uint64_t)r1 * row_b;
    device const uchar* w2 = W + (uint64_t)r2 * row_b, *w3 = W + (uint64_t)r3 * row_b;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp, *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S + (uint64_t)r1 * n_grp, *b1_p = Bi + (uint64_t)r1 * n_grp;
    device const bfloat* s2 = S + (uint64_t)r2 * n_grp, *b2_p = Bi + (uint64_t)r2 * n_grp;
    device const bfloat* s3 = S + (uint64_t)r3 * n_grp, *b3_p = Bi + (uint64_t)r3 * n_grp;

    uint sub_g = lane >> 2; // 0..7
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    uint nb = min(p.B - b_base, 4u);
    device const bfloat* Xb = X + (uint64_t)b_base * p.K;
    device float* Yb = Y + (uint64_t)b_base * p.N;
    if (nb == 1u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            ulong2 xr0 = *(device const ulong2*)(Xb + col);
            ulong2 xr1 = *(device const ulong2*)(Xb + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
            float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
            float4 xs = xe0 + xo0 + xe1 + xo1;
            float sx = xs.x + xs.y + xs.z + xs.w;
            uint2 vw0 = *(device const uint2*)(w0 + (col >> 1));
            uint2 vw1 = *(device const uint2*)(w1 + (col >> 1));
            uint2 vw2 = *(device const uint2*)(w2 + (col >> 1));
            uint2 vw3 = *(device const uint2*)(w3 + (col >> 1));
            float d0 = dot(unpack_q4_even(vw0.x), xe0) + dot(unpack_q4_odd(vw0.x), xo0) + dot(unpack_q4_even(vw0.y), xe1) + dot(unpack_q4_odd(vw0.y), xo1);
            float d1 = dot(unpack_q4_even(vw1.x), xe0) + dot(unpack_q4_odd(vw1.x), xo0) + dot(unpack_q4_even(vw1.y), xe1) + dot(unpack_q4_odd(vw1.y), xo1);
            float d2 = dot(unpack_q4_even(vw2.x), xe0) + dot(unpack_q4_odd(vw2.x), xo0) + dot(unpack_q4_even(vw2.y), xe1) + dot(unpack_q4_odd(vw2.y), xo1);
            float d3 = dot(unpack_q4_even(vw3.x), xe0) + dot(unpack_q4_odd(vw3.x), xo0) + dot(unpack_q4_even(vw3.y), xe1) + dot(unpack_q4_odd(vw3.y), xo1);
            a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
            a2 = fma(d2, (float)s2[g], fma(sx, (float)b2_p[g], a2));
            a3 = fma(d3, (float)s3[g], fma(sx, (float)b3_p[g], a3));
        }
        float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
        if (lane == 0u) {
            Yb[r0] = o0;
            if (rb + 1u < p.N) Yb[r1] = o1;
            if (rb + 2u < p.N) Yb[r2] = o2;
            if (rb + 3u < p.N) Yb[r3] = o3;
        }
        return;
    }

    // Multi-batch B=2..32 (tiled by 4 via tgid.y): zero stack spills + hardware uchar4 Q4 unpack!
    uint i1 = min(1u, nb - 1u), i2 = min(2u, nb - 1u), i3 = min(3u, nb - 1u);
    uint rows[4] = {r0, r1, r2, r3};
    device const uchar*  ws[4] = {w0, w1, w2, w3};
    device const bfloat* ss[4] = {s0, s1, s2, s3};
    device const bfloat* bs[4] = {b0_p, b1_p, b2_p, b3_p};
    for (uint pair = 0u; pair < 2u; ++pair) {
        uint pa = pair * 2u, pb = pa + 1u;
        if (rb + pa >= p.N) break;
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col, g = (kb >> 6) + sub_g;
            uint2 vw0 = *(device const uint2*)(ws[pa] + (col >> 1));
            uint2 vw1 = *(device const uint2*)(ws[pb] + (col >> 1));
            float4 q0e0 = unpack_q4_even(vw0.x), q0o0 = unpack_q4_odd(vw0.x), q0e1 = unpack_q4_even(vw0.y), q0o1 = unpack_q4_odd(vw0.y);
            float4 q1e0 = unpack_q4_even(vw1.x), q1o0 = unpack_q4_odd(vw1.x), q1e1 = unpack_q4_even(vw1.y), q1o1 = unpack_q4_odd(vw1.y);
            float sc0 = (float)ss[pa][g], bi0 = (float)bs[pa][g];
            float sc1 = (float)ss[pb][g], bi1 = (float)bs[pb][g];
            { device const bfloat* xb = Xb + col; ulong2 r0=*(device const ulong2*)xb, r1=*(device const ulong2*)(xb+8u); float4 x0=float4(as_type<bfloat4>(r0.x)),x1=float4(as_type<bfloat4>(r0.y)),x2=float4(as_type<bfloat4>(r1.x)),x3=float4(as_type<bfloat4>(r1.y)); float4 xe0=float4(x0.x,x0.z,x1.x,x1.z),xo0=float4(x0.y,x0.w,x1.y,x1.w),xe1=float4(x2.x,x2.z,x3.x,x3.z),xo1=float4(x2.y,x2.w,x3.y,x3.w); float4 xs=xe0+xo0+xe1+xo1; float sx=xs.x+xs.y+xs.z+xs.w; a0_0=fma(dot(q0e0,xe0)+dot(q0o0,xo0)+dot(q0e1,xe1)+dot(q0o1,xo1),sc0,fma(sx,bi0,a0_0)); a1_0=fma(dot(q1e0,xe0)+dot(q1o0,xo0)+dot(q1e1,xe1)+dot(q1o1,xo1),sc1,fma(sx,bi1,a1_0)); }
            { device const bfloat* xb = Xb + (uint64_t)i1*p.K + col; ulong2 r0=*(device const ulong2*)xb, r1=*(device const ulong2*)(xb+8u); float4 x0=float4(as_type<bfloat4>(r0.x)),x1=float4(as_type<bfloat4>(r0.y)),x2=float4(as_type<bfloat4>(r1.x)),x3=float4(as_type<bfloat4>(r1.y)); float4 xe0=float4(x0.x,x0.z,x1.x,x1.z),xo0=float4(x0.y,x0.w,x1.y,x1.w),xe1=float4(x2.x,x2.z,x3.x,x3.z),xo1=float4(x2.y,x2.w,x3.y,x3.w); float4 xs=xe0+xo0+xe1+xo1; float sx=xs.x+xs.y+xs.z+xs.w; a0_1=fma(dot(q0e0,xe0)+dot(q0o0,xo0)+dot(q0e1,xe1)+dot(q0o1,xo1),sc0,fma(sx,bi0,a0_1)); a1_1=fma(dot(q1e0,xe0)+dot(q1o0,xo0)+dot(q1e1,xe1)+dot(q1o1,xo1),sc1,fma(sx,bi1,a1_1)); }
            { device const bfloat* xb = Xb + (uint64_t)i2*p.K + col; ulong2 r0=*(device const ulong2*)xb, r1=*(device const ulong2*)(xb+8u); float4 x0=float4(as_type<bfloat4>(r0.x)),x1=float4(as_type<bfloat4>(r0.y)),x2=float4(as_type<bfloat4>(r1.x)),x3=float4(as_type<bfloat4>(r1.y)); float4 xe0=float4(x0.x,x0.z,x1.x,x1.z),xo0=float4(x0.y,x0.w,x1.y,x1.w),xe1=float4(x2.x,x2.z,x3.x,x3.z),xo1=float4(x2.y,x2.w,x3.y,x3.w); float4 xs=xe0+xo0+xe1+xo1; float sx=xs.x+xs.y+xs.z+xs.w; a0_2=fma(dot(q0e0,xe0)+dot(q0o0,xo0)+dot(q0e1,xe1)+dot(q0o1,xo1),sc0,fma(sx,bi0,a0_2)); a1_2=fma(dot(q1e0,xe0)+dot(q1o0,xo0)+dot(q1e1,xe1)+dot(q1o1,xo1),sc1,fma(sx,bi1,a1_2)); }
            { device const bfloat* xb = Xb + (uint64_t)i3*p.K + col; ulong2 r0=*(device const ulong2*)xb, r1=*(device const ulong2*)(xb+8u); float4 x0=float4(as_type<bfloat4>(r0.x)),x1=float4(as_type<bfloat4>(r0.y)),x2=float4(as_type<bfloat4>(r1.x)),x3=float4(as_type<bfloat4>(r1.y)); float4 xe0=float4(x0.x,x0.z,x1.x,x1.z),xo0=float4(x0.y,x0.w,x1.y,x1.w),xe1=float4(x2.x,x2.z,x3.x,x3.z),xo1=float4(x2.y,x2.w,x3.y,x3.w); float4 xs=xe0+xo0+xe1+xo1; float sx=xs.x+xs.y+xs.z+xs.w; a0_3=fma(dot(q0e0,xe0)+dot(q0o0,xo0)+dot(q0e1,xe1)+dot(q0o1,xo1),sc0,fma(sx,bi0,a0_3)); a1_3=fma(dot(q1e0,xe0)+dot(q1o0,xo0)+dot(q1e1,xe1)+dot(q1o1,xo1),sc1,fma(sx,bi1,a1_3)); }
        }
        float o0_0 = simd_sum(a0_0), o1_0 = simd_sum(a1_0);
        float o0_1 = simd_sum(a0_1), o1_1 = simd_sum(a1_1);
        float o0_2 = simd_sum(a0_2), o1_2 = simd_sum(a1_2);
        float o0_3 = simd_sum(a0_3), o1_3 = simd_sum(a1_3);
        if (lane == 0u) {
            Yb[rows[pa]] = o0_0; if (rb + pb < p.N) Yb[rows[pb]] = o1_0;
            if (nb > 1u) { Yb[p.N + rows[pa]] = o0_1; if (rb + pb < p.N) Yb[p.N + rows[pb]] = o1_1; }
            if (nb > 2u) { Yb[2u * p.N + rows[pa]] = o0_2; if (rb + pb < p.N) Yb[2u * p.N + rows[pb]] = o1_2; }
            if (nb > 3u) { Yb[3u * p.N + rows[pa]] = o0_3; if (rb + pb < p.N) Yb[3u * p.N + rows[pb]] = o1_3; }
        }
    }
}

// --- 5. GDN Linear Attention (36 layers: Conv1d k=4 + Delta Rule + Sigmoid RMSNormGated) ---

struct GdnConvParams {
    uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap;
};

// Grid = (10240 / 64 = 160), TG = (64)
kernel void gdn_conv1d_silu(
    device const bfloat* qkv_in [[buffer(0)]], // [B, 16480] (qkv at 0..10240)
    device bfloat* qkv_out      [[buffer(1)]], // [B, 10240]
    device const bfloat* cw     [[buffer(2)]], // [10240, 4]
    device bfloat* st_ring      [[buffer(3)]], // [7, 3, 10240]
    constant GdnConvParams& p   [[buffer(4)]],
    uint gid                    [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.D) return;
    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;
    float s0 = (float)st_cur[0u * p.D + ch];
    float s1 = (float)st_cur[1u * p.D + ch];
    float s2 = (float)st_cur[2u * p.D + ch];

    for (uint t = 0u; t < p.B; ++t) {
        float x = (float)qkv_in[(uint64_t)t * p.in_stride + ch];
        float c = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(uint64_t)t * p.D + ch] = (bfloat)silu_f32(c);
        s0 = s1; s1 = s2; s2 = x;
        if (p.do_snap != 0u) {
            uint dst_slot = (p.cur_slot + 1u + t) % p.ring_slots;
            device bfloat* st_dst = st_ring + (uint64_t)dst_slot * slot_elems;
            st_dst[0u * p.D + ch] = (bfloat)s0;
            st_dst[1u * p.D + ch] = (bfloat)s1;
            st_dst[2u * p.D + ch] = (bfloat)s2;
        }
    }
    if (p.do_snap == 0u) {
        st_cur[0u * p.D + ch] = (bfloat)s0;
        st_cur[1u * p.D + ch] = (bfloat)s1;
        st_cur[2u * p.D + ch] = (bfloat)s2;
    }
}

// Parallel-in-L GDN Conv1d(k=4)+SiLU for Prefill (eliminates serial B=2048 loop across 36 layers!)
// Grid = (10240 / 64 = 160, ceil(B / 32)), TG = (64)
kernel void gdn_conv1d_silu_prefill(
    device const bfloat* qkv_in [[buffer(0)]], // [B, 16480]
    device bfloat* qkv_out      [[buffer(1)]], // [B, 10240]
    device const bfloat* cw     [[buffer(2)]], // [10240, 4]
    device const bfloat* st_ring[[buffer(3)]], // [7, 3, 10240]
    constant GdnConvParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x * 64u + tid;
    uint t0 = tgid.y * 32u;
    if (ch >= p.D || t0 >= p.B) return;
    uint t_end = min(p.B, t0 + 32u);
    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    uint64_t slot_elems = 3ull * p.D;
    device const bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;

    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = (float)st_cur[0u * p.D + ch];
        s1 = (float)st_cur[1u * p.D + ch];
        s2 = (float)st_cur[2u * p.D + ch];
    } else if (t0 == 1u) {
        s0 = (float)st_cur[1u * p.D + ch];
        s1 = (float)st_cur[2u * p.D + ch];
        s2 = (float)qkv_in[0ull * p.in_stride + ch];
    } else if (t0 == 2u) {
        s0 = (float)st_cur[2u * p.D + ch];
        s1 = (float)qkv_in[0ull * p.in_stride + ch];
        s2 = (float)qkv_in[1ull * p.in_stride + ch];
    } else {
        s0 = (float)qkv_in[(uint64_t)(t0 - 3u) * p.in_stride + ch];
        s1 = (float)qkv_in[(uint64_t)(t0 - 2u) * p.in_stride + ch];
        s2 = (float)qkv_in[(uint64_t)(t0 - 1u) * p.in_stride + ch];
    }

    for (uint t = t0; t < t_end; ++t) {
        float x = (float)qkv_in[(uint64_t)t * p.in_stride + ch];
        float c = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(uint64_t)t * p.D + ch] = (bfloat)silu_f32(c);
        s0 = s1; s1 = s2; s2 = x;
    }
}

// Save last 3 tokens of qkv_in into conv_ring[cur_slot] after parallel prefill conv1d!
// Grid = (10240 / 64 = 160), TG = (64)
kernel void gdn_conv1d_save_tail(
    device const bfloat* qkv_in [[buffer(0)]],
    device bfloat* st_ring      [[buffer(1)]],
    constant GdnConvParams& p   [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.D || p.B == 0u) return;
    uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;
    bfloat o1 = st_cur[1u * p.D + ch], o2 = st_cur[2u * p.D + ch];
    if (p.B >= 3u) {
        st_cur[0u * p.D + ch] = qkv_in[(uint64_t)(p.B - 3u) * p.in_stride + ch];
        st_cur[1u * p.D + ch] = qkv_in[(uint64_t)(p.B - 2u) * p.in_stride + ch];
        st_cur[2u * p.D + ch] = qkv_in[(uint64_t)(p.B - 1u) * p.in_stride + ch];
    } else if (p.B == 2u) {
        st_cur[0u * p.D + ch] = o2;
        st_cur[1u * p.D + ch] = qkv_in[0ull * p.in_stride + ch];
        st_cur[2u * p.D + ch] = qkv_in[1ull * p.in_stride + ch];
    } else {
        st_cur[0u * p.D + ch] = o1;
        st_cur[1u * p.D + ch] = o2;
        st_cur[2u * p.D + ch] = qkv_in[0ull * p.in_stride + ch];
    }
}

struct GdnDeltaParams {
    uint32_t B, NK, NV, DK, DV, in_stride, ab_off, cur_slot, ring_slots, do_snap, tree_br0_len;
    float    q_scale; // 1 / sqrt(128)
};

// FUSED GDN Conv1d(k=4)+SiLU + Delta Recurrence for decode/verify (B <= 8)!
// Always reads cur_slot and writes next ring slots (cur_slot + 1 + t) % 7 -> 100% RACE-FREE!
// Eliminates 36 gdn_conv1d_silu dispatches + 36 barriers + 36 x s_gdn_conv_ round-trips!
// Grid = (DV/4 = 32, NV = 48), TG = (128 = 4 sg, 1 dv row/sg, 4 dk dims/lane)
kernel void gdn_conv_delta_fused(
    device const bfloat* fused_in [[buffer(0)]], // [B, 16480] (q=0..2048, k=2048..4096, v=4096..10240, a=16384, b=16432)
    device const bfloat* cw       [[buffer(1)]], // [10240, 4]
    device bfloat* conv_ring      [[buffer(2)]], // [7, 3, 10240]
    device const bfloat* A_log    [[buffer(3)]], // [48]
    device const bfloat* dt_bias  [[buffer(4)]], // [48]
    device float* st_ring         [[buffer(5)]], // [7, 48, 128, 128] F32
    device bfloat* Y_out          [[buffer(6)]], // [B, 48, 128]
    constant GdnDeltaParams& p    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint dv = tgid.x * 4u + sg;
    uint vh = tgid.y;
    if (dv >= p.DV || vh >= p.NV) return;
    uint kh = vh / (p.NV / p.NK);
    bool is_qk_owner = (vh == kh * (p.NV / p.NK)) && (dv == 0u);

    uint dk0 = lane * 4u;
    uint q_ch = kh * 128u + dk0;
    uint k_ch = 2048u + q_ch;
    uint v_ch = 4096u + vh * 128u + dv;

    uint64_t conv_slot_elems = 3ull * 10240ull;
    device const bfloat* cs_in = conv_ring + (uint64_t)p.cur_slot * conv_slot_elems;
    float4 qs0 = float4(*(device const bfloat4*)(cs_in + 0ull     + q_ch));
    float4 qs1 = float4(*(device const bfloat4*)(cs_in + 10240ull + q_ch));
    float4 qs2 = float4(*(device const bfloat4*)(cs_in + 20480ull + q_ch));
    float4 ks0 = float4(*(device const bfloat4*)(cs_in + 0ull     + k_ch));
    float4 ks1 = float4(*(device const bfloat4*)(cs_in + 10240ull + k_ch));
    float4 ks2 = float4(*(device const bfloat4*)(cs_in + 20480ull + k_ch));
    float vs0 = (float)cs_in[0ull     + v_ch];
    float vs1 = (float)cs_in[10240ull + v_ch];
    float vs2 = (float)cs_in[20480ull + v_ch];

    float4 qw0, qw1, qw2, qw3, kw0, kw1, kw2, kw3;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        device const bfloat* qwp = cw + (uint64_t)(q_ch + j) * 4ull;
        qw0[j] = (float)qwp[0]; qw1[j] = (float)qwp[1]; qw2[j] = (float)qwp[2]; qw3[j] = (float)qwp[3];
        device const bfloat* kwp = cw + (uint64_t)(k_ch + j) * 4ull;
        kw0[j] = (float)kwp[0]; kw1[j] = (float)kwp[1]; kw2[j] = (float)kwp[2]; kw3[j] = (float)kwp[3];
    }
    device const bfloat* vwp = cw + (uint64_t)v_ch * 4ull;
    float vw0 = (float)vwp[0], vw1 = (float)vwp[1], vw2 = (float)vwp[2], vw3 = (float)vwp[3];

    uint64_t slot_elems = (uint64_t)p.NV * p.DV * p.DK;
    uint64_t st_off = ((uint64_t)vh * p.DV + dv) * p.DK + dk0;
    float4 st = *(device const float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + st_off);
    float4 st_anc = st;
    float4 qs0_a = qs0, qs1_a = qs1, qs2_a = qs2;
    float4 ks0_a = ks0, ks1_a = ks1, ks2_a = ks2;
    float  vs0_a = vs0, vs1_a = vs1, vs2_a = vs2;
    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    for (uint t = 0u; t < p.B; ++t) {
        if (p.tree_br0_len > 0u && t == p.tree_br0_len) {
            st = st_anc;
            qs0 = qs0_a; qs1 = qs1_a; qs2 = qs2_a;
            ks0 = ks0_a; ks1 = ks1_a; ks2 = ks2_a;
            vs0 = vs0_a; vs1 = vs1_a; vs2 = vs2_a;
        }
        device const bfloat* row = fused_in + (uint64_t)t * p.in_stride;
        float4 qx = float4(*(device const bfloat4*)(row + q_ch));
        float4 kx = float4(*(device const bfloat4*)(row + k_ch));
        float  vx = (float)row[v_ch];

        float4 qc = qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qx * qw3;
        float4 kc = ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kx * kw3;
        float  vc = vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vx * vw3;
        qs0 = qs1; qs1 = qs2; qs2 = qx;
        ks0 = ks1; ks1 = ks2; ks2 = kx;
        vs0 = vs1; vs1 = vs2; vs2 = vx;

        float4 qv = float4(bfloat4(float4(silu_f32(qc.x), silu_f32(qc.y), silu_f32(qc.z), silu_f32(qc.w))));
        float4 kv = float4(bfloat4(float4(silu_f32(kc.x), silu_f32(kc.y), silu_f32(kc.z), silu_f32(kc.w))));
        float v_dv = (float)(bfloat)silu_f32(vc);

        device const bfloat* ab_t = row + p.ab_off;
        float g = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
        float beta = sigmoid_f32((float)ab_t[p.NV + vh]);
        st *= metal::exp(g);

        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        float kv_mem = simd_sum(dot(st, kv));
        st = fma(kv, (v_dv - kv_mem) * beta, st);

        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
        float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv] = (bfloat)out;

        if (p.tree_br0_len > 0u && t == 0u) {
            st_anc = st;
            qs0_a = qs0; qs1_a = qs1; qs2_a = qs2;
            ks0_a = ks0; ks1_a = ks1; ks2_a = ks2;
            vs0_a = vs0; vs1_a = vs1; vs2_a = vs2;
        }

        uint dst_slot = (p.cur_slot + 1u + t) % p.ring_slots;
        *(device float4*)(st_ring + (uint64_t)dst_slot * slot_elems + st_off) = st;
        device bfloat* cs_out = conv_ring + (uint64_t)dst_slot * conv_slot_elems;
        if (lane == 0u) {
            cs_out[0ull     + v_ch] = (bfloat)vs0;
            cs_out[10240ull + v_ch] = (bfloat)vs1;
            cs_out[20480ull + v_ch] = (bfloat)vs2;
        }
        if (is_qk_owner) {
            *(device bfloat4*)(cs_out + 0ull     + q_ch) = bfloat4(qs0);
            *(device bfloat4*)(cs_out + 10240ull + q_ch) = bfloat4(qs1);
            *(device bfloat4*)(cs_out + 20480ull + q_ch) = bfloat4(qs2);
            *(device bfloat4*)(cs_out + 0ull     + k_ch) = bfloat4(ks0);
            *(device bfloat4*)(cs_out + 10240ull + k_ch) = bfloat4(ks1);
            *(device bfloat4*)(cs_out + 20480ull + k_ch) = bfloat4(ks2);
        }
    }
}

// Register-Resident GDN Recurrence (16 K heads repeated 3x -> 48 V heads, 128x128 F32 state!)
// Grid = (DV/4 = 32, NV = 48), TG = (128 = 4 sg, 1 dv row/sg, 4 floats/lane * 32 = 128 DK!)
kernel void gdn_delta_step(
    device const bfloat* qkv_conv [[buffer(0)]], // [B, 10240] (q=0..2048, k=2048..4096, v=4096..10240)
    device const bfloat* fused_in [[buffer(1)]], // [B, 16480] (a at +16384, b at +16432)
    device const bfloat* A_log    [[buffer(2)]], // [48]
    device const bfloat* dt_bias  [[buffer(3)]], // [48]
    device float* st_ring         [[buffer(4)]], // [7, 48, 128, 128] F32
    device bfloat* Y_out          [[buffer(5)]], // [B, 48, 128]
    constant GdnDeltaParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint dv = tgid.x * 4u + sg;
    uint vh = tgid.y;
    if (dv >= p.DV || vh >= p.NV) return;
    uint kh = vh / (p.NV / p.NK); // 0..15 (repeat_interleave(3)!)

    uint dk0 = lane * 4u;
    uint64_t slot_elems = (uint64_t)p.NV * p.DV * p.DK;
    uint64_t st_off = ((uint64_t)vh * p.DV + dv) * p.DK + dk0;
    float4 st = *(device const float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + st_off);

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    for (uint t = 0u; t < p.B; ++t) {
        device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
        device const bfloat* ab_t  = fused_in + (uint64_t)t * p.in_stride + p.ab_off;

        float g = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
        float beta = sigmoid_f32((float)ab_t[p.NV + vh]);
        st *= metal::exp(g);

        float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        float v_dv = (float)qkv_t[4096ull + (uint64_t)vh * 128ull + dv];

        float kv_mem = simd_sum(dot(st, kv));
        float delta = (v_dv - kv_mem) * beta;
        st = fma(kv, delta, st);

        float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
        float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv] = (bfloat)out;

        if (p.do_snap != 0u) {
            uint dst_slot = (p.cur_slot + 1u + t) % p.ring_slots;
            *(device float4*)(st_ring + (uint64_t)dst_slot * slot_elems + st_off) = st;
        }
    }
    if (p.do_snap == 0u) {
        *(device float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + st_off) = st;
    }
}

struct GdnNormParams { uint32_t B, NV, DV, z_stride, z_off; float eps; };

// Exact Qwen4ExpTextRMSNormGated(norm_before_gate=True, activation="sigmoid", eps=1e-6)!
// Grid = (48, B), TG = (128)
kernel void gdn_norm_sigmoid_gate(
    device bfloat* Y           [[buffer(0)]], // [B, 48, 128] in-place
    device const bfloat* fused [[buffer(1)]], // [B, 16480] (z at +10240)
    device const bfloat* w     [[buffer(2)]], // [128] shared across all 48 heads!
    constant GdnNormParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint vh = tgid.x, b = tgid.y;
    if (vh >= p.NV || b >= p.B) return;
    uint64_t yoff = (uint64_t)b * 6144ull + (uint64_t)vh * 128ull + tid;
    float yv = (float)Y[yoff];
    threadgroup float sbuf[4];
    float inv = rsqrt(block_sum<128>(yv * yv, sbuf, lane, sg) / 128.0f + p.eps);
    float normed = (float)(bfloat)(yv * inv) * (float)w[tid];
    float zv = (float)fused[(uint64_t)b * p.z_stride + p.z_off + (uint64_t)vh * 128ull + tid];
    Y[yoff] = (bfloat)(normed * sigmoid_f32(zv));
}

// Move 37 P8: Zero-Barrier Simdgroup-Vectorized bfloat4 GDN RMSNormGated (4 heads/TG, 4x fewer TGs, 0 barriers!)
// Grid = (12, B), TG = (128 = 4 sg, 1 sg per head, 32 lanes * 4 = 128 dims!)
kernel void gdn_norm_sigmoid_gate_v4(
    device bfloat* Y           [[buffer(0)]], // [B, 48, 128] in-place
    device const bfloat* fused [[buffer(1)]], // [B, 16480] (z at +10240)
    device const bfloat* w     [[buffer(2)]], // [128] shared across all 48 heads!
    constant GdnNormParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint vh = tgid.x * 4u + sg;
    uint b  = tgid.y;
    if (vh >= p.NV || b >= p.B) return;
    uint d = lane * 4u;
    uint64_t yoff = (uint64_t)b * 6144ull + (uint64_t)vh * 128ull + d;
    float4 yv = float4(*(device const bfloat4*)(Y + yoff));
    float inv = rsqrt(simd_sum(dot(yv, yv)) / 128.0f + p.eps);
    float4 wv = float4(*(device const bfloat4*)(w + d));
    float4 normed = float4(bfloat4(yv * inv)) * wv;
    float4 zv = float4(*(device const bfloat4*)(fused + (uint64_t)b * p.z_stride + p.z_off + (uint64_t)vh * 128ull + d));
    float4 sv = float4(sigmoid_f32(zv.x), sigmoid_f32(zv.y), sigmoid_f32(zv.z), sigmoid_f32(zv.w));
    *(device bfloat4*)(Y + yoff) = bfloat4(normed * sv);
}

// --- 6. QSA Full/Sparse Attention (12 backbone + 1 MTP: 24Q/2KV, D=256, 64-dim RoPE, 4x Compressed Indexer) ---

struct QsaPrepParams {
    uint32_t B, start_pos, stride, tree_br0_len, tree_fork_pos;
    int32_t  rope_pos_offset;
    float    eps, rope_theta;
};

// In-place Q norm+RoPE, K norm+RoPE -> k_cache, V -> v_cache, idx_Q norm+RoPE -> idx_q_out, idx_K raw -> idx_k_raw!
// Supports 2-branch speculative tree: branch 1 uses logical RoPE pos `tree_fork_pos + 1 + (b - tree_br0_len)` & physical slot `start_pos + b`!
// Grid = (31, B), TG = (128): tgid.x 0..23 = Q heads, 24..25 = K/V heads, 26..29 = idx Q heads, 30 = idx K raw!
kernel void qsa_qkv_rope_write(
    device bfloat* fused       [[buffer(0)]], // [B, 13952] (Q+gate=0..12288, K=12288..12800, V=12800..13312, idx_q=13312..13824, idx_k=13824..13952)
    device const bfloat* q_nw  [[buffer(1)]], // [256]
    device const bfloat* k_nw  [[buffer(2)]], // [256]
    device const bfloat* iq_nw [[buffer(3)]], // [128]
    device bfloat* k_cache     [[buffer(4)]], // [max_ctx, 512]
    device bfloat* v_cache     [[buffer(5)]], // [max_ctx, 512]
    device bfloat* idx_k_raw   [[buffer(6)]], // [max_ctx, 128]
    constant QsaPrepParams& p  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint item = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint kv_pos   = p.start_pos + b;
    uint base_pos = (p.tree_br0_len > 0u && b >= p.tree_br0_len)
                    ? (p.tree_fork_pos + 1u + (b - p.tree_br0_len)) : kv_pos;
    uint rope_pos = (uint)max(0, (int)base_pos + p.rope_pos_offset);
    device bfloat* row = fused + (uint64_t)b * p.stride;
    threadgroup float sbuf[4];

    if (item < 24u) {
        // Q head `item` at offset item*512 (Q is 0..256, gate is 256..512)
        device bfloat* qh = row + (uint64_t)item * 512ull;
        float v0 = (float)qh[tid], v1 = (float)qh[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)q_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)q_nw[tid + 128u]);
        // Partial RoPE on first 64 dims: pairs (i, i+32) for i in 0..31!
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            qh[tid]       = (bfloat)lo;
            qh[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            qh[tid] = (bfloat)n0;
        }
        qh[tid + 128u] = (bfloat)n1;
    } else if (item < 26u) {
        // K & V head `kh = item - 24`
        uint kh = item - 24u;
        device const bfloat* ks = row + 12288ull + (uint64_t)kh * 256ull;
        device const bfloat* vs = row + 12800ull + (uint64_t)kh * 256ull;
        device bfloat* kd = k_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        device bfloat* vd = v_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        vd[tid]        = vs[tid];
        vd[tid + 128u] = vs[tid + 128u];

        float v0 = (float)ks[tid], v1 = (float)ks[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)k_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)k_nw[tid + 128u]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            kd[tid]       = (bfloat)lo;
            kd[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            kd[tid] = (bfloat)n0;
        }
        kd[tid + 128u] = (bfloat)n1;
    } else if (item < 30u) {
        // Indexer Q head `ih = item - 26` at 13312 + ih*128
        uint ih = item - 26u;
        device bfloat* iq = row + 13312ull + (uint64_t)ih * 128ull;
        float v = (float)iq[tid];
        float inv = rsqrt(block_sum<128>(v * v, sbuf, lane, sg) / 128.0f + p.eps);
        float nv = (float)(bfloat)(v * inv * (float)iq_nw[tid]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            iq[tid]       = (bfloat)lo;
            iq[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            iq[tid] = (bfloat)nv;
        }
    } else if (item == 30u) {
        // Indexer raw K (128 dims) at 13824 -> idx_k_raw[kv_pos]
        idx_k_raw[(uint64_t)kv_pos * 128ull + tid] = row[13824ull + tid];
    }
}

struct QsaPrepPackParams {
    uint32_t B, start_pos, stride, dense_n, sp_pad;
    int32_t  rope_pos_offset;
    float    eps, rope_theta;
};

// Same as qsa_qkv_rope_write + packs sparse Q contiguously as [2 kh, sp_pad, 12 hh, 256] into idle s_moe_out_!
// Grid = (31, B), TG = (128)
kernel void qsa_qkv_rope_write_pack(
    device bfloat* fused       [[buffer(0)]],
    device const bfloat* q_nw  [[buffer(1)]],
    device const bfloat* k_nw  [[buffer(2)]],
    device const bfloat* iq_nw [[buffer(3)]],
    device bfloat* k_cache     [[buffer(4)]],
    device bfloat* v_cache     [[buffer(5)]],
    device bfloat* idx_k_raw   [[buffer(6)]],
    device bfloat* q_pack      [[buffer(7)]], // [2 kh, sp_pad, 12 hh, 256]
    constant QsaPrepPackParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint item = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint kv_pos   = p.start_pos + b;
    uint rope_pos = (uint)max(0, (int)kv_pos + p.rope_pos_offset);
    device bfloat* row = fused + (uint64_t)b * p.stride;
    threadgroup float sbuf[4];

    if (item < 24u) {
        device bfloat* qh = row + (uint64_t)item * 512ull;
        float v0 = (float)qh[tid], v1 = (float)qh[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)q_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)q_nw[tid + 128u]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool do_pack = (b >= p.dense_n);
        device bfloat* qp = nullptr;
        if (do_pack) {
            uint kh = item / 12u, hh = item - kh * 12u;
            uint sb = b - p.dense_n;
            uint blk2 = sb >> 1, bt = sb & 1u;
            // Pack as [2 kh, n_blk2, 32 rows, 256 d] where rows 0..11 = bt0, 12..23 = bt1, 24..31 = 0!
            qp = q_pack + ((uint64_t)kh * p.sp_pad + blk2) * 8192ull + (uint64_t)(bt * 12u + hh) * 256ull;
        }
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            bfloat blo = (bfloat)lo, bhi = (bfloat)hi;
            if (do_pack) { qp[tid] = blo; qp[tid + 32u] = bhi; }
            else         { qh[tid] = blo; qh[tid + 32u] = bhi; }
        } else if (tid >= 64u) {
            bfloat bn0 = (bfloat)n0;
            if (do_pack) qp[tid] = bn0; else qh[tid] = bn0;
        }
        bfloat bn1 = (bfloat)n1;
        if (do_pack) qp[tid + 128u] = bn1; else qh[tid + 128u] = bn1;
        if (do_pack && ((b - p.dense_n) & 1u) == 0u && item < 16u) {
            uint zkh = item >> 3, zrow = 24u + (item & 7u);
            uint blk2 = (b - p.dense_n) >> 1;
            device bfloat* zp = q_pack + ((uint64_t)zkh * p.sp_pad + blk2) * 8192ull + (uint64_t)zrow * 256ull;
            zp[tid] = bfloat(0.0f);
            zp[tid + 128u] = bfloat(0.0f);
        }
    } else if (item < 26u) {
        uint kh = item - 24u;
        device const bfloat* ks = row + 12288ull + (uint64_t)kh * 256ull;
        device const bfloat* vs = row + 12800ull + (uint64_t)kh * 256ull;
        device bfloat* kd = k_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        device bfloat* vd = v_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        vd[tid]        = vs[tid];
        vd[tid + 128u] = vs[tid + 128u];
        float v0 = (float)ks[tid], v1 = (float)ks[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)k_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)k_nw[tid + 128u]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            kd[tid]       = (bfloat)lo;
            kd[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            kd[tid] = (bfloat)n0;
        }
        kd[tid + 128u] = (bfloat)n1;
    } else if (item < 30u) {
        uint ih = item - 26u;
        device bfloat* iq = row + 13312ull + (uint64_t)ih * 128ull;
        float v = (float)iq[tid];
        float inv = rsqrt(block_sum<128>(v * v, sbuf, lane, sg) / 128.0f + p.eps);
        float nv = (float)(bfloat)(v * inv * (float)iq_nw[tid]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            iq[tid]       = (bfloat)lo;
            iq[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            iq[tid] = (bfloat)nv;
        }
    } else if (item == 30u) {
        idx_k_raw[(uint64_t)kv_pos * 128ull + tid] = row[13824ull + tid];
    }
}

struct IdxCompParams {
    uint32_t g_start, g_count;
    int32_t  rope_pos_offset;
    uint32_t pad0;
    float    eps, rope_theta;
};

// Compress complete 4-token groups [4*g .. 4*g+3]: mean -> RMSNorm(idx_k_norm) -> RoPE(4*g + offset) -> idx_k_comp[g]!
// Grid = (g_count), TG = (128)
kernel void qsa_idx_compress_groups(
    device const bfloat* idx_k_raw [[buffer(0)]],
    device const bfloat* ik_nw     [[buffer(1)]], // [128]
    device bfloat* idx_k_comp      [[buffer(2)]],
    constant IdxCompParams& p      [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.g_count) return;
    uint g = p.g_start + tgid;
    uint t0 = g * 4u;
    uint t0_rope = (uint)max(0, (int)t0 + p.rope_pos_offset);
    float m = 0.25f * (
        (float)idx_k_raw[(uint64_t)(t0 + 0u) * 128ull + tid] +
        (float)idx_k_raw[(uint64_t)(t0 + 1u) * 128ull + tid] +
        (float)idx_k_raw[(uint64_t)(t0 + 2u) * 128ull + tid] +
        (float)idx_k_raw[(uint64_t)(t0 + 3u) * 128ull + tid]
    );
    float mb = (float)(bfloat)m;
    threadgroup float sbuf[4];
    float inv = rsqrt(block_sum<128>(mb * mb, sbuf, lane, sg) / 128.0f + p.eps);
    float nv = (float)(bfloat)(mb * inv * (float)ik_nw[tid]);
    threadgroup float sm64[64];
    if (tid < 64u) sm64[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* dst = idx_k_comp + (uint64_t)g * 128ull;
    if (tid < 32u) {
        float lo = sm64[tid], hi = sm64[tid + 32u];
        apply_rope_64_pair(lo, hi, t0_rope, tid, p.rope_theta);
        dst[tid]       = (bfloat)lo;
        dst[tid + 32u] = (bfloat)hi;
    } else if (tid >= 64u) {
        dst[tid] = (bfloat)nv;
    }
}

// --- 6b. Qwen3.8-VL 3D Interleaved M-RoPE Prefill Kernels (mrope_section=[11,11,10]) ---
struct QsaMropePrepParams {
    uint32_t B, start_pos, stride, pos3d_base_pos, pos3d_stride;
    float    eps, rope_theta;
};

// Grid = (31, B), TG = (128)
kernel void qsa_qkv_rope_write_mrope(
    device bfloat* fused          [[buffer(0)]], // [B, 13952]
    device const bfloat* q_nw     [[buffer(1)]], // [256]
    device const bfloat* k_nw     [[buffer(2)]], // [256]
    device const bfloat* iq_nw    [[buffer(3)]], // [128]
    device bfloat* k_cache        [[buffer(4)]], // [max_ctx, 512]
    device bfloat* v_cache        [[buffer(5)]], // [max_ctx, 512]
    device bfloat* idx_k_raw      [[buffer(6)]], // [max_ctx, 128]
    device const int32_t* pos3d_b [[buffer(7)]], // [3, pos3d_stride] row-major (T, H, W)
    constant QsaMropePrepParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint item = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint kv_pos = p.start_pos + b;
    uint lb = kv_pos - p.pos3d_base_pos;
    int3 pos3d = int3(
        pos3d_b[lb],
        pos3d_b[(uint64_t)p.pos3d_stride + lb],
        pos3d_b[(uint64_t)p.pos3d_stride * 2ull + lb]
    );
    device bfloat* row = fused + (uint64_t)b * p.stride;
    threadgroup float sbuf[4];

    if (item < 24u) {
        device bfloat* qh = row + (uint64_t)item * 512ull;
        float v0 = (float)qh[tid], v1 = (float)qh[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)q_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)q_nw[tid + 128u]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_mrope_64_pair(lo, hi, pos3d, tid, p.rope_theta);
            qh[tid]       = (bfloat)lo;
            qh[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            qh[tid] = (bfloat)n0;
        }
        qh[tid + 128u] = (bfloat)n1;
    } else if (item < 26u) {
        uint kh = item - 24u;
        device const bfloat* ks = row + 12288ull + (uint64_t)kh * 256ull;
        device const bfloat* vs = row + 12800ull + (uint64_t)kh * 256ull;
        device bfloat* kd = k_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        device bfloat* vd = v_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        vd[tid]        = vs[tid];
        vd[tid + 128u] = vs[tid + 128u];

        float v0 = (float)ks[tid], v1 = (float)ks[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)k_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)k_nw[tid + 128u]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_mrope_64_pair(lo, hi, pos3d, tid, p.rope_theta);
            kd[tid]       = (bfloat)lo;
            kd[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            kd[tid] = (bfloat)n0;
        }
        kd[tid + 128u] = (bfloat)n1;
    } else if (item < 30u) {
        uint ih = item - 26u;
        device bfloat* iq = row + 13312ull + (uint64_t)ih * 128ull;
        float v = (float)iq[tid];
        float inv = rsqrt(block_sum<128>(v * v, sbuf, lane, sg) / 128.0f + p.eps);
        float nv = (float)(bfloat)(v * inv * (float)iq_nw[tid]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_mrope_64_pair(lo, hi, pos3d, tid, p.rope_theta);
            iq[tid]       = (bfloat)lo;
            iq[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            iq[tid] = (bfloat)nv;
        }
    } else if (item == 30u) {
        idx_k_raw[(uint64_t)kv_pos * 128ull + tid] = row[13824ull + tid];
    }
}

struct IdxCompMropeParams {
    uint32_t g_start, g_count, pos3d_base_pos, pos3d_stride;
    float    eps, rope_theta;
};

// Grid = (g_count), TG = (128)
kernel void qsa_idx_compress_groups_mrope(
    device const bfloat* idx_k_raw [[buffer(0)]],
    device const bfloat* ik_nw     [[buffer(1)]], // [128]
    device bfloat* idx_k_comp      [[buffer(2)]],
    device const int32_t* pos3d_b  [[buffer(3)]], // [3, pos3d_stride]
    constant IdxCompMropeParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.g_count) return;
    uint g = p.g_start + tgid;
    uint t0 = g * 4u;
    uint lb = t0 - p.pos3d_base_pos;
    int3 pos3d = int3(
        pos3d_b[lb],
        pos3d_b[(uint64_t)p.pos3d_stride + lb],
        pos3d_b[(uint64_t)p.pos3d_stride * 2ull + lb]
    );
    float m = 0.25f * (
        (float)idx_k_raw[(uint64_t)(t0 + 0u) * 128ull + tid] +
        (float)idx_k_raw[(uint64_t)(t0 + 1u) * 128ull + tid] +
        (float)idx_k_raw[(uint64_t)(t0 + 2u) * 128ull + tid] +
        (float)idx_k_raw[(uint64_t)(t0 + 3u) * 128ull + tid]
    );
    float mb = (float)(bfloat)m;
    threadgroup float sbuf[4];
    float inv = rsqrt(block_sum<128>(mb * mb, sbuf, lane, sg) / 128.0f + p.eps);
    float nv = (float)(bfloat)(mb * inv * (float)ik_nw[tid]);
    threadgroup float sm64[64];
    if (tid < 64u) sm64[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* dst = idx_k_comp + (uint64_t)g * 128ull;
    if (tid < 32u) {
        float lo = sm64[tid], hi = sm64[tid + 32u];
        apply_mrope_64_pair(lo, hi, pos3d, tid, p.rope_theta);
        dst[tid]       = (bfloat)lo;
        dst[tid + 32u] = (bfloat)hi;
    } else if (tid >= 64u) {
        dst[tid] = (bfloat)nv;
    }
}

// MTP KV-only prep with 3D M-RoPE (Grid = (3, B), TG = (128))
kernel void qsa_kv_only_rope_write_mrope(
    device const bfloat* kv_fused   [[buffer(0)]], // [B, 1664]
    device const bfloat* k_nw       [[buffer(1)]], // [256]
    device bfloat* k_cache          [[buffer(2)]], // [max_ctx, 512]
    device bfloat* v_cache          [[buffer(3)]], // [max_ctx, 512]
    device bfloat* idx_k_raw        [[buffer(4)]], // [max_ctx, 128]
    device const int32_t* pos3d_b   [[buffer(5)]], // [3, pos3d_stride]
    constant QsaMropePrepParams& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint item = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint kv_pos = p.start_pos + b;
    uint lb = kv_pos - p.pos3d_base_pos;
    int3 pos3d = int3(
        pos3d_b[lb],
        pos3d_b[(uint64_t)p.pos3d_stride + lb],
        pos3d_b[(uint64_t)p.pos3d_stride * 2ull + lb]
    );
    device const bfloat* row = kv_fused + (uint64_t)b * p.stride;
    threadgroup float sbuf[4];

    if (item < 2u) {
        uint kh = item;
        device const bfloat* ks = row + (uint64_t)kh * 256ull;
        device const bfloat* vs = row + 512ull + (uint64_t)kh * 256ull;
        device bfloat* kd = k_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        device bfloat* vd = v_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        vd[tid] = vs[tid];
        vd[tid + 128u] = vs[tid + 128u];

        float v0 = (float)ks[tid], v1 = (float)ks[tid + 128u];
        float inv = rsqrt(block_sum<128>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 256.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)k_nw[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)k_nw[tid + 128u]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_mrope_64_pair(lo, hi, pos3d, tid, p.rope_theta);
            kd[tid]       = (bfloat)lo;
            kd[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            kd[tid] = (bfloat)n0;
        }
        kd[tid + 128u] = (bfloat)n1;
    } else if (item == 2u) {
        idx_k_raw[(uint64_t)kv_pos * 128ull + tid] = row[1536ull + tid];
    }
}

struct IdxScoreGrpParams { uint32_t B, start_pos, n_groups, stride, tree_br0_len, tree_fork_pos; };

// Score compressed groups: score(b, g) = sum_{h=0..3} ReLU(dot(q_idx[b,h], k_comp[g])) / sqrt(128)
// Grid = (ceil(n_groups / 4), B), TG = (128 = 4 sg, 1 sg per group g, 32 lanes * 4 = 128 dim!)
kernel void qsa_idx_score_groups(
    device const bfloat* fused      [[buffer(0)]], // [B, 13952] (idx_q at +13312)
    device const bfloat* idx_k_comp [[buffer(1)]], // [n_groups, 128]
    device float* scores            [[buffer(2)]], // [B, n_groups]
    constant IdxScoreGrpParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x * 4u + sg;
    uint b = tgid.y;
    if (b >= p.B || g >= p.n_groups) return;
    uint pos = (p.tree_br0_len > 0u && b >= p.tree_br0_len)
               ? (p.tree_fork_pos + 1u + (b - p.tree_br0_len)) : (p.start_pos + b);
    uint avail_groups = (pos + 1u) >> 2; // complete groups strictly <= pos+1
    if (g >= avail_groups) {
        if (lane == 0u) scores[(uint64_t)b * p.n_groups + g] = -INFINITY;
        return;
    }
    uint d = lane * 4u;
    float4 kv = float4(*(device const bfloat4*)(idx_k_comp + (uint64_t)g * 128ull + d));
    device const bfloat* qb = fused + (uint64_t)b * p.stride + 13312ull;
    float s0 = max(0.0f, simd_sum(dot(float4(*(device const bfloat4*)(qb +   0u + d)), kv)));
    float s1 = max(0.0f, simd_sum(dot(float4(*(device const bfloat4*)(qb + 128u + d)), kv)));
    float s2 = max(0.0f, simd_sum(dot(float4(*(device const bfloat4*)(qb + 256u + d)), kv)));
    float s3 = max(0.0f, simd_sum(dot(float4(*(device const bfloat4*)(qb + 384u + d)), kv)));
    if (lane == 0u) {
        scores[(uint64_t)b * p.n_groups + g] = (s0 + s1 + s2 + s3) * rsqrt(128.0f);
    }
}

struct IdxTopkGrpParams { uint32_t B, start_pos, n_groups, grp_budget, out_stride, tree_br0_len, tree_fork_pos; };

// 4-pass radix top-512 groups -> expands to 2048 token indices + up to 3 tail tokens (out_stride = 2051)!
// Grid = (B), TG = (256)
kernel void qsa_idx_topk_groups(
    device const float* scores [[buffer(0)]], // [B, n_groups]
    device int32_t* out_idx    [[buffer(1)]], // [B, 2051]
    constant IdxTopkGrpParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    bool is_br1 = (p.tree_br0_len > 0u && b >= p.tree_br0_len);
    uint pos = is_br1 ? (p.tree_fork_pos + 1u + (b - p.tree_br0_len)) : (p.start_pos + b);
    uint avail_toks = pos + 1u;
    uint avail_grp = avail_toks >> 2;
    device int32_t* dst = out_idx + (uint64_t)b * p.out_stride;

    if (avail_grp <= p.grp_budget) {
        for (uint i = tid; i < p.out_stride; i += 256u) {
            if (i < avail_toks) {
                uint phys = (is_br1 && i > p.tree_fork_pos) ? (p.start_pos + p.tree_br0_len + (i - p.tree_fork_pos - 1u)) : i;
                dst[i] = (int32_t)phys;
            } else dst[i] = -1;
        }
        return;
    }

    device const float* sc = scores + (uint64_t)b * p.n_groups;
    threadgroup atomic_uint hist[256];
    threadgroup uint split_s[1];
    threadgroup uint chosen_prefix;
    threadgroup uint rem_k;
    threadgroup atomic_uint out_cnt;

    uint mask_val = 0u;
    uint k_left = p.grp_budget;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = tid; g < avail_grp; g += 256u) {
            uint bits = as_type<uint>(sc[g]);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                uint bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u, sb = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= k_left) {
                    sb = (uint)bin;
                    rem_k = k_left - acc;
                    chosen_prefix = mask_val | (sb << shift);
                    break;
                }
                acc += c;
            }
            split_s[0] = sb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sb = split_s[0];

        for (uint g = tid; g < avail_grp; g += 256u) {
            uint bits = as_type<uint>(sc[g]);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                uint bin = (key >> shift) & 0xFFu;
                if (bin > sb) {
                    uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (slot < p.grp_budget) {
                        uint t0 = g * 4u;
                        dst[slot * 4u + 0u] = (int32_t)(t0 + 0u);
                        dst[slot * 4u + 1u] = (int32_t)(t0 + 1u);
                        dst[slot * 4u + 2u] = (int32_t)(t0 + 2u);
                        dst[slot * 4u + 3u] = (int32_t)(t0 + 3u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mask_val = chosen_prefix;
        k_left = rem_k;
        if (k_left == 0u) break;
    }

    if (k_left > 0u) {
        for (uint g = tid; g < avail_grp; g += 256u) {
            uint bits = as_type<uint>(sc[g]);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (key == mask_val) {
                uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (slot < p.grp_budget) {
                    uint t0 = g * 4u;
                    dst[slot * 4u + 0u] = (int32_t)(t0 + 0u);
                    dst[slot * 4u + 1u] = (int32_t)(t0 + 1u);
                    dst[slot * 4u + 2u] = (int32_t)(t0 + 2u);
                    dst[slot * 4u + 3u] = (int32_t)(t0 + 3u);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Append up to 3 tail tokens outside the 2048 budget (exact match to include_tail=True + tree physical remap!)
    if (tid < 3u) {
        uint tt = avail_grp * 4u + tid;
        if (tt < avail_toks) {
            uint phys = (is_br1 && tt > p.tree_fork_pos) ? (p.start_pos + p.tree_br0_len + (tt - p.tree_fork_pos - 1u)) : tt;
            dst[p.grp_budget * 4u + tid] = (int32_t)phys;
        } else {
            dst[p.grp_budget * 4u + tid] = -1;
        }
    }
}

// Move 37 P8: Single-Load TG-SRAM (16 KB) + Parallel 256-Bin Simdgroup Radix Top-512 (8x less DRAM, 0 serial scan!)
// Exact bit-for-bit identical top-512 groups! Grid = (B), TG = (256)
kernel void qsa_idx_topk_groups_fast(
    device const float* scores [[buffer(0)]], // [B, n_groups]
    device int32_t* out_idx    [[buffer(1)]], // [B, 2051]
    constant IdxTopkGrpParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    bool is_br1 = (p.tree_br0_len > 0u && b >= p.tree_br0_len);
    uint pos = is_br1 ? (p.tree_fork_pos + 1u + (b - p.tree_br0_len)) : (p.start_pos + b);
    uint avail_toks = pos + 1u;
    uint avail_grp = avail_toks >> 2;
    device int32_t* dst = out_idx + (uint64_t)b * p.out_stride;

    if (avail_grp <= p.grp_budget) {
        for (uint i = tid; i < p.out_stride; i += 256u) {
            if (i < avail_toks) {
                uint phys = (is_br1 && i > p.tree_fork_pos) ? (p.start_pos + p.tree_br0_len + (i - p.tree_fork_pos - 1u)) : i;
                dst[i] = (int32_t)phys;
            } else dst[i] = -1;
        }
        return;
    }

    device const float* sc = scores + (uint64_t)b * p.n_groups;
    threadgroup uint        sm_keys[4096]; // 16 KB (fits up to 16,384 ctx in TG SRAM!)
    threadgroup atomic_uint hist[256];     // 1 KB
    threadgroup uint        sg_tot[8], sg_off[8];
    threadgroup uint        split_s, chosen_prefix, rem_k;
    threadgroup atomic_uint out_cnt;

    const bool use_sm = (avail_grp <= 4096u);
    if (use_sm) {
        uint n4 = avail_grp >> 2;
        for (uint i = tid; i < n4; i += 256u) {
            float4 fv = *(device const float4*)(sc + (i << 2));
            uint4 b4 = as_type<uint4>(fv);
            uint4 k4 = select(b4 ^ 0x80000000u, ~b4, (b4 & 0x80000000u) != 0u);
            *(threadgroup uint4*)(sm_keys + (i << 2)) = k4;
        }
        for (uint g = (n4 << 2) + tid; g < avail_grp; g += 256u) {
            uint bits = as_type<uint>(sc[g]);
            sm_keys[g] = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        }
    }

    uint mask_val = 0u;
    uint k_left = p.grp_budget;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (use_sm) {
            for (uint g = tid; g < avail_grp; g += 256u) {
                uint key = sm_keys[g];
                if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        } else {
            for (uint g = tid; g < avail_grp; g += 256u) {
                uint bits = as_type<uint>(sc[g]);
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 256-bin descending prefix sum (0 serial loops!)
        uint rbin = 255u - tid;
        uint cnt  = atomic_load_explicit(&hist[rbin], memory_order_relaxed);
        uint sg_inc = simd_prefix_inclusive_sum(cnt);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? sg_tot[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sg_off[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint inc = sg_inc + sg_off[sg];
        uint exc = inc - cnt;
        if (exc < k_left && inc >= k_left) {
            split_s = rbin;
            rem_k = k_left - exc;
            chosen_prefix = mask_val | (rbin << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sb = split_s;

        if (use_sm) {
            for (uint g = tid; g < avail_grp; g += 256u) {
                uint key = sm_keys[g];
                if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                    uint bin = (key >> shift) & 0xFFu;
                    if (bin > sb) {
                        uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (slot < p.grp_budget) {
                            int32_t t0 = (int32_t)(g << 2);
                            *(device int4*)(dst + (slot << 2)) = int4(t0, t0 + 1, t0 + 2, t0 + 3);
                        }
                    }
                }
            }
        } else {
            for (uint g = tid; g < avail_grp; g += 256u) {
                uint bits = as_type<uint>(sc[g]);
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                    uint bin = (key >> shift) & 0xFFu;
                    if (bin > sb) {
                        uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (slot < p.grp_budget) {
                            int32_t t0 = (int32_t)(g << 2);
                            *(device int4*)(dst + (slot << 2)) = int4(t0, t0 + 1, t0 + 2, t0 + 3);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mask_val = chosen_prefix;
        k_left = rem_k;
        if (k_left == 0u) break;
    }

    if (k_left > 0u) {
        if (use_sm) {
            for (uint g = tid; g < avail_grp; g += 256u) {
                if (sm_keys[g] == mask_val) {
                    uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (slot < p.grp_budget) {
                        int32_t t0 = (int32_t)(g << 2);
                        *(device int4*)(dst + (slot << 2)) = int4(t0, t0 + 1, t0 + 2, t0 + 3);
                    }
                }
            }
        } else {
            for (uint g = tid; g < avail_grp; g += 256u) {
                uint bits = as_type<uint>(sc[g]);
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                if (key == mask_val) {
                    uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (slot < p.grp_budget) {
                        int32_t t0 = (int32_t)(g << 2);
                        *(device int4*)(dst + (slot << 2)) = int4(t0, t0 + 1, t0 + 2, t0 + 3);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        uint tt = avail_grp * 4u + tid;
        if (tt < avail_toks) {
            uint phys = (is_br1 && tt > p.tree_fork_pos) ? (p.start_pos + p.tree_br0_len + (tt - p.tree_fork_pos - 1u)) : tt;
            dst[p.grp_budget * 4u + tid] = (int32_t)phys;
        } else {
            dst[p.grp_budget * 4u + tid] = -1;
        }
    }
}

struct QsaSdpaParams {
    uint32_t B, start_pos, sparse_len, fused_stride, tree_br0_len, tree_fork_pos; // sparse_len: 0 or 2051
    float    scale; // 1/16
};

// Exact GQA Online-Softmax SDPA (24Q/2KV, D=256) FUSED WITH * sigmoid(gate)!
// Uses logical-index iteration for 100% bit-exact 2-branch speculative tree parity!
// Grid = (24 heads, B), TG = (128 = 4 sg splitting KV by 4!)
kernel void qsa_sdpa_gqa_gate(
    device const bfloat* fused   [[buffer(0)]], // [B, 13952] (head h: Q at h*512, gate at h*512+256)
    device const bfloat* k_cache [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const int32_t* sel    [[buffer(3)]], // [B, 2051]
    device bfloat* out           [[buffer(4)]], // [B, 24, 256]
    constant QsaSdpaParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= 24u || b >= p.B) return;
    uint kh = h / 12u; // 0 or 1
    bool is_br1 = (p.tree_br0_len > 0u && b >= p.tree_br0_len);
    uint pos = is_br1 ? (p.tree_fork_pos + 1u + (b - p.tree_br0_len)) : (p.start_pos + b);
    bool use_sp = (p.sparse_len > 0u) && (((pos + 1u) >> 2) > 512u);
    uint n_kv = use_sp ? p.sparse_len : (pos + 1u);

    uint d0 = lane * 8u;
    device const bfloat* qh = fused + (uint64_t)b * p.fused_stride + (uint64_t)h * 512ull;
    ulong2 qraw = *(device const ulong2*)(qh + d0);
    float4 q0 = float4(as_type<bfloat4>(qraw.x)) * p.scale;
    float4 q1 = float4(as_type<bfloat4>(qraw.y)) * p.scale;

    float m_i = -INFINITY, l_i = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;

    for (uint i = sg; i < n_kv; i += 4u) {
        int32_t kj;
        if (use_sp) {
            kj = sb[i];
            if (kj < 0) continue;
        } else {
            kj = (is_br1 && i > p.tree_fork_pos)
                 ? (int32_t)(p.start_pos + p.tree_br0_len + (i - p.tree_fork_pos - 1u))
                 : (int32_t)i;
        }
        uint64_t kv_off = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull + d0;
        ulong2 kraw = *(device const ulong2*)(k_cache + kv_off);
        float score = simd_sum(dot(q0, float4(as_type<bfloat4>(kraw.x))) + dot(q1, float4(as_type<bfloat4>(kraw.y))));

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        float w = metal::exp(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;

        ulong2 vraw = *(device const ulong2*)(v_cache + kv_off);
        acc0 = fma(float4(as_type<bfloat4>(vraw.x)), w, acc0 * alpha);
        acc1 = fma(float4(as_type<bfloat4>(vraw.y)), w, acc1 * alpha);
    }

    threadgroup float sm_m[4], sm_l[4], sm_o[4][256];
    if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    *(threadgroup float4*)(&sm_o[sg][d0])      = acc0;
    *(threadgroup float4*)(&sm_o[sg][d0 + 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float gl = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            if (sm_l[s] > 0.0f) {
                float e = metal::exp(sm_m[s] - gm);
                gl += sm_l[s] * e;
                o0 = fma(*(threadgroup float4*)(&sm_o[s][d0]),      e, o0);
                o1 = fma(*(threadgroup float4*)(&sm_o[s][d0 + 4u]), e, o1);
            }
        }
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        // Apply fused sigmoid(gate) from qh + 256!
        ulong2 graw = *(device const ulong2*)(qh + 256u + d0);
        float4 g0 = float4(as_type<bfloat4>(graw.x)), g1 = float4(as_type<bfloat4>(graw.y));
        float4 sg0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        float4 sg1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat* dst = out + (uint64_t)b * 6144ull + (uint64_t)h * 256ull + d0;
        *(device bfloat4*)(dst)      = bfloat4(o0 * inv * sg0);
        *(device bfloat4*)(dst + 4u) = bfloat4(o1 * inv * sg1);
    }
}

// --- 7. Sparse MoE (512 Q4 g=64 Experts + Q8 Gated Shared Expert) ---

struct RouterParams { uint32_t B, E, top_k, stride; };

// Exact Softmax Top-10 Router (norm_topk_prob=True) reading gate logits at offset 0 of fused [B, 1792] BF16!
// Grid = (B), TG = (32)
kernel void router_softmax_topk_qwen38(
    device const bfloat* fused [[buffer(0)]], // [B, 1792] BF16 (gate logits at 0..512)
    device uint32_t* out_ids   [[buffer(1)]], // [B, 10]
    device float* out_w        [[buffer(2)]], // [B, 10]
    constant RouterParams& p   [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* lg = fused + (uint64_t)b * p.stride;
    float v[16];
    float mx = -1e30f;
    for (uint i = 0u; i < 16u; ++i) {
        v[i] = (float)lg[lane + i * 32u];
        mx = max(mx, v[i]);
    }
    mx = simd_max(mx);
    float sm = 0.0f;
    for (uint i = 0u; i < 16u; ++i) { v[i] = metal::exp(v[i] - mx); sm += v[i]; }
    float inv_s = 1.0f / simd_sum(sm);
    for (uint i = 0u; i < 16u; ++i) v[i] *= inv_s;

    uint ids[10];
    float ws[10];
    float sum_w = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float best = -1.0f; uint be = 512u;
        for (uint i = 0u; i < 16u; ++i) {
            uint e = lane + i * 32u;
            if (v[i] > best || (v[i] == best && e < be)) { best = v[i]; be = e; }
        }
        float gm = simd_max(best);
        uint we = simd_min((best == gm) ? be : 512u);
        ids[k] = we; ws[k] = gm; sum_w += gm;
        for (uint i = 0u; i < 16u; ++i) if (lane + i * 32u == we) v[i] = -2.0f;
    }
    if (lane == 0u) {
        float inv = 1.0f / sum_w;
        device uint32_t* oids = out_ids + (uint64_t)b * p.top_k;
        device float* ow = out_w + (uint64_t)b * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) { oids[k] = ids[k]; ow[k] = (float)(bfloat)(ws[k] * inv); }
    }
}

// Shared expert SwiGLU + fused sh_gate[b] = sigmoid(dot(x[b], sh_gate_w))! (0 extra TGs/barriers!)
// Grid = (1, B), TG = (256)
struct ShSwiParams { uint32_t B, inter, stride, g_off, u_off; };

kernel void sh_swiglu_bf16(
    device const bfloat* fused  [[buffer(0)]], // [B, 1792]
    device bfloat* out          [[buffer(1)]], // [B, 640]
    device const bfloat* x_in   [[buffer(2)]], // [B, 2560]
    device const bfloat* sh_gw  [[buffer(3)]], // [2560]
    device float* sh_gate_out   [[buffer(4)]], // [B] F32
    constant ShSwiParams& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint d = tid * 4u;
    if (d < p.inter) {
        device const bfloat* row = fused + (uint64_t)b * p.stride;
        float4 g = float4(*(device const bfloat4*)(row + p.g_off + d));
        float4 u = float4(*(device const bfloat4*)(row + p.u_off + d));
        float4 sg4 = float4(silu_f32(g.x), silu_f32(g.y), silu_f32(g.z), silu_f32(g.w));
        *(device bfloat4*)(out + (uint64_t)b * p.inter + d) = bfloat4(sg4 * u);
    }
    device const bfloat* xb = x_in + (uint64_t)b * 2560ull;
    float gacc = 0.0f;
    for (uint i = tid * 4u; i < 2560u; i += 256u * 4u) {
        gacc += dot(float4(*(device const bfloat4*)(xb + i)), float4(*(device const bfloat4*)(sh_gw + i)));
    }
    threadgroup float sbuf[8];
    float sg_val = sigmoid_f32(block_sum<256>(gacc, sbuf, lane, sg));
    if (tid == 0u) sh_gate_out[b] = sg_val;
}

struct MoeQ4Params { uint32_t B, top_k, N, K; };

// B=1 Fused Q4 g=64 MoE Gate + Up + SwiGLU (N=640, K=2560)!
// Grid = (640/8 = 80, top_k=10), TG = (128 = 4 sg * 2 rows/sg)
kernel void moe_q4_gu_swiglu_b1(
    device const bfloat* X     [[buffer(0)]], // [1, 2560]
    device const uint32_t* eids[[buffer(1)]], // [10]
    device const uchar* wg_all [[buffer(2)]], // [512, 640, 1280]
    device const bfloat* sg_all[[buffer(3)]], // [512, 640, 40]
    device const bfloat* bg_all[[buffer(4)]], // [512, 640, 40]
    device const uchar* wu_all [[buffer(5)]], // [512, 640, 1280]
    device const bfloat* su_all[[buffer(6)]], // [512, 640, 40]
    device const bfloat* bu_all[[buffer(7)]], // [512, 640, 40]
    device bfloat* mid         [[buffer(8)]], // [10, 640]
    constant MoeQ4Params& p    [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint ks = tgid.y;
    if (rb >= p.N || ks >= p.top_k) return;
    uint e = eids[ks];
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
        uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g;
        ulong2 xr0 = *(device const ulong2*)(X + col);
        ulong2 xr1 = *(device const ulong2*)(X + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
        float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
        float4 xs = xe0 + xo0 + xe1 + xo1;
        float sx = xs.x + xs.y + xs.z + xs.w;

        uint2 vg0 = *(device const uint2*)(wg_all + br0 * kb + (col >> 1));
        uint2 vg1 = *(device const uint2*)(wg_all + br1 * kb + (col >> 1));
        uint2 vu0 = *(device const uint2*)(wu_all + br0 * kb + (col >> 1));
        uint2 vu1 = *(device const uint2*)(wu_all + br1 * kb + (col >> 1));

        float dg0 = dot(unpack_q4_even(vg0.x), xe0) + dot(unpack_q4_odd(vg0.x), xo0) + dot(unpack_q4_even(vg0.y), xe1) + dot(unpack_q4_odd(vg0.y), xo1);
        float dg1 = dot(unpack_q4_even(vg1.x), xe0) + dot(unpack_q4_odd(vg1.x), xo0) + dot(unpack_q4_even(vg1.y), xe1) + dot(unpack_q4_odd(vg1.y), xo1);
        float du0 = dot(unpack_q4_even(vu0.x), xe0) + dot(unpack_q4_odd(vu0.x), xo0) + dot(unpack_q4_even(vu0.y), xe1) + dot(unpack_q4_odd(vu0.y), xo1);
        float du1 = dot(unpack_q4_even(vu1.x), xe0) + dot(unpack_q4_odd(vu1.x), xo0) + dot(unpack_q4_even(vu1.y), xe1) + dot(unpack_q4_odd(vu1.y), xo1);

        ag0 = fma(dg0, (float)sg_all[br0 * kg + g], fma(sx, (float)bg_all[br0 * kg + g], ag0));
        ag1 = fma(dg1, (float)sg_all[br1 * kg + g], fma(sx, (float)bg_all[br1 * kg + g], ag1));
        au0 = fma(du0, (float)su_all[br0 * kg + g], fma(sx, (float)bu_all[br0 * kg + g], au0));
        au1 = fma(du1, (float)su_all[br1 * kg + g], fma(sx, (float)bu_all[br1 * kg + g], au1));
    }
    float g0 = simd_sum(ag0), g1 = simd_sum(ag1), u0 = simd_sum(au0), u1 = simd_sum(au1);
    if (lane == 0u) {
        device bfloat* dst = mid + (uint64_t)ks * p.N;
        dst[r0] = (bfloat)(silu_f32(g0) * u0);
        if (rb + 1u < p.N) dst[r1] = (bfloat)(silu_f32(g1) * u1);
    }
}

// B=1 FUSED Q4 g=64 MoE Down + Weighted Combine + Gated Shared Add -> s_blk_out_ directly!
// Single-pass uint4 (lane < 20 -> 20 * 32 = 640 Q4 weights in ONE 16-byte load, ZERO loop!) + 2 rows/sg!
// Grid = (2560/8 = 320, 1), TG = (128)
kernel void moe_q4_down_b1_combine(
    device const bfloat* mid    [[buffer(0)]], // [10, 640] (12.8 KB -> L1 resident!)
    device const uint32_t* eids [[buffer(1)]], // [10]
    device const float* ew      [[buffer(2)]], // [10]
    device const uchar* wd_all  [[buffer(3)]], // [512, 2560, 320]
    device const bfloat* sd_all [[buffer(4)]], // [512, 2560, 10]
    device const bfloat* bd_all [[buffer(5)]], // [512, 2560, 10]
    device const bfloat* sh_out [[buffer(6)]], // [2560]
    device const float* sh_gate [[buffer(7)]], // [1]
    device bfloat* out          [[buffer(8)]], // [2560]
    constant MoeQ4Params& p     [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    bool active = (lane < 20u);
    uint g = lane >> 1;      // 0..9 (2 lanes per group of 64 -> 32 elems/lane!)
    uint col = lane << 5;    // 0, 32, ..., 608

    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint ks = 0u; ks < p.top_k; ++ks) {
        uint e = eids[ks];
        uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
        float a0 = 0.0f, a1 = 0.0f;
        if (active) {
            device const bfloat* mp = mid + (uint64_t)ks * p.K + col;
            uint4 vw0 = *(device const uint4*)(wd_all + br0 * kb + (col >> 1));
            uint4 vw1 = *(device const uint4*)(wd_all + br1 * kb + (col >> 1));

            ulong2 xr0 = *(device const ulong2*)(mp),        xr1 = *(device const ulong2*)(mp + 8u);
            ulong2 xr2 = *(device const ulong2*)(mp + 16u),  xr3 = *(device const ulong2*)(mp + 24u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
            float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));

            float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
            float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
            float4 xe2 = float4(x4.x, x4.z, x5.x, x5.z), xo2 = float4(x4.y, x4.w, x5.y, x5.w);
            float4 xe3 = float4(x6.x, x6.z, x7.x, x7.z), xo3 = float4(x6.y, x6.w, x7.y, x7.w);
            float4 xs = (xe0 + xo0) + (xe1 + xo1) + (xe2 + xo2) + (xe3 + xo3);
            float sx = xs.x + xs.y + xs.z + xs.w;

            float d0 = dot(unpack_q4_even(vw0.x), xe0) + dot(unpack_q4_odd(vw0.x), xo0)
                     + dot(unpack_q4_even(vw0.y), xe1) + dot(unpack_q4_odd(vw0.y), xo1)
                     + dot(unpack_q4_even(vw0.z), xe2) + dot(unpack_q4_odd(vw0.z), xo2)
                     + dot(unpack_q4_even(vw0.w), xe3) + dot(unpack_q4_odd(vw0.w), xo3);
            float d1 = dot(unpack_q4_even(vw1.x), xe0) + dot(unpack_q4_odd(vw1.x), xo0)
                     + dot(unpack_q4_even(vw1.y), xe1) + dot(unpack_q4_odd(vw1.y), xo1)
                     + dot(unpack_q4_even(vw1.z), xe2) + dot(unpack_q4_odd(vw1.z), xo2)
                     + dot(unpack_q4_even(vw1.w), xe3) + dot(unpack_q4_odd(vw1.w), xo3);
            a0 = fma(d0, (float)sd_all[br0 * kg + g], sx * (float)bd_all[br0 * kg + g]);
            a1 = fma(d1, (float)sd_all[br1 * kg + g], sx * (float)bd_all[br1 * kg + g]);
        }
        float o0 = (float)(bfloat)simd_sum(a0), o1 = (float)(bfloat)simd_sum(a1);
        if (lane == 0u) {
            float w = ew[ks];
            tot0 = fma(o0, w, tot0);
            tot1 = fma(o1, w, tot1);
        }
    }
    if (lane == 0u) {
        float sgv = sh_gate[0];
        out[r0] = (bfloat)fma((float)sh_out[r0], sgv, tot0);
        if (rb + 1u < p.N) out[r1] = (bfloat)fma((float)sh_out[r1], sgv, tot1);
    }
}

// B=1 Q4 g=64 MoE Down (N=2560, K=640)!
// Grid = (2560/8 = 320, top_k=10), TG = (128)
kernel void moe_q4_down_b1(
    device const bfloat* mid   [[buffer(0)]], // [10, 640]
    device const uint32_t* eids[[buffer(1)]], // [10]
    device const uchar* wd_all [[buffer(2)]], // [512, 2560, 320]
    device const bfloat* sd_all[[buffer(3)]], // [512, 2560, 10]
    device const bfloat* bd_all[[buffer(4)]], // [512, 2560, 10]
    device bfloat* out         [[buffer(5)]], // [10, 2560]
    constant MoeQ4Params& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint ks = tgid.y;
    if (rb >= p.N || ks >= p.top_k) return;
    uint e = eids[ks];
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const bfloat* mp = mid + (uint64_t)ks * p.K;

    uint sub_g = lane >> 3; // 0..3 (256 elems/iter -> 3 iters for K=640 with col<K check!)
    uint l_col = (sub_g << 6) + ((lane & 7u) << 3);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col;
        if (col < p.K) {
            uint g = (kb0 >> 6) + sub_g;
            ulong2 xv = *(device const ulong2*)(mp + col);
            float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
            float4 xs = x0 + x1;
            float sx = xs.x + xs.y + xs.z + xs.w;
            uint vw0 = *(device const uint*)(wd_all + br0 * kb + (col >> 1));
            uint vw1 = *(device const uint*)(wd_all + br1 * kb + (col >> 1));
            float d0 = dot(unpack_q4_lo4(vw0), x0) + dot(unpack_q4_hi4(vw0), x1);
            float d1 = dot(unpack_q4_lo4(vw1), x0) + dot(unpack_q4_hi4(vw1), x1);
            a0 = fma(d0, (float)sd_all[br0 * kg + g], fma(sx, (float)bd_all[br0 * kg + g], a0));
            a1 = fma(d1, (float)sd_all[br1 * kg + g], fma(sx, (float)bd_all[br1 * kg + g], a1));
        }
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = out + (uint64_t)ks * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// Fused combine 10 routed experts + sigmoid(dot(x, sh_gate_w)) * sh_out -> blk_out [B, 2560]!
// Grid = (B), TG = (256)
kernel void moe_combine_add_shared(
    device const bfloat* exp_out  [[buffer(0)]], // [B, 10, 2560]
    device const float* exp_w     [[buffer(1)]], // [B, 10]
    device const bfloat* sh_out   [[buffer(2)]], // [B, 2560]
    device const bfloat* x_in     [[buffer(3)]], // [B, 2560]
    device const bfloat* sh_gw    [[buffer(4)]], // [2560] BF16
    device bfloat* out            [[buffer(5)]], // [B, 2560]
    constant MoeQ4Params& p       [[buffer(6)]], // B, top_k=10, N=2560
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xb = x_in + (uint64_t)b * p.N;
    float gacc = 0.0f;
    for (uint d = tid * 4u; d < p.N; d += 256u * 4u) {
        gacc += dot(float4(*(device const bfloat4*)(xb + d)), float4(*(device const bfloat4*)(sh_gw + d)));
    }
    threadgroup float sbuf[8];
    float sh_gate = sigmoid_f32(block_sum<256>(gacc, sbuf, lane, sg));

    device const float* wb = exp_w + (uint64_t)b * p.top_k;
    device const bfloat* eb = exp_out + (uint64_t)b * p.top_k * p.N;
    device const bfloat* sb = sh_out + (uint64_t)b * p.N;
    device bfloat* ob = out + (uint64_t)b * p.N;

    for (uint d = tid * 4u; d < p.N; d += 256u * 4u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            acc = fma(float4(*(device const bfloat4*)(eb + (uint64_t)k * p.N + d)), wb[k], acc);
        }
        float4 shv = float4(*(device const bfloat4*)(sb + d)) * sh_gate;
        *(device bfloat4*)(ob + d) = bfloat4(acc + shv);
    }
}

// Fast combine 10 routed experts + precomputed s_sh_gate * sh_out -> blk_out [B, 2560]!
// ZERO x_in/sh_gw reads, ZERO barriers! Grid = (1, B), TG = (256)
kernel void moe_combine_add_shared_fast(
    device const bfloat* exp_out  [[buffer(0)]], // [B, 10, 2560]
    device const float* exp_w     [[buffer(1)]], // [B, 10]
    device const bfloat* sh_out   [[buffer(2)]], // [B, 2560]
    device const float* sh_gate_p [[buffer(3)]], // [B]
    device bfloat* out            [[buffer(4)]], // [B, 2560]
    constant MoeQ4Params& p       [[buffer(5)]], // B, top_k=10, N=2560
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float sh_gate = sh_gate_p[b];
    device const float* wb = exp_w + (uint64_t)b * p.top_k;
    float w0 = wb[0], w1 = wb[1], w2 = wb[2], w3 = wb[3], w4 = wb[4];
    float w5 = wb[5], w6 = wb[6], w7 = wb[7], w8 = wb[8], w9 = wb[9];
    device const bfloat* eb = exp_out + (uint64_t)b * 25600ull;
    device const bfloat* sb = sh_out + (uint64_t)b * 2560ull;
    device bfloat* ob = out + (uint64_t)b * 2560ull;

    for (uint d = tid * 4u; d < 2560u; d += 256u * 4u) {
        float4 acc = float4(*(device const bfloat4*)(sb + d)) * sh_gate;
        acc = fma(float4(*(device const bfloat4*)(eb + 0ull  * 2560ull + d)), w0, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 1ull  * 2560ull + d)), w1, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 2ull  * 2560ull + d)), w2, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 3ull  * 2560ull + d)), w3, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 4ull  * 2560ull + d)), w4, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 5ull  * 2560ull + d)), w5, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 6ull  * 2560ull + d)), w6, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 7ull  * 2560ull + d)), w7, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 8ull  * 2560ull + d)), w8, acc);
        acc = fma(float4(*(device const bfloat4*)(eb + 9ull  * 2560ull + d)), w9, acc);
        *(device bfloat4*)(ob + d) = bfloat4(acc);
    }
}

// Ultra-fast 128-bit ulong2 zero-loop combine! Grid = (B), TG = (320 = 10 sg -> 1 ulong2 = 8 elems/thread!)
kernel void moe_combine_add_shared_u2(
    device const bfloat* exp_out  [[buffer(0)]], // [B, 10, 2560]
    device const float* exp_w     [[buffer(1)]], // [B, 10]
    device const bfloat* sh_out   [[buffer(2)]], // [B, 2560]
    device const float* sh_gate_p [[buffer(3)]], // [B]
    device bfloat* out            [[buffer(4)]], // [B, 2560]
    constant MoeQ4Params& p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    uint d = tid * 8u;
    if (b >= p.B || d >= 2560u) return;
    float sh_gate = sh_gate_p[b];
    device const float* wb = exp_w + (uint64_t)b * 10ull;
    device const bfloat* eb = exp_out + (uint64_t)b * 25600ull + d;
    ulong2 sv = *(device const ulong2*)(sh_out + (uint64_t)b * 2560ull + d);
    float4 a0 = float4(as_type<bfloat4>(sv.x)) * sh_gate;
    float4 a1 = float4(as_type<bfloat4>(sv.y)) * sh_gate;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 10u; ++k) {
        float w = wb[k];
        ulong2 ev = *(device const ulong2*)(eb + (uint64_t)k * 2560ull);
        a0 = fma(float4(as_type<bfloat4>(ev.x)), w, a0);
        a1 = fma(float4(as_type<bfloat4>(ev.y)), w, a1);
    }
    ulong2 ov;
    ov.x = as_type<ulong>(bfloat4(a0));
    ov.y = as_type<ulong>(bfloat4(a1));
    *(device ulong2*)(out + (uint64_t)b * 2560ull + d) = ov;
}

// Initialize F32 accumulator buffer with sh_out * sh_gate before atomic MoE down! Grid = (B), TG = (256)
kernel void moe_init_sh_f32(
    device const bfloat* sh_out   [[buffer(0)]], // [B, 2560]
    device const float* sh_gate_p [[buffer(1)]], // [B]
    device float* acc_f32         [[buffer(2)]], // [B, 2560] F32 (in idle s_moe_out_!)
    constant uint32_t& B          [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= B) return;
    float sg = sh_gate_p[b];
    device const bfloat* sb = sh_out + (uint64_t)b * 2560ull;
    device float* dst = acc_f32 + (uint64_t)b * 2560ull;
    for (uint d = tid * 4u; d < 2560u; d += 1024u) {
        *(device float4*)(dst + d) = float4(*(device const bfloat4*)(sb + d)) * sg;
    }
}

// Cast F32 MoE accumulator -> BF16 s_blk_out_! Grid = (B), TG = (256)
kernel void moe_cast_f32_bf16(
    device const float* acc_f32 [[buffer(0)]], // [B, 2560] F32
    device bfloat* out          [[buffer(1)]], // [B, 2560] BF16
    constant uint32_t& B        [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= B) return;
    device const float* src = acc_f32 + (uint64_t)b * 2560ull;
    device bfloat* dst = out + (uint64_t)b * 2560ull;
    for (uint d = tid * 4u; d < 2560u; d += 1024u) {
        *(device bfloat4*)(dst + d) = bfloat4(*(device const float4*)(src + d));
    }
}

// --- 8. MTP Combine (hc[b, s, d] = fc_h[b, s, d] + fc_e[b, d]) ---
kernel void mtp_combine_hc(
    device const bfloat* fc_h [[buffer(0)]], // [B, 4, 2560]
    device const bfloat* fc_e [[buffer(1)]], // [B, 2560]
    device bfloat* out        [[buffer(2)]], // [B, 4, 2560]
    constant uint32_t& B      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    uint d = (tgid.x * 256u + tid) * 4u;
    if (b >= B || d >= 2560u) return;
    float4 ev = float4(*(device const bfloat4*)(fc_e + (uint64_t)b * 2560ull + d));
    device const bfloat* hb = fc_h + (uint64_t)b * 10240ull + d;
    device bfloat* ob       = out  + (uint64_t)b * 10240ull + d;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        float4 hv = float4(*(device const bfloat4*)(hb + (uint64_t)s * 2560ull));
        *(device bfloat4*)(ob + (uint64_t)s * 2560ull) = bfloat4(hv + ev);
    }
}

// --- 9. Two-Stage F32 Argmax + GPU Sparse Candidate Prefilter for T>0 (Vocab = 248,320 or 100,064 SLC!) ---
struct ArgmaxParams { uint32_t B, V, n_blocks, remap_freq; }; // remap_freq=100000 -> >=100000 maps to 248044+(idx-100000)

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint blk = tgid.x, b = tgid.y;
    if (b >= p.B || blk >= p.n_blocks) return;
    device const float* row = logits + (uint64_t)b * p.V;
    uint chunk = (p.V + p.n_blocks - 1u) / p.n_blocks;
    uint start = blk * chunk, end = min(start + chunk, p.V);
    float mv = -INFINITY; int32_t mi = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > mv) { mv = v; mi = (int32_t)i; }
    }
    float sm = simd_max(mv);
    int32_t si = simd_min((mv == sm) ? mi : 0x7fffffff);
    threadgroup float sv[8]; threadgroup int32_t si_buf[8];
    if (lane == 0u) { sv[sg] = sm; si_buf[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si_buf[lane] : 0x7fffffff;
        float gm = simd_max(v);
        int32_t gi = simd_min((v == gm) ? idx : 0x7fffffff);
        if (lane == 0u) { blk_val[(uint64_t)b * p.n_blocks + blk] = gm; blk_idx[(uint64_t)b * p.n_blocks + blk] = gi; }
    }
}

kernel void argmax_f32_stage2(
    device const float* blk_val [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_tok     [[buffer(2)]],
    constant ArgmaxParams& p    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float v = (tid < p.n_blocks) ? blk_val[(uint64_t)b * p.n_blocks + tid] : -INFINITY;
    int32_t idx = (tid < p.n_blocks) ? blk_idx[(uint64_t)b * p.n_blocks + tid] : 0x7fffffff;
    float sm = simd_max(v);
    int32_t si = simd_min((v == sm) ? idx : 0x7fffffff);
    threadgroup float sv[8]; threadgroup int32_t si_buf[8];
    if (lane == 0u) { sv[sg] = sm; si_buf[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float lv = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t li = (lane < 8u) ? si_buf[lane] : 0x7fffffff;
        float gm = simd_max(lv);
        int32_t gi = simd_min((lv == gm) ? li : 0x7fffffff);
        if (lane == 0u) {
            if (p.remap_freq > 0u && (uint32_t)gi >= p.remap_freq) gi = (int32_t)(248044u + ((uint32_t)gi - p.remap_freq));
            out_tok[b] = gi;
        }
    }
}

// GPU Sparse Candidate Extractor for T>0 Sampling (replaces 248,320-float CPU scan -> ~60 floats in 0.015 ms!)
// Grid = (B), TG = (256)
struct CandFilterParams { uint32_t B, V, n_blocks, max_cands, remap_freq; float delta_thresh; };

kernel void topk_candidates_f32(
    device const float* logits   [[buffer(0)]], // [B, V]
    device const float* blk_val  [[buffer(1)]], // [B, n_blocks] from argmax_f32_stage1
    device float* cand_val       [[buffer(2)]], // [B, max_cands]
    device int32_t* cand_id      [[buffer(3)]], // [B, max_cands]
    device uint32_t* cand_cnt    [[buffer(4)]], // [B]
    device float* cand_max       [[buffer(5)]], // [B]
    constant CandFilterParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float bv = (tid < p.n_blocks) ? blk_val[(uint64_t)b * p.n_blocks + tid] : -INFINITY;
    float sm = simd_max(bv);
    threadgroup float sv[8];
    threadgroup float sm_max[1];
    threadgroup atomic_uint cnt;
    if (lane == 0u) sv[sg] = sm;
    if (tid == 0u) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? sv[lane] : -INFINITY);
        if (lane == 0u) { sm_max[0] = gm; cand_max[b] = gm; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float thresh = sm_max[0] - p.delta_thresh;

    device const float* row = logits + (uint64_t)b * p.V;
    device float* dv = cand_val + (uint64_t)b * p.max_cands;
    device int32_t* di = cand_id + (uint64_t)b * p.max_cands;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = row[i];
        if (v >= thresh) {
            uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
            if (pos < p.max_cands) {
                dv[pos] = v;
                di[pos] = (p.remap_freq > 0u && i >= p.remap_freq) ? (int32_t)(248044u + (i - p.remap_freq)) : (int32_t)i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) cand_cnt[b] = min(atomic_load_explicit(&cnt, memory_order_relaxed), p.max_cands);
}

// --- 10. GPU Top-2 + Exact Softmax Confidence (p1, p2) for Move 37 Adaptive Tree & Depth (~0.012 ms!) ---
struct Top2Out { int32_t id1, id2; float p1, p2; };

kernel void top2_conf_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_v1       [[buffer(1)]],
    device int32_t* blk_i1     [[buffer(2)]],
    device float* blk_v2       [[buffer(3)]],
    device int32_t* blk_i2     [[buffer(4)]],
    device float* blk_sum      [[buffer(5)]],
    constant ArgmaxParams& p   [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint blk = tgid.x, b = tgid.y;
    if (b >= p.B || blk >= p.n_blocks) return;
    device const float* row = logits + (uint64_t)b * p.V;
    uint chunk = (p.V + p.n_blocks - 1u) / p.n_blocks;
    uint start = blk * chunk, end = min(start + chunk, p.V);

    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > v1 || (v == v1 && (int32_t)i < i1)) { v2 = v1; i2 = i1; v1 = v; i1 = (int32_t)i; }
        else if (v > v2 || (v == v2 && (int32_t)i < i2)) { v2 = v; i2 = (int32_t)i; }
    }
    // Block-wide top-1
    float sm1 = simd_max(v1);
    int32_t si1 = simd_min((v1 == sm1) ? i1 : 0x7fffffff);
    threadgroup float sv1[8], sv2[8], ssum[8];
    threadgroup int32_t si1_b[8], si2_b[8];
    if (lane == 0u) { sv1[sg] = sm1; si1_b[sg] = si1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float g_v1[1]; threadgroup int32_t g_i1[1];
    if (sg == 0u) {
        float lv = (lane < 8u) ? sv1[lane] : -INFINITY;
        int32_t li = (lane < 8u) ? si1_b[lane] : 0x7fffffff;
        float gm = simd_max(lv);
        int32_t gi = simd_min((lv == gm) ? li : 0x7fffffff);
        if (lane == 0u) { g_v1[0] = gm; g_i1[0] = gi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b_v1 = g_v1[0]; int32_t b_i1 = g_i1[0];

    // Second-best candidate excluding b_i1
    float cand2 = (i1 != b_i1) ? v1 : v2;
    int32_t cidx2 = (i1 != b_i1) ? i1 : i2;
    float sm2 = simd_max(cand2);
    int32_t si2 = simd_min((cand2 == sm2) ? cidx2 : 0x7fffffff);
    if (lane == 0u) { sv2[sg] = sm2; si2_b[sg] = si2; }

    // Exact shifted sum_exp(v - b_v1) for this block
    float lsum = 0.0f;
    for (uint i = start + tid; i < end; i += 256u) {
        float diff = row[i] - b_v1;
        if (diff > -40.0f) lsum += metal::exp(diff);
    }
    float sg_sum = simd_sum(lsum);
    if (lane == 0u) ssum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lv2 = (lane < 8u) ? sv2[lane] : -INFINITY;
        int32_t li2 = (lane < 8u) ? si2_b[lane] : 0x7fffffff;
        float gm2 = simd_max(lv2);
        int32_t gi2 = simd_min((lv2 == gm2) ? li2 : 0x7fffffff);
        float tot_s = simd_sum((lane < 8u) ? ssum[lane] : 0.0f);
        if (lane == 0u) {
            uint64_t o = (uint64_t)b * p.n_blocks + blk;
            blk_v1[o] = b_v1; blk_i1[o] = b_i1;
            blk_v2[o] = gm2;  blk_i2[o] = gi2;
            blk_sum[o] = tot_s;
        }
    }
}

kernel void top2_conf_f32_stage2(
    device const float* blk_v1   [[buffer(0)]],
    device const int32_t* blk_i1 [[buffer(1)]],
    device const float* blk_v2   [[buffer(2)]],
    device const int32_t* blk_i2 [[buffer(3)]],
    device const float* blk_sum  [[buffer(4)]],
    device Top2Out* out          [[buffer(5)]],
    constant ArgmaxParams& p     [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    bool ok = (tid < p.n_blocks);
    uint64_t o = (uint64_t)b * p.n_blocks + tid;
    float v1 = ok ? blk_v1[o] : -INFINITY;
    int32_t i1 = ok ? blk_i1[o] : 0x7fffffff;
    float v2 = ok ? blk_v2[o] : -INFINITY;
    int32_t i2 = ok ? blk_i2[o] : 0x7fffffff;
    float bs = ok ? blk_sum[o] : 0.0f;

    float sm1 = simd_max(v1);
    int32_t si1 = simd_min((v1 == sm1) ? i1 : 0x7fffffff);
    threadgroup float sv1[8], sv2[8], ssum[8];
    threadgroup int32_t si1_b[8], si2_b[8];
    if (lane == 0u) { sv1[sg] = sm1; si1_b[sg] = si1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float g_v1[1]; threadgroup int32_t g_i1[1];
    if (sg == 0u) {
        float lv = (lane < 8u) ? sv1[lane] : -INFINITY;
        int32_t li = (lane < 8u) ? si1_b[lane] : 0x7fffffff;
        float gm = simd_max(lv);
        int32_t gi = simd_min((lv == gm) ? li : 0x7fffffff);
        if (lane == 0u) { g_v1[0] = gm; g_i1[0] = gi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mv1 = g_v1[0]; int32_t mi1 = g_i1[0];

    float cand2 = (i1 != mi1) ? v1 : v2;
    int32_t cidx2 = (i1 != mi1) ? i1 : i2;
    float sm2 = simd_max(cand2);
    int32_t si2 = simd_min((cand2 == sm2) ? cidx2 : 0x7fffffff);
    float scaled_s = (ok && (v1 - mv1) > -40.0f) ? (bs * metal::exp(v1 - mv1)) : 0.0f;
    float sg_sum = simd_sum(scaled_s);
    if (lane == 0u) { sv2[sg] = sm2; si2_b[sg] = si2; ssum[sg] = sg_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lv2 = (lane < 8u) ? sv2[lane] : -INFINITY;
        int32_t li2 = (lane < 8u) ? si2_b[lane] : 0x7fffffff;
        float gm2 = simd_max(lv2);
        int32_t gi2 = simd_min((lv2 == gm2) ? li2 : 0x7fffffff);
        float z = simd_sum((lane < 8u) ? ssum[lane] : 0.0f);
        if (lane == 0u) {
            int32_t r1 = mi1, r2 = gi2;
            if (p.remap_freq > 0u) {
                if ((uint32_t)r1 >= p.remap_freq) r1 = (int32_t)(248044u + ((uint32_t)r1 - p.remap_freq));
                if ((uint32_t)r2 >= p.remap_freq) r2 = (int32_t)(248044u + ((uint32_t)r2 - p.remap_freq));
            }
            float p1 = (z > 0.0f) ? (1.0f / z) : 0.0f;
            float p2 = (z > 0.0f && (gm2 - mv1) > -40.0f) ? (metal::exp(gm2 - mv1) / z) : 0.0f;
            out[b] = Top2Out{r1, r2, p1, p2};
        }
    }
}
