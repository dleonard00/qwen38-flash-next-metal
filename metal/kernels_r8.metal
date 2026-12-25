// ============================================================================
// Move 37 Round 8 Kernels for Qwen3.8-Flash-Next (Apple M5 Ultra 80C, Metal 4.1)
//   1. qsa_kv_only_rope_write          — 8.38x smaller MTP KV prefill GEMM (N=1664 vs 13952) + 10x fewer TGs!
//   2. gdn_conv_delta_fused_ragged_3d  — Single-dispatch 3D Ragged fused conv+delta for c2..c64 decode (36 vs 4608 dispatches/step!)
//   3. gdn_conv1d_silu_ragged_3d       — Single-dispatch 3D Ragged conv1d for c2..c64 cold prefill!
//   4. gdn_delta_prefill_ragged_3d     — Single-dispatch 3D Ragged tiled delta for c2..c64 cold prefill (0 serial barriers!)
//   5. qsa_qkv_rope_write_ragged_3d    — Single-dispatch 3D Ragged QSA prep for c2..c64!
//   6. qsa_idx_compress_ragged_3d      — Single-dispatch 3D Ragged QSA indexer compress for c2..c64!
//   7. qsa_sdpa_dense_ragged_3d        — Single-dispatch 3D Ragged dense QSA SDPA for c2..c64 decode!
// ============================================================================

struct QsaKvOnlyPrepParams {
    uint32_t B, start_pos, stride;
    int32_t  rope_pos_offset;
    float    eps, rope_theta;
};

// M37-P5: KV+idx_k ONLY prep for encode_mtp_kv_prefill (reads N=1664 slice [K:0..512, V:512..1024, idx_q:1024..1536, idx_k:1536..1664])
// Grid = (3, B), TG = (128): item=0,1 -> K/V heads 0..1; item=2 -> idx_k!
kernel void qsa_kv_only_rope_write(
    device const bfloat* kv_fused [[buffer(0)]], // [B, 1664]
    device const bfloat* k_nw     [[buffer(1)]], // [256]
    device bfloat* k_cache        [[buffer(2)]], // [max_ctx, 512]
    device bfloat* v_cache        [[buffer(3)]], // [max_ctx, 512]
    device bfloat* idx_k_raw      [[buffer(4)]], // [max_ctx, 128]
    constant QsaKvOnlyPrepParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint item = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint kv_pos = p.start_pos + b;
    uint rope_pos = (uint)max(0, (int)kv_pos + p.rope_pos_offset);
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
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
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

// ============================================================================
// M37-C1/C2: Zero-Blit 3D Ragged Single-Dispatch GDN for c2..c64!
// ============================================================================

struct RaggedGdnSlot {
    device bfloat* conv_ring;
    device float*  state_ring;
    uint32_t row_off;
    uint32_t n_tok;
    uint32_t cur_slot;
    uint32_t ring_slots;
};

struct RaggedGdnParams {
    uint32_t n_slots, NK, NV, DK, DV, in_stride, ab_off, D;
    float    q_scale;
};

// Fused Conv1d(k=4)+SiLU + Delta Recurrence across ALL `n_slots` concurrently!
// Always reads cur_slot and writes (cur_slot + 1 + t) % ring_slots -> 100% RACE-FREE for BOTH AR (B=1) and Verify (B<=4)!
// Grid = (DV/4 = 32, NV = 48, n_slots), TG = (128 = 4 sg, 1 dv row/sg)
kernel void gdn_conv_delta_fused_ragged_3d(
    device const bfloat* fused_in       [[buffer(0)]], // [B_tot, 16480]
    device const bfloat* cw             [[buffer(1)]], // [10240, 4]
    device const bfloat* A_log          [[buffer(2)]], // [48]
    device const bfloat* dt_bias        [[buffer(3)]], // [48]
    device bfloat* Y_out                [[buffer(4)]], // [B_tot, 48, 128]
    constant RaggedGdnSlot* slots       [[buffer(5)]], // [n_slots]
    constant RaggedGdnParams& p         [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint dv = tgid.x * 4u + sg;
    uint vh = tgid.y;
    uint si = tgid.z;
    if (dv >= p.DV || vh >= p.NV || si >= p.n_slots) return;

    RaggedGdnSlot sd = slots[si];
    if (sd.n_tok == 0u) return;

    uint kh = vh / (p.NV / p.NK);
    bool is_qk_owner = (vh == kh * (p.NV / p.NK)) && (dv == 0u);

    uint dk0 = lane * 4u;
    uint q_ch = kh * 128u + dk0;
    uint k_ch = 2048u + q_ch;
    uint v_ch = 4096u + vh * 128u + dv;

    uint64_t conv_slot_elems = 3ull * 10240ull;
    device bfloat* conv_ring = sd.conv_ring;
    device const bfloat* cs_in = conv_ring + (uint64_t)sd.cur_slot * conv_slot_elems;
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
    device float* st_ring = sd.state_ring;
    float4 st = *(device const float4*)(st_ring + (uint64_t)sd.cur_slot * slot_elems + st_off);

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    device const bfloat* fused_base = fused_in + (uint64_t)sd.row_off * p.in_stride;
    device bfloat* y_base = Y_out + (uint64_t)sd.row_off * 6144ull;

    for (uint t = 0u; t < sd.n_tok; ++t) {
        device const bfloat* row = fused_base + (uint64_t)t * p.in_stride;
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
        if (lane == 0u) y_base[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv] = (bfloat)out;

        uint dst_slot = (sd.cur_slot + 1u + t) % sd.ring_slots;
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

// 3D Ragged Conv1d+SiLU for multi-slot cold prefill (`!do_snap`, updates `conv_ring[cur_slot]` in-place!)
// Grid = (10240 / 64 = 160, 1, n_slots), TG = (64)
kernel void gdn_conv1d_silu_ragged_3d(
    device const bfloat* qkv_in     [[buffer(0)]], // [B_tot, 16480]
    device bfloat* qkv_out          [[buffer(1)]], // [B_tot, 10240]
    device const bfloat* cw         [[buffer(2)]], // [10240, 4]
    constant RaggedGdnSlot* slots   [[buffer(3)]],
    constant RaggedGdnParams& p     [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x * 64u + tid;
    uint si = tgid.z;
    if (ch >= p.D || si >= p.n_slots) return;
    RaggedGdnSlot sd = slots[si];
    if (sd.n_tok == 0u) return;

    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_cur = sd.conv_ring + (uint64_t)sd.cur_slot * slot_elems;
    float s0 = (float)st_cur[0u * p.D + ch];
    float s1 = (float)st_cur[1u * p.D + ch];
    float s2 = (float)st_cur[2u * p.D + ch];

    device const bfloat* in_base  = qkv_in  + (uint64_t)sd.row_off * p.in_stride;
    device bfloat*       out_base = qkv_out + (uint64_t)sd.row_off * p.D;
    for (uint t = 0u; t < sd.n_tok; ++t) {
        float x = (float)in_base[(uint64_t)t * p.in_stride + ch];
        float c = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out_base[(uint64_t)t * p.D + ch] = (bfloat)silu_f32(c);
        s0 = s1; s1 = s2; s2 = x;
    }
    st_cur[0u * p.D + ch] = (bfloat)s0;
    st_cur[1u * p.D + ch] = (bfloat)s1;
    st_cur[2u * p.D + ch] = (bfloat)s2;
}

// 3D Ragged Tiled Delta Prefill for multi-slot cold prefill (`!do_snap`, updates `state_ring[cur_slot]` in-place!)
// Eliminates ALL 1,152..2,304 serial barriers across c4..c64 prefill_batch_cold!
// Grid = (DV/16 = 8, NV = 48, n_slots), TG = (128 = 4 sg, 4 dv rows/sg)
kernel void gdn_delta_prefill_ragged_3d(
    device const bfloat* qkv_conv   [[buffer(0)]], // [B_tot, 10240]
    device const bfloat* fused_in   [[buffer(1)]], // [B_tot, 16480]
    device const bfloat* A_log      [[buffer(2)]], // [48]
    device const bfloat* dt_bias    [[buffer(3)]], // [48]
    device bfloat* Y_out            [[buffer(4)]], // [B_tot, 48, 128]
    constant RaggedGdnSlot* slots   [[buffer(5)]],
    constant RaggedGdnParams& p     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint dv_base = tgid.x * 16u;
    uint vh = tgid.y;
    uint si = tgid.z;
    if (dv_base >= p.DV || vh >= p.NV || si >= p.n_slots) return;
    RaggedGdnSlot sd = slots[si];
    if (sd.n_tok == 0u) return;

    uint kh = vh / (p.NV / p.NK);
    uint dv0 = dv_base + sg * 4u;
    uint dk0 = lane * 4u;
    uint64_t slot_elems = (uint64_t)p.NV * p.DV * p.DK;
    uint64_t off0 = (uint64_t)sd.cur_slot * slot_elems + ((uint64_t)vh * p.DV + dv0) * p.DK + dk0;
    device float* st_ring = sd.state_ring;
    float4 st0 = *(device const float4*)(st_ring + off0 + 0ull * p.DK);
    float4 st1 = *(device const float4*)(st_ring + off0 + 1ull * p.DK);
    float4 st2 = *(device const float4*)(st_ring + off0 + 2ull * p.DK);
    float4 st3 = *(device const float4*)(st_ring + off0 + 3ull * p.DK);

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    device const bfloat* conv_base  = qkv_conv + (uint64_t)sd.row_off * 10240ull;
    device const bfloat* fused_base = fused_in + (uint64_t)sd.row_off * p.in_stride;
    device bfloat*       y_base     = Y_out    + (uint64_t)sd.row_off * 6144ull;

    threadgroup float  smQ[8][128];
    threadgroup float  smK[8][128];
    threadgroup float  smDecay[8];
    threadgroup float  smBeta[8];
    threadgroup bfloat smV[8][16];

    for (uint t0 = 0u; t0 < sd.n_tok; t0 += 8u) {
        uint tn = min(8u, sd.n_tok - t0);
        for (uint lt = sg; lt < tn; lt += 4u) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = conv_base + (uint64_t)t * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            *(threadgroup float4*)(&smK[lt][dk0]) = kv;

            float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup float4*)(&smQ[lt][dk0]) = qv;

            if (lane < 16u) smV[lt][lane] = qkv_t[4096ull + (uint64_t)vh * 128ull + dv_base + lane];
            if (lane == 0u) {
                device const bfloat* ab_t = fused_base + (uint64_t)t * p.in_stride + p.ab_off;
                float g = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
                smDecay[lt] = metal::exp(g);
                smBeta[lt]  = sigmoid_f32((float)ab_t[p.NV + vh]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lt = 0u; lt < tn; ++lt) {
            float dec  = smDecay[lt];
            float beta = smBeta[lt];
            float4 kv = *(threadgroup const float4*)(&smK[lt][dk0]);
            float4 qv = *(threadgroup const float4*)(&smQ[lt][dk0]);
            uint vs = sg * 4u;
            float v0 = (float)smV[lt][vs + 0u], v1 = (float)smV[lt][vs + 1u];
            float v2 = (float)smV[lt][vs + 2u], v3 = (float)smV[lt][vs + 3u];

            st0 *= dec; st1 *= dec; st2 *= dec; st3 *= dec;
            float d0 = (v0 - simd_sum(dot(st0, kv))) * beta;
            float d1 = (v1 - simd_sum(dot(st1, kv))) * beta;
            float d2 = (v2 - simd_sum(dot(st2, kv))) * beta;
            float d3 = (v3 - simd_sum(dot(st3, kv))) * beta;
            st0 = fma(kv, d0, st0); st1 = fma(kv, d1, st1);
            st2 = fma(kv, d2, st2); st3 = fma(kv, d3, st3);

            float o0 = simd_sum(dot(st0, qv));
            float o1 = simd_sum(dot(st1, qv));
            float o2 = simd_sum(dot(st2, qv));
            float o3 = simd_sum(dot(st3, qv));
            if (lane == 0u) {
                uint64_t yoff = (uint64_t)(t0 + lt) * 6144ull + (uint64_t)vh * 128ull + dv0;
                *(device bfloat4*)(y_base + yoff) = bfloat4(float4(o0, o1, o2, o3));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device float4*)(st_ring + off0 + 0ull * p.DK) = st0;
    *(device float4*)(st_ring + off0 + 1ull * p.DK) = st1;
    *(device float4*)(st_ring + off0 + 2ull * p.DK) = st2;
    *(device float4*)(st_ring + off0 + 3ull * p.DK) = st3;
}

// ============================================================================
// M37-C3: Zero-Blit 3D Ragged Single-Dispatch QSA for c2..c64!
// ============================================================================

struct RaggedQsaSlot {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* idx_k_raw;
    device bfloat* idx_k_comp;
    uint32_t row_off;
    uint32_t n_tok;
    uint32_t start_pos;
    uint32_t g_start;
    uint32_t g_count;
    int32_t  rope_pos_offset;
};

struct RaggedQsaParams {
    uint32_t n_slots, fused_stride;
    float    eps, rope_theta, scale;
};

// Grid = (31, max_n_tok, n_slots), TG = (128)
kernel void qsa_qkv_rope_write_ragged_3d(
    device bfloat* fused            [[buffer(0)]], // [B_tot, 13952]
    device const bfloat* q_nw       [[buffer(1)]], // [256]
    device const bfloat* k_nw       [[buffer(2)]], // [256]
    device const bfloat* iq_nw      [[buffer(3)]], // [128]
    constant RaggedQsaSlot* slots   [[buffer(4)]],
    constant RaggedQsaParams& p     [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint item = tgid.x, b = tgid.y, si = tgid.z;
    if (si >= p.n_slots) return;
    RaggedQsaSlot sd = slots[si];
    if (b >= sd.n_tok) return;

    uint kv_pos = sd.start_pos + b;
    uint rope_pos = (uint)max(0, (int)kv_pos + sd.rope_pos_offset);
    device bfloat* row = fused + (uint64_t)(sd.row_off + b) * p.fused_stride;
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
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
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
        device bfloat* kd = sd.k_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
        device bfloat* vd = sd.v_cache + (uint64_t)kv_pos * 512ull + (uint64_t)kh * 256ull;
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
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            kd[tid]       = (bfloat)lo;
            kd[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            kd[tid] = (bfloat)n0;
        }
        kd[tid + 128u] = (bfloat)n1;
    } else if (item < 30u) {
        uint ih = item - 26u;
        device bfloat* iqh = row + 13312ull + (uint64_t)ih * 128ull;
        float v = (float)iqh[tid];
        float inv = rsqrt(block_sum<128>(v * v, sbuf, lane, sg) / 128.0f + p.eps);
        float nv = (float)(bfloat)(v * inv * (float)iq_nw[tid]);
        threadgroup float sm64[64];
        if (tid < 64u) sm64[tid] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float lo = sm64[tid], hi = sm64[tid + 32u];
            apply_rope_64_pair(lo, hi, rope_pos, tid, p.rope_theta);
            iqh[tid]       = (bfloat)lo;
            iqh[tid + 32u] = (bfloat)hi;
        } else if (tid >= 64u) {
            iqh[tid] = (bfloat)nv;
        }
    } else {
        sd.idx_k_raw[(uint64_t)kv_pos * 128ull + tid] = row[13824ull + tid];
    }
}

// Grid = (max_g_count, 1, n_slots), TG = (128)
kernel void qsa_idx_compress_ragged_3d(
    device const bfloat* ik_nw      [[buffer(0)]], // [128]
    constant RaggedQsaSlot* slots   [[buffer(1)]],
    constant RaggedQsaParams& p     [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint si = tgid.z;
    if (si >= p.n_slots) return;
    RaggedQsaSlot sd = slots[si];
    if (tgid.x >= sd.g_count) return;
    uint g = sd.g_start + tgid.x;
    uint t0 = g * 4u;
    uint t0_rope = (uint)max(0, (int)t0 + sd.rope_pos_offset);
    float m = 0.25f * (
        (float)sd.idx_k_raw[(uint64_t)(t0 + 0u) * 128ull + tid] +
        (float)sd.idx_k_raw[(uint64_t)(t0 + 1u) * 128ull + tid] +
        (float)sd.idx_k_raw[(uint64_t)(t0 + 2u) * 128ull + tid] +
        (float)sd.idx_k_raw[(uint64_t)(t0 + 3u) * 128ull + tid]
    );
    float mb = (float)(bfloat)m;
    threadgroup float sbuf[4];
    float inv = rsqrt(block_sum<128>(mb * mb, sbuf, lane, sg) / 128.0f + p.eps);
    float nv = (float)(bfloat)(mb * inv * (float)ik_nw[tid]);
    threadgroup float sm64[64];
    if (tid < 64u) sm64[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* dst = sd.idx_k_comp + (uint64_t)g * 128ull;
    if (tid < 32u) {
        float lo = sm64[tid], hi = sm64[tid + 32u];
        apply_rope_64_pair(lo, hi, t0_rope, tid, p.rope_theta);
        dst[tid]       = (bfloat)lo;
        dst[tid + 32u] = (bfloat)hi;
    } else if (tid >= 64u) {
        dst[tid] = (bfloat)nv;
    }
}

// Grid = (24, max_n_tok, n_slots), TG = (128 = 4 sg)
kernel void qsa_sdpa_dense_ragged_3d(
    device const bfloat* fused      [[buffer(0)]], // [B_tot, 13952]
    device bfloat* out              [[buffer(1)]], // [B_tot, 24, 256]
    constant RaggedQsaSlot* slots   [[buffer(2)]],
    constant RaggedQsaParams& p     [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y, si = tgid.z;
    if (h >= 24u || si >= p.n_slots) return;
    RaggedQsaSlot sd = slots[si];
    if (b >= sd.n_tok) return;

    uint kh = h / 12u;
    uint n_kv = sd.start_pos + b + 1u;
    uint d0 = lane * 8u;
    device const bfloat* qh = fused + (uint64_t)(sd.row_off + b) * p.fused_stride + (uint64_t)h * 512ull;
    ulong2 qraw = *(device const ulong2*)(qh + d0);
    float4 q0 = float4(as_type<bfloat4>(qraw.x)) * p.scale;
    float4 q1 = float4(as_type<bfloat4>(qraw.y)) * p.scale;

    float m_i = -INFINITY, l_i = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);

    for (uint i = sg; i < n_kv; i += 4u) {
        uint64_t kv_off = (uint64_t)i * 512ull + (uint64_t)kh * 256ull + d0;
        ulong2 kraw = *(device const ulong2*)(sd.k_cache + kv_off);
        float score = simd_sum(dot(q0, float4(as_type<bfloat4>(kraw.x))) + dot(q1, float4(as_type<bfloat4>(kraw.y))));

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        float w = metal::exp(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;

        ulong2 vraw = *(device const ulong2*)(sd.v_cache + kv_off);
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
        ulong2 graw = *(device const ulong2*)(qh + 256u + d0);
        float4 g0 = float4(as_type<bfloat4>(graw.x)), g1 = float4(as_type<bfloat4>(graw.y));
        float4 sg0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        float4 sg1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat* dst = out + (uint64_t)(sd.row_off + b) * 6144ull + (uint64_t)h * 256ull + d0;
        *(device bfloat4*)(dst)      = bfloat4(o0 * inv * sg0);
        *(device bfloat4*)(dst + 4u) = bfloat4(o1 * inv * sg1);
    }
}
