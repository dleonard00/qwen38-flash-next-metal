// ============================================================================
// Move 37 Round 9 Kernels for Qwen3.8-Flash-Next (Apple M5 Ultra 80C, Metal 4.1)
//   1. gemm_q4_draft_head_nax_r9       — Zero-smX 4.35 KiB 4-SG BM=64 BN=32 BK=64 NAX Q4 Draft Head (reads 144 MB ONCE for B<=64!)
//   2. qsa_kv_only_rope_write_ragged_3d — Single-dispatch 3D Ragged KV+idx_k write for batched MTP refresh & zero-copy cold prime!
// ============================================================================

struct Q4HeadNaxR9Params {
    uint32_t M, N, K, flags;
};

inline short2 r9_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline half4 r9_unpack_q4_lo4_h(uint w) {
    ushort4 u = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}
inline half4 r9_unpack_q4_hi4_h(uint w) {
    ushort4 u = ushort4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

template <typename T>
inline void r9_load_a_dev(thread T& pa, device const bfloat* r0, device const bfloat* r1) {
    const bfloat4 a0 = *(device const bfloat4*)(r0);
    const bfloat4 a1 = *(device const bfloat4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void r9_load_b_tg(thread T& pb, threadgroup const bfloat* Ws, int stride, int koff, short2 home) {
    const int k0 = koff + home.x;
    const bfloat4 b0 = *(threadgroup const bfloat4*)(Ws + (home.y)      * stride + k0);
    const bfloat4 b1 = *(threadgroup const bfloat4*)(Ws + (home.y + 8)  * stride + k0);
    const bfloat4 b2 = *(threadgroup const bfloat4*)(Ws + (home.y + 16) * stride + k0);
    const bfloat4 b3 = *(threadgroup const bfloat4*)(Ws + (home.y + 24) * stride + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

// 1. Zero-smX 4.35 KiB 4-SG BM=64 BN=32 BK=64 NAX Q4 g=64 Draft Head
// Grid = (ceil(N/32), ceil(M/64), 1), TG = (128 = 4 sg)
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q4_draft_head_nax_r9(
    device const bfloat* A  [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device float* Y         [[buffer(4)]],
    constant Q4HeadNaxR9Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r9_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y, max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint)home.x;

    // 32 rows x 68 padded bfloats = 4,352 B -> 4-TG/core occupancy!
    threadgroup bfloat Ws[32 * 68];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const uint n_grp = p.K >> 6;
    const uint row_b = p.K >> 1;
    const uint rl  = tid >> 2;  // 0..31
    const uint chk = tid & 3u;  // 0..3 -> 16 cols each
    const uint gr  = min(n0 + rl, p.N - 1u);
    device const uchar*  w_row = W  + (uint64_t)gr * row_b + chk * 8u;
    device const bfloat* s_row = S  + (uint64_t)gr * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)gr * n_grp;
    threadgroup bfloat* ws_dst = Ws + rl * 68u + chk * 16u;

    for (uint g = 0u; g < n_grp; ++g) {
        const uint2 raw = *(device const uint2*)(w_row + (uint64_t)g * 32ull);
        const float sc = (float)s_row[g];
        const float bi = (float)b_row[g];
        *(threadgroup bfloat4*)(ws_dst + 0u)  = bfloat4(float4(r9_unpack_q4_lo4_h(raw.x)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 4u)  = bfloat4(float4(r9_unpack_q4_hi4_h(raw.x)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 8u)  = bfloat4(float4(r9_unpack_q4_lo4_h(raw.y)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 12u) = bfloat4(float4(r9_unpack_q4_hi4_h(raw.y)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            const uint kb = g << 6;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_a_dev(pa, ar0 + kb + (uint)kk, ar1 + kb + (uint)kk);
                r9_load_b_tg(pb, Ws, 68, kk, home);
                mma_op.run(pa, pb, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + tm + (uint)rr) * p.N;
                const float4 v0 = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
                const float4 v1 = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
                if (col0 < p.N) *(device float4*)(Y + row_off + col0) = v0;
                if (col1 < p.N) *(device float4*)(Y + row_off + col1) = v1;
            }
        }
    }
}

// 2. Single-Dispatch 3D Ragged KV+idx_k Write for Batched MTP KV Refresh & Zero-Copy Cold Prime!
// Grid = (3, max_n_tok, n_slots), TG = (128): item=0,1 -> K/V heads 0..1; item=2 -> idx_k!
kernel void qsa_kv_only_rope_write_ragged_3d(
    device const bfloat* kv_fused   [[buffer(0)]], // [M_tot, 1664]
    device const bfloat* k_nw       [[buffer(1)]], // [256]
    constant RaggedQsaSlot* slots   [[buffer(2)]],
    constant RaggedQsaParams& p     [[buffer(3)]],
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
    device const bfloat* row = kv_fused + (uint64_t)(sd.row_off + b) * p.fused_stride;
    threadgroup float sbuf[4];

    if (item < 2u) {
        uint kh = item;
        device const bfloat* ks = row + (uint64_t)kh * 256ull;
        device const bfloat* vs = row + 512ull + (uint64_t)kh * 256ull;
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
    } else if (item == 2u) {
        sd.idx_k_raw[(uint64_t)kv_pos * 128ull + tid] = row[1536ull + tid];
    }
}

// ============================================================================
// Wave 2/4 Prefill & Concurrency Breakthrough Kernels (Move 37 R9):
//   3. moe_q4_gu_dg_r9_m64_bk64       — 8.5 KiB 3-TG/core Direct-Gather Q4 MoE Gate+Up+SwiGLU (ZERO moe_gather!)
//   4. moe_q4_dn_at_r9_m64_bk64       — 9.0 KiB 3-TG/core Q4 MoE Down + Atomic F32 Combine
//   5. qsa_pack_q_dense_r9            — Pack dense Q [B,24,256] -> [2, ceil(B/2), 32, 256] into idle s_moe_out_
//   6. qsa_sdpa_dense_nax_4sg_bk128_16k — 16.000 KiB EXACT (2 TGs/core!) 4-SG BQ=32 BK=128 Direct-Device FlashPrefill
//   7. gemm_q8_nax_r9_m64_n64_bk64    — 9.0 KiB 3-TG/core 4-SG Explicit-NAX Software-Pipelined Q8 GEMM (Zero-smOut!)
//   8. moe_q4_hot_gu_nax16_r9         — 8.6 KiB 3-TG/core Zero-smA Split-K 4-SG NAX Hot-Bucket MoE Gate+Up+SwiGLU
//   9. moe_q4_hot_dn_nax16_r9         — 8.6 KiB 3-TG/core Zero-smA Split-K 4-SG NAX Hot-Bucket MoE Down
// ============================================================================

template <typename T>
inline void r9_load_b_tg_off(thread T& pb, threadgroup const bfloat* Ws, int stride, int row_off, int koff, short2 home) {
    const int k0 = koff + home.x;
    const bfloat4 b0 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y)      * stride + k0);
    const bfloat4 b1 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y + 8)  * stride + k0);
    const bfloat4 b2 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y + 16) * stride + k0);
    const bfloat4 b3 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y + 24) * stride + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

// 3. Direct-Gather 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32(x2 G+U) BK=64 Q4 MoE Gate+Up+SwiGLU!
// ZERO moe_gather_x_sorted (-61.1 ms @ 8K, -122 ms @ 16K!) + ZERO epilogue TGM/barrier!
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_q4_gu_dg_r9_m64_bk64(
    device const bfloat* X         [[buffer(0)]], // [B, 2560] unsorted direct!
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
    device const uchar* wg_all     [[buffer(4)]],
    device const bfloat* sg_all    [[buffer(5)]],
    device const bfloat* bg_all    [[buffer(6)]],
    device const uchar* wu_all     [[buffer(7)]],
    device const bfloat* su_all    [[buffer(8)]],
    device const bfloat* bu_all    [[buffer(9)]],
    device bfloat* mid             [[buffer(10)]], // [total_slots, 640] sorted
    constant MoeBucketParams& p    [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(64u, end - base);
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        uint tok_ids[3];
        for (uint i = 0u; i < cnt; ++i) tok_ids[i] = sorted_s[base + i] / p.top_k;
        const uint r0 = n0 + sg * 8u, r1 = min(r0 + 8u, p.N);
        const uint sub_g = lane >> 2, l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint r = r0; r < r1; ++r) {
            const uint64_t br = (uint64_t)e * p.N + r;
            float ag[3] = {0.0f, 0.0f, 0.0f}, au[3] = {0.0f, 0.0f, 0.0f};
            device const uchar* wg = wg_all + br * kb, *wu = wu_all + br * kb;
            device const bfloat* sg_p = sg_all + br * kg, *bg_p = bg_all + br * kg;
            device const bfloat* su_p = su_all + br * kg, *bu_p = bu_all + br * kg;
            for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
                const uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g;
                const uint2 vg = *(device const uint2*)(wg + (col >> 1));
                const uint2 vu = *(device const uint2*)(wu + (col >> 1));
                const float4 ge0 = unpack_q4_even(vg.x), go0 = unpack_q4_odd(vg.x), ge1 = unpack_q4_even(vg.y), go1 = unpack_q4_odd(vg.y);
                const float4 ue0 = unpack_q4_even(vu.x), uo0 = unpack_q4_odd(vu.x), ue1 = unpack_q4_even(vu.y), uo1 = unpack_q4_odd(vu.y);
                const float scg = (float)sg_p[g], big = (float)bg_p[g], scu = (float)su_p[g], biu = (float)bu_p[g];
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* xb = X + (uint64_t)tok_ids[i] * p.K + col;
                    const ulong2 xr0 = *(device const ulong2*)(xb), xr1 = *(device const ulong2*)(xb + 8u);
                    const float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    const float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
                    const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
                    const float4 xs = xe0 + xo0 + xe1 + xo1; const float sx = xs.x + xs.y + xs.z + xs.w;
                    ag[i] = fma(dot(ge0, xe0) + dot(go0, xo0) + dot(ge1, xe1) + dot(go1, xo1), scg, fma(sx, big, ag[i]));
                    au[i] = fma(dot(ue0, xe0) + dot(uo0, xo0) + dot(ue1, xe1) + dot(uo1, xo1), scu, fma(sx, biu, au[i]));
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                const float og = simd_sum(ag[i]), ou = simd_sum(au[i]);
                if (lane == 0u) mid[(uint64_t)(base + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
            }
        }
        return;
    }

    threadgroup bfloat Ws[64 * 68]; // 8,704 B = 8.5 KiB -> 3 TGs/core!

    const int tm = int(sg * 16u);
    const int live = clamp(int(cnt) - tm, 0, 16);
    const short2 home = r9_frag_home(lane);

    const uint t0 = sorted_s[base + (uint)min(tm + (int)home.y,     (int)cnt - 1)] / p.top_k;
    const uint t1 = sorted_s[base + (uint)min(tm + (int)home.y + 8, (int)cnt - 1)] / p.top_k;
    device const bfloat* xr0 = X + (uint64_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = X + (uint64_t)t1 * p.K + (uint)home.x;

    const uint r_sub = tid >> 2;        // 0..31
    const uint chk   = tid & 3u;        // 0..3 -> 16 cols each (8 bytes Q4)
    const uint row_w = n0 + r_sub;
    const bool ok_w  = (row_w < p.N);
    const uint64_t brw = (uint64_t)e * p.N + row_w;
    device const uchar*  wg_r = wg_all + brw * kb + chk * 8u;
    device const uchar*  wu_r = wu_all + brw * kb + chk * 8u;
    device const bfloat* sg_r = sg_all + brw * kg;
    device const bfloat* bg_r = bg_all + brw * kg;
    device const bfloat* su_r = su_all + brw * kg;
    device const bfloat* bu_r = bu_all + brw * kg;
    threadgroup bfloat* ws_g = Ws + r_sub * 68u + chk * 16u;
    threadgroup bfloat* ws_u = Ws + (r_sub + 32u) * 68u + chk * 16u;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cG = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto cU = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint2 vg = uint2(0u), vu = uint2(0u);
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    if (ok_w) {
        vg = *(device const uint2*)(wg_r);
        vu = *(device const uint2*)(wu_r);
        scg = (float)sg_r[0]; big = (float)bg_r[0];
        scu = (float)su_r[0]; biu = (float)bu_r[0];
    }

    const uint n_grp = p.K >> 6;
    for (uint g = 0u; g < n_grp; ++g) {
        if (ok_w) {
            dequant_q4_reg_to_bf16(vg, scg, big, ws_g);
            dequant_q4_reg_to_bf16(vu, scu, biu, ws_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp && ok_w) {
            vg = *(device const uint2*)(wg_r + (uint64_t)gn * 32ull);
            vu = *(device const uint2*)(wu_r + (uint64_t)gn * 32ull);
            scg = (float)sg_r[gn]; big = (float)bg_r[gn];
            scu = (float)su_r[gn]; biu = (float)bu_r[gn];
        }

        if (live > 0) {
            const uint kb0 = g << 6;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_a_dev(pa, xr0 + kb0 + (uint)kk, xr1 + kb0 + (uint)kk);
                r9_load_b_tg_off(pb, Ws, 68, 0, kk, home);
                mma_op.run(pa, pb, cG);
                r9_load_b_tg_off(pb, Ws, 68, 32, kk, home);
                mma_op.run(pa, pb, cU);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = mid + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                if (col0 < p.N) {
                    *(device bfloat4*)(dst + col0) = bfloat4(
                        (bfloat)(silu_f32(cG[i*4+0]) * cU[i*4+0]),
                        (bfloat)(silu_f32(cG[i*4+1]) * cU[i*4+1]),
                        (bfloat)(silu_f32(cG[i*4+2]) * cU[i*4+2]),
                        (bfloat)(silu_f32(cG[i*4+3]) * cU[i*4+3]));
                }
                if (col1 < p.N) {
                    *(device bfloat4*)(dst + col1) = bfloat4(
                        (bfloat)(silu_f32(cG[8+i*4+0]) * cU[8+i*4+0]),
                        (bfloat)(silu_f32(cG[8+i*4+1]) * cU[8+i*4+1]),
                        (bfloat)(silu_f32(cG[8+i*4+2]) * cU[8+i*4+2]),
                        (bfloat)(silu_f32(cG[8+i*4+3]) * cU[8+i*4+3]));
                }
            }
        }
    }
}

// 4. 9.0 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64 Q4 MoE Down + Direct Atomic F32 Combine!
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_q4_dn_at_r9_m64_bk64(
    device const bfloat* mid       [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
    device const uchar* wd_all     [[buffer(4)]],
    device const bfloat* sd_all    [[buffer(5)]],
    device const bfloat* bd_all    [[buffer(6)]],
    device const float* router_w   [[buffer(7)]],
    device atomic_float* out_f32   [[buffer(8)]],
    constant MoeBucketParams& p    [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(64u, end - base);
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup uint  sm_tok[64];
    threadgroup float sm_w[64];
    if (tid < cnt) {
        const uint slot = sorted_s[base + tid];
        sm_tok[tid] = slot / p.top_k;
        sm_w[tid]   = router_w[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        const uint r0 = n0 + sg * 16u, r1 = min(r0 + 16u, p.N);
        for (uint r = r0; r < r1; ++r) {
            const uint64_t br = (uint64_t)e * p.N + r;
            float a[3] = {0.0f, 0.0f, 0.0f};
            if (lane < 20u) {
                const uint g = lane >> 1, col = lane << 5;
                const uint4 vw = *(device const uint4*)(wd_all + br * kb + (col >> 1));
                const float4 we0 = unpack_q4_even(vw.x), wo0 = unpack_q4_odd(vw.x);
                const float4 we1 = unpack_q4_even(vw.y), wo1 = unpack_q4_odd(vw.y);
                const float4 we2 = unpack_q4_even(vw.z), wo2 = unpack_q4_odd(vw.z);
                const float4 we3 = unpack_q4_even(vw.w), wo3 = unpack_q4_odd(vw.w);
                const float sc = (float)sd_all[br * kg + g], bi = (float)bd_all[br * kg + g];
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* mp = mid + (uint64_t)(base + i) * p.K + col;
                    const ulong2 xr0 = *(device const ulong2*)(mp),       xr1 = *(device const ulong2*)(mp + 8u);
                    const ulong2 xr2 = *(device const ulong2*)(mp + 16u), xr3 = *(device const ulong2*)(mp + 24u);
                    const float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    const float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    const float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
                    const float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
                    const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
                    const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
                    const float4 xe2 = float4(x4.x, x4.z, x5.x, x5.z), xo2 = float4(x4.y, x4.w, x5.y, x5.w);
                    const float4 xe3 = float4(x6.x, x6.z, x7.x, x7.z), xo3 = float4(x6.y, x6.w, x7.y, x7.w);
                    const float4 xs = (xe0 + xo0) + (xe1 + xo1) + (xe2 + xo2) + (xe3 + xo3);
                    const float sx = xs.x + xs.y + xs.z + xs.w;
                    const float d = dot(we0, xe0) + dot(wo0, xo0) + dot(we1, xe1) + dot(wo1, xo1)
                                  + dot(we2, xe2) + dot(wo2, xo2) + dot(we3, xe3) + dot(wo3, xo3);
                    a[i] = fma(d, sc, sx * bi);
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                const float o = (float)(bfloat)simd_sum(a[i]);
                if (lane == 0u) atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[i] * p.N + r], o * sm_w[i], memory_order_relaxed);
            }
        }
        return;
    }

    threadgroup bfloat Ws[64 * 68]; // 8,704 B + 512 B = 9.0 KiB -> 3 TGs/core!

    const int tm = int(sg * 16u);
    const int live = clamp(int(cnt) - tm, 0, 16);
    const short2 home = r9_frag_home(lane);

    const uint mr0 = base + (uint)min(tm + (int)home.y,     (int)cnt - 1);
    const uint mr1 = base + (uint)min(tm + (int)home.y + 8, (int)cnt - 1);
    device const bfloat* xr0 = mid + (uint64_t)mr0 * p.K + (uint)home.x;
    device const bfloat* xr1 = mid + (uint64_t)mr1 * p.K + (uint)home.x;

    const uint r_sub = tid >> 2;
    const uint chk   = tid & 3u;
    const uint row0 = n0 + r_sub, row1 = n0 + 32u + r_sub;
    const bool ok0 = (row0 < p.N), ok1 = (row1 < p.N);
    const uint64_t br0 = (uint64_t)e * p.N + row0, br1 = (uint64_t)e * p.N + row1;
    device const uchar*  wd0_r = wd_all + br0 * kb + chk * 8u;
    device const uchar*  wd1_r = wd_all + br1 * kb + chk * 8u;
    device const bfloat* sd0_r = sd_all + br0 * kg;
    device const bfloat* bd0_r = bd_all + br0 * kg;
    device const bfloat* sd1_r = sd_all + br1 * kg;
    device const bfloat* bd1_r = bd_all + br1 * kg;
    threadgroup bfloat* ws0 = Ws + r_sub * 68u + chk * 16u;
    threadgroup bfloat* ws1 = Ws + (r_sub + 32u) * 68u + chk * 16u;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    uint2 v0 = uint2(0u), v1 = uint2(0u);
    float s0 = 0.0f, b0 = 0.0f, s1 = 0.0f, b1 = 0.0f;
    if (ok0) { v0 = *(device const uint2*)(wd0_r); s0 = (float)sd0_r[0]; b0 = (float)bd0_r[0]; }
    if (ok1) { v1 = *(device const uint2*)(wd1_r); s1 = (float)sd1_r[0]; b1 = (float)bd1_r[0]; }

    const uint n_grp = p.K >> 6;
    for (uint g = 0u; g < n_grp; ++g) {
        if (ok0) {
            *(threadgroup bfloat4*)(ws0 + 0u)  = bfloat4(float4(r9_unpack_q4_lo4_h(v0.x)) * s0 + b0);
            *(threadgroup bfloat4*)(ws0 + 4u)  = bfloat4(float4(r9_unpack_q4_hi4_h(v0.x)) * s0 + b0);
            *(threadgroup bfloat4*)(ws0 + 8u)  = bfloat4(float4(r9_unpack_q4_lo4_h(v0.y)) * s0 + b0);
            *(threadgroup bfloat4*)(ws0 + 12u) = bfloat4(float4(r9_unpack_q4_hi4_h(v0.y)) * s0 + b0);
        }
        if (ok1) {
            *(threadgroup bfloat4*)(ws1 + 0u)  = bfloat4(float4(r9_unpack_q4_lo4_h(v1.x)) * s1 + b1);
            *(threadgroup bfloat4*)(ws1 + 4u)  = bfloat4(float4(r9_unpack_q4_hi4_h(v1.x)) * s1 + b1);
            *(threadgroup bfloat4*)(ws1 + 8u)  = bfloat4(float4(r9_unpack_q4_lo4_h(v1.y)) * s1 + b1);
            *(threadgroup bfloat4*)(ws1 + 12u) = bfloat4(float4(r9_unpack_q4_hi4_h(v1.y)) * s1 + b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp) {
            if (ok0) { v0 = *(device const uint2*)(wd0_r + (uint64_t)gn * 32ull); s0 = (float)sd0_r[gn]; b0 = (float)bd0_r[gn]; }
            if (ok1) { v1 = *(device const uint2*)(wd1_r + (uint64_t)gn * 32ull); s1 = (float)sd1_r[gn]; b1 = (float)bd1_r[gn]; }
        }

        if (live > 0) {
            const uint kb0 = g << 6;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_a_dev(pa, xr0 + kb0 + (uint)kk, xr1 + kb0 + (uint)kk);
                r9_load_b_tg_off(pb, Ws, 68, 0, kk, home);
                mma_op.run(pa, pb, c0);
                r9_load_b_tg_off(pb, Ws, 68, 32, kk, home);
                mma_op.run(pa, pb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        const uint col2 = col0 + 32u;
        const uint col3 = col0 + 48u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                const uint ridx = (uint)(tm + rr);
                const uint64_t toff = (uint64_t)sm_tok[ridx] * p.N;
                const float rw = sm_w[ridx];
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    if (col0 + (uint)j < p.N)
                        atomic_fetch_add_explicit(&out_f32[toff + col0 + (uint)j], (float)(bfloat)c0[i*4+j] * rw, memory_order_relaxed);
                    if (col1 + (uint)j < p.N)
                        atomic_fetch_add_explicit(&out_f32[toff + col1 + (uint)j], (float)(bfloat)c0[8+i*4+j] * rw, memory_order_relaxed);
                    if (col2 + (uint)j < p.N)
                        atomic_fetch_add_explicit(&out_f32[toff + col2 + (uint)j], (float)(bfloat)c1[i*4+j] * rw, memory_order_relaxed);
                    if (col3 + (uint)j < p.N)
                        atomic_fetch_add_explicit(&out_f32[toff + col3 + (uint)j], (float)(bfloat)c1[8+i*4+j] * rw, memory_order_relaxed);
                }
            }
        }
    }
}

// 5. Pack dense Q [dense_n, 24, 256] -> q_pack [2, ceil(dense_n/2), 32, 256] (in idle s_moe_out_!)
// Grid = (2, ceil(dense_n/2), 1), TG = (128)
struct QsaDensePackParams { uint32_t B, n_blk, fused_stride, pad0; };

kernel void qsa_pack_q_dense_r9(
    device const bfloat* fused [[buffer(0)]],
    device bfloat* q_pack      [[buffer(1)]],
    constant QsaDensePackParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const uint kh = tgid.x, blk = tgid.y;
    if (kh >= 2u || blk >= p.n_blk) return;
    const uint b0 = blk * 2u;
    const uint nb = min(2u, p.B - b0);
    device bfloat* dst = q_pack + ((uint64_t)kh * p.n_blk + blk) * 8192ull;
    for (uint i = tid; i < 1024u; i += 128u) {
        const uint row = i >> 5;
        const uint c   = (i & 31u) << 3;
        if (row < 24u) {
            const uint bt = (row >= 12u) ? 1u : 0u;
            const uint hl = row - bt * 12u;
            if (bt < nb) {
                const uint h = kh * 12u + hl;
                *(device ulong2*)(dst + (uint64_t)row * 256ull + c) =
                    *(device const ulong2*)(fused + (uint64_t)(b0 + bt) * p.fused_stride + (uint64_t)h * 512ull + c);
            } else {
                *(device ulong2*)(dst + (uint64_t)row * 256ull + c) = ulong2(0ull);
            }
        } else {
            *(device ulong2*)(dst + (uint64_t)row * 256ull + c) = ulong2(0ull);
        }
    }
}

// 6. 16.000 KiB EXACT (2 TGs/core!) 4-SG BQ=32 BK=128 Direct-Device NAX Dense QSA Prefill (ported from qwen4 R7!)
// Grid = (2, ceil(dense_n/2), 1), TG = (128 = 4 sg)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_sdpa_dense_nax_4sg_bk128_16k(
    device bfloat* q_pack        [[buffer(0)]], // [2, n_blk, 32, 256]
    device const bfloat* fused   [[buffer(1)]], // [B, 13952] (for sigmoid gate)
    device const bfloat* k_cache [[buffer(2)]], // [max_ctx, 512]
    device const bfloat* v_cache [[buffer(3)]], // [max_ctx, 512]
    device bfloat* out           [[buffer(4)]], // [B, 24, 256]
    constant QsaPrefillNaxParams& p [[buffer(5)]], // spare field sparse_len holds n_blk
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const uint kh  = tgid.x;
    const uint blk = tgid.y;
    const uint n_blk = p.sparse_len;
    if (kh >= 2u || blk >= n_blk) return;
    const uint b0 = blk * 2u;
    const uint nb = min(2u, p.B - b0);
    const uint max_kv_end = p.start_pos + b0 + nb;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = p.scale * LOG2E;

    union QsaFa16K {
        float s[32 * 128]; // 16,384 B = 16.000 KiB EXACT!
        struct {
            bfloat p[32 * 128]; // 8,192 B
            float  alpha[32];   // 128 B
            float  l_out[32];   // 128 B
        } d;
    };
    threadgroup QsaFa16K sm;

    constexpr auto qk_desc = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    device bfloat* q_base = q_pack + ((uint64_t)kh * n_blk + blk) * 8192ull;
    auto tQ     = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, 32));
    auto tK_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)k_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tV_all = tensor<device bfloat,      dextents<int32_t, 2>, tensor_inline>((device bfloat*)v_cache, dextents<int32_t, 2>(512, (int32_t)max_kv_end));
    auto tP     = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sm.d.p, dextents<int32_t, 2>(128, 32));

    auto mV0_init = tV_all.slice<128, 128>((int32_t)(kh * 256u), 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const uint qr = tid >> 2;             // 0..31
    const uint col0 = (tid & 3u) * 32u;   // 0, 32, 64, 96
    const uint bt = (qr >= 12u) ? 1u : 0u;
    const bool row_ok = (qr < 24u) && (bt < nb);
    const uint causal_lim = p.start_pos + b0 + bt + 1u;
    float m_old = -INFINITY;
    float l_old = 0.0f;

    for (uint t_base = 0u; t_base < max_kv_end; t_base += 128u) {
        auto mK = tK_all.slice<256, 128>((int32_t)(kh * 256u), (int32_t)t_base);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        op_qk.run(tQ, mK, cS);
        if (t_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            sm.s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_unmasked = row_ok && (t_base + 128u <= p.start_pos + b0 + 1u);
        float m_loc = -INFINITY;
        if (full_unmasked) {
            for (uint j = 0u; j < 32u; ++j) m_loc = max(m_loc, sm.s[qr * 128u + col0 + j]);
        } else if (row_ok) {
            for (uint j = 0u; j < 32u; ++j) {
                const float s = (t_base + col0 + j < causal_lim) ? sm.s[qr * 128u + col0 + j] : -INFINITY;
                m_loc = max(m_loc, s);
            }
        }
        float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
        const float m_new = max(m_old, m_blk);
        const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
        float l_loc = 0.0f;
        bfloat pb[32];
        if (full_unmasked) {
            for (uint j = 0u; j < 32u; ++j) {
                const float pr = metal::fast::exp2(sm.s[qr * 128u + col0 + j] - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
        } else if (row_ok) {
            for (uint j = 0u; j < 32u; ++j) {
                const float s = (t_base + col0 + j < causal_lim) ? sm.s[qr * 128u + col0 + j] : -INFINITY;
                const float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) pb[j] = (bfloat)0.0f;
        }
        float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
        l_blk += simd_shuffle_xor(l_blk, 2);
        m_old = m_new;
        l_old = l_old * alpha + l_blk;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 32u; ++j) sm.d.p[qr * 128u + col0 + j] = pb[j];
        if ((tid & 3u) == 0u) sm.d.alpha[qr] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t_base > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
                const float a = sm.d.alpha[(uint)cO0.get_multidimensional_index(i)[1]];
                if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
            }
        }
        auto mV0 = tV_all.slice<128, 128>((int32_t)(kh * 256u),        (int32_t)t_base);
        auto mV1 = tV_all.slice<128, 128>((int32_t)(kh * 256u + 128u), (int32_t)t_base);
        op_pv.run(tP, mV0, cO0);
        op_pv.run(tP, mV1, cO1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) sm.d.l_out[qr] = l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define STORE_DENSE_16K(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            const uint col = (d_base) + (uint)idx[0], row = (uint)idx[1]; \
            if (row < 24u) { \
                const uint rbt = (row >= 12u) ? 1u : 0u; \
                if (rbt < nb) { \
                    const uint hl = row - rbt * 12u; \
                    const uint h = kh * 12u + hl; \
                    const float inv = (sm.d.l_out[row] > 0.0f) ? (1.0f / sm.d.l_out[row]) : 0.0f; \
                    const float g = (float)fused[(uint64_t)(b0 + rbt) * p.fused_stride + (uint64_t)h * 512ull + 256ull + col]; \
                    out[(uint64_t)(b0 + rbt) * 6144ull + (uint64_t)h * 256ull + col] = (bfloat)((cO)[i] * inv * sigmoid_f32(g)); \
                } \
            } \
        }
    STORE_DENSE_16K(cO0, 0u);
    STORE_DENSE_16K(cO1, 128u);
    #undef STORE_DENSE_16K
}

// 7. Move 37A: 9.000 KiB 3-TG/Core 4-SG Explicit-NAX Software-Pipelined Q8 GEMM (Zero-smOut!)
// Grid = (ceil(N/64), ceil(M/64), 1), TG = (128 = 4 sg)
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q8_nax_r9_m64_n64_bk64(
    device const bfloat* A  [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 64u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r9_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y, max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint)home.x;

    // 64 rows x 72 padded bfloats = 9,216 B = 9.000 KiB -> 3 TGs/core + bank-conflict-free!
    threadgroup bfloat Ws[64 * 72];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    const uint n_grp = p.K >> 6;
    const uint rl    = tid >> 1;          // 0..63 (one row per pair of threads)
    const uint half_c = (tid & 1u) << 5;  // 0 or 32 cols (32 bytes Q8 = 2 x uint4)
    const uint rw    = n0 + rl;
    const bool ok_w  = (rw < p.N);
    device const uchar*  w_row = W  + (uint64_t)rw * p.K + half_c;
    device const bfloat* s_row = S  + (uint64_t)rw * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)rw * n_grp;
    threadgroup bfloat* ws_dst = Ws + rl * 72u + half_c;

    uint4 v0 = uint4(0u), v1 = uint4(0u);
    float sc = 0.0f, bi = 0.0f;
    if (ok_w) {
        v0 = *(device const uint4*)(w_row);
        v1 = *(device const uint4*)(w_row + 16u);
        sc = (float)s_row[0];
        bi = (float)b_row[0];
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (ok_w) {
            dequant_q8_reg_to_bf16(v0, sc, bi, ws_dst);
            dequant_q8_reg_to_bf16(v1, sc, bi, ws_dst + 16u);
        } else {
            *(threadgroup ulong2*)(ws_dst + 0u)  = ulong2(0ull);
            *(threadgroup ulong2*)(ws_dst + 8u)  = ulong2(0ull);
            *(threadgroup ulong2*)(ws_dst + 16u) = ulong2(0ull);
            *(threadgroup ulong2*)(ws_dst + 24u) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp && ok_w) {
            const uint64_t koff = (uint64_t)gn << 6;
            v0 = *(device const uint4*)(w_row + koff);
            v1 = *(device const uint4*)(w_row + koff + 16u);
            sc = (float)s_row[gn];
            bi = (float)b_row[gn];
        }

        if (live > 0) {
            const uint kb0 = g << 6;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_a_dev(pa, ar0 + kb0 + (uint)kk, ar1 + kb0 + (uint)kk);
                r9_load_b_tg_off(pb, Ws, 72, 0, kk, home);
                mma_op.run(pa, pb, c0);
                r9_load_b_tg_off(pb, Ws, 72, 32, kk, home);
                mma_op.run(pa, pb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col00 = n0 + (uint)home.x;
        const uint col01 = col00 + 16u;
        const uint col10 = n0 + 32u + (uint)home.x;
        const uint col11 = col10 + 16u;
        if (p.flags & 1u) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = (int)home.y + i * 8;
                if (rr < live) {
                    const uint64_t ro = (uint64_t)(m0 + tm + (uint)rr) * p.N;
                    if (col00 + 4u <= p.N) *(device float4*)(Cf + ro + col00) = float4(c0[i*4+0], c0[i*4+1], c0[i*4+2], c0[i*4+3]);
                    if (col01 + 4u <= p.N) *(device float4*)(Cf + ro + col01) = float4(c0[8+i*4+0], c0[8+i*4+1], c0[8+i*4+2], c0[8+i*4+3]);
                    if (col10 + 4u <= p.N) *(device float4*)(Cf + ro + col10) = float4(c1[i*4+0], c1[i*4+1], c1[i*4+2], c1[i*4+3]);
                    if (col11 + 4u <= p.N) *(device float4*)(Cf + ro + col11) = float4(c1[8+i*4+0], c1[8+i*4+1], c1[8+i*4+2], c1[8+i*4+3]);
                }
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            const bool do_silu = (p.flags & 2u) != 0u;
            auto cvt = [&](float v) -> bfloat { return (bfloat)(do_silu ? silu_f32(v * 0.25f) : v); };
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = (int)home.y + i * 8;
                if (rr < live) {
                    const uint64_t ro = (uint64_t)(m0 + tm + (uint)rr) * p.N;
                    if (col00 + 4u <= p.N) *(device bfloat4*)(Cb + ro + col00) = bfloat4(cvt(c0[i*4+0]), cvt(c0[i*4+1]), cvt(c0[i*4+2]), cvt(c0[i*4+3]));
                    if (col01 + 4u <= p.N) *(device bfloat4*)(Cb + ro + col01) = bfloat4(cvt(c0[8+i*4+0]), cvt(c0[8+i*4+1]), cvt(c0[8+i*4+2]), cvt(c0[8+i*4+3]));
                    if (col10 + 4u <= p.N) *(device bfloat4*)(Cb + ro + col10) = bfloat4(cvt(c1[i*4+0]), cvt(c1[i*4+1]), cvt(c1[i*4+2]), cvt(c1[i*4+3]));
                    if (col11 + 4u <= p.N) *(device bfloat4*)(Cb + ro + col11) = bfloat4(cvt(c1[8+i*4+0]), cvt(c1[8+i*4+1]), cvt(c1[8+i*4+2]), cvt(c1[8+i*4+3]));
                }
            }
        }
    }
}

// 8. Move 37C: 8.6 KiB 3-TG/Core Zero-smA Split-K 4-SG NAX Hot-Bucket MoE Gate+Up+SwiGLU (vs 21.8 KiB 1-TG/core!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_q4_hot_gu_nax16_r9(
    device const bfloat* X         [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]], // base offset +4096 inside kernel
    device const uchar* wg_all     [[buffer(4)]],
    device const bfloat* sg_all    [[buffer(5)]],
    device const bfloat* bg_all    [[buffer(6)]],
    device const uchar* wu_all     [[buffer(7)]],
    device const bfloat* su_all    [[buffer(8)]],
    device const bfloat* bu_all    [[buffer(9)]],
    device bfloat* mid             [[buffer(10)]],
    constant MoeBucketParams& p    [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[4096u + tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(16u, end - base);
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;

    union HotSm16 {
        bfloat bf[64 * 68]; // 8,704 B
        float  f[2048];     // 8,192 B
        float4 f4[512];     // 16-byte alignment guaranteed!
    };
    threadgroup HotSm16 sm; // 8,704 B + 128 B = 8.625 KiB -> 3 TGs/core!
    threadgroup bfloat* Ws = sm.bf;
    threadgroup uint   sm_slot[16];
    threadgroup uint   sm_tok[16];
    if (tid < 16u) {
        if (tid < cnt) {
            const uint sl = sorted_s[base + tid];
            sm_slot[tid] = sl;
            sm_tok[tid]  = sl / p.top_k;
        } else {
            sm_slot[tid] = 0u;
            sm_tok[tid]  = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r9_frag_home(lane);
    const uint t0 = sm_tok[min((uint)home.y,      cnt - 1u)];
    const uint t1 = sm_tok[min((uint)home.y + 8u, cnt - 1u)];
    device const bfloat* xr0 = X + (uint64_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = X + (uint64_t)t1 * p.K + (uint)home.x;

    const uint64_t kb = p.K >> 1, kg = p.K >> 6;
    const uint r_sub = tid >> 2;
    const uint chk   = tid & 3u;
    const uint row_w = n0 + r_sub;
    const bool ok_w  = (row_w < p.N);
    const uint64_t brw = (uint64_t)e * p.N + row_w;
    device const uchar*  wg_r = wg_all + brw * kb + chk * 8u;
    device const uchar*  wu_r = wu_all + brw * kb + chk * 8u;
    device const bfloat* sg_r = sg_all + brw * kg;
    device const bfloat* bg_r = bg_all + brw * kg;
    device const bfloat* su_r = su_all + brw * kg;
    device const bfloat* bu_r = bu_all + brw * kg;
    threadgroup bfloat* ws_g = Ws + r_sub * 68u + chk * 16u;
    threadgroup bfloat* ws_u = Ws + (r_sub + 32u) * 68u + chk * 16u;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int sg_k  = int((sg >> 1) * 32u); // sg 0,1 -> kk 0,16; sg 2,3 -> kk 32,48
    const int sg_gu = int((sg & 1u) * 32u); // sg 0,2 -> Gate (Ws+0); sg 1,3 -> Up (Ws+32)

    uint2 vg = uint2(0u), vu = uint2(0u);
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    if (ok_w) {
        vg = *(device const uint2*)(wg_r);
        vu = *(device const uint2*)(wu_r);
        scg = (float)sg_r[0]; big = (float)bg_r[0];
        scu = (float)su_r[0]; biu = (float)bu_r[0];
    }

    const uint n_grp = p.K >> 6;
    for (uint g = 0u; g < n_grp; ++g) {
        if (ok_w) {
            dequant_q4_reg_to_bf16(vg, scg, big, ws_g);
            dequant_q4_reg_to_bf16(vu, scu, biu, ws_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp && ok_w) {
            vg = *(device const uint2*)(wg_r + (uint64_t)gn * 32ull);
            vu = *(device const uint2*)(wu_r + (uint64_t)gn * 32ull);
            scg = (float)sg_r[gn]; big = (float)bg_r[gn];
            scu = (float)su_r[gn]; biu = (float)bu_r[gn];
        }

        const uint kb0 = (g << 6) + (uint)sg_k;
        r9_load_a_dev(pa, xr0 + kb0, xr1 + kb0);
        r9_load_b_tg_off(pb, Ws, 68, sg_gu, sg_k, home);
        mma_op.run(pa, pb, acc);
        r9_load_a_dev(pa, xr0 + kb0 + 16u, xr1 + kb0 + 16u);
        r9_load_b_tg_off(pb, Ws, 68, sg_gu, sg_k + 16, home);
        mma_op.run(pa, pb, acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce 4 SGs' 16x32 partials inside sm.f (4 * 512 * 4 = 8,192 B <= 8,704 B!)
    threadgroup float* smOut = sm.f;
    threadgroup float* myOut = smOut + sg * 512u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint rr = (uint)home.y + (uint)i * 8u;
        *(threadgroup float4*)(myOut + rr * 32u + (uint)home.x)       = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
        *(threadgroup float4*)(myOut + rr * 32u + (uint)home.x + 16u) = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cnt * 32u; i += 128u) {
        const uint lr = i >> 5, cc = i & 31u;
        const uint col = n0 + cc;
        if (col < p.N) {
            const uint off = lr * 32u + cc;
            const float g_val = smOut[off] + smOut[1024u + off];
            const float u_val = smOut[512u + off] + smOut[1536u + off];
            mid[(uint64_t)sm_slot[lr] * p.N + col] = (bfloat)(silu_f32(g_val) * u_val);
        }
    }
}

// 9. Move 37C: 8.6 KiB 3-TG/Core Zero-smA Split-K 4-SG NAX Hot-Bucket MoE Down (vs 21.8 KiB 1-TG/core!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_q4_hot_dn_nax16_r9(
    device const bfloat* mid       [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]], // base offset +4096 inside kernel
    device const uchar* wd_all     [[buffer(4)]],
    device const bfloat* sd_all    [[buffer(5)]],
    device const bfloat* bd_all    [[buffer(6)]],
    device bfloat* out             [[buffer(7)]],
    constant MoeBucketParams& p    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[4096u + tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(16u, end - base);
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    union HotSm16Dn {
        bfloat bf[64 * 68]; // 8,704 B
        float  f[1024];     // 4,096 B
        float4 f4[256];     // 16-byte alignment guaranteed!
    };
    threadgroup HotSm16Dn sm; // 8,704 B + 64 B = 8.56 KiB -> 3 TGs/core!
    threadgroup bfloat* Ws = sm.bf;
    threadgroup uint   sm_slot[16];
    if (tid < 16u) sm_slot[tid] = (tid < cnt) ? sorted_s[base + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r9_frag_home(lane);
    const uint s0 = sm_slot[min((uint)home.y,      cnt - 1u)];
    const uint s1 = sm_slot[min((uint)home.y + 8u, cnt - 1u)];
    device const bfloat* xr0 = mid + (uint64_t)s0 * p.K + (uint)home.x;
    device const bfloat* xr1 = mid + (uint64_t)s1 * p.K + (uint)home.x;

    const uint64_t kb = p.K >> 1, kg = p.K >> 6;
    const uint r_sub = tid >> 2;
    const uint chk   = tid & 3u;
    const uint row0 = n0 + r_sub, row1 = n0 + 32u + r_sub;
    const bool ok0 = (row0 < p.N), ok1 = (row1 < p.N);
    const uint64_t br0 = (uint64_t)e * p.N + row0, br1 = (uint64_t)e * p.N + row1;
    device const uchar*  wd0_r = wd_all + br0 * kb + chk * 8u;
    device const uchar*  wd1_r = wd_all + br1 * kb + chk * 8u;
    device const bfloat* sd0_r = sd_all + br0 * kg;
    device const bfloat* bd0_r = bd_all + br0 * kg;
    device const bfloat* sd1_r = sd_all + br1 * kg;
    device const bfloat* bd1_r = bd_all + br1 * kg;
    threadgroup bfloat* ws0 = Ws + r_sub * 68u + chk * 16u;
    threadgroup bfloat* ws1 = Ws + (r_sub + 32u) * 68u + chk * 16u;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int sg_k = int((sg >> 1) * 32u); // sg 0,1 -> kk 0,16; sg 2,3 -> kk 32,48
    const int sg_n = int((sg & 1u) * 32u); // sg 0,2 -> n0..n0+31; sg 1,3 -> n0+32..n0+63

    uint2 v0 = uint2(0u), v1 = uint2(0u);
    float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
    if (ok0) { v0 = *(device const uint2*)(wd0_r); sc0 = (float)sd0_r[0]; bi0 = (float)bd0_r[0]; }
    if (ok1) { v1 = *(device const uint2*)(wd1_r); sc1 = (float)sd1_r[0]; bi1 = (float)bd1_r[0]; }

    const uint n_grp = p.K >> 6;
    for (uint g = 0u; g < n_grp; ++g) {
        if (ok0) dequant_q4_reg_to_bf16(v0, sc0, bi0, ws0);
        if (ok1) dequant_q4_reg_to_bf16(v1, sc1, bi1, ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp) {
            if (ok0) { v0 = *(device const uint2*)(wd0_r + (uint64_t)gn * 32ull); sc0 = (float)sd0_r[gn]; bi0 = (float)bd0_r[gn]; }
            if (ok1) { v1 = *(device const uint2*)(wd1_r + (uint64_t)gn * 32ull); sc1 = (float)sd1_r[gn]; bi1 = (float)bd1_r[gn]; }
        }

        const uint kb0 = (g << 6) + (uint)sg_k;
        r9_load_a_dev(pa, xr0 + kb0, xr1 + kb0);
        r9_load_b_tg_off(pb, Ws, 68, sg_n, sg_k, home);
        mma_op.run(pa, pb, acc);
        r9_load_a_dev(pa, xr0 + kb0 + 16u, xr1 + kb0 + 16u);
        r9_load_b_tg_off(pb, Ws, 68, sg_n, sg_k + 16, home);
        mma_op.run(pa, pb, acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // sg 2,3 write 2x16x32 partials (4,096 B <= 8,704 B); sg 0,1 add & coalesce-store bfloat4!
    threadgroup float* smOut = sm.f;
    if (sg >= 2u) {
        threadgroup float* myOut = smOut + (sg & 1u) * 512u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint rr = (uint)home.y + (uint)i * 8u;
            *(threadgroup float4*)(myOut + rr * 32u + (uint)home.x)       = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
            *(threadgroup float4*)(myOut + rr * 32u + (uint)home.x + 16u) = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        threadgroup const float* hiOut = smOut + sg * 512u;
        const uint col0 = n0 + (uint)sg_n + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint rr = (uint)home.y + (uint)i * 8u;
            if (rr < cnt) {
                device bfloat* dst = out + (uint64_t)sm_slot[rr] * p.N;
                const float4 p0 = *(threadgroup const float4*)(hiOut + rr * 32u + (uint)home.x);
                const float4 p1 = *(threadgroup const float4*)(hiOut + rr * 32u + (uint)home.x + 16u);
                if (col0 + 4u <= p.N) {
                    *(device bfloat4*)(dst + col0) = bfloat4(
                        (bfloat)(acc[i*4+0] + p0.x), (bfloat)(acc[i*4+1] + p0.y),
                        (bfloat)(acc[i*4+2] + p0.z), (bfloat)(acc[i*4+3] + p0.w));
                }
                if (col1 + 4u <= p.N) {
                    *(device bfloat4*)(dst + col1) = bfloat4(
                        (bfloat)(acc[8+i*4+0] + p1.x), (bfloat)(acc[8+i*4+1] + p1.y),
                        (bfloat)(acc[8+i*4+2] + p1.z), (bfloat)(acc[8+i*4+3] + p1.w));
                }
            }
        }
    }
}

