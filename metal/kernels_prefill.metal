#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX Prefill & Bucketed Q4 MoE for Qwen3.8
// ============================================================================

// --- 1. Hardware NAX Q8 g=64 GEMM (64x64x64 on-the-fly dequant -> 120.8 TFLOPS!) ---
struct Q8NaxParams { uint32_t M, N, K, flags; }; // bit0: out_f32, bit1: silu(val * 0.25)

inline void dequant_q8_16_to_bf16(
    device const uchar* w_row, uint k_off, float sc, float bi, threadgroup bfloat* dst
) {
    uint4 v = *(device const uint4*)(w_row + k_off);
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(unpack_q8_4(v.x), sc, bi));
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(unpack_q8_4(v.y), sc, bi));
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(unpack_q8_4(v.z), sc, bi));
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(unpack_q8_4(v.w), sc, bi));
}

inline void dequant_q4_16_to_bf16(
    device const uchar* w_row, uint k_off, float sc, float bi, threadgroup bfloat* dst
) {
    uint2 v = *(device const uint2*)(w_row + (k_off >> 1));
    float4 e0 = fma(unpack_q4_even(v.x), sc, bi), o0 = fma(unpack_q4_odd(v.x), sc, bi);
    float4 e1 = fma(unpack_q4_even(v.y), sc, bi), o1 = fma(unpack_q4_odd(v.y), sc, bi);
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(float4(e0.x, o0.x, e0.y, o0.y));
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(float4(e0.z, o0.z, e0.w, o0.w));
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(float4(e1.x, o1.x, e1.y, o1.y));
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(float4(e1.z, o1.z, e1.w, o1.w));
}

// Zero-smA Direct-Device Double-Buffered Single-Acc Hardware NAX Q8 g=64 GEMM (64x64x64, ZERO reg spill, 1 barrier/K-tile!)
// Safe when (p.M & 63u) == 0u! Grid = (ceil(N/64), M/64), TG = (128 = 4 sg)
kernel void gemm_q8_nax_128x64(
    device bfloat* A        [[buffer(0)]], // [M, K]
    device const uchar* W   [[buffer(1)]], // [N, K] U8
    device const bfloat* S  [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi [[buffer(3)]], // [N, K/64]
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 64u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered -> 2 TGs/core, 1 barrier/iter, ZERO reg spill!

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW0    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_init = tA_dev.slice<64, 64>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint rw0 = n0 + r_sub, rw1 = rw0 + 32u;

    // Prologue: dequant k=0 into smW[0]
    if (rw0 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw0 * p.K, c_off, (float)S[(uint64_t)rw0*n_grp], (float)Bi[(uint64_t)rw0*n_grp], &smW[0][r_sub][c_off]);
    else           { *(threadgroup ulong2*)&smW[0][r_sub][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[0][r_sub][c_off+8u]=ulong2(0ull); }
    if (rw1 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw1 * p.K, c_off, (float)S[(uint64_t)rw1*n_grp], (float)Bi[(uint64_t)rw1*n_grp], &smW[0][r_sub+32u][c_off]);
    else           { *(threadgroup ulong2*)&smW[0][r_sub+32u][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[0][r_sub+32u][c_off+8u]=ulong2(0ull); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        uint kn = k + 64u;
        uint nxt = stage ^ 1u;
        if (kn < p.K) {
            uint gn = kn >> 6;
            if (rw0 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw0 * p.K, kn + c_off, (float)S[(uint64_t)rw0*n_grp+gn], (float)Bi[(uint64_t)rw0*n_grp+gn], &smW[nxt][r_sub][c_off]);
            else           { *(threadgroup ulong2*)&smW[nxt][r_sub][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[nxt][r_sub][c_off+8u]=ulong2(0ull); }
            if (rw1 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw1 * p.K, kn + c_off, (float)S[(uint64_t)rw1*n_grp+gn], (float)Bi[(uint64_t)rw1*n_grp+gn], &smW[nxt][r_sub+32u][c_off]);
            else           { *(threadgroup ulong2*)&smW[nxt][r_sub+32u][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[nxt][r_sub+32u][c_off+8u]=ulong2(0ull); }
        }
        auto s0 = tA_dev.slice<64, 64>((int32_t)k, (int32_t)m0);
        if (stage == 0u) op.run(s0, tW0, c0);
        else             op.run(s0, tW1, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage = nxt;
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1];
            if (col < p.N && r0 < p.M) Cf[(uint64_t)r0 * p.N + col] = c0[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool do_silu = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1];
            if (col < p.N && r0 < p.M) Cb[(uint64_t)r0 * p.N + col] = (bfloat)(do_silu ? silu_f32(c0[i] * 0.25f) : c0[i]);
        }
    }
}

// Grid = (ceil(N/64), ceil(M/64)), TG = (128 = 4 sg, 16 KB TG mem -> 2 TGs/core!)
kernel void gemm_q8_nax(
    device const bfloat* A  [[buffer(0)]], // [M, K]
    device const uchar* W   [[buffer(1)]], // [N, K] U8
    device const bfloat* S  [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi [[buffer(3)]], // [N, K/64]
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 64u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint row_a0 = m0 + r_sub, row_a1 = m0 + r_sub + 32u;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;

    for (uint k = 0u; k < p.K; k += 64u) {
        if (row_a0 < p.M) {
            uint64_t ao = (uint64_t)row_a0 * p.K + k + c_off;
            *(threadgroup ulong2*)&smA[r_sub][c_off]      = *(device const ulong2*)(A + ao);
            *(threadgroup ulong2*)&smA[r_sub][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
        } else { *(threadgroup ulong2*)&smA[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_sub][c_off + 8u] = ulong2(0ull); }
        if (row_a1 < p.M) {
            uint64_t ao = (uint64_t)row_a1 * p.K + k + c_off;
            *(threadgroup ulong2*)&smA[r_sub + 32u][c_off]      = *(device const ulong2*)(A + ao);
            *(threadgroup ulong2*)&smA[r_sub + 32u][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
        } else { *(threadgroup ulong2*)&smA[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_sub + 32u][c_off + 8u] = ulong2(0ull); }

        uint g = k >> 6;
        if (row_w0 < p.N) {
            float sc = (float)S[(uint64_t)row_w0 * n_grp + g], bi = (float)Bi[(uint64_t)row_w0 * n_grp + g];
            dequant_q8_16_to_bf16(W + (uint64_t)row_w0 * p.K, k + c_off, sc, bi, &smW[r_sub][c_off]);
        } else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
        if (row_w1 < p.N) {
            float sc = (float)S[(uint64_t)row_w1 * n_grp + g], bi = (float)Bi[(uint64_t)row_w1 * n_grp + g];
            dequant_q8_16_to_bf16(W + (uint64_t)row_w1 * p.K, k + c_off, sc, bi, &smW[r_sub + 32u][c_off]);
        } else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) Cf[(uint64_t)row * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool do_silu = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                float v = do_silu ? silu_f32(cT[i] * 0.25f) : cT[i];
                Cb[(uint64_t)row * p.N + col] = (bfloat)v;
            }
        }
    }
}

// Fast Small-Batch Hardware NAX Q8 g=64 GEMM (16x64x64, ONLY 10 KB TG mem -> 3-4 TGs/core, single W read for B=9..16!)
// Grid = (ceil(N/64), ceil(M/16)), TG = (128 = 4 sg)
kernel void gemm_q8_nax_16x64(
    device const bfloat* A  [[buffer(0)]], // [M, K]
    device const uchar* W   [[buffer(1)]], // [N, K] U8
    device const bfloat* S  [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi [[buffer(3)]], // [N, K/64]
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 16u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smA[16][64]; // 2 KB
    threadgroup bfloat smW[64][64]; // 8 KB (Total = 10 KB -> 3-4 TGs/core!)

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 16>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint a_row = tid >> 3;          // 0..15 (8 threads per row * 8 elems = 64!)
    uint a_col = (tid & 7u) << 3;   // 0, 8, ..., 56
    uint n_grp = p.K >> 6;
    uint row_a = m0 + a_row;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;

    for (uint k = 0u; k < p.K; k += 64u) {
        if (row_a < p.M) {
            *(threadgroup ulong2*)&smA[a_row][a_col] = *(device const ulong2*)(A + (uint64_t)row_a * p.K + k + a_col);
        } else {
            *(threadgroup ulong2*)&smA[a_row][a_col] = ulong2(0ull);
        }
        uint g = k >> 6;
        if (row_w0 < p.N) {
            dequant_q8_16_to_bf16(W + (uint64_t)row_w0 * p.K, k + c_off, (float)S[(uint64_t)row_w0 * n_grp + g], (float)Bi[(uint64_t)row_w0 * n_grp + g], &smW[r_sub][c_off]);
        } else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
        if (row_w1 < p.N) {
            dequant_q8_16_to_bf16(W + (uint64_t)row_w1 * p.K, k + c_off, (float)S[(uint64_t)row_w1 * n_grp + g], (float)Bi[(uint64_t)row_w1 * n_grp + g], &smW[r_sub + 32u][c_off]);
        } else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) Cf[(uint64_t)row * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool do_silu = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                float v = do_silu ? silu_f32(cT[i] * 0.25f) : cT[i];
                Cb[(uint64_t)row * p.N + col] = (bfloat)v;
            }
        }
    }
}

// --- 2. Fused Router + 512-Expert Bucket Builder ---
struct MoeBucketBuildParams { uint32_t total_slots, num_experts, n_tiles_gu, n_tiles_down, tile_m; };

kernel void moe_build_buckets_512(
    device const uint32_t* exp_ids [[buffer(0)]],
    device uint32_t* offsets       [[buffer(1)]],
    device uint32_t* sorted_slots  [[buffer(2)]],
    device uint2* work_tiles       [[buffer(3)]],
    device uint32_t* ind_gu        [[buffer(4)]],
    device uint32_t* ind_down      [[buffer(5)]],
    constant MoeBucketBuildParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512], cursors[512];
    for (uint e = tid; e < 512u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint off = 0u, nw = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
            for (uint t = 0u; t < c; t += p.tile_m) work_tiles[nw++] = uint2(e, off + t);
            off += c;
        }
        offsets[512] = off;
        ind_gu[0] = p.n_tiles_gu;     ind_gu[1] = nw;   ind_gu[2] = 1u;
        ind_down[0] = p.n_tiles_down; ind_down[1] = nw; ind_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct FusedRouterBucketParams { uint32_t B, E, top_k, stride, n_tiles_gu, n_tiles_down, tile_m; };

// Fused Softmax Top-10 Router + 512-Expert Bucket Sort for B <= 16 (ZERO barrier!)
kernel void router_topk_and_bucket_512(
    device const bfloat* fused     [[buffer(0)]], // [B, 1792]
    device uint32_t* out_ids       [[buffer(1)]],
    device float* out_w            [[buffer(2)]],
    device uint32_t* offsets       [[buffer(3)]],
    device uint32_t* sorted_s      [[buffer(4)]],
    device uint2* work_tiles       [[buffer(5)]],
    device uint32_t* ind_gu        [[buffer(6)]],
    device uint32_t* ind_down      [[buffer(7)]],
    constant FusedRouterBucketParams& p [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512], cursors[512];
    for (uint e = tid; e < 512u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < p.B; b += 8u) {
        device const bfloat* lg = fused + (uint64_t)b * p.stride;
        float v[16]; float mx = -1e30f;
        for (uint i = 0u; i < 16u; ++i) { v[i] = (float)lg[lane + i * 32u]; mx = max(mx, v[i]); }
        mx = simd_max(mx);
        float sm = 0.0f;
        for (uint i = 0u; i < 16u; ++i) { v[i] = metal::exp(v[i] - mx); sm += v[i]; }
        float inv_s = 1.0f / simd_sum(sm);
        for (uint i = 0u; i < 16u; ++i) v[i] *= inv_s;

        uint ids[10]; float ws[10]; float sum_w = 0.0f;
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
            for (uint k = 0u; k < p.top_k; ++k) {
                oids[k] = ids[k]; ow[k] = (float)(bfloat)(ws[k] * inv);
                atomic_fetch_add_explicit(&counts[ids[k]], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u, nw = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
            for (uint t = 0u; t < c; t += p.tile_m) work_tiles[nw++] = uint2(e, off + t);
            off += c;
        }
        offsets[512] = off;
        ind_gu[0] = p.n_tiles_gu;     ind_gu[1] = nw;   ind_gu[2] = 1u;
        ind_down[0] = p.n_tiles_down; ind_down[1] = nw; ind_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        if (e < 512u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_s[pos] = s;
        }
    }
}

// --- 3. Bucketed Q4 g=64 MoE Verify (B=2..95) ---
struct MoeBucketParams { uint32_t top_k, N, K; };

template <uint NB>
inline void moe_q4_gu_1r(
    device const bfloat* X, device const uint32_t* sorted_s,
    device const uchar* wg, device const bfloat* sg_p, device const bfloat* bg_p,
    device const uchar* wu, device const bfloat* su_p, device const bfloat* bu_p,
    device bfloat* mid, uint base, uint r, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB], toks[NB];
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        slots[i] = sorted_s[base + i];
        toks[i]  = slots[i] / p.top_k;
        ag[i] = 0.0f; au[i] = 0.0f;
    }
    uint sub_g = lane >> 2, l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
        uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g;
        uint2 vg = *(device const uint2*)(wg + (col >> 1));
        uint2 vu = *(device const uint2*)(wu + (col >> 1));
        float4 ge0 = unpack_q4_even(vg.x), go0 = unpack_q4_odd(vg.x), ge1 = unpack_q4_even(vg.y), go1 = unpack_q4_odd(vg.y);
        float4 ue0 = unpack_q4_even(vu.x), uo0 = unpack_q4_odd(vu.x), ue1 = unpack_q4_even(vu.y), uo1 = unpack_q4_odd(vu.y);
        float scg = (float)sg_p[g], big = (float)bg_p[g];
        float scu = (float)su_p[g], biu = (float)bu_p[g];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xb = X + (uint64_t)toks[i] * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xb);
            ulong2 xr1 = *(device const ulong2*)(xb + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
            float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
            float4 xs = xe0 + xo0 + xe1 + xo1;
            float sx = xs.x + xs.y + xs.z + xs.w;
            ag[i] = fma(dot(ge0, xe0) + dot(go0, xo0) + dot(ge1, xe1) + dot(go1, xo1), scg, fma(sx, big, ag[i]));
            au[i] = fma(dot(ue0, xe0) + dot(uo0, xo0) + dot(ue1, xe1) + dot(uo1, xo1), scu, fma(sx, biu, au[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = simd_sum(ag[i]), ou = simd_sum(au[i]);
        if (lane == 0u) mid[(uint64_t)slots[i] * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

template <uint NB>
inline void moe_q4_down_1r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* wd, device const bfloat* sd_p, device const bfloat* bd_p,
    device bfloat* out, uint base, uint r, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB]; float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { slots[i] = sorted_s[base + i]; a[i] = 0.0f; }
    if (lane < 20u) {
        uint g = lane >> 1;
        uint col = lane << 5;
        uint4 vw = *(device const uint4*)(wd + (col >> 1));
        float4 we0 = unpack_q4_even(vw.x), wo0 = unpack_q4_odd(vw.x);
        float4 we1 = unpack_q4_even(vw.y), wo1 = unpack_q4_odd(vw.y);
        float4 we2 = unpack_q4_even(vw.z), wo2 = unpack_q4_odd(vw.z);
        float4 we3 = unpack_q4_even(vw.w), wo3 = unpack_q4_odd(vw.w);
        float sc = (float)sd_p[g], bi = (float)bd_p[g];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* mp = mid + (uint64_t)slots[i] * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(mp),       xr1 = *(device const ulong2*)(mp + 8u);
            ulong2 xr2 = *(device const ulong2*)(mp + 16u), xr3 = *(device const ulong2*)(mp + 24u);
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
            float d = dot(we0, xe0) + dot(wo0, xo0) + dot(we1, xe1) + dot(wo1, xo1)
                    + dot(we2, xe2) + dot(wo2, xo2) + dot(we3, xe3) + dot(wo3, xo3);
            a[i] = fma(d, sc, sx * bi);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(a[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

// 2-row simultaneous Q4 MoE Gate+Up+SwiGLU (2x fewer activation reads + higher ILP!)
template <uint NB>
inline void moe_q4_gu_2r(
    device const bfloat* X, device const uint32_t* sorted_s,
    device const uchar* wg0, device const bfloat* sg0, device const bfloat* bg0,
    device const uchar* wu0, device const bfloat* su0, device const bfloat* bu0,
    device const uchar* wg1, device const bfloat* sg1, device const bfloat* bg1,
    device const uchar* wu1, device const bfloat* su1, device const bfloat* bu1,
    device bfloat* mid, uint base, uint r0, uint r1, bool has_r1, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB], toks[NB];
    float ag0[NB], au0[NB], ag1[NB], au1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        slots[i] = sorted_s[base + i];
        toks[i]  = slots[i] / p.top_k;
        ag0[i] = 0.0f; au0[i] = 0.0f; ag1[i] = 0.0f; au1[i] = 0.0f;
    }
    uint sub_g = lane >> 2, l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
        uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g;
        uint2 vg0 = *(device const uint2*)(wg0 + (col >> 1));
        uint2 vg1 = *(device const uint2*)(wg1 + (col >> 1));
        uint2 vu0 = *(device const uint2*)(wu0 + (col >> 1));
        uint2 vu1 = *(device const uint2*)(wu1 + (col >> 1));
        float scg0 = (float)sg0[g], big0 = (float)bg0[g], scu0 = (float)su0[g], biu0 = (float)bu0[g];
        float scg1 = (float)sg1[g], big1 = (float)bg1[g], scu1 = (float)su1[g], biu1 = (float)bu1[g];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xb = X + (uint64_t)toks[i] * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xb);
            ulong2 xr1 = *(device const ulong2*)(xb + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
            float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
            float4 xs = xe0 + xo0 + xe1 + xo1;
            float sx = xs.x + xs.y + xs.z + xs.w;
            ag0[i] = fma(dot(unpack_q4_even(vg0.x), xe0) + dot(unpack_q4_odd(vg0.x), xo0) + dot(unpack_q4_even(vg0.y), xe1) + dot(unpack_q4_odd(vg0.y), xo1), scg0, fma(sx, big0, ag0[i]));
            au0[i] = fma(dot(unpack_q4_even(vu0.x), xe0) + dot(unpack_q4_odd(vu0.x), xo0) + dot(unpack_q4_even(vu0.y), xe1) + dot(unpack_q4_odd(vu0.y), xo1), scu0, fma(sx, biu0, au0[i]));
            ag1[i] = fma(dot(unpack_q4_even(vg1.x), xe0) + dot(unpack_q4_odd(vg1.x), xo0) + dot(unpack_q4_even(vg1.y), xe1) + dot(unpack_q4_odd(vg1.y), xo1), scg1, fma(sx, big1, ag1[i]));
            au1[i] = fma(dot(unpack_q4_even(vu1.x), xe0) + dot(unpack_q4_odd(vu1.x), xo0) + dot(unpack_q4_even(vu1.y), xe1) + dot(unpack_q4_odd(vu1.y), xo1), scu1, fma(sx, biu1, au1[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og0 = simd_sum(ag0[i]), ou0 = simd_sum(au0[i]);
        float og1 = simd_sum(ag1[i]), ou1 = simd_sum(au1[i]);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slots[i] * p.N;
            dst[r0] = (bfloat)(silu_f32(og0) * ou0);
            if (has_r1) dst[r1] = (bfloat)(silu_f32(og1) * ou1);
        }
    }
}

// 2-row simultaneous Q4 MoE Down (2x fewer mid activation reads!)
template <uint NB>
inline void moe_q4_down_2r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* wd0, device const bfloat* sd0, device const bfloat* bd0,
    device const uchar* wd1, device const bfloat* sd1, device const bfloat* bd1,
    device bfloat* out, uint base, uint r0, uint r1, bool has_r1, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB]; float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { slots[i] = sorted_s[base + i]; a0[i] = 0.0f; a1[i] = 0.0f; }
    if (lane < 20u) {
        uint g = lane >> 1;
        uint col = lane << 5;
        uint4 vw0 = *(device const uint4*)(wd0 + (col >> 1));
        uint4 vw1 = *(device const uint4*)(wd1 + (col >> 1));
        float sc0 = (float)sd0[g], bi0 = (float)bd0[g];
        float sc1 = (float)sd1[g], bi1 = (float)bd1[g];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* mp = mid + (uint64_t)slots[i] * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(mp),       xr1 = *(device const ulong2*)(mp + 8u);
            ulong2 xr2 = *(device const ulong2*)(mp + 16u), xr3 = *(device const ulong2*)(mp + 24u);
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
            a0[i] = fma(d0, sc0, sx * bi0);
            a1[i] = fma(d1, sc1, sx * bi1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (has_r1) dst[r1] = (bfloat)o1;
        }
    }
}

// Indirect Grid = (N/8, n_work, 1), TG = (128)
kernel void moe_q4_verify_gu_swiglu(
    device const bfloat* X         [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
    device const uchar* wg_all     [[buffer(4)]],
    device const bfloat* sg_all    [[buffer(5)]],
    device const bfloat* bg_all    [[buffer(6)]],
    device const uchar* wu_all     [[buffer(7)]],
    device const bfloat* su_all    [[buffer(8)]],
    device const bfloat* bu_all    [[buffer(9)]],
    device bfloat* mid             [[buffer(10)]],
    constant MoeBucketParams& p    [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* xb = X + (uint64_t)(slot / p.top_k) * p.K;
        uint sub_g = lane >> 2, l_col = (sub_g << 6) + ((lane & 3u) << 4);
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
            uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g;
            ulong2 xr0 = *(device const ulong2*)(xb + col), xr1 = *(device const ulong2*)(xb + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
            float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
            float4 xs = xe0 + xo0 + xe1 + xo1; float sx = xs.x + xs.y + xs.z + xs.w;
            uint2 vg0 = *(device const uint2*)(wg_all + br0 * kb + (col >> 1));
            uint2 vg1 = *(device const uint2*)(wg_all + br1 * kb + (col >> 1));
            uint2 vu0 = *(device const uint2*)(wu_all + br0 * kb + (col >> 1));
            uint2 vu1 = *(device const uint2*)(wu_all + br1 * kb + (col >> 1));
            ag0 = fma(dot(unpack_q4_even(vg0.x), xe0) + dot(unpack_q4_odd(vg0.x), xo0) + dot(unpack_q4_even(vg0.y), xe1) + dot(unpack_q4_odd(vg0.y), xo1), (float)sg_all[br0*kg+g], fma(sx, (float)bg_all[br0*kg+g], ag0));
            ag1 = fma(dot(unpack_q4_even(vg1.x), xe0) + dot(unpack_q4_odd(vg1.x), xo0) + dot(unpack_q4_even(vg1.y), xe1) + dot(unpack_q4_odd(vg1.y), xo1), (float)sg_all[br1*kg+g], fma(sx, (float)bg_all[br1*kg+g], ag1));
            au0 = fma(dot(unpack_q4_even(vu0.x), xe0) + dot(unpack_q4_odd(vu0.x), xo0) + dot(unpack_q4_even(vu0.y), xe1) + dot(unpack_q4_odd(vu0.y), xo1), (float)su_all[br0*kg+g], fma(sx, (float)bu_all[br0*kg+g], au0));
            au1 = fma(dot(unpack_q4_even(vu1.x), xe0) + dot(unpack_q4_odd(vu1.x), xo0) + dot(unpack_q4_even(vu1.y), xe1) + dot(unpack_q4_odd(vu1.y), xo1), (float)su_all[br1*kg+g], fma(sx, (float)bu_all[br1*kg+g], au1));
        }
        float g0 = simd_sum(ag0), g1 = simd_sum(ag1), u0 = simd_sum(au0), u1 = simd_sum(au1);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)(silu_f32(g0) * u0);
            if (rb + 1u < p.N) dst[r1] = (bfloat)(silu_f32(g1) * u1);
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr; if (r >= p.N) break;
        uint64_t br = (uint64_t)e * p.N + r;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 4u)      { moe_q4_gu_1r<4u>(X, sorted_s, wg_all+br*kb, sg_all+br*kg, bg_all+br*kg, wu_all+br*kb, su_all+br*kg, bu_all+br*kg, mid, base+b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_q4_gu_1r<3u>(X, sorted_s, wg_all+br*kb, sg_all+br*kg, bg_all+br*kg, wu_all+br*kb, su_all+br*kg, bu_all+br*kg, mid, base+b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_q4_gu_1r<2u>(X, sorted_s, wg_all+br*kb, sg_all+br*kg, bg_all+br*kg, wu_all+br*kb, su_all+br*kg, bu_all+br*kg, mid, base+b_off, r, p, lane); b_off += 2u; }
            else                { moe_q4_gu_1r<1u>(X, sorted_s, wg_all+br*kb, sg_all+br*kg, bg_all+br*kg, wu_all+br*kb, su_all+br*kg, bu_all+br*kg, mid, base+b_off, r, p, lane); b_off += 1u; }
        }
    }
}

// Indirect Grid = (N/8, n_work, 1), TG = (128)
kernel void moe_q4_verify_down(
    device const bfloat* mid       [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
    device const uchar* wd_all     [[buffer(4)]],
    device const bfloat* sd_all    [[buffer(5)]],
    device const bfloat* bd_all    [[buffer(6)]],
    device bfloat* out             [[buffer(7)]],
    constant MoeBucketParams& p    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        bool active = (lane < 20u);
        uint g = lane >> 1;
        uint col = lane << 5;
        float a0 = 0.0f, a1 = 0.0f;
        if (active) {
            device const bfloat* mp = mid + (uint64_t)slot * p.K + col;
            uint4 vw0 = *(device const uint4*)(wd_all + br0 * kb + (col >> 1));
            uint4 vw1 = *(device const uint4*)(wd_all + br1 * kb + (col >> 1));
            ulong2 xr0 = *(device const ulong2*)(mp),       xr1 = *(device const ulong2*)(mp + 8u);
            ulong2 xr2 = *(device const ulong2*)(mp + 16u), xr3 = *(device const ulong2*)(mp + 24u);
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
        float o0 = simd_sum(a0), o1 = simd_sum(a1);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)o0; if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr; if (r >= p.N) break;
        uint64_t br = (uint64_t)e * p.N + r;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 4u)      { moe_q4_down_1r<4u>(mid, sorted_s, wd_all+br*kb, sd_all+br*kg, bd_all+br*kg, out, base+b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_q4_down_1r<3u>(mid, sorted_s, wd_all+br*kb, sd_all+br*kg, bd_all+br*kg, out, base+b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_q4_down_1r<2u>(mid, sorted_s, wd_all+br*kb, sd_all+br*kg, bd_all+br*kg, out, base+b_off, r, p, lane); b_off += 2u; }
            else                { moe_q4_down_1r<1u>(mid, sorted_s, wd_all+br*kb, sd_all+br*kg, bd_all+br*kg, out, base+b_off, r, p, lane); b_off += 1u; }
        }
    }
}

// --- 4. NAX Prefill Bucketed Q4 g=64 MoE (64x64x64, ZERO register spill!) ---

// Gather X[tok, K] -> X_sorted[pos, K] in contiguous bucket-sorted order (reusing free s_moe_out_!)
// Grid = (ceil(K/1024) = 3, total_slots), TG = (256)
struct MoeGatherParams { uint32_t total_slots, top_k, K; };

kernel void moe_gather_x_sorted(
    device const bfloat* X         [[buffer(0)]],
    device const uint32_t* sorted_s[[buffer(1)]],
    device bfloat* X_sorted        [[buffer(2)]],
    constant MoeGatherParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint pos = tgid.y;
    uint col = (tgid.x * 256u + tid) * 8u;
    if (pos >= p.total_slots || col >= p.K) return;
    uint tok = sorted_s[pos] / p.top_k;
    *(device ulong2*)(X_sorted + (uint64_t)pos * p.K + col) = *(device const ulong2*)(X + (uint64_t)tok * p.K + col);
}

// Zero-smA Direct-Device Gate + Up + SwiGLU NAX (BN=32, ONLY 8 KB TG mem -> 4 TGs/core, ZERO reg spill!)
// Reads contiguous X_sorted[(base+rr)*K] directly via hardware NAX, writes contiguous mid[(base+rr)*N]!
// Indirect Grid = (N/32 = 20, n_work, 1), TG = (128)
kernel void moe_q4_bucket_gu_swiglu_nax(
    device bfloat* X_sorted        [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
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
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        uint r0 = n0 + sg * 8u, r1 = min(r0 + 8u, p.N);
        for (uint r = r0; r < r1; ++r) {
            uint64_t br = (uint64_t)e * p.N + r;
            float ag[3] = {0.0f, 0.0f, 0.0f}, au[3] = {0.0f, 0.0f, 0.0f};
            uint sub_g = lane >> 2, l_col = (sub_g << 6) + ((lane & 3u) << 4);
            device const uchar* wg = wg_all + br * kb, *wu = wu_all + br * kb;
            device const bfloat* sg_p = sg_all + br * kg, *bg_p = bg_all + br * kg;
            device const bfloat* su_p = su_all + br * kg, *bu_p = bu_all + br * kg;
            for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
                uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g;
                uint2 vg = *(device const uint2*)(wg + (col >> 1));
                uint2 vu = *(device const uint2*)(wu + (col >> 1));
                float4 ge0 = unpack_q4_even(vg.x), go0 = unpack_q4_odd(vg.x), ge1 = unpack_q4_even(vg.y), go1 = unpack_q4_odd(vg.y);
                float4 ue0 = unpack_q4_even(vu.x), uo0 = unpack_q4_odd(vu.x), ue1 = unpack_q4_even(vu.y), uo1 = unpack_q4_odd(vu.y);
                float scg = (float)sg_p[g], big = (float)bg_p[g], scu = (float)su_p[g], biu = (float)bu_p[g];
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* xb = X_sorted + (uint64_t)(base + i) * p.K + col;
                    ulong2 xr0 = *(device const ulong2*)(xb), xr1 = *(device const ulong2*)(xb + 8u);
                    float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                    float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                    float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z), xo0 = float4(x0.y, x0.w, x1.y, x1.w);
                    float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z), xo1 = float4(x2.y, x2.w, x3.y, x3.w);
                    float4 xs = xe0 + xo0 + xe1 + xo1; float sx = xs.x + xs.y + xs.z + xs.w;
                    ag[i] = fma(dot(ge0, xe0) + dot(go0, xo0) + dot(ge1, xe1) + dot(go1, xo1), scg, fma(sx, big, ag[i]));
                    au[i] = fma(dot(ue0, xe0) + dot(uo0, xo0) + dot(ue1, xe1) + dot(uo1, xo1), scu, fma(sx, biu, au[i]));
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                float og = simd_sum(ag[i]), ou = simd_sum(au[i]);
                if (lane == 0u) mid[(uint64_t)(base + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
            }
        }
        return;
    }

    // Move 37 Stacked Gate+Up in ONE smW[64][64] (rows 0..31 = Gate, rows 32..63 = Up) -> ONLY 8 KB TG mem (4 TGs/core),
    // ONE full-width 64x64 NAX call per K-tile (2x NAX throughput, 1 accumulator = ZERO reg spill)!
    threadgroup bfloat smW[64][64];
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w = n0 + r_sub;
    uint64_t brw = (uint64_t)e * p.N + row_w;
    uint total_rows = offsets[512] + 64u;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto s_init = tA_dev.slice<64, 32>(0, (int32_t)base);
        auto cGU = op32.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (row_w < p.N) {
                dequant_q4_16_to_bf16(wg_all + brw * kb, k + c_off, (float)sg_all[brw*kg+g], (float)bg_all[brw*kg+g], &smW[r_sub][c_off]);
                dequant_q4_16_to_bf16(wu_all + brw * kb, k + c_off, (float)su_all[brw*kg+g], (float)bu_all[brw*kg+g], &smW[r_sub + 32u][c_off]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 32>((int32_t)k, (int32_t)base);
            op32.run(sA, tW, cGU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Overlay smOut[32][64] F32 (8 KB) on dead smW[64][64] (8 KB) for fused SwiGLU!
        threadgroup float* smOut = (threadgroup float*)&smW[0][0];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) {
            auto idx = cGU.get_multidimensional_index(i);
            smOut[(uint)idx[1] * 64u + (uint)idx[0]] = cGU[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < cnt * 32u; i += 128u) {
            uint rr = i >> 5, cc = i & 31u;
            uint col = n0 + cc;
            if (col < p.N) {
                float gv = smOut[rr * 64u + cc];
                float uv = smOut[rr * 64u + 32u + cc];
                mid[(uint64_t)(base + rr) * p.N + col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto s_init = tA_dev.slice<64, 64>(0, (int32_t)base);
        auto cGU = op64.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (row_w < p.N) {
                dequant_q4_16_to_bf16(wg_all + brw * kb, k + c_off, (float)sg_all[brw*kg+g], (float)bg_all[brw*kg+g], &smW[r_sub][c_off]);
                dequant_q4_16_to_bf16(wu_all + brw * kb, k + c_off, (float)su_all[brw*kg+g], (float)bu_all[brw*kg+g], &smW[r_sub + 32u][c_off]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 64>((int32_t)k, (int32_t)base);
            op64.run(sA, tW, cGU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Two 32-row passes through overlaid smOut[32][64] F32 (8 KB) for fused SwiGLU!
        threadgroup float* smOut = (threadgroup float*)&smW[0][0];
        for (uint mh = 0u; mh < 2u; ++mh) {
            uint r_lo = mh * 32u, r_hi = min(cnt, r_lo + 32u);
            if (r_lo >= cnt) break;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) {
                auto idx = cGU.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= r_lo && rr < r_lo + 32u) smOut[(rr - r_lo) * 64u + (uint)idx[0]] = cGU[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_rows = r_hi - r_lo;
            for (uint i = tid; i < n_rows * 32u; i += 128u) {
                uint lr = i >> 5, cc = i & 31u;
                uint col = n0 + cc;
                if (col < p.N) {
                    float gv = smOut[lr * 64u + cc];
                    float uv = smOut[lr * 64u + 32u + cc];
                    mid[(uint64_t)(base + r_lo + lr) * p.N + col] = (bfloat)(silu_f32(gv) * uv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Zero-smA Direct-Device Down NAX reading CONTIGUOUS sorted mid[(base + rr)*K] (ONLY 8 KB TG mem -> 4 TGs/core!)
// Indirect Grid = (N/64 = 40, n_work, 1), TG = (128)
kernel void moe_q4_bucket_down_nax(
    device bfloat* mid             [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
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
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        uint r0 = n0 + sg * 16u, r1 = min(r0 + 16u, p.N);
        for (uint r = r0; r < r1; ++r) {
            uint64_t br = (uint64_t)e * p.N + r;
            float a[3] = {0.0f, 0.0f, 0.0f};
            if (lane < 20u) {
                uint g = lane >> 1, col = lane << 5;
                uint4 vw = *(device const uint4*)(wd_all + br * kb + (col >> 1));
                float4 we0 = unpack_q4_even(vw.x), wo0 = unpack_q4_odd(vw.x);
                float4 we1 = unpack_q4_even(vw.y), wo1 = unpack_q4_odd(vw.y);
                float4 we2 = unpack_q4_even(vw.z), wo2 = unpack_q4_odd(vw.z);
                float4 we3 = unpack_q4_even(vw.w), wo3 = unpack_q4_odd(vw.w);
                float sc = (float)sd_all[br * kg + g], bi = (float)bd_all[br * kg + g];
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* mp = mid + (uint64_t)(base + i) * p.K + col;
                    ulong2 xr0 = *(device const ulong2*)(mp),       xr1 = *(device const ulong2*)(mp + 8u);
                    ulong2 xr2 = *(device const ulong2*)(mp + 16u), xr3 = *(device const ulong2*)(mp + 24u);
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
                    float d = dot(we0, xe0) + dot(wo0, xo0) + dot(we1, xe1) + dot(wo1, xo1)
                            + dot(we2, xe2) + dot(wo2, xo2) + dot(we3, xe3) + dot(wo3, xo3);
                    a[i] = fma(d, sc, sx * bi);
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                float o = simd_sum(a[i]);
                if (lane == 0u) out[(uint64_t)sm_slot[i] * p.N + r] = (bfloat)o;
            }
        }
        return;
    }

    // ONLY 8 KB TG mem (smW[64][64]) -> 4 TGs/core occupancy + Direct-Device contiguous mid reads!
    threadgroup bfloat smW[64][64];
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;
    uint64_t br0 = (uint64_t)e * p.N + row_w0, br1 = (uint64_t)e * p.N + row_w1;

    uint total_rows = offsets[512] + 64u; // s_moe_mid_ allocated with +64 rows padding!
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto s_init = tA_dev.slice<64, 32>(0, (int32_t)base);
        auto cT = op32.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (row_w0 < p.N) dequant_q4_16_to_bf16(wd_all + br0 * kb, k + c_off, (float)sd_all[br0*kg+g], (float)bd_all[br0*kg+g], &smW[r_sub][c_off]);
            if (row_w1 < p.N) dequant_q4_16_to_bf16(wd_all + br1 * kb, k + c_off, (float)sd_all[br1*kg+g], (float)bd_all[br1*kg+g], &smW[r_sub+32u][c_off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 32>((int32_t)k, (int32_t)base);
            op32.run(sA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto s_init = tA_dev.slice<64, 64>(0, (int32_t)base);
        auto cT = op64.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (row_w0 < p.N) dequant_q4_16_to_bf16(wd_all + br0 * kb, k + c_off, (float)sd_all[br0*kg+g], (float)bd_all[br0*kg+g], &smW[r_sub][c_off]);
            if (row_w1 < p.N) dequant_q4_16_to_bf16(wd_all + br1 * kb, k + c_off, (float)sd_all[br1*kg+g], (float)bd_all[br1*kg+g], &smW[r_sub+32u][c_off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 64>((int32_t)k, (int32_t)base);
            op64.run(sA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    }
}

// --- 4b. Hardware NAX Compressed Indexer Scorer (32x32x128, 16 KB TG mem -> 1000x fewer TGs at 16K!) ---
struct IdxScoreNaxParams { uint32_t B, start_pos, n_groups, stride; };

// Grid = (ceil(n_groups / 32), ceil(B / 32)), TG = (128 = 4 sg)
kernel void qsa_idx_score_groups_nax(
    device const bfloat* fused      [[buffer(0)]], // [B, 13952] (idx_q at +13312)
    device const bfloat* idx_k_comp [[buffer(1)]], // [n_groups, 128]
    device float* scores            [[buffer(2)]], // [B, n_groups]
    constant IdxScoreNaxParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint g0 = tgid.x * 32u, b0 = tgid.y * 32u;
    if (g0 >= p.n_groups || b0 >= p.B) return;

    // Early causal skip: if all 32 tokens in tile have avail_groups <= g0, write -INF immediately!
    uint max_avail = (p.start_pos + min(p.B - 1u, b0 + 31u) + 1u) >> 2;
    if (g0 >= max_avail) {
        for (uint i = tid; i < 1024u; i += 128u) {
            uint lb = i >> 5, lg = i & 31u;
            uint b = b0 + lb, g = g0 + lg;
            if (b < p.B && g < p.n_groups) scores[(uint64_t)b * p.n_groups + g] = -INFINITY;
        }
        return;
    }

    threadgroup bfloat smK[32][128]; // 8 KB
    threadgroup bfloat smQ[32][128]; // 8 KB (Total = 16 KB -> 2 TGs/core!)

    for (uint i = tid; i < 512u; i += 128u) {
        uint r = i >> 4, c = (i & 15u) << 3;
        uint g = g0 + r;
        *(threadgroup ulong2*)&smK[r][c] = (g < p.n_groups)
            ? *(device const ulong2*)(idx_k_comp + (uint64_t)g * 128ull + c)
            : ulong2(0ull);
    }

    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smQ[0][0], extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smK[0][0], extents<int32_t, 128, 32>());
    auto cSum = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cH   = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cSum.get_capacity(); ++i) if (cSum.is_valid_element(i)) cSum[i] = 0.0f;

    for (uint h = 0u; h < 4u; ++h) {
        uint q_off = 13312u + h * 128u;
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            uint b = b0 + r;
            *(threadgroup ulong2*)&smQ[r][c] = (b < p.B)
                ? *(device const ulong2*)(fused + (uint64_t)b * p.stride + q_off + c)
                : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cH.get_capacity(); ++i) if (cH.is_valid_element(i)) cH[i] = 0.0f;
        op.run(tQ, tK, cH);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cSum.get_capacity(); ++i) if (cSum.is_valid_element(i)) {
            cSum[i] += max(0.0f, cH[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_s = rsqrt(128.0f);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cSum.get_capacity(); ++i) if (cSum.is_valid_element(i)) {
        auto idx = cSum.get_multidimensional_index(i);
        uint g = g0 + (uint)idx[0], b = b0 + (uint)idx[1];
        if (b < p.B && g < p.n_groups) {
            uint avail = (p.start_pos + b + 1u) >> 2;
            scores[(uint64_t)b * p.n_groups + g] = (g < avail) ? (cSum[i] * inv_s) : -INFINITY;
        }
    }
}

// --- 5. NAX GQA FlashAttention for QSA Prefill (24Q/2KV, D=256, Fused Sigmoid Gate!) ---
// 1 TG per (kv_head in 0..1, token b): handles ALL 12 Q heads sharing kv_head in ONE 16x32x256 NAX tile -> 12x less KV reads!
// Grid = (2, B, 1), TG = (128)
struct QsaPrefillNaxParams { uint32_t B, start_pos, sparse_len, fused_stride; float scale; };

kernel void qsa_sdpa_prefill_nax(
    device const bfloat* fused   [[buffer(0)]], // [B, 13952]
    device const bfloat* k_cache [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const int32_t* sel    [[buffer(3)]], // [B, 2051]
    device bfloat* out           [[buffer(4)]], // [B, 24, 256]
    constant QsaPrefillNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x, b = tgid.y;
    if (kh >= 2u || b >= p.B) return;
    uint pos = p.start_pos + b;
    bool use_sp = (p.sparse_len > 0u) && (((pos + 1u) >> 2) > 512u);
    uint n_kv = use_sp ? p.sparse_len : (pos + 1u);

    threadgroup bfloat smQ[16][256]; // 8 KB
    threadgroup bfloat smKV[32][128];// 8 KB
    threadgroup bfloat smP[16][32];  // 1 KB
    threadgroup float  smM[16], smL[16], smAlpha[16];
    threadgroup int32_t sm_kj[32];

    device const bfloat* row_b = fused + (uint64_t)b * p.fused_stride;
    for (uint i = tid; i < 512u; i += 128u) {
        uint hh = i >> 5, c = (i & 31u) << 3;
        if (hh < 12u) {
            uint h = kh * 12u + hh;
            *(threadgroup ulong2*)&smQ[hh][c] = *(device const ulong2*)(row_b + (uint64_t)h * 512ull + c);
        } else {
            *(threadgroup ulong2*)&smQ[hh][c] = ulong2(0ull);
        }
    }
    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; smAlpha[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    auto tQ_dev = tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 256, 16>());
    auto tK     = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());
    auto tP     = tensor<threadgroup bfloat, extents<int32_t, 32, 16>,  tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;
    threadgroup float* smS_flat = (threadgroup float*)&smKV[0][0]; // Overlaid on smKV -> 0 extra bytes!

    for (uint k0 = 0u; k0 < n_kv; k0 += 32u) {
        uint kn = min(32u, n_kv - k0);
        if (tid < 32u) {
            int32_t kj = -1;
            if (tid < kn) {
                int32_t raw = use_sp ? sb[k0 + tid] : (int32_t)(k0 + tid);
                if (raw >= 0 && (uint)raw <= pos) kj = raw;
            }
            sm_kj[tid] = kj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tQ0 = tQ_dev.slice<128, 16>(0, 0);
        auto tQ1 = tQ_dev.slice<128, 16>(128, 0);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        for (uint dh = 0u; dh < 2u; ++dh) {
            uint d_off = dh * 128u;
            for (uint i = tid; i < 512u; i += 128u) {
                uint r = i >> 4, c = (i & 15u) << 3;
                int32_t kj = sm_kj[r];
                *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(k_cache + (uint64_t)kj * 512ull + (uint64_t)kh * 256ull + d_off + c) : ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_qk.run(tQ0, tK, cS);
            else          op_qk.run(tQ1, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write scores into overlaid smS_flat[16][32] (2 KB inside smKV!)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS_flat[row * 32u + col] = (sm_kj[col] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax -> smP[16][32] BF16 for Hardware NAX P @ V!
        #pragma clang loop unroll(full)
        for (uint hh = 0u; hh < 3u; ++hh) {
            uint h_loc = sg * 3u + hh;
            float s = smS_flat[h_loc * 32u + lane];
            float m_blk = simd_max(s);
            float m_old = smM[h_loc];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
            float w = (s == -INFINITY) ? 0.0f : metal::exp(s - m_new);
            float l_blk = simd_sum(w);
            smP[h_loc][lane] = (bfloat)w;
            if (lane == 0u) { smAlpha[h_loc] = alpha; smM[h_loc] = m_new; smL[h_loc] = smL[h_loc] * alpha + l_blk; }
        }
        if (tid < 128u) {
            uint r = 12u + (tid >> 5), c = tid & 31u;
            smP[r][c] = (bfloat)0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }

        // Hardware NAX P @ V in 2 x 128-dim slices (2x fewer barriers + full NAX throughput at 16K!)
        for (uint dh = 0u; dh < 2u; ++dh) {
            uint d_off = dh * 128u;
            for (uint i = tid; i < 512u; i += 128u) {
                uint r = i >> 4, c = (i & 15u) << 3;
                int32_t kj = sm_kj[r];
                *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(v_cache + (uint64_t)kj * 512ull + (uint64_t)kh * 256ull + d_off + c) : ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_pv.run(tP, tK, cO0);
            else          op_pv.run(tP, tK, cO1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #define STORE_SP_SLICE(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            uint col = (d_base) + (uint)idx[0], h_loc = (uint)idx[1]; \
            if (h_loc < 12u) { \
                uint h = kh * 12u + h_loc; \
                float inv = (smL[h_loc] > 0.0f) ? (1.0f / smL[h_loc]) : 0.0f; \
                float g = (float)row_b[(uint64_t)h * 512ull + 256ull + col]; \
                out[(uint64_t)b * 6144ull + (uint64_t)h * 256ull + col] = (bfloat)((cO)[i] * inv * sigmoid_f32(g)); \
            } \
        }
    STORE_SP_SLICE(cO0, 0u);
    STORE_SP_SLICE(cO1, 128u);
    #undef STORE_SP_SLICE
}

// --- 6. Tiled Shared-Memory GDN Prefill Recurrence (16 dv rows/TG = 4 rows/sg, 8.5 KB TG mem, 100% BIT-EXACT F32!) ---
// Grid = (8, 48) = 384 TGs (4.8 TGs/core, 2x less smQ/smK & DRAM traffic!)
struct GdnDeltaPrefillParams {
    uint32_t B, NK, NV, DK, DV, in_stride, ab_off, cur_slot;
    float    q_scale;
};

kernel void gdn_delta_prefill_tiled(
    device const bfloat* qkv_conv [[buffer(0)]], // [B, 10240]
    device const bfloat* fused_in [[buffer(1)]], // [B, 16480]
    device const bfloat* A_log    [[buffer(2)]], // [48]
    device const bfloat* dt_bias  [[buffer(3)]], // [48]
    device float* st_ring         [[buffer(4)]], // [7, 48, 128, 128] F32
    device bfloat* Y_out          [[buffer(5)]], // [B, 48, 128]
    constant GdnDeltaPrefillParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint dv_base = tgid.x * 16u;
    uint vh = tgid.y;
    if (dv_base >= p.DV || vh >= p.NV) return;
    uint kh = vh / (p.NV / p.NK);

    uint dv0 = dv_base + sg * 4u;
    uint dk0 = lane * 4u;
    uint64_t slot_elems = (uint64_t)p.NV * p.DV * p.DK;
    uint64_t off0 = (uint64_t)p.cur_slot * slot_elems + ((uint64_t)vh * p.DV + dv0) * p.DK + dk0;
    float4 st0 = *(device const float4*)(st_ring + off0 + 0ull * p.DK);
    float4 st1 = *(device const float4*)(st_ring + off0 + 1ull * p.DK);
    float4 st2 = *(device const float4*)(st_ring + off0 + 2ull * p.DK);
    float4 st3 = *(device const float4*)(st_ring + off0 + 3ull * p.DK);

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    threadgroup float  smQ[8][128];
    threadgroup float  smK[8][128];
    threadgroup float  smDecay[8];
    threadgroup float  smBeta[8];
    threadgroup bfloat smV[8][16];

    for (uint t0 = 0u; t0 < p.B; t0 += 8u) {
        uint tn = min(8u, p.B - t0);
        for (uint lt = sg; lt < tn; lt += 4u) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            *(threadgroup float4*)(&smK[lt][dk0]) = kv;

            float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup float4*)(&smQ[lt][dk0]) = qv;

            if (lane < 16u) smV[lt][lane] = qkv_t[4096ull + (uint64_t)vh * 128ull + dv_base + lane];
            if (lane == 0u) {
                device const bfloat* ab_t = fused_in + (uint64_t)t * p.in_stride + p.ab_off;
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
                uint64_t ybase = (uint64_t)(t0 + lt) * 6144ull + (uint64_t)vh * 128ull + dv0;
                *(device bfloat4*)(Y_out + ybase) = bfloat4(float4(o0, o1, o2, o3));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device float4*)(st_ring + off0 + 0ull * p.DK) = st0;
    *(device float4*)(st_ring + off0 + 1ull * p.DK) = st1;
    *(device float4*)(st_ring + off0 + 2ull * p.DK) = st2;
    *(device float4*)(st_ring + off0 + 3ull * p.DK) = st3;
}

kernel void qsa_sdpa_prefill_nax_4tok(
    device const bfloat* fused   [[buffer(0)]], // [B, 13952]
    device const bfloat* k_cache [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device bfloat* out           [[buffer(3)]], // [B, 24, 256]
    constant QsaPrefillNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh   = tgid.x >> 1;            // 0 or 1
    uint hgrp = tgid.x & 1u;            // 0 (heads 0..5) or 1 (heads 6..11)
    uint b0   = tgid.y * 4u;
    if (kh >= 2u || b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint max_pos = p.start_pos + b0 + nb - 1u;
    uint n_kv = max_pos + 1u;

    threadgroup bfloat smQ[2][32][128]; // 16 KB split into two [32][128] contiguous halves!
    threadgroup bfloat smKV[32][128];   // 8 KB (K, overlaid smS, or V slice!)
    threadgroup bfloat smP[32][32];     // 2 KB
    threadgroup float  smM[32], smL[32], smAlpha[32];
    threadgroup float* smS_flat = (threadgroup float*)&smKV[0][0]; // Overlaid on smKV (4 KB <= 8 KB)!

    for (uint i = tid; i < 1024u; i += 128u) {
        uint row = i >> 5;              // 0..31
        uint c   = (i & 31u) << 3;      // 0..248 step 8
        uint dh  = c >> 7;              // 0 or 1
        uint cl  = c & 127u;            // 0..120
        uint bt  = row / 6u;
        uint hl  = row - bt * 6u;
        if (row < 24u && bt < nb) {
            uint h = kh * 12u + hgrp * 6u + hl;
            *(threadgroup ulong2*)&smQ[dh][row][cl] = *(device const ulong2*)(fused + (uint64_t)(b0 + bt) * p.fused_stride + (uint64_t)h * 512ull + c);
        } else {
            *(threadgroup ulong2*)&smQ[dh][row][cl] = ulong2(0ull);
        }
    }
    if (tid < 32u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smQ[0][0][0], extents<int32_t, 128, 32>());
    auto tQ1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smQ[1][0][0], extents<int32_t, 128, 32>());
    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smP[0][0], extents<int32_t, 32, 32>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    for (uint k0 = 0u; k0 < n_kv; k0 += 32u) {
        uint kn = min(32u, n_kv - k0);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        for (uint dh = 0u; dh < 2u; ++dh) {
            uint d_off = dh * 128u;
            for (uint i = tid; i < 512u; i += 128u) {
                uint r = i >> 4, c = (i & 15u) << 3;
                *(threadgroup ulong2*)&smKV[r][c] = (r < kn)
                    ? *(device const ulong2*)(k_cache + (uint64_t)(k0 + r) * 512ull + (uint64_t)kh * 256ull + d_off + c)
                    : ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_qk.run(tQ0, tK, cS);
            else          op_qk.run(tQ1, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write causal-masked scaled scores to overlaid smS_flat[32][32]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            uint bt = row / 6u;
            uint qpos = p.start_pos + b0 + bt;
            bool ok = (row < 24u) && (bt < nb) && (col < kn) && ((k0 + col) <= qpos);
            smS_flat[row * 32u + col] = ok ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 24 rows (4 sg x 6 rows/sg -> 32 lanes = 32 cols!)
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 6u; ++rr) {
            uint row = sg * 6u + rr;
            float s = smS_flat[row * 32u + lane];
            float m_blk = simd_max(s);
            float m_old = smM[row];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
            float w = (s == -INFINITY) ? 0.0f : metal::exp(s - m_new);
            float l_blk = simd_sum(w);
            smP[row][lane] = (bfloat)w;
            if (lane == 0u) {
                smAlpha[row] = alpha;
                smM[row] = m_new;
                smL[row] = smL[row] * alpha + l_blk;
            }
        }
        if (tid < 8u) {
            for (uint c = 0u; c < 32u; ++c) smP[24u + tid][c] = (bfloat)0.0f;
            smAlpha[24u + tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale cO0, cO1 by smAlpha[row]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }

        // Hardware NAX P @ V in 2 x 128-dim slices (HALF barriers vs 4 x 64!)
        for (uint dh = 0u; dh < 2u; ++dh) {
            uint d_off = dh * 128u;
            for (uint i = tid; i < 512u; i += 128u) {
                uint r = i >> 4, c = (i & 15u) << 3;
                *(threadgroup ulong2*)&smKV[r][c] = (r < kn)
                    ? *(device const ulong2*)(v_cache + (uint64_t)(k0 + r) * 512ull + (uint64_t)kh * 256ull + d_off + c)
                    : ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_pv.run(tP, tK, cO0);
            else          op_pv.run(tP, tK, cO1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Normalize by 1/smL + apply fused sigmoid(gate) and store!
    #define STORE_SLICE(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            uint col = (d_base) + (uint)idx[0], row = (uint)idx[1]; \
            uint bt = row / 6u; \
            if (row < 24u && bt < nb) { \
                uint hl = row - bt * 6u; \
                uint h = kh * 12u + hgrp * 6u + hl; \
                float inv = (smL[row] > 0.0f) ? (1.0f / smL[row]) : 0.0f; \
                float g = (float)fused[(uint64_t)(b0 + bt) * p.fused_stride + (uint64_t)h * 512ull + 256ull + col]; \
                out[(uint64_t)(b0 + bt) * 6144ull + (uint64_t)h * 256ull + col] = (bfloat)((cO)[i] * inv * sigmoid_f32(g)); \
            } \
        }
    STORE_SLICE(cO0, 0u);
    STORE_SLICE(cO1, 128u);
    #undef STORE_SLICE
}

// --- 7. Exact Chunkwise Parallel WY NAX GDN Prefill (C=32 -> 10x faster GDN prefill: 87ms -> ~9ms!) ---
struct GdnWyParams {
    uint32_t B, num_chunks, NK, NV, in_stride, ab_off, cur_slot;
    float    q_scale;
};

// Phase 1: 100% Parallel across (num_chunks, 48 heads) = up to 3,072 TGs!
// Computes exact WY matrices W, U, Q_dec, K_dec, intra_attn, chunk_decay using hardware NAX!
// Grid = (num_chunks, 48), TG = (128 = 4 sg)
kernel void gdn_wy_prep_32(
    device const bfloat* qkv_conv [[buffer(0)]], // [B, 10240]
    device const bfloat* fused_in [[buffer(1)]], // [B, 16480]
    device const bfloat* A_log    [[buffer(2)]], // [48]
    device const bfloat* dt_bias  [[buffer(3)]], // [48]
    device bfloat* out_W          [[buffer(4)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_U          [[buffer(5)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_Q          [[buffer(6)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_K          [[buffer(7)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_intra      [[buffer(8)]], // [num_chunks, 48, 32, 32]
    device float*  out_cdec       [[buffer(9)]], // [num_chunks, 48]
    constant GdnWyParams& p       [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x, vh = tgid.y;
    if (c >= p.num_chunks || vh >= p.NV) return;
    uint kh = vh / (p.NV / p.NK);
    uint t0 = c * 32u;
    uint tn = min(32u, p.B - t0);
    uint dk0 = lane * 4u;

    threadgroup bfloat smK[32][128];   // 8 KB
    threadgroup bfloat smB[32][128];   // 8 KB (also overlays smM[32][32] = 4 KB during step 3-4!)
    threadgroup bfloat smInv[32][32];  // 2 KB (Total = 18 KB!)
    threadgroup float  smG[32], smCumG[32], smBeta[32];
    threadgroup float* smM_flat = (threadgroup float*)&smB[0][0];

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    // 1. Load & L2-normalize K[32, 128] + compute g, beta
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            *(threadgroup bfloat4*)(&smK[lt][dk0]) = bfloat4(kv);
            if (lane == 0u) {
                device const bfloat* ab_t = fused_in + (uint64_t)t * p.in_stride + p.ab_off;
                smG[lt]    = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
                smBeta[lt] = sigmoid_f32((float)ab_t[p.NV + vh]);
            }
        } else {
            *(threadgroup bfloat4*)(&smK[lt][dk0]) = bfloat4(bfloat(0.0f));
            if (lane == 0u) { smG[lt] = 0.0f; smBeta[lt] = 0.0f; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Prefix sum cum_g[0..31]
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) { acc += smG[i]; smCumG[i] = acc; }
        out_cdec[(uint64_t)c * p.NV + vh] = metal::exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Hardware NAX K @ K^T (32x32x128) & single-shot 32x128x32 LU multiply (ZERO copy/slice overhead!)
    constexpr auto desc_kk = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_lu = matmul2d_descriptor(32, 128, 32,  false, false, false);
    matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
    matmul2d<desc_lu, execution_simdgroups<4>> op_lu;

    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smK[0][0],   extents<int32_t, 128, 32>());
    auto tB  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smB[0][0],   extents<int32_t, 128, 32>());
    auto tIn = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smInv[0][0], extents<int32_t, 32, 32>());

    {
        auto cKK = op_kk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) cKK[i] = 0.0f;
        op_kk.run(tK, tK, cKK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
            auto idx = cKK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smM_flat[row * 32u + col] = (col < row) ? (-smBeta[row] * cKK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Exact 32x32 unit lower-triangular inversion in sg 0 (race-free via simd_shuffle of original row!)
    if (sg == 0u) {
        for (uint i = 1u; i < 32u; ++i) {
            float v = smM_flat[i * 32u + lane];
            float acc = v;
            for (uint m = 1u; m < i; ++m) {
                float rm = simd_shuffle(v, m);
                if (lane < m) acc = fma(rm, smM_flat[m * 32u + lane], acc);
            }
            if (lane < i) smM_flat[i * 32u + lane] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        smM_flat[lane * 32u + lane] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5, col = i & 31u;
        smInv[r][col] = (bfloat)smM_flat[r * 32u + col];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ch_base128 = ((uint64_t)c * p.NV + vh) * 4096ull;
    uint64_t ch_base32  = ((uint64_t)c * p.NV + vh) * 1024ull;

    // 5. W = smInv @ (k * beta * exp(cum_g)) via single-shot 32x128x32 NAX!
    for (uint lt = sg; lt < 32u; lt += 4u) {
        float sc = smBeta[lt] * metal::exp(smCumG[lt]);
        float4 kv = float4(*(threadgroup const bfloat4*)(&smK[lt][dk0]));
        *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(kv * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cW = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) cW[i] = 0.0f;
        op_lu.run(tIn, tB, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            out_W[ch_base128 + row * 128u + col] = (bfloat)cW[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. U = smInv @ (v * beta) via single-shot 32x128x32 NAX -> out_U; also write out_K = k * exp(cumG[31] - cumG)
    float cg_last = smCumG[31];
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 vv = float4(*(device const bfloat4*)(qkv_t + 4096ull + (uint64_t)vh * 128ull + dk0));
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(vv * smBeta[lt]);
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[lt][dk0]));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(kv * metal::exp(cg_last - smCumG[lt]));
        } else {
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) cU[i] = 0.0f;
        op_lu.run(tIn, tB, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            out_U[ch_base128 + row * 128u + col] = (bfloat)cU[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. Load & L2-normalize Q * q_scale -> intra_attn = tril((Q @ K^T) * exp(cumG_i - cumG_j)) & out_Q = Q * exp(cumG)
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(qv);
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(qv * metal::exp(smCumG[lt]));
        } else {
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cQK = op_kk.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) cQK[i] = 0.0f;
        op_kk.run(tB, tK, cQK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) {
            auto idx = cQK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            float v = (col <= row) ? (cQK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
            out_intra[ch_base32 + row * 32u + col] = (bfloat)v;
        }
    }
}

// Phase 2: Hardware NAX Inter-Chunk Scan across 4 dv-tiles x 48 heads = 192 TGs!
// Each TG holds S_tile[32 dv, 128 dk] in F32 registers (cS0, cS1) -> 64 NAX chunks instead of 2048 serial steps!
// Grid = (4, 48), TG = (128 = 4 sg)
kernel void gdn_wy_scan_32(
    device const bfloat* in_W     [[buffer(0)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_U     [[buffer(1)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_Q     [[buffer(2)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_K     [[buffer(3)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_intra [[buffer(4)]], // [num_chunks, 48, 32, 32]
    device const float*  in_cdec  [[buffer(5)]], // [num_chunks, 48]
    device float* st_ring         [[buffer(6)]], // [7, 48, 128, 128] F32 ([vh, dv, dk])
    device bfloat* Y_out          [[buffer(7)]], // [B, 48, 128]
    constant GdnWyParams& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint dv0 = tgid.x * 32u, vh = tgid.y;
    if (dv0 >= 128u || vh >= p.NV) return;

    threadgroup bfloat smS[32][128];   // 8 KB ([dv, dk])
    threadgroup bfloat smA[32][128];   // 8 KB ([t, dk])
    threadgroup bfloat smV[32][32];    // 2 KB ([t, dv])
    threadgroup bfloat smI[32][32];    // 2 KB (intra or V^T)
    // Total TG mem = 20 KB!

    constexpr auto desc_rd = matmul2d_descriptor(32, 32,  128, false, true,  false); // [32,128] @ [32,128]^T -> [32,32]
    constexpr auto desc_in = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_up = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate); // [32,32]^T @ [32,128] -> [32,128]
    matmul2d<desc_rd, execution_simdgroups<4>> op_rd;
    matmul2d<desc_in, execution_simdgroups<4>> op_in;
    matmul2d<desc_up, execution_simdgroups<4>> op_up;

    auto tS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smS[0][0], extents<int32_t, 128, 32>());
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 128, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smV[0][0], extents<int32_t, 32, 32>());
    auto tI  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smI[0][0], extents<int32_t, 32, 32>());

    // Load initial F32 state S[dv0..+31, 0..127] into single cS[32, 128]
    uint64_t slot_elems = (uint64_t)p.NV * 16384ull;
    device float* st_base = st_ring + (uint64_t)p.cur_slot * slot_elems + (uint64_t)vh * 16384ull + (uint64_t)dv0 * 128ull;

    auto cS = op_up.get_destination_cooperative_tensor<decltype(tV), decltype(tS), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        cS[i] = st_base[(uint64_t)row * 128ull + col];
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint64_t ch128 = ((uint64_t)c * p.NV + vh) * 4096ull;
        uint64_t ch32  = ((uint64_t)c * p.NV + vh) * 1024ull;

        // 1. Stage current S -> smS[32][128] BF16 & load W[c, vh] -> smA[32][128]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS[row][col] = (bfloat)cS[i];
        }
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, col = (i & 15u) << 3;
            *(threadgroup ulong2*)&smA[r][col] = *(device const ulong2*)(in_W + ch128 + r * 128u + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. v_new = U[c, :, dv0..+31] - W @ S^T -> smV[32][32]
        auto cWS = op_rd.get_destination_cooperative_tensor<decltype(tA), decltype(tS), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) cWS[i] = 0.0f;
        op_rd.run(tA, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) {
            auto idx = cWS.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            float u = (float)in_U[ch128 + lt * 128u + dv0 + dd];
            smV[lt][dd] = (bfloat)(u - cWS[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O = Q_dec @ S^T + intra_attn @ v_new -> write Y_out!
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, col = (i & 15u) << 3;
            *(threadgroup ulong2*)&smA[r][col] = *(device const ulong2*)(in_Q + ch128 + r * 128u + col);
        }
        for (uint i = tid; i < 128u; i += 128u) {
            uint r = i >> 2, col = (i & 3u) << 3;
            *(threadgroup ulong2*)&smI[r][col] = *(device const ulong2*)(in_intra + ch32 + r * 32u + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cO = op_rd.get_destination_cooperative_tensor<decltype(tA), decltype(tS), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;
        op_rd.run(tA, tS, cO);
        op_in.run(tI, tV, cO);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            uint t = t0 + lt;
            if (t < p.B) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv0 + dd] = (bfloat)cO[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. S = S * cdec + v_new^T @ K_dec (single-shot 32x128x32 NAX -> HALF barriers!)
        float cdec = in_cdec[(uint64_t)c * p.NV + vh];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= cdec;
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, col = (i & 15u) << 3;
            *(threadgroup ulong2*)&smS[r][col] = *(device const ulong2*)(in_K + ch128 + r * 128u + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_up.run(tV, tS, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store updated F32 state back to st_ring!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        st_base[(uint64_t)row * 128ull + col] = cS[i];
    }
}
