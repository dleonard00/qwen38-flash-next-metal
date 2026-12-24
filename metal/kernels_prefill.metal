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
// Safe when input has +64 rows padding! Grid = (ceil(N/64), ceil(M/64)), TG = (128 = 4 sg)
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

    uint m_pad = (p.M + 63u) & ~63u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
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

// Move 37 P8: Zero-smA Double-Buffered BM=128 BN=64 BK=64 with 8 Simdgroups (TG=256)!
// 128*64/256 = 32 F32 regs/thread (ZERO spill!), 16 KB smW[2], 1 dequant/thread, HALF W reads/FLOP!
// Safe when input has +128 rows padding! Grid = (ceil(N/64), ceil(M/128)), TG = (256 = 8 sg)
kernel void gemm_q8_nax_128x64_sg8(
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
    uint m0 = tgid.y * 128u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered

    uint m_pad = (p.M + 127u) & ~127u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW0    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA_init = tA_dev.slice<64, 128>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint rw = n0 + r_sub;

    // Prologue: dequant k=0 into smW[0] (1 call per thread!)
    if (rw < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw * p.K, c_off, (float)S[(uint64_t)rw * n_grp], (float)Bi[(uint64_t)rw * n_grp], &smW[0][r_sub][c_off]);
    else          { *(threadgroup ulong2*)&smW[0][r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[0][r_sub][c_off + 8u] = ulong2(0ull); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        uint kn = k + 64u;
        uint nxt = stage ^ 1u;
        if (kn < p.K) {
            uint gn = kn >> 6;
            if (rw < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw * p.K, kn + c_off, (float)S[(uint64_t)rw * n_grp + gn], (float)Bi[(uint64_t)rw * n_grp + gn], &smW[nxt][r_sub][c_off]);
            else          { *(threadgroup ulong2*)&smW[nxt][r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[nxt][r_sub][c_off + 8u] = ulong2(0ull); }
        }
        auto s0 = tA_dev.slice<64, 128>((int32_t)k, (int32_t)m0);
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

// Move 37 R3: Zero-smA True BM=128 Single-Buffered (8 KB smW) Hardware NAX Q8 g=64 GEMM (2x fewer W reads & dequants!)
// Safe when (p.M & 127u) == 0u! Grid = (ceil(N/64), M/128), TG = (128 = 4 sg)
kernel void gemm_q8_nax_128x64_m128(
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
    uint m0 = tgid.y * 128u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[64][64]; // 8 KB single-buffered!
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_init = tA_dev.slice<64, 64>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }

    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint rw0 = n0 + r_sub, rw1 = rw0 + 32u;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint g = k >> 6;
        if (rw0 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw0 * p.K, k + c_off, (float)S[(uint64_t)rw0*n_grp+g], (float)Bi[(uint64_t)rw0*n_grp+g], &smW[r_sub][c_off]);
        else           { *(threadgroup ulong2*)&smW[r_sub][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off+8u]=ulong2(0ull); }
        if (rw1 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw1 * p.K, k + c_off, (float)S[(uint64_t)rw1*n_grp+g], (float)Bi[(uint64_t)rw1*n_grp+g], &smW[r_sub+32u][c_off]);
        else           { *(threadgroup ulong2*)&smW[r_sub+32u][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub+32u][c_off+8u]=ulong2(0ull); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto s0 = tA_dev.slice<64, 64>((int32_t)k, (int32_t)m0);
        auto s1 = tA_dev.slice<64, 64>((int32_t)k, (int32_t)(m0 + 64u));
        op.run(s0, tW, c0);
        op.run(s1, tW, c1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1];
            if (col < p.N) {
                if (r0 < p.M)       Cf[(uint64_t)r0 * p.N + col] = c0[i];
                if (r0 + 64u < p.M) Cf[(uint64_t)(r0 + 64u) * p.N + col] = c1[i];
            }
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool do_silu = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1];
            if (col < p.N) {
                if (r0 < p.M)       Cb[(uint64_t)r0 * p.N + col] = (bfloat)(do_silu ? silu_f32(c0[i] * 0.25f) : c0[i]);
                if (r0 + 64u < p.M) Cb[(uint64_t)(r0 + 64u) * p.N + col] = (bfloat)(do_silu ? silu_f32(c1[i] * 0.25f) : c1[i]);
            }
        }
    }
}

// Move 37 R3: Fused Zero-smA Hardware NAX HC mix_up [10240, 320] + sigmoid + reduce -> s_x_ [M, 2560]!
// BM=32, BN=64 -> cS + cTot = 32 F32 regs/thread (ZERO spill!), 8 KB smW (4 TGs/core!), ZERO s_hc_up_ DRAM (-8.14 GB at B=2048!)
// Safe when (M & 31u) == 0u! Grid = (2560/64 = 40, M/32), TG = (128 = 4 sg)
kernel void hc_mix_up_reduce_nax(
    device bfloat* hc_down          [[buffer(0)]], // [M, 320]
    device const bfloat* hc_normed  [[buffer(1)]], // [M, 10240]
    device const uchar* W           [[buffer(2)]], // [10240, 320] Q8
    device const bfloat* S          [[buffer(3)]], // [10240, 5]
    device const bfloat* Bi         [[buffer(4)]], // [10240, 5]
    device bfloat* out              [[buffer(5)]], // [M, 2560]
    constant uint32_t& M            [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = stripe_tile_id(tgid.x, 40u) * 64u;
    if (m0 >= M || n0 >= 2560u) return;

    threadgroup bfloat smW[64][64]; // 8 KB -> 4 TGs/core!
    auto tD_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(hc_down, dextents<int32_t, 2>(320, (int32_t)M));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tD_init = tD_dev.slice<64, 32>(0, (int32_t)m0);
    auto cTot = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW), float>();
    auto cS   = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) cTot[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48

    for (uint s = 0u; s < 4u; ++s) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        uint rw0 = s * 2560u + n0 + r_sub;
        uint rw1 = rw0 + 32u;
        for (uint k = 0u; k < 320u; k += 64u) {
            uint g = k >> 6;
            dequant_q8_16_to_bf16(W + (uint64_t)rw0 * 320ull, k + c_off, (float)S[(uint64_t)rw0 * 5ull + g], (float)Bi[(uint64_t)rw0 * 5ull + g], &smW[r_sub][c_off]);
            dequant_q8_16_to_bf16(W + (uint64_t)rw1 * 320ull, k + c_off, (float)S[(uint64_t)rw1 * 5ull + g], (float)Bi[(uint64_t)rw1 * 5ull + g], &smW[r_sub + 32u][c_off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sD = tD_dev.slice<64, 32>((int32_t)k, (int32_t)m0);
            op.run(sD, tW, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            float hn = (float)hc_normed[(uint64_t)row * 10240ull + (uint64_t)s * 2560ull + col];
            cTot[i] = fma(hn, sigmoid_f32((float)(bfloat)cS[i]), cTot[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) {
        auto idx = cTot.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        out[(uint64_t)row * 2560ull + col] = (bfloat)(cTot[i] * 0.25f);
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

// Move 37 R3: Ultra-Compact 6 KB Small-Batch Hardware NAX Q8 g=64 GEMM (16x32x64 -> 80 TGs on N=2560, 5 TGs/core, single W read for B=8..16!)
// Grid = (ceil(N/32), ceil(M/16)), TG = (128 = 4 sg)
kernel void gemm_q8_nax_16x32(
    device const bfloat* A  [[buffer(0)]], // [M, K]
    device const uchar* W   [[buffer(1)]], // [N, K] U8
    device const bfloat* S  [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi [[buffer(3)]], // [N, K/64]
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint m0 = tgid.y * 16u, n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smA[16][64]; // 2 KB
    threadgroup bfloat smW[32][64]; // 4 KB (Total = 6 KB -> 5+ TGs/core!)

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 16>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..31 (32 rows * 4 threads/row = 128!)
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint a_row = tid >> 3;          // 0..15
    uint a_col = (tid & 7u) << 3;   // 0, 8, ..., 56
    uint n_grp = p.K >> 6;
    uint row_a = m0 + a_row;
    uint row_w = n0 + r_sub;

    for (uint k = 0u; k < p.K; k += 64u) {
        if (row_a < p.M) {
            *(threadgroup ulong2*)&smA[a_row][a_col] = *(device const ulong2*)(A + (uint64_t)row_a * p.K + k + a_col);
        } else {
            *(threadgroup ulong2*)&smA[a_row][a_col] = ulong2(0ull);
        }
        uint g = k >> 6;
        if (row_w < p.N) {
            dequant_q8_16_to_bf16(W + (uint64_t)row_w * p.K, k + c_off, (float)S[(uint64_t)row_w * n_grp + g], (float)Bi[(uint64_t)row_w * n_grp + g], &smW[r_sub][c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull);
        }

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

    uint total_rows = offsets[512] + 64u;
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

// Move 37 P8: BM=128 TG=256 (8 sg) Stacked Gate+Up Q4 MoE NAX (8 KB smW, 1 dequant/thread, ZERO spill, HALF W reads at B=4096!)
// Indirect Grid = (N/32 = 20, n_work, 1), TG = (256)
kernel void moe_q4_bucket_gu_swiglu_nax_128(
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
    uint cnt = min(128u, end - base);
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        if (sg < 4u) {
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
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // 8 KB
    uint r_sub = tid >> 2;          // 0..63 (0..31 = Gate, 32..63 = Up!)
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    bool is_up = (r_sub >= 32u);
    uint row_w = n0 + (r_sub & 31u);
    uint64_t brw = (uint64_t)e * p.N + row_w;
    uint total_rows = offsets[512] + 128u;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define DEQUANT_GU_128(k_val) do { \
        uint g = (k_val) >> 6; \
        if (row_w < p.N) { \
            if (!is_up) dequant_q4_16_to_bf16(wg_all + brw * kb, (k_val) + c_off, (float)sg_all[brw * kg + g], (float)bg_all[brw * kg + g], &smW[r_sub][c_off]); \
            else        dequant_q4_16_to_bf16(wu_all + brw * kb, (k_val) + c_off, (float)su_all[brw * kg + g], (float)bu_all[brw * kg + g], &smW[r_sub][c_off]); \
        } \
    } while (0)

    #define SWIGLU_FLUSH_PASSES(cGU, n_passes) do { \
        threadgroup float* smOut = (threadgroup float*)&smW[0][0]; \
        for (uint mh = 0u; mh < (n_passes); ++mh) { \
            uint r_lo = mh * 32u, r_hi = min(cnt, r_lo + 32u); \
            if (r_lo >= cnt) break; \
            _Pragma("clang loop unroll(full)") \
            for (uint16_t i = 0; i < (cGU).get_capacity(); ++i) if ((cGU).is_valid_element(i)) { \
                auto idx = (cGU).get_multidimensional_index(i); \
                uint rr = (uint)idx[1]; \
                if (rr >= r_lo && rr < r_lo + 32u) smOut[(rr - r_lo) * 64u + (uint)idx[0]] = (cGU)[i]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint n_rows = r_hi - r_lo; \
            for (uint i = tid; i < n_rows * 32u; i += 256u) { \
                uint lr = i >> 5, cc = i & 31u; \
                uint col = n0 + cc; \
                if (col < p.N) { \
                    float gv = smOut[lr * 64u + cc]; \
                    float uv = smOut[lr * 64u + 32u + cc]; \
                    mid[(uint64_t)(base + r_lo + lr) * p.N + col] = (bfloat)(silu_f32(gv) * uv); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)

    if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<8>> op32;
        auto s_init = tA_dev.slice<64, 32>(0, (int32_t)base);
        auto cGU = op32.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            DEQUANT_GU_128(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 32>((int32_t)k, (int32_t)base);
            op32.run(sA, tW, cGU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        SWIGLU_FLUSH_PASSES(cGU, 1u);
    } else if (cnt <= 64u) {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<8>> op64;
        auto s_init = tA_dev.slice<64, 64>(0, (int32_t)base);
        auto cGU = op64.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            DEQUANT_GU_128(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 64>((int32_t)k, (int32_t)base);
            op64.run(sA, tW, cGU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        SWIGLU_FLUSH_PASSES(cGU, 2u);
    } else {
        constexpr auto desc128 = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc128, execution_simdgroups<8>> op128;
        auto s_init = tA_dev.slice<64, 128>(0, (int32_t)base);
        auto cGU = op128.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            DEQUANT_GU_128(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA_dev.slice<64, 128>((int32_t)k, (int32_t)base);
            op128.run(sA, tW, cGU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        SWIGLU_FLUSH_PASSES(cGU, 4u);
    }
    #undef DEQUANT_GU_128
    #undef SWIGLU_FLUSH_PASSES
}

// Move 37 P8: BM=128 TG=256 (8 sg) Down Q4 MoE NAX (8.5 KB TG mem, 1 dequant/thread, ZERO spill!)
// Indirect Grid = (N/64 = 40, n_work, 1), TG = (256)
kernel void moe_q4_bucket_down_nax_128(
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
    uint cnt = min(128u, end - base);
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[128];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        if (sg < 4u) {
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
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // 8 KB
    uint r_sub = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint row_w = n0 + r_sub;
    uint64_t br = (uint64_t)e * p.N + row_w;
    uint total_rows = offsets[512] + 128u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define RUN_DOWN_128(BM_VAL) do { \
        constexpr auto descD = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<descD, execution_simdgroups<8>> opD; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cT = opD.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint g = k >> 6; \
            if (row_w < p.N) dequant_q4_16_to_bf16(wd_all + br * kb, k + c_off, (float)sd_all[br * kg + g], (float)bd_all[br * kg + g], &smW[r_sub][c_off]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            opD.run(sA, tW, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1]; \
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i]; \
        } \
    } while (0)

    if (cnt <= 32u)      { RUN_DOWN_128(32); }
    else if (cnt <= 64u) { RUN_DOWN_128(64); }
    else                 { RUN_DOWN_128(128); }
    #undef RUN_DOWN_128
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

// Move 37 P8: Direct-Device tK 64x64x128 Hardware NAX Indexer Scorer (TG=256, ZERO smK copy, 4x FLOPs/barrier!)
// Safe with +64 rows padding on idx_k_comp! Grid = (ceil(n_groups / 64), ceil(B / 64)), TG = (256 = 8 sg)
kernel void qsa_idx_score_groups_nax_dd64(
    device const bfloat* fused      [[buffer(0)]], // [B, 13952] (idx_q at +13312)
    device bfloat* idx_k_comp       [[buffer(1)]], // [n_groups (+64 pad), 128]
    device float* scores            [[buffer(2)]], // [B, n_groups]
    constant IdxScoreNaxParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint g0 = tgid.x * 64u, b0 = tgid.y * 64u;
    if (g0 >= p.n_groups || b0 >= p.B) return;

    uint max_avail = (p.start_pos + min(p.B - 1u, b0 + 63u) + 1u) >> 2;
    if (g0 >= max_avail) {
        for (uint i = tid; i < 4096u; i += 256u) {
            uint lb = i >> 6, lg = i & 63u;
            uint b = b0 + lb, g = g0 + lg;
            if (b < p.B && g < p.n_groups) scores[(uint64_t)b * p.n_groups + g] = -INFINITY;
        }
        return;
    }

    threadgroup bfloat smQ[64][128]; // 16 KB (ZERO smK!)
    uint g_pad = (p.n_groups + 63u) & ~63u;
    auto tQ     = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(&smQ[0][0], extents<int32_t, 128, 64>());
    auto tK_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(idx_k_comp, dextents<int32_t, 2>(128, (int32_t)g_pad));
    auto tK     = tK_dev.slice<128, 64>(0, (int32_t)g0);

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cSum = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cH   = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cSum.get_capacity(); ++i) if (cSum.is_valid_element(i)) cSum[i] = 0.0f;

    for (uint h = 0u; h < 4u; ++h) {
        uint q_off = 13312u + h * 128u;
        for (uint i = tid; i < 1024u; i += 256u) {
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

    // Move 37 R3: 256-wide burst smKV[2][32][128] (16 KB) + separate smS[16][32] (2 KB) = 27.3 KB <= 32 KB (STILL 1 TG/core!)
    // Cuts barriers per K-tile from 10 -> 4 (2.5x fewer barriers) & doubles sparse KV DRAM burst MLP!
    threadgroup bfloat smQ[16][256];     // 8 KB
    threadgroup bfloat smKV0[32][128];   // 8 KB (d=0..127)
    threadgroup bfloat smKV1[32][128];   // 8 KB (d=128..255)
    threadgroup float  smS_flat[16 * 32];// 2 KB
    threadgroup bfloat smP[16][32];      // 1 KB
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
    auto tK0    = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV0[0][0], extents<int32_t, 128, 32>());
    auto tK1    = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV1[0][0], extents<int32_t, 128, 32>());
    auto tP     = tensor<threadgroup bfloat, extents<int32_t, 32, 16>,  tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;
    auto tQ0 = tQ_dev.slice<128, 16>(0, 0);
    auto tQ1 = tQ_dev.slice<128, 16>(128, 0);

    // Preload sm_kj for k0 = 0
    if (tid < 32u) {
        int32_t kj = -1;
        if (tid < n_kv) {
            int32_t raw = use_sp ? sb[tid] : (int32_t)tid;
            if (raw >= 0 && (uint)raw <= pos) kj = raw;
        }
        sm_kj[tid] = kj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < n_kv; k0 += 32u) {
        // Phase 1: Full 256-dim contiguous burst K load (1 barrier!)
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_kj[r];
            if (kj >= 0) {
                uint64_t base_k = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(k_cache + base_k + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(k_cache + base_k + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Back-to-back NAX Q@K^T + write separate smS_flat (1 barrier!)
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ0, tK0, cS);
        op_qk.run(tQ1, tK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS_flat[row * 32u + col] = (sm_kj[col] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Online softmax (smS -> smP) OVERLAPPED with full 256-dim burst V load (smKV0/1 are dead!) (1 barrier!)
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
        { uint r = 12u + (tid >> 5), c = tid & 31u; smP[r][c] = (bfloat)0.0f; }
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_kj[r];
            if (kj >= 0) {
                uint64_t base_v = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(v_cache + base_v + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(v_cache + base_v + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: Rescale + Back-to-back NAX P@V + prefetch next sm_kj (1 barrier!)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }
        op_pv.run(tP, tK0, cO0);
        op_pv.run(tP, tK1, cO1);
        uint k_nxt = k0 + 32u;
        if (k_nxt < n_kv && tid < 32u) {
            int32_t kj = -1;
            if (k_nxt + tid < n_kv) {
                int32_t raw = use_sp ? sb[k_nxt + tid] : (int32_t)(k_nxt + tid);
                if (raw >= 0 && (uint)raw <= pos) kj = raw;
            }
            sm_kj[tid] = kj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Move 37 R3+P8: Zero-RSS-Overhead Split-KV=4 NAX QSA Prefill with 256-wide 4-barrier burst!
// Grid = (2 * 4 = 8, sp_n, 1), TG = (128); writes partial F32 O & (m,l) into idle s_moe_out_!
kernel void qsa_sdpa_prefill_nax_splitkv(
    device const bfloat* fused   [[buffer(0)]], // [B, 13952]
    device const bfloat* k_cache [[buffer(1)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const int32_t* sel    [[buffer(3)]], // [B, 2051]
    device float* part_o         [[buffer(4)]], // [B, 4, 24, 256] F32
    device float* part_ml        [[buffer(5)]], // [B, 4, 24, 2] F32
    constant QsaPrefillNaxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x >> 2;          // 0 or 1
    uint sp = tgid.x & 3u;          // 0..3
    uint b  = tgid.y;
    if (kh >= 2u || b >= p.B) return;
    uint pos = p.start_pos + b;
    bool use_sp = (p.sparse_len > 0u) && (((pos + 1u) >> 2) > 512u);
    uint n_kv = use_sp ? p.sparse_len : (pos + 1u);
    uint chunk_k = (((n_kv + 3u) >> 2) + 31u) & ~31u;
    uint k_beg = sp * chunk_k;
    uint k_end = min(n_kv, k_beg + chunk_k);

    threadgroup bfloat smQ[16][256];     // 8 KB
    threadgroup bfloat smKV0[32][128];   // 8 KB (d=0..127)
    threadgroup bfloat smKV1[32][128];   // 8 KB (d=128..255)
    threadgroup float  smS_flat[16 * 32];// 2 KB
    threadgroup bfloat smP[16][32];      // 1 KB
    threadgroup float  smM[16], smL[16], smAlpha[16];
    threadgroup int32_t sm_kj[32];

    if (k_beg >= k_end) {
        if (tid < 12u) {
            uint h = kh * 12u + tid;
            uint64_t ml_off = (((uint64_t)b * 4ull + sp) * 24ull + h) * 2ull;
            part_ml[ml_off + 0u] = -INFINITY;
            part_ml[ml_off + 1u] = 0.0f;
        }
        return;
    }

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
    auto tK0    = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV0[0][0], extents<int32_t, 128, 32>());
    auto tK1    = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV1[0][0], extents<int32_t, 128, 32>());
    auto tP     = tensor<threadgroup bfloat, extents<int32_t, 32, 16>,  tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;
    auto tQ0 = tQ_dev.slice<128, 16>(0, 0);
    auto tQ1 = tQ_dev.slice<128, 16>(128, 0);

    if (tid < 32u) {
        int32_t kj = -1;
        if (k_beg + tid < k_end) {
            int32_t raw = use_sp ? sb[k_beg + tid] : (int32_t)(k_beg + tid);
            if (raw >= 0 && (uint)raw <= pos) kj = raw;
        }
        sm_kj[tid] = kj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_kj[r];
            if (kj >= 0) {
                uint64_t base_k = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(k_cache + base_k + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(k_cache + base_k + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ0, tK0, cS);
        op_qk.run(tQ1, tK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS_flat[row * 32u + col] = (sm_kj[col] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
        { uint r = 12u + (tid >> 5), c = tid & 31u; smP[r][c] = (bfloat)0.0f; }
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_kj[r];
            if (kj >= 0) {
                uint64_t base_v = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(v_cache + base_v + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(v_cache + base_v + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }
        op_pv.run(tP, tK0, cO0);
        op_pv.run(tP, tK1, cO1);
        uint k_nxt = k0 + 32u;
        if (k_nxt < k_end && tid < 32u) {
            int32_t kj = -1;
            if (k_nxt + tid < k_end) {
                int32_t raw = use_sp ? sb[k_nxt + tid] : (int32_t)(k_nxt + tid);
                if (raw >= 0 && (uint)raw <= pos) kj = raw;
            }
            sm_kj[tid] = kj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 12u) {
        uint h = kh * 12u + tid;
        uint64_t ml_off = (((uint64_t)b * 4ull + sp) * 24ull + h) * 2ull;
        part_ml[ml_off + 0u] = smM[tid];
        part_ml[ml_off + 1u] = smL[tid];
    }
    uint64_t sp_base = ((uint64_t)b * 4ull + sp) * 6144ull;
    #define STORE_SK_SLICE(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            uint col = (d_base) + (uint)idx[0], h_loc = (uint)idx[1]; \
            if (h_loc < 12u) { \
                uint h = kh * 12u + h_loc; \
                part_o[sp_base + (uint64_t)h * 256ull + col] = (cO)[i]; \
            } \
        }
    STORE_SK_SLICE(cO0, 0u);
    STORE_SK_SLICE(cO1, 128u);
    #undef STORE_SK_SLICE
}

// Merge 4 Split-KV partials + fused sigmoid gate -> BF16 out[B, 24, 256]
// Grid = (24, sp_n, 1), TG = (256)
kernel void qsa_sdpa_splitkv_merge(
    device const float* part_o   [[buffer(0)]],
    device const float* part_ml  [[buffer(1)]],
    device const bfloat* fused   [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant QsaPrefillNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= 24u || b >= p.B) return;
    float m[4], l[4];
    float m_max = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        uint64_t off = (((uint64_t)b * 4ull + s) * 24ull + h) * 2ull;
        m[s] = part_ml[off + 0u];
        l[s] = part_ml[off + 1u];
        m_max = max(m_max, m[s]);
    }
    float acc = 0.0f, l_tot = 0.0f;
    if (m_max > -INFINITY) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            if (m[s] > -INFINITY) {
                float w = metal::exp(m[s] - m_max);
                l_tot += l[s] * w;
                acc = fma(part_o[((uint64_t)b * 4ull + s) * 6144ull + (uint64_t)h * 256ull + tid], w, acc);
            }
        }
    }
    float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float g = (float)fused[(uint64_t)b * p.fused_stride + (uint64_t)h * 512ull + 256ull + tid];
    out[(uint64_t)b * 6144ull + (uint64_t)h * 256ull + tid] = (bfloat)(acc * inv * sigmoid_f32(g));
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
            float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2((m_old - m_new) * 1.44269504089f);
            float w = (s == -INFINITY) ? 0.0f : metal::fast::exp2((s - m_new) * 1.44269504089f);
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

// ============================================================================
// Move 37 P8: Ultra-Lean Direct-Device GDN WY Prefill (C=32 10 KB & C=64 12 KB!)
// ============================================================================

// C=32 Phase 1 (16.4 KB aliased TG SRAM, parallel prefix sum + parallel 32-col inversion!)
// Grid = (num_chunks, 48), TG = (128 = 4 sg)
kernel void gdn_wy_prep_32_fast(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* fused_in [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device bfloat* out_W          [[buffer(4)]],
    device bfloat* out_U          [[buffer(5)]],
    device bfloat* out_Q          [[buffer(6)]],
    device bfloat* out_K          [[buffer(7)]],
    device bfloat* out_intra      [[buffer(8)]],
    device float*  out_cdec       [[buffer(9)]],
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

    threadgroup uint  smK_raw[2048]; // 8 KB
    threadgroup uint  smB_raw[2048]; // 8 KB (then aliased smM[0..4KB] + smInv[4KB..6KB]!)
    threadgroup float smCumG[32], smBeta[32];
    threadgroup bfloat* smK = (threadgroup bfloat*)smK_raw;
    threadgroup bfloat* smB = (threadgroup bfloat*)smB_raw;

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    // 1. Parallel simd prefix sum for cum_g + beta (sg 0!)
    if (sg == 0u) {
        float g_v = 0.0f, b_v = 0.0f;
        if (lane < tn) {
            device const bfloat* ab_t = fused_in + (uint64_t)(t0 + lane) * p.in_stride + p.ab_off;
            g_v = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
            b_v = sigmoid_f32((float)ab_t[p.NV + vh]);
        }
        float cg = simd_prefix_inclusive_sum(g_v);
        smCumG[lane] = cg;
        smBeta[lane] = b_v;
        if (lane == 31u) out_cdec[(uint64_t)c * p.NV + vh] = metal::exp(cg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ch_base128 = ((uint64_t)c * p.NV + vh) * 4096ull;
    uint64_t ch_base32  = ((uint64_t)c * p.NV + vh) * 1024ull;
    float cg_last = smCumG[31];

    // 2. Load & L2-norm K -> smK & Q*q_scale -> smB, write out_Q & out_K simultaneously!
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(kv);
            *(threadgroup bfloat4*)(smB + lt * 128u + dk0) = bfloat4(qv);
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(qv * metal::exp(smCumG[lt]));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(kv * metal::exp(cg_last - smCumG[lt]));
        } else {
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(smB + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_kk = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_lu = matmul2d_descriptor(32, 128, 32,  false, false, false);
    matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
    matmul2d<desc_lu, execution_simdgroups<4>> op_lu;
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smK, extents<int32_t, 128, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());

    // 3. Q @ K^T -> out_intra, then K @ K^T -> cKK!
    {
        auto cQK = op_kk.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        op_kk.run(tB, tK, cQK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) {
            auto idx = cQK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            float v = (col <= row) ? (cQK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
            out_intra[ch_base32 + row * 32u + col] = (bfloat)v;
        }
    }
    auto cKK = op_kk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op_kk.run(tK, tK, cKK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Overlay smM_flat (4 KB) + smInv (2 KB) on dead smB (8 KB)!
    threadgroup float*  smM_flat = (threadgroup float*)smB_raw;
    threadgroup bfloat* smInv    = (threadgroup bfloat*)(smB_raw + 1024);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
        auto idx = cKK.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        smM_flat[row * 32u + col] = (col < row) ? (-smBeta[row] * cKK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 32-column exact inversion in sg 0 OVERLAPPED with smK *= beta * exp(cumG)!
    if (sg == 0u) {
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smM_flat[i * 32u + m], m_col[m], acc);
            m_col[i] = acc;
        }
        for (uint i = 0u; i < 32u; ++i) smInv[i * 32u + j] = (bfloat)m_col[i];
    }
    for (uint lt = sg; lt < 32u; lt += 4u) {
        float sc = smBeta[lt] * metal::exp(smCumG[lt]);
        threadgroup bfloat4* kp = (threadgroup bfloat4*)(smK + lt * 128u + dk0);
        *kp = bfloat4(float4(*kp) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. W = smInv @ smK -> out_W!
    auto tIn = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smInv, extents<int32_t, 32, 32>());
    {
        auto cW = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tK), float>();
        op_lu.run(tIn, tK, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            out_W[ch_base128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Load V * beta -> smK & compute U = smInv @ smK -> out_U!
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            device const bfloat* qkv_t = qkv_conv + (uint64_t)(t0 + lt) * 10240ull;
            float4 vv = float4(*(device const bfloat4*)(qkv_t + 4096ull + (uint64_t)vh * 128ull + dk0));
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(vv * smBeta[lt]);
        } else {
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tK), float>();
        op_lu.run(tIn, tK, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            out_U[ch_base128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[i];
        }
    }
}

// C=32 Phase 2: Ultra-Lean 10 KB Direct-Device NAX Scan (3x occupancy, ONLY 2 barriers/chunk!)
// Grid = (4, 48), TG = (128 = 4 sg)
kernel void gdn_wy_scan_32_dd(
    device bfloat* in_W           [[buffer(0)]],
    device const bfloat* in_U     [[buffer(1)]],
    device bfloat* in_Q           [[buffer(2)]],
    device bfloat* in_K           [[buffer(3)]],
    device bfloat* in_intra       [[buffer(4)]],
    device const float*  in_cdec  [[buffer(5)]],
    device float* st_ring         [[buffer(6)]],
    device bfloat* Y_out          [[buffer(7)]],
    constant GdnWyParams& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint dv0 = tgid.x * 32u, vh = tgid.y;
    if (dv0 >= 128u || vh >= p.NV) return;

    threadgroup bfloat smS[32][128]; // 8 KB
    threadgroup bfloat smV[32][32];  // 2 KB -> ONLY 10 KB TOTAL!

    constexpr auto desc_rd = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_in = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_up = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_rd, execution_simdgroups<4>> op_rd;
    matmul2d<desc_in, execution_simdgroups<4>> op_in;
    matmul2d<desc_up, execution_simdgroups<4>> op_up;

    auto tS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smS[0][0], extents<int32_t, 128, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smV[0][0], extents<int32_t, 32, 32>());
    auto tDK = tensor<device bfloat,      extents<int32_t, 128, 32>, tensor_inline>(in_K,       extents<int32_t, 128, 32>());

    uint64_t slot_elems = (uint64_t)p.NV * 16384ull;
    device float* st_base = st_ring + (uint64_t)p.cur_slot * slot_elems + (uint64_t)vh * 16384ull + (uint64_t)dv0 * 128ull;

    auto cS = op_up.get_destination_cooperative_tensor<decltype(tV), decltype(tDK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        cS[i] = st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]];
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint64_t ch128 = ((uint64_t)c * p.NV + vh) * 4096ull;
        uint64_t ch32  = ((uint64_t)c * p.NV + vh) * 1024ull;

        // 1. Snapshot F32 cS -> BF16 smS (Barrier 1)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = (bfloat)cS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Direct-Device W @ S^T -> smV = U - W@S^T, AND Q @ S^T (reads smS before next barrier!)
        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_W + ch128, extents<int32_t, 128, 32>());
        auto cWS = op_rd.get_destination_cooperative_tensor<decltype(tW), decltype(tS), float>();
        op_rd.run(tW, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) {
            auto idx = cWS.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            smV[lt][dd] = (bfloat)((float)in_U[ch128 + lt * 128u + dv0 + dd] - cWS[i]);
        }

        auto tQ = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_Q + ch128, extents<int32_t, 128, 32>());
        auto cQS = op_rd.get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
        op_rd.run(tQ, tS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2: smV ready, smS dead!

        // 3. O = cQS + Direct-Device intra @ smV -> write Y_out!
        auto tI = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(in_intra + ch32, extents<int32_t, 32, 32>());
        auto cO = op_in.get_destination_cooperative_tensor<decltype(tI), decltype(tV), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = cQS[i];
        op_in.run(tI, tV, cO);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            uint t = t0 + lt;
            if (t < p.B) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv0 + dd] = (bfloat)cO[i];
        }

        // 4. S = S * cdec + smV^T @ Direct-Device K (ZERO extra barrier!)
        float cdec = in_cdec[(uint64_t)c * p.NV + vh];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= cdec;
        auto tK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_K + ch128, extents<int32_t, 128, 32>());
        op_up.run(tV, tK, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]] = cS[i];
    }
}

// C=64 Phase 1: Block-2x2 Exact Triangular Inverse + 64x64/64x128 Hardware NAX (TG=256 = 8 sg, 30.75 KB <= 32 KB!)
// Grid = (num_chunks_64, 48), TG = (256 = 8 sg)
kernel void gdn_wy_prep_64(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* fused_in [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device bfloat* out_W          [[buffer(4)]], // [num_chunks, 48, 64, 128]
    device bfloat* out_U          [[buffer(5)]], // [num_chunks, 48, 64, 128]
    device bfloat* out_Q          [[buffer(6)]], // [num_chunks, 48, 64, 128]
    device bfloat* out_K          [[buffer(7)]], // [num_chunks, 48, 64, 128]
    device bfloat* out_intra      [[buffer(8)]], // [num_chunks, 48, 64, 64]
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
    uint t0 = c * 64u;
    uint tn = min(64u, p.B - t0);
    uint dk0 = lane * 4u;

    threadgroup uint  smK_raw[4096];   // 16 KB (smK[64][128] BF16)
    threadgroup uint  smAux_raw[3584]; // 14 KB (Q half 8KB -> M00/M11/L10/Inv00/Inv11 14KB -> smInv[64][64] 8KB)
    threadgroup float smCumG[64], smBeta[64];
    threadgroup bfloat* smK = (threadgroup bfloat*)smK_raw;

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];

    // 1. Parallel 64-element prefix sum (sg 0 = 0..31, sg 1 = 32..63)
    if (sg < 2u) {
        uint idx = sg * 32u + lane;
        float g_v = 0.0f, b_v = 0.0f;
        if (idx < tn) {
            device const bfloat* ab_t = fused_in + (uint64_t)(t0 + idx) * p.in_stride + p.ab_off;
            g_v = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
            b_v = sigmoid_f32((float)ab_t[p.NV + vh]);
        }
        smCumG[idx] = simd_prefix_inclusive_sum(g_v);
        smBeta[idx] = b_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        float cg = smCumG[32u + lane] + smCumG[31];
        smCumG[32u + lane] = cg;
        if (lane == 31u) out_cdec[(uint64_t)c * p.NV + vh] = metal::exp(cg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ch128 = ((uint64_t)c * p.NV + vh) * 8192ull;
    uint64_t ch64  = ((uint64_t)c * p.NV + vh) * 4096ull;
    float cg_last = smCumG[63];

    // 2. Load & L2-norm K[64, 128] -> smK + write out_K = K * exp(cg_last - cumG)
    for (uint lt = sg; lt < 64u; lt += 8u) {
        if (lt < tn) {
            device const bfloat* qkv_t = qkv_conv + (uint64_t)(t0 + lt) * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(kv);
            *(device bfloat4*)(out_K + ch128 + lt * 128u + dk0) = bfloat4(kv * metal::exp(cg_last - smCumG[lt]));
        } else {
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_K + ch128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK64 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smK, extents<int32_t, 128, 64>());

    // 3. Q @ K^T -> out_intra in two 32-row halves using smAux[0..8KB] (ZERO device barrier!)
    {
        threadgroup bfloat* smQh = (threadgroup bfloat*)smAux_raw;
        auto tQh = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smQh, extents<int32_t, 128, 32>());
        constexpr auto desc_qk = matmul2d_descriptor(32, 64, 128, false, true, false);
        matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
        for (uint half_q = 0u; half_q < 2u; ++half_q) {
            uint row_base = half_q * 32u;
            for (uint lt = sg; lt < 32u; lt += 8u) {
                uint r = row_base + lt;
                if (r < tn) {
                    device const bfloat* qkv_t = qkv_conv + (uint64_t)(t0 + r) * 10240ull;
                    float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
                    qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
                    *(threadgroup bfloat4*)(smQh + lt * 128u + dk0) = bfloat4(qv);
                    *(device bfloat4*)(out_Q + ch128 + r * 128u + dk0) = bfloat4(qv * metal::exp(smCumG[r]));
                } else {
                    *(threadgroup bfloat4*)(smQh + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
                    *(device bfloat4*)(out_Q + ch128 + r * 128u + dk0) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cQK = op_qk.get_destination_cooperative_tensor<decltype(tQh), decltype(tK64), float>();
            op_qk.run(tQh, tK64, cQK);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) {
                auto idx = cQK.get_multidimensional_index(i);
                uint col = (uint)idx[0], row = row_base + (uint)idx[1];
                float v = (col <= row) ? (cQK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
                out_intra[ch64 + row * 64u + col] = (bfloat)v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. K @ K^T (64x64x128 NAX) -> split into M00 (4KB F32), M11 (4KB F32), L10 (2KB BF16)!
    threadgroup float*  smM00   = (threadgroup float*)(smAux_raw + 0);    // 0..4KB
    threadgroup float*  smM11   = (threadgroup float*)(smAux_raw + 1024); // 4..8KB
    threadgroup bfloat* smL10   = (threadgroup bfloat*)(smAux_raw + 2048);// 8..10KB
    threadgroup bfloat* smInv00 = (threadgroup bfloat*)(smAux_raw + 2560);// 10..12KB
    threadgroup bfloat* smInv11 = (threadgroup bfloat*)(smAux_raw + 3072);// 12..14KB
    {
        constexpr auto desc_kk = matmul2d_descriptor(64, 64, 128, false, true, false);
        matmul2d<desc_kk, execution_simdgroups<8>> op_kk;
        auto cKK = op_kk.get_destination_cooperative_tensor<decltype(tK64), decltype(tK64), float>();
        op_kk.run(tK64, tK64, cKK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
            auto idx = cKK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            float val = (col < row) ? (-smBeta[row] * cKK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
            if (row < 32u && col < 32u)       smM00[row * 32u + col] = val;
            else if (row >= 32u && col >= 32u) smM11[(row - 32u) * 32u + (col - 32u)] = val;
            else if (row >= 32u && col < 32u)  smL10[(row - 32u) * 32u + col] = (bfloat)val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Block-2x2 Exact Parallel Inverse: sg 0 inverts M00->Inv00 AND sg 1 inverts M11->Inv11 simultaneously!
    // Meanwhile sg 2..7 scale smK *= beta * exp(cumG)!
    if (sg < 2u) {
        threadgroup const float* srcM = (sg == 0u) ? smM00 : smM11;
        threadgroup bfloat* dstI      = (sg == 0u) ? smInv00 : smInv11;
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(srcM[i * 32u + m], m_col[m], acc);
            m_col[i] = acc;
        }
        for (uint i = 0u; i < 32u; ++i) dstI[i * 32u + j] = (bfloat)m_col[i];
    } else {
        for (uint lt = sg - 2u; lt < 64u; lt += 6u) {
            float sc = smBeta[lt] * metal::exp(smCumG[lt]);
            threadgroup bfloat4* kp = (threadgroup bfloat4*)(smK + lt * 128u + dk0);
            *kp = bfloat4(float4(*kp) * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute Inv10 = Inv11 @ (L10 @ Inv00) using dead smM00/smM11 space (0..8KB)!
    threadgroup bfloat* smTmp   = (threadgroup bfloat*)(smAux_raw + 0);   // 0..2KB
    {
        constexpr auto desc32 = matmul2d_descriptor(32, 32, 32, false, false, false);
        matmul2d<desc32, execution_simdgroups<8>> op32;
        auto tL10 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smL10,   extents<int32_t, 32, 32>());
        auto tI00 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smInv00, extents<int32_t, 32, 32>());
        auto tI11 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smInv11, extents<int32_t, 32, 32>());
        auto tTmp = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smTmp,   extents<int32_t, 32, 32>());

        auto cT = op32.get_destination_cooperative_tensor<decltype(tL10), decltype(tI00), float>();
        op32.run(tL10, tI00, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            smTmp[(uint)idx[1] * 32u + (uint)idx[0]] = (bfloat)cT[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c10 = op32.get_destination_cooperative_tensor<decltype(tI11), decltype(tTmp), float>();
        op32.run(tI11, tTmp, c10);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c10.get_capacity(); ++i) if (c10.is_valid_element(i)) {
            auto idx = c10.get_multidimensional_index(i);
            smL10[(uint)idx[1] * 32u + (uint)idx[0]] = (bfloat)c10[i]; // write Inv10 directly into dead smL10 (8..10KB)!
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Assemble contiguous smInv[64][64] (0..8KB) from smInv00 (10..12KB), smL10=Inv10 (8..10KB), smInv11 (12..14KB)!
    threadgroup bfloat* smInv = (threadgroup bfloat*)smAux_raw;
    for (uint i = tid; i < 4096u; i += 256u) {
        uint r = i >> 6, col = i & 63u;
        bfloat v = bfloat(0.0f);
        if (r < 32u && col < 32u)       v = smInv00[r * 32u + col];
        else if (r >= 32u && col < 32u) v = smL10[(r - 32u) * 32u + col];
        else if (r >= 32u && col >= 32u) v = smInv11[(r - 32u) * 32u + (col - 32u)];
        smInv[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. W = smInv @ (K * beta * exp(cumG)) via single-shot 64x128x64 NAX!
    auto tInv = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smInv, extents<int32_t, 64, 64>());
    constexpr auto desc_lu = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<desc_lu, execution_simdgroups<8>> op_lu;
    {
        auto cW = op_lu.get_destination_cooperative_tensor<decltype(tInv), decltype(tK64), float>();
        op_lu.run(tInv, tK64, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            out_W[ch128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. Load V * beta -> smK & U = smInv @ smK -> out_U!
    for (uint lt = sg; lt < 64u; lt += 8u) {
        if (lt < tn) {
            device const bfloat* qkv_t = qkv_conv + (uint64_t)(t0 + lt) * 10240ull;
            float4 vv = float4(*(device const bfloat4*)(qkv_t + 4096ull + (uint64_t)vh * 128ull + dk0));
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(vv * smBeta[lt]);
        } else {
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = op_lu.get_destination_cooperative_tensor<decltype(tInv), decltype(tK64), float>();
        op_lu.run(tInv, tK64, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            out_U[ch128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[i];
        }
    }
}

// C=64 Phase 2: Ultra-Lean 12 KB Direct-Device NAX Scan (2x occupancy, HALF sequential chunks, 2 barriers/chunk!)
// Grid = (4, 48), TG = (128 = 4 sg)
kernel void gdn_wy_scan_64(
    device bfloat* in_W           [[buffer(0)]],
    device const bfloat* in_U     [[buffer(1)]],
    device bfloat* in_Q           [[buffer(2)]],
    device bfloat* in_K           [[buffer(3)]],
    device bfloat* in_intra       [[buffer(4)]],
    device const float*  in_cdec  [[buffer(5)]],
    device float* st_ring         [[buffer(6)]],
    device bfloat* Y_out          [[buffer(7)]],
    constant GdnWyParams& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint dv0 = tgid.x * 32u, vh = tgid.y;
    if (dv0 >= 128u || vh >= p.NV) return;

    threadgroup bfloat smS[32][128]; // 8 KB
    threadgroup bfloat smV[64][32];  // 4 KB -> ONLY 12 KB TOTAL (2 TGs/core!)

    constexpr auto desc_rd = matmul2d_descriptor(64, 32,  128, false, true,  false);
    constexpr auto desc_in = matmul2d_descriptor(64, 32,  64,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_up = matmul2d_descriptor(32, 128, 64,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_rd, execution_simdgroups<4>> op_rd;
    matmul2d<desc_in, execution_simdgroups<4>> op_in;
    matmul2d<desc_up, execution_simdgroups<4>> op_up;

    auto tS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smS[0][0], extents<int32_t, 128, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 32, 64>,  tensor_inline>(&smV[0][0], extents<int32_t, 32, 64>());
    auto tDK = tensor<device bfloat,      extents<int32_t, 128, 64>, tensor_inline>(in_K,       extents<int32_t, 128, 64>());

    uint64_t slot_elems = (uint64_t)p.NV * 16384ull;
    device float* st_base = st_ring + (uint64_t)p.cur_slot * slot_elems + (uint64_t)vh * 16384ull + (uint64_t)dv0 * 128ull;

    auto cS = op_up.get_destination_cooperative_tensor<decltype(tV), decltype(tDK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        cS[i] = st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]];
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 64u;
        uint64_t ch128 = ((uint64_t)c * p.NV + vh) * 8192ull;
        uint64_t ch64  = ((uint64_t)c * p.NV + vh) * 4096ull;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = (bfloat)cS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(in_W + ch128, extents<int32_t, 128, 64>());
        auto cWS = op_rd.get_destination_cooperative_tensor<decltype(tW), decltype(tS), float>();
        op_rd.run(tW, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) {
            auto idx = cWS.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            smV[lt][dd] = (bfloat)((float)in_U[ch128 + lt * 128u + dv0 + dd] - cWS[i]);
        }

        auto tQ = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(in_Q + ch128, extents<int32_t, 128, 64>());
        auto cQS = op_rd.get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
        op_rd.run(tQ, tS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tI = tensor<device bfloat, extents<int32_t, 64, 64>, tensor_inline>(in_intra + ch64, extents<int32_t, 64, 64>());
        auto cO = op_in.get_destination_cooperative_tensor<decltype(tI), decltype(tV), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = cQS[i];
        op_in.run(tI, tV, cO);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            uint t = t0 + lt;
            if (t < p.B) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv0 + dd] = (bfloat)cO[i];
        }

        float cdec = in_cdec[(uint64_t)c * p.NV + vh];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= cdec;
        auto tK = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(in_K + ch128, extents<int32_t, 128, 64>());
        op_up.run(tV, tK, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]] = cS[i];
    }
}


// ============================================================================
// Move 37 P8 Wave 2B: Double-Buffered HC & MoE (tile_m=64 TG=256) + Exact 4-Token Block-Sparse QSA!
// ============================================================================

// Double-Buffered BM=64 BN=64 TG=256 (8 sg) Fused HC mix_up + sigmoid + reduce -> s_x_!
// 16 KB smW[2][64][64], 1 dequant/thread, 1 barrier/K-tile, pipelined across all 4 streams (21 vs 40 barriers)!
// Safe for ANY M (uses +128 row padding on hc_down)! Grid = (40, ceil(M/64)), TG = (256 = 8 sg)
kernel void hc_mix_up_reduce_nax_64(
    device bfloat* hc_down          [[buffer(0)]], // [M (+128 pad), 320]
    device const bfloat* hc_normed  [[buffer(1)]], // [M, 10240]
    device const uchar* W           [[buffer(2)]], // [10240, 320] Q8
    device const bfloat* S          [[buffer(3)]], // [10240, 5]
    device const bfloat* Bi         [[buffer(4)]], // [10240, 5]
    device bfloat* out              [[buffer(5)]], // [M, 2560]
    constant uint32_t& M            [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = stripe_tile_id(tgid.x, 40u) * 64u;
    if (m0 >= M || n0 >= 2560u) return;

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered
    uint m_pad = (M + 63u) & ~63u;
    auto tD_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(hc_down, dextents<int32_t, 2>(320, (int32_t)m_pad));
    auto tW0    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tD_init = tD_dev.slice<64, 64>(0, (int32_t)m0);
    auto cTot = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW0), float>();
    auto cS   = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) cTot[i] = 0.0f;

    uint r_sub = tid >> 2;          // 0..63 (1 Q8 dequant per thread!)
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48

    // Prologue: load stream 0, k=0 into smW[0]
    {
        uint rw = n0 + r_sub;
        dequant_q8_16_to_bf16(W + (uint64_t)rw * 320ull, c_off, (float)S[(uint64_t)rw * 5ull], (float)Bi[(uint64_t)rw * 5ull], &smW[0][r_sub][c_off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        for (uint g = 0u; g < 5u; ++g) {
            uint nxt = stage ^ 1u;
            uint ns = (g < 4u) ? s : (s + 1u);
            uint ng = (g < 4u) ? (g + 1u) : 0u;
            if (ns < 4u) {
                uint nrw = ns * 2560u + n0 + r_sub;
                dequant_q8_16_to_bf16(W + (uint64_t)nrw * 320ull, (ng << 6) + c_off,
                                      (float)S[(uint64_t)nrw * 5ull + ng], (float)Bi[(uint64_t)nrw * 5ull + ng],
                                      &smW[nxt][r_sub][c_off]);
            }
            auto sD = tD_dev.slice<64, 64>((int32_t)(g << 6), (int32_t)m0);
            if (stage == 0u) op.run(sD, tW0, cS);
            else             op.run(sD, tW1, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage = nxt;
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < M) {
                float hn = (float)hc_normed[(uint64_t)row * 10240ull + (uint64_t)s * 2560ull + col];
                cTot[i] = fma(hn, sigmoid_f32((float)(bfloat)cS[i]), cTot[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) {
        auto idx = cTot.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < M) out[(uint64_t)row * 2560ull + col] = (bfloat)(cTot[i] * 0.25f);
    }
}

// Double-Buffered smW[2][64][64] (16 KB) Stacked Gate+Up Q4 MoE NAX with tile_m=64 & TG=256 (8 sg)!
// 1 Q4 dequant/thread, 1 barrier/K-tile (40 vs 80!), 1-pass 64-row SwiGLU (overlaid 16 KB smOut)!
// Indirect Grid = (N/32 = 20, n_work, 1), TG = (256)
kernel void moe_q4_bucket_gu_swiglu_nax_db(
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
        if (sg < 4u) {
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
        }
        return;
    }

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered!
    uint r_sub = tid >> 2;             // 0..63 (0..31 = Gate, 32..63 = Up)
    uint c_off = (tid & 3u) << 4;      // 0, 16, 32, 48
    bool is_up = (r_sub >= 32u);
    uint row_w = n0 + (r_sub & 31u);
    uint64_t brw = (uint64_t)e * p.N + row_w;
    device const uchar*  w_ptr = (is_up ? wu_all : wg_all) + brw * kb;
    device const bfloat* s_ptr = (is_up ? su_all : sg_all) + brw * kg;
    device const bfloat* b_ptr = (is_up ? bu_all : bg_all) + brw * kg;
    uint total_rows = offsets[512] + 64u;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW0    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    // Prologue: dequant k=0 into smW[0]
    if (row_w < p.N) dequant_q4_16_to_bf16(w_ptr, c_off, (float)s_ptr[0], (float)b_ptr[0], &smW[0][r_sub][c_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define RUN_GU_DB(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<8>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cGU = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW0), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f; \
        uint stage = 0u; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint kn = k + 64u, nxt = stage ^ 1u; \
            if (kn < p.K && row_w < p.N) { \
                uint gn = kn >> 6; \
                dequant_q4_16_to_bf16(w_ptr, kn + c_off, (float)s_ptr[gn], (float)b_ptr[gn], &smW[nxt][r_sub][c_off]); \
            } \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            if (stage == 0u) op.run(sA, tW0, cGU); \
            else             op.run(sA, tW1, cGU); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            stage = nxt; \
        } \
        threadgroup float* smOut = (threadgroup float*)&smW[0][0][0]; /* 16 KB = full 64x64 F32 in ONE pass! */ \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) { \
            auto idx = cGU.get_multidimensional_index(i); \
            smOut[(uint)idx[1] * 64u + (uint)idx[0]] = cGU[i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = tid; i < cnt * 32u; i += 256u) { \
            uint rr = i >> 5, cc = i & 31u; \
            uint col = n0 + cc; \
            if (col < p.N) { \
                float gv = smOut[rr * 64u + cc]; \
                float uv = smOut[rr * 64u + 32u + cc]; \
                mid[(uint64_t)(base + rr) * p.N + col] = (bfloat)(silu_f32(gv) * uv); \
            } \
        } \
    } while (0)

    if (cnt <= 32u) { RUN_GU_DB(32); }
    else            { RUN_GU_DB(64); }
    #undef RUN_GU_DB
}

// Double-Buffered smW[2][64][64] (16 KB) Down Q4 MoE NAX with tile_m=64 & TG=256 (8 sg)!
// Indirect Grid = (N/64 = 40, n_work, 1), TG = (256)
kernel void moe_q4_bucket_down_nax_db(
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

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    if (cnt <= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4u) {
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
        }
        return;
    }

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered!
    uint r_sub = tid >> 2;             // 0..63
    uint c_off = (tid & 3u) << 4;      // 0, 16, 32, 48
    uint row_w = n0 + r_sub;
    uint64_t br = (uint64_t)e * p.N + row_w;
    device const uchar*  w_ptr = wd_all + br * kb;
    device const bfloat* s_ptr = sd_all + br * kg;
    device const bfloat* b_ptr = bd_all + br * kg;
    uint total_rows = offsets[512] + 64u;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW0    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    // Prologue: dequant k=0 into smW[0] (fused with sm_slot barrier!)
    if (row_w < p.N) dequant_q4_16_to_bf16(w_ptr, c_off, (float)s_ptr[0], (float)b_ptr[0], &smW[0][r_sub][c_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define RUN_DN_DB(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<8>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cT = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW0), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        uint stage = 0u; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint kn = k + 64u, nxt = stage ^ 1u; \
            if (kn < p.K && row_w < p.N) { \
                uint gn = kn >> 6; \
                dequant_q4_16_to_bf16(w_ptr, kn + c_off, (float)s_ptr[gn], (float)b_ptr[gn], &smW[nxt][r_sub][c_off]); \
            } \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            if (stage == 0u) op.run(sA, tW0, cT); \
            else             op.run(sA, tW1, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            stage = nxt; \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1]; \
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i]; \
        } \
    } while (0)

    if (cnt <= 32u) { RUN_DN_DB(32); }
    else            { RUN_DN_DB(64); }
    #undef RUN_DN_DB
}

// ============================================================================
// Move 37 P8: Exact Lossless 4-Token x 12-Head (48-Row) Block-Sparse NAX QSA!
// Cuts SLC KV reads by ~3x & barriers by 3.2x with 100% mathematically bit-exact attention!
// ============================================================================

struct QsaUnion4Params { uint32_t sp_n, sparse_len, total_grp, n_blk; };

// Compact sorted 4-token union of top-512 groups + tail tokens into idle s_idx_scores_ (ZERO extra VRAM!)
// Supports total_grp <= 8192 (up to 32K context)! Grid = (n_blk), TG = (256)
kernel void qsa_idx_union_4tok(
    device const int32_t* sel  [[buffer(0)]], // [sp_n, 2051]
    device uint32_t* union_buf [[buffer(1)]], // layout: cnt[4096], tail_cnt[4096], tail[n_blk*8], grp[n_blk*2048]
    constant QsaUnion4Params& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint blk = tgid;
    if (blk >= p.n_blk) return;
    uint b0 = blk * 4u;
    uint nb = min(4u, p.sp_n - b0);
    uint n_words = (p.total_grp + 7u) >> 3; // <= 1024

    threadgroup atomic_uint bm[1024]; // 4 KB: 8 groups x 4-bit mask per uint32!
    threadgroup uint sg_tot[8], sg_off[8];

    for (uint i = tid; i < n_words; i += 256u) atomic_store_explicit(&bm[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter 4 tokens x 512 groups into 4-bit bitmask
    uint total_g_in = nb * 512u;
    for (uint i = tid; i < total_g_in; i += 256u) {
        uint bt = i >> 9, j = i & 511u;
        int32_t raw = sel[(uint64_t)(b0 + bt) * p.sparse_len + (j << 2)];
        if (raw >= 0) {
            uint g = (uint)raw >> 2;
            if (g < p.total_grp) {
                uint shift = (g & 7u) << 2;
                atomic_fetch_or_explicit(&bm[g >> 3], 1u << (shift + bt), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Output pointers inside union_buf (uint32 offsets)
    device uint32_t* out_cnt      = union_buf;                  // [0..4095]
    device uint32_t* out_tail_cnt = union_buf + 4096u;          // [4096..8191]
    device uint32_t* out_tail     = union_buf + 8192u;          // [n_blk * 8] (up to 8192 words)
    device uint32_t* out_grp      = union_buf + 65536u;         // [n_blk * 2048]
    device uint32_t* dst_grp      = out_grp + (uint64_t)blk * 2048ull;

    // Parallel ascending-order compaction across n_words!
    uint base_out = 0u;
    for (uint w0 = 0u; w0 < n_words; w0 += 256u) {
        uint wi = w0 + tid;
        uint w = (wi < n_words) ? atomic_load_explicit(&bm[wi], memory_order_relaxed) : 0u;
        uint nz = 0u;
        if (w != 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) if (((w >> (k * 4u)) & 0xFu) != 0u) nz++;
        }
        uint sg_inc = simd_prefix_inclusive_sum(nz);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? sg_tot[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sg_off[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint exc = (sg_inc - nz) + sg_off[sg];
        if (nz > 0u) {
            uint pos = base_out + exc;
            uint gbase = wi << 3;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint m4 = (w >> (k * 4u)) & 0xFu;
                if (m4 != 0u) {
                    uint g = gbase + k;
                    if (g < p.total_grp && pos < 2048u) dst_grp[pos++] = (g << 4) | m4;
                }
            }
        }
        base_out += sg_off[7] + sg_tot[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_cnt[blk] = min(base_out, 2048u);
        // Deduplicate up to 3 tail tokens per token in block (<= 6 unique tokens!)
        uint32_t t_tok[8];
        uint32_t t_m4[8];
        uint nt = 0u;
        for (uint bt = 0u; bt < nb; ++bt) {
            device const int32_t* s_tail = sel + (uint64_t)(b0 + bt) * p.sparse_len + 2048u;
            for (uint t = 0u; t < 3u; ++t) {
                int32_t tok = s_tail[t];
                if (tok < 0) continue;
                uint ut = (uint)tok;
                uint found = nt;
                for (uint k = 0u; k < nt; ++k) if (t_tok[k] == ut) { found = k; break; }
                if (found < nt) {
                    t_m4[found] |= (1u << bt);
                } else if (nt < 8u) {
                    t_tok[nt] = ut;
                    t_m4[nt] = (1u << bt);
                    nt++;
                }
            }
        }
        out_tail_cnt[blk] = nt;
        device uint32_t* dst_tail = out_tail + (uint64_t)blk * 8ull;
        for (uint k = 0u; k < nt; ++k) dst_tail[k] = (t_tok[k] << 4) | t_m4[k];
    }
}

struct Qsa4TokSpParams { uint32_t sp_n, sp_pad, fused_stride, n_blk; float scale; };

// Exact Lossless 4-Token x 12-Head (48-Row) Direct-Device-Q Block-Sparse NAX QSA!
// 25.8 KB TG SRAM, 48x KV reuse (4 tokens x 12 heads), 256-wide burst KV, sorted KV reads, 4 barriers/tile!
// Grid = (2, n_blk), TG = (256 = 8 sg)
kernel void qsa_sdpa_prefill_nax_4tok_sparse(
    device bfloat* q_pack        [[buffer(0)]], // [2 kh, sp_pad, 12 hh, 256]
    device const bfloat* fused   [[buffer(1)]], // [sp_n, 13952] (for sigmoid gate at epilogue!)
    device const bfloat* k_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device const uint32_t* ubuf  [[buffer(4)]], // union_buf from qsa_idx_union_4tok
    device bfloat* out           [[buffer(5)]], // [sp_n, 24, 256]
    constant Qsa4TokSpParams& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh  = tgid.x;
    uint blk = tgid.y;
    if (kh >= 2u || blk >= p.n_blk) return;
    uint b0 = blk * 4u;
    uint nb = min(4u, p.sp_n - b0);

    device const uint32_t* u_cnt      = ubuf;
    device const uint32_t* u_tail_cnt = ubuf + 4096u;
    device const uint32_t* u_tail     = ubuf + 8192u + (uint64_t)blk * 8ull;
    device const uint32_t* u_grp      = ubuf + 65536u + (uint64_t)blk * 2048ull;
    uint n_ugrp  = u_cnt[blk];
    uint n_utail = u_tail_cnt[blk];
    uint n_gtok  = n_ugrp * 4u;
    uint n_utok  = n_gtok + n_utail;

    threadgroup bfloat   smKV0[32][128];   // 8 KB
    threadgroup bfloat   smKV1[32][128];   // 8 KB
    threadgroup float    smS_flat[48 * 32];// 6 KB
    threadgroup bfloat   smP[48][32];      // 3 KB
    threadgroup float    smM[48], smL[48], smAlpha[48];
    threadgroup int32_t  sm_tok[32];
    threadgroup uint32_t sm_m4[32];
    // Total = 25.8 KB <= 32 KB!

    if (tid < 48u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; smAlpha[tid] = 0.0f; }

    device bfloat* q_base = q_pack + ((uint64_t)kh * p.sp_pad + b0) * 3072ull;
    auto tQ_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, 48));
    auto tQ0 = tQ_dev.slice<128, 48>(0, 0);
    auto tQ1 = tQ_dev.slice<128, 48>(128, 0);
    auto tK0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV0[0][0], extents<int32_t, 128, 32>());
    auto tK1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV1[0][0], extents<int32_t, 128, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 48>,  tensor_inline>(&smP[0][0],   extents<int32_t, 32, 48>());

    constexpr auto desc_qk = matmul2d_descriptor(48, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(48, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    // Preload sm_tok & sm_m4 for k0 = 0
    if (tid < 32u) {
        int32_t tok = -1; uint32_t m4 = 0u;
        if (tid < n_gtok) {
            uint32_t pk = u_grp[tid >> 2];
            tok = (int32_t)(((pk >> 4) << 2) | (tid & 3u));
            m4  = pk & 0xFu;
        } else if (tid < n_utok) {
            uint32_t pk = u_tail[tid - n_gtok];
            tok = (int32_t)(pk >> 4);
            m4  = pk & 0xFu;
        }
        sm_tok[tid] = tok;
        sm_m4[tid]  = m4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < n_utok; k0 += 32u) {
        // Phase 1: Full 256-dim burst K load (ONLY 2 ulong2 pairs/thread with TG=256!)
        for (uint i = tid; i < 512u; i += 256u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_tok[r];
            if (kj >= 0) {
                uint64_t bk = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(k_cache + bk + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(k_cache + bk + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Back-to-back 48x32x128 NAX Q@K^T + exact per-token 4-bit bitmask!
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ0, tK0, cS);
        op_qk.run(tQ1, tK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            uint bt = row / 12u;
            bool ok = (bt < nb) && ((sm_m4[col] & (1u << bt)) != 0u);
            smS_flat[row * 32u + col] = ok ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Online softmax (8 sg x 6 rows = 48 rows, 100% SIMD utilization!) OVERLAPPED with 256-wide V load!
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
            if (lane == 0u) { smAlpha[row] = alpha; smM[row] = m_new; smL[row] = smL[row] * alpha + l_blk; }
        }
        for (uint i = tid; i < 512u; i += 256u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_tok[r];
            if (kj >= 0) {
                uint64_t bv = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(v_cache + bv + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(v_cache + bv + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: Rescale + Back-to-back 48x128x32 NAX P@V + prefetch next sm_tok/sm_m4!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }
        op_pv.run(tP, tK0, cO0);
        op_pv.run(tP, tK1, cO1);
        uint k_nxt = k0 + 32u;
        if (k_nxt < n_utok && tid < 32u) {
            uint ki = k_nxt + tid;
            int32_t tok = -1; uint32_t m4 = 0u;
            if (ki < n_gtok) {
                uint32_t pk = u_grp[ki >> 2];
                tok = (int32_t)(((pk >> 4) << 2) | (ki & 3u));
                m4  = pk & 0xFu;
            } else if (ki < n_utok) {
                uint32_t pk = u_tail[ki - n_gtok];
                tok = (int32_t)(pk >> 4);
                m4  = pk & 0xFu;
            }
            sm_tok[tid] = tok;
            sm_m4[tid]  = m4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store with fused sigmoid(gate) from fused!
    #define STORE_4T_SP(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            uint col = (d_base) + (uint)idx[0], row = (uint)idx[1]; \
            uint bt = row / 12u; \
            if (bt < nb) { \
                uint hl = row - bt * 12u; \
                uint h = kh * 12u + hl; \
                float inv = (smL[row] > 0.0f) ? (1.0f / smL[row]) : 0.0f; \
                float g = (float)fused[(uint64_t)(b0 + bt) * p.fused_stride + (uint64_t)h * 512ull + 256ull + col]; \
                out[(uint64_t)(b0 + bt) * 6144ull + (uint64_t)h * 256ull + col] = (bfloat)((cO)[i] * inv * sigmoid_f32(g)); \
            } \
        }
    STORE_4T_SP(cO0, 0u);
    STORE_4T_SP(cO1, 128u);
    #undef STORE_4T_SP
}


// ============================================================================
// Move 37 P8 Wave 2C: 8KB MoE Coalesced-ulong2 + desc16 (TG=128 & TG=256) + 9.3KB 3-TG/core QSA!
// ============================================================================

// 8 KB Single-Buffered Stacked Gate+Up Q4 MoE NAX (TG=128, 4 TGs/core!) with cnt<=16 desc16 branch!
kernel void moe_q4_bucket_gu_swiglu_nax_v2(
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

    threadgroup bfloat smW[64][64]; // 8 KB -> 4 TGs/core!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w = n0 + r_sub;
    uint64_t brw = (uint64_t)e * p.N + row_w;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define RUN_GU_V2(BM_VAL, N_PASS) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cGU = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint g = k >> 6; \
            if (row_w < p.N) { \
                dequant_q4_16_to_bf16(wg_all + brw * kb, k + c_off, (float)sg_all[brw*kg+g], (float)bg_all[brw*kg+g], &smW[r_sub][c_off]); \
                dequant_q4_16_to_bf16(wu_all + brw * kb, k + c_off, (float)su_all[brw*kg+g], (float)bu_all[brw*kg+g], &smW[r_sub + 32u][c_off]); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cGU); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        threadgroup float* smOut = (threadgroup float*)&smW[0][0]; \
        for (uint mh = 0u; mh < (N_PASS); ++mh) { \
            uint r_lo = mh * 32u, r_hi = min(cnt, r_lo + 32u); \
            if (r_lo >= cnt) break; \
            _Pragma("clang loop unroll(full)") \
            for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) { \
                auto idx = cGU.get_multidimensional_index(i); \
                uint rr = (uint)idx[1]; \
                if ((N_PASS) == 1u || (rr >= r_lo && rr < r_lo + 32u)) smOut[(rr - r_lo) * 64u + (uint)idx[0]] = cGU[i]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint n_rows = r_hi - r_lo; \
            for (uint i = tid; i < n_rows * 32u; i += 128u) { \
                uint lr = i >> 5, cc = i & 31u; \
                uint col = n0 + cc; \
                if (col < p.N) { \
                    mid[(uint64_t)(base + r_lo + lr) * p.N + col] = (bfloat)(silu_f32(smOut[lr * 64u + cc]) * smOut[lr * 64u + 32u + cc]); \
                } \
            } \
            if ((N_PASS) > 1u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_GU_V2(16, 1u); }
    else if (cnt <= 32u) { RUN_GU_V2(32, 1u); }
    else                 { RUN_GU_V2(64, 2u); }
    #undef RUN_GU_V2
}

// 8 KB Single-Buffered Down Q4 MoE NAX (TG=128, 4 TGs/core!) with cnt<=16 desc16 + COALESCED 16-BYTE ulong2 STORES via dead smW!
kernel void moe_q4_bucket_down_nax_v2(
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

    threadgroup bfloat smW[64][64]; // 8 KB -> 4 TGs/core! Also stages 64x64 BF16 output for coalesced ulong2 burst writes!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;
    uint64_t br0 = (uint64_t)e * p.N + row_w0, br1 = (uint64_t)e * p.N + row_w1;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define RUN_DN_V2(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cT = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint g = k >> 6; \
            if (row_w0 < p.N) dequant_q4_16_to_bf16(wd_all + br0 * kb, k + c_off, (float)sd_all[br0*kg+g], (float)bd_all[br0*kg+g], &smW[r_sub][c_off]); \
            if (row_w1 < p.N) dequant_q4_16_to_bf16(wd_all + br1 * kb, k + c_off, (float)sd_all[br1*kg+g], (float)bd_all[br1*kg+g], &smW[r_sub+32u][c_off]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            smW[(uint)idx[1]][(uint)idx[0]] = (bfloat)cT[i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        /* Coalesced 16-byte ulong2 full-cache-line burst stores (8 threads x 8 BF16 = 128B per row!) */ \
        for (uint i = tid; i < cnt * 8u; i += 128u) { \
            uint rr = i >> 3, cc = (i & 7u) << 3; \
            if (n0 + cc < p.N) { \
                *(device ulong2*)(out + (uint64_t)sm_slot[rr] * p.N + n0 + cc) = *(threadgroup const ulong2*)&smW[rr][cc]; \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_DN_V2(16); }
    else if (cnt <= 32u) { RUN_DN_V2(32); }
    else                 { RUN_DN_V2(64); }
    #undef RUN_DN_V2
}

// 8 KB Single-Buffered Stacked Gate+Up Q4 MoE NAX with TG=256 (8 sg -> 1 dequant/thread, half regs, 8 KB!)
kernel void moe_q4_bucket_gu_swiglu_nax_sg8(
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
        if (sg < 4u) {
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
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // 8 KB single-buffered!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    bool is_up = (r_sub >= 32u);
    uint row_w = n0 + (r_sub & 31u);
    uint64_t brw = (uint64_t)e * p.N + row_w;
    device const uchar*  w_ptr = (is_up ? wu_all : wg_all) + brw * kb;
    device const bfloat* s_ptr = (is_up ? su_all : sg_all) + brw * kg;
    device const bfloat* b_ptr = (is_up ? bu_all : bg_all) + brw * kg;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define RUN_GU_SG8(BM_VAL, N_PASS) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<8>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cGU = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint g = k >> 6; \
            if (row_w < p.N) dequant_q4_16_to_bf16(w_ptr, k + c_off, (float)s_ptr[g], (float)b_ptr[g], &smW[r_sub][c_off]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cGU); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        threadgroup float* smOut = (threadgroup float*)&smW[0][0]; \
        for (uint mh = 0u; mh < (N_PASS); ++mh) { \
            uint r_lo = mh * 32u, r_hi = min(cnt, r_lo + 32u); \
            if (r_lo >= cnt) break; \
            _Pragma("clang loop unroll(full)") \
            for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) { \
                auto idx = cGU.get_multidimensional_index(i); \
                uint rr = (uint)idx[1]; \
                if ((N_PASS) == 1u || (rr >= r_lo && rr < r_lo + 32u)) smOut[(rr - r_lo) * 64u + (uint)idx[0]] = cGU[i]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint n_rows = r_hi - r_lo; \
            for (uint i = tid; i < n_rows * 32u; i += 256u) { \
                uint lr = i >> 5, cc = i & 31u; \
                uint col = n0 + cc; \
                if (col < p.N) { \
                    mid[(uint64_t)(base + r_lo + lr) * p.N + col] = (bfloat)(silu_f32(smOut[lr * 64u + cc]) * smOut[lr * 64u + 32u + cc]); \
                } \
            } \
            if ((N_PASS) > 1u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_GU_SG8(16, 1u); }
    else if (cnt <= 32u) { RUN_GU_SG8(32, 1u); }
    else                 { RUN_GU_SG8(64, 2u); }
    #undef RUN_GU_SG8
}

// 8 KB Single-Buffered Down Q4 MoE NAX with TG=256 (8 sg -> 1 dequant/thread) + desc16/32/64 + coalesced ulong2!
kernel void moe_q4_bucket_down_nax_sg8(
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
        if (sg < 4u) {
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
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // 8 KB
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w = n0 + r_sub;
    uint64_t br = (uint64_t)e * p.N + row_w;
    device const uchar*  w_ptr = wd_all + br * kb;
    device const bfloat* s_ptr = sd_all + br * kg;
    device const bfloat* b_ptr = bd_all + br * kg;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define RUN_DN_SG8(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<8>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cT = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint g = k >> 6; \
            if (row_w < p.N) dequant_q4_16_to_bf16(w_ptr, k + c_off, (float)s_ptr[g], (float)b_ptr[g], &smW[r_sub][c_off]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            smW[(uint)idx[1]][(uint)idx[0]] = (bfloat)cT[i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = tid; i < cnt * 8u; i += 256u) { \
            uint rr = i >> 3, cc = (i & 7u) << 3; \
            if (n0 + cc < p.N) { \
                *(device ulong2*)(out + (uint64_t)sm_slot[rr] * p.N + n0 + cc) = *(threadgroup const ulong2*)&smW[rr][cc]; \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_DN_SG8(16); }
    else if (cnt <= 32u) { RUN_DN_SG8(32); }
    else                 { RUN_DN_SG8(64); }
    #undef RUN_DN_SG8
}

// ============================================================================
// Move 37 P8 Wave 2C: Ultra-Lean 9.3 KB / 9.8 KB (3 TGs/core!) Sparse QSA NAX!
// Eliminates smQ via Direct-Device q_pack[2, sp_pad, 16, 256] -> TRIPLES OCCUPANCY (1 -> 3 TGs/core)!
// ============================================================================

struct QsaLeanParams { uint32_t sp_n, sp_pad, start_pos, sparse_len, fused_stride; float scale; };

// 9.3 KB TG SRAM (3 TGs/core!), K_TILE=32, 16x32x128 NAX, Direct-Device Q! Grid = (2, sp_n), TG = (128)
kernel void qsa_sdpa_prefill_nax_lean(
    device bfloat* q_pack        [[buffer(0)]], // [2 kh, sp_pad, 16, 256]
    device const bfloat* fused   [[buffer(1)]], // [sp_n, 13952] (for sigmoid gate!)
    device const bfloat* k_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device const int32_t* sel    [[buffer(4)]], // [sp_n, 2051]
    device bfloat* out           [[buffer(5)]], // [sp_n, 24, 256]
    constant QsaLeanParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x, b = tgid.y;
    if (kh >= 2u || b >= p.sp_n) return;
    uint pos = p.start_pos + b;
    uint n_kv = p.sparse_len;

    threadgroup bfloat  smKV[32][128]; // 8 KB (also overlays smS_flat 2 KB!)
    threadgroup bfloat  smP[16][32];   // 1 KB
    threadgroup float   smM[16], smL[16], smAlpha[16];
    threadgroup int32_t sm_kj[32];
    threadgroup float*  smS_flat = (threadgroup float*)&smKV[0][0];
    // TOTAL = 9.3 KB -> 3 TGs/core!

    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; smAlpha[tid] = 0.0f; }

    device bfloat* q_base = q_pack + ((uint64_t)kh * p.sp_pad + b) * 4096ull;
    auto tQ_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, 16));
    auto tQ0 = tQ_dev.slice<128, 16>(0, 0);
    auto tQ1 = tQ_dev.slice<128, 16>(128, 0);
    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 16>,  tensor_inline>(&smP[0][0],  extents<int32_t, 32, 16>());

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;
    if (tid < 32u) {
        int32_t kj = -1;
        if (tid < n_kv) { int32_t raw = sb[tid]; if (raw >= 0 && (uint)raw <= pos) kj = raw; }
        sm_kj[tid] = kj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < n_kv; k0 += 32u) {
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        for (uint dh = 0u; dh < 2u; ++dh) {
            uint d_off = dh * 128u;
            for (uint i = tid; i < 512u; i += 128u) {
                uint r = i >> 4, c = (i & 15u) << 3;
                int32_t kj = sm_kj[r];
                *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0)
                    ? *(device const ulong2*)(k_cache + (uint64_t)kj * 512ull + (uint64_t)kh * 256ull + d_off + c)
                    : ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_qk.run(tQ0, tK, cS);
            else          op_qk.run(tQ1, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS_flat[row * 32u + col] = (sm_kj[col] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
        { uint r = 12u + (tid >> 5), c = tid & 31u; smP[r][c] = (bfloat)0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }

        for (uint dh = 0u; dh < 2u; ++dh) {
            uint d_off = dh * 128u;
            for (uint i = tid; i < 512u; i += 128u) {
                uint r = i >> 4, c = (i & 15u) << 3;
                int32_t kj = sm_kj[r];
                *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0)
                    ? *(device const ulong2*)(v_cache + (uint64_t)kj * 512ull + (uint64_t)kh * 256ull + d_off + c)
                    : ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_pv.run(tP, tK, cO0);
            else {
                op_pv.run(tP, tK, cO1);
                uint k_nxt = k0 + 32u;
                if (k_nxt < n_kv && tid < 32u) {
                    int32_t kj = -1;
                    if (k_nxt + tid < n_kv) { int32_t raw = sb[k_nxt + tid]; if (raw >= 0 && (uint)raw <= pos) kj = raw; }
                    sm_kj[tid] = kj;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device const bfloat* row_b = fused + (uint64_t)b * p.fused_stride;
    #define STORE_LEAN(cO, d_base) \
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
    STORE_LEAN(cO0, 0u);
    STORE_LEAN(cO1, 128u);
    #undef STORE_LEAN
}

// 9.8 KB TG SRAM (3 TGs/core!) FULL 256-WIDE BURST K_TILE=16 Sparse QSA NAX (4 barriers/tile, Direct-Device Q!)
// Grid = (2, sp_n), TG = (128)
kernel void qsa_sdpa_prefill_nax_256_lean(
    device bfloat* q_pack        [[buffer(0)]], // [2 kh, sp_pad, 16, 256]
    device const bfloat* fused   [[buffer(1)]], // [sp_n, 13952]
    device const bfloat* k_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device const int32_t* sel    [[buffer(4)]], // [sp_n, 2051]
    device bfloat* out           [[buffer(5)]], // [sp_n, 24, 256]
    constant QsaLeanParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x, b = tgid.y;
    if (kh >= 2u || b >= p.sp_n) return;
    uint pos = p.start_pos + b;
    uint n_kv = p.sparse_len;

    threadgroup bfloat  smKV0[16][128]; // 4 KB
    threadgroup bfloat  smKV1[16][128]; // 4 KB
    threadgroup float   smS_flat[16 * 16]; // 1 KB
    threadgroup bfloat  smP[16][16];    // 0.5 KB
    threadgroup float   smM[16], smL[16], smAlpha[16];
    threadgroup int32_t sm_kj[16];
    // TOTAL = 9.75 KB -> 3 TGs/core!

    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; smAlpha[tid] = 0.0f; }

    device bfloat* q_base = q_pack + ((uint64_t)kh * p.sp_pad + b) * 4096ull;
    auto tQ_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, 16));
    auto tQ0 = tQ_dev.slice<128, 16>(0, 0);
    auto tQ1 = tQ_dev.slice<128, 16>(128, 0);
    auto tK0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(&smKV0[0][0], extents<int32_t, 128, 16>());
    auto tK1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(&smKV1[0][0], extents<int32_t, 128, 16>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 16, 16>,  tensor_inline>(&smP[0][0],   extents<int32_t, 16, 16>());

    constexpr auto desc_qk = matmul2d_descriptor(16, 16, 128, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;
    if (tid < 16u) {
        int32_t kj = -1;
        if (tid < n_kv) { int32_t raw = sb[tid]; if (raw >= 0 && (uint)raw <= pos) kj = raw; }
        sm_kj[tid] = kj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < n_kv; k0 += 16u) {
        // Phase 1: Full 256-dim burst K load (ONLY 2 ulong2 pairs/thread!)
        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_kj[r];
            if (kj >= 0) {
                uint64_t bk = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(k_cache + bk + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(k_cache + bk + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Back-to-back NAX Q@K^T -> smS_flat
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ0, tK0, cS);
        op_qk.run(tQ1, tK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS_flat[row * 16u + col] = (sm_kj[col] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Online softmax (16 cols, 3 rows/sg, lanes 0..15 active) OVERLAPPED with 256-wide V load!
        #pragma clang loop unroll(full)
        for (uint hh = 0u; hh < 3u; ++hh) {
            uint h_loc = sg * 3u + hh;
            float s = (lane < 16u) ? smS_flat[h_loc * 16u + lane] : -INFINITY;
            float m_blk = simd_max(s);
            float m_old = smM[h_loc];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
            float w = (s == -INFINITY) ? 0.0f : metal::exp(s - m_new);
            float l_blk = simd_sum(w);
            if (lane < 16u) smP[h_loc][lane] = (bfloat)w;
            if (lane == 0u) { smAlpha[h_loc] = alpha; smM[h_loc] = m_new; smL[h_loc] = smL[h_loc] * alpha + l_blk; }
        }
        if (tid < 64u) { smP[12u + (tid >> 4)][tid & 15u] = (bfloat)0.0f; }
        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_kj[r];
            if (kj >= 0) {
                uint64_t bv = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(v_cache + bv + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(v_cache + bv + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: Rescale + Back-to-back NAX P@V + prefetch next sm_kj
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }
        op_pv.run(tP, tK0, cO0);
        op_pv.run(tP, tK1, cO1);
        uint k_nxt = k0 + 16u;
        if (k_nxt < n_kv && tid < 16u) {
            int32_t kj = -1;
            if (k_nxt + tid < n_kv) { int32_t raw = sb[k_nxt + tid]; if (raw >= 0 && (uint)raw <= pos) kj = raw; }
            sm_kj[tid] = kj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const bfloat* row_b = fused + (uint64_t)b * p.fused_stride;
    #define STORE_LEAN256(cO, d_base) \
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
    STORE_LEAN256(cO0, 0u);
    STORE_LEAN256(cO1, 128u);
    #undef STORE_LEAN256
}


// ============================================================================
// Move 37 P8 Wave 2D: 2-Tok Pow2 32x32 Sparse QSA + Hardware Atomic-F32 MoE Down + DV=16 GDN Scan!
// ============================================================================

// Exact 2-token sorted union bitmask compaction into idle s_idx_scores_ (supports total_grp <= 8192 = 32K ctx!)
// Grid = (n_blk2), TG = (256)
kernel void qsa_idx_union_2tok(
    device const int32_t* sel  [[buffer(0)]], // [sp_n, 2051]
    device uint32_t* union_buf [[buffer(1)]], // cnt[4096], tail_cnt[4096], tail[n_blk2*8], grp[n_blk2*1024]
    constant QsaUnion4Params& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint blk = tgid;
    if (blk >= p.n_blk) return;
    uint b0 = blk * 2u;
    uint nb = min(2u, p.sp_n - b0);
    uint n_words = (p.total_grp + 15u) >> 4; // 16 groups x 2-bit mask per uint32 (<= 512 words = 2 KB!)

    threadgroup atomic_uint bm[512];
    threadgroup uint sg_tot[8], sg_off[8];

    for (uint i = tid; i < n_words; i += 256u) atomic_store_explicit(&bm[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_g_in = nb * 512u;
    for (uint i = tid; i < total_g_in; i += 256u) {
        uint bt = i >> 9, j = i & 511u;
        int32_t raw = sel[(uint64_t)(b0 + bt) * p.sparse_len + (j << 2)];
        if (raw >= 0) {
            uint g = (uint)raw >> 2;
            if (g < p.total_grp) {
                uint shift = (g & 15u) << 1;
                atomic_fetch_or_explicit(&bm[g >> 4], 1u << (shift + bt), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint32_t* out_cnt      = union_buf;
    device uint32_t* out_tail_cnt = union_buf + 4096u;
    device uint32_t* out_tail     = union_buf + 8192u;
    device uint32_t* out_grp      = union_buf + 65536u;
    device uint32_t* dst_grp      = out_grp + (uint64_t)blk * 1024ull;

    uint base_out = 0u;
    for (uint w0 = 0u; w0 < n_words; w0 += 256u) {
        uint wi = w0 + tid;
        uint w = (wi < n_words) ? atomic_load_explicit(&bm[wi], memory_order_relaxed) : 0u;
        uint nz = 0u;
        if (w != 0u) {
            uint m = (w | (w >> 1)) & 0x55555555u;
            nz = popcount(m);
        }
        uint sg_inc = simd_prefix_inclusive_sum(nz);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? sg_tot[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sg_off[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint exc = (sg_inc - nz) + sg_off[sg];
        if (nz > 0u) {
            uint pos = base_out + exc;
            uint gbase = wi << 4;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                uint m2 = (w >> (k * 2u)) & 3u;
                if (m2 != 0u) {
                    uint g = gbase + k;
                    if (g < p.total_grp && pos < 1024u) dst_grp[pos++] = (g << 2) | m2;
                }
            }
        }
        base_out += sg_off[7] + sg_tot[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_cnt[blk] = min(base_out, 1024u);
        uint32_t t_tok[8], t_m2[8];
        uint nt = 0u;
        for (uint bt = 0u; bt < nb; ++bt) {
            device const int32_t* s_tail = sel + (uint64_t)(b0 + bt) * p.sparse_len + 2048u;
            for (uint t = 0u; t < 3u; ++t) {
                int32_t tok = s_tail[t];
                if (tok < 0) continue;
                uint ut = (uint)tok;
                uint found = nt;
                for (uint k = 0u; k < nt; ++k) if (t_tok[k] == ut) { found = k; break; }
                if (found < nt) t_m2[found] |= (1u << bt);
                else if (nt < 8u) { t_tok[nt] = ut; t_m2[nt] = (1u << bt); nt++; }
            }
        }
        out_tail_cnt[blk] = nt;
        device uint32_t* dst_tail = out_tail + (uint64_t)blk * 8ull;
        for (uint k = 0u; k < nt; ++k) dst_tail[k] = (t_tok[k] << 2) | t_m2[k];
    }
}

// Exact Lossless 2-Token x 12-Head (Power-of-2 32x32x128 NAX, TG=128, 22.6 KB, FULL 256-wide burst, 4 barriers/tile!)
// ZERO register spill (identical cO0/cO1 shape to qsa_sdpa_prefill_nax_4tok!), HALF TGs, sorted KV reads!
// Grid = (2, n_blk2), TG = (128 = 4 sg)
kernel void qsa_sdpa_prefill_nax_2tok_sp(
    device bfloat* q_pack        [[buffer(0)]], // [2 kh, n_blk2, 32, 256]
    device const bfloat* fused   [[buffer(1)]], // [sp_n, 13952]
    device const bfloat* k_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const bfloat* v_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device const uint32_t* ubuf  [[buffer(4)]], // union_buf from qsa_idx_union_2tok
    device bfloat* out           [[buffer(5)]], // [sp_n, 24, 256]
    constant Qsa4TokSpParams& p  [[buffer(6)]], // sp_n, sp_pad=n_blk2, fused_stride, n_blk=n_blk2, scale
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh  = tgid.x;
    uint blk = tgid.y;
    if (kh >= 2u || blk >= p.n_blk) return;
    uint b0 = blk * 2u;
    uint nb = min(2u, p.sp_n - b0);

    uint n_ugrp  = ubuf[blk];
    uint n_utail = ubuf[4096u + blk];
    device const uint32_t* u_tail = ubuf + 8192u + (uint64_t)blk * 8ull;
    device const uint32_t* u_grp  = ubuf + 65536u + (uint64_t)blk * 1024ull;
    uint n_gtok = n_ugrp * 4u;
    uint n_utok = n_gtok + n_utail;

    threadgroup bfloat   smKV0[32][128];   // 8 KB
    threadgroup bfloat   smKV1[32][128];   // 8 KB
    threadgroup float    smS_flat[32 * 32];// 4 KB
    threadgroup bfloat   smP[32][32];      // 2 KB
    threadgroup float    smM[32], smL[32], smAlpha[32];
    threadgroup int32_t  sm_tok[32];
    threadgroup uint32_t sm_m2[32];
    // Total = 22.6 KB <= 32 KB!

    if (tid < 32u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; smAlpha[tid] = 0.0f; }

    device bfloat* q_base = q_pack + ((uint64_t)kh * p.sp_pad + blk) * 8192ull;
    auto tQ_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, 32));
    auto tQ0 = tQ_dev.slice<128, 32>(0, 0);
    auto tQ1 = tQ_dev.slice<128, 32>(128, 0);
    auto tK0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV0[0][0], extents<int32_t, 128, 32>());
    auto tK1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV1[0][0], extents<int32_t, 128, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smP[0][0],   extents<int32_t, 32, 32>());

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    // Preload sm_tok & sm_m2 for k0 = 0
    if (tid < 32u) {
        int32_t tok = -1; uint32_t m2 = 0u;
        if (tid < n_gtok) {
            uint32_t pk = u_grp[tid >> 2];
            tok = (int32_t)(((pk >> 2) << 2) | (tid & 3u));
            m2  = pk & 3u;
        } else if (tid < n_utok) {
            uint32_t pk = u_tail[tid - n_gtok];
            tok = (int32_t)(pk >> 2);
            m2  = pk & 3u;
        }
        sm_tok[tid] = tok;
        sm_m2[tid]  = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < n_utok; k0 += 32u) {
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_tok[r];
            if (kj >= 0) {
                uint64_t bk = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(k_cache + bk + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(k_cache + bk + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ0, tK0, cS);
        op_qk.run(tQ1, tK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            uint bt = (row >= 12u) ? 1u : 0u;
            bool ok = (row < 24u) && (bt < nb) && ((sm_m2[col] & (1u << bt)) != 0u);
            smS_flat[row * 32u + col] = ok ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 24 active rows (4 sg x 6 rows/sg) OVERLAPPED with 256-wide V load!
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 6u; ++rr) {
            uint row = sg * 6u + rr;
            float s = smS_flat[row * 32u + lane];
            float m_blk = simd_max(s);
            float m_old = smM[row];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2((m_old - m_new) * 1.44269504089f);
            float w = (s == -INFINITY) ? 0.0f : metal::fast::exp2((s - m_new) * 1.44269504089f);
            float l_blk = simd_sum(w);
            smP[row][lane] = (bfloat)w;
            if (lane == 0u) { smAlpha[row] = alpha; smM[row] = m_new; smL[row] = smL[row] * alpha + l_blk; }
        }
        { uint r = 24u + (tid >> 4), c = (tid & 15u) << 1; smP[r][c] = (bfloat)0.0f; smP[r][c + 1u] = (bfloat)0.0f; }
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_tok[r];
            if (kj >= 0) {
                uint64_t bv = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(v_cache + bv + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(v_cache + bv + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }
        op_pv.run(tP, tK0, cO0);
        op_pv.run(tP, tK1, cO1);
        uint k_nxt = k0 + 32u;
        if (k_nxt < n_utok && tid < 32u) {
            uint ki = k_nxt + tid;
            int32_t tok = -1; uint32_t m2 = 0u;
            if (ki < n_gtok) {
                uint32_t pk = u_grp[ki >> 2];
                tok = (int32_t)(((pk >> 2) << 2) | (ki & 3u));
                m2  = pk & 3u;
            } else if (ki < n_utok) {
                uint32_t pk = u_tail[ki - n_gtok];
                tok = (int32_t)(pk >> 2);
                m2  = pk & 3u;
            }
            sm_tok[tid] = tok;
            sm_m2[tid]  = m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define STORE_2T_SP(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            uint col = (d_base) + (uint)idx[0], row = (uint)idx[1]; \
            if (row < 24u) { \
                uint bt = (row >= 12u) ? 1u : 0u; \
                if (bt < nb) { \
                    uint hl = row - bt * 12u; \
                    uint h = kh * 12u + hl; \
                    float inv = (smL[row] > 0.0f) ? (1.0f / smL[row]) : 0.0f; \
                    float g = (float)fused[(uint64_t)(b0 + bt) * p.fused_stride + (uint64_t)h * 512ull + 256ull + col]; \
                    out[(uint64_t)(b0 + bt) * 6144ull + (uint64_t)h * 256ull + col] = (bfloat)((cO)[i] * inv * sigmoid_f32(g)); \
                } \
            } \
        }
    STORE_2T_SP(cO0, 0u);
    STORE_2T_SP(cO1, 128u);
    #undef STORE_2T_SP
}

// Move 37 R6 W4A: 16 KB (2 TGs/core!) BK=128 Stacked Gate+Up Q4 MoE NAX (TG=128, HALF barriers, 2x NAX K-depth, 1-pass 64x64 SwiGLU!)
kernel void moe_q4_bucket_gu_swiglu_nax_bk128(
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

    threadgroup bfloat smW[64][128]; // 16 KB -> 2 TGs/core! Also holds ALL 64x64 FP32 SwiGLU outputs in 1 single pass!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w = n0 + r_sub;
    uint64_t brw = (uint64_t)e * p.N + row_w;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 128, 64>());

    #define RUN_GU_BK128(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<128, BM_VAL>(0, (int32_t)base); \
        auto cGU = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 128u) { \
            uint g0 = k >> 6, g1 = g0 + 1u; \
            if (row_w < p.N) { \
                dequant_q4_16_to_bf16(wg_all + brw * kb, k + c_off,       (float)sg_all[brw*kg+g0], (float)bg_all[brw*kg+g0], &smW[r_sub][c_off]); \
                dequant_q4_16_to_bf16(wg_all + brw * kb, k + 64u + c_off, (float)sg_all[brw*kg+g1], (float)bg_all[brw*kg+g1], &smW[r_sub][64u + c_off]); \
                dequant_q4_16_to_bf16(wu_all + brw * kb, k + c_off,       (float)su_all[brw*kg+g0], (float)bu_all[brw*kg+g0], &smW[r_sub + 32u][c_off]); \
                dequant_q4_16_to_bf16(wu_all + brw * kb, k + 64u + c_off, (float)su_all[brw*kg+g1], (float)bu_all[brw*kg+g1], &smW[r_sub + 32u][64u + c_off]); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<128, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cGU); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        threadgroup float* smOut = (threadgroup float*)&smW[0][0]; \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) { \
            auto idx = cGU.get_multidimensional_index(i); \
            smOut[(uint)idx[1] * 64u + (uint)idx[0]] = cGU[i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = tid; i < cnt * 32u; i += 128u) { \
            uint lr = i >> 5, cc = i & 31u; \
            uint col = n0 + cc; \
            if (col < p.N) { \
                mid[(uint64_t)(base + lr) * p.N + col] = (bfloat)(silu_f32(smOut[lr * 64u + cc]) * smOut[lr * 64u + 32u + cc]); \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_GU_BK128(16); }
    else if (cnt <= 32u) { RUN_GU_BK128(32); }
    else                 { RUN_GU_BK128(64); }
    #undef RUN_GU_BK128
}

// Move 37 R6 W4A: 16 KB (2 TGs/core!) BK=128 Atomic-Float Direct-Combine Q4 MoE Down NAX (ONLY 5 K-iters = 10 barriers!)
kernel void moe_q4_bucket_down_nax_bk128_atomic(
    device bfloat* mid             [[buffer(0)]],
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
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup uint  sm_tok[64];
    threadgroup float sm_w[64];
    if (tid < cnt) {
        uint slot = sorted_s[base + tid];
        sm_tok[tid] = slot / p.top_k;
        sm_w[tid]   = router_w[slot];
    }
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
                float o = (float)(bfloat)simd_sum(a[i]);
                if (lane == 0u) atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[i] * p.N + r], o * sm_w[i], memory_order_relaxed);
            }
        }
        return;
    }

    threadgroup bfloat smW[64][128]; // 16 KB -> 2 TGs/core!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;
    uint64_t br0 = (uint64_t)e * p.N + row_w0, br1 = (uint64_t)e * p.N + row_w1;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 128, 64>());

    #define RUN_DN_BK128_AT(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<128, BM_VAL>(0, (int32_t)base); \
        auto cT = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 128u) { \
            uint g0 = k >> 6, g1 = g0 + 1u; \
            if (row_w0 < p.N) { \
                dequant_q4_16_to_bf16(wd_all + br0 * kb, k + c_off,       (float)sd_all[br0*kg+g0], (float)bd_all[br0*kg+g0], &smW[r_sub][c_off]); \
                dequant_q4_16_to_bf16(wd_all + br0 * kb, k + 64u + c_off, (float)sd_all[br0*kg+g1], (float)bd_all[br0*kg+g1], &smW[r_sub][64u + c_off]); \
            } \
            if (row_w1 < p.N) { \
                dequant_q4_16_to_bf16(wd_all + br1 * kb, k + c_off,       (float)sd_all[br1*kg+g0], (float)bd_all[br1*kg+g0], &smW[r_sub+32u][c_off]); \
                dequant_q4_16_to_bf16(wd_all + br1 * kb, k + 64u + c_off, (float)sd_all[br1*kg+g1], (float)bd_all[br1*kg+g1], &smW[r_sub+32u][64u + c_off]); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<128, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1]; \
            if (rr < cnt && col < p.N) { \
                float val = (float)(bfloat)cT[i] * sm_w[rr]; \
                atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[rr] * p.N + col], val, memory_order_relaxed); \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_DN_BK128_AT(16); }
    else if (cnt <= 32u) { RUN_DN_BK128_AT(32); }
    else                 { RUN_DN_BK128_AT(64); }
    #undef RUN_DN_BK128_AT
}

// Hardware M5 Atomic-Float Direct-Combine Q4 MoE Down NAX (8 KB -> 4 TGs/core, ZERO 210 MB s_moe_out_, ZERO moe_combine!)
// Accumulates weighted (bfloat)cT * router_w directly into 40 MB F32 SLC buffer!
kernel void moe_q4_bucket_down_nax_atomic(
    device bfloat* mid             [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint32_t* sorted_s[[buffer(2)]],
    device const uint2* work_tiles [[buffer(3)]],
    device const uchar* wd_all     [[buffer(4)]],
    device const bfloat* sd_all    [[buffer(5)]],
    device const bfloat* bd_all    [[buffer(6)]],
    device const float* router_w   [[buffer(7)]], // [B * 10]
    device atomic_float* out_f32   [[buffer(8)]], // [B, 2560] F32 (40 MB in SLC!)
    constant MoeBucketParams& p    [[buffer(9)]],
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

    threadgroup uint  sm_tok[64];
    threadgroup float sm_w[64];
    if (tid < cnt) {
        uint slot = sorted_s[base + tid];
        sm_tok[tid] = slot / p.top_k;
        sm_w[tid]   = router_w[slot];
    }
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
                float o = (float)(bfloat)simd_sum(a[i]);
                if (lane == 0u) atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[i] * p.N + r], o * sm_w[i], memory_order_relaxed);
            }
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // 8 KB -> 4 TGs/core!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;
    uint64_t br0 = (uint64_t)e * p.N + row_w0, br1 = (uint64_t)e * p.N + row_w1;
    uint total_rows = offsets[512] + 64u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    #define RUN_DN_AT(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<64, BM_VAL>(0, (int32_t)base); \
        auto cT = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 64u) { \
            uint g = k >> 6; \
            if (row_w0 < p.N) dequant_q4_16_to_bf16(wd_all + br0 * kb, k + c_off, (float)sd_all[br0*kg+g], (float)bd_all[br0*kg+g], &smW[r_sub][c_off]); \
            if (row_w1 < p.N) dequant_q4_16_to_bf16(wd_all + br1 * kb, k + c_off, (float)sd_all[br1*kg+g], (float)bd_all[br1*kg+g], &smW[r_sub+32u][c_off]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            auto sA = tA_dev.slice<64, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1]; \
            if (rr < cnt && col < p.N) { \
                float val = (float)(bfloat)cT[i] * sm_w[rr]; \
                atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[rr] * p.N + col], val, memory_order_relaxed); \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_DN_AT(16); }
    else if (cnt <= 32u) { RUN_DN_AT(32); }
    else                 { RUN_DN_AT(64); }
    #undef RUN_DN_AT
}

// 5 KB Direct-Device DV=16 GDN WY Scan (Grid=(8, 48)=384 TGs -> smooth 80-core balance, 4% vs 33% tail imbalance!)
kernel void gdn_wy_scan_32_dv16(
    device bfloat* in_W           [[buffer(0)]],
    device const bfloat* in_U     [[buffer(1)]],
    device bfloat* in_Q           [[buffer(2)]],
    device bfloat* in_K           [[buffer(3)]],
    device bfloat* in_intra       [[buffer(4)]],
    device const float*  in_cdec  [[buffer(5)]],
    device float* st_ring         [[buffer(6)]],
    device bfloat* Y_out          [[buffer(7)]],
    constant GdnWyParams& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint dv0 = tgid.x * 16u, vh = tgid.y;
    if (dv0 >= 128u || vh >= p.NV) return;

    threadgroup bfloat smS[16][128]; // 4 KB
    threadgroup bfloat smV[32][16];  // 1 KB -> ONLY 5 KB TOTAL (6 TGs/core!)

    constexpr auto desc_rd = matmul2d_descriptor(32, 16,  128, false, true,  false);
    constexpr auto desc_in = matmul2d_descriptor(32, 16,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_up = matmul2d_descriptor(16, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_rd, execution_simdgroups<4>> op_rd;
    matmul2d<desc_in, execution_simdgroups<4>> op_in;
    matmul2d<desc_up, execution_simdgroups<4>> op_up;

    auto tS  = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(&smS[0][0], extents<int32_t, 128, 16>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 16, 32>,  tensor_inline>(&smV[0][0], extents<int32_t, 16, 32>());
    auto tDK = tensor<device bfloat,      extents<int32_t, 128, 32>, tensor_inline>(in_K,       extents<int32_t, 128, 32>());

    uint64_t slot_elems = (uint64_t)p.NV * 16384ull;
    device float* st_base = st_ring + (uint64_t)p.cur_slot * slot_elems + (uint64_t)vh * 16384ull + (uint64_t)dv0 * 128ull;

    auto cS = op_up.get_destination_cooperative_tensor<decltype(tV), decltype(tDK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        cS[i] = st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]];
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint64_t ch128 = ((uint64_t)c * p.NV + vh) * 4096ull;
        uint64_t ch32  = ((uint64_t)c * p.NV + vh) * 1024ull;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = (bfloat)cS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_W + ch128, extents<int32_t, 128, 32>());
        auto cWS = op_rd.get_destination_cooperative_tensor<decltype(tW), decltype(tS), float>();
        op_rd.run(tW, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) {
            auto idx = cWS.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            smV[lt][dd] = (bfloat)((float)in_U[ch128 + lt * 128u + dv0 + dd] - cWS[i]);
        }

        auto tQ = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_Q + ch128, extents<int32_t, 128, 32>());
        auto cQS = op_rd.get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
        op_rd.run(tQ, tS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tI = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(in_intra + ch32, extents<int32_t, 32, 32>());
        auto cO = op_in.get_destination_cooperative_tensor<decltype(tI), decltype(tV), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = cQS[i];
        op_in.run(tI, tV, cO);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            uint t = t0 + lt;
            if (t < p.B) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv0 + dd] = (bfloat)cO[i];
        }

        float cdec = in_cdec[(uint64_t)c * p.NV + vh];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= cdec;
        auto tK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_K + ch128, extents<int32_t, 128, 32>());
        op_up.run(tV, tK, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]] = cS[i];
    }
}


// Move 37 P8: Fast Zero-smA Double-Buffered BM=32 BN=64 BK=64 Q8 NAX for c=8 concurrent MTP (B=17..32)!
// 16 KB smW[2][64][64], 1 barrier/K-tile, ZERO smA copy, exact BM=32! Grid = (ceil(N/64), ceil(M/32)), TG = (128 = 4 sg)
kernel void gemm_q8_nax_32x64(
    device bfloat* A        [[buffer(0)]], // [M (+128 pad), K]
    device const uchar* W   [[buffer(1)]], // [N, K] U8
    device const bfloat* S  [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi [[buffer(3)]], // [N, K/64]
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 32u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered
    uint m_pad = (p.M + 31u) & ~31u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW0    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1    = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_init = tA_dev.slice<64, 32>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2;
    uint c_off = (tid & 3u) << 4;
    uint n_grp = p.K >> 6;
    uint rw0 = n0 + r_sub, rw1 = rw0 + 32u;

    if (rw0 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw0 * p.K, c_off, (float)S[(uint64_t)rw0*n_grp], (float)Bi[(uint64_t)rw0*n_grp], &smW[0][r_sub][c_off]);
    else           { *(threadgroup ulong2*)&smW[0][r_sub][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[0][r_sub][c_off+8u]=ulong2(0ull); }
    if (rw1 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw1 * p.K, c_off, (float)S[(uint64_t)rw1*n_grp], (float)Bi[(uint64_t)rw1*n_grp], &smW[0][r_sub+32u][c_off]);
    else           { *(threadgroup ulong2*)&smW[0][r_sub+32u][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[0][r_sub+32u][c_off+8u]=ulong2(0ull); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        uint kn = k + 64u, nxt = stage ^ 1u;
        if (kn < p.K) {
            uint gn = kn >> 6;
            if (rw0 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw0 * p.K, kn + c_off, (float)S[(uint64_t)rw0*n_grp+gn], (float)Bi[(uint64_t)rw0*n_grp+gn], &smW[nxt][r_sub][c_off]);
            else           { *(threadgroup ulong2*)&smW[nxt][r_sub][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[nxt][r_sub][c_off+8u]=ulong2(0ull); }
            if (rw1 < p.N) dequant_q8_16_to_bf16(W + (uint64_t)rw1 * p.K, kn + c_off, (float)S[(uint64_t)rw1*n_grp+gn], (float)Bi[(uint64_t)rw1*n_grp+gn], &smW[nxt][r_sub+32u][c_off]);
            else           { *(threadgroup ulong2*)&smW[nxt][r_sub+32u][c_off]=ulong2(0ull); *(threadgroup ulong2*)&smW[nxt][r_sub+32u][c_off+8u]=ulong2(0ull); }
        }
        auto s0 = tA_dev.slice<64, 32>((int32_t)k, (int32_t)m0);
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


// ============================================================================
// Move 37 R5 Wave 1: 8KB SB Q8/HC NAX + Zero-Spill GDN WY + BM=128 Atomic MoE + Power-of-2 4-Tok BM=64 Sparse QSA!
// ============================================================================

// Move 37 R5: Single-Buffered 8 KB (3-4 TGs/core!) Zero-smA BM=128 BN=64 BK=64 Q8 NAX (TG=256 = 8 sg)!
kernel void gemm_q8_nax_128x64_sb8(
    device bfloat* A        [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 128u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[64][64]; // 8 KB -> 3-4 TGs/core!
    uint m_pad = (p.M + 127u) & ~127u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA_init = tA_dev.slice<64, 128>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint n_grp = p.K >> 6;
    uint rw = n0 + r_sub;
    device const uchar*  w_row = W  + (uint64_t)rw * p.K;
    device const bfloat* s_row = S  + (uint64_t)rw * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)rw * n_grp;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint g = k >> 6;
        if (rw < p.N) dequant_q8_16_to_bf16(w_row, k + c_off, (float)s_row[g], (float)b_row[g], &smW[r_sub][c_off]);
        else          { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto s0 = tA_dev.slice<64, 128>((int32_t)k, (int32_t)m0);
        op.run(s0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Move 37 R6 W3C: 16 KB (2 TGs/core!) Zero-smA BM=128 BN=64 BK=128 Q8 NAX (HALF barriers, 2x NAX K-depth, Coalesced ulong2 epilogue!)
kernel void gemm_q8_nax_128x64_bk128(
    device bfloat* A        [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 128u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[64][128]; // 16 KB -> 2 TGs/core! Also stages full 128x64 BF16 output for coalesced ulong2 burst stores!
    uint m_pad = (p.M + 127u) & ~127u;
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA_init = tA_dev.slice<128, 128>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint n_grp = p.K >> 6;
    uint rw = n0 + r_sub;
    device const uchar*  w_row = W  + (uint64_t)rw * p.K;
    device const bfloat* s_row = S  + (uint64_t)rw * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)rw * n_grp;

    for (uint k = 0u; k < p.K; k += 128u) {
        uint g0 = k >> 6, g1 = g0 + 1u;
        if (rw < p.N) {
            dequant_q8_16_to_bf16(w_row, k + c_off,       (float)s_row[g0], (float)b_row[g0], &smW[r_sub][c_off]);
            dequant_q8_16_to_bf16(w_row, k + 64u + c_off, (float)s_row[g1], (float)b_row[g1], &smW[r_sub][64u + c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_sub][c_off]       = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][c_off + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][64u + c_off] = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][72u + c_off] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto s0 = tA_dev.slice<128, 128>((int32_t)k, (int32_t)m0);
        op.run(s0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        threadgroup bfloat* smOut = &smW[0][0]; // [128][64] = 16 KB!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            smOut[(uint)idx[1] * 64u + (uint)idx[0]] = (bfloat)(do_silu ? silu_f32(c0[i] * 0.25f) : c0[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_rows = min(128u, p.M - m0);
        if (n0 + 64u <= p.N && (p.N & 7u) == 0u) {
            for (uint i = tid; i < n_rows * 8u; i += 256u) {
                uint rr = i >> 3, cc = (i & 7u) << 3;
                *(device ulong2*)(Cb + (uint64_t)(m0 + rr) * p.N + n0 + cc) = *(threadgroup const ulong2*)(smOut + rr * 64u + cc);
            }
        } else {
            for (uint i = tid; i < n_rows * 64u; i += 256u) {
                uint rr = i >> 6, cc = i & 63u;
                if (n0 + cc < p.N) Cb[(uint64_t)(m0 + rr) * p.N + n0 + cc] = smOut[rr * 64u + cc];
            }
        }
    }
}

// Move 37 R5: Single-Buffered 8 KB (3-4 TGs/core!) HC mix_up + reduce NAX (BM=64, BN=64, TG=256)
kernel void hc_mix_up_reduce_nax_64_sb(
    device bfloat* hc_down          [[buffer(0)]],
    device const bfloat* hc_normed  [[buffer(1)]],
    device const uchar* W           [[buffer(2)]],
    device const bfloat* S          [[buffer(3)]],
    device const bfloat* Bi         [[buffer(4)]],
    device bfloat* out              [[buffer(5)]],
    constant uint32_t& M            [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = stripe_tile_id(tgid.x, 40u) * 64u;
    if (m0 >= M || n0 >= 2560u) return;

    threadgroup bfloat smW[64][64]; // 8 KB -> 3-4 TGs/core!
    uint m_pad = (M + 63u) & ~63u;
    auto tD_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(hc_down, dextents<int32_t, 2>(320, (int32_t)m_pad));
    auto tW     = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tD_init = tD_dev.slice<64, 64>(0, (int32_t)m0);
    auto cTot = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW), float>();
    auto cS   = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) cTot[i] = 0.0f;

    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;

    for (uint s = 0u; s < 4u; ++s) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        uint rw = s * 2560u + n0 + r_sub;
        device const uchar*  wr = W  + (uint64_t)rw * 320ull;
        device const bfloat* sr = S  + (uint64_t)rw * 5ull;
        device const bfloat* br = Bi + (uint64_t)rw * 5ull;
        for (uint g = 0u; g < 5u; ++g) {
            dequant_q8_16_to_bf16(wr, (g << 6) + c_off, (float)sr[g], (float)br[g], &smW[r_sub][c_off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sD = tD_dev.slice<64, 64>((int32_t)(g << 6), (int32_t)m0);
            op.run(sD, tW, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < M) {
                float hn = (float)hc_normed[(uint64_t)row * 10240ull + (uint64_t)s * 2560ull + col];
                cTot[i] = fma(hn, sigmoid_f32((float)(bfloat)cS[i]), cTot[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) {
        auto idx = cTot.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < M) out[(uint64_t)row * 2560ull + col] = (bfloat)(cTot[i] * 0.25f);
    }
}

// Move 37 R5: Zero-Spill fast::exp2 GDN WY Prep (eliminates float m_col[32] stack spill + 226M metal::exp!)
kernel void gdn_wy_prep_32_v2(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* fused_in [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device bfloat* out_W          [[buffer(4)]],
    device bfloat* out_U          [[buffer(5)]],
    device bfloat* out_Q          [[buffer(6)]],
    device bfloat* out_K          [[buffer(7)]],
    device bfloat* out_intra      [[buffer(8)]],
    device float*  out_cdec       [[buffer(9)]],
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

    threadgroup uint  smK_raw[2048];
    threadgroup uint  smB_raw[2048];
    threadgroup float smCumG[32], smBeta[32];
    threadgroup bfloat* smK = (threadgroup bfloat*)smK_raw;
    threadgroup bfloat* smB = (threadgroup bfloat*)smB_raw;

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];
    constexpr float LOG2E = 1.44269504089f;

    if (sg == 0u) {
        float g_v = 0.0f, b_v = 0.0f;
        if (lane < tn) {
            device const bfloat* ab_t = fused_in + (uint64_t)(t0 + lane) * p.in_stride + p.ab_off;
            g_v = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
            b_v = sigmoid_f32((float)ab_t[p.NV + vh]);
        }
        float cg = simd_prefix_inclusive_sum(g_v);
        smCumG[lane] = cg;
        smBeta[lane] = b_v;
        if (lane == 31u) out_cdec[(uint64_t)c * p.NV + vh] = metal::fast::exp2(cg * LOG2E);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ch_base128 = ((uint64_t)c * p.NV + vh) * 4096ull;
    uint64_t ch_base32  = ((uint64_t)c * p.NV + vh) * 1024ull;
    float cg_last = smCumG[31];

    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(kv);
            *(threadgroup bfloat4*)(smB + lt * 128u + dk0) = bfloat4(qv);
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(qv * metal::fast::exp2(smCumG[lt] * LOG2E));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(kv * metal::fast::exp2((cg_last - smCumG[lt]) * LOG2E));
        } else {
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(smB + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_kk = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_lu = matmul2d_descriptor(32, 128, 32,  false, false, false);
    matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
    matmul2d<desc_lu, execution_simdgroups<4>> op_lu;
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smK, extents<int32_t, 128, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());

    {
        auto cQK = op_kk.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        op_kk.run(tB, tK, cQK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) {
            auto idx = cQK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            float v = (col <= row) ? (cQK[i] * metal::fast::exp2((smCumG[row] - smCumG[col]) * LOG2E)) : 0.0f;
            out_intra[ch_base32 + row * 32u + col] = (bfloat)v;
        }
    }
    auto cKK = op_kk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op_kk.run(tK, tK, cKK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float*  smM_flat = (threadgroup float*)smB_raw;
    threadgroup bfloat* smInv    = (threadgroup bfloat*)(smB_raw + 1024);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
        auto idx = cKK.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        smM_flat[row * 32u + col] = (col < row) ? (-smBeta[row] * cKK[i] * metal::fast::exp2((smCumG[row] - smCumG[col]) * LOG2E)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    } else {
        for (uint lt = sg - 1u; lt < 32u; lt += 3u) {
            float sc = smBeta[lt] * metal::fast::exp2(smCumG[lt] * LOG2E);
            threadgroup bfloat4* kp = (threadgroup bfloat4*)(smK + lt * 128u + dk0);
            *kp = bfloat4(float4(*kp) * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) smInv[i] = (bfloat)smM_flat[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tIn = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smInv, extents<int32_t, 32, 32>());
    {
        auto cW = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tK), float>();
        op_lu.run(tIn, tK, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            out_W[ch_base128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            device const bfloat* qkv_t = qkv_conv + (uint64_t)(t0 + lt) * 10240ull;
            float4 vv = float4(*(device const bfloat4*)(qkv_t + 4096ull + (uint64_t)vh * 128ull + dk0));
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(vv * smBeta[lt]);
        } else {
            *(threadgroup bfloat4*)(smK + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tK), float>();
        op_lu.run(tIn, tK, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            out_U[ch_base128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[i];
        }
    }
}



// ============================================================================
// Move 37 Round 7 Prefill Rocket Kernels (100% 0-ULP Bit-Exact!)
// ============================================================================

inline void dequant_q8_reg_to_bf16(uint4 v, float sc, float bi, threadgroup bfloat* dst) {
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(unpack_q8_4(v.x), sc, bi));
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(unpack_q8_4(v.y), sc, bi));
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(unpack_q8_4(v.z), sc, bi));
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(unpack_q8_4(v.w), sc, bi));
}

inline void dequant_q4_reg_to_bf16(uint2 v, float sc, float bi, threadgroup bfloat* dst) {
    float4 e0 = fma(unpack_q4_even(v.x), sc, bi), o0 = fma(unpack_q4_odd(v.x), sc, bi);
    float4 e1 = fma(unpack_q4_even(v.y), sc, bi), o1 = fma(unpack_q4_odd(v.y), sc, bi);
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(float4(e0.x, o0.x, e0.y, o0.y));
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(float4(e0.z, o0.z, e0.w, o0.w));
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(float4(e1.x, o1.x, e1.y, o1.y));
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(float4(e1.z, o1.z, e1.w, o1.w));
}

// 1. Move 37 R7: Software-Pipelined Padded LDS=136 Zero-smA BM=128 BN=64 BK=128 Q8 NAX
// Proven -62.5ms @ 16K (+2.0% 16K, +7.7% 16Kdiv) vs unpadded smW[64][128]!
kernel void gemm_q8_nax_128x64_bk128_p136(
    device bfloat* A        [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device uchar* C_raw     [[buffer(4)]],
    constant Q8NaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 128u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[64][136]; // 17.4 KB bank-conflict-free padded LDS=136!
    uint m_pad = (p.M + 127u) & ~127u;
    auto tA_dev  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW_full = tensor<threadgroup bfloat, extents<int32_t, 136, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 136, 64>());
    auto tW      = tW_full.slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA_init = tA_dev.slice<128, 128>(0, (int32_t)m0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint n_grp = p.K >> 6;
    uint rw = n0 + r_sub;
    bool ok_w = (rw < p.N);
    device const uchar*  w_row = W  + (uint64_t)rw * p.K;
    device const bfloat* s_row = S  + (uint64_t)rw * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)rw * n_grp;

    uint4 v0_c = uint4(0u), v1_c = uint4(0u);
    float s0_c = 0.0f, b0_c = 0.0f, s1_c = 0.0f, b1_c = 0.0f;
    if (ok_w) {
        v0_c = *(device const uint4*)(w_row + c_off);
        v1_c = *(device const uint4*)(w_row + 64u + c_off);
        s0_c = (float)s_row[0]; b0_c = (float)b_row[0];
        s1_c = (float)s_row[1]; b1_c = (float)b_row[1];
    }

    for (uint k = 0u; k < p.K; k += 128u) {
        if (ok_w) {
            dequant_q8_reg_to_bf16(v0_c, s0_c, b0_c, &smW[r_sub][c_off]);
            dequant_q8_reg_to_bf16(v1_c, s1_c, b1_c, &smW[r_sub][64u + c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_sub][c_off]       = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][c_off + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][64u + c_off] = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][72u + c_off] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kn = k + 128u;
        if (kn < p.K && ok_w) {
            uint gn = kn >> 6;
            v0_c = *(device const uint4*)(w_row + kn + c_off);
            v1_c = *(device const uint4*)(w_row + kn + 64u + c_off);
            s0_c = (float)s_row[gn];      b0_c = (float)b_row[gn];
            s1_c = (float)s_row[gn + 1u]; b1_c = (float)b_row[gn + 1u];
        }
        auto s0 = tA_dev.slice<128, 128>((int32_t)k, (int32_t)m0);
        op.run(s0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        threadgroup bfloat* smOut = &smW[0][0];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            smOut[(uint)idx[1] * 64u + (uint)idx[0]] = (bfloat)(do_silu ? silu_f32(c0[i] * 0.25f) : c0[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_rows = min(128u, p.M - m0);
        if (n0 + 64u <= p.N && (p.N & 7u) == 0u) {
            for (uint i = tid; i < n_rows * 8u; i += 256u) {
                uint rr = i >> 3, cc = (i & 7u) << 3;
                *(device ulong2*)(Cb + (uint64_t)(m0 + rr) * p.N + n0 + cc) = *(threadgroup const ulong2*)(smOut + rr * 64u + cc);
            }
        } else {
            for (uint i = tid; i < n_rows * 64u; i += 256u) {
                uint rr = i >> 6, cc = i & 63u;
                if (n0 + cc < p.N) Cb[(uint64_t)(m0 + rr) * p.N + n0 + cc] = smOut[rr * 64u + cc];
            }
        }
    }
}

// 2A. Move 37 R7: 4-SG BM=16/32/64 BN=64 BK=128 Padded LDS=136 Software-Pipelined Q4 MoE Gate+Up+SwiGLU!
// Keeps full 512-expert TG occupancy (TG=128, tile_m=64) while eliminating LDS bank conflicts & hiding Q4 loads behind op.run!
kernel void moe_q4_bucket_gu_swiglu_nax_bk128_p136(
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

    threadgroup bfloat smW[64][136]; // 17.4 KB padded LDS=136! Also holds 64x64 FP32 SwiGLU outputs in 1 pass!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w = n0 + r_sub;
    bool ok_w = (row_w < p.N);
    uint64_t brw = (uint64_t)e * p.N + row_w;
    device const uchar*  wg_r = wg_all + brw * kb, *wu_r = wu_all + brw * kb;
    device const bfloat* sg_r = sg_all + brw * kg, *bg_r = bg_all + brw * kg;
    device const bfloat* su_r = su_all + brw * kg, *bu_r = bu_all + brw * kg;

    uint total_rows = offsets[512] + 64u;
    auto tA_dev  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_sorted, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW_full = tensor<threadgroup bfloat, extents<int32_t, 136, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 136, 64>());
    auto tW      = tW_full.slice<128, 64>(0, 0);

    uint2 vg0 = uint2(0u), vg1 = uint2(0u), vu0 = uint2(0u), vu1 = uint2(0u);
    float sg0 = 0.0f, bg0 = 0.0f, sg1 = 0.0f, bg1 = 0.0f;
    float su0 = 0.0f, bu0 = 0.0f, su1 = 0.0f, bu1 = 0.0f;
    if (ok_w) {
        vg0 = *(device const uint2*)(wg_r + (c_off >> 1));
        vg1 = *(device const uint2*)(wg_r + ((64u + c_off) >> 1));
        vu0 = *(device const uint2*)(wu_r + (c_off >> 1));
        vu1 = *(device const uint2*)(wu_r + ((64u + c_off) >> 1));
        sg0 = (float)sg_r[0]; bg0 = (float)bg_r[0]; sg1 = (float)sg_r[1]; bg1 = (float)bg_r[1];
        su0 = (float)su_r[0]; bu0 = (float)bu_r[0]; su1 = (float)su_r[1]; bu1 = (float)bu_r[1];
    }

    #define RUN_GU_BK128_P136(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<128, BM_VAL>(0, (int32_t)base); \
        auto cGU = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 128u) { \
            if (ok_w) { \
                dequant_q4_reg_to_bf16(vg0, sg0, bg0, &smW[r_sub][c_off]); \
                dequant_q4_reg_to_bf16(vg1, sg1, bg1, &smW[r_sub][64u + c_off]); \
                dequant_q4_reg_to_bf16(vu0, su0, bu0, &smW[r_sub + 32u][c_off]); \
                dequant_q4_reg_to_bf16(vu1, su1, bu1, &smW[r_sub + 32u][64u + c_off]); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint kn = k + 128u; \
            if (kn < p.K && ok_w) { \
                uint gn0 = kn >> 6, gn1 = gn0 + 1u; \
                vg0 = *(device const uint2*)(wg_r + ((kn + c_off) >> 1)); \
                vg1 = *(device const uint2*)(wg_r + ((kn + 64u + c_off) >> 1)); \
                vu0 = *(device const uint2*)(wu_r + ((kn + c_off) >> 1)); \
                vu1 = *(device const uint2*)(wu_r + ((kn + 64u + c_off) >> 1)); \
                sg0 = (float)sg_r[gn0]; bg0 = (float)bg_r[gn0]; sg1 = (float)sg_r[gn1]; bg1 = (float)bg_r[gn1]; \
                su0 = (float)su_r[gn0]; bu0 = (float)bu_r[gn0]; su1 = (float)su_r[gn1]; bu1 = (float)bu_r[gn1]; \
            } \
            auto sA = tA_dev.slice<128, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cGU); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        threadgroup float* smOut = (threadgroup float*)&smW[0][0]; \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) { \
            auto idx = cGU.get_multidimensional_index(i); \
            smOut[(uint)idx[1] * 64u + (uint)idx[0]] = cGU[i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = tid; i < cnt * 32u; i += 128u) { \
            uint lr = i >> 5, cc = i & 31u; \
            uint col = n0 + cc; \
            if (col < p.N) { \
                mid[(uint64_t)(base + lr) * p.N + col] = (bfloat)(silu_f32(smOut[lr * 64u + cc]) * smOut[lr * 64u + 32u + cc]); \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_GU_BK128_P136(16); }
    else if (cnt <= 32u) { RUN_GU_BK128_P136(32); }
    else if (cnt <= 48u) { RUN_GU_BK128_P136(48); }
    else                 { RUN_GU_BK128_P136(64); }
    #undef RUN_GU_BK128_P136
}

// 2B. Move 37 R7: 4-SG BM=16/32/64 BN=64 BK=128 Padded LDS=136 Software-Pipelined Q4 MoE Down NAX (Atomic F32!)
kernel void moe_q4_bucket_down_nax_bk128_atomic_p136(
    device bfloat* mid             [[buffer(0)]],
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
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup uint  sm_tok[64];
    threadgroup float sm_w[64];
    if (tid < cnt) {
        uint slot = sorted_s[base + tid];
        sm_tok[tid] = slot / p.top_k;
        sm_w[tid]   = router_w[slot];
    }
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
                float o = (float)(bfloat)simd_sum(a[i]);
                if (lane == 0u) atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[i] * p.N + r], o * sm_w[i], memory_order_relaxed);
            }
        }
        return;
    }

    threadgroup bfloat smW[64][136]; // 17.4 KB bank-conflict-free padded LDS=136!
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;
    bool ok0 = (row_w0 < p.N), ok1 = (row_w1 < p.N);
    uint64_t br0 = (uint64_t)e * p.N + row_w0, br1 = (uint64_t)e * p.N + row_w1;
    device const uchar*  wd0_r = wd_all + br0 * kb, *wd1_r = wd_all + br1 * kb;
    device const bfloat* sd0_r = sd_all + br0 * kg, *bd0_r = bd_all + br0 * kg;
    device const bfloat* sd1_r = sd_all + br1 * kg, *bd1_r = bd_all + br1 * kg;

    uint total_rows = offsets[512] + 64u;
    auto tA_dev  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid, dextents<int32_t, 2>((int32_t)p.K, (int32_t)total_rows));
    auto tW_full = tensor<threadgroup bfloat, extents<int32_t, 136, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 136, 64>());
    auto tW      = tW_full.slice<128, 64>(0, 0);

    uint2 v00 = uint2(0u), v01 = uint2(0u), v10 = uint2(0u), v11 = uint2(0u);
    float s00 = 0.0f, b00 = 0.0f, s01 = 0.0f, b01 = 0.0f;
    float s10 = 0.0f, b10 = 0.0f, s11 = 0.0f, b11 = 0.0f;
    if (ok0) {
        v00 = *(device const uint2*)(wd0_r + (c_off >> 1));
        v01 = *(device const uint2*)(wd0_r + ((64u + c_off) >> 1));
        s00 = (float)sd0_r[0]; b00 = (float)bd0_r[0]; s01 = (float)sd0_r[1]; b01 = (float)bd0_r[1];
    }
    if (ok1) {
        v10 = *(device const uint2*)(wd1_r + (c_off >> 1));
        v11 = *(device const uint2*)(wd1_r + ((64u + c_off) >> 1));
        s10 = (float)sd1_r[0]; b10 = (float)bd1_r[0]; s11 = (float)sd1_r[1]; b11 = (float)bd1_r[1];
    }

    #define RUN_DN_BK128_AT_P136(BM_VAL) do { \
        constexpr auto desc = matmul2d_descriptor(BM_VAL, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
        matmul2d<desc, execution_simdgroups<4>> op; \
        auto s_init = tA_dev.slice<128, BM_VAL>(0, (int32_t)base); \
        auto cT = op.get_destination_cooperative_tensor<decltype(s_init), decltype(tW), float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; \
        for (uint k = 0u; k < p.K; k += 128u) { \
            if (ok0) { \
                dequant_q4_reg_to_bf16(v00, s00, b00, &smW[r_sub][c_off]); \
                dequant_q4_reg_to_bf16(v01, s01, b01, &smW[r_sub][64u + c_off]); \
            } \
            if (ok1) { \
                dequant_q4_reg_to_bf16(v10, s10, b10, &smW[r_sub + 32u][c_off]); \
                dequant_q4_reg_to_bf16(v11, s11, b11, &smW[r_sub + 32u][64u + c_off]); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint kn = k + 128u; \
            if (kn < p.K) { \
                uint gn0 = kn >> 6, gn1 = gn0 + 1u; \
                if (ok0) { \
                    v00 = *(device const uint2*)(wd0_r + ((kn + c_off) >> 1)); \
                    v01 = *(device const uint2*)(wd0_r + ((kn + 64u + c_off) >> 1)); \
                    s00 = (float)sd0_r[gn0]; b00 = (float)bd0_r[gn0]; s01 = (float)sd0_r[gn1]; b01 = (float)bd0_r[gn1]; \
                } \
                if (ok1) { \
                    v10 = *(device const uint2*)(wd1_r + ((kn + c_off) >> 1)); \
                    v11 = *(device const uint2*)(wd1_r + ((kn + 64u + c_off) >> 1)); \
                    s10 = (float)sd1_r[gn0]; b10 = (float)bd1_r[gn0]; s11 = (float)sd1_r[gn1]; b11 = (float)bd1_r[gn1]; \
                } \
            } \
            auto sA = tA_dev.slice<128, BM_VAL>((int32_t)k, (int32_t)base); \
            op.run(sA, tW, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1]; \
            if (rr < cnt && col < p.N) { \
                float val = (float)(bfloat)cT[i] * sm_w[rr]; \
                atomic_fetch_add_explicit(&out_f32[(uint64_t)sm_tok[rr] * p.N + col], val, memory_order_relaxed); \
            } \
        } \
    } while (0)

    if (cnt <= 16u)      { RUN_DN_BK128_AT_P136(16); }
    else if (cnt <= 32u) { RUN_DN_BK128_AT_P136(32); }
    else if (cnt <= 48u) { RUN_DN_BK128_AT_P136(48); }
    else                 { RUN_DN_BK128_AT_P136(64); }
    #undef RUN_DN_BK128_AT_P136
}

// 3. Move 37 R7: Padded LDS=72 (9.2 KB -> 3 TGs/core!) Software-Pipelined HC mix_up + reduce NAX
kernel void hc_mix_up_reduce_nax_64_sb_p72(
    device bfloat* hc_down          [[buffer(0)]],
    device const bfloat* hc_normed  [[buffer(1)]],
    device const uchar* W           [[buffer(2)]],
    device const bfloat* S          [[buffer(3)]],
    device const bfloat* Bi         [[buffer(4)]],
    device bfloat* out              [[buffer(5)]],
    constant uint32_t& M            [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = stripe_tile_id(tgid.x, 40u) * 64u;
    if (m0 >= M || n0 >= 2560u) return;

    threadgroup bfloat smW[64][72]; // 9.2 KB bank-conflict-free -> 3 TGs/core!
    uint m_pad = (M + 63u) & ~63u;
    auto tD_dev  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(hc_down, dextents<int32_t, 2>(320, (int32_t)m_pad));
    auto tW_full = tensor<threadgroup bfloat, extents<int32_t, 72, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 72, 64>());
    auto tW      = tW_full.slice<64, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tD_init = tD_dev.slice<64, 64>(0, (int32_t)m0);
    auto cTot = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW), float>();
    auto cS   = op.get_destination_cooperative_tensor<decltype(tD_init), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) cTot[i] = 0.0f;

    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;

    uint4 v_c = *(device const uint4*)(W + (uint64_t)(n0 + r_sub) * 320ull + c_off);
    float s_c = (float)S[(uint64_t)(n0 + r_sub) * 5ull];
    float b_c = (float)Bi[(uint64_t)(n0 + r_sub) * 5ull];

    for (uint s = 0u; s < 4u; ++s) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        uint rw = s * 2560u + n0 + r_sub;
        device const uchar*  wr = W  + (uint64_t)rw * 320ull;
        device const bfloat* sr = S  + (uint64_t)rw * 5ull;
        device const bfloat* br = Bi + (uint64_t)rw * 5ull;
        for (uint g = 0u; g < 5u; ++g) {
            dequant_q8_reg_to_bf16(v_c, s_c, b_c, &smW[r_sub][c_off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g + 1u < 5u) {
                uint gn = g + 1u;
                v_c = *(device const uint4*)(wr + (gn << 6) + c_off);
                s_c = (float)sr[gn]; b_c = (float)br[gn];
            } else if (s + 1u < 4u) {
                uint rwn = (s + 1u) * 2560u + n0 + r_sub;
                v_c = *(device const uint4*)(W + (uint64_t)rwn * 320ull + c_off);
                s_c = (float)S[(uint64_t)rwn * 5ull];
                b_c = (float)Bi[(uint64_t)rwn * 5ull];
            }
            auto sD = tD_dev.slice<64, 64>((int32_t)(g << 6), (int32_t)m0);
            op.run(sD, tW, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < M) {
                float hn = (float)hc_normed[(uint64_t)row * 10240ull + (uint64_t)s * 2560ull + col];
                cTot[i] = fma(hn, sigmoid_f32((float)(bfloat)cS[i]), cTot[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) if (cTot.is_valid_element(i)) {
        auto idx = cTot.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < M) out[(uint64_t)row * 2560ull + col] = (bfloat)(cTot[i] * 0.25f);
    }
}

// 4A. Move 37 R7: Zero-Spill Bank-Conflict-Free LDS=136 2-Token Sparse QSA SDPA (4 barriers/iter!)
kernel void qsa_sdpa_prefill_nax_2tok_sp_p136(
    device bfloat* q_pack        [[buffer(0)]],
    device const bfloat* fused   [[buffer(1)]],
    device const bfloat* k_cache [[buffer(2)]],
    device const bfloat* v_cache [[buffer(3)]],
    device const uint32_t* ubuf  [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant Qsa4TokSpParams& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint kh  = tgid.x;
    uint blk = tgid.y;
    if (kh >= 2u || blk >= p.n_blk) return;
    uint b0 = blk * 2u;
    uint nb = min(2u, p.sp_n - b0);

    uint n_ugrp  = ubuf[blk];
    uint n_utail = ubuf[4096u + blk];
    device const uint32_t* u_tail = ubuf + 8192u + (uint64_t)blk * 8ull;
    device const uint32_t* u_grp  = ubuf + 65536u + (uint64_t)blk * 1024ull;
    uint n_gtok = n_ugrp * 4u;
    uint n_utok = n_gtok + n_utail;

    threadgroup bfloat   smKV0[32][136]; // 8.7 KB padded LDS=136
    threadgroup bfloat   smKV1[32][136]; // 8.7 KB padded LDS=136
    threadgroup float    smS_flat[32][36];// 4.6 KB padded
    threadgroup bfloat   smP[32][40];    // 2.5 KB padded
    threadgroup float    smM[32], smL[32], smAlpha[32];
    threadgroup int32_t  sm_tok[32];
    threadgroup uint32_t sm_m2[32];
    // Total = 25.1 KB <= 32 KB! Zero extra registers!

    if (tid < 32u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; smAlpha[tid] = 0.0f; }
    { uint r = 24u + (tid >> 4), c = (tid & 15u) << 1; smP[r][c] = (bfloat)0.0f; smP[r][c + 1u] = (bfloat)0.0f; }

    device bfloat* q_base = q_pack + ((uint64_t)kh * p.sp_pad + blk) * 8192ull;
    auto tQ_dev   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, 32));
    auto tQ0      = tQ_dev.slice<128, 32>(0, 0);
    auto tQ1      = tQ_dev.slice<128, 32>(128, 0);
    auto tK0_full = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(&smKV0[0][0], extents<int32_t, 136, 32>());
    auto tK1_full = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(&smKV1[0][0], extents<int32_t, 136, 32>());
    auto tP_full  = tensor<threadgroup bfloat, extents<int32_t, 40, 32>,  tensor_inline>(&smP[0][0],   extents<int32_t, 40, 32>());
    auto tK0      = tK0_full.slice<128, 32>(0, 0);
    auto tK1      = tK1_full.slice<128, 32>(0, 0);
    auto tP       = tP_full.slice<32, 32>(0, 0);

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    if (tid < 32u) {
        int32_t tok = -1; uint32_t m2 = 0u;
        if (tid < n_gtok) {
            uint32_t pk = u_grp[tid >> 2];
            tok = (int32_t)(((pk >> 2) << 2) | (tid & 3u));
            m2  = pk & 3u;
        } else if (tid < n_utok) {
            uint32_t pk = u_tail[tid - n_gtok];
            tok = (int32_t)(pk >> 2);
            m2  = pk & 3u;
        }
        sm_tok[tid] = tok;
        sm_m2[tid]  = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < n_utok; k0 += 32u) {
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_tok[r];
            if (kj >= 0) {
                uint64_t bk = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(k_cache + bk + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(k_cache + bk + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ0, tK0, cS);
        op_qk.run(tQ1, tK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            uint bt = (row >= 12u) ? 1u : 0u;
            bool ok = (row < 24u) && (bt < nb) && ((sm_m2[col] & (1u << bt)) != 0u);
            smS_flat[row][col] = ok ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 6u; ++rr) {
            uint row = sg * 6u + rr;
            float s = smS_flat[row][lane];
            float m_blk = simd_max(s);
            float m_old = smM[row];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2((m_old - m_new) * 1.44269504089f);
            float w = (s == -INFINITY) ? 0.0f : metal::fast::exp2((s - m_new) * 1.44269504089f);
            float l_blk = simd_sum(w);
            smP[row][lane] = (bfloat)w;
            if (lane == 0u) { smAlpha[row] = alpha; smM[row] = m_new; smL[row] = smL[row] * alpha + l_blk; }
        }
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            int32_t kj = sm_tok[r];
            if (kj >= 0) {
                uint64_t bv = (uint64_t)kj * 512ull + (uint64_t)kh * 256ull;
                *(threadgroup ulong2*)&smKV0[r][c] = *(device const ulong2*)(v_cache + bv + c);
                *(threadgroup ulong2*)&smKV1[r][c] = *(device const ulong2*)(v_cache + bv + 128ull + c);
            } else {
                *(threadgroup ulong2*)&smKV0[r][c] = ulong2(0ull);
                *(threadgroup ulong2*)&smKV1[r][c] = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint row = (uint)cO0.get_multidimensional_index(i)[1];
            float a = smAlpha[row];
            cO0[i] *= a; cO1[i] *= a;
        }
        op_pv.run(tP, tK0, cO0);
        op_pv.run(tP, tK1, cO1);
        uint k_nxt = k0 + 32u;
        if (k_nxt < n_utok && tid < 32u) {
            uint ki = k_nxt + tid;
            int32_t tok = -1; uint32_t m2 = 0u;
            if (ki < n_gtok) {
                uint32_t pk = u_grp[ki >> 2];
                tok = (int32_t)(((pk >> 2) << 2) | (ki & 3u));
                m2  = pk & 3u;
            } else if (ki < n_utok) {
                uint32_t pk = u_tail[ki - n_gtok];
                tok = (int32_t)(pk >> 2);
                m2  = pk & 3u;
            }
            sm_tok[tid] = tok;
            sm_m2[tid]  = m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define STORE_2T_P136(cO, d_base) \
        for (uint16_t i = 0; i < (cO).get_capacity(); ++i) if ((cO).is_valid_element(i)) { \
            auto idx = (cO).get_multidimensional_index(i); \
            uint col = (d_base) + (uint)idx[0], row = (uint)idx[1]; \
            if (row < 24u) { \
                uint bt = (row >= 12u) ? 1u : 0u; \
                if (bt < nb) { \
                    uint hl = row - bt * 12u; \
                    uint h = kh * 12u + hl; \
                    float inv = (smL[row] > 0.0f) ? (1.0f / smL[row]) : 0.0f; \
                    float g = (float)fused[(uint64_t)(b0 + bt) * p.fused_stride + (uint64_t)h * 512ull + 256ull + col]; \
                    out[(uint64_t)(b0 + bt) * 6144ull + (uint64_t)h * 256ull + col] = (bfloat)((cO)[i] * inv * sigmoid_f32(g)); \
                } \
            } \
        }
    STORE_2T_P136(cO0, 0u);
    STORE_2T_P136(cO1, 128u);
    #undef STORE_2T_P136
}

// 5. Move 37 R7: Bank-Conflict-Free LDS=136 GDN WY Prep (smK/smB[32][136], smM[32][36], smInv[32][40])!
kernel void gdn_wy_prep_32_v2_p136(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* fused_in [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device bfloat* out_W          [[buffer(4)]],
    device bfloat* out_U          [[buffer(5)]],
    device bfloat* out_Q          [[buffer(6)]],
    device bfloat* out_K          [[buffer(7)]],
    device bfloat* out_intra      [[buffer(8)]],
    device float*  out_cdec       [[buffer(9)]],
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

    threadgroup uint  smK_raw[2176]; // 32 * 136 bfloats = 8,704 B
    threadgroup uint  smB_raw[2176]; // 32 * 136 bfloats = 8,704 B
    threadgroup float smCumG[32], smBeta[32];
    threadgroup bfloat* smK = (threadgroup bfloat*)smK_raw;
    threadgroup bfloat* smB = (threadgroup bfloat*)smB_raw;

    float exp_A = metal::precise::exp((float)A_log[vh]);
    float dt_b  = (float)dt_bias[vh];
    constexpr float LOG2E = 1.44269504089f;

    if (sg == 0u) {
        float g_v = 0.0f, b_v = 0.0f;
        if (lane < tn) {
            device const bfloat* ab_t = fused_in + (uint64_t)(t0 + lane) * p.in_stride + p.ab_off;
            g_v = -exp_A * softplus_f32((float)ab_t[vh] + dt_b);
            b_v = sigmoid_f32((float)ab_t[p.NV + vh]);
        }
        float cg = simd_prefix_inclusive_sum(g_v);
        smCumG[lane] = cg;
        smBeta[lane] = b_v;
        if (lane == 31u) out_cdec[(uint64_t)c * p.NV + vh] = metal::fast::exp2(cg * LOG2E);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ch_base128 = ((uint64_t)c * p.NV + vh) * 4096ull;
    uint64_t ch_base32  = ((uint64_t)c * p.NV + vh) * 1024ull;
    float cg_last = smCumG[31];

    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            device const bfloat* qkv_t = qkv_conv + (uint64_t)t * 10240ull;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + 2048ull + (uint64_t)kh * 128ull + dk0));
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)kh * 128ull + dk0));
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup bfloat4*)(smK + lt * 136u + dk0) = bfloat4(kv);
            *(threadgroup bfloat4*)(smB + lt * 136u + dk0) = bfloat4(qv);
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(qv * metal::fast::exp2(smCumG[lt] * LOG2E));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(kv * metal::fast::exp2((cg_last - smCumG[lt]) * LOG2E));
        } else {
            *(threadgroup bfloat4*)(smK + lt * 136u + dk0) = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(smB + lt * 136u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_kk = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_lu = matmul2d_descriptor(32, 128, 32,  false, false, false);
    matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
    matmul2d<desc_lu, execution_simdgroups<4>> op_lu;
    auto tK_full = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(smK, extents<int32_t, 136, 32>());
    auto tB_full = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(smB, extents<int32_t, 136, 32>());
    auto tK = tK_full.slice<128, 32>(0, 0);
    auto tB = tB_full.slice<128, 32>(0, 0);

    {
        auto cQK = op_kk.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        op_kk.run(tB, tK, cQK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) {
            auto idx = cQK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            float v = (col <= row) ? (cQK[i] * metal::fast::exp2((smCumG[row] - smCumG[col]) * LOG2E)) : 0.0f;
            out_intra[ch_base32 + row * 32u + col] = (bfloat)v;
        }
    }
    auto cKK = op_kk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op_kk.run(tK, tK, cKK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float*  smM_flat = (threadgroup float*)smB_raw;          // 32 * 36 = 1152 floats (4608 B)
    threadgroup bfloat* smInv    = (threadgroup bfloat*)(smB_raw + 1152);// 32 * 40 = 1280 bfloats (2560 B)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
        auto idx = cKK.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        smM_flat[row * 36u + col] = (col < row) ? (-smBeta[row] * cKK[i] * metal::fast::exp2((smCumG[row] - smCumG[col]) * LOG2E)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        for (uint i = 1u; i < 32u; ++i) {
            float v = smM_flat[i * 36u + lane];
            float acc = v;
            for (uint m = 1u; m < i; ++m) {
                float rm = simd_shuffle(v, m);
                if (lane < m) acc = fma(rm, smM_flat[m * 36u + lane], acc);
            }
            if (lane < i) smM_flat[i * 36u + lane] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        smM_flat[lane * 36u + lane] = 1.0f;
    } else {
        for (uint lt = sg - 1u; lt < 32u; lt += 3u) {
            float sc = smBeta[lt] * metal::fast::exp2(smCumG[lt] * LOG2E);
            threadgroup bfloat4* kp = (threadgroup bfloat4*)(smK + lt * 136u + dk0);
            *kp = bfloat4(float4(*kp) * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5, cc = i & 31u;
        smInv[r * 40u + cc] = (bfloat)smM_flat[r * 36u + cc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tIn_full = tensor<threadgroup bfloat, extents<int32_t, 40, 32>, tensor_inline>(smInv, extents<int32_t, 40, 32>());
    auto tIn = tIn_full.slice<32, 32>(0, 0);
    {
        auto cW = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tK), float>();
        op_lu.run(tIn, tK, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            out_W[ch_base128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            device const bfloat* qkv_t = qkv_conv + (uint64_t)(t0 + lt) * 10240ull;
            float4 vv = float4(*(device const bfloat4*)(qkv_t + 4096ull + (uint64_t)vh * 128ull + dk0));
            *(threadgroup bfloat4*)(smK + lt * 136u + dk0) = bfloat4(vv * smBeta[lt]);
        } else {
            *(threadgroup bfloat4*)(smK + lt * 136u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tK), float>();
        op_lu.run(tIn, tK, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            out_U[ch_base128 + (uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[i];
        }
    }
}

// 6. Move 37 R7: Bank-Conflict-Free 11.0 KB (2-3 TGs/core!) Direct-Device NAX GDN WY Scan!
kernel void gdn_wy_scan_32_dd_p136(
    device bfloat* in_W           [[buffer(0)]],
    device const bfloat* in_U     [[buffer(1)]],
    device bfloat* in_Q           [[buffer(2)]],
    device bfloat* in_K           [[buffer(3)]],
    device bfloat* in_intra       [[buffer(4)]],
    device const float*  in_cdec  [[buffer(5)]],
    device float* st_ring         [[buffer(6)]],
    device bfloat* Y_out          [[buffer(7)]],
    constant GdnWyParams& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint dv0 = tgid.x * 32u, vh = tgid.y;
    if (dv0 >= 128u || vh >= p.NV) return;

    threadgroup bfloat smS[32][136]; // 8.7 KB padded LDS=136
    threadgroup bfloat smV[32][40];  // 2.56 KB padded -> 11.26 KB TOTAL (2-3 TGs/core!)

    constexpr auto desc_rd = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_in = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_up = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_rd, execution_simdgroups<4>> op_rd;
    matmul2d<desc_in, execution_simdgroups<4>> op_in;
    matmul2d<desc_up, execution_simdgroups<4>> op_up;

    auto tS_full = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(&smS[0][0], extents<int32_t, 136, 32>());
    auto tV_full = tensor<threadgroup bfloat, extents<int32_t, 40, 32>,  tensor_inline>(&smV[0][0], extents<int32_t, 40, 32>());
    auto tS  = tS_full.slice<128, 32>(0, 0);
    auto tV  = tV_full.slice<32, 32>(0, 0);
    auto tDK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_K, extents<int32_t, 128, 32>());

    uint64_t slot_elems = (uint64_t)p.NV * 16384ull;
    device float* st_base = st_ring + (uint64_t)p.cur_slot * slot_elems + (uint64_t)vh * 16384ull + (uint64_t)dv0 * 128ull;

    auto cS = op_up.get_destination_cooperative_tensor<decltype(tV), decltype(tDK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        cS[i] = st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]];
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint64_t ch128 = ((uint64_t)c * p.NV + vh) * 4096ull;
        uint64_t ch32  = ((uint64_t)c * p.NV + vh) * 1024ull;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = (bfloat)cS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_W + ch128, extents<int32_t, 128, 32>());
        auto cWS = op_rd.get_destination_cooperative_tensor<decltype(tW), decltype(tS), float>();
        op_rd.run(tW, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) {
            auto idx = cWS.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            smV[lt][dd] = (bfloat)((float)in_U[ch128 + lt * 128u + dv0 + dd] - cWS[i]);
        }

        auto tQ = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_Q + ch128, extents<int32_t, 128, 32>());
        auto cQS = op_rd.get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
        op_rd.run(tQ, tS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tI = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(in_intra + ch32, extents<int32_t, 32, 32>());
        auto cO = op_in.get_destination_cooperative_tensor<decltype(tI), decltype(tV), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = cQS[i];
        op_in.run(tI, tV, cO);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            uint t = t0 + lt;
            if (t < p.B) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv0 + dd] = (bfloat)cO[i];
        }

        float cdec = in_cdec[(uint64_t)c * p.NV + vh];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= cdec;
        auto tK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(in_K + ch128, extents<int32_t, 128, 32>());
        op_up.run(tV, tK, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        st_base[(uint64_t)(uint)idx[1] * 128ull + (uint)idx[0]] = cS[i];
    }
}




// ============================================================================
// Move 37 Round 7 Wave 3: 2-Bucket Concurrent Wave MoE for B=24..128 (c8/c16/c32!)
// Bucket A (1 <= c <= 4): Zero-barrier SIMD moe_q4_verify_* (no NAX waste!)
// Bucket B (c >= 5): Direct-Gather BM=16 BN=64 BK=128 LDS=136 NAX (reads W ONCE, ZERO moe_gather!)
// BOTH buckets execute concurrently in ONE GPU wave before ONE barrier!
// ============================================================================

struct FusedRouter2BParams { uint32_t B, E, top_k, stride, split_c; };

kernel void router_topk_and_bucket_512_2b(
    device const bfloat* fused     [[buffer(0)]], // [B, 1792]
    device uint32_t* out_ids       [[buffer(1)]],
    device float* out_w            [[buffer(2)]],
    device uint32_t* offsets       [[buffer(3)]],
    device uint32_t* sorted_s      [[buffer(4)]],
    device uint2* work_tiles       [[buffer(5)]], // [0..4095]=lo (c<=split_c), [4096..8191]=hi (c>split_c, tile_m=16)
    device uint32_t* ind_gu        [[buffer(6)]], // [0..2]=lo (80, nw_lo, 1), [4..6]=hi (20, nw_hi, 1)
    device uint32_t* ind_down      [[buffer(7)]], // [0..2]=lo (320, nw_lo, 1), [4..6]=hi (40, nw_hi, 1)
    constant FusedRouter2BParams& p [[buffer(8)]],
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
        uint off = 0u, nw_lo = 0u, nw_hi = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_c) {
                    work_tiles[nw_lo++] = uint2(e, off);
                } else {
                    for (uint t = 0u; t < c; t += 16u) work_tiles[4096u + nw_hi++] = uint2(e, off + t);
                }
            }
            off += c;
        }
        offsets[512] = off;
        ind_gu[0]   = 80u;  ind_gu[1]   = nw_lo; ind_gu[2]   = 1u;
        ind_gu[4]   = 20u;  ind_gu[5]   = nw_hi; ind_gu[6]   = 1u;
        ind_down[0] = 320u; ind_down[1] = nw_lo; ind_down[2] = 1u;
        ind_down[4] = 40u;  ind_down[5] = nw_hi; ind_down[6] = 1u;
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

// Bucket B (c >= 5): Direct-Gather BM=16 BN=64 BK=128 LDS=136 Q4 MoE Gate+Up+SwiGLU NAX (TG=128, 21.8 KB <= 32 KB!)
// Reads X[tok] directly via smA[16][136] (ZERO moe_gather!) and writes mid[slot * N] (matches moe_q4_verify_gu_swiglu!)
kernel void moe_q4_hot_gu_nax16_p136(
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
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint2 tile = work_tiles[4096u + tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;

    threadgroup bfloat smA[16][136]; // 4.35 KB padded LDS=136
    threadgroup bfloat smW[64][136]; // 17.4 KB padded LDS=136 -> 21.8 KB <= 32 KB!
    threadgroup uint   sm_slot[16];
    threadgroup uint   sm_tok[16];

    if (tid < 16u) {
        if (tid < cnt) {
            uint sl = sorted_s[base + tid];
            sm_slot[tid] = sl;
            sm_tok[tid]  = sl / p.top_k;
        } else {
            sm_slot[tid] = 0u;
            sm_tok[tid]  = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w = n0 + r_sub;
    bool ok_w = (row_w < p.N);
    uint64_t brw = (uint64_t)e * p.N + row_w;
    device const uchar*  wg_r = wg_all + brw * kb, *wu_r = wu_all + brw * kb;
    device const bfloat* sg_r = sg_all + brw * kg, *bg_r = bg_all + brw * kg;
    device const bfloat* su_r = su_all + brw * kg, *bu_r = bu_all + brw * kg;

    auto tA_full = tensor<threadgroup bfloat, extents<int32_t, 136, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 136, 16>());
    auto tW_full = tensor<threadgroup bfloat, extents<int32_t, 136, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 136, 64>());
    auto tA = tA_full.slice<128, 16>(0, 0);
    auto tW = tW_full.slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cGU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;

    uint2 vg0 = uint2(0u), vg1 = uint2(0u), vu0 = uint2(0u), vu1 = uint2(0u);
    float sg0 = 0.0f, bg0 = 0.0f, sg1 = 0.0f, bg1 = 0.0f;
    float su0 = 0.0f, bu0 = 0.0f, su1 = 0.0f, bu1 = 0.0f;
    if (ok_w) {
        vg0 = *(device const uint2*)(wg_r + (c_off >> 1));
        vg1 = *(device const uint2*)(wg_r + ((64u + c_off) >> 1));
        vu0 = *(device const uint2*)(wu_r + (c_off >> 1));
        vu1 = *(device const uint2*)(wu_r + ((64u + c_off) >> 1));
        sg0 = (float)sg_r[0]; bg0 = (float)bg_r[0]; sg1 = (float)sg_r[1]; bg1 = (float)bg_r[1];
        su0 = (float)su_r[0]; bu0 = (float)bu_r[0]; su1 = (float)su_r[1]; bu1 = (float)bu_r[1];
    }

    uint ar0 = tid >> 4, ar1 = ar0 + 8u, ac = (tid & 15u) << 3; // 128 threads x 2 ulong2 = 16x128 bfloats!

    for (uint k = 0u; k < p.K; k += 128u) {
        *(threadgroup ulong2*)&smA[ar0][ac] = (ar0 < cnt) ? *(device const ulong2*)(X + (uint64_t)sm_tok[ar0] * p.K + k + ac) : ulong2(0ull);
        *(threadgroup ulong2*)&smA[ar1][ac] = (ar1 < cnt) ? *(device const ulong2*)(X + (uint64_t)sm_tok[ar1] * p.K + k + ac) : ulong2(0ull);
        if (ok_w) {
            dequant_q4_reg_to_bf16(vg0, sg0, bg0, &smW[r_sub][c_off]);
            dequant_q4_reg_to_bf16(vg1, sg1, bg1, &smW[r_sub][64u + c_off]);
            dequant_q4_reg_to_bf16(vu0, su0, bu0, &smW[r_sub + 32u][c_off]);
            dequant_q4_reg_to_bf16(vu1, su1, bu1, &smW[r_sub + 32u][64u + c_off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kn = k + 128u;
        if (kn < p.K && ok_w) {
            uint gn0 = kn >> 6, gn1 = gn0 + 1u;
            vg0 = *(device const uint2*)(wg_r + ((kn + c_off) >> 1));
            vg1 = *(device const uint2*)(wg_r + ((kn + 64u + c_off) >> 1));
            vu0 = *(device const uint2*)(wu_r + ((kn + c_off) >> 1));
            vu1 = *(device const uint2*)(wu_r + ((kn + 64u + c_off) >> 1));
            sg0 = (float)sg_r[gn0]; bg0 = (float)bg_r[gn0]; sg1 = (float)sg_r[gn1]; bg1 = (float)bg_r[gn1];
            su0 = (float)su_r[gn0]; bu0 = (float)bu_r[gn0]; su1 = (float)su_r[gn1]; bu1 = (float)bu_r[gn1];
        }
        op.run(tA, tW, cGU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0]; // 16 * 64 * 4 = 4 KB <= 17.4 KB!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) {
        auto idx = cGU.get_multidimensional_index(i);
        smOut[(uint)idx[1] * 64u + (uint)idx[0]] = cGU[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cnt * 32u; i += 128u) {
        uint lr = i >> 5, cc = i & 31u;
        uint col = n0 + cc;
        if (col < p.N) {
            mid[(uint64_t)sm_slot[lr] * p.N + col] = (bfloat)(silu_f32(smOut[lr * 64u + cc]) * smOut[lr * 64u + 32u + cc]);
        }
    }
}

// Bucket B (c >= 5): Direct-Gather BM=16 BN=64 BK=128 LDS=136 Q4 MoE Down NAX (TG=128, 21.8 KB <= 32 KB!)
// Reads mid[slot * K] directly via smA[16][136] and writes out[slot * N] (matches moe_q4_verify_down!)
kernel void moe_q4_hot_dn_nax16_p136(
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
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint2 tile = work_tiles[4096u + tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smA[16][136]; // 4.35 KB padded LDS=136
    threadgroup bfloat smW[64][136]; // 17.4 KB padded LDS=136 -> 21.8 KB <= 32 KB!
    threadgroup uint   sm_slot[16];

    if (tid < 16u) sm_slot[tid] = (tid < cnt) ? sorted_s[base + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint r_sub = tid >> 2, c_off = (tid & 3u) << 4;
    uint row_w0 = n0 + r_sub, row_w1 = n0 + r_sub + 32u;
    bool ok0 = (row_w0 < p.N), ok1 = (row_w1 < p.N);
    uint64_t br0 = (uint64_t)e * p.N + row_w0, br1 = (uint64_t)e * p.N + row_w1;
    device const uchar*  wd0_r = wd_all + br0 * kb, *wd1_r = wd_all + br1 * kb;
    device const bfloat* sd0_r = sd_all + br0 * kg, *bd0_r = bd_all + br0 * kg;
    device const bfloat* sd1_r = sd_all + br1 * kg, *bd1_r = bd_all + br1 * kg;

    auto tA_full = tensor<threadgroup bfloat, extents<int32_t, 136, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 136, 16>());
    auto tW_full = tensor<threadgroup bfloat, extents<int32_t, 136, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 136, 64>());
    auto tA = tA_full.slice<128, 16>(0, 0);
    auto tW = tW_full.slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint2 v00 = uint2(0u), v01 = uint2(0u), v10 = uint2(0u), v11 = uint2(0u);
    float s00 = 0.0f, b00 = 0.0f, s01 = 0.0f, b01 = 0.0f;
    float s10 = 0.0f, b10 = 0.0f, s11 = 0.0f, b11 = 0.0f;
    if (ok0) {
        v00 = *(device const uint2*)(wd0_r + (c_off >> 1));
        v01 = *(device const uint2*)(wd0_r + ((64u + c_off) >> 1));
        s00 = (float)sd0_r[0]; b00 = (float)bd0_r[0]; s01 = (float)sd0_r[1]; b01 = (float)bd0_r[1];
    }
    if (ok1) {
        v10 = *(device const uint2*)(wd1_r + (c_off >> 1));
        v11 = *(device const uint2*)(wd1_r + ((64u + c_off) >> 1));
        s10 = (float)sd1_r[0]; b10 = (float)bd1_r[0]; s11 = (float)sd1_r[1]; b11 = (float)bd1_r[1];
    }

    uint ar0 = tid >> 4, ar1 = ar0 + 8u, ac = (tid & 15u) << 3;

    for (uint k = 0u; k < p.K; k += 128u) {
        *(threadgroup ulong2*)&smA[ar0][ac] = (ar0 < cnt) ? *(device const ulong2*)(mid + (uint64_t)sm_slot[ar0] * p.K + k + ac) : ulong2(0ull);
        *(threadgroup ulong2*)&smA[ar1][ac] = (ar1 < cnt) ? *(device const ulong2*)(mid + (uint64_t)sm_slot[ar1] * p.K + k + ac) : ulong2(0ull);
        if (ok0) {
            dequant_q4_reg_to_bf16(v00, s00, b00, &smW[r_sub][c_off]);
            dequant_q4_reg_to_bf16(v01, s01, b01, &smW[r_sub][64u + c_off]);
        }
        if (ok1) {
            dequant_q4_reg_to_bf16(v10, s10, b10, &smW[r_sub + 32u][c_off]);
            dequant_q4_reg_to_bf16(v11, s11, b11, &smW[r_sub + 32u][64u + c_off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kn = k + 128u;
        if (kn < p.K) {
            uint gn0 = kn >> 6, gn1 = gn0 + 1u;
            if (ok0) {
                v00 = *(device const uint2*)(wd0_r + ((kn + c_off) >> 1));
                v01 = *(device const uint2*)(wd0_r + ((kn + 64u + c_off) >> 1));
                s00 = (float)sd0_r[gn0]; b00 = (float)bd0_r[gn0]; s01 = (float)sd0_r[gn1]; b01 = (float)bd0_r[gn1];
            }
            if (ok1) {
                v10 = *(device const uint2*)(wd1_r + ((kn + c_off) >> 1));
                v11 = *(device const uint2*)(wd1_r + ((kn + 64u + c_off) >> 1));
                s10 = (float)sd1_r[gn0]; b10 = (float)bd1_r[gn0]; s11 = (float)sd1_r[gn1]; b11 = (float)bd1_r[gn1];
            }
        }
        op.run(tA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
        if (rr < cnt && col < p.N) {
            out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    }
}

#include "kernels_r8.metal"
#include "kernels_r9.metal"
