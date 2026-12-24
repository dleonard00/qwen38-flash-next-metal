#pragma once
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// ============================================================================
// common.metal — Shared math, UltraFusion striping, Q8/Q4 MLX affine unpackers
// ============================================================================

inline float silu_f32(float x) {
    return x / (1.0f + metal::fast::exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::fast::exp(-x));
}

inline float softplus_f32(float x) {
    return (x <= 20.0f) ? metal::log(1.0f + metal::exp(x)) : x;
}

inline uint stripe_tile_id(uint tgid_x, uint num_tiles) {
    uint half_n = (num_tiles + 1u) >> 1;
    uint is_odd = tgid_x & 1u;
    uint idx = is_odd ? (half_n + (tgid_x >> 1)) : (tgid_x >> 1);
    return (idx < num_tiles) ? idx : tgid_x;
}

// Race-free block reduction (includes post-read barrier so consecutive block_sum calls on same sbuf are 100% safe!)
template <uint TG_SIZE>
inline float block_sum(float val, threadgroup float* sbuf, uint lane, uint sg) {
    val = simd_sum(val);
    if (lane == 0u) sbuf[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    constexpr uint NSG = TG_SIZE / 32u;
    if (sg == 0u) {
        float v = (lane < NSG) ? sbuf[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) sbuf[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = sbuf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Fast hardware-vectorized MLX Q4 nibble unpackers (0..15):
// w holds 8 nibbles [n0..n7] packed as bytes [(n1<<4|n0), (n3<<4|n2), (n5<<4|n4), (n7<<4|n6)]!
inline float4 unpack_q4_even(uint w) {
    return float4(as_type<uchar4>(w & 0x0F0F0F0Fu)); // [n0, n2, n4, n6] in 1 hardware v_cvt!
}
inline float4 unpack_q4_odd(uint w) {
    return float4(as_type<uchar4>((w >> 4) & 0x0F0F0F0Fu)); // [n1, n3, n5, n7] in 1 hardware v_cvt!
}
inline float4 unpack_q4_lo4(uint w) {
    return float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
}
inline float4 unpack_q4_hi4(uint w) {
    return float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
}

// Fast hardware-vectorized MLX Q8 byte unpacker (0..255) -> single uchar4->float4 instruction!
inline float4 unpack_q8_4(uint w) {
    return float4(as_type<uchar4>(w));
}

// Exact partial RoPE (first 64 dims of head, half-rotated: pairs (i, i+32), theta=1e7)
inline void apply_rope_64_pair(thread float& x_lo, thread float& x_hi, uint pos, uint pair_idx, float theta) {
    float inv_freq = metal::pow(theta, -((float)(pair_idx * 2u) / 64.0f));
    float angle = (float)pos * inv_freq;
    float c = metal::cos(angle);
    float s = metal::sin(angle);
    float a = x_lo, b = x_hi;
    x_lo = a * c - b * s;
    x_hi = b * c + a * s;
}
