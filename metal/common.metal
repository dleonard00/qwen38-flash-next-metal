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

// Exact FP64-rounded-to-FP32 inv_freq table for theta=1e7, rope_dim=64 (32 frequency pairs)
constant float ROPE_INV_FREQ_1E7[32] = {
    1.000000000e+00f, 6.042963862e-01f, 3.651741147e-01f, 2.206734121e-01f,
    1.333521456e-01f, 8.058422059e-02f, 4.869675264e-02f, 2.942727134e-02f,
    1.778279431e-02f, 1.074607857e-02f, 6.493816152e-03f, 3.924189601e-03f,
    2.371373819e-03f, 1.433012541e-03f, 8.659643354e-04f, 5.232990952e-04f,
    3.162277571e-04f, 1.910952997e-04f, 1.154782003e-04f, 6.978306192e-05f,
    4.216964953e-05f, 2.548296834e-05f, 1.539926598e-05f, 9.305720596e-06f,
    5.623413472e-06f, 3.398208264e-06f, 2.053525122e-06f, 1.240937763e-06f,
    7.498941841e-07f, 4.531583500e-07f, 2.738419767e-07f, 1.654817083e-07f,
};

inline float rope_inv_freq_64(uint pair_idx, float theta) {
    return (theta == 10000000.0f) ? ROPE_INV_FREQ_1E7[pair_idx]
                                  : metal::precise::pow(theta, -((float)(pair_idx * 2u) / 64.0f));
}

// Exact partial RoPE (first 64 dims of head, half-rotated: pairs (i, i+32), theta=1e7)
// Uses exact precomputed inv_freq + metal::precise::sincos for large angles up to 262,144!
inline void apply_rope_64_pair(thread float& x_lo, thread float& x_hi, uint pos, uint pair_idx, float theta) {
    float angle = (float)pos * rope_inv_freq_64(pair_idx, theta);
    float c;
    float s = (pos >= 4096u) ? metal::precise::sincos(angle, c) : metal::sincos(angle, c);
    float a = x_lo, b = x_hi;
    x_lo = a * c - b * s;
    x_hi = b * c + a * s;
}

// Exact 3D Interleaved M-RoPE for Qwen3.8-VL (mrope_section=[11, 11, 10], partial_rotary_factor=0.25 -> 32 pairs):
// Axis layout: pair_idx % 3 -> [T, H, W, T, H, W, ..., T, H, W, T, H] (11 T, 11 H, 10 W).
inline void apply_mrope_64_pair(thread float& x_lo, thread float& x_hi, int3 pos3d, uint pair_idx, float theta) {
    uint axis = pair_idx % 3u;
    int p = (axis == 0u) ? pos3d.x : ((axis == 1u) ? pos3d.y : pos3d.z);
    float angle = (float)p * rope_inv_freq_64(pair_idx, theta);
    float c;
    float s = metal::precise::sincos(angle, c);
    float a = x_lo, b = x_hi;
    x_lo = a * c - b * s;
    x_hi = b * c + a * s;
}
