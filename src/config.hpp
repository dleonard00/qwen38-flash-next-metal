#pragma once
#include <cstdint>

namespace qwen38 {

struct Qwen38Config {
    static constexpr uint32_t H                = 2560;
    static constexpr uint32_t HC_COUNT         = 4;
    static constexpr uint32_t HC_H             = H * HC_COUNT;     // 10240
    static constexpr uint32_t HC_LOWRANK       = 320;
    static constexpr uint32_t VOCAB_SIZE       = 248320;
    static constexpr uint32_t NUM_LAYERS       = 48;
    static constexpr uint32_t FULL_INTERVAL    = 4;                // layers 3,7,11,...,47 are QSA full_attention
    static constexpr uint32_t NUM_GDN_LAYERS   = 36;
    static constexpr uint32_t NUM_QSA_LAYERS   = 12;
    static constexpr uint32_t PLE_LAYER_IDX    = 1;                // 0-indexed layer 1 (ple_layer_ids=[2])

    // GDN (linear_attention): 16 K heads x 128, 48 V heads x 128 (repeat 3x)
    static constexpr uint32_t GDN_NK           = 16;
    static constexpr uint32_t GDN_NV           = 48;
    static constexpr uint32_t GDN_DK           = 128;
    static constexpr uint32_t GDN_DV           = 128;
    static constexpr uint32_t GDN_K_DIM        = GDN_NK * GDN_DK;  // 2048
    static constexpr uint32_t GDN_V_DIM        = GDN_NV * GDN_DV;  // 6144
    static constexpr uint32_t GDN_QKV_DIM      = GDN_K_DIM * 2 + GDN_V_DIM; // 10240
    static constexpr uint32_t GDN_Z_DIM        = GDN_V_DIM;        // 6144
    static constexpr uint32_t GDN_AB_DIM       = GDN_NV * 2;       // 96 (48 a + 48 b)
    static constexpr uint32_t GDN_FUSED_DIM    = GDN_QKV_DIM + GDN_Z_DIM + GDN_AB_DIM; // 16480
    static constexpr uint32_t GDN_CONV_K       = 4;

    // QSA (full_attention): 24 Q heads, 2 KV heads, D=256, 64 rotary dims, sigmoid gate
    static constexpr uint32_t QSA_NQ           = 24;
    static constexpr uint32_t QSA_NKV          = 2;
    static constexpr uint32_t QSA_HD           = 256;
    static constexpr uint32_t QSA_ROPE_DIM     = 64;               // 0.25 * 256
    static constexpr float    ROPE_THETA       = 10000000.0f;
    static constexpr uint32_t QSA_QG_DIM       = QSA_NQ * QSA_HD * 2; // 12288 (Q + gate interleaved per head!)
    static constexpr uint32_t QSA_KV_DIM       = QSA_NKV * QSA_HD;    // 512
    static constexpr uint32_t QSA_OUT_DIM      = QSA_NQ * QSA_HD;     // 6144

    // QSA Compressed Indexer: 4 Q heads, 1 K head, D=128, compress_ratio=4, budget=2048 (512 groups)
    static constexpr uint32_t IDX_NQ           = 4;
    static constexpr uint32_t IDX_NKV          = 1;
    static constexpr uint32_t IDX_HD           = 128;
    static constexpr uint32_t IDX_QK_DIM       = (IDX_NQ + IDX_NKV) * IDX_HD; // 640
    static constexpr uint32_t IDX_COMPRESS     = 4;
    static constexpr uint32_t IDX_BUDGET       = 2048;
    static constexpr uint32_t IDX_GROUP_BUDGET = IDX_BUDGET / IDX_COMPRESS;   // 512
    static constexpr uint32_t QSA_FUSED_DIM    = QSA_QG_DIM + QSA_KV_DIM * 2 + IDX_QK_DIM; // 13952

    // PLE (N-gram Per-Layer Embedding at layer 1)
    static constexpr uint32_t PLE_NGRAM_SIZE   = 3;
    static constexpr uint32_t PLE_HEADS_PER_NG = 8;
    static constexpr uint32_t PLE_TOTAL_HEADS  = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NG; // 16
    static constexpr uint32_t PLE_HEAD_DIM     = H / PLE_TOTAL_HEADS; // 160
    static constexpr uint32_t PLE_CONV_K       = 4;
    static constexpr uint32_t PLE_CONV_DIL     = 3;
    static constexpr uint32_t PLE_CONV_STATE   = (PLE_CONV_K - 1) * PLE_CONV_DIL; // 9

    // Sparse MoE (512 Q4 routed experts + 1 Q8 gated shared expert)
    static constexpr uint32_t NUM_EXPERTS      = 512;
    static constexpr uint32_t TOP_K            = 10;
    static constexpr uint32_t MOE_INTER        = 640;
    static constexpr uint32_t SH_INTER         = 640;
    static constexpr uint32_t MOE_FUSED_DIM    = NUM_EXPERTS + SH_INTER * 2; // 1792 (gate + sh_gate + sh_up)

    // Quantization & Norms
    static constexpr uint32_t Q_GROUP          = 64;
    static constexpr float    RMS_EPS          = 1e-6f;
    static constexpr int32_t  EOS_PLE          = 248044; // text_config.eos_token_id (<|endoftext|>)
    static constexpr int32_t  EOS_IM_END       = 248046; // <|im_end|>

    static inline bool is_full_attn(uint32_t layer_idx) {
        return ((layer_idx + 1u) % FULL_INTERVAL) == 0u;
    }
    static inline int gdn_index(uint32_t layer_idx) {
        return (int)(layer_idx - (layer_idx / FULL_INTERVAL));
    }
    static inline int qsa_index(uint32_t layer_idx) {
        return (int)(layer_idx / FULL_INTERVAL);
    }
};

} // namespace qwen38
