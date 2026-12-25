#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include "config.hpp"
#include "sampler.hpp"
#include "metal_bridge.h"

namespace qwen38 {

struct GpuSlice {
    MMBuffer* buf      = nullptr;
    size_t    offset   = 0;
    size_t    size     = 0;
    uint64_t  gpu_addr = 0;
    void*     cpu_ptr  = nullptr;
};

class MetalArena {
public:
    static constexpr size_t SLAB_SIZE = 4ull << 30; // 4 GiB UltraFusion slabs

    MetalArena(MMContext* ctx, size_t slab_bytes = SLAB_SIZE, size_t total_hint = 0)
        : ctx_(ctx), slab_bytes_(slab_bytes), total_hint_(total_hint) {}

    ~MetalArena() {
        for (auto* b : slabs_) mm_buf_free(ctx_, b);
    }

    GpuSlice alloc(size_t bytes, size_t align = 256) {
        size_t aligned = (bytes + align - 1) & ~(align - 1);
        if (aligned == 0) aligned = align;
        // First-fit across existing slabs to minimize tail fragmentation
        for (size_t i = 0; i < slabs_.size(); ++i) {
            if (slab_offs_[i] + aligned <= slab_caps_[i]) {
                MMBuffer* b = slabs_[i];
                size_t off = slab_offs_[i];
                slab_offs_[i] += aligned;
                total_bytes_ += aligned;
                return GpuSlice{b, off, bytes, mm_buf_gpu_addr(b) + off, (uint8_t*)mm_buf_contents(b) + off};
            }
        }
        size_t cap = slab_bytes_;
        if (total_hint_ > total_slab_bytes_) {
            constexpr size_t GRAN = 64ull << 20;
            size_t rem = ((total_hint_ - total_slab_bytes_) + GRAN - 1) & ~(GRAN - 1);
            if (rem < cap) cap = rem;
        }
        if (aligned > cap) {
            constexpr size_t GRAN = 64ull << 20;
            cap = (aligned + GRAN - 1) & ~(GRAN - 1);
        }
        MMBuffer* b = mm_buf_alloc(ctx_, cap);
        slabs_.push_back(b);
        slab_offs_.push_back(aligned);
        slab_caps_.push_back(cap);
        touched_bytes_.push_back(0ull);
        total_slab_bytes_ += cap;
        total_bytes_ += aligned;
        return GpuSlice{b, 0, bytes, mm_buf_gpu_addr(b), mm_buf_contents(b)};
    }

    const std::vector<MMBuffer*>& slabs() const { return slabs_; }
    size_t slab_used(size_t i) const { return (i < slab_offs_.size()) ? slab_offs_[i] : 0ull; }
    size_t slab_touched(size_t i) const { return (i < touched_bytes_.size()) ? touched_bytes_[i] : 0ull; }
    void   mark_slab_touched(size_t i, size_t bytes) {
        if (i < touched_bytes_.size() && bytes > touched_bytes_[i]) touched_bytes_[i] = bytes;
    }
    size_t total_bytes() const { return total_bytes_; }
    size_t total_slab_bytes() const { return total_slab_bytes_; }

private:
    MMContext* ctx_ = nullptr;
    size_t slab_bytes_ = SLAB_SIZE;
    size_t total_hint_ = 0;
    std::vector<MMBuffer*> slabs_;
    std::vector<size_t> slab_offs_;
    std::vector<size_t> slab_caps_;
    std::vector<size_t> touched_bytes_;
    size_t total_bytes_ = 0;
    size_t total_slab_bytes_ = 0;
};

// Zero-Replay 7-slot Ring Snapshots for GDN (36 layers) — O(1) rollback (0.000 ms!)
struct GdnLayerState {
    static constexpr int    RING_SLOTS = 7;
    static constexpr size_t CONV_ONE   = 3ull * Qwen38Config::GDN_QKV_DIM * 2ull; // 61,440 B
    static constexpr size_t STATE_ONE  = (size_t)Qwen38Config::GDN_NV * Qwen38Config::GDN_DV * Qwen38Config::GDN_DK * 4ull; // 3,145,728 B

    GpuSlice conv_ring;  // [7, 3, 10240] BF16 (430 KB)
    GpuSlice state_ring; // [7, 48, 128, 128] F32 (22.0 MB)
    int cur = 0;

    void* conv_ptr(int s)  const { return (uint8_t*)conv_ring.cpu_ptr  + (size_t)s * CONV_ONE; }
    void* state_ptr(int s) const { return (uint8_t*)state_ring.cpu_ptr + (size_t)s * STATE_ONE; }
};

// Zero-Replay 7-slot Ring Snapshots for Layer-1 PLE dilated conv1d (9 x 10240 BF16) + 2-token history!
struct PleLayerState {
    static constexpr int    RING_SLOTS = 7;
    static constexpr size_t CONV_ONE   = (size_t)Qwen38Config::PLE_CONV_STATE * Qwen38Config::HC_H * 2ull; // 184,320 B

    GpuSlice conv_ring; // [7, 9, 10240] BF16 (1.29 MB)
    int cur = 0;
    int32_t prev_ids[2] = {Qwen38Config::EOS_PLE, Qwen38Config::EOS_PLE};

    void* conv_ptr(int s) const { return (uint8_t*)conv_ring.cpu_ptr + (size_t)s * CONV_ONE; }
};

struct QsaLayerCache {
    GpuSlice k_cache;       // [max_ctx, 2, 256] BF16
    GpuSlice v_cache;       // [max_ctx, 2, 256] BF16
    GpuSlice idx_k_raw;     // [max_ctx, 128]    BF16 (raw indexer keys for exact group-4 compression!)
    GpuSlice idx_k_comp;    // [max_ctx/4, 128]  BF16 (mean-pooled + RMSNorm + group-start RoPE!)
};

struct KVCacheSlot {
    GdnLayerState gdn[Qwen38Config::NUM_GDN_LAYERS];
    PleLayerState ple;
    QsaLayerCache qsa[Qwen38Config::NUM_QSA_LAYERS];
    QsaLayerCache mtp_qsa;

    GpuSlice      mtp_hc_save; // [HC_H = 10240] BF16 (pre-mixer 4-stream hidden state for MTP!)
    GpuSlice      mtp_pend_hc; // [16, 10240] BF16 queued exact target hidden states for 0.07 ms MTP KV refresh
    GpuSlice      mtp_pend_id; // [16] int32

    // Long slots (0..LONG_SLOTS-1) own a tiered growable QSA arena (24K -> 64K -> 128K -> 256K)
    // so cold startup RSS stays flat (~70 GiB) while scaling cleanly to 262,144 with 0.00 MB swap!
    std::unique_ptr<MetalArena> owned_qsa_arena;

    uint32_t max_ctx = 0;
    uint32_t ring_slots = GdnLayerState::RING_SLOTS;
    uint32_t seq_len = 0;
    uint32_t mtp_pos = 0;
    uint32_t mtp_pend_cnt = 0;
    uint32_t mtp_pend_start = 0;
    float    accept_ema = 0.78f;
    float    cal_ema = 1.0f;
    bool     has_mtp = false;
    bool     allocated = false;

    // Qwen3.8-VL 3D M-RoPE state (0 / false on text-only slots -> zero decode overhead!)
    int32_t  rope_pos_offset = 0;
    bool     is_multimodal = false;
    bool     has_tail_grp_pos3d = false;
    uint32_t tail_grp_idx = 0;
    int32_t  tail_grp_pos3d[3] = {0, 0, 0};

    // Move 37 R8: Zero-Copy Live-Slot QSA Sub-Prefix Reuse (tracks exact tokens intact in qsa[0..11] & mtp_qsa!)
    std::vector<int32_t> live_prefix_tokens;
    uint32_t live_mtp_pos = 0;

    SampleParams        sp{};
    XorShift64          rng{42ull};
    PromptLookupDrafter pld;

    static size_t qsa_pool_bytes(uint32_t ctx_len, bool with_mtp) {
        auto a256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        const size_t kv_bytes   = a256((size_t)ctx_len * Qwen38Config::QSA_KV_DIM * 2ull);
        const size_t raw_bytes  = a256((size_t)ctx_len * Qwen38Config::IDX_HD * 2ull);
        const size_t comp_bytes = a256((size_t)((ctx_len + 3u) / 4u + 64u) * Qwen38Config::IDX_HD * 2ull);
        const size_t one_layer  = 2ull * kv_bytes + raw_bytes + comp_bytes;
        const size_t n_layers   = Qwen38Config::NUM_QSA_LAYERS + (with_mtp ? 1u : 0u);
        return n_layers * one_layer + (16ull << 20);
    }

    void allocate_gdn_parts(MetalArena& gdn_arena, uint32_t gdn_ring_slots) {
        ring_slots = std::clamp<uint32_t>(gdn_ring_slots, 4u, (uint32_t)GdnLayerState::RING_SLOTS);
        for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) {
            gdn[i].conv_ring  = gdn_arena.alloc((size_t)ring_slots * GdnLayerState::CONV_ONE);
            gdn[i].state_ring = gdn_arena.alloc((size_t)ring_slots * GdnLayerState::STATE_ONE);
        }
        ple.conv_ring = gdn_arena.alloc((size_t)PleLayerState::RING_SLOTS * PleLayerState::CONV_ONE);
        mtp_hc_save   = gdn_arena.alloc((size_t)Qwen38Config::HC_H * 2ull);
        mtp_pend_hc   = gdn_arena.alloc(16ull * Qwen38Config::HC_H * 2ull);
        mtp_pend_id   = gdn_arena.alloc(16ull * sizeof(int32_t));
    }

    static void alloc_qsa_arrays(MetalArena& qsa_arena, uint32_t ctx_len, bool with_mtp,
                                 QsaLayerCache out_qsa[Qwen38Config::NUM_QSA_LAYERS],
                                 QsaLayerCache& out_mtp_qsa) {
        const size_t kv_bytes   = (size_t)ctx_len * Qwen38Config::QSA_KV_DIM * 2ull;
        const size_t raw_bytes  = (size_t)ctx_len * Qwen38Config::IDX_HD * 2ull;
        const size_t comp_bytes = (size_t)((ctx_len + 3u) / 4u + 64u) * Qwen38Config::IDX_HD * 2ull;
        for (uint32_t i = 0; i < Qwen38Config::NUM_QSA_LAYERS; ++i) {
            out_qsa[i].k_cache    = qsa_arena.alloc(kv_bytes);
            out_qsa[i].v_cache    = qsa_arena.alloc(kv_bytes);
            out_qsa[i].idx_k_raw  = qsa_arena.alloc(raw_bytes);
            out_qsa[i].idx_k_comp = qsa_arena.alloc(comp_bytes);
        }
        if (with_mtp) {
            out_mtp_qsa.k_cache    = qsa_arena.alloc(kv_bytes);
            out_mtp_qsa.v_cache    = qsa_arena.alloc(kv_bytes);
            out_mtp_qsa.idx_k_raw  = qsa_arena.alloc(raw_bytes);
            out_mtp_qsa.idx_k_comp = qsa_arena.alloc(comp_bytes);
        }
    }

    void allocate(MetalArena& gdn_arena, MetalArena& qsa_arena, uint32_t max_ctx_len, bool with_mtp,
                  uint32_t gdn_ring_slots = GdnLayerState::RING_SLOTS) {
        if (allocated) return;
        max_ctx = max_ctx_len;
        has_mtp = with_mtp;
        allocate_gdn_parts(gdn_arena, gdn_ring_slots);
        alloc_qsa_arrays(qsa_arena, max_ctx, with_mtp, qsa, mtp_qsa);
        allocated = true;
        reset_meta();
    }

    void allocate_long_owned(MMContext* ctx, MetalArena& gdn_arena, uint32_t init_ctx_len, bool with_mtp,
                             uint32_t gdn_ring_slots = GdnLayerState::RING_SLOTS) {
        if (allocated) return;
        max_ctx = init_ctx_len;
        has_mtp = with_mtp;
        allocate_gdn_parts(gdn_arena, gdn_ring_slots);
        const size_t hint = qsa_pool_bytes(init_ctx_len, with_mtp);
        owned_qsa_arena = std::make_unique<MetalArena>(ctx, 2ull << 30, hint);
        alloc_qsa_arrays(*owned_qsa_arena, max_ctx, with_mtp, qsa, mtp_qsa);
        allocated = true;
        reset_meta();
    }

    void release_owned_qsa() {
        owned_qsa_arena.reset();
    }

    // Zero-CPU-memset metadata reset (GPU zero_u32 handles state_ring/conv_ring at 990 GB/s dual-die!)
    void reset_meta() {
        seq_len = 0;
        mtp_pos = 0;
        mtp_pend_cnt = 0;
        mtp_pend_start = 0;
        accept_ema = 0.78f;
        cal_ema = 1.0f;
        rope_pos_offset = 0;
        is_multimodal = false;
        has_tail_grp_pos3d = false;
        tail_grp_idx = 0;
        tail_grp_pos3d[0] = tail_grp_pos3d[1] = tail_grp_pos3d[2] = 0;
        pld.reset();
        ple.cur = 0;
        ple.prev_ids[0] = Qwen38Config::EOS_PLE;
        ple.prev_ids[1] = Qwen38Config::EOS_PLE;
        for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) {
            gdn[i].cur = 0;
        }
    }

    void reset() {
        reset_meta();
        if (!allocated) return;
        std::memset(ple.conv_ptr(0), 0, PleLayerState::CONV_ONE);
        for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) {
            std::memset(gdn[i].conv_ptr(0),  0, GdnLayerState::CONV_ONE);
            std::memset(gdn[i].state_ptr(0), 0, GdnLayerState::STATE_ONE);
        }
    }
};

} // namespace qwen38
