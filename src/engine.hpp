#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "config.hpp"
#include "kv_cache.hpp"
#include "metal_bridge.h"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "weights.hpp"

namespace qwen38 {

struct EngineStats {
    double load_ms = 0.0;
    double last_prefill_ms = 0.0;
    uint32_t last_prefill_tokens = 0;
    uint32_t last_cached_tokens = 0;
    uint64_t total_steps = 0;
    uint64_t total_tokens = 0;
    uint64_t mtp_proposed = 0;
    uint64_t mtp_accepted = 0;
    uint64_t pld_proposed = 0;
    uint64_t pld_accepted = 0;
};

struct BatchSlotReq {
    int      slot_id = 0;
    int32_t  anchor_tok = 0;
    int32_t  draft_tok = 0; // used when k_per_slot == 2
    int      k_draft = -1;  // -1 = adaptive R* EMA, 0..3 = explicit per-slot draft depth
    int      rem_tokens = 0;// >0 caps k_draft <= max(0, rem_tokens - 1)
};

struct BatchSlotOut {
    int      n_emitted = 0;
    int32_t  tokens[4] = {0, 0, 0, 0};
};

// Metal shader parameter structs (must match kernels_qwen38.metal & kernels_prefill.metal bit-for-bit!)
struct EmbedParams           { uint32_t B, H, num_streams; };
struct ScatterMmParams       { uint32_t num_mm, H, num_streams, pad0; };
struct RmsGrpParams          { uint32_t B, n_groups, group_size; float eps; };
struct HcInjectNormParams    { uint32_t B, has_prev_inject; float eps; };
struct HcFusedProjParams     { uint32_t B, flags; float eps; };
struct HcMixDownParams       { uint32_t B, has_inject; };
struct PleConvParams         { uint32_t B, D, cur_slot, ring_slots, do_snap, tree_br0_len; };
struct GemvParams            { uint32_t B, N, K, flags; };
struct Q8NaxParams           { uint32_t M, N, K, flags; };
struct GdnConvParams         { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap; };
struct GdnDeltaParams        { uint32_t B, NK, NV, DK, DV, in_stride, ab_off, cur_slot, ring_slots, do_snap, tree_br0_len; float q_scale; };
struct GdnDeltaPrefillParams { uint32_t B, NK, NV, DK, DV, in_stride, ab_off, cur_slot; float q_scale; };
struct GdnWyParams           { uint32_t B, num_chunks, NK, NV, in_stride, ab_off, cur_slot; float q_scale; };
struct GdnWyChkParams        { uint32_t B, num_chunks, NK, NV, in_stride, ab_off, cur_slot, chk_r; float q_scale; };
struct GdnNormParams         { uint32_t B, NV, DV, z_stride, z_off; float eps; };
struct QsaPrepParams         { uint32_t B, start_pos, stride, tree_br0_len, tree_fork_pos; int32_t rope_pos_offset; float eps, rope_theta; };
struct QsaPrepPackParams     { uint32_t B, start_pos, stride, dense_n, sp_pad; int32_t rope_pos_offset; float eps, rope_theta; };
struct IdxCompParams         { uint32_t g_start, g_count; int32_t rope_pos_offset; uint32_t pad0; float eps, rope_theta; };
struct QsaMropePrepParams    { uint32_t B, start_pos, stride, pos3d_base_pos, pos3d_stride; float eps, rope_theta; };
struct IdxCompMropeParams    { uint32_t g_start, g_count, pos3d_base_pos, pos3d_stride; float eps, rope_theta; };
struct IdxScoreGrpParams     { uint32_t B, start_pos, n_groups, stride, tree_br0_len, tree_fork_pos; };
struct IdxTopkGrpParams      { uint32_t B, start_pos, n_groups, grp_budget, out_stride, tree_br0_len, tree_fork_pos; };
struct QsaSdpaParams         { uint32_t B, start_pos, sparse_len, fused_stride, tree_br0_len, tree_fork_pos; float scale; };
struct QsaPrefillNaxParams   { uint32_t B, start_pos, sparse_len, fused_stride; float scale; };
struct QsaUnion4Params       { uint32_t sp_n, sparse_len, total_grp, n_blk; };
struct Qsa4TokSpParams       { uint32_t sp_n, sp_pad, fused_stride, n_blk; float scale; };
struct QsaLeanParams         { uint32_t sp_n, sp_pad, start_pos, sparse_len, fused_stride; float scale; };
struct RouterParams          { uint32_t B, E, top_k, stride; };
struct ShSwiParams           { uint32_t B, inter, stride, g_off, u_off; };
struct MoeQ4Params           { uint32_t B, top_k, N, K; };
struct MoeBucketBuildParams  { uint32_t total_slots, num_experts, n_tiles_gu, n_tiles_down, tile_m; };
struct FusedRouterBucketParams { uint32_t B, E, top_k, stride, n_tiles_gu, n_tiles_down, tile_m; };
struct FusedRouter2BParams     { uint32_t B, E, top_k, stride, split_c; };
struct MoeBucketParams       { uint32_t top_k, N, K; };
struct MoeGatherParams       { uint32_t total_slots, top_k, K; };
struct ArgmaxParams          { uint32_t B, V, n_blocks, remap_freq; };
struct CandFilterParams      { uint32_t B, V, n_blocks, max_cands, remap_freq; float delta_thresh; };
struct Top2Out               { int32_t id1, id2; float p1, p2; };
struct QsaKvOnlyPrepParams   { uint32_t B, start_pos, stride; int32_t rope_pos_offset; float eps, rope_theta; };
struct RaggedGdnSlotHost     { uint64_t conv_ring, state_ring; uint32_t row_off, n_tok, cur_slot, ring_slots; };
struct RaggedGdnParamsHost   { uint32_t n_slots, NK, NV, DK, DV, in_stride, ab_off, D; float q_scale; };
struct RaggedQsaSlotHost     { uint64_t k_cache, v_cache, idx_k_raw, idx_k_comp; uint32_t row_off, n_tok, start_pos, g_start, g_count; int32_t rope_pos_offset; };
struct RaggedQsaParamsHost   { uint32_t n_slots, fused_stride; float eps, rope_theta, scale; };

struct MropeCtx {
    uint64_t pos3d_addr = 0ull;
    uint32_t base_pos   = 0u;
    uint32_t stride     = 0u;
    bool active() const { return pos3d_addr != 0ull; }
};

class Qwen38Engine {
public:
    static constexpr uint32_t MAX_SLOTS = 64;
    static constexpr uint32_t LONG_SLOTS = 4;
    static constexpr uint32_t INITIAL_LONG_CTX = 24576;
    static constexpr uint32_t COMPACT_MAX_CTX = 2048;
    static constexpr uint32_t MAX_CHUNK = 8192;
    static constexpr uint64_t IDX_SCORES_CAP_FLOATS = 8192ull * 6144ull; // 192 MiB permanent cap (exact single-pass <= 24K, sub-batched > 24K up to 262K!)

    Qwen38Engine() = default;
    ~Qwen38Engine() { destroy(); }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = 262144, uint32_t num_slots = 4, bool enable_mtp = true) {
        auto t0 = std::chrono::steady_clock::now();
        mm_set_qos_interactive();
        max_ctx_ = std::max(max_ctx, 2048u);
        num_slots_ = std::min(num_slots, MAX_SLOTS);
        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) return false;

        // Move 37 R8: Create ONLY p_first_touch_ synchronously, then overlap 4-thread parallel PSO creation WITH w_.load()!
        p_first_touch_ = mm_pipeline_create(ctx_, "first_touch_u32");
        if (!p_first_touch_) return false;
        at_ = mm_argtable_create(ctx_, 16);

        std::atomic<bool> pso_ok{true};
        std::thread pso_thr([&]() {
            if (!load_pipelines_parallel()) pso_ok.store(false, std::memory_order_relaxed);
        });

        arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE, 71296ull << 20);
        bool w_ok = w_.load(model_dir, *arena_, ctx_, p_first_touch_, enable_mtp);
        pso_thr.join();
        if (!w_ok || !pso_ok.load(std::memory_order_relaxed)) return false;

        // Elastic Tiered Dual-Pool Lazy KV Arenas:
        // - Slot 0 eager at INITIAL_LONG_CTX (24K/ring7, ~1.46 GiB -> flat ~70 GiB cold RSS!), grows lazily 24K->64K->128K->262K
        // - Slots 1..3 lazy long (24K initial, growable up to max_ctx_)
        // - Slots 4..63 lazy compact (2K/ring5 on shared qsa_kv_arena_)
        gdn_arena_    = new MetalArena(ctx_, 1ull << 30, 0);
        qsa_kv_arena_ = new MetalArena(ctx_, 1ull << 30, 0);
        slots_[0].allocate_long_owned(ctx_, *gdn_arena_, std::min(max_ctx_, INITIAL_LONG_CTX), w_.mtp.loaded, GdnLayerState::RING_SLOTS);

        scratch_arena_ = new MetalArena(ctx_, 1ull << 30, 2816ull << 20);
        alloc_scratch();
        prefix_cache_.attach_ctx(ctx_);
        mm_residency_commit(ctx_);
        { int s0 = 0; zero_slots_gpu(&s0, 1u); }

        if (const char* e = std::getenv("QWEN38_Q8_M128")) q8_m128_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_NAX16_MINB")) nax16_min_b_ = (uint32_t)std::clamp(std::atoi(e), 4, 17);
        if (const char* e = std::getenv("QWEN38_GDN_DD32")) gdn_dd32_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_GDN_C64")) gdn_c64_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_Q8_SG8")) q8_sg8_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_PREFILL_FUSE_MOE")) prefill_fuse_moe_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_BM128")) moe_bm128_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_IDX_FAST")) idx_fast_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_QSA_4TOK_SP")) qsa_4tok_sp_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HC_NAX_DB")) hc_nax_db_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_DB64")) moe_db64_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_COMB_FAST")) moe_comb_fast_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_GDN_NORM_V4")) gdn_norm_v4_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_COMB_U2")) moe_comb_u2_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_V2")) moe_v2_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_SG8")) moe_sg8_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_QSA_LEAN")) qsa_lean_ = std::atoi(e);
        if (const char* e = std::getenv("QWEN38_QSA_2TOK_SP"))   qsa_2tok_sp_   = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_Q8_BK128"))      q8_bk128_      = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_Q8_P136"))       q8_p136_       = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_BK128"))     moe_bk128_     = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_P136"))      moe_p136_      = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HC_P72"))        hc_p72_        = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HC_FUSE_INJ"))   hc_fuse_inj_   = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_QSA_R7"))        qsa_r7_mode_   = std::clamp(std::atoi(e), 0, 1);
        if (const char* e = std::getenv("QWEN38_GDN_P136"))      gdn_p136_      = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MAX_CHUNK"))     max_chunk_     = (uint32_t)std::clamp(std::atoi(e), 1024, (int)MAX_CHUNK);
        if (const char* e = std::getenv("QWEN38_MOE_ATOMIC")) moe_atomic_f32_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HC_INJ_1TG")) hc_inj_1tg_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_GDN_DV16")) gdn_dv16_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_Q8_SB8")) q8_sb8_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HC_SB8")) hc_sb8_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_GDN_WY_V2")) gdn_wy_v2_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HC_NAX_MINB")) hc_nax_min_b_ = (uint32_t)std::clamp(std::atoi(e), 8, 65);
        if (const char* e = std::getenv("QWEN38_MOE_NAX_MINB")) moe_nax_min_b_ = (uint32_t)std::clamp(std::atoi(e), 32, 128);
        if (const char* e = std::getenv("QWEN38_HETERO_BATCH")) hetero_batch_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_HETERO_MAX_B")) hetero_max_b_ = (uint32_t)std::clamp(std::atoi(e), 16, 128);
        if (const char* e = std::getenv("QWEN38_C16_MAX_B"))    c16_max_b_    = (uint32_t)std::clamp(std::atoi(e), 16, 128);
        if (const char* e = std::getenv("QWEN38_C16_HI_K"))     c16_hi_k_     = std::clamp(std::atoi(e), 0, 3);
        if (const char* e = std::getenv("QWEN38_C32_MAX_B"))    c32_max_b_    = (uint32_t)std::clamp(std::atoi(e), 32, 128);
        if (const char* e = std::getenv("QWEN38_C32_HI_K"))     c32_hi_k_     = std::clamp(std::atoi(e), 0, 3);
        if (const char* e = std::getenv("QWEN38_C64_MAX_B"))    c64_max_b_    = (uint32_t)std::clamp(std::atoi(e), 64, 256);
        if (const char* e = std::getenv("QWEN38_C64_HI_K"))     c64_hi_k_     = std::clamp(std::atoi(e), 0, 3);
        if (const char* e = std::getenv("QWEN38_MOE_2B"))       moe_2b_       = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_2B_MIN_B")) moe_2b_min_b_ = (uint32_t)std::clamp(std::atoi(e), 8, 256);
        if (const char* e = std::getenv("QWEN38_MOE_2B_SPLIT")) moe_2b_split_c_ = (uint32_t)std::clamp(std::atoi(e), 1, 16);
        if (const char* e = std::getenv("QWEN38_RAGGED_3D"))    r8_ragged_3d_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_Q4_DRAFT_NAX")) use_q4_draft_nax_r9_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_BAT_MTP_REF"))  use_bat_mtp_ref_r9_  = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_AR_BYPASS_C"))  ar_bypass_min_c_     = std::clamp(std::atoi(e), 0, 64);
        if (const char* e = std::getenv("QWEN38_MOE_R9_DG"))    moe_r9_dg_           = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_QSA_D16K_R9"))  qsa_dense_16k_r9_    = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_Q8_NAX_R9"))    q8_nax_r9_           = (std::atoi(e) != 0);
        if (const char* e = std::getenv("QWEN38_MOE_HOT16_R9")) moe_hot16_r9_        = std::clamp(std::atoi(e), 0, 3);

        auto t1 = std::chrono::steady_clock::now();
        stats_.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const size_t init_qsa_b = slots_[0].owned_qsa_arena ? slots_[0].owned_qsa_arena->total_bytes() : 0ull;
        const size_t init_qsa_s = slots_[0].owned_qsa_arena ? slots_[0].owned_qsa_arena->total_slab_bytes() : 0ull;
        fprintf(stderr, "[engine] Ready in %.2f ms (weights=%.2f/%.2f GiB, kv_init=%.2f/%.2f GiB [lazy %u slots, max_ctx=%u], scratch=%.2f/%.2f GiB, mtp=%d, draft_q4=%d, hetero=%d)\n",
                stats_.load_ms,
                (double)arena_->total_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)arena_->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)(gdn_arena_->total_bytes() + qsa_kv_arena_->total_bytes() + init_qsa_b) / (1024.0 * 1024.0 * 1024.0),
                (double)(gdn_arena_->total_slab_bytes() + qsa_kv_arena_->total_slab_bytes() + init_qsa_s) / (1024.0 * 1024.0 * 1024.0),
                num_slots_, max_ctx_,
                (double)scratch_arena_->total_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena_->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                w_.mtp.loaded ? 1 : 0, w_.has_draft_q4 ? 1 : 0, hetero_batch_ ? 1 : 0);
        return true;
    }

    void destroy() {
        if (ctx_) mm_residency_release(ctx_);
        prefix_cache_.clear();
        for (uint32_t i = 0; i < MAX_SLOTS; ++i) slots_[i].release_owned_qsa();
        if (mm_emb_buf_) { mm_buf_free(ctx_, mm_emb_buf_); mm_emb_buf_ = nullptr; }
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        delete scratch_arena_; scratch_arena_ = nullptr;
        delete qsa_kv_arena_;  qsa_kv_arena_ = nullptr;
        delete gdn_arena_;     gdn_arena_ = nullptr;
        delete arena_;         arena_ = nullptr;
        if (ctx_) { mm_destroy(ctx_); ctx_ = nullptr; }
    }

    // Configuration knobs
    void set_mtp_depth(int d)          { mtp_depth_ = std::clamp(d, 0, 5); }
    void set_use_draft_q4(bool v)      { use_draft_q4_ = v && w_.has_draft_q4; }
    void set_use_pld(bool v)           { use_pld_ = v; }
    void set_use_prefix_cache(bool v)  { use_prefix_cache_ = v; }
    void set_adaptive_tree(bool v)     { use_adaptive_tree_ = v; }
    void set_max_draft_batch(int d)    { batch_mtp_k_ = std::clamp(d, 0, 3); }
    void set_gdn_dd32(bool v)          { gdn_dd32_ = v; }
    void set_gdn_c64(bool v)           { gdn_c64_ = v; }
    void set_q8_sg8(bool v)            { q8_sg8_ = v; }
    void set_prefill_fuse_moe(bool v)  { prefill_fuse_moe_ = v; }
    void set_moe_bm128(bool v)         { moe_bm128_ = v; }
    void set_idx_fast(bool v)          { idx_fast_ = v; }
    void set_qsa_4tok_sp(bool v)       { qsa_4tok_sp_ = v; }
    void set_hc_nax_db(bool v)         { hc_nax_db_ = v; }
    void set_moe_db64(bool v)          { moe_db64_ = v; }
    void set_moe_comb_fast(bool v)     { moe_comb_fast_ = v; }
    void set_gdn_norm_v4(bool v)       { gdn_norm_v4_ = v; }
    void set_moe_comb_u2(bool v)       { moe_comb_u2_ = v; }
    void set_moe_v2(bool v)            { moe_v2_ = v; }
    void set_moe_sg8(bool v)           { moe_sg8_ = v; }
    void set_qsa_lean(int m)           { qsa_lean_ = m; }
    void set_qsa_2tok_sp(bool v)       { qsa_2tok_sp_ = v; }
    void set_q8_bk128(bool v)          { q8_bk128_ = v; }
    void set_q8_p136(bool v)           { q8_p136_ = v; }
    void set_moe_bk128(bool v)         { moe_bk128_ = v; }
    void set_moe_p136(bool v)          { moe_p136_ = v; }
    void set_hc_p72(bool v)            { hc_p72_ = v; }
    void set_hc_fuse_inj(bool v)       { hc_fuse_inj_ = v; }
    void set_qsa_r7_mode(int v)        { qsa_r7_mode_ = std::clamp(v, 0, 1); }
    void set_gdn_p136(bool v)          { gdn_p136_ = v; }
    void set_max_chunk(uint32_t v)     { max_chunk_ = std::clamp(v, 1024u, MAX_CHUNK); }
    void set_moe_atomic_f32(bool v)    { moe_atomic_f32_ = v; }
    void set_hc_inj_1tg(bool v)        { hc_inj_1tg_ = v; }
    void set_gdn_dv16(bool v)          { gdn_dv16_ = v; }
    void set_q8_sb8(bool v)            { q8_sb8_ = v; }
    void set_hc_sb8(bool v)            { hc_sb8_ = v; }
    void set_gdn_wy_v2(bool v)         { gdn_wy_v2_ = v; }
    void set_hc_nax_min_b(uint32_t v)  { hc_nax_min_b_ = v; }
    void set_moe_nax_min_b(uint32_t v) { moe_nax_min_b_ = v; }
    void set_nax16_min_b(uint32_t v)   { nax16_min_b_ = v; }
    void set_hetero_batch(bool v)      { hetero_batch_ = v; }
    void set_hetero_max_b(uint32_t v)  { hetero_max_b_ = std::clamp(v, 16u, 128u); }
    void set_c16_max_b(uint32_t v)     { c16_max_b_ = std::clamp(v, 16u, 128u); }
    void set_c16_hi_k(int k)           { c16_hi_k_ = std::clamp(k, 0, 3); }
    void set_c32_max_b(uint32_t v)     { c32_max_b_ = std::clamp(v, 32u, 128u); }
    void set_c32_hi_k(int k)           { c32_hi_k_ = std::clamp(k, 0, 3); }
    void set_c64_max_b(uint32_t v)     { c64_max_b_ = std::clamp(v, 64u, 256u); }
    void set_c64_hi_k(int k)           { c64_hi_k_ = std::clamp(k, 0, 3); }
    void set_moe_2b(bool v)            { moe_2b_ = v; }
    void set_moe_2b_min_b(uint32_t v)  { moe_2b_min_b_ = std::clamp(v, 8u, 256u); }
    void set_moe_2b_split_c(uint32_t v){ moe_2b_split_c_ = std::clamp(v, 1u, 16u); }
    void set_r8_ragged_3d(bool v)      { r8_ragged_3d_ = v; }
    void set_q4_draft_nax_r9(bool v)   { use_q4_draft_nax_r9_ = v; }
    void set_bat_mtp_ref_r9(bool v)    { use_bat_mtp_ref_r9_ = v; }
    void set_ar_bypass_min_c(int c)    { ar_bypass_min_c_ = std::clamp(c, 0, 64); }
    void set_moe_r9_dg(bool v)         { moe_r9_dg_ = v; }
    void set_qsa_dense_16k_r9(bool v)  { qsa_dense_16k_r9_ = v; }
    void set_q8_nax_r9(bool v)         { q8_nax_r9_ = v; }
    void set_moe_hot16_r9(int v)       { moe_hot16_r9_ = std::clamp(v, 0, 3); }
    void set_defer_prefix_save(bool v) { defer_prefix_save_ = v; }
    void flush_deferred_mtp_prefill() {
        if (!deferred_mtp_.valid) return;
        DeferredMtpPrefill dm = deferred_mtp_;
        deferred_mtp_.valid = false;
        if (!w_.mtp.loaded || dm.slot_id < 0 || dm.slot_id >= (int)MAX_SLOTS) return;
        KVCacheSlot& kv = slots_[dm.slot_id];
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (dm.need_prev1) {
            encode_mtp_kv_prefill(kv, kv.mtp_hc_save.gpu_addr, s_ids_.gpu_addr, dm.spos - 1u, 1u);
            mm_enc_barrier(ctx_);
        }
        if (dm.C >= 2u) {
            encode_mtp_kv_prefill(kv, s_hc_.gpu_addr, s_ids_.gpu_addr + sizeof(int32_t), dm.spos, dm.C - 1u);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(dm.C - 1u) * hc_bytes, hc_bytes);
        if (dm.C >= 2u) {
            kv.mtp_pos = dm.spos + dm.C - 1u;
            kv.live_mtp_pos = kv.mtp_pos;
        }
    }

    void commit_pending_prefix_snap() {
        flush_deferred_mtp_prefill();
        if (pending_snap_.valid) {
            pending_snap_.valid = false;
            if (use_prefix_cache_ && pending_snap_.slot_id >= 0 && pending_snap_.slot_id < (int)MAX_SLOTS) {
                const KVCacheSlot& kv = slots_[pending_snap_.slot_id];
                if (pending_snap_.from_inline) {
                    prefix_cache_.save_from_snap(
                        pending_snap_.tokens.data(), (uint32_t)pending_snap_.tokens.size(), kv,
                        s_snap_ple_conv_, pending_snap_.ple_prev,
                        s_snap_gdn_conv_, s_snap_gdn_state_,
                        s_snap_mtp_hc_, pending_snap_.mtp_pos);
                } else {
                    prefix_cache_.save(pending_snap_.tokens.data(), (uint32_t)pending_snap_.tokens.size(), kv);
                }
            }
            pending_snap_.tokens.clear();
        }
        // Move 37 R9: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (<2-3 ms warm TTFT, 0.00 ms pre-TTFT cost!)
        if (pending_exact_.valid) {
            pending_exact_.valid = false;
            if (use_prefix_cache_ && pending_exact_.slot_id >= 0 && pending_exact_.slot_id < (int)MAX_SLOTS) {
                const KVCacheSlot& kv = slots_[pending_exact_.slot_id];
                prefix_cache_.save(pending_exact_.tokens.data(), (uint32_t)pending_exact_.tokens.size(), kv);
            }
            pending_exact_.tokens.clear();
        }
    }
    bool has_prefix_match(const int32_t* ids, size_t n) const {
        return use_prefix_cache_ && prefix_cache_.has_match(ids, n);
    }
    void clear_prefix_cache()          { prefix_cache_.clear(); }
    KVCacheSlot& slot(int id)          { return slots_[id]; }
    const EngineStats& stats() const   { return stats_; }
    const float* last_logits() const   { return (const float*)s_logits_.cpu_ptr; }
    bool has_mtp() const               { return w_.mtp.loaded; }
    uint32_t max_ctx() const           { return max_ctx_; }

    int32_t sample_logits_one(const float* logits, const SampleParams& sp, XorShift64& rng) {
        if (sp.temperature <= 1e-6f) return ((const int32_t*)s_arg_out_.cpu_ptr)[0];
        SparseDist d;
        build_filtered_dist(logits, Qwen38Config::VOCAB_SIZE, sp, d, samp_scratch_);
        return d.sample(rng);
    }

    void ensure_slot_allocated(int slot_id, bool commit_now = true) {
        if (slot_id < 0 || (uint32_t)slot_id >= MAX_SLOTS) return;
        if (!slots_[slot_id].allocated) {
            const bool is_compact = ((uint32_t)slot_id >= LONG_SLOTS);
            if (is_compact) {
                slots_[slot_id].allocate(*gdn_arena_, *qsa_kv_arena_, std::min(max_ctx_, COMPACT_MAX_CTX), w_.mtp.loaded, 5u);
            } else {
                slots_[slot_id].allocate_long_owned(ctx_, *gdn_arena_, std::min(max_ctx_, INITIAL_LONG_CTX),
                                                    w_.mtp.loaded, GdnLayerState::RING_SLOTS);
            }
            if (commit_now) mm_residency_commit(ctx_);
        }
    }

    // Tiered growable QSA KV capacity for long slots (0..LONG_SLOTS-1): 24K -> 64K -> 128K -> 262K!
    // Keeps cold startup RSS flat (~70 GiB) and grows lazily with zero swap; optionally GPU-blits live KV!
    bool ensure_slot_capacity(int slot_id, uint32_t needed_ctx, bool preserve_live_kv = false) {
        if (slot_id < 0 || (uint32_t)slot_id >= MAX_SLOTS) return false;
        ensure_slot_allocated(slot_id, true);
        KVCacheSlot& kv = slots_[slot_id];
        if (needed_ctx <= kv.max_ctx) return true;
        if ((uint32_t)slot_id >= LONG_SLOTS) return false; // compact slots capped at COMPACT_MAX_CTX
        if (kv.max_ctx >= max_ctx_) return (needed_ctx <= kv.max_ctx);

        static constexpr uint32_t TIERS[] = {24576u, 65536u, 131072u, 262144u};
        uint32_t target = needed_ctx;
        for (uint32_t t : TIERS) {
            if (t >= needed_ctx) { target = t; break; }
        }
        target = std::min(target, max_ctx_);
        if (target <= kv.max_ctx) return (needed_ctx <= kv.max_ctx);

        const uint32_t old_ctx = kv.max_ctx;
        const size_t hint = KVCacheSlot::qsa_pool_bytes(target, kv.has_mtp);

        if (preserve_live_kv && kv.seq_len > 0u) {
            flush_deferred_mtp_prefill();
            auto new_arena = std::make_unique<MetalArena>(ctx_, 2ull << 30, hint);
            QsaLayerCache new_qsa[Qwen38Config::NUM_QSA_LAYERS];
            QsaLayerCache new_mtp_qsa;
            KVCacheSlot::alloc_qsa_arrays(*new_arena, target, kv.has_mtp, new_qsa, new_mtp_qsa);
            mm_residency_commit(ctx_);

            const uint32_t n = std::min(kv.seq_len, old_ctx);
            const uint32_t ng = n / Qwen38Config::IDX_COMPRESS;
            const size_t kv_b   = (size_t)n  * Qwen38Config::QSA_KV_DIM * 2ull;
            const size_t raw_b  = (size_t)n  * Qwen38Config::IDX_HD * 2ull;
            const size_t comp_b = (size_t)ng * Qwen38Config::IDX_HD * 2ull;

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (uint32_t i = 0; i < Qwen38Config::NUM_QSA_LAYERS; ++i) {
                mm_enc_copy_buf(ctx_, kv.qsa[i].k_cache.buf,    kv.qsa[i].k_cache.offset,    new_qsa[i].k_cache.buf,    new_qsa[i].k_cache.offset,    kv_b);
                mm_enc_copy_buf(ctx_, kv.qsa[i].v_cache.buf,    kv.qsa[i].v_cache.offset,    new_qsa[i].v_cache.buf,    new_qsa[i].v_cache.offset,    kv_b);
                mm_enc_copy_buf(ctx_, kv.qsa[i].idx_k_raw.buf,  kv.qsa[i].idx_k_raw.offset,  new_qsa[i].idx_k_raw.buf,  new_qsa[i].idx_k_raw.offset,  raw_b);
                if (comp_b > 0) {
                    mm_enc_copy_buf(ctx_, kv.qsa[i].idx_k_comp.buf, kv.qsa[i].idx_k_comp.offset, new_qsa[i].idx_k_comp.buf, new_qsa[i].idx_k_comp.offset, comp_b);
                }
            }
            if (kv.has_mtp && kv.mtp_pos > 0u) {
                const uint32_t mn = std::min(kv.mtp_pos, old_ctx);
                const uint32_t mng = mn / Qwen38Config::IDX_COMPRESS;
                const size_t mkv_b  = (size_t)mn  * Qwen38Config::QSA_KV_DIM * 2ull;
                const size_t mraw_b = (size_t)mn  * Qwen38Config::IDX_HD * 2ull;
                const size_t mcmp_b = (size_t)mng * Qwen38Config::IDX_HD * 2ull;
                mm_enc_copy_buf(ctx_, kv.mtp_qsa.k_cache.buf,    kv.mtp_qsa.k_cache.offset,    new_mtp_qsa.k_cache.buf,    new_mtp_qsa.k_cache.offset,    mkv_b);
                mm_enc_copy_buf(ctx_, kv.mtp_qsa.v_cache.buf,    kv.mtp_qsa.v_cache.offset,    new_mtp_qsa.v_cache.buf,    new_mtp_qsa.v_cache.offset,    mkv_b);
                mm_enc_copy_buf(ctx_, kv.mtp_qsa.idx_k_raw.buf,  kv.mtp_qsa.idx_k_raw.offset,  new_mtp_qsa.idx_k_raw.buf,  new_mtp_qsa.idx_k_raw.offset,  mraw_b);
                if (mcmp_b > 0) {
                    mm_enc_copy_buf(ctx_, kv.mtp_qsa.idx_k_comp.buf, kv.mtp_qsa.idx_k_comp.offset, new_mtp_qsa.idx_k_comp.buf, new_mtp_qsa.idx_k_comp.offset, mcmp_b);
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            for (uint32_t i = 0; i < Qwen38Config::NUM_QSA_LAYERS; ++i) kv.qsa[i] = new_qsa[i];
            if (kv.has_mtp) kv.mtp_qsa = new_mtp_qsa;
            kv.owned_qsa_arena = std::move(new_arena); // frees old arena slabs!
            kv.max_ctx = target;
            mm_residency_commit(ctx_);
        } else {
            commit_pending_prefix_snap();
            kv.owned_qsa_arena.reset(); // release old slabs BEFORE allocating new tier (no double RSS!)
            mm_residency_commit(ctx_);
            kv.owned_qsa_arena = std::make_unique<MetalArena>(ctx_, 2ull << 30, hint);
            KVCacheSlot::alloc_qsa_arrays(*kv.owned_qsa_arena, target, kv.has_mtp, kv.qsa, kv.mtp_qsa);
            kv.max_ctx = target;
            kv.live_prefix_tokens.clear();
            kv.live_mtp_pos = 0u;
            mm_residency_commit(ctx_);
        }
        fprintf(stderr, "[engine] Slot %d QSA KV tier %u -> %u tokens (%.2f GiB, preserve=%d)\n",
                slot_id, old_ctx, target,
                (double)kv.owned_qsa_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                preserve_live_kv ? 1 : 0);
        return (needed_ctx <= kv.max_ctx);
    }

    uint32_t slot_max_ctx(int slot_id) const {
        if (slot_id < 0 || (uint32_t)slot_id >= MAX_SLOTS) return max_ctx_;
        return ((uint32_t)slot_id >= LONG_SLOTS) ? std::min(max_ctx_, COMPACT_MAX_CTX) : max_ctx_;
    }

    // Dual-die GPU zeroing of GDN state_ring[0] + conv_ring[0] + PLE conv_ring[0] (0.15 ms @ 990 GB/s vs ~12 ms CPU memset!)
    void zero_slots_gpu(const int* sids, uint32_t n, bool chain_async = false) {
        if (n == 0u) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        mm_enc_set_pipeline(ctx_, p_zero_u32_);
        auto enc_z = [&](uint64_t addr, size_t bytes) {
            uint64_t cnt = bytes >> 4; // zero_u32 writes uint4 (16 bytes) per element!
            uint64_t pa = mm_push_constants(ctx_, &cnt, sizeof(cnt));
            mm_argtable_set_addr(at_, 0, addr);
            mm_argtable_set_addr(at_, 1, pa);
            mm_enc_set_argtable(ctx_, at_);
            uint32_t tgs = (uint32_t)std::min<uint64_t>(4096ull, (cnt + 255ull) >> 8);
            mm_enc_dispatch_tg(ctx_, std::max(1u, tgs), 1, 1, 256, 1, 1);
        };
        for (uint32_t s = 0; s < n; ++s) {
            KVCacheSlot& kv = slots_[sids[s]];
            enc_z(kv.ple.conv_ring.gpu_addr, PleLayerState::CONV_ONE);
            for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) {
                enc_z(kv.gdn[i].conv_ring.gpu_addr,  GdnLayerState::CONV_ONE);
                enc_z(kv.gdn[i].state_ring.gpu_addr, GdnLayerState::STATE_ONE);
            }
        }
        mm_enc_end(ctx_);
        if (chain_async) {
            // Move 37 R9: MTL4 waitForEvent zero-bubble GPU-to-GPU CB chaining (overlaps PLE lookup + CB encode!)
            uint64_t ev = mm_cmd_submit_signal(ctx_);
            mm_cmd_wait_event(ctx_, ev);
        } else {
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
    }

    // Prefill prompt into `slot_id` and return first generated token!
    int32_t prefill_slot(int slot_id, const int32_t* prompt_ids, uint32_t n_tokens,
                         const SampleParams& sp, uint64_t seed = 42ull) {
        commit_pending_prefix_snap();
        auto t0 = std::chrono::steady_clock::now();
        if (n_tokens == 0u || n_tokens >= max_ctx_) return -1;
        if (!ensure_slot_capacity(slot_id, std::min(max_ctx_, n_tokens + 256u), false)) {
            if (n_tokens >= slots_[slot_id].max_ctx) return -1;
        }
        KVCacheSlot& kv = slots_[slot_id];
        kv.reset_meta();
        kv.sp = sp;
        kv.rng = XorShift64(seed);
        if (use_pld_) kv.pld.ingest(prompt_ids, n_tokens);

        std::vector<int32_t> pvec(prompt_ids, prompt_ids + n_tokens);
        uint32_t cached = 0u;
        if (use_prefix_cache_ && n_tokens >= 64u) {
            cached = prefix_cache_.restore_longest(pvec, kv, /*allow_exact=*/true);
        }
        if (cached == 0u) {
            kv.live_prefix_tokens.clear();
            kv.live_mtp_pos = 0u;
            zero_slots_gpu(&slot_id, 1u, /*chain_async=*/true);
        }
        uint32_t rem = n_tokens - cached;
        uint32_t cur = cached;

        // Skip futile snapshot capture if prompt KV footprint exceeds prefix_cache_.max_bytes() (~131K tokens @ 4 GiB)
        const bool prefix_cacheable = use_prefix_cache_ &&
            ((size_t)n_tokens * 31000ull + (128ull << 20) <= prefix_cache_.max_bytes());

        bool inline_snapped = false;
        if (rem == 0u && n_tokens > 0u) {
            // Move 37 R9: Zero-Trunk Exact-Repeat Hit! Skip 100% of 48 layers -> 1-row final_hc + lm_head (<2-3 ms, bit-exact for ANY T>=0!)
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_hc_read(w_.final_hc, 1u, false, kv.mtp_hc_save.gpu_addr, 0);
            encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
            mm_enc_barrier(ctx_);
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, 1u);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        } else {
            // Turn-boundary auto prefix snapshot: snap right after the PENULTIMATE `<|im_end|>\n` (end of system/prior turn,
            // skipping the trailing user-turn `<|im_end|>` right before `<|im_start|>assistant`!) so `sys + new Q` warm requests
            // get ~99.5% prefix cache hit (~35-45 ms TTFT!) and 4K cold fits in 1 main chunk (MAX_CHUNK=4160)!
            uint32_t auto_snap_pos = 0u;
            if (prefix_cacheable && n_tokens >= 512u && cached + 96u < n_tokens) {
                uint32_t lo = std::max(cached + 64u, (n_tokens > 256u) ? (n_tokens - 256u) : 64u);
                uint32_t hi = (n_tokens > 4u) ? (n_tokens - 4u) : 0u;
                int seen_im_end = 0;
                for (uint32_t j = hi; j > lo; --j) {
                    if (prompt_ids[j] == Qwen38Config::EOS_IM_END) {
                        seen_im_end++;
                        if (seen_im_end < 2) continue; // skip the final user-turn <|im_end|> right before assistant!
                        uint32_t cand = (j + 1u < n_tokens && prompt_ids[j + 1u] == 198) ? (j + 2u) : (j + 1u);
                        if (cand > cached + 32u && cand + 4u <= n_tokens) {
                            auto_snap_pos = cand;
                            break;
                        }
                    }
                }
                if (auto_snap_pos == 0u) {
                    auto_snap_pos = ((n_tokens - 32u) / 32u) * 32u;
                }
            }

            while (rem > 0u) {
                uint32_t c = std::min(rem, max_chunk_);
                uint32_t snap_local = 0u;
                if (auto_snap_pos > cur && cur + c > auto_snap_pos) {
                    uint32_t off = auto_snap_pos - cur;
                    if (off >= 32u && c - off >= 2u) {
                        // Move 37 R6: Zero-Split Inline Prefix Checkpoint (ZERO extra 69.4 GiB weight pass!)
                        snap_local = off;
                    } else {
                        c = off;
                    }
                }
                bool is_last = (rem == c);
                forward_prefill_chunk(kv, prompt_ids + cur, c, is_last, snap_local);
                cur += c;
                rem -= c;
                if (prefix_cacheable && snap_local > 0u) {
                    pending_snap_.valid = true;
                    pending_snap_.from_inline = true;
                    pending_snap_.slot_id = slot_id;
                    pending_snap_.tokens.assign(prompt_ids, prompt_ids + auto_snap_pos);
                    pending_snap_.ple_prev[0] = (auto_snap_pos >= 2u) ? prompt_ids[auto_snap_pos - 2u] : Qwen38Config::EOS_PLE;
                    pending_snap_.ple_prev[1] = (auto_snap_pos >= 1u) ? prompt_ids[auto_snap_pos - 1u] : Qwen38Config::EOS_PLE;
                    pending_snap_.mtp_pos = (w_.mtp.loaded && auto_snap_pos >= 2u) ? (auto_snap_pos - 1u) : 0u;
                    inline_snapped = true;
                } else if (prefix_cacheable && cur == auto_snap_pos && rem > 0u) {
                    prefix_cache_.save(prompt_ids, cur, kv);
                }
            }
        }

        int32_t first_tok = sample_logits_one((const float*)s_logits_.cpu_ptr, kv.sp, kv.rng);
        if (use_pld_) kv.pld.push(first_tok);
        kv.live_prefix_tokens.assign(prompt_ids, prompt_ids + n_tokens);
        kv.live_mtp_pos = kv.mtp_pos;

        // Move 37 R9: Queue deferred post-TTFT exact-repeat snapshot (0.00 ms pre-TTFT cost!) for ANY cacheable prompt >= 128 tokens!
        if (prefix_cacheable && cached < n_tokens && n_tokens >= 128u) {
            pending_exact_.valid = true;
            pending_exact_.from_inline = false;
            pending_exact_.slot_id = slot_id;
            pending_exact_.tokens.assign(prompt_ids, prompt_ids + n_tokens);
        }
        (void)inline_snapped;
        if (!defer_prefix_save_) {
            commit_pending_prefix_snap();
        }

        auto t1 = std::chrono::steady_clock::now();
        stats_.last_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.last_prefill_tokens = n_tokens;
        stats_.last_cached_tokens = cached;
        stats_.total_tokens += 1;
        return first_tok;
    }

    // Qwen3.8-VL Multimodal Vision & Video Prefill with 3D Interleaved M-RoPE (mrope_section=[11,11,10])!
    // Bypasses text-only prefix KV cache completely, scatters BF16 vision/video embeddings into all 4 HC streams,
    // applies exact 3D M-RoPE on Q/K/indexer_Q/indexer_K_comp + MTP, and sets kv.rope_pos_offset = mrope_delta for decode!
    int32_t prefill_embeds_slot(int slot_id,
                                const int32_t* input_ids, uint32_t seq_len,
                                const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
                                const int32_t* position_ids_3d, int32_t mrope_delta,
                                const SampleParams& sp, uint64_t seed = 42ull) {
        if (seq_len == 0u || seq_len >= max_ctx_) return -1;
        if (num_mm_tokens == 0u && !position_ids_3d) {
            return prefill_slot(slot_id, input_ids, seq_len, sp, seed);
        }
        commit_pending_prefix_snap();
        auto t0 = std::chrono::steady_clock::now();

        if (!ensure_slot_capacity(slot_id, std::min(max_ctx_, seq_len + 256u), false)) {
            if (seq_len >= slots_[slot_id].max_ctx) return -1;
        }
        if (num_mm_tokens > 0u && !mm_emb_buf_) {
            mm_emb_buf_ = mm_buf_alloc(ctx_, (size_t)MAX_CHUNK * Qwen38Config::H * 2ull);
            if (!mm_emb_buf_) return -1;
            mm_residency_commit(ctx_);
        }

        KVCacheSlot& kv = slots_[slot_id];
        kv.reset_meta();
        kv.is_multimodal = true;
        kv.rope_pos_offset = mrope_delta;
        kv.live_prefix_tokens.clear();
        kv.live_mtp_pos = 0u;
        kv.sp = sp;
        kv.rng = XorShift64(seed);
        if (use_pld_) kv.pld.ingest(input_ids, seq_len);
        zero_slots_gpu(&slot_id, 1u, /*chain_async=*/true);

        // Build sorted order if mm_positions isn't already strictly ascending
        std::vector<uint32_t> mm_order;
        bool sorted_asc = true;
        for (uint32_t i = 1u; i < num_mm_tokens; ++i) {
            if (mm_positions[i] < mm_positions[i - 1u]) { sorted_asc = false; break; }
        }
        if (!sorted_asc && num_mm_tokens > 0u) {
            mm_order.resize(num_mm_tokens);
            for (uint32_t i = 0u; i < num_mm_tokens; ++i) mm_order[i] = i;
            std::sort(mm_order.begin(), mm_order.end(), [&](uint32_t a, uint32_t b) {
                return mm_positions[a] < mm_positions[b];
            });
        }
        auto mm_pos_at = [&](uint32_t k) -> int32_t {
            return sorted_asc ? mm_positions[k] : mm_positions[mm_order[k]];
        };
        auto mm_emb_at = [&](uint32_t k) -> const uint16_t* {
            uint32_t idx = sorted_asc ? k : mm_order[k];
            return mm_embeds_bf16 + (size_t)idx * Qwen38Config::H;
        };

        const uint32_t chunk_lim = std::max(4u, max_chunk_ & ~3u); // multiple of 4 for exact QSA indexer group alignment!
        const size_t emb_row_bytes = (size_t)Qwen38Config::H * sizeof(uint16_t);
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        uint32_t mm_cursor = 0u;
        uint32_t cur = 0u, rem = seq_len;

        while (rem > 0u) {
            const uint32_t c = std::min(rem, chunk_lim);
            const bool is_last = (rem == c);

            std::memcpy(s_ids_.cpu_ptr, input_ids + cur, c * sizeof(int32_t));
            if (w_.ple.loaded) {
                w_.ple.lookup_batch(input_ids + cur, c, kv.ple.prev_ids, (uint16_t*)s_ple_emb_.cpu_ptr, kv.ple.prev_ids);
            }

            // Slice multimodal positions & BF16 embeddings for [cur, cur + c)
            while (mm_cursor < num_mm_tokens && mm_pos_at(mm_cursor) < (int32_t)cur) ++mm_cursor;
            uint32_t n_mm_chunk = 0u;
            int32_t* dst_pos = (int32_t*)s_mm_pos_.cpu_ptr;
            uint8_t* dst_emb = mm_emb_buf_ ? (uint8_t*)mm_buf_contents(mm_emb_buf_) : nullptr;
            while (mm_cursor < num_mm_tokens && mm_pos_at(mm_cursor) < (int32_t)(cur + c)) {
                dst_pos[n_mm_chunk] = mm_pos_at(mm_cursor) - (int32_t)cur;
                std::memcpy(dst_emb + (size_t)n_mm_chunk * emb_row_bytes, mm_emb_at(mm_cursor), emb_row_bytes);
                ++n_mm_chunk;
                ++mm_cursor;
            }

            // Shifted MM indices for MTP KV prefill (next token = pos + 1)
            uint32_t mtp_mm_start = (n_mm_chunk > 0u && dst_pos[0] == 0) ? 1u : 0u;
            uint32_t mtp_mm_cnt   = n_mm_chunk - mtp_mm_start;
            if (mtp_mm_cnt > 0u) {
                int32_t* dst_mtp_pos = (int32_t*)s_mm_pos_mtp_.cpu_ptr;
                for (uint32_t j = 0u; j < mtp_mm_cnt; ++j) {
                    dst_mtp_pos[j] = dst_pos[mtp_mm_start + j] - 1;
                }
            }

            // Upload [3, c + lead] 3D M-RoPE position slice (lead=4 covers cur-1 MTP token and cur-4 indexer group!)
            MropeCtx mrope{};
            if (position_ids_3d != nullptr) {
                const uint32_t lead = (cur >= 4u) ? 4u : 0u;
                const uint32_t base_pos = cur - lead;
                const uint32_t p_len = c + lead;
                int32_t* p3d_dst = (int32_t*)s_pos3d_.cpu_ptr;
                for (uint32_t ax = 0u; ax < 3u; ++ax) {
                    std::memcpy(p3d_dst + (size_t)ax * p_len,
                                position_ids_3d + (size_t)ax * seq_len + base_pos,
                                p_len * sizeof(int32_t));
                }
                mrope = {s_pos3d_.gpu_addr, base_pos, p_len};
            }

            const uint64_t mm_emb_gpu = mm_emb_buf_ ? mm_buf_gpu_addr(mm_emb_buf_) : 0ull;
            uint32_t spos = kv.seq_len;

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_backbone_48L(&slot_id, &spos, 1u, c, false, true, 0u, 0xFFFFFFFFu, 0u,
                                mrope.active() ? &mrope : nullptr,
                                s_mm_pos_.gpu_addr, mm_emb_gpu, n_mm_chunk);

            if (is_last) {
                uint64_t last_hc = s_hc_.gpu_addr + (uint64_t)(c - 1u) * Qwen38Config::HC_H * 2ull;
                encode_hc_read(w_.final_hc, 1u, false, last_hc, 0);
                encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
                mm_enc_barrier(ctx_);
                encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, 1u);
            }

            if (w_.mtp.loaded) {
                if (spos > 0u && kv.mtp_pos == spos - 1u) {
                    encode_mtp_kv_prefill(kv, kv.mtp_hc_save.gpu_addr, s_ids_.gpu_addr, spos - 1u, 1u,
                                          mrope.active() ? &mrope : nullptr,
                                          (mtp_mm_start == 1u) ? s_mm_pos_.gpu_addr : 0ull,
                                          (mtp_mm_start == 1u) ? mm_emb_gpu : 0ull,
                                          mtp_mm_start);
                    mm_enc_barrier(ctx_);
                }
                if (c >= 2u) {
                    encode_mtp_kv_prefill(kv, s_hc_.gpu_addr, s_ids_.gpu_addr + sizeof(int32_t), spos, c - 1u,
                                          mrope.active() ? &mrope : nullptr,
                                          (mtp_mm_cnt > 0u) ? s_mm_pos_mtp_.gpu_addr : 0ull,
                                          (mtp_mm_cnt > 0u) ? (mm_emb_gpu + (uint64_t)mtp_mm_start * emb_row_bytes) : 0ull,
                                          mtp_mm_cnt);
                }
            }

            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            if (w_.mtp.loaded) {
                std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(c - 1u) * hc_bytes, hc_bytes);
                if (c >= 2u || (spos > 0u && kv.mtp_pos == spos - 1u)) kv.mtp_pos = spos + c - 1u;
            }
            if (c == 1u) {
                for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
                    kv.gdn[l].cur = (kv.gdn[l].cur + 1) % (int)kv.ring_slots;
                }
            }
            kv.seq_len += c;
            cur += c;
            rem -= c;
        }

        // Preserve exact 3D M-RoPE coordinates for the trailing incomplete 4-token QSA indexer group (if non-1D)
        if (position_ids_3d != nullptr && (seq_len & 3u) != 0u) {
            const uint32_t tg = seq_len / 4u;
            const uint32_t t0_idx = tg * 4u;
            const int32_t pT = position_ids_3d[t0_idx];
            const int32_t pH = position_ids_3d[(size_t)seq_len + t0_idx];
            const int32_t pW = position_ids_3d[(size_t)2u * seq_len + t0_idx];
            const int32_t exp_1d = (int32_t)t0_idx + mrope_delta;
            if (pT != exp_1d || pH != exp_1d || pW != exp_1d) {
                kv.has_tail_grp_pos3d = true;
                kv.tail_grp_idx = tg;
                kv.tail_grp_pos3d[0] = pT;
                kv.tail_grp_pos3d[1] = pH;
                kv.tail_grp_pos3d[2] = pW;
            }
        }

        int32_t first_tok = sample_logits_one((const float*)s_logits_.cpu_ptr, kv.sp, kv.rng);
        if (use_pld_) kv.pld.push(first_tok);

        auto t1 = std::chrono::steady_clock::now();
        stats_.last_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.last_prefill_tokens = seq_len;
        stats_.last_cached_tokens = 0u;
        stats_.total_tokens += 1;
        return first_tok;
    }

    // Move 37 R5: Batched Multi-Slot Cold Prefill (`n_slots >= 2`, `lens[si] >= 2`, `sum(lens) <= 2048`)!
    // Shares ALL 48 layers' Q8/Q4 weights across all concurrent prompts in ONE GPU command buffer (100% bit-exact vs prefill_slot!)
    void prefill_batch_cold(const int* sids, const int32_t* const* ptrs, const uint32_t* lens,
                            const SampleParams* sps, const uint64_t* seeds, uint32_t n_slots, int32_t* first_toks) {
        if (n_slots == 0u) return;
        flush_deferred_mtp_prefill();
        if (n_slots == 1u) {
            first_toks[0] = prefill_slot(sids[0], ptrs[0], lens[0], sps[0], seeds[0]);
            return;
        }
        auto t0 = std::chrono::steady_clock::now();
        uint32_t row_off[MAX_SLOTS], n_tok[MAX_SLOTS];
        uint32_t B_tot = 0u;
        bool all_greedy = true;
        bool any_new_slot = false;
        for (uint32_t si = 0; si < n_slots; ++si) {
            if (!slots_[sids[si]].allocated) {
                ensure_slot_allocated(sids[si], false);
                any_new_slot = true;
            }
            KVCacheSlot& kv = slots_[sids[si]];
            kv.reset_meta();
            kv.live_prefix_tokens.clear();
            kv.live_mtp_pos = 0u;
            kv.sp = sps[si];
            kv.rng = XorShift64(seeds[si]);
            if (kv.sp.temperature > 1e-6f) all_greedy = false;
            if (use_pld_) kv.pld.ingest(ptrs[si], lens[si]);
            row_off[si] = B_tot;
            n_tok[si] = lens[si];
            B_tot += lens[si];
        }
        if (any_new_slot) mm_residency_commit(ctx_);
        zero_slots_gpu(sids, n_slots, /*chain_async=*/true);

        int32_t* id_dst = (int32_t*)s_ids_.cpu_ptr;
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[sids[si]];
            std::memcpy(id_dst + row_off[si], ptrs[si], n_tok[si] * sizeof(int32_t));
            if (w_.ple.loaded) {
                w_.ple.lookup_batch(ptrs[si], n_tok[si], kv.ple.prev_ids,
                                    (uint16_t*)s_ple_emb_.cpu_ptr + (size_t)row_off[si] * Qwen38Config::H,
                                    kv.ple.prev_ids);
            }
        }
        id_dst[B_tot] = 0; // Guard for zero-copy shifted MTP cold prime (s_ids_ + 1)

        uint32_t start_pos[MAX_SLOTS];
        for (uint32_t si = 0; si < n_slots; ++si) start_pos[si] = 0u;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_embed(s_ids_.gpu_addr, s_hc_.gpu_addr, B_tot, 4u);
        mm_enc_barrier(ctx_);

        int pending_inject_mode = 0;
        for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
            if (i == Qwen38Config::PLE_LAYER_IDX && w_.ple.loaded) {
                if (pending_inject_mode == 1) { encode_hc_inject(B_tot); pending_inject_mode = 0; }
                encode_q8_linear(s_ple_emb_.gpu_addr, w_.ple.key_proj,   s_hc_norm_.gpu_addr, B_tot, Qwen38Config::HC_H, Qwen38Config::H, 0u);
                encode_q8_linear(s_ple_emb_.gpu_addr, w_.ple.value_proj, s_x_.gpu_addr,       B_tot, Qwen38Config::H,    Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                uint64_t pa = mm_push_constants(ctx_, &B_tot, sizeof(B_tot));
                mm_enc_set_pipeline(ctx_, p_ple_gate_);
                mm_argtable_set_addr(at_, 0, s_hc_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_x_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_hc_.gpu_addr);
                mm_argtable_set_addr(at_, 3, w_.ple.norm_key.gpu_addr);
                mm_argtable_set_addr(at_, 4, w_.ple.norm_query.gpu_addr);
                mm_argtable_set_addr(at_, 5, w_.ple.norm_conv.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_hc_up_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_gdn_conv_.gpu_addr);
                mm_argtable_set_addr(at_, 8, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 4, B_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_ple_conv_);
                for (uint32_t si = 0; si < n_slots; ++si) {
                    KVCacheSlot& kv = slots_[sids[si]];
                    uint64_t roff = (uint64_t)row_off[si] * Qwen38Config::HC_H * 2ull;
                    PleConvParams cp{n_tok[si], Qwen38Config::HC_H, (uint32_t)kv.ple.cur, PleLayerState::RING_SLOTS, 0u, 0u};
                    uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
                    mm_argtable_set_addr(at_, 0, s_hc_up_.gpu_addr + roff);
                    mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + roff);
                    mm_argtable_set_addr(at_, 2, w_.ple.conv1d.gpu_addr);
                    mm_argtable_set_addr(at_, 3, kv.ple.conv_ring.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_hc_.gpu_addr + roff);
                    mm_argtable_set_addr(at_, 5, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::HC_H / 64u, 1, 1, 64, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
            const auto& L = w_.layers[i];
            encode_hc_read(L.attn_hc, B_tot, true, 0, pending_inject_mode);
            if (!L.is_full) {
                encode_q8_linear(s_x_.gpu_addr, L.gdn.in_proj_fused, s_attn_fused_.gpu_addr, B_tot, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_gdn_slots_batched(i, sids, row_off, n_tok, n_slots, false);
                mm_enc_barrier(ctx_);
                GdnNormParams np{B_tot, Qwen38Config::GDN_NV, Qwen38Config::GDN_DV, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM, Qwen38Config::RMS_EPS};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, gdn_norm_v4_ ? p_gdn_norm_v4_ : p_gdn_norm_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.gdn.norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gdn_norm_v4_ ? (Qwen38Config::GDN_NV / 4u) : Qwen38Config::GDN_NV, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, L.gdn.out_proj, s_blk_out_.gpu_addr, B_tot, Qwen38Config::H, Qwen38Config::GDN_V_DIM, 0u);
                mm_enc_barrier(ctx_);
            } else {
                encode_q8_linear(s_x_.gpu_addr, L.qsa.qkv_idx_fused, s_attn_fused_.gpu_addr, B_tot, Qwen38Config::QSA_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_qsa_slots_batched(L.qsa, (uint32_t)L.qsa_idx, false, sids, start_pos, row_off, n_tok, n_slots);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, L.qsa.o_proj, s_blk_out_.gpu_addr, B_tot, Qwen38Config::H, Qwen38Config::QSA_OUT_DIM, 0u);
                mm_enc_barrier(ctx_);
            }
            encode_hc_read(L.mlp_hc, B_tot, true, 0, 1);
            bool is_last_layer = (i == Qwen38Config::NUM_LAYERS - 1u);
            bool next_can_fuse_moe = (B_tot >= 2u && ((moe_2b_ && B_tot >= moe_2b_min_b_ && B_tot <= 256u) || (B_tot < moe_nax_min_b_ && (B_tot <= 64u || prefill_fuse_moe_)))) && !(i == 0u && w_.ple.loaded) && !is_last_layer;
            bool next_can_fuse_f32 = (B_tot >= 256u && B_tot >= moe_nax_min_b_ && moe_atomic_f32_ && !next_can_fuse_moe) && !(i == 0u && w_.ple.loaded) && !is_last_layer;
            encode_moe(L.moe, B_tot, next_can_fuse_moe, next_can_fuse_f32);
            pending_inject_mode = next_can_fuse_moe ? 2 : (next_can_fuse_f32 ? 3 : 1);
        }
        if (pending_inject_mode == 1) encode_hc_inject(B_tot);

        // Gather ONLY the last token's 4-stream HC per slot into s_mtp_hc_[0..n_slots-1] -> n_slots LM head (not B_tot!)
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        for (uint32_t si = 0; si < n_slots; ++si) {
            size_t src_off = s_hc_.offset + (size_t)(row_off[si] + n_tok[si] - 1u) * hc_bytes;
            size_t dst_off = s_mtp_hc_.offset + (size_t)si * hc_bytes;
            mm_enc_copy_buf(ctx_, s_hc_.buf, src_off, s_mtp_hc_.buf, dst_off, hc_bytes);
        }
        mm_enc_barrier(ctx_);
        encode_hc_read(w_.final_hc, n_slots, false, s_mtp_hc_.gpu_addr, 0);
        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, n_slots, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        mm_enc_barrier(ctx_);
        if (all_greedy) {
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, n_slots);
        } else {
            float max_delta = 18.0f;
            for (uint32_t si = 0; si < n_slots; ++si) {
                const auto& sp = slots_[sids[si]].sp;
                float log_mp = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
                float d = std::min(18.0f, -log_mp) * std::max(0.05f, sp.temperature);
                if (si == 0 || d > max_delta) max_delta = d;
            }
            encode_cand_filter(s_logits_.gpu_addr, n_slots, Qwen38Config::VOCAB_SIZE, 0u, max_delta);
            ArgmaxParams ap{n_slots, Qwen38Config::VOCAB_SIZE, 256u, 0u};
            uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx_, p_argmax2_);
            mm_argtable_set_addr(at_, 0, s_arg_val_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_arg_idx_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_arg_out_.gpu_addr);
            mm_argtable_set_addr(at_, 3, apa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, n_slots, 1, 1, 256, 1, 1);
        }

        if (w_.mtp.loaded) {
            // Move 37 R9: Zero-Copy Batched Multi-Slot MTP Cold Prime (zero blit copies, 1x weight load, 1x 3D ragged KV write!)
            uint32_t m_off[MAX_SLOTS], m_cnt[MAX_SLOTS], m_sp[MAX_SLOTS];
            bool any_m = false;
            for (uint32_t si = 0; si < n_slots; ++si) {
                m_off[si] = row_off[si];
                m_cnt[si] = (n_tok[si] >= 2u) ? (n_tok[si] - 1u) : 0u;
                m_sp[si]  = 0u;
                if (m_cnt[si] > 0u) any_m = true;
            }
            if (any_m) {
                mm_enc_barrier(ctx_);
                encode_mtp_kv_prefill_batched(sids, m_off, m_cnt, m_sp, n_slots, B_tot,
                                              s_hc_.gpu_addr, s_ids_.gpu_addr + sizeof(int32_t));
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* arg = (const int32_t*)s_arg_out_.cpu_ptr;
        if (!all_greedy && n_slots >= 12u) {
            const uint32_t nt = std::min<uint32_t>(8u, n_slots);
            std::thread ths[8];
            for (uint32_t t = 0; t < nt; ++t) {
                uint32_t i0 = (t * n_slots) / nt;
                uint32_t i1 = ((t + 1u) * n_slots) / nt;
                ths[t] = std::thread([&, i0, i1]() {
                    SparseDist p_dist;
                    std::vector<std::pair<float, int32_t>> lscratch;
                    for (uint32_t si = i0; si < i1; ++si) {
                        KVCacheSlot& kv = slots_[sids[si]];
                        if (w_.mtp.loaded) {
                            std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(row_off[si] + n_tok[si] - 1u) * hc_bytes, hc_bytes);
                            if (n_tok[si] >= 2u) kv.mtp_pos = n_tok[si] - 1u;
                        }
                        kv.seq_len = n_tok[si];
                        int32_t tok;
                        if (kv.sp.temperature <= 1e-6f) {
                            tok = arg[si];
                        } else {
                            build_dist_from_gpu_cands_mt(si, kv.sp, p_dist, lscratch);
                            tok = p_dist.sample(kv.rng);
                        }
                        first_toks[si] = tok;
                        if (use_pld_) kv.pld.push(tok);
                    }
                });
            }
            for (uint32_t t = 0; t < nt; ++t) ths[t].join();
        } else {
            SparseDist p_dist;
            for (uint32_t si = 0; si < n_slots; ++si) {
                KVCacheSlot& kv = slots_[sids[si]];
                if (w_.mtp.loaded) {
                    std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(row_off[si] + n_tok[si] - 1u) * hc_bytes, hc_bytes);
                    if (n_tok[si] >= 2u) kv.mtp_pos = n_tok[si] - 1u;
                }
                kv.seq_len = n_tok[si];
                int32_t tok;
                if (kv.sp.temperature <= 1e-6f) {
                    tok = arg[si];
                } else {
                    build_dist_from_gpu_cands(si, kv.sp, p_dist);
                    tok = p_dist.sample(kv.rng);
                }
                first_toks[si] = tok;
                if (use_pld_) kv.pld.push(tok);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        stats_.last_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.last_prefill_tokens = B_tot;
        stats_.last_cached_tokens = 0u;
        stats_.total_tokens += n_slots;
    }

    // Pure AR 1-token decode step (for exact parity check & mtp_depth=0)
    int32_t step_ar_slot(int slot_id, int32_t token_id) {
        flush_deferred_mtp_prefill();
        KVCacheSlot& kv = slots_[slot_id];
        if ((uint32_t)slot_id < LONG_SLOTS && kv.seq_len + 4u >= kv.max_ctx && kv.max_ctx < max_ctx_) {
            ensure_slot_capacity(slot_id, std::min(max_ctx_, kv.seq_len + 4096u), true);
        }
        if (kv.seq_len >= kv.max_ctx) return Qwen38Config::EOS_IM_END;
        int32_t ids[1] = {token_id};
        forward_single_slot(kv, ids, 1u, false, true);
        if (kv.has_tail_grp_pos3d && kv.seq_len >= (kv.tail_grp_idx + 1u) * 4u) kv.has_tail_grp_pos3d = false;
        int32_t nxt = sample_logits_one((const float*)s_logits_.cpu_ptr, kv.sp, kv.rng);
        if (use_pld_) kv.pld.push(nxt);
        stats_.total_steps += 1;
        stats_.total_tokens += 1;
        return nxt;
    }

    // Lossless Speculative Decode Step (c1): Move 37 Adaptive Depth (d=1..5) + Bit-Exact 2-Branch Tree Verify + Zero-Cost PLD!
    // Exact greedy for T==0, Leviathan/Chen mathematically lossless rejection sampling for T>0!
    int step_c1_spec(int slot_id, int32_t anchor_tok, int32_t* out_toks, int max_out) {
        flush_deferred_mtp_prefill();
        KVCacheSlot& kv = slots_[slot_id];
        if (max_out <= 0) return 0;
        if ((uint32_t)slot_id < LONG_SLOTS && kv.seq_len + 16u >= kv.max_ctx && kv.max_ctx < max_ctx_) {
            ensure_slot_capacity(slot_id, std::min(max_ctx_, kv.seq_len + 4096u), true);
        }
        if (kv.seq_len >= kv.max_ctx) return 0;
        max_out = std::min(max_out, (int)(kv.max_ctx - kv.seq_len));
        const bool is_greedy = (kv.sp.temperature <= 1e-6f);

        // 1. Try Zero-Cost Prompt Lookup Draft (PLD) first when greedy & prompt repeats verbatim!
        // Move 37 R9: Longest-Suffix-Match (16->12->8->6-Gram) Escalating K=5->15->31->63->127 PLD (0 MB extra RAM, exact rollback+replay!)
        int32_t drafts[128];
        int n_draft = 0;
        bool used_pld = false;
        if (use_pld_ && is_greedy && max_out > 1 && mtp_depth_ > 0) {
            const int st = kv.pld.streak();
            // Move 37 R9: Edit-Boundary >= 10-Gram Cooldown-Bypass + Escalating K=15->31->63->127!
            int target_pd = (st >= 4) ? 127 : (st == 3) ? 63 : (st == 2) ? 31 : 15;
            int pd = std::min(target_pd, max_out - 1);
            if (kv.seq_len + (uint32_t)pd + 2u >= kv.max_ctx) {
                pd = std::max(0, std::min(pd, (int)kv.max_ctx - (int)kv.seq_len - 2));
            }
            int mlen = 0;
            n_draft = (pd >= 2) ? kv.pld.try_draft_with_len(anchor_tok, pd, drafts, mlen) : 0;
            const bool can_esc = ((st >= 1 || mlen >= 10) && pd >= 12);
            if (st == 0 && mlen < 10 && n_draft > 5) n_draft = 5;
            if (n_draft >= 12 && can_esc) {
                // Escalated B = n_draft + 1 (up to 128 tokens in ONE GPU pass!) with exact 0.11ms GDN/PLE rollback guard!
                commit_pending_prefix_snap();
                if (w_.mtp.loaded && kv.mtp_pend_cnt > 0u) {
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                    kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
                    kv.mtp_pend_cnt = 0u;
                }
                const uint32_t orig_seq = kv.seq_len;
                const int32_t orig_prev[2] = {kv.ple.prev_ids[0], kv.ple.prev_ids[1]};
                // Snapshot current PLE + 36 GDN states into s_snap_* (0.11 ms GPU DMA chained via MTL4 waitForEvent!)
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                mm_enc_copy_buf(ctx_, kv.ple.conv_ring.buf, kv.ple.conv_ring.offset + (size_t)kv.ple.cur * PleLayerState::CONV_ONE,
                                s_snap_ple_conv_.buf, s_snap_ple_conv_.offset, PleLayerState::CONV_ONE);
                for (uint32_t gi = 0u; gi < Qwen38Config::NUM_GDN_LAYERS; ++gi) {
                    int c = kv.gdn[gi].cur;
                    mm_enc_copy_buf(ctx_, kv.gdn[gi].conv_ring.buf,  kv.gdn[gi].conv_ring.offset  + (size_t)c * GdnLayerState::CONV_ONE,
                                    s_snap_gdn_conv_.buf,  s_snap_gdn_conv_.offset  + (size_t)gi * GdnLayerState::CONV_ONE,  GdnLayerState::CONV_ONE);
                    mm_enc_copy_buf(ctx_, kv.gdn[gi].state_ring.buf, kv.gdn[gi].state_ring.offset + (size_t)c * GdnLayerState::STATE_ONE,
                                    s_snap_gdn_state_.buf, s_snap_gdn_state_.offset + (size_t)gi * GdnLayerState::STATE_ONE, GdnLayerState::STATE_ONE);
                }
                mm_enc_end(ctx_);
                { uint64_t ev = mm_cmd_submit_signal(ctx_); mm_cmd_wait_event(ctx_, ev); }

                const uint32_t S_esc = (uint32_t)(n_draft + 1);
                int32_t seq_esc[128];
                seq_esc[0] = anchor_tok;
                for (int i = 0; i < n_draft; ++i) seq_esc[i + 1] = drafts[i];
                forward_single_slot(kv, seq_esc, S_esc, false /*do_snap*/, false);

                const int32_t* arg_all = (const int32_t*)s_arg_out_.cpu_ptr;
                int n_em = 0, n_acc = 0;
                for (int i = 0; i < n_draft; ++i) {
                    int32_t t_tok = arg_all[i];
                    out_toks[n_em++] = t_tok;
                    if (t_tok == drafts[i]) n_acc++;
                    else break;
                }
                if (n_acc == n_draft && n_em < max_out) {
                    out_toks[n_em++] = arg_all[n_draft];
                }
                if (n_acc < n_draft) {
                    // Exact Rollback + Replay of `keep_m = n_acc + 1` accepted tokens (100% bit-exact greedy parity!)
                    kv.seq_len = orig_seq;
                    kv.ple.prev_ids[0] = orig_prev[0];
                    kv.ple.prev_ids[1] = orig_prev[1];
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    mm_enc_copy_buf(ctx_, s_snap_ple_conv_.buf, s_snap_ple_conv_.offset,
                                    kv.ple.conv_ring.buf, kv.ple.conv_ring.offset + (size_t)kv.ple.cur * PleLayerState::CONV_ONE, PleLayerState::CONV_ONE);
                    for (uint32_t gi = 0u; gi < Qwen38Config::NUM_GDN_LAYERS; ++gi) {
                        int c = kv.gdn[gi].cur;
                        mm_enc_copy_buf(ctx_, s_snap_gdn_conv_.buf,  s_snap_gdn_conv_.offset  + (size_t)gi * GdnLayerState::CONV_ONE,
                                        kv.gdn[gi].conv_ring.buf,  kv.gdn[gi].conv_ring.offset  + (size_t)c * GdnLayerState::CONV_ONE,  GdnLayerState::CONV_ONE);
                        mm_enc_copy_buf(ctx_, s_snap_gdn_state_.buf, s_snap_gdn_state_.offset + (size_t)gi * GdnLayerState::STATE_ONE,
                                        kv.gdn[gi].state_ring.buf, kv.gdn[gi].state_ring.offset + (size_t)c * GdnLayerState::STATE_ONE, GdnLayerState::STATE_ONE);
                    }
                    mm_enc_end(ctx_);
                    { uint64_t ev = mm_cmd_submit_signal(ctx_); mm_cmd_wait_event(ctx_, ev); }
                    forward_single_slot(kv, seq_esc, (uint32_t)(n_acc + 1), false /*do_snap*/, false);
                }
                // Queue or flush MTP pending hidden states cleanly (zero extra KV RAM for keep_m > 16!)
                if (w_.mtp.loaded) {
                    const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
                    const int keep_m = n_acc + 1;
                    if (keep_m > 16) {
                        std::memcpy(s_ids_.cpu_ptr, seq_esc + 1, (size_t)(keep_m - 1) * sizeof(int32_t));
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        encode_mtp_kv_prefill(kv, s_hc_.gpu_addr, s_ids_.gpu_addr, orig_seq, (uint32_t)(keep_m - 1));
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        kv.mtp_pos = orig_seq + (uint32_t)(keep_m - 1);
                        kv.mtp_pend_cnt = 0u;
                    } else {
                        for (int i = 1; i < keep_m; ++i) {
                            if (kv.mtp_pend_cnt < 16u) {
                                if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = orig_seq + (uint32_t)(i - 1);
                                std::memcpy((uint8_t*)kv.mtp_pend_hc.cpu_ptr + (size_t)kv.mtp_pend_cnt * hc_bytes,
                                            (uint8_t*)s_hc_.cpu_ptr + (size_t)(i - 1) * hc_bytes, hc_bytes);
                                ((int32_t*)kv.mtp_pend_id.cpu_ptr)[kv.mtp_pend_cnt] = seq_esc[i];
                                kv.mtp_pend_cnt++;
                            }
                        }
                    }
                }
                kv.pld.on_result(n_draft, n_acc);
                for (int i = 0; i < n_em; ++i) kv.pld.push(out_toks[i]);
                stats_.pld_proposed += (uint64_t)n_draft;
                stats_.pld_accepted += (uint64_t)n_acc;
                stats_.total_steps += 1;
                stats_.total_tokens += (uint64_t)n_em;
                return n_em;
            }
            const int max_ring_pld = std::min(5, std::max(1, (int)kv.ring_slots - 2));
            if (n_draft > max_ring_pld) n_draft = max_ring_pld;
            if (n_draft >= 2) {
                used_pld = true;
            } else {
                n_draft = 0;
            }
        }

        // 2. Move 37 Greedy Adaptive Depth + Bit-Exact 2-Branch Speculative Tree ([anchor, a1, a2 | b1, b2], B=5)!
        bool used_tree = false;
        int32_t tree_b1 = 0, tree_b2 = 0;
        std::vector<SparseDist> draft_dists;
        const int max_ring_d = std::min(5, std::max(1, (int)kv.ring_slots - 2));
        const int room_d = std::max(0, (int)kv.max_ctx - (int)kv.seq_len - 1);
        const int want_d = std::min(std::min(mtp_depth_, room_d), std::min(max_ring_d, max_out - 1));

        if (!used_pld && w_.mtp.loaded && want_d > 0) {
            if (is_greedy && use_adaptive_tree_ && mtp_depth_ >= 2 && max_out >= 3) {
                bool can_tree = (kv.ring_slots >= 6u) && ((kv.seq_len < 2048u) || (((kv.seq_len + 1u) / 4u) == ((kv.seq_len + 3u) / 4u)));
                can_tree = can_tree && (kv.seq_len + 6u < kv.max_ctx);
                Top2Out t0 = run_mtp_step0_top2(kv, anchor_tok);
                if (can_tree && t0.p1 < 0.72f && t0.p2 >= 0.12f) {
                    int32_t next2[2];
                    run_mtp_tree_step1(kv, t0.id1, t0.id2, next2);
                    drafts[0] = t0.id1;
                    drafts[1] = next2[0];
                    tree_b1   = t0.id2;
                    tree_b2   = next2[1];
                    n_draft   = 2;
                    used_tree = true;
                } else {
                    int target_d = want_d;
                    if (t0.p1 >= 0.94f && max_out >= 5 && kv.seq_len + 6u < kv.max_ctx) {
                        target_d = std::min(std::max(want_d, 4), std::min(max_ring_d, max_out - 1));
                    } else if (t0.p1 < 0.35f) {
                        target_d = std::min(want_d, 1);
                    } else if (t0.p1 < 0.55f) {
                        target_d = std::min(want_d, 2);
                    }
                    drafts[0] = t0.id1;
                    if (target_d > 1) {
                        run_mtp_draft_c1_cont(kv, t0.id1, target_d - 1, drafts + 1);
                    }
                    n_draft = target_d;
                }
            } else if (!is_greedy && use_adaptive_tree_ && mtp_depth_ >= 2 && max_out >= 3) {
                int max_d = std::min(std::max(want_d, 4), std::min(max_ring_d, max_out - 1));
                draft_dists.resize((size_t)max_d);
                n_draft = run_mtp_draft_c1_adaptive_stoch(kv, anchor_tok, max_d, drafts, draft_dists.data());
            } else {
                if (!is_greedy) draft_dists.resize((size_t)want_d);
                n_draft = run_mtp_draft_c1(kv, anchor_tok, want_d, drafts, is_greedy ? nullptr : draft_dists.data());
            }
        }

        if (n_draft == 0) {
            out_toks[0] = step_ar_slot(slot_id, anchor_tok);
            return 1;
        }

        // 3. Target Verify with Zero-Replay Ring Snapshots (linear B=n_draft+1 OR 2-Branch Tree B=5)!
        const uint32_t S = used_tree ? 5u : (uint32_t)(n_draft + 1);
        int32_t seq[6];
        seq[0] = anchor_tok;
        if (used_tree) {
            seq[1] = drafts[0]; // a1
            seq[2] = drafts[1]; // a2
            seq[3] = tree_b1;   // b1
            seq[4] = tree_b2;   // b2
        } else {
            for (int i = 0; i < n_draft; ++i) seq[i + 1] = drafts[i];
        }

        const uint32_t tree_br0 = used_tree ? 3u : 0u;
        const uint32_t tree_fork = used_tree ? kv.seq_len : 0xFFFFFFFFu;
        forward_single_slot(kv, seq, S, true /*do_snap*/, true /*save_all_mtp_hc*/, tree_br0, tree_fork);

        const int32_t* arg_all = (const int32_t*)s_arg_out_.cpu_ptr;
        int n_emitted = 0;
        int n_acc = 0;
        bool br1_won = false;

        if (used_tree) {
            int32_t t0 = arg_all[0];
            if (t0 == seq[1]) {
                out_toks[n_emitted++] = t0;
                n_acc = 1;
                int32_t t1 = arg_all[1];
                if (t1 == seq[2]) {
                    out_toks[n_emitted++] = t1;
                    n_acc = 2;
                    if (n_emitted < max_out) out_toks[n_emitted++] = arg_all[2];
                } else if (n_emitted < max_out) {
                    out_toks[n_emitted++] = t1;
                }
            } else if (t0 == seq[3]) {
                br1_won = true;
                out_toks[n_emitted++] = t0;
                n_acc = 1;
                int32_t t1 = arg_all[3];
                if (t1 == seq[4]) {
                    out_toks[n_emitted++] = t1;
                    n_acc = 2;
                    if (n_emitted < max_out) out_toks[n_emitted++] = arg_all[4];
                } else if (n_emitted < max_out) {
                    out_toks[n_emitted++] = t1;
                }
            } else {
                out_toks[n_emitted++] = t0;
                n_acc = 0;
            }
        } else if (is_greedy) {
            for (int i = 0; i < n_draft; ++i) {
                int32_t t_tok = arg_all[i];
                if (t_tok == drafts[i]) {
                    out_toks[n_emitted++] = t_tok;
                    n_acc++;
                } else {
                    out_toks[n_emitted++] = t_tok;
                    break;
                }
            }
            if (n_acc == n_draft && n_emitted < max_out) {
                out_toks[n_emitted++] = arg_all[n_draft];
            }
        } else {
            SparseDist p_dist;
            bool rejected = false;
            for (int i = 0; i < n_draft; ++i) {
                build_dist_from_gpu_cands((uint32_t)i, kv.sp, p_dist);
                int32_t d = drafts[i];
                float p_d = p_dist.prob_of(d);
                float q_d = draft_dists[i].prob_of(d);
                float acc_p = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : 0.0f;
                if (kv.rng.next_f32() < acc_p) {
                    out_toks[n_emitted++] = d;
                    n_acc++;
                } else {
                    out_toks[n_emitted++] = sample_residual(p_dist, draft_dists[i], kv.rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected && n_emitted < max_out) {
                build_dist_from_gpu_cands((uint32_t)n_draft, kv.sp, p_dist);
                out_toks[n_emitted++] = p_dist.sample(kv.rng);
            }
        }

        // 4. O(1) Zero-Replay Commit of `keep_m = n_acc + 1` tokens (exact for BOTH Branch 0 & Branch 1)!
        const uint32_t old_seq = kv.seq_len;
        const int keep_m = n_acc + 1;
        const int ring_delta = br1_won ? (3 + n_acc) : keep_m;
        const int last_hc_idx = br1_won ? (2 + n_acc) : (keep_m - 1);

        if (br1_won) {
            const size_t n_cp = (size_t)n_acc;
            const size_t kv_row = Qwen38Config::QSA_KV_DIM * 2ull;
            const size_t idx_row = Qwen38Config::IDX_HD * 2ull;
            for (uint32_t q = 0; q < Qwen38Config::NUM_QSA_LAYERS; ++q) {
                auto& qc = kv.qsa[q];
                std::memcpy((uint8_t*)qc.k_cache.cpu_ptr   + (size_t)(old_seq + 1u) * kv_row,
                            (uint8_t*)qc.k_cache.cpu_ptr   + (size_t)(old_seq + 3u) * kv_row,  n_cp * kv_row);
                std::memcpy((uint8_t*)qc.v_cache.cpu_ptr   + (size_t)(old_seq + 1u) * kv_row,
                            (uint8_t*)qc.v_cache.cpu_ptr   + (size_t)(old_seq + 3u) * kv_row,  n_cp * kv_row);
                std::memcpy((uint8_t*)qc.idx_k_raw.cpu_ptr + (size_t)(old_seq + 1u) * idx_row,
                            (uint8_t*)qc.idx_k_raw.cpu_ptr + (size_t)(old_seq + 3u) * idx_row, n_cp * idx_row);
            }
        }

        kv.seq_len += (uint32_t)keep_m;
        if (kv.has_tail_grp_pos3d && kv.seq_len >= (kv.tail_grp_idx + 1u) * 4u) kv.has_tail_grp_pos3d = false;
        kv.ple.cur = (kv.ple.cur + ring_delta) % PleLayerState::RING_SLOTS;
        {
            kv.ple.prev_ids[0] = kv.ple.prev_ids[1];
            kv.ple.prev_ids[1] = seq[0];
            for (int i = 1; i < keep_m; ++i) {
                int32_t tok_i = br1_won ? seq[2 + i] : seq[i];
                kv.ple.prev_ids[0] = kv.ple.prev_ids[1];
                kv.ple.prev_ids[1] = tok_i;
            }
        }
        for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
            kv.gdn[l].cur = (kv.gdn[l].cur + ring_delta) % (int)kv.ring_slots;
        }

        if (w_.mtp.loaded) {
            const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
            std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)last_hc_idx * hc_bytes, hc_bytes);
            if (!used_pld) {
                kv.mtp_pos = old_seq;
                for (int i = 1; i < keep_m; ++i) {
                    if (kv.mtp_pend_cnt < 16u) {
                        if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = old_seq + (uint32_t)(i - 1);
                        int hc_src = (br1_won && i >= 2) ? (2 + i - 1) : (i - 1);
                        int32_t id_src = br1_won ? seq[2 + i] : seq[i];
                        std::memcpy((uint8_t*)kv.mtp_pend_hc.cpu_ptr + (size_t)kv.mtp_pend_cnt * hc_bytes,
                                    (uint8_t*)s_hc_.cpu_ptr + (size_t)hc_src * hc_bytes, hc_bytes);
                        ((int32_t*)kv.mtp_pend_id.cpu_ptr)[kv.mtp_pend_cnt] = id_src;
                        kv.mtp_pend_cnt++;
                    }
                }
            } else {
                for (int i = 1; i < keep_m; ++i) {
                    if (kv.mtp_pend_cnt < 16u) {
                        if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = old_seq + (uint32_t)(i - 1);
                        std::memcpy((uint8_t*)kv.mtp_pend_hc.cpu_ptr + (size_t)kv.mtp_pend_cnt * hc_bytes,
                                    (uint8_t*)s_hc_.cpu_ptr + (size_t)(i - 1) * hc_bytes, hc_bytes);
                        ((int32_t*)kv.mtp_pend_id.cpu_ptr)[kv.mtp_pend_cnt] = seq[i];
                        kv.mtp_pend_cnt++;
                    }
                }
            }
        }

        if (use_pld_) {
            if (used_pld) kv.pld.on_result(n_draft, n_acc);
            for (int i = 0; i < n_emitted; ++i) kv.pld.push(out_toks[i]);
        }
        if (used_pld) { stats_.pld_proposed += (uint64_t)n_draft; stats_.pld_accepted += (uint64_t)n_acc; }
        else          { stats_.mtp_proposed += (uint64_t)(used_tree ? 2 : n_draft); stats_.mtp_accepted += (uint64_t)n_acc; }
        stats_.total_steps += 1;
        stats_.total_tokens += (uint64_t)n_emitted;
        return n_emitted;
    }

    // Batched AR decode step across `n_slots` concurrent streams (1 token/stream, 100% weight sharing!)
    void step_batch_ar(const BatchSlotReq* reqs, uint32_t n_slots, BatchSlotOut* outs) {
        flush_deferred_mtp_prefill();
        if (n_slots == 0u) return;
        flush_deferred_mtp_prefill();
        if (n_slots == 1u) {
            outs[0].tokens[0] = step_ar_slot(reqs[0].slot_id, reqs[0].anchor_tok);
            outs[0].n_emitted = 1;
            return;
        }
        int32_t ids[MAX_SLOTS];
        int sids[MAX_SLOTS];
        for (uint32_t i = 0; i < n_slots; ++i) {
            sids[i] = reqs[i].slot_id;
            ids[i] = reqs[i].anchor_tok;
            KVCacheSlot& kv = slots_[sids[i]];
            if ((uint32_t)sids[i] < LONG_SLOTS && kv.seq_len + 4u >= kv.max_ctx && kv.max_ctx < max_ctx_) {
                ensure_slot_capacity(sids[i], std::min(max_ctx_, kv.seq_len + 4096u), true);
            }
        }
        forward_batch_slots(sids, ids, n_slots, 1u, false);

        const float* lg = (const float*)s_logits_.cpu_ptr;
        const int32_t* arg = (const int32_t*)s_arg_out_.cpu_ptr;
        SparseDist d;
        for (uint32_t i = 0; i < n_slots; ++i) {
            KVCacheSlot& kv = slots_[sids[i]];
            int32_t tok;
            if (kv.sp.temperature <= 1e-6f) {
                tok = arg[i];
            } else {
                build_filtered_dist(lg + (size_t)i * Qwen38Config::VOCAB_SIZE, Qwen38Config::VOCAB_SIZE, kv.sp, d, samp_scratch_);
                tok = d.sample(kv.rng);
            }
            outs[i].tokens[0] = tok;
            outs[i].n_emitted = 1;
            if (use_pld_) kv.pld.push(tok);
            if (w_.mtp.loaded) {
                const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
                std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)i * hc_bytes, hc_bytes);
            }
        }
        stats_.total_steps += 1;
        stats_.total_tokens += n_slots;
    }

    // Batched Concurrent K=1 or K=2 MTP Speculative Decode across `n_slots` streams (B = (K+1)*n_slots, 100% lossless!)
    void step_batch_k_mtp(const BatchSlotReq* reqs, uint32_t n_slots, int K_draft, BatchSlotOut* outs) {
        flush_deferred_mtp_prefill();
        if (n_slots == 0u) return;
        K_draft = std::clamp(K_draft, 0, 3);
        if (!w_.mtp.loaded || K_draft == 0) { step_batch_ar(reqs, n_slots, outs); return; }

        int sids[MAX_SLOTS];
        int32_t anchors[MAX_SLOTS];
        int32_t drafts[MAX_SLOTS * 3]; // [si * K_draft + k]
        bool all_greedy = true;
        for (uint32_t i = 0; i < n_slots; ++i) {
            sids[i] = reqs[i].slot_id;
            anchors[i] = reqs[i].anchor_tok;
            KVCacheSlot& kv = slots_[sids[i]];
            if ((uint32_t)sids[i] < LONG_SLOTS && kv.seq_len + 16u >= kv.max_ctx && kv.max_ctx < max_ctx_) {
                ensure_slot_capacity(sids[i], std::min(max_ctx_, kv.seq_len + 4096u), true);
            }
            K_draft = std::min(K_draft, std::max(0, (int)kv.max_ctx - (int)kv.seq_len - 1));
            if (kv.sp.temperature > 1e-6f) all_greedy = false;
        }
        if (K_draft == 0) { step_batch_ar(reqs, n_slots, outs); return; }

        // 1. Batched K-step MTP draft across ALL `n_slots` streams!
        std::vector<SparseDist> draft_dists;
        if (!all_greedy) draft_dists.resize((size_t)n_slots * (size_t)K_draft);
        run_mtp_draft_batch_k(sids, anchors, n_slots, K_draft, drafts, all_greedy ? nullptr : draft_dists.data());

        // 2. Batched Target Verify on `B = (K_draft + 1) * n_slots`!
        const uint32_t stride = (uint32_t)(K_draft + 1);
        int32_t ids[MAX_SLOTS * 4];
        for (uint32_t i = 0; i < n_slots; ++i) {
            ids[i * stride + 0u] = anchors[i];
            for (int k = 0; k < K_draft; ++k) ids[i * stride + (uint32_t)(k + 1)] = drafts[i * (uint32_t)K_draft + (uint32_t)k];
        }
        forward_batch_slots(sids, ids, n_slots, stride, true /*do_snap*/, all_greedy);

        // 3. Per-stream exact verify + O(1) Ring Snapshot commit!
        const int32_t* arg = (const int32_t*)s_arg_out_.cpu_ptr;
        SparseDist p_dist;

        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        for (uint32_t i = 0; i < n_slots; ++i) {
            KVCacheSlot& kv = slots_[sids[i]];
            int n_em = 0, n_acc = 0;
            if (kv.sp.temperature <= 1e-6f) {
                for (int k = 0; k < K_draft; ++k) {
                    int32_t tk = arg[i * stride + (uint32_t)k];
                    int32_t dk = drafts[i * (uint32_t)K_draft + (uint32_t)k];
                    outs[i].tokens[n_em++] = tk;
                    if (tk == dk) n_acc++;
                    else break;
                }
                if (n_acc == K_draft) outs[i].tokens[n_em++] = arg[i * stride + (uint32_t)K_draft];
            } else {
                bool rejected = false;
                for (int k = 0; k < K_draft; ++k) {
                    build_dist_from_gpu_cands(i * stride + (uint32_t)k, kv.sp, p_dist);
                    int32_t dk = drafts[i * (uint32_t)K_draft + (uint32_t)k];
                    const SparseDist& qd = draft_dists[i * (size_t)K_draft + (size_t)k];
                    float p_d = p_dist.prob_of(dk), q_d = qd.prob_of(dk);
                    float acc_p = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : 0.0f;
                    if (kv.rng.next_f32() < acc_p) {
                        outs[i].tokens[n_em++] = dk;
                        n_acc++;
                    } else {
                        outs[i].tokens[n_em++] = sample_residual(p_dist, qd, kv.rng);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    build_dist_from_gpu_cands(i * stride + (uint32_t)K_draft, kv.sp, p_dist);
                    outs[i].tokens[n_em++] = p_dist.sample(kv.rng);
                }
            }
            outs[i].n_emitted = n_em;

            const int keep_m = n_acc + 1;
            const uint32_t old_seq = kv.seq_len;
            kv.seq_len += (uint32_t)keep_m;
            if (kv.has_tail_grp_pos3d && kv.seq_len >= (kv.tail_grp_idx + 1u) * 4u) kv.has_tail_grp_pos3d = false;
            kv.ple.cur = (kv.ple.cur + keep_m) % PleLayerState::RING_SLOTS;
            for (int m = 0; m < keep_m; ++m) {
                kv.ple.prev_ids[0] = kv.ple.prev_ids[1];
                kv.ple.prev_ids[1] = ids[i * stride + (uint32_t)m];
            }
            for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
                kv.gdn[l].cur = (kv.gdn[l].cur + keep_m) % (int)kv.ring_slots;
            }
            std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(i * stride + (uint32_t)(keep_m - 1)) * hc_bytes, hc_bytes);
            kv.mtp_pos = old_seq;
            for (int m = 1; m < keep_m; ++m) {
                if (kv.mtp_pend_cnt < 16u) {
                    if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = old_seq + (uint32_t)(m - 1);
                    std::memcpy((uint8_t*)kv.mtp_pend_hc.cpu_ptr + (size_t)kv.mtp_pend_cnt * hc_bytes,
                                (uint8_t*)s_hc_.cpu_ptr + (size_t)(i * stride + (uint32_t)(m - 1)) * hc_bytes, hc_bytes);
                    ((int32_t*)kv.mtp_pend_id.cpu_ptr)[kv.mtp_pend_cnt] = ids[i * stride + (uint32_t)m];
                    kv.mtp_pend_cnt++;
                }
            }
            if (use_pld_) { for (int j = 0; j < n_em; ++j) kv.pld.push(outs[i].tokens[j]); }
            stats_.mtp_proposed += (uint64_t)K_draft;
            stats_.mtp_accepted += (uint64_t)n_acc;
            stats_.total_tokens += (uint64_t)n_em;
        }
        stats_.total_steps += 1;
    }

    void step_batch_k1_mtp(const BatchSlotReq* reqs, uint32_t n_slots, BatchSlotOut* outs) {
        step_batch_k_mtp(reqs, n_slots, batch_mtp_k_, outs);
    }

    // Move 37 R5: Heterogeneous Per-Stream Marginal-Gain Bayes Packing (`hetero_batch_=true`) + Ragged R* Batched MTP!
    // Drafts up to `max_k` steps per stream (with exact GPU Top2 softmax p1 for greedy, or exact SparseDist p for T>0),
    // ranks all (stream, depth) candidates by calibrated marginal gain `prod_{j<=k} cal[i]*p[i][j]`, and greedily packs
    // `k_slot[i] in 0..max_k` maximizing `E[emitted] / (T_draft + T_ver(B_tot))`! 100% lossless greedy & Leviathan-Chen T>0!
    void step_batch_ragged_mtp(const BatchSlotReq* reqs, uint32_t n_slots, int max_k, BatchSlotOut* outs) {
        flush_deferred_mtp_prefill();
        if (n_slots == 0u) return;
        max_k = std::clamp(max_k, 0, 3);
        if (!w_.mtp.loaded || max_k == 0 || (ar_bypass_min_c_ > 0 && (int)n_slots >= ar_bypass_min_c_)) {
            step_batch_ar(reqs, n_slots, outs);
            return;
        }

        int sids[MAX_SLOTS];
        int32_t anchors[MAX_SLOTS];
        int k_cap[MAX_SLOTS];
        bool all_greedy = true;
        bool explicit_k = false;
        int hi_cap = 0;

        for (uint32_t i = 0; i < n_slots; ++i) {
            sids[i] = reqs[i].slot_id;
            anchors[i] = reqs[i].anchor_tok;
            KVCacheSlot& kv = slots_[sids[i]];
            if ((uint32_t)sids[i] < LONG_SLOTS && kv.seq_len + 16u >= kv.max_ctx && kv.max_ctx < max_ctx_) {
                ensure_slot_capacity(sids[i], std::min(max_ctx_, kv.seq_len + 4096u), true);
            }
            if (kv.sp.temperature > 1e-6f) all_greedy = false;
            int ki = max_k;
            if (reqs[i].k_draft >= 0) {
                ki = std::clamp(reqs[i].k_draft, 0, max_k);
                explicit_k = true;
            }
            if (reqs[i].rem_tokens > 0) ki = std::min(ki, std::max(0, reqs[i].rem_tokens - 1));
            ki = std::min(ki, std::max(0, (int)kv.max_ctx - (int)kv.seq_len - 1));
            k_cap[i] = ki;
            if (ki > hi_cap) hi_cap = ki;
        }
        if (hi_cap == 0) { step_batch_ar(reqs, n_slots, outs); return; }

        int k_slot[MAX_SLOTS];
        uint32_t n_tok[MAX_SLOTS], row_off[MAX_SLOTS];
        uint32_t B_tot = 0u;
        int hi_k = hi_cap;
        int32_t drafts[MAX_SLOTS * 3];
        float   draft_p[MAX_SLOTS * 3];
        std::vector<SparseDist> draft_dists;

        if (!hetero_batch_ || explicit_k) {
            // Classic EMA / explicit k_draft mode (used for Uniform vs Hetero A/B and exact logit parity test!)
            bool uniform = true;
            hi_k = 0;
            for (uint32_t i = 0; i < n_slots; ++i) {
                KVCacheSlot& kv = slots_[sids[i]];
                int ki = k_cap[i];
                if (!explicit_k) {
                    if (kv.accept_ema >= 0.42f)      ki = std::min(ki, max_k);
                    else if (kv.accept_ema >= 0.22f) ki = std::min(ki, 2);
                    else                             ki = std::min(ki, 1);
                }
                k_slot[i] = ki;
                n_tok[i] = (uint32_t)(ki + 1);
                row_off[i] = B_tot;
                B_tot += n_tok[i];
                if (ki > hi_k) hi_k = ki;
                if (i > 0u && ki != k_slot[0]) uniform = false;
            }
            if (hi_k == 0) { step_batch_ar(reqs, n_slots, outs); return; }
            if (uniform && B_tot <= 256u) {
                step_batch_k_mtp(reqs, n_slots, k_slot[0], outs);
                for (uint32_t i = 0; i < n_slots; ++i) {
                    KVCacheSlot& kv = slots_[sids[i]];
                    int n_acc = std::max(0, outs[i].n_emitted - 1);
                    kv.accept_ema = 0.80f * kv.accept_ema + 0.20f * ((float)n_acc / (float)std::max(1, k_slot[i]));
                }
                return;
            }
            if (!all_greedy) draft_dists.resize((size_t)n_slots * (size_t)hi_k);
            run_mtp_draft_batch_k(sids, anchors, n_slots, hi_k, drafts, all_greedy ? nullptr : draft_dists.data(), nullptr);
        } else {
            // Move 37 Heterogeneous Per-Stream Marginal-Gain Bayes Packing!
            // 1. Draft `hi_k` steps across all active streams (c16/c32/c64 cap hi_k saving draft cost!)
            if (n_slots >= 33u) {
                if (c64_hi_k_ == 0) { step_batch_ar(reqs, n_slots, outs); return; }
                hi_k = std::min(hi_k, c64_hi_k_);
                for (uint32_t i = 0; i < n_slots; ++i) k_cap[i] = std::min(k_cap[i], hi_k);
            } else if (n_slots >= 17u) {
                if (c32_hi_k_ == 0) { step_batch_ar(reqs, n_slots, outs); return; }
                hi_k = std::min(hi_k, c32_hi_k_);
                for (uint32_t i = 0; i < n_slots; ++i) k_cap[i] = std::min(k_cap[i], hi_k);
            } else if (n_slots >= 9u) {
                if (c16_hi_k_ == 0) { step_batch_ar(reqs, n_slots, outs); return; }
                hi_k = std::min(hi_k, c16_hi_k_);
                for (uint32_t i = 0; i < n_slots; ++i) k_cap[i] = std::min(k_cap[i], hi_k);
            }
            auto td0 = std::chrono::steady_clock::now();
            if (!all_greedy) draft_dists.resize((size_t)n_slots * (size_t)hi_k);
            run_mtp_draft_batch_k(sids, anchors, n_slots, hi_k, drafts, all_greedy ? nullptr : draft_dists.data(),
                                  all_greedy ? draft_p : nullptr);
            double td_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            t_draft_ms_ema_ = 0.85f * t_draft_ms_ema_ + 0.15f * (float)td_ms;

            // 2. Compute calibrated per-stream marginal survival gain `g[i][k] = prod_{j<=k} cal[i] * step_p[i][j]`
            float gain[MAX_SLOTS][3];
            for (uint32_t i = 0; i < n_slots; ++i) {
                KVCacheSlot& kv = slots_[sids[i]];
                float cal = std::clamp(kv.cal_ema, 0.30f, 1.35f);
                float surv = 1.0f;
                for (int k = 0; k < hi_k; ++k) {
                    float raw_p = 0.65f;
                    if (all_greedy) {
                        raw_p = draft_p[i * (uint32_t)hi_k + (uint32_t)k];
                    } else {
                        int32_t dk = drafts[i * (uint32_t)hi_k + (uint32_t)k];
                        float q_d = draft_dists[i * (size_t)hi_k + (size_t)k].prob_of(dk);
                        raw_p = std::min(0.95f, 0.30f + 0.70f * q_d);
                    }
                    float sp = std::clamp(cal * raw_p, 0.05f, 0.98f);
                    surv *= sp;
                    gain[i][k] = (k < k_cap[i]) ? surv : -1.0f;
                }
                k_slot[i] = 0;
            }

            // 3. Greedily pack highest marginal-gain draft tokens maximizing `E[emitted] / (T_draft + T_ver(reg, B_tot))`!
            const int reg = (n_slots <= 4u) ? 0 : (n_slots <= 8u) ? 1 : (n_slots <= 16u) ? 2 : (n_slots <= 32u) ? 3 : 4;
            auto est_ver_ms = [&](uint32_t B) -> float {
                // Smooth piecewise-linear interpolation over per-regime M5 Ultra verify latency anchors (B=8..256)
                static constexpr float X[9] = {8.0f, 16.0f, 24.0f, 32.0f, 48.0f, 64.0f, 96.0f, 128.0f, 256.0f};
                const float* Y = t_ver_ms_ema_[reg];
                float bf = (float)B;
                if (bf <= X[0]) return Y[0] * (0.75f + 0.25f * bf / X[0]);
                for (int j = 0; j < 8; ++j) {
                    if (bf <= X[j + 1]) {
                        float u = (bf - X[j]) / (X[j + 1] - X[j]);
                        return Y[j] * (1.0f - u) + Y[j + 1] * u;
                    }
                }
                return Y[8];
            };

            uint32_t cur_b = n_slots;
            float cur_e = (float)n_slots;
            float best_rate = cur_e / (t_draft_ms_ema_ + est_ver_ms(cur_b));
            uint32_t cap_b = (n_slots >= 33u) ? c64_max_b_ : (n_slots >= 17u) ? c32_max_b_ : ((n_slots >= 9u) ? c16_max_b_ : hetero_max_b_);
            uint32_t max_b = std::min(256u, std::max(n_slots, cap_b));

            while (cur_b < max_b) {
                int best_i = -1;
                float best_g = -1.0f;
                for (uint32_t i = 0; i < n_slots; ++i) {
                    int nxt_k = k_slot[i];
                    if (nxt_k < k_cap[i] && gain[i][nxt_k] > best_g) {
                        best_g = gain[i][nxt_k];
                        best_i = (int)i;
                    }
                }
                if (best_i < 0 || best_g <= 0.02f) break;
                float new_e = cur_e + best_g;
                float new_rate = new_e / (t_draft_ms_ema_ + est_ver_ms(cur_b + 1u));
                // Take any positive rate gain, or high-confidence depth-1 drafts whose stream experts are already hot in the wave!
                if (new_rate >= best_rate * 0.995f || (k_slot[best_i] == 0 && best_g >= 0.45f)) {
                    k_slot[best_i]++;
                    cur_b++;
                    cur_e = new_e;
                    if (new_rate > best_rate) best_rate = new_rate;
                } else {
                    break;
                }
            }

            B_tot = 0u;
            for (uint32_t i = 0; i < n_slots; ++i) {
                n_tok[i] = (uint32_t)(k_slot[i] + 1);
                row_off[i] = B_tot;
                B_tot += n_tok[i];
            }
        }

        // 2. Pack ragged B_tot = sum(k_i + 1) tokens into ONE target verify forward pass!
        int32_t ids[MAX_SLOTS * 4];
        for (uint32_t i = 0; i < n_slots; ++i) {
            ids[row_off[i] + 0u] = anchors[i];
            for (int k = 0; k < k_slot[i]; ++k) {
                ids[row_off[i] + (uint32_t)(k + 1)] = drafts[i * (uint32_t)hi_k + (uint32_t)k];
            }
        }
        auto tv0 = std::chrono::steady_clock::now();
        forward_batch_slots_ragged(sids, ids, n_slots, row_off, n_tok, B_tot, true /*do_snap*/, all_greedy);
        double tv_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        // Update live per-regime bucketed verify EMA (isolated across c<=4 / c5..8 / c9..16 / c17..32 / c33..64!)
        const int reg_u = (n_slots <= 4u) ? 0 : (n_slots <= 8u) ? 1 : (n_slots <= 16u) ? 2 : (n_slots <= 32u) ? 3 : 4;
        int bkt = (B_tot <= 10u) ? 0 : (B_tot <= 18u) ? 1 : (B_tot <= 26u) ? 2 : (B_tot <= 36u) ? 3
                : (B_tot <= 52u) ? 4 : (B_tot <= 72u) ? 5 : (B_tot <= 108u) ? 6 : (B_tot <= 160u) ? 7 : 8;
        if (tv_ms > 2.0 && tv_ms < t_ver_ms_ema_[reg_u][bkt] * 2.5) {
            t_ver_ms_ema_[reg_u][bkt] = 0.85f * t_ver_ms_ema_[reg_u][bkt] + 0.15f * (float)tv_ms;
        }

        // 3. Per-stream exact verify + O(1) Ring Snapshot commit + cold-spike-proof calibration EMA!
        // Move 37 R9: 8-Thread Parallel T>0 Leviathan-Chen Batch Verification for n_slots >= 12!
        const int32_t* arg = (const int32_t*)s_arg_out_.cpu_ptr;
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        uint64_t step_prop[MAX_SLOTS] = {}, step_acc[MAX_SLOTS] = {}, step_toks[MAX_SLOTS] = {};

        auto finish_slot_range = [&](uint32_t i0, uint32_t i1, std::vector<std::pair<float, int32_t>>& lscratch) {
            SparseDist p_dist;
            for (uint32_t i = i0; i < i1; ++i) {
                KVCacheSlot& kv = slots_[sids[i]];
                int ki = k_slot[i];
                uint32_t r0 = row_off[i];
                int n_em = 0, n_acc = 0;
                if (kv.sp.temperature <= 1e-6f) {
                    for (int k = 0; k < ki; ++k) {
                        int32_t tk = arg[r0 + (uint32_t)k];
                        int32_t dk = drafts[i * (uint32_t)hi_k + (uint32_t)k];
                        outs[i].tokens[n_em++] = tk;
                        if (tk == dk) n_acc++;
                        else break;
                    }
                    if (n_acc == ki) outs[i].tokens[n_em++] = arg[r0 + (uint32_t)ki];
                } else {
                    bool rejected = false;
                    for (int k = 0; k < ki; ++k) {
                        build_dist_from_gpu_cands_mt(r0 + (uint32_t)k, kv.sp, p_dist, lscratch);
                        int32_t dk = drafts[i * (uint32_t)hi_k + (uint32_t)k];
                        const SparseDist& qd = draft_dists[i * (size_t)hi_k + (size_t)k];
                        float p_d = p_dist.prob_of(dk), q_d = qd.prob_of(dk);
                        float acc_p = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : 0.0f;
                        if (kv.rng.next_f32() < acc_p) {
                            outs[i].tokens[n_em++] = dk;
                            n_acc++;
                        } else {
                            outs[i].tokens[n_em++] = sample_residual(p_dist, qd, kv.rng);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        build_dist_from_gpu_cands_mt(r0 + (uint32_t)ki, kv.sp, p_dist, lscratch);
                        outs[i].tokens[n_em++] = p_dist.sample(kv.rng);
                    }
                }
                outs[i].n_emitted = n_em;

                const int keep_m = n_acc + 1;
                const uint32_t old_seq = kv.seq_len;
                kv.seq_len += (uint32_t)keep_m;
                if (kv.has_tail_grp_pos3d && kv.seq_len >= (kv.tail_grp_idx + 1u) * 4u) kv.has_tail_grp_pos3d = false;
                kv.ple.cur = (kv.ple.cur + keep_m) % PleLayerState::RING_SLOTS;
                for (int m = 0; m < keep_m; ++m) {
                    kv.ple.prev_ids[0] = kv.ple.prev_ids[1];
                    kv.ple.prev_ids[1] = ids[r0 + (uint32_t)m];
                }
                for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
                    kv.gdn[l].cur = (kv.gdn[l].cur + keep_m) % (int)kv.ring_slots;
                }
                std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(r0 + (uint32_t)(keep_m - 1)) * hc_bytes, hc_bytes);
                kv.mtp_pos = old_seq;
                for (int m = 1; m < keep_m; ++m) {
                    if (kv.mtp_pend_cnt < 16u) {
                        if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = old_seq + (uint32_t)(m - 1);
                        std::memcpy((uint8_t*)kv.mtp_pend_hc.cpu_ptr + (size_t)kv.mtp_pend_cnt * hc_bytes,
                                    (uint8_t*)s_hc_.cpu_ptr + (size_t)(r0 + (uint32_t)(m - 1)) * hc_bytes, hc_bytes);
                        ((int32_t*)kv.mtp_pend_id.cpu_ptr)[kv.mtp_pend_cnt] = ids[r0 + (uint32_t)m];
                        kv.mtp_pend_cnt++;
                    }
                }
                if (ki > 0) {
                    float obs = (float)n_acc / (float)ki;
                    kv.accept_ema = 0.80f * kv.accept_ema + 0.20f * obs;
                    if (hetero_batch_ && !explicit_k) {
                        float pred_acc = 0.0f, surv = 1.0f;
                        for (int k = 0; k < ki; ++k) {
                            float rp = all_greedy ? draft_p[i * (uint32_t)hi_k + (uint32_t)k]
                                                  : std::min(0.95f, 0.30f + 0.70f * draft_dists[i * (size_t)hi_k + (size_t)k].prob_of(drafts[i * (uint32_t)hi_k + (uint32_t)k]));
                            surv *= std::clamp(rp, 0.05f, 0.98f);
                            pred_acc += surv;
                        }
                        float ratio = std::clamp((float)n_acc / std::max(0.25f, pred_acc), 0.30f, 1.35f);
                        kv.cal_ema = std::clamp(0.88f * kv.cal_ema + 0.12f * ratio, 0.30f, 1.35f);
                    }
                    step_prop[i] = (uint64_t)ki;
                    step_acc[i]  = (uint64_t)n_acc;
                }
                if (use_pld_) { for (int j = 0; j < n_em; ++j) kv.pld.push(outs[i].tokens[j]); }
                step_toks[i] = (uint64_t)n_em;
            }
        };

        if (!all_greedy && n_slots >= 12u) {
            const uint32_t nt = std::min<uint32_t>(8u, n_slots);
            std::thread ths[8];
            for (uint32_t t = 0; t < nt; ++t) {
                uint32_t i0 = (t * n_slots) / nt;
                uint32_t i1 = ((t + 1u) * n_slots) / nt;
                ths[t] = std::thread([&, i0, i1]() {
                    std::vector<std::pair<float, int32_t>> lscratch;
                    finish_slot_range(i0, i1, lscratch);
                });
            }
            for (uint32_t t = 0; t < nt; ++t) ths[t].join();
        } else {
            finish_slot_range(0u, n_slots, samp_scratch_);
        }
        for (uint32_t i = 0; i < n_slots; ++i) {
            stats_.mtp_proposed += step_prop[i];
            stats_.mtp_accepted += step_acc[i];
            stats_.total_tokens += step_toks[i];
        }
        stats_.total_steps += 1;
    }

    // Component-level GPU profiler for B=1, B=4, B=2048
    void profile_breakdown(uint32_t B) {
        KVCacheSlot& kv = slots_[0];
        kv.reset();
        std::vector<int32_t> dummy(B, 100);
        std::memcpy(s_ids_.cpu_ptr, dummy.data(), B * sizeof(int32_t));
        auto tp0 = std::chrono::steady_clock::now();
        if (w_.ple.loaded) w_.ple.lookup_batch(dummy.data(), B, kv.ple.prev_ids, (uint16_t*)s_ple_emb_.cpu_ptr, nullptr);
        auto tp1 = std::chrono::steady_clock::now();
        double t_ple_cpu = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        auto time_fn = [&](auto fn, int iters = 1) -> double {
            double best = 1e9;
            for (int it = 0; it < iters; ++it) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_);
                MMCommitTiming tm{};
                mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms <= 0.0) ms = (double)tm.wall_ns * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };

        int sid0 = 0; uint32_t sp0 = 0u;
        double t_hc = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                encode_hc_read(w_.layers[i].attn_hc, B, true, 0, (i > 0) ? ((B >= 2u && B <= 16u) ? 2 : 1) : 0);
                encode_hc_read(w_.layers[i].mlp_hc,  B, true, 0, 1);
            }
            encode_hc_read(w_.final_hc, B, false, 0, (B >= 2u && B <= 16u) ? 2 : 1);
        });
        double t_gdn_lin = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                encode_q8_linear(s_x_.gpu_addr, w_.layers[i].gdn.in_proj_fused, s_attn_fused_.gpu_addr, B, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, w_.layers[i].gdn.out_proj, s_blk_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::GDN_V_DIM, 0u);
                mm_enc_barrier(ctx_);
            }
        });
        double t_gdn_rec = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                encode_gdn_state_ops(kv, i, 0u, B, false);
                mm_enc_barrier(ctx_);
                GdnNormParams np{B, Qwen38Config::GDN_NV, Qwen38Config::GDN_DV, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM, Qwen38Config::RMS_EPS};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, gdn_norm_v4_ ? p_gdn_norm_v4_ : p_gdn_norm_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 2, w_.layers[i].gdn.norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gdn_norm_v4_ ? (Qwen38Config::GDN_NV / 4u) : Qwen38Config::GDN_NV, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double t_qsa_all = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (w_.layers[i].is_full) {
                encode_qsa_layer(w_.layers[i].qsa, (uint32_t)w_.layers[i].qsa_idx, false, &sid0, &sp0, 1u, B);
            }
        });
        double t_moe_all = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                encode_moe(w_.layers[i].moe, B, (B >= 2u && B <= 16u));
            }
        });
        double t_lm8 = time_fn([&]() { encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, std::min(B, 16u), Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u); });
        double t_lm4 = w_.has_draft_q4 ? time_fn([&]() { encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, std::min(B, 4u)); }) : 0.0;
        double t_mtp1 = (w_.mtp.loaded && B <= 4u) ? time_fn([&]() {
            uint32_t mp[4] = {0u, 0u, 0u, 0u}; int sids[4] = {0, 0, 0, 0};
            encode_mtp_step(sids, mp, B, false);
        }) : 0.0;

        double tot = t_hc + t_gdn_lin + t_gdn_rec + t_qsa_all + t_moe_all + t_lm8;
        fprintf(stderr, "\n=== TRUE COLD-DRAM 48-Layer Breakdown (B=%u) ===\n", B);
        fprintf(stderr, "  HC read+inj (x97):    %.2f ms (%.1f%%)\n", t_hc, 100.0 * t_hc / tot);
        fprintf(stderr, "  GDN in+out (x36):     %.2f ms (%.1f%%)\n", t_gdn_lin, 100.0 * t_gdn_lin / tot);
        fprintf(stderr, "  GDN conv+rec+n (x36): %.2f ms (%.1f%%)\n", t_gdn_rec, 100.0 * t_gdn_rec / tot);
        fprintf(stderr, "  QSA full (x12):       %.2f ms (%.1f%%)\n", t_qsa_all, 100.0 * t_qsa_all / tot);
        fprintf(stderr, "  MoE full (x48):       %.2f ms (%.1f%%)\n", t_moe_all, 100.0 * t_moe_all / tot);
        fprintf(stderr, "  LM head Q8 (x1):      %.2f ms (%.1f%%)\n", t_lm8, 100.0 * t_lm8 / tot);
        fprintf(stderr, "  Draft head Q4 (x1):   %.3f ms | 1 MTP step: %.3f ms | PLE CPU: %.3f ms\n", t_lm4, t_mtp1, t_ple_cpu);
        fprintf(stderr, "  TRUE 48L Total:       %.2f ms (%.1f tok/s)\n", tot, 1000.0 * (double)B / tot);
    }

    // Detailed 16K Sparse Prefill Stage Breakdown (chunk 3: start_pos=12288, B=4096, ALL tokens hit sparse indexer + QSA!)
    void profile_16k_stage_breakdown(uint32_t B = 4096u, uint32_t start_pos = 12288u) {
        KVCacheSlot& kv = slots_[0];
        kv.reset();
        auto time_fn = [&](auto fn) -> double {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            fn();
            mm_enc_end(ctx_);
            MMCommitTiming tm{};
            mm_cmd_submit_and_wait(ctx_, &tm);
            double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            return (ms > 0.0) ? ms : ((double)tm.wall_ns * 1e-6);
        };
        int sid0 = 0;
        const bool fuse_moe = prefill_fuse_moe_ && (B >= 2u);
        double t_hc = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                int fm = (i > 0) ? ((fuse_moe && !(i == 1u && w_.ple.loaded)) ? 2 : 1) : 0;
                encode_hc_read(w_.layers[i].attn_hc, B, true, 0, fm);
                encode_hc_read(w_.layers[i].mlp_hc,  B, true, 0, 1);
            }
        });
        double t_gdn_lin = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                encode_q8_linear(s_x_.gpu_addr, w_.layers[i].gdn.in_proj_fused, s_attn_fused_.gpu_addr, B, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, w_.layers[i].gdn.out_proj, s_blk_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::GDN_V_DIM, 0u);
                mm_enc_barrier(ctx_);
            }
        });
        double t_gdn_rec = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                encode_gdn_state_ops(kv, i, 0u, B, false);
                mm_enc_barrier(ctx_);
                GdnNormParams np{B, Qwen38Config::GDN_NV, Qwen38Config::GDN_DV, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM, Qwen38Config::RMS_EPS};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, gdn_norm_v4_ ? p_gdn_norm_v4_ : p_gdn_norm_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 2, w_.layers[i].gdn.norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gdn_norm_v4_ ? (Qwen38Config::GDN_NV / 4u) : Qwen38Config::GDN_NV, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double t_gdn_norm_only = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                GdnNormParams np{B, Qwen38Config::GDN_NV, Qwen38Config::GDN_DV, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM, Qwen38Config::RMS_EPS};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, gdn_norm_v4_ ? p_gdn_norm_v4_ : p_gdn_norm_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 2, w_.layers[i].gdn.norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gdn_norm_v4_ ? (Qwen38Config::GDN_NV / 4u) : Qwen38Config::GDN_NV, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double t_qsa_lin = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (w_.layers[i].is_full) {
                encode_q8_linear(s_x_.gpu_addr, w_.layers[i].qsa.qkv_idx_fused, s_attn_fused_.gpu_addr, B, Qwen38Config::QSA_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, w_.layers[i].qsa.o_proj, s_blk_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::QSA_OUT_DIM, 0u);
                mm_enc_barrier(ctx_);
            }
        });
        uint32_t total_grp = (start_pos + B) / 4u;
        uint32_t sparse_len = Qwen38Config::IDX_BUDGET + 3u;
        double t_qsa_idx_score = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (w_.layers[i].is_full) {
                auto& qc = kv.qsa[w_.layers[i].qsa_idx];
                IdxScoreGrpParams sp{B, start_pos, total_grp, Qwen38Config::QSA_FUSED_DIM, 0u, 0xFFFFFFFFu};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                if (idx_fast_) {
                    mm_enc_set_pipeline(ctx_, p_idx_score_dd64_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, qc.idx_k_comp.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (total_grp + 63u) / 64u, (B + 63u) / 64u, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_idx_score_nax_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, qc.idx_k_comp.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (total_grp + 31u) / 32u, (B + 31u) / 32u, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
        });
        double t_qsa_idx_topk = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (w_.layers[i].is_full) {
                IdxTopkGrpParams tp{B, start_pos, total_grp, Qwen38Config::IDX_GROUP_BUDGET, sparse_len, 0u, 0xFFFFFFFFu};
                uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
                mm_enc_set_pipeline(ctx_, idx_fast_ ? p_idx_topk_fast_ : p_idx_topk_);
                mm_argtable_set_addr(at_, 0, s_idx_scores_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_idx_sel_.gpu_addr);
                mm_argtable_set_addr(at_, 2, tpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double t_qsa_sdpa = time_fn([&]() {
            const float scale = 1.0f / std::sqrt((float)Qwen38Config::QSA_HD);
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (w_.layers[i].is_full) {
                auto& qc = kv.qsa[w_.layers[i].qsa_idx];
                if (qsa_2tok_sp_ && total_grp <= 8192u && B > 128u) {
                    uint32_t n_blk2 = (B + 1u) / 2u;
                    QsaUnion4Params up{B, sparse_len, total_grp, n_blk2};
                    uint64_t upa = mm_push_constants(ctx_, &up, sizeof(up));
                    mm_enc_set_pipeline(ctx_, p_idx_union2_);
                    mm_argtable_set_addr(at_, 0, s_idx_sel_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, upa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, n_blk2, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    Qsa4TokSpParams np{B, n_blk2, Qwen38Config::QSA_FUSED_DIM, n_blk2, scale};
                    uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                    MMPipeline* p_sp2 = (qsa_r7_mode_ >= 1) ? p_qsa_sdpa_nax2_sp_p136_ : p_qsa_sdpa_nax2_sp_;
                    mm_enc_set_pipeline(ctx_, p_sp2);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, n_blk2, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                } else if (qsa_lean_ > 0 && B > 128u) {
                    QsaLeanParams lp{B, B, start_pos, sparse_len, Qwen38Config::QSA_FUSED_DIM, scale};
                    uint64_t lpa = mm_push_constants(ctx_, &lp, sizeof(lp));
                    mm_enc_set_pipeline(ctx_, (qsa_lean_ == 2) ? p_qsa_sdpa_lean256_ : p_qsa_sdpa_lean_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_idx_sel_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, lpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, B, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                } else if (qsa_4tok_sp_ && total_grp <= 8192u && B > 128u) {
                    uint32_t n_blk = (B + 3u) / 4u;
                    uint32_t sp_pad = (B + 3u) & ~3u;
                    QsaUnion4Params up{B, sparse_len, total_grp, n_blk};
                    uint64_t upa = mm_push_constants(ctx_, &up, sizeof(up));
                    mm_enc_set_pipeline(ctx_, p_idx_union4_);
                    mm_argtable_set_addr(at_, 0, s_idx_sel_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, upa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, n_blk, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    Qsa4TokSpParams np{B, sp_pad, Qwen38Config::QSA_FUSED_DIM, n_blk, scale};
                    uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax4_sp_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, n_blk, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    QsaPrefillNaxParams np{B, start_pos, sparse_len, Qwen38Config::QSA_FUSED_DIM, scale};
                    uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_idx_sel_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, B, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }
        });
        double t_moe = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                encode_moe(w_.layers[i].moe, B, fuse_moe && i + 1 < Qwen38Config::NUM_LAYERS);
            }
        });
        // Sub-stage diagnostics for MoE & HC & GDN
        double t_moe_gate_sh = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                encode_q8_linear(s_x_.gpu_addr, w_.layers[i].moe.gate_sh_fused, s_moe_fused_.gpu_addr, B, Qwen38Config::MOE_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
            }
        });
        double t_moe_sh_dn = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                encode_q8_linear(s_sh_mid_.gpu_addr, w_.layers[i].moe.sh_down, s_sh_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::SH_INTER, 0u);
                mm_enc_barrier(ctx_);
            }
        });
        double t_moe_bkt = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                RouterParams rp{B, Qwen38Config::NUM_EXPERTS, Qwen38Config::TOP_K, Qwen38Config::MOE_FUSED_DIM};
                uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx_, p_router_);
                mm_argtable_set_addr(at_, 0, s_moe_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
                mm_argtable_set_addr(at_, 3, rpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);

                MoeBucketBuildParams bp{B * Qwen38Config::TOP_K, Qwen38Config::NUM_EXPERTS, Qwen38Config::MOE_INTER / 32u, Qwen38Config::H / 64u, 64u};
                uint64_t bpa = mm_push_constants(ctx_, &bp, sizeof(bp));
                mm_enc_set_pipeline(ctx_, p_moe_bkt_build_);
                mm_argtable_set_addr(at_, 0, s_router_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_ind_dn_.gpu_addr);
                mm_argtable_set_addr(at_, 6, bpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double t_moe_gath = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                uint32_t total_slots = B * Qwen38Config::TOP_K;
                MoeGatherParams gp{total_slots, Qwen38Config::TOP_K, Qwen38Config::H};
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_moe_gather_);
                mm_argtable_set_addr(at_, 0, s_x_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_bkt_sort_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_out_.gpu_addr);
                mm_argtable_set_addr(at_, 3, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 8u + 255u) / 256u, total_slots, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        });
        double t_moe_comb = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
                MoeQ4Params cp{B, Qwen38Config::TOP_K, Qwen38Config::H, 0u};
                uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
                if (moe_comb_u2_) {
                    mm_enc_set_pipeline(ctx_, p_moe_comb_u2_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_sh_gate_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_blk_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 320, 1, 1);
                } else if (moe_comb_fast_) {
                    mm_enc_set_pipeline(ctx_, p_moe_comb_fast_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_sh_gate_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_blk_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_moe_comb_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_x_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, w_.layers[i].moe.sh_gate_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_blk_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
        });
        double t_mtp_pf = w_.mtp.loaded ? time_fn([&]() {
            encode_mtp_kv_prefill(kv, s_hc_.gpu_addr, s_ids_.gpu_addr, start_pos, B - 1u);
        }) : 0.0;
        (void)sid0;
        double tot = t_hc + t_gdn_lin + t_gdn_rec + t_qsa_lin + t_qsa_idx_score + t_qsa_idx_topk + t_qsa_sdpa + t_moe + t_mtp_pf;
        fprintf(stderr, "\n=== 16K CHUNK-3 STAGE BREAKDOWN (B=%u, pos=%u..%u) ===\n", B, start_pos, start_pos + B - 1u);
        fprintf(stderr, "  HC read+inj (x96):     %6.2f ms (%4.1f%%)\n", t_hc, 100.0 * t_hc / tot);
        fprintf(stderr, "  GDN in+out (x36):      %6.2f ms (%4.1f%%)\n", t_gdn_lin, 100.0 * t_gdn_lin / tot);
        fprintf(stderr, "  GDN conv+wy+n (x36):   %6.2f ms (%4.1f%%) [norm=%.1f conv+wy=%.1f]\n",
                t_gdn_rec, 100.0 * t_gdn_rec / tot, t_gdn_norm_only, t_gdn_rec - t_gdn_norm_only);
        fprintf(stderr, "  QSA lin (x12):         %6.2f ms (%4.1f%%)\n", t_qsa_lin, 100.0 * t_qsa_lin / tot);
        fprintf(stderr, "  QSA idx_score (x12):   %6.2f ms (%4.1f%%)\n", t_qsa_idx_score, 100.0 * t_qsa_idx_score / tot);
        fprintf(stderr, "  QSA idx_topk (x12):    %6.2f ms (%4.1f%%)\n", t_qsa_idx_topk, 100.0 * t_qsa_idx_topk / tot);
        fprintf(stderr, "  QSA sdpa_sparse (x12): %6.2f ms (%4.1f%%)\n", t_qsa_sdpa, 100.0 * t_qsa_sdpa / tot);
        fprintf(stderr, "  MoE full (x48):        %6.2f ms (%4.1f%%) [gate_sh=%.1f bkt=%.1f sh_dn=%.1f gath=%.1f comb=%.1f gu+dn=%.1f]\n",
                t_moe, 100.0 * t_moe / tot, t_moe_gate_sh, t_moe_bkt, t_moe_sh_dn, t_moe_gath, t_moe_comb,
                t_moe - t_moe_gate_sh - t_moe_bkt - t_moe_sh_dn - t_moe_gath - t_moe_comb);
        fprintf(stderr, "  MTP kv_prefill (x1):   %6.2f ms (%4.1f%%)\n", t_mtp_pf, 100.0 * t_mtp_pf / tot);
        fprintf(stderr, "  TOTAL CHUNK-3:         %6.2f ms (%.1f tok/s)\n", tot, 1000.0 * (double)B / tot);
    }

    void profile_r9_c64_micro() {
        auto time_fn = [&](auto fn, int iters = 3) -> double {
            double best = 1e9;
            for (int it = 0; it < iters; ++it) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_);
                MMCommitTiming tm{};
                mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms <= 0.0) ms = (double)tm.wall_ns * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };
        int sids[MAX_SLOTS];
        uint32_t mpos[MAX_SLOTS], moff[MAX_SLOTS], mcnt[MAX_SLOTS];
        for (uint32_t i = 0; i < MAX_SLOTS; ++i) {
            ensure_slot_allocated((int)i, false);
            sids[i] = (int)i; mpos[i] = 32u; moff[i] = i * 2u; mcnt[i] = 2u;
        }
        mm_residency_commit(ctx_);
        fprintf(stderr, "\n=== MOVE 37 R9 MICRO-PROFILE (Draft Head, MTP Refresh, Dense QSA, GDN WY) ===\n");
        for (uint32_t B : {1u, 8u, 16u, 32u, 64u}) {
            double td = time_fn([&]() { encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, B); }, 3);
            double tq8 = time_fn([&]() { encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u); }, 2);
            fprintf(stderr, "  B=%-2u | draft_head_q4: %6.3f ms | lm_head_q8: %6.3f ms\n", B, td, tq8);
        }
        double t_ref_ser = time_fn([&]() {
            for (uint32_t i = 0; i < 64u; ++i) {
                encode_mtp_kv_prefill(slots_[i], slots_[i].mtp_pend_hc.gpu_addr, slots_[i].mtp_pend_id.gpu_addr, 32u, 2u);
                mm_enc_barrier(ctx_);
            }
        }, 2);
        double t_ref_bat = time_fn([&]() {
            encode_mtp_kv_prefill_batched(sids, moff, mcnt, mpos, 64u, 128u, s_moe_out_.gpu_addr, s_bkt_sort_.gpu_addr);
        }, 2);
        double t_mtp64_1 = time_fn([&]() { encode_mtp_step(sids, mpos, 64u, false); }, 2);
        double t_qsa_d2k = time_fn([&]() {
            const float sc = 1.0f / std::sqrt((float)Qwen38Config::QSA_HD);
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (w_.layers[i].is_full) {
                auto& qc = slots_[0].qsa[w_.layers[i].qsa_idx];
                QsaPrefillNaxParams np{2048u, 0u, 0u, Qwen38Config::QSA_FUSED_DIM, sc};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax4_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 4, 2048u / 4u, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }, 2);
        double t_gdn_wy_scan32 = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                GdnWyParams wp{8192u, 256u, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_FUSED_DIM,
                               Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM, 0u, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                uint64_t wpa = mm_push_constants(ctx_, &wp, sizeof(wp));
                mm_enc_set_pipeline(ctx_, p_gdn_wy_scan32dd_p136_);
                mm_argtable_set_addr(at_, 0, s_wy_W_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_wy_U_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_wy_Q_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_wy_K_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_wy_intra_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_wy_cdec_.gpu_addr);
                mm_argtable_set_addr(at_, 6, slots_[0].gdn[w_.layers[i].gdn_idx].state_ring.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 8, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 4, Qwen38Config::GDN_NV, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }, 2);
        double t_gdn_wy_dv16 = time_fn([&]() {
            for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) if (!w_.layers[i].is_full) {
                GdnWyParams wp{8192u, 256u, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_FUSED_DIM,
                               Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM, 0u, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                uint64_t wpa = mm_push_constants(ctx_, &wp, sizeof(wp));
                mm_enc_set_pipeline(ctx_, p_gdn_wy_scan32dv16_);
                mm_argtable_set_addr(at_, 0, s_wy_W_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_wy_U_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_wy_Q_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_wy_K_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_wy_intra_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_wy_cdec_.gpu_addr);
                mm_argtable_set_addr(at_, 6, slots_[0].gdn[w_.layers[i].gdn_idx].state_ring.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 8, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 8, Qwen38Config::GDN_NV, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }, 2);
        fprintf(stderr, "  MTP KV refresh (64x2): serial=%6.3f ms vs batched=%6.3f ms (%.2fx)\n", t_ref_ser, t_ref_bat, t_ref_ser / t_ref_bat);
        fprintf(stderr, "  MTP step B=64 (1x):    %6.3f ms\n", t_mtp64_1);
        fprintf(stderr, "  QSA dense 2K (x12):    %6.2f ms\n", t_qsa_d2k);
        fprintf(stderr, "  GDN WY scan 8K (x36):  dv32_p136=%6.2f ms vs dv16_unpad=%6.2f ms\n", t_gdn_wy_scan32, t_gdn_wy_dv16);
    }

private:
    MMContext*   ctx_ = nullptr;
    MMArgTable*  at_ = nullptr;
    MetalArena*  arena_ = nullptr;
    MetalArena*  gdn_arena_ = nullptr;
    MetalArena*  qsa_kv_arena_ = nullptr;
    MetalArena*  scratch_arena_ = nullptr;
    Qwen38Weights w_;
    KVCacheSlot   slots_[MAX_SLOTS];
    PrefixCache   prefix_cache_{4ull << 30};
    EngineStats   stats_{};
    std::vector<std::pair<float, int32_t>> samp_scratch_;

    uint32_t max_ctx_ = 262144;
    uint32_t num_slots_ = 4;
    int      mtp_depth_ = 3;
    int      batch_mtp_k_ = 1;
    bool     use_draft_q4_ = true;
    bool     use_pld_ = true;
    bool     use_prefix_cache_ = true;
    bool     use_adaptive_tree_ = true;
    bool     q8_m128_ = false;
    uint32_t nax16_min_b_ = 17u;
    bool     gdn_dd32_ = true;
    bool     gdn_c64_ = false;
    bool     q8_sg8_ = true;
    bool     prefill_fuse_moe_ = false;
    bool     moe_bm128_ = false;
    bool     idx_fast_ = true;
    bool     qsa_4tok_sp_ = false;
    bool     hc_nax_db_ = true;
    bool     moe_db64_ = false;
    bool     moe_comb_fast_ = true;
    bool     gdn_norm_v4_ = true;
    bool     moe_comb_u2_ = false;
    bool     moe_v2_ = true;
    bool     moe_sg8_ = false;
    int      qsa_lean_ = 0;
    bool     qsa_2tok_sp_ = true;
    bool     q8_bk128_ = true;
    bool     q8_p136_ = true;      // Move 37 R7: LDS=136 padded + software-pipelined Q8 BK=128 NAX (-62.5ms @ 16K!)
    bool     moe_bk128_ = true;
    bool     moe_p136_ = true;     // Move 37 R7: LDS=136 padded + software-pipelined 4-SG Q4 MoE BK=128 NAX
    bool     hc_p72_ = true;       // Move 37 R7: LDS=72 padded + software-pipelined HC mix_up_reduce NAX
    bool     hc_fuse_inj_ = true;  // Move 37 R7: 1-TG fused HC inject + norm + block_inject proj (-46.7 GB/16K!)
    int      qsa_r7_mode_ = 1;     // Move 37 R7: 0=base, 1=LDS=136 4-SG
    bool     gdn_p136_ = true;     // Move 37 R7: LDS=136 padded GDN WY prep + scan
    uint32_t max_chunk_ = 8192u;
    bool     moe_atomic_f32_ = true;
    bool     hc_inj_1tg_ = true;
    bool     gdn_dv16_ = false;
    bool     q8_sb8_ = true;
    bool     hc_sb8_ = true;
    bool     gdn_wy_v2_ = true;
    uint32_t hc_nax_min_b_ = 49u;
    uint32_t moe_nax_min_b_ = 96u;
    bool     hetero_batch_ = true;
    uint32_t hetero_max_b_ = 64u;
    uint32_t c16_max_b_ = 48u;
    int      c16_hi_k_ = 2;
    uint32_t c32_max_b_ = 128u;
    int      c32_hi_k_ = 3;
    uint32_t c64_max_b_ = 256u;
    int      c64_hi_k_ = 3;
    bool     moe_2b_ = true;       // Move 37 R7/R8: 2-Bucket Concurrent Wave MoE (B=24..256!)
    uint32_t moe_2b_min_b_ = 24u;
    uint32_t moe_2b_split_c_ = 4u;
    bool     r8_ragged_3d_ = true; // Move 37 R8: Zero-Blit 3D Ragged Single-Dispatch GDN + QSA (c2..c64!)
    bool     use_q4_draft_nax_r9_ = true; // Move 37 R9: Zero-smX 4.35 KiB 4-SG NAX Q4 Draft Head (reads 144MB 1x for B<=64!)
    bool     use_bat_mtp_ref_r9_  = true; // Move 37 R9: Batched Ragged MTP KV Refresh (8.6x faster, 1x weight load!)
    int      ar_bypass_min_c_     = 0;    // Optional concurrent AR crossover (0 = disabled, A/B tunable via QWEN38_AR_BYPASS_C)
    bool     moe_r9_dg_           = true; // Move 37 R9 Winner: 8.5 KiB 3-TG/core Direct-Gather Q4 MoE (ZERO moe_gather!)
    bool     qsa_dense_16k_r9_    = true; // Move 37 R9 Winner: 16.000 KiB exact 4-SG BQ=32 BK=128 NAX Dense QSA
    bool     q8_nax_r9_           = true; // Move 37 R9 Winner (Move 37A): 9.0 KiB 3-TG/core 4-SG Explicit-NAX Q8 GEMM
    int      moe_hot16_r9_        = 3;    // Wave 4 A/B (Move 37C): bit0=GU, bit1=DN (8.6 KiB 3-TG/core Zero-smA Split-K!)
    bool     defer_prefix_save_ = false;
    struct DeferredMtpPrefill {
        bool     valid = false;
        int      slot_id = -1;
        uint32_t spos = 0u;
        uint32_t C = 0u;
        bool     need_prev1 = false;
    } deferred_mtp_;
    struct PendingPrefixSnap {
        bool valid = false;
        bool from_inline = false;
        int  slot_id = -1;
        std::vector<int32_t> tokens;
        int32_t ple_prev[2] = {Qwen38Config::EOS_PLE, Qwen38Config::EOS_PLE};
        uint32_t mtp_pos = 0u;
    } pending_snap_, pending_exact_;
    // Per-regime verify latency anchors (c<=4, c5..8, c9..16, c17..32, c33..64) over B={8,16,24,32,48,64,96,128,256}
    float    t_ver_ms_ema_[5][9] = {
        {20.0f, 30.0f, 40.0f, 50.0f, 64.0f, 80.0f, 108.0f, 134.0f, 210.0f}, // c<=4
        {24.0f, 35.0f, 45.0f, 54.0f, 68.0f, 84.0f, 112.0f, 138.0f, 215.0f}, // c5..8
        {28.0f, 42.0f, 50.0f, 58.0f, 70.0f, 84.0f, 110.0f, 135.0f, 210.0f}, // c9..16
        {34.0f, 46.0f, 54.0f, 62.0f, 74.0f, 86.0f, 110.0f, 132.0f, 200.0f}, // c17..32
        {40.0f, 52.0f, 60.0f, 68.0f, 78.0f, 92.0f, 114.0f, 136.0f, 198.0f}, // c33..64
    };
    float    t_draft_ms_ema_  = 1.8f;

    // Pipelines
    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_zero_u32_ = nullptr;
    MMPipeline* p_embed_ = nullptr;
    MMPipeline* p_scatter_mm_ = nullptr;
    MMPipeline* p_rms_grp_ = nullptr;
    MMPipeline* p_hc_inj_norm_ = nullptr;
    MMPipeline* p_hc_inj_f32_norm_ = nullptr;
    MMPipeline* p_hc_inj_norm_proj_1tg_ = nullptr;
    MMPipeline* p_hc_inj_moe_norm_ = nullptr;
    MMPipeline* p_hc_mix_down_ = nullptr;
    MMPipeline* p_hc_mix_up_red_ = nullptr;
    MMPipeline* p_hc_mix_up_red_nax_ = nullptr;
    MMPipeline* p_hc_mix_up_red_nax64_ = nullptr;
    MMPipeline* p_hc_mix_up_red_nax64_sb_ = nullptr;
    MMPipeline* p_hc_mix_up_red_nax64_sb_p72_ = nullptr;
    MMPipeline* p_hc_inj_proj_ = nullptr;
    MMPipeline* p_hc_inj_proj_1tg_ = nullptr;
    MMPipeline* p_hc_reduce_ = nullptr;
    MMPipeline* p_hc_inject_add_ = nullptr;
    MMPipeline* p_ple_gate_ = nullptr;
    MMPipeline* p_ple_conv_ = nullptr;
    MMPipeline* p_gemv_q8_b1_ = nullptr;
    MMPipeline* p_gemv_q8_mb_ = nullptr;
    MMPipeline* p_gemv_q4_draft_ = nullptr;
    MMPipeline* p_gemm_q8_nax_ = nullptr;
    MMPipeline* p_gemm_q8_nax32_ = nullptr;
    MMPipeline* p_gemm_q8_nax16_ = nullptr;
    MMPipeline* p_gemm_q8_nax16x32_ = nullptr;
    MMPipeline* p_gemm_q8_nax128_ = nullptr;
    MMPipeline* p_gemm_q8_nax128_sg8_ = nullptr;
    MMPipeline* p_gemm_q8_nax128_sb8_ = nullptr;
    MMPipeline* p_gemm_q8_nax128_bk128_ = nullptr;
    MMPipeline* p_gemm_q8_nax128_bk128_p136_ = nullptr;
    MMPipeline* p_gemm_q8_nax128_m128_ = nullptr;
    MMPipeline* p_gdn_conv_ = nullptr;
    MMPipeline* p_gdn_conv_pf_ = nullptr;
    MMPipeline* p_gdn_conv_tail_ = nullptr;
    MMPipeline* p_gdn_conv_delta_ = nullptr;
    MMPipeline* p_gdn_delta_ = nullptr;
    MMPipeline* p_gdn_delta_pf_ = nullptr;
    MMPipeline* p_gdn_wy_prep_ = nullptr;
    MMPipeline* p_gdn_wy_scan_ = nullptr;
    MMPipeline* p_gdn_wy_prep32f_ = nullptr;
    MMPipeline* p_gdn_wy_prep32_v2_ = nullptr;
    MMPipeline* p_gdn_wy_prep32_v2_p136_ = nullptr;
    MMPipeline* p_gdn_wy_scan32dd_ = nullptr;
    MMPipeline* p_gdn_wy_scan32dd_p136_ = nullptr;
    MMPipeline* p_gdn_wy_scan32dv16_ = nullptr;
    MMPipeline* p_gdn_wy_prep64_ = nullptr;
    MMPipeline* p_gdn_wy_scan64_ = nullptr;
    MMPipeline* p_gdn_norm_ = nullptr;
    MMPipeline* p_gdn_norm_v4_ = nullptr;
    MMPipeline* p_qsa_prep_ = nullptr;
    MMPipeline* p_qsa_prep_pack_ = nullptr;
    MMPipeline* p_idx_comp_ = nullptr;
    MMPipeline* p_qsa_prep_mrope_ = nullptr;
    MMPipeline* p_idx_comp_mrope_ = nullptr;
    MMPipeline* p_qsa_kv_only_mrope_ = nullptr;
    MMPipeline* p_idx_score_ = nullptr;
    MMPipeline* p_idx_score_nax_ = nullptr;
    MMPipeline* p_idx_score_dd64_ = nullptr;
    MMPipeline* p_idx_topk_ = nullptr;
    MMPipeline* p_idx_topk_fast_ = nullptr;
    MMPipeline* p_idx_union4_ = nullptr;
    MMPipeline* p_idx_union2_ = nullptr;
    MMPipeline* p_qsa_sdpa_ = nullptr;
    MMPipeline* p_qsa_sdpa_nax_ = nullptr;
    MMPipeline* p_qsa_sdpa_nax_sk_ = nullptr;
    MMPipeline* p_qsa_sdpa_sk_merge_ = nullptr;
    MMPipeline* p_qsa_sdpa_nax4_ = nullptr;
    MMPipeline* p_qsa_sdpa_nax4_sp_ = nullptr;
    MMPipeline* p_qsa_sdpa_nax2_sp_ = nullptr;
    MMPipeline* p_qsa_sdpa_nax2_sp_p136_ = nullptr;
    MMPipeline* p_qsa_sdpa_lean_ = nullptr;
    MMPipeline* p_qsa_sdpa_lean256_ = nullptr;
    MMPipeline* p_router_ = nullptr;
    MMPipeline* p_sh_swiglu_ = nullptr;
    MMPipeline* p_moe_gu_b1_ = nullptr;
    MMPipeline* p_moe_dn_b1_ = nullptr;
    MMPipeline* p_moe_dn_b1_comb_ = nullptr;
    MMPipeline* p_moe_bkt_build_ = nullptr;
    MMPipeline* p_router_bkt_ = nullptr;
    MMPipeline* p_router_bkt_2b_ = nullptr;
    MMPipeline* p_moe_gu_ver_ = nullptr;
    MMPipeline* p_moe_dn_ver_ = nullptr;
    MMPipeline* p_moe_hot_gu_nax16_ = nullptr;
    MMPipeline* p_moe_hot_dn_nax16_ = nullptr;
    MMPipeline* p_moe_gu_nax_ = nullptr;
    MMPipeline* p_moe_dn_nax_ = nullptr;
    MMPipeline* p_moe_gu_nax128_ = nullptr;
    MMPipeline* p_moe_dn_nax128_ = nullptr;
    MMPipeline* p_moe_gu_nax_db_ = nullptr;
    MMPipeline* p_moe_dn_nax_db_ = nullptr;
    MMPipeline* p_moe_gu_nax_v2_ = nullptr;
    MMPipeline* p_moe_dn_nax_v2_ = nullptr;
    MMPipeline* p_moe_gu_nax_sg8_ = nullptr;
    MMPipeline* p_moe_dn_nax_sg8_ = nullptr;
    MMPipeline* p_moe_dn_nax_at_ = nullptr;
    MMPipeline* p_moe_gu_nax_bk128_ = nullptr;
    MMPipeline* p_moe_dn_nax_bk128_at_ = nullptr;
    MMPipeline* p_moe_gu_nax_bk128_p136_ = nullptr;
    MMPipeline* p_moe_dn_nax_bk128_at_p136_ = nullptr;
    MMPipeline* p_moe_init_sh_f32_ = nullptr;
    MMPipeline* p_moe_cast_f32_ = nullptr;
    MMPipeline* p_moe_gather_ = nullptr;
    MMPipeline* p_moe_comb_ = nullptr;
    MMPipeline* p_moe_comb_fast_ = nullptr;
    MMPipeline* p_moe_comb_u2_ = nullptr;
    MMPipeline* p_mtp_comb_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_cand_filter_ = nullptr;
    MMPipeline* p_top2_1_ = nullptr;
    MMPipeline* p_top2_2_ = nullptr;
    // Move 37 R8 pipelines (KV-only MTP prep + Zero-Blit 3D Ragged GDN/QSA!)
    MMPipeline* p_qsa_kv_only_prep_ = nullptr;
    MMPipeline* p_gdn_conv_delta_r3d_ = nullptr;
    MMPipeline* p_gdn_conv_r3d_ = nullptr;
    MMPipeline* p_gdn_delta_pf_r3d_ = nullptr;
    MMPipeline* p_qsa_prep_r3d_ = nullptr;
    MMPipeline* p_qsa_idx_comp_r3d_ = nullptr;
    MMPipeline* p_qsa_sdpa_r3d_ = nullptr;
    // Move 37 R9 pipelines (NAX Q4 Draft Head + 3D Ragged KV-only MTP prep!)
    MMPipeline* p_gemm_q4_draft_nax_r9_ = nullptr;
    MMPipeline* p_qsa_kv_only_r3d_ = nullptr;
    MMPipeline* p_moe_gu_dg_r9_ = nullptr;
    MMPipeline* p_moe_dn_at_r9_ = nullptr;
    MMPipeline* p_qsa_pack_dense_r9_ = nullptr;
    MMPipeline* p_qsa_sdpa_dense_16k_r9_ = nullptr;
    MMPipeline* p_gemm_q8_nax_r9_ = nullptr;
    MMPipeline* p_moe_hot_gu_nax16_r9_ = nullptr;
    MMPipeline* p_moe_hot_dn_nax16_r9_ = nullptr;

    // Scratch buffers
    GpuSlice s_ids_, s_hc_, s_hc_norm_, s_hc_down_, s_hc_up_, s_hc_inj_;
    GpuSlice s_x_, s_blk_out_;
    GpuSlice s_ple_emb_;
    GpuSlice s_attn_fused_, s_gdn_conv_, s_attn_out_;
    GpuSlice s_wy_W_, s_wy_U_, s_wy_Q_, s_wy_K_, s_wy_intra_, s_wy_cdec_;
    GpuSlice s_idx_scores_, s_idx_sel_;
    GpuSlice s_moe_fused_, s_sh_mid_, s_sh_out_, s_sh_gate_;
    GpuSlice s_router_ids_, s_router_w_;
    GpuSlice s_moe_mid_, s_moe_out_;
    GpuSlice s_bkt_off_, s_bkt_sort_, s_bkt_tiles_, s_ind_gu_, s_ind_dn_;
    GpuSlice s_logits_, s_arg_val_, s_arg_idx_, s_arg_out_;
    GpuSlice s_top2_v2_, s_top2_i2_, s_top2_sum_, s_top2_out_;
    GpuSlice s_cand_val_, s_cand_id_, s_cand_cnt_, s_cand_max_;
    GpuSlice s_mtp_hc_, s_mtp_e_, s_mtp_fc_e_, s_mtp_fc_h_;
    GpuSlice s_snap_ple_conv_, s_snap_gdn_conv_, s_snap_gdn_state_, s_snap_mtp_hc_;
    GpuSlice s_pos3d_, s_mm_pos_, s_mm_pos_mtp_;
    MMBuffer* mm_emb_buf_ = nullptr; // Lazy 40 MiB [MAX_CHUNK, 2560] BF16 allocated on first vision/video request!

    bool load_pipelines_parallel() {
        struct PsoSpec { const char* name; MMPipeline** dst; };
        PsoSpec specs[] = {
            {"zero_u32", &p_zero_u32_},
            {"embed_q4_to_hc", &p_embed_},
            {"scatter_mm_embeds_to_hc", &p_scatter_mm_},
            {"rms_norm_grouped_bf16", &p_rms_grp_},
            {"hc_inject_and_norm", &p_hc_inj_norm_},
            {"hc_inject_f32_and_norm", &p_hc_inj_f32_norm_},
            {"hc_inject_norm_proj_1tg", &p_hc_inj_norm_proj_1tg_},
            {"hc_inject_moe_and_norm", &p_hc_inj_moe_norm_},
            {"hc_mix_down_fast", &p_hc_mix_down_},
            {"hc_mix_up_reduce", &p_hc_mix_up_red_},
            {"hc_mix_up_reduce_nax", &p_hc_mix_up_red_nax_},
            {"hc_mix_up_reduce_nax_64", &p_hc_mix_up_red_nax64_},
            {"hc_mix_up_reduce_nax_64_sb", &p_hc_mix_up_red_nax64_sb_},
            {"hc_mix_up_reduce_nax_64_sb_p72", &p_hc_mix_up_red_nax64_sb_p72_},
            {"hc_block_inject_proj", &p_hc_inj_proj_},
            {"hc_block_inject_proj_1tg", &p_hc_inj_proj_1tg_},
            {"hc_reduce_bf16", &p_hc_reduce_},
            {"hc_inject_add_bf16", &p_hc_inject_add_},
            {"ple_gate_and_norm", &p_ple_gate_},
            {"ple_dilated_conv1d_add", &p_ple_conv_},
            {"gemv_q8_b1", &p_gemv_q8_b1_},
            {"gemv_q8_mb", &p_gemv_q8_mb_},
            {"gemv_q4_draft_head", &p_gemv_q4_draft_},
            {"gemm_q8_nax", &p_gemm_q8_nax_},
            {"gemm_q8_nax_32x64", &p_gemm_q8_nax32_},
            {"gemm_q8_nax_16x64", &p_gemm_q8_nax16_},
            {"gemm_q8_nax_16x32", &p_gemm_q8_nax16x32_},
            {"gemm_q8_nax_128x64", &p_gemm_q8_nax128_},
            {"gemm_q8_nax_128x64_sg8", &p_gemm_q8_nax128_sg8_},
            {"gemm_q8_nax_128x64_sb8", &p_gemm_q8_nax128_sb8_},
            {"gemm_q8_nax_128x64_bk128", &p_gemm_q8_nax128_bk128_},
            {"gemm_q8_nax_128x64_bk128_p136", &p_gemm_q8_nax128_bk128_p136_},
            {"gemm_q8_nax_128x64_m128", &p_gemm_q8_nax128_m128_},
            {"gdn_conv1d_silu", &p_gdn_conv_},
            {"gdn_conv1d_silu_prefill", &p_gdn_conv_pf_},
            {"gdn_conv1d_save_tail", &p_gdn_conv_tail_},
            {"gdn_conv_delta_fused", &p_gdn_conv_delta_},
            {"gdn_delta_step", &p_gdn_delta_},
            {"gdn_delta_prefill_tiled", &p_gdn_delta_pf_},
            {"gdn_wy_prep_32", &p_gdn_wy_prep_},
            {"gdn_wy_scan_32", &p_gdn_wy_scan_},
            {"gdn_wy_prep_32_fast", &p_gdn_wy_prep32f_},
            {"gdn_wy_prep_32_v2", &p_gdn_wy_prep32_v2_},
            {"gdn_wy_prep_32_v2_p136", &p_gdn_wy_prep32_v2_p136_},
            {"gdn_wy_scan_32_dd", &p_gdn_wy_scan32dd_},
            {"gdn_wy_scan_32_dd_p136", &p_gdn_wy_scan32dd_p136_},
            {"gdn_wy_scan_32_dv16", &p_gdn_wy_scan32dv16_},
            {"gdn_wy_prep_64", &p_gdn_wy_prep64_},
            {"gdn_wy_scan_64", &p_gdn_wy_scan64_},
            {"gdn_norm_sigmoid_gate", &p_gdn_norm_},
            {"gdn_norm_sigmoid_gate_v4", &p_gdn_norm_v4_},
            {"qsa_qkv_rope_write", &p_qsa_prep_},
            {"qsa_qkv_rope_write_pack", &p_qsa_prep_pack_},
            {"qsa_idx_compress_groups", &p_idx_comp_},
            {"qsa_qkv_rope_write_mrope", &p_qsa_prep_mrope_},
            {"qsa_idx_compress_groups_mrope", &p_idx_comp_mrope_},
            {"qsa_kv_only_rope_write_mrope", &p_qsa_kv_only_mrope_},
            {"qsa_idx_score_groups", &p_idx_score_},
            {"qsa_idx_score_groups_nax", &p_idx_score_nax_},
            {"qsa_idx_score_groups_nax_dd64", &p_idx_score_dd64_},
            {"qsa_idx_topk_groups", &p_idx_topk_},
            {"qsa_idx_topk_groups_fast", &p_idx_topk_fast_},
            {"qsa_idx_union_4tok", &p_idx_union4_},
            {"qsa_idx_union_2tok", &p_idx_union2_},
            {"qsa_sdpa_gqa_gate", &p_qsa_sdpa_},
            {"qsa_sdpa_prefill_nax", &p_qsa_sdpa_nax_},
            {"qsa_sdpa_prefill_nax_splitkv", &p_qsa_sdpa_nax_sk_},
            {"qsa_sdpa_splitkv_merge", &p_qsa_sdpa_sk_merge_},
            {"qsa_sdpa_prefill_nax_4tok", &p_qsa_sdpa_nax4_},
            {"qsa_sdpa_prefill_nax_4tok_sparse", &p_qsa_sdpa_nax4_sp_},
            {"qsa_sdpa_prefill_nax_2tok_sp", &p_qsa_sdpa_nax2_sp_},
            {"qsa_sdpa_prefill_nax_2tok_sp_p136", &p_qsa_sdpa_nax2_sp_p136_},
            {"qsa_sdpa_prefill_nax_lean", &p_qsa_sdpa_lean_},
            {"qsa_sdpa_prefill_nax_256_lean", &p_qsa_sdpa_lean256_},
            {"router_softmax_topk_qwen38", &p_router_},
            {"sh_swiglu_bf16", &p_sh_swiglu_},
            {"moe_q4_gu_swiglu_b1", &p_moe_gu_b1_},
            {"moe_q4_down_b1", &p_moe_dn_b1_},
            {"moe_q4_down_b1_combine", &p_moe_dn_b1_comb_},
            {"moe_build_buckets_512", &p_moe_bkt_build_},
            {"router_topk_and_bucket_512", &p_router_bkt_},
            {"router_topk_and_bucket_512_2b", &p_router_bkt_2b_},
            {"moe_q4_verify_gu_swiglu", &p_moe_gu_ver_},
            {"moe_q4_verify_down", &p_moe_dn_ver_},
            {"moe_q4_hot_gu_nax16_p136", &p_moe_hot_gu_nax16_},
            {"moe_q4_hot_dn_nax16_p136", &p_moe_hot_dn_nax16_},
            {"moe_q4_bucket_gu_swiglu_nax", &p_moe_gu_nax_},
            {"moe_q4_bucket_down_nax", &p_moe_dn_nax_},
            {"moe_q4_bucket_gu_swiglu_nax_128", &p_moe_gu_nax128_},
            {"moe_q4_bucket_down_nax_128", &p_moe_dn_nax128_},
            {"moe_q4_bucket_gu_swiglu_nax_db", &p_moe_gu_nax_db_},
            {"moe_q4_bucket_down_nax_db", &p_moe_dn_nax_db_},
            {"moe_q4_bucket_gu_swiglu_nax_v2", &p_moe_gu_nax_v2_},
            {"moe_q4_bucket_down_nax_v2", &p_moe_dn_nax_v2_},
            {"moe_q4_bucket_gu_swiglu_nax_sg8", &p_moe_gu_nax_sg8_},
            {"moe_q4_bucket_down_nax_sg8", &p_moe_dn_nax_sg8_},
            {"moe_q4_bucket_down_nax_atomic", &p_moe_dn_nax_at_},
            {"moe_q4_bucket_gu_swiglu_nax_bk128", &p_moe_gu_nax_bk128_},
            {"moe_q4_bucket_down_nax_bk128_atomic", &p_moe_dn_nax_bk128_at_},
            {"moe_q4_bucket_gu_swiglu_nax_bk128_p136", &p_moe_gu_nax_bk128_p136_},
            {"moe_q4_bucket_down_nax_bk128_atomic_p136", &p_moe_dn_nax_bk128_at_p136_},
            {"moe_init_sh_f32", &p_moe_init_sh_f32_},
            {"moe_cast_f32_bf16", &p_moe_cast_f32_},
            {"moe_gather_x_sorted", &p_moe_gather_},
            {"moe_combine_add_shared", &p_moe_comb_},
            {"moe_combine_add_shared_fast", &p_moe_comb_fast_},
            {"moe_combine_add_shared_u2", &p_moe_comb_u2_},
            {"mtp_combine_hc", &p_mtp_comb_},
            {"argmax_f32_stage1", &p_argmax1_},
            {"argmax_f32_stage2", &p_argmax2_},
            {"topk_candidates_f32", &p_cand_filter_},
            {"top2_conf_f32_stage1", &p_top2_1_},
            {"top2_conf_f32_stage2", &p_top2_2_},
            {"qsa_kv_only_rope_write", &p_qsa_kv_only_prep_},
            {"gdn_conv_delta_fused_ragged_3d", &p_gdn_conv_delta_r3d_},
            {"gdn_conv1d_silu_ragged_3d", &p_gdn_conv_r3d_},
            {"gdn_delta_prefill_ragged_3d", &p_gdn_delta_pf_r3d_},
            {"qsa_qkv_rope_write_ragged_3d", &p_qsa_prep_r3d_},
            {"qsa_idx_compress_ragged_3d", &p_qsa_idx_comp_r3d_},
            {"qsa_sdpa_dense_ragged_3d", &p_qsa_sdpa_r3d_},
            {"gemm_q4_draft_head_nax_r9", &p_gemm_q4_draft_nax_r9_},
            {"qsa_kv_only_rope_write_ragged_3d", &p_qsa_kv_only_r3d_},
            {"moe_q4_gu_dg_r9_m64_bk64", &p_moe_gu_dg_r9_},
            {"moe_q4_dn_at_r9_m64_bk64", &p_moe_dn_at_r9_},
            {"qsa_pack_q_dense_r9", &p_qsa_pack_dense_r9_},
            {"qsa_sdpa_dense_nax_4sg_bk128_16k", &p_qsa_sdpa_dense_16k_r9_},
            {"gemm_q8_nax_r9_m64_n64_bk64", &p_gemm_q8_nax_r9_},
            {"moe_q4_hot_gu_nax16_r9", &p_moe_hot_gu_nax16_r9_},
            {"moe_q4_hot_dn_nax16_r9", &p_moe_hot_dn_nax16_r9_},
        };
        constexpr size_t N = sizeof(specs) / sizeof(specs[0]);
        std::atomic<size_t> next_i{0};
        std::atomic<bool> ok{true};
        constexpr int NT = 4;
        std::thread workers[NT];
        for (int t = 0; t < NT; ++t) {
            workers[t] = std::thread([&]() {
                while (true) {
                    size_t idx = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= N) break;
                    MMPipeline* p = mm_pipeline_create(ctx_, specs[idx].name);
                    if (!p) {
                        fprintf(stderr, "[engine] Missing pipeline: %s\n", specs[idx].name);
                        ok.store(false, std::memory_order_relaxed);
                    }
                    *specs[idx].dst = p;
                }
            });
        }
        for (int t = 0; t < NT; ++t) workers[t].join();
        return ok.load(std::memory_order_relaxed);
    }

    void alloc_scratch() {
        auto& A = *scratch_arena_;
        constexpr size_t MP = MAX_CHUNK + 128ull; // +128 rows padding for unaligned BM=64/128 direct-device NAX!
        s_ids_        = A.alloc(MP * sizeof(int32_t));
        s_hc_         = A.alloc(MP * Qwen38Config::HC_H * 2ull);
        s_hc_norm_    = A.alloc(MP * Qwen38Config::HC_H * 2ull);
        s_hc_down_    = A.alloc(MP * Qwen38Config::HC_LOWRANK * 2ull);
        s_hc_up_      = A.alloc(MP * Qwen38Config::HC_H * 2ull);
        s_hc_inj_     = A.alloc(MP * 4ull * sizeof(float));
        s_x_          = A.alloc(MP * Qwen38Config::H * 2ull);
        s_blk_out_    = A.alloc(MP * Qwen38Config::H * 2ull);
        s_ple_emb_    = A.alloc(MP * Qwen38Config::H * 2ull);
        s_attn_fused_ = A.alloc(MP * Qwen38Config::GDN_FUSED_DIM * 2ull);
        s_gdn_conv_   = A.alloc(MP * Qwen38Config::GDN_QKV_DIM * 2ull);
        s_attn_out_   = A.alloc(MP * Qwen38Config::GDN_V_DIM * 2ull);
        // Chunkwise WY NAX GDN Prefill scratch (supports both C=32 & C=64!)
        uint32_t max_wy_c32 = (MAX_CHUNK + 31u) / 32u;
        uint32_t max_wy_c64 = (MAX_CHUNK + 63u) / 64u;
        size_t wy128 = (size_t)max_wy_c32 * Qwen38Config::GDN_NV * 32ull * Qwen38Config::GDN_DK * 2ull;
        size_t wy_intra = std::max((size_t)max_wy_c32 * Qwen38Config::GDN_NV * 32ull * 32ull * 2ull,
                                   (size_t)max_wy_c64 * Qwen38Config::GDN_NV * 64ull * 64ull * 2ull);
        s_wy_W_       = A.alloc(wy128);
        s_wy_U_       = A.alloc(wy128);
        s_wy_Q_       = A.alloc(wy128);
        s_wy_K_       = A.alloc(wy128);
        s_wy_intra_   = A.alloc(wy_intra);
        s_wy_cdec_    = A.alloc((size_t)max_wy_c32 * Qwen38Config::GDN_NV * sizeof(float));
        s_idx_scores_ = A.alloc(IDX_SCORES_CAP_FLOATS * sizeof(float)); // Capped at 192 MiB (sub-batched > 24K up to 262K!)
        s_idx_sel_    = A.alloc((size_t)MAX_CHUNK * (Qwen38Config::IDX_BUDGET + 3u) * sizeof(int32_t));
        s_moe_fused_  = A.alloc(MP * Qwen38Config::MOE_FUSED_DIM * 2ull);
        s_sh_mid_     = A.alloc(MP * Qwen38Config::SH_INTER * 2ull);
        s_sh_out_     = A.alloc(MP * Qwen38Config::H * 2ull);
        s_sh_gate_    = A.alloc(MP * sizeof(float));
        s_router_ids_ = A.alloc((size_t)MAX_CHUNK * Qwen38Config::TOP_K * sizeof(uint32_t));
        s_router_w_   = A.alloc((size_t)MAX_CHUNK * Qwen38Config::TOP_K * sizeof(float));
        s_moe_mid_    = A.alloc(((size_t)MAX_CHUNK * Qwen38Config::TOP_K + 128ull) * Qwen38Config::MOE_INTER * 2ull);
        s_moe_out_    = A.alloc(((size_t)MAX_CHUNK * Qwen38Config::TOP_K + 128ull) * Qwen38Config::H * 2ull);
        s_bkt_off_    = A.alloc(513ull * sizeof(uint32_t));
        s_bkt_sort_   = A.alloc((size_t)MAX_CHUNK * Qwen38Config::TOP_K * sizeof(uint32_t));
        s_bkt_tiles_  = A.alloc(8192ull * 8ull);
        s_ind_gu_     = A.alloc(64ull);
        s_ind_dn_     = A.alloc(64ull);
        constexpr uint64_t MAX_DEC_B = 256ull; // Up to 64 concurrent slots x (K=3 + 1) & K=63 PLD! (fits inside 2.75 GiB slab!)
        s_logits_     = A.alloc(MAX_DEC_B * Qwen38Config::VOCAB_SIZE * sizeof(float));
        s_arg_val_    = A.alloc(MAX_DEC_B * 256ull * sizeof(float));
        s_arg_idx_    = A.alloc(MAX_DEC_B * 256ull * sizeof(int32_t));
        s_arg_out_    = A.alloc(MAX_DEC_B * sizeof(int32_t));
        s_top2_v2_    = A.alloc(MAX_DEC_B * 256ull * sizeof(float));
        s_top2_i2_    = A.alloc(MAX_DEC_B * 256ull * sizeof(int32_t));
        s_top2_sum_   = A.alloc(MAX_DEC_B * 256ull * sizeof(float));
        s_top2_out_   = A.alloc(MAX_DEC_B * sizeof(Top2Out));
        s_cand_val_   = A.alloc(MAX_DEC_B * 2048ull * sizeof(float));
        s_cand_id_    = A.alloc(MAX_DEC_B * 2048ull * sizeof(int32_t));
        s_cand_cnt_   = A.alloc(MAX_DEC_B * sizeof(uint32_t));
        s_cand_max_   = A.alloc(MAX_DEC_B * sizeof(float));
        s_mtp_hc_     = A.alloc(MAX_DEC_B * Qwen38Config::HC_H * 2ull);
        s_mtp_e_      = A.alloc(MAX_DEC_B * Qwen38Config::H * 2ull);
        s_mtp_fc_e_   = A.alloc(MAX_DEC_B * Qwen38Config::H * 2ull);
        s_mtp_fc_h_   = A.alloc(MAX_DEC_B * Qwen38Config::HC_H * 2ull);
        s_snap_ple_conv_  = A.alloc(PleLayerState::CONV_ONE);
        s_snap_gdn_conv_  = A.alloc((size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::CONV_ONE);
        s_snap_gdn_state_ = A.alloc((size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::STATE_ONE);
        s_snap_mtp_hc_    = A.alloc((size_t)Qwen38Config::HC_H * 2ull);
        s_pos3d_          = A.alloc(3ull * (MAX_CHUNK + 4ull) * sizeof(int32_t));
        s_mm_pos_         = A.alloc((size_t)MAX_CHUNK * sizeof(int32_t));
        s_mm_pos_mtp_     = A.alloc((size_t)MAX_CHUNK * sizeof(int32_t));
    }

    // --- Primitive Encoders ---

    void encode_embed(uint64_t ids_addr, uint64_t out_addr, uint32_t B, uint32_t num_streams) {
        EmbedParams ep{B, Qwen38Config::H, num_streams};
        uint64_t pa = mm_push_constants(ctx_, &ep, sizeof(ep));
        mm_enc_set_pipeline(ctx_, p_embed_);
        mm_argtable_set_addr(at_, 0, ids_addr);
        mm_argtable_set_addr(at_, 1, w_.embed_tokens.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w_.embed_tokens.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w_.embed_tokens.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, out_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 8u + 127u) / 128u, B, 1, 128, 1, 1);
    }

    void encode_scatter_mm(uint64_t mm_pos_addr, uint64_t mm_emb_addr, uint64_t out_addr,
                           uint32_t num_mm, uint32_t num_streams) {
        if (num_mm == 0u) return;
        ScatterMmParams sp{num_mm, Qwen38Config::H, num_streams, 0u};
        uint64_t pa = mm_push_constants(ctx_, &sp, sizeof(sp));
        mm_enc_set_pipeline(ctx_, p_scatter_mm_);
        mm_argtable_set_addr(at_, 0, mm_pos_addr);
        mm_argtable_set_addr(at_, 1, mm_emb_addr);
        mm_argtable_set_addr(at_, 2, out_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, ((Qwen38Config::H / 4u) + 255u) / 256u, num_mm, 1, 256, 1, 1);
    }

    void encode_rms_grouped(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t B, uint32_t n_groups, uint32_t gsize) {
        RmsGrpParams rp{B, n_groups, gsize, Qwen38Config::RMS_EPS};
        uint64_t pa = mm_push_constants(ctx_, &rp, sizeof(rp));
        mm_enc_set_pipeline(ctx_, p_rms_grp_);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w_addr);
        mm_argtable_set_addr(at_, 2, y_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, n_groups, B, 1, 256, 1, 1);
    }

    void encode_q8_linear(uint64_t x_addr, const QuantLinear& q, uint64_t y_addr,
                          uint32_t B, uint32_t N, uint32_t K, uint32_t flags = 0u) {
        if (q8_nax_r9_ && B >= 33u && (K & 63u) == 0u && (N & 3u) == 0u) {
            Q8NaxParams np{B, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_enc_set_pipeline(ctx_, p_gemm_q8_nax_r9_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) / 64u, (B + 63u) / 64u, 1, 128, 1, 1);
        } else if (q8_sg8_ && B >= 128u) {
            Q8NaxParams np{B, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            MMPipeline* pq8 = (q8_bk128_ && (K & 127u) == 0u)
                            ? (q8_p136_ ? p_gemm_q8_nax128_bk128_p136_ : p_gemm_q8_nax128_bk128_)
                            : (q8_sb8_ ? p_gemm_q8_nax128_sb8_ : p_gemm_q8_nax128_sg8_);
            mm_enc_set_pipeline(ctx_, pq8);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) / 64u, (B + 127u) / 128u, 1, 256, 1, 1);
        } else if (q8_m128_ && B >= 128u && (B & 127u) == 0u && N >= 1792u) {
            Q8NaxParams np{B, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_enc_set_pipeline(ctx_, p_gemm_q8_nax128_m128_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) / 64u, B / 128u, 1, 128, 1, 1);
        } else if (B >= 33u) {
            Q8NaxParams np{B, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_enc_set_pipeline(ctx_, p_gemm_q8_nax128_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) / 64u, (B + 63u) / 64u, 1, 128, 1, 1);
        } else if (B >= 17u) {
            Q8NaxParams np{B, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            if (N <= 2560u && B <= 20u) {
                mm_enc_set_pipeline(ctx_, p_gemm_q8_nax16x32_);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, y_addr);
                mm_argtable_set_addr(at_, 5, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + 31u) / 32u, (B + 15u) / 16u, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gemm_q8_nax32_);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, y_addr);
                mm_argtable_set_addr(at_, 5, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + 63u) / 64u, (B + 31u) / 32u, 1, 128, 1, 1);
            }
        } else if (B >= nax16_min_b_ || (B >= 9u && (uint64_t)N * K > 100000000ull)) {
            Q8NaxParams np{B, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            bool use_32 = (N <= 6144u);
            mm_enc_set_pipeline(ctx_, use_32 ? p_gemm_q8_nax16x32_ : p_gemm_q8_nax16_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, use_32 ? ((N + 31u) / 32u) : ((N + 63u) / 64u), (B + 15u) / 16u, 1, 128, 1, 1);
        } else if (B == 1u) {
            GemvParams gp{1u, N, K, flags};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx_, p_gemv_q8_b1_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) / 8u, 1, 1, 128, 1, 1);
        } else {
            bool use_b8 = (B >= 5u && B <= 16u);
            GemvParams gp{B, N, K, flags | (use_b8 ? 4u : 0u)};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx_, p_gemv_q8_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, q.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, q.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, q.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) / 8u, use_b8 ? ((B + 7u) / 8u) : ((B + 3u) / 4u), 1, 128, 1, 1);
        }
    }

    void encode_q4_draft_head(uint64_t x_addr, uint64_t y_addr, uint32_t B) {
        if (use_q4_draft_nax_r9_ && B >= 8u) {
            Q8NaxParams np{B, Qwen38Weights::DRAFT_VOCAB_N, Qwen38Config::H, 1u};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_enc_set_pipeline(ctx_, p_gemm_q4_draft_nax_r9_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_.draft_head_q4.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w_.draft_head_q4.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w_.draft_head_q4.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (Qwen38Weights::DRAFT_VOCAB_N + 31u) / 32u, (B + 63u) / 64u, 1, 128, 1, 1);
            return;
        }
        GemvParams gp{B, Qwen38Weights::DRAFT_VOCAB_N, Qwen38Config::H, 1u};
        uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
        mm_enc_set_pipeline(ctx_, p_gemv_q4_draft_);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w_.draft_head_q4.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w_.draft_head_q4.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w_.draft_head_q4.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, y_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Weights::DRAFT_VOCAB_N + 15u) / 16u, (B + 3u) / 4u, 1, 128, 1, 1);
    }

    void encode_argmax(uint64_t logits_addr, uint64_t out_addr, uint32_t B,
                       uint32_t V = Qwen38Config::VOCAB_SIZE, uint32_t remap_freq = 0u) {
        constexpr uint32_t NB = 256u;
        ArgmaxParams ap{B, V, NB, remap_freq};
        uint64_t pa = mm_push_constants(ctx_, &ap, sizeof(ap));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_arg_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_arg_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, NB, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_arg_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_arg_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, out_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void encode_top2_conf(uint64_t logits_addr, uint64_t out_addr, uint32_t B,
                          uint32_t V = Qwen38Config::VOCAB_SIZE, uint32_t remap_freq = 0u) {
        constexpr uint32_t NB = 256u;
        ArgmaxParams ap{B, V, NB, remap_freq};
        uint64_t pa = mm_push_constants(ctx_, &ap, sizeof(ap));
        mm_enc_set_pipeline(ctx_, p_top2_1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_arg_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_arg_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_top2_v2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_top2_i2_.gpu_addr);
        mm_argtable_set_addr(at_, 5, s_top2_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 6, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, NB, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_top2_2_);
        mm_argtable_set_addr(at_, 0, s_arg_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_arg_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_top2_v2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_top2_i2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_top2_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 5, out_addr);
        mm_argtable_set_addr(at_, 6, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void encode_cand_filter(uint64_t logits_addr, uint32_t B, uint32_t V, uint32_t remap_freq, float delta_thresh) {
        constexpr uint32_t NB = 256u;
        ArgmaxParams ap{B, V, NB, remap_freq};
        uint64_t pa = mm_push_constants(ctx_, &ap, sizeof(ap));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_arg_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_arg_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, NB, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        CandFilterParams cp{B, V, NB, 2048u, remap_freq, delta_thresh};
        uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
        mm_enc_set_pipeline(ctx_, p_cand_filter_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_arg_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_cand_val_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_cand_id_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_cand_cnt_.gpu_addr);
        mm_argtable_set_addr(at_, 5, s_cand_max_.gpu_addr);
        mm_argtable_set_addr(at_, 6, cpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    inline void build_dist_from_gpu_cands_mt(uint32_t b_idx, const SampleParams& sp, SparseDist& out,
                                             std::vector<std::pair<float, int32_t>>& scratch) const {
        uint32_t cnt = ((const uint32_t*)s_cand_cnt_.cpu_ptr)[b_idx];
        float max_l  = ((const float*)s_cand_max_.cpu_ptr)[b_idx];
        const float* vals  = (const float*)s_cand_val_.cpu_ptr + (size_t)b_idx * 2048ull;
        const int32_t* ids = (const int32_t*)s_cand_id_.cpu_ptr + (size_t)b_idx * 2048ull;
        if (cnt > 0u && cnt < 2048u) {
            build_filtered_dist_cands(vals, ids, cnt, max_l, sp, out, scratch);
        } else {
            build_filtered_dist((const float*)s_logits_.cpu_ptr + (size_t)b_idx * Qwen38Config::VOCAB_SIZE,
                                Qwen38Config::VOCAB_SIZE, sp, out, scratch);
        }
    }

    inline void build_dist_from_gpu_cands(uint32_t b_idx, const SampleParams& sp, SparseDist& out) {
        build_dist_from_gpu_cands_mt(b_idx, sp, out, samp_scratch_);
    }

    // GatedResidual Hyper-Connection Read:
    // fuse_prev_mode: 0 = none, 1 = inject s_blk_out_, 2 = fused MoE combine (s_moe_out_ + s_sh_out_) + inject + norm!
    void encode_hc_read(const GatedResidualWeights& hc, uint32_t B, bool has_inject,
                        uint64_t hc_addr = 0, int fuse_prev_mode = 0) {
        if (hc_addr == 0) hc_addr = s_hc_.gpu_addr;
        const bool did_fused_inj_proj = hc_fuse_inj_ && (B >= 128u) && (fuse_prev_mode != 2);
        if (did_fused_inj_proj) {
            uint32_t fl = ((fuse_prev_mode == 1 || fuse_prev_mode == 3) ? 1u : 0u)
                        | ((fuse_prev_mode == 3) ? 2u : 0u)
                        | (has_inject ? 4u : 0u);
            HcFusedProjParams fp{B, fl, Qwen38Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx_, p_hc_inj_norm_proj_1tg_);
            mm_argtable_set_addr(at_, 0, hc_addr);
            mm_argtable_set_addr(at_, 1, (fuse_prev_mode == 3) ? s_attn_fused_.gpu_addr : s_blk_out_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hc_inj_.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.hc_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 5, has_inject ? hc.block_inject.gpu_addr : s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 1, B, 1, 256, 1, 1);
        } else if (fuse_prev_mode == 3) {
            HcInjectNormParams inp{B, 1u, Qwen38Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &inp, sizeof(inp));
            mm_enc_set_pipeline(ctx_, p_hc_inj_f32_norm_);
            mm_argtable_set_addr(at_, 0, hc_addr);
            mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr); // F32 accumulator from atomic MoE down!
            mm_argtable_set_addr(at_, 2, s_hc_inj_.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.hc_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, B, 1, 256, 1, 1);
        } else if (fuse_prev_mode == 2) {
            HcInjectNormParams inp{B, Qwen38Config::TOP_K, Qwen38Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &inp, sizeof(inp));
            mm_enc_set_pipeline(ctx_, p_hc_inj_moe_norm_);
            mm_argtable_set_addr(at_, 0, hc_addr);
            mm_argtable_set_addr(at_, 1, s_moe_out_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_sh_out_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_sh_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_hc_inj_.gpu_addr);
            mm_argtable_set_addr(at_, 6, hc.hc_norm.gpu_addr);
            mm_argtable_set_addr(at_, 7, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 8, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, B, 1, 256, 1, 1);
        } else if (fuse_prev_mode == 1) {
            HcInjectNormParams inp{B, 1u, Qwen38Config::RMS_EPS};
            uint64_t pa = mm_push_constants(ctx_, &inp, sizeof(inp));
            mm_enc_set_pipeline(ctx_, p_hc_inj_norm_);
            mm_argtable_set_addr(at_, 0, hc_addr);
            mm_argtable_set_addr(at_, 1, s_blk_out_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hc_inj_.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.hc_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 4, B, 1, 256, 1, 1);
        } else {
            encode_rms_grouped(hc_addr, hc.hc_norm.gpu_addr, s_hc_norm_.gpu_addr, B, 4u, Qwen38Config::H);
        }
        mm_enc_barrier(ctx_);

        if (B < hc_nax_min_b_) {
            HcMixDownParams mdp{B, has_inject ? 1u : 0u};
            uint64_t mdpa = mm_push_constants(ctx_, &mdp, sizeof(mdp));
            mm_enc_set_pipeline(ctx_, p_hc_mix_down_);
            mm_argtable_set_addr(at_, 0, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, hc.mix_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, hc.mix_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.mix_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, has_inject ? hc.block_inject.gpu_addr : s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_hc_down_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_hc_inj_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mdpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 320u + (has_inject ? 4u : 0u), (B + 3u) / 4u, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            uint64_t upa = mm_push_constants(ctx_, &B, sizeof(B));
            mm_enc_set_pipeline(ctx_, p_hc_mix_up_red_);
            mm_argtable_set_addr(at_, 0, s_hc_down_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 2, hc.mix_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.mix_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, hc.mix_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 6, upa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 320u, (B + 3u) / 4u, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            return;
        }

        // Prefill NAX path (B >= 17)
        encode_q8_linear(s_hc_norm_.gpu_addr, hc.mix_down, s_hc_down_.gpu_addr, B, Qwen38Config::HC_LOWRANK, Qwen38Config::HC_H, 2u);
        if (has_inject && !did_fused_inj_proj) {
            uint64_t pa = mm_push_constants(ctx_, &B, sizeof(B));
            mm_enc_set_pipeline(ctx_, hc_inj_1tg_ ? p_hc_inj_proj_1tg_ : p_hc_inj_proj_);
            mm_argtable_set_addr(at_, 0, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, hc.block_inject.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hc_inj_.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, hc_inj_1tg_ ? 1u : 4u, B, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);

        if (hc_nax_db_ && B >= 16u) {
            uint64_t upa = mm_push_constants(ctx_, &B, sizeof(B));
            mm_enc_set_pipeline(ctx_, hc_sb8_ ? (hc_p72_ ? p_hc_mix_up_red_nax64_sb_p72_ : p_hc_mix_up_red_nax64_sb_) : p_hc_mix_up_red_nax64_);
            mm_argtable_set_addr(at_, 0, s_hc_down_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 2, hc.mix_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.mix_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, hc.mix_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 6, upa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 40u, (B + 63u) / 64u, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            return;
        }
        if (B >= 32u && (B & 31u) == 0u) {
            // Move 37 R3: Fused Zero-smA NAX HC mix_up + reduce (-8.14 GB DRAM, -97 dispatches/barriers at B=2048!)
            uint64_t upa = mm_push_constants(ctx_, &B, sizeof(B));
            mm_enc_set_pipeline(ctx_, p_hc_mix_up_red_nax_);
            mm_argtable_set_addr(at_, 0, s_hc_down_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_hc_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 2, hc.mix_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, hc.mix_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, hc.mix_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 6, upa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 40u, B / 32u, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            return;
        }

        encode_q8_linear(s_hc_down_.gpu_addr, hc.mix_up, s_hc_up_.gpu_addr, B, Qwen38Config::HC_H, Qwen38Config::HC_LOWRANK, 0u);
        mm_enc_barrier(ctx_);

        uint64_t pa = mm_push_constants(ctx_, &B, sizeof(B));
        mm_enc_set_pipeline(ctx_, p_hc_reduce_);
        mm_argtable_set_addr(at_, 0, s_hc_norm_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_hc_up_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_x_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void encode_hc_inject(uint32_t B, uint64_t hc_addr = 0) {
        if (hc_addr == 0) hc_addr = s_hc_.gpu_addr;
        uint64_t pa = mm_push_constants(ctx_, &B, sizeof(B));
        mm_enc_set_pipeline(ctx_, p_hc_inject_add_);
        mm_argtable_set_addr(at_, 0, hc_addr);
        mm_argtable_set_addr(at_, 1, s_blk_out_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_hc_inj_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    // Layer-1 PLE (reuses s_hc_norm_, s_x_, s_hc_up_, s_gdn_conv_ as zero-cost scratch before Layer-1 attn_hc!)
    void encode_ple_layer1(const int* slot_ids, uint32_t n_slots, uint32_t k_per_slot, bool do_snap, uint32_t tree_br0_len = 0u, uint32_t snap_local = 0u) {
        if (!w_.ple.loaded) return;
        const uint32_t B = n_slots * k_per_slot;
        // key_proj [10240, 2560] -> s_hc_norm_ and value_proj [2560, 2560] -> s_x_ are independent!
        encode_q8_linear(s_ple_emb_.gpu_addr, w_.ple.key_proj,   s_hc_norm_.gpu_addr, B, Qwen38Config::HC_H, Qwen38Config::H, 0u);
        encode_q8_linear(s_ple_emb_.gpu_addr, w_.ple.value_proj, s_x_.gpu_addr,       B, Qwen38Config::H,    Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        uint64_t pa = mm_push_constants(ctx_, &B, sizeof(B));
        mm_enc_set_pipeline(ctx_, p_ple_gate_);
        mm_argtable_set_addr(at_, 0, s_hc_norm_.gpu_addr); // k_raw
        mm_argtable_set_addr(at_, 1, s_x_.gpu_addr);       // v_in
        mm_argtable_set_addr(at_, 2, s_hc_.gpu_addr);      // hc_in
        mm_argtable_set_addr(at_, 3, w_.ple.norm_key.gpu_addr);
        mm_argtable_set_addr(at_, 4, w_.ple.norm_query.gpu_addr);
        mm_argtable_set_addr(at_, 5, w_.ple.norm_conv.gpu_addr);
        mm_argtable_set_addr(at_, 6, s_hc_up_.gpu_addr);   // gv_out
        mm_argtable_set_addr(at_, 7, s_gdn_conv_.gpu_addr);// gv_norm_out
        mm_argtable_set_addr(at_, 8, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, 4, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        if (n_slots == 1u && !do_snap && snap_local >= 32u && snap_local + 2u <= k_per_slot) {
            KVCacheSlot& kv = slots_[slot_ids[0]];
            auto disp_ple = [&](uint32_t r0, uint32_t len) {
                uint64_t row_off = (uint64_t)r0 * Qwen38Config::HC_H * 2ull;
                PleConvParams cp{len, Qwen38Config::HC_H, (uint32_t)kv.ple.cur, PleLayerState::RING_SLOTS, 0u, 0u};
                uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx_, p_ple_conv_);
                mm_argtable_set_addr(at_, 0, s_hc_up_.gpu_addr + row_off);
                mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + row_off);
                mm_argtable_set_addr(at_, 2, w_.ple.conv1d.gpu_addr);
                mm_argtable_set_addr(at_, 3, kv.ple.conv_ring.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_hc_.gpu_addr + row_off);
                mm_argtable_set_addr(at_, 5, cpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::HC_H / 64u, 1, 1, 64, 1, 1);
            };
            disp_ple(0u, snap_local);
            mm_enc_barrier(ctx_);
            mm_enc_copy_buf(ctx_, kv.ple.conv_ring.buf, kv.ple.conv_ring.offset + (size_t)kv.ple.cur * PleLayerState::CONV_ONE,
                            s_snap_ple_conv_.buf, s_snap_ple_conv_.offset, PleLayerState::CONV_ONE);
            mm_enc_barrier(ctx_);
            disp_ple(snap_local, k_per_slot - snap_local);
            mm_enc_barrier(ctx_);
            return;
        }

        mm_enc_set_pipeline(ctx_, p_ple_conv_);
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            uint64_t row_off = (uint64_t)si * k_per_slot * Qwen38Config::HC_H * 2ull;
            PleConvParams cp{k_per_slot, Qwen38Config::HC_H, (uint32_t)kv.ple.cur, PleLayerState::RING_SLOTS, do_snap ? 1u : 0u, tree_br0_len};
            uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
            mm_argtable_set_addr(at_, 0, s_hc_up_.gpu_addr + row_off);
            mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + row_off);
            mm_argtable_set_addr(at_, 2, w_.ple.conv1d.gpu_addr);
            mm_argtable_set_addr(at_, 3, kv.ple.conv_ring.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_hc_.gpu_addr + row_off);
            mm_argtable_set_addr(at_, 5, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::HC_H / 64u, 1, 1, 64, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    // GDN stateful ops for ONE slot slice (offset `row0`, length `B_sub`)
    // For B_sub <= 6 (do_snap): FUSED gdn_conv_delta_fused (with 2-branch speculative tree support!)
    void encode_gdn_state_ops(KVCacheSlot& kv, uint32_t layer_idx, uint32_t row0, uint32_t B_sub, bool do_snap, uint32_t tree_br0_len = 0u, uint32_t chk_r = 0u) {
        const auto& gw = w_.layers[layer_idx].gdn;
        const uint32_t gi = (uint32_t)w_.layers[layer_idx].gdn_idx;
        auto& gs = kv.gdn[gi];
        uint64_t fused_off = (uint64_t)row0 * Qwen38Config::GDN_FUSED_DIM * 2ull;
        uint64_t conv_off  = (uint64_t)row0 * Qwen38Config::GDN_QKV_DIM * 2ull;
        uint64_t out_off   = (uint64_t)row0 * Qwen38Config::GDN_V_DIM * 2ull;

        if (B_sub == 1u || (do_snap && B_sub <= 6u)) {
            GdnDeltaParams dp{B_sub, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                              Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                              (uint32_t)gs.cur, kv.ring_slots, 1u, tree_br0_len,
                              1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
            uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
            mm_enc_set_pipeline(ctx_, p_gdn_conv_delta_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, gw.conv1d.gpu_addr);
            mm_argtable_set_addr(at_, 2, gs.conv_ring.gpu_addr);
            mm_argtable_set_addr(at_, 3, gw.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 4, gw.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 5, gs.state_ring.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr + out_off);
            mm_argtable_set_addr(at_, 7, dpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 4u, Qwen38Config::GDN_NV, 1, 128, 1, 1);
            return;
        }

        GdnConvParams cp{B_sub, Qwen38Config::GDN_QKV_DIM, Qwen38Config::GDN_FUSED_DIM,
                         (uint32_t)gs.cur, kv.ring_slots, do_snap ? 1u : 0u};
        uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
        if (!do_snap && B_sub >= 32u) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_pf_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + conv_off);
            mm_argtable_set_addr(at_, 2, gw.conv1d.gpu_addr);
            mm_argtable_set_addr(at_, 3, gs.conv_ring.gpu_addr);
            mm_argtable_set_addr(at_, 4, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_QKV_DIM / 64u, (B_sub + 31u) / 32u, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_gdn_conv_tail_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, gs.conv_ring.gpu_addr);
            mm_argtable_set_addr(at_, 2, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_QKV_DIM / 64u, 1, 1, 64, 1, 1);
            // conv_tail writes only gs.conv_ring (disjoint from s_gdn_conv_/s_wy_*) -> overlaps with wy_prep (-36 barriers/chunk)!
            if (B_sub < 64u) mm_enc_barrier(ctx_);
        } else {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + conv_off);
            mm_argtable_set_addr(at_, 2, gw.conv1d.gpu_addr);
            mm_argtable_set_addr(at_, 3, gs.conv_ring.gpu_addr);
            mm_argtable_set_addr(at_, 4, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_QKV_DIM / 64u, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
        }

        if (!do_snap && B_sub >= 64u) {
            if (gdn_c64_ && B_sub >= 128u) {
                // Chunkwise Parallel WY Hardware NAX GDN Prefill (C=64, 12 KB Direct-Device, HALF chunks!)
                uint32_t n_chunks = (B_sub + 63u) / 64u;
                GdnWyParams wp{B_sub, n_chunks, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV,
                               Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                               (uint32_t)gs.cur, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                uint64_t wpa = mm_push_constants(ctx_, &wp, sizeof(wp));
                mm_enc_set_pipeline(ctx_, p_gdn_wy_prep64_);
                mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr + conv_off);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + fused_off);
                mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_wy_W_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_wy_U_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_wy_Q_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_wy_K_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_wy_intra_.gpu_addr);
                mm_argtable_set_addr(at_, 9, s_wy_cdec_.gpu_addr);
                mm_argtable_set_addr(at_, 10, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, n_chunks, Qwen38Config::GDN_NV, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_gdn_wy_scan64_);
                mm_argtable_set_addr(at_, 0, s_wy_W_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_wy_U_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_wy_Q_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_wy_K_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_wy_intra_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_wy_cdec_.gpu_addr);
                mm_argtable_set_addr(at_, 6, gs.state_ring.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_attn_out_.gpu_addr + out_off);
                mm_argtable_set_addr(at_, 8, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 32u, Qwen38Config::GDN_NV, 1, 128, 1, 1);
            } else {
                // Chunkwise Parallel WY Hardware NAX GDN Prefill (C=32: baseline 20KB vs Direct-Device 10KB!)
                uint32_t n_chunks = (B_sub + 31u) / 32u;
                GdnWyParams wp{B_sub, n_chunks, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV,
                               Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                               (uint32_t)gs.cur, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                uint64_t wpa = mm_push_constants(ctx_, &wp, sizeof(wp));
                mm_enc_set_pipeline(ctx_, gdn_wy_v2_ ? (gdn_p136_ ? p_gdn_wy_prep32_v2_p136_ : p_gdn_wy_prep32_v2_) : (gdn_dd32_ ? p_gdn_wy_prep32f_ : p_gdn_wy_prep_));
                mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr + conv_off);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + fused_off);
                mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_wy_W_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_wy_U_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_wy_Q_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_wy_K_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_wy_intra_.gpu_addr);
                mm_argtable_set_addr(at_, 9, s_wy_cdec_.gpu_addr);
                mm_argtable_set_addr(at_, 10, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, n_chunks, Qwen38Config::GDN_NV, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                MMPipeline* p_scan = gdn_dv16_ ? p_gdn_wy_scan32dv16_
                                   : (gdn_dd32_ ? (gdn_p136_ ? p_gdn_wy_scan32dd_p136_ : p_gdn_wy_scan32dd_) : p_gdn_wy_scan_);
                mm_enc_set_pipeline(ctx_, p_scan);
                mm_argtable_set_addr(at_, 0, s_wy_W_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_wy_U_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_wy_Q_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_wy_K_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_wy_intra_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_wy_cdec_.gpu_addr);
                mm_argtable_set_addr(at_, 6, gs.state_ring.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_attn_out_.gpu_addr + out_off);
                mm_argtable_set_addr(at_, 8, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gdn_dv16_ ? (Qwen38Config::GDN_DV / 16u) : (Qwen38Config::GDN_DV / 32u), Qwen38Config::GDN_NV, 1, 128, 1, 1);
            }
        } else if (!do_snap && B_sub >= 16u) {
            GdnDeltaPrefillParams dp{B_sub, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                                     Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                                     (uint32_t)gs.cur, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
            uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
            mm_enc_set_pipeline(ctx_, p_gdn_delta_pf_);
            mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr + conv_off);
            mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 4, gs.state_ring.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + out_off);
            mm_argtable_set_addr(at_, 6, dpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 16u, Qwen38Config::GDN_NV, 1, 128, 1, 1);
        } else {
            GdnDeltaParams dp{B_sub, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                              Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                              (uint32_t)gs.cur, kv.ring_slots, do_snap ? 1u : 0u, tree_br0_len,
                              1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
            uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
            mm_enc_set_pipeline(ctx_, p_gdn_delta_);
            mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr + conv_off);
            mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 4, gs.state_ring.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + out_off);
            mm_argtable_set_addr(at_, 6, dpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 4u, Qwen38Config::GDN_NV, 1, 128, 1, 1);
        }
    }

    // Move 37 R5: Batched Zero-Barrier GDN State Ops across `n_slots` concurrent streams!
    // Splits conv1d and delta_step into 2 loops across ALL slots -> eliminates (n_slots-1)*36 barriers/step
    // (252 barriers on c8, 540 barriers on c16!) and saturates all 80 M5 Ultra GPU cores!
    void encode_gdn_slots_batched(uint32_t layer_idx, const int* slot_ids, const uint32_t* row_off,
                                  const uint32_t* n_tok, uint32_t n_slots, bool do_snap, uint32_t tree_br0_len = 0u) {
        if (n_slots == 1u) {
            encode_gdn_state_ops(slots_[slot_ids[0]], layer_idx, row_off[0], n_tok[0], do_snap, tree_br0_len);
            return;
        }
        const auto& gw = w_.layers[layer_idx].gdn;
        const int gdn_idx = w_.layers[layer_idx].gdn_idx;

        bool all_b1 = !do_snap && tree_br0_len == 0u;
        bool all_small = (tree_br0_len == 0u);
        uint32_t max_nt = 0u;
        for (uint32_t si = 0; si < n_slots; ++si) {
            if (n_tok[si] != 1u) all_b1 = false;
            if (n_tok[si] >= 32u) all_small = false;
            if (n_tok[si] > max_nt) max_nt = n_tok[si];
        }

        // Move 37 R8: Zero-Blit 3D Ragged Single-Dispatch GDN across ALL c2..c64 slots!
        if (r8_ragged_3d_ && tree_br0_len == 0u) {
            if (all_b1 || (n_slots >= 6u && do_snap && max_nt <= 6u)) {
                // Decode / Verify: ONE fused conv+delta 3D dispatch replaces 2..4608 dispatches + 36 barriers/step!
                RaggedGdnSlotHost hslots[MAX_SLOTS];
                for (uint32_t si = 0; si < n_slots; ++si) {
                    const KVCacheSlot& kv = slots_[slot_ids[si]];
                    const auto& gs = kv.gdn[gdn_idx];
                    hslots[si] = {gs.conv_ring.gpu_addr, gs.state_ring.gpu_addr, row_off[si], n_tok[si], (uint32_t)gs.cur, kv.ring_slots};
                }
                RaggedGdnParamsHost gp{n_slots, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                                       Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                                       Qwen38Config::GDN_QKV_DIM, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                uint64_t sa = mm_push_constants(ctx_, hslots, (size_t)n_slots * sizeof(RaggedGdnSlotHost));
                uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_gdn_conv_delta_r3d_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, gw.conv1d.gpu_addr);
                mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, sa);
                mm_argtable_set_addr(at_, 6, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 4u, Qwen38Config::GDN_NV, n_slots, 128, 1, 1);
                return;
            }
            if (!do_snap && !all_b1 && max_nt <= 512u) {
                // Multi-Slot Cold Prefill: 2 single-dispatch 3D kernels eliminate ALL 1,152..2,304 serial barriers!
                RaggedGdnSlotHost hslots[MAX_SLOTS];
                for (uint32_t si = 0; si < n_slots; ++si) {
                    const KVCacheSlot& kv = slots_[slot_ids[si]];
                    const auto& gs = kv.gdn[gdn_idx];
                    hslots[si] = {gs.conv_ring.gpu_addr, gs.state_ring.gpu_addr, row_off[si], n_tok[si], (uint32_t)gs.cur, kv.ring_slots};
                }
                RaggedGdnParamsHost gp{n_slots, Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                                       Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                                       Qwen38Config::GDN_QKV_DIM, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                uint64_t sa = mm_push_constants(ctx_, hslots, (size_t)n_slots * sizeof(RaggedGdnSlotHost));
                uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_gdn_conv_r3d_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr);
                mm_argtable_set_addr(at_, 2, gw.conv1d.gpu_addr);
                mm_argtable_set_addr(at_, 3, sa);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_QKV_DIM / 64u, 1, n_slots, 64, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_gdn_delta_pf_r3d_);
                mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, sa);
                mm_argtable_set_addr(at_, 6, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 16u, Qwen38Config::GDN_NV, n_slots, 128, 1, 1);
                return;
            }
        }

        if (all_b1) {
            for (uint32_t si = 0; si < n_slots; ++si) {
                encode_gdn_state_ops(slots_[slot_ids[si]], layer_idx, row_off[si], 1u, false, 0u);
            }
            return;
        }

        if (all_small) {
            // Pass 1: ALL slots run conv1d in parallel (disjoint rows + disjoint conv_rings!)
            mm_enc_set_pipeline(ctx_, p_gdn_conv_);
            for (uint32_t si = 0; si < n_slots; ++si) {
                auto& gs = slots_[slot_ids[si]].gdn[gdn_idx];
                uint64_t fused_off = (uint64_t)row_off[si] * Qwen38Config::GDN_FUSED_DIM * 2ull;
                uint64_t conv_off  = (uint64_t)row_off[si] * Qwen38Config::GDN_QKV_DIM   * 2ull;
                GdnConvParams cp{n_tok[si], Qwen38Config::GDN_QKV_DIM, Qwen38Config::GDN_FUSED_DIM,
                                 (uint32_t)gs.cur, slots_[slot_ids[si]].ring_slots, do_snap ? 1u : 0u};
                uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
                mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + conv_off);
                mm_argtable_set_addr(at_, 2, gw.conv1d.gpu_addr);
                mm_argtable_set_addr(at_, 3, gs.conv_ring.gpu_addr);
                mm_argtable_set_addr(at_, 4, cpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_QKV_DIM / 64u, 1, 1, 64, 1, 1);
            }
            mm_enc_barrier(ctx_);
            // Pass 2: ALL slots run delta recurrence in parallel (disjoint rows + disjoint state_rings!)
            for (uint32_t si = 0; si < n_slots; ++si) {
                auto& gs = slots_[slot_ids[si]].gdn[gdn_idx];
                uint64_t fused_off = (uint64_t)row_off[si] * Qwen38Config::GDN_FUSED_DIM * 2ull;
                uint64_t conv_off  = (uint64_t)row_off[si] * Qwen38Config::GDN_QKV_DIM   * 2ull;
                uint64_t out_off   = (uint64_t)row_off[si] * Qwen38Config::GDN_V_DIM     * 2ull;
                if (!do_snap && n_tok[si] >= 16u) {
                    GdnDeltaPrefillParams dp{n_tok[si], Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                                             Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                                             (uint32_t)gs.cur, 1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                    uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
                    mm_enc_set_pipeline(ctx_, p_gdn_delta_pf_);
                    mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr + conv_off);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + fused_off);
                    mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
                    mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 4, gs.state_ring.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + out_off);
                    mm_argtable_set_addr(at_, 6, dpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 16u, Qwen38Config::GDN_NV, 1, 128, 1, 1);
                } else {
                    GdnDeltaParams dp{n_tok[si], Qwen38Config::GDN_NK, Qwen38Config::GDN_NV, Qwen38Config::GDN_DK, Qwen38Config::GDN_DV,
                                      Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM + Qwen38Config::GDN_Z_DIM,
                                      (uint32_t)gs.cur, slots_[slot_ids[si]].ring_slots, do_snap ? 1u : 0u, 0u,
                                      1.0f / std::sqrt((float)Qwen38Config::GDN_DK)};
                    uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
                    mm_enc_set_pipeline(ctx_, p_gdn_delta_);
                    mm_argtable_set_addr(at_, 0, s_gdn_conv_.gpu_addr + conv_off);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + fused_off);
                    mm_argtable_set_addr(at_, 2, gw.A_log.gpu_addr);
                    mm_argtable_set_addr(at_, 3, gw.dt_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 4, gs.state_ring.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + out_off);
                    mm_argtable_set_addr(at_, 6, dpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::GDN_DV / 4u, Qwen38Config::GDN_NV, 1, 128, 1, 1);
                }
            }
            return;
        }

        // Long cold prefill fallback (>= 32 tokens; barrier between slots if >= 64 uses shared s_wy_*)
        for (uint32_t si = 0; si < n_slots; ++si) {
            encode_gdn_state_ops(slots_[slot_ids[si]], layer_idx, row_off[si], n_tok[si], do_snap, tree_br0_len);
            if (!do_snap && n_tok[si] >= 64u && si + 1u < n_slots) mm_enc_barrier(ctx_);
        }
    }

    // Full GDN Layer across `n_slots` (each with `k_per_slot` tokens)
    void encode_gdn_layer(uint32_t layer_idx, const int* slot_ids, uint32_t n_slots, uint32_t k_per_slot, bool do_snap, uint32_t tree_br0_len = 0u, uint32_t snap_local = 0u) {
        const uint32_t B = n_slots * k_per_slot;
        const auto& gw = w_.layers[layer_idx].gdn;

        encode_q8_linear(s_x_.gpu_addr, gw.in_proj_fused, s_attn_fused_.gpu_addr, B, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        if (n_slots == 1u && !do_snap && snap_local >= 32u && snap_local + 2u <= k_per_slot) {
            KVCacheSlot& kv = slots_[slot_ids[0]];
            uint32_t gi = (uint32_t)w_.layers[layer_idx].gdn_idx;
            encode_gdn_state_ops(kv, layer_idx, 0u, snap_local, false, 0u);
            mm_enc_barrier(ctx_);
            mm_enc_copy_buf(ctx_, kv.gdn[gi].conv_ring.buf,  kv.gdn[gi].conv_ring.offset  + (size_t)kv.gdn[gi].cur * GdnLayerState::CONV_ONE,
                            s_snap_gdn_conv_.buf,  s_snap_gdn_conv_.offset  + (size_t)gi * GdnLayerState::CONV_ONE,  GdnLayerState::CONV_ONE);
            mm_enc_copy_buf(ctx_, kv.gdn[gi].state_ring.buf, kv.gdn[gi].state_ring.offset + (size_t)kv.gdn[gi].cur * GdnLayerState::STATE_ONE,
                            s_snap_gdn_state_.buf, s_snap_gdn_state_.offset + (size_t)gi * GdnLayerState::STATE_ONE, GdnLayerState::STATE_ONE);
            mm_enc_barrier(ctx_);
            encode_gdn_state_ops(kv, layer_idx, snap_local, k_per_slot - snap_local, false, 0u);
        } else {
            uint32_t row_off[MAX_SLOTS], n_tok[MAX_SLOTS];
            for (uint32_t si = 0; si < n_slots; ++si) { row_off[si] = si * k_per_slot; n_tok[si] = k_per_slot; }
            encode_gdn_slots_batched(layer_idx, slot_ids, row_off, n_tok, n_slots, do_snap, tree_br0_len);
        }
        mm_enc_barrier(ctx_);

        GdnNormParams np{B, Qwen38Config::GDN_NV, Qwen38Config::GDN_DV, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM, Qwen38Config::RMS_EPS};
        uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
        mm_enc_set_pipeline(ctx_, gdn_norm_v4_ ? p_gdn_norm_v4_ : p_gdn_norm_);
        mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
        mm_argtable_set_addr(at_, 2, gw.norm.gpu_addr);
        mm_argtable_set_addr(at_, 3, npa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, gdn_norm_v4_ ? (Qwen38Config::GDN_NV / 4u) : Qwen38Config::GDN_NV, B, 1, 128, 1, 1);
        mm_enc_barrier(ctx_);

        encode_q8_linear(s_attn_out_.gpu_addr, gw.out_proj, s_blk_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::GDN_V_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    // QSA Attention + Compressed Indexer for ONE slot slice (works for both 12 backbone QSA layers AND MTP QSA!)
    void encode_qsa_slot_ops(const QsaWeights& qw, QsaLayerCache& qc, const KVCacheSlot& kv,
                             uint32_t start_pos, uint32_t row0, uint32_t B_sub,
                             bool kv_only = false, uint32_t tree_br0_len = 0u, uint32_t tree_fork_pos = 0xFFFFFFFFu,
                             const MropeCtx* mrope = nullptr) {
        uint64_t fused_off = (uint64_t)row0 * Qwen38Config::QSA_FUSED_DIM * 2ull;
        uint64_t out_off   = (uint64_t)row0 * Qwen38Config::QSA_OUT_DIM * 2ull;
        const bool use_mrope = (mrope != nullptr && mrope->active());
        const int32_t rope_off = kv.rope_pos_offset;

        constexpr uint32_t DENSE_LIM = Qwen38Config::IDX_BUDGET + 3u; // 2051 -> pos < 2051 has avail_grp <= 512!
        uint32_t max_pos_pre = (tree_br0_len > 0u)
                               ? std::max(start_pos + tree_br0_len - 1u, tree_fork_pos + (B_sub - tree_br0_len))
                               : (start_pos + B_sub - 1u);
        uint32_t total_grp_pre = (max_pos_pre + 1u) / 4u;
        uint32_t dense_n_pre = (start_pos < DENSE_LIM) ? std::min(B_sub, DENSE_LIM - start_pos) : 0u;
        uint32_t sp_n_pre    = B_sub - dense_n_pre;
        bool use_q_pack = !kv_only && !use_mrope && B_sub >= 16u && tree_br0_len == 0u
                          && total_grp_pre > Qwen38Config::IDX_GROUP_BUDGET && sp_n_pre > 128u
                          && (qsa_2tok_sp_ && total_grp_pre <= 8192u);
        uint32_t sp_pad = (sp_n_pre + 1u) / 2u;

        if (use_mrope) {
            QsaMropePrepParams pp{B_sub, start_pos, Qwen38Config::QSA_FUSED_DIM, mrope->base_pos, mrope->stride, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
            uint64_t ppa = mm_push_constants(ctx_, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx_, p_qsa_prep_mrope_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, qw.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, qw.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, qw.idx_q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, qc.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 5, qc.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 6, qc.idx_k_raw.gpu_addr);
            mm_argtable_set_addr(at_, 7, mrope->pos3d_addr);
            mm_argtable_set_addr(at_, 8, ppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31, B_sub, 1, 128, 1, 1);
        } else if (use_q_pack) {
            QsaPrepPackParams pp{B_sub, start_pos, Qwen38Config::QSA_FUSED_DIM, dense_n_pre, sp_pad, rope_off, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
            uint64_t ppa = mm_push_constants(ctx_, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx_, p_qsa_prep_pack_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, qw.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, qw.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, qw.idx_q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, qc.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 5, qc.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 6, qc.idx_k_raw.gpu_addr);
            mm_argtable_set_addr(at_, 7, s_moe_out_.gpu_addr); // idle 210 MB scratch!
            mm_argtable_set_addr(at_, 8, ppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31, B_sub, 1, 128, 1, 1);
        } else {
            QsaPrepParams pp{B_sub, start_pos, Qwen38Config::QSA_FUSED_DIM, tree_br0_len, tree_fork_pos, rope_off, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
            uint64_t ppa = mm_push_constants(ctx_, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx_, p_qsa_prep_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, qw.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, qw.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, qw.idx_q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, qc.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 5, qc.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 6, qc.idx_k_raw.gpu_addr);
            mm_argtable_set_addr(at_, 7, ppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31, B_sub, 1, 128, 1, 1);
        }

        // Compress any newly completed 4-token groups into idx_k_comp! (For tree, only compress up to fork+1!)
        uint32_t comp_end_pos = (tree_br0_len > 0u) ? (tree_fork_pos + 1u) : (start_pos + B_sub);
        uint32_t g_start = start_pos / 4u;
        uint32_t g_end   = comp_end_pos / 4u;
        if (g_end > g_start) {
            mm_enc_barrier(ctx_);
            if (use_mrope) {
                IdxCompMropeParams icp{g_start, g_end - g_start, mrope->base_pos, mrope->stride, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                uint64_t icpa = mm_push_constants(ctx_, &icp, sizeof(icp));
                mm_enc_set_pipeline(ctx_, p_idx_comp_mrope_);
                mm_argtable_set_addr(at_, 0, qc.idx_k_raw.gpu_addr);
                mm_argtable_set_addr(at_, 1, qw.idx_k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.idx_k_comp.gpu_addr);
                mm_argtable_set_addr(at_, 3, mrope->pos3d_addr);
                mm_argtable_set_addr(at_, 4, icpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, g_end - g_start, 1, 1, 128, 1, 1);
            } else if (kv.has_tail_grp_pos3d && kv.tail_grp_idx >= g_start && kv.tail_grp_idx < g_end) {
                // Exact 3D M-RoPE for boundary incomplete group from multimodal prefill, then 1D offset for any subsequent groups
                uint64_t tp_addr = mm_push_constants(ctx_, kv.tail_grp_pos3d, 3u * sizeof(int32_t));
                IdxCompMropeParams icm{kv.tail_grp_idx, 1u, kv.tail_grp_idx * 4u, 1u, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                uint64_t icma = mm_push_constants(ctx_, &icm, sizeof(icm));
                mm_enc_set_pipeline(ctx_, p_idx_comp_mrope_);
                mm_argtable_set_addr(at_, 0, qc.idx_k_raw.gpu_addr);
                mm_argtable_set_addr(at_, 1, qw.idx_k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.idx_k_comp.gpu_addr);
                mm_argtable_set_addr(at_, 3, tp_addr);
                mm_argtable_set_addr(at_, 4, icma);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 128, 1, 1);
                if (g_end > kv.tail_grp_idx + 1u) {
                    IdxCompParams icp{kv.tail_grp_idx + 1u, g_end - (kv.tail_grp_idx + 1u), rope_off, 0u, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                    uint64_t icpa = mm_push_constants(ctx_, &icp, sizeof(icp));
                    mm_enc_set_pipeline(ctx_, p_idx_comp_);
                    mm_argtable_set_addr(at_, 0, qc.idx_k_raw.gpu_addr);
                    mm_argtable_set_addr(at_, 1, qw.idx_k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.idx_k_comp.gpu_addr);
                    mm_argtable_set_addr(at_, 3, icpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, g_end - (kv.tail_grp_idx + 1u), 1, 1, 128, 1, 1);
                }
            } else {
                IdxCompParams icp{g_start, g_end - g_start, rope_off, 0u, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                uint64_t icpa = mm_push_constants(ctx_, &icp, sizeof(icp));
                mm_enc_set_pipeline(ctx_, p_idx_comp_);
                mm_argtable_set_addr(at_, 0, qc.idx_k_raw.gpu_addr);
                mm_argtable_set_addr(at_, 1, qw.idx_k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.idx_k_comp.gpu_addr);
                mm_argtable_set_addr(at_, 3, icpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, g_end - g_start, 1, 1, 128, 1, 1);
            }
        }
        if (kv_only) return;
        mm_enc_barrier(ctx_);

        // Only run compressed indexer top-512 selection when total complete groups > 512 (> 2051 tokens)!
        // For total_grp <= 6144 (ctx <= 24,576), runs identical 1-pass dispatch (0% overhead);
        // for ctx > 24,576 up to 262,144, sub-batches inside the permanent 192 MiB s_idx_scores_ buffer!
        uint32_t max_pos = (tree_br0_len > 0u)
                           ? std::max(start_pos + tree_br0_len - 1u, tree_fork_pos + (B_sub - tree_br0_len))
                           : (start_pos + B_sub - 1u);
        uint32_t total_grp = (max_pos + 1u) / 4u;
        uint32_t sparse_len = 0u;
        if (total_grp > Qwen38Config::IDX_GROUP_BUDGET) {
            sparse_len = Qwen38Config::IDX_BUDGET + 3u; // 2051
            uint32_t sub_max = (uint32_t)std::max<uint64_t>(1ull, IDX_SCORES_CAP_FLOATS / (uint64_t)total_grp);
            if (sub_max >= 64u) sub_max &= ~63u;
            if (tree_br0_len > 0u) sub_max = B_sub;

            for (uint32_t sb_off = 0u; sb_off < B_sub; sb_off += sub_max) {
                uint32_t sb_n   = std::min(sub_max, B_sub - sb_off);
                uint32_t sb_pos = start_pos + sb_off;
                uint64_t sb_fused_addr = s_attn_fused_.gpu_addr + fused_off + (uint64_t)sb_off * Qwen38Config::QSA_FUSED_DIM * 2ull;
                uint64_t sb_sel_addr   = s_idx_sel_.gpu_addr + (uint64_t)sb_off * sparse_len * sizeof(int32_t);

                IdxScoreGrpParams sp{sb_n, sb_pos, total_grp, Qwen38Config::QSA_FUSED_DIM, tree_br0_len, tree_fork_pos};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                if (sb_n >= 32u && tree_br0_len == 0u) {
                    if (idx_fast_ && sb_n >= 64u) {
                        mm_enc_set_pipeline(ctx_, p_idx_score_dd64_);
                        mm_argtable_set_addr(at_, 0, sb_fused_addr);
                        mm_argtable_set_addr(at_, 1, qc.idx_k_comp.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_idx_scores_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, spa);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, (total_grp + 63u) / 64u, (sb_n + 63u) / 64u, 1, 256, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx_, p_idx_score_nax_);
                        mm_argtable_set_addr(at_, 0, sb_fused_addr);
                        mm_argtable_set_addr(at_, 1, qc.idx_k_comp.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_idx_scores_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, spa);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, (total_grp + 31u) / 32u, (sb_n + 31u) / 32u, 1, 128, 1, 1);
                    }
                } else {
                    mm_enc_set_pipeline(ctx_, p_idx_score_);
                    mm_argtable_set_addr(at_, 0, sb_fused_addr);
                    mm_argtable_set_addr(at_, 1, qc.idx_k_comp.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (total_grp + 3u) / 4u, sb_n, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);

                IdxTopkGrpParams tp{sb_n, sb_pos, total_grp, Qwen38Config::IDX_GROUP_BUDGET, sparse_len, tree_br0_len, tree_fork_pos};
                uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
                mm_enc_set_pipeline(ctx_, idx_fast_ ? p_idx_topk_fast_ : p_idx_topk_);
                mm_argtable_set_addr(at_, 0, s_idx_scores_.gpu_addr);
                mm_argtable_set_addr(at_, 1, sb_sel_addr);
                mm_argtable_set_addr(at_, 2, tpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, sb_n, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }

        const float scale = 1.0f / std::sqrt((float)Qwen38Config::QSA_HD); // 1/16
        auto encode_dense_qsa_prefill = [&](uint32_t d_n, uint32_t d_start, uint64_t f_off, uint64_t o_off) {
            if (qsa_dense_16k_r9_ && d_n >= 64u) {
                uint32_t n_blk = (d_n + 1u) / 2u;
                uint64_t dq_addr = s_moe_out_.gpu_addr + (140ull << 20); // disjoint from sp_n q_pack [0..134 MiB]!
                struct { uint32_t B, n_blk, fused_stride, pad0; } dpp{d_n, n_blk, Qwen38Config::QSA_FUSED_DIM, 0u};
                uint64_t dppa = mm_push_constants(ctx_, &dpp, sizeof(dpp));
                mm_enc_set_pipeline(ctx_, p_qsa_pack_dense_r9_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + f_off);
                mm_argtable_set_addr(at_, 1, dq_addr);
                mm_argtable_set_addr(at_, 2, dppa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 2, n_blk, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                QsaPrefillNaxParams np_d{d_n, d_start, n_blk, Qwen38Config::QSA_FUSED_DIM, scale};
                uint64_t npda = mm_push_constants(ctx_, &np_d, sizeof(np_d));
                mm_enc_set_pipeline(ctx_, p_qsa_sdpa_dense_16k_r9_);
                mm_argtable_set_addr(at_, 0, dq_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + f_off);
                mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr + o_off);
                mm_argtable_set_addr(at_, 5, npda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 2, n_blk, 1, 128, 1, 1);
            } else {
                QsaPrefillNaxParams np_d{d_n, d_start, 0u, Qwen38Config::QSA_FUSED_DIM, scale};
                uint64_t npda = mm_push_constants(ctx_, &np_d, sizeof(np_d));
                mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax4_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + f_off);
                mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr + o_off);
                mm_argtable_set_addr(at_, 4, npda);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 4, (d_n + 3u) / 4u, 1, 128, 1, 1);
            }
        };
        if (B_sub >= 16u && sparse_len == 0u && tree_br0_len == 0u) {
            encode_dense_qsa_prefill(B_sub, start_pos, fused_off, out_off);
        } else if (B_sub >= 16u && tree_br0_len == 0u) {
            uint32_t dense_n = (start_pos < DENSE_LIM) ? std::min(B_sub, DENSE_LIM - start_pos) : 0u;
            if (dense_n > 0u) {
                encode_dense_qsa_prefill(dense_n, start_pos, fused_off, out_off);
            }
            uint32_t sp_n = B_sub - dense_n;
            if (sp_n > 0u) {
                uint64_t sp_fused_off = fused_off + (uint64_t)dense_n * Qwen38Config::QSA_FUSED_DIM * 2ull;
                uint64_t sp_out_off   = out_off   + (uint64_t)dense_n * Qwen38Config::QSA_OUT_DIM * 2ull;
                uint64_t sp_sel_off   = (uint64_t)dense_n * sparse_len * sizeof(int32_t);
                QsaPrefillNaxParams np{sp_n, start_pos + dense_n, sparse_len, Qwen38Config::QSA_FUSED_DIM, scale};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                if (sp_n >= 16u && sp_n <= 128u) {
                    // Move 37 R3: Zero-RSS Split-KV=4 NAX QSA (reuses idle s_moe_out_ -> 4x TGs on warm suffixes!)
                    uint64_t part_o_addr  = s_moe_out_.gpu_addr;
                    uint64_t part_ml_addr = s_moe_out_.gpu_addr + (16ull << 20);
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax_sk_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + sp_fused_off);
                    mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_idx_sel_.gpu_addr + sp_sel_off);
                    mm_argtable_set_addr(at_, 4, part_o_addr);
                    mm_argtable_set_addr(at_, 5, part_ml_addr);
                    mm_argtable_set_addr(at_, 6, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV * 4u, sp_n, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_sk_merge_);
                    mm_argtable_set_addr(at_, 0, part_o_addr);
                    mm_argtable_set_addr(at_, 1, part_ml_addr);
                    mm_argtable_set_addr(at_, 2, s_attn_fused_.gpu_addr + sp_fused_off);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr + sp_out_off);
                    mm_argtable_set_addr(at_, 4, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NQ, sp_n, 1, 256, 1, 1);
                } else if (use_q_pack && qsa_2tok_sp_) {
                    uint32_t n_blk2 = (sp_n + 1u) / 2u;
                    QsaUnion4Params up{sp_n, sparse_len, total_grp, n_blk2};
                    uint64_t upa = mm_push_constants(ctx_, &up, sizeof(up));
                    mm_enc_set_pipeline(ctx_, p_idx_union2_);
                    mm_argtable_set_addr(at_, 0, s_idx_sel_.gpu_addr + sp_sel_off);
                    mm_argtable_set_addr(at_, 1, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, upa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, n_blk2, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    Qsa4TokSpParams sp2{sp_n, sp_pad, Qwen38Config::QSA_FUSED_DIM, n_blk2, scale};
                    uint64_t sp2a = mm_push_constants(ctx_, &sp2, sizeof(sp2));
                    MMPipeline* p_sp2 = (qsa_r7_mode_ >= 1) ? p_qsa_sdpa_nax2_sp_p136_ : p_qsa_sdpa_nax2_sp_;
                    mm_enc_set_pipeline(ctx_, p_sp2);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + sp_fused_off);
                    mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + sp_out_off);
                    mm_argtable_set_addr(at_, 6, sp2a);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, n_blk2, 1, 128, 1, 1);
                } else if (use_q_pack && qsa_lean_ > 0) {
                    QsaLeanParams lp{sp_n, sp_pad, start_pos + dense_n, sparse_len, Qwen38Config::QSA_FUSED_DIM, scale};
                    uint64_t lpa = mm_push_constants(ctx_, &lp, sizeof(lp));
                    mm_enc_set_pipeline(ctx_, (qsa_lean_ == 2) ? p_qsa_sdpa_lean256_ : p_qsa_sdpa_lean_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + sp_fused_off);
                    mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_idx_sel_.gpu_addr + sp_sel_off);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + sp_out_off);
                    mm_argtable_set_addr(at_, 6, lpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, sp_n, 1, 128, 1, 1);
                } else if (use_q_pack && qsa_4tok_sp_) {
                    uint32_t n_blk = (sp_n + 3u) / 4u;
                    QsaUnion4Params up{sp_n, sparse_len, total_grp, n_blk};
                    uint64_t upa = mm_push_constants(ctx_, &up, sizeof(up));
                    mm_enc_set_pipeline(ctx_, p_idx_union4_);
                    mm_argtable_set_addr(at_, 0, s_idx_sel_.gpu_addr + sp_sel_off);
                    mm_argtable_set_addr(at_, 1, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, upa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, n_blk, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    Qsa4TokSpParams sp4{sp_n, sp_pad, Qwen38Config::QSA_FUSED_DIM, n_blk, scale};
                    uint64_t sp4a = mm_push_constants(ctx_, &sp4, sizeof(sp4));
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax4_sp_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr + sp_fused_off);
                    mm_argtable_set_addr(at_, 2, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_idx_scores_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr + sp_out_off);
                    mm_argtable_set_addr(at_, 6, sp4a);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, n_blk, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + sp_fused_off);
                    mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_idx_sel_.gpu_addr + sp_sel_off);
                    mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr + sp_out_off);
                    mm_argtable_set_addr(at_, 5, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NKV, sp_n, 1, 128, 1, 1);
                }
            }
        } else {
            QsaSdpaParams qp{B_sub, start_pos, sparse_len, Qwen38Config::QSA_FUSED_DIM, tree_br0_len, tree_fork_pos, scale};
            uint64_t qpa = mm_push_constants(ctx_, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx_, p_qsa_sdpa_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_idx_sel_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr + out_off);
            mm_argtable_set_addr(at_, 5, qpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NQ, B_sub, 1, 128, 1, 1);
        }
    }

    // Move 37 R5: Batched Zero-Barrier Dense QSA across `n_slots` concurrent streams!
    // When all slots are in dense range (< 2051 tokens, no shared s_idx_scores_/s_idx_sel_), runs prep -> comp -> sdpa
    // across ALL slots in parallel (-252 barriers/step on c8, -540 on c16!)
    void encode_qsa_slots_batched(const QsaWeights& qw, uint32_t qsa_idx, bool is_mtp,
                                  const int* slot_ids, const uint32_t* start_positions,
                                  const uint32_t* row_off, const uint32_t* n_tok, uint32_t n_slots,
                                  uint32_t tree_br0_len = 0u, uint32_t tree_fork_pos = 0xFFFFFFFFu,
                                  const MropeCtx* mrope = nullptr) {
        if (n_slots == 1u) {
            KVCacheSlot& kv = slots_[slot_ids[0]];
            QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
            encode_qsa_slot_ops(qw, qc, kv, start_positions[0], row_off[0], n_tok[0], false, tree_br0_len, tree_fork_pos, mrope);
            return;
        }
        constexpr uint32_t DENSE_LIM = Qwen38Config::IDX_BUDGET + 3u;
        bool all_dense = (tree_br0_len == 0u && !(mrope && mrope->active()));
        for (uint32_t si = 0; si < n_slots; ++si) {
            const KVCacheSlot& kv = slots_[slot_ids[si]];
            if (start_positions[si] + n_tok[si] > DENSE_LIM) { all_dense = false; break; }
            if (kv.has_tail_grp_pos3d &&
                (start_positions[si] / 4u) <= kv.tail_grp_idx &&
                ((start_positions[si] + n_tok[si]) / 4u) > kv.tail_grp_idx) {
                all_dense = false;
                break;
            }
        }
        if (!all_dense) {
            for (uint32_t si = 0; si < n_slots; ++si) {
                KVCacheSlot& kv = slots_[slot_ids[si]];
                QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
                encode_qsa_slot_ops(qw, qc, kv, start_positions[si], row_off[si], n_tok[si], false, tree_br0_len, tree_fork_pos, mrope);
                if (si + 1u < n_slots) mm_enc_barrier(ctx_);
            }
            return;
        }
        // Move 37 R8: Zero-Blit 3D Ragged Single-Dispatch QSA across ALL c2..c64 slots (3 dispatches vs 3*n_slots!)
        if (r8_ragged_3d_) {
            RaggedQsaSlotHost hslots[MAX_SLOTS];
            uint32_t max_nt = 0u, max_gc = 0u;
            bool all_short_sdpa = true;
            for (uint32_t si = 0; si < n_slots; ++si) {
                KVCacheSlot& kv = slots_[slot_ids[si]];
                QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
                uint32_t gs = start_positions[si] / 4u;
                uint32_t ge = (start_positions[si] + n_tok[si]) / 4u;
                uint32_t gc = (ge > gs) ? (ge - gs) : 0u;
                hslots[si] = {qc.k_cache.gpu_addr, qc.v_cache.gpu_addr, qc.idx_k_raw.gpu_addr, qc.idx_k_comp.gpu_addr,
                              row_off[si], n_tok[si], start_positions[si], gs, gc, kv.rope_pos_offset};
                if (n_tok[si] > max_nt) max_nt = n_tok[si];
                if (gc > max_gc) max_gc = gc;
                if (n_tok[si] >= 16u) all_short_sdpa = false;
            }
            const float scale = 1.0f / std::sqrt((float)Qwen38Config::QSA_HD);
            RaggedQsaParamsHost qp{n_slots, Qwen38Config::QSA_FUSED_DIM, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA, scale};
            uint64_t sa = mm_push_constants(ctx_, hslots, (size_t)n_slots * sizeof(RaggedQsaSlotHost));
            uint64_t pa = mm_push_constants(ctx_, &qp, sizeof(qp));

            // Pass 1: Single 3D qsa_qkv_rope_write across all slots!
            mm_enc_set_pipeline(ctx_, p_qsa_prep_r3d_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
            mm_argtable_set_addr(at_, 1, qw.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, qw.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, qw.idx_q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, sa);
            mm_argtable_set_addr(at_, 5, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31, max_nt, n_slots, 128, 1, 1);
            mm_enc_barrier(ctx_);

            // Pass 2: Single 3D qsa_idx_compress across all slots with completed groups!
            if (max_gc > 0u) {
                mm_enc_set_pipeline(ctx_, p_qsa_idx_comp_r3d_);
                mm_argtable_set_addr(at_, 0, qw.idx_k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 1, sa);
                mm_argtable_set_addr(at_, 2, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, max_gc, 1, n_slots, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // Pass 3: Single 3D dense SDPA for decode/verify (or parallel nax4 for >=16-tok cold prefill!)
            if (all_short_sdpa) {
                mm_enc_set_pipeline(ctx_, p_qsa_sdpa_r3d_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 2, sa);
                mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 24, max_nt, n_slots, 128, 1, 1);
                return;
            }
            for (uint32_t si = 0; si < n_slots; ++si) {
                KVCacheSlot& kv = slots_[slot_ids[si]];
                QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
                uint64_t fused_off = (uint64_t)row_off[si] * Qwen38Config::QSA_FUSED_DIM * 2ull;
                uint64_t out_off   = (uint64_t)row_off[si] * Qwen38Config::QSA_OUT_DIM * 2ull;
                if (n_tok[si] >= 16u) {
                    QsaPrefillNaxParams np{n_tok[si], start_positions[si], 0u, Qwen38Config::QSA_FUSED_DIM, scale};
                    uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax4_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
                    mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr + out_off);
                    mm_argtable_set_addr(at_, 4, npa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 4, (n_tok[si] + 3u) / 4u, 1, 128, 1, 1);
                } else {
                    QsaSdpaParams sp{n_tok[si], start_positions[si], 0u, Qwen38Config::QSA_FUSED_DIM, 0u, 0xFFFFFFFFu, scale};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    mm_enc_set_pipeline(ctx_, p_qsa_sdpa_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
                    mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_idx_sel_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr + out_off);
                    mm_argtable_set_addr(at_, 5, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NQ, n_tok[si], 1, 128, 1, 1);
                }
            }
            return;
        }
        // Pass 1: ALL slots run qsa_prep in parallel!
        mm_enc_set_pipeline(ctx_, p_qsa_prep_);
        bool any_comp = false;
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
            uint64_t fused_off = (uint64_t)row_off[si] * Qwen38Config::QSA_FUSED_DIM * 2ull;
            QsaPrepParams pp{n_tok[si], start_positions[si], Qwen38Config::QSA_FUSED_DIM, 0u, 0xFFFFFFFFu, kv.rope_pos_offset, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
            uint64_t ppa = mm_push_constants(ctx_, &pp, sizeof(pp));
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
            mm_argtable_set_addr(at_, 1, qw.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, qw.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, qw.idx_q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, qc.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 5, qc.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 6, qc.idx_k_raw.gpu_addr);
            mm_argtable_set_addr(at_, 7, ppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31, n_tok[si], 1, 128, 1, 1);
            if ((start_positions[si] + n_tok[si]) / 4u > start_positions[si] / 4u) any_comp = true;
        }
        mm_enc_barrier(ctx_);
        // Pass 2: ALL slots with completed 4-token groups run idx_comp in parallel (1 barrier)!
        if (any_comp) {
            mm_enc_set_pipeline(ctx_, p_idx_comp_);
            for (uint32_t si = 0; si < n_slots; ++si) {
                uint32_t gs = start_positions[si] / 4u;
                uint32_t ge = (start_positions[si] + n_tok[si]) / 4u;
                if (ge > gs) {
                    KVCacheSlot& kv = slots_[slot_ids[si]];
                    QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
                    IdxCompParams icp{gs, ge - gs, kv.rope_pos_offset, 0u, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                    uint64_t icpa = mm_push_constants(ctx_, &icp, sizeof(icp));
                    mm_argtable_set_addr(at_, 0, qc.idx_k_raw.gpu_addr);
                    mm_argtable_set_addr(at_, 1, qw.idx_k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 2, qc.idx_k_comp.gpu_addr);
                    mm_argtable_set_addr(at_, 3, icpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, ge - gs, 1, 1, 128, 1, 1);
                }
            }
            mm_enc_barrier(ctx_);
        }
        // Pass 3: ALL slots run dense SDPA in parallel!
        const float scale = 1.0f / std::sqrt((float)Qwen38Config::QSA_HD);
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            QsaLayerCache& qc = is_mtp ? kv.mtp_qsa : kv.qsa[qsa_idx];
            uint64_t fused_off = (uint64_t)row_off[si] * Qwen38Config::QSA_FUSED_DIM * 2ull;
            uint64_t out_off   = (uint64_t)row_off[si] * Qwen38Config::QSA_OUT_DIM * 2ull;
            if (n_tok[si] >= 16u) {
                QsaPrefillNaxParams np{n_tok[si], start_positions[si], 0u, Qwen38Config::QSA_FUSED_DIM, scale};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, p_qsa_sdpa_nax4_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
                mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr + out_off);
                mm_argtable_set_addr(at_, 4, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 4, (n_tok[si] + 3u) / 4u, 1, 128, 1, 1);
            } else {
                QsaSdpaParams sp{n_tok[si], start_positions[si], 0u, Qwen38Config::QSA_FUSED_DIM, 0u, 0xFFFFFFFFu, scale};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                mm_enc_set_pipeline(ctx_, p_qsa_sdpa_);
                mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr + fused_off);
                mm_argtable_set_addr(at_, 1, qc.k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 2, qc.v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_idx_sel_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr + out_off);
                mm_argtable_set_addr(at_, 5, spa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::QSA_NQ, n_tok[si], 1, 128, 1, 1);
            }
        }
    }

    void encode_qsa_layer(const QsaWeights& qw, uint32_t qsa_idx, bool is_mtp,
                          const int* slot_ids, const uint32_t* start_positions, uint32_t n_slots, uint32_t k_per_slot,
                          uint32_t tree_br0_len = 0u, uint32_t tree_fork_pos = 0xFFFFFFFFu,
                          const MropeCtx* mrope = nullptr) {
        const uint32_t B = n_slots * k_per_slot;
        encode_q8_linear(s_x_.gpu_addr, qw.qkv_idx_fused, s_attn_fused_.gpu_addr, B, Qwen38Config::QSA_FUSED_DIM, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        uint32_t row_off[MAX_SLOTS], n_tok[MAX_SLOTS];
        for (uint32_t si = 0; si < n_slots; ++si) { row_off[si] = si * k_per_slot; n_tok[si] = k_per_slot; }
        encode_qsa_slots_batched(qw, qsa_idx, is_mtp, slot_ids, start_positions, row_off, n_tok, n_slots, tree_br0_len, tree_fork_pos, mrope);
        mm_enc_barrier(ctx_);

        encode_q8_linear(s_attn_out_.gpu_addr, qw.o_proj, s_blk_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::QSA_OUT_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    // Sparse MoE (512 Q4 routed + 1 Q8 gated shared) for ANY batch B (1, 2..16, 17..95, 96..2048!)
    // If `defer_combine_to_next_hc == true` (when B >= 2), leaves s_moe_out_ + s_sh_out_ + s_sh_gate_ ready
    // for the next layer's hc_inject_moe_and_norm (-48 dispatches, -48 barriers!)
    void encode_moe(const MoeWeights& mw, uint32_t B, bool defer_combine_to_next_hc = false, bool defer_f32_to_next_hc = false) {
        // 1. Single fused gate + shared_gate + shared_up projection [1792, 2560]!
        encode_q8_linear(s_x_.gpu_addr, mw.gate_sh_fused, s_moe_fused_.gpu_addr, B, Qwen38Config::MOE_FUSED_DIM, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        // 2. Shared expert SwiGLU + sh_gate + Router/Bucket (independent -> ZERO barrier between them!)
        {
            ShSwiParams sp{B, Qwen38Config::SH_INTER, Qwen38Config::MOE_FUSED_DIM, Qwen38Config::NUM_EXPERTS, Qwen38Config::NUM_EXPERTS + Qwen38Config::SH_INTER};
            uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
            mm_enc_set_pipeline(ctx_, p_sh_swiglu_);
            mm_argtable_set_addr(at_, 0, s_moe_fused_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_sh_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sh_gate_w.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_sh_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 5, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 1, B, 1, 256, 1, 1);
        }

        if (B == 1u) {
            RouterParams rp{1u, Qwen38Config::NUM_EXPERTS, Qwen38Config::TOP_K, Qwen38Config::MOE_FUSED_DIM};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_enc_set_pipeline(ctx_, p_router_);
            mm_argtable_set_addr(at_, 0, s_moe_fused_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 3, rpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 1, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx_);

            // Overlap shared down_proj with routed gate+up!
            encode_q8_linear(s_sh_mid_.gpu_addr, mw.sh_down, s_sh_out_.gpu_addr, 1u, Qwen38Config::H, Qwen38Config::SH_INTER, 0u);
            MoeQ4Params mp{1u, Qwen38Config::TOP_K, Qwen38Config::MOE_INTER, Qwen38Config::H};
            uint64_t mpa = mm_push_constants(ctx_, &mp, sizeof(mp));
            mm_enc_set_pipeline(ctx_, p_moe_gu_b1_);
            mm_argtable_set_addr(at_, 0, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_gate.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_gate.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_gate.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 7, mw.sw_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 9, mpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::MOE_INTER / 8u, Qwen38Config::TOP_K, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            // FUSED MoE Down + Weighted Combine + Gated Shared Add -> s_blk_out_ directly! (-48 dispatches, -48 barriers!)
            MoeQ4Params mdp{1u, Qwen38Config::TOP_K, Qwen38Config::H, Qwen38Config::MOE_INTER};
            uint64_t mdpa = mm_push_constants(ctx_, &mdp, sizeof(mdp));
            mm_enc_set_pipeline(ctx_, p_moe_dn_b1_comb_);
            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_sh_out_.gpu_addr);
            mm_argtable_set_addr(at_, 7, s_sh_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 8, s_blk_out_.gpu_addr);
            mm_argtable_set_addr(at_, 9, mdpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::H / 8u, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            return;
        } else if (moe_2b_ && B >= moe_2b_min_b_ && B <= 256u) {
            // Move 37 R7: 2-Bucket Concurrent Wave MoE (c<=split_c zero-barrier ver + c>split_c Direct-Gather BM=16 NAX!)
            FusedRouter2BParams fr2{B, Qwen38Config::NUM_EXPERTS, Qwen38Config::TOP_K, Qwen38Config::MOE_FUSED_DIM, moe_2b_split_c_};
            uint64_t fr2a = mm_push_constants(ctx_, &fr2, sizeof(fr2));
            mm_enc_set_pipeline(ctx_, p_router_bkt_2b_);
            mm_argtable_set_addr(at_, 0, s_moe_fused_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_bkt_off_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_bkt_sort_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_bkt_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_ind_gu_.gpu_addr);
            mm_argtable_set_addr(at_, 7, s_ind_dn_.gpu_addr);
            mm_argtable_set_addr(at_, 8, fr2a);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            // Wave 1: sh_down + Bucket A (ver c<=4) + Bucket B (direct-gather NAX16 c>=5) ALL CONCURRENT before 1 barrier!
            encode_q8_linear(s_sh_mid_.gpu_addr, mw.sh_down, s_sh_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::SH_INTER, 0u);

            MoeBucketParams mgu{Qwen38Config::TOP_K, Qwen38Config::MOE_INTER, Qwen38Config::H};
            uint64_t mgupa = mm_push_constants(ctx_, &mgu, sizeof(mgu));
            mm_argtable_set_addr(at_, 0, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_gate.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_gate.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_gate.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, mw.sw_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 8, mw.sw_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 9, mw.sw_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 10, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 11, mgupa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_set_pipeline(ctx_, p_moe_gu_ver_);
            mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128u, 1, 1);
            mm_enc_set_pipeline(ctx_, ((moe_hot16_r9_ & 1) && B >= 64u) ? p_moe_hot_gu_nax16_r9_ : p_moe_hot_gu_nax16_);
            mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr + 16ull, 128u, 1, 1);
            mm_enc_barrier(ctx_);

            // Wave 2: Bucket A down (ver c<=4) + Bucket B down (direct-gather NAX16 c>=5) ALL CONCURRENT before 1 barrier!
            MoeBucketParams mdn{Qwen38Config::TOP_K, Qwen38Config::H, Qwen38Config::MOE_INTER};
            uint64_t mdnpa = mm_push_constants(ctx_, &mdn, sizeof(mdn));
            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, s_moe_out_.gpu_addr);
            mm_argtable_set_addr(at_, 8, mdnpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_set_pipeline(ctx_, p_moe_dn_ver_);
            mm_enc_dispatch_tg_indirect(ctx_, s_ind_dn_.gpu_addr, 128u, 1, 1);
            mm_enc_set_pipeline(ctx_, ((moe_hot16_r9_ & 2) && B >= 64u) ? p_moe_hot_dn_nax16_r9_ : p_moe_hot_dn_nax16_);
            mm_enc_dispatch_tg_indirect(ctx_, s_ind_dn_.gpu_addr + 16ull, 128u, 1, 1);
            mm_enc_barrier(ctx_);

            if (!defer_combine_to_next_hc) {
                MoeQ4Params cp{B, Qwen38Config::TOP_K, Qwen38Config::H, 0u};
                uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
                if (moe_comb_u2_) {
                    mm_enc_set_pipeline(ctx_, p_moe_comb_u2_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_sh_gate_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_blk_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 320, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_moe_comb_fast_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_sh_gate_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_blk_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
            return;
        } else {
            const bool use_nax = (B >= moe_nax_min_b_);
            const bool use_bm128 = use_nax && moe_bm128_ && (B >= 1024u);
            const bool use_db64 = use_nax && !use_bm128 && moe_db64_;
            const bool use_sg8 = use_nax && !use_bm128 && !use_db64 && moe_sg8_;
            const bool use_v2  = use_nax && !use_bm128 && !use_db64 && !use_sg8 && moe_v2_;
            const uint32_t tile_m = use_bm128 ? 128u : (use_nax ? 64u : 16u);
            const uint32_t moe_tg = (use_bm128 || use_db64 || use_sg8) ? 256u : 128u;
            const uint32_t n_tiles_gu = use_nax ? (Qwen38Config::MOE_INTER / 32u) : (Qwen38Config::MOE_INTER / 8u);
            const uint32_t n_tiles_dn = use_nax ? (Qwen38Config::H / 64u)         : (Qwen38Config::H / 8u);

            if (B <= 128u) {
                FusedRouterBucketParams frp{B, Qwen38Config::NUM_EXPERTS, Qwen38Config::TOP_K, Qwen38Config::MOE_FUSED_DIM,
                                            n_tiles_gu, n_tiles_dn, tile_m};
                uint64_t frpa = mm_push_constants(ctx_, &frp, sizeof(frp));
                mm_enc_set_pipeline(ctx_, p_router_bkt_);
                mm_argtable_set_addr(at_, 0, s_moe_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_bkt_off_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_bkt_sort_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_ind_gu_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_ind_dn_.gpu_addr);
                mm_argtable_set_addr(at_, 8, frpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                RouterParams rp{B, Qwen38Config::NUM_EXPERTS, Qwen38Config::TOP_K, Qwen38Config::MOE_FUSED_DIM};
                uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx_, p_router_);
                mm_argtable_set_addr(at_, 0, s_moe_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_router_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_router_w_.gpu_addr);
                mm_argtable_set_addr(at_, 3, rpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);

                MoeBucketBuildParams bp{B * Qwen38Config::TOP_K, Qwen38Config::NUM_EXPERTS, n_tiles_gu, n_tiles_dn, tile_m};
                uint64_t bpa = mm_push_constants(ctx_, &bp, sizeof(bp));
                mm_enc_set_pipeline(ctx_, p_moe_bkt_build_);
                mm_argtable_set_addr(at_, 0, s_router_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_ind_dn_.gpu_addr);
                mm_argtable_set_addr(at_, 6, bpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // Shared down_proj overlapped with gather/bucketed routed gate+up!
            encode_q8_linear(s_sh_mid_.gpu_addr, mw.sh_down, s_sh_out_.gpu_addr, B, Qwen38Config::H, Qwen38Config::SH_INTER, 0u);

            const bool use_atomic_f32 = use_nax && (B >= 256u) && moe_atomic_f32_ && !defer_combine_to_next_hc;
            const bool use_r9_dg = use_atomic_f32 && moe_r9_dg_ && !use_bm128 && !use_db64 && !use_sg8;

            if (use_nax && !use_r9_dg) {
                // Gather X into contiguous bucket-sorted s_moe_out_ (free before moe_down!) -> Zero-smA 4-TG/core NAX!
                uint32_t total_slots = B * Qwen38Config::TOP_K;
                MoeGatherParams gp{total_slots, Qwen38Config::TOP_K, Qwen38Config::H};
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_moe_gather_);
                mm_argtable_set_addr(at_, 0, s_x_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_bkt_sort_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_out_.gpu_addr);
                mm_argtable_set_addr(at_, 3, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 8u + 255u) / 256u, total_slots, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            MoeBucketParams mgu{Qwen38Config::TOP_K, Qwen38Config::MOE_INTER, Qwen38Config::H};
            uint64_t mgupa = mm_push_constants(ctx_, &mgu, sizeof(mgu));
            MMPipeline* p_gu = p_moe_gu_ver_;
            if (use_r9_dg)     p_gu = p_moe_gu_dg_r9_;
            else if (use_bm128)p_gu = p_moe_gu_nax128_;
            else if (use_db64) p_gu = p_moe_gu_nax_db_;
            else if (use_sg8)  p_gu = p_moe_gu_nax_sg8_;
            else if (use_v2 && moe_bk128_) p_gu = moe_p136_ ? p_moe_gu_nax_bk128_p136_ : p_moe_gu_nax_bk128_;
            else if (use_v2)   p_gu = p_moe_gu_nax_v2_;
            else if (use_nax)  p_gu = p_moe_gu_nax_;
            mm_enc_set_pipeline(ctx_, p_gu);
            mm_argtable_set_addr(at_, 0, (use_nax && !use_r9_dg) ? s_moe_out_.gpu_addr : s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_gate.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_gate.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_gate.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, mw.sw_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 8, mw.sw_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 9, mw.sw_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 10, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 11, mgupa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, moe_tg, 1, 1);
            if (use_atomic_f32) {
                // Overlap moe_init_sh_f32 (into dead s_attn_fused_) with gu — ZERO extra barrier!
                uint64_t bpa = mm_push_constants(ctx_, &B, sizeof(B));
                mm_enc_set_pipeline(ctx_, p_moe_init_sh_f32_);
                mm_argtable_set_addr(at_, 0, s_sh_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_sh_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 3, bpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if (use_atomic_f32) {
                MoeBucketParams mdn{Qwen38Config::TOP_K, Qwen38Config::H, Qwen38Config::MOE_INTER};
                uint64_t mdnpa = mm_push_constants(ctx_, &mdn, sizeof(mdn));
                MMPipeline* p_dn_at = use_r9_dg ? p_moe_dn_at_r9_
                                    : (moe_bk128_ ? (moe_p136_ ? p_moe_dn_nax_bk128_at_p136_ : p_moe_dn_nax_bk128_at_) : p_moe_dn_nax_at_);
                mm_enc_set_pipeline(ctx_, p_dn_at);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mw.sw_down.w.gpu_addr);
                mm_argtable_set_addr(at_, 5, mw.sw_down.s.gpu_addr);
                mm_argtable_set_addr(at_, 6, mw.sw_down.b.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_router_w_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mdnpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_ind_dn_.gpu_addr, 128u, 1, 1);
                mm_enc_barrier(ctx_);
                if (!defer_f32_to_next_hc) {
                    uint64_t bpa = mm_push_constants(ctx_, &B, sizeof(B));
                    mm_enc_set_pipeline(ctx_, p_moe_cast_f32_);
                    mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_blk_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, bpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                return;
            }

            MoeBucketParams mdn{Qwen38Config::TOP_K, Qwen38Config::H, Qwen38Config::MOE_INTER};
            uint64_t mdnpa = mm_push_constants(ctx_, &mdn, sizeof(mdn));
            MMPipeline* p_dn = p_moe_dn_ver_;
            if (use_bm128)     p_dn = p_moe_dn_nax128_;
            else if (use_db64) p_dn = p_moe_dn_nax_db_;
            else if (use_sg8)  p_dn = p_moe_dn_nax_sg8_;
            else if (use_v2)   p_dn = p_moe_dn_nax_v2_;
            else if (use_nax)  p_dn = p_moe_dn_nax_;
            mm_enc_set_pipeline(ctx_, p_dn);
            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_bkt_off_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_bkt_sort_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, s_moe_out_.gpu_addr);
            mm_argtable_set_addr(at_, 8, mdnpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_ind_dn_.gpu_addr, moe_tg, 1, 1);
            mm_enc_barrier(ctx_);
        }
        if (defer_combine_to_next_hc) return;

        // 3. Fused Routed Weighted Sum + Gated Shared Expert -> s_blk_out_!
        MoeQ4Params cp{B, Qwen38Config::TOP_K, Qwen38Config::H, 0u};
        uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
        if (moe_comb_u2_) {
            mm_enc_set_pipeline(ctx_, p_moe_comb_u2_);
            mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_sh_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_blk_out_.gpu_addr);
            mm_argtable_set_addr(at_, 5, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 320, 1, 1);
        } else if (moe_comb_fast_) {
            mm_enc_set_pipeline(ctx_, p_moe_comb_fast_);
            mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_sh_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_blk_out_.gpu_addr);
            mm_argtable_set_addr(at_, 5, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx_, p_moe_comb_);
            mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_router_w_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_sh_out_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_x_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sh_gate_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_blk_out_.gpu_addr);
            mm_argtable_set_addr(at_, 6, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    // --- Backbone Forward Runners (Fused HC Inject+Norm & Fused MoE-Combine+Inject+Norm!) ---

    void encode_backbone_48L(const int* slot_ids, const uint32_t* start_pos, uint32_t n_slots, uint32_t k_per_slot,
                             bool do_snap, bool finalize_last_inject,
                             uint32_t tree_br0_len = 0u, uint32_t tree_fork_pos = 0xFFFFFFFFu, uint32_t snap_local = 0u,
                             const MropeCtx* mrope = nullptr,
                             uint64_t mm_pos_addr = 0ull, uint64_t mm_emb_addr = 0ull, uint32_t n_mm_chunk = 0u) {
        const uint32_t B = n_slots * k_per_slot;
        encode_embed(s_ids_.gpu_addr, s_hc_.gpu_addr, B, 4u);
        if (n_mm_chunk > 0u && mm_pos_addr != 0ull && mm_emb_addr != 0ull) {
            mm_enc_barrier(ctx_);
            encode_scatter_mm(mm_pos_addr, mm_emb_addr, s_hc_.gpu_addr, n_mm_chunk, 4u);
        }
        mm_enc_barrier(ctx_);

        int pending_inject_mode = 0; // 0=none, 1=s_blk_out_, 2=deferred MoE combine
        for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
            if (i == Qwen38Config::PLE_LAYER_IDX && w_.ple.loaded) {
                if (pending_inject_mode == 1) { encode_hc_inject(B); pending_inject_mode = 0; }
                encode_ple_layer1(slot_ids, n_slots, k_per_slot, do_snap, tree_br0_len, snap_local);
            }
            const auto& L = w_.layers[i];
            encode_hc_read(L.attn_hc, B, true, 0, pending_inject_mode);
            if (!L.is_full) {
                encode_gdn_layer(i, slot_ids, n_slots, k_per_slot, do_snap, tree_br0_len, snap_local);
            } else {
                encode_qsa_layer(L.qsa, (uint32_t)L.qsa_idx, false, slot_ids, start_pos, n_slots, k_per_slot, tree_br0_len, tree_fork_pos, mrope);
            }
            encode_hc_read(L.mlp_hc, B, true, 0, 1);
            bool next_can_fuse_moe = (B >= 2u && ((moe_2b_ && B >= moe_2b_min_b_ && B <= 256u) || (B < moe_nax_min_b_ && (B <= 64u || prefill_fuse_moe_)))) && !(i == 0u && w_.ple.loaded) && !(i == Qwen38Config::NUM_LAYERS - 1u && finalize_last_inject);
            bool next_can_fuse_f32 = (B >= 256u && B >= moe_nax_min_b_ && moe_atomic_f32_ && !next_can_fuse_moe) && !(i == 0u && w_.ple.loaded) && !(i == Qwen38Config::NUM_LAYERS - 1u && finalize_last_inject);
            encode_moe(L.moe, B, next_can_fuse_moe, next_can_fuse_f32);
            pending_inject_mode = next_can_fuse_moe ? 2 : (next_can_fuse_f32 ? 3 : 1);
        }
        if (finalize_last_inject && pending_inject_mode == 1) {
            encode_hc_inject(B);
        }
    }

    // Prefill chunk of `C` tokens on ONE slot; if `need_logits`, run final_hc + lm_head ONLY on final token (index C-1)!
    void forward_prefill_chunk(KVCacheSlot& kv, const int32_t* ids, uint32_t C, bool need_logits, uint32_t snap_local = 0u) {
        std::memcpy(s_ids_.cpu_ptr, ids, C * sizeof(int32_t));
        if (w_.ple.loaded) {
            w_.ple.lookup_batch(ids, C, kv.ple.prev_ids, (uint16_t*)s_ple_emb_.cpu_ptr, kv.ple.prev_ids);
        }

        int sid = (int)(&kv - slots_);
        uint32_t spos = kv.seq_len;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_backbone_48L(&sid, &spos, 1u, C, false, true, 0u, 0xFFFFFFFFu, snap_local);
        if (snap_local >= 32u && snap_local < C && w_.mtp.loaded) {
            mm_enc_barrier(ctx_);
            mm_enc_copy_buf(ctx_, s_hc_.buf, s_hc_.offset + (size_t)(snap_local - 1u) * Qwen38Config::HC_H * 2ull,
                            s_snap_mtp_hc_.buf, s_snap_mtp_hc_.offset, (size_t)Qwen38Config::HC_H * 2ull);
        }

        if (need_logits) {
            uint64_t last_hc = s_hc_.gpu_addr + (uint64_t)(C - 1u) * Qwen38Config::HC_H * 2ull;
            encode_hc_read(w_.final_hc, 1u, false, last_hc, false);
            encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
            mm_enc_barrier(ctx_);
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, 1u);
        }

        const bool defer_mtp_now = (w_.mtp.loaded && need_logits && defer_prefix_save_ && C >= 32u);
        if (w_.mtp.loaded && !defer_mtp_now) {
            if (spos > 0u && kv.mtp_pos == spos - 1u) {
                encode_mtp_kv_prefill(kv, kv.mtp_hc_save.gpu_addr, s_ids_.gpu_addr, spos - 1u, 1u);
                mm_enc_barrier(ctx_);
            }
            if (C >= 2u) {
                encode_mtp_kv_prefill(kv, s_hc_.gpu_addr, s_ids_.gpu_addr + sizeof(int32_t), spos, C - 1u);
            }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (w_.mtp.loaded) {
            const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
            if (defer_mtp_now) {
                deferred_mtp_ = {true, sid, spos, C, (spos > 0u && kv.mtp_pos == spos - 1u)};
                // Keep old kv.mtp_hc_save intact until flush_deferred_mtp_prefill() finishes need_prev1!
                // Note: kv.mtp_hc_save is overwritten right after flush_deferred_mtp_prefill() below!
            } else {
                std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(C - 1u) * hc_bytes, hc_bytes);
                if (C >= 2u || (spos > 0u && kv.mtp_pos == spos - 1u)) kv.mtp_pos = spos + C - 1u;
            }
        }
        if (C == 1u) {
            for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
                kv.gdn[l].cur = (kv.gdn[l].cur + 1) % (int)kv.ring_slots;
            }
        }
        kv.seq_len += C;
    }

    // Single-slot AR (B=1) or Verify (B=2..6, linear or 2-Branch Speculative Tree!) forward!
    void forward_single_slot(KVCacheSlot& kv, const int32_t* ids, uint32_t B, bool do_snap, bool /*save_hc*/,
                             uint32_t tree_br0_len = 0u, uint32_t tree_fork_pos = 0xFFFFFFFFu) {
        std::memcpy(s_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        if (w_.ple.loaded) {
            if (tree_br0_len > 0u && B > tree_br0_len) {
                // Exact PLE history: Branch 0 = [prev0, prev1, anchor, a1, a2], Branch 1 = [prev1, anchor, b1, b2]!
                w_.ple.lookup_batch(ids, tree_br0_len, kv.ple.prev_ids, (uint16_t*)s_ple_emb_.cpu_ptr, nullptr);
                int32_t br1_prev[2] = {kv.ple.prev_ids[1], ids[0]};
                w_.ple.lookup_batch(ids + tree_br0_len, B - tree_br0_len, br1_prev,
                                    (uint16_t*)s_ple_emb_.cpu_ptr + (size_t)tree_br0_len * Qwen38Config::H, nullptr);
            } else {
                w_.ple.lookup_batch(ids, B, kv.ple.prev_ids, (uint16_t*)s_ple_emb_.cpu_ptr, do_snap ? nullptr : kv.ple.prev_ids);
            }
        }

        int sid = (int)(&kv - slots_);
        uint32_t spos = kv.seq_len;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_backbone_48L(&sid, &spos, 1u, B, do_snap, false, tree_br0_len, tree_fork_pos);
        encode_hc_read(w_.final_hc, B, false, 0, (B >= 2u) ? 2 : 1);
        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        mm_enc_barrier(ctx_);
        if (kv.sp.temperature <= 1e-6f) {
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, B);
        } else {
            float log_mp = (kv.sp.min_p > 0.0f) ? std::log(kv.sp.min_p) : -18.0f;
            float delta = std::min(18.0f, -log_mp) * kv.sp.temperature;
            encode_cand_filter(s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, 0u, delta);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (!do_snap) {
            kv.seq_len += B;
            if (B == 1u) {
                for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
                    kv.gdn[l].cur = (kv.gdn[l].cur + 1) % (int)kv.ring_slots;
                }
            }
            if (w_.mtp.loaded) {
                const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
                std::memcpy(kv.mtp_hc_save.cpu_ptr, (uint8_t*)s_hc_.cpu_ptr + (size_t)(B - 1u) * hc_bytes, hc_bytes);
            }
        }
    }

    // Multi-slot batched forward (`n_slots` concurrent streams, `k_per_slot` = 1 for AR or 2..4 for K=1..3 MTP!)
    void forward_batch_slots(const int* slot_ids, const int32_t* ids, uint32_t n_slots, uint32_t k_per_slot, bool do_snap, bool all_greedy = true) {
        const uint32_t B = n_slots * k_per_slot;
        std::memcpy(s_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        uint32_t start_pos[MAX_SLOTS];
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            start_pos[si] = kv.seq_len;
            if (w_.ple.loaded) {
                w_.ple.lookup_batch(ids + si * k_per_slot, k_per_slot, kv.ple.prev_ids,
                                    (uint16_t*)s_ple_emb_.cpu_ptr + (size_t)si * k_per_slot * Qwen38Config::H,
                                    do_snap ? nullptr : kv.ple.prev_ids);
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_backbone_48L(slot_ids, start_pos, n_slots, k_per_slot, do_snap, false);
        int final_inject = (B >= 2u && ((moe_2b_ && B >= moe_2b_min_b_ && B <= 256u) || (B < moe_nax_min_b_ && (B <= 64u || prefill_fuse_moe_)))) ? 2
                         : ((B >= 256u && B >= moe_nax_min_b_ && moe_atomic_f32_) ? 3 : 1);
        encode_hc_read(w_.final_hc, B, false, 0, final_inject);
        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        mm_enc_barrier(ctx_);
        if (all_greedy) {
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, B);
        } else {
            float max_delta = 18.0f;
            for (uint32_t si = 0; si < n_slots; ++si) {
                const auto& sp = slots_[slot_ids[si]].sp;
                float log_mp = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
                float d = std::min(18.0f, -log_mp) * std::max(0.05f, sp.temperature);
                if (si == 0 || d > max_delta) max_delta = d;
            }
            encode_cand_filter(s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, 0u, max_delta);
            // Also populate s_arg_out_ from stage1 results (0.002 ms) for mixed T=0 + T>0 batches!
            ArgmaxParams ap{B, Qwen38Config::VOCAB_SIZE, 256u, 0u};
            uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx_, p_argmax2_);
            mm_argtable_set_addr(at_, 0, s_arg_val_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_arg_idx_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_arg_out_.gpu_addr);
            mm_argtable_set_addr(at_, 3, apa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (!do_snap) {
            for (uint32_t si = 0; si < n_slots; ++si) {
                KVCacheSlot& kv_s = slots_[slot_ids[si]];
                kv_s.seq_len += k_per_slot;
                if (kv_s.has_tail_grp_pos3d && kv_s.seq_len >= (kv_s.tail_grp_idx + 1u) * 4u) kv_s.has_tail_grp_pos3d = false;
                if (k_per_slot == 1u) {
                    for (uint32_t l = 0; l < Qwen38Config::NUM_GDN_LAYERS; ++l) {
                        kv_s.gdn[l].cur = (kv_s.gdn[l].cur + 1) % (int)kv_s.ring_slots;
                    }
                }
            }
        }
    }

    // True Ragged Multi-Slot Forward (`n_slots` streams, per-slot `row_off[si]` & `n_tok[si]` in 1..4, total `B_tot`!)
    void forward_batch_slots_ragged(const int* slot_ids, const int32_t* ids, uint32_t n_slots,
                                    const uint32_t* row_off, const uint32_t* n_tok, uint32_t B_tot,
                                    bool do_snap, bool all_greedy = true) {
        std::memcpy(s_ids_.cpu_ptr, ids, B_tot * sizeof(int32_t));
        uint32_t start_pos[MAX_SLOTS];
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            start_pos[si] = kv.seq_len;
            if (w_.ple.loaded) {
                w_.ple.lookup_batch(ids + row_off[si], n_tok[si], kv.ple.prev_ids,
                                    (uint16_t*)s_ple_emb_.cpu_ptr + (size_t)row_off[si] * Qwen38Config::H,
                                    do_snap ? nullptr : kv.ple.prev_ids);
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_embed(s_ids_.gpu_addr, s_hc_.gpu_addr, B_tot, 4u);
        mm_enc_barrier(ctx_);

        int pending_inject_mode = 0;
        for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
            if (i == Qwen38Config::PLE_LAYER_IDX && w_.ple.loaded) {
                if (pending_inject_mode == 1) { encode_hc_inject(B_tot); pending_inject_mode = 0; }
                encode_q8_linear(s_ple_emb_.gpu_addr, w_.ple.key_proj,   s_hc_norm_.gpu_addr, B_tot, Qwen38Config::HC_H, Qwen38Config::H, 0u);
                encode_q8_linear(s_ple_emb_.gpu_addr, w_.ple.value_proj, s_x_.gpu_addr,       B_tot, Qwen38Config::H,    Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                uint64_t pa = mm_push_constants(ctx_, &B_tot, sizeof(B_tot));
                mm_enc_set_pipeline(ctx_, p_ple_gate_);
                mm_argtable_set_addr(at_, 0, s_hc_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_x_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_hc_.gpu_addr);
                mm_argtable_set_addr(at_, 3, w_.ple.norm_key.gpu_addr);
                mm_argtable_set_addr(at_, 4, w_.ple.norm_query.gpu_addr);
                mm_argtable_set_addr(at_, 5, w_.ple.norm_conv.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_hc_up_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_gdn_conv_.gpu_addr);
                mm_argtable_set_addr(at_, 8, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 4, B_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_ple_conv_);
                for (uint32_t si = 0; si < n_slots; ++si) {
                    KVCacheSlot& kv = slots_[slot_ids[si]];
                    uint64_t roff = (uint64_t)row_off[si] * Qwen38Config::HC_H * 2ull;
                    PleConvParams cp{n_tok[si], Qwen38Config::HC_H, (uint32_t)kv.ple.cur, PleLayerState::RING_SLOTS, do_snap ? 1u : 0u, 0u};
                    uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
                    mm_argtable_set_addr(at_, 0, s_hc_up_.gpu_addr + roff);
                    mm_argtable_set_addr(at_, 1, s_gdn_conv_.gpu_addr + roff);
                    mm_argtable_set_addr(at_, 2, w_.ple.conv1d.gpu_addr);
                    mm_argtable_set_addr(at_, 3, kv.ple.conv_ring.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_hc_.gpu_addr + roff);
                    mm_argtable_set_addr(at_, 5, cpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen38Config::HC_H / 64u, 1, 1, 64, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }
            const auto& L = w_.layers[i];
            encode_hc_read(L.attn_hc, B_tot, true, 0, pending_inject_mode);
            if (!L.is_full) {
                encode_q8_linear(s_x_.gpu_addr, L.gdn.in_proj_fused, s_attn_fused_.gpu_addr, B_tot, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_gdn_slots_batched(i, slot_ids, row_off, n_tok, n_slots, do_snap, 0u);
                mm_enc_barrier(ctx_);
                GdnNormParams np{B_tot, Qwen38Config::GDN_NV, Qwen38Config::GDN_DV, Qwen38Config::GDN_FUSED_DIM, Qwen38Config::GDN_QKV_DIM, Qwen38Config::RMS_EPS};
                uint64_t npa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_enc_set_pipeline(ctx_, gdn_norm_v4_ ? p_gdn_norm_v4_ : p_gdn_norm_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_attn_fused_.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.gdn.norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, npa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gdn_norm_v4_ ? (Qwen38Config::GDN_NV / 4u) : Qwen38Config::GDN_NV, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, L.gdn.out_proj, s_blk_out_.gpu_addr, B_tot, Qwen38Config::H, Qwen38Config::GDN_V_DIM, 0u);
                mm_enc_barrier(ctx_);
            } else {
                encode_q8_linear(s_x_.gpu_addr, L.qsa.qkv_idx_fused, s_attn_fused_.gpu_addr, B_tot, Qwen38Config::QSA_FUSED_DIM, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);
                encode_qsa_slots_batched(L.qsa, (uint32_t)L.qsa_idx, false, slot_ids, start_pos, row_off, n_tok, n_slots);
                mm_enc_barrier(ctx_);
                encode_q8_linear(s_attn_out_.gpu_addr, L.qsa.o_proj, s_blk_out_.gpu_addr, B_tot, Qwen38Config::H, Qwen38Config::QSA_OUT_DIM, 0u);
                mm_enc_barrier(ctx_);
            }
            encode_hc_read(L.mlp_hc, B_tot, true, 0, 1);
            bool next_can_fuse_moe = (B_tot >= 2u && ((moe_2b_ && B_tot >= moe_2b_min_b_ && B_tot <= 256u) || (B_tot < moe_nax_min_b_ && (B_tot <= 64u || prefill_fuse_moe_)))) && !(i == 0u && w_.ple.loaded);
            bool next_can_fuse_f32 = (B_tot >= 256u && B_tot >= moe_nax_min_b_ && moe_atomic_f32_ && !next_can_fuse_moe) && !(i == 0u && w_.ple.loaded);
            encode_moe(L.moe, B_tot, next_can_fuse_moe, next_can_fuse_f32);
            pending_inject_mode = next_can_fuse_moe ? 2 : (next_can_fuse_f32 ? 3 : 1);
        }
        encode_hc_read(w_.final_hc, B_tot, false, 0, pending_inject_mode);
        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B_tot, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        mm_enc_barrier(ctx_);
        if (all_greedy) {
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, B_tot);
        } else {
            float max_delta = 18.0f;
            for (uint32_t si = 0; si < n_slots; ++si) {
                const auto& sp = slots_[slot_ids[si]].sp;
                float log_mp = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
                float d = std::min(18.0f, -log_mp) * std::max(0.05f, sp.temperature);
                if (si == 0 || d > max_delta) max_delta = d;
            }
            encode_cand_filter(s_logits_.gpu_addr, B_tot, Qwen38Config::VOCAB_SIZE, 0u, max_delta);
            ArgmaxParams ap{B_tot, Qwen38Config::VOCAB_SIZE, 256u, 0u};
            uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx_, p_argmax2_);
            mm_argtable_set_addr(at_, 0, s_arg_val_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_arg_idx_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_arg_out_.gpu_addr);
            mm_argtable_set_addr(at_, 3, apa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // --- Built-In 1-Layer MTP Speculative Drafter ---

    // Fast KV-only MTP prefill/refresh (writes K/V/idx_k_raw/idx_k_comp WITHOUT running MoE or LM head!)
    void encode_mtp_kv_prefill(KVCacheSlot& kv, uint64_t hc_in_addr, uint64_t ids_in_addr, uint32_t start_pos, uint32_t B,
                               const MropeCtx* mrope = nullptr,
                               uint64_t mm_pos_addr = 0ull, uint64_t mm_emb_addr = 0ull, uint32_t n_mm = 0u) {
        // Move 37 R8 (M37-P5): Zero-Copy KV+idx_k slice (rows 12288..13951, N=1664 = 8.38x less FLOPs than N=13952!)
        // + qsa_kv_only_rope_write (3 TGs/tok vs 31 TGs/tok)! 100% bit-exact MTP KV & idx_k!
        encode_embed(ids_in_addr, s_ple_emb_.gpu_addr, B, 1u);
        encode_rms_grouped(hc_in_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, B, 4u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        if (n_mm > 0u && mm_pos_addr != 0ull && mm_emb_addr != 0ull) {
            encode_scatter_mm(mm_pos_addr, mm_emb_addr, s_ple_emb_.gpu_addr, n_mm, 1u);
            mm_enc_barrier(ctx_);
        }
        encode_rms_grouped(s_ple_emb_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, B, 1u, Qwen38Config::H);
        mm_enc_barrier(ctx_);

        encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_blk_out_.gpu_addr, B,      Qwen38Config::H, Qwen38Config::H, 0u);
        encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_hc_up_.gpu_addr,   B * 4u, Qwen38Config::H, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        uint64_t bpa = mm_push_constants(ctx_, &B, sizeof(B));
        mm_enc_set_pipeline(ctx_, p_mtp_comb_);
        mm_argtable_set_addr(at_, 0, s_hc_up_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_blk_out_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_gdn_conv_.gpu_addr);
        mm_argtable_set_addr(at_, 3, bpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        encode_hc_read(w_.mtp.layer0.attn_hc, B, false, s_gdn_conv_.gpu_addr);

        constexpr uint32_t KV_ROW_OFF = 12288u;
        constexpr uint32_t KV_N       = Qwen38Config::QSA_FUSED_DIM - KV_ROW_OFF; // 1664 = 26 * 64!
        QuantLinear kv_idx_slice = w_.mtp.layer0.qsa.qkv_idx_fused;
        kv_idx_slice.w.gpu_addr += (uint64_t)KV_ROW_OFF * Qwen38Config::H;
        kv_idx_slice.s.gpu_addr += (uint64_t)KV_ROW_OFF * (Qwen38Config::H / 64u) * 2ull;
        kv_idx_slice.b.gpu_addr += (uint64_t)KV_ROW_OFF * (Qwen38Config::H / 64u) * 2ull;
        encode_q8_linear(s_x_.gpu_addr, kv_idx_slice, s_attn_fused_.gpu_addr, B, KV_N, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        const bool use_mrope = (mrope != nullptr && mrope->active());
        if (use_mrope) {
            QsaMropePrepParams pp{B, start_pos, KV_N, mrope->base_pos, mrope->stride, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
            uint64_t ppa = mm_push_constants(ctx_, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx_, p_qsa_kv_only_mrope_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
            mm_argtable_set_addr(at_, 1, w_.mtp.layer0.qsa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, kv.mtp_qsa.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 3, kv.mtp_qsa.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 4, kv.mtp_qsa.idx_k_raw.gpu_addr);
            mm_argtable_set_addr(at_, 5, mrope->pos3d_addr);
            mm_argtable_set_addr(at_, 6, ppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 3, B, 1, 128, 1, 1);
        } else {
            QsaKvOnlyPrepParams pp{B, start_pos, KV_N, kv.rope_pos_offset, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
            uint64_t ppa = mm_push_constants(ctx_, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx_, p_qsa_kv_only_prep_);
            mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
            mm_argtable_set_addr(at_, 1, w_.mtp.layer0.qsa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, kv.mtp_qsa.k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 3, kv.mtp_qsa.v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 4, kv.mtp_qsa.idx_k_raw.gpu_addr);
            mm_argtable_set_addr(at_, 5, ppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 3, B, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);

        uint32_t g_start = start_pos / 4u;
        uint32_t g_end   = (start_pos + B) / 4u;
        if (g_end > g_start) {
            if (use_mrope) {
                IdxCompMropeParams icp{g_start, g_end - g_start, mrope->base_pos, mrope->stride, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                uint64_t icpa = mm_push_constants(ctx_, &icp, sizeof(icp));
                mm_enc_set_pipeline(ctx_, p_idx_comp_mrope_);
                mm_argtable_set_addr(at_, 0, kv.mtp_qsa.idx_k_raw.gpu_addr);
                mm_argtable_set_addr(at_, 1, w_.mtp.layer0.qsa.idx_k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, kv.mtp_qsa.idx_k_comp.gpu_addr);
                mm_argtable_set_addr(at_, 3, mrope->pos3d_addr);
                mm_argtable_set_addr(at_, 4, icpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, g_end - g_start, 1, 1, 128, 1, 1);
            } else {
                IdxCompParams icp{g_start, g_end - g_start, kv.rope_pos_offset, 0u, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                uint64_t icpa = mm_push_constants(ctx_, &icp, sizeof(icp));
                mm_enc_set_pipeline(ctx_, p_idx_comp_);
                mm_argtable_set_addr(at_, 0, kv.mtp_qsa.idx_k_raw.gpu_addr);
                mm_argtable_set_addr(at_, 1, w_.mtp.layer0.qsa.idx_k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, kv.mtp_qsa.idx_k_comp.gpu_addr);
                mm_argtable_set_addr(at_, 3, icpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, g_end - g_start, 1, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);
        }
    }

    // Move 37 R8/R9: Batched Multi-Slot MTP KV Prefill & Refresh (1x weight load + single 3D ragged KV & idx_comp dispatches!)
    void encode_mtp_kv_prefill_batched(const int* sids, const uint32_t* m_off, const uint32_t* m_cnt,
                                       const uint32_t* m_start_pos, uint32_t n_slots, uint32_t M_tot,
                                       uint64_t hc_packed_addr, uint64_t ids_packed_addr) {
        encode_embed(ids_packed_addr, s_ple_emb_.gpu_addr, M_tot, 1u);
        encode_rms_grouped(hc_packed_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, M_tot, 4u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        encode_rms_grouped(s_ple_emb_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, M_tot, 1u, Qwen38Config::H);
        mm_enc_barrier(ctx_);

        encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_blk_out_.gpu_addr, M_tot,      Qwen38Config::H, Qwen38Config::H, 0u);
        encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_hc_up_.gpu_addr,   M_tot * 4u, Qwen38Config::H, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        uint64_t bpa = mm_push_constants(ctx_, &M_tot, sizeof(M_tot));
        mm_enc_set_pipeline(ctx_, p_mtp_comb_);
        mm_argtable_set_addr(at_, 0, s_hc_up_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_blk_out_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_gdn_conv_.gpu_addr);
        mm_argtable_set_addr(at_, 3, bpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, M_tot, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        encode_hc_read(w_.mtp.layer0.attn_hc, M_tot, false, s_gdn_conv_.gpu_addr);

        constexpr uint32_t KV_ROW_OFF = 12288u;
        constexpr uint32_t KV_N       = Qwen38Config::QSA_FUSED_DIM - KV_ROW_OFF; // 1664
        QuantLinear kv_idx_slice = w_.mtp.layer0.qsa.qkv_idx_fused;
        kv_idx_slice.w.gpu_addr += (uint64_t)KV_ROW_OFF * Qwen38Config::H;
        kv_idx_slice.s.gpu_addr += (uint64_t)KV_ROW_OFF * (Qwen38Config::H / 64u) * 2ull;
        kv_idx_slice.b.gpu_addr += (uint64_t)KV_ROW_OFF * (Qwen38Config::H / 64u) * 2ull;
        encode_q8_linear(s_x_.gpu_addr, kv_idx_slice, s_attn_fused_.gpu_addr, M_tot, KV_N, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        RaggedQsaSlotHost hslots[MAX_SLOTS];
        uint32_t n_act = 0u, max_nt = 0u, max_gc = 0u;
        for (uint32_t si = 0; si < n_slots; ++si) {
            if (m_cnt[si] == 0u) continue;
            KVCacheSlot& kv = slots_[sids[si]];
            uint32_t sp = m_start_pos ? m_start_pos[si] : 0u;
            uint32_t gs = sp / 4u;
            uint32_t ge = (sp + m_cnt[si]) / 4u;
            uint32_t gc = (ge > gs) ? (ge - gs) : 0u;
            hslots[n_act++] = {kv.mtp_qsa.k_cache.gpu_addr, kv.mtp_qsa.v_cache.gpu_addr,
                               kv.mtp_qsa.idx_k_raw.gpu_addr, kv.mtp_qsa.idx_k_comp.gpu_addr,
                               m_off[si], m_cnt[si], sp, gs, gc, kv.rope_pos_offset};
            if (m_cnt[si] > max_nt) max_nt = m_cnt[si];
            if (gc > max_gc) max_gc = gc;
        }
        if (n_act == 0u) return;
        const float scale = 1.0f / std::sqrt((float)Qwen38Config::QSA_HD);
        RaggedQsaParamsHost qp{n_act, KV_N, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA, scale};
        uint64_t sa = mm_push_constants(ctx_, hslots, (size_t)n_act * sizeof(RaggedQsaSlotHost));
        uint64_t pa = mm_push_constants(ctx_, &qp, sizeof(qp));

        mm_enc_set_pipeline(ctx_, p_qsa_kv_only_r3d_);
        mm_argtable_set_addr(at_, 0, s_attn_fused_.gpu_addr);
        mm_argtable_set_addr(at_, 1, w_.mtp.layer0.qsa.k_norm.gpu_addr);
        mm_argtable_set_addr(at_, 2, sa);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, 3, max_nt, n_act, 128, 1, 1);
        mm_enc_barrier(ctx_);

        if (max_gc > 0u) {
            mm_enc_set_pipeline(ctx_, p_qsa_idx_comp_r3d_);
            mm_argtable_set_addr(at_, 0, w_.mtp.layer0.qsa.idx_k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 1, sa);
            mm_argtable_set_addr(at_, 2, pa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, max_gc, 1, n_act, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    // Move 37 R9: Batched Ragged MTP KV Refresh across ALL active slots (8.6x faster at c64: 4.52 ms -> 0.52 ms!)
    void encode_mtp_kv_refresh_batched(const int* slot_ids, uint32_t n_slots) {
        if (!use_bat_mtp_ref_r9_ || n_slots <= 1u) {
            for (uint32_t si = 0; si < n_slots; ++si) {
                KVCacheSlot& kv = slots_[slot_ids[si]];
                if (kv.mtp_pend_cnt > 0u) {
                    encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
                    mm_enc_barrier(ctx_);
                    kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
                    kv.mtp_pend_cnt = 0u;
                }
            }
            return;
        }
        int p_sids[MAX_SLOTS];
        uint32_t p_off[MAX_SLOTS], p_cnt[MAX_SLOTS], p_sp[MAX_SLOTS];
        uint32_t n_pend = 0u, M_tot = 0u;
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            if (kv.mtp_pend_cnt == 0u) continue;
            p_sids[n_pend] = slot_ids[si];
            p_off[n_pend]  = M_tot;
            p_cnt[n_pend]  = kv.mtp_pend_cnt;
            p_sp[n_pend]   = kv.mtp_pend_start;
            M_tot += kv.mtp_pend_cnt;
            n_pend++;
        }
        if (n_pend == 0u) return;
        if (n_pend == 1u) {
            KVCacheSlot& kv = slots_[p_sids[0]];
            encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
            mm_enc_barrier(ctx_);
            kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
            kv.mtp_pend_cnt = 0u;
            return;
        }
        // Pack pending HC + IDs into idle s_moe_out_ & s_bkt_sort_ via CPU memcpy (already coherent unified memory, 0 GPU blits!)
        for (uint32_t j = 0; j < n_pend; ++j) {
            KVCacheSlot& kv = slots_[p_sids[j]];
            std::memcpy((uint8_t*)s_moe_out_.cpu_ptr + (size_t)p_off[j] * hc_bytes,
                        kv.mtp_pend_hc.cpu_ptr, (size_t)p_cnt[j] * hc_bytes);
            std::memcpy((int32_t*)s_bkt_sort_.cpu_ptr + p_off[j],
                        kv.mtp_pend_id.cpu_ptr, (size_t)p_cnt[j] * sizeof(int32_t));
            kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
            kv.mtp_pend_cnt = 0u;
        }
        encode_mtp_kv_prefill_batched(p_sids, p_off, p_cnt, p_sp, n_pend, M_tot,
                                      s_moe_out_.gpu_addr, s_bkt_sort_.gpu_addr);
    }

    // Encode 1 full MTP step for `n_slots` streams (`B = n_slots`, input HC in `s_mtp_hc_`, input token IDs in `s_ids_`)
    // Outputs updated pre-mixer HC in `s_mtp_hc_`, logits in `s_logits_`, argmax in `s_arg_out_`!
    void encode_mtp_step(const int* slot_ids, const uint32_t* mtp_positions, uint32_t n_slots, bool need_all_logits) {
        const uint32_t B = n_slots;
        // 1. Embed token + pre_fc_norm_h on s_mtp_hc_
        encode_embed(s_ids_.gpu_addr, s_mtp_e_.gpu_addr, B, 1u);
        encode_rms_grouped(s_mtp_hc_.gpu_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, B, 4u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        encode_rms_grouped(s_mtp_e_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, B, 1u, Qwen38Config::H);
        mm_enc_barrier(ctx_);

        // 2. fc_embedding + fc_hidden (per-stream!) -> mtp_combine_hc -> s_mtp_hc_
        encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_mtp_fc_e_.gpu_addr, B,      Qwen38Config::H, Qwen38Config::H, 0u);
        encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_mtp_fc_h_.gpu_addr, B * 4u, Qwen38Config::H, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);

        uint64_t bpa = mm_push_constants(ctx_, &B, sizeof(B));
        mm_enc_set_pipeline(ctx_, p_mtp_comb_);
        mm_argtable_set_addr(at_, 0, s_mtp_fc_h_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_mtp_fc_e_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_mtp_hc_.gpu_addr);
        mm_argtable_set_addr(at_, 3, bpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        // 3. MTP Layer 0: QSA + MoE (fused HC inject+norm!)
        encode_hc_read(w_.mtp.layer0.attn_hc, B, true, s_mtp_hc_.gpu_addr, 0);
        encode_qsa_layer(w_.mtp.layer0.qsa, 0u, true, slot_ids, mtp_positions, n_slots, 1u);

        encode_hc_read(w_.mtp.layer0.mlp_hc, B, true, s_mtp_hc_.gpu_addr, 1);
        encode_moe(w_.mtp.layer0.moe, B, B >= 2u);

        // 4. Final HC mixer (fuses MLP inject into s_mtp_hc_!) + 144 MB SLC Q4 (or exact Q8) draft head!
        encode_hc_read(w_.mtp.final_hc, B, false, s_mtp_hc_.gpu_addr, (B >= 2u) ? 2 : 1);
        const bool slc_q4 = use_draft_q4_ && w_.has_draft_q4;
        const uint32_t dV = slc_q4 ? Qwen38Weights::DRAFT_VOCAB_N : Qwen38Config::VOCAB_SIZE;
        const uint32_t remap = slc_q4 ? Qwen38Weights::DRAFT_FREQ_N : 0u;
        if (slc_q4) {
            encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, B);
        } else {
            encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        }
        mm_enc_barrier(ctx_);
        if (!need_all_logits) {
            encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, B, dV, remap);
        } else {
            float max_delta = 18.0f;
            for (uint32_t si = 0; si < n_slots; ++si) {
                const auto& sp = slots_[slot_ids[si]].sp;
                float log_mp = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
                float d = std::min(18.0f, -log_mp) * std::max(0.05f, sp.temperature);
                if (si == 0 || d > max_delta) max_delta = d;
            }
            encode_cand_filter(s_logits_.gpu_addr, B, dV, remap, max_delta);
        }
    }

    // Run `depth` MTP draft steps for single slot (c1):
    // Greedy: ALL `depth` steps + KV refresh chained in ONE single GPU command buffer (ZERO CPU-GPU syncs!)
    int run_mtp_draft_c1(KVCacheSlot& kv, int32_t anchor_tok, int depth, int32_t* drafts_out, SparseDist* dists_out_opt) {
        const int sid = (int)(&kv - slots_);
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        std::memcpy(s_mtp_hc_.cpu_ptr, kv.mtp_hc_save.cpu_ptr, hc_bytes);
        ((int32_t*)s_ids_.cpu_ptr)[0] = anchor_tok;
        const uint32_t mpos = (kv.seq_len > 0u) ? (kv.seq_len - 1u) : 0u;

        if (!dists_out_opt) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (kv.mtp_pend_cnt > 0u) {
                encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
                mm_enc_barrier(ctx_);
                kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
                kv.mtp_pend_cnt = 0u;
            }
            for (int k = 0; k < depth; ++k) {
                uint32_t p = mpos + (uint32_t)k;
                uint64_t in_tok_addr  = s_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t);
                uint64_t out_tok_addr = s_ids_.gpu_addr + (uint64_t)(k + 1) * sizeof(int32_t);

                encode_embed(in_tok_addr, s_mtp_e_.gpu_addr, 1u, 1u);
                encode_rms_grouped(s_mtp_hc_.gpu_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, 1u, 4u, Qwen38Config::H);
                mm_enc_barrier(ctx_);
                encode_rms_grouped(s_mtp_e_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, 1u, 1u, Qwen38Config::H);
                mm_enc_barrier(ctx_);

                encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_mtp_fc_e_.gpu_addr, 1u, Qwen38Config::H, Qwen38Config::H, 0u);
                encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_mtp_fc_h_.gpu_addr, 4u, Qwen38Config::H, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);

                uint32_t B1 = 1u;
                uint64_t bpa = mm_push_constants(ctx_, &B1, sizeof(B1));
                mm_enc_set_pipeline(ctx_, p_mtp_comb_);
                mm_argtable_set_addr(at_, 0, s_mtp_fc_h_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_mtp_fc_e_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_mtp_hc_.gpu_addr);
                mm_argtable_set_addr(at_, 3, bpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                encode_hc_read(w_.mtp.layer0.attn_hc, 1u, true, s_mtp_hc_.gpu_addr, 0);
                encode_qsa_layer(w_.mtp.layer0.qsa, 0u, true, &sid, &p, 1u, 1u);

                encode_hc_read(w_.mtp.layer0.mlp_hc, 1u, true, s_mtp_hc_.gpu_addr, 1);
                encode_moe(w_.mtp.layer0.moe, 1u, false);

                encode_hc_read(w_.mtp.final_hc, 1u, false, s_mtp_hc_.gpu_addr, 1);
                const bool slc_q4 = use_draft_q4_ && w_.has_draft_q4;
                if (slc_q4) {
                    encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, 1u);
                } else {
                    encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
                }
                mm_enc_barrier(ctx_);
                encode_argmax(s_logits_.gpu_addr, out_tok_addr, 1u,
                              slc_q4 ? Qwen38Weights::DRAFT_VOCAB_N : Qwen38Config::VOCAB_SIZE,
                              slc_q4 ? Qwen38Weights::DRAFT_FREQ_N : 0u);
                if (k + 1 < depth) mm_enc_barrier(ctx_);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            const int32_t* out_ids = (const int32_t*)s_ids_.cpu_ptr;
            for (int k = 0; k < depth; ++k) drafts_out[k] = out_ids[k + 1];
            return depth;
        }

        // Stochastic T>0 MTP draft (step-by-step CPU exact SparseDist sampling for Leviathan/Chen)
        for (int k = 0; k < depth; ++k) {
            ((int32_t*)s_ids_.cpu_ptr)[0] = (k == 0) ? anchor_tok : drafts_out[k - 1];
            uint32_t p = mpos + (uint32_t)k;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (k == 0 && kv.mtp_pend_cnt > 0u) {
                encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
                mm_enc_barrier(ctx_);
                kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
                kv.mtp_pend_cnt = 0u;
            }
            encode_mtp_step(&sid, &p, 1u, true);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            build_dist_from_gpu_cands(0u, kv.sp, dists_out_opt[k]);
            drafts_out[k] = dists_out_opt[k].sample(kv.rng);
        }
        return depth;
    }

    // Move 37 Step-0 MTP + GPU Top-2 Softmax Confidence (0.39 ms!) -> leaves post-step-0 HC in s_mtp_hc_[0]!
    Top2Out run_mtp_step0_top2(KVCacheSlot& kv, int32_t anchor_tok) {
        const int sid = (int)(&kv - slots_);
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        std::memcpy(s_mtp_hc_.cpu_ptr, kv.mtp_hc_save.cpu_ptr, hc_bytes);
        ((int32_t*)s_ids_.cpu_ptr)[0] = anchor_tok;
        uint32_t mpos = (kv.seq_len > 0u) ? (kv.seq_len - 1u) : 0u;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (kv.mtp_pend_cnt > 0u) {
            encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
            mm_enc_barrier(ctx_);
            kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
            kv.mtp_pend_cnt = 0u;
        }
        encode_embed(s_ids_.gpu_addr, s_mtp_e_.gpu_addr, 1u, 1u);
        encode_rms_grouped(s_mtp_hc_.gpu_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, 1u, 4u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        encode_rms_grouped(s_mtp_e_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, 1u, 1u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_mtp_fc_e_.gpu_addr, 1u, Qwen38Config::H, Qwen38Config::H, 0u);
        encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_mtp_fc_h_.gpu_addr, 4u, Qwen38Config::H, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);
        uint32_t B1 = 1u;
        uint64_t bpa = mm_push_constants(ctx_, &B1, sizeof(B1));
        mm_enc_set_pipeline(ctx_, p_mtp_comb_);
        mm_argtable_set_addr(at_, 0, s_mtp_fc_h_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_mtp_fc_e_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_mtp_hc_.gpu_addr);
        mm_argtable_set_addr(at_, 3, bpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        encode_hc_read(w_.mtp.layer0.attn_hc, 1u, true, s_mtp_hc_.gpu_addr, 0);
        encode_qsa_layer(w_.mtp.layer0.qsa, 0u, true, &sid, &mpos, 1u, 1u);
        encode_hc_read(w_.mtp.layer0.mlp_hc, 1u, true, s_mtp_hc_.gpu_addr, 1);
        encode_moe(w_.mtp.layer0.moe, 1u, false);
        encode_hc_read(w_.mtp.final_hc, 1u, false, s_mtp_hc_.gpu_addr, 1);

        const bool slc_q4 = use_draft_q4_ && w_.has_draft_q4;
        if (slc_q4) encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, 1u);
        else        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        mm_enc_barrier(ctx_);
        encode_top2_conf(s_logits_.gpu_addr, s_top2_out_.gpu_addr, 1u,
                         slc_q4 ? Qwen38Weights::DRAFT_VOCAB_N : Qwen38Config::VOCAB_SIZE,
                         slc_q4 ? Qwen38Weights::DRAFT_FREQ_N : 0u);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        return ((const Top2Out*)s_top2_out_.cpu_ptr)[0];
    }

    // Move 37 Batched B=2 Tree Step-1 MTP Draft: drafts [a2, b2] from [a1, b1] in ONE single GPU CB (~0.45 ms)!
    void run_mtp_tree_step1(KVCacheSlot& kv, int32_t a1, int32_t b1, int32_t out2[2]) {
        const int sid = (int)(&kv - slots_);
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        // Duplicate post-step-0 HC from s_mtp_hc_[0] -> s_mtp_hc_[1]
        std::memcpy((uint8_t*)s_mtp_hc_.cpu_ptr + hc_bytes, s_mtp_hc_.cpu_ptr, hc_bytes);
        ((int32_t*)s_ids_.cpu_ptr)[0] = a1;
        ((int32_t*)s_ids_.cpu_ptr)[1] = b1;
        const uint32_t mpos = (kv.seq_len > 0u) ? (kv.seq_len - 1u) : 0u;
        uint32_t start_p = mpos + 1u;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        const uint32_t B = 2u;
        encode_embed(s_ids_.gpu_addr, s_mtp_e_.gpu_addr, B, 1u);
        encode_rms_grouped(s_mtp_hc_.gpu_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, B, 4u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        encode_rms_grouped(s_mtp_e_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, B, 1u, Qwen38Config::H);
        mm_enc_barrier(ctx_);
        encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_mtp_fc_e_.gpu_addr, B,      Qwen38Config::H, Qwen38Config::H, 0u);
        encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_mtp_fc_h_.gpu_addr, B * 4u, Qwen38Config::H, Qwen38Config::H, 0u);
        mm_enc_barrier(ctx_);
        uint64_t bpa = mm_push_constants(ctx_, &B, sizeof(B));
        mm_enc_set_pipeline(ctx_, p_mtp_comb_);
        mm_argtable_set_addr(at_, 0, s_mtp_fc_h_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_mtp_fc_e_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_mtp_hc_.gpu_addr);
        mm_argtable_set_addr(at_, 3, bpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        encode_hc_read(w_.mtp.layer0.attn_hc, B, true, s_mtp_hc_.gpu_addr, 0);
        // tree_br0_len = 1, tree_fork_pos = mpos -> b=0 (a1) attends 0..mpos+1, b=1 (b1) attends 0..mpos & mpos+2!
        encode_qsa_layer(w_.mtp.layer0.qsa, 0u, true, &sid, &start_p, 1u, B, 1u, mpos);
        encode_hc_read(w_.mtp.layer0.mlp_hc, B, true, s_mtp_hc_.gpu_addr, 1);
        encode_moe(w_.mtp.layer0.moe, B, true);
        encode_hc_read(w_.mtp.final_hc, B, false, s_mtp_hc_.gpu_addr, 2);

        const bool slc_q4 = use_draft_q4_ && w_.has_draft_q4;
        if (slc_q4) encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, B);
        else        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
        mm_enc_barrier(ctx_);
        encode_argmax(s_logits_.gpu_addr, s_arg_out_.gpu_addr, B,
                      slc_q4 ? Qwen38Weights::DRAFT_VOCAB_N : Qwen38Config::VOCAB_SIZE,
                      slc_q4 ? Qwen38Weights::DRAFT_FREQ_N : 0u);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        out2[0] = ((const int32_t*)s_arg_out_.cpu_ptr)[0];
        out2[1] = ((const int32_t*)s_arg_out_.cpu_ptr)[1];
    }

    // Continuation of greedy MTP chain for `rem_d` more steps (starting from post-step-0 HC in s_mtp_hc_[0]!)
    void run_mtp_draft_c1_cont(KVCacheSlot& kv, int32_t first_draft, int rem_d, int32_t* out_rem) {
        const int sid = (int)(&kv - slots_);
        ((int32_t*)s_ids_.cpu_ptr)[0] = first_draft;
        const uint32_t mpos = (kv.seq_len > 0u) ? (kv.seq_len - 1u) : 0u;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int k = 0; k < rem_d; ++k) {
            uint32_t p = mpos + 1u + (uint32_t)k;
            uint64_t in_tok_addr  = s_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t);
            uint64_t out_tok_addr = s_ids_.gpu_addr + (uint64_t)(k + 1) * sizeof(int32_t);

            encode_embed(in_tok_addr, s_mtp_e_.gpu_addr, 1u, 1u);
            encode_rms_grouped(s_mtp_hc_.gpu_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, 1u, 4u, Qwen38Config::H);
            mm_enc_barrier(ctx_);
            encode_rms_grouped(s_mtp_e_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, 1u, 1u, Qwen38Config::H);
            mm_enc_barrier(ctx_);
            encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_mtp_fc_e_.gpu_addr, 1u, Qwen38Config::H, Qwen38Config::H, 0u);
            encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_mtp_fc_h_.gpu_addr, 4u, Qwen38Config::H, Qwen38Config::H, 0u);
            mm_enc_barrier(ctx_);
            uint32_t B1 = 1u;
            uint64_t bpa = mm_push_constants(ctx_, &B1, sizeof(B1));
            mm_enc_set_pipeline(ctx_, p_mtp_comb_);
            mm_argtable_set_addr(at_, 0, s_mtp_fc_h_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_mtp_fc_e_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mtp_hc_.gpu_addr);
            mm_argtable_set_addr(at_, 3, bpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            encode_hc_read(w_.mtp.layer0.attn_hc, 1u, true, s_mtp_hc_.gpu_addr, 0);
            encode_qsa_layer(w_.mtp.layer0.qsa, 0u, true, &sid, &p, 1u, 1u);
            encode_hc_read(w_.mtp.layer0.mlp_hc, 1u, true, s_mtp_hc_.gpu_addr, 1);
            encode_moe(w_.mtp.layer0.moe, 1u, false);
            encode_hc_read(w_.mtp.final_hc, 1u, false, s_mtp_hc_.gpu_addr, 1);
            const bool slc_q4 = use_draft_q4_ && w_.has_draft_q4;
            if (slc_q4) encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, 1u);
            else        encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
            mm_enc_barrier(ctx_);
            encode_argmax(s_logits_.gpu_addr, out_tok_addr, 1u,
                          slc_q4 ? Qwen38Weights::DRAFT_VOCAB_N : Qwen38Config::VOCAB_SIZE,
                          slc_q4 ? Qwen38Weights::DRAFT_FREQ_N : 0u);
            if (k + 1 < rem_d) mm_enc_barrier(ctx_);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        const int32_t* out_ids = (const int32_t*)s_ids_.cpu_ptr;
        for (int k = 0; k < rem_d; ++k) out_rem[k] = out_ids[k + 1];
    }

    // Move 37 Adaptive Stochastic T>0 MTP Draft (uses free Simpson collision index + survival pruner, 100% lossless!)
    int run_mtp_draft_c1_adaptive_stoch(KVCacheSlot& kv, int32_t anchor_tok, int max_d,
                                        int32_t* drafts_out, SparseDist* dists_out) {
        const int sid = (int)(&kv - slots_);
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        std::memcpy(s_mtp_hc_.cpu_ptr, kv.mtp_hc_save.cpu_ptr, hc_bytes);
        const uint32_t mpos = (kv.seq_len > 0u) ? (kv.seq_len - 1u) : 0u;
        float cum_surv = 1.0f;
        int n_done = 0;
        for (int k = 0; k < max_d; ++k) {
            ((int32_t*)s_ids_.cpu_ptr)[0] = (k == 0) ? anchor_tok : drafts_out[k - 1];
            uint32_t p = mpos + (uint32_t)k;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (k == 0 && kv.mtp_pend_cnt > 0u) {
                encode_mtp_kv_prefill(kv, kv.mtp_pend_hc.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_start, kv.mtp_pend_cnt);
                mm_enc_barrier(ctx_);
                kv.mtp_pos = kv.mtp_pend_start + kv.mtp_pend_cnt;
                kv.mtp_pend_cnt = 0u;
            }
            encode_mtp_step(&sid, &p, 1u, true);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            build_dist_from_gpu_cands(0u, kv.sp, dists_out[k]);
            drafts_out[k] = dists_out[k].sample(kv.rng);
            n_done = k + 1;

            // Simpson collision index / sampled probability survival estimator (zero extra GPU cost!)
            float q_d = dists_out[k].prob_of(drafts_out[k]);
            float step_p = std::min(0.95f, 0.30f + 0.70f * q_d);
            cum_surv *= step_p;
            if (n_done >= 2 && cum_surv < 0.30f) break;
            if (n_done >= 3 && cum_surv < 0.60f) break;
            if (n_done >= 4 && cum_surv < 0.78f) break;
        }
        return n_done;
    }

    // Batched K-step (K=1..3) MTP draft across `n_slots` concurrent streams!
    // Greedy: ALL K steps chained in ONE single command buffer (ZERO CPU-GPU sync between steps!),
    // optionally recording exact GPU Top2 softmax p1 per (slot, step) for Move 37 Hetero Bayes Packing!
    void run_mtp_draft_batch_k(const int* slot_ids, const int32_t* anchors, uint32_t n_slots, int K_draft,
                               int32_t* drafts_out, SparseDist* dists_out_opt, float* draft_p1_out = nullptr) {
        const size_t hc_bytes = (size_t)Qwen38Config::HC_H * 2ull;
        uint32_t mpos[MAX_SLOTS];
        for (uint32_t si = 0; si < n_slots; ++si) {
            KVCacheSlot& kv = slots_[slot_ids[si]];
            std::memcpy((uint8_t*)s_mtp_hc_.cpu_ptr + (size_t)si * hc_bytes, kv.mtp_hc_save.cpu_ptr, hc_bytes);
            ((int32_t*)s_ids_.cpu_ptr)[si] = anchors[si];
            mpos[si] = (kv.seq_len > 0u) ? (kv.seq_len - 1u) : 0u;
        }

        if (!dists_out_opt) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_mtp_kv_refresh_batched(slot_ids, n_slots);
            for (int k = 0; k < K_draft; ++k) {
                uint32_t pos_k[MAX_SLOTS];
                for (uint32_t si = 0; si < n_slots; ++si) pos_k[si] = mpos[si] + (uint32_t)k;
                uint64_t in_ids  = s_ids_.gpu_addr + (uint64_t)k * n_slots * sizeof(int32_t);
                uint64_t out_ids = s_ids_.gpu_addr + (uint64_t)(k + 1) * n_slots * sizeof(int32_t);
                const uint32_t B = n_slots;

                encode_embed(in_ids, s_mtp_e_.gpu_addr, B, 1u);
                encode_rms_grouped(s_mtp_hc_.gpu_addr, w_.mtp.pre_fc_norm_h.gpu_addr, s_hc_norm_.gpu_addr, B, 4u, Qwen38Config::H);
                mm_enc_barrier(ctx_);
                encode_rms_grouped(s_mtp_e_.gpu_addr, w_.mtp.pre_fc_norm_e.gpu_addr, s_x_.gpu_addr, B, 1u, Qwen38Config::H);
                mm_enc_barrier(ctx_);

                encode_q8_linear(s_x_.gpu_addr,       w_.mtp.fc_e, s_mtp_fc_e_.gpu_addr, B,      Qwen38Config::H, Qwen38Config::H, 0u);
                encode_q8_linear(s_hc_norm_.gpu_addr, w_.mtp.fc_h, s_mtp_fc_h_.gpu_addr, B * 4u, Qwen38Config::H, Qwen38Config::H, 0u);
                mm_enc_barrier(ctx_);

                uint64_t bpa = mm_push_constants(ctx_, &B, sizeof(B));
                mm_enc_set_pipeline(ctx_, p_mtp_comb_);
                mm_argtable_set_addr(at_, 0, s_mtp_fc_h_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_mtp_fc_e_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_mtp_hc_.gpu_addr);
                mm_argtable_set_addr(at_, 3, bpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Qwen38Config::H / 4u + 255u) / 256u, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                encode_hc_read(w_.mtp.layer0.attn_hc, B, true, s_mtp_hc_.gpu_addr, 0);
                encode_qsa_layer(w_.mtp.layer0.qsa, 0u, true, slot_ids, pos_k, n_slots, 1u);
                encode_hc_read(w_.mtp.layer0.mlp_hc, B, true, s_mtp_hc_.gpu_addr, 1);
                encode_moe(w_.mtp.layer0.moe, B, B >= 2u);
                encode_hc_read(w_.mtp.final_hc, B, false, s_mtp_hc_.gpu_addr, (B >= 2u) ? 2 : 1);
                const bool slc_q4 = use_draft_q4_ && w_.has_draft_q4;
                const uint32_t dV = slc_q4 ? Qwen38Weights::DRAFT_VOCAB_N : Qwen38Config::VOCAB_SIZE;
                const uint32_t rm = slc_q4 ? Qwen38Weights::DRAFT_FREQ_N : 0u;
                if (slc_q4) encode_q4_draft_head(s_x_.gpu_addr, s_logits_.gpu_addr, B);
                else encode_q8_linear(s_x_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B, Qwen38Config::VOCAB_SIZE, Qwen38Config::H, 1u);
                mm_enc_barrier(ctx_);
                if (draft_p1_out) {
                    // top2_stage1 writes s_arg_val_ & s_arg_idx_ too -> stage2 writes Top2Out AND p_argmax2_ writes out_ids in parallel!
                    uint64_t t2_dst = s_top2_out_.gpu_addr + (uint64_t)k * n_slots * sizeof(Top2Out);
                    encode_top2_conf(s_logits_.gpu_addr, t2_dst, B, dV, rm);
                    ArgmaxParams ap{B, dV, 256u, rm};
                    uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                    mm_enc_set_pipeline(ctx_, p_argmax2_);
                    mm_argtable_set_addr(at_, 0, s_arg_val_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_arg_idx_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, out_ids);
                    mm_argtable_set_addr(at_, 3, apa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                } else {
                    encode_argmax(s_logits_.gpu_addr, out_ids, B, dV, rm);
                }
                if (k + 1 < K_draft) mm_enc_barrier(ctx_);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            const int32_t* all_ids = (const int32_t*)s_ids_.cpu_ptr;
            const Top2Out* all_t2  = (const Top2Out*)s_top2_out_.cpu_ptr;
            for (int k = 0; k < K_draft; ++k) {
                for (uint32_t si = 0; si < n_slots; ++si) {
                    drafts_out[si * (uint32_t)K_draft + (uint32_t)k] = all_ids[(k + 1) * (int)n_slots + (int)si];
                    if (draft_p1_out) {
                        draft_p1_out[si * (uint32_t)K_draft + (uint32_t)k] = all_t2[(size_t)k * n_slots + si].p1;
                    }
                }
            }
            return;
        }

        // Stochastic T>0 batched K-step draft
        for (int k = 0; k < K_draft; ++k) {
            uint32_t pos_k[MAX_SLOTS];
            for (uint32_t si = 0; si < n_slots; ++si) {
                ((int32_t*)s_ids_.cpu_ptr)[si] = (k == 0) ? anchors[si] : drafts_out[si * (uint32_t)K_draft + (uint32_t)(k - 1)];
                pos_k[si] = mpos[si] + (uint32_t)k;
            }
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (k == 0) {
                encode_mtp_kv_refresh_batched(slot_ids, n_slots);
            }
            encode_mtp_step(slot_ids, pos_k, n_slots, true);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            if (n_slots >= 12u) {
                const uint32_t nt = std::min<uint32_t>(8u, n_slots);
                std::thread ths[8];
                for (uint32_t t = 0; t < nt; ++t) {
                    uint32_t i0 = (t * n_slots) / nt;
                    uint32_t i1 = ((t + 1u) * n_slots) / nt;
                    ths[t] = std::thread([&, i0, i1]() {
                        std::vector<std::pair<float, int32_t>> lscratch;
                        for (uint32_t si = i0; si < i1; ++si) {
                            KVCacheSlot& kv = slots_[slot_ids[si]];
                            SparseDist& dst = dists_out_opt[si * (size_t)K_draft + (size_t)k];
                            build_dist_from_gpu_cands_mt(si, kv.sp, dst, lscratch);
                            drafts_out[si * (uint32_t)K_draft + (uint32_t)k] = dst.sample(kv.rng);
                        }
                    });
                }
                for (uint32_t t = 0; t < nt; ++t) ths[t].join();
            } else {
                for (uint32_t si = 0; si < n_slots; ++si) {
                    KVCacheSlot& kv = slots_[slot_ids[si]];
                    SparseDist& dst = dists_out_opt[si * (size_t)K_draft + (size_t)k];
                    build_dist_from_gpu_cands(si, kv.sp, dst);
                    drafts_out[si * (uint32_t)K_draft + (uint32_t)k] = dst.sample(kv.rng);
                }
            }
        }
    }
};

} // namespace qwen38
