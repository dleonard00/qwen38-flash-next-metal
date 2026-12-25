#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <list>
#include <vector>
#include "config.hpp"
#include "kv_cache.hpp"
#include "metal_bridge.h"

namespace qwen38 {

// Move 37 R3: Lazy GPU-Resident LRU Prefix Cache for Qwen3.8-Flash-Next!
// Stores snapshots directly in Metal buffers (0 bytes at startup, lazy up to 4 GiB LRU)
// and saves/restores ALL 36 GDN states + Layer-1 PLE + 12 QSA KV/idx + MTP KV/hc
// via a SINGLE Metal GPU DMA blit command buffer (~0.4 ms at 990 GB/s vs ~45 ms CPU memcpy!).
class PrefixCache {
public:
    struct Entry {
        std::vector<int32_t> tokens;
        uint32_t mtp_pos = 0;
        int32_t  ple_prev[2] = {Qwen38Config::EOS_PLE, Qwen38Config::EOS_PLE};
        MMBuffer* gpu_buf = nullptr;
        size_t off_ple_conv = 0;
        size_t off_gdn_conv = 0;
        size_t off_gdn_state = 0;
        size_t off_qsa_kv = 0;
        size_t off_mtp_kv = 0;
        size_t off_mtp_hc = 0;
        size_t mtp_hc_bytes = 0;
        size_t bytes = 0;
    };

    explicit PrefixCache(size_t max_bytes = 4ull << 30) : max_bytes_(max_bytes) {}
    ~PrefixCache() { clear(); }

    void attach_ctx(MMContext* ctx) { ctx_ = ctx; }
    size_t max_bytes() const { return max_bytes_; }

    bool has_match(const int32_t* prompt, size_t len) const {
        if (!ctx_ || len < 64u) return false;
        for (const auto& e : entries_) {
            size_t n = e.tokens.size();
            if ((n < len || (n == len && e.mtp_hc_bytes > 0)) &&
                std::memcmp(e.tokens.data(), prompt, n * sizeof(int32_t)) == 0) return true;
        }
        return false;
    }

    void clear() {
        for (auto& e : entries_) {
            if (e.gpu_buf && ctx_) mm_buf_free(ctx_, e.gpu_buf);
            e.gpu_buf = nullptr;
        }
        entries_.clear();
        cur_bytes_ = 0;
    }

    uint32_t restore_longest(const std::vector<int32_t>& prompt, KVCacheSlot& dst, bool allow_exact = true) {
        if (!ctx_ || dst.is_multimodal) return 0u;
        auto best_it = entries_.end();
        size_t best_len = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            size_t n = it->tokens.size();
            const bool len_ok = (n < prompt.size()) || (allow_exact && n == prompt.size() && it->mtp_hc_bytes > 0);
            if (n > best_len && len_ok &&
                std::memcmp(it->tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0) {
                best_len = n;
                best_it = it;
            }
        }
        if (best_it == entries_.end()) return 0u;
        if (best_it != entries_.begin()) entries_.splice(entries_.begin(), entries_, best_it);
        const Entry& e = entries_.front();
        const uint32_t n = (uint32_t)e.tokens.size();
        const uint32_t ng = n / Qwen38Config::IDX_COMPRESS;

        const size_t kv_b   = (size_t)n  * Qwen38Config::QSA_KV_DIM * 2ull;
        const size_t raw_b  = (size_t)n  * Qwen38Config::IDX_HD * 2ull;
        const size_t comp_b = (size_t)ng * Qwen38Config::IDX_HD * 2ull;
        const size_t qsa_one = 2ull * kv_b + raw_b + comp_b;

        const bool qsa_already_live =
            (dst.live_prefix_tokens.size() >= (size_t)n &&
             std::memcmp(dst.live_prefix_tokens.data(), e.tokens.data(), (size_t)n * sizeof(int32_t)) == 0);
        const bool mtp_already_live = (qsa_already_live && dst.live_mtp_pos >= e.mtp_pos);

        dst.ple.cur = 0;
        dst.ple.prev_ids[0] = e.ple_prev[0];
        dst.ple.prev_ids[1] = e.ple_prev[1];
        for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) dst.gdn[i].cur = 0;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_ple_conv, dst.ple.conv_ring.buf, dst.ple.conv_ring.offset, PleLayerState::CONV_ONE);
        for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) {
            mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_gdn_conv + (size_t)i * GdnLayerState::CONV_ONE,
                            dst.gdn[i].conv_ring.buf, dst.gdn[i].conv_ring.offset, GdnLayerState::CONV_ONE);
            mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_gdn_state + (size_t)i * GdnLayerState::STATE_ONE,
                            dst.gdn[i].state_ring.buf, dst.gdn[i].state_ring.offset, GdnLayerState::STATE_ONE);
        }
        if (!qsa_already_live) {
            for (uint32_t i = 0; i < Qwen38Config::NUM_QSA_LAYERS; ++i) {
                size_t base = e.off_qsa_kv + (size_t)i * qsa_one;
                mm_enc_copy_buf(ctx_, e.gpu_buf, base,                dst.qsa[i].k_cache.buf,    dst.qsa[i].k_cache.offset,    kv_b);
                mm_enc_copy_buf(ctx_, e.gpu_buf, base + kv_b,         dst.qsa[i].v_cache.buf,    dst.qsa[i].v_cache.offset,    kv_b);
                mm_enc_copy_buf(ctx_, e.gpu_buf, base + 2ull * kv_b,  dst.qsa[i].idx_k_raw.buf,  dst.qsa[i].idx_k_raw.offset,  raw_b);
                if (comp_b > 0) {
                    mm_enc_copy_buf(ctx_, e.gpu_buf, base + 2ull * kv_b + raw_b, dst.qsa[i].idx_k_comp.buf, dst.qsa[i].idx_k_comp.offset, comp_b);
                }
            }
        }
        if (dst.has_mtp && e.mtp_pos > 0 && e.off_mtp_hc > e.off_mtp_kv) {
            if (!mtp_already_live) {
                const uint32_t mng = e.mtp_pos / Qwen38Config::IDX_COMPRESS;
                const size_t mkv_b  = (size_t)e.mtp_pos * Qwen38Config::QSA_KV_DIM * 2ull;
                const size_t mraw_b = (size_t)e.mtp_pos * Qwen38Config::IDX_HD * 2ull;
                const size_t mcmp_b = (size_t)mng * Qwen38Config::IDX_HD * 2ull;
                mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_mtp_kv,                dst.mtp_qsa.k_cache.buf,    dst.mtp_qsa.k_cache.offset,    mkv_b);
                mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_mtp_kv + mkv_b,        dst.mtp_qsa.v_cache.buf,    dst.mtp_qsa.v_cache.offset,    mkv_b);
                mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_mtp_kv + 2ull * mkv_b, dst.mtp_qsa.idx_k_raw.buf,  dst.mtp_qsa.idx_k_raw.offset,  mraw_b);
                if (mcmp_b > 0) {
                    mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_mtp_kv + 2ull * mkv_b + mraw_b, dst.mtp_qsa.idx_k_comp.buf, dst.mtp_qsa.idx_k_comp.offset, mcmp_b);
                }
            }
            if (e.mtp_hc_bytes > 0 && dst.mtp_hc_save.buf) {
                mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_mtp_hc, dst.mtp_hc_save.buf, dst.mtp_hc_save.offset, e.mtp_hc_bytes);
            }
            dst.mtp_pos = e.mtp_pos;
        } else {
            if (e.mtp_hc_bytes > 0 && dst.mtp_hc_save.buf) {
                mm_enc_copy_buf(ctx_, e.gpu_buf, e.off_mtp_hc, dst.mtp_hc_save.buf, dst.mtp_hc_save.offset, e.mtp_hc_bytes);
            }
            dst.mtp_pos = 0;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        dst.seq_len = n;
        dst.mtp_pend_cnt = 0;
        if (!qsa_already_live) {
            dst.live_prefix_tokens = e.tokens;
        } else {
            dst.live_prefix_tokens.resize(n);
        }
        dst.live_mtp_pos = dst.mtp_pos;
        return n;
    }

    void save(const int32_t* toks, uint32_t n, const KVCacheSlot& src) {
        if (!ctx_ || n < 32u || src.is_multimodal) return;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens.size() == n && std::memcmp(it->tokens.data(), toks, n * sizeof(int32_t)) == 0) {
                entries_.splice(entries_.begin(), entries_, it);
                return;
            }
        }
        const uint32_t ng = n / Qwen38Config::IDX_COMPRESS;
        const size_t kv_b   = (size_t)n  * Qwen38Config::QSA_KV_DIM * 2ull;
        const size_t raw_b  = (size_t)n  * Qwen38Config::IDX_HD * 2ull;
        const size_t comp_b = (size_t)ng * Qwen38Config::IDX_HD * 2ull;
        const size_t qsa_one = 2ull * kv_b + raw_b + comp_b;

        const bool save_mtp = (src.has_mtp && src.mtp_pos > 0 && src.mtp_pos <= n);
        const bool save_hc  = (src.mtp_hc_save.buf != nullptr && src.mtp_hc_save.size > 0);
        const uint32_t mng = save_mtp ? (src.mtp_pos / Qwen38Config::IDX_COMPRESS) : 0u;
        const size_t mkv_b  = save_mtp ? ((size_t)src.mtp_pos * Qwen38Config::QSA_KV_DIM * 2ull) : 0ull;
        const size_t mraw_b = save_mtp ? ((size_t)src.mtp_pos * Qwen38Config::IDX_HD * 2ull) : 0ull;
        const size_t mcmp_b = save_mtp ? ((size_t)mng * Qwen38Config::IDX_HD * 2ull) : 0ull;
        const size_t mtp_kv_tot = save_mtp ? (2ull * mkv_b + mraw_b + mcmp_b) : 0ull;
        const size_t mtp_hc_sz  = save_hc ? src.mtp_hc_save.size : 0ull;

        auto a256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        Entry e;
        e.tokens.assign(toks, toks + n);
        e.ple_prev[0] = src.ple.prev_ids[0];
        e.ple_prev[1] = src.ple.prev_ids[1];
        e.mtp_pos = save_mtp ? src.mtp_pos : 0u;
        e.mtp_hc_bytes = mtp_hc_sz;

        size_t off = 0;
        e.off_ple_conv  = off; off += a256(PleLayerState::CONV_ONE);
        e.off_gdn_conv  = off; off += a256((size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::CONV_ONE);
        e.off_gdn_state = off; off += a256((size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::STATE_ONE);
        e.off_qsa_kv    = off; off += a256((size_t)Qwen38Config::NUM_QSA_LAYERS * qsa_one);
        e.off_mtp_kv    = off; off += a256(mtp_kv_tot);
        e.off_mtp_hc    = off; off += a256(mtp_hc_sz);
        e.bytes         = (off + 4095ull) & ~4095ull;
        if (e.bytes > max_bytes_) return;

        while (cur_bytes_ + e.bytes > max_bytes_ && !entries_.empty()) {
            if (entries_.back().gpu_buf) mm_buf_free(ctx_, entries_.back().gpu_buf);
            cur_bytes_ -= entries_.back().bytes;
            entries_.pop_back();
        }
        e.gpu_buf = mm_buf_alloc(ctx_, e.bytes);
        if (!e.gpu_buf) return;
        mm_residency_commit(ctx_);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        mm_enc_copy_buf(ctx_, src.ple.conv_ring.buf, src.ple.conv_ring.offset + (size_t)src.ple.cur * PleLayerState::CONV_ONE,
                        e.gpu_buf, e.off_ple_conv, PleLayerState::CONV_ONE);
        for (uint32_t i = 0; i < Qwen38Config::NUM_GDN_LAYERS; ++i) {
            int c = src.gdn[i].cur;
            mm_enc_copy_buf(ctx_, src.gdn[i].conv_ring.buf, src.gdn[i].conv_ring.offset + (size_t)c * GdnLayerState::CONV_ONE,
                            e.gpu_buf, e.off_gdn_conv + (size_t)i * GdnLayerState::CONV_ONE, GdnLayerState::CONV_ONE);
            mm_enc_copy_buf(ctx_, src.gdn[i].state_ring.buf, src.gdn[i].state_ring.offset + (size_t)c * GdnLayerState::STATE_ONE,
                            e.gpu_buf, e.off_gdn_state + (size_t)i * GdnLayerState::STATE_ONE, GdnLayerState::STATE_ONE);
        }
        for (uint32_t i = 0; i < Qwen38Config::NUM_QSA_LAYERS; ++i) {
            size_t base = e.off_qsa_kv + (size_t)i * qsa_one;
            mm_enc_copy_buf(ctx_, src.qsa[i].k_cache.buf,    src.qsa[i].k_cache.offset,    e.gpu_buf, base,                kv_b);
            mm_enc_copy_buf(ctx_, src.qsa[i].v_cache.buf,    src.qsa[i].v_cache.offset,    e.gpu_buf, base + kv_b,         kv_b);
            mm_enc_copy_buf(ctx_, src.qsa[i].idx_k_raw.buf,  src.qsa[i].idx_k_raw.offset,  e.gpu_buf, base + 2ull * kv_b,  raw_b);
            if (comp_b > 0) {
                mm_enc_copy_buf(ctx_, src.qsa[i].idx_k_comp.buf, src.qsa[i].idx_k_comp.offset, e.gpu_buf, base + 2ull * kv_b + raw_b, comp_b);
            }
        }
        if (save_mtp) {
            mm_enc_copy_buf(ctx_, src.mtp_qsa.k_cache.buf,    src.mtp_qsa.k_cache.offset,    e.gpu_buf, e.off_mtp_kv,                mkv_b);
            mm_enc_copy_buf(ctx_, src.mtp_qsa.v_cache.buf,    src.mtp_qsa.v_cache.offset,    e.gpu_buf, e.off_mtp_kv + mkv_b,        mkv_b);
            mm_enc_copy_buf(ctx_, src.mtp_qsa.idx_k_raw.buf,  src.mtp_qsa.idx_k_raw.offset,  e.gpu_buf, e.off_mtp_kv + 2ull * mkv_b, mraw_b);
            if (mcmp_b > 0) {
                mm_enc_copy_buf(ctx_, src.mtp_qsa.idx_k_comp.buf, src.mtp_qsa.idx_k_comp.offset, e.gpu_buf, e.off_mtp_kv + 2ull * mkv_b + mraw_b, mcmp_b);
            }
        }
        if (save_hc) {
            mm_enc_copy_buf(ctx_, src.mtp_hc_save.buf, src.mtp_hc_save.offset, e.gpu_buf, e.off_mtp_hc, mtp_hc_sz);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        cur_bytes_ += e.bytes;
        entries_.push_front(std::move(e));
    }

    // Move 37 R6: Zero-Split Inline Snapshot Save (commits pre-captured GDN+PLE+MTP_HC snap + append-only QSA KV AFTER token 0!)
    void save_from_snap(const int32_t* toks, uint32_t n, const KVCacheSlot& src,
                        const GpuSlice& snap_ple_conv, const int32_t snap_ple_prev[2],
                        const GpuSlice& snap_gdn_conv, const GpuSlice& snap_gdn_state,
                        const GpuSlice& snap_mtp_hc, uint32_t snap_mtp_pos) {
        if (!ctx_ || n < 32u || src.is_multimodal) return;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens.size() == n && std::memcmp(it->tokens.data(), toks, n * sizeof(int32_t)) == 0) {
                entries_.splice(entries_.begin(), entries_, it);
                return;
            }
        }
        const uint32_t ng = n / Qwen38Config::IDX_COMPRESS;
        const size_t kv_b   = (size_t)n  * Qwen38Config::QSA_KV_DIM * 2ull;
        const size_t raw_b  = (size_t)n  * Qwen38Config::IDX_HD * 2ull;
        const size_t comp_b = (size_t)ng * Qwen38Config::IDX_HD * 2ull;
        const size_t qsa_one = 2ull * kv_b + raw_b + comp_b;

        const bool save_mtp = (src.has_mtp && snap_mtp_pos > 0 && snap_mtp_pos <= n);
        const uint32_t mng = save_mtp ? (snap_mtp_pos / Qwen38Config::IDX_COMPRESS) : 0u;
        const size_t mkv_b  = save_mtp ? ((size_t)snap_mtp_pos * Qwen38Config::QSA_KV_DIM * 2ull) : 0ull;
        const size_t mraw_b = save_mtp ? ((size_t)snap_mtp_pos * Qwen38Config::IDX_HD * 2ull) : 0ull;
        const size_t mcmp_b = save_mtp ? ((size_t)mng * Qwen38Config::IDX_HD * 2ull) : 0ull;
        const size_t mtp_kv_tot = save_mtp ? (2ull * mkv_b + mraw_b + mcmp_b) : 0ull;
        const size_t mtp_hc_sz  = save_mtp ? src.mtp_hc_save.size : 0ull;

        auto a256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        Entry e;
        e.tokens.assign(toks, toks + n);
        e.ple_prev[0] = snap_ple_prev[0];
        e.ple_prev[1] = snap_ple_prev[1];
        e.mtp_pos = save_mtp ? snap_mtp_pos : 0u;
        e.mtp_hc_bytes = mtp_hc_sz;

        size_t off = 0;
        e.off_ple_conv  = off; off += a256(PleLayerState::CONV_ONE);
        e.off_gdn_conv  = off; off += a256((size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::CONV_ONE);
        e.off_gdn_state = off; off += a256((size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::STATE_ONE);
        e.off_qsa_kv    = off; off += a256((size_t)Qwen38Config::NUM_QSA_LAYERS * qsa_one);
        e.off_mtp_kv    = off; off += a256(mtp_kv_tot);
        e.off_mtp_hc    = off; off += a256(mtp_hc_sz);
        e.bytes         = (off + 4095ull) & ~4095ull;
        if (e.bytes > max_bytes_) return;

        while (cur_bytes_ + e.bytes > max_bytes_ && !entries_.empty()) {
            if (entries_.back().gpu_buf) mm_buf_free(ctx_, entries_.back().gpu_buf);
            cur_bytes_ -= entries_.back().bytes;
            entries_.pop_back();
        }
        e.gpu_buf = mm_buf_alloc(ctx_, e.bytes);
        if (!e.gpu_buf) return;
        mm_residency_commit(ctx_);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        mm_enc_copy_buf(ctx_, snap_ple_conv.buf,  snap_ple_conv.offset,  e.gpu_buf, e.off_ple_conv,  PleLayerState::CONV_ONE);
        mm_enc_copy_buf(ctx_, snap_gdn_conv.buf,  snap_gdn_conv.offset,  e.gpu_buf, e.off_gdn_conv,  (size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::CONV_ONE);
        mm_enc_copy_buf(ctx_, snap_gdn_state.buf, snap_gdn_state.offset, e.gpu_buf, e.off_gdn_state, (size_t)Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::STATE_ONE);
        for (uint32_t i = 0; i < Qwen38Config::NUM_QSA_LAYERS; ++i) {
            size_t base = e.off_qsa_kv + (size_t)i * qsa_one;
            mm_enc_copy_buf(ctx_, src.qsa[i].k_cache.buf,    src.qsa[i].k_cache.offset,    e.gpu_buf, base,                kv_b);
            mm_enc_copy_buf(ctx_, src.qsa[i].v_cache.buf,    src.qsa[i].v_cache.offset,    e.gpu_buf, base + kv_b,         kv_b);
            mm_enc_copy_buf(ctx_, src.qsa[i].idx_k_raw.buf,  src.qsa[i].idx_k_raw.offset,  e.gpu_buf, base + 2ull * kv_b,  raw_b);
            if (comp_b > 0) {
                mm_enc_copy_buf(ctx_, src.qsa[i].idx_k_comp.buf, src.qsa[i].idx_k_comp.offset, e.gpu_buf, base + 2ull * kv_b + raw_b, comp_b);
            }
        }
        if (save_mtp) {
            mm_enc_copy_buf(ctx_, src.mtp_qsa.k_cache.buf,    src.mtp_qsa.k_cache.offset,    e.gpu_buf, e.off_mtp_kv,                mkv_b);
            mm_enc_copy_buf(ctx_, src.mtp_qsa.v_cache.buf,    src.mtp_qsa.v_cache.offset,    e.gpu_buf, e.off_mtp_kv + mkv_b,        mkv_b);
            mm_enc_copy_buf(ctx_, src.mtp_qsa.idx_k_raw.buf,  src.mtp_qsa.idx_k_raw.offset,  e.gpu_buf, e.off_mtp_kv + 2ull * mkv_b, mraw_b);
            if (mcmp_b > 0) {
                mm_enc_copy_buf(ctx_, src.mtp_qsa.idx_k_comp.buf, src.mtp_qsa.idx_k_comp.offset, e.gpu_buf, e.off_mtp_kv + 2ull * mkv_b + mraw_b, mcmp_b);
            }
            mm_enc_copy_buf(ctx_, snap_mtp_hc.buf, snap_mtp_hc.offset, e.gpu_buf, e.off_mtp_hc, mtp_hc_sz);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        cur_bytes_ += e.bytes;
        entries_.push_front(std::move(e));
    }

private:
    MMContext* ctx_ = nullptr;
    size_t max_bytes_;
    size_t cur_bytes_ = 0;
    std::list<Entry> entries_;
};

} // namespace qwen38
