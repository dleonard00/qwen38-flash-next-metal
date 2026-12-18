#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <list>
#include <thread>
#include <vector>
#include "config.hpp"
#include "kv_cache.hpp"

namespace qwen38 {

// Exact 8-thread parallel LRU Prefix Cache for Qwen3.8-Flash-Next
// Saves/restores ALL 36 GDN states + Layer-1 PLE conv/prev_ids + 12 QSA KV/indexer + MTP KV/hc_save!
class PrefixCache {
public:
    struct Entry {
        std::vector<int32_t> tokens;
        uint32_t mtp_pos = 0;
        int32_t  ple_prev[2] = {Qwen38Config::EOS_PLE, Qwen38Config::EOS_PLE};
        std::vector<uint8_t> ple_conv;    // 9 * 10240 * 2 B = 184 KB
        std::vector<uint8_t> gdn_conv;    // 36 * 61.4 KB = 2.21 MB
        std::vector<uint8_t> gdn_state;   // 36 * 3.15 MB = 113.2 MB
        std::vector<uint8_t> qsa_kv;      // 12 * (2*len*512*2 + len*128*2 + (len/4)*128*2)
        std::vector<uint8_t> mtp_kv;
        std::vector<uint8_t> mtp_hc;      // 10240 * 2 B
        size_t bytes = 0;
    };

    explicit PrefixCache(size_t max_bytes = 4ull << 30) : max_bytes_(max_bytes) {}

    void clear() { entries_.clear(); cur_bytes_ = 0; }

    uint32_t restore_longest(const std::vector<int32_t>& prompt, KVCacheSlot& dst) {
        auto best_it = entries_.end();
        size_t best_len = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            size_t n = it->tokens.size();
            if (n > best_len && n < prompt.size() &&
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

        dst.ple.cur = 0;
        dst.ple.prev_ids[0] = e.ple_prev[0];
        dst.ple.prev_ids[1] = e.ple_prev[1];
        std::memcpy(dst.ple.conv_ptr(0), e.ple_conv.data(), PleLayerState::CONV_ONE);

        constexpr int NT = 8;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            th.emplace_back([&, t]() {
                for (uint32_t i = (uint32_t)t; i < Qwen38Config::NUM_GDN_LAYERS; i += NT) {
                    dst.gdn[i].cur = 0;
                    std::memcpy(dst.gdn[i].conv_ptr(0),  e.gdn_conv.data()  + i * GdnLayerState::CONV_ONE,  GdnLayerState::CONV_ONE);
                    std::memcpy(dst.gdn[i].state_ptr(0), e.gdn_state.data() + i * GdnLayerState::STATE_ONE, GdnLayerState::STATE_ONE);
                }
                for (uint32_t i = (uint32_t)t; i < Qwen38Config::NUM_QSA_LAYERS; i += NT) {
                    const uint8_t* src = e.qsa_kv.data() + i * qsa_one;
                    std::memcpy(dst.qsa[i].k_cache.cpu_ptr,    src,                     kv_b);
                    std::memcpy(dst.qsa[i].v_cache.cpu_ptr,    src + kv_b,              kv_b);
                    std::memcpy(dst.qsa[i].idx_k_raw.cpu_ptr,  src + 2ull * kv_b,       raw_b);
                    if (comp_b > 0) std::memcpy(dst.qsa[i].idx_k_comp.cpu_ptr, src + 2ull * kv_b + raw_b, comp_b);
                }
            });
        }
        for (auto& x : th) x.join();

        dst.seq_len = n;
        dst.mtp_pend_cnt = 0;
        if (dst.has_mtp && e.mtp_pos > 0 && !e.mtp_kv.empty()) {
            const uint32_t mng = e.mtp_pos / Qwen38Config::IDX_COMPRESS;
            const size_t mkv_b  = (size_t)e.mtp_pos * Qwen38Config::QSA_KV_DIM * 2ull;
            const size_t mraw_b = (size_t)e.mtp_pos * Qwen38Config::IDX_HD * 2ull;
            const size_t mcmp_b = (size_t)mng * Qwen38Config::IDX_HD * 2ull;
            std::memcpy(dst.mtp_qsa.k_cache.cpu_ptr,   e.mtp_kv.data(),                  mkv_b);
            std::memcpy(dst.mtp_qsa.v_cache.cpu_ptr,   e.mtp_kv.data() + mkv_b,          mkv_b);
            std::memcpy(dst.mtp_qsa.idx_k_raw.cpu_ptr, e.mtp_kv.data() + 2ull * mkv_b,   mraw_b);
            if (mcmp_b > 0) std::memcpy(dst.mtp_qsa.idx_k_comp.cpu_ptr, e.mtp_kv.data() + 2ull * mkv_b + mraw_b, mcmp_b);
            std::memcpy(dst.mtp_hc_save.cpu_ptr, e.mtp_hc.data(), e.mtp_hc.size());
            dst.mtp_pos = e.mtp_pos;
        } else {
            dst.mtp_pos = 0;
        }
        return n;
    }

    void save(const int32_t* toks, uint32_t n, const KVCacheSlot& src) {
        if (n < 32u) return;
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

        Entry e;
        e.tokens.assign(toks, toks + n);
        e.ple_prev[0] = src.ple.prev_ids[0];
        e.ple_prev[1] = src.ple.prev_ids[1];
        e.ple_conv.resize(PleLayerState::CONV_ONE);
        std::memcpy(e.ple_conv.data(), src.ple.conv_ptr(src.ple.cur), PleLayerState::CONV_ONE);
        e.gdn_conv.resize(Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::CONV_ONE);
        e.gdn_state.resize(Qwen38Config::NUM_GDN_LAYERS * GdnLayerState::STATE_ONE);
        e.qsa_kv.resize(Qwen38Config::NUM_QSA_LAYERS * qsa_one);

        constexpr int NT = 8;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            th.emplace_back([&, t]() {
                for (uint32_t i = (uint32_t)t; i < Qwen38Config::NUM_GDN_LAYERS; i += NT) {
                    int c = src.gdn[i].cur;
                    std::memcpy(e.gdn_conv.data()  + i * GdnLayerState::CONV_ONE,  src.gdn[i].conv_ptr(c),  GdnLayerState::CONV_ONE);
                    std::memcpy(e.gdn_state.data() + i * GdnLayerState::STATE_ONE, src.gdn[i].state_ptr(c), GdnLayerState::STATE_ONE);
                }
                for (uint32_t i = (uint32_t)t; i < Qwen38Config::NUM_QSA_LAYERS; i += NT) {
                    uint8_t* dstp = e.qsa_kv.data() + i * qsa_one;
                    std::memcpy(dstp,                      src.qsa[i].k_cache.cpu_ptr,   kv_b);
                    std::memcpy(dstp + kv_b,               src.qsa[i].v_cache.cpu_ptr,   kv_b);
                    std::memcpy(dstp + 2ull * kv_b,        src.qsa[i].idx_k_raw.cpu_ptr, raw_b);
                    if (comp_b > 0) std::memcpy(dstp + 2ull * kv_b + raw_b, src.qsa[i].idx_k_comp.cpu_ptr, comp_b);
                }
            });
        }
        for (auto& x : th) x.join();

        if (src.has_mtp && src.mtp_pos > 0 && src.mtp_pos <= n) {
            e.mtp_pos = src.mtp_pos;
            const uint32_t mng = e.mtp_pos / Qwen38Config::IDX_COMPRESS;
            const size_t mkv_b  = (size_t)e.mtp_pos * Qwen38Config::QSA_KV_DIM * 2ull;
            const size_t mraw_b = (size_t)e.mtp_pos * Qwen38Config::IDX_HD * 2ull;
            const size_t mcmp_b = (size_t)mng * Qwen38Config::IDX_HD * 2ull;
            e.mtp_kv.resize(2ull * mkv_b + mraw_b + mcmp_b);
            std::memcpy(e.mtp_kv.data(),                  src.mtp_qsa.k_cache.cpu_ptr,   mkv_b);
            std::memcpy(e.mtp_kv.data() + mkv_b,          src.mtp_qsa.v_cache.cpu_ptr,   mkv_b);
            std::memcpy(e.mtp_kv.data() + 2ull * mkv_b,   src.mtp_qsa.idx_k_raw.cpu_ptr, mraw_b);
            if (mcmp_b > 0) std::memcpy(e.mtp_kv.data() + 2ull * mkv_b + mraw_b, src.mtp_qsa.idx_k_comp.cpu_ptr, mcmp_b);
            e.mtp_hc.resize(src.mtp_hc_save.size);
            std::memcpy(e.mtp_hc.data(), src.mtp_hc_save.cpu_ptr, e.mtp_hc.size());
        }

        e.bytes = e.ple_conv.size() + e.gdn_conv.size() + e.gdn_state.size() +
                  e.qsa_kv.size() + e.mtp_kv.size() + e.mtp_hc.size();
        while (cur_bytes_ + e.bytes > max_bytes_ && !entries_.empty()) {
            cur_bytes_ -= entries_.back().bytes;
            entries_.pop_back();
        }
        cur_bytes_ += e.bytes;
        entries_.push_front(std::move(e));
    }

private:
    size_t max_bytes_;
    size_t cur_bytes_ = 0;
    std::list<Entry> entries_;
};

} // namespace qwen38
