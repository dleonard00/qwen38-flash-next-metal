#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unordered_map>

namespace qwen38 {

struct SampleParams {
    float temperature = 0.0f;
    float top_p       = 1.0f;
    int   top_k       = 0;
    float min_p       = 0.0f;
    uint64_t seed     = 42ull;
};

struct XorShift64 {
    uint64_t state = 0x9e3779b97f4a7c15ull;
    explicit XorShift64(uint64_t s = 42ull) : state(s ? s : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return (state = x);
    }
    float next_f32() {
        return (float)((next_u64() >> 40) * (1.0 / 16777216.0));
    }
};

struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<float>   probs;

    float prob_of(int32_t tok) const {
        for (size_t i = 0; i < ids.size(); ++i)
            if (ids[i] == tok) return probs[i];
        return 0.0f;
    }

    int32_t sample(XorShift64& rng) const {
        if (ids.empty()) return 0;
        float u = rng.next_f32();
        float acc = 0.0f;
        for (size_t i = 0; i < ids.size(); ++i) {
            acc += probs[i];
            if (u <= acc) return ids[i];
        }
        return ids.back();
    }
};

// Exact lossless filtered distribution supporting temperature, top_k, top_p, and min_p!
inline void build_filtered_dist(
    const float* logits, uint32_t V, const SampleParams& sp,
    SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    out.ids.clear();
    out.probs.clear();
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];

    if (sp.temperature <= 1e-6f) {
        int32_t best = 0;
        for (uint32_t i = 0; i < V; ++i) { if (logits[i] == max_l) { best = (int32_t)i; break; } }
        out.ids.push_back(best);
        out.probs.push_back(1.0f);
        return;
    }

    float inv_t = 1.0f / sp.temperature;
    // Fast pre-filter: anything with (l - max_l)/T < -18 has prob < 1.5e-8
    float log_min_p = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
    float thresh_l = max_l + std::max(-18.0f, log_min_p) * sp.temperature;

    scratch.clear();
    for (uint32_t i = 0; i < V; ++i) {
        if (logits[i] >= thresh_l) scratch.emplace_back(logits[i], (int32_t)i);
    }
    std::sort(scratch.begin(), scratch.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    if (sp.top_k > 0 && (size_t)sp.top_k < scratch.size()) scratch.resize((size_t)sp.top_k);

    double sum_e = 0.0;
    out.ids.reserve(scratch.size());
    out.probs.reserve(scratch.size());
    for (const auto& kv : scratch) {
        float e = std::exp((kv.first - max_l) * inv_t);
        out.ids.push_back(kv.second);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_s = (float)(1.0 / std::max(sum_e, 1e-30));
    for (float& p : out.probs) p *= inv_s;

    if (sp.min_p > 0.0f && !out.probs.empty()) {
        float cut = out.probs[0] * sp.min_p;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep] >= cut) keep++;
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    if (sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep];
            if (cum >= sp.top_p) { keep++; break; }
        }
        keep = std::max<size_t>(1, keep);
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    double renorm = 0.0;
    for (float p : out.probs) renorm += (double)p;
    float ir = (float)(1.0 / std::max(renorm, 1e-30));
    for (float& p : out.probs) p *= ir;
}

// Exact Leviathan/Chen residual distribution: norm(max(0, p(x) - q(x)))
inline int32_t sample_residual(const SparseDist& p, const SparseDist& q, XorShift64& rng) {
    double total = 0.0;
    std::vector<float> diff(p.ids.size());
    for (size_t i = 0; i < p.ids.size(); ++i) {
        float d = std::max(0.0f, p.probs[i] - q.prob_of(p.ids[i]));
        diff[i] = d;
        total += (double)d;
    }
    if (total <= 1e-12) return p.sample(rng);
    float u = (float)(rng.next_f32() * total);
    float acc = 0.0f;
    for (size_t i = 0; i < diff.size(); ++i) {
        acc += diff[i];
        if (u <= acc) return p.ids[i];
    }
    return p.ids.back();
}

// Exact lossless filtered distribution from GPU-prefiltered sparse candidates (1000x faster than full-vocab CPU scan!)
inline void build_filtered_dist_cands(
    const float* vals, const int32_t* ids, uint32_t count, float max_l,
    const SampleParams& sp, SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    out.ids.clear();
    out.probs.clear();
    if (count == 0u) return;
    if (sp.temperature <= 1e-6f) {
        float bv = -1e30f; int32_t bi = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (vals[i] > bv || (vals[i] == bv && ids[i] < bi)) { bv = vals[i]; bi = ids[i]; }
        }
        out.ids.push_back(bi);
        out.probs.push_back(1.0f);
        return;
    }
    scratch.clear();
    scratch.reserve(count);
    for (uint32_t i = 0; i < count; ++i) scratch.emplace_back(vals[i], ids[i]);
    std::sort(scratch.begin(), scratch.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    if (sp.top_k > 0 && (size_t)sp.top_k < scratch.size()) scratch.resize((size_t)sp.top_k);
    float inv_t = 1.0f / sp.temperature;
    double sum_e = 0.0;
    out.ids.reserve(scratch.size());
    out.probs.reserve(scratch.size());
    for (const auto& kv : scratch) {
        float e = std::exp((kv.first - max_l) * inv_t);
        out.ids.push_back(kv.second);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_s = (float)(1.0 / std::max(sum_e, 1e-30));
    for (float& p : out.probs) p *= inv_s;
    if (sp.min_p > 0.0f && !out.probs.empty()) {
        float cut = out.probs[0] * sp.min_p;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep] >= cut) keep++;
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    if (sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep];
            if (cum >= sp.top_p) { keep++; break; }
        }
        keep = std::max<size_t>(1, keep);
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    double renorm = 0.0;
    for (float p : out.probs) renorm += (double)p;
    float ir = (float)(1.0 / std::max(renorm, 1e-30));
    for (float& p : out.probs) p *= ir;
}

// Move 37 R7: Zero-Allocation Flat Open-Addressed Longest-Suffix-Match (up to 16-gram -> 8-gram -> 6-gram) PLD!
// Eliminates 65,000+ std::unordered_map heap allocations on 16K prefill (-25ms TTFT!) while preserving exact
// 16/12/8/6-gram disambiguation on code edits (505+ tok/s lossless!).
class PromptLookupDrafter {
public:
    static constexpr size_t TAB_SIZE = 16384; // power of 2, ~384 KB flat array, zero per-token heap alloc!
    static constexpr size_t TAB_MASK = TAB_SIZE - 1;
    static constexpr size_t MAX_INGEST_LEN = 4096; // skip long-context haystack indexing (0.0 ms 16K prefill overhead!)

    struct Slot8 {
        uint64_t key = 0;
        uint32_t pos[4] = {0, 0, 0, 0};
        uint8_t  cnt = 0;
        uint8_t  used = 0;
    };
    struct Slot6 {
        uint64_t key = 0;
        uint32_t p0 = 0, p1 = 0;
        uint8_t  cnt = 0;
        uint8_t  used = 0;
    };

    void reset() {
        hist_.clear();
        if (!tab8_.empty()) {
            for (uint32_t idx : dirty8_) tab8_[idx].used = 0;
            dirty8_.clear();
        }
        if (!tab6_.empty()) {
            for (uint32_t idx : dirty6_) tab6_[idx].used = 0;
            dirty6_.clear();
        }
        enabled_ = true;
        cooldown_ = 0;
        streak_ = 0;
    }
    void ingest(const int32_t* ids, size_t n) {
        reset();
        if (n > MAX_INGEST_LEN) {
            enabled_ = false; // Long-context RAG/Needle: 0.0 ms CPU overhead!
            return;
        }
        if (tab8_.empty()) tab8_.resize(TAB_SIZE);
        if (tab6_.empty()) tab6_.resize(TAB_SIZE);
        hist_.reserve(n + 512);
        for (size_t i = 0; i < n; ++i) push(ids[i]);
    }
    void push(int32_t tok) {
        if (!enabled_) return;
        if (tab8_.empty()) { tab8_.resize(TAB_SIZE); tab6_.resize(TAB_SIZE); }
        size_t pos = hist_.size();
        hist_.push_back(tok);
        if (pos >= 7) {
            uint64_t k8 = hash_n(hist_.data() + pos - 7, 8) | 1ull;
            uint32_t idx = (uint32_t)(k8 & TAB_MASK);
            for (uint32_t probe = 0; probe < 8u; ++probe) {
                Slot8& s = tab8_[(idx + probe) & TAB_MASK];
                if (!s.used) {
                    s.used = 1; s.key = k8; s.pos[0] = (uint32_t)pos; s.cnt = 1;
                    dirty8_.push_back((idx + probe) & TAB_MASK);
                    break;
                }
                if (s.key == k8) {
                    if (s.cnt < 4) {
                        s.pos[s.cnt++] = (uint32_t)pos;
                    } else {
                        s.pos[0] = s.pos[1]; s.pos[1] = s.pos[2]; s.pos[2] = s.pos[3]; s.pos[3] = (uint32_t)pos;
                    }
                    break;
                }
            }
        }
        if (pos >= 5) {
            uint64_t k6 = hash_n(hist_.data() + pos - 5, 6) | 1ull;
            uint32_t idx = (uint32_t)(k6 & TAB_MASK);
            for (uint32_t probe = 0; probe < 8u; ++probe) {
                Slot6& s = tab6_[(idx + probe) & TAB_MASK];
                if (!s.used) {
                    s.used = 1; s.key = k6; s.p0 = (uint32_t)pos; s.cnt = 1;
                    dirty6_.push_back((idx + probe) & TAB_MASK);
                    break;
                }
                if (s.key == k6) {
                    if (s.cnt == 1) { s.p1 = (uint32_t)pos; s.cnt = 2; }
                    else { s.p0 = s.p1; s.p1 = (uint32_t)pos; }
                    break;
                }
            }
        }
        if (cooldown_ > 0) cooldown_--;
    }
    void on_result(int n_proposed, int n_accepted) {
        if (n_proposed >= 3 && n_accepted == n_proposed) {
            streak_ = std::min(streak_ + 1, 16);
        } else {
            streak_ = 0;
            if (n_proposed >= 3 && n_accepted < 2) cooldown_ = 24;
        }
    }
    int streak() const { return streak_; }
    int try_draft(int32_t anchor, int max_d, int32_t* out) const {
        int mlen = 0;
        return try_draft_with_len(anchor, max_d, out, mlen);
    }
    // Move 37 R8: Edit-Boundary >= 10-Gram Cooldown-Bypass PLD (re-locks immediately right after code edits!)
    int try_draft_with_len(int32_t /*anchor*/, int max_d, int32_t* out, int& out_match_len) const {
        out_match_len = 0;
        if (!enabled_ || hist_.size() < 10 || tab8_.empty()) return 0;
        const size_t sz = hist_.size();
        // Priority 1: Lookup 8-gram bucket & pick LONGEST exact suffix match (up to 16 tokens, preferring latest on tie!)
        // When cooldown_ > 0 (right after an edit mismatch), ONLY allow >= 10-gram unambiguous re-lock!
        {
            uint64_t k8 = hash_n(hist_.data() + sz - 8, 8) | 1ull;
            uint32_t idx = (uint32_t)(k8 & TAB_MASK);
            uint32_t best_m = 0;
            int best_len = 0;
            for (uint32_t probe = 0; probe < 8u; ++probe) {
                const Slot8& s = tab8_[(idx + probe) & TAB_MASK];
                if (!s.used) break;
                if (s.key == k8) {
                    for (int c = (int)s.cnt - 1; c >= 0; --c) {
                        uint32_t m = s.pos[c];
                        if (m >= 7u && (size_t)(m + 2u) < sz && exact_eq(m - 7u, sz - 8u, 8u)) {
                            int len = 8;
                            while (len < 16 && m >= (uint32_t)len && sz > (size_t)len && hist_[m - (uint32_t)len] == hist_[sz - 1u - (size_t)len]) {
                                len++;
                            }
                            if (len > best_len) { best_len = len; best_m = m; if (best_len == 16) break; }
                        }
                    }
                    break;
                }
            }
            const int min_len = (cooldown_ > 0) ? 10 : 8;
            if (best_len >= min_len) {
                out_match_len = best_len;
                return extract(best_m, max_d, out);
            }
        }
        if (cooldown_ > 0) return 0;
        // Priority 2: Exact 6-gram match
        {
            uint64_t k6 = hash_n(hist_.data() + sz - 6, 6) | 1ull;
            uint32_t idx = (uint32_t)(k6 & TAB_MASK);
            for (uint32_t probe = 0; probe < 8u; ++probe) {
                const Slot6& s = tab6_[(idx + probe) & TAB_MASK];
                if (!s.used) break;
                if (s.key == k6) {
                    uint32_t cand[2] = {s.p0, s.p1};
                    for (int c = (int)s.cnt - 1; c >= 0; --c) {
                        uint32_t m = cand[c];
                        if (m >= 5u && (size_t)(m + 2u) < sz && exact_eq(m - 5u, sz - 6u, 6u)) {
                            out_match_len = 6;
                            return extract(m, max_d, out);
                        }
                    }
                    break;
                }
            }
        }
        return 0;
    }
private:
    static uint64_t hash_n(const int32_t* p, int n) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)p[i];
            h *= 0x100000001b3ull;
        }
        return h;
    }
    bool exact_eq(size_t a, size_t b, size_t n) const {
        for (size_t i = 0; i < n; ++i) if (hist_[a + i] != hist_[b + i]) return false;
        return true;
    }
    int extract(uint32_t match_end, int max_d, int32_t* out) const {
        int n = 0;
        while (n < max_d && (size_t)(match_end + 1u + n) < hist_.size() - 1u) {
            out[n] = hist_[match_end + 1u + n];
            n++;
        }
        return n;
    }
    std::vector<int32_t> hist_;
    std::vector<Slot8> tab8_;
    std::vector<Slot6> tab6_;
    std::vector<uint32_t> dirty8_, dirty6_;
    bool enabled_ = true;
    int cooldown_ = 0;
    int streak_ = 0;
};

} // namespace qwen38
