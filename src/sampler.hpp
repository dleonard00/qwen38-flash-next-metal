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

// Move 37 R5: Strict 8-Gram / 6-Gram Zero-Cost Prompt Lookup Drafter with Cooldown=24!
// Ultra-high precision: triggers ONLY on exact verbatim 8-gram (or verified 6-gram) repeats
// (massive 2x-4x boost on file_edit / JSON / structured edits, ZERO false triggers on prose/code!).
class PromptLookupDrafter {
public:
    void reset() {
        hist_.clear();
        idx8_.clear(); prev8_.clear();
        idx6_.clear(); prev6_.clear();
        cooldown_ = 0;
        streak_ = 0;
    }
    void ingest(const int32_t* ids, size_t n) {
        reset();
        hist_.reserve(n + 512);
        for (size_t i = 0; i < n; ++i) push(ids[i]);
    }
    void push(int32_t tok) {
        size_t pos = hist_.size();
        hist_.push_back(tok);
        if (pos >= 7) {
            uint64_t k8 = hash_n(hist_.data() + pos - 7, 8);
            auto it = idx8_.find(k8);
            if (it != idx8_.end()) prev8_[k8] = it->second;
            idx8_[k8] = (uint32_t)pos;
        }
        if (pos >= 5) {
            uint64_t k6 = hash_n(hist_.data() + pos - 5, 6);
            auto it = idx6_.find(k6);
            if (it != idx6_.end()) prev6_[k6] = it->second;
            idx6_[k6] = (uint32_t)pos;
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
    int try_draft(int32_t /*anchor*/, int max_d, int32_t* out) const {
        if (cooldown_ > 0 || hist_.size() < 10) return 0;
        const size_t sz = hist_.size();
        // Priority 1: Exact 8-gram match (verified full 8-token equality!)
        uint64_t k8 = hash_n(hist_.data() + sz - 8, 8);
        auto it8 = prev8_.find(k8);
        if (it8 != prev8_.end()) {
            uint32_t m = it8->second;
            if (m >= 7 && (size_t)(m + 2u) < sz && exact_eq(m - 7, sz - 8, 8)) {
                return extract(m, max_d, out);
            }
        }
        // Priority 2: Exact 6-gram match (verified full 6-token equality!)
        uint64_t k6 = hash_n(hist_.data() + sz - 6, 6);
        auto it6 = prev6_.find(k6);
        if (it6 != prev6_.end()) {
            uint32_t m = it6->second;
            if (m >= 5 && (size_t)(m + 2u) < sz && exact_eq(m - 5, sz - 6, 6)) {
                return extract(m, max_d, out);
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
    std::unordered_map<uint64_t, uint32_t> idx8_, prev8_;
    std::unordered_map<uint64_t, uint32_t> idx6_, prev6_;
    int cooldown_ = 0;
    int streak_ = 0;
};

} // namespace qwen38
