#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
#include "engine.hpp"

using namespace qwen38;

static std::vector<int32_t> load_bin_ids(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return {};
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<int32_t> v((size_t)(sz / 4));
    if (fread(v.data(), 4, v.size(), f) != v.size()) v.clear();
    fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model_dir> <metallib_path> [prompt_ids.bin]\n", argv[0]);
        return 1;
    }
    std::string model_dir = argv[1];
    std::string metallib  = argv[2];
    std::string prompt_bin = (argc >= 4) ? argv[3] : "/tmp/qwen38_prompt_ids.bin";

    Qwen38Engine eng;
    if (!eng.init(model_dir, metallib, 24576, 4, true)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    // 1. Load exact 53-token Control 0 prompt
    std::vector<int32_t> prompt = load_bin_ids(prompt_bin);
    if (prompt.empty()) {
        fprintf(stderr, "Warning: %s not found, using dummy prompt\n", prompt_bin.c_str());
        prompt = {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198};
    }
    fprintf(stderr, "\n[1] Parity Test on %zu-token Control 0 prompt (pure AR, T=0.0)\n", prompt.size());

    static const int32_t CTRL0_GOLD[20] = {
        760, 1156, 6587, 264, 4145, 44896, 25, 220, 16, 22, 23985, 220, 17, 18, 13, 6558, 728, 12204, 25, 220
    };

    SampleParams greedy{};
    greedy.temperature = 0.0f;
    eng.set_use_prefix_cache(false);
    eng.set_use_pld(false);

    int32_t tok = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
    {
        // Print top-5 logits at step 0
        const float* lg = eng.last_logits();
        std::vector<int> idx(Qwen38Config::VOCAB_SIZE);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        fprintf(stderr, "  Step 0 top-5 logits: ");
        for (int i = 0; i < 5; ++i) fprintf(stderr, "(%d: %.3f) ", idx[i], lg[idx[i]]);
        fprintf(stderr, "\n");
    }

    const int GEN_N = 64;
    std::vector<int32_t> ar_ids;
    ar_ids.push_back(tok);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 1; i < GEN_N; ++i) {
        tok = eng.step_ar_slot(0, tok);
        ar_ids.push_back(tok);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ar_tps = (GEN_N - 1) * 1000.0 / ar_ms;

    int gold_match = 0;
    int first_gold_diff = -1;
    for (int i = 0; i < 20; ++i) {
        if (ar_ids[i] == CTRL0_GOLD[i]) gold_match++;
        else if (first_gold_diff < 0) first_gold_diff = i;
    }
    fprintf(stderr, "  AR first 20 IDs: ");
    for (int i = 0; i < 20; ++i) fprintf(stderr, "%d%s", ar_ids[i], i + 1 < 20 ? "," : "\n");
    fprintf(stderr, "  Control 0 Gold match: %d/20 (first_diff=%d)\n", gold_match, first_gold_diff);
    fprintf(stderr, "  Pure AR (B=1): %.2f tok/s (%.2f ms/tok)\n", ar_tps, ar_ms / (GEN_N - 1));

    // 2. Built-In MTP Speculative Decode Parity & Sweep (Q8 vs Q4 draft head, d=1..4, Static vs Move 37 Tree+Adaptive!)
    fprintf(stderr, "\n[2] MTP Speculative Decode Sweep (exact greedy parity vs AR)\n");
    eng.set_adaptive_tree(false);
    for (int use_q4 = 0; use_q4 <= 1; ++use_q4) {
        eng.set_use_draft_q4(use_q4 != 0);
        for (int d = 1; d <= 4; ++d) {
            eng.set_mtp_depth(d);
            uint64_t p0 = eng.stats().mtp_proposed, a0 = eng.stats().mtp_accepted;
            int32_t cur = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
            std::vector<int32_t> sp_ids;
            sp_ids.push_back(cur);
            auto s0 = std::chrono::steady_clock::now();
            int steps = 0;
            while ((int)sp_ids.size() < GEN_N) {
                int32_t buf[8];
                int n = eng.step_c1_spec(0, cur, buf, GEN_N - (int)sp_ids.size());
                for (int j = 0; j < n; ++j) sp_ids.push_back(buf[j]);
                cur = sp_ids.back();
                steps++;
            }
            auto s1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
            int fdiff = -1;
            for (int i = 0; i < GEN_N; ++i) if (sp_ids[i] != ar_ids[i]) { fdiff = i; break; }
            uint64_t dp = eng.stats().mtp_proposed - p0, da = eng.stats().mtp_accepted - a0;
            fprintf(stderr, "  head=%s d=%d: %.2f tok/s (%.2f tok/step, acc=%.1f%% [%llu/%llu]) parity=%s(%d)\n",
                    use_q4 ? "Q4_SLC" : "Q8_EX ", d, (GEN_N - 1) * 1000.0 / ms,
                    (double)(GEN_N - 1) / steps, dp ? (100.0 * da / dp) : 0.0,
                    (unsigned long long)da, (unsigned long long)dp,
                    fdiff < 0 ? "PASS" : "FAIL", fdiff);
        }
    }
    eng.set_use_draft_q4(true);
    eng.set_adaptive_tree(true);
    eng.set_mtp_depth(3);
    {
        uint64_t p0 = eng.stats().mtp_proposed, a0 = eng.stats().mtp_accepted;
        int32_t cur = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
        std::vector<int32_t> sp_ids;
        sp_ids.push_back(cur);
        auto s0 = std::chrono::steady_clock::now();
        int steps = 0;
        while ((int)sp_ids.size() < GEN_N) {
            int32_t buf[8];
            int n = eng.step_c1_spec(0, cur, buf, GEN_N - (int)sp_ids.size());
            for (int j = 0; j < n; ++j) sp_ids.push_back(buf[j]);
            cur = sp_ids.back();
            steps++;
        }
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        int fdiff = -1;
        for (int i = 0; i < GEN_N; ++i) if (sp_ids[i] != ar_ids[i]) { fdiff = i; break; }
        uint64_t dp = eng.stats().mtp_proposed - p0, da = eng.stats().mtp_accepted - a0;
        fprintf(stderr, "  Move37 Tree+Adp: %.2f tok/s (%.2f tok/step, acc=%.1f%% [%llu/%llu]) parity=%s(%d)\n",
                (GEN_N - 1) * 1000.0 / ms, (double)(GEN_N - 1) / steps, dp ? (100.0 * da / dp) : 0.0,
                (unsigned long long)da, (unsigned long long)dp,
                fdiff < 0 ? "PASS" : "FAIL", fdiff);
    }

    // 3. Concurrent c4 AR vs c4 batch_k=1 vs c4 batch_k=2 MTP Benchmark
    fprintf(stderr, "\n[3] Concurrent c4 Benchmark (64 tok/stream)\n");
    eng.set_use_draft_q4(true);
    for (int bk = 0; bk <= 3; ++bk) {
        eng.set_max_draft_batch(bk);
        BatchSlotReq reqs[4];
        std::vector<int32_t> outs_seq[4];
        for (int s = 0; s < 4; ++s) {
            int32_t t = eng.prefill_slot(s, prompt.data(), (uint32_t)prompt.size(), greedy);
            reqs[s].slot_id = s;
            reqs[s].anchor_tok = t;
            outs_seq[s].push_back(t);
        }
        auto c0 = std::chrono::steady_clock::now();
        int total_em = 0;
        while ((int)outs_seq[0].size() < GEN_N) {
            BatchSlotOut out[4];
            if (bk == 0) eng.step_batch_ar(reqs, 4, out);
            else         eng.step_batch_k1_mtp(reqs, 4, out);
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < out[s].n_emitted; ++j) outs_seq[s].push_back(out[s].tokens[j]);
                reqs[s].anchor_tok = outs_seq[s].back();
                total_em += out[s].n_emitted;
            }
        }
        auto c1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        int fdiff = -1;
        for (int s = 0; s < 4; ++s) {
            for (int i = 0; i < GEN_N && i < (int)outs_seq[s].size(); ++i) {
                if (outs_seq[s][i] != ar_ids[i]) { fdiff = i; break; }
            }
        }
        fprintf(stderr, "  c4 batch_k=%d: %.2f tok/s agg (%.2f tok/s/stream) parity=%s(%d)\n",
                bk, total_em * 1000.0 / ms, (total_em * 1000.0 / ms) / 4.0,
                fdiff < 0 ? "PASS" : "FAIL", fdiff);
    }

    // 4. 4K Cold & Warm Prefix Cache Prefill Test
    fprintf(stderr, "\n[4] 4K Cold & Warm Prefill Benchmark\n");
    eng.set_use_prefix_cache(true);
    eng.clear_prefix_cache();
    std::vector<int32_t> p4k(4096);
    for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = prompt[i % prompt.size()];
    eng.prefill_slot(0, p4k.data(), (uint32_t)p4k.size(), greedy);
    double cold_ms = eng.stats().last_prefill_ms;
    // Now warm prefix test: identical first 4070 tokens + 26 new suffix tokens!
    std::vector<int32_t> p4k_warm = p4k;
    for (size_t i = 4070; i < p4k_warm.size(); ++i) p4k_warm[i] = 100 + (int32_t)(i - 4070);
    // First cache the 4070 prefix cleanly (as in real multi-turn / shared system prompt)
    eng.prefill_slot(0, p4k.data(), 4070, greedy);
    eng.prefill_slot(0, p4k_warm.data(), (uint32_t)p4k_warm.size(), greedy);
    double warm_ms = eng.stats().last_prefill_ms;
    fprintf(stderr, "  4K Cold (4096 tok): %.1f ms (%.1f tok/s)\n", cold_ms, 4096.0 * 1000.0 / cold_ms);
    fprintf(stderr, "  4K Warm (cached=%u, suffix=%u): %.1f ms (%.2fx speedup)\n",
            eng.stats().last_cached_tokens, 4096u - eng.stats().last_cached_tokens, warm_ms, cold_ms / warm_ms);

    // 5. GPU Component Breakdown
    eng.profile_breakdown(1);
    eng.profile_breakdown(4);
    eng.profile_breakdown(8);
    eng.profile_breakdown(16);
    eng.profile_breakdown(2048);

    return 0;
}
