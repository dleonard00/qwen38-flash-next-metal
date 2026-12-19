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
    std::string prompt_bin = (argc >= 4 && argv[3][0] != '-') ? argv[3] : "/tmp/qwen38_prompt_ids.bin";
    bool ab_prefill = false;
    bool ab_wave2 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ab-prefill") == 0) ab_prefill = true;
        if (std::strcmp(argv[i], "--ab-wave2") == 0)   ab_wave2 = true;
    }

    Qwen38Engine eng;
    if (!eng.init(model_dir, metallib, 24576, ab_wave2 ? 32 : 16, true)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    if (ab_wave2) {
        std::vector<int32_t> prompt = load_bin_ids(prompt_bin);
        if (prompt.empty()) prompt = {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198};
        SampleParams greedy{}; greedy.temperature = 0.0f;
        SampleParams stoch{};  stoch.temperature = 0.6f; stoch.top_p = 0.95f; stoch.top_k = 40;
        eng.set_use_prefix_cache(false);
        eng.set_use_pld(false);

        // 1. Control 0 20/20 Gold AR Reference (default engine config!)
        static const int32_t CTRL0_GOLD[20] = {
            760, 1156, 6587, 264, 4145, 44896, 25, 220, 16, 22, 23985, 220, 17, 18, 13, 6558, 728, 12204, 25, 220
        };
        std::vector<int32_t> ar_ids;
        int32_t tok = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
        std::vector<float> ref_lg(eng.last_logits(), eng.last_logits() + Qwen38Config::VOCAB_SIZE);
        ar_ids.push_back(tok);
        for (int i = 1; i < 64; ++i) { tok = eng.step_ar_slot(0, tok); ar_ids.push_back(tok); }
        int c0_mm = -1;
        for (int i = 0; i < 20; ++i) if (ar_ids[i] != CTRL0_GOLD[i]) { c0_mm = i; break; }
        fprintf(stderr, "\n=== WAVE 3 PARITY & CONCURRENCY A/B (ALL R7 DEFAULTS ON) ===\n");
        fprintf(stderr, "  [1] Control 0 20/20 Gold (R7 default): %s (first_mm=%d)\n", c0_mm < 0 ? "PASS" : "FAIL", c0_mm);

        // 2. prefill_batch_cold determinism (2 back-to-back runs) + exact parity vs prefill_slot on real prompt!
        int sids4[4] = {0, 1, 2, 3};
        const int32_t* ptrs4[4] = {prompt.data(), prompt.data(), prompt.data(), prompt.data()};
        uint32_t lens4[4] = {(uint32_t)prompt.size(), (uint32_t)prompt.size(), (uint32_t)prompt.size(), (uint32_t)prompt.size()};
        SampleParams sps4[4] = {greedy, greedy, greedy, greedy};
        uint64_t seeds4[4] = {42, 42, 42, 42};
        int32_t bat_t0[4] = {}, bat_t0_b[4] = {};
        eng.prefill_batch_cold(sids4, ptrs4, lens4, sps4, seeds4, 4, bat_t0);
        std::vector<float> blg1(eng.last_logits(), eng.last_logits() + Qwen38Config::VOCAB_SIZE);
        eng.prefill_batch_cold(sids4, ptrs4, lens4, sps4, seeds4, 4, bat_t0_b);
        float max_det_diff = 0.0f;
        const float* blg2 = eng.last_logits();
        for (uint32_t v = 0; v < Qwen38Config::VOCAB_SIZE; ++v) max_det_diff = std::max(max_det_diff, std::fabs(blg1[v] - blg2[v]));
        int pbc_mm = -1;
        for (int s = 0; s < 4; ++s) {
            if (bat_t0[s] != ar_ids[0]) { pbc_mm = s * 100; break; }
            int32_t t = bat_t0[s];
            for (int k = 1; k < 24; ++k) {
                t = eng.step_ar_slot(s, t);
                if (t != ar_ids[k]) { pbc_mm = s * 100 + k; break; }
            }
            if (pbc_mm >= 0) break;
        }
        fprintf(stderr, "  [2] prefill_batch_cold vs AR (4 slots x 24 tok): %s (mm=%d, repeat_det_diff=%.8f)\n",
                pbc_mm < 0 ? "PASS" : "FAIL", pbc_mm, max_det_diff);

        // 3. Uniform vs Hetero Ragged GDN/QSA Logit Diff Check (same prompt on slot 0..3 with k=(3,2,1,0) vs uniform k=3!)
        for (int s = 0; s < 4; ++s) eng.prefill_slot(s, prompt.data(), (uint32_t)prompt.size(), greedy);
        BatchSlotReq ru[4], rh[4]; BatchSlotOut ou[4], oh[4];
        for (int s = 0; s < 4; ++s) { ru[s] = {s, ar_ids[0], 0, 3, 64}; rh[s] = {s, ar_ids[0], 0, 3 - s, 64}; }
        eng.set_hetero_batch(false);
        eng.step_batch_k_mtp(ru, 4, 3, ou);
        std::vector<float> u_lg0(eng.last_logits(), eng.last_logits() + Qwen38Config::VOCAB_SIZE);
        for (int s = 0; s < 4; ++s) eng.prefill_slot(s, prompt.data(), (uint32_t)prompt.size(), greedy);
        eng.step_batch_ragged_mtp(rh, 4, 3, oh);
        float max_uh_diff = 0.0f;
        const float* hlg = eng.last_logits();
        for (uint32_t v = 0; v < Qwen38Config::VOCAB_SIZE; ++v) max_uh_diff = std::max(max_uh_diff, std::fabs(hlg[v] - u_lg0[v]));
        fprintf(stderr, "  [3] Uniform vs Hetero Ragged Step-0 Max Logit Diff: %.8f (%s)\n",
                max_uh_diff, max_uh_diff < 1e-4f ? "PASS" : "FAIL");

        // 4. Concurrency A/B: c4, c8, c16 — Hetero=0 vs Hetero=1 (maxB=64) for T=0.0 & T=0.6 with exact 64-tok parity!
        auto bench_conc = [&](uint32_t N, bool hetero, uint32_t max_b, bool is_stoch) {
            eng.set_hetero_batch(hetero);
            eng.set_hetero_max_b(max_b);
            BatchSlotReq reqs[Qwen38Engine::MAX_SLOTS];
            std::vector<int32_t> seqs[Qwen38Engine::MAX_SLOTS];
            int sids[Qwen38Engine::MAX_SLOTS];
            const int32_t* ptrs[Qwen38Engine::MAX_SLOTS];
            uint32_t lens[Qwen38Engine::MAX_SLOTS];
            SampleParams sps[Qwen38Engine::MAX_SLOTS];
            uint64_t seeds[Qwen38Engine::MAX_SLOTS];
            int32_t t0s[Qwen38Engine::MAX_SLOTS];
            for (uint32_t s = 0; s < N; ++s) {
                sids[s] = (int)s;
                ptrs[s] = prompt.data();
                lens[s] = (uint32_t)prompt.size();
                sps[s]  = is_stoch ? stoch : greedy;
                seeds[s] = 42ull + s;
            }
            auto tp0 = std::chrono::steady_clock::now();
            eng.prefill_batch_cold(sids, ptrs, lens, sps, seeds, N, t0s);
            double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            for (uint32_t s = 0; s < N; ++s) {
                reqs[s] = {(int)s, t0s[s], 0, -1, 64};
                seqs[s].push_back(t0s[s]);
            }
            auto td0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                BatchSlotReq act[Qwen38Engine::MAX_SLOTS];
                BatchSlotOut out[Qwen38Engine::MAX_SLOTS];
                uint32_t na = 0;
                for (uint32_t s = 0; s < N; ++s) {
                    if ((int)seqs[s].size() < 64) {
                        reqs[s].rem_tokens = 64 - (int)seqs[s].size();
                        act[na++] = reqs[s];
                    }
                }
                if (na == 0) break;
                if (na == 1) {
                    int32_t ob[8];
                    int ne = eng.step_c1_spec(act[0].slot_id, act[0].anchor_tok, ob, std::min(act[0].rem_tokens, 6));
                    int s = act[0].slot_id;
                    for (int j = 0; j < ne; ++j) seqs[s].push_back(ob[j]);
                    reqs[s].anchor_tok = seqs[s].back();
                    total_em += ne;
                } else {
                    eng.step_batch_ragged_mtp(act, na, 3, out);
                    for (uint32_t i = 0; i < na; ++i) {
                        int s = act[i].slot_id;
                        for (int j = 0; j < out[i].n_emitted; ++j) seqs[s].push_back(out[i].tokens[j]);
                        reqs[s].anchor_tok = seqs[s].back();
                        total_em += out[i].n_emitted;
                    }
                }
            }
            double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            int fdiff = -1;
            if (!is_stoch) {
                for (uint32_t s = 0; s < N; ++s) {
                    for (int k = 0; k < 64 && k < (int)seqs[s].size(); ++k) {
                        if (seqs[s][k] != ar_ids[k]) { fdiff = (int)s * 100 + k; break; }
                    }
                    if (fdiff >= 0) break;
                }
            }
            fprintf(stderr, "  c%-2u %s hetero=%d maxB=%2u | pf=%5.1fms | dec=%7.2f tok/s | e2e=%7.2f tok/s | parity=%s(%d)\n",
                    N, is_stoch ? "T=0.6" : "T=0.0", hetero ? 1 : 0, max_b, pf_ms,
                    total_em * 1000.0 / dec_ms, (total_em + (int)N) * 1000.0 / (pf_ms + dec_ms),
                    is_stoch ? "STOCH" : (fdiff < 0 ? "PASS" : "FAIL"), fdiff);
        };

        for (uint32_t N : {4u, 8u, 16u, 32u}) {
            uint32_t mb = (N >= 17u) ? 128u : 64u;
            eng.set_moe_2b(false);
            bench_conc(N, true, mb, false);
            eng.set_moe_2b(true);
            bench_conc(N, true, mb, false);
            eng.set_moe_2b(true);
            bench_conc(N, true, mb, true);
        }
        return 0;
    }

    if (ab_prefill) {
        std::vector<int32_t> prompt = load_bin_ids(prompt_bin);
        if (prompt.empty()) prompt = {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198};
        SampleParams greedy{};
        greedy.temperature = 0.0f;
        eng.set_use_prefix_cache(false);
        eng.set_use_pld(false);

        std::vector<int32_t> p4k(4096), p8k(8068), p16k(16144), p16k_div(16144);
        for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = prompt[i % prompt.size()];
        for (size_t i = 0; i < p8k.size(); ++i) p8k[i] = prompt[i % prompt.size()];
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = prompt[i % prompt.size()];
        for (size_t i = 0; i < p16k_div.size(); ++i) p16k_div[i] = 1000 + (int32_t)((i * 37u + (i >> 3) * 101u) % 50000u);

        // Warmup GPU clocks first so control #0 has zero cold-start skew!
        eng.prefill_slot(0, p4k.data(), (uint32_t)p4k.size(), greedy);

        auto reset_w1a = [&]() {
            eng.set_gdn_dd32(true);
            eng.set_gdn_c64(false);
            eng.set_q8_sg8(true);
            eng.set_prefill_fuse_moe(false);
            eng.set_moe_bm128(false);
            eng.set_idx_fast(true);
            eng.set_qsa_4tok_sp(false);
            eng.set_hc_nax_db(true);
            eng.set_moe_db64(false);
            eng.set_moe_comb_fast(true);
            eng.set_gdn_norm_v4(true);
            eng.set_moe_comb_u2(false);
            eng.set_moe_v2(true);
            eng.set_moe_sg8(false);
            eng.set_qsa_lean(0);
            eng.set_qsa_2tok_sp(true);
            eng.set_q8_bk128(true);
            eng.set_q8_p136(true);
            eng.set_moe_bk128(true);
            eng.set_moe_p136(true);
            eng.set_hc_p72(true);
            eng.set_hc_fuse_inj(false);
            eng.set_qsa_r7_mode(1);
            eng.set_gdn_p136(true);
            eng.set_max_chunk(8192u);
            eng.set_moe_atomic_f32(true);
            eng.set_hc_inj_1tg(true);
            eng.set_gdn_dv16(false);
            eng.set_q8_sb8(true);
            eng.set_hc_sb8(true);
            eng.set_gdn_wy_v2(true);
            eng.set_hc_nax_min_b(49u);
            eng.set_moe_nax_min_b(48u);
            eng.set_nax16_min_b(17u);
        };
        auto run_case = [&](const char* label, bool show_stage) {
            int32_t t4 = eng.prefill_slot(0, p4k.data(), (uint32_t)p4k.size(), greedy);
            double ms4 = eng.stats().last_prefill_ms;
            float l4 = eng.last_logits()[t4];
            int32_t t8 = eng.prefill_slot(0, p8k.data(), (uint32_t)p8k.size(), greedy);
            double ms8 = eng.stats().last_prefill_ms;
            (void)t8;
            int32_t t16 = eng.prefill_slot(0, p16k.data(), (uint32_t)p16k.size(), greedy);
            double ms16 = eng.stats().last_prefill_ms;
            float l16 = eng.last_logits()[t16];
            int32_t td16 = eng.prefill_slot(0, p16k_div.data(), (uint32_t)p16k_div.size(), greedy);
            double msd16 = eng.stats().last_prefill_ms;
            float ld16 = eng.last_logits()[td16];
            fprintf(stderr, "  %-24s | 4K:%6.1f (%6.1f) t=%d(%.2f) | 8K:%6.1f (%6.1f) | 16K:%6.1f (%6.1f) t=%d(%.2f) | 16Kdiv:%6.1f (%6.1f) t=%d(%.2f)\n",
                    label, ms4, 4096.0 * 1000.0 / ms4, t4, l4,
                    ms8, 8068.0 * 1000.0 / ms8,
                    ms16, 16144.0 * 1000.0 / ms16, t16, l16,
                    msd16, 16144.0 * 1000.0 / msd16, td16, ld16);
            if (show_stage) eng.profile_16k_stage_breakdown(4096u, 12288u);
        };

        fprintf(stderr, "\n=== MOVE 37 R7 WAVE 2D PREFILL ROCKET A/B (1-TG FUSED HC_INJ_NORM_PROJ: -46.7 GB/16K!) ===\n");
        reset_w1a(); run_case("W2D_ctrl", false);
        reset_w1a(); eng.set_hc_fuse_inj(true); run_case("W2D_+hc_fuse_inj", true);
        return 0;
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

    // 3b. Concurrent c8 AR vs c8 batch_k=1..3 vs Ragged R* MTP Parity & Benchmark
    fprintf(stderr, "\n[3b] Concurrent c8 Benchmark (64 tok/stream)\n");
    for (int bk = 0; bk <= 4; ++bk) { // 4 = ragged R* (k=3,2,1,0 mix!)
        BatchSlotReq reqs[8];
        std::vector<int32_t> outs_seq[8];
        for (int s = 0; s < 8; ++s) {
            int32_t t = eng.prefill_slot(s, prompt.data(), (uint32_t)prompt.size(), greedy);
            reqs[s].slot_id = s;
            reqs[s].anchor_tok = t;
            reqs[s].k_draft = (bk == 4) ? (3 - (s % 4)) : bk;
            outs_seq[s].push_back(t);
        }
        auto c0 = std::chrono::steady_clock::now();
        int total_em = 0;
        while ((int)outs_seq[0].size() < GEN_N) {
            BatchSlotOut out[8];
            if (bk == 0)      eng.step_batch_ar(reqs, 8, out);
            else if (bk == 4) eng.step_batch_ragged_mtp(reqs, 8, 3, out);
            else              eng.step_batch_k_mtp(reqs, 8, bk, out);
            for (int s = 0; s < 8; ++s) {
                for (int j = 0; j < out[s].n_emitted; ++j) outs_seq[s].push_back(out[s].tokens[j]);
                reqs[s].anchor_tok = outs_seq[s].back();
                total_em += out[s].n_emitted;
            }
        }
        auto c1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        int fdiff = -1;
        for (int s = 0; s < 8; ++s) {
            for (int i = 0; i < GEN_N && i < (int)outs_seq[s].size(); ++i) {
                if (outs_seq[s][i] != ar_ids[i]) { fdiff = i; break; }
            }
        }
        fprintf(stderr, "  c8 %s: %.2f tok/s agg (%.2f tok/s/stream) parity=%s(%d)\n",
                bk == 4 ? "ragged_R*" : (std::string("batch_k=") + std::to_string(bk)).c_str(),
                total_em * 1000.0 / ms, (total_em * 1000.0 / ms) / 8.0,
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
    eng.set_use_prefix_cache(false);
    std::vector<int32_t> p16k(16144);
    for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = prompt[i % prompt.size()];
    eng.prefill_slot(0, p16k.data(), (uint32_t)p16k.size(), greedy);
    double cold16_ms = eng.stats().last_prefill_ms;
    fprintf(stderr, "  16K Cold (16144 tok): %.1f ms (%.1f tok/s)\n", cold16_ms, 16144.0 * 1000.0 / cold16_ms);

    // 5. GPU Component Breakdown
    eng.profile_breakdown(1);
    eng.profile_breakdown(4);
    eng.profile_breakdown(8);
    eng.profile_breakdown(16);
    eng.profile_breakdown(2048);

    return 0;
}
