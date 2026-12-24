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
    bool prof_r9 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ab-prefill") == 0) ab_prefill = true;
        if (std::strcmp(argv[i], "--ab-wave2") == 0)   ab_wave2 = true;
        if (std::strcmp(argv[i], "--prof-r9") == 0)    prof_r9 = true;
    }

    Qwen38Engine eng;
    if (!eng.init(model_dir, metallib, 24576, (ab_wave2 || prof_r9) ? 64 : 16, true)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    if (prof_r9) {
        fprintf(stderr, "\n=== MOVE 37 R9 BASELINE PROFILER ===\n");
        eng.profile_16k_stage_breakdown(8192u, 8192u);
        eng.profile_16k_stage_breakdown(4096u, 0u);
        // Check step 15 top-5 logits on Control 0 prompt
        std::vector<int32_t> prompt = load_bin_ids(prompt_bin);
        if (prompt.empty()) prompt = {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198};
        SampleParams greedy{}; greedy.temperature = 0.0f;
        eng.set_use_prefix_cache(false);
        eng.set_use_pld(false);
        int32_t tok = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
        for (int i = 1; i <= 15; ++i) tok = eng.step_ar_slot(0, tok);
        const float* lg = eng.last_logits();
        std::vector<int> idx(Qwen38Config::VOCAB_SIZE);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        fprintf(stderr, "\n  Step 15 top-5 logits: ");
        for (int i = 0; i < 5; ++i) fprintf(stderr, "(%d: %.4f) ", idx[i], lg[idx[i]]);
        fprintf(stderr, "\n");
        // Profile c64 AR vs c64 MTP (k=1..3) & draft head B=1..64
        eng.profile_r9_c64_micro();
        return 0;
    }

    if (ab_wave2) {
        std::vector<int32_t> prompt = load_bin_ids(prompt_bin);
        if (prompt.empty()) prompt = {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198};
        SampleParams greedy{}; greedy.temperature = 0.0f;
        SampleParams stoch{};  stoch.temperature = 0.6f; stoch.top_p = 0.95f; stoch.top_k = 40;
        eng.set_use_prefix_cache(false);
        eng.set_use_pld(false);

        static const int32_t CTRL0_GOLD[20] = {
            760, 1156, 6587, 264, 4145, 44896, 25, 220, 16, 22, 23985, 220, 17, 18, 13, 6558, 728, 12204, 25, 220
        };
        std::vector<int32_t> ar_ids;
        int32_t tok = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
        ar_ids.push_back(tok);
        for (int i = 1; i < 64; ++i) { tok = eng.step_ar_slot(0, tok); ar_ids.push_back(tok); }
        int c0_mm = -1;
        for (int i = 0; i < 20; ++i) if (ar_ids[i] != CTRL0_GOLD[i]) { c0_mm = i; break; }
        fprintf(stderr, "\n=== MOVE 37 R9 FINAL C++ CLI QUALIFICATION SUITE (ALL R9 DEFAULTS ON) ===\n");
        fprintf(stderr, "  [1] Control 0 20/20 Gold: %s (first_mm=%d)\n", c0_mm < 0 ? "PASS" : "FAIL", c0_mm);

        // Pure AR B=1 speed + c1 Tree+Adp MTP exact greedy parity
        {
            auto a0 = std::chrono::steady_clock::now();
            int32_t t = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
            for (int i = 1; i < 64; ++i) t = eng.step_ar_slot(0, t);
            double ams = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();
            fprintf(stderr, "  [2a] Pure AR (B=1): %.2f tok/s\n", 64.0 * 1000.0 / ams);

            std::vector<int32_t> sp_ids;
            int32_t st = eng.prefill_slot(0, prompt.data(), (uint32_t)prompt.size(), greedy);
            sp_ids.push_back(st);
            auto s0 = std::chrono::steady_clock::now();
            while ((int)sp_ids.size() < 64) {
                int32_t ob[16];
                int ne = eng.step_c1_spec(0, st, ob, std::min(64 - (int)sp_ids.size(), 6));
                for (int j = 0; j < ne; ++j) sp_ids.push_back(ob[j]);
                st = sp_ids.back();
            }
            double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
            int mm = -1;
            for (int i = 0; i < 64; ++i) if (sp_ids[i] != ar_ids[i]) { mm = i; break; }
            fprintf(stderr, "  [2b] c1 Tree+Adp MTP: %.2f tok/s | parity=%s(%d)\n", 63.0 * 1000.0 / sms, mm < 0 ? "PASS" : "FAIL", mm);
        }

        auto bench_conc = [&](const char* tag, uint32_t N, bool is_stoch) {
            BatchSlotReq reqs[Qwen38Engine::MAX_SLOTS];
            std::vector<int32_t> seqs[Qwen38Engine::MAX_SLOTS];
            int sids[Qwen38Engine::MAX_SLOTS];
            const int32_t* ptrs[Qwen38Engine::MAX_SLOTS];
            uint32_t lens[Qwen38Engine::MAX_SLOTS];
            SampleParams sps[Qwen38Engine::MAX_SLOTS];
            uint64_t seeds[Qwen38Engine::MAX_SLOTS];
            int32_t t0s[Qwen38Engine::MAX_SLOTS];
            for (uint32_t s = 0; s < N; ++s) {
                sids[s] = (int)s; ptrs[s] = prompt.data(); lens[s] = (uint32_t)prompt.size();
                sps[s] = is_stoch ? stoch : greedy; seeds[s] = 42ull + s;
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
            fprintf(stderr, "  %-14s c%-2u %s | pf=%5.1fms | dec=%7.2f tok/s | e2e=%7.2f tok/s | parity=%s(%d)\n",
                    tag, N, is_stoch ? "T=0.6" : "T=0.0", pf_ms,
                    total_em * 1000.0 / dec_ms, (total_em + (int)N) * 1000.0 / (pf_ms + dec_ms),
                    is_stoch ? "STOCH" : (fdiff < 0 ? "PASS" : "FAIL"), fdiff);
        };

        fprintf(stderr, "\n  [3] Concurrency Matrix (R9 Defaults: 9KB Q8 NAX + 8.6KB Hot16 MoE + 4.35KB Q4 Draft + Batched MTP Refresh)\n");
        for (uint32_t N : {4u, 8u, 16u, 32u, 64u}) {
            bench_conc("R9_FINAL", N, false);
            bench_conc("R9_FINAL", N, true);
        }

        fprintf(stderr, "\n  [4] Cold Prefill (4K/8K/16K/16Kdiv) + Exact-Repeat (<2ms) & Tail-Edit Warm TTFT\n");
        std::vector<int32_t> p4k(4096), p8k(8068), p16k(16144), p16k_div(16144);
        for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = prompt[i % prompt.size()];
        for (size_t i = 0; i < p8k.size(); ++i) p8k[i] = prompt[i % prompt.size()];
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = prompt[i % prompt.size()];
        for (size_t i = 0; i < p16k_div.size(); ++i) p16k_div[i] = 1000 + (int32_t)((i * 37u + (i >> 3) * 101u) % 50000u);

        eng.set_use_prefix_cache(true); eng.set_defer_prefix_save(true);
        for (const auto& [name, vec] : std::vector<std::pair<const char*, const std::vector<int32_t>*>>{{"4K", &p4k}, {"8K", &p8k}, {"16K", &p16k}, {"16Kdiv", &p16k_div}}) {
            eng.clear_prefix_cache();
            int32_t t0 = eng.prefill_slot(0, vec->data(), (uint32_t)vec->size(), greedy);
            double ms = eng.stats().last_prefill_ms;
            std::vector<float> lg_c(eng.last_logits(), eng.last_logits() + Qwen38Config::VOCAB_SIZE);
            eng.commit_pending_prefix_snap();
            fprintf(stderr, "  %-6s Cold: %6.1f ms (%6.1f tok/s) t0=%d\n", name, ms, (double)vec->size() * 1000.0 / ms, t0);
            if (std::strcmp(name, "4K") == 0 || std::strcmp(name, "16K") == 0) {
                int32_t tw = eng.prefill_slot(0, vec->data(), (uint32_t)vec->size(), greedy);
                double wms = eng.stats().last_prefill_ms;
                float mld = 0.0f;
                const float* lg_w = eng.last_logits();
                for (uint32_t v = 0; v < Qwen38Config::VOCAB_SIZE; ++v) mld = std::max(mld, std::fabs(lg_w[v] - lg_c[v]));
                fprintf(stderr, "  %-6s Warm Exact-Repeat: %5.2f ms (cached=%u/%zu, %.0fx) t0=%d max_diff=%.8f\n",
                        name, wms, eng.stats().last_cached_tokens, vec->size(), ms / std::max(0.01, wms), tw, mld);
            }
        }
        return 0;
    }

    if (false && ab_wave2) {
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
        fprintf(stderr, "\n=== MOVE 37 R8 WAVE 2B PARITY & CONCURRENCY A/B (c4..c64 + 3D RAGGED + ELASTIC KV!) ===\n");
        fprintf(stderr, "  [1] Control 0 20/20 Gold (R8 default): %s (first_mm=%d)\n", c0_mm < 0 ? "PASS" : "FAIL", c0_mm);

        // 2. prefill_batch_cold determinism + 3D Ragged vs Legacy exact logit diff + exact AR parity!
        int sids4[4] = {0, 4, 5, 6}; // Test BOTH long slot 0 AND compact slots 4..6!
        const int32_t* ptrs4[4] = {prompt.data(), prompt.data(), prompt.data(), prompt.data()};
        uint32_t lens4[4] = {(uint32_t)prompt.size(), (uint32_t)prompt.size(), (uint32_t)prompt.size(), (uint32_t)prompt.size()};
        SampleParams sps4[4] = {greedy, greedy, greedy, greedy};
        uint64_t seeds4[4] = {42, 42, 42, 42};
        int32_t bat_t0[4] = {}, bat_t0_b[4] = {};
        eng.set_r8_ragged_3d(false);
        eng.prefill_batch_cold(sids4, ptrs4, lens4, sps4, seeds4, 4, bat_t0);
        std::vector<float> blg1(eng.last_logits(), eng.last_logits() + Qwen38Config::VOCAB_SIZE);
        eng.set_r8_ragged_3d(true);
        eng.prefill_batch_cold(sids4, ptrs4, lens4, sps4, seeds4, 4, bat_t0_b);
        float max_det_diff = 0.0f;
        const float* blg2 = eng.last_logits();
        for (uint32_t v = 0; v < Qwen38Config::VOCAB_SIZE; ++v) max_det_diff = std::max(max_det_diff, std::fabs(blg1[v] - blg2[v]));
        int pbc_mm = -1;
        for (int s = 0; s < 4; ++s) {
            if (bat_t0_b[s] != ar_ids[0]) { pbc_mm = s * 100; break; }
            int32_t t = bat_t0_b[s];
            for (int k = 1; k < 24; ++k) {
                t = eng.step_ar_slot(sids4[s], t);
                if (t != ar_ids[k]) { pbc_mm = s * 100 + k; break; }
            }
            if (pbc_mm >= 0) break;
        }
        fprintf(stderr, "  [2] prefill_batch_cold (3D Ragged vs Legacy, long+compact slots): %s (mm=%d, r3d_vs_leg_diff=%.8f)\n",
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
                        if (seqs[s][k] != ar_ids[k]) {
                            fdiff = (int)s * 100 + k;
                            fprintf(stderr, "    [PARITY DIFF] N=%u s=%u k=%d got=%d exp=%d\n", N, s, k, seqs[s][k], ar_ids[k]);
                            break;
                        }
                    }
                    if (fdiff >= 0) break;
                }
            }
            fprintf(stderr, "  c%-2u %s hetero=%d maxB=%2u | pf=%5.1fms | dec=%7.2f tok/s | e2e=%7.2f tok/s | parity=%s(%d)\n",
                    N, is_stoch ? "T=0.6" : "T=0.0", hetero ? 1 : 0, max_b, pf_ms,
                    total_em * 1000.0 / dec_ms, (total_em + (int)N) * 1000.0 / (pf_ms + dec_ms),
                    is_stoch ? "STOCH" : (fdiff < 0 ? "PASS" : "FAIL"), fdiff);
        };

        for (uint32_t N : {4u, 8u, 16u, 32u, 64u}) {
            uint32_t mb = (N >= 33u) ? 192u : (N >= 17u) ? 128u : 64u;
            eng.set_moe_2b(true);
            eng.set_r8_ragged_3d(false);
            fprintf(stderr, "  [r3d=0]");
            bench_conc(N, true, mb, false);
            eng.set_r8_ragged_3d(true);
            fprintf(stderr, "  [r3d=1]");
            bench_conc(N, true, mb, false);
            fprintf(stderr, "  [r3d=1]");
            bench_conc(N, true, mb, true);
        }
        // Quick c64 maxB / hi_k tuning sweep
        fprintf(stderr, "\n  --- c64 Tuning Sweep (r3d=1, moe_2b=1) ---\n");
        eng.set_r8_ragged_3d(true);
        eng.set_moe_2b(true);
        for (int hk : {1, 2, 3}) {
            for (uint32_t mb : {128u, 192u, 256u}) {
                if (hk == 1 && mb > 128u) continue;
                if (hk == 2 && mb > 192u) continue;
                eng.set_c64_hi_k(hk);
                eng.set_c64_max_b(mb);
                fprintf(stderr, "  [hk=%d]", hk);
                bench_conc(64u, true, mb, false);
            }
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
            eng.set_hc_fuse_inj(true);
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
            eng.set_use_prefix_cache(false);
            eng.set_defer_prefix_save(false);
            eng.set_moe_r9_dg(false);
            eng.set_qsa_dense_16k_r9(false);
            eng.set_q8_nax_r9(false);
        };
        auto run_case = [&](const char* label, bool show_stage) {
            int32_t t4 = eng.prefill_slot(0, p4k.data(), (uint32_t)p4k.size(), greedy);
            double ms4 = eng.stats().last_prefill_ms;
            float l4 = eng.last_logits()[t4];
            eng.commit_pending_prefix_snap();
            eng.clear_prefix_cache();
            int32_t t8 = eng.prefill_slot(0, p8k.data(), (uint32_t)p8k.size(), greedy);
            double ms8 = eng.stats().last_prefill_ms;
            eng.commit_pending_prefix_snap();
            eng.clear_prefix_cache();
            (void)t8;
            int32_t t16 = eng.prefill_slot(0, p16k.data(), (uint32_t)p16k.size(), greedy);
            double ms16 = eng.stats().last_prefill_ms;
            float l16 = eng.last_logits()[t16];
            eng.commit_pending_prefix_snap();
            eng.clear_prefix_cache();
            int32_t td16 = eng.prefill_slot(0, p16k_div.data(), (uint32_t)p16k_div.size(), greedy);
            double msd16 = eng.stats().last_prefill_ms;
            float ld16 = eng.last_logits()[td16];
            eng.commit_pending_prefix_snap();
            eng.clear_prefix_cache();
            fprintf(stderr, "  %-24s | 4K:%6.1f (%6.1f) t=%d(%.2f) | 8K:%6.1f (%6.1f) | 16K:%6.1f (%6.1f) t=%d(%.2f) | 16Kdiv:%6.1f (%6.1f) t=%d(%.2f)\n",
                    label, ms4, 4096.0 * 1000.0 / ms4, t4, l4,
                    ms8, 8068.0 * 1000.0 / ms8,
                    ms16, 16144.0 * 1000.0 / ms16, t16, l16,
                    msd16, 16144.0 * 1000.0 / msd16, td16, ld16);
            if (show_stage) eng.profile_16k_stage_breakdown(8192u, 8192u);
        };

        fprintf(stderr, "\n=== MOVE 37 R9 WAVE 4 PREFILL A/B (W2 WINNERS + M37A 9KB Q8 NAX + EXACT-REPEAT WARM TTFT!) ===\n");
        reset_w1a(); run_case("CTRL_R8_START", false);
        reset_w1a(); eng.set_moe_r9_dg(true); eng.set_qsa_dense_16k_r9(true); run_case("W2_WINNERS", false);
        reset_w1a(); eng.set_q8_nax_r9(true); run_case("M37A_Q8_9KB_ONLY", false);
        reset_w1a(); eng.set_moe_r9_dg(true); eng.set_qsa_dense_16k_r9(true); eng.set_q8_nax_r9(true); run_case("W2+M37A_Q8_9KB", true);
        reset_w1a(); run_case("CTRL_R8_END", false);

        // Verify Deferred Post-TTFT Exact-Repeat Cache (<2-3 ms warm TTFT, 100% bit-exact vs cold!)
        fprintf(stderr, "\n=== MOVE 37 R9 EXACT-REPEAT WARM TTFT & BIT-EXACT PARITY (4K & 16K) ===\n");
        reset_w1a(); eng.set_moe_r9_dg(true); eng.set_qsa_dense_16k_r9(true);
        eng.set_use_prefix_cache(true); eng.set_defer_prefix_save(true);
        for (const auto& [name, vec] : std::vector<std::pair<const char*, const std::vector<int32_t>*>>{{"4K", &p4k}, {"16K", &p16k}}) {
            eng.clear_prefix_cache();
            int32_t t0_cold = eng.prefill_slot(0, vec->data(), (uint32_t)vec->size(), greedy);
            double cold_ms = eng.stats().last_prefill_ms;
            std::vector<float> lg_cold(eng.last_logits(), eng.last_logits() + Qwen38Config::VOCAB_SIZE);
            eng.commit_pending_prefix_snap();
            std::vector<int32_t> cold_seq{t0_cold};
            int32_t cur_t = t0_cold;
            for (int k = 1; k < 16; ++k) {
                int32_t ob[8];
                int ne = eng.step_c1_spec(0, cur_t, ob, std::min(16 - (int)cold_seq.size(), 6));
                for (int j = 0; j < ne; ++j) cold_seq.push_back(ob[j]);
                cur_t = cold_seq.back();
                if ((int)cold_seq.size() >= 16) break;
            }
            // Exact repeat on slot 0 (same slot) AND slot 1 (cross-slot)!
            for (int test_slot : {0, 1}) {
                int32_t t0_warm = eng.prefill_slot(test_slot, vec->data(), (uint32_t)vec->size(), greedy);
                double warm_ms = eng.stats().last_prefill_ms;
                uint32_t cached_n = eng.stats().last_cached_tokens;
                float max_ld = 0.0f;
                const float* lg_w = eng.last_logits();
                for (uint32_t v = 0; v < Qwen38Config::VOCAB_SIZE; ++v) max_ld = std::max(max_ld, std::fabs(lg_w[v] - lg_cold[v]));
                std::vector<int32_t> warm_seq{t0_warm};
                int32_t wt = t0_warm;
                while ((int)warm_seq.size() < 16) {
                    int32_t ob[8];
                    int ne = eng.step_c1_spec(test_slot, wt, ob, std::min(16 - (int)warm_seq.size(), 6));
                    for (int j = 0; j < ne; ++j) warm_seq.push_back(ob[j]);
                    wt = warm_seq.back();
                }
                int mm = -1;
                for (int k = 0; k < 16; ++k) if (warm_seq[k] != cold_seq[k]) { mm = k; break; }
                fprintf(stderr, "  %-3s exact-repeat (slot=%d): cold=%6.1fms (%.1f tok/s) -> warm=%5.2fms (cached=%u/%zu, %.1fx) | max_logit_diff=%.8f | 16tok_MTP_parity=%s(%d)\n",
                        name, test_slot, cold_ms, (double)vec->size() * 1000.0 / cold_ms,
                        warm_ms, cached_n, vec->size(), cold_ms / std::max(0.01, warm_ms),
                        max_ld, mm < 0 ? "PASS" : "FAIL", mm);
            }
        }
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
