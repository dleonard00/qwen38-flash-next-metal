#include <cstdint>
#include <cstring>
#include "engine.hpp"

using namespace qwen38;

extern "C" {

void* qwen38_create(const char* model_dir, const char* metallib_path,
                    uint32_t max_ctx, uint32_t num_slots, int enable_mtp) {
    auto* eng = new Qwen38Engine();
    if (!eng->init(model_dir, metallib_path, max_ctx, num_slots, enable_mtp != 0)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void qwen38_destroy(void* handle) {
    delete static_cast<Qwen38Engine*>(handle);
}

void qwen38_configure(void* handle, int mtp_depth, int use_draft_q4, int use_pld,
                      int use_prefix_cache, int batch_mtp_k) {
    auto* eng = static_cast<Qwen38Engine*>(handle);
    eng->set_mtp_depth(mtp_depth);
    eng->set_use_draft_q4(use_draft_q4 != 0);
    eng->set_use_pld(use_pld != 0);
    eng->set_use_prefix_cache(use_prefix_cache != 0);
    eng->set_max_draft_batch(batch_mtp_k);
}

void qwen38_clear_prefix_cache(void* handle) {
    static_cast<Qwen38Engine*>(handle)->clear_prefix_cache();
}

int32_t qwen38_prefill(void* handle, int slot_id, const int32_t* prompt_ids, uint32_t n_tokens,
                       float temperature, float top_p, int32_t top_k, float min_p,
                       float presence_penalty, float repetition_penalty, uint64_t seed) {
    auto* eng = static_cast<Qwen38Engine*>(handle);
    SampleParams sp{};
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.min_p = min_p;
    sp.seed = seed;
    (void)presence_penalty;
    (void)repetition_penalty;
    return eng->prefill_slot(slot_id, prompt_ids, n_tokens, sp, seed);
}

int32_t qwen38_step_ar(void* handle, int slot_id, int32_t token_id) {
    return static_cast<Qwen38Engine*>(handle)->step_ar_slot(slot_id, token_id);
}

int qwen38_step_c1(void* handle, int slot_id, int32_t anchor_tok, int32_t* out_toks, int max_out) {
    return static_cast<Qwen38Engine*>(handle)->step_c1_spec(slot_id, anchor_tok, out_toks, max_out);
}

void qwen38_step_batch_ar(void* handle, const int* slot_ids, const int32_t* anchors,
                          uint32_t n_slots, int32_t* out_toks) {
    auto* eng = static_cast<Qwen38Engine*>(handle);
    BatchSlotReq reqs[Qwen38Engine::MAX_SLOTS];
    BatchSlotOut outs[Qwen38Engine::MAX_SLOTS];
    for (uint32_t i = 0; i < n_slots; ++i) {
        reqs[i].slot_id = slot_ids[i];
        reqs[i].anchor_tok = anchors[i];
    }
    eng->step_batch_ar(reqs, n_slots, outs);
    for (uint32_t i = 0; i < n_slots; ++i) out_toks[i] = outs[i].tokens[0];
}

void qwen38_step_batch_k(void* handle, const int* slot_ids, const int32_t* anchors,
                         uint32_t n_slots, int* out_counts, int32_t* out_toks_4x) {
    auto* eng = static_cast<Qwen38Engine*>(handle);
    BatchSlotReq reqs[Qwen38Engine::MAX_SLOTS];
    BatchSlotOut outs[Qwen38Engine::MAX_SLOTS];
    for (uint32_t i = 0; i < n_slots; ++i) {
        reqs[i].slot_id = slot_ids[i];
        reqs[i].anchor_tok = anchors[i];
    }
    eng->step_batch_k1_mtp(reqs, n_slots, outs);
    for (uint32_t i = 0; i < n_slots; ++i) {
        out_counts[i] = outs[i].n_emitted;
        for (int j = 0; j < 4; ++j) out_toks_4x[4u * i + (uint32_t)j] = outs[i].tokens[j];
    }
}

void qwen38_get_stats(void* handle, double* load_ms, double* last_prefill_ms,
                      uint32_t* last_prefill_tokens, uint32_t* last_cached_tokens,
                      uint64_t* total_steps, uint64_t* total_tokens,
                      uint64_t* mtp_proposed, uint64_t* mtp_accepted,
                      uint64_t* pld_proposed, uint64_t* pld_accepted) {
    const auto& s = static_cast<Qwen38Engine*>(handle)->stats();
    if (load_ms) *load_ms = s.load_ms;
    if (last_prefill_ms) *last_prefill_ms = s.last_prefill_ms;
    if (last_prefill_tokens) *last_prefill_tokens = s.last_prefill_tokens;
    if (last_cached_tokens) *last_cached_tokens = s.last_cached_tokens;
    if (total_steps) *total_steps = s.total_steps;
    if (total_tokens) *total_tokens = s.total_tokens;
    if (mtp_proposed) *mtp_proposed = s.mtp_proposed;
    if (mtp_accepted) *mtp_accepted = s.mtp_accepted;
    if (pld_proposed) *pld_proposed = s.pld_proposed;
    if (pld_accepted) *pld_accepted = s.pld_accepted;
}

} // extern "C"
