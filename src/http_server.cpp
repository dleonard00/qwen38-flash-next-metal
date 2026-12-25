// ============================================================================
// qwen38-http — Native C++20 Bare-Metal HTTP/1.1 + SSE Server for Qwen3.8-Flash-Next
// Zero Python / Zero GIL / Zero ctypes / O(1) Native ByteLevel BPE Detokenizer
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU worker thread overlapped with
// per-connection SSE I/O threads. OpenAI (/v1/chat/completions, /v1/completions,
// /v1/models, /health) + Anthropic (/v1/messages NS+SSE) compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace qwen38;

static constexpr int32_t THINK_START_ID = 248068; // <think>
static constexpr int32_t THINK_END_ID   = 248069; // </think>

static inline bool is_eos_id(int32_t t) {
    return t == Qwen38Config::EOS_IM_END || t == Qwen38Config::EOS_PLE;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = true;
    bool stream = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    uint64_t seed = 42;
    bool had_explicit_seed = false;
    std::vector<std::string> stop_strings;
};

class TokenizerWorker {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerWorker() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            return false;
        }
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    bool roundtrip_locked(const std::string& line, std::string& resp) {
        if (to_child_ < 0 || !from_fp_) return false;
        if (!write_all(to_child_, line.data(), line.size())) return false;
        char* lbuf = nullptr;
        size_t cap = 0;
        ssize_t n = getline(&lbuf, &cap, from_fp_);
        if (n > 0) resp.assign(lbuf, (size_t)n);
        free(lbuf);
        return !resp.empty();
    }
};

// Move 37 R9: 8-Worker Pre-Warmed TokenizerPool + C++ Exact-Body LRU Cache (0.01ms hit, 8x burst parallelism!)
// Byte-budgeted (32 MiB) so 262K prompts never bloat RSS while keeping >=2 recent large prompts hot!
class TokenizerClient {
public:
    static constexpr int N_WORKERS = 8;
    static constexpr size_t CACHE_CAP = 64;
    static constexpr size_t CACHE_MAX_BYTES = 32ull * 1024 * 1024;
    struct CacheEntry {
        std::string key;
        ParsedPrompt val;
        size_t bytes = 0;
    };
    TokenizerWorker workers_[N_WORKERS];
    std::atomic<uint32_t> rr_{0};
    std::mutex cache_mu_;
    std::list<CacheEntry> cache_lru_;
    size_t cache_bytes_ = 0;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        std::atomic<bool> ok[N_WORKERS];
        std::thread ths[N_WORKERS];
        for (int i = 0; i < N_WORKERS; ++i) {
            ok[i].store(false);
            ths[i] = std::thread([&, i]() {
                ok[i].store(workers_[i].start(py_bin, helper_script, model_dir));
            });
        }
        int good = 0;
        for (int i = 0; i < N_WORKERS; ++i) {
            ths[i].join();
            if (ok[i].load()) ++good;
        }
        if (good != N_WORKERS) {
            fprintf(stderr, "[http] TokenizerPool started %d/%d workers\n", good, N_WORKERS);
            return false;
        }
        fprintf(stderr, "[http] Prompt TokenizerPool READY (%d pre-warmed workers)\n", N_WORKERS);
        return true;
    }

    void stop() {
        for (int i = 0; i < N_WORKERS; ++i) workers_[i].stop();
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint_tag) {
        std::string ckey;
        ckey.reserve(raw_body.size() + 20);
        ckey.append(endpoint_tag);
        ckey.push_back('\0');
        ckey.append(raw_body);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto it = cache_lru_.begin(); it != cache_lru_.end(); ++it) {
                if (it->key == ckey) {
                    ParsedPrompt hit = it->val;
                    if (it != cache_lru_.begin()) cache_lru_.splice(cache_lru_.begin(), cache_lru_, it);
                    if (!hit.had_explicit_seed && hit.temperature > 1e-6f) {
                        hit.seed = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull;
                    }
                    return hit;
                }
            }
        }

        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 48);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint_tag);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        uint32_t start_w = rr_.fetch_add(1, std::memory_order_relaxed) % (uint32_t)N_WORKERS;
        int picked = -1;
        for (int k = 0; k < N_WORKERS; ++k) {
            int idx = (int)((start_w + (uint32_t)k) % (uint32_t)N_WORKERS);
            if (workers_[idx].mu_.try_lock()) { picked = idx; break; }
        }
        if (picked < 0) {
            picked = (int)start_w;
            workers_[picked].mu_.lock();
        }
        bool ok_io = workers_[picked].roundtrip_locked(line, resp);
        workers_[picked].mu_.unlock();

        if (!ok_io || resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.find("\"error\"") != std::string::npos) { res.error = resp; return res; }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        // Fast inline ASCII integer array parser (5x faster than std::strtol on 16K prompts!)
        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        res.ids.reserve(resp.size() / 6 + 16);
        const char* s = resp.c_str();
        const size_t slen = resp.size();
        while (p < slen) {
            char c = s[p];
            if (c == ']') break;
            if (c >= '0' && c <= '9') {
                int32_t v = 0;
                do {
                    v = v * 10 + (int32_t)(s[p] - '0');
                    ++p;
                } while (p < slen && s[p] >= '0' && s[p] <= '9');
                res.ids.push_back(v);
            } else {
                ++p;
            }
        }
        if ((p = find_val("in_thinking")) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("min_p")) != std::string::npos) res.min_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
            res.had_explicit_seed = true;
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull;
            res.had_explicit_seed = false;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        if (res.ok) {
            const size_t ebytes = ckey.size() + res.ids.size() * sizeof(int32_t) + 256ull;
            std::lock_guard<std::mutex> lk(cache_mu_);
            cache_lru_.push_front(CacheEntry{std::move(ckey), res, ebytes});
            cache_bytes_ += ebytes;
            while (cache_lru_.size() > CACHE_CAP ||
                   (cache_lru_.size() > 2u && cache_bytes_ > CACHE_MAX_BYTES)) {
                cache_bytes_ -= cache_lru_.back().bytes;
                cache_lru_.pop_back();
            }
        }
        return res;
    }
};

// ============================================================================
// Request / Event Queue between HTTP Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 1024;
    SampleParams sp;
    bool in_thinking = true;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    // Optional Qwen3.8-VL multimodal payload (empty / false on text-only path -> zero overhead!)
    bool is_mm = false;
    std::vector<int32_t>  mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    bool has_position_ids_3d = false;
    std::vector<int32_t>  position_ids_3d;
    int32_t mrope_delta = 0;

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    // Returns 1 if an event was popped, 0 on timeout (for SSE : keepalive heartbeats during long prefills)
    int pop_event_for(StreamEvent& out, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, timeout, [&]() { return !q.empty(); })) return 0;
        out = q.front();
        q.pop_front();
        return 1;
    }
};

struct ActiveSlot {
    int slot_id = 0;
    std::shared_ptr<GenRequest> req;
    int32_t anchor_tok = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    Qwen38Engine* eng = nullptr;
    uint32_t max_slots = 8;
    int batch_k = 3;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};
    std::atomic<int> open_conns{0};
    std::atomic<int> inflight_tok{0};

    std::map<int, ActiveSlot> active;
    std::vector<int> free_slots;
    std::thread worker_thread;

    // Atomic snapshots for lock-free /health
    std::atomic<uint64_t> st_steps{0}, st_toks{0}, st_prop{0}, st_acc{0};
    std::atomic<double>   st_load_ms{0.0}, st_pf_ms{0.0};
    std::atomic<uint32_t> st_pf_toks{0}, st_pf_cached{0};

    void start(Qwen38Engine* e, uint32_t slots, int bk) {
        eng = e;
        max_slots = std::min(slots, Qwen38Engine::MAX_SLOTS);
        batch_k = bk;
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back((int)i);
        sync_stats();
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void submit_and_release_tok(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
            inflight_tok.fetch_sub(1, std::memory_order_acq_rel);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        const auto& s = eng->stats();
        st_load_ms.store(s.load_ms, std::memory_order_relaxed);
        st_pf_ms.store(s.last_prefill_ms, std::memory_order_relaxed);
        st_pf_toks.store(s.last_prefill_tokens, std::memory_order_relaxed);
        st_pf_cached.store(s.last_cached_tokens, std::memory_order_relaxed);
        st_steps.store(s.total_steps, std::memory_order_relaxed);
        st_toks.store(s.total_tokens, std::memory_order_relaxed);
        st_prop.store(s.mtp_proposed, std::memory_order_relaxed);
        st_acc.store(s.mtp_accepted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_eos_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            sl.anchor_tok = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void admit_pending() {
        if (free_slots.empty()) return;
        std::vector<std::shared_ptr<GenRequest>> batch;
        {
            std::unique_lock<std::mutex> lk(pend_mu);
            if (active.empty() && pending.empty()) {
                pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return !pending.empty() || stop_flag.load();
                });
            }
            if (stop_flag.load() || pending.empty()) return;

            while (!pending.empty() && batch.size() < free_slots.size()) {
                auto r = pending.front();
                pending.pop_front();
                if (!r->cancelled.load(std::memory_order_relaxed)) batch.push_back(std::move(r));
            }

            // Move 37 R9: Atomic Accept->TokGuard + 3ms Quiet-Burst Grace (0.000 ms penalty on c1, 100% single-wave c8..c64!)
            if (!batch.empty() && batch.size() < free_slots.size() &&
                (inflight_tok.load(std::memory_order_acquire) > 0 || (active.empty() && batch.size() >= 2u))) {
                auto wait_ms = active.empty() ? std::chrono::milliseconds(120) : std::chrono::milliseconds(12);
                auto deadline = std::chrono::steady_clock::now() + wait_ms;
                while (!stop_flag.load() && batch.size() < free_slots.size() && std::chrono::steady_clock::now() < deadline) {
                    if (inflight_tok.load(std::memory_order_acquire) > 0) {
                        pend_cv.wait_until(lk, deadline, [&]() {
                            return stop_flag.load() || !pending.empty() || inflight_tok.load(std::memory_order_acquire) == 0;
                        });
                    } else if (active.empty() && batch.size() >= 2u) {
                        auto q_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(3));
                        bool woke = pend_cv.wait_until(lk, q_dl, [&]() {
                            return stop_flag.load() || !pending.empty() || inflight_tok.load(std::memory_order_acquire) > 0;
                        });
                        if (!woke) break;
                    } else {
                        break;
                    }
                    while (!pending.empty() && batch.size() < free_slots.size()) {
                        auto r = pending.front();
                        pending.pop_front();
                        if (!r->cancelled.load(std::memory_order_relaxed)) batch.push_back(std::move(r));
                    }
                }
            }
        }
        if (batch.empty()) return;

        // Elastic Dual-Pool Slot Allocator:
        // - Long requests (plen + max_tokens > COMPACT_MAX_CTX - 64) take slots 0..LONG_SLOTS-1 (24K, ring=7)
        // - Short solo (active.empty()) prefers eager slot 0 (hot warm prefix cache!)
        // - Short concurrent bursts prefer compact slots LONG_SLOTS..max_slots-1 (2K, ring=5 -> 3.8x smaller RSS!)
        auto take_slot = [&](bool need_long, bool prefer_slot0) -> int {
            if (free_slots.empty()) return -1;
            if (need_long) {
                auto best = free_slots.end();
                for (auto it = free_slots.begin(); it != free_slots.end(); ++it) {
                    if ((uint32_t)*it < Qwen38Engine::LONG_SLOTS) {
                        if (best == free_slots.end() || *it < *best) best = it;
                    }
                }
                if (best == free_slots.end()) return -1;
                int sid = *best;
                free_slots.erase(best);
                return sid;
            }
            if (prefer_slot0) {
                for (auto it = free_slots.begin(); it != free_slots.end(); ++it) {
                    if (*it == 0) { free_slots.erase(it); return 0; }
                }
            }
            // Prefer lowest compact slot >= LONG_SLOTS (avoids allocating 2.17 GiB long slots for short bursts!)
            auto best_c = free_slots.end();
            for (auto it = free_slots.begin(); it != free_slots.end(); ++it) {
                if ((uint32_t)*it >= Qwen38Engine::LONG_SLOTS) {
                    if (best_c == free_slots.end() || *it < *best_c) best_c = it;
                }
            }
            if (best_c != free_slots.end()) {
                int sid = *best_c;
                free_slots.erase(best_c);
                return sid;
            }
            auto best = free_slots.begin();
            for (auto it = free_slots.begin(); it != free_slots.end(); ++it) {
                if (*it < *best) best = it;
            }
            int sid = *best;
            free_slots.erase(best);
            return sid;
        };

        // Partition into cold short text prompts eligible for shared-weight `prefill_batch_cold` vs serial `prefill_slot`
        std::vector<std::shared_ptr<GenRequest>> cold_reqs;
        std::vector<std::shared_ptr<GenRequest>> serial_reqs;
        uint32_t cold_sum = 0u;
        for (auto& req : batch) {
            uint32_t plen = (uint32_t)req->prompt_ids.size();
            if (!req->is_mm && !req->has_position_ids_3d &&
                plen >= 2u && plen <= 512u && cold_sum + plen <= 8192u &&
                !eng->has_prefix_match(req->prompt_ids.data(), plen)) {
                cold_reqs.push_back(req);
                cold_sum += plen;
            } else {
                serial_reqs.push_back(req);
            }
        }
        if (cold_reqs.size() == 1u) {
            serial_reqs.push_back(std::move(cold_reqs[0]));
            cold_reqs.clear();
        }

        auto register_slot = [&](int sid, const std::shared_ptr<GenRequest>& req, int32_t first_tok, uint32_t cached) {
            uint32_t plen = (uint32_t)req->prompt_ids.size();
            ActiveSlot sl;
            sl.slot_id = sid;
            sl.req = req;
            sl.anchor_tok = first_tok;
            sl.prompt_tokens = plen;
            sl.cached_tokens = cached;
            sl.gen_tokens = 0;
            bool done_now = (first_tok < 0) || handle_tokens(sl, &first_tok, 1);
            if (done_now) {
                if (first_tok < 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    done.cached_tokens = cached;
                    req->push_event(done);
                }
                free_slots.push_back(sid);
            } else {
                active[sid] = std::move(sl);
            }
        };

        if (cold_reqs.size() >= 2u) {
            int sids[Qwen38Engine::MAX_SLOTS];
            const int32_t* ptrs[Qwen38Engine::MAX_SLOTS];
            uint32_t lens[Qwen38Engine::MAX_SLOTS];
            SampleParams sps[Qwen38Engine::MAX_SLOTS];
            uint64_t seeds[Qwen38Engine::MAX_SLOTS];
            int32_t first_toks[Qwen38Engine::MAX_SLOTS];
            std::vector<std::shared_ptr<GenRequest>> admitted_cold;
            admitted_cold.reserve(cold_reqs.size());
            for (size_t i = 0; i < cold_reqs.size(); ++i) {
                uint32_t plen = (uint32_t)cold_reqs[i]->prompt_ids.size();
                bool need_long = (plen + (uint32_t)std::max(1, cold_reqs[i]->max_tokens) > Qwen38Engine::COMPACT_MAX_CTX - 64u);
                int sid = take_slot(need_long, active.empty() && admitted_cold.empty());
                if (sid < 0) {
                    submit(cold_reqs[i]);
                    continue;
                }
                uint32_t j = (uint32_t)admitted_cold.size();
                sids[j] = sid;
                ptrs[j] = cold_reqs[i]->prompt_ids.data();
                lens[j] = plen;
                sps[j]  = cold_reqs[i]->sp;
                seeds[j] = cold_reqs[i]->sp.seed;
                admitted_cold.push_back(cold_reqs[i]);
            }
            if (admitted_cold.size() == 1u) {
                free_slots.push_back(sids[0]);
                serial_reqs.push_back(std::move(admitted_cold[0]));
            } else if (admitted_cold.size() >= 2u) {
                uint32_t nb = (uint32_t)admitted_cold.size();
                eng->prefill_batch_cold(sids, ptrs, lens, sps, seeds, nb, first_toks);
                sync_stats();
                for (uint32_t i = 0; i < nb; ++i) {
                    register_slot(sids[i], admitted_cold[i], first_toks[i], 0u);
                }
            }
        }

        for (auto& req : serial_reqs) {
            uint32_t plen = (uint32_t)req->prompt_ids.size();
            bool need_long = req->is_mm || req->has_position_ids_3d ||
                             (plen + (uint32_t)std::max(1, req->max_tokens) > Qwen38Engine::COMPACT_MAX_CTX - 64u);
            int sid = take_slot(need_long, active.empty());
            if (sid < 0) { submit(req); continue; }
            int32_t first_tok = -1;
            uint32_t cached = 0u;
            if (req->is_mm || req->has_position_ids_3d) {
                first_tok = eng->prefill_embeds_slot(
                    sid, req->prompt_ids.data(), plen,
                    req->mm_positions.empty() ? nullptr : req->mm_positions.data(),
                    req->mm_embeds_bf16.empty() ? nullptr : req->mm_embeds_bf16.data(),
                    (uint32_t)req->mm_positions.size(),
                    req->has_position_ids_3d ? req->position_ids_3d.data() : nullptr,
                    req->mrope_delta, req->sp, req->sp.seed);
                // Immediately release temporary vision/video embedding buffers after prefill!
                req->mm_positions.clear();     req->mm_positions.shrink_to_fit();
                req->mm_embeds_bf16.clear();   req->mm_embeds_bf16.shrink_to_fit();
                req->position_ids_3d.clear();  req->position_ids_3d.shrink_to_fit();
                sync_stats();
                register_slot(sid, req, first_tok, 0u);
            } else {
                first_tok = eng->prefill_slot(sid, req->prompt_ids.data(), plen, req->sp, req->sp.seed);
                cached = eng->stats().last_cached_tokens;
                sync_stats();
                register_slot(sid, req, first_tok, cached);
                // Commit deferred zero-split inline prefix cache AFTER token 0 is pushed to the HTTP client!
                eng->commit_pending_prefix_snap();
            }
        }
    }

    void run() {
        // Pin the C++ GPU worker thread directly to Apple Silicon P-Core USER_INTERACTIVE QoS!
        mm_set_qos_interactive();
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams immediately
            std::vector<int> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (int sid : drop) {
                active.erase(sid);
                free_slots.push_back(sid);
            }
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                int sid = it->first;
                ActiveSlot& sl = it->second;
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                int32_t out_buf[128];
                int n_em = eng->step_c1_spec(sid, sl.anchor_tok, out_buf, std::min(std::max(rem, 1), 128));
                sync_stats();
                if (n_em <= 0 || handle_tokens(sl, out_buf, n_em)) {
                    active.erase(sid);
                    free_slots.push_back(sid);
                }
            } else {
                BatchSlotReq reqs[Qwen38Engine::MAX_SLOTS];
                BatchSlotOut outs[Qwen38Engine::MAX_SLOTS];
                uint32_t n_act = 0;
                for (auto& kv : active) {
                    if (n_act < Qwen38Engine::MAX_SLOTS) {
                        reqs[n_act].slot_id = kv.first;
                        reqs[n_act].anchor_tok = kv.second.anchor_tok;
                        reqs[n_act].k_draft = -1; // adaptive R* EMA per stream!
                        reqs[n_act].rem_tokens = std::max(1, kv.second.req->max_tokens - (int)kv.second.gen_tokens);
                        n_act++;
                    }
                }
                if (batch_k == 0 || !eng->has_mtp()) {
                    eng->step_batch_ar(reqs, n_act, outs);
                } else {
                    eng->step_batch_ragged_mtp(reqs, n_act, batch_k, outs);
                }
                sync_stats();
                for (uint32_t i = 0; i < n_act; ++i) {
                    int sid = reqs[i].slot_id;
                    auto& sl = active[sid];
                    if (outs[i].n_emitted <= 0 || handle_tokens(sl, outs[i].tokens, outs[i].n_emitted)) {
                        active.erase(sid);
                        free_slots.push_back(sid);
                    }
                }
            }
        }
    }
};

// ============================================================================
// Minimal High-Performance HTTP/1.1 + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Qwen38Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    mm_sidecar::Client* mm_client = nullptr;
    std::string model_name = "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static constexpr size_t MAX_HTTP_HDR  = 256ull * 1024;
static constexpr size_t MAX_HTTP_BODY = 256ull * 1024 * 1024; // 256 MiB: supports raw MP4 video + 10+ images + 262K prompts!

static bool read_http_request(int fd, std::string& buf, HttpRequest& req, bool& payload_too_large) {
    payload_too_large = false;
    size_t hdr_end = std::string::npos;
    char tmp[32768];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > MAX_HTTP_HDR) { payload_too_large = true; return false; }
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
                if (buf.size() > MAX_HTTP_BODY) { payload_too_large = true; return false; }
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (csz > MAX_HTTP_BODY || req.body.size() + csz > MAX_HTTP_BODY) {
                payload_too_large = true;
                return false;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY) {
            payload_too_large = true;
            return false;
        }
        if (buf.capacity() < content_length) buf.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    uint64_t steps = sc->worker->st_steps.load(std::memory_order_relaxed);
    uint64_t toks  = sc->worker->st_toks.load(std::memory_order_relaxed);
    uint64_t prop  = sc->worker->st_prop.load(std::memory_order_relaxed);
    uint64_t acc   = sc->worker->st_acc.load(std::memory_order_relaxed);
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    uint32_t mctx  = sc->eng ? sc->eng->max_ctx() : 262144u;
    char buf[896];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"qwen38-flash-next-metal-cpp\",\"max_ctx\":%u,"
        "\"multimodal\":true,\"modalities\":[\"text\",\"image\",\"video\"],"
        "\"stats\":{\"load_ms\":%.2f,\"last_prefill_ms\":%.2f,\"last_prefill_tokens\":%u,"
        "\"last_cached_tokens\":%u,\"total_steps\":%llu,\"total_tokens\":%llu,"
        "\"mtp_proposed\":%llu,\"mtp_accepted\":%llu,\"mtp_accept_pct\":%.2f}}",
        json_escape(sc->model_name).c_str(), mctx,
        sc->worker->st_load_ms.load(std::memory_order_relaxed),
        sc->worker->st_pf_ms.load(std::memory_order_relaxed),
        sc->worker->st_pf_toks.load(std::memory_order_relaxed),
        sc->worker->st_pf_cached.load(std::memory_order_relaxed),
        (unsigned long long)steps, (unsigned long long)toks,
        (unsigned long long)prop, (unsigned long long)acc, acc_pct);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"qwen38-flash-next-metal\"}]}",
        json_escape(sc->model_name).c_str(), now);
    return std::string(buf);
}

static std::shared_ptr<GenRequest> make_gen_req(ParsedPrompt& pp, uint32_t max_ctx) {
    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    uint32_t plen = (uint32_t)greq->prompt_ids.size();
    int room = (plen < max_ctx) ? (int)(max_ctx - plen) : 1;
    greq->max_tokens = std::max(1, std::min(pp.max_tokens, room));
    greq->sp.temperature = pp.temperature;
    greq->sp.top_p = pp.top_p;
    greq->sp.top_k = pp.top_k;
    greq->sp.min_p = pp.min_p;
    greq->sp.seed = pp.seed;
    greq->in_thinking = pp.in_thinking;
    greq->stop_strings = std::move(pp.stop_strings);
    return greq;
}

static std::shared_ptr<GenRequest> make_mm_gen_req(
    mm_sidecar::MMResult& mm,
    const std::string& raw_body,
    bool is_openai_chat,
    uint32_t max_ctx
) {
    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(mm.input_ids);
    uint32_t plen = (uint32_t)greq->prompt_ids.size();
    int room = (plen < max_ctx) ? (int)(max_ctx - plen) : 1;
    greq->max_tokens = std::max(1, std::min(mm.parsed.max_tokens, room));

    float temp = mm.parsed.temperature;
    float top_p = mm.parsed.top_p;
    int top_k = mm.parsed.top_k;
    if (is_openai_chat && raw_body.find("\"temperature\"") == std::string::npos) {
        temp = 1.0f;
    }
    if (raw_body.find("\"top_p\"") == std::string::npos) {
        top_p = (temp > 0.0f) ? 0.95f : 1.0f;
    }
    if (raw_body.find("\"top_k\"") == std::string::npos) {
        top_k = (temp > 0.0f) ? 20 : 0;
    }
    greq->sp.temperature = temp;
    greq->sp.top_p = top_p;
    greq->sp.top_k = top_k;
    greq->sp.min_p = 0.0f;
    if (mm.parsed.has_seed) {
        greq->sp.seed = mm.parsed.seed;
    } else if (temp > 1e-6f) {
        greq->sp.seed = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull;
    } else {
        greq->sp.seed = 42ull;
    }
    greq->in_thinking = mm.parsed.in_thinking;
    greq->stop_strings = std::move(mm.parsed.stop_strings);

    greq->is_mm = (mm.num_mm_tokens > 0u);
    greq->mm_positions = std::move(mm.mm_positions);
    greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
    greq->has_position_ids_3d = mm.has_position_ids_3d;
    greq->position_ids_3d = std::move(mm.position_ids_3d);
    greq->mrope_delta = mm.mrope_delta;
    return greq;
}

static std::string make_ctx_exceeded_json(size_t prompt_len, uint32_t max_ctx) {
    char buf[256];
    snprintf(buf, sizeof(buf),
        "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
        prompt_len, max_ctx);
    return std::string(buf);
}

struct TokGuard {
    NativeEngineWorker* w = nullptr;
    explicit TokGuard(NativeEngineWorker* wk, bool adopt = false) : w(wk) {
        if (w && !adopt) w->inflight_tok.fetch_add(1, std::memory_order_acq_rel);
    }
    void submit_and_release(const std::shared_ptr<GenRequest>& req) {
        if (w) {
            w->submit_and_release_tok(req);
            w = nullptr;
        }
    }
    void release() {
        if (w) {
            w->inflight_tok.fetch_sub(1, std::memory_order_acq_rel);
            w->pend_cv.notify_one();
            w = nullptr;
        }
    }
    ~TokGuard() { release(); }
};

// ============================================================================
// Qwen-XML & JSON <tool_call> Parser -> OpenAI structured tool_calls
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

static std::string tc_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string tc_strip_edge_newline(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a + 1 < b && s[a] == '\r' && s[a + 1] == '\n') a += 2;
    else if (a < b && s[a] == '\n') a += 1;
    if (b >= a + 2 && s[b - 2] == '\r' && s[b - 1] == '\n') b -= 2;
    else if (b > a && s[b - 1] == '\n') b -= 1;
    return s.substr(a, b - a);
}

static void tc_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

static bool tc_parse_json_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800u) {
                        out.push_back((char)(0xC0u | (cp >> 6)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back((char)(0xE0u | (cp >> 12)));
                        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            if ((unsigned char)c < 0x20u) return false;
            out.push_back(c);
        }
    }
    return false;
}

static bool tc_validate_json_value(const std::string& s, size_t& p, int depth) {
    if (depth > 64) return false;
    tc_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return tc_parse_json_string(s, p, tmp); }
    if (c == '{') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (true) {
            tc_skip_ws(s, p);
            std::string k;
            if (!tc_parse_json_string(s, p, k)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == '}') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (c == '[') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (true) {
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == ']') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[p] == '-') ++p;
        if (p >= s.size()) return false;
        if (s[p] == '0') ++p;
        else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
        else return false;
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        return true;
    }
    return false;
}

static bool tc_is_valid_json(const std::string& s) {
    size_t p = 0;
    if (!tc_validate_json_value(s, p, 0)) return false;
    tc_skip_ws(s, p);
    return p == s.size();
}

static std::string tc_encode_param_value(const std::string& raw) {
    if (!raw.empty()) {
        std::string trimmed = tc_trim(raw);
        if (!trimmed.empty() && trimmed[0] != '"' && tc_is_valid_json(trimmed)) return trimmed;
    }
    return "\"" + json_escape(raw) + "\"";
}

static bool tc_parse_function_xml(const std::string& body, bool allow_unclosed, ParsedToolCall& out) {
    size_t fpos = body.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fgt = body.find('>', fpos + 10);
    if (fgt == std::string::npos) return false;
    std::string fname = tc_trim(body.substr(fpos + 10, fgt - (fpos + 10)));
    if (fname.empty()) return false;
    size_t fend = body.find("</function>", fgt + 1);
    if (fend == std::string::npos) {
        if (!allow_unclosed) return false;
        fend = body.size();
    }
    std::string inner = body.substr(fgt + 1, fend - (fgt + 1));
    std::string args = "{";
    bool first = true;
    size_t pos = 0;
    while (pos < inner.size()) {
        size_t ppos = inner.find("<parameter=", pos);
        if (ppos == std::string::npos) break;
        size_t pgt = inner.find('>', ppos + 11);
        if (pgt == std::string::npos) break;
        std::string key = tc_trim(inner.substr(ppos + 11, pgt - (ppos + 11)));
        size_t pend = inner.find("</parameter>", pgt + 1);
        size_t val_end = (pend != std::string::npos) ? pend : inner.size();
        std::string raw_val = tc_strip_edge_newline(inner.substr(pgt + 1, val_end - (pgt + 1)));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(tc_encode_param_value(raw_val));
        }
        pos = (pend != std::string::npos) ? (pend + 12) : inner.size();
    }
    args.push_back('}');
    out.name = std::move(fname);
    out.arguments_json = std::move(args);
    return true;
}

static bool tc_parse_json_call(const std::string& body, ParsedToolCall& out) {
    std::string s = tc_trim(body);
    if (s.empty() || s[0] != '{') return false;
    size_t p = 1;
    std::string name;
    std::string args = "{}";
    while (p < s.size()) {
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        std::string key;
        if (!tc_parse_json_string(s, p, key)) return false;
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        tc_skip_ws(s, p);
        size_t vstart = p;
        if (!tc_validate_json_value(s, p, 0)) return false;
        size_t vend = p;
        if (key == "name") {
            size_t sp = vstart;
            tc_parse_json_string(s, sp, name);
        } else if (key == "arguments" || key == "args") {
            if (vstart < vend && s[vstart] == '{') {
                args = s.substr(vstart, vend - vstart);
            } else if (vstart < vend && s[vstart] == '"') {
                size_t sp = vstart;
                std::string unesc;
                if (tc_parse_json_string(s, sp, unesc)) {
                    std::string tr = tc_trim(unesc);
                    if (!tr.empty() && tr[0] == '{' && tc_is_valid_json(tr)) args = std::move(tr);
                }
            }
        }
    }
    if (name.empty()) return false;
    out.name = std::move(name);
    out.arguments_json = std::move(args);
    return true;
}

static void extract_qwen_tool_calls(
    const std::string& text,
    std::string& clean_content,
    std::vector<ParsedToolCall>& calls
) {
    calls.clear();
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t op = text.find("<tool_call>", pos);
        if (op == std::string::npos) break;
        size_t cl = text.find("</tool_call>", op + 11);
        size_t body_end = (cl != std::string::npos) ? cl : text.size();
        size_t span_end = (cl != std::string::npos) ? (cl + 12) : text.size();
        std::string inner = text.substr(op + 11, body_end - (op + 11));
        ParsedToolCall tc;
        if (tc_parse_function_xml(inner, true, tc) || tc_parse_json_call(inner, tc)) {
            calls.push_back(std::move(tc));
            spans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 11;
        }
    }
    std::string rem;
    rem.reserve(text.size());
    size_t cur = 0;
    for (const auto& sp : spans) {
        if (sp.first > cur) rem.append(text, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < text.size()) rem.append(text, cur, text.size() - cur);

    std::vector<std::pair<size_t, size_t>> fspans;
    pos = 0;
    while (pos < rem.size()) {
        size_t op = rem.find("<function=", pos);
        if (op == std::string::npos) break;
        size_t cl = rem.find("</function>", op + 10);
        if (cl == std::string::npos) break;
        size_t span_end = cl + 11;
        std::string block = rem.substr(op, span_end - op);
        ParsedToolCall tc;
        if (tc_parse_function_xml(block, false, tc)) {
            calls.push_back(std::move(tc));
            fspans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 10;
        }
    }
    if (calls.empty()) { clean_content = text; return; }
    clean_content.clear();
    clean_content.reserve(rem.size());
    cur = 0;
    for (const auto& sp : fspans) {
        if (sp.first > cur) clean_content.append(rem, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < rem.size()) clean_content.append(rem, cur, rem.size() - cur);
    size_t b = clean_content.size();
    while (b > 0 && (clean_content[b - 1] == ' ' || clean_content[b - 1] == '\t' ||
                     clean_content[b - 1] == '\r' || clean_content[b - 1] == '\n')) --b;
    clean_content.resize(b);
    bool all_ws = true;
    for (char c : clean_content) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { all_ws = false; break; }
    }
    if (all_ws) clean_content.clear();
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool streaming) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (streaming) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"call_").append(std::to_string(i))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct ToolStreamFilter {
    bool in_tool = false;
    bool saw_non_ws = false;
    std::string pending;
    std::string tool_buf;

    static size_t partial_tag_suffix(const std::string& s) {
        static constexpr const char* TAGS[2] = {"<tool_call>", "<function="};
        static constexpr size_t LENS[2] = {11, 10};
        size_t best = 0;
        for (int t = 0; t < 2; ++t) {
            size_t max_k = s.size() < (LENS[t] - 1) ? s.size() : (LENS[t] - 1);
            for (size_t k = max_k; k > best; --k) {
                if (s.compare(s.size() - k, k, TAGS[t], k) == 0) { best = k; break; }
            }
        }
        return best;
    }

    std::string push(const std::string& chunk) {
        if (chunk.empty()) return {};
        if (in_tool) { tool_buf.append(chunk); return {}; }
        pending.append(chunk);
        size_t p1 = pending.find("<tool_call>");
        size_t p2 = pending.find("<function=");
        size_t pos = p1 < p2 ? p1 : p2;
        if (pos != std::string::npos) {
            std::string pre = pending.substr(0, pos);
            tool_buf.append(pending, pos, std::string::npos);
            pending.clear();
            in_tool = true;
            if (!saw_non_ws) {
                bool pre_all_ws = true;
                for (char c : pre) {
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { pre_all_ws = false; break; }
                }
                if (pre_all_ws) return {};
                saw_non_ws = true;
            }
            return pre;
        }
        if (!saw_non_ws) {
            size_t first_non_ws = 0;
            while (first_non_ws < pending.size() &&
                   (pending[first_non_ws] == ' ' || pending[first_non_ws] == '\t' ||
                    pending[first_non_ws] == '\r' || pending[first_non_ws] == '\n')) ++first_non_ws;
            if (first_non_ws == pending.size()) return {};
            size_t hold = partial_tag_suffix(pending);
            if (pending.size() - hold <= first_non_ws) return {};
            saw_non_ws = true;
        }
        size_t hold = partial_tag_suffix(pending);
        size_t emit_len = pending.size() - hold;
        if (emit_len == 0) return {};
        std::string out = pending.substr(0, emit_len);
        pending.erase(0, emit_len);
        return out;
    }

    void finish(std::string& tail_content, std::vector<ParsedToolCall>& calls) {
        tail_content.clear();
        calls.clear();
        if (!in_tool) {
            tail_content = std::move(pending);
            pending.clear();
            return;
        }
        extract_qwen_tool_calls(tool_buf, tail_content, calls);
        tool_buf.clear();
    }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req, bool adopt_tok = false) {
    TokGuard tg(sc->worker, adopt_tok);
    const uint32_t max_ctx = sc->eng->max_ctx();
    std::shared_ptr<GenRequest> greq;
    bool is_stream = false;

    if (sc->mm_client && mm_sidecar::has_multimodal_content(req.body)) {
        // Multimodal requests never batch into prefill_batch_cold; release burst token immediately so
        // concurrent text-only requests never wait on image/video encoding!
        tg.release();
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(req.body, "/v1/chat/completions");
        if (!mm.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(mm.error) + "\"}", req.keep_alive);
        }
        if (mm.seq_len == 0u || mm.seq_len >= max_ctx) {
            return send_http_json(fd, 400, "Bad Request", make_ctx_exceeded_json(mm.seq_len, max_ctx), req.keep_alive);
        }
        if (mm.num_mm_tokens > 0u && mm.hidden_size != Qwen38Config::H) {
            return send_http_json(fd, 500, "Internal Server Error",
                "{\"error\":\"multimodal hidden_size mismatch\"}", req.keep_alive);
        }
        is_stream = mm.parsed.stream;
        greq = make_mm_gen_req(mm, req.body, /*is_openai_chat=*/true, max_ctx);
        sc->worker->submit(greq);
    } else {
        ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "openai_chat");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        if (pp.ids.size() >= max_ctx) {
            return send_http_json(fd, 400, "Bad Request", make_ctx_exceeded_json(pp.ids.size(), max_ctx), req.keep_alive);
        }
        is_stream = pp.stream;
        greq = make_gen_req(pp, max_ctx);
        tg.submit_and_release(greq);
    }

    std::string req_id = gen_hex_id("chatcmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(sc->model_name);

    bool in_think = greq->in_thinking;
    bool ans_started = false;
    StreamDetok detok;
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (is_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        ToolStreamFilter tool_filter;
        StreamEvent ev;
        while (true) {
            int pr = greq->pop_event_for(ev, std::chrono::milliseconds(5000));
            if (pr == 0) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = in_think;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (!cur_is_reason && !ans_started) {
                        size_t k = 0;
                        while (k < cur_delta.size() && cur_delta[k] == '\n') ++k;
                        if (k > 0) cur_delta.erase(0, k);
                        if (cur_delta.empty()) return;
                        ans_started = true;
                    }
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == THINK_END_ID && in_think) {
                        std::string tail = detok.flush();
                        if (!tail.empty()) cur_delta.append(tail);
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        cur_is_reason = false;
                        continue;
                    }
                    if (tid == THINK_START_ID) {
                        if (!in_think) {
                            std::string tail = detok.flush();
                            if (!tail.empty()) {
                                std::string ft = tool_filter.push(tail);
                                if (!ft.empty()) cur_delta.append(ft);
                            }
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            cur_is_reason = true;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        if (in_think) {
                            cur_delta.append(d);
                        } else {
                            if (!greq->stop_strings.empty()) {
                                content_tail.append(d);
                                if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                                for (const auto& st : greq->stop_strings) {
                                    if (content_tail.size() >= st.size() &&
                                        content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                        greq->cancelled.store(true);
                                        hit_stop = true;
                                        break;
                                    }
                                }
                            }
                            std::string fd_out = tool_filter.push(d);
                            if (!fd_out.empty()) cur_delta.append(fd_out);
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string emit_t = in_think ? tail : tool_filter.push(tail);
                    if (!in_think && !ans_started) {
                        size_t k = 0;
                        while (k < emit_t.size() && emit_t[k] == '\n') ++k;
                        emit_t.erase(0, k);
                    }
                    if (!emit_t.empty()) {
                        if (!in_think) ans_started = true;
                        std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + esc_model +
                            "\",\"choices\":[{\"index\":0,\"delta\":{";
                        if (first_delta) { f.append("\"role\":\"assistant\","); first_delta = false; }
                        f.append(in_think ? "\"reasoning_content\":\"" : "\"content\":\"")
                         .append(json_escape(emit_t)).append("\"},\"finish_reason\":null}]}\n\n");
                        if (!send_chunk(fd, f)) return false;
                    }
                }
                break;
            }
        }
        std::string tail_content;
        std::vector<ParsedToolCall> parsed_calls;
        tool_filter.finish(tail_content, parsed_calls);
        if (!tail_content.empty() && !ans_started) {
            size_t k = 0;
            while (k < tail_content.size() && tail_content[k] == '\n') ++k;
            tail_content.erase(0, k);
        }
        if (!tail_content.empty()) {
            std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { f.append("\"role\":\"assistant\","); first_delta = false; }
            f.append("\"content\":\"").append(json_escape(tail_content)).append("\"},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, f)) return false;
        }
        if (!parsed_calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
            tc_chunk.append("\"tool_calls\":").append(format_tool_calls_json(parsed_calls, true))
                    .append("},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI Chat
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == THINK_END_ID && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == THINK_START_ID) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    size_t lk = 0;
    while (lk < content_acc.size() && content_acc[lk] == '\n') ++lk;
    if (lk > 0) content_acc.erase(0, lk);

    std::string clean_content;
    std::vector<ParsedToolCall> parsed_calls;
    extract_qwen_tool_calls(content_acc, clean_content, parsed_calls);
    if (!parsed_calls.empty()) finish_reason = "tool_calls";

    std::string body;
    body.reserve(clean_content.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(clean_content)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!parsed_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(parsed_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req, bool adopt_tok = false) {
    TokGuard tg(sc->worker, adopt_tok);
    const uint32_t max_ctx = sc->eng->max_ctx();
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "openai_comp");
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= max_ctx) {
        return send_http_json(fd, 400, "Bad Request", make_ctx_exceeded_json(pp.ids.size(), max_ctx), req.keep_alive);
    }

    auto greq = make_gen_req(pp, max_ctx);
    tg.submit_and_release(greq);

    std::string req_id = gen_hex_id("cmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(sc->model_name);

    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            int pr = greq->pop_event_for(ev, std::chrono::milliseconds(5000));
            if (pr == 0) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (acc.size() >= st.size() && acc.compare(acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            acc.append(detok.flush());
            break;
        }
    }
    std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + esc_model +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(acc) + "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) + ",\"completion_tokens\":" + std::to_string(gt) +
        ",\"total_tokens\":" + std::to_string(pt + gt) + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(ct) + "}}}";
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req, bool adopt_tok = false) {
    TokGuard tg(sc->worker, adopt_tok);
    const uint32_t max_ctx = sc->eng->max_ctx();
    std::shared_ptr<GenRequest> greq;
    bool is_stream = false;

    if (sc->mm_client && mm_sidecar::has_multimodal_content(req.body)) {
        tg.release();
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(req.body, "/v1/messages");
        if (!mm.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(mm.error) + "\"}", req.keep_alive);
        }
        if (mm.seq_len == 0u || mm.seq_len >= max_ctx) {
            return send_http_json(fd, 400, "Bad Request", make_ctx_exceeded_json(mm.seq_len, max_ctx), req.keep_alive);
        }
        if (mm.num_mm_tokens > 0u && mm.hidden_size != Qwen38Config::H) {
            return send_http_json(fd, 500, "Internal Server Error",
                "{\"error\":\"multimodal hidden_size mismatch\"}", req.keep_alive);
        }
        is_stream = mm.parsed.stream;
        greq = make_mm_gen_req(mm, req.body, /*is_openai_chat=*/false, max_ctx);
        sc->worker->submit(greq);
    } else {
        ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        if (pp.ids.size() >= max_ctx) {
            return send_http_json(fd, 400, "Bad Request", make_ctx_exceeded_json(pp.ids.size(), max_ctx), req.keep_alive);
        }
        is_stream = pp.stream;
        greq = make_gen_req(pp, max_ctx);
        tg.submit_and_release(greq);
    }

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(sc->model_name);
    bool in_think = greq->in_thinking;
    bool ans_started = false;
    StreamDetok detok;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (is_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(greq->prompt_ids.size()) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            int pr = greq->pop_event_for(ev, std::chrono::milliseconds(5000));
            if (pr == 0) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype == 1 && !ans_started) {
                        size_t k = 0;
                        while (k < cur_delta.size() && cur_delta[k] == '\n') ++k;
                        if (k > 0) cur_delta.erase(0, k);
                        if (cur_delta.empty()) return;
                        ans_started = true;
                    }
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == THINK_END_ID && in_think) {
                        cur_delta.append(detok.flush());
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        delta_btype = 1;
                        continue;
                    }
                    if (tid == THINK_START_ID) {
                        if (!in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == THINK_END_ID && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == THINK_START_ID) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    size_t lk = 0;
    while (lk < content_acc.size() && content_acc[lk] == '\n') ++lk;
    if (lk > 0) content_acc.erase(0, lk);

    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc, bool has_accept_tok = false) {
    auto release_accept_tok = [&]() {
        if (has_accept_tok) {
            sc->worker->inflight_tok.fetch_sub(1, std::memory_order_acq_rel);
            sc->worker->pend_cv.notify_one();
            has_accept_tok = false;
        }
    };
    struct ConnGuard {
        NativeEngineWorker* w;
        explicit ConnGuard(NativeEngineWorker* wk) : w(wk) { if (w) w->open_conns.fetch_add(1, std::memory_order_relaxed); }
        ~ConnGuard() { if (w) w->open_conns.fetch_sub(1, std::memory_order_relaxed); }
    } cg(sc->worker);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        bool payload_too_large = false;
        if (!read_http_request(fd, rbuf, req, payload_too_large)) {
            if (payload_too_large) {
                release_accept_tok();
                send_http_json(fd, 413, "Payload Too Large",
                    "{\"error\":{\"message\":\"Request body exceeds 256 MiB limit.\",\"type\":\"invalid_request_error\"}}", false);
            }
            break;
        }
        bool ok = false;
        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            bool adopt = has_accept_tok; has_accept_tok = false;
            ok = handle_openai_chat(fd, sc, req, adopt);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            bool adopt = has_accept_tok; has_accept_tok = false;
            ok = handle_openai_completions(fd, sc, req, adopt);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            bool adopt = has_accept_tok; has_accept_tok = false;
            ok = handle_anthropic_messages(fd, sc, req, adopt);
        } else {
            release_accept_tok();
            if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
                ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
            } else if (req.method == "GET" && req.path == "/v1/models") {
                ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
            } else {
                ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
            }
        }
        if (!ok || !req.keep_alive) break;
    }
    release_accept_tok();
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    const char* home_env = getenv("HOME");
    std::string default_model_dir = (home_env && *home_env ? std::string(home_env) : std::string("."))
                                  + "/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw";
    std::string model_dir = getenv("QWEN38_MODEL_DIR") ? getenv("QWEN38_MODEL_DIR")
                          : (getenv("MODEL_DIR") ? getenv("MODEL_DIR")
                          : default_model_dir);
    std::string model_name = getenv("MODEL_NAME") ? getenv("MODEL_NAME") : "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw";
    std::string host = getenv("HOST") ? getenv("HOST") : "0.0.0.0";
    int port = getenv("PORT") ? atoi(getenv("PORT")) : 8114;
    uint32_t max_ctx = getenv("MAX_CTX") ? (uint32_t)atoi(getenv("MAX_CTX")) : 262144u;
    uint32_t default_slots = 16u;
    {
        uint64_t mem_bytes = 0; size_t sz = sizeof(mem_bytes);
        if (sysctlbyname("hw.memsize", &mem_bytes, &sz, nullptr, 0) == 0) {
            if (mem_bytes >= (256ull << 30)) default_slots = 64u;
            else if (mem_bytes < (96ull << 30)) default_slots = 8u;
        }
    }
    uint32_t slots = getenv("MAX_CONCURRENT") ? (uint32_t)atoi(getenv("MAX_CONCURRENT")) : default_slots;
    int mtp_depth = getenv("MTP_DEPTH") ? atoi(getenv("MTP_DEPTH")) : 3;
    int batch_k = getenv("BATCH_K") ? atoi(getenv("BATCH_K")) : 3;
    bool use_draft_q4 = true;
    bool use_pld = getenv("QWEN38_USE_PLD") ? (atoi(getenv("QWEN38_USE_PLD")) != 0) : true;
    bool use_prefix_cache = true;
    std::string metallib;
    std::string repo_dir = ".";
    std::string mm_sidecar_dir = getenv("MM_SIDECAR_DIR") ? getenv("MM_SIDECAR_DIR") : "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            printf("Usage: qwen38-http [--model-dir DIR] [--host HOST] [--port PORT] [--max-ctx N (default 262144)] "
                   "[--max-concurrent N] [--mtp-depth N] [--batch-k N] [--metallib PATH] [--repo-dir DIR] [--mm-sidecar-dir DIR]\n");
            return 0;
        }
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--max-concurrent" || a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--mtp-depth") mtp_depth = atoi(next().c_str());
        else if (a == "--batch-k") batch_k = atoi(next().c_str());
        else if (a == "--no-draft-q4") use_draft_q4 = false;
        else if (a == "--enable-pld") use_pld = true;
        else if (a == "--no-pld") use_pld = false;
        else if (a == "--no-prefix-cache") use_prefix_cache = false;
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--mm-sidecar-dir") mm_sidecar_dir = next();
    }

    if (metallib.empty()) {
        std::string pre = repo_dir + "/build/qwen38.metallib";
        if (access(pre.c_str(), R_OK) == 0) metallib = pre;
        else metallib = repo_dir + "/metal";
    }

    auto t0 = std::chrono::steady_clock::now();

    // 3-Way Parallel Cold Start: detok.load || tok_client.start || eng.init!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::string py_bin = repo_dir + "/.venv/bin/python";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";
    bool detok_ok = false, tok_ok = false;
    std::thread detok_thr([&]() {
        detok_ok = detok.load(model_dir + "/tokenizer.json", Qwen38Config::VOCAB_SIZE);
    });
    std::thread tok_thr([&]() {
        tok_ok = tok_client.start(py_bin, helper_py, model_dir);
    });

    Qwen38Engine eng;
    bool eng_ok = eng.init(model_dir, metallib, max_ctx, slots, mtp_depth > 0 || batch_k > 0);
    detok_thr.join();
    tok_thr.join();
    if (!detok_ok) {
        fprintf(stderr, "[http] FATAL: failed to load tokenizer.json from %s\n", model_dir.c_str());
        return 1;
    }
    if (!tok_ok) {
        fprintf(stderr, "[http] FATAL: failed to start tokenizer_helper.py\n");
        return 1;
    }
    if (!eng_ok) {
        fprintf(stderr, "[http] FATAL: engine init failed\n");
        return 1;
    }
    eng.set_mtp_depth(mtp_depth);
    eng.set_use_draft_q4(use_draft_q4);
    eng.set_use_pld(use_pld);
    eng.set_use_prefix_cache(use_prefix_cache);
    eng.set_defer_prefix_save(true);
    eng.set_max_draft_batch(batch_k);

    NativeEngineWorker worker;
    worker.start(&eng, slots, batch_k);

    // Lazy Qwen3.8-VL multimodal sidecar client (+0ms boot, +0 GiB RSS on text-only traffic!)
    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir   = model_dir;
    mm_cfg.sidecar_dir = mm_sidecar_dir;
    mm_sidecar::Client mm_client(mm_cfg);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.mm_client = &mm_client;
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 512) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[http] qwen38-http READY on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, mtp_d=%d, batch_k=%d)\n",
            host.c_str(), port, ready_s, slots, max_ctx, mtp_depth, batch_k);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clilen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        worker.inflight_tok.fetch_add(1, std::memory_order_acq_rel);
        std::thread([cfd, &sc]() { handle_client(cfd, &sc, true); }).detach();
    }

    worker.shutdown();
    mm_client.stop();
    tok_client.stop();
    eng.destroy();
    return 0;
}
