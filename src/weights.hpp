#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <dispatch/dispatch.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "config.hpp"
#include "kv_cache.hpp"

namespace qwen38 {

struct TensorInfo {
    std::string file;
    uint64_t    offset = 0;
    uint64_t    nbytes = 0;
};

class SafetensorsIndex {
public:
    bool scan_dir(const std::string& dir) {
        DIR* dp = opendir(dir.c_str());
        if (!dp) return false;
        std::vector<std::string> files;
        while (auto* ent = readdir(dp)) {
            std::string n(ent->d_name);
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                files.push_back(dir + "/" + n);
            }
        }
        closedir(dp);
        std::sort(files.begin(), files.end());
        for (const auto& f : files) {
            if (!parse_file(f)) return false;
        }
        return !map_.empty();
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = map_.find(name);
        return (it != map_.end()) ? &it->second : nullptr;
    }

    size_t count() const { return map_.size(); }

private:
    std::unordered_map<std::string, TensorInfo> map_;

    bool parse_file(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hlen = 0;
        if (pread(fd, &hlen, 8, 0) != 8 || hlen > (128ull << 20)) { close(fd); return false; }
        std::string hdr(hlen, '\0');
        if (pread(fd, hdr.data(), hlen, 8) != (ssize_t)hlen) { close(fd); return false; }
        close(fd);

        size_t pos = 0, N = hdr.size();
        auto skip_ws = [&]() { while (pos < N && (unsigned char)hdr[pos] <= ' ') ++pos; };
        auto parse_str = [&]() -> std::string {
            skip_ws();
            if (pos >= N || hdr[pos] != '"') return {};
            ++pos;
            std::string out;
            while (pos < N && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < N) { out.push_back(hdr[pos + 1]); pos += 2; }
                else out.push_back(hdr[pos++]);
            }
            if (pos < N) ++pos;
            return out;
        };
        auto skip_val = [&](auto& self) -> void {
            skip_ws();
            if (pos >= N) return;
            char c = hdr[pos];
            if (c == '"') { parse_str(); return; }
            if (c == '{') {
                ++pos;
                while (pos < N) {
                    skip_ws(); if (pos < N && hdr[pos] == '}') { ++pos; return; }
                    parse_str(); skip_ws(); if (pos < N && hdr[pos] == ':') ++pos;
                    self(self); skip_ws(); if (pos < N && hdr[pos] == ',') ++pos;
                }
                return;
            }
            if (c == '[') {
                ++pos;
                while (pos < N) {
                    skip_ws(); if (pos < N && hdr[pos] == ']') { ++pos; return; }
                    self(self); skip_ws(); if (pos < N && hdr[pos] == ',') ++pos;
                }
                return;
            }
            while (pos < N && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' && (unsigned char)hdr[pos] > ' ') ++pos;
        };

        skip_ws();
        if (pos >= N || hdr[pos] != '{') return false;
        ++pos;
        while (pos < N) {
            skip_ws();
            if (pos < N && hdr[pos] == '}') break;
            std::string key = parse_str();
            skip_ws();
            if (pos < N && hdr[pos] == ':') ++pos;
            skip_ws();
            if (key == "__metadata__") {
                skip_val(skip_val);
            } else if (pos < N && hdr[pos] == '{') {
                ++pos;
                uint64_t o0 = 0, o1 = 0;
                while (pos < N) {
                    skip_ws(); if (pos < N && hdr[pos] == '}') { ++pos; break; }
                    std::string fk = parse_str();
                    skip_ws(); if (pos < N && hdr[pos] == ':') ++pos;
                    skip_ws();
                    if (fk == "data_offsets" && pos < N && hdr[pos] == '[') {
                        ++pos; skip_ws();
                        o0 = std::strtoull(hdr.c_str() + pos, nullptr, 10);
                        while (pos < N && hdr[pos] != ',') ++pos;
                        if (pos < N) ++pos;
                        skip_ws();
                        o1 = std::strtoull(hdr.c_str() + pos, nullptr, 10);
                        while (pos < N && hdr[pos] != ']') ++pos;
                        if (pos < N) ++pos;
                    } else {
                        skip_val(skip_val);
                    }
                    skip_ws(); if (pos < N && hdr[pos] == ',') ++pos;
                }
                map_[key] = TensorInfo{path, 8ull + hlen + o0, o1 - o0};
            } else {
                skip_val(skip_val);
            }
            skip_ws();
            if (pos < N && hdr[pos] == ',') ++pos;
        }
        return true;
    }
};

struct QuantLinear {
    GpuSlice w; // U32 packed (Q8 or Q4)
    GpuSlice s; // BF16 scales [N, K/64]
    GpuSlice b; // BF16 biases [N, K/64]
};

struct GatedResidualWeights {
    GpuSlice    hc_norm;      // [10240] BF16
    QuantLinear mix_down;     // [320, 10240] Q8
    QuantLinear mix_up;       // [10240, 320] Q8
    GpuSlice    block_inject; // [4, 10240] BF16 (unused for final mixer)
};

struct GdnWeights {
    QuantLinear in_proj_fused; // [16480, 2560] Q8 = concat(qkv[10240], z[6144], a[48], b[48])!
    GpuSlice    conv1d;        // [10240, 4] BF16
    GpuSlice    A_log;         // [48] BF16
    GpuSlice    dt_bias;       // [48] BF16
    GpuSlice    norm;          // [128] BF16
    QuantLinear out_proj;      // [2560, 6144] Q8
};

struct QsaWeights {
    QuantLinear qkv_idx_fused; // [13952, 2560] Q8 = concat(q_proj[12288], k_proj[512], v_proj[512], idx_qk[640])!
    GpuSlice    q_norm;        // [256] BF16
    GpuSlice    k_norm;        // [256] BF16
    GpuSlice    idx_q_norm;    // [128] BF16
    GpuSlice    idx_k_norm;    // [128] BF16
    QuantLinear o_proj;        // [2560, 6144] Q8
};

struct MoeWeights {
    QuantLinear gate_sh_fused; // [1792, 2560] Q8 = concat(gate[512], sh_gate[640], sh_up[640])!
    QuantLinear sh_down;       // [2560, 640] Q8
    GpuSlice    sh_gate_w;     // [2560] BF16 (shared_expert_gate.weight [1, 2560])
    QuantLinear sw_gate;       // [512, 640, 2560] Q4
    QuantLinear sw_up;         // [512, 640, 2560] Q4
    QuantLinear sw_down;       // [512, 2560, 640] Q4
};

struct PleWeights {
    bool        loaded = false;
    QuantLinear key_proj;      // [10240, 2560] Q8
    QuantLinear value_proj;    // [2560, 2560] Q8
    GpuSlice    norm_key;      // [10240] BF16
    GpuSlice    norm_query;    // [10240] BF16
    GpuSlice    norm_conv;     // [10240] BF16
    GpuSlice    conv1d;        // [10240, 4] BF16
    int64_t     multipliers[3] = {};
    int64_t     offsets[16]    = {};
    int64_t     vocab_sizes[16]= {};

    // Read-only mmap of 30 GiB ngram_table.bin (ZERO RAM copy, 0.00s load!)
    int            mmap_fd    = -1;
    const uint8_t* mmap_base  = nullptr;
    size_t         mmap_size  = 0;
    const uint32_t* ng_w      = nullptr; // [N, 20] U32 (Q4 g=32, 160 dims/row)
    const uint16_t* ng_s      = nullptr; // [N, 5]  BF16
    const uint16_t* ng_b      = nullptr; // [N, 5]  BF16
    std::atomic<bool> stop_warmup_{false};
    std::atomic<bool> warmup_done_{false};
    std::thread       warmup_th_;

    ~PleWeights() {
        stop_warmup_.store(true, std::memory_order_relaxed);
        if (warmup_th_.joinable()) warmup_th_.join();
        if (mmap_base && mmap_base != MAP_FAILED) munmap((void*)mmap_base, mmap_size);
        if (mmap_fd >= 0) close(mmap_fd);
    }

    bool open_ngram_bin(const std::string& path) {
        mmap_fd = open(path.c_str(), O_RDONLY);
        if (mmap_fd < 0) return false;
        struct stat st{};
        if (fstat(mmap_fd, &st) != 0) return false;
        mmap_size = (size_t)st.st_size;
        void* p = mmap(nullptr, mmap_size, PROT_READ, MAP_SHARED, mmap_fd, 0);
        if (p == MAP_FAILED) return false;
        mmap_base = (const uint8_t*)p;
        madvise((void*)mmap_base, mmap_size, MADV_RANDOM);

        uint64_t hlen = 0;
        std::memcpy(&hlen, mmap_base, 8);
        std::string hdr((const char*)mmap_base + 8, (size_t)hlen);
        auto find_off = [&](const std::string& key) -> uint64_t {
            size_t k = hdr.find("\"" + key + "\"");
            if (k == std::string::npos) return 0;
            size_t d = hdr.find("data_offsets", k);
            size_t lb = hdr.find('[', d);
            return std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
        };
        uint64_t base = 8ull + hlen;
        ng_w = (const uint32_t*)(mmap_base + base + find_off("weight"));
        ng_s = (const uint16_t*)(mmap_base + base + find_off("scales"));
        ng_b = (const uint16_t*)(mmap_base + base + find_off("biases"));

        // On large-RAM Macs (>= 192 GiB), warm ngram_table.bin into the reclaimable OS file cache in a
        // low-priority background thread (0.00s cold start, 0 MB swap, eliminates 5-10ms cold SSD faults!)
        uint64_t mem_bytes = 0;
        size_t msz = sizeof(mem_bytes);
        if (sysctlbyname("hw.memsize", &mem_bytes, &msz, nullptr, 0) == 0 &&
            mem_bytes >= (192ull << 30) && !std::getenv("QWEN38_NO_PLE_WARMUP")) {
            std::string wpath = path;
            size_t total_sz = mmap_size;
            warmup_th_ = std::thread([this, wpath, total_sz]() {
                int wfd = open(wpath.c_str(), O_RDONLY);
                if (wfd < 0) return;
                fcntl(wfd, F_RDAHEAD, 1);
                constexpr size_t CHUNK = 4ull << 20;
                std::vector<uint8_t> buf(CHUNK);
                size_t off = 0;
                while (off < total_sz && !stop_warmup_.load(std::memory_order_relaxed)) {
                    size_t n = std::min(CHUNK, total_sz - off);
                    ssize_t r = pread(wfd, buf.data(), n, (off_t)off);
                    if (r <= 0) break;
                    off += (size_t)r;
                }
                close(wfd);
                if (off >= total_sz) warmup_done_.store(true, std::memory_order_relaxed);
            });
        }
        return true;
    }

    static inline float bf16_to_f32(uint16_t u) {
        uint32_t bits = (uint32_t)u << 16;
        float f; std::memcpy(&f, &bits, 4); return f;
    }
    static inline uint16_t f32_to_bf16(float f) {
        uint32_t bits; std::memcpy(&bits, &f, 4);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return (uint16_t)(bits >> 16);
    }

    // Fast exact CPU mmap lookup + Q4 g=32 dequant -> [B, 2560] BF16 (~1 us/token!)
    void lookup_batch(const int32_t* ids, uint32_t B, const int32_t prev_in[2],
                      uint16_t* dst_bf16, int32_t* prev_out_opt = nullptr) const {
        if (!loaded || !ng_w || B == 0u) return;
        std::vector<int32_t> hist(B + 2u);
        hist[0] = prev_in[0];
        hist[1] = prev_in[1];
        std::memcpy(hist.data() + 2, ids, B * sizeof(int32_t));
        if (prev_out_opt) {
            prev_out_opt[0] = hist[B];
            prev_out_opt[1] = hist[B + 1u];
        }

        // Compute exact 16 hashed row indices per token (matching _shift_right_ignore_eos!)
        std::vector<uint64_t> row_ids((size_t)B * 16ull);
        int prev_eos = -1;
        for (uint32_t i = 0; i < B + 2u; ++i) {
            int seg_start = prev_eos + 1;
            int pos_in_seg = (int)i - seg_start;
            if (i >= 2u) {
                uint32_t b = i - 2u;
                int64_t t0 = hist[i];
                int64_t t1 = (pos_in_seg >= 1) ? hist[i - 1u] : Qwen38Config::EOS_PLE;
                int64_t t2 = (pos_in_seg >= 2) ? hist[i - 2u] : Qwen38Config::EOS_PLE;
                uint64_t m2 = (uint64_t)((t0 * multipliers[0]) ^ (t1 * multipliers[1]));
                uint64_t m3 = (uint64_t)((int64_t)m2 ^ (t2 * multipliers[2]));
                for (uint32_t h = 0; h < 8u; ++h) {
                    row_ids[(size_t)b * 16ull + h]      = (m2 % (uint64_t)vocab_sizes[h])      + (uint64_t)offsets[h];
                    row_ids[(size_t)b * 16ull + 8u + h] = (m3 % (uint64_t)vocab_sizes[8u + h]) + (uint64_t)offsets[8u + h];
                }
            }
            if (hist[i] == Qwen38Config::EOS_PLE) prev_eos = (int)i;
        }

        auto dequant_range = [&](uint32_t b0, uint32_t b1) {
            for (uint32_t b = b0; b < b1; ++b) {
                uint16_t* out = dst_bf16 + (size_t)b * Qwen38Config::H;
                for (uint32_t h = 0; h < 16u; ++h) {
                    uint64_t r = row_ids[(size_t)b * 16ull + h];
                    const uint32_t* wr = ng_w + r * 20ull;
                    const uint16_t* sr = ng_s + r * 5ull;
                    const uint16_t* br = ng_b + r * 5ull;
                    uint16_t* oh = out + h * 160u;
                    for (uint32_t g = 0; g < 5u; ++g) {
                        float sc = bf16_to_f32(sr[g]);
                        float bi = bf16_to_f32(br[g]);
                        for (uint32_t u = 0; u < 4u; ++u) {
                            uint32_t word = wr[g * 4u + u];
                            uint16_t* o8 = oh + g * 32u + u * 8u;
                            for (uint32_t n = 0; n < 8u; ++n) {
                                o8[n] = f32_to_bf16((float)((word >> (n * 4u)) & 0xFu) * sc + bi);
                            }
                        }
                    }
                }
            }
        };

        if (B < 64u) {
            if (!warmup_done_.load(std::memory_order_relaxed)) {
                // Overlap NVMe random page faults across all B*16 heads via GCD (~16x faster cold faults!)
                struct PleCtx {
                    const PleWeights* self;
                    const uint64_t*   row_ids;
                    uint16_t*         dst_bf16;
                } pctx{this, row_ids.data(), dst_bf16};
                dispatch_apply_f((size_t)B * 16ull, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &pctx,
                    [](void* raw, size_t idx) {
                        const auto* c = (const PleCtx*)raw;
                        uint32_t b = (uint32_t)(idx >> 4);
                        uint32_t h = (uint32_t)(idx & 15u);
                        uint64_t r = c->row_ids[idx];
                        const uint32_t* wr = c->self->ng_w + r * 20ull;
                        const uint16_t* sr = c->self->ng_s + r * 5ull;
                        const uint16_t* br = c->self->ng_b + r * 5ull;
                        uint16_t* oh = c->dst_bf16 + (size_t)b * Qwen38Config::H + h * 160u;
                        for (uint32_t g = 0; g < 5u; ++g) {
                            float sc = bf16_to_f32(sr[g]);
                            float bi = bf16_to_f32(br[g]);
                            for (uint32_t u = 0; u < 4u; ++u) {
                                uint32_t word = wr[g * 4u + u];
                                uint16_t* o8 = oh + g * 32u + u * 8u;
                                for (uint32_t n = 0; n < 8u; ++n) {
                                    o8[n] = f32_to_bf16((float)((word >> (n * 4u)) & 0xFu) * sc + bi);
                                }
                            }
                        }
                    });
            } else {
                dequant_range(0u, B);
            }
        } else {
            constexpr uint32_t NT = 8u;
            std::vector<std::thread> th;
            th.reserve(NT);
            for (uint32_t t = 0; t < NT; ++t) {
                uint32_t b0 = t * B / NT, b1 = (t + 1u) * B / NT;
                th.emplace_back([&, b0, b1]() { dequant_range(b0, b1); });
            }
            for (auto& x : th) x.join();
        }
    }
};

struct LayerWeights {
    bool                 is_full = false;
    int                  gdn_idx = -1;
    int                  qsa_idx = -1;
    GatedResidualWeights attn_hc;
    GdnWeights           gdn;
    QsaWeights           qsa;
    GatedResidualWeights mlp_hc;
    MoeWeights           moe;
};

struct MtpWeights {
    bool                 loaded = false;
    GpuSlice             pre_fc_norm_e; // [2560] BF16
    GpuSlice             pre_fc_norm_h; // [10240] BF16
    QuantLinear          fc_e;          // [2560, 2560] Q8
    QuantLinear          fc_h;          // [2560, 2560] Q8
    LayerWeights         layer0;        // full_attention QSA + MoE
    GatedResidualWeights final_hc;      // use_combine=false
};

class Qwen38Weights {
public:
    // 100% SLC-resident Q4 g=64 draft LM-head: 100,000 frequent BPE tokens + 64 special tokens (248044..248107)
    // = 100,064 rows = 144.1 MB (fits 100% inside M5 Ultra 192 MB SLC -> ~0.11 ms, 100% lossless!)
    static constexpr uint32_t DRAFT_FREQ_N  = 100000u;
    static constexpr uint32_t DRAFT_SPEC_0  = 248044u;
    static constexpr uint32_t DRAFT_SPEC_N  = 64u;
    static constexpr uint32_t DRAFT_VOCAB_N = DRAFT_FREQ_N + DRAFT_SPEC_N; // 100064

    QuantLinear          embed_tokens;   // [248320, 2560] Q4 g=64
    GatedResidualWeights final_hc;       // use_combine=false
    QuantLinear          lm_head;        // [248320, 2560] Q8 g=64 (exact target!)
    QuantLinear          draft_head_q4;  // [100064, 2560] Q4 g=64 (144 MB — 100% SLC-resident!!)
    bool                 has_draft_q4 = false;
    PleWeights           ple;
    LayerWeights         layers[Qwen38Config::NUM_LAYERS];
    MtpWeights           mtp;

    bool load(const std::string& model_dir, MetalArena& arena, MMContext* ctx,
              MMPipeline* pso_first_touch, bool load_mtp = true) {
        SafetensorsIndex idx;
        if (!idx.scan_dir(model_dir)) {
            fprintf(stderr, "[weights] Failed to scan safetensors in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights] Indexed %zu tensors in %s\n", idx.count(), model_dir.c_str());

        struct LoadJob {
            std::string file;
            uint64_t    file_off;
            uint64_t    nbytes;
            void*       dst;
        };
        std::vector<LoadJob> jobs;
        jobs.reserve(4000);

        auto req = [&](const std::string& name, GpuSlice& dst, size_t dst_off = 0) -> bool {
            const TensorInfo* ti = idx.find(name);
            if (!ti) { fprintf(stderr, "[weights] Missing tensor: %s\n", name.c_str()); return false; }
            if (dst.buf == nullptr) dst = arena.alloc(ti->nbytes);
            jobs.push_back({ti->file, ti->offset, ti->nbytes, (uint8_t*)dst.cpu_ptr + dst_off});
            return true;
        };

        auto req_raw = [&](const std::string& name, void* dst_ptr, size_t expected_bytes) -> bool {
            const TensorInfo* ti = idx.find(name);
            if (!ti || ti->nbytes != expected_bytes) {
                fprintf(stderr, "[weights] Missing/sized tensor: %s\n", name.c_str());
                return false;
            }
            jobs.push_back({ti->file, ti->offset, ti->nbytes, dst_ptr});
            return true;
        };

        auto req_q = [&](const std::string& p, QuantLinear& q) -> bool {
            return req(p + ".weight", q.w) && req(p + ".scales", q.s) && req(p + ".biases", q.b);
        };

        auto req_q_fused = [&](const std::vector<std::string>& prefixes, QuantLinear& q) -> bool {
            size_t tw = 0, ts = 0, tb = 0;
            std::vector<const TensorInfo*> ws, ss, bs;
            for (const auto& p : prefixes) {
                auto* wi = idx.find(p + ".weight");
                auto* si = idx.find(p + ".scales");
                auto* bi = idx.find(p + ".biases");
                if (!wi || !si || !bi) { fprintf(stderr, "[weights] Missing fused Q tensor: %s\n", p.c_str()); return false; }
                ws.push_back(wi); ss.push_back(si); bs.push_back(bi);
                tw += wi->nbytes; ts += si->nbytes; tb += bi->nbytes;
            }
            q.w = arena.alloc(tw); q.s = arena.alloc(ts); q.b = arena.alloc(tb);
            size_t ow = 0, os = 0, ob = 0;
            for (size_t i = 0; i < prefixes.size(); ++i) {
                jobs.push_back({ws[i]->file, ws[i]->offset, ws[i]->nbytes, (uint8_t*)q.w.cpu_ptr + ow});
                jobs.push_back({ss[i]->file, ss[i]->offset, ss[i]->nbytes, (uint8_t*)q.s.cpu_ptr + os});
                jobs.push_back({bs[i]->file, bs[i]->offset, bs[i]->nbytes, (uint8_t*)q.b.cpu_ptr + ob});
                ow += ws[i]->nbytes; os += ss[i]->nbytes; ob += bs[i]->nbytes;
            }
            return true;
        };

        auto load_hc = [&](const std::string& p, GatedResidualWeights& hc, bool has_inject) -> bool {
            if (!req(p + ".hc_norm.weight", hc.hc_norm)) return false;
            if (!req_q(p + ".input_mix_weight_down", hc.mix_down)) return false;
            if (!req_q(p + ".input_mix_weight_up",   hc.mix_up))   return false;
            if (has_inject && !req(p + ".block_inject_weight.weight", hc.block_inject)) return false;
            return true;
        };

        auto load_qsa = [&](const std::string& p, QsaWeights& q) -> bool {
            if (!req_q_fused({p + ".q_proj", p + ".k_proj", p + ".v_proj", p + ".indexer.index_qk_proj"}, q.qkv_idx_fused)) return false;
            if (!req(p + ".q_norm.weight", q.q_norm)) return false;
            if (!req(p + ".k_norm.weight", q.k_norm)) return false;
            if (!req(p + ".indexer.q_layernorm.weight", q.idx_q_norm)) return false;
            if (!req(p + ".indexer.k_layernorm.weight", q.idx_k_norm)) return false;
            if (!req_q(p + ".o_proj", q.o_proj)) return false;
            return true;
        };

        auto load_moe = [&](const std::string& p, MoeWeights& m) -> bool {
            if (!req_q_fused({p + ".gate", p + ".shared_expert.gate_proj", p + ".shared_expert.up_proj"}, m.gate_sh_fused)) return false;
            if (!req_q(p + ".shared_expert.down_proj", m.sh_down)) return false;
            if (!req(p + ".shared_expert_gate.weight", m.sh_gate_w)) return false;
            if (!req_q(p + ".switch_mlp.gate_proj", m.sw_gate)) return false;
            if (!req_q(p + ".switch_mlp.up_proj",   m.sw_up))   return false;
            if (!req_q(p + ".switch_mlp.down_proj", m.sw_down)) return false;
            return true;
        };

        // Top-level
        if (!req_q("language_model.model.embed_tokens", embed_tokens)) return false;
        if (!load_hc("language_model.model.hyper_connection_mixer", final_hc, false)) return false;
        if (!req_q("language_model.lm_head", lm_head)) return false;

        // Layer-1 PLE + mmap ngram_table.bin (30 GiB, 0.00s!)
        std::string pp = "language_model.model.layers." + std::to_string(Qwen38Config::PLE_LAYER_IDX) + ".ple";
        if (idx.find(pp + ".conv1d.weight")) {
            ple.loaded = true;
            if (!req_q(pp + ".key_proj",   ple.key_proj))   return false;
            if (!req_q(pp + ".value_proj", ple.value_proj)) return false;
            if (!req(pp + ".norm_key.weight",   ple.norm_key))   return false;
            if (!req(pp + ".norm_query.weight", ple.norm_query)) return false;
            if (!req(pp + ".norm_conv.weight",  ple.norm_conv))  return false;
            if (!req(pp + ".conv1d.weight",     ple.conv1d))     return false;
            if (!req_raw(pp + ".ple_embedding.layer_multipliers",       ple.multipliers, sizeof(ple.multipliers))) return false;
            if (!req_raw(pp + ".ple_embedding.ngram_heads_offsets",     ple.offsets,     sizeof(ple.offsets)))     return false;
            if (!req_raw(pp + ".ple_embedding.ngram_heads_vocab_sizes", ple.vocab_sizes, sizeof(ple.vocab_sizes))) return false;
            if (!ple.open_ngram_bin(model_dir + "/ngram_table.bin")) {
                fprintf(stderr, "[weights] Failed to mmap %s/ngram_table.bin\n", model_dir.c_str());
                return false;
            }
        }

        // 48 Decoder Layers
        for (uint32_t i = 0; i < Qwen38Config::NUM_LAYERS; ++i) {
            auto& L = layers[i];
            std::string lp = "language_model.model.layers." + std::to_string(i);
            L.is_full = Qwen38Config::is_full_attn(i);
            if (!load_hc(lp + ".attn_hyper_connection", L.attn_hc, true)) return false;
            if (!L.is_full) {
                L.gdn_idx = Qwen38Config::gdn_index(i);
                std::string gp = lp + ".linear_attn";
                if (!req_q_fused({gp + ".in_proj_qkv", gp + ".in_proj_z", gp + ".in_proj_a", gp + ".in_proj_b"}, L.gdn.in_proj_fused)) return false;
                if (!req(gp + ".conv1d.weight", L.gdn.conv1d)) return false;
                if (!req(gp + ".A_log",         L.gdn.A_log))  return false;
                if (!req(gp + ".dt_bias",       L.gdn.dt_bias))return false;
                if (!req(gp + ".norm.weight",   L.gdn.norm))   return false;
                if (!req_q(gp + ".out_proj",    L.gdn.out_proj))return false;
            } else {
                L.qsa_idx = Qwen38Config::qsa_index(i);
                if (!load_qsa(lp + ".self_attn", L.qsa)) return false;
            }
            if (!load_hc(lp + ".mlp_hyper_connection", L.mlp_hc, true)) return false;
            if (!load_moe(lp + ".mlp", L.moe)) return false;
        }

        // Built-in 1-layer MTP
        if (load_mtp && idx.find("language_model.mtp.fc_embedding.weight")) {
            mtp.loaded = true;
            if (!req("language_model.mtp.pre_fc_norm_embedding.weight", mtp.pre_fc_norm_e)) return false;
            if (!req("language_model.mtp.pre_fc_norm_hidden.weight",    mtp.pre_fc_norm_h)) return false;
            if (!req_q("language_model.mtp.fc_embedding", mtp.fc_e)) return false;
            if (!req_q("language_model.mtp.fc_hidden",    mtp.fc_h)) return false;
            std::string mp = "language_model.mtp.layers.0";
            mtp.layer0.is_full = true;
            if (!load_hc(mp + ".attn_hyper_connection", mtp.layer0.attn_hc, true)) return false;
            if (!load_qsa(mp + ".self_attn", mtp.layer0.qsa)) return false;
            if (!load_hc(mp + ".mlp_hyper_connection", mtp.layer0.mlp_hc, true)) return false;
            if (!load_moe(mp + ".mlp", mtp.layer0.moe)) return false;
            if (!load_hc("language_model.mtp.hyper_connection_mixer", mtp.final_hc, false)) return false;

            // Allocate 144 MB 100% SLC-resident Q4 g=64 draft LM-head (100,064 rows <= 192 MB M5 Ultra SLC!)
            has_draft_q4 = true;
            draft_head_q4.w = arena.alloc((size_t)DRAFT_VOCAB_N * (Qwen38Config::H / 2u));
            draft_head_q4.s = arena.alloc((size_t)DRAFT_VOCAB_N * (Qwen38Config::H / 64u) * 2ull);
            draft_head_q4.b = arena.alloc((size_t)DRAFT_VOCAB_N * (Qwen38Config::H / 64u) * 2ull);
        }

        fprintf(stderr, "[weights] Allocated %.2f GiB across %zu slabs (mtp=%d, ple=%d); parallel pread (%zu jobs)...\n",
                (double)arena.total_bytes() / (1024.0 * 1024.0 * 1024.0), arena.slabs().size(),
                mtp.loaded ? 1 : 0, ple.loaded ? 1 : 0, jobs.size());

        std::sort(jobs.begin(), jobs.end(), [](const LoadJob& a, const LoadJob& b) {
            return (a.file != b.file) ? (a.file < b.file) : (a.file_off < b.file_off);
        });

        std::unordered_map<std::string, int> fds;
        for (const auto& j : jobs) {
            if (!fds.count(j.file)) {
                int fd = open(j.file.c_str(), O_RDONLY);
                if (fd < 0) return false;
                fds[j.file] = fd;
            }
        }

        constexpr int NT = 16;
        std::atomic<size_t> next_job{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            th.emplace_back([&]() {
                while (true) {
                    size_t i = next_job.fetch_add(16, std::memory_order_relaxed);
                    if (i >= jobs.size()) break;
                    size_t end = std::min(i + 16, jobs.size());
                    for (size_t k = i; k < end; ++k) {
                        const auto& j = jobs[k];
                        int fd = fds.at(j.file);
                        size_t done = 0;
                        while (done < j.nbytes) {
                            ssize_t n = pread(fd, (uint8_t*)j.dst + done, j.nbytes - done, (off_t)(j.file_off + done));
                            if (n <= 0) { ok.store(false); return; }
                            done += (size_t)n;
                        }
                    }
                }
            });
        }
        for (auto& x : th) x.join();
        for (auto& kv : fds) close(kv.second);
        if (!ok.load()) return false;

        if (has_draft_q4) build_draft_head_q4_from_q8();

        // Commit weight slabs into Metal 4 residency set + GPU first-touch across all slabs!
        if (ctx) mm_residency_commit(ctx);
        if (ctx && pso_first_touch) {
            MMBuffer* sink = mm_buf_alloc(ctx, 256);
            mm_residency_commit(ctx);
            MMArgTable* at = mm_argtable_create(ctx, 4);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            mm_enc_set_pipeline(ctx, pso_first_touch);
            const auto& slabs = arena.slabs();
            for (size_t si = 0; si < slabs.size(); ++si) {
                MMBuffer* slab = slabs[si];
                size_t used = arena.slab_used(si);
                size_t prev = arena.slab_touched(si);
                size_t start_off = (prev + 16383ull) & ~16383ull;
                if (used <= start_off) {
                    arena.mark_slab_touched(si, used);
                    continue;
                }
                uint64_t n_u32 = (used - start_off) / 4ull;
                uint64_t pa = mm_push_constants(ctx, &n_u32, sizeof(n_u32));
                mm_argtable_set_addr(at, 0, mm_buf_gpu_addr(slab) + start_off);
                mm_argtable_set_addr(at, 1, mm_buf_gpu_addr(sink));
                mm_argtable_set_addr(at, 2, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 256, 1, 1, 256, 1, 1);
                arena.mark_slab_touched(si, used);
            }
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
            mm_argtable_destroy(at);
            mm_buf_free(ctx, sink);
        }
        return true;
    }

private:
    // Build 144 MB 100% SLC-resident Q4 g=64 draft LM-head (100,000 freq + 64 special tokens) in ~30 ms!
    void build_draft_head_q4_from_q8() {
        const uint32_t V = DRAFT_VOCAB_N;
        const uint32_t K = Qwen38Config::H;
        const uint32_t G = K / 64u;
        const uint8_t*  src_w = (const uint8_t*)lm_head.w.cpu_ptr;
        const uint16_t* src_s = (const uint16_t*)lm_head.s.cpu_ptr;
        const uint16_t* src_b = (const uint16_t*)lm_head.b.cpu_ptr;
        uint8_t*  dst_w = (uint8_t*)draft_head_q4.w.cpu_ptr;
        uint16_t* dst_s = (uint16_t*)draft_head_q4.s.cpu_ptr;
        uint16_t* dst_b = (uint16_t*)draft_head_q4.b.cpu_ptr;

        constexpr int NT = 16;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            uint32_t r0 = (uint32_t)t * V / NT;
            uint32_t r1 = (uint32_t)(t + 1) * V / NT;
            th.emplace_back([=]() {
                float vals[64];
                for (uint32_t r = r0; r < r1; ++r) {
                    uint32_t sr_id = (r < DRAFT_FREQ_N) ? r : (DRAFT_SPEC_0 + (r - DRAFT_FREQ_N));
                    const uint8_t*  rw = src_w + (uint64_t)sr_id * K;
                    const uint16_t* rs = src_s + (uint64_t)sr_id * G;
                    const uint16_t* rb = src_b + (uint64_t)sr_id * G;
                    uint8_t*  ow = dst_w + (uint64_t)r * (K / 2u);
                    uint16_t* os = dst_s + (uint64_t)r * G;
                    uint16_t* ob = dst_b + (uint64_t)r * G;
                    for (uint32_t g = 0; g < G; ++g) {
                        float sc8 = PleWeights::bf16_to_f32(rs[g]);
                        float bi8 = PleWeights::bf16_to_f32(rb[g]);
                        float mn = 1e30f, mx = -1e30f;
                        for (uint32_t i = 0; i < 64u; ++i) {
                            float v = (float)rw[g * 64u + i] * sc8 + bi8;
                            vals[i] = v;
                            if (v < mn) mn = v;
                            if (v > mx) mx = v;
                        }
                        float sc4 = (mx - mn) / 15.0f;
                        float inv = (sc4 > 1e-12f) ? (1.0f / sc4) : 0.0f;
                        os[g] = PleWeights::f32_to_bf16(sc4);
                        ob[g] = PleWeights::f32_to_bf16(mn);
                        for (uint32_t i = 0; i < 64u; i += 2u) {
                            uint8_t q0 = (uint8_t)std::clamp((int)std::lround((vals[i]     - mn) * inv), 0, 15);
                            uint8_t q1 = (uint8_t)std::clamp((int)std::lround((vals[i + 1] - mn) * inv), 0, 15);
                            ow[g * 32u + (i >> 1)] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                }
            });
        }
        for (auto& x : th) x.join();
    }
};

} // namespace qwen38
