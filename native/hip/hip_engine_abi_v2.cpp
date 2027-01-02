/*
 * hip_engine_abi_v2.cpp — the be_engine_v2_* C ABI on top of the HIP (AMD ROCm) dense model.
 *
 * Session handling follows the Vulkan engine: one KV slot per chat, least recently used chat evicted
 * when every slot is taken, in-session prompt prefix reuse, greedy or seeded top-k/top-p sampling.
 * Exports only what it does; the bridge looks symbols up by name and falls back for the rest.
 *
 * Build modes:
 *   BE_HIP_HAS_GPU=1            the model is hip_dense_model.hip (linked from hipcc objects).
 *   BE_HIP_HAS_GPU=0            CPU-only build: creating an engine reports BE_ERR_UNSUPPORTED.
 *   BE_HIP_CONFIG_TEST_DOUBLE   the test provides DenseModel (CPU fake); no GPU is touched.
 *
 * Licensed under the MIT License.
 */
#include "bloodengine_engine_abi.h"
#include "hip_dense_model.h"
#if BE_HIP_HAS_GPU && !defined(BE_HIP_CONFIG_TEST_DOUBLE)
#include "gguf_split_reader.h"
#include "hip_qwen4_model.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

#ifndef BE_HIP_HAS_GPU
#define BE_HIP_HAS_GPU 0
#endif

#define BE_HIP_EXPORT extern "C" __attribute__((visibility("default")))

using bloodengine::hip::DenseModel;
using bloodengine::hip::HipModel;

#if !BE_HIP_HAS_GPU && !defined(BE_HIP_CONFIG_TEST_DOUBLE)
/* CPU-only library: the ABI and its argument checks work, the model never loads. */
namespace bloodengine::hip {
struct DenseModel::Impl {};
DenseModel::DenseModel(const std::string&, uint32_t, uint32_t) {
    throw std::invalid_argument("this library was built without HIP GPU support (BE_HIP_BUILD_GPU=OFF or hipcc missing)");
}
DenseModel::~DenseModel() = default;
uint32_t DenseModel::vocab() const { return 0; }
uint32_t DenseModel::max_context() const { return 0; }
uint32_t DenseModel::max_slots() const { return 0; }
uint64_t DenseModel::kv_bytes() const { return 0; }
int32_t DenseModel::step(uint32_t, int32_t, uint32_t, bool, float*) { throw std::logic_error("no HIP model"); }
} // namespace bloodengine::hip
#endif

namespace {

struct Session {
    uint32_t slot = 0;
    std::vector<int32_t> tokens; /* tokens[i] is the row at position i in the chat memory */
    bool just_prefilled = false;
    bool has_cached_logits = false;
    std::vector<float> cached_logits;
    uint64_t used = 0;
};

using Clock = std::chrono::steady_clock;

} // namespace

struct be_engine_v2_s {
    std::mutex mu;
    std::unique_ptr<HipModel> model;
    std::map<uint64_t, Session> sessions;
    std::vector<float> logits; /* host copy of the last row's logits, when asked for */
    int32_t last_greedy = -1;  /* greedy answer of the last row fed */
    uint64_t clock = 0;
    bool reuse_prefix = true;
};

namespace {

/* Turns every C++ failure into a status: nothing may be thrown across the C border. */
template <typename F>
int32_t guarded(const char* what, be_session_step_out_v2_t* out, F&& body) {
    int32_t rc = BE_ERR_DISPATCH_FAILED;
    try { rc = body(); }
    catch (const bloodengine::hip::Unavailable& e) { rc = BE_ERR_UNAVAILABLE; std::fprintf(stderr, "BloodEngine HIP: %s: %s\n", what, e.what()); }
    catch (const bloodengine::hip::OutOfMemory& e) { rc = BE_ERR_ALLOC_FAILED; std::fprintf(stderr, "BloodEngine HIP: %s: %s\n", what, e.what()); }
    catch (const std::bad_alloc&) { rc = BE_ERR_ALLOC_FAILED; std::fprintf(stderr, "BloodEngine HIP: %s: out of memory\n", what); }
    catch (const std::invalid_argument& e) { rc = BE_ERR_UNSUPPORTED; std::fprintf(stderr, "BloodEngine HIP: %s: %s\n", what, e.what()); }
    catch (const std::exception& e) { std::fprintf(stderr, "BloodEngine HIP: %s: %s\n", what, e.what()); }
    catch (...) { std::fprintf(stderr, "BloodEngine HIP: %s: unknown error\n", what); }
    if (out) out->status_code = rc;
    return rc;
}

uint64_t sid_of(uint64_t id) { return id ? id : 1; }

uint64_t footprint() {
#if defined(__linux__)
    unsigned long long total = 0, resident = 0;
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
        const int n = std::fscanf(f, "%llu %llu", &total, &resident);
        std::fclose(f);
        if (n == 2) {
            const long page = sysconf(_SC_PAGESIZE);
            if (page > 0) return static_cast<uint64_t>(resident) * static_cast<uint64_t>(page);
        }
    }
#endif
    return 0;
}

void fill_stats(be_session_step_out_v2_t* out, const be_engine_v2_s& e, Clock::time_point t0, uint32_t emitted, uint32_t hit, uint64_t ctx) {
    if (!out) return;
    out->emitted_count = emitted;
    out->prefix_hit_tokens = hit;
    out->ttft_or_step_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    out->phys_footprint_bytes = footprint();
    out->kv_bytes_resident = e.model->kv_bytes();
    out->total_tokens_in_ctx = ctx;
}

Session& open_session(be_engine_v2_s& e, uint64_t id) {
    auto it = e.sessions.find(id);
    if (it == e.sessions.end()) {
        std::vector<bool> taken(e.model->max_slots(), false);
        for (auto& s : e.sessions) taken[s.second.slot] = true;
        uint32_t slot = 0;
        while (slot < taken.size() && taken[slot]) ++slot;
        if (slot == taken.size()) { /* full: the chat that waited longest makes room */
            auto old = e.sessions.begin();
            for (auto s = e.sessions.begin(); s != e.sessions.end(); ++s) if (s->second.used < old->second.used) old = s;
            slot = old->second.slot;
            e.sessions.erase(old);
        }
        it = e.sessions.emplace(id, Session{}).first;
        it->second.slot = slot;
    }
    it->second.used = ++e.clock;
    return it->second;
}

/* Feed tokens after what the chat holds, one row per step. Only the last row's answer is kept:
 * its greedy token always, its logits on the host when want_logits. */
void feed(be_engine_v2_s& e, Session& s, const int32_t* tok, uint32_t n, bool want_logits) {
    HipModel& m = *e.model;
    e.last_greedy = -1;
    try {
        for (uint32_t i = 0; i < n; ++i) {
            const bool last = i + 1 == n;
            const uint32_t pos = static_cast<uint32_t>(s.tokens.size());
            const int32_t t = m.step(s.slot, tok[i], pos, last, last && want_logits ? e.logits.data() : nullptr);
            s.tokens.push_back(tok[i]);
            if (last) e.last_greedy = t;
        }
    } catch (...) {
        if (!m.supports_prefix_truncate()) {
            s.tokens.clear();
            s.just_prefilled = false;
            s.has_cached_logits = false;
        }
        throw;
    }
}

std::unique_ptr<HipModel> open_hip_model(const char* dir, uint32_t max_context, uint32_t max_batch) {
#if BE_HIP_HAS_GPU && !defined(BE_HIP_CONFIG_TEST_DOUBLE)
    bool is_qwen4 = false;
    try {
        bloodengine::hip::GgufSplitFile probe = bloodengine::hip::GgufSplitFile::open(dir);
        bloodengine::hip::Qwen4ModelConfig qcfg;
        is_qwen4 = probe.parse_qwen4_config(qcfg);
    } catch (const std::exception&) {
        is_qwen4 = false;
    }
    if (is_qwen4) return std::make_unique<bloodengine::hip::Qwen4Model>(dir, max_context, max_batch);
#endif
    return std::make_unique<DenseModel>(dir, max_context, max_batch);
}

int32_t checked_token(const be_engine_v2_s& e) {
    const int32_t t = e.last_greedy;
    if (t < 0 || static_cast<uint32_t>(t) >= e.model->vocab()) throw std::runtime_error("the model produced no valid number");
    return t;
}

double unit(uint64_t seed) { /* splitmix64: neighbouring seeds give unrelated numbers */
    uint64_t x = seed + 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return static_cast<double>((x ^ (x >> 31)) >> 11) * 0x1p-53;
}

int32_t sample(const float* l, uint32_t V, float temp, float top_p, uint32_t top_k, uint64_t seed) {
    std::vector<std::pair<float, int32_t>> c;
    c.reserve(V);
    for (uint32_t i = 0; i < V; ++i) if (std::isfinite(l[i])) c.emplace_back(l[i], static_cast<int32_t>(i));
    if (c.empty()) throw std::runtime_error("the model produced no valid number");
    const auto better = [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    if (top_k > 0 && top_k < c.size()) {
        std::nth_element(c.begin(), c.begin() + top_k, c.end(), better);
        c.resize(top_k);
    }
    std::sort(c.begin(), c.end(), better);
    std::vector<double> w(c.size());
    double sum = 0.0;
    for (size_t i = 0; i < c.size(); ++i) sum += w[i] = std::exp((static_cast<double>(c[i].first) - c[0].first) / temp);
    size_t keep = c.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double acc = 0.0;
        for (keep = 0; keep < c.size() && acc < top_p * sum;) acc += w[keep++];
        sum = acc;
    }
    double at = unit(seed) * sum;
    for (size_t i = 0; i < keep; ++i) { at -= w[i]; if (at < 0.0) return c[i].second; }
    return c[keep - 1].second;
}

} // namespace

BE_HIP_EXPORT uint32_t be_engine_v2_abi_version(void) { return BLOODENGINE_ABI_V2; }

BE_HIP_EXPORT int32_t be_engine_v2_create_configured(uint32_t backend_kind, const be_runtime_config_v2_t* cfg,
                                                     be_engine_v2_t** out_engine) {
    if (out_engine) *out_engine = nullptr;
    if (!out_engine || !cfg || cfg->abi_version != BLOODENGINE_ABI_V2 || backend_kind != BE_BACKEND_HIP) return BE_ERR_INVALID_ARG;
    const char* dir = reinterpret_cast<const char*>(static_cast<uintptr_t>(cfg->model_dir_ptr));
    if (!dir || !dir[0]) return BE_ERR_INVALID_ARG;
    // HIP only supports in-session prefix reuse; never silently accept SSD mode.
    switch (cfg->prefix_cache_mode) {
    case BE_PREFIX_CACHE_AUTO:
    case BE_PREFIX_CACHE_OFF:
    case BE_PREFIX_CACHE_RAM:
        break;
    case BE_PREFIX_CACHE_SSD:
        std::fprintf(stderr, "BloodEngine HIP: SSD prefix cache is not supported, use --prefix-cache auto, ram or off\n");
        return BE_ERR_UNSUPPORTED;
    default:
        return BE_ERR_INVALID_ARG;
    }
    return guarded("can't load the model", nullptr, [&] {
        const char* draft = reinterpret_cast<const char*>(static_cast<uintptr_t>(cfg->draft_dir_ptr));
        if (draft && *draft) std::fprintf(stderr, "BloodEngine HIP: draft models aren't supported yet, running without one\n");
        auto e = std::make_unique<be_engine_v2_s>();
        e->model = open_hip_model(dir, cfg->max_context, cfg->max_batch);
        e->logits.resize(e->model->vocab());
        e->reuse_prefix = cfg->prefix_cache_mode != BE_PREFIX_CACHE_OFF;
        *out_engine = e.release();
        return BE_OK;
    });
}

BE_HIP_EXPORT int32_t be_engine_v2_create(uint32_t backend_kind, const char* model_dir, uint32_t max_context,
                                          uint32_t max_batch, be_engine_v2_t** out_engine) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = max_context;
    cfg.max_batch = max_batch;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    return be_engine_v2_create_configured(backend_kind, &cfg, out_engine);
}

BE_HIP_EXPORT void be_engine_v2_destroy(be_engine_v2_t* engine) { delete engine; }

/* What the engine really has room for, so that a server doesn't admit more chats or longer ones. */
BE_HIP_EXPORT uint32_t be_engine_v2_batch_slots(be_engine_v2_t* engine) { return engine ? engine->model->max_slots() : 0u; }

BE_HIP_EXPORT uint32_t be_engine_v2_context_tokens(be_engine_v2_t* engine) { return engine ? engine->model->max_context() : 0u; }

BE_HIP_EXPORT int32_t be_engine_v2_prefill_ids(be_engine_v2_t* engine, uint64_t session_id, const int32_t* prompt_ids,
                                               uint32_t prompt_len, int32_t* out_first_token,
                                               be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_first_token) *out_first_token = -1;
    return guarded("prompt", out_stats, [&]() -> int32_t {
        if (!engine || !prompt_ids || prompt_len == 0 || !out_first_token) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        if (prompt_len > engine->model->max_context()) return BE_ERR_INVALID_ARG;
        for (uint32_t i = 0; i < prompt_len; ++i) {
            if (prompt_ids[i] < 0 || static_cast<uint32_t>(prompt_ids[i]) >= engine->model->vocab()) return BE_ERR_INVALID_ARG;
        }
        Session& s = open_session(*engine, sid_of(session_id));
        /* Keep the rows that already match, but always run the last token: its answer is the reply.
         * Recurrent models (GDN/PLE) cannot rewind state to an earlier prefix, so only strict
         * forward continuations reuse state; otherwise reset from pos 0. */
        uint32_t hit = 0;
        if (engine->model->supports_prefix_truncate()) {
            while (engine->reuse_prefix && hit < prompt_len - 1 && hit < s.tokens.size() && s.tokens[hit] == prompt_ids[hit]) ++hit;
        } else if (engine->reuse_prefix && !s.tokens.empty() && s.tokens.size() < prompt_len &&
                   std::equal(s.tokens.begin(), s.tokens.end(), prompt_ids)) {
            hit = static_cast<uint32_t>(s.tokens.size());
        }
        s.tokens.resize(hit);
        s.just_prefilled = false;
        s.has_cached_logits = false;
        const bool cache_prefill_logits = !engine->model->supports_prefix_truncate();
        feed(*engine, s, prompt_ids + hit, prompt_len - hit, cache_prefill_logits);
        *out_first_token = checked_token(*engine);
        if (cache_prefill_logits) {
            s.cached_logits = engine->logits;
            s.has_cached_logits = true;
        }
        s.just_prefilled = true;
        fill_stats(out_stats, *engine, t0, 1, hit, s.tokens.size());
        return BE_OK;
    });
}

BE_HIP_EXPORT int32_t be_engine_v2_decode_next(be_engine_v2_t* engine, uint64_t session_id, int32_t last_token,
                                               float temperature, float top_p, uint32_t top_k, uint64_t rng_seed,
                                               int32_t* out_tokens, uint32_t max_out_tokens,
                                               be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    return guarded("decode", out_stats, [&]() -> int32_t {
        if (!engine || !out_tokens || max_out_tokens == 0 || last_token < 0) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        HipModel& m = *engine->model;
        auto it = engine->sessions.find(sid_of(session_id));
        if (it == engine->sessions.end() || static_cast<uint32_t>(last_token) >= m.vocab() || it->second.tokens.size() >= m.max_context()) return BE_ERR_INVALID_ARG;
        Session& s = it->second;
        s.used = ++engine->clock;
        s.just_prefilled = false;
        s.has_cached_logits = false;
        const bool greedy = !(std::isfinite(temperature) && temperature > 0.0f) || top_k == 1;
        feed(*engine, s, &last_token, 1, !greedy);
        out_tokens[0] = greedy ? checked_token(*engine)
                               : sample(engine->logits.data(), m.vocab(), temperature, top_p, top_k, rng_seed + s.tokens.size());
        fill_stats(out_stats, *engine, t0, 1, 0, s.tokens.size());
        return BE_OK;
    });
}

BE_HIP_EXPORT int32_t be_engine_v2_eval_logits(be_engine_v2_t* engine, uint64_t session_id, int32_t token_id,
                                               float* out_logits_f32, uint32_t vocab_cap, uint32_t* out_vocab_len,
                                               be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_vocab_len) *out_vocab_len = 0;
    return guarded("logits", out_stats, [&]() -> int32_t {
        if (!engine || !out_logits_f32 || vocab_cap == 0 || !out_vocab_len || token_id < 0) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        HipModel& m = *engine->model;
        if (static_cast<uint32_t>(token_id) >= m.vocab()) return BE_ERR_INVALID_ARG;
        Session& s = open_session(*engine, sid_of(session_id));
        /* Straight after a prompt, its own last token asks for that row's logits again, not for a new row. */
        if (s.just_prefilled && !s.tokens.empty() && s.tokens.back() == token_id) {
            if (!m.supports_prefix_truncate() && s.has_cached_logits) {
                s.just_prefilled = false;
                s.has_cached_logits = false;
                const uint32_t n = std::min(vocab_cap, m.vocab());
                std::memcpy(out_logits_f32, s.cached_logits.data(), static_cast<size_t>(n) * 4);
                *out_vocab_len = n;
                fill_stats(out_stats, *engine, t0, 0, 0, s.tokens.size());
                return BE_OK;
            }
            s.tokens.pop_back();
        } else if (s.tokens.size() >= m.max_context()) {
            return BE_ERR_INVALID_ARG;
        }
        s.just_prefilled = false;
        s.has_cached_logits = false;
        if (s.tokens.size() >= m.max_context()) return BE_ERR_INVALID_ARG;
        feed(*engine, s, &token_id, 1, true);
        const uint32_t n = std::min(vocab_cap, m.vocab());
        std::memcpy(out_logits_f32, engine->logits.data(), static_cast<size_t>(n) * 4);
        *out_vocab_len = n;
        fill_stats(out_stats, *engine, t0, 0, 0, s.tokens.size());
        return BE_OK;
    });
}

BE_HIP_EXPORT int32_t be_engine_v2_reset_session(be_engine_v2_t* engine, uint64_t session_id) {
    if (!engine) return BE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (session_id == 0) engine->sessions.clear();
    else engine->sessions.erase(session_id);
    return BE_OK;
}

BE_HIP_EXPORT uint64_t be_process_phys_footprint_bytes(void) { return footprint(); }
