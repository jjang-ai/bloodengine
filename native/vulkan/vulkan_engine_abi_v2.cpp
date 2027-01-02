/*
 * vulkan_engine_abi_v2.cpp — the be_engine_v2_* C ABI on top of the Vulkan dense model.
 *
 * Exports only what it does. The bridge looks symbols up by name, so SSD prefixes, expert streaming and
 * ring submission answer "unsupported" there.
 *
 * Licensed under the MIT License.
 */
#include "bloodengine_engine_abi.h"
#include "dense_model.h"
#include "qwen4_model.h"

#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

#if defined(_WIN32)
/* The shared header declares these without dllexport, and adding it here is an error for MSVC and a warning for
 * Clang. A DLL without any dllexport gets everything exported: by the linker with MinGW, by CMake with MSVC. */
#define BE_VK_EXPORT extern "C"
#else
#define BE_VK_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using bloodengine::vulkan::DenseModel;
using bloodengine::vulkan::Qwen4Model;

namespace {

struct Session {
    uint32_t slot = 0;
    std::vector<int32_t> tokens; /* tokens[i] is the row at position i in the chat memory */
    bool just_prefilled = false;
    uint64_t used = 0;
    std::vector<float> cached_logits; /* Qwen4: final prefill row, read without rewinding recurrent state */
};

using Clock = std::chrono::steady_clock;

} // namespace

struct be_engine_v2_s {
    std::mutex mu;
    std::unique_ptr<DenseModel> model;
    std::unique_ptr<Qwen4Model> qwen4;
    std::map<uint64_t, Session> sessions;
    uint64_t clock = 0;
    bool reuse_prefix = true;

    bool is_qwen4() const { return qwen4 != nullptr; }
    uint32_t vocab() const { return is_qwen4() ? qwen4->vocab() : model->vocab(); }
    uint32_t max_context() const { return is_qwen4() ? qwen4->max_context() : model->max_context(); }
    uint32_t max_slots() const { return is_qwen4() ? qwen4->max_slots() : model->max_slots(); }
    uint32_t max_rows() const { return is_qwen4() ? qwen4->max_rows() : model->max_rows(); }
    uint64_t kv_bytes() const { return is_qwen4() ? qwen4->kv_bytes() : model->kv_bytes(); }
    int32_t greedy_token(uint32_t row) const { return is_qwen4() ? qwen4->greedy_token(row) : model->greedy_token(row); }
    const float* logits(uint32_t row) const { return is_qwen4() ? qwen4->logits(row) : model->logits(row); }
    void reset_state() { if (qwen4) qwen4->reset_state(); }
};

namespace {

/* Turns every C++ failure into a status: nothing may be thrown across the C border. */
template <typename F>
int32_t guarded(const char* what, be_session_step_out_v2_t* out, F&& body) {
    int32_t rc = BE_ERR_DISPATCH_FAILED;
    try { rc = body(); }
    catch (const bloodengine::vulkan::Unavailable& e) { rc = BE_ERR_UNAVAILABLE; std::fprintf(stderr, "BloodEngine Vulkan: %s: %s\n", what, e.what()); }
    catch (const bloodengine::vulkan::OutOfMemory& e) { rc = BE_ERR_ALLOC_FAILED; std::fprintf(stderr, "BloodEngine Vulkan: %s: %s\n", what, e.what()); }
    catch (const std::bad_alloc&) { rc = BE_ERR_ALLOC_FAILED; std::fprintf(stderr, "BloodEngine Vulkan: %s: out of memory\n", what); }
    catch (const std::invalid_argument& e) { rc = BE_ERR_UNSUPPORTED; std::fprintf(stderr, "BloodEngine Vulkan: %s: %s\n", what, e.what()); }
    catch (const std::exception& e) { std::fprintf(stderr, "BloodEngine Vulkan: %s: %s\n", what, e.what()); }
    catch (...) { std::fprintf(stderr, "BloodEngine Vulkan: %s: unknown error\n", what); }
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
        if (n == 2) return resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pm{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &pm, sizeof(pm))) return pm.WorkingSetSize;
#endif
    return 0;
}

void fill_stats(be_session_step_out_v2_t* out, const be_engine_v2_s& e, Clock::time_point t0, uint32_t emitted, uint32_t hit, uint64_t ctx) {
    if (!out) return;
    out->emitted_count = emitted;
    out->prefix_hit_tokens = hit;
    out->ttft_or_step_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    out->phys_footprint_bytes = footprint();
    out->kv_bytes_resident = e.kv_bytes();
    out->total_tokens_in_ctx = ctx;
}

Session& open_session(be_engine_v2_s& e, uint64_t id) {
    auto it = e.sessions.find(id);
    if (it == e.sessions.end()) {
        std::vector<bool> taken(e.max_slots(), false);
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
        if (e.is_qwen4()) e.qwen4->reset_state();
    }
    it->second.used = ++e.clock;
    return it->second;
}

/* Feed tokens after what the chat holds. Only the last row's answer is kept. */
void feed(be_engine_v2_s& e, Session& s, const int32_t* tok, uint32_t n, bool want_logits) {
    if (e.is_qwen4()) {
        Qwen4Model& m = *e.qwen4;
        for (uint32_t done = 0; done < n;) {
            const uint32_t rows = std::min(m.prompt_rows(), n - done);
            const bool last = done + rows == n;
            m.step(tok + done, rows, last ? 1u : 0u, last && want_logits);
            s.tokens.insert(s.tokens.end(), tok + done, tok + done + rows);
            done += rows;
        }
        return;
    }
    DenseModel& m = *e.model;
    std::vector<uint32_t> pos(m.max_rows());
    for (uint32_t done = 0; done < n;) {
        const uint32_t rows = std::min(m.prompt_rows(), n - done);
        const uint32_t start = static_cast<uint32_t>(s.tokens.size());
        for (uint32_t i = 0; i < rows; ++i) pos[i] = start + i;
        const DenseModel::Group g{s.slot, 0, rows};
        const bool last = done + rows == n;
        m.step(tok + done, pos.data(), rows, &g, 1, last ? 1 : 0, last && want_logits);
        s.tokens.insert(s.tokens.end(), tok + done, tok + done + rows);
        done += rows;
    }
}

int32_t checked_token(const be_engine_v2_s& e, uint32_t row) {
    const int32_t t = e.greedy_token(row);
    if (t < 0 || static_cast<uint32_t>(t) >= e.vocab()) throw std::runtime_error("the model produced no valid number");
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

BE_VK_EXPORT uint32_t be_engine_v2_abi_version(void) { return BLOODENGINE_ABI_V2; }

BE_VK_EXPORT int32_t be_engine_v2_create_configured(uint32_t backend_kind, const be_runtime_config_v2_t* cfg, be_engine_v2_t** out_engine) {
    if (out_engine) *out_engine = nullptr;
    if (!out_engine || !cfg || cfg->abi_version != BLOODENGINE_ABI_V2 || backend_kind != BE_BACKEND_VULKAN) return BE_ERR_INVALID_ARG;
    const char* dir = reinterpret_cast<const char*>(static_cast<uintptr_t>(cfg->model_dir_ptr));
    if (!dir || !*dir) return BE_ERR_INVALID_ARG;
    // Vulkan only supports in-session prefix reuse; never silently accept SSD mode.
    switch (cfg->prefix_cache_mode) {
        case BE_PREFIX_CACHE_AUTO:
        case BE_PREFIX_CACHE_OFF:
        case BE_PREFIX_CACHE_RAM:
            break;
        case BE_PREFIX_CACHE_SSD:
            std::fprintf(stderr, "BloodEngine Vulkan: saving prompts on an SSD isn't supported yet, use --prefix-cache auto, ram or off\n");
            return BE_ERR_UNSUPPORTED;
        default:
            return BE_ERR_INVALID_ARG;
    }
    return guarded("can't load the model", nullptr, [&] {
        const char* draft = reinterpret_cast<const char*>(static_cast<uintptr_t>(cfg->draft_dir_ptr));
        if (draft && *draft) std::fprintf(stderr, "BloodEngine Vulkan: draft models aren't supported yet, running without one\n");
        auto e = std::make_unique<be_engine_v2_s>();
        if (bloodengine::vulkan::is_qwen4_model_dir(dir)) {
            e->qwen4 = std::make_unique<Qwen4Model>(dir, cfg->max_context);
            e->reuse_prefix = false;
        } else {
            e->model = std::make_unique<DenseModel>(dir, cfg->max_context, cfg->max_batch);
            e->reuse_prefix = cfg->prefix_cache_mode != BE_PREFIX_CACHE_OFF;
        }
        *out_engine = e.release();
        return BE_OK;
    });
}

BE_VK_EXPORT int32_t be_engine_v2_create(uint32_t backend_kind, const char* model_dir, uint32_t max_context, uint32_t max_batch, be_engine_v2_t** out_engine) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = max_context;
    cfg.max_batch = max_batch;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    return be_engine_v2_create_configured(backend_kind, &cfg, out_engine);
}

BE_VK_EXPORT void be_engine_v2_destroy(be_engine_v2_t* engine) { delete engine; }

/* What the engine really has room for, so that a server doesn't admit more chats or longer ones. */
BE_VK_EXPORT uint32_t be_engine_v2_batch_slots(be_engine_v2_t* engine) { return engine ? engine->max_slots() : 0u; }

BE_VK_EXPORT uint32_t be_engine_v2_context_tokens(be_engine_v2_t* engine) { return engine ? engine->max_context() : 0u; }

BE_VK_EXPORT int32_t be_engine_v2_prefill_ids(be_engine_v2_t* engine, uint64_t session_id, const int32_t* prompt_ids, uint32_t prompt_len,
                                              int32_t* out_first_token, be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_first_token) *out_first_token = -1;
    return guarded("prompt", out_stats, [&]() -> int32_t {
        if (!engine || !prompt_ids || prompt_len == 0 || !out_first_token) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        if (prompt_len > engine->max_context()) return BE_ERR_INVALID_ARG;
        for (uint32_t i = 0; i < prompt_len; ++i) {
            if (prompt_ids[i] < 0 || static_cast<uint32_t>(prompt_ids[i]) >= engine->vocab()) return BE_ERR_INVALID_ARG;
        }
        Session& s = open_session(*engine, sid_of(session_id));
        if (engine->is_qwen4()) {
            /* Recurrent state can't be reused from a prefix, so every prompt starts from zero. */
            s.tokens.clear();
            s.just_prefilled = false;
            s.cached_logits.clear();
            engine->qwen4->reset_state();
            feed(*engine, s, prompt_ids, prompt_len, true);
            const Qwen4Model& m = *engine->qwen4;
            s.cached_logits.assign(m.logits(0), m.logits(0) + m.vocab());
            *out_first_token = checked_token(*engine, 0);
            s.just_prefilled = true;
            fill_stats(out_stats, *engine, t0, 1, 0, s.tokens.size());
            return BE_OK;
        }
        /* Keep the rows that already match, but always run the last token: its answer is the reply. */
        uint32_t hit = 0;
        while (engine->reuse_prefix && hit < prompt_len - 1 && hit < s.tokens.size() && s.tokens[hit] == prompt_ids[hit]) ++hit;
        s.tokens.resize(hit);
        s.just_prefilled = false;
        feed(*engine, s, prompt_ids + hit, prompt_len - hit, false);
        *out_first_token = checked_token(*engine, 0);
        s.just_prefilled = true;
        fill_stats(out_stats, *engine, t0, 1, hit, s.tokens.size());
        return BE_OK;
    });
}

BE_VK_EXPORT int32_t be_engine_v2_decode_next(be_engine_v2_t* engine, uint64_t session_id, int32_t last_token, float temperature, float top_p,
                                              uint32_t top_k, uint64_t rng_seed, int32_t* out_tokens, uint32_t max_out_tokens,
                                              be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    return guarded("decode", out_stats, [&]() -> int32_t {
        if (!engine || !out_tokens || max_out_tokens == 0 || last_token < 0) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        auto it = engine->sessions.find(sid_of(session_id));
        if (it == engine->sessions.end() || last_token < 0 || static_cast<uint32_t>(last_token) >= engine->vocab() ||
            it->second.tokens.size() >= engine->max_context()) return BE_ERR_INVALID_ARG;
        Session& s = it->second;
        s.used = ++engine->clock;
        s.just_prefilled = false;
        const bool greedy = !(std::isfinite(temperature) && temperature > 0.0f) || top_k == 1;
        feed(*engine, s, &last_token, 1, !greedy);
        out_tokens[0] = greedy ? checked_token(*engine, 0) : sample(engine->logits(0), engine->vocab(), temperature, top_p, top_k, rng_seed + s.tokens.size());
        fill_stats(out_stats, *engine, t0, 1, 0, s.tokens.size());
        return BE_OK;
    });
}

BE_VK_EXPORT int32_t be_engine_v2_eval_logits(be_engine_v2_t* engine, uint64_t session_id, int32_t token_id, float* out_logits_f32,
                                              uint32_t vocab_cap, uint32_t* out_vocab_len, be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_vocab_len) *out_vocab_len = 0;
    return guarded("logits", out_stats, [&]() -> int32_t {
        if (!engine || !out_logits_f32 || vocab_cap == 0 || !out_vocab_len || token_id < 0) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        if (static_cast<uint32_t>(token_id) >= engine->vocab()) return BE_ERR_INVALID_ARG;
        Session& s = open_session(*engine, sid_of(session_id));
        if (engine->is_qwen4()) {
            const Qwen4Model& m = *engine->qwen4;
            /* Straight after a prompt, its own last token asks for that row's logits again: the cached row
             * answers without popping or re-running a token, which would move the recurrent state. */
            if (s.just_prefilled && !s.tokens.empty() && s.tokens.back() == token_id && s.cached_logits.size() == m.vocab()) {
                s.just_prefilled = false;
                const uint32_t n = std::min(vocab_cap, m.vocab());
                std::memcpy(out_logits_f32, s.cached_logits.data(), static_cast<size_t>(n) * 4);
                *out_vocab_len = n;
                fill_stats(out_stats, *engine, t0, 0, 0, s.tokens.size());
                return BE_OK;
            }
            s.just_prefilled = false;
            if (s.tokens.size() >= m.max_context()) return BE_ERR_INVALID_ARG;
            feed(*engine, s, &token_id, 1, true);
            const uint32_t n = std::min(vocab_cap, m.vocab());
            std::memcpy(out_logits_f32, m.logits(0), static_cast<size_t>(n) * 4);
            *out_vocab_len = n;
            fill_stats(out_stats, *engine, t0, 0, 0, s.tokens.size());
            return BE_OK;
        }
        /* Straight after a prompt, its own last token asks for that row's logits again, not for a new row. */
        if (s.just_prefilled && !s.tokens.empty() && s.tokens.back() == token_id) s.tokens.pop_back();
        s.just_prefilled = false;
        if (s.tokens.size() >= engine->max_context()) return BE_ERR_INVALID_ARG;
        feed(*engine, s, &token_id, 1, true);
        const uint32_t n = std::min(vocab_cap, engine->vocab());
        std::memcpy(out_logits_f32, engine->logits(0), static_cast<size_t>(n) * 4);
        *out_vocab_len = n;
        fill_stats(out_stats, *engine, t0, 0, 0, s.tokens.size());
        return BE_OK;
    });
}

BE_VK_EXPORT int32_t be_engine_v2_decode_batch_v2(be_engine_v2_t* engine, uint32_t slot_count, const uint64_t* session_ids, const int32_t* last_tokens,
                                                  int32_t* out_tokens, be_session_step_out_v2_t* out_stats) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    return guarded("batch", out_stats, [&]() -> int32_t {
        if (!engine || slot_count == 0 || slot_count > 64 || !session_ids || !last_tokens || !out_tokens) return BE_ERR_INVALID_ARG;
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lock(engine->mu);
        if (slot_count > engine->max_slots()) return BE_ERR_UNSUPPORTED;
        if (engine->is_qwen4()) {
            Qwen4Model& m = *engine->qwen4;
            auto it = engine->sessions.find(sid_of(session_ids[0]));
            if (it == engine->sessions.end() || last_tokens[0] < 0 || static_cast<uint32_t>(last_tokens[0]) >= m.vocab() ||
                it->second.tokens.size() >= m.max_context()) return BE_ERR_INVALID_ARG;
            Session& s = it->second;
            m.step(&last_tokens[0], 1, 1, false);
            s.tokens.push_back(last_tokens[0]);
            s.just_prefilled = false;
            s.used = ++engine->clock;
            out_tokens[0] = checked_token(*engine, 0);
            fill_stats(out_stats, *engine, t0, 1, 0, s.tokens.size());
            return BE_OK;
        }
        DenseModel& m = *engine->model;
        std::vector<Session*> s(slot_count);
        std::vector<uint32_t> pos(slot_count);
        std::vector<DenseModel::Group> g(slot_count);
        for (uint32_t i = 0; i < slot_count; ++i) {
            auto it = engine->sessions.find(sid_of(session_ids[i]));
            if (it == engine->sessions.end() || last_tokens[i] < 0 || static_cast<uint32_t>(last_tokens[i]) >= m.vocab() ||
                it->second.tokens.size() >= m.max_context()) return BE_ERR_INVALID_ARG;
            s[i] = &it->second;
            for (uint32_t j = 0; j < i; ++j) if (s[j] == s[i]) return BE_ERR_INVALID_ARG;
            pos[i] = static_cast<uint32_t>(s[i]->tokens.size());
            g[i] = {s[i]->slot, i, 1};
        }
        m.step(last_tokens, pos.data(), slot_count, g.data(), slot_count, slot_count, false);
        uint64_t ctx = 0;
        for (uint32_t i = 0; i < slot_count; ++i) {
            s[i]->tokens.push_back(last_tokens[i]);
            s[i]->just_prefilled = false;
            s[i]->used = ++engine->clock;
            ctx += s[i]->tokens.size();
        }
        for (uint32_t i = 0; i < slot_count; ++i) out_tokens[i] = checked_token(*engine, i);
        fill_stats(out_stats, *engine, t0, slot_count, 0, ctx);
        return BE_OK;
    });
}

BE_VK_EXPORT int32_t be_engine_v2_reset_session(be_engine_v2_t* engine, uint64_t session_id) {
    if (!engine) return BE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (session_id == 0) {
        engine->sessions.clear();
        if (engine->qwen4) engine->qwen4->reset_state();
        return BE_OK;
    }
    const size_t removed = engine->sessions.erase(session_id);
    if (removed > 0 && engine->qwen4) engine->qwen4->reset_state();
    return BE_OK;
}

BE_VK_EXPORT uint64_t be_process_phys_footprint_bytes(void) { return footprint(); }
