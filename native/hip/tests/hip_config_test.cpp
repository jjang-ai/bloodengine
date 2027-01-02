/*
 * hip_config_test.cpp — ABI preflight and session logic for the HIP backend; no GPU and no ROCm needed.
 *
 * Built with BE_HIP_CONFIG_TEST_DOUBLE: this file supplies a CPU fake of bloodengine::hip::DenseModel, so
 * the real hip_engine_abi_v2.cpp is exercised end to end (config checks, error mapping, slots, LRU eviction,
 * prefix reuse, just-prefilled logits, greedy and seeded sampling, context limits).
 *
 * Licensed under the MIT License.
 */
#include "bloodengine_engine_abi.h"
#include "hip_dense_model.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <new>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

namespace {

constexpr uint32_t kVocab = 16;
uint64_t g_steps = 0;

/* Logits of the fake depend on the whole token history, so a wrong position or a stale row shows. */
std::vector<float> fake_logits(const std::vector<int32_t>& history) {
    uint64_t h = 1469598103934665603ull;
    for (int32_t t : history) h = (h ^ static_cast<uint64_t>(t + 1)) * 1099511628211ull;
    std::vector<float> l(kVocab);
    for (uint32_t v = 0; v < kVocab; ++v) {
        const uint64_t x = (h ^ (v * 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull;
        l[v] = static_cast<float>((x >> 40) % 1000) / 100.0f;
    }
    return l;
}

int32_t argmax(const std::vector<float>& l) {
    int32_t best = 0;
    for (uint32_t v = 1; v < l.size(); ++v) if (l[v] > l[best]) best = static_cast<int32_t>(v);
    return best;
}

} // namespace

namespace bloodengine::hip {

struct DenseModel::Impl {
    uint32_t ctx = 0, slots = 0;
    std::vector<std::vector<int32_t>> rows; /* rows[slot][pos], -1 = never written */
};

DenseModel::DenseModel(const std::string& path, uint32_t max_context, uint32_t max_batch) : impl_(std::make_unique<Impl>()) {
    if (path == "fake:unavailable") throw Unavailable("no device");
    if (path == "fake:oom") throw OutOfMemory("no memory");
    if (path == "fake:badalloc") throw std::bad_alloc();
    if (path == "fake:crash") throw std::runtime_error("driver fault");
    if (path != "fake") throw std::invalid_argument("not a GGUF file: " + path);
    impl_->ctx = max_context ? max_context : 8;
    impl_->slots = max_batch ? max_batch : 1;
    impl_->rows.assign(impl_->slots, std::vector<int32_t>(impl_->ctx, -1));
}
DenseModel::~DenseModel() = default;
uint32_t DenseModel::vocab() const { return kVocab; }
uint32_t DenseModel::max_context() const { return impl_->ctx; }
uint32_t DenseModel::max_slots() const { return impl_->slots; }
uint64_t DenseModel::kv_bytes() const { return 4096; }

int32_t DenseModel::step(uint32_t slot, int32_t token, uint32_t pos, bool want_logits, float* out) {
    if (slot >= impl_->slots || pos >= impl_->ctx || token < 0 || static_cast<uint32_t>(token) >= kVocab) {
        throw std::invalid_argument("step out of range");
    }
    std::vector<int32_t>& r = impl_->rows[slot];
    for (uint32_t i = 0; i < pos; ++i) if (r[i] < 0) throw std::logic_error("step after an unwritten row");
    r[pos] = token;
    std::fill(r.begin() + pos + 1, r.end(), -1);
    ++g_steps;
    if (!want_logits) return 0;
    const std::vector<float> l = fake_logits(std::vector<int32_t>(r.begin(), r.begin() + pos + 1));
    if (out) std::copy(l.begin(), l.end(), out);
    return argmax(l);
}

} // namespace bloodengine::hip

static be_runtime_config_v2_t make_cfg(const char* dir, uint32_t mode) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 32;
    cfg.max_batch = 1;
    cfg.prefix_cache_mode = mode;
    cfg.model_dir_ptr = reinterpret_cast<uintptr_t>(dir);
    return cfg;
}

static int32_t run(uint32_t kind, const be_runtime_config_v2_t* cfg, bool* cleared) {
    be_engine_v2_t* e = reinterpret_cast<be_engine_v2_t*>(static_cast<uintptr_t>(0x1));
    const int32_t rc = be_engine_v2_create_configured(kind, cfg, &e);
    *cleared = (e == nullptr);
    return rc;
}

static void test_preflight() {
    CHECK(be_engine_v2_abi_version() == BLOODENGINE_ABI_V2);
    const char model[] = "no-model-path-needed";
    bool cleared = false;

    be_runtime_config_v2_t ok = make_cfg(model, BE_PREFIX_CACHE_AUTO);
    CHECK(be_engine_v2_create_configured(BE_BACKEND_HIP, &ok, nullptr) == BE_ERR_INVALID_ARG);
    CHECK(run(BE_BACKEND_VULKAN, &ok, &cleared) == BE_ERR_INVALID_ARG && cleared);
    be_runtime_config_v2_t bad = ok;
    bad.abi_version = 1;
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);
    CHECK(run(BE_BACKEND_HIP, nullptr, &cleared) == BE_ERR_INVALID_ARG && cleared);
    bad = make_cfg(nullptr, BE_PREFIX_CACHE_AUTO);
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);
    bad = make_cfg("", BE_PREFIX_CACHE_AUTO);
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);

    const uint32_t bad_modes[] = {999u, UINT32_MAX};
    for (uint32_t m : bad_modes) {
        bad = make_cfg(model, m);
        CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);
    }
    bad = make_cfg(model, BE_PREFIX_CACHE_SSD);
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_UNSUPPORTED && cleared);

    /* Well-formed configs reach the model; an unreadable model file is "unsupported". */
    const uint32_t good_modes[] = {BE_PREFIX_CACHE_AUTO, BE_PREFIX_CACHE_OFF, BE_PREFIX_CACHE_RAM};
    for (uint32_t m : good_modes) {
        be_runtime_config_v2_t c = make_cfg(model, m);
        CHECK(run(BE_BACKEND_HIP, &c, &cleared) == BE_ERR_UNSUPPORTED && cleared);
    }
    be_engine_v2_t* e = reinterpret_cast<be_engine_v2_t*>(static_cast<uintptr_t>(0x1));
    CHECK(be_engine_v2_create(BE_BACKEND_HIP, model, 32, 1, &e) == BE_ERR_UNSUPPORTED && e == nullptr);

    /* Error mapping across the C border. */
    const struct { const char* path; int32_t rc; } errors[] = {
        {"fake:unavailable", BE_ERR_UNAVAILABLE}, {"fake:oom", BE_ERR_ALLOC_FAILED},
        {"fake:badalloc", BE_ERR_ALLOC_FAILED}, {"fake:crash", BE_ERR_DISPATCH_FAILED}};
    for (const auto& err : errors) {
        be_runtime_config_v2_t c = make_cfg(err.path, BE_PREFIX_CACHE_AUTO);
        CHECK(run(BE_BACKEND_HIP, &c, &cleared) == err.rc && cleared);
    }

    be_engine_v2_destroy(nullptr);
    CHECK(be_engine_v2_batch_slots(nullptr) == 0);
    CHECK(be_engine_v2_context_tokens(nullptr) == 0);
    CHECK(be_engine_v2_reset_session(nullptr, 1) == BE_ERR_INVALID_ARG);
#if defined(__linux__)
    CHECK(be_process_phys_footprint_bytes() > 0);
#endif
}

static be_engine_v2_t* make_engine(uint32_t ctx, uint32_t slots, uint32_t mode) {
    be_runtime_config_v2_t c = make_cfg("fake", mode);
    c.max_context = ctx;
    c.max_batch = slots;
    be_engine_v2_t* e = nullptr;
    CHECK(be_engine_v2_create_configured(BE_BACKEND_HIP, &c, &e) == BE_OK && e != nullptr);
    return e;
}

static void test_sessions() {
    be_engine_v2_t* e = make_engine(8, 2, BE_PREFIX_CACHE_AUTO);
    if (!e) return;
    CHECK(be_engine_v2_batch_slots(e) == 2);
    CHECK(be_engine_v2_context_tokens(e) == 8);
    be_session_step_out_v2_t st{};
    int32_t tok = -7;

    /* Prompt: every row runs, the reply is the greedy token after the last row. */
    std::vector<int32_t> hist = {1, 2, 3};
    uint64_t steps = g_steps;
    CHECK(be_engine_v2_prefill_ids(e, 5, hist.data(), 3, &tok, &st) == BE_OK);
    CHECK(tok == argmax(fake_logits(hist)) && g_steps - steps == 3);
    CHECK(st.status_code == BE_OK && st.emitted_count == 1 && st.prefix_hit_tokens == 0 && st.total_tokens_in_ctx == 3 && st.kv_bytes_resident == 4096);

    /* Straight after the prompt, its own last token re-runs that row (JSON-schema FSM path). */
    std::vector<float> logits(kVocab + 4, -1.0f);
    uint32_t n = 0;
    steps = g_steps;
    CHECK(be_engine_v2_eval_logits(e, 5, 3, logits.data(), kVocab + 4, &n, &st) == BE_OK);
    CHECK(n == kVocab && g_steps - steps == 1 && st.total_tokens_in_ctx == 3 && st.emitted_count == 0);
    CHECK(std::vector<float>(logits.begin(), logits.begin() + kVocab) == fake_logits(hist));
    /* A second call is a new row. */
    CHECK(be_engine_v2_eval_logits(e, 5, 3, logits.data(), 4, &n, &st) == BE_OK);
    hist.push_back(3);
    CHECK(n == 4 && st.total_tokens_in_ctx == 4);
    const std::vector<float> want = fake_logits(hist);
    CHECK(std::equal(want.begin(), want.begin() + 4, logits.begin()));

    /* Decode after prefill feeds the reply at the next row. */
    int32_t first = -1;
    CHECK(be_engine_v2_prefill_ids(e, 9, hist.data(), 4, &first, &st) == BE_OK);
    CHECK(st.prefix_hit_tokens == 0); /* another chat: no sharing across sessions */
    CHECK(be_engine_v2_decode_next(e, 9, first, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_OK);
    std::vector<int32_t> h9 = hist;
    h9.push_back(first);
    CHECK(tok == argmax(fake_logits(h9)) && st.total_tokens_in_ctx == 5 && st.emitted_count == 1);

    /* Prefix reuse: matching rows are kept, the last prompt token always runs. */
    h9.push_back(tok);
    steps = g_steps;
    CHECK(be_engine_v2_prefill_ids(e, 9, h9.data(), static_cast<uint32_t>(h9.size()), &tok, &st) == BE_OK);
    CHECK(st.prefix_hit_tokens == 5 && g_steps - steps == 1 && tok == argmax(fake_logits(h9)));
    steps = g_steps;
    CHECK(be_engine_v2_prefill_ids(e, 9, h9.data(), static_cast<uint32_t>(h9.size()), &tok, &st) == BE_OK);
    CHECK(st.prefix_hit_tokens == h9.size() - 1 && g_steps - steps == 1 && tok == argmax(fake_logits(h9)));
    std::vector<int32_t> fork = {h9[0], h9[1], 9, 9};
    CHECK(be_engine_v2_prefill_ids(e, 9, fork.data(), 4, &tok, &st) == BE_OK);
    CHECK(st.prefix_hit_tokens == 2 && st.total_tokens_in_ctx == 4 && tok == argmax(fake_logits(fork)));

    /* LRU: sessions 5 and 9 hold both slots; a third chat evicts the least recently used (5). */
    std::vector<int32_t> p7 = {4, 4};
    CHECK(be_engine_v2_prefill_ids(e, 7, p7.data(), 2, &tok, &st) == BE_OK && tok == argmax(fake_logits(p7)));
    CHECK(be_engine_v2_decode_next(e, 5, 1, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_decode_next(e, 9, 2, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_OK);
    fork.push_back(2);
    CHECK(tok == argmax(fake_logits(fork)));

    /* Sampling is seeded: the same history and seed give the same token on another slot. */
    CHECK(be_engine_v2_reset_session(e, 0) == BE_OK);
    std::vector<int32_t> p = {5, 6, 7};
    int32_t a = -1, b = -1;
    CHECK(be_engine_v2_prefill_ids(e, 1, p.data(), 3, &tok, &st) == BE_OK);
    CHECK(be_engine_v2_prefill_ids(e, 2, p.data(), 3, &tok, &st) == BE_OK);
    CHECK(be_engine_v2_decode_next(e, 1, tok, 0.8f, 0.9f, 4, 42, &a, 1, &st) == BE_OK);
    CHECK(be_engine_v2_decode_next(e, 2, tok, 0.8f, 0.9f, 4, 42, &b, 1, &st) == BE_OK);
    CHECK(a == b && a >= 0 && a < static_cast<int32_t>(kVocab));
    /* top_k == 1 is greedy whatever the temperature. */
    p.push_back(tok);
    p.push_back(a);
    CHECK(be_engine_v2_decode_next(e, 1, a, 0.8f, 0.9f, 1, 42, &a, 1, &st) == BE_OK && a == argmax(fake_logits(p)));

    /* Session 0 is session 1. */
    CHECK(be_engine_v2_decode_next(e, 0, a, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_OK && st.total_tokens_in_ctx == 6);

    /* Context limits. */
    std::vector<int32_t> full = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(be_engine_v2_prefill_ids(e, 3, full.data(), 8, &tok, &st) == BE_OK && st.total_tokens_in_ctx == 8);
    CHECK(be_engine_v2_decode_next(e, 3, tok, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG && st.status_code == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_eval_logits(e, 3, 1, logits.data(), kVocab, &n, &st) == BE_ERR_INVALID_ARG && n == 0);
    /* ...but the prompt's own last token still re-runs its row. */
    CHECK(be_engine_v2_prefill_ids(e, 3, full.data(), 8, &tok, &st) == BE_OK);
    CHECK(be_engine_v2_eval_logits(e, 3, 8, logits.data(), kVocab, &n, &st) == BE_OK && st.total_tokens_in_ctx == 8);
    full.push_back(1);
    CHECK(be_engine_v2_prefill_ids(e, 3, full.data(), 9, &tok, &st) == BE_ERR_INVALID_ARG && tok == -1);

    /* Argument checks. */
    const int32_t bad_hi[] = {1, static_cast<int32_t>(kVocab)};
    const int32_t bad_neg[] = {-1};
    CHECK(be_engine_v2_prefill_ids(e, 1, bad_hi, 2, &tok, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_prefill_ids(e, 1, bad_neg, 1, &tok, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_prefill_ids(e, 1, p.data(), 0, &tok, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_prefill_ids(e, 1, p.data(), 1, nullptr, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_decode_next(e, 1, static_cast<int32_t>(kVocab), 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_decode_next(e, 1, 1, 0.0f, 1.0f, 0, 0, &tok, 0, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_eval_logits(e, 1, -1, logits.data(), kVocab, &n, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_eval_logits(e, 1, 1, logits.data(), 0, &n, &st) == BE_ERR_INVALID_ARG);

    /* Reset forgets a chat. */
    CHECK(be_engine_v2_reset_session(e, 1) == BE_OK);
    CHECK(be_engine_v2_decode_next(e, 1, 1, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG);
    be_engine_v2_destroy(e);

    /* --prefix-cache off: every prompt runs in full. */
    e = make_engine(8, 1, BE_PREFIX_CACHE_OFF);
    if (!e) return;
    const int32_t q[] = {1, 2, 3};
    CHECK(be_engine_v2_prefill_ids(e, 1, q, 3, &tok, &st) == BE_OK);
    steps = g_steps;
    CHECK(be_engine_v2_prefill_ids(e, 1, q, 3, &tok, &st) == BE_OK && st.prefix_hit_tokens == 0 && g_steps - steps == 3);
    be_engine_v2_destroy(e);

    /* Defaults: 0 slots means 1. */
    e = make_engine(0, 0, BE_PREFIX_CACHE_AUTO);
    if (e) CHECK(be_engine_v2_batch_slots(e) == 1 && be_engine_v2_context_tokens(e) == 8);
    be_engine_v2_destroy(e);
}

int main() {
    test_preflight();
    test_sessions();
    if (failures) return 1;
    std::printf("hip_config_test: OK\n");
    return 0;
}
