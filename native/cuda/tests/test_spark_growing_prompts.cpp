/* A long prompt through spark_engine_abi_v2.cpp, with a stand-in engine that knows every token each slot has read
 * and refuses one at the wrong place. Its next token depends on all of them, so a token read twice or skipped
 * changes the reply. */
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

static constexpr uint32_t kVocab = 97u;

struct be_engine {
    std::vector<int32_t> fed[16];
    uint32_t kept_pos[16]{};
    uint32_t slots = 1u;
};

static struct {
    bool     share = true;
    bool     keep = true;
    uint32_t read = 0u;     /* tokens read in all */
    uint32_t passes = 0u;   /* shared passes */
    uint32_t misplaced = 0u;
    uint32_t guess_on = 0u; /* calls with the drafter on, one bit per slot */
} g;

static int32_t next_of(const std::vector<int32_t>& t) {
    uint32_t h = 17u;
    for (int32_t x : t) h = h * 31u + static_cast<uint32_t>(x) + 1u;
    return static_cast<int32_t>((h >> 3u) % kVocab);
}
static void feed(be_engine* e, uint32_t slot, uint32_t pos, int32_t tok) {
    if (e->fed[slot].size() != pos) g.misplaced++;
    e->fed[slot].resize(pos);
    e->fed[slot].push_back(tok);
    g.read++;
}
static void scores_of(const be_engine* e, uint32_t slot, float* out, uint32_t cap) {
    const int32_t best = next_of(e->fed[slot]);
    for (uint32_t v = 0u; v < std::min(cap, kVocab); ++v) out[v] = (static_cast<int32_t>(v) == best) ? 5.0f : 0.0f;
}
static uint32_t write_tokens(be_engine* e, uint32_t slot, uint32_t pos, int32_t cur, uint32_t n, int32_t* out) {
    for (uint32_t k = 0u; k < n; ++k) {
        feed(e, slot, pos + k, cur);
        cur = next_of(e->fed[slot]);
        out[k] = cur;
    }
    return n;
}

extern "C" {
int32_t be_engine_load(const be_engine_opts_t* o, be_engine_t** out, be_engine_info_t* info) {
    auto* e = new be_engine();
    e->slots = std::max(1u, std::min(o->max_batch_size, 4u)); /* memory for four chats, whatever was asked */
    std::memset(info, 0, sizeof(*info));
    std::snprintf(info->arch_name, sizeof(info->arch_name), "deepseek_v41");
    info->vocab_size = kVocab;
    info->num_layers = 1u;
    *out = e;
    return BE_OK;
}
void be_engine_free(be_engine_t* e) { delete e; }
uint32_t be_engine_max_batch_slots(const be_engine_t* e) { return e->slots; }
int32_t be_engine_reset_slot_state(be_engine_t* e, uint32_t s) { e->fed[s].clear(); e->kept_pos[s] = 0u; return BE_OK; }
int32_t be_engine_reset_state(be_engine_t* e) {
    for (uint32_t s = 0u; s < 16u; ++s) { e->fed[s].clear(); e->kept_pos[s] = 0u; }
    return BE_OK;
}
int32_t be_engine_prefill_sampled_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t start, uint32_t spec, uint32_t,
    const int32_t*, uint32_t, const be_sampling_desc_v2_t*, int32_t* first, double* ms, uint64_t* wr) {
    if (ms) *ms = 0.0;
    if (wr) *wr = 0u;
    if (spec) g.guess_on |= 1u << slot;
    for (uint32_t i = 0u; i < n; ++i) feed(e, slot, start + i, ids[i]);
    e->kept_pos[slot] = start + n;
    *first = next_of(e->fed[slot]);
    return BE_OK;
}
int32_t be_engine_decode_sampled_slot(
    be_engine_t* e, uint32_t slot, int32_t cur, uint32_t pos, uint32_t spec, uint32_t burst,
    const be_sampling_desc_v2_t*, const int32_t*, uint32_t, int32_t* out, uint32_t* n, uint32_t* d, uint32_t* a) {
    if (spec) g.guess_on |= 1u << slot;
    *n = write_tokens(e, slot, pos, cur, spec ? std::min(burst, 5u) : 1u, out);
    if (d) *d = *n - 1u;
    if (a) *a = *n - 1u;
    return BE_OK;
}
int32_t be_engine_forward_logits_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t start, float* out, uint32_t cap, uint32_t* len) {
    for (uint32_t i = 0u; i < n; ++i) feed(e, slot, start + i, ids[i]);
    scores_of(e, slot, out, cap);
    *len = std::min(cap, kVocab);
    return BE_OK;
}
/* One-chat entry points the interface links to but has no reason to call here. */
int32_t be_engine_forward_logits(be_engine_t*, const int32_t*, uint32_t, uint32_t, float*) { std::abort(); }
int32_t be_engine_save_kv_ssd(be_engine_t*, const char*, uint32_t, double*) { std::abort(); }
int32_t be_engine_load_kv_ssd(be_engine_t*, const char*, uint32_t*, double*) { std::abort(); }
int32_t be_engine_prefill_greedy(be_engine_t*, const int32_t*, uint32_t, uint32_t, uint32_t, int32_t*, double*) { std::abort(); }
int32_t be_engine_decode_step_greedy(
    be_engine_t*, int32_t, uint32_t, uint32_t, uint32_t, int32_t*, uint32_t*, uint32_t*, uint32_t*) { std::abort(); }
}

/* A store of saved prompts: empty, or holding the first g_saved tokens of g_text. */
static bool g_pool = false;
static bool g_cache = true; /* --prefix-cache auto or off */
static uint32_t g_looked = 0u;
static uint32_t g_saved = 0u;
static std::vector<int32_t> g_text;
extern "C" uint32_t be_engine_longest_saved_prefix(be_engine_t*, const int32_t* ids, uint32_t n) {
    return (g_saved > 0u && g_saved < n && std::equal(g_text.begin(), g_text.begin() + g_saved, ids)) ? g_saved : 0u;
}
extern "C" uint32_t be_engine_has_verified_prefix_pool(const be_engine_t*) { return g_pool ? 1u : 0u; }
extern "C" int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, const char*, uint32_t* got, uint64_t* rd, double* ms) {
    g_looked++;
    *got = be_engine_longest_saved_prefix(e, ids, n);
    if (*got > 0u) e->fed[slot].assign(ids, ids + *got);
    if (rd) *rd = 0u;
    if (ms) *ms = 0.0;
    return BE_OK;
}

static be_engine_v2_t* open_engine(uint32_t batch, uint32_t spec) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 20000u;
    cfg.max_batch = batch;
    cfg.prefix_cache_mode = (g_pool && g_cache) ? BE_PREFIX_CACHE_AUTO : BE_PREFIX_CACHE_OFF;
    cfg.spec_mode = spec;
    be_engine_v2_t* h = nullptr;
    cfg.model_dir_ptr = reinterpret_cast<uintptr_t>("/nowhere");
    CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &h) == BE_OK && h);
    return h;
}
static std::vector<int32_t> prompt_of(uint32_t n, uint32_t seed) {
    std::vector<int32_t> p(n);
    for (uint32_t i = 0u; i < n; ++i) p[i] = static_cast<int32_t>((i * 7u + seed * 13u + i / 5u) % kVocab);
    return p;
}
static std::vector<int32_t> expected(std::vector<int32_t> p, uint32_t n) {
    std::vector<int32_t> out;
    for (uint32_t i = 0u; i < n; ++i) { out.push_back(next_of(p)); p.push_back(out.back()); }
    return out;
}
int main() {
    be_session_step_out_v2_t so{};

    for (const bool pool : {false, true}) { /* A long prompt sent as [0..2048), [0..4096), ... is read once. */
        g_pool = pool;
        g_looked = 0u;
        auto* h = open_engine(1u, BE_SPEC_MODE_AUTO);
        const auto p = prompt_of(9001u, 1u);
        int32_t first = -1;
        g.read = 0u;
        for (uint32_t end = 2048u;; end += 2048u) {
            end = std::min<uint32_t>(end, 9001u);
            CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), end, &first, &so) == BE_OK);
            if (end == 9001u) break;
        }
        CHECK(g.read == 9001u && g.misplaced == 0u && first == expected(p, 1u)[0]);
        CHECK(g_looked == (pool ? 1u : 0u)); /* only the first part may ask the store */
        /* Another text in the same session starts over. */
        const auto q = prompt_of(9100u, 2u);
        g.read = 0u;
        CHECK(be_engine_v2_prefill_ids(h, 7u, q.data(), 9100u, &first, &so) == BE_OK);
        CHECK(g.read == 9100u && g.misplaced == 0u && first == expected(q, 1u)[0]);
        /* So does a longer prompt after a reply: a drafter may have taken the state further than the reply. */
        int32_t out[8]{};
        CHECK(be_engine_v2_decode_next(h, 7u, first, 0.0f, 1.0f, 0u, 0u, out, 8u, &so) == BE_OK && so.emitted_count == 5u);
        auto r = q;
        r.push_back(first);
        r.insert(r.end(), out, out + 5);
        r.push_back(5);
        g.read = 0u;
        CHECK(be_engine_v2_prefill_ids(h, 7u, r.data(), 9107u, &first, &so) == BE_OK);
        CHECK(g.read == 9107u && g.misplaced == 0u && first == expected(r, 1u)[0]);
        be_engine_v2_destroy(h);
    }

    { /* A follow-up sent in parts loads what is saved instead of reading on from its first part. */
        g_pool = true;
        g_text = prompt_of(9000u, 3u);
        g_saved = 8999u;
        auto p = g_text;
        for (int32_t i = 0; i < 60; ++i) p.push_back(i);
        auto* h = open_engine(1u, BE_SPEC_MODE_AUTO);
        int32_t first = -1;
        g.read = 0u;
        for (uint32_t end = 2048u;; end += 2048u) {
            end = std::min<uint32_t>(end, 9060u);
            CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), end, &first, &so) == BE_OK);
            if (end == 9060u) break;
        }
        CHECK(g.misplaced == 0u && first == expected(p, 1u)[0]);
        CHECK(g.read == 8192u + 61u);
        be_engine_v2_destroy(h);
    }

    /* Four chats whose prompts arrive in parts of 512, one part of each in turn, as the server sends them. */
    for (int mode = 0; mode < 3; ++mode) {
        g_saved = 0u;
        g_pool = mode > 0;
        g_cache = mode < 2;
        auto* h = open_engine(4u, BE_SPEC_MODE_AUTO);
        std::vector<std::vector<int32_t>> p;
        for (uint32_t c = 0u; c < 4u; ++c) p.push_back(prompt_of(1400u + 7u * c, 10u + c));
        int32_t first[4]{};
        g.read = 0u;
        for (uint32_t end = 512u; end <= 1536u; end += 512u) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t n = std::min<uint32_t>(end, static_cast<uint32_t>(p[c].size()));
                CHECK(be_engine_v2_prefill_ids(h, 20u + c, p[c].data(), n, &first[c], &so) == BE_OK);
            }
        }
        CHECK(g.misplaced == 0u && g.read == 4u * 1400u + 7u * 6u);
        for (uint32_t c = 0u; c < 4u; ++c) CHECK(first[c] == expected(p[c], 1u)[0]);
        be_engine_v2_destroy(h);
    }
    g_cache = true;

    std::puts("PASS a long prompt sent in growing parts is read once");
    return 0;
}
