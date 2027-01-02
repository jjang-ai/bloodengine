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
#include <thread>
#include <utility>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

static constexpr uint32_t kVocab = 97u;

struct be_engine {
    std::vector<int32_t> fed[16];
    uint32_t kept_pos[16]{};
    uint32_t slots = 1u;
};

static struct {
    uint32_t read = 0u;     /* tokens read in all */
    uint32_t misplaced = 0u;
    uint32_t lookups[16]{};
    uint32_t saves[16]{};
    uint64_t digest[16]{};
    uint32_t slots = 1u;
    bool     pool = false;  /* the engine could save chats */
    bool     cancel = false;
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
    e->slots = std::min(o->max_batch_size, g.slots);
    std::memset(info, 0, sizeof(*info));
    std::snprintf(info->arch_name, sizeof(info->arch_name), "deepseek_v41");
    info->vocab_size = kVocab;
    info->num_layers = 1u;
    *out = e;
    return BE_OK;
}
void be_engine_free(be_engine_t* e) { delete e; }
uint32_t be_engine_has_verified_prefix_pool(const be_engine_t*) { return g.pool ? 1u : 0u; }
uint32_t be_engine_max_batch_slots(const be_engine_t* e) { return e->slots; }
int32_t be_engine_reset_slot_state(be_engine_t* e, uint32_t s) { e->fed[s].clear(); e->kept_pos[s] = 0u; return BE_OK; }
int32_t be_engine_reset_state(be_engine_t* e) {
    for (uint32_t s = 0u; s < 16u; ++s) { e->fed[s].clear(); e->kept_pos[s] = 0u; }
    return BE_OK;
}
int32_t be_engine_set_slot_media_digest(be_engine_t*, uint32_t slot, uint64_t digest, uint32_t) {
    g.digest[slot] = digest;
    return BE_OK;
}
int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t*, uint32_t slot, const int32_t*, uint32_t, const char*, uint32_t* got, uint64_t* bytes, double* ms) {
    ++g.lookups[slot];
    *got = 0u;
    *bytes = 0u;
    *ms = 0.0;
    return BE_OK;
}
int32_t be_engine_prefill_sampled_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t start, uint32_t, uint32_t save,
    const int32_t*, uint32_t, const be_sampling_desc_v2_t*, int32_t* first, double* ms, uint64_t* wr) {
    if (save) ++g.saves[slot];
    if (ms) *ms = 0.0;
    if (wr) *wr = 0u;
    if (g.cancel) {  /* stopped half way */
        for (uint32_t i = 0u; i < n / 2u; ++i) feed(e, slot, start + i, ids[i]);
        return BE_ERR_CANCELLED;
    }
    for (uint32_t i = 0u; i < n; ++i) feed(e, slot, start + i, ids[i]);
    e->kept_pos[slot] = start + n;
    *first = next_of(e->fed[slot]);
    return BE_OK;
}
int32_t be_engine_decode_sampled_slot(
    be_engine_t* e, uint32_t slot, int32_t cur, uint32_t pos, uint32_t spec, uint32_t burst,
    const be_sampling_desc_v2_t*, const int32_t*, uint32_t, int32_t* out, uint32_t* n, uint32_t* d, uint32_t* a) {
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

static be_engine_v2_t* open_engine(uint32_t batch, uint32_t spec, bool cache = false) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 20000u;
    cfg.max_batch = batch;
    cfg.prefix_cache_mode = cache ? BE_PREFIX_CACHE_SSD : BE_PREFIX_CACHE_OFF;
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
static int32_t read_in_parts(be_engine_v2_t* h, const std::vector<int32_t>& p, uint32_t* hit) {
    be_session_step_out_v2_t so{};
    int32_t first = -1;
    for (uint32_t end = 2048u;; end += 2048u) {
        end = std::min<uint32_t>(end, static_cast<uint32_t>(p.size()));
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), end, &first, &so) == BE_OK);
        *hit = so.prefix_hit_tokens;
        if (end == p.size()) return first;
    }
}
static void test_prefix_controls() {
    const auto p = prompt_of(8000u, 1u);
    const uint32_t bypass = BE_SPARK_PREFIX_BYPASS_READ;
    const uint32_t skip = bypass | BE_SPARK_PREFIX_NO_AUTO_SAVE;
    const uint64_t group = 0x123456789ULL;
    int32_t first = -1;
    be_session_step_out_v2_t st{};
    for (bool pool : {false, true}) for (uint64_t salt : {uint64_t{0}, group}) for (uint32_t flags : {0u, bypass, skip}) {
        g = {};
        g.pool = pool;
        auto* h = open_engine(1u, BE_SPEC_MODE_OFF, pool);
        for (uint32_t end : {2048u, 4096u, 6144u, 8000u}) {
            CHECK(be_engine_v2_set_prefix_controls(h, salt, flags) == BE_OK);
            CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), end, &first, &st) == BE_OK);
            CHECK(g.read == end && g.misplaced == 0u && st.total_tokens_in_ctx == end);
            CHECK(g.digest[0] == salt && st.prefix_hit_tokens == 0u);
        }
        CHECK(first == next_of(p));
        CHECK(g.lookups[0] == (pool && !flags ? 1u : 0u));
        CHECK(g.saves[0] == (pool && flags != skip ? 4u : 0u));
        be_engine_v2_destroy(h);
    }

    // Two callers set their policy before the first one reads. Session 8
    // takes slot 0. Session 7 must still have its own digest and no I/O.
    g = {};
    g.pool = true;
    g.slots = 2u;
    auto* h = open_engine(2u, BE_SPEC_MODE_OFF, true);
    const auto q = prompt_of(8000u, 2u);
    for (uint32_t end : {137u, 317u, 1025u, 4097u, 8000u}) {
        CHECK(be_engine_v2_set_prefix_controls(h, group, skip) == BE_OK);
        std::thread other([&] {
            int32_t token = -1;
            be_session_step_out_v2_t stats{};
            CHECK(be_engine_v2_set_prefix_controls(h, 0u, 0u) == BE_OK);
            CHECK(be_engine_v2_prefill_ids(h, 8u, q.data(), end, &token, &stats) == BE_OK);
            CHECK(stats.prefix_hit_tokens == 0u && token == next_of({q.begin(), q.begin() + end}));
        });
        other.join();
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), end, &first, &st) == BE_OK);
        CHECK(st.prefix_hit_tokens == 0u && first == next_of({p.begin(), p.begin() + end}));
        CHECK(g.digest[0] == 0u && g.digest[1] == group && g.read == end * 2u && !g.misplaced);
    }
    CHECK(g.lookups[0] == 1u && g.saves[0] == 5u && g.lookups[1] == 0u && g.saves[1] == 0u);
    // The next call on this thread has no setter. It must use defaults
    // even if the previous operation failed validation.
    CHECK(be_engine_v2_set_prefix_controls(h, group, skip) == BE_OK);
    CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 0u, &first, &st) == BE_ERR_INVALID_ARG);
    CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 137u, &first, &st) == BE_OK);
    CHECK(g.digest[1] == 0u && g.lookups[1] == 1u && g.saves[1] == 1u);
    g.read = 0u;
    CHECK(be_engine_v2_set_prefix_controls(h, 0u, bypass) == BE_OK);
    CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 317u, &first, &st) == BE_OK);
    CHECK(g.read == 317u && g.lookups[1] == 1u && g.saves[1] == 2u);
    be_engine_v2_destroy(h);
    g = {};
}

int main() {
    test_prefix_controls();
    for (const bool pool : {false, true}) for (const uint32_t places : {1u, 8u}) {
        g.pool = pool;
        auto* h = open_engine(places, BE_SPEC_MODE_AUTO);
        const auto p = prompt_of(9001u, 1u);
        uint32_t hit = 0u;
        g.read = 0u;
        CHECK(read_in_parts(h, p, &hit) == expected(p, 1u)[0]);
        CHECK(g.read == 9001u && g.misplaced == 0u && hit == 0u);

        /* Another text in the same session starts over. */
        const auto q = prompt_of(9100u, 2u);
        g.read = 0u;
        CHECK(read_in_parts(h, q, &hit) == expected(q, 1u)[0]);
        CHECK(g.read == 9100u && g.misplaced == 0u);

        /* So does a longer prompt once words were written. */
        int32_t out[16]{};
        be_session_step_out_v2_t so{};
        CHECK(be_engine_v2_decode_next(h, 7u, expected(q, 1u)[0], 0.0f, 1.0f, 0u, 1u, out, 3u, &so) == BE_OK);
        auto r = q;
        for (uint32_t i = 0u; i < 500u; ++i) r.push_back(static_cast<int32_t>(i % kVocab));
        int32_t first = -1;
        g.read = 0u;
        CHECK(be_engine_v2_prefill_ids(h, 7u, r.data(), 9600u, &first, &so) == BE_OK);
        CHECK(g.read == 9600u && g.misplaced == 0u && first == expected(r, 1u)[0]);

        /* And so does one whose last part was cancelled half way. */
        g.cancel = true;
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 2048u, &first, &so) == BE_ERR_CANCELLED);
        g.cancel = false;
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 2048u, &first, &so) == BE_OK);
        g.cancel = true;
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 4096u, &first, &so) == BE_ERR_CANCELLED);
        g.cancel = false;
        g.read = g.misplaced = 0u;
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 9001u, &first, &so) == BE_OK);
        CHECK(g.read == 9001u && g.misplaced == 0u && first == expected(p, 1u)[0]);

        /* And one that comes back after another prompt's part was cancelled, its first or a later one. */
        for (const uint32_t done : {0u, 2048u}) {
            CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 2048u, &first, &so) == BE_OK);
            if (done) CHECK(be_engine_v2_prefill_ids(h, 7u, q.data(), done, &first, &so) == BE_OK);
            g.cancel = true;
            CHECK(be_engine_v2_prefill_ids(h, 7u, q.data(), done + 2048u, &first, &so) == BE_ERR_CANCELLED);
            g.cancel = false;
            const auto& back = done ? q : p;
            g.read = g.misplaced = 0u;
            CHECK(be_engine_v2_prefill_ids(h, 7u, back.data(), 4096u, &first, &so) == BE_OK);
            const std::vector<int32_t> part(back.begin(), back.begin() + 4096);
            CHECK(g.read == 4096u && g.misplaced == 0u && first == expected(part, 1u)[0]);
        }

        /* A raw step that goes back to an earlier place also ends the prompt: a running state can't go back. */
        CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), 2048u, &first, &so) == BE_OK);
        const uint64_t chat = 7u;
        const uint32_t place = 1000u;
        be_batch_ragged_desc_v2_t step{};
        step.abi_version = BLOODENGINE_ABI_V2;
        step.active_slots = step.decode_slots = step.greedy_t0_slots = 1u;
        step.request_ids_ptr = reinterpret_cast<uintptr_t>(&chat);
        step.kv_page_starts_ptr = reinterpret_cast<uintptr_t>(&place);
        be_flight_ticket_v2_t ticket = 0u;
        be_step_plan_v2_t plan{};
        be_step_result_v2_t res{};
        CHECK(be_engine_v2_submit_step(h, 0u, &step, &ticket) == BE_OK);
        CHECK(be_engine_v2_await_step(h, ticket, &plan, &res) == BE_OK);
        std::vector<int32_t> after(p.begin(), p.begin() + 1000);
        after.push_back(expected({p.begin(), p.begin() + 2048}, 1u)[0]);
        after.insert(after.end(), p.begin(), p.begin() + 500);
        g.read = g.misplaced = 0u;
        CHECK(be_engine_v2_prefill_ids(h, 7u, after.data(), 1501u, &first, &so) == BE_OK);
        CHECK(g.read == 1501u && g.misplaced == 0u && first == expected(after, 1u)[0]);
        be_engine_v2_destroy(h);
    }
    /* --prefill-chunk reaches the engine, which reads it from the variable. Without the flag the variable stays. */
    setenv("BE_PREFILL_CHUNK", "512", 1);
    for (const auto& [asked, got] : {std::pair<uint32_t, const char*>{0u, "512"}, {4096u, "4096"}, {8u, "256"}, {99999u, "32768"}}) {
        be_runtime_config_v2_t cfg{};
        cfg.abi_version = BLOODENGINE_ABI_V2;
        cfg.max_batch = 1u;
        cfg.max_context = 1024u;
        cfg.model_dir_ptr = reinterpret_cast<uintptr_t>("model");
        cfg.reserved_ptrs[1] = asked;
        be_engine_v2_t* h = nullptr;
        CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &h) == BE_OK && h);
        CHECK(std::strcmp(std::getenv("BE_PREFILL_CHUNK"), got) == 0);
        be_engine_v2_destroy(h);
    }
    std::puts("PASS a long prompt sent in growing parts is read once");
    return 0;
}
