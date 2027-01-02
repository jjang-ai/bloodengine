/* Several chats through spark_engine_abi_v2.cpp, with a stand-in engine that knows every token each slot has read
 * and refuses one at the wrong place. Its next token depends on all of them, so a token read twice, skipped or given
 * to another chat changes the reply. */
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
static bool plain(const be_sampling_desc_v2_t* sm) {
    return !sm || (sm->temperature <= 0.0f && sm->frequency_penalty == 0.0f);
}
/* With a temperature or a penalty the word depends on the seed and the place, as in the engine's sampler. */
static int32_t pick(const be_engine* e, uint32_t slot, const be_sampling_desc_v2_t* sm) {
    if (plain(sm)) return next_of(e->fed[slot]);
    return static_cast<int32_t>(1u + (sm->rng_seed * 2654435761ull + e->fed[slot].size() * 40503ull) % 90u);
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
    const be_sampling_desc_v2_t* sm, const int32_t*, uint32_t, int32_t* out, uint32_t* n, uint32_t* d, uint32_t* a) {
    if (!plain(sm)) {
        feed(e, slot, pos, cur);
        out[0] = pick(e, slot, sm);
        *n = 1u;
        if (d) *d = 0u;
        if (a) *a = 0u;
        return BE_OK;
    }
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
uint32_t be_engine_slots_share_pass(const be_engine_t*) { return g.share ? 1u : 0u; }
int32_t be_engine_decode_multi_slot_greedy(
    be_engine_t* e, const be_spark_seat_step_t* st, uint32_t n, uint32_t spec,
    int32_t* out, uint32_t* cnt, uint32_t* d, uint32_t* a) {
    g.passes++;
    for (uint32_t i = 0u; i < n; ++i) {
        CHECK(st[i].max_emit >= 1u && st[i].max_emit <= 8u);
        const uint32_t k = spec ? std::min(st[i].max_emit, 1u + st[i].slot_idx) : 1u;
        cnt[i] = write_tokens(e, st[i].slot_idx, st[i].pos, st[i].cur_token, k, out + i * 8u);
        d[i] = a[i] = k - 1u;
    }
    return BE_OK;
}
int32_t be_engine_step_multi_slot_async(
    be_engine_t* e, const be_spark_batch_slot_req_t* r, uint32_t n, void*, int32_t* out, float*) {
    g.passes++;
    for (uint32_t i = 0u; i < n; ++i) {
        CHECK(r[i].token_count == 1u && r[i].use_rng_override == 1u && r[i].sampling);
        be_sampling_desc_v2_t sm = *r[i].sampling;
        sm.rng_seed = r[i].rng_seed_override;
        feed(e, r[i].slot_idx, r[i].start_pos, r[i].tokens[0]);
        out[i] = pick(e, r[i].slot_idx, &sm);
    }
    return BE_OK;
}
int32_t be_engine_logits_multi_slot(
    be_engine_t* e, const be_spark_seat_step_t* st, uint32_t n, float* out, uint32_t cap, uint32_t* len) {
    g.passes++;
    for (uint32_t i = 0u; i < n; ++i) {
        feed(e, st[i].slot_idx, st[i].pos, st[i].cur_token);
        scores_of(e, st[i].slot_idx, out + static_cast<size_t>(i) * cap, cap);
    }
    *len = std::min(cap, kVocab);
    return BE_OK;
}
int32_t be_engine_prefill_logits(
    const be_engine_t* e, uint32_t slot, uint32_t next, float* out, uint32_t cap, uint32_t* len) {
    if (!g.keep || e->kept_pos[slot] != next) return BE_ERR_UNAVAILABLE;
    scores_of(e, slot, out, cap);
    *len = std::min(cap, kVocab);
    return BE_OK;
}
}

static be_engine_v2_t* open_engine(uint32_t batch, uint32_t spec) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 20000u;
    cfg.max_batch = batch;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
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
static int32_t best_of(const float* s) { return static_cast<int32_t>(std::max_element(s, s + kVocab) - s); }

int main() {
    be_session_step_out_v2_t so{};
    be_sampling_desc_v2_t warm{};
    warm.abi_version = BLOODENGINE_ABI_V2;
    warm.temperature = 0.8f;
    warm.top_p = 1.0f;

    { /* A long prompt sent as [0..2048), [0..4096), ... is read once. */
        auto* h = open_engine(16u, BE_SPEC_MODE_AUTO);
        CHECK(be_engine_v2_batch_slots(h) == 4u);
        const auto p = prompt_of(9001u, 1u);
        int32_t first = -1;
        g.read = 0u;
        for (uint32_t end = 2048u;; end += 2048u) {
            end = std::min<uint32_t>(end, 9001u);
            CHECK(be_engine_v2_prefill_ids(h, 7u, p.data(), end, &first, &so) == BE_OK);
            if (end == 9001u) break;
        }
        CHECK(g.read == 9001u && g.misplaced == 0u && first == expected(p, 1u)[0]);
        /* Another text in the same session starts over. */
        const auto q = prompt_of(9100u, 2u);
        g.read = 0u;
        CHECK(be_engine_v2_prefill_ids(h, 7u, q.data(), 9100u, &first, &so) == BE_OK);
        CHECK(g.read == 9100u && g.misplaced == 0u && first == expected(q, 1u)[0]);
        be_engine_v2_destroy(h);
    }

    for (const bool keep : { true, false }) { /* The first scores of a reply, for a server that chooses the word. */
        g.keep = keep;
        auto* h = open_engine(4u, BE_SPEC_MODE_AUTO);
        const auto p = prompt_of(301u, 3u);
        const auto want = expected(p, 4u);
        int32_t first = -1;
        uint32_t len = 0u;
        std::vector<float> s(kVocab + 20u);
        CHECK(be_engine_v2_prefill_sampled(h, 9u, p.data(), 301u, &warm, &first, &so) == BE_OK);
        g.read = 0u;
        int32_t tok = p.back();
        for (uint32_t i = 0u; i < 4u; ++i) {
            CHECK(be_engine_v2_eval_logits(h, 9u, tok, s.data(), static_cast<uint32_t>(s.size()), &len, &so) == BE_OK);
            tok = best_of(s.data());
            CHECK(len == kVocab && tok == want[i]);
        }
        if (keep) CHECK(g.read == 3u && g.misplaced == 0u); /* the prompt's last token is not read again */
        be_engine_v2_destroy(h);
        g.misplaced = 0u;
    }
    g.keep = true;

    { /* Four chats share passes and each still gets its own reply, also after steps taken alone. */
        auto* h = open_engine(16u, BE_SPEC_MODE_AUTO);
        const uint64_t ids[4] = { 11u, 12u, 13u, 14u };
        std::vector<int32_t> want[4], got[4];
        int32_t last[4];
        g.guess_on = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const auto p = prompt_of(40u + 17u * c, 20u + c);
            want[c] = expected(p, 60u);
            CHECK(be_engine_v2_prefill_ids(h, ids[c], p.data(), static_cast<uint32_t>(p.size()), &last[c], &so) == BE_OK);
            got[c].push_back(last[c]);
        }
        CHECK(g.guess_on == 15u);
        int32_t out[4u * BE_STEP_BATCH_MAX_TOKENS];
        uint32_t cnt[4];
        uint32_t vlen = 0u;
        for (uint32_t round = 0u; round < 12u; ++round) {
            if (round % 4u == 1u) { /* one of them alone, leaving checked tokens behind */
                const uint32_t c = round / 4u;
                int32_t one[2];
                CHECK(be_engine_v2_decode_next(h, ids[c], last[c], 0.0f, 1.0f, 0u, 0u, one, 2u, &so) == BE_OK);
                CHECK(so.emitted_count >= 1u && so.emitted_count <= 2u);
                for (uint32_t k = 0u; k < so.emitted_count; ++k) got[c].push_back(one[k]);
                last[c] = got[c].back();
            }
            const uint32_t room[4] = { 8u, 3u, 1u, 20u };
            CHECK(be_engine_v2_step_batch(h, 4u, ids, last, room, out, cnt, nullptr, 0u, &vlen, &so) == BE_OK);
            uint32_t total = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                CHECK(cnt[c] >= 1u && cnt[c] <= std::min(room[c], 8u));
                total += cnt[c];
                for (uint32_t k = 0u; k < cnt[c]; ++k) got[c].push_back(out[c * BE_STEP_BATCH_MAX_TOKENS + k]);
                last[c] = got[c].back();
            }
            CHECK(so.emitted_count == total);
        }
        for (uint32_t c = 0u; c < 4u; ++c) {
            CHECK(got[c].size() >= 12u && got[c].size() <= want[c].size());
            CHECK(std::equal(got[c].begin(), got[c].end(), want[c].begin()));
        }
        CHECK(g.misplaced == 0u && g.passes == 12u);

        /* What can't be done moves nobody. */
        const uint32_t read = g.read;
        const uint64_t twice[2] = { 11u, 11u }, unknown[2] = { 11u, 99u };
        const int32_t lt[2] = { last[0], last[0] };
        const uint32_t room[2] = { 4u, 4u }, none[2] = { 4u, 0u };
        CHECK(be_engine_v2_step_batch(h, 2u, twice, lt, room, out, cnt, nullptr, 0u, &vlen, &so) == BE_ERR_INVALID_ARG);
        CHECK(be_engine_v2_step_batch(h, 2u, unknown, lt, room, out, cnt, nullptr, 0u, &vlen, &so) == BE_ERR_INVALID_ARG);
        CHECK(be_engine_v2_step_batch(h, 2u, ids, last, none, out, cnt, nullptr, 0u, &vlen, &so) == BE_ERR_INVALID_ARG);
        g.share = false;
        CHECK(be_engine_v2_step_batch(h, 2u, ids, last, room, out, cnt, nullptr, 0u, &vlen, &so) == BE_ERR_UNSUPPORTED);
        g.share = true;
        CHECK(g.read == read);
        /* Scores wait while a chat still has tokens checked ahead: not now, which is not the same as never. */
        int32_t one[2];
        so = {};
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t before = g.read;
            CHECK(be_engine_v2_decode_next(h, ids[0], last[0], 0.0f, 1.0f, 0u, 0u, one, 1u, &so) == BE_OK);
            last[0] = one[0];
            if (g.read == before) break; /* handed out from the tokens checked ahead */
            CHECK(i < 7u);
        }
        std::vector<float> row(2u * kVocab);
        const uint32_t held = g.read;
        int32_t rc = BE_OK;
        for (uint32_t i = 0u; i < 8u && rc == BE_OK; ++i) {
            rc = be_engine_v2_step_batch(h, 2u, ids, last, nullptr, nullptr, nullptr, row.data(), kVocab, &vlen, &so);
            if (rc != BE_OK) break;
            last[0] = best_of(row.data());
            last[1] = best_of(row.data() + kVocab);
            CHECK(be_engine_v2_decode_next(h, ids[0], last[0], 0.0f, 1.0f, 0u, 0u, one, 1u, &so) == BE_OK);
            last[0] = one[0];
        }
        CHECK(rc == BE_ERR_UNAVAILABLE && g.read >= held);
        be_engine_v2_destroy(h);
    }

    { /* Scores for three chats in one pass, more room per row than there are words. */
        auto* h = open_engine(3u, BE_SPEC_MODE_OFF);
        const uint64_t ids[3] = { 5u, 6u, 8u };
        const uint32_t cap = kVocab + 33u;
        std::vector<int32_t> want[3];
        int32_t last[3];
        for (uint32_t c = 0u; c < 3u; ++c) {
            const auto p = prompt_of(31u + c, 50u + c);
            want[c] = expected(p, 9u);
            CHECK(be_engine_v2_prefill_sampled(h, ids[c], p.data(), static_cast<uint32_t>(p.size()), &warm, &last[c], &so) == BE_OK);
        }
        g.passes = 0u;
        std::vector<float> s(3u * cap);
        for (uint32_t i = 1u; i < 9u; ++i) {
            uint32_t vlen = 0u;
            CHECK(be_engine_v2_step_batch(h, 3u, ids, last, nullptr, nullptr, nullptr, s.data(), cap, &vlen, &so) == BE_OK);
            CHECK(vlen == kVocab);
            for (uint32_t c = 0u; c < 3u; ++c) {
                last[c] = best_of(s.data() + c * cap);
                CHECK(last[c] == want[c][i]);
            }
        }
        CHECK(g.passes == 8u && g.misplaced == 0u);
        be_engine_v2_destroy(h);
    }

    { /* A seed gives the same words alone and with others. */
        const uint64_t ids[3] = { 21u, 22u, 23u };
        std::vector<int32_t> got[2][3];
        be_engine_v2_t* h = nullptr;
        int32_t last[3];
        BeSampleParams sp[3]{};
        for (uint32_t together = 0u; together < 2u; ++together) {
            if (h) be_engine_v2_destroy(h);
            h = open_engine(4u, BE_SPEC_MODE_AUTO);
            for (uint32_t c = 0u; c < 3u; ++c) {
                const auto p = prompt_of(31u + c, 70u + c);
                CHECK(be_engine_v2_prefill_sampled(h, ids[c], p.data(), static_cast<uint32_t>(p.size()), &warm, &last[c], &so) == BE_OK);
            }
            g.passes = 0u;
            for (uint32_t i = 0u; i < 9u; ++i) {
                int32_t out[3]{};
                for (uint32_t c = 0u; c < 3u; ++c) {
                    sp[c] = BeSampleParams{};
                    sp[c].temperature = 0.7f;
                    sp[c].top_p = 0.95f;
                    sp[c].rng_seed = 1000u * c + i;
                    if (!together) {
                        CHECK(be_engine_v2_decode_next(h, ids[c], last[c], 0.7f, 0.95f, 0u, sp[c].rng_seed, &out[c], 1u, &so) == BE_OK);
                    }
                }
                if (together) CHECK(be_engine_v2_decode_batch_sampled_v2(h, 3u, ids, last, sp, out, &so) == BE_OK);
                for (uint32_t c = 0u; c < 3u; ++c) got[together][c].push_back(last[c] = out[c]);
            }
            CHECK(g.passes == (together ? 9u : 0u));
        }
        for (uint32_t c = 0u; c < 3u; ++c) CHECK(got[0][c] == got[1][c]);
        /* A plain greedy chat among them has its own step, and nobody has moved. */
        const uint32_t read = g.read;
        int32_t out[3]{};
        sp[1].temperature = 0.0f;
        CHECK(be_engine_v2_decode_batch_sampled_v2(h, 3u, ids, last, sp, out, &so) == BE_ERR_UNSUPPORTED);
        CHECK(g.read == read);
        /* With a penalty, or min_p, it is drawn with them. */
        sp[1].frequency_penalty = 0.5f;
        sp[2].min_p = 0.1f;
        CHECK(be_engine_v2_decode_batch_sampled_v2(h, 3u, ids, last, sp, out, &so) == BE_OK);
        CHECK(g.read == read + 3u && g.misplaced == 0u);
        be_engine_v2_destroy(h);
    }
    std::puts("PASS several chats through the engine interface");
    return 0;
}
