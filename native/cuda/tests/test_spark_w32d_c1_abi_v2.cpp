/* Wave 32D ABI v2 C1 Media-Digest Isolation, DCP/RoCE Plumbing, & C11 Prefill Tap Capture Test.
 * Compiles & links directly against `spark_engine_abi_v2.cpp` with a deterministic stand-in engine. */
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(c) do { \
    if (!(c)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #c); \
        std::exit(1); \
    } \
} while (0)

static constexpr uint32_t kVocab = 128u;

struct be_engine {
    be_engine_opts_t loaded_opts{};
    std::string loaded_peer;
    std::string loaded_ssd_dir;
    std::vector<int32_t> fed[8];
    uint64_t slot_md[8]{};
    uint32_t slot_pf[8]{};
    uint32_t slots = 4u;
};

static struct {
    be_engine_opts_t last_opts{};
    std::string last_peer;
    std::string last_ssd_dir;
    uint32_t reset_calls = 0u;
    uint32_t prefill_calls = 0u;
    uint32_t last_start_pos = 999u;
    uint32_t last_enable_spec = 0u;
    uint64_t last_media_digest = 0ULL;
    uint32_t last_prefix_flags = 0u;
    uint32_t match_calls = 0u;
} g;

static int32_t next_tok(const std::vector<int32_t>& toks, uint64_t md) {
    uint64_t h = 14695981039346656037ULL ^ md;
    for (int32_t x : toks) {
        h ^= static_cast<uint64_t>(x + 3);
        h *= 1099511628211ULL;
    }
    return static_cast<int32_t>(h % kVocab);
}

extern "C" {
int32_t be_engine_load(const be_engine_opts_t* o, be_engine_t** out, be_engine_info_t* info) {
    auto* e = new be_engine();
    e->loaded_opts = *o;
    e->loaded_peer = (o->roce_peer_host && o->roce_peer_host[0]) ? o->roce_peer_host : "";
    e->loaded_ssd_dir = (o->ssd_cache_dir && o->ssd_cache_dir[0]) ? o->ssd_cache_dir : "";
    g.last_opts = *o;
    g.last_peer = e->loaded_peer;
    g.last_ssd_dir = e->loaded_ssd_dir;
    std::memset(info, 0, sizeof(*info));
    std::snprintf(info->arch_name, sizeof(info->arch_name), "muse");
    info->vocab_size = kVocab;
    info->num_layers = 4u;
    *out = e;
    return BE_OK;
}
void be_engine_free(be_engine_t* e) { delete e; }
uint32_t be_engine_max_batch_slots(const be_engine_t* e) { return e->slots; }
int32_t be_engine_reset_slot_state(be_engine_t* e, uint32_t s) {
    g.reset_calls++;
    if (s < 8u) { e->fed[s].clear(); e->slot_md[s] = 0ULL; e->slot_pf[s] = 0u; }
    return BE_OK;
}
int32_t be_engine_reset_state(be_engine_t* e) {
    g.reset_calls++;
    for (uint32_t s = 0u; s < 8u; ++s) { e->fed[s].clear(); e->slot_md[s] = 0ULL; e->slot_pf[s] = 0u; }
    return BE_OK;
}
int32_t be_engine_set_slot_media_digest(be_engine_t* e, uint32_t s, uint64_t md, uint32_t pf) {
    if (s < 8u) { e->slot_md[s] = md; e->slot_pf[s] = pf; }
    g.last_media_digest = md;
    g.last_prefix_flags = pf;
    return BE_OK;
}
uint32_t be_engine_has_verified_prefix_pool(const be_engine_t*) { return 1u; }
uint32_t be_engine_longest_saved_prefix(be_engine_t*, const int32_t*, uint32_t) { return 0u; }
int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t* e, uint32_t slot, const int32_t*, uint32_t, const char*,
    uint32_t* out_restored, uint64_t* out_rb, double* out_ms) {
    g.match_calls++;
    (void)e; (void)slot;
    if (out_restored) *out_restored = 0u;
    if (out_rb) *out_rb = 0ULL;
    if (out_ms) *out_ms = 0.0;
    return BE_OK;
}
int32_t be_engine_prefill_sampled_slot(
    be_engine_t* e, uint32_t slot, const int32_t* ids, uint32_t n, uint32_t start,
    uint32_t enable_spec, uint32_t, const int32_t*, uint32_t,
    const be_sampling_desc_v2_t*, int32_t* first, double* ms, uint64_t* wr) {
    g.prefill_calls++;
    g.last_start_pos = start;
    g.last_enable_spec = enable_spec;
    if (ms) *ms = 0.1;
    if (wr) *wr = 0ULL;
    e->fed[slot].resize(start);
    for (uint32_t i = 0u; i < n; ++i) e->fed[slot].push_back(ids[i]);
    *first = next_tok(e->fed[slot], e->slot_md[slot]);
    return BE_OK;
}
int32_t be_engine_decode_sampled_slot(
    be_engine_t* e, uint32_t slot, int32_t cur, uint32_t pos, uint32_t, uint32_t,
    const be_sampling_desc_v2_t*, const int32_t*, uint32_t, int32_t* out, uint32_t* n, uint32_t* d, uint32_t* a) {
    e->fed[slot].resize(pos);
    e->fed[slot].push_back(cur);
    out[0] = next_tok(e->fed[slot], e->slot_md[slot]);
    *n = 1u;
    if (d) *d = 0u;
    if (a) *a = 0u;
    return BE_OK;
}
int32_t be_engine_forward_logits_slot(be_engine_t*, uint32_t, const int32_t*, uint32_t, uint32_t, float*, uint32_t, uint32_t*) { return BE_OK; }
int32_t be_engine_forward_logits(be_engine_t*, const int32_t*, uint32_t, uint32_t, float*) { return BE_OK; }
int32_t be_engine_save_kv_ssd(be_engine_t*, const char*, uint32_t, double*) { return BE_OK; }
int32_t be_engine_load_kv_ssd(be_engine_t*, const char*, uint32_t*, double*) { return BE_OK; }
int32_t be_engine_prefill_greedy(be_engine_t*, const int32_t*, uint32_t, uint32_t, uint32_t, int32_t*, double*) { return BE_OK; }
int32_t be_engine_decode_step_greedy(be_engine_t*, int32_t, uint32_t, uint32_t, uint32_t, int32_t*, uint32_t*, uint32_t*, uint32_t*) { return BE_OK; }
}

int main() {
    /* 1. Verify DCP + RoCE port + peer_host + rank-scoped SSD dir plumbing through ABI v2! */
    const char* model_dir = "/tmp/fake_model";
    const char* pfx_dir   = "/tmp/fake_pfx";
    const char* peer_str  = "10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4";

    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 4096u;
    cfg.max_batch = 4u;
    cfg.spec_mode = BE_SPEC_MODE_AUTO;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_SSD;
    cfg.ssd_cache_mb = 512u;
    /* Pack tp=4 (bits 0..7), rank=2 (bits 8..15), dcp=2 (bits 16..23) */
    cfg.reserved0 = 4u | (2u << 8u) | (2u << 16u);
    cfg.reserved1 = 29640u;
    cfg.model_dir_ptr = reinterpret_cast<uint64_t>(model_dir);
    cfg.prefix_cache_dir_ptr = reinterpret_cast<uint64_t>(pfx_dir);
    cfg.reserved_ptrs[0] = reinterpret_cast<uint64_t>(peer_str);

    be_engine_v2_t* eng = nullptr;
    CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng) == BE_OK && eng != nullptr);
    CHECK(g.last_opts.tp_world_size == 4u);
    CHECK(g.last_opts.tp_rank == 2u);
    CHECK(g.last_opts.dcp_size == 2u);
    CHECK(g.last_opts.roce_port == 29640u);
    CHECK(g.last_peer == peer_str);
    CHECK(g.last_ssd_dir == "/tmp/fake_pfx/tp4_r2");
    be_engine_v2_destroy(eng);
    std::printf("[PASS] ABI-v2-1: dcp_size=2, tp=4/r=2, roce_port=29640, peer_host, and /tp4_r2 SSD dir scoping\n");

    /* 2. Verify C1 VL Media-Digest Isolation (in-slot reuse guard + slot digest plumbing) & C11 tap capture! */
    be_runtime_config_v2_t cfg1{};
    cfg1.abi_version = BLOODENGINE_ABI_V2;
    cfg1.max_context = 4096u;
    cfg1.max_batch = 4u;
    cfg1.spec_mode = BE_SPEC_MODE_AUTO;
    cfg1.prefix_cache_mode = BE_PREFIX_CACHE_SSD;
    cfg1.model_dir_ptr = reinterpret_cast<uint64_t>(model_dir);
    eng = nullptr;
    CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg1, &eng) == BE_OK && eng != nullptr);

    std::vector<int32_t> p1(137u);
    for (uint32_t i = 0u; i < 137u; ++i) p1[i] = static_cast<int32_t>((i * 7u + 3u) % kVocab);
    std::vector<int32_t> p2 = p1;
    for (uint32_t i = 0u; i < 64u; ++i) p2.push_back(static_cast<int32_t>((i * 11u + 5u) % kVocab));

    const uint64_t kImgA = 0x1111222233334444ULL;
    const uint64_t kImgB = 0x9999888877776666ULL;

    /* Prefill #1 with Image A AND non-greedy sampling (`temperature=0.7`, `top_k=40`, `want_logprobs=1`):
     * Must plumb `kImgA | BE_PREFIX_FLAG_HAS_MEDIA` AND keep `enable_spec == 1` (C11 tap decoupling)! */
    be_sampling_desc_v2_t samp{};
    samp.abi_version = BLOODENGINE_ABI_V2;
    samp.temperature = 0.7f;
    samp.top_k = 40u;
    samp.top_p = 0.95f;
    samp.want_logprobs = 1u;

    int32_t tok_a1 = -1;
    be_session_step_out_v2_t st{};
    CHECK(be_engine_v2_set_prefix_controls(eng, kImgA, 0u) == BE_OK);
    CHECK(be_engine_v2_prefill_sampled(eng, 100ULL, p1.data(), static_cast<uint32_t>(p1.size()), &samp, &tok_a1, &st) == BE_OK);
    CHECK(g.last_media_digest == kImgA);
    CHECK(g.last_prefix_flags == BE_PREFIX_FLAG_HAS_MEDIA);
    CHECK(g.last_enable_spec == 1u); /* C11: prefill drafter taps decoupled from plain_draw/logprobs! */
    CHECK(g.last_start_pos == 0u);

    /* Prefill #2 (same session 100, growing prompt p2, SAME Image A): in-slot append MUST reuse [0..137)! */
    int32_t tok_a2 = -1;
    CHECK(be_engine_v2_set_prefix_controls(eng, kImgA, 0u) == BE_OK);
    CHECK(be_engine_v2_prefill_sampled(eng, 100ULL, p2.data(), static_cast<uint32_t>(p2.size()), &samp, &tok_a2, &st) == BE_OK);
    CHECK(g.last_start_pos == 137u); /* Reused Image A prefix in-slot! */

    /* Prefill #3 (same session 100, growing prompt p2+more, DIFFERENT Image B):
     * MUST NOT reuse Image A's KV — MUST reset slot and start at pos == 0! */
    std::vector<int32_t> p3 = p2;
    p3.push_back(42);
    const uint32_t resets_before = g.reset_calls;
    int32_t tok_b3 = -1;
    CHECK(be_engine_v2_set_prefix_controls(eng, kImgB, 0u) == BE_OK);
    CHECK(be_engine_v2_prefill_sampled(eng, 100ULL, p3.data(), static_cast<uint32_t>(p3.size()), &samp, &tok_b3, &st) == BE_OK);
    CHECK(g.reset_calls > resets_before);
    CHECK(g.last_start_pos == 0u);
    CHECK(g.last_media_digest == kImgB);
    CHECK(g.last_prefix_flags == BE_PREFIX_FLAG_HAS_MEDIA);

    /* Prefill #4 (same session 100, text-only digest=0): MUST reset and clear HAS_MEDIA! */
    std::vector<int32_t> p4 = p3;
    p4.push_back(19);
    const uint32_t resets_before2 = g.reset_calls;
    int32_t tok_t4 = -1;
    CHECK(be_engine_v2_set_prefix_controls(eng, 0ULL, 0u) == BE_OK);
    CHECK(be_engine_v2_prefill_sampled(eng, 100ULL, p4.data(), static_cast<uint32_t>(p4.size()), &samp, &tok_t4, &st) == BE_OK);
    CHECK(g.reset_calls > resets_before2);
    CHECK(g.last_start_pos == 0u);
    CHECK(g.last_media_digest == 0ULL);
    CHECK(g.last_prefix_flags == 0u);

    be_engine_v2_destroy(eng);
    std::printf("[PASS] ABI-v2-2: C1 cross-image isolation (A->A reuses, A->B resets, B->text resets) + C11 tap capture\n");
    std::printf("ALL WAVE 32D ABI v2 TESTS PASSED!\n");
    return 0;
}
