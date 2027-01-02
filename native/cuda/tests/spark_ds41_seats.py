"""CPU test: several DeepSeek V4.1 chats in one pass end exactly like each chat alone, one word at a time.

The seat code (switching, forward_seats, check_seats, snapshot, roll-back, reset) is the real text of
spark_frontier_ds41.cuh. The model is a toy whose next word depends on everything a seat must keep: 128-token
rings, both key/value pools, the odd-token carry and the Engram history. Run: python3 tests/spark_ds41_seats.py
"""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

SPARK = Path(__file__).resolve().parents[1] / "spark"
RT = (SPARK / "spark_frontier_ds41.cuh").read_text()
DS = (SPARK / "spark_ds41.cuh").read_text()


def cut(text, a, b, last=False):
    i = text.index(a)
    return text[i:text.index(b, i) + (len(b) if last else 0)]


NUMS = "".join(x + "\n" for x in re.findall(r"^inline constexpr int\s+k\w+\s*=[^;]*;", "\n".join(DS.split("\n")[:200]), re.M))
META = cut(DS, "struct alignas(16) Ds41GraphStepMeta", "};", True) + cut(DS, "struct Ds41SwaRingPtrs", "};", True) + cut(DS, "struct Ds41Ratio2CarryPtrs", "};", True)
POOL = cut(RT, "    struct KvPool {", "\n    };", True)
SEATS = cut(RT, "    struct SeatMem {", "    /* seat-attention */")
CODE = (cut(RT, "    /* seat-forward */", "    /* END seat-forward */") + cut(RT, "    /* seat-check */", "    /* END seat-check */")
        + cut(RT, "    /* Save 40-layer SWA-128 slots", "    /* 0-ULP Greedy Verify")
        + cut(RT, "    void build_step_meta(", "    bool forward_rows(") + cut(RT, "    void reset_state(be_engine* e) {", "    /* ====="))
CODE += cut(RT, "    void dspark_sync_win_from_taps(", "\n    }\n", True)
CODE = re.sub(r"(k_\w+)<<<.*?>>>\(", r"host_\1(", CODE, flags=re.S)
CODE = re.sub(r"bloodengine::spark::ds41_rt::ds41_rt_pdl\(e->stream, dim3\([^;]*?\), dim3\(\d+\), 0, (k_\w+),", r"host_\1(", CODE)

PROGRAM = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "spark_ds41_seats.h"
#include "spark_copy_draft.h"
typedef float __nv_bfloat16;
typedef void* cudaStream_t;
typedef int cudaError_t;
enum { cudaSuccess, cudaBad, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaHostAllocDefault };
static long g_live = 0, g_fail_in = -1; static size_t g_bytes = 0;
template <class T> int cudaMalloc(T** p, size_t n) {
    if (g_fail_in == 0) { *p = nullptr; return cudaBad; }
    if (g_fail_in > 0) --g_fail_in;
    *p = static_cast<T*>(std::malloc(n)); std::memset(*p, 0x5a, n); ++g_live; g_bytes += n; return cudaSuccess;
}
int cudaFree(void* p) { std::free(p); --g_live; return cudaSuccess; }
template <class T> int cudaHostAlloc(T** p, size_t n, int) { return cudaMalloc(p, n); }
int cudaFreeHost(void* p) { return cudaFree(p); }
int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); return cudaSuccess; }
int cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t) { std::memcpy(d, s, n); return cudaSuccess; }
int cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
namespace bloodengine::spark::int4_mla_kv { struct MlaInt4CkvRow { char b[288]; }; }
namespace bloodengine::spark::ds41_rt {}
namespace bloodengine::spark::ds41 {
NUMS
META
}
struct BeMatrix {};
struct be_engine {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(1);
    int32_t tok_in[16], argmax[16]; int32_t* d_tok_in = tok_in; int32_t* d_argmax = argmax;
    float norm[64]; float* d_norm = norm; uint32_t cur_launches = 0;
    bool is_eos(int32_t t, int32_t eos) const { return t == eos; }
};
static bool check_roce_synced(be_engine*, const char*) { return true; }
static void invalidate_fp8_x_cache(be_engine*) {}
using namespace bloodengine::spark;
using namespace bloodengine::spark::ds41;
static void run_lm_head_argmax(be_engine* e, const float* x, uint32_t m) { for (uint32_t i = 0; i < m; ++i) e->argmax[i] = int32_t(x[i * 4]); }
static void host_k_eng_bf16_to_f32(const float* a, float* b, size_t n) { std::memcpy(b, a, n * 4); }
static void host_k_ds41_swa_ring_snapshot_batch(Ds41SwaRingPtrs p, float* snap, int nl, int pos, int off, int n, int stride, int restore) {
    for (int l = 0; l < nl; ++l) for (int r = off; r < off + n; ++r) {
        float* a = p.ring[l] + size_t((pos + r) & (kSwaWindow - 1)) * kHeadDim; float* b = snap + size_t(l * stride + r) * kHeadDim;
        std::memcpy(restore ? a : b, restore ? b : a, kHeadDim * 4);
    }
}
static void host_k_ds41_restore_ratio2_carry(Ds41Ratio2CarryPtrs p, int row, int pos) {
    for (int s = 0; s < 3; ++s) {
        std::memcpy(p.carry_ckv[s], p.saved_ckv[s] + size_t(row) * kHeadDim, kHeadDim * 4);
        std::memcpy(p.carry_cgate[s], p.saved_cgate[s] + size_t(row) * kHeadDim, kHeadDim * 4); *p.carry_pos[s] = pos;
    }
}
constexpr uint32_t CAP = 400, NL = 3;
struct Ds41Runtime {
    static constexpr uint32_t kVerifyMaxRows = 16u;
POOL
    struct Layer { __nv_bfloat16* d_swa_ring = nullptr; };
    KvPool kv_pools[kNumKvSources]; std::vector<Layer> layers;
    bool loaded = true, use_int4_mla_kv = false, engram_active = true, dspark_loaded = true;
    uint32_t copy_rows = 16, tp_ws = 1, h_loc = 64, head_dim = kHeadDim, hidden_size = 4, num_layers = NL, max_seq_len = CAP, dsp_num_layers = 1;
    int32_t engram_pad_id = 7, engram_hist_prev3[3]{7, 7, 7}, verify_saved_prev3[3]{}, dsp_win_last_pos = -1, dsp_win_valid = 0;
    float *d_dsp_taps = nullptr, *d_dsp_win = nullptr, *d_swa_snap = nullptr, *d_branch_f32 = nullptr, *d_verify_ckv_save[3]{}, *d_verify_cgate_save[3]{};
    float x_norm[64]; float* d_x_norm_bf16 = x_norm;
    void dsp_reset_adaptive() {}
    struct EditCopy { int32_t committed_pos = -1; void reset() {} void reset_sequence() {} } *edit_copy_drafter = nullptr; /* Eric's copier and staged rings, not used here */
    std::vector<EditCopy> staged_swa128;
    std::vector<int> pending_vis_spans; bool batch_rt_ready = false; /* the paged batched step has its own memory, not used here either */
    struct { struct { uint32_t slot_cap = 0; void reset_slot_host(uint32_t) {} void sync_page_tables_to_gpu(cudaStream_t) {} } kv_pool; struct { void reset_slot(uint32_t) {} } dspark_coord; } batch_rt;
    struct { void reset_sequence() {} } strata_pool; bool strata_enabled = false, strata_prefill_dirty = false; std::vector<uint32_t> strata_prefill_hist;
SEATS
CODE
    template <class T> void get(T*& p, size_t n) { cudaMalloc(&p, n * sizeof(T)); std::memset(p, 0, n * sizeof(T)); }
    Ds41Runtime() {
        for (int s = 0; s < kNumKvSources; ++s) {
            auto& k = kv_pools[s]; k.ratio = s < 3 ? 2 : 1; k.cap = CAP;
            get(k.d_kv_bf16, size_t(CAP) * kHeadDim); get(k.d_ik_fp4, size_t(CAP) * kIndexKeyBytes);
            if (s < 3) { get(k.d_carry_ckv, kHeadDim); get(k.d_carry_cgate, kHeadDim); get(k.d_carry_pos, 1); get(d_verify_ckv_save[s], 16 * kHeadDim); get(d_verify_cgate_save[s], 16 * kHeadDim); }
        }
        layers.resize(NL); for (auto& l : layers) get(l.d_swa_ring, size_t(kSwaWindow) * kHeadDim);
        get(d_swa_snap, size_t(40) * 16 * kHeadDim); get(d_dsp_taps, size_t(kSwaWindow) * 12); get(d_dsp_win, size_t(kSwaWindow) * kHeadDim);
    }
    ~Ds41Runtime() {
        free_seats();
        for (auto& k : kv_pools) { cudaFree(k.d_kv_bf16); cudaFree(k.d_ik_fp4); if (k.d_carry_ckv) { cudaFree(k.d_carry_ckv); cudaFree(k.d_carry_cgate); cudaFree(k.d_carry_pos); } }
        for (int s = 0; s < 3; ++s) { cudaFree(d_verify_ckv_save[s]); cudaFree(d_verify_cgate_save[s]); }
        for (auto& l : layers) cudaFree(l.d_swa_ring);
        cudaFree(d_swa_snap); cudaFree(d_dsp_taps); cudaFree(d_dsp_win);
    }
    void dspark_commit_taps(be_engine*, uint32_t pos, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) d_dsp_win[size_t((pos + i) & 127) * kHeadDim] = d_dsp_taps[size_t((pos + i) & 127) * 12];
        dsp_win_last_pos = int32_t(pos + n - 1); dsp_win_valid = std::min<int32_t>(128, dsp_win_valid + int32_t(n));
    }
    static float val(int32_t t, uint32_t p, uint32_t k) { return float((uint32_t(t) * 31u + p * 17u + k * 7u) % 127u + 1u); }
    /* One chat's rows, in the real order: compress, read, then commit the ring. */
    void part(const Ds41GraphStepMeta& m, const int32_t* tok, uint32_t row0, std::vector<float*> ring, SeatMem::Pool* pool, const int32_t* hist, float* taps) {
        const uint32_t pos = uint32_t(m.start_pos), n = uint32_t(m.m_rows);
        for (int s = 0; s < 3; ++s) for (uint32_t r = 0; r < n; ++r) {
            d_verify_ckv_save[s][size_t(row0 + r) * kHeadDim + 511] = val(tok[r], pos + r, 50 + s);
            d_verify_cgate_save[s][size_t(row0 + r) * kHeadDim] = val(tok[r], pos + r, 60 + s);
        }
        for (int s = 0; s < kNumKvSources; ++s) for (int i = 0; i < m.kv_n_out[s]; ++i) {
            float v;
            if (s == 3) v = val(tok[i], pos + i, 53);
            else {
                const int b = 2 * i + 1 - m.kv_in_carry[s];
                v = val(tok[b], pos + b, 50 + s) + (b == 0 ? pool[s].carry_ckv[511] * 2 + pool[s].carry_cgate[0] + float(*pool[s].carry_pos) : val(tok[b - 1], pos + b - 1, 50 + s) * 2 + val(tok[b - 1], pos + b - 1, 60 + s) + float(pos + b - 1));
            }
            pool[s].kv_bf16[size_t(m.kv_comp_start[s] + i) * kHeadDim + 3] = v;
        }
        for (int s = 0; s < 3; ++s) if (m.kv_out_carry[s]) {
            pool[s].carry_ckv[511] = val(tok[n - 1], pos + n - 1, 50 + s); pool[s].carry_cgate[0] = val(tok[n - 1], pos + n - 1, 60 + s); *pool[s].carry_pos = int32_t(pos + n - 1);
        }
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t p = pos + r; uint64_t h = uint64_t(tok[r]) * 1000003u + p;
            for (uint32_t l = 0; l < NL; ++l) for (uint32_t q = p > 127 ? p - 127 : 0; q < p; ++q)
                h = h * 1099511628211ull + uint64_t(q >= pos ? val(tok[q - pos], q, l) : ring[l][size_t(q & 127) * kHeadDim + 9]);
            for (int s = 0; s < kNumKvSources; ++s) for (uint32_t i = 0; i < (s == 3 ? p + 1 : (p + 1) / 2); ++i) h = h * 1099511628211ull + uint64_t(pool[s].kv_bf16[size_t(i) * kHeadDim + 3]);
            for (int k = 2; k >= 0; --k) h = h * 31 + uint64_t(int(r) - 1 - k >= 0 ? tok[int(r) - 1 - k] : hist[3 + int(r) - 1 - k]);
            x_norm[(row0 + r) * 4] = float((h >> 20) % 50u);
            taps[size_t(p & 127) * 12] = val(tok[r], p, 90);
        }
        for (uint32_t l = 0; l < NL; ++l) for (uint32_t r = 0; r < n; ++r) ring[l][size_t((pos + r) & 127) * kHeadDim + 9] = val(tok[r], pos + r, l);
    }
    bool fail_next = false;
    bool forward_rows(be_engine* e, const int32_t* d, const int32_t* h, uint32_t M, uint32_t pos, const int32_t*, bool) {
        if (!seat_batch || std::memcmp(d, h, M * 4) || e == nullptr) return false;
        if (fail_next) { fail_next = false; return false; }
        uint32_t mx = 0;
        for (size_t i = 0; i < seat_batch->parts.size(); ++i) {
            const auto& p = seat_batch->parts[i]; auto& s = seats[p.seat]; mx = std::max(mx, p.pos);
            for (uint32_t r = 0; r < p.rows; ++r) if (d_seat_row_pos[p.row0 + r] != int32_t(p.pos + r) || h[p.row0 + r] != p.tokens[r]) std::abort();
            part(d_seat_meta[i], p.tokens, p.row0, s.ring, s.pool, s.hist3, s.taps);
        }
        return mx == pos;
    }
};
/* One chat alone, by the plainest possible code: what every seat is measured against. */
static uint64_t digest(Ds41Runtime& rt, be_engine& e, uint32_t seat, uint32_t pos) {
    if (!rt.use_seat(&e, seat)) std::abort();
    uint64_t h = 5; auto mix = [&](double v) { h = h * 1099511628211ull + uint64_t(int64_t(v) + 9); };
    for (auto& l : rt.layers) for (uint32_t q = pos > 127 ? pos - 127 : 0; q < pos; ++q) mix(l.d_swa_ring[size_t(q & 127) * kHeadDim + 9]);
    for (int s = 0; s < 4; ++s) {
        auto& k = rt.kv_pools[s]; mix(k.comp_len); mix(k.has_carry);
        for (uint32_t i = 0; i < k.comp_len; ++i) mix(k.d_kv_bf16[size_t(i) * kHeadDim + 3]);
        if (k.has_carry) { mix(k.d_carry_ckv[511]); mix(k.d_carry_cgate[0]); mix(*k.d_carry_pos); }
    }
    for (int k = 0; k < 3; ++k) mix(rt.engram_hist_prev3[k]);
    mix(rt.dsp_win_last_pos); mix(rt.dsp_win_valid);
    for (uint32_t q = pos > 127 ? pos - 127 : 0; q < pos; ++q) mix(rt.d_dsp_win[size_t(q & 127) * kHeadDim]);
    return h;
}
struct Chat { std::vector<int32_t> words; std::vector<uint64_t> dig; };
#define NEED(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    {
        constexpr uint32_t LEN = 330, N = 6; be_engine e; Ds41Runtime rt; std::mt19937 g(1);
        Chat want[N];
        for (uint32_t c = 0; c < N; ++c) { /* alone: one seat, one row, one word at a time */
            Ds41Runtime one; int32_t t = int32_t(c + 11);
            for (uint32_t p = 0; p < LEN; ++p) {
                want[c].words.push_back(t); want[c].dig.push_back(digest(one, e, 0, p));
                SeatBatch b; b.rows = 1; b.parts = {{0, p, 1, 0, &t}}; uint32_t me = 1; SeatOut o;
                NEED(one.check_seats(&e, b, -1, &me, &o)); NEED(o.n_emit == 1); t = o.bonus;
            }
        }
        { /* After a prompt nothing is in the drafter's window yet. The first shared step must read it all in. */
            Ds41Runtime late; uint32_t p = 0;
            for (; p < 200; ++p) {
                int32_t t = want[0].words[p]; SeatBatch b; b.rows = 1; b.parts = {{0, p, 1, 0, &t}}; uint32_t me = 1; SeatOut o;
                if (p == 199) { NEED(digest(late, e, 0, p) == want[0].dig[p]); late.dsp_win_last_pos = -1; std::memset(late.d_dsp_win, 0, size_t(128) * kHeadDim * 4); }
                NEED(late.check_seats(&e, b, -1, &me, &o));
            }
            NEED(digest(late, e, 0, p) == want[0].dig[p]);
        }
        uint32_t seat_of[N] = {0, 5, 2, 9, 1, 127}, pos[N]{}, resets = 0, refused = 0, right = 0;
        for (int step = 0; step < 1000; ++step) {
            uint32_t order[N]; for (uint32_t i = 0; i < N; ++i) order[i] = i;
            std::shuffle(order, order + N, g);
            SeatBatch b; std::vector<std::vector<int32_t>> tok(N); uint32_t me[N], who[N], k = 0, n = 1 + g() % N;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t c = order[i];
                if (pos[c] + 9 > LEN || g() % 300 == 0) { /* this chat ends and its seat is used again */
                    NEED(rt.use_seat(&e, seat_of[c])); rt.reset_state(&e); pos[c] = 0; ++resets;
                }
                uint32_t rows = 1 + g() % 8; if (b.rows + rows > 16) rows = 16 - b.rows; if (!rows) break;
                const uint32_t good = g() % 9;
                for (uint32_t r = 0; r < rows; ++r) tok[i].push_back(want[c].words[pos[c] + r] + (r > good ? 1 : 0));
                b.parts.push_back({seat_of[c], pos[c], rows, b.rows, tok[i].data()}); b.rows += rows; who[k] = c; me[k++] = rows;
            }
            const uint32_t live = g() % N; NEED(rt.use_seat(&e, seat_of[live])); SeatOut o[N];
            if (g() % 50 == 0) { rt.fail_next = true; NEED(!rt.forward_seats(&e, b)); NEED(rt.seat_batch == nullptr && rt.live_seat == seat_of[live]); }
            const int32_t eos = g() % 2 ? -1 : int32_t(g() % 50);
            NEED(rt.check_seats(&e, b, eos, me, o)); NEED(rt.live_seat == seat_of[live]);
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t c = who[i]; NEED(o[i].n_emit >= 1 && o[i].n_emit <= me[i] && o[i].drafted == me[i] - 1);
                for (uint32_t j = 0; j < o[i].n_emit; ++j) NEED(o[i].emitted[j] == want[c].words[pos[c] + 1 + j]);
                pos[c] += o[i].n_emit; NEED(o[i].bonus == want[c].words[pos[c]]);
                right += o[i].accepted; refused += o[i].drafted - o[i].accepted;
            }
            for (uint32_t c = 0; c < N; ++c) NEED(digest(rt, e, seat_of[c], pos[c]) == want[c].dig[pos[c]]);
        }
        /* no memory for a new seat: everything else stays as it was */
        NEED(rt.use_seat(&e, 5));
        /* seat_bytes() is what one more chat really takes (carry positions, 4 bytes each, aside) */
        g_bytes = 0; NEED(rt.use_seat(&e, 32)); NEED(g_bytes > 1000 && g_bytes - rt.seat_bytes() <= 4 * kNumKvSources); NEED(rt.use_seat(&e, 5));
        const long before = g_live;
        for (long f = 0; f < 20; ++f) { g_fail_in = f; NEED(!rt.use_seat(&e, 33)); g_fail_in = -1; NEED(rt.live_seat == 5 && g_live == before); }
        NEED(digest(rt, e, seat_of[1], pos[1]) == want[1].dig[pos[1]]);
        /* bad batches are refused and change nothing */
        NEED(!rt.use_seat(&e, kSeatMaxChats));
        int32_t t = 1; SeatBatch b; b.rows = 2; b.parts = {{5, pos[1], 1, 0, &t}, {5, pos[1], 1, 1, &t}}; NEED(!rt.forward_seats(&e, b));
        b.parts = {{5, CAP, 1, 0, &t}}; b.rows = 1; NEED(!rt.forward_seats(&e, b)); NEED(digest(rt, e, 5, pos[1]) == want[1].dig[pos[1]]);
        rt.reset_all_seats(&e); NEED(rt.live_seat == 0);
        for (uint32_t c = 0; c < N; ++c) NEED(digest(rt, e, seat_of[c], 0) == want[c].dig[0]);
        std::printf("1000 passes, %u guesses right, %u refused, %u chats restarted\n", right, refused, resets);
    }
    NEED(g_live == 0);
    std::puts("PASS"); return 0;
}
"""


def run(code, seats=SEATS):
    src = PROGRAM
    for k, v in (("NUMS", NUMS), ("META", META), ("POOL", POOL), ("SEATS", seats), ("CODE", code)):
        src = src.replace("\n" + k + "\n", "\n" + v + "\n")
    with TemporaryDirectory() as d:
        (Path(d) / "t.cpp").write_text(src)
        subprocess.run(["c++", "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined", "-I", SPARK, f"{d}/t.cpp", "-o", f"{d}/t"], check=True)
        return subprocess.run([f"{d}/t"], capture_output=True, text=True)


def broken(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new)


r = run(CODE)
print(r.stdout[-400:], r.stderr[-1500:], sep="")
assert r.returncode == 0 and "PASS" in r.stdout
# The test must notice each of these faults.
for name, code in (
        ("carry taken from the wrong row", broken(CODE, "static_cast<int>(row0 + acc)", "static_cast<int>(acc)")),
        ("no Engram history kept", broken(CODE, "verify_saved_prev3[k] = old_hist[i][k]", "verify_saved_prev3[k] = 0 * old_hist[i][k]")),
        ("rings saved at row 0", CODE.replace("d_swa_snap + static_cast<size_t>(row0) * kHeadDim", "d_swa_snap")),
        ("no roll-back", broken(CODE, "if (commit_n < p.rows) {", "if (false) {"))):
    f = run(code)
    assert f.returncode != 0, f"not noticed: {name}"
    print("noticed:", name)
