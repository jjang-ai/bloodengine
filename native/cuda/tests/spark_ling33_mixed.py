"""Compare Ling's two grouped JANGT prefill paths with each other and with an FP64 reference, without a GPU."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import cuda_include_dir

cuda = Path(__file__).resolve().parents[1]
code = (cuda / "spark/spark_moe_3d.cuh").read_text()
ling = (cuda / "spark/spark_frontier_ling33.cuh").read_text()
assert 'std::getenv("BE_L33_PF_MIXED")' in ling, "Ling cannot select mixed tiles"


def section(start, stop):
    i = code.index(start)
    return code[i:code.index(stop, i)]


source = r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <vector>
#include <ucontext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector_functions.h>
#include "be_gguf_iq_grids.h"
#undef __shared__
#undef __device__
#undef __global__
#undef __forceinline__
#undef __launch_bounds__
#define __shared__ static
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL()
#define __ldg(p) (*(p))
using U = uint32_t;
using BF = __nv_bfloat16;
using std::min;
using std::vector;

// Run each lane to its next barrier on one CPU thread.
static dim3 blockIdx, threadIdx;
static ucontext_t scheduler, lanes[256];
static char stacks[256][16384];
static std::function<void()> work;
static int done;
void lane() { work(); ++done; }
void __syncthreads() {
    if (work) swapcontext(&lanes[threadIdx.x], &scheduler);
}
void block(std::function<void()> f) {
    work = f;
    for (U i = 0; i < 256; ++i) {
        auto& ctx = lanes[i];
        getcontext(&ctx);
        ctx.uc_stack.ss_sp = stacks[i];
        ctx.uc_stack.ss_size = sizeof stacks[i];
        ctx.uc_link = &scheduler;
        makecontext(&ctx, lane, 0);
    }
    done = 0;
    do {
        for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
            swapcontext(&scheduler, &lanes[threadIdx.x]);
        assert(done == 0 || done == 256);
    } while (!done);
    work = {};
}
U atomicAdd(U* p, U x) { U old = *p; *p += x; return old; }
U __funnelshift_r(U lo, U hi, U sh) { return ((uint64_t(hi) << 32) | lo) >> sh; }
uint4 load_u4_l1_noalloc(const uint4* p, U i) { return p[i]; }
U load_u32_l1_noalloc(const U* p, U i) { return p[i]; }
void moe3d_st_u4_cs(uint4* p, uint4 v) { *p = v; }
U pack_bf16x2_u32(float a, float b) {
    BF pair[] = {BF(a), BF(b)};
    U bits;
    memcpy(&bits, pair, 4);
    return bits;
}
float silu_f32(float x) { return x / (1.f + expf(-x)); }
float gelu_tanh_f32(float) { abort(); }
float warp_fwht32(float, U) { abort(); }

// Keep the source addresses of the 16x16 fragments. Model the same lane
// products in FP32 on both paths, without assuming GPU accumulator rounding.
void moe3d_ldmatrix_x4(U& a, U& b, U& c, U& d, const uint16_t* p) {
    uintptr_t x = uintptr_t(p);
    a = U(x); b = U(x >> 32);
    x += 8 * 136 * sizeof(*p);
    c = U(x); d = U(x >> 32);
}
float unpack(uint16_t h) {
    U bits = U(h) << 16;
    float v;
    memcpy(&v, &bits, 4);
    return v;
}
void moe3d_mma_m16n8k16_bf16(float& x, float& y, float& z, float& w,
                              U a, U b, U, U, U c, U d) {
    const U l = threadIdx.x % 32;
    const auto A = (const uint16_t*)((uintptr_t(b) << 32) | a) - (l%16)*136 - (l/16)*8;
    const auto B = (const uint16_t*)((uintptr_t(d) << 32) | c) - (l/16*8 + l%8)*136 - (l/8%2)*8;
    for (U k = 0; k < 16; ++k) {
        float a0 = unpack(A[l/4*136 + k]), a1 = unpack(A[(l/4+8)*136 + k]);
        float b0 = unpack(B[l%4*272 + k]), b1 = unpack(B[l%4*272 + 136 + k]);
        x += a0*b0; y += a0*b1; z += a1*b0; w += a1*b1;
    }
}
'''
source += section("enum Moe3DKind", "    bloodengine::spark::w15b::BeCompact")
source += section("    __host__ __device__ __forceinline__ uint32_t eff_stride_n", "\n\n") + "\n"
source += section("    __host__ __device__ __forceinline__ uint32_t eff_wpr", "    /* Safe host") + "};\n"
source += section("struct Moe3DTileDesc", "/* Deduplicated")
source += section("static __device__ __forceinline__ float moe3d_apply_act(", "\n}") + "\n}\n"
source += section("static __host__ __device__ inline bool moe3d_short_only", "/* Launch 3:")
source += section("struct Moe3DTcAcc24", "/* Wave 15B Persisting-L2 N-Slab Deterministic")
source += section("/* Single / Down Epilogue", "/* ---- 8a.")
source += section("/* ---- 8c.", "/* ---- 8d.")
source = source.replace("__shared__ __align__(16) union", "static union alignas(16)")

source += r"""
bool selected(Moe3DKind down_kind = MOE3D_JANGT) {
    struct Scratch { bool pf_mixed_jangt = false; } moe_sc;
"""
start = ling.index("        const char* pf_mixed =")
source += ling[start:ling.index("\n\n", start)]
source += r"""
    auto& sc = moe_sc;
    U E_loc = 512;
    Moe3DProj gate, up, down;
    gate.kind = up.kind = MOE3D_JANGT;
    down.kind = down_kind;
"""
source += section("    const bool mixed = sc.pf_mixed_jangt", "    err = be_launch_pdl(")
source += r"""
    return mixed;
}

struct Weights : Moe3DProj {
    vector<U> words;
    vector<float> scales;
    vector<int> cols;
    vector<__half> outliers;
    Weights(U experts, U k, U n, U rate, U seed, U offset) {
        kind = MOE3D_JANGT; E = experts; N = n; K = k;
        row_offset = offset; stride_n = n + offset;
        assert(be_jangt_resolve_rate(4096, be_jangt_words_for_rate(4096, rate), &jp));
        words.resize(E * stride_n * eff_wpr());
        for (U& v : words) v = seed = 1664525u * seed + 1013904223u;
        scales.resize(E * stride_n);
        for (U i = 0; i < scales.size(); ++i) scales[i] = (1 + i%11) * .025f;
        cols.resize(E, K-1); O = 1;
        outliers.resize(scales.size(), __half(.125f));
        d_w = words.data(); d_s = scales.data(); d_ocol = cols.data(); d_b = outliers.data();
    }
};

template<class F, class... A>
cudaError_t be_launch_pdl(int, dim3 grid, dim3, int, bool, F kernel, A... args) {
    for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
            block([&] { kernel(args...); });
    return cudaSuccess;
}

// A plain FP64 reference: read each weight from the packed words, one at a time, and multiply by hand.
// Each step starts from the kernel's own input. The allowed gap is what the format itself rounds away:
// one BF16 rounding for each weight and each stored activation, plus FP32 sums.
constexpr double BF_ROUND = 1. / 256, SUM_ROUND = 1e-5;
struct Exact { double v, room; };
struct Plain {
    U K, N;
    vector<double> m;
    Plain(const Weights& w, U rate) : K(w.K), N(w.N), m(size_t(w.E)*N*K) {
        const U W = w.eff_wpr();
        for (U e = 0; e < w.E; ++e) for (U n = 0; n < N; ++n) for (U k = 0; k < K; ++k) {
            const size_t row = size_t(e)*w.stride_n + w.row_offset + n;
            U code = 0;
            for (U i = 0; i < 12; ++i) {
                const U at = k/2*rate + i;
                if (at/32 < W) code |= (w.words[row*W + at/32] >> at%32 & 1) << i;
            }
            // Two halves come out of one product. Bits 12 and 13 of each are always set, bit 14 never.
            const U h = (code*w.jp.mul >> (k%2 ? 16 : 0) & 0x8fff) | 0x3000;
            const double v = (h >> 15 ? -1. : 1.) * (1024 + h%1024) * std::ldexp(1., int(h >> 10 & 31) - 25);
            m[(size_t(e)*N+n)*K+k] = (v - double(k%2 ? w.jp.mu1 : w.jp.mu0)) * double(k%2 ? w.jp.inv_sd1 : w.jp.inv_sd0);
        }
    }
    template<class X, class R>
    Exact dot(const Weights& w, U e, U n, const X* x, double scale, const R* raw) const {
        const size_t row = size_t(e)*w.stride_n + w.row_offset + n;
        const double by = scale * double(w.scales[row]);
        double sum = 0, size = 0;
        for (U k = 0; k < K; ++k) {
            const double v = m[(size_t(e)*N+n)*K+k] * double(float(x[k])) * by;
            sum += v; size += std::abs(v);
        }
        const double extra = w.d_ocol ? .125 * double(float(raw[K-1])) : 0.;
        return {sum + extra, size*(BF_ROUND + SUM_ROUND) + std::abs(extra)*SUM_ROUND};
    }
};
void near(double got, Exact want) { assert(std::abs(got - want.v) <= want.room + 1e-7); }

struct Output {
    vector<int> pairs;
    vector<BF> act;
    vector<float> slots, y;
};
template<bool mixed>
Output run(U M, U top, U E_loc, U first, const vector<int>& ids, bool separate, U H, U I, U rank) {
    const U n_mk = M * top, max_tiles = n_mk/96 + min(n_mk,E_loc) + 1;
    vector<int> tok(n_mk), pairs(n_mk);
    vector<float> w(n_mk), wt(n_mk);
    vector<uint16_t> le(n_mk);
    for (U p = 0; p < n_mk; ++p) w[p] = (1 + p%13) * .013f;
    vector<Moe3DTileDesc> tiles(max_tiles);
    U counts[3] = {};
    block([&] { k_moe3d_build_tiles_bm96<mixed>(ids.data(), w.data(), tok.data(), wt.data(),
        le.data(), tiles.data(), counts, M, top, E_loc, first, first+E_loc, pairs.data()); });
    vector<int> seen(counts[1]);
    assert(counts[0]+counts[2] <= max_tiles);
    for (U j = 0; j < counts[0]+counts[2]; ++j) {
        auto t = tiles[j];
        assert(t.m_len && t.m_len <= 96 && (j >= counts[0]) == (mixed && t.m_len <= 32));
        for (U r = t.slot_start; r < t.slot_start+t.m_len; ++r)
            assert(r < seen.size() && !seen[r]++ && le[r] == t.local_expert);
    }
    for (U p = 0; p < n_mk; ++p) {
        int slot = pairs[p];
        if (U(ids[p])-first >= E_loc) { assert(slot == -1); continue; }
        assert(slot >= 0 && seen.at(slot) == 1 && le[slot]+first == U(ids[p]));
        assert(tok[slot] == int(p/top) && wt[slot] == w[p]);
    }

    Weights gate(E_loc,H,I,2,11+rank,rank*I), up(E_loc,H,I,4,12+rank,(2+rank)*I);
    Weights down(E_loc,I,H,4,13+rank,0);
    if (!separate) gate.d_ocol = up.d_ocol = nullptr;
    vector<float> x(M*H), scale(n_mk);
    vector<BF> a(n_mk*H+128), b(a.size()), act(counts[1]*I+128, BF(NAN));
    for (U i = 0; i < x.size(); ++i) x[i] = (int(i%53)-26)*.031f;
    for (U i = 0; i < n_mk; ++i) {
        scale[i] = .7f + .01f*(i%31);
        for (U c = 0; c < H; ++c) {
            a[i*H+c] = BF(x[(i%M)*H+c]);
            b[i*H+c] = BF(x[(i%M)*H+c] * -.375f);
        }
    }
    vector<float> slots(counts[1]*H, NAN), y(M*H, NAN);
    U launches = 0;
    int stream = 0;
    bool enable_pdl = false;
"""
source += section("    auto launch_jangt = ", "    /* Launch 4:")
source += r'''
    auto gu = [&](auto big, auto small) {
        launch_jangt(dim3((I+63)/64,max_tiles), big, small, gate, up, a.data(), scale.data(),
            separate ? b.data() : a.data(), scale.data(), x.data(), tok.data(), tiles.data(), counts,
            act.data(), separate ? ACT_POSTSILU_CLAMP10 : ACT_SWIGLU, 10.f, 0u, U(separate), U(separate));
    };
    if (separate) gu(k_moe3d_grp_gu_jangt_tc<false,float>, k_moe3d_grp_gu_jangt_tc<false,float,32>);
    else gu(k_moe3d_grp_gu_jangt_tc<true,float>, k_moe3d_grp_gu_jangt_tc<true,float,32>);
    launch_jangt(dim3((H+127)/128,max_tiles), k_moe3d_grp_single_jangt_tc<true>,
        k_moe3d_grp_single_jangt_tc<true,32>, down, act.data(), scale.data(), act.data(),
        tok.data(), wt.data(), tiles.data(), counts, slots.data(), 2u);
    assert(launches == (mixed && n_mk >= 33 && (M > 32 || n_mk > E_loc) ? 2u : 0u));
    blockIdx.x = 0;
    for (blockIdx.y = 0; blockIdx.y < M; ++blockIdx.y)
        for (threadIdx.x = 0; threadIdx.x < H; ++threadIdx.x)
            k_moe3d_pf_combine_det(slots.data(), pairs.data(), y.data(), M, top, H);
    for (size_t i = counts[1]*I; i < act.size(); ++i) assert(std::isnan(float(act[i])));
    act.resize(counts[1]*I);
    for (BF v : act) assert(std::isfinite(float(v)));
    for (float v : slots) assert(std::isfinite(v));
    for (float v : y) assert(std::isfinite(v));
    if (counts[1]) assert(std::any_of(y.begin(), y.end(), [](float v) { return v != 0.f; }));

    const Plain pg(gate,2), pu(up,4), pd(down,4);
    vector<Exact> want(slots.size());
    for (U s = 0; s < counts[1]; ++s) {
        const U row = separate ? s : U(tok[s]);
        const float* raw = &x[size_t(tok[s])*H];
        for (U c = 0; c < I; ++c) {
            const Exact g = pg.dot(gate, le[s], c, &a[size_t(row)*H], scale[row], raw);
            Exact u = pu.dot(up, le[s], c, (separate ? b : a).data() + size_t(row)*H, scale[row], raw);
            double gated = g.v / (1 + std::exp(-g.v));
            if (separate) { gated = std::min(gated, 10.); u.v = std::max(-10., std::min(10., u.v)); }
            const double v = gated * u.v, g_room = 1.1*g.room; // SiLU is never steeper than 1.1.
            near(float(act[size_t(s)*I+c]), {v, (g_room*(std::abs(u.v)+u.room) + std::abs(gated)*u.room)*(1+BF_ROUND)
                                                + std::abs(v)*(BF_ROUND+SUM_ROUND)});
        }
        const BF* in = &act[size_t(s)*I];
        for (U c = 0; c < H; ++c) {
            Exact d = pd.dot(down, le[s], c, in, scale[s], in);
            d.v *= wt[s]; d.room = d.room*wt[s] + std::abs(d.v)*SUM_ROUND;
            near(slots[size_t(s)*H+c], want[size_t(s)*H+c] = d);
        }
    }
    for (U r = 0; r < M; ++r) for (U c = 0; c < H; ++c) {
        Exact sum{0, 0};
        for (U k = 0; k < top; ++k) if (pairs[r*top+k] >= 0) {
            const Exact& d = want[size_t(pairs[r*top+k])*H+c];
            sum.v += d.v; sum.room += d.room + std::abs(d.v)*SUM_ROUND;
        }
        near(y[size_t(r)*H+c], sum);
    }
    return {pairs, act, slots, y};
}

template<class T> void equal_bits(const vector<T>& a, const vector<T>& b) {
    assert(a.size() == b.size() && (a.empty() || !memcmp(a.data(),b.data(),a.size()*sizeof(T))));
}
void compare(U M, U E, U top, bool skew, U H=24, U I=17, U rank=0, U first=0) {
    vector<int> ids(M*top);
    for (U p = 0; p < ids.size(); ++p)
        ids[p] = skew ? (p%top ? 1+(p-p/top-1)%(E-1) : 0) : p%E;
    auto ref = run<false>(M,top,E,first,ids,skew,H,I,rank);
    auto got = run<true>(M,top,E,first,ids,skew,H,I,rank);
    equal_bits(ref.pairs,got.pairs);
    equal_bits(ref.act,got.act);
    equal_bits(ref.slots,got.slots);
    equal_bits(ref.y,got.y);
}
int main() {
    unsetenv("BE_L33_PF_MIXED");
    assert(!selected());
    setenv("BE_L33_PF_MIXED", "0", 1);
    assert(!selected());
    setenv("BE_L33_PF_MIXED", "1", 1);
    assert(selected() && !selected(MOE3D_JANGH2));
    for (U m : {17,31,32,33,95,96,97,127,128,129,137,317,1025,2047,2048,4097})
        for (bool skew : {false,true}) compare(m,64,2,skew);
    // Full fan-out, a hot expert, two tensor shards, partial and empty expert ranges.
    for (U m : {2047,2048})
        for (bool skew : {false,true}) compare(m,512,8,skew);
    for (U r : {0,1}) compare(97,16,4,true,137,128,r);
    compare(31,16,4,true);
    compare(96,64,2,true,24,17,0,32);
    compare(31,64,2,true,24,17,0,64);
}
'''
with TemporaryDirectory() as directory:
    exe = Path(directory) / "mixed"
    subprocess.run(["c++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-fsanitize=alignment,bounds",
                    "-fno-sanitize-recover=all", "-I" + str(cuda_include_dir()),
                    "-I" + str(cuda.parent / "common"), "-x", "c++", "-", "-o", exe], input=source, text=True, check=True)
    subprocess.run([exe], check=True)
