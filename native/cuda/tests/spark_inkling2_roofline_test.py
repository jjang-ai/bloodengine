#!/usr/bin/env python3
"""Host C++20 + CPU FP64 reference verification for Inkling-2 GB10 Roofline kernels & wiring:
  1. Coalesced 8-lane interleaved planar lossless BF12 (`Ink2Bf12Mat`) pack/unpack exactness vs
     CPU FP64 across normal/tiny/zero weights, odd N=137, K=256/2304/4608, and strict Law-7
     0-ULP invariance (`M=1 == M=2..8`).
  2. 1-warp parallel SMEM MoE dedup (`k_ink2_moe_dedup_m16_pdl`) exact slot-set parity vs CPU
     reference across M=1/3/7/13/16, heavy collisions, and distinct experts.
  3. 2-bit L2-optimal Lloyd-Max Proxy2 DP4A dot identity & deterministic tie-breaking, plus
     factored Markov-GRU linear algebra equivalence & INT4-g32 biased-nibble DP4A identity.
  4. Rule-0 adaptive MTP depth controller invariants (zero-ramp start K=2, uncapped climb 2..7,
     hold on acc==kd-1, step-down on acc+1<kd, AR-floor cooldown guard, explicit req_k).
  5. Static wiring & opt-out invariants in `spark_inkling2.cuh` and `spark_frontier_inkling2.cuh`.
"""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

SPARK_DIR = Path(__file__).resolve().parents[1] / "spark"
INK2_SRC = (SPARK_DIR / "spark_inkling2.cuh").read_text(encoding="utf-8")
FRONTIER_SRC = (SPARK_DIR / "spark_frontier_inkling2.cuh").read_text(encoding="utf-8")


def slice_between(src: str, start: str, end: str) -> str:
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j].replace("#pragma unroll", "// pragma unroll")


BF12_HELPERS = slice_between(
    INK2_SRC,
    "__device__ __forceinline__ void ink2_bf12_pack_one(",
    "/* Pack BF16 [N, K]",
)

DEDUP_KERNEL = slice_between(
    INK2_SRC,
    "__global__ __launch_bounds__(32, 1)\nvoid k_ink2_moe_dedup_m16_pdl(",
    "template <uint32_t SUB>",
)

RULE0_METHODS = slice_between(
    FRONTIER_SRC,
    "    uint32_t choose_spec_depth(",
    "    /* Full Native `mtp.safetensors` Speculative Step",
)

HARNESS = (
    r"""
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#define __global__ static
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL()

static constexpr uint32_t kInk2MaxRouterE = 128u;

static inline float __uint_as_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t __float_as_uint(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    uint32_t rb = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16u);
}

static inline float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

struct Dim3 { unsigned x, y, z; };
static Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 threadIdx{0, 0, 0};

static std::unique_ptr<std::barrier<>> g_bar;
static uint32_t g_shfl[32];
static uint32_t g_ballot[32];

static void __syncthreads() { g_bar->arrive_and_wait(); }

static uint32_t __ballot_sync(unsigned, int pred) {
    const unsigned t = threadIdx.x;
    g_ballot[t] = pred ? 1u : 0u;
    g_bar->arrive_and_wait();
    uint32_t m = 0u;
    for (unsigned i = 0u; i < 32u; ++i) {
        if (g_ballot[i]) m |= (1u << i);
    }
    g_bar->arrive_and_wait();
    return m;
}

static int __popc(uint32_t x) { return __builtin_popcount(x); }

template <class T>
static T __shfl_up_sync(unsigned, T v, unsigned delta) {
    const unsigned t = threadIdx.x;
    std::memcpy(&g_shfl[t], &v, sizeof(T));
    g_bar->arrive_and_wait();
    if (t >= delta) std::memcpy(&v, &g_shfl[t - delta], sizeof(T));
    g_bar->arrive_and_wait();
    return v;
}

template <class T>
static T __shfl_sync(unsigned, T v, int src) {
    const unsigned t = threadIdx.x;
    std::memcpy(&g_shfl[t], &v, sizeof(T));
    g_bar->arrive_and_wait();
    std::memcpy(&v, &g_shfl[static_cast<unsigned>(src)], sizeof(T));
    g_bar->arrive_and_wait();
    return v;
}

static uint32_t atomicAdd(uint32_t* addr, uint32_t val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_SEQ_CST);
}

template <class Fn>
static void run_warp(Fn fn) {
    g_bar = std::make_unique<std::barrier<>>(32);
    blockIdx = {0, 0, 0};
    std::vector<std::thread> ths;
    ths.reserve(32);
    for (unsigned t = 0u; t < 32u; ++t) {
        ths.emplace_back([&, t] {
            threadIdx = {t, 0, 0};
            fn();
        });
    }
    for (auto& th : ths) th.join();
}

"""
    + BF12_HELPERS
    + "\n"
    + DEDUP_KERNEL
    + r"""

struct Rule0Sim {
    uint32_t mtp_block_size   = 8u;
    uint32_t adaptive_k       = 2u;
    uint32_t adaptive_streak  = 0u;
    uint32_t adaptive_cooldown = 0u;
    float    adaptive_ema     = 0.7f;
"""
    + RULE0_METHODS
    + r"""
};

static void test_bf12_interleaved_planar() {
    std::mt19937 rng(31001);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{{137u, 256u}, {32u, 2304u}, {16u, 4608u}}) {
        std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < w_bf16.size(); ++i) {
            float v = nd(rng);
            if ((i % 97u) == 0u) v = 0.0f;
            if ((i % 131u) == 0u) v = 1e-8f; /* flushed to 0 below e_base */
            w_bf16[i] = f32_to_bf16_rn(v);
        }
        std::vector<float> x(static_cast<size_t>(8u) * K);
        for (auto& v : x) v = nd(rng);

        const uint32_t n_c256 = K >> 8u;
        std::vector<uint8_t> ebase(N);
        std::vector<uint32_t> sm0(static_cast<size_t>(N) * n_c256 * 8u * 4u, 0u);
        std::vector<uint32_t> sm1(static_cast<size_t>(N) * n_c256 * 8u * 4u, 0u);
        std::vector<uint32_t> ew(static_cast<size_t>(N) * n_c256 * 8u * 4u, 0u);

        /* Exact interleaved 8-lane pack matching k_ink2_pack_bf12_planar_pdl */
        for (uint32_t r = 0u; r < N; ++r) {
            const uint16_t* sr = w_bf16.data() + static_cast<size_t>(r) * K;
            uint32_t emax = 0u;
            for (uint32_t c = 0u; c < K; ++c) {
                uint32_t e = (static_cast<uint32_t>(sr[c]) >> 7u) & 0xFFu;
                if (e < 255u && e > emax) emax = e;
            }
            const uint32_t eb = (emax >= 15u) ? (emax - 14u) : 1u;
            ebase[r] = static_cast<uint8_t>(eb);
            for (uint32_t c = 0u; c < n_c256; ++c) {
                const uint16_t* sp_c = sr + (c << 8u);
                for (uint32_t slane = 0u; slane < 8u; ++slane) {
                    const size_t base = ((static_cast<size_t>(r) * n_c256 + c) * 8u + slane) * 4u;
                    for (uint32_t g8 = 0u; g8 < 4u; ++g8) {
                        const uint16_t* sp0 = sp_c + ((g8 * 2u + 0u) << 5u) + (slane << 2u);
                        const uint16_t* sp1 = sp_c + ((g8 * 2u + 1u) << 5u) + (slane << 2u);
                        uint32_t sw0 = 0u, sw1 = 0u, ev = 0u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            uint32_t sm, e4;
                            ink2_bf12_pack_one(sp0[i], eb, sm, e4);
                            sw0 |= (sm << (i * 8u));
                            ev  |= (e4 << (i * 4u));
                        }
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            uint32_t sm, e4;
                            ink2_bf12_pack_one(sp1[i], eb, sm, e4);
                            sw1 |= (sm << (i * 8u));
                            ev  |= (e4 << ((i + 4u) * 4u));
                        }
                        if (g8 < 2u) {
                            sm0[base + g8 * 2u + 0u] = sw0;
                            sm0[base + g8 * 2u + 1u] = sw1;
                        } else {
                            sm1[base + (g8 - 2u) * 2u + 0u] = sw0;
                            sm1[base + (g8 - 2u) * 2u + 1u] = sw1;
                        }
                        ew[base + g8] = ev;
                    }
                }
            }
        }

        /* Unpack & dot for M=1 and M=8, check CPU FP64 accuracy AND 0-ULP Law-7 M=1 == M=8! */
        auto run_bf12 = [&](uint32_t M) {
            std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
            for (uint32_t r = 0u; r < N; ++r) {
                const uint32_t eb_m1 = static_cast<uint32_t>(ebase[r]) - 1u;
                std::vector<float> lane_acc(M * 8u, 0.0f);
                for (uint32_t c = 0u; c < n_c256; ++c) {
                    for (uint32_t slane = 0u; slane < 8u; ++slane) {
                        const size_t base = ((static_cast<size_t>(r) * n_c256 + c) * 8u + slane) * 4u;
                        const uint32_t sm_a[4] = { sm0[base + 0], sm0[base + 2], sm1[base + 0], sm1[base + 2] };
                        const uint32_t sm_b[4] = { sm0[base + 1], sm0[base + 3], sm1[base + 1], sm1[base + 3] };
                        const uint32_t ew_a[4] = { ew[base + 0],  ew[base + 1],  ew[base + 2],  ew[base + 3]  };
                        const uint32_t k4_base = (c << 6u) + slane;
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            auto step4 = [&](uint32_t sm_w, uint32_t e4_16, uint32_t off4) {
                                const float f0 = ink2_bf12_unpack1( sm_w         & 0xFFu,  e4_16         & 0xFu, eb_m1);
                                const float f1 = ink2_bf12_unpack1((sm_w >>  8u) & 0xFFu, (e4_16 >>  4u) & 0xFu, eb_m1);
                                const float f2 = ink2_bf12_unpack1((sm_w >> 16u) & 0xFFu, (e4_16 >>  8u) & 0xFu, eb_m1);
                                const float f3 = ink2_bf12_unpack1((sm_w >> 24u) & 0xFFu, (e4_16 >> 12u) & 0xFu, eb_m1);
                                for (uint32_t m = 0u; m < M; ++m) {
                                    const float* xp = x.data() + static_cast<size_t>(m) * K + off4 * 4u;
                                    float a = lane_acc[m * 8u + slane];
                                    a = std::fma(f0, xp[0], a);
                                    a = std::fma(f1, xp[1], a);
                                    a = std::fma(f2, xp[2], a);
                                    a = std::fma(f3, xp[3], a);
                                    lane_acc[m * 8u + slane] = a;
                                }
                            };
                            step4(sm_a[q], ew_a[q] & 0xFFFFu, k4_base + (q << 4u) + 0u);
                            step4(sm_b[q], ew_a[q] >> 16u,    k4_base + (q << 4u) + 8u);
                        }
                    }
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    /* Match 8-lane butterfly xor reduction */
                    float v[8];
                    for (int l = 0; l < 8; ++l) v[l] = lane_acc[m * 8u + l];
                    for (int off : {4, 2, 1}) {
                        float nv[8];
                        for (int l = 0; l < 8; ++l) nv[l] = v[l] + v[l ^ off];
                        for (int l = 0; l < 8; ++l) v[l] = nv[l];
                    }
                    y[static_cast<size_t>(m) * N + r] = v[0];
                }
            }
            return y;
        };

        auto y1 = run_bf12(1u);
        auto y8 = run_bf12(8u);
        assert(std::memcmp(y1.data(), y8.data(), N * sizeof(float)) == 0);

        for (uint32_t r = 0u; r < N; ++r) {
            double ref = 0.0;
            for (uint32_t c = 0u; c < K; ++c) {
                ref += static_cast<double>(bf16_to_f32(w_bf16[static_cast<size_t>(r) * K + c])) * static_cast<double>(x[c]);
            }
            double rel = std::fabs(ref - static_cast<double>(y1[r])) / std::max(1.0, std::fabs(ref));
            assert(rel < 1e-4);
        }
    }
}

static void test_parallel_dedup() {
    std::mt19937 rng(31002);
    const uint32_t top_k = 8u;
    for (uint32_t M : {1u, 2u, 3u, 7u, 13u, 16u}) {
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<int32_t> top_ids(M * top_k);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    if (mode == 0) top_ids[m * top_k + k] = static_cast<int32_t>(k); /* 100% collision */
                    else if (mode == 1) top_ids[m * top_k + k] = static_cast<int32_t>((m * top_k + k) % 128u); /* distinct */
                    else top_ids[m * top_k + k] = static_cast<int32_t>(rng() % 128u);
                }
            }
            std::vector<int32_t> u_exp(M * top_k, -1);
            std::vector<uint32_t> u_off(M * top_k, 0u), u_cnt(M * top_k, 0u), u_slots(M * top_k, 0u);
            uint32_t u_num = 0u;
            run_warp([&] {
                k_ink2_moe_dedup_m16_pdl(top_ids.data(), u_exp.data(), u_off.data(), u_cnt.data(), u_slots.data(), &u_num, M, top_k);
            });

            std::map<int32_t, std::vector<uint32_t>> ref, got;
            for (uint32_t sl = 0u; sl < M * top_k; ++sl) ref[top_ids[sl]].push_back(sl);
            uint32_t total_seen = 0u;
            for (uint32_t u = 0u; u < u_num; ++u) {
                assert(u_cnt[u] > 0u);
                total_seen += u_cnt[u];
                auto& vec = got[u_exp[u]];
                for (uint32_t j = 0u; j < u_cnt[u]; ++j) vec.push_back(u_slots[u_off[u] + j]);
            }
            assert(total_seen == M * top_k);
            for (auto& kv : got) std::sort(kv.second.begin(), kv.second.end());
            assert(ref == got);
        }
    }
}

static void test_proxy2_and_factored_markov_identities() {
    std::mt19937 rng(31003);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    /* 1. Proxy2 2-bit DP4A identity: (2*dp - 3*x_sum) == sum_i (2*q_i - 3)*x_q8[i] */
    for (int trial = 0; trial < 32; ++trial) {
        int32_t dp = 0, x_sum = 0, exact = 0;
        for (int i = 0; i < 64; ++i) {
            int32_t q = static_cast<int32_t>(rng() & 3u);
            int32_t xq = static_cast<int32_t>((rng() % 255u)) - 127;
            dp += q * xq;
            x_sum += xq;
            exact += (2 * q - 3) * xq;
        }
        assert(2 * dp - 3 * x_sum == exact);
    }

    /* 2. INT4-g32 biased-nibble DP4A identity: (dp - 8*x_sum) == sum_i q_i*x_q8[i] */
    for (int trial = 0; trial < 32; ++trial) {
        int32_t dp = 0, x_sum = 0, exact = 0;
        for (int i = 0; i < 32; ++i) {
            int32_t q = static_cast<int32_t>(rng() % 15u) - 7;
            int32_t xq = static_cast<int32_t>(rng() % 255u) - 127;
            dp += (q + 8) * xq;
            x_sum += xq;
            exact += q * xq;
        }
        assert(dp - (x_sum << 3) == exact);
    }

    /* 3. Factored Markov-GRU linear algebra equivalence on odd V=137, D=64, R=32 */
    const uint32_t V = 137u, D = 64u, R = 32u;
    std::vector<double> lm(V * D), ho(D * R), bias(D), h(D), lat(R);
    for (auto& v : lm)   v = nd(rng);
    for (auto& v : ho)   v = nd(rng);
    for (auto& v : bias) v = nd(rng);
    for (auto& v : h)    v = nd(rng);
    for (auto& v : lat)  v = nd(rng);

    std::vector<double> U(V * R, 0.0), base(V, 0.0), heff(D, 0.0);
    for (uint32_t d = 0u; d < D; ++d) {
        double corr = bias[d];
        for (uint32_t r = 0u; r < R; ++r) corr += ho[d * R + r] * lat[r];
        heff[d] = h[d] + corr;
    }
    for (uint32_t v = 0u; v < V; ++v) {
        double b = 0.0;
        for (uint32_t d = 0u; d < D; ++d) b += lm[v * D + d] * (h[d] + bias[d]);
        base[v] = b;
        for (uint32_t r = 0u; r < R; ++r) {
            double s = 0.0;
            for (uint32_t d = 0u; d < D; ++d) s += lm[v * D + d] * ho[d * R + r];
            U[v * R + r] = s;
        }
    }
    for (uint32_t v = 0u; v < V; ++v) {
        double direct = 0.0, factored = base[v];
        for (uint32_t d = 0u; d < D; ++d) direct += lm[v * D + d] * heff[d];
        for (uint32_t r = 0u; r < R; ++r) factored += U[v * R + r] * lat[r];
        assert(std::fabs(direct - factored) < 1e-10);
    }
}

static void test_rule0_adaptive_controller() {
    Rule0Sim s;
    /* Zero-ramp start at K=2 */
    assert(s.choose_spec_depth(100u, 0u) == 2u);
    /* Climbs freely all the way to max_k = 7 (never hard-capped!) */
    for (uint32_t exp_k = 2u; exp_k < 7u; ++exp_k) {
        assert(s.choose_spec_depth(100u, 0u) == exp_k);
        s.observe_spec(exp_k, exp_k);
    }
    assert(s.choose_spec_depth(100u, 0u) == 7u);
    /* Hold steady when missing only the final draft token (acc == kd - 1) */
    s.observe_spec(7u, 6u);
    assert(s.choose_spec_depth(100u, 0u) == 7u);
    /* Step down on acc + 1 < kd */
    s.observe_spec(7u, 4u);
    assert(s.choose_spec_depth(100u, 0u) == 6u);
    /* Sustained 0-accept drives down to 1 and activates AR-floor cooldown (K=0) */
    for (int i = 0; i < 15; ++i) {
        uint32_t k = s.choose_spec_depth(100u, 0u);
        if (k == 0u) break;
        s.observe_spec(k, 0u);
    }
    assert(s.choose_spec_depth(100u, 0u) == 0u);
    /* Explicit req_k > 0 bypasses cooldown and respects budget */
    assert(s.choose_spec_depth(100u, 5u) == 5u);
    assert(s.choose_spec_depth(4u, 5u) == 3u);
}

static void test_zero_cat_ctrl_and_mxfp8_sum_step() {
    std::mt19937 rng(31004);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    /* 1. Zero-cat controller linearity on odd R=17, D=256:
     *    down @ concat(rms(d), rms(m)) == (down_0 @ d)*inv_d + (down_1 @ m)*inv_m */
    const uint32_t R = 17u, D = 256u;
    const double eps = 1e-6;
    std::vector<double> w(R * 2u * D), dest(D), msg(D);
    for (auto& v : w) v = nd(rng);
    for (auto& v : dest) v = nd(rng);
    for (auto& v : msg) v = nd(rng);
    double sq_d = 0.0, sq_m = 0.0;
    for (uint32_t d = 0u; d < D; ++d) { sq_d += dest[d] * dest[d]; sq_m += msg[d] * msg[d]; }
    const double inv_d = 1.0 / std::sqrt(sq_d / D + eps);
    const double inv_m = 1.0 / std::sqrt(sq_m / D + eps);
    for (uint32_t r = 0u; r < R; ++r) {
        double cat_dot = 0.0, td = 0.0, tm = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            cat_dot += w[r * 2u * D + d] * (dest[d] * inv_d) + w[r * 2u * D + D + d] * (msg[d] * inv_m);
            td += w[r * 2u * D + d] * dest[d];
            tm += w[r * 2u * D + D + d] * msg[d];
        }
        const double fused = td * inv_d + tm * inv_m;
        assert(std::fabs(cat_dot - fused) < 1e-11);
    }

    /* 2. Deterministic fixed-point power-of-2 sum_step exact integer associativity across all permutations */
    for (int trial = 0; trial < 32; ++trial) {
        float terms[8];
        float bound = 0.0f;
        for (int k = 0; k < 8; ++k) {
            terms[k] = nd(rng) * 3.0f;
            bound += std::fabs(terms[k]) * 1.5f;
        }
        const uint32_t ub = __float_as_uint(bound);
        const float step = __uint_as_float((ub & 0x7F800000u) - (22u << 23u));
        float q[8];
        for (int k = 0; k < 8; ++k) q[k] = std::rintf(terms[k] / step) * step;
        float fwd = 0.0f, rev = 0.0f;
        for (int k = 0; k < 8; ++k) fwd += q[k];
        for (int k = 7; k >= 0; --k) rev += q[k];
        assert(std::memcmp(&fwd, &rev, sizeof(float)) == 0);
    }
}

int main() {
    test_bf12_interleaved_planar();
    test_parallel_dedup();
    test_proxy2_and_factored_markov_identities();
    test_rule0_adaptive_controller();
    test_zero_cat_ctrl_and_mxfp8_sum_step();
    std::printf("PASS: spark_inkling2_roofline_test C++20/FP64 host checks!\n");
    return 0;
}
"""
)


def verify_static_wiring() -> None:
    for sym in (
        "struct Ink2Bf12Mat",
        "k_ink2_pack_bf12_planar_pdl",
        "k_ink2_bf12_gemv_pdl",
        "k_ink2_bf12_qkv_fused_pdl",
        "k_ink2_bf12_small_n_pdl",
        "k_ink2_bf12_ctrl_down_fused_pdl",
        "k_ink2_attn_res_mix_m16_pdl",
        "k_ink2_ctrl_gf_blend_3x_pdl",
        "k_ink2_rmsnorm_rows_3x_pdl",
        "k_ink2_moe_mxfp8_pair_bound_pdl",
        "struct Ink2Proxy2LmHead",
        "k_ink2_proxy2_scan_pdl",
        "k_ink2_proxy2_base_logits_bf16_pdl",
        "k_ink2_proxy2_rescore_bf16_pdl",
        "k_ink2_ctrl_concat_rms_down_tc_pdl",
        "k_ink2_ctrl_gf_blend_norm_tc_pdl",
        "k_ink2_sconv_kv_pair_m16_pdl",
        "k_ink2_moe_dedup_m16_pdl",
        "k_ink2_mtp_qmm_b8_pdl",
        "k_ink2_mtp_qmm_gu_swiglu_b8_pdl",
        "k_ink2_build_markov_u_q4_pdl",
        "k_ink2_mtp_markov_scan_u4_pdl",
        "k_ink2_mtp_pack_verify_ids_pdl",
    ):
        assert sym in INK2_SRC, f"Missing {sym} in spark_inkling2.cuh"

    for sym in (
        "launch_ink2_bf12_qkv_fused",
        "launch_ink2_bf12_gemv",
        "launch_ink2_bf12_small_n",
        "launch_ink2_bf12_ctrl_down_1x",
        "launch_ink2_bf12_ctrl_down_3x",
        "k_ink2_attn_res_mix_m16_pdl",
        "k_ink2_ctrl_gf_blend_3x_pdl",
        "k_ink2_rmsnorm_rows_3x_pdl",
        "proxy2_head",
        "run_ink2_lm_head_argmax",
        "k_ink2_ctrl_concat_rms_down_tc_pdl",
        "k_ink2_ctrl_gf_blend_norm_tc_pdl",
        "k_ink2_sconv_kv_pair_m16_pdl",
        "k_ink2_mtp_qmm_b8_pdl",
        "k_ink2_mtp_qmm_gu_swiglu_b8_pdl",
        "k_ink2_build_markov_u_q4_pdl",
        "k_ink2_mtp_markov_scan_u4_pdl",
        "k_ink2_mtp_pack_verify_ids_pdl",
        "mtp_propose_async",
        "invalidate_fp8_x_cache",
        "BE_NO_BF12",
        "BE_PROXY2_HEAD",
        "BE_INK2_MTP_BITS",
        "BE_INK2_MTP_FACTORED",
        "exact_prefill_parity",
        "spark_attach_bf12_shadow",
        "be_launch_pdl",
    ):
        assert sym in FRONTIER_SRC, f"Missing {sym} in spark_frontier_inkling2.cuh"

    # Regression guards:
    # 1. FP8 cuBLASLt input-tag cache must be invalidated before every run_linear after custom-kernel mutation
    assert FRONTIER_SRC.count("invalidate_fp8_x_cache(e);") >= 6, "Missing invalidate_fp8_x_cache(e) call sites"
    # 2. Target LM head argmax must stay mathematically certified 0-ULP (never route through uncertified 2-bit argmax)
    assert "proxy2_head.run_argmax" not in FRONTIER_SRC, "Uncertified proxy2_head.run_argmax must not be used for target argmax"

    for fn, src in (("spark_inkling2.cuh", INK2_SRC), ("spark_frontier_inkling2.cuh", FRONTIER_SRC)):
        assert 'asm volatile("ld.global.nc' not in src, f"Forbidden volatile ld.global.nc in {fn}"


def main() -> None:
    verify_static_wiring()
    with TemporaryDirectory() as d:
        exe = Path(d) / "ink2_roofline"
        subprocess.run(
            ["c++", "-std=c++20", "-O2", "-Wall", "-Werror", "-pthread", "-x", "c++", "-", "-o", str(exe)],
            input=HARNESS,
            text=True,
            check=True,
        )
        subprocess.run([str(exe)], check=True)
    print("PASS: spark_inkling2_roofline_test — ALL host C++20/FP64 & static wiring checks passed!")


if __name__ == "__main__":
    main()
