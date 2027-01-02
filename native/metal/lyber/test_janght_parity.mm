#import "be_metal_ctx.h"
#import "be_ops.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace be;

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static QuantMatrix make_synth_jangt(MetalContext& ctx, uint32_t E, uint32_t N, uint32_t K, float kbits, std::mt19937& rng) {
    QuantMatrix m{};
    m.kind = QuantMatrix::JANGT15;
    m.E = E; m.N = N; m.K = K;
    m.jt_kbits = kbits;
    m.jt_n_out = 0;
    // Exact v2_halfbits words_per_row: ceil((K * kbits + 12) / 32)
    uint32_t total_bits = (uint32_t)std::round((double)K * (double)kbits) + 12u;
    uint32_t wpr = (total_bits + 31u) / 32u;
    m.words_per_row = wpr;
    std::vector<uint32_t> w((size_t)E * N * wpr);
    for (auto& v : w) v = rng();
    std::vector<float> sc((size_t)E * N);
    std::uniform_real_distribution<float> sd(0.01f, 0.05f);
    for (auto& v : sc) v = sd(rng);
    std::vector<float> su(K);
    for (auto& v : su) v = (rng() & 1u) ? 1.0f : -1.0f;
    m.weight = ctx.alloc_shared(w.size() * 4, w.data());
    m.scales = ctx.alloc_shared(sc.size() * 4, sc.data());
    m.jt_su  = ctx.alloc_shared(su.size() * 4, su.data());
    return m;
}

static QuantMatrix make_synth_jangh3(MetalContext& ctx, uint32_t E, uint32_t N, uint32_t K, std::mt19937& rng) {
    QuantMatrix m{};
    m.kind = QuantMatrix::JANGH3;
    m.E = E; m.N = N; m.K = K;
    m.bits = 3;
    m.words_per_row = (K / 32u) * 3u;
    std::vector<uint32_t> w((size_t)E * N * m.words_per_row);
    for (auto& v : w) v = rng();
    std::vector<uint16_t> sc((size_t)E * N);
    std::uniform_real_distribution<float> sd(0.01f, 0.05f);
    for (auto& v : sc) v = f32_to_f16(sd(rng));
    m.weight = ctx.alloc_shared(w.size() * 4, w.data());
    m.scales = ctx.alloc_shared(sc.size() * 2, sc.data());
    m.scales_dtype = DType::F16;
    return m;
}

static bool run_case(const char* name, bool force_m3, uint32_t T, uint32_t E, uint32_t top_k, uint32_t K, uint32_t I, float kbits) {
    MetalContext ctx;
    std::string err;
    if (!ctx.init(force_m3, err)) { fprintf(stderr, "init failed: %s\n", err.c_str()); return false; }
    Ops ops(ctx);
    if (!ops.init(err)) { fprintf(stderr, "ops init failed: %s\n", err.c_str()); return false; }

    std::mt19937 rng(12345u + T * 7u + (force_m3 ? 1u : 0u));
    QuantMatrix gate = make_synth_jangt(ctx, E, I, K, kbits, rng);
    QuantMatrix up   = make_synth_jangt(ctx, E, I, K, kbits, rng);
    QuantMatrix down = make_synth_jangh3(ctx, E, K, I, rng);

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x_cpu((size_t)T * K);
    for (auto& v : x_cpu) v = nd(rng);
    std::vector<uint32_t> eids((size_t)T * top_k);
    std::vector<float> rwts((size_t)T * top_k);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            eids[t * top_k + k] = (t * 3u + k * 5u) % E;
            rwts[t * top_k + k] = 1.0f / (float)top_k;
        }
    }

    // Dequantize all experts to FP32 reference via GPU dequant oracle
    std::vector<std::vector<float>> wg(E), wu(E), wd(E);
    for (uint32_t e = 0; e < E; ++e) {
        if (!ctx.dequant_rows_gpu(gate, e, 0, I, wg[e], err) ||
            !ctx.dequant_rows_gpu(up,   e, 0, I, wu[e], err) ||
            !ctx.dequant_rows_gpu(down, e, 0, K, wd[e], err)) {
            fprintf(stderr, "dequant failed: %s\n", err.c_str());
            return false;
        }
    }

    // CPU FP32 reference
    std::vector<float> y_ref((size_t)T * K, 0.0f);
    std::vector<float> h_ref((size_t)T * top_k * I, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = x_cpu.data() + (size_t)t * K;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t e = eids[t * top_k + k];
            float rw = rwts[t * top_k + k];
            std::vector<float> h(I);
            for (uint32_t i = 0; i < I; ++i) {
                double gv = 0.0, uv = 0.0;
                const float* gr = wg[e].data() + (size_t)i * K;
                const float* ur = wu[e].data() + (size_t)i * K;
                for (uint32_t j = 0; j < K; ++j) { gv += (double)xt[j] * gr[j]; uv += (double)xt[j] * ur[j]; }
                double sig = 1.0 / (1.0 + std::exp(-gv));
                h[i] = (float)(gv * sig * uv);
                h_ref[(size_t)(t * top_k + k) * I + i] = h[i];
            }
            for (uint32_t o = 0; o < K; ++o) {
                double dv = 0.0;
                const float* dr = wd[e].data() + (size_t)o * I;
                for (uint32_t i = 0; i < I; ++i) dv += (double)h[i] * dr[i];
                y_ref[(size_t)t * K + o] += rw * (float)dv;
            }
        }
    }

    uint32_t M = T * top_k;
    id<MTLBuffer> bx = ctx.alloc_shared(x_cpu.size() * 4, x_cpu.data());
    id<MTLBuffer> beids = ctx.alloc_shared(eids.size() * 4, eids.data());
    id<MTLBuffer> brwts = ctx.alloc_shared(rwts.size() * 4, rwts.data());
    id<MTLBuffer> bxrg = ctx.alloc_shared((size_t)M * K * 4);
    id<MTLBuffer> bxru = ctx.alloc_shared((size_t)M * K * 4);
    id<MTLBuffer> bxrd = ctx.alloc_shared((size_t)M * I * 4);
    id<MTLBuffer> bh   = ctx.alloc_shared((size_t)M * I * 4);
    id<MTLBuffer> bd   = ctx.alloc_shared((size_t)M * K * 4);
    id<MTLBuffer> by   = ctx.alloc_shared((size_t)T * K * 4);

    uint64_t nax0 = ctx.counters.m4_nax_bf16_dispatches.load();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ops.jangt_moe(enc, gate, up, down, bx, beids, brwts,
                      bxrg, bxru, bxrd, bh, nil, nil, bd, by,
                      T, top_k, 0.0f, true);
        [enc endEncoding];
        ctx.commit_and_wait(cb);
    }
    uint64_t nax_d = ctx.counters.m4_nax_bf16_dispatches.load() - nax0;

    const float* y_gpu = (const float*)[by contents];
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        double d = (double)y_gpu[i] - (double)y_ref[i];
        err2 += d * d;
        ref2 += (double)y_ref[i] * (double)y_ref[i];
    }
    double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-20));
    const float* h_gpu = (const float*)[bh contents];
    double herr2 = 0.0, href2 = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) { double d = (double)h_gpu[i] - (double)h_ref[i]; herr2 += d*d; href2 += (double)h_ref[i]*h_ref[i]; }
    double h_rel = std::sqrt(herr2 / std::max(href2, 1e-20));
    double tol = (!force_m3 && T >= 64) ? 0.015 : 5e-4;
    bool ok = (rel_l2 < tol) && (force_m3 ? (nax_d == 0) : (T >= 64 ? nax_d >= 2 : true));
    if (h_rel > 0.01) printf("  DBG h_gpu[0..3]=%.4f %.4f %.4f %.4f vs h_ref=%.4f %.4f %.4f %.4f\n", h_gpu[0],h_gpu[1],h_gpu[2],h_gpu[3],h_ref[0],h_ref[1],h_ref[2],h_ref[3]);
    printf("[%s] %-26s T=%2u K=%4u I=%4u kbits=%.1f force_m3=%d | nax=%llu h_rel=%.6f rel_l2=%.6f (tol=%.4f)\n",
           ok ? "PASS" : "FAIL", name, T, K, I, kbits, (int)force_m3,
           (unsigned long long)nax_d, h_rel, rel_l2, tol);
    return ok;
}

int main() {
    bool all_ok = true;
    // HY4.1-like geometry (K=256, I=256)
    all_ok &= run_case("hy41_janght_decode_k20",   false, 1,  8, 2, 256, 256, 2.0f);
    all_ok &= run_case("hy41_janght_grp_m3_k20",   false, 8,  8, 2, 256, 256, 2.0f);
    all_ok &= run_case("hy41_janght_nax_k20",      false, 64, 8, 2, 256, 256, 2.0f);
    all_ok &= run_case("hy41_janght_nax_bm32_k20", false, 128, 8, 2, 256, 256, 2.0f);
    all_ok &= run_case("hy41_janght_nax_bm64_k20", false, 256, 8, 2, 256, 256, 2.0f);
    all_ok &= run_case("hy41_janght_force_m3_k20", true,  64, 8, 2, 256, 256, 2.0f);
    // Ling3.3-like geometry (K=512, I=256, K=1.5 & K=2.0)
    all_ok &= run_case("ling_janght_decode_k15",   false, 1,  8, 2, 512, 256, 1.5f);
    all_ok &= run_case("ling_janght_nax_k15",      false, 64, 8, 2, 512, 256, 1.5f);
    all_ok &= run_case("ling_janght_nax_bm32_k15", false, 128, 8, 2, 512, 256, 1.5f);
    all_ok &= run_case("ling_janght_nax_bm64_k15", false, 256, 8, 2, 512, 256, 1.5f);
    all_ok &= run_case("ling_janght_nax_k20",      false, 64, 8, 2, 512, 256, 2.0f);
    all_ok &= run_case("ling_janght_nax_bm32_k20", false, 128, 8, 2, 512, 256, 2.0f);
    all_ok &= run_case("ling_janght_nax_bm64_k20", false, 256, 8, 2, 512, 256, 2.0f);
    all_ok &= run_case("ling_janght_force_m3_k15", true,  64, 8, 2, 512, 256, 1.5f);
    printf("\n=== JANGHT PARITY SUITE: %s ===\n", all_ok ? "ALL PASS (14/14)" : "FAILED");
    return all_ok ? 0 : 1;
}
