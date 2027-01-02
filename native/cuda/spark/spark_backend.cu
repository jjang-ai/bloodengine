/*
 * spark_backend.cu — DGX Spark GB10 (sm_121a/f) shared library (`libbloodengine_cuda_spark.so`).
 *
 * Exposes the complete zero-spill GB10 compute, default-CUDA FP8 E4M3 KV, compact TQ4 KV,
 * 12-format quantized GEMV, Blackwell sm_121a OMMA.SF / QMMA.SF Tensor Core, SSM (GDN/KDA/
 * Mamba-2/ShortConv), MoE router, O_DIRECT io_uring arena, and roofline microbenchmark suite.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "bloodengine_abi.h"
#include "be_ssd_cache.h"
#include "spark_io_uring.h"
#include "spark_kernels.cuh"

using namespace bloodengine::spark;

namespace {

static void host_fwht(double *v, size_t n) {
    for (size_t stride = 1; stride < n; stride <<= 1) {
        for (size_t i = 0; i < n; i += (stride << 1)) {
            for (size_t j = 0; j < stride; j++) {
                double a = v[i + j];
                double b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    double inv = 1.0 / sqrt(static_cast<double>(n));
    for (size_t i = 0; i < n; i++) v[i] *= inv;
}

static double host_e2m1(uint32_t nib) {
    static const double lut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
       -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
    };
    return lut[nib & 15u];
}

static double host_ue4m3(uint8_t b) {
    uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 15u;
    uint32_t man = static_cast<uint32_t>(b) & 7u;
    if (exp == 0u) return (static_cast<double>(man) * 0.125) * 0.015625;
    return ldexp(1.0 + static_cast<double>(man) * 0.125, static_cast<int>(exp) - 7);
}

static double host_ue8m0(uint8_t e) {
    if (e == 255u) return NAN;
    if (e == 0u) return ldexp(1.0, -127);
    return ldexp(1.0, static_cast<int>(e) - 127);
}

static double host_fp8_e4m3(uint8_t raw) {
    __nv_fp8_e4m3 q;
    memcpy(&q, &raw, 1);
    return static_cast<double>(static_cast<float>(q));
}

static uint8_t host_f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 q(v);
    uint8_t raw = 0;
    memcpy(&raw, &q, 1);
    return raw;
}

static double host_sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

static double host_silu(double x) {
    return x * host_sigmoid(x);
}

static double host_gelu_tanh(double x) {
    const double k = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

static double host_gelu_erf(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475));
}

static uint64_t read_linux_cached_kb() {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Cached:", 7) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 7, "%llu", &v) == 1) kb = static_cast<uint64_t>(v);
            break;
        }
    }
    fclose(f);
    return kb;
}

/* Helper RAII CUDA timer */
struct GpuTimer {
    cudaEvent_t ev0{}, ev1{};
    GpuTimer() { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }
    ~GpuTimer() { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
    void start() { cudaEventRecord(ev0); }
    cudaError_t stop(double &us_out) {
        cudaEventRecord(ev1);
        cudaError_t e = cudaEventSynchronize(ev1);
        float ms = 0.0f;
        if (e == cudaSuccess) cudaEventElapsedTime(&ms, ev0, ev1);
        us_out = static_cast<double>(ms) * 1000.0;
        return e;
    }
};

static int32_t verify_op_rmsnorm(be_kernel_probe_t *p) {
    const uint32_t n = 137;
    p->elements = n;
    float hx[n], hw[n], ho[n];
    for (uint32_t i = 0; i < n; i++) {
        hx[i] = static_cast<float>(i) * 0.13f - 8.5f;
        hw[i] = 0.5f + static_cast<float>(i % 7) * 0.1f;
    }
    float *dx = nullptr, *dw = nullptr, *dout = nullptr;
    if (cudaMalloc(&dx, n * 4) || cudaMalloc(&dw, n * 4) || cudaMalloc(&dout, n * 4)) {
        cudaFree(dx); cudaFree(dw); cudaFree(dout); return BE_ERR_ALLOC_FAILED;
    }
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw, n * 4, cudaMemcpyHostToDevice);
    double max_err = 0.0, us = 0.0;
    for (uint32_t unit = 0; unit <= 1; unit++) {
        GpuTimer tm; tm.start();
        k_spark_rmsnorm_f32<<<1, 256>>>(RmsNormDesc{ dx, dw, dout, n, 1.0e-5f, unit });
        if (tm.stop(us) != cudaSuccess) { cudaFree(dx); cudaFree(dw); cudaFree(dout); return BE_ERR_DISPATCH_FAILED; }
        cudaMemcpy(ho, dout, n * 4, cudaMemcpyDeviceToHost);
        double ss = 0.0;
        for (uint32_t i = 0; i < n; i++) ss += static_cast<double>(hx[i]) * static_cast<double>(hx[i]);
        double inv = 1.0 / sqrt(ss / static_cast<double>(n) + 1.0e-5);
        for (uint32_t i = 0; i < n; i++) {
            double ref = static_cast<double>(hx[i]) * inv * (static_cast<double>(hw[i]) + (unit ? 1.0 : 0.0));
            double e = fabs(static_cast<double>(ho[i]) - ref);
            if (e > max_err) max_err = e;
        }
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dout);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_layernorm(be_kernel_probe_t *p) {
    const uint32_t rows = 17, cols = 384;
    const size_t tot = static_cast<size_t>(rows) * cols;
    p->elements = static_cast<uint32_t>(tot);
    float *hx = (float *)malloc(tot * 4), *hw = (float *)malloc(cols * 4), *hb = (float *)malloc(cols * 4), *ho = (float *)malloc(tot * 4);
    for (size_t i = 0; i < tot; i++) hx[i] = sinf((float)i * 0.11f) * 3.0f - 0.5f;
    for (uint32_t c = 0; c < cols; c++) { hw[c] = 0.8f + 0.01f * (c % 17); hb[c] = -0.2f + 0.02f * (c % 13); }
    float *dx = nullptr, *dw = nullptr, *db = nullptr, *dout = nullptr;
    if (cudaMalloc(&dx, tot * 4) || cudaMalloc(&dw, cols * 4) || cudaMalloc(&db, cols * 4) || cudaMalloc(&dout, tot * 4)) {
        cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout); free(hx); free(hw); free(hb); free(ho); return BE_ERR_ALLOC_FAILED;
    }
    cudaMemcpy(dx, hx, tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw, cols * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, cols * 4, cudaMemcpyHostToDevice);
    GpuTimer tm; tm.start();
    k_spark_layernorm_f32<<<rows, 256>>>(LayerNormDesc{ dx, dw, db, dout, rows, cols, 1e-12f });
    double us = 0.0;
    cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(ho, dout, tot * 4, cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout);
    if (ce != cudaSuccess) { free(hx); free(hw); free(hb); free(ho); return BE_ERR_DISPATCH_FAILED; }
    double max_err = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        double mean = 0.0;
        for (uint32_t c = 0; c < cols; c++) mean += hx[r * cols + c];
        mean /= cols;
        double var = 0.0;
        for (uint32_t c = 0; c < cols; c++) { double d = hx[r * cols + c] - mean; var += d * d; }
        double inv = 1.0 / sqrt(var / cols + 1e-12);
        for (uint32_t c = 0; c < cols; c++) {
            double ref = (hx[r * cols + c] - mean) * inv * hw[c] + hb[c];
            double e = fabs((double)ho[r * cols + c] - ref);
            if (e > max_err) max_err = e;
        }
    }
    free(hx); free(hw); free(hb); free(ho);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_bf16_bf12_gemv(uint32_t is_bf12, be_kernel_probe_t *p) {
    const uint32_t rows = 67, cols = 256;
    p->elements = rows;
    __nv_bfloat16 *hw = (__nv_bfloat16 *)malloc(rows * cols * 2);
    float *hx = (float *)malloc(cols * 4), *hy = (float *)malloc(rows * 4);
    for (uint32_t c = 0; c < cols; c++) hx[c] = sinf((float)c * 0.17f) * 0.9f;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            hw[r * cols + c] = __float2bfloat16(cosf((float)(r * 13 + c * 7) * 0.09f) * 0.5f);
        }
    }
    __nv_bfloat16 *dw = nullptr; float *dx = nullptr, *dy = nullptr; uint32_t *dw12 = nullptr;
    size_t w12_bytes = static_cast<size_t>(rows) * (cols / 8) * 3 * sizeof(uint32_t);
    cudaMalloc(&dw, rows * cols * 2);
    cudaMalloc(&dx, cols * 4);
    cudaMalloc(&dy, rows * 4);
    if (is_bf12) cudaMalloc(&dw12, w12_bytes);
    cudaMemcpy(dw, hw, rows * cols * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx, cols * 4, cudaMemcpyHostToDevice);

    GpuTimer tm;
    if (is_bf12) {
        size_t tot_g = static_cast<size_t>(rows) * (cols / 8);
        k_spark_bf12_pack<<<static_cast<unsigned>((tot_g + 255) / 256), 256>>>(Bf12PackDesc{ dw, dw12, rows, cols });
        tm.start();
        k_spark_bf12_gemv_l1na<<<(rows + 3) / 4, 128>>>(Bf12GemvDesc{ dw12, dx, dy, rows, cols });
    } else {
        tm.start();
        k_spark_gemv_bf16_l1na<<<(rows + 3) / 4, 128>>>(GemvBf16Desc{ dw, dx, dy, rows, cols });
    }
    double us = 0.0;
    cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx); cudaFree(dy); if (dw12) cudaFree(dw12);
    if (ce != cudaSuccess) { free(hw); free(hx); free(hy); return BE_ERR_DISPATCH_FAILED; }

    double max_err = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        double ref = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            float wf = __bfloat162float(hw[r * cols + c]);
            if (is_bf12) {
                uint16_t raw = *reinterpret_cast<uint16_t*>(&hw[r * cols + c]);
                uint32_t r32 = static_cast<uint32_t>(raw);
                uint32_t abs_bf = r32 & 0x7FFFu;
                uint32_t c12 = (abs_bf > 0x7F80u)
                    ? (((r32 & 0x8000u) >> 4) | 0x07FCu)
                    : ((abs_bf == 0x7F80u)
                        ? (r32 >> 4)
                        : (((r32 + 0x0007u + ((r32 >> 4) & 1u)) >> 4) & 0x0FFFu));
                uint32_t f32b = (c12 << 4) << 16;
                memcpy(&wf, &f32b, 4);
            }
            ref += static_cast<double>(wf) * static_cast<double>(hx[c]);
        }
        double e = fabs((double)hy[r] - ref);
        if (e > max_err) max_err = e;
    }
    free(hw); free(hx); free(hy);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_activations(be_kernel_probe_t *p) {
    const uint32_t n = 317;
    p->elements = n;
    float hg[n], hu[n], ho[n];
    for (uint32_t i = 0; i < n; i++) {
        hg[i] = ((float)(i % 41) - 20.0f) * 0.65f;
        hu[i] = ((float)(i % 19) - 9.0f) * 1.4f;
    }
    float *dg = nullptr, *du = nullptr, *dout = nullptr;
    cudaMalloc(&dg, n * 4); cudaMalloc(&du, n * 4); cudaMalloc(&dout, n * 4);
    cudaMemcpy(dg, hg, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, hu, n * 4, cudaMemcpyHostToDevice);
    double max_err = 0.0, us = 0.0;
    for (uint32_t kind = 0; kind < 4; kind++) {
        GpuTimer tm; tm.start();
        k_spark_activation_f32<<<(n + 255) / 256, 256>>>(ActivationDesc{ dg, du, dout, n, kind, 10.0f });
        if (tm.stop(us) != cudaSuccess) { cudaFree(dg); cudaFree(du); cudaFree(dout); return BE_ERR_DISPATCH_FAILED; }
        cudaMemcpy(ho, dout, n * 4, cudaMemcpyDeviceToHost);
        for (uint32_t i = 0; i < n; i++) {
            double g = hg[i], u = hu[i], ref = 0.0;
            if (kind == 0) ref = host_silu(g) * u;
            else if (kind == 1) {
                double gc = g > 10.0 ? 10.0 : g;
                double uc = u > 10.0 ? 10.0 : (u < -10.0 ? -10.0 : u);
                ref = host_silu(gc) * uc;
            } else if (kind == 2) ref = host_gelu_tanh(g) * u;
            else ref = host_gelu_erf(g);
            double e = fabs((double)ho[i] - ref);
            if (e > max_err) max_err = e;
        }
    }
    cudaFree(dg); cudaFree(du); cudaFree(dout);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_rope(be_kernel_probe_t *p) {
    const uint32_t heads = 8, hd = 64, n = heads * hd;
    p->elements = n;
    float hin[n], hout[n];
    for (uint32_t i = 0; i < n; i++) hin[i] = static_cast<float>(i) * 0.09f - 20.0f;
    float *din = nullptr, *dout = nullptr;
    cudaMalloc(&din, n * 4); cudaMalloc(&dout, n * 4);
    cudaMemcpy(din, hin, n * 4, cudaMemcpyHostToDevice);
    double max_err = 0.0, us = 0.0;
    for (uint32_t style = 0; style <= 1; style++) {
        uint32_t pos = style == 0 ? 4097u : 137u;
        float theta = style == 0 ? 10000.0f : 160000.0f;
        float yscale = style == 0 ? 16.0f : 1.0f;
        GpuTimer tm; tm.start();
        k_spark_rope_f32<<<heads, 128>>>(RopeDesc{ din, dout, heads, hd, hd, pos, theta, yscale, style });
        if (tm.stop(us) != cudaSuccess) { cudaFree(din); cudaFree(dout); return BE_ERR_DISPATCH_FAILED; }
        cudaMemcpy(hout, dout, n * 4, cudaMemcpyDeviceToHost);
        for (uint32_t h = 0; h < heads; h++) {
            for (uint32_t pr = 0; pr < hd / 2; pr++) {
                double inv_f = pow((double)theta, -2.0 * pr / (double)hd);
                double ang = ((double)pos / (double)yscale) * inv_f;
                double c = cos(ang), s = sin(ang);
                uint32_t i0 = (style == 0) ? pr : (2u * pr);
                uint32_t i1 = (style == 0) ? (pr + hd / 2) : (2u * pr + 1u);
                double x0 = hin[h * hd + i0], x1 = hin[h * hd + i1];
                double e0 = fabs((double)hout[h * hd + i0] - (x0 * c - x1 * s));
                double e1 = fabs((double)hout[h * hd + i1] - (x0 * s + x1 * c));
                if (e0 > max_err) max_err = e0;
                if (e1 > max_err) max_err = e1;
            }
        }
    }
    cudaFree(din); cudaFree(dout);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_ragged_batch_fp8_sdpa(be_kernel_probe_t *p) {
    const uint32_t B = 8, qh = 8, kvh = 2, hd = 128, max_seq = 160;
    const uint32_t seqs[8] = { 17, 137, 63, 128, 5, 149, 91, 113 };
    const uint32_t slots[8] = { 7, 2, 5, 0, 6, 1, 4, 3 };
    const size_t q_tot = static_cast<size_t>(B) * qh * hd;
    const size_t kv_tot = static_cast<size_t>(B) * max_seq * kvh * hd;
    const size_t kv_grp = kv_tot / 32u;
    p->elements = static_cast<uint32_t>(q_tot);

    float *hq = (float *)malloc(q_tot * 4), *hk = (float *)malloc(kv_tot * 4), *hv = (float *)malloc(kv_tot * 4);
    float *hb_out = (float *)malloc(q_tot * 4), *hs_out = (float *)malloc(qh * hd * 4);
    for (size_t i = 0; i < q_tot; i++) hq[i] = sinf((float)i * 0.13f + 0.2f) * 0.6f;
    for (size_t i = 0; i < kv_tot; i++) {
        hk[i] = cosf((float)i * 0.09f - 0.1f) * 0.5f;
        hv[i] = sinf((float)i * 0.05f + 0.4f) * 0.7f;
    }
    float *dq, *dkf, *dvf, *dks, *dvs, *db_out, *ds_out;
    uint8_t *dk8, *dv8;
    cudaMalloc(&dq, q_tot * 4); cudaMalloc(&dkf, kv_tot * 4); cudaMalloc(&dvf, kv_tot * 4);
    cudaMalloc(&dk8, kv_tot); cudaMalloc(&dv8, kv_tot);
    cudaMalloc(&dks, kv_grp * 4); cudaMalloc(&dvs, kv_grp * 4);
    cudaMalloc(&db_out, q_tot * 4); cudaMalloc(&ds_out, qh * hd * 4);
    cudaMemcpy(dq, hq, q_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkf, hk, kv_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dvf, hv, kv_tot * 4, cudaMemcpyHostToDevice);

    k_spark_fp8_kv_quantize<<<static_cast<unsigned>(kv_grp), 32>>>(Fp8KvQuantDesc{ dkf, dk8, dks, static_cast<uint32_t>(kv_grp) });
    k_spark_fp8_kv_quantize<<<static_cast<unsigned>(kv_grp), 32>>>(Fp8KvQuantDesc{ dvf, dv8, dvs, static_cast<uint32_t>(kv_grp) });

    Fp8RaggedBatchDesc bd{};
    bd.q = dq; bd.k_fp8 = dk8; bd.k_scale = dks; bd.v_fp8 = dv8; bd.v_scale = dvs; bd.out = db_out;
    bd.batch_size = B; bd.num_q_heads = qh; bd.num_kv_heads = kvh; bd.head_dim = hd;
    bd.max_seq_stride = max_seq; bd.inv_sqrt_d = 1.0f / sqrtf((float)hd);
    for (uint32_t b = 0; b < B; b++) { bd.seq_lens[b] = seqs[b]; bd.slot_ids[b] = slots[b]; }

    GpuTimer tm; tm.start();
    k_spark_fp8_sdpa_ragged_batch<<<dim3(qh, B), 32>>>(bd);
    double us = 0.0;
    cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(hb_out, db_out, q_tot * 4, cudaMemcpyDeviceToHost);

    /* Verify exact 0-ULP parity against individual B=1 k_spark_fp8_sdpa_decode! */
    double max_err = 0.0;
    const size_t slot_elems = static_cast<size_t>(max_seq) * kvh * hd;
    const size_t slot_grps  = slot_elems / 32u;
    for (uint32_t b = 0; b < B && ce == cudaSuccess; b++) {
        k_spark_fp8_sdpa_decode<<<qh, 32>>>(Fp8SdpaDesc{
            dq + static_cast<size_t>(b) * qh * hd,
            dk8 + slots[b] * slot_elems, dks + slots[b] * slot_grps,
            dv8 + slots[b] * slot_elems, dvs + slots[b] * slot_grps,
            ds_out, qh, kvh, hd, seqs[b], 1.0f / sqrtf((float)hd), 0.0f, 0u
        });
        cudaDeviceSynchronize();
        cudaMemcpy(hs_out, ds_out, qh * hd * 4, cudaMemcpyDeviceToHost);
        for (uint32_t i = 0; i < qh * hd; i++) {
            double e = fabs((double)hb_out[b * qh * hd + i] - (double)hs_out[i]);
            if (e > max_err) max_err = e;
        }
    }
    cudaFree(dq); cudaFree(dkf); cudaFree(dvf); cudaFree(dk8); cudaFree(dv8);
    cudaFree(dks); cudaFree(dvs); cudaFree(db_out); cudaFree(ds_out);
    free(hq); free(hk); free(hv); free(hb_out); free(hs_out);
    if (ce != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_tq4_sdpa(be_kernel_probe_t *p) {
    const uint32_t qh = 8, kvh = 2, hd = 128, seq = 137;
    const size_t q_elems = qh * hd, kv_elems = static_cast<size_t>(seq) * kvh * hd, kv_grp = kv_elems / 32u;
    p->elements = static_cast<uint32_t>(q_elems);
    float *hq = (float *)malloc(q_elems * 4), *hk = (float *)malloc(kv_elems * 4), *hv = (float *)malloc(kv_elems * 4), *ho = (float *)malloc(q_elems * 4);
    for (size_t i = 0; i < q_elems; i++) hq[i] = sinf((float)i * 0.17f + 0.3f) * 0.5f;
    for (size_t i = 0; i < kv_elems; i++) {
        hk[i] = cosf((float)i * 0.11f - 0.2f) * 0.6f;
        hv[i] = sinf((float)i * 0.07f + 0.5f) * 0.8f;
    }
    float *dq, *dkf, *dvf, *dks, *dvs, *dout; uint32_t *dk4, *dv4;
    cudaMalloc(&dq, q_elems * 4); cudaMalloc(&dkf, kv_elems * 4); cudaMalloc(&dvf, kv_elems * 4);
    cudaMalloc(&dk4, kv_grp * 16); cudaMalloc(&dv4, kv_grp * 16);
    cudaMalloc(&dks, kv_grp * 4); cudaMalloc(&dvs, kv_grp * 4); cudaMalloc(&dout, q_elems * 4);
    cudaMemcpy(dq, hq, q_elems * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkf, hk, kv_elems * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dvf, hv, kv_elems * 4, cudaMemcpyHostToDevice);
    GpuTimer tm; tm.start();
    k_spark_tq4_kv_quantize<<<static_cast<unsigned>(kv_grp), 32>>>(Tq4KvQuantDesc{ dkf, dk4, dks, static_cast<uint32_t>(kv_grp) });
    k_spark_tq4_kv_quantize<<<static_cast<unsigned>(kv_grp), 32>>>(Tq4KvQuantDesc{ dvf, dv4, dvs, static_cast<uint32_t>(kv_grp) });
    k_spark_tq4_sdpa_decode<<<qh, 32>>>(Tq4SdpaDesc{ dq, dk4, dks, dv4, dvs, dout, qh, kvh, hd, seq, 1.0f / sqrtf((float)hd) });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(ho, dout, q_elems * 4, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dkf); cudaFree(dvf); cudaFree(dk4); cudaFree(dv4); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (ce != cudaSuccess) { free(hq); free(hk); free(hv); free(ho); return BE_ERR_DISPATCH_FAILED; }

    double max_err = 0.0, scores[seq], scale = 1.0 / sqrt((double)hd);
    uint32_t gqa = qh / kvh;
    for (uint32_t q = 0; q < qh; q++) {
        uint32_t kv = q / gqa;
        double m = -INFINITY;
        for (uint32_t t = 0; t < seq; t++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < hd; d++) dot += (double)hq[q * hd + d] * (double)hk[(t * kvh + kv) * hd + d];
            scores[t] = dot * scale;
            if (scores[t] > m) m = scores[t];
        }
        double den = 0.0;
        for (uint32_t t = 0; t < seq; t++) { scores[t] = exp(scores[t] - m); den += scores[t]; }
        for (uint32_t d = 0; d < hd; d++) {
            double ref = 0.0;
            for (uint32_t t = 0; t < seq; t++) ref += (scores[t] / den) * (double)hv[(t * kvh + kv) * hd + d];
            double e = fabs((double)ho[q * hd + d] - ref);
            if (e > max_err) max_err = e;
        }
    }
    free(hq); free(hk); free(hv); free(ho);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_bidir_attn(be_kernel_probe_t *p) {
    const uint32_t seq = 37, H = 6, D = 64, tot = seq * H * D;
    p->elements = tot;
    float *hq = (float *)malloc(tot * 4), *hk = (float *)malloc(tot * 4), *hv = (float *)malloc(tot * 4), *ho = (float *)malloc(tot * 4);
    for (uint32_t i = 0; i < tot; i++) {
        hq[i] = sinf((float)i * 0.13f) * 0.5f;
        hk[i] = cosf((float)i * 0.07f) * 0.5f;
        hv[i] = sinf((float)i * 0.05f + 0.3f) * 0.6f;
    }
    float *dq, *dk, *dv, *dout;
    cudaMalloc(&dq, tot * 4); cudaMalloc(&dk, tot * 4); cudaMalloc(&dv, tot * 4); cudaMalloc(&dout, tot * 4);
    cudaMemcpy(dq, hq, tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk, tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv, tot * 4, cudaMemcpyHostToDevice);
    GpuTimer tm; tm.start();
    k_spark_bidir_attn_f32<<<dim3(seq, H), 32>>>(BidirAttnDesc{ dq, dk, dv, dout, seq, H, D, 1.0f / sqrtf((float)D) });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(ho, dout, tot * 4, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    if (ce != cudaSuccess) { free(hq); free(hk); free(hv); free(ho); return BE_ERR_DISPATCH_FAILED; }
    double max_err = 0.0, sc[seq], inv = 1.0 / sqrt((double)D);
    for (uint32_t q = 0; q < seq; q++) {
        for (uint32_t h = 0; h < H; h++) {
            double m = -INFINITY;
            for (uint32_t t = 0; t < seq; t++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; d++) dot += (double)hq[(q * H + h) * D + d] * (double)hk[(t * H + h) * D + d];
                sc[t] = dot * inv; if (sc[t] > m) m = sc[t];
            }
            double den = 0.0;
            for (uint32_t t = 0; t < seq; t++) { sc[t] = exp(sc[t] - m); den += sc[t]; }
            for (uint32_t d = 0; d < D; d++) {
                double ref = 0.0;
                for (uint32_t t = 0; t < seq; t++) ref += (sc[t] / den) * (double)hv[(t * H + h) * D + d];
                double e = fabs((double)ho[(q * H + h) * D + d] - ref);
                if (e > max_err) max_err = e;
            }
        }
    }
    free(hq); free(hk); free(hv); free(ho);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_delta_ssm(uint32_t is_kda, be_kernel_probe_t *p) {
    const uint32_t H = 8, D = is_kda ? 128u : 64u;
    const size_t hd_tot = H * D, st_tot = static_cast<size_t>(H) * D * D;
    p->elements = static_cast<uint32_t>(hd_tot);
    float *hq = (float *)malloc(hd_tot * 4), *hk = (float *)malloc(hd_tot * 4), *hv = (float *)malloc(hd_tot * 4);
    float *hdec = (float *)malloc((is_kda ? hd_tot : H) * 4), *hbeta = (float *)malloc(H * 4);
    float *hst = (float *)malloc(st_tot * 4), *hst_out = (float *)malloc(st_tot * 4), *ho = (float *)malloc(hd_tot * 4);
    for (size_t i = 0; i < hd_tot; i++) {
        hq[i] = sinf((float)i * 0.11f) * 0.15f;
        hk[i] = cosf((float)i * 0.07f) * 0.15f;
        hv[i] = sinf((float)i * 0.05f + 0.2f) * 0.4f;
        if (is_kda) hdec[i] = 0.85f + 0.1f * sinf((float)i * 0.03f);
    }
    for (uint32_t h = 0; h < H; h++) {
        hbeta[h] = 0.25f + 0.05f * h;
        if (!is_kda) hdec[h] = 0.90f - 0.02f * h;
    }
    for (size_t i = 0; i < st_tot; i++) hst[i] = cosf((float)i * 0.013f) * 0.1f;

    float *dq, *dk, *dv, *ddec, *dbeta, *dst, *dst_out, *dout;
    cudaMalloc(&dq, hd_tot * 4); cudaMalloc(&dk, hd_tot * 4); cudaMalloc(&dv, hd_tot * 4);
    cudaMalloc(&ddec, (is_kda ? hd_tot : H) * 4); cudaMalloc(&dbeta, H * 4);
    cudaMalloc(&dst, st_tot * 4); cudaMalloc(&dst_out, st_tot * 4); cudaMalloc(&dout, hd_tot * 4);
    cudaMemcpy(dq, hq, hd_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk, hd_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv, hd_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec, (is_kda ? hd_tot : H) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbeta, hbeta, H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dst, hst, st_tot * 4, cudaMemcpyHostToDevice);

    size_t smem_bytes = static_cast<size_t>(D) * D * sizeof(float);
    if (smem_bytes > 49152) {
        cudaFuncSetAttribute(k_spark_delta_ssm_step, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    }
    GpuTimer tm; tm.start();
    k_spark_delta_ssm_step<<<H, D, smem_bytes>>>(DeltaRecurrentDesc{
        dq, dk, dv, ddec, dbeta, dst, dst_out, dout, H, D, is_kda
    });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) {
        cudaMemcpy(ho, dout, hd_tot * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hst_out, dst_out, st_tot * 4, cudaMemcpyDeviceToHost);
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ddec); cudaFree(dbeta);
    cudaFree(dst); cudaFree(dst_out); cudaFree(dout);
    if (ce != cudaSuccess) { free(hq); free(hk); free(hv); free(hdec); free(hbeta); free(hst); free(hst_out); free(ho); return BE_ERR_DISPATCH_FAILED; }

    double max_err = 0.0;
    for (uint32_t h = 0; h < H; h++) {
        for (uint32_t col = 0; col < D; col++) {
            double pred = 0.0;
            for (uint32_t j = 0; j < D; j++) {
                double dec = is_kda ? (double)hdec[h * D + j] : (double)hdec[h];
                pred += (double)hk[h * D + j] * ((double)hst[(h * D + j) * D + col] * dec);
            }
            double bdel = (double)hbeta[h] * ((double)hv[h * D + col] - pred);
            double y = 0.0;
            for (uint32_t j = 0; j < D; j++) {
                double dec = is_kda ? (double)hdec[h * D + j] : (double)hdec[h];
                double sj = (double)hst[(h * D + j) * D + col] * dec + (double)hk[h * D + j] * bdel;
                double es = fabs((double)hst_out[(h * D + j) * D + col] - sj);
                if (es > max_err) max_err = es;
                y += (double)hq[h * D + j] * sj;
            }
            double ey = fabs((double)ho[h * D + col] - y);
            if (ey > max_err) max_err = ey;
        }
    }
    free(hq); free(hk); free(hv); free(hdec); free(hbeta); free(hst); free(hst_out); free(ho);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_mamba2(be_kernel_probe_t *p) {
    const uint32_t H = 8, P = 64, N = 16, G = 2;
    p->elements = H * P;
    float hx[H * P], hB[G * N], hC[G * N], hdt[H], hA[H], hD[H], hst[H * P * N], ho[H * P];
    for (uint32_t i = 0; i < H * P; i++) hx[i] = sinf((float)i * 0.13f);
    for (uint32_t i = 0; i < G * N; i++) { hB[i] = cosf((float)i * 0.19f) * 0.3f; hC[i] = sinf((float)i * 0.23f) * 0.3f; }
    for (uint32_t h = 0; h < H; h++) { hdt[h] = 0.05f + 0.01f * h; hA[h] = -1.5f - 0.1f * h; hD[h] = 0.5f; }
    for (uint32_t i = 0; i < H * P * N; i++) hst[i] = sinf((float)i * 0.07f) * 0.2f;
    float *dx, *dB, *dC, *ddt, *dA, *dD, *dst, *dout;
    cudaMalloc(&dx, sizeof(hx)); cudaMalloc(&dB, sizeof(hB)); cudaMalloc(&dC, sizeof(hC));
    cudaMalloc(&ddt, sizeof(hdt)); cudaMalloc(&dA, sizeof(hA)); cudaMalloc(&dD, sizeof(hD));
    cudaMalloc(&dst, sizeof(hst)); cudaMalloc(&dout, sizeof(ho));
    cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice); cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, sizeof(hC), cudaMemcpyHostToDevice); cudaMemcpy(ddt, hdt, sizeof(hdt), cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice); cudaMemcpy(dD, hD, sizeof(hD), cudaMemcpyHostToDevice);
    cudaMemcpy(dst, hst, sizeof(hst), cudaMemcpyHostToDevice);
    GpuTimer tm; tm.start();
    k_spark_mamba2_step<<<H, P>>>(Mamba2StepDesc{ dx, dB, dC, ddt, dA, dD, dst, dout, H, P, N, G });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(ho, dout, sizeof(ho), cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dB); cudaFree(dC); cudaFree(ddt); cudaFree(dA); cudaFree(dD); cudaFree(dst); cudaFree(dout);
    if (ce != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
    double max_err = 0.0;
    for (uint32_t h = 0; h < H; h++) {
        uint32_t grp = h / (H / G);
        double dA_h = exp((double)hdt[h] * (double)hA[h]);
        for (uint32_t pv = 0; pv < P; pv++) {
            double y = (double)hD[h] * (double)hx[h * P + pv];
            for (uint32_t n = 0; n < N; n++) {
                double s_new = (double)hst[(h * P + pv) * N + n] * dA_h + (double)hdt[h] * (double)hB[grp * N + n] * (double)hx[h * P + pv];
                y += (double)hC[grp * N + n] * s_new;
            }
            double e = fabs((double)ho[h * P + pv] - y);
            if (e > max_err) max_err = e;
        }
    }
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_shortconv(be_kernel_probe_t *p) {
    const uint32_t H = 512, K = 4, Km1 = 3;
    p->elements = H;
    float hx[H], hg[H], hw[H * K], hst[H * Km1], ho[H];
    for (uint32_t i = 0; i < H; i++) { hx[i] = sinf((float)i * 0.13f); hg[i] = cosf((float)i * 0.11f); }
    for (uint32_t i = 0; i < H * K; i++) hw[i] = sinf((float)i * 0.07f) * 0.4f;
    for (uint32_t i = 0; i < H * Km1; i++) hst[i] = cosf((float)i * 0.09f) * 0.3f;
    float *dx, *dg, *dw, *dst, *dout;
    cudaMalloc(&dx, sizeof(hx)); cudaMalloc(&dg, sizeof(hg)); cudaMalloc(&dw, sizeof(hw));
    cudaMalloc(&dst, sizeof(hst)); cudaMalloc(&dout, sizeof(ho));
    cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice); cudaMemcpy(dg, hg, sizeof(hg), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw, sizeof(hw), cudaMemcpyHostToDevice); cudaMemcpy(dst, hst, sizeof(hst), cudaMemcpyHostToDevice);
    GpuTimer tm; tm.start();
    k_spark_shortconv_step<<<(H + 255) / 256, 256>>>(ShortConvDesc{ dx, dg, dw, dst, dout, H, K });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(ho, dout, sizeof(ho), cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dg); cudaFree(dw); cudaFree(dst); cudaFree(dout);
    if (ce != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
    double max_err = 0.0;
    for (uint32_t c = 0; c < H; c++) {
        double gx = (double)hx[c] * (double)hg[c];
        double ref = (double)hst[c * Km1 + 0] * (double)hw[c * K + 0] +
                     (double)hst[c * Km1 + 1] * (double)hw[c * K + 1] +
                     (double)hst[c * Km1 + 2] * (double)hw[c * K + 2] +
                     gx * (double)hw[c * K + 3];
        double e = fabs((double)ho[c] - ref);
        if (e > max_err) max_err = e;
    }
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_moe_routers(be_kernel_probe_t *p) {
    const uint32_t E = 384, topk = 6;
    p->elements = topk;
    float hlog[E], hbias[E], hweights[topk];
    int32_t hids[topk];
    for (uint32_t e = 0; e < E; e++) {
        hlog[e] = sinf((float)e * 0.37f) * 2.5f + ((e % 37 == 5) ? 3.0f : 0.0f);
        hbias[e] = cosf((float)e * 0.19f) * 0.25f;
    }
    float *dlog, *dbias, *dw; int32_t *dids;
    cudaMalloc(&dlog, sizeof(hlog)); cudaMalloc(&dbias, sizeof(hbias));
    cudaMalloc(&dw, sizeof(hweights)); cudaMalloc(&dids, sizeof(hids));
    cudaMemcpy(dlog, hlog, sizeof(hlog), cudaMemcpyHostToDevice);
    cudaMemcpy(dbias, hbias, sizeof(hbias), cudaMemcpyHostToDevice);

    double max_err = 0.0, us = 0.0;
    for (uint32_t sig = 0; sig <= 1; sig++) {
        GpuTimer tm; tm.start();
        k_spark_moe_route<<<1, 256>>>(MoeRouteDesc{ dlog, sig ? dbias : nullptr, dids, dw, E, topk, sig, 2.5f });
        if (tm.stop(us) != cudaSuccess) { cudaFree(dlog); cudaFree(dbias); cudaFree(dw); cudaFree(dids); return BE_ERR_DISPATCH_FAILED; }
        cudaMemcpy(hids, dids, sizeof(hids), cudaMemcpyDeviceToHost);
        cudaMemcpy(hweights, dw, sizeof(hweights), cudaMemcpyDeviceToHost);

        double sc[E], pr[E];
        if (sig) {
            for (uint32_t e = 0; e < E; e++) { pr[e] = host_sigmoid(hlog[e]); sc[e] = pr[e] + hbias[e]; }
        } else {
            double mx = -INFINITY;
            for (uint32_t e = 0; e < E; e++) if (hlog[e] > mx) mx = hlog[e];
            double sm = 0.0;
            for (uint32_t e = 0; e < E; e++) { pr[e] = exp((double)hlog[e] - mx); sm += pr[e]; }
            for (uint32_t e = 0; e < E; e++) { pr[e] /= sm; sc[e] = pr[e]; }
        }
        double ref_w[topk], wsum = 0.0;
        int32_t ref_id[topk];
        for (uint32_t k = 0; k < topk; k++) {
            int32_t best = 0; double bv = -INFINITY;
            for (uint32_t e = 0; e < E; e++) if (sc[e] > bv) { bv = sc[e]; best = (int32_t)e; }
            ref_id[k] = best; ref_w[k] = pr[best]; wsum += pr[best]; sc[best] = -INFINITY;
        }
        for (uint32_t k = 0; k < topk; k++) {
            if (hids[k] != ref_id[k]) max_err = 1.0;
            double e = fabs((double)hweights[k] - ref_w[k] * (2.5 / wsum));
            if (e > max_err) max_err = e;
        }
    }
    cudaFree(dlog); cudaFree(dbias); cudaFree(dw); cudaFree(dids);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_nvfp4_omma_sf(be_kernel_probe_t *p) {
    const uint32_t M = 32, N = 64, K = 256;
    const size_t a_bytes = M * (K / 2), b_bytes = N * (K / 2);
    const size_t sa_bytes = M * (K / 16), sb_bytes = N * (K / 16);
    p->elements = M * N;

    uint8_t *ha = (uint8_t *)malloc(a_bytes), *hb = (uint8_t *)malloc(b_bytes);
    uint8_t *hsa = (uint8_t *)malloc(sa_bytes), *hsb = (uint8_t *)malloc(sb_bytes);
    float *hc = (float *)malloc(M * N * 4);
    for (size_t i = 0; i < a_bytes; i++) ha[i] = static_cast<uint8_t>(((i * 7 + 3) & 15u) | (((i * 11 + 5) & 15u) << 4));
    for (size_t i = 0; i < b_bytes; i++) hb[i] = static_cast<uint8_t>(((i * 13 + 1) & 15u) | (((i * 5 + 9) & 15u) << 4));
    /* Positive UE4M3 scales (exponent 6..9, sign bit 0) */
    for (size_t i = 0; i < sa_bytes; i++) hsa[i] = static_cast<uint8_t>(((6u + (i % 3u)) << 3) | (i & 7u));
    for (size_t i = 0; i < sb_bytes; i++) hsb[i] = static_cast<uint8_t>(((6u + (i % 3u)) << 3) | ((i * 3u) & 7u));

    uint8_t *da, *db, *dsa, *dsb; float *dc;
    cudaMalloc(&da, a_bytes); cudaMalloc(&db, b_bytes); cudaMalloc(&dsa, sa_bytes); cudaMalloc(&dsb, sb_bytes);
    cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, ha, a_bytes, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, b_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsa, hsa, sa_bytes, cudaMemcpyHostToDevice); cudaMemcpy(dsb, hsb, sb_bytes, cudaMemcpyHostToDevice);

    const float gscale = 0.25f;
    GpuTimer tm; tm.start();
    k_spark_nvfp4_mma_gemm<<<dim3((N + 63) / 64, (M + 63) / 64), 128>>>(Nvfp4MmaDesc{
        da, dsa, db, dsb, dc, M, N, K, gscale
    });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(hc, dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaFree(da); cudaFree(db); cudaFree(dsa); cudaFree(dsb); cudaFree(dc);
    if (ce != cudaSuccess) { free(ha); free(hb); free(hsa); free(hsb); free(hc); return BE_ERR_DISPATCH_FAILED; }

    double max_err = 0.0;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                uint8_t ba = ha[m * (K / 2) + (k >> 1)], bb = hb[n * (K / 2) + (k >> 1)];
                double va = host_e2m1((k & 1) ? (ba >> 4) : (ba & 15u)) * host_ue4m3(hsa[m * (K / 16) + (k >> 4)]);
                double vb = host_e2m1((k & 1) ? (bb >> 4) : (bb & 15u)) * host_ue4m3(hsb[n * (K / 16) + (k >> 4)]);
                acc += va * vb;
            }
            double e = fabs((double)hc[m * N + n] - acc * gscale);
            if (e > max_err) max_err = e;
        }
    }
    free(ha); free(hb); free(hsa); free(hsb); free(hc);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

static int32_t verify_op_mxfp8_qmma_sf(be_kernel_probe_t *p) {
    const uint32_t M = 32, N = 64, K = 256;
    const size_t sa_bytes = M * (K / 32), sb_bytes = N * (K / 32);
    p->elements = M * N;

    uint8_t *ha = (uint8_t *)malloc(M * K), *hb = (uint8_t *)malloc(N * K);
    uint8_t *hsa = (uint8_t *)malloc(sa_bytes), *hsb = (uint8_t *)malloc(sb_bytes);
    float *hc = (float *)malloc(M * N * 4);
    for (size_t i = 0; i < M * K; i++) ha[i] = host_f32_to_fp8_e4m3(sinf((float)i * 0.13f) * 2.0f);
    for (size_t i = 0; i < N * K; i++) hb[i] = host_f32_to_fp8_e4m3(cosf((float)i * 0.09f) * 2.0f);
    for (size_t i = 0; i < sa_bytes; i++) hsa[i] = static_cast<uint8_t>(126u + (i % 3u));
    for (size_t i = 0; i < sb_bytes; i++) hsb[i] = static_cast<uint8_t>(126u + ((i + 1u) % 3u));

    uint8_t *da, *db, *dsa, *dsb; float *dc;
    cudaMalloc(&da, M * K); cudaMalloc(&db, N * K); cudaMalloc(&dsa, sa_bytes); cudaMalloc(&dsb, sb_bytes);
    cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, ha, M * K, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(dsa, hsa, sa_bytes, cudaMemcpyHostToDevice); cudaMemcpy(dsb, hsb, sb_bytes, cudaMemcpyHostToDevice);

    GpuTimer tm; tm.start();
    k_spark_mxfp8_mma_gemm<<<dim3((N + 63) / 64, (M + 63) / 64), 128>>>(Mxfp8MmaDesc{
        da, dsa, db, dsb, dc, M, N, K
    });
    double us = 0.0; cudaError_t ce = tm.stop(us);
    if (ce == cudaSuccess) cudaMemcpy(hc, dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaFree(da); cudaFree(db); cudaFree(dsa); cudaFree(dsb); cudaFree(dc);
    if (ce != cudaSuccess) { free(ha); free(hb); free(hsa); free(hsb); free(hc); return BE_ERR_DISPATCH_FAILED; }

    double max_err = 0.0;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                double va = host_fp8_e4m3(ha[m * K + k]) * host_ue8m0(hsa[m * (K / 32) + (k >> 5)]);
                double vb = host_fp8_e4m3(hb[n * K + k]) * host_ue8m0(hsb[n * (K / 32) + (k >> 5)]);
                acc += va * vb;
            }
            double e = fabs((double)hc[m * N + n] - acc);
            if (e > max_err) max_err = e;
        }
    }
    free(ha); free(hb); free(hsa); free(hsb); free(hc);
    p->status = BE_OK; p->max_abs_err = max_err; p->elapsed_us = us;
    return BE_OK;
}

/* 18. Linux O_DIRECT + fadvise(DONTNEED) O(1) Oldest-Cache SSD Evictor & Slab Recycling */
static int32_t verify_op_ssd_evict_dio(be_kernel_probe_t *p) {
    char dir[128];
    snprintf(dir, sizeof(dir), "/tmp/be_spark_ssd_ev_%d", (int)getpid());
    struct timespec ts0{}, ts1{};
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    be_ssd_cache_t c;
    if (be_ssd_cache_init(&c, dir, 24576ULL, 8u, 1u) != 0) return BE_ERR_IO_FAILED;
    uint8_t p1[6000], p2[6000], p3[6000], p4[6000], out[6000];
    memset(p1, 0x11, sizeof(p1)); memset(p2, 0x22, sizeof(p2));
    memset(p3, 0x33, sizeof(p3)); memset(p4, 0x44, sizeof(p4));
    int ok = (be_ssd_cache_put(&c, 100, 0,   10, p1, sizeof(p1), 0) == 0) &&
             (be_ssd_cache_put(&c, 150, 0,   12, p2, sizeof(p2), 0) == 0) &&
             (be_ssd_cache_put(&c, 200, 100, 20, p3, sizeof(p3), 0) == 0);
    size_t got = 0; uint32_t toks = 0;
    ok = ok && (be_ssd_cache_get(&c, 200, out, sizeof(out), &got, &toks) == 0 && got == sizeof(p3) && out[0] == 0x33);
    ok = ok && (be_ssd_cache_put(&c, 400, 100, 25, p4, sizeof(p4), 0) == 0);
    ok = ok && (be_ssd_cache_get(&c, 150, out, sizeof(out), &got, &toks) == 1); /* cold oldest evicted */
    ok = ok && (be_ssd_cache_get(&c, 100, out, sizeof(out), &got, &toks) == 0 && out[0] == 0x11); /* parent survived */
    ok = ok && (be_ssd_cache_get(&c, 400, out, sizeof(out), &got, &toks) == 0 && out[0] == 0x44);
    be_ssd_cache_stats_t st; be_ssd_cache_get_stats(&c, &st);
    ok = ok && (st.evictions >= 1 && st.recycled_slabs >= 1 && st.checksum_rejects == 0 && st.used_bytes <= st.budget_bytes);
    be_ssd_cache_free(&c);

    char rm_buf[160];
    for (uint32_t s = 0; s < 8; ++s) { snprintf(rm_buf, sizeof(rm_buf), "%s/slab_%05u.bkv", dir, s); (void)unlink(rm_buf); }
    snprintf(rm_buf, sizeof(rm_buf), "%s/manifest.bin", dir); (void)unlink(rm_buf);
    /* be_ssd_cache_init creates both folders; they are empty once be_ssd_cache_free returns. */
    snprintf(rm_buf, sizeof(rm_buf), "%s/blocks", dir); (void)rmdir(rm_buf);
    snprintf(rm_buf, sizeof(rm_buf), "%s/.evict.rm", dir); (void)rmdir(rm_buf);
    (void)rmdir(dir);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double us = ((double)(ts1.tv_sec - ts0.tv_sec) * 1e6) + ((double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-3);
    p->status = ok ? BE_OK : BE_ERR_INTERNAL;
    p->elements = static_cast<uint32_t>(st.evictions);
    p->max_abs_err = ok ? 0.0 : 1.0;
    p->elapsed_us = us;
    return p->status;
}

} // namespace

extern "C" int32_t be_cuda_spark_rmsnorm_f32(
    const float *x, size_t x_len,
    const float *weight, size_t weight_len,
    float eps,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe)
{
    if (!x || !weight || !out || !out_probe || x_len == 0 || x_len != weight_len || x_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = static_cast<uint32_t>(x_len);
    const size_t bytes = x_len * sizeof(float);
    float *dx = nullptr, *dw = nullptr, *dout = nullptr;
    if (cudaMalloc(&dx, bytes) || cudaMalloc(&dw, bytes) || cudaMalloc(&dout, bytes)) {
        cudaFree(dx); cudaFree(dw); cudaFree(dout);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }
    cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, weight, bytes, cudaMemcpyHostToDevice);
    GpuTimer tm; tm.start();
    k_spark_rmsnorm_f32<<<1, 256>>>(RmsNormDesc{ dx, dw, dout, static_cast<uint32_t>(x_len), eps, 0u });
    double us = 0.0;
    cudaError_t err = tm.stop(us);
    if (err == cudaSuccess) cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dw); cudaFree(dout);
    if (err != cudaSuccess) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

    double ss = 0.0;
    for (size_t i = 0; i < x_len; i++) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    double inv_rms = 1.0 / sqrt(ss / static_cast<double>(x_len) + static_cast<double>(eps));
    double max_err = 0.0;
    for (size_t i = 0; i < x_len; i++) {
        double d = fabs(static_cast<double>(out[i]) - static_cast<double>(x[i]) * inv_rms * static_cast<double>(weight[i]));
        if (d > max_err) max_err = d;
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = us;
    return BE_OK;
}

extern "C" int32_t be_cuda_spark_fp8_kv_sdpa_verify(
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    be_kernel_probe_t *out_probe)
{
    if (!out_probe || num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim == 0 || (head_dim % 32) != 0 || head_dim > 256 || seq_len == 0) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = num_q_heads * head_dim;

    size_t q_elems = static_cast<size_t>(num_q_heads) * head_dim;
    size_t kv_elems = static_cast<size_t>(seq_len) * num_kv_heads * head_dim;
    size_t kv_groups = kv_elems / 32u;

    float *hq = (float *)malloc(q_elems * 4), *hk = (float *)malloc(kv_elems * 4);
    float *hv = (float *)malloc(kv_elems * 4), *ho = (float *)malloc(q_elems * 4);
    if (!hq || !hk || !hv || !ho) { free(hq); free(hk); free(hv); free(ho); return BE_ERR_ALLOC_FAILED; }

    for (size_t i = 0; i < q_elems; i++) hq[i] = sinf((float)i * 0.17f + 0.3f) * 0.5f;
    for (size_t i = 0; i < kv_elems; i++) {
        hk[i] = cosf((float)i * 0.11f - 0.2f) * 0.6f;
        hv[i] = sinf((float)i * 0.07f + 0.5f) * 0.8f;
    }

    float *dq = nullptr, *dk_f32 = nullptr, *dv_f32 = nullptr, *dks = nullptr, *dvs = nullptr, *dout = nullptr;
    uint8_t *dk_fp8 = nullptr, *dv_fp8 = nullptr;
    if (cudaMalloc(&dq, q_elems * 4) || cudaMalloc(&dk_f32, kv_elems * 4) || cudaMalloc(&dv_f32, kv_elems * 4) ||
        cudaMalloc(&dk_fp8, kv_elems) || cudaMalloc(&dv_fp8, kv_elems) ||
        cudaMalloc(&dks, kv_groups * 4) || cudaMalloc(&dvs, kv_groups * 4) || cudaMalloc(&dout, q_elems * 4)) {
        cudaFree(dq); cudaFree(dk_f32); cudaFree(dv_f32); cudaFree(dk_fp8);
        cudaFree(dv_fp8); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
        free(hq); free(hk); free(hv); free(ho); return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(dq, hq, q_elems * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_f32, hk, kv_elems * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv_f32, hv, kv_elems * 4, cudaMemcpyHostToDevice);

    GpuTimer tm; tm.start();
    k_spark_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32>>>(Fp8KvQuantDesc{ dk_f32, dk_fp8, dks, static_cast<uint32_t>(kv_groups) });
    k_spark_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32>>>(Fp8KvQuantDesc{ dv_f32, dv_fp8, dvs, static_cast<uint32_t>(kv_groups) });
    k_spark_fp8_sdpa_decode<<<num_q_heads, 32>>>(Fp8SdpaDesc{
        dq, dk_fp8, dks, dv_fp8, dvs, dout,
        num_q_heads, num_kv_heads, head_dim, seq_len, 1.0f / sqrtf((float)head_dim), 0.0f, 0u
    });
    double us = 0.0;
    cudaError_t err = tm.stop(us);
    if (err == cudaSuccess) cudaMemcpy(ho, dout, q_elems * 4, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dk_f32); cudaFree(dv_f32); cudaFree(dk_fp8);
    cudaFree(dv_fp8); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (err != cudaSuccess) { free(hq); free(hk); free(hv); free(ho); out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

    uint32_t gqa = num_q_heads / num_kv_heads;
    double scale = 1.0 / sqrt((double)head_dim), max_err = 0.0;
    double *scores = (double *)malloc(seq_len * sizeof(double));
    for (uint32_t qh = 0; qh < num_q_heads; qh++) {
        uint32_t kvh = qh / gqa;
        double m = -INFINITY;
        for (uint32_t t = 0; t < seq_len; t++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < head_dim; d++) dot += (double)hq[qh * head_dim + d] * (double)hk[(t * num_kv_heads + kvh) * head_dim + d];
            scores[t] = dot * scale;
            if (scores[t] > m) m = scores[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < seq_len; t++) { scores[t] = exp(scores[t] - m); denom += scores[t]; }
        for (uint32_t d = 0; d < head_dim; d++) {
            double ref = 0.0;
            for (uint32_t t = 0; t < seq_len; t++) ref += (scores[t] / denom) * (double)hv[(t * num_kv_heads + kvh) * head_dim + d];
            double e = fabs((double)ho[qh * head_dim + d] - ref);
            if (e > max_err) max_err = e;
        }
    }
    free(scores); free(hq); free(hk); free(hv); free(ho);
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = us;
    return BE_OK;
}

extern "C" int32_t be_cuda_spark_verify_op(uint32_t op_kind, be_kernel_probe_t *out_probe) {
    if (!out_probe) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    switch (op_kind) {
        case 0: return verify_op_rmsnorm(out_probe);
        case 1: return verify_op_layernorm(out_probe);
        case 2: return verify_op_bf16_bf12_gemv(0u, out_probe);
        case 3: return verify_op_bf16_bf12_gemv(1u, out_probe);
        case 4: return verify_op_activations(out_probe);
        case 5: return verify_op_rope(out_probe);
        case 6: return be_cuda_spark_fp8_kv_sdpa_verify(8, 2, 128, 137, out_probe);
        case 7: return verify_op_ragged_batch_fp8_sdpa(out_probe);
        case 8: return verify_op_tq4_sdpa(out_probe);
        case 9: return verify_op_bidir_attn(out_probe);
        case 10: return verify_op_delta_ssm(0u, out_probe); /* GDN */
        case 11: return verify_op_delta_ssm(1u, out_probe); /* KDA */
        case 12: return verify_op_mamba2(out_probe);
        case 13: return verify_op_shortconv(out_probe);
        case 14: return verify_op_moe_routers(out_probe);
        case 15: return verify_op_nvfp4_omma_sf(out_probe);
        case 16: return verify_op_mxfp8_qmma_sf(out_probe);
        case 17: return verify_op_ssd_evict_dio(out_probe);
        default: return BE_ERR_INVALID_ARG;
    }
}

/* Verify all 12 quantized linear codecs at odd row count vs CPU FP64 oracle */
extern "C" int32_t be_cuda_spark_verify_quant(
    uint32_t quant_kind, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe)
{
    if (!out_probe || rows == 0 || cols == 0) return BE_ERR_INVALID_ARG;
    if (quant_kind == 10 && (cols % 1024u) != 0) cols = 1024u;
    else if ((cols % 128u) != 0) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = rows;

    float *hx = (float *)malloc(cols * 4), *hy = (float *)malloc(rows * 4);
    for (uint32_t c = 0; c < cols; c++) hx[c] = sinf((float)c * 0.13f + 0.1f) * 0.7f;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, cols * 4); cudaMalloc(&dy, rows * 4);
    cudaMemcpy(dx, hx, cols * 4, cudaMemcpyHostToDevice);

    double max_err = 0.0, us = 0.0;
    cudaError_t ce = cudaSuccess;

    if (quant_kind == 0 || quant_kind == 1) {
        /* Affine 4-bit or 6-bit g64 */
        uint32_t bits = (quant_kind == 0) ? 4u : 6u;
        uint32_t gs = 64u, gpr = cols / gs, wpr = (cols * bits + 31u) / 32u;
        uint32_t *hw = (uint32_t *)calloc((size_t)rows * wpr, 4);
        float *hs = (float *)malloc((size_t)rows * gpr * 4), *hb = (float *)malloc((size_t)rows * gpr * 4);
        uint32_t mask = (1u << bits) - 1u;
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t g = 0; g < gpr; g++) {
                hs[r * gpr + g] = 0.04f + 0.01f * ((r + g) % 5);
                hb[r * gpr + g] = -0.3f + 0.05f * ((r * 3 + g) % 7);
            }
            for (uint32_t c = 0; c < cols; c++) {
                uint32_t q = (r * 7 + c * 11 + 3) & mask;
                uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                hw[r * wpr + wi] |= q << sh;
                if (sh + bits > 32u) hw[r * wpr + wi + 1u] |= q >> (32u - sh);
            }
        }
        uint32_t *dw; float *ds, *db;
        cudaMalloc(&dw, (size_t)rows * wpr * 4); cudaMalloc(&ds, (size_t)rows * gpr * 4); cudaMalloc(&db, (size_t)rows * gpr * 4);
        cudaMemcpy(dw, hw, (size_t)rows * wpr * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, (size_t)rows * gpr * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, hb, (size_t)rows * gpr * 4, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_affine_qmv<<<rows, 32>>>(AffineGemvDesc{ dw, ds, db, dx, dy, rows, cols, bits, gs, wpr });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(ds); cudaFree(db);
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                uint32_t q = (r * 7 + c * 11 + 3) & mask;
                uint32_t g = c / gs;
                ref += ((double)q * (double)hs[r * gpr + g] + (double)hb[r * gpr + g]) * (double)hx[c];
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(hw); free(hs); free(hb);
    } else if (quant_kind == 2) {
        /* JANGH 3-bit H32 OddCubicV2 */
        uint32_t bits = 3u, blocks = cols / 32u, wpr = (cols * bits + 31u) / 32u;
        float alpha = 0.65f, beta = 0.08f;
        uint32_t *hw = (uint32_t *)calloc((size_t)rows * wpr, 4);
        float *hs = (float *)malloc((size_t)rows * blocks * 4);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t b = 0; b < blocks; b++) hs[r * blocks + b] = 0.25f + 0.03f * ((r + b) % 7);
            for (uint32_t c = 0; c < cols; c++) {
                uint32_t q = (r * 5 + c * 9 + 1) & 7u;
                uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                hw[r * wpr + wi] |= q << sh;
                if (sh + bits > 32u) hw[r * wpr + wi + 1u] |= q >> (32u - sh);
            }
        }
        uint32_t *dw; float *ds;
        cudaMalloc(&dw, (size_t)rows * wpr * 4); cudaMalloc(&ds, (size_t)rows * blocks * 4);
        cudaMemcpy(dw, hw, (size_t)rows * wpr * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, (size_t)rows * blocks * 4, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_jangh_qmv<<<rows, 32>>>(JanghGemvDesc{ dw, ds, dx, dy, rows, cols, bits, wpr, alpha, beta });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(ds);
        double *xr = (double *)malloc(cols * sizeof(double));
        for (uint32_t b = 0; b < blocks; b++) {
            for (uint32_t j = 0; j < 32; j++) xr[b * 32 + j] = hx[b * 32 + j];
            host_fwht(xr + b * 32, 32);
        }
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                uint32_t q = (r * 5 + c * 9 + 1) & 7u;
                double u = (double)q - 3.5;
                ref += u * (alpha + beta * u * u) * hs[r * blocks + (c >> 5)] * xr[c];
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(xr); free(hw); free(hs);
    } else if (quant_kind == 3) {
        /* JANGT 2.5bpw H128 12-bit trellis */
        uint32_t blocks = cols / 128u, mult = 0x56781235u;
        float mu0 = 0.02f, mu1 = -0.01f, isd0 = 1.4f, isd1 = 1.35f;
        uint16_t *hst = (uint16_t *)malloc((size_t)rows * (cols / 2) * 2);
        float *hs = (float *)malloc((size_t)rows * blocks * 4);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t b = 0; b < blocks; b++) hs[r * blocks + b] = 0.3f + 0.04f * ((r + b) % 5);
            for (uint32_t j = 0; j < cols / 2; j++) hst[r * (cols / 2) + j] = static_cast<uint16_t>((r * 97 + j * 53 + 17) & 4095u);
        }
        uint16_t *dst; float *ds;
        cudaMalloc(&dst, (size_t)rows * (cols / 2) * 2); cudaMalloc(&ds, (size_t)rows * blocks * 4);
        cudaMemcpy(dst, hst, (size_t)rows * (cols / 2) * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, (size_t)rows * blocks * 4, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_jangt_qmv<<<rows, 128>>>(JangtGemvDesc{ dst, ds, dx, dy, rows, cols, mult, mu0, mu1, isd0, isd1 });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dst); cudaFree(ds);
        double *xr = (double *)malloc(cols * sizeof(double));
        for (uint32_t b = 0; b < blocks; b++) {
            for (uint32_t j = 0; j < 128; j++) xr[b * 128 + j] = hx[b * 128 + j];
            host_fwht(xr + b * 128, 128);
        }
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t b = 0; b < blocks; b++) {
                double sc = hs[r * blocks + b];
                for (uint32_t j = 0; j < 64; j++) {
                    uint32_t st = hst[r * (cols / 2) + b * 64 + j];
                    uint32_t pk = (((st & 4095u) * mult) & 0x8fff8fffu) | 0x30003000u;
                    __half2 h2; memcpy(static_cast<void*>(&h2), &pk, 4);
                    float2 f2 = __half22float2(h2);
                    ref += ((double)(f2.x - mu0) * isd0 * sc) * xr[b * 128 + 2 * j];
                    ref += ((double)(f2.y - mu1) * isd1 * sc) * xr[b * 128 + 2 * j + 1];
                }
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(xr); free(hst); free(hs);
    } else if (quant_kind == 4 || quant_kind == 5) {
        /* OCP MXFP4 or NVIDIA NVFP4 */
        uint32_t is_nv = (quant_kind == 5) ? 1u : 0u;
        uint32_t gs = is_nv ? 16u : 32u, gpr = cols / gs;
        float gscale = is_nv ? 0.5f : 1.0f;
        uint8_t *hw = (uint8_t *)malloc((size_t)rows * (cols / 2));
        uint8_t *hs = (uint8_t *)malloc((size_t)rows * gpr);
        for (size_t i = 0; i < (size_t)rows * (cols / 2); i++) hw[i] = static_cast<uint8_t>(((i * 7 + 1) & 15u) | (((i * 13 + 3) & 15u) << 4));
        for (size_t i = 0; i < (size_t)rows * gpr; i++) hs[i] = is_nv ? static_cast<uint8_t>(((6u + (i % 3u)) << 3) | (i & 7u)) : static_cast<uint8_t>(125u + (i % 4u));
        uint8_t *dw, *ds;
        cudaMalloc(&dw, (size_t)rows * (cols / 2)); cudaMalloc(&ds, (size_t)rows * gpr);
        cudaMemcpy(dw, hw, (size_t)rows * (cols / 2), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, (size_t)rows * gpr, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_microfp4_qmv<<<rows, 32>>>(MicroFp4GemvDesc{ dw, ds, dx, dy, rows, cols, is_nv, gscale });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(ds);
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                uint8_t b = hw[r * (cols / 2) + (c >> 1)];
                uint32_t nib = (c & 1) ? (b >> 4) : (b & 15u);
                uint8_t sb = hs[r * gpr + (c / gs)];
                double sc = is_nv ? (host_ue4m3(sb) * gscale) : host_ue8m0(sb);
                ref += host_e2m1(nib) * sc * hx[c];
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(hw); free(hs);
    } else if (quant_kind == 6 || quant_kind == 7) {
        /* OCP MXFP8 or Block-[128,128] FP8 */
        uint32_t is_mx = (quant_kind == 6) ? 1u : 0u;
        uint8_t *hw = (uint8_t *)malloc((size_t)rows * cols);
        for (size_t i = 0; i < (size_t)rows * cols; i++) hw[i] = host_f32_to_fp8_e4m3(sinf((float)i * 0.11f) * 3.0f);
        uint8_t *dw, *dsu = nullptr; float *dsb = nullptr;
        cudaMalloc(&dw, (size_t)rows * cols);
        cudaMemcpy(dw, hw, (size_t)rows * cols, cudaMemcpyHostToDevice);
        uint8_t *hsu = nullptr; float *hsb = nullptr;
        if (is_mx) {
            size_t sn = (size_t)rows * (cols / 32);
            hsu = (uint8_t *)malloc(sn);
            for (size_t i = 0; i < sn; i++) hsu[i] = static_cast<uint8_t>(125u + (i % 4u));
            cudaMalloc(&dsu, sn); cudaMemcpy(dsu, hsu, sn, cudaMemcpyHostToDevice);
        } else {
            size_t rb = (rows + 127) / 128, cb = (cols + 127) / 128;
            hsb = (float *)malloc(rb * cb * 4);
            for (size_t i = 0; i < rb * cb; i++) hsb[i] = 0.25f + 0.05f * (i % 5);
            cudaMalloc(&dsb, rb * cb * 4); cudaMemcpy(dsb, hsb, rb * cb * 4, cudaMemcpyHostToDevice);
        }
        GpuTimer tm; tm.start();
        k_spark_fp8_qmv<<<rows, 32>>>(Fp8GemvDesc{ dw, dsu, dsb, dx, dy, rows, cols, is_mx });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); if (dsu) cudaFree(dsu); if (dsb) cudaFree(dsb);
        uint32_t cb = (cols + 127) / 128;
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                double sc = is_mx ? host_ue8m0(hsu[r * (cols / 32) + (c >> 5)]) : (double)hsb[(r >> 7) * cb + (c >> 7)];
                ref += host_fp8_e4m3(hw[r * cols + c]) * sc * hx[c];
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(hw); free(hsu); free(hsb);
    } else if (quant_kind == 8) {
        /* GGUF Q4_0 */
        uint32_t bpr = cols / 32u;
        GgufQ40Block *hb = (GgufQ40Block *)malloc((size_t)rows * bpr * sizeof(GgufQ40Block));
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t b = 0; b < bpr; b++) {
                __half dh = __float2half(0.08f + 0.02f * ((r + b) % 5));
                memcpy(&hb[r * bpr + b].d_fp16, &dh, 2);
                for (int j = 0; j < 16; j++) hb[r * bpr + b].qs[j] = static_cast<uint8_t>(((r * 3 + b * 7 + j) & 15u) | (((r * 5 + j * 9) & 15u) << 4));
            }
        }
        GgufQ40Block *db;
        cudaMalloc(&db, (size_t)rows * bpr * sizeof(GgufQ40Block));
        cudaMemcpy(db, hb, (size_t)rows * bpr * sizeof(GgufQ40Block), cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_gguf_q4_0_qmv<<<rows, 32>>>(GgufQ40GemvDesc{ db, dx, dy, rows, cols });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(db);
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t b = 0; b < bpr; b++) {
                __half dh; memcpy(static_cast<void*>(&dh), &hb[r * bpr + b].d_fp16, 2);
                double sc = __half2float(dh);
                for (uint32_t j = 0; j < 32; j++) {
                    uint8_t byte = hb[r * bpr + b].qs[j & 15u];
                    int q = (j < 16u) ? ((int)(byte & 15u) - 8) : ((int)(byte >> 4u) - 8);
                    ref += (double)q * sc * hx[b * 32 + j];
                }
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(hb);
    } else if (quant_kind == 9) {
        /* EXL3 MUL1 H128 */
        uint16_t *hst = (uint16_t *)malloc((size_t)rows * cols * 2);
        float *hs = (float *)malloc(rows * 4);
        for (uint32_t r = 0; r < rows; r++) {
            hs[r] = 0.35f + 0.02f * (r % 9);
            for (uint32_t c = 0; c < cols; c++) hst[r * cols + c] = static_cast<uint16_t>((r * 257 + c * 131 + 19) & 0xFFFFu);
        }
        uint16_t *dst; float *ds;
        cudaMalloc(&dst, (size_t)rows * cols * 2); cudaMalloc(&ds, rows * 4);
        cudaMemcpy(dst, hst, (size_t)rows * cols * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, rows * 4, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_exl3_mul1_qmv<<<rows, 128>>>(Exl3GemvDesc{ dst, ds, dx, dy, rows, cols });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dst); cudaFree(ds);
        double *xr = (double *)malloc(cols * sizeof(double));
        for (uint32_t b = 0; b < cols / 128; b++) {
            for (uint32_t j = 0; j < 128; j++) xr[b * 128 + j] = hx[b * 128 + j];
            host_fwht(xr + b * 128, 128);
        }
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                uint32_t h = static_cast<uint32_t>(hst[r * cols + c]) * 0x83dcd12du;
                int s4 = static_cast<int>(h & 255u) + static_cast<int>((h >> 8) & 255u) +
                         static_cast<int>((h >> 16) & 255u) + static_cast<int>((h >> 24) & 255u) - 508;
                ref += ((double)s4 / 256.0) * xr[c];
            }
            ref *= hs[r];
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(xr); free(hst); free(hs);
    } else if (quant_kind == 10) {
        /* Bonsai 2-bit H1024 */
        uint32_t blocks = cols / 1024u, wpr = cols / 16u;
        uint32_t *hw = (uint32_t *)malloc((size_t)rows * wpr * 4);
        float *hs = (float *)malloc((size_t)rows * blocks * 4);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t b = 0; b < blocks; b++) hs[r * blocks + b] = 0.4f + 0.03f * ((r + b) % 5);
            for (uint32_t w = 0; w < wpr; w++) hw[r * wpr + w] = static_cast<uint32_t>((r * 0x1234567u) ^ (w * 0x9e3779b9u));
        }
        uint32_t *dw; float *ds;
        cudaMalloc(&dw, (size_t)rows * wpr * 4); cudaMalloc(&ds, (size_t)rows * blocks * 4);
        cudaMemcpy(dw, hw, (size_t)rows * wpr * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, (size_t)rows * blocks * 4, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_bonsai_h1024_qmv<<<rows, 256>>>(BonsaiGemvDesc{ dw, ds, dx, dy, rows, cols });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(ds);
        double *xr = (double *)malloc(cols * sizeof(double));
        for (uint32_t b = 0; b < blocks; b++) {
            for (uint32_t j = 0; j < 1024; j++) xr[b * 1024 + j] = hx[b * 1024 + j];
            host_fwht(xr + b * 1024, 1024);
        }
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                uint32_t q = (hw[r * wpr + (c >> 4)] >> ((c & 15u) * 2u)) & 3u;
                ref += ((double)q - 1.5) * hs[r * blocks + (c >> 10)] * xr[c];
            }
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(xr); free(hw); free(hs);
    } else if (quant_kind == 11) {
        /* W8A16 INT8 */
        int8_t *hw = (int8_t *)malloc((size_t)rows * cols);
        float *hs = (float *)malloc(rows * 4);
        for (uint32_t r = 0; r < rows; r++) {
            hs[r] = 0.015f + 0.002f * (r % 7);
            for (uint32_t c = 0; c < cols; c++) hw[r * cols + c] = static_cast<int8_t>(((int)((r * 17 + c * 31) % 251)) - 125);
        }
        int8_t *dw; float *ds;
        cudaMalloc(&dw, (size_t)rows * cols); cudaMalloc(&ds, rows * 4);
        cudaMemcpy(dw, hw, (size_t)rows * cols, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, hs, rows * 4, cudaMemcpyHostToDevice);
        GpuTimer tm; tm.start();
        k_spark_w8a16_qmv<<<rows, 32>>>(W8A16GemvDesc{ dw, ds, dx, dy, rows, cols });
        ce = tm.stop(us);
        if (ce == cudaSuccess) cudaMemcpy(hy, dy, rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(ds);
        for (uint32_t r = 0; r < rows && ce == cudaSuccess; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; c++) ref += (double)hw[r * cols + c] * (double)hx[c];
            ref *= hs[r];
            double e = fabs((double)hy[r] - ref); if (e > max_err) max_err = e;
        }
        free(hw); free(hs);
    } else {
        cudaFree(dx); cudaFree(dy); free(hx); free(hy);
        return BE_ERR_INVALID_ARG;
    }

    cudaFree(dx); cudaFree(dy); free(hx); free(hy);
    if (ce != cudaSuccess) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = us;
    return BE_OK;
}

/* Zero-page-cache O_DIRECT read into CUDA UMA pinned buffer + GPU FNV-1a verification */
extern "C" int32_t be_cuda_spark_verify_dio_arena(
    const char *path, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    if (!path || path_len == 0 || !out_probe) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    char pbuf[1024];
    if (path_len >= sizeof(pbuf)) return BE_ERR_INVALID_ARG;
    memcpy(pbuf, path, path_len);
    pbuf[path_len] = '\0';

    struct stat st{};
    if (stat(pbuf, &st) != 0 || st.st_size <= 0) return BE_ERR_IO_FAILED;
    size_t fsize = static_cast<size_t>(st.st_size);
    size_t aligned = (fsize + 4095u) & ~static_cast<size_t>(4095u);

    int fd = -1;
    if (be_spark_dio_open_readonly(pbuf, &fd) != BE_OK) return BE_ERR_IO_FAILED;

    void *host_buf = nullptr;
    if (posix_memalign(&host_buf, 4096, aligned) != 0) { be_spark_dio_close(fd); return BE_ERR_ALLOC_FAILED; }
    memset(host_buf, 0, aligned);

    uint64_t cached_before = read_linux_cached_kb();
    const size_t full_blocks = fsize & ~static_cast<size_t>(4095u);
    int32_t rc = BE_OK;
    if (full_blocks > 0) {
        be_dio_req_t req{ fd, 0, host_buf, full_blocks };
        rc = be_spark_dio_pread_batch(&req, 1);
    }
    if (rc == BE_OK && full_blocks < fsize) {
        /* Read non-4K tail block via direct pread so strict io_uring exact-length check never rejects EOF tails */
        ssize_t tn = pread(fd, static_cast<uint8_t*>(host_buf) + full_blocks, 4096u, static_cast<off_t>(full_blocks));
        if (tn < static_cast<ssize_t>(fsize - full_blocks)) rc = BE_ERR_IO_FAILED;
    }
    be_spark_dio_close(fd);
    uint64_t cached_after = read_linux_cached_kb();
    if (rc != BE_OK) { free(host_buf); return rc; }

    uint8_t *d_buf = nullptr; uint64_t *d_hash = nullptr;
    if (cudaMalloc(&d_buf, fsize) || cudaMalloc(&d_hash, sizeof(uint64_t))) {
        cudaFree(d_buf); cudaFree(d_hash); free(host_buf); return BE_ERR_ALLOC_FAILED;
    }
    cudaMemcpy(d_buf, host_buf, fsize, cudaMemcpyHostToDevice);
    free(host_buf);

    GpuTimer tm; tm.start();
    k_spark_fnv1a64<<<1, 1>>>(d_buf, fsize, d_hash);
    double us = 0.0;
    cudaError_t ce = tm.stop(us);
    uint64_t gpu_hash = 0;
    if (ce == cudaSuccess) cudaMemcpy(&gpu_hash, d_hash, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_buf); cudaFree(d_hash);
    if (ce != cudaSuccess) return BE_ERR_DISPATCH_FAILED;

    out_probe->status = (gpu_hash == expected_fnv1a) ? BE_OK : BE_ERR_INTERNAL;
    out_probe->elements = static_cast<uint32_t>(fsize);
    /* Store page cache growth in KiB (must be ~0 on O_DIRECT!) if hash matches, else 999999 */
    double delta_kb = (cached_after > cached_before) ? static_cast<double>(cached_after - cached_before) : 0.0;
    out_probe->max_abs_err = (gpu_hash == expected_fnv1a) ? delta_kb : 999999.0;
    out_probe->elapsed_us = us;
    return out_probe->status;
}

/* Live GB10 Hardware Roofline Microbenchmark Suite (5 runs, discard warmup, report median!) */
extern "C" int32_t be_cuda_spark_bench_roofline(uint32_t bench_kind, be_kernel_probe_t *out_probe) {
    if (!out_probe) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    const int kIters = 5;
    double times[kIters];

    if (bench_kind == 0 || bench_kind == 1) {
        /* 0: BF16 L1::no_allocate GEMV (4096 x 14336 = 117.4 MB); 1: Compact 12-bit BF12 GEMV (88.1 MB, +25% effective BW!) */
        const uint32_t R = 4096, C = 14336;
        __nv_bfloat16 *dw = nullptr; float *dx = nullptr, *dy = nullptr; uint32_t *dw12 = nullptr;
        size_t bf16_bytes = static_cast<size_t>(R) * C * 2u;
        size_t bf12_bytes = static_cast<size_t>(R) * (C / 8u) * 3u * 4u;
        cudaMalloc(&dw, bf16_bytes); cudaMalloc(&dx, C * 4); cudaMalloc(&dy, R * 4);
        cudaMemset(dw, 0x3C, bf16_bytes); cudaMemset(dx, 0x3F, C * 4);
        if (bench_kind == 1) {
            cudaMalloc(&dw12, bf12_bytes);
            size_t tot_g = static_cast<size_t>(R) * (C / 8u);
            k_spark_bf12_pack<<<static_cast<unsigned>((tot_g + 255) / 256), 256>>>(Bf12PackDesc{ dw, dw12, R, C });
            cudaDeviceSynchronize();
        }
        for (int it = 0; it < kIters; it++) {
            GpuTimer tm; tm.start();
            if (bench_kind == 0) k_spark_gemv_bf16_l1na<<<R / 4, 128>>>(GemvBf16Desc{ dw, dx, dy, R, C });
            else                 k_spark_bf12_gemv_l1na<<<R / 4, 128>>>(Bf12GemvDesc{ dw12, dx, dy, R, C });
            tm.stop(times[it]);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy); if (dw12) cudaFree(dw12);
        /* Sort 4 post-warmup probes [1..4] and take median */
        for (int i = 1; i < kIters; i++)
            for (int j = i + 1; j < kIters; j++)
                if (times[j] < times[i]) { double t = times[i]; times[i] = times[j]; times[j] = t; }
        double med_us = 0.5 * (times[2] + times[3]);
        /* Report effective BF16-equivalent GB/s in max_abs_err field for convenient display */
        double eff_gbps = (static_cast<double>(bf16_bytes) / 1e9) / (med_us / 1e6);
        out_probe->status = BE_OK;
        out_probe->elements = R * C;
        out_probe->elapsed_us = med_us;
        out_probe->max_abs_err = eff_gbps;
        return BE_OK;
    } else if (bench_kind == 2 || bench_kind == 3) {
        /* 2: NVFP4 OMMA.SF Tensor Core (2048^3 4-warp 64x64 SMEM-tiled); 3: MXFP8 QMMA.SF TC */
        const uint32_t M = 2048, N = 2048, K = 2048;
        uint8_t *da, *db, *dsa, *dsb; float *dc;
        if (bench_kind == 2) {
            cudaMalloc(&da, M * (K / 2)); cudaMalloc(&db, N * (K / 2));
            cudaMalloc(&dsa, M * (K / 16)); cudaMalloc(&dsb, N * (K / 16));
            cudaMemset(da, 0x22, M * (K / 2)); cudaMemset(db, 0x22, N * (K / 2));
            cudaMemset(dsa, 0x38, M * (K / 16)); cudaMemset(dsb, 0x38, N * (K / 16));
        } else {
            cudaMalloc(&da, M * K); cudaMalloc(&db, N * K);
            cudaMalloc(&dsa, M * (K / 32)); cudaMalloc(&dsb, N * (K / 32));
            cudaMemset(da, 0x38, M * K); cudaMemset(db, 0x38, N * K);
            cudaMemset(dsa, 0x7F, M * (K / 32)); cudaMemset(dsb, 0x7F, N * (K / 32));
        }
        cudaMalloc(&dc, static_cast<size_t>(M) * N * 4);
        for (int it = 0; it < kIters; it++) {
            GpuTimer tm; tm.start();
            if (bench_kind == 2) {
                k_spark_nvfp4_mma_gemm<<<dim3(N / 64, M / 64), 128>>>(Nvfp4MmaDesc{ da, dsa, db, dsb, dc, M, N, K, 1.0f });
            } else {
                k_spark_mxfp8_mma_gemm<<<dim3(N / 64, M / 64), 128>>>(Mxfp8MmaDesc{ da, dsa, db, dsb, dc, M, N, K });
            }
            tm.stop(times[it]);
        }
        cudaFree(da); cudaFree(db); cudaFree(dsa); cudaFree(dsb); cudaFree(dc);
        for (int i = 1; i < kIters; i++)
            for (int j = i + 1; j < kIters; j++)
                if (times[j] < times[i]) { double t = times[i]; times[i] = times[j]; times[j] = t; }
        double med_us = 0.5 * (times[2] + times[3]);
        double tflops = (2.0 * M * N * K / 1e12) / (med_us / 1e6);
        out_probe->status = BE_OK;
        out_probe->elements = M * N;
        out_probe->elapsed_us = med_us;
        out_probe->max_abs_err = tflops;
        return BE_OK;
    }
    return BE_ERR_INVALID_ARG;
}
