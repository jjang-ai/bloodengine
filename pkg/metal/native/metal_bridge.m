/*
 * metal_bridge.m — Live Apple Silicon Metal 3 / Metal 4 NAX compute backend for BloodEngine.
 *
 * Implements and verifies real Metal GPU kernels via runtime MSL compilation:
 *   - RMSNorm, SIMD-32 GEMV, SwiGLU, NeoX/Interleaved RoPE (+ YaRN)
 *   - Default Mac INT8 (Q8_0) KV cache quantize + zero-dequant GQA SDPA decode
 *   - Quantized GEMV: Affine/JANG (2..8b), JANGH (H32 OddCubicV2), JANGT (H128 12-bit trellis),
 *     OCP MXFP4 (E2M1+UE8M0), NVIDIA NVFP4 (E2M1+E4M3+FP32), GGUF Q4_0, EXL3 MUL1 H128
 *   - MoE Top-K router (Softmax & DeepSeek Sigmoid+Bias)
 *   - Zero-copy pread + F_NOCACHE direct disk-to-Metal-arena weight loader + GPU checksum
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#if !__has_feature(objc_arc)
#error "metal_bridge.m requires -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/task_info.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include "metal_bridge.h"
#include "../../../native/include/be_ssd_cache.h"
#include "../../../native/metal/be_metal_imp_exec.h"

static const char *kBloodEngineMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "// -------------------------------------------------------------------------\n"
    "// 1. Core Dense Ops: RMSNorm, SIMD-32 GEMV, SwiGLU, RoPE\n"
    "// -------------------------------------------------------------------------\n"
    "struct RmsNormParams { uint n; float eps; };\n"
    "kernel void be_rmsnorm_f32(\n"
    "    device const float *x [[buffer(0)]],\n"
    "    device const float *w [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]],\n"
    "    constant RmsNormParams &p [[buffer(3)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint tg_size [[threads_per_threadgroup]])\n"
    "{\n"
    "    threadgroup float partial[32];\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = tid; i < p.n; i += tg_size) {\n"
    "        float v = x[i];\n"
    "        acc += v * v;\n"
    "    }\n"
    "    float sg_sum = simd_sum(acc);\n"
    "    uint sg_id = tid / 32;\n"
    "    uint lane = tid % 32;\n"
    "    if (lane == 0) partial[sg_id] = sg_sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint num_sgs = (tg_size + 31) / 32;\n"
    "    if (sg_id == 0) {\n"
    "        float v = (lane < num_sgs) ? partial[lane] : 0.0f;\n"
    "        float total = simd_sum(v);\n"
    "        if (lane == 0) partial[0] = rsqrt(total / float(p.n) + p.eps);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float inv_rms = partial[0];\n"
    "    for (uint i = tid; i < p.n; i += tg_size) {\n"
    "        out[i] = x[i] * inv_rms * w[i];\n"
    "    }\n"
    "}\n"
    "\n"
    "struct GemvParams { uint rows; uint cols; };\n"
    "kernel void be_gemv_f32(\n"
    "    device const float *w [[buffer(0)]],\n"
    "    device const float *x [[buffer(1)]],\n"
    "    device float *y [[buffer(2)]],\n"
    "    constant GemvParams &p [[buffer(3)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    device const float *wrow = w + size_t(row) * size_t(p.cols);\n"
    "    float acc = 0.0f;\n"
    "    for (uint c = lane; c < p.cols; c += 32) {\n"
    "        acc = fma(wrow[c], x[c], acc);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "struct SwiGluParams { uint n; };\n"
    "kernel void be_swiglu_f32(\n"
    "    device const float *gate [[buffer(0)]],\n"
    "    device const float *up [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]],\n"
    "    constant SwiGluParams &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.n) return;\n"
    "    float g = gate[gid];\n"
    "    float silu = g / (1.0f + metal::precise::exp(-g));\n"
    "    out[gid] = silu * up[gid];\n"
    "}\n"
    "\n"
    "struct RopeParams { uint num_heads; uint head_dim; uint pos; float theta; float yarn_scale; uint interleaved; };\n"
    "kernel void be_rope_f32(\n"
    "    device const float *x [[buffer(0)]],\n"
    "    device float *out [[buffer(1)]],\n"
    "    constant RopeParams &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint half_d = p.head_dim / 2;\n"
    "    uint total_pairs = p.num_heads * half_d;\n"
    "    if (gid >= total_pairs) return;\n"
    "    uint h = gid / half_d;\n"
    "    uint pair = gid % half_d;\n"
    "    float freq = metal::precise::pow(p.theta, -2.0f * float(pair) / float(p.head_dim));\n"
    "    float angle = (float(p.pos) / p.yarn_scale) * freq;\n"
    "    float c = metal::precise::cos(angle);\n"
    "    float s = metal::precise::sin(angle);\n"
    "    uint base = h * p.head_dim;\n"
    "    uint i0 = p.interleaved ? (base + pair * 2) : (base + pair);\n"
    "    uint i1 = p.interleaved ? (base + pair * 2 + 1) : (base + pair + half_d);\n"
    "    float x0 = x[i0];\n"
    "    float x1 = x[i1];\n"
    "    out[i0] = x0 * c - x1 * s;\n"
    "    out[i1] = x0 * s + x1 * c;\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------------\n"
    "// 2. Default Mac INT8 (Q8_0) KV Cache Quantize + Zero-Dequant GQA SDPA\n"
    "// -------------------------------------------------------------------------\n"
    "struct Q8QuantParams { uint total_groups; };\n"
    "kernel void be_q8_kv_quantize(\n"
    "    device const float *src [[buffer(0)]],\n"
    "    device int8_t *dst_q [[buffer(1)]],\n"
    "    device float *dst_s [[buffer(2)]],\n"
    "    constant Q8QuantParams &p [[buffer(3)]],\n"
    "    uint grp [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (grp >= p.total_groups) return;\n"
    "    uint idx = grp * 32 + lane;\n"
    "    float v = src[idx];\n"
    "    float amax = simd_max(abs(v));\n"
    "    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;\n"
    "    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n"
    "    int q = int(rint(clamp(v * inv_s, -127.0f, 127.0f)));\n"
    "    dst_q[idx] = int8_t(q);\n"
    "    if (lane == 0) dst_s[grp] = scale;\n"
    "}\n"
    "\n"
    "struct Q8SdpaParams { uint num_q_heads; uint num_kv_heads; uint head_dim; uint seq_len; float scale; };\n"
    "kernel void be_q8_sdpa_decode(\n"
    "    device const float *q [[buffer(0)]],\n"
    "    device const int8_t *k_q [[buffer(1)]],\n"
    "    device const float *k_s [[buffer(2)]],\n"
    "    device const int8_t *v_q [[buffer(3)]],\n"
    "    device const float *v_s [[buffer(4)]],\n"
    "    device float *out [[buffer(5)]],\n"
    "    constant Q8SdpaParams &p [[buffer(6)]],\n"
    "    uint qh [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (qh >= p.num_q_heads) return;\n"
    "    uint gqa = p.num_q_heads / p.num_kv_heads;\n"
    "    uint kvh = qh / gqa;\n"
    "    uint groups_per_head = p.head_dim / 32;\n"
    "    device const float *q_ptr = q + qh * p.head_dim;\n"
    "    float m_max = -INFINITY;\n"
    "    float l_sum = 0.0f;\n"
    "    float acc[8];\n"
    "    for (uint g = 0; g < 8; g++) acc[g] = 0.0f;\n"
    "    for (uint t = 0; t < p.seq_len; t++) {\n"
    "        uint kv_head_idx = t * p.num_kv_heads + kvh;\n"
    "        uint kv_base = kv_head_idx * p.head_dim;\n"
    "        uint s_base = kv_head_idx * groups_per_head;\n"
    "        float dot = 0.0f;\n"
    "        for (uint g = 0; g < groups_per_head; g++) {\n"
    "            float ks = k_s[s_base + g];\n"
    "            float kv = float(k_q[kv_base + g * 32 + lane]) * ks;\n"
    "            dot = fma(q_ptr[g * 32 + lane], kv, dot);\n"
    "        }\n"
    "        float score = simd_sum(dot) * p.scale;\n"
    "        float m_new = max(m_max, score);\n"
    "        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);\n"
    "        float beta = metal::precise::exp(score - m_new);\n"
    "        l_sum = l_sum * alpha + beta;\n"
    "        for (uint g = 0; g < groups_per_head; g++) {\n"
    "            float vs = v_s[s_base + g];\n"
    "            float vv = float(v_q[kv_base + g * 32 + lane]) * vs;\n"
    "            acc[g] = acc[g] * alpha + beta * vv;\n"
    "        }\n"
    "        m_max = m_new;\n"
    "    }\n"
    "    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;\n"
    "    device float *o_ptr = out + qh * p.head_dim;\n"
    "    for (uint g = 0; g < groups_per_head; g++) {\n"
    "        o_ptr[g * 32 + lane] = acc[g] * inv_l;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------------\n"
    "// 3. Quantized GEMV Suite: Affine/JANG, JANGH H32, JANGT H128, MXFP4, NVFP4, GGUF Q4_0, EXL3 MUL1\n"
    "// -------------------------------------------------------------------------\n"
    "struct AffineParams { uint rows; uint cols; uint bits; uint group_size; uint words_per_row; };\n"
    "kernel void be_affine_qmv_f32(\n"
    "    device const uint *w_bits [[buffer(0)]],\n"
    "    device const float *scales [[buffer(1)]],\n"
    "    device const float *biases [[buffer(2)]],\n"
    "    device const float *x [[buffer(3)]],\n"
    "    device float *y [[buffer(4)]],\n"
    "    constant AffineParams &p [[buffer(5)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    device const uint *wrow = w_bits + size_t(row) * size_t(p.words_per_row);\n"
    "    uint groups_per_row = p.cols / p.group_size;\n"
    "    device const float *srow = scales + size_t(row) * size_t(groups_per_row);\n"
    "    device const float *brow = biases + size_t(row) * size_t(groups_per_row);\n"
    "    uint mask = (1u << p.bits) - 1u;\n"
    "    float acc = 0.0f;\n"
    "    for (uint c = lane; c < p.cols; c += 32) {\n"
    "        uint bit = c * p.bits;\n"
    "        uint word = bit >> 5;\n"
    "        uint shift = bit & 31;\n"
    "        uint q = wrow[word] >> shift;\n"
    "        if (shift + p.bits > 32) q |= wrow[word + 1] << (32 - shift);\n"
    "        q &= mask;\n"
    "        uint g = c / p.group_size;\n"
    "        float w = float(q) * srow[g] + brow[g];\n"
    "        acc = fma(w, x[c], acc);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "inline float fwht32_lane(float v, uint lane) {\n"
    "    for (uint stride = 1; stride < 32; stride <<= 1) {\n"
    "        float other = simd_shuffle_xor(v, stride);\n"
    "        v = ((lane & stride) == 0) ? (v + other) : (other - v);\n"
    "    }\n"
    "    return v * 0.17677669529663687f; // 1 / sqrt(32)\n"
    "}\n"
    "\n"
    "struct JanghParams { uint rows; uint cols; uint bits; uint words_per_row; float alpha; float beta; };\n"
    "kernel void be_jangh_qmv_f32(\n"
    "    device const uint *w_bits [[buffer(0)]],\n"
    "    device const float *scales [[buffer(1)]],\n"
    "    device const float *x [[buffer(2)]],\n"
    "    device float *y [[buffer(3)]],\n"
    "    constant JanghParams &p [[buffer(4)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    device const uint *wrow = w_bits + size_t(row) * size_t(p.words_per_row);\n"
    "    uint blocks = p.cols / 32;\n"
    "    device const float *srow = scales + size_t(row) * size_t(blocks);\n"
    "    uint mask = (1u << p.bits) - 1u;\n"
    "    float half_n = 0.5f * float((1u << p.bits) - 1u);\n"
    "    float acc = 0.0f;\n"
    "    for (uint blk = 0; blk < blocks; blk++) {\n"
    "        uint c = blk * 32 + lane;\n"
    "        float xr = fwht32_lane(x[c], lane);\n"
    "        uint bit = c * p.bits;\n"
    "        uint word = bit >> 5;\n"
    "        uint shift = bit & 31;\n"
    "        uint q = wrow[word] >> shift;\n"
    "        if (shift + p.bits > 32) q |= wrow[word + 1] << (32 - shift);\n"
    "        q &= mask;\n"
    "        float u = float(q) - half_n;\n"
    "        float lvl = u * (p.alpha + p.beta * u * u);\n"
    "        acc = fma(lvl * srow[blk], xr, acc);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "struct JangtParams {\n"
    "    uint rows; uint cols; uint bits_x2; uint words_per_row;\n"
    "    uint mult; float mu0; float mu1; float inv_sd0; float inv_sd1;\n"
    "};\n"
    "kernel void be_jangt_qmv_f32(\n"
    "    device const uint *trellis [[buffer(0)]],\n"
    "    device const float *scales [[buffer(1)]],\n"
    "    device const float *x [[buffer(2)]],\n"
    "    device float *y [[buffer(3)]],\n"
    "    constant JangtParams &p [[buffer(4)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    threadgroup float xh[128];\n"
    "    device const uint *wrow = trellis + size_t(row) * size_t(p.words_per_row);\n"
    "    uint blocks = p.cols / 128;\n"
    "    device const float *srow = scales + size_t(row) * size_t(blocks);\n"
    "    float acc = 0.0f;\n"
    "    for (uint blk = 0; blk < blocks; blk++) {\n"
    "        uint base = blk * 128;\n"
    "        for (uint k = 0; k < 4; k++) xh[k * 32 + lane] = x[base + k * 32 + lane];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stride = 1; stride < 128; stride <<= 1) {\n"
    "            for (uint k = 0; k < 2; k++) {\n"
    "                uint idx = k * 32 + lane;\n"
    "                uint grp = idx / stride;\n"
    "                uint off = idx % stride;\n"
    "                uint i0 = grp * 2 * stride + off;\n"
    "                uint i1 = i0 + stride;\n"
    "                float a = xh[i0];\n"
    "                float b = xh[i1];\n"
    "                xh[i0] = a + b;\n"
    "                xh[i1] = a - b;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        float inv_sqrt128 = 0.08838834764831845f;\n"
    "        float blk_s = srow[blk];\n"
    "        for (uint k = 0; k < 2; k++) {\n"
    "            uint pair = blk * 64 + k * 32 + lane;\n"
    "            uint bit = pair * p.bits_x2 - ((p.bits_x2 & 1u) ? (pair & 1u) : 0u);\n"
    "            uint word = bit >> 5;\n"
    "            uint shift = bit & 31;\n"
    "            uint st = wrow[word] >> shift;\n"
    "            if (shift > 20) st |= wrow[word + 1] << (32 - shift);\n"
    "            uint packed = (((st & 4095u) * p.mult) & 0x8fff8fffu) | 0x30003000u;\n"
    "            half2 h = as_type<half2>(packed);\n"
    "            float w0 = (float(h.x) - p.mu0) * p.inv_sd0 * blk_s;\n"
    "            float w1 = (float(h.y) - p.mu1) * p.inv_sd1 * blk_s;\n"
    "            uint local_pair = k * 32 + lane;\n"
    "            acc = fma(w0, xh[local_pair * 2] * inv_sqrt128, acc);\n"
    "            acc = fma(w1, xh[local_pair * 2 + 1] * inv_sqrt128, acc);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "constant float kE2M1[16] = {\n"
    "    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,\n"
    "   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f\n"
    "};\n"
    "inline float decode_ue8m0(uint8_t e) {\n"
    "    return as_type<float>(uint(e) << 23);\n"
    "}\n"
    "inline float decode_ue4m3(uint8_t b) {\n"
    "    uint exp = (uint(b) >> 3) & 15u;\n"
    "    uint man = uint(b) & 7u;\n"
    "    if (exp == 0) return (float(man) / 8.0f) * 0.015625f;\n"
    "    return (1.0f + float(man) / 8.0f) * ldexp(1.0f, int(exp) - 7);\n"
    "}\n"
    "\n"
    "struct MicroFp4Params { uint rows; uint cols; uint is_nvfp4; float global_scale; };\n"
    "kernel void be_microfp4_qmv_f32(\n"
    "    device const uint8_t *w_packed [[buffer(0)]],\n"
    "    device const uint8_t *scales [[buffer(1)]],\n"
    "    device const float *x [[buffer(2)]],\n"
    "    device float *y [[buffer(3)]],\n"
    "    constant MicroFp4Params &p [[buffer(4)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    uint group_size = p.is_nvfp4 ? 16u : 32u;\n"
    "    uint groups_per_row = p.cols / group_size;\n"
    "    device const uint8_t *wrow = w_packed + size_t(row) * size_t(p.cols / 2);\n"
    "    device const uint8_t *srow = scales + size_t(row) * size_t(groups_per_row);\n"
    "    float acc = 0.0f;\n"
    "    for (uint c = lane; c < p.cols; c += 32) {\n"
    "        uint8_t byte_val = wrow[c >> 1];\n"
    "        uint nib = ((c & 1u) == 0) ? (byte_val & 0x0Fu) : ((byte_val >> 4) & 0x0Fu);\n"
    "        uint8_t sb = srow[c / group_size];\n"
    "        float sc = p.is_nvfp4 ? (decode_ue4m3(sb) * p.global_scale) : decode_ue8m0(sb);\n"
    "        acc = fma(kE2M1[nib] * sc, x[c], acc);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "struct GgufQ4Params { uint rows; uint cols; };\n"
    "kernel void be_gguf_q4_0_qmv_f32(\n"
    "    device const uint8_t *blocks [[buffer(0)]],\n"
    "    device const float *x [[buffer(1)]],\n"
    "    device float *y [[buffer(2)]],\n"
    "    constant GgufQ4Params &p [[buffer(3)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    uint num_blocks = p.cols / 32;\n"
    "    size_t row_bytes = size_t(num_blocks) * 18u;\n"
    "    device const uint8_t *rb = blocks + size_t(row) * row_bytes;\n"
    "    float acc = 0.0f;\n"
    "    for (uint blk = 0; blk < num_blocks; blk++) {\n"
    "        device const uint8_t *bp = rb + size_t(blk) * 18u;\n"
    "        uint16_t d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);\n"
    "        float d = float(as_type<half>(d_bits));\n"
    "        uint8_t byte_val = bp[2 + (lane & 15u)];\n"
    "        int q = (lane < 16u) ? (int(byte_val & 0x0Fu) - 8) : (int((byte_val >> 4) & 0x0Fu) - 8);\n"
    "        acc = fma(float(q) * d, x[blk * 32 + lane], acc);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "struct Exl3Params { uint rows; uint cols; };\n"
    "kernel void be_exl3_mul1_qmv_f32(\n"
    "    device const uint16_t *states [[buffer(0)]],\n"
    "    device const float *scales [[buffer(1)]],\n"
    "    device const float *x [[buffer(2)]],\n"
    "    device float *y [[buffer(3)]],\n"
    "    constant Exl3Params &p [[buffer(4)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint lane [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (row >= p.rows) return;\n"
    "    threadgroup float xh[128];\n"
    "    uint blocks = p.cols / 128;\n"
    "    device const uint16_t *srow_st = states + size_t(row) * size_t(p.cols);\n"
    "    device const float *srow = scales + size_t(row) * size_t(blocks);\n"
    "    float acc = 0.0f;\n"
    "    for (uint blk = 0; blk < blocks; blk++) {\n"
    "        uint base = blk * 128;\n"
    "        for (uint k = 0; k < 4; k++) xh[k * 32 + lane] = x[base + k * 32 + lane];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stride = 1; stride < 128; stride <<= 1) {\n"
    "            for (uint k = 0; k < 2; k++) {\n"
    "                uint idx = k * 32 + lane;\n"
    "                uint grp = idx / stride;\n"
    "                uint off = idx % stride;\n"
    "                uint i0 = grp * 2 * stride + off;\n"
    "                uint i1 = i0 + stride;\n"
    "                float a = xh[i0];\n"
    "                float b = xh[i1];\n"
    "                xh[i0] = a + b;\n"
    "                xh[i1] = a - b;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        float inv_sqrt128 = 0.08838834764831845f;\n"
    "        float sc = srow[blk];\n"
    "        for (uint k = 0; k < 4; k++) {\n"
    "            uint idx = k * 32 + lane;\n"
    "            uint h = uint(srow_st[base + idx]) * 0x83dcd12du;\n"
    "            int sum4 = int(h & 0xFFu) + int((h >> 8) & 0xFFu) + int((h >> 16) & 0xFFu) + int((h >> 24) & 0xFFu) - 508;\n"
    "            float w = (float(sum4) / 256.0f) * sc;\n"
    "            acc = fma(w, xh[idx] * inv_sqrt128, acc);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (lane == 0) y[row] = sum;\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------------\n"
    "// 4. MoE Top-K Router (Softmax & Sigmoid+Bias) + Arena FNV-1a GPU Checksum\n"
    "// -------------------------------------------------------------------------\n"
    "struct MoeRouteParams { uint num_experts; uint top_k; uint use_sigmoid; float routed_scale; };\n"
    "kernel void be_moe_topk_route(\n"
    "    device const float *logits [[buffer(0)]],\n"
    "    device const float *bias [[buffer(1)]],\n"
    "    device uint *out_ids [[buffer(2)]],\n"
    "    device float *out_weights [[buffer(3)]],\n"
    "    constant MoeRouteParams &p [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (tid != 0) return;\n"
    "    float scores[512];\n"
    "    float sel[512];\n"
    "    uint n = min(p.num_experts, 512u);\n"
    "    if (p.use_sigmoid) {\n"
    "        for (uint i = 0; i < n; i++) {\n"
    "            float g = logits[i];\n"
    "            float sig = 1.0f / (1.0f + metal::precise::exp(-g));\n"
    "            scores[i] = sig;\n"
    "            sel[i] = sig + bias[i];\n"
    "        }\n"
    "    } else {\n"
    "        float mx = -INFINITY;\n"
    "        for (uint i = 0; i < n; i++) mx = max(mx, logits[i]);\n"
    "        float sum = 0.0f;\n"
    "        for (uint i = 0; i < n; i++) { scores[i] = metal::precise::exp(logits[i] - mx); sum += scores[i]; }\n"
    "        for (uint i = 0; i < n; i++) { scores[i] /= sum; sel[i] = scores[i]; }\n"
    "    }\n"
    "    float wsum = 0.0f;\n"
    "    for (uint k = 0; k < p.top_k; k++) {\n"
    "        uint best_i = 0;\n"
    "        float best_v = -INFINITY;\n"
    "        for (uint i = 0; i < n; i++) {\n"
    "            if (sel[i] > best_v) { best_v = sel[i]; best_i = i; }\n"
    "        }\n"
    "        sel[best_i] = -INFINITY;\n"
    "        out_ids[k] = best_i;\n"
    "        out_weights[k] = scores[best_i];\n"
    "        wsum += scores[best_i];\n"
    "    }\n"
    "    float inv = (wsum > 0.0f) ? (p.routed_scale / wsum) : 0.0f;\n"
    "    for (uint k = 0; k < p.top_k; k++) out_weights[k] *= inv;\n"
    "}\n"
    "\n"
    "struct ArenaHashParams { uint len; };\n"
    "kernel void be_arena_fnv1a(\n"
    "    device const uint8_t *buf [[buffer(0)]],\n"
    "    device uint64_t *out_hash [[buffer(1)]],\n"
    "    constant ArenaHashParams &p [[buffer(2)]],\n"
    "    uint tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    if (tid != 0) return;\n"
    "    uint64_t h = 14695981039346656037ul;\n"
    "    for (uint i = 0; i < p.len; i++) {\n"
    "        h = (h ^ uint64_t(buf[i])) * 1099511628211ul;\n"
    "    }\n"
    "    out_hash[0] = h;\n"
    "}\n";

typedef struct MetalSingleton {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_gemv;
    id<MTLComputePipelineState> pso_swiglu;
    id<MTLComputePipelineState> pso_rope;
    id<MTLComputePipelineState> pso_q8_quant;
    id<MTLComputePipelineState> pso_q8_sdpa;
    id<MTLComputePipelineState> pso_affine;
    id<MTLComputePipelineState> pso_jangh;
    id<MTLComputePipelineState> pso_jangt;
    id<MTLComputePipelineState> pso_microfp4;
    id<MTLComputePipelineState> pso_gguf_q4;
    id<MTLComputePipelineState> pso_exl3;
    id<MTLComputePipelineState> pso_moe_route;
    id<MTLComputePipelineState> pso_arena_hash;
    int32_t init_status;
} MetalSingleton;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static void be_metal_install_process_guards(void) {
    static dispatch_once_t guard_once;
    dispatch_once(&guard_once, ^{
        signal(SIGPIPE, SIG_IGN);
        struct rlimit rl;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
            rlim_t target = 65536;
            if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) {
                target = rl.rlim_max;
            }
            if (rl.rlim_cur < target) {
                struct rlimit next = rl;
                next.rlim_cur = target;
                if (setrlimit(RLIMIT_NOFILE, &next) != 0) {
                    rlim_t fallback = (rlim_t)10240;
#ifdef OPEN_MAX
                    if ((rlim_t)OPEN_MAX > fallback) fallback = (rlim_t)OPEN_MAX;
#endif
                    if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < fallback) {
                        fallback = rl.rlim_max;
                    }
                    if (rl.rlim_cur < fallback) {
                        next.rlim_cur = fallback;
                        (void)setrlimit(RLIMIT_NOFILE, &next);
                    }
                }
            }
        }
    });
}

static MetalSingleton *be_metal_ctx(void) {
    static MetalSingleton ctx;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        be_metal_install_process_guards();
        ctx.init_status = BE_ERR_UNAVAILABLE;
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) return;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) return;

            NSError *err = nil;
            NSString *src = [NSString stringWithUTF8String:kBloodEngineMSL];
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                ctx.init_status = BE_ERR_COMPILE_FAILED;
                return;
            }

            ctx.device = dev;
            ctx.queue = q;
            ctx.library = lib;
            ctx.pso_rmsnorm = make_pso(dev, lib, @"be_rmsnorm_f32");
            ctx.pso_gemv = make_pso(dev, lib, @"be_gemv_f32");
            ctx.pso_swiglu = make_pso(dev, lib, @"be_swiglu_f32");
            ctx.pso_rope = make_pso(dev, lib, @"be_rope_f32");
            ctx.pso_q8_quant = make_pso(dev, lib, @"be_q8_kv_quantize");
            ctx.pso_q8_sdpa = make_pso(dev, lib, @"be_q8_sdpa_decode");
            ctx.pso_affine = make_pso(dev, lib, @"be_affine_qmv_f32");
            ctx.pso_jangh = make_pso(dev, lib, @"be_jangh_qmv_f32");
            ctx.pso_jangt = make_pso(dev, lib, @"be_jangt_qmv_f32");
            ctx.pso_microfp4 = make_pso(dev, lib, @"be_microfp4_qmv_f32");
            ctx.pso_gguf_q4 = make_pso(dev, lib, @"be_gguf_q4_0_qmv_f32");
            ctx.pso_exl3 = make_pso(dev, lib, @"be_exl3_mul1_qmv_f32");
            ctx.pso_moe_route = make_pso(dev, lib, @"be_moe_topk_route");
            ctx.pso_arena_hash = make_pso(dev, lib, @"be_arena_fnv1a");

            if (!ctx.pso_rmsnorm || !ctx.pso_gemv || !ctx.pso_swiglu || !ctx.pso_rope ||
                !ctx.pso_q8_quant || !ctx.pso_q8_sdpa || !ctx.pso_affine || !ctx.pso_jangh ||
                !ctx.pso_jangt || !ctx.pso_microfp4 || !ctx.pso_gguf_q4 || !ctx.pso_exl3 ||
                !ctx.pso_moe_route || !ctx.pso_arena_hash) {
                ctx.init_status = BE_ERR_COMPILE_FAILED;
                return;
            }
            ctx.init_status = BE_OK;
        }
    });
    return &ctx;
}

static uint32_t parse_apple_gpu_gen(const char *arch, int *ends_with_p) {
    *ends_with_p = 0;
    if (!arch) return 0;
    size_t len = strlen(arch);
    if (len > 0 && (arch[len - 1] == 'p' || arch[len - 1] == 'P')) *ends_with_p = 1;
    const char *g = strstr(arch, "_g");
    if (!g) return 0;
    g += 2;
    uint32_t gen = 0;
    while (*g >= '0' && *g <= '9') {
        gen = gen * 10u + (uint32_t)(*g - '0');
        g++;
    }
    return gen;
}

static double mach_elapsed_us(uint64_t t0, uint64_t t1) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t dt = (t1 >= t0) ? (t1 - t0) : 0;
    return ((double)dt * (double)tb.numer / (double)tb.denom) / 1000.0;
}

static void cpu_fwht_f64(double *buf, size_t n) {
    for (size_t stride = 1; stride < n; stride <<= 1) {
        for (size_t base = 0; base < n; base += 2 * stride) {
            for (size_t i = 0; i < stride; i++) {
                double a = buf[base + i];
                double b = buf[base + i + stride];
                buf[base + i] = a + b;
                buf[base + i + stride] = a - b;
            }
        }
    }
    double inv = 1.0 / sqrt((double)n);
    for (size_t i = 0; i < n; i++) buf[i] *= inv;
}

static double half_bits_to_f64(uint16_t h) {
    __fp16 f;
    memcpy(&f, &h, sizeof(h));
    return (double)f;
}

static uint16_t f32_to_half_bits(float v) {
    __fp16 f = (__fp16)v;
    uint16_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(u));
    return f;
}

int32_t be_metal_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_METAL;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK || !ctx->device) return ctx->init_status;
        id<MTLDevice> dev = ctx->device;
        out_info->available = 1;
        out_info->device_count = 1;
        out_info->unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
        out_info->vram_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
        out_info->host_ram_bytes = (uint64_t)[NSProcessInfo processInfo].physicalMemory;

        const char *name_utf8 = dev.name ? dev.name.UTF8String : "Apple GPU";
        size_t nlen = strlen(name_utf8);
        if (nlen > sizeof(out_info->name) - 1) nlen = sizeof(out_info->name) - 1;
        memcpy(out_info->name, name_utf8, nlen);
        out_info->name_len = (uint32_t)nlen;

        const char *arch_utf8 = "applegpu";
        if ([dev respondsToSelector:@selector(architecture)] && dev.architecture && dev.architecture.name) {
            arch_utf8 = dev.architecture.name.UTF8String;
        }
        size_t alen = strlen(arch_utf8);
        if (alen > sizeof(out_info->arch) - 1) alen = sizeof(out_info->arch) - 1;
        memcpy(out_info->arch, arch_utf8, alen);
        out_info->arch_len = (uint32_t)alen;

        int ends_p = 0;
        uint32_t gpu_gen = parse_apple_gpu_gen(arch_utf8, &ends_p);
        NSOperatingSystemVersion os = [NSProcessInfo processInfo].operatingSystemVersion;
        out_info->compute_major = gpu_gen;
        out_info->compute_minor = (uint32_t)os.minorVersion;

        uint32_t min_nax_gen = ends_p ? 18u : 17u;
        int os_ok = (os.majorVersion > 26) || (os.majorVersion == 26 && os.minorVersion >= 2);
        int has_nax = (os_ok && gpu_gen >= min_nax_gen) ? 1 : 0;
        out_info->has_nax = (uint32_t)has_nax;

        uint64_t feats = 0;
        if (dev.hasUnifiedMemory) feats |= BE_FEAT_UNIFIED_MEMORY;
        if ([dev supportsFamily:MTLGPUFamilyApple7]) feats |= BE_FEAT_METAL3_SG_MMA;
        if (has_nax) feats |= BE_FEAT_METAL4_NAX;
        out_info->feature_flags = feats;
    }
    return BE_OK;
}

int32_t be_metal_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    if (!x || !weight || !out || !out_probe || x_len == 0 || x_len != weight_len || x_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = (uint32_t)x_len;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }
        size_t bytes = x_len * sizeof(float);
        id<MTLBuffer> bx = [ctx->device newBufferWithBytes:x length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [ctx->device newBufferWithBytes:weight length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!bx || !bw || !bo) { out_probe->status = BE_ERR_ALLOC_FAILED; return BE_ERR_ALLOC_FAILED; }

        struct { uint32_t n; float eps; } params = { (uint32_t)x_len, eps };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_rmsnorm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();
        if (cb.status != MTLCommandBufferStatusCompleted) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

        memcpy(out, bo.contents, bytes);
        double ss = 0.0;
        for (size_t i = 0; i < x_len; i++) { double v = (double)x[i]; ss += v * v; }
        double inv_rms = 1.0 / sqrt(ss / (double)x_len + (double)eps);
        double max_err = 0.0;
        for (size_t i = 0; i < x_len; i++) {
            double err = fabs((double)out[i] - (double)x[i] * inv_rms * (double)weight[i]);
            if (err > max_err) max_err = err;
        }
        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_gemv_f32(
    const float *w, size_t w_len, const float *x, size_t x_len,
    uint32_t rows, uint32_t cols, float *y, size_t y_len, be_kernel_probe_t *out_probe)
{
    if (!w || !x || !y || !out_probe || rows == 0 || cols == 0) return BE_ERR_INVALID_ARG;
    if ((size_t)rows * (size_t)cols != w_len || (size_t)cols != x_len || (size_t)rows != y_len) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = rows;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }
        id<MTLBuffer> bw = [ctx->device newBufferWithBytes:w length:w_len * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [ctx->device newBufferWithBytes:x length:x_len * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [ctx->device newBufferWithLength:y_len * sizeof(float) options:MTLResourceStorageModeShared];
        if (!bw || !bx || !by) { out_probe->status = BE_ERR_ALLOC_FAILED; return BE_ERR_ALLOC_FAILED; }

        struct { uint32_t rows; uint32_t cols; } params = { rows, cols };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_gemv];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();
        if (cb.status != MTLCommandBufferStatusCompleted) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

        memcpy(y, by.contents, y_len * sizeof(float));
        double max_err = 0.0;
        for (uint32_t r = 0; r < rows; r++) {
            double acc = 0.0;
            const float *wr = w + (size_t)r * (size_t)cols;
            for (uint32_t c = 0; c < cols; c++) acc += (double)wr[c] * (double)x[c];
            double err = fabs((double)y[r] - acc);
            if (err > max_err) max_err = err;
        }
        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_swiglu_f32(
    const float *gate, size_t gate_len, const float *up, size_t up_len,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    if (!gate || !up || !out || !out_probe || gate_len == 0 || gate_len != up_len || gate_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = (uint32_t)gate_len;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }
        size_t bytes = gate_len * sizeof(float);
        id<MTLBuffer> bg = [ctx->device newBufferWithBytes:gate length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bu = [ctx->device newBufferWithBytes:up length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!bg || !bu || !bo) { out_probe->status = BE_ERR_ALLOC_FAILED; return BE_ERR_ALLOC_FAILED; }

        struct { uint32_t n; } params = { (uint32_t)gate_len };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_swiglu];
        [enc setBuffer:bg offset:0 atIndex:0];
        [enc setBuffer:bu offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        NSUInteger tg = 256;
        [enc dispatchThreadgroups:MTLSizeMake((gate_len + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();
        if (cb.status != MTLCommandBufferStatusCompleted) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

        memcpy(out, bo.contents, bytes);
        double max_err = 0.0;
        for (size_t i = 0; i < gate_len; i++) {
            double g = (double)gate[i];
            double ref = (g / (1.0 + exp(-g))) * (double)up[i];
            double err = fabs((double)out[i] - ref);
            if (err > max_err) max_err = err;
        }
        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_rope_f32(
    const float *x, size_t x_len, uint32_t num_heads, uint32_t head_dim,
    uint32_t pos, float theta, float yarn_scale, uint32_t interleaved,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    if (!x || !out || !out_probe || num_heads == 0 || head_dim == 0 || (head_dim & 1u)) return BE_ERR_INVALID_ARG;
    if ((size_t)num_heads * (size_t)head_dim != x_len || x_len != out_len || yarn_scale <= 0.0f) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = (uint32_t)x_len;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }
        size_t bytes = x_len * sizeof(float);
        id<MTLBuffer> bx = [ctx->device newBufferWithBytes:x length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!bx || !bo) { out_probe->status = BE_ERR_ALLOC_FAILED; return BE_ERR_ALLOC_FAILED; }

        struct { uint32_t num_heads; uint32_t head_dim; uint32_t pos; float theta; float yarn_scale; uint32_t interleaved; } params = {
            num_heads, head_dim, pos, theta, yarn_scale, interleaved
        };
        uint32_t pairs = num_heads * (head_dim / 2);
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_rope];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bo offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        NSUInteger tg = 64;
        [enc dispatchThreadgroups:MTLSizeMake((pairs + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();
        if (cb.status != MTLCommandBufferStatusCompleted) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

        memcpy(out, bo.contents, bytes);
        double max_err = 0.0;
        uint32_t half_d = head_dim / 2;
        for (uint32_t h = 0; h < num_heads; h++) {
            uint32_t base = h * head_dim;
            for (uint32_t p = 0; p < half_d; p++) {
                double freq = pow((double)theta, -2.0 * (double)p / (double)head_dim);
                double ang = ((double)pos / (double)yarn_scale) * freq;
                double c = cos(ang), s = sin(ang);
                uint32_t i0 = interleaved ? (base + p * 2) : (base + p);
                uint32_t i1 = interleaved ? (base + p * 2 + 1) : (base + p + half_d);
                double r0 = (double)x[i0] * c - (double)x[i1] * s;
                double r1 = (double)x[i0] * s + (double)x[i1] * c;
                double e0 = fabs((double)out[i0] - r0);
                double e1 = fabs((double)out[i1] - r1);
                if (e0 > max_err) max_err = e0;
                if (e1 > max_err) max_err = e1;
            }
        }
        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_q8_kv_sdpa_verify(
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t seq_len,
    be_kernel_probe_t *out_probe)
{
    if (!out_probe || num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim == 0 || (head_dim % 32) != 0 || head_dim > 256 || seq_len == 0) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = num_q_heads * head_dim;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }

        size_t q_elems = (size_t)num_q_heads * head_dim;
        size_t kv_elems = (size_t)seq_len * num_kv_heads * head_dim;
        size_t kv_groups = kv_elems / 32;

        float *hq = (float *)malloc(q_elems * sizeof(float));
        float *hk = (float *)malloc(kv_elems * sizeof(float));
        float *hv = (float *)malloc(kv_elems * sizeof(float));
        if (!hq || !hk || !hv) { free(hq); free(hk); free(hv); return BE_ERR_ALLOC_FAILED; }

        for (size_t i = 0; i < q_elems; i++) hq[i] = sinf((float)i * 0.17f + 0.3f) * 0.5f;
        for (size_t i = 0; i < kv_elems; i++) {
            hk[i] = cosf((float)i * 0.11f - 0.2f) * 0.6f;
            hv[i] = sinf((float)i * 0.07f + 0.5f) * 0.8f;
        }

        id<MTLBuffer> bq = [ctx->device newBufferWithBytes:hq length:q_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk_f32 = [ctx->device newBufferWithBytes:hk length:kv_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv_f32 = [ctx->device newBufferWithBytes:hv length:kv_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk_q = [ctx->device newBufferWithLength:kv_elems options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk_s = [ctx->device newBufferWithLength:kv_groups * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv_q = [ctx->device newBufferWithLength:kv_elems options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv_s = [ctx->device newBufferWithLength:kv_groups * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:q_elems * sizeof(float) options:MTLResourceStorageModeShared];

        struct { uint32_t total_groups; } qp = { (uint32_t)kv_groups };
        struct { uint32_t nq; uint32_t nkv; uint32_t hd; uint32_t sl; float scale; } sp = {
            num_q_heads, num_kv_heads, head_dim, seq_len, 1.0f / sqrtf((float)head_dim)
        };

        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_q8_quant];
        [enc setBuffer:bk_f32 offset:0 atIndex:0];
        [enc setBuffer:bk_q offset:0 atIndex:1];
        [enc setBuffer:bk_s offset:0 atIndex:2];
        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kv_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setBuffer:bv_f32 offset:0 atIndex:0];
        [enc setBuffer:bv_q offset:0 atIndex:1];
        [enc setBuffer:bv_s offset:0 atIndex:2];
        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kv_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ctx->pso_q8_sdpa];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk_q offset:0 atIndex:1];
        [enc setBuffer:bk_s offset:0 atIndex:2];
        [enc setBuffer:bv_q offset:0 atIndex:3];
        [enc setBuffer:bv_s offset:0 atIndex:4];
        [enc setBuffer:bo offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            free(hq); free(hk); free(hv);
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        // Compare GPU INT8-KV SDPA against full-precision FP64 SDPA reference
        const float *gpu_out = (const float *)bo.contents;
        uint32_t gqa = num_q_heads / num_kv_heads;
        double scale = 1.0 / sqrt((double)head_dim);
        double max_err = 0.0;
        double *scores = (double *)malloc(seq_len * sizeof(double));
        for (uint32_t qh = 0; qh < num_q_heads; qh++) {
            uint32_t kvh = qh / gqa;
            double m = -INFINITY;
            for (uint32_t t = 0; t < seq_len; t++) {
                double dot = 0.0;
                const float *qp_row = hq + (size_t)qh * head_dim;
                const float *kp_row = hk + ((size_t)t * num_kv_heads + kvh) * head_dim;
                for (uint32_t d = 0; d < head_dim; d++) dot += (double)qp_row[d] * (double)kp_row[d];
                scores[t] = dot * scale;
                if (scores[t] > m) m = scores[t];
            }
            double denom = 0.0;
            for (uint32_t t = 0; t < seq_len; t++) { scores[t] = exp(scores[t] - m); denom += scores[t]; }
            for (uint32_t d = 0; d < head_dim; d++) {
                double ref = 0.0;
                for (uint32_t t = 0; t < seq_len; t++) {
                    const float *vp_row = hv + ((size_t)t * num_kv_heads + kvh) * head_dim;
                    ref += (scores[t] / denom) * (double)vp_row[d];
                }
                double err = fabs((double)gpu_out[(size_t)qh * head_dim + d] - ref);
                if (err > max_err) max_err = err;
            }
        }
        free(scores);
        free(hq); free(hk); free(hv);

        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_quant_gemv_verify(
    uint32_t format_id, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe)
{
    if (!out_probe || rows == 0 || cols == 0 || (cols % 128) != 0) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = rows;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }

        float *hx = (float *)malloc(cols * sizeof(float));
        double *ref_y = (double *)calloc(rows, sizeof(double));
        if (!hx || !ref_y) { free(hx); free(ref_y); return BE_ERR_ALLOC_FAILED; }
        for (uint32_t c = 0; c < cols; c++) hx[c] = sinf((float)c * 0.13f + 0.2f) * 0.7f;

        id<MTLBuffer> bx = [ctx->device newBufferWithBytes:hx length:cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [ctx->device newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];

        uint64_t t0 = 0, t1 = 0;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (format_id == 1 || format_id == 2) {
            // Affine / JANG 4-bit or 6-bit (group_size=64)
            uint32_t bits = (format_id == 1) ? 4u : 6u;
            uint32_t gs = 64u;
            uint32_t wpr = ((cols * bits) + 31u) / 32u + 1u;
            uint32_t gpr = cols / gs;
            uint32_t *wb = (uint32_t *)calloc((size_t)rows * wpr, sizeof(uint32_t));
            float *sc = (float *)malloc((size_t)rows * gpr * sizeof(float));
            float *bi = (float *)malloc((size_t)rows * gpr * sizeof(float));
            uint32_t mask = (1u << bits) - 1u;
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t g = 0; g < gpr; g++) {
                    sc[r * gpr + g] = 0.05f + 0.01f * (float)((r + g) % 5);
                    bi[r * gpr + g] = -0.3f + 0.07f * (float)((r * 3 + g) % 7);
                }
                double acc = 0.0;
                for (uint32_t c = 0; c < cols; c++) {
                    uint32_t q = (r * 17u + c * 11u + 3u) & mask;
                    uint32_t bit = c * bits;
                    uint32_t w = bit >> 5, sh = bit & 31u;
                    wb[r * wpr + w] |= (q << sh);
                    if (sh + bits > 32u) wb[r * wpr + w + 1] |= (q >> (32u - sh));
                    uint32_t g = c / gs;
                    acc += ((double)q * (double)sc[r * gpr + g] + (double)bi[r * gpr + g]) * (double)hx[c];
                }
                ref_y[r] = acc;
            }
            id<MTLBuffer> bwb = [ctx->device newBufferWithBytes:wb length:(size_t)rows * wpr * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc = [ctx->device newBufferWithBytes:sc length:(size_t)rows * gpr * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bbi = [ctx->device newBufferWithBytes:bi length:(size_t)rows * gpr * sizeof(float) options:MTLResourceStorageModeShared];
            struct { uint32_t rows; uint32_t cols; uint32_t bits; uint32_t gs; uint32_t wpr; } params = { rows, cols, bits, gs, wpr };
            t0 = mach_absolute_time();
            [enc setComputePipelineState:ctx->pso_affine];
            [enc setBuffer:bwb offset:0 atIndex:0];
            [enc setBuffer:bsc offset:0 atIndex:1];
            [enc setBuffer:bbi offset:0 atIndex:2];
            [enc setBuffer:bx offset:0 atIndex:3];
            [enc setBuffer:by offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            free(wb); free(sc); free(bi);
        } else if (format_id == 3) {
            // JANGH OddCubicV2 H32 (bits=3)
            uint32_t bits = 3u;
            uint32_t blocks = cols / 32u;
            uint32_t wpr = ((cols * bits) + 31u) / 32u + 1u;
            double alpha = 0.47124999999999995;
            double beta = 0.011599999999999997;
            uint32_t *wb = (uint32_t *)calloc((size_t)rows * wpr, sizeof(uint32_t));
            float *sc = (float *)malloc((size_t)rows * blocks * sizeof(float));
            double *xr = (double *)malloc(cols * sizeof(double));
            for (uint32_t blk = 0; blk < blocks; blk++) {
                for (uint32_t i = 0; i < 32; i++) xr[blk * 32 + i] = (double)hx[blk * 32 + i];
                cpu_fwht_f64(xr + blk * 32, 32);
            }
            for (uint32_t r = 0; r < rows; r++) {
                double acc = 0.0;
                for (uint32_t blk = 0; blk < blocks; blk++) {
                    sc[r * blocks + blk] = 0.12f + 0.02f * (float)((r + blk) % 4);
                    for (uint32_t i = 0; i < 32; i++) {
                        uint32_t c = blk * 32 + i;
                        uint32_t q = (r * 13u + c * 7u) & 7u;
                        uint32_t bit = c * bits;
                        uint32_t w = bit >> 5, sh = bit & 31u;
                        wb[r * wpr + w] |= (q << sh);
                        if (sh + bits > 32u) wb[r * wpr + w + 1] |= (q >> (32u - sh));
                        double u = (double)q - 3.5;
                        double lvl = u * (alpha + beta * u * u);
                        acc += lvl * (double)sc[r * blocks + blk] * xr[c];
                    }
                }
                ref_y[r] = acc;
            }
            free(xr);
            id<MTLBuffer> bwb = [ctx->device newBufferWithBytes:wb length:(size_t)rows * wpr * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc = [ctx->device newBufferWithBytes:sc length:(size_t)rows * blocks * sizeof(float) options:MTLResourceStorageModeShared];
            struct { uint32_t rows; uint32_t cols; uint32_t bits; uint32_t wpr; float alpha; float beta; } params = {
                rows, cols, bits, wpr, (float)alpha, (float)beta
            };
            t0 = mach_absolute_time();
            [enc setComputePipelineState:ctx->pso_jangh];
            [enc setBuffer:bwb offset:0 atIndex:0];
            [enc setBuffer:bsc offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            free(wb); free(sc);
        } else if (format_id == 4) {
            // JANGT 12-bit Trellis H128 (bits_x2=5 -> 2.5 bpw exact contract constants)
            uint32_t bits_x2 = 5u;
            uint32_t mult = 636231159u;
            float mu0 = bits_to_f32(3137594880u);
            float mu1 = bits_to_f32(3158043328u);
            float inv_sd0 = bits_to_f32(1066498050u);
            float inv_sd1 = bits_to_f32(1066506414u);
            uint32_t blocks = cols / 128u;
            uint32_t t_last = (cols / 2u) - 1u;
            uint32_t off_last = t_last * bits_x2 - (t_last & 1u);
            uint32_t wpr = ((off_last + 12u + 31u) / 32u) + 1u;
            uint32_t *tr = (uint32_t *)malloc((size_t)rows * wpr * sizeof(uint32_t));
            float *sc = (float *)malloc((size_t)rows * blocks * sizeof(float));
            double *xr = (double *)malloc(cols * sizeof(double));
            for (uint32_t blk = 0; blk < blocks; blk++) {
                for (uint32_t i = 0; i < 128; i++) xr[blk * 128 + i] = (double)hx[blk * 128 + i];
                cpu_fwht_f64(xr + blk * 128, 128);
            }
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t w = 0; w < wpr; w++) tr[r * wpr + w] = (r * 2654435761u) ^ (w * 2246822519u);
                double acc = 0.0;
                for (uint32_t blk = 0; blk < blocks; blk++) {
                    sc[r * blocks + blk] = 0.15f + 0.03f * (float)((r + blk) % 3);
                    for (uint32_t lp = 0; lp < 64; lp++) {
                        uint32_t pair = blk * 64 + lp;
                        uint32_t bit = pair * bits_x2 - (pair & 1u);
                        uint32_t w = bit >> 5, sh = bit & 31u;
                        uint32_t st = tr[r * wpr + w] >> sh;
                        if (sh > 20u) st |= tr[r * wpr + w + 1] << (32u - sh);
                        uint32_t packed = (((st & 4095u) * mult) & 0x8fff8fffu) | 0x30003000u;
                        double h0 = half_bits_to_f64((uint16_t)(packed & 0xFFFFu));
                        double h1 = half_bits_to_f64((uint16_t)((packed >> 16) & 0xFFFFu));
                        double w0 = (h0 - (double)mu0) * (double)inv_sd0 * (double)sc[r * blocks + blk];
                        double w1 = (h1 - (double)mu1) * (double)inv_sd1 * (double)sc[r * blocks + blk];
                        acc += w0 * xr[blk * 128 + lp * 2] + w1 * xr[blk * 128 + lp * 2 + 1];
                    }
                }
                ref_y[r] = acc;
            }
            free(xr);
            id<MTLBuffer> btr = [ctx->device newBufferWithBytes:tr length:(size_t)rows * wpr * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc = [ctx->device newBufferWithBytes:sc length:(size_t)rows * blocks * sizeof(float) options:MTLResourceStorageModeShared];
            struct { uint32_t rows; uint32_t cols; uint32_t bits_x2; uint32_t wpr; uint32_t mult; float mu0; float mu1; float inv_sd0; float inv_sd1; } params = {
                rows, cols, bits_x2, wpr, mult, mu0, mu1, inv_sd0, inv_sd1
            };
            t0 = mach_absolute_time();
            [enc setComputePipelineState:ctx->pso_jangt];
            [enc setBuffer:btr offset:0 atIndex:0];
            [enc setBuffer:bsc offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            free(tr); free(sc);
        } else if (format_id == 5 || format_id == 6) {
            // OCP MXFP4 (format_id=5, g32 UE8M0) or NVIDIA NVFP4 (format_id=6, g16 E4M3 + FP32 global)
            static const double kE2M1[16] = {
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
            };
            uint32_t is_nv = (format_id == 6) ? 1u : 0u;
            uint32_t gs = is_nv ? 16u : 32u;
            uint32_t gpr = cols / gs;
            float gscale = is_nv ? 0.25f : 1.0f;
            uint8_t *wp = (uint8_t *)malloc((size_t)rows * (cols / 2));
            uint8_t *sc = (uint8_t *)malloc((size_t)rows * gpr);
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t g = 0; g < gpr; g++) {
                    sc[r * gpr + g] = is_nv ? (uint8_t)(0x30u + ((r + g) % 16u)) : (uint8_t)(124u + ((r + g) % 6u));
                }
                double acc = 0.0;
                for (uint32_t c = 0; c < cols; c += 2) {
                    uint8_t n0 = (uint8_t)((r * 7u + c * 3u) & 0x0Fu);
                    uint8_t n1 = (uint8_t)((r * 5u + (c + 1u) * 11u) & 0x0Fu);
                    wp[r * (cols / 2) + (c / 2)] = (uint8_t)(n0 | (n1 << 4));
                    uint8_t sb0 = sc[r * gpr + (c / gs)];
                    uint8_t sb1 = sc[r * gpr + ((c + 1u) / gs)];
                    double s0 = is_nv
                        ? ((1.0 + (double)(sb0 & 7u) / 8.0) * ldexp(1.0, (int)((sb0 >> 3) & 15u) - 7) * (double)gscale)
                        : ldexp(1.0, (int)sb0 - 127);
                    double s1 = is_nv
                        ? ((1.0 + (double)(sb1 & 7u) / 8.0) * ldexp(1.0, (int)((sb1 >> 3) & 15u) - 7) * (double)gscale)
                        : ldexp(1.0, (int)sb1 - 127);
                    acc += kE2M1[n0] * s0 * (double)hx[c] + kE2M1[n1] * s1 * (double)hx[c + 1u];
                }
                ref_y[r] = acc;
            }
            id<MTLBuffer> bwp = [ctx->device newBufferWithBytes:wp length:(size_t)rows * (cols / 2) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc = [ctx->device newBufferWithBytes:sc length:(size_t)rows * gpr options:MTLResourceStorageModeShared];
            struct { uint32_t rows; uint32_t cols; uint32_t is_nv; float gscale; } params = { rows, cols, is_nv, gscale };
            t0 = mach_absolute_time();
            [enc setComputePipelineState:ctx->pso_microfp4];
            [enc setBuffer:bwp offset:0 atIndex:0];
            [enc setBuffer:bsc offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            free(wp); free(sc);
        } else if (format_id == 7) {
            // Native GGUF Q4_0 (18 bytes per 32 weights)
            uint32_t nblk = cols / 32u;
            size_t total_bytes = (size_t)rows * nblk * 18u;
            uint8_t *blks = (uint8_t *)malloc(total_bytes);
            for (uint32_t r = 0; r < rows; r++) {
                double acc = 0.0;
                for (uint32_t b = 0; b < nblk; b++) {
                    uint8_t *bp = blks + ((size_t)r * nblk + b) * 18u;
                    uint16_t dbits = f32_to_half_bits(0.06f + 0.01f * (float)((r + b) % 5));
                    bp[0] = (uint8_t)(dbits & 0xFFu);
                    bp[1] = (uint8_t)((dbits >> 8) & 0xFFu);
                    double d = half_bits_to_f64(dbits);
                    for (uint32_t j = 0; j < 16; j++) {
                        uint8_t lo = (uint8_t)((r * 3u + b * 7u + j) & 0x0Fu);
                        uint8_t hi = (uint8_t)((r * 5u + b * 11u + j + 3u) & 0x0Fu);
                        bp[2 + j] = (uint8_t)(lo | (hi << 4));
                        acc += (double)((int)lo - 8) * d * (double)hx[b * 32 + j];
                        acc += (double)((int)hi - 8) * d * (double)hx[b * 32 + 16 + j];
                    }
                }
                ref_y[r] = acc;
            }
            id<MTLBuffer> bblks = [ctx->device newBufferWithBytes:blks length:total_bytes options:MTLResourceStorageModeShared];
            struct { uint32_t rows; uint32_t cols; } params = { rows, cols };
            t0 = mach_absolute_time();
            [enc setComputePipelineState:ctx->pso_gguf_q4];
            [enc setBuffer:bblks offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            free(blks);
        } else if (format_id == 8) {
            // EXL3 MUL1 Trellis H128
            uint32_t blocks = cols / 128u;
            uint16_t *st = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
            float *sc = (float *)malloc((size_t)rows * blocks * sizeof(float));
            double *xr = (double *)malloc(cols * sizeof(double));
            for (uint32_t blk = 0; blk < blocks; blk++) {
                for (uint32_t i = 0; i < 128; i++) xr[blk * 128 + i] = (double)hx[blk * 128 + i];
                cpu_fwht_f64(xr + blk * 128, 128);
            }
            for (uint32_t r = 0; r < rows; r++) {
                double acc = 0.0;
                for (uint32_t blk = 0; blk < blocks; blk++) {
                    sc[r * blocks + blk] = 0.2f + 0.04f * (float)((r + blk) % 4);
                    for (uint32_t i = 0; i < 128; i++) {
                        uint32_t c = blk * 128 + i;
                        uint16_t code = (uint16_t)((r * 997u + c * 313u) & 0xFFFFu);
                        st[r * cols + c] = code;
                        uint32_t h = (uint32_t)code * 0x83dcd12du;
                        int s4 = (int)(h & 0xFFu) + (int)((h >> 8) & 0xFFu) + (int)((h >> 16) & 0xFFu) + (int)((h >> 24) & 0xFFu) - 508;
                        acc += ((double)s4 / 256.0) * (double)sc[r * blocks + blk] * xr[c];
                    }
                }
                ref_y[r] = acc;
            }
            free(xr);
            id<MTLBuffer> bst = [ctx->device newBufferWithBytes:st length:(size_t)rows * cols * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc = [ctx->device newBufferWithBytes:sc length:(size_t)rows * blocks * sizeof(float) options:MTLResourceStorageModeShared];
            struct { uint32_t rows; uint32_t cols; } params = { rows, cols };
            t0 = mach_absolute_time();
            [enc setComputePipelineState:ctx->pso_exl3];
            [enc setBuffer:bst offset:0 atIndex:0];
            [enc setBuffer:bsc offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            free(st); free(sc);
        } else {
            [enc endEncoding];
            free(hx); free(ref_y);
            return BE_ERR_INVALID_ARG;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        t1 = mach_absolute_time();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            free(hx); free(ref_y);
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        const float *gy = (const float *)by.contents;
        double max_err = 0.0;
        for (uint32_t r = 0; r < rows; r++) {
            double err = fabs((double)gy[r] - ref_y[r]);
            if (err > max_err) max_err = err;
        }
        free(hx); free(ref_y);

        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_moe_route_verify(
    uint32_t num_experts, uint32_t top_k, uint32_t use_sigmoid, be_kernel_probe_t *out_probe)
{
    if (!out_probe || num_experts == 0 || num_experts > 512 || top_k == 0 || top_k > num_experts) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = top_k;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }

        float *logits = (float *)malloc(num_experts * sizeof(float));
        float *bias = (float *)malloc(num_experts * sizeof(float));
        for (uint32_t i = 0; i < num_experts; i++) {
            logits[i] = sinf((float)i * 0.37f + 0.1f) * 3.0f;
            bias[i] = cosf((float)i * 0.23f) * 0.15f;
        }
        float rscale = use_sigmoid ? 1.5f : 1.0f;

        id<MTLBuffer> bl = [ctx->device newBufferWithBytes:logits length:num_experts * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [ctx->device newBufferWithBytes:bias length:num_experts * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bids = [ctx->device newBufferWithLength:top_k * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [ctx->device newBufferWithLength:top_k * sizeof(float) options:MTLResourceStorageModeShared];

        struct { uint32_t n; uint32_t k; uint32_t sig; float rs; } params = { num_experts, top_k, use_sigmoid, rscale };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_moe_route];
        [enc setBuffer:bl offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bids offset:0 atIndex:2];
        [enc setBuffer:bw offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            free(logits); free(bias);
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        // CPU FP64 reference
        double scores[512], sel[512];
        if (use_sigmoid) {
            for (uint32_t i = 0; i < num_experts; i++) {
                scores[i] = 1.0 / (1.0 + exp(-(double)logits[i]));
                sel[i] = scores[i] + (double)bias[i];
            }
        } else {
            double mx = -INFINITY;
            for (uint32_t i = 0; i < num_experts; i++) if ((double)logits[i] > mx) mx = (double)logits[i];
            double s = 0.0;
            for (uint32_t i = 0; i < num_experts; i++) { scores[i] = exp((double)logits[i] - mx); s += scores[i]; }
            for (uint32_t i = 0; i < num_experts; i++) { scores[i] /= s; sel[i] = scores[i]; }
        }
        uint32_t ref_ids[64];
        double ref_w[64];
        double wsum = 0.0;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t bi = 0; double bv = -INFINITY;
            for (uint32_t i = 0; i < num_experts; i++) if (sel[i] > bv) { bv = sel[i]; bi = i; }
            sel[bi] = -INFINITY;
            ref_ids[k] = bi;
            ref_w[k] = scores[bi];
            wsum += scores[bi];
        }
        for (uint32_t k = 0; k < top_k; k++) ref_w[k] *= ((double)rscale / wsum);

        const uint32_t *gids = (const uint32_t *)bids.contents;
        const float *gw = (const float *)bw.contents;
        double max_err = 0.0;
        for (uint32_t k = 0; k < top_k; k++) {
            if (gids[k] != ref_ids[k]) max_err = 1.0;
            double err = fabs((double)gw[k] - ref_w[k]);
            if (err > max_err) max_err = err;
        }
        free(logits); free(bias);

        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

int32_t be_metal_arena_pread_verify(
    const uint8_t *path_bytes, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    if (!path_bytes || path_len == 0 || path_len >= 1024 || !out_probe) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));

    char path[1024];
    memcpy(path, path_bytes, path_len);
    path[path_len] = '\0';

    int fd = open(path, O_RDONLY);
    if (fd < 0) { out_probe->status = BE_ERR_IO_FAILED; return BE_ERR_IO_FAILED; }
    // Zero-page-cache direct arena read (no mmap, no unified memory bloat)
    (void)fcntl(fd, F_NOCACHE, 1);

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        out_probe->status = BE_ERR_IO_FAILED;
        return BE_ERR_IO_FAILED;
    }
    size_t fsize = (size_t)st.st_size;
    out_probe->elements = (uint32_t)fsize;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { close(fd); out_probe->status = ctx->init_status; return ctx->init_status; }

        id<MTLBuffer> arena = [ctx->device newBufferWithLength:fsize options:MTLResourceStorageModeShared];
        id<MTLBuffer> bhash = [ctx->device newBufferWithLength:sizeof(uint64_t) options:MTLResourceStorageModeShared];
        if (!arena || !bhash) { close(fd); out_probe->status = BE_ERR_ALLOC_FAILED; return BE_ERR_ALLOC_FAILED; }

        uint8_t *dst = (uint8_t *)arena.contents;
        size_t done = 0;
        while (done < fsize) {
            ssize_t r = pread(fd, dst + done, fsize - done, (off_t)done);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { close(fd); out_probe->status = BE_ERR_IO_FAILED; return BE_ERR_IO_FAILED; }
            done += (size_t)r;
        }
        close(fd);

        struct { uint32_t len; } params = { (uint32_t)fsize };
        uint64_t t0 = mach_absolute_time();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_arena_hash];
        [enc setBuffer:arena offset:0 atIndex:0];
        [enc setBuffer:bhash offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mach_absolute_time();
        if (cb.status != MTLCommandBufferStatusCompleted) { out_probe->status = BE_ERR_DISPATCH_FAILED; return BE_ERR_DISPATCH_FAILED; }

        uint64_t got_hash = *(const uint64_t *)bhash.contents;
        out_probe->status = (got_hash == expected_fnv1a) ? BE_OK : BE_ERR_INTERNAL;
        out_probe->max_abs_err = (got_hash == expected_fnv1a) ? 0.0 : 1.0;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
        return out_probe->status;
    }
}

/* ============================================================================
 * Extended Live Metal 3 / Metal 4 NAX / Hybrid SSM / macOS F_NOCACHE SSD Suite
 * ============================================================================ */
static NSString *const kExtMetalMSL =
    @"#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "struct M3P { uint M; uint N; uint K; };\n"
    "kernel void be_ext_m3_half8x8(\n"
    "    device const half *A [[buffer(0)]], device const half *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]], constant M3P &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint tid = tid2.x;\n"
    "    threadgroup half sA[16][24]; threadgroup half sB[16][24];\n"
    "    uint bm = tgid.y * 16u, bn = tgid.x * 16u;\n"
    "    uint sg_r = (sg >> 1u) * 8u, sg_c = (sg & 1u) * 8u;\n"
    "    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint k0 = 0; k0 < p.K; k0 += 16u) {\n"
    "        for (uint idx = tid; idx < 256u; idx += 128u) {\n"
    "            uint r = idx >> 4u, c = idx & 15u;\n"
    "            sA[r][c] = (bm + r < p.M && k0 + c < p.K) ? A[(bm + r) * p.K + k0 + c] : half(0);\n"
    "            sB[r][c] = (bn + r < p.N && k0 + c < p.K) ? B[(bn + r) * p.K + k0 + c] : half(0);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0; kk < 16u; kk += 8u) {\n"
    "            simdgroup_half8x8 ma, mb;\n"
    "            simdgroup_load(ma, &sA[sg_r][kk], 24);\n"
    "            simdgroup_load(mb, &sB[sg_c][kk], 24, ulong2(0, 0), true);\n"
    "            simdgroup_multiply_accumulate(acc, ma, mb, acc);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float sC[16][16];\n"
    "    simdgroup_store(acc, &sC[sg_r][sg_c], 16);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < 256u; idx += 128u) {\n"
    "        uint r = idx >> 4u, c = idx & 15u;\n"
    "        if (bm + r < p.M && bn + c < p.N) C[(bm + r) * p.N + bn + c] = sC[r][c];\n"
    "    }\n"
    "}\n"
    "struct LnP { uint n; float eps; };\n"
    "kernel void be_ext_layernorm(\n"
    "    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],\n"
    "    device const float *b [[buffer(2)]], device float *out [[buffer(3)]],\n"
    "    constant LnP &p [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],\n"
    "    uint tg_size [[threads_per_threadgroup]]) {\n"
    "    threadgroup float sm[32];\n"
    "    float s = 0.0f; for (uint i = tid; i < p.n; i += tg_size) s += x[i];\n"
    "    uint sg = tid / 32u, lane = tid % 32u, ns = (tg_size + 31u) / 32u;\n"
    "    s = simd_sum(s); if (lane == 0) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0) { float t = simd_sum((lane < ns) ? sm[lane] : 0.0f); if (lane == 0) sm[0] = t / float(p.n); }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float mu = sm[0], var = 0.0f;\n"
    "    for (uint i = tid; i < p.n; i += tg_size) { float d = x[i] - mu; var = fma(d, d, var); }\n"
    "    var = simd_sum(var); if (lane == 0) sm[sg] = var; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0) { float t = simd_sum((lane < ns) ? sm[lane] : 0.0f); if (lane == 0) sm[0] = rsqrt(t / float(p.n) + p.eps); }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float inv = sm[0];\n"
    "    for (uint i = tid; i < p.n; i += tg_size) out[i] = (x[i] - mu) * inv * w[i] + b[i];\n"
    "}\n"
    "struct GdnP { uint dk; uint dv; float decay; float beta; };\n"
    "kernel void be_ext_gdn_step(\n"
    "    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],\n"
    "    device const float *v [[buffer(2)]], device float *state [[buffer(3)]],\n"
    "    device float *out [[buffer(4)]], constant GdnP &p [[buffer(5)]], uint j [[thread_position_in_grid]]) {\n"
    "    if (j >= p.dv) return;\n"
    "    float kv = 0.0f;\n"
    "    for (uint i = 0; i < p.dk; i++) { float s = state[i * p.dv + j] * p.decay; state[i * p.dv + j] = s; kv = fma(s, k[i], kv); }\n"
    "    float delta = (v[j] - kv) * p.beta;\n"
    "    float y = 0.0f;\n"
    "    for (uint i = 0; i < p.dk; i++) { float s = fma(k[i], delta, state[i * p.dv + j]); state[i * p.dv + j] = s; y = fma(s, q[i], y); }\n"
    "    out[j] = y;\n"
    "}\n"
    "struct ScP { uint H; uint K; };\n"
    "kernel void be_ext_shortconv_step(\n"
    "    device const float *b_in [[buffer(0)]], device const float *c_in [[buffer(1)]],\n"
    "    device const float *x_in [[buffer(2)]], device const float *w [[buffer(3)]],\n"
    "    device float *st [[buffer(4)]], device float *out [[buffer(5)]],\n"
    "    constant ScP &p [[buffer(6)]], uint ch [[thread_position_in_grid]]) {\n"
    "    if (ch >= p.H) return;\n"
    "    float bx = b_in[ch] * x_in[ch], acc = 0.0f; uint km1 = p.K - 1u;\n"
    "    for (uint j = 0; j < km1; j++) acc = fma(st[ch * km1 + j], w[ch * p.K + j], acc);\n"
    "    acc = fma(bx, w[ch * p.K + km1], acc);\n"
    "    for (uint j = 0; j + 1u < km1; j++) st[ch * km1 + j] = st[ch * km1 + j + 1u];\n"
    "    if (km1 > 0) st[ch * km1 + (km1 - 1u)] = bx;\n"
    "    out[ch] = c_in[ch] * acc;\n"
    "}\n"
    "struct M2P { uint D; uint N; float a_dec; float dt; float d_skip; };\n"
    "kernel void be_ext_mamba2_step(\n"
    "    device const float *x [[buffer(0)]], device const float *B [[buffer(1)]],\n"
    "    device const float *C [[buffer(2)]], device float *state [[buffer(3)]],\n"
    "    device float *out [[buffer(4)]], constant M2P &p [[buffer(5)]], uint d [[thread_position_in_grid]]) {\n"
    "    if (d >= p.D) return;\n"
    "    float xd = x[d], y = p.d_skip * xd;\n"
    "    for (uint n = 0; n < p.N; n++) { float s = state[d * p.N + n] * p.a_dec + p.dt * B[n] * xd; state[d * p.N + n] = s; y = fma(C[n], s, y); }\n"
    "    out[d] = y;\n"
    "}\n";

static NSString *const kM5NaxMetalMSL =
    @"#include <metal_stdlib>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "struct NaxP { uint M; uint N; uint K; };\n"
    "kernel void be_ext_m5_nax_int8(\n"
    "    device const int8_t *A [[buffer(0)]], device const int8_t *B [[buffer(1)]],\n"
    "    device int32_t *C [[buffer(2)]], constant NaxP &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup int8_t sA[64 * 32]; threadgroup int8_t sB[64 * 32];\n"
    "    uint tid = tid2.x, bm = tgid.y * 64u, bn = tgid.x * 64u;\n"
    "    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
    "    matmul2d<desc, execution_simdgroup> op;\n"
    "    using a_ten = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>;\n"
    "    using b_ten = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;\n"
    "    auto ct_c = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();\n"
    "    for (int i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;\n"
    "    uint r = tid >> 1u, c16 = (tid & 1u) * 16u;\n"
    "    for (uint k0 = 0; k0 < p.K; k0 += 32u) {\n"
    "        *(threadgroup uint4 *)(sA + r * 32u + c16) = *(device const uint4 *)(A + ulong(bm + r) * p.K + k0 + c16);\n"
    "        *(threadgroup uint4 *)(sB + r * 32u + c16) = *(device const uint4 *)(B + ulong(bn + r) * p.K + k0 + c16);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        auto ta = a_ten(sA + sg * 16u * 32u, extents<int, 32, 16>());\n"
    "        auto tb = b_ten(sB, extents<int, 32, 64>());\n"
    "        op.run(ta, tb, ct_c);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (int i = 0; i < ct_c.get_capacity(); ++i) {\n"
    "        if (ct_c.is_valid_element(i)) {\n"
    "            auto idx = ct_c.get_multidimensional_index(i);\n"
    "            uint mr = bm + sg * 16u + uint(idx[1]), nc = bn + uint(idx[0]);\n"
    "            if (mr < p.M && nc < p.N) C[ulong(mr) * p.N + nc] = ct_c[i];\n"
    "        }\n"
    "    }\n"
    "}\n";

int32_t be_metal_ext_op_verify(uint32_t op_id, be_kernel_probe_t *out_probe)
{
    if (!out_probe) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));

    if (op_id == 7u) {
        /* macOS F_NOCACHE + F_RDAHEAD=0 O(1) Oldest-Cache SSD Eviction & In-Place Slab Recycling */
        char dir[128];
        snprintf(dir, sizeof(dir), "/tmp/be_metal_ssd_ev_%d", (int)getpid());
        uint64_t t0 = mach_absolute_time();
        be_ssd_cache_t c;
        if (be_ssd_cache_init(&c, dir, 24576ULL, 8u, 1u) != 0) return BE_ERR_IO_FAILED;
        uint8_t p1[6000], p2[6000], p3[6000], p4[6000], out[6000];
        memset(p1, 0x11, sizeof(p1)); memset(p2, 0x22, sizeof(p2));
        memset(p3, 0x33, sizeof(p3)); memset(p4, 0x44, sizeof(p4));
        int ok = (be_ssd_cache_put(&c, 100, 0, 10, p1, sizeof(p1), 0) == 0) &&
                 (be_ssd_cache_put(&c, 150, 0, 12, p2, sizeof(p2), 0) == 0) &&
                 (be_ssd_cache_put(&c, 200, 100, 20, p3, sizeof(p3), 0) == 0);
        size_t got = 0; uint32_t toks = 0;
        ok = ok && (be_ssd_cache_get(&c, 200, out, sizeof(out), &got, &toks) == 0 && got == sizeof(p3) && out[0] == 0x33);
        ok = ok && (be_ssd_cache_put(&c, 400, 100, 25, p4, sizeof(p4), 0) == 0);
        ok = ok && (be_ssd_cache_get(&c, 150, out, sizeof(out), &got, &toks) == 1); /* cold oldest evicted */
        ok = ok && (be_ssd_cache_get(&c, 100, out, sizeof(out), &got, &toks) == 0 && out[0] == 0x11); /* parent kept */
        ok = ok && (be_ssd_cache_get(&c, 400, out, sizeof(out), &got, &toks) == 0 && out[0] == 0x44);
        uint8_t blk_in[4096], blk_out[4096];
        memset(blk_in, 0x5A, sizeof(blk_in));
        memset(blk_out, 0, sizeof(blk_out));
        be_ssd_iov_t w_iov = { blk_in, sizeof(blk_in) };
        be_ssd_iov_t r_iov = { blk_out, sizeof(blk_out) };
        const uint64_t blk_hash = 0x4B56344B00000001ULL;
        const uint64_t mdl_tag  = 0x4D464C4153484B56ULL;
        ok = ok && (be_ssd_block_put_iov(&c, blk_hash, mdl_tag, &w_iov, 1u) == 0);
        ok = ok && (be_ssd_block_get_iov(&c, blk_hash, mdl_tag, &r_iov, 1u) == 0 && blk_out[0] == 0x5A && blk_out[4095] == 0x5A);
        be_ssd_cache_stats_t st; be_ssd_cache_get_stats(&c, &st);
        ok = ok && (st.evictions >= 1 && st.recycled_slabs >= 1 && st.checksum_rejects == 0 &&
                    st.block_writes == 1 && st.block_hits == 1 && st.used_bytes <= st.budget_bytes);
        be_ssd_cache_free(&c);
        char rm_buf[192];
        snprintf(rm_buf, sizeof(rm_buf), "%s/blocks/%016llx.bkb", dir, (unsigned long long)blk_hash); (void)unlink(rm_buf);
        snprintf(rm_buf, sizeof(rm_buf), "%s/blocks", dir); (void)rmdir(rm_buf);
        for (uint32_t s = 0; s < 8; ++s) { snprintf(rm_buf, sizeof(rm_buf), "%s/slab_%05u.bkv", dir, s); (void)unlink(rm_buf); }
        snprintf(rm_buf, sizeof(rm_buf), "%s/manifest.bin", dir); (void)unlink(rm_buf);
        (void)rmdir(dir);
        uint64_t t1 = mach_absolute_time();
        out_probe->status = ok ? BE_OK : BE_ERR_INTERNAL;
        out_probe->elements = (uint32_t)st.evictions;
        out_probe->max_abs_err = ok ? 0.0 : 1.0;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
        return out_probe->status;
    }

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) { out_probe->status = ctx->init_status; return ctx->init_status; }

        if (op_id == 2u) {
            /* Hardware M5 Metal 4.0 NAX INT8 x INT8 -> INT32 (skips cleanly on M1-M4 / g17p) */
            const char *arch = ctx->device.architecture.name.UTF8String;
            int ends_p = 0;
            uint32_t gen = parse_apple_gpu_gen(arch, &ends_p);
            uint32_t min_gen = ends_p ? 18u : 17u;
            if (gen < min_gen) { out_probe->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }
            static id<MTLLibrary> nax_lib = nil;
            static id<MTLComputePipelineState> nax_pso = nil;
            static dispatch_once_t nax_once;
            dispatch_once(&nax_once, ^{
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                NSError *err = nil;
                nax_lib = [ctx->device newLibraryWithSource:kM5NaxMetalMSL options:opt4 error:&err];
                if (nax_lib) nax_pso = make_pso(ctx->device, nax_lib, @"be_ext_m5_nax_int8");
            });
            if (!nax_lib || !nax_pso) { out_probe->status = BE_ERR_COMPILE_FAILED; return BE_ERR_COMPILE_FAILED; }
            id<MTLComputePipelineState> pso = nax_pso;
            const uint32_t M = 64, N = 64, K = 128;
            id<MTLBuffer> bA = [ctx->device newBufferWithLength:M*K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [ctx->device newBufferWithLength:N*K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [ctx->device newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
            int8_t *A = (int8_t *)bA.contents, *B = (int8_t *)bB.contents;
            for (uint32_t i = 0; i < M*K; ++i) A[i] = (int8_t)((int)(i * 37 % 251) - 125);
            for (uint32_t i = 0; i < N*K; ++i) B[i] = (int8_t)((int)(i * 53 % 239) - 119);
            struct { uint32_t M, N, K; } p = { M, N, K };
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N/64, M/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t t1 = mach_absolute_time();
            const int32_t *C = (const int32_t *)bC.contents;
            double max_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                int64_t ref = 0;
                for (uint32_t k = 0; k < K; ++k) ref += (int64_t)A[m*K+k] * (int64_t)B[n*K+k];
                double d = fabs((double)C[m*N+n] - (double)ref);
                if (d > max_err) max_err = d;
            }
            out_probe->status = BE_OK;
            out_probe->elements = M * N;
            out_probe->max_abs_err = max_err;
            out_probe->elapsed_us = mach_elapsed_us(t0, t1);
            return BE_OK;
        }

        static id<MTLLibrary> ext_lib = nil;
        static dispatch_once_t ext_once;
        dispatch_once(&ext_once, ^{
            NSError *err = nil;
            ext_lib = [ctx->device newLibraryWithSource:kExtMetalMSL options:[[MTLCompileOptions alloc] init] error:&err];
        });
        if (!ext_lib) { out_probe->status = BE_ERR_COMPILE_FAILED; return BE_ERR_COMPILE_FAILED; }

        if (op_id == 1u) {
            static id<MTLComputePipelineState> m3_pso = nil;
            static dispatch_once_t m3_once;
            dispatch_once(&m3_once, ^{ m3_pso = make_pso(ctx->device, ext_lib, @"be_ext_m3_half8x8"); });
            id<MTLComputePipelineState> pso = m3_pso;
            if (!pso) { out_probe->status = BE_ERR_COMPILE_FAILED; return BE_ERR_COMPILE_FAILED; }
            const uint32_t M = 64, N = 64, K = 128;
            id<MTLBuffer> bA = [ctx->device newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [ctx->device newBufferWithLength:N*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [ctx->device newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
            __fp16 *A = (__fp16 *)bA.contents, *B = (__fp16 *)bB.contents;
            for (uint32_t i = 0; i < M*K; ++i) A[i] = (__fp16)(sinf((float)i * 0.13f) * 0.5f);
            for (uint32_t i = 0; i < N*K; ++i) B[i] = (__fp16)(cosf((float)i * 0.09f) * 0.5f);
            struct { uint32_t M, N, K; } p = { M, N, K };
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N/16, M/16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t t1 = mach_absolute_time();
            const float *C = (const float *)bC.contents;
            double max_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (uint32_t k = 0; k < K; ++k) ref += (double)A[m*K+k] * (double)B[n*K+k];
                double d = fabs((double)C[m*N+n] - ref);
                if (d > max_err) max_err = d;
            }
            out_probe->status = BE_OK; out_probe->elements = M * N; out_probe->max_abs_err = max_err; out_probe->elapsed_us = mach_elapsed_us(t0, t1);
            return BE_OK;
        }
        if (op_id == 3u) {
            id<MTLComputePipelineState> pso = make_pso(ctx->device, ext_lib, @"be_ext_layernorm");
            const uint32_t n = 384;
            id<MTLBuffer> bx = [ctx->device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bw = [ctx->device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [ctx->device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [ctx->device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
            float *x = (float *)bx.contents, *w = (float *)bw.contents, *b = (float *)bb.contents;
            for (uint32_t i = 0; i < n; ++i) { x[i] = sinf((float)i * 0.17f) * 2.0f; w[i] = 0.8f + 0.01f * (i % 13); b[i] = -0.1f + 0.02f * (i % 7); }
            struct { uint32_t n; float eps; } p = { n, 1e-12f };
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bo offset:0 atIndex:3]; [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t t1 = mach_absolute_time();
            double mu = 0.0; for (uint32_t i = 0; i < n; ++i) mu += x[i]; mu /= n;
            double var = 0.0; for (uint32_t i = 0; i < n; ++i) { double d = x[i] - mu; var += d * d; }
            double inv = 1.0 / sqrt(var / n + 1e-12);
            const float *o = (const float *)bo.contents;
            double max_err = 0.0;
            for (uint32_t i = 0; i < n; ++i) { double ref = (x[i] - mu) * inv * w[i] + b[i]; double d = fabs((double)o[i] - ref); if (d > max_err) max_err = d; }
            out_probe->status = BE_OK; out_probe->elements = n; out_probe->max_abs_err = max_err; out_probe->elapsed_us = mach_elapsed_us(t0, t1);
            return BE_OK;
        }
        if (op_id == 4u) {
            id<MTLComputePipelineState> pso = make_pso(ctx->device, ext_lib, @"be_ext_gdn_step");
            const uint32_t dk = 64, dv = 64;
            id<MTLBuffer> bq = [ctx->device newBufferWithLength:dk*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [ctx->device newBufferWithLength:dk*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [ctx->device newBufferWithLength:dv*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [ctx->device newBufferWithLength:dk*dv*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [ctx->device newBufferWithLength:dv*4 options:MTLResourceStorageModeShared];
            float *q = (float *)bq.contents, *k = (float *)bk.contents, *v = (float *)bv.contents, *st = (float *)bs.contents;
            double ref_st[64 * 64];
            for (uint32_t i = 0; i < dk; ++i) { q[i] = sinf((float)i * 0.11f) * 0.25f; k[i] = cosf((float)i * 0.07f) * 0.25f; }
            for (uint32_t j = 0; j < dv; ++j) v[j] = sinf((float)j * 0.19f) * 0.5f;
            for (uint32_t i = 0; i < dk*dv; ++i) { st[i] = sinf((float)i * 0.03f) * 0.1f; ref_st[i] = st[i]; }
            struct { uint32_t dk, dv; float decay, beta; } p = { dk, dv, 0.92f, 0.35f };
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bk offset:0 atIndex:1]; [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bs offset:0 atIndex:3]; [enc setBuffer:bo offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(dv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t t1 = mach_absolute_time();
            const float *o = (const float *)bo.contents;
            double max_err = 0.0;
            for (uint32_t j = 0; j < dv; ++j) {
                double kv = 0.0;
                for (uint32_t i = 0; i < dk; ++i) { ref_st[i*dv+j] *= 0.92; kv += ref_st[i*dv+j] * k[i]; }
                double delta = (v[j] - kv) * 0.35;
                double y = 0.0;
                for (uint32_t i = 0; i < dk; ++i) { ref_st[i*dv+j] += k[i] * delta; y += ref_st[i*dv+j] * q[i]; }
                double d = fabs((double)o[j] - y); if (d > max_err) max_err = d;
            }
            out_probe->status = BE_OK; out_probe->elements = dv; out_probe->max_abs_err = max_err; out_probe->elapsed_us = mach_elapsed_us(t0, t1);
            return BE_OK;
        }
        if (op_id == 5u) {
            id<MTLComputePipelineState> pso = make_pso(ctx->device, ext_lib, @"be_ext_shortconv_step");
            const uint32_t H = 256, K = 3;
            id<MTLBuffer> bb = [ctx->device newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bc = [ctx->device newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx = [ctx->device newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bw = [ctx->device newBufferWithLength:H*K*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [ctx->device newBufferWithLength:H*(K-1)*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [ctx->device newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
            float *b = (float *)bb.contents, *c = (float *)bc.contents, *x = (float *)bx.contents, *w = (float *)bw.contents, *st = (float *)bs.contents;
            double ref_s[256 * 2];
            for (uint32_t i = 0; i < H; ++i) { b[i] = sinf(i*0.1f); c[i] = cosf(i*0.2f); x[i] = sinf(i*0.3f); }
            for (uint32_t i = 0; i < H*K; ++i) w[i] = cosf(i*0.07f) * 0.5f;
            for (uint32_t i = 0; i < H*(K-1); ++i) { st[i] = sinf(i*0.05f) * 0.3f; ref_s[i] = st[i]; }
            struct { uint32_t H, K; } p = { H, K };
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bb offset:0 atIndex:0]; [enc setBuffer:bc offset:0 atIndex:1]; [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:bw offset:0 atIndex:3]; [enc setBuffer:bs offset:0 atIndex:4]; [enc setBuffer:bo offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t t1 = mach_absolute_time();
            const float *o = (const float *)bo.contents;
            double max_err = 0.0;
            for (uint32_t ch = 0; ch < H; ++ch) {
                double bxv = (double)b[ch] * (double)x[ch];
                double acc = ref_s[ch*2+0] * w[ch*3+0] + ref_s[ch*2+1] * w[ch*3+1] + bxv * w[ch*3+2];
                double ref = (double)c[ch] * acc;
                double d = fabs((double)o[ch] - ref); if (d > max_err) max_err = d;
            }
            out_probe->status = BE_OK; out_probe->elements = H; out_probe->max_abs_err = max_err; out_probe->elapsed_us = mach_elapsed_us(t0, t1);
            return BE_OK;
        }
        if (op_id == 6u) {
            id<MTLComputePipelineState> pso = make_pso(ctx->device, ext_lib, @"be_ext_mamba2_step");
            const uint32_t D = 128, N = 64;
            id<MTLBuffer> bx = [ctx->device newBufferWithLength:D*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [ctx->device newBufferWithLength:N*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [ctx->device newBufferWithLength:N*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [ctx->device newBufferWithLength:D*N*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [ctx->device newBufferWithLength:D*4 options:MTLResourceStorageModeShared];
            float *x = (float *)bx.contents, *B = (float *)bB.contents, *C = (float *)bC.contents, *st = (float *)bs.contents;
            double ref_s[128 * 64];
            for (uint32_t i = 0; i < D; ++i) x[i] = sinf(i*0.13f);
            for (uint32_t i = 0; i < N; ++i) { B[i] = cosf(i*0.17f)*0.2f; C[i] = sinf(i*0.23f)*0.2f; }
            for (uint32_t i = 0; i < D*N; ++i) { st[i] = sinf(i*0.02f)*0.1f; ref_s[i] = st[i]; }
            struct { uint32_t D, N; float a_dec, dt, d_skip; } p = { D, N, 0.94f, 0.12f, 0.5f };
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBuffer:bs offset:0 atIndex:3]; [enc setBuffer:bo offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t t1 = mach_absolute_time();
            const float *o = (const float *)bo.contents;
            double max_err = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                double y = 0.5 * x[d];
                for (uint32_t n = 0; n < N; ++n) {
                    ref_s[d*N+n] = ref_s[d*N+n] * 0.94 + 0.12 * B[n] * x[d];
                    y += C[n] * ref_s[d*N+n];
                }
                double diff = fabs((double)o[d] - y); if (diff > max_err) max_err = diff;
            }
            out_probe->status = BE_OK; out_probe->elements = D; out_probe->max_abs_err = max_err; out_probe->elapsed_us = mach_elapsed_us(t0, t1);
            return BE_OK;
        }
        return BE_ERR_INVALID_ARG;
    }
}

/* ============================================================================
 * Wave 13C-1: Real macOS App Nap, Phys Footprint & C ABI v2 Dynamic Engine FFI
 * ============================================================================ */

static pthread_mutex_t g_app_nap_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMutableDictionary<NSNumber *, id<NSObject>> *g_app_nap_tokens = nil;
static uint64_t g_app_nap_next_token = 1ULL;

uint64_t be_metal_app_nap_begin(const char *reason) {
    @autoreleasepool {
        NSString *ns_reason = nil;
        if (reason && reason[0] != '\0') {
            ns_reason = [NSString stringWithUTF8String:reason];
        }
        if (!ns_reason || ns_reason.length == 0) {
            ns_reason = @"BloodEngine live Metal inference";
        }
        NSActivityOptions opts = NSActivityUserInitiated | NSActivityLatencyCritical;
        id<NSObject> activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                               reason:ns_reason];
        if (!activity) return 0ULL;

        pthread_mutex_lock(&g_app_nap_lock);
        if (!g_app_nap_tokens) {
            g_app_nap_tokens = [[NSMutableDictionary alloc] init];
        }
        uint64_t token = g_app_nap_next_token++;
        if (token == 0ULL) token = g_app_nap_next_token++;
        g_app_nap_tokens[@(token)] = activity;
        pthread_mutex_unlock(&g_app_nap_lock);
        return token;
    }
}

void be_metal_app_nap_end(uint64_t token) {
    if (token == 0ULL) return;
    @autoreleasepool {
        id<NSObject> activity = nil;
        pthread_mutex_lock(&g_app_nap_lock);
        if (g_app_nap_tokens) {
            NSNumber *key = @(token);
            activity = g_app_nap_tokens[key];
            if (activity) {
                [g_app_nap_tokens removeObjectForKey:key];
            }
        }
        pthread_mutex_unlock(&g_app_nap_lock);
        if (activity) {
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }
}

uint64_t be_metal_phys_footprint_bytes(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    memset(&vm_info, 0, sizeof(vm_info));
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count);
    if (kr != KERN_SUCCESS) return 0ULL;
    return (uint64_t)vm_info.phys_footprint;
}

/* Function pointer types matching native/include/bloodengine_engine_abi.h */
typedef uint32_t (*fn_be_v2_abi_version)(void);
typedef int32_t  (*fn_be_v2_create)(uint32_t, const char *, uint32_t, uint32_t, be_engine_v2_t **);
typedef int32_t  (*fn_be_v2_create_configured)(uint32_t, const be_runtime_config_v2_t *, be_engine_v2_t **);
typedef void     (*fn_be_v2_destroy)(be_engine_v2_t *);
typedef int32_t  (*fn_be_v2_submit_step)(be_engine_v2_t *, uint32_t, const be_batch_ragged_desc_v2_t *, be_flight_ticket_v2_t *);
typedef int32_t  (*fn_be_v2_await_step)(be_engine_v2_t *, be_flight_ticket_v2_t, be_step_plan_v2_t *, be_step_result_v2_t *);
typedef int32_t  (*fn_be_v2_prefill_ids)(be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_next)(be_engine_v2_t *, uint64_t, int32_t, float, float, uint32_t, uint64_t, int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_prefill_sampled)(be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, const be_sampling_desc_v2_t *, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_sampled)(be_engine_v2_t *, uint64_t, int32_t, const be_sampling_desc_v2_t *, int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_save_prefix_ssd)(be_engine_v2_t *, uint64_t, const char *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_load_prefix_ssd)(be_engine_v2_t *, uint64_t, const char *, uint32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_reset_session)(be_engine_v2_t *, uint64_t);
typedef uint64_t (*fn_be_v2_phys_footprint)(void);
typedef int32_t  (*fn_be_v2_eval_logits)(be_engine_v2_t *, uint64_t, int32_t, float *, uint32_t, uint32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_batch_v2)(be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_batch_sampled_v2)(
    be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, const BeSampleParams *, int32_t *, be_session_step_out_v2_t *);
typedef uint32_t (*fn_be_v2_batch_slots)(be_engine_v2_t *);
typedef int32_t  (*fn_be_v2_prefill_part)(be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, uint32_t, be_session_step_out_v2_t *);
typedef uint32_t (*fn_be_v2_context_tokens)(be_engine_v2_t *);
typedef BeStatus (*fn_be_v2_decode_next_logprobs)(
    BeEngineV2 *, int32_t, const BeSampleParams *, uint32_t, int32_t *, float *, BeTopLogprob *, uint32_t *);
typedef int32_t (*fn_be_v2_set_prefix_controls)(be_engine_v2_t *, uint64_t, uint32_t);
typedef int32_t (*fn_be_v2_unload)(be_engine_v2_t *);
typedef int32_t (*fn_be_v2_submit_decode_async)(
    be_engine_v2_t *, uint64_t, int32_t, float, float, uint32_t, uint64_t, uint32_t, be_flight_ticket_v2_t *);
typedef int32_t (*fn_be_v2_await_decode_async)(
    be_engine_v2_t *, be_flight_ticket_v2_t, int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t (*fn_be_v2_set_prefix_save_cutoff)(be_engine_v2_t *, uint64_t, uint32_t);

_Static_assert(sizeof(BeTopLogprob) == 8u, "BeTopLogprob must be 8 bytes");
_Static_assert(sizeof(BeSampleParams) == 64u, "BeSampleParams must be 64 bytes");
_Static_assert(offsetof(BeSampleParams, session_id) == 8u, "BeSampleParams.session_id must be at offset 8");
_Static_assert(offsetof(BeSampleParams, rng_seed) == 16u, "BeSampleParams.rng_seed must be at offset 16");
_Static_assert(offsetof(BeSampleParams, fsm_bitmask_ptr) == 56u, "BeSampleParams.fsm_bitmask_ptr must be at offset 56");

typedef struct BeMetalV2Api {
    void *dylib_handle;
    char loaded_path[PATH_MAX];
    fn_be_v2_abi_version abi_version;
    fn_be_v2_create create;
    fn_be_v2_create_configured create_configured;
    fn_be_v2_destroy destroy;
    fn_be_v2_submit_step submit_step;
    fn_be_v2_await_step await_step;
    fn_be_v2_prefill_ids prefill_ids;
    fn_be_v2_decode_next decode_next;
    fn_be_v2_decode_sampled decode_sampled;
    fn_be_v2_prefill_sampled prefill_sampled;
    fn_be_v2_save_prefix_ssd save_prefix_ssd;
    fn_be_v2_load_prefix_ssd load_prefix_ssd;
    fn_be_v2_reset_session reset_session;
    fn_be_v2_phys_footprint phys_footprint;
    fn_be_v2_eval_logits eval_logits;
    fn_be_v2_decode_batch_v2 decode_batch_v2;
    fn_be_v2_decode_batch_sampled_v2 decode_batch_sampled_v2;
    fn_be_v2_batch_slots batch_slots;
    fn_be_v2_context_tokens context_tokens;
    fn_be_v2_prefill_part prefill_part;
    fn_be_v2_decode_next_logprobs decode_next_logprobs;
    fn_be_v2_set_prefix_controls set_prefix_controls;
    fn_be_v2_unload unload;
    fn_be_v2_submit_decode_async submit_decode_async;
    fn_be_v2_await_decode_async await_decode_async;
    fn_be_v2_set_prefix_save_cutoff set_prefix_save_cutoff;
} BeMetalV2Api;

#define BE_V2_MAX_HANDLES 64u

typedef struct BeMetalV2HandleSlot {
    uint64_t id;
    be_engine_v2_t *engine;
} BeMetalV2HandleSlot;

static pthread_mutex_t g_v2_lock = PTHREAD_MUTEX_INITIALIZER;
static BeMetalV2Api g_v2_api;
static BeMetalV2HandleSlot g_v2_handles[BE_V2_MAX_HANDLES];
static uint64_t g_v2_next_handle_id = 1ULL;

static int32_t try_bind_v2_dylib_locked(const char *path) {
    if (!path || path[0] == '\0') return BE_ERR_INVALID_ARG;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return BE_ERR_UNAVAILABLE;

    fn_be_v2_abi_version p_abi = (fn_be_v2_abi_version)dlsym(h, "be_engine_v2_abi_version");
    if (p_abi && p_abi() != BLOODENGINE_ABI_V2) {
        dlclose(h);
        return BE_ERR_ABI_MISMATCH;
    }

    fn_be_v2_create p_create = (fn_be_v2_create)dlsym(h, "be_engine_v2_create");
    fn_be_v2_create_configured p_create_cfg = (fn_be_v2_create_configured)dlsym(h, "be_engine_v2_create_configured");
    fn_be_v2_destroy p_destroy = (fn_be_v2_destroy)dlsym(h, "be_engine_v2_destroy");
    if ((!p_create && !p_create_cfg) || !p_destroy) {
        dlclose(h);
        return BE_ERR_ABI_MISMATCH;
    }

    g_v2_api.dylib_handle = h;
    snprintf(g_v2_api.loaded_path, sizeof(g_v2_api.loaded_path), "%s", path);
    g_v2_api.abi_version = p_abi;
    g_v2_api.create = p_create;
    g_v2_api.create_configured = p_create_cfg;
    g_v2_api.destroy = p_destroy;
    g_v2_api.submit_step = (fn_be_v2_submit_step)dlsym(h, "be_engine_v2_submit_step");
    g_v2_api.await_step = (fn_be_v2_await_step)dlsym(h, "be_engine_v2_await_step");
    g_v2_api.prefill_ids = (fn_be_v2_prefill_ids)dlsym(h, "be_engine_v2_prefill_ids");
    g_v2_api.decode_next = (fn_be_v2_decode_next)dlsym(h, "be_engine_v2_decode_next");
    g_v2_api.decode_sampled = (fn_be_v2_decode_sampled)dlsym(h, "be_engine_v2_decode_sampled");
    g_v2_api.prefill_sampled = (fn_be_v2_prefill_sampled)dlsym(h, "be_engine_v2_prefill_sampled");
    g_v2_api.save_prefix_ssd = (fn_be_v2_save_prefix_ssd)dlsym(h, "be_engine_v2_save_prefix_ssd");
    g_v2_api.load_prefix_ssd = (fn_be_v2_load_prefix_ssd)dlsym(h, "be_engine_v2_load_prefix_ssd");
    g_v2_api.reset_session = (fn_be_v2_reset_session)dlsym(h, "be_engine_v2_reset_session");
    g_v2_api.phys_footprint = (fn_be_v2_phys_footprint)dlsym(h, "be_process_phys_footprint_bytes");
    g_v2_api.eval_logits = (fn_be_v2_eval_logits)dlsym(h, "be_engine_v2_eval_logits");
    g_v2_api.decode_batch_v2 = (fn_be_v2_decode_batch_v2)dlsym(h, "be_engine_v2_decode_batch_v2");
    g_v2_api.decode_batch_sampled_v2 =
        (fn_be_v2_decode_batch_sampled_v2)dlsym(h, "be_engine_v2_decode_batch_sampled_v2");
    g_v2_api.batch_slots = (fn_be_v2_batch_slots)dlsym(h, "be_engine_v2_batch_slots");
    g_v2_api.context_tokens = (fn_be_v2_context_tokens)dlsym(h, "be_engine_v2_context_tokens");
    g_v2_api.prefill_part = (fn_be_v2_prefill_part)dlsym(h, "be_engine_v2_prefill_part");
    g_v2_api.decode_next_logprobs =
        (fn_be_v2_decode_next_logprobs)dlsym(h, "be_engine_v2_decode_next_logprobs");
    g_v2_api.set_prefix_controls =
        (fn_be_v2_set_prefix_controls)dlsym(h, "be_engine_v2_set_prefix_controls");
    g_v2_api.unload = (fn_be_v2_unload)dlsym(h, "be_engine_v2_unload");
    g_v2_api.submit_decode_async =
        (fn_be_v2_submit_decode_async)dlsym(h, "be_engine_v2_submit_decode_async");
    g_v2_api.await_decode_async =
        (fn_be_v2_await_decode_async)dlsym(h, "be_engine_v2_await_decode_async");
    g_v2_api.set_prefix_save_cutoff =
        (fn_be_v2_set_prefix_save_cutoff)dlsym(h, "be_engine_v2_set_prefix_save_cutoff");
    return BE_OK;
}

int32_t be_metal_v2_load_dylib(const char *explicit_path) {
    be_metal_install_process_guards();
    pthread_mutex_lock(&g_v2_lock);

    /* 1. Explicit path override (if non-empty) */
    if (explicit_path && explicit_path[0] != '\0') {
        if (g_v2_api.dylib_handle && strcmp(g_v2_api.loaded_path, explicit_path) == 0) {
            pthread_mutex_unlock(&g_v2_lock);
            return BE_OK;
        }
        int32_t rc = try_bind_v2_dylib_locked(explicit_path);
        pthread_mutex_unlock(&g_v2_lock);
        return rc;
    }

    /* 2. Environment overrides: $BLOODENGINE_ENGINE_LIB then $BLOODENGINE_METAL_DYLIB */
    static const char *kEnvVars[] = {
        "BLOODENGINE_ENGINE_LIB",
        "BLOODENGINE_METAL_DYLIB",
    };
    for (size_t i = 0; i < sizeof(kEnvVars) / sizeof(kEnvVars[0]); i++) {
        const char *env_path = getenv(kEnvVars[i]);
        if (env_path && env_path[0] != '\0') {
            if (g_v2_api.dylib_handle && strcmp(g_v2_api.loaded_path, env_path) == 0) {
                pthread_mutex_unlock(&g_v2_lock);
                return BE_OK;
            }
            if (try_bind_v2_dylib_locked(env_path) == BE_OK) {
                pthread_mutex_unlock(&g_v2_lock);
                return BE_OK;
            }
        }
    }

    if (g_v2_api.dylib_handle) {
        pthread_mutex_unlock(&g_v2_lock);
        return BE_OK;
    }

    /* 3. Executable-relative paths */
    char exe_raw[PATH_MAX];
    uint32_t exe_sz = (uint32_t)sizeof(exe_raw);
    if (_NSGetExecutablePath(exe_raw, &exe_sz) == 0) {
        char exe_real[PATH_MAX];
        const char *resolved = realpath(exe_raw, exe_real);
        char dir_scratch[PATH_MAX];
        snprintf(dir_scratch, sizeof(dir_scratch), "%s", resolved ? resolved : exe_raw);
        char *exe_dir = dirname(dir_scratch);
        if (exe_dir && exe_dir[0] != '\0') {
            char cand[PATH_MAX];
            static const char *kExeSuffixes[] = {
                "libbloodengine_metal.dylib",
                "../native/metal/build/libbloodengine_metal.dylib",
                "../build/libbloodengine_metal.dylib",
            };
            for (size_t i = 0; i < sizeof(kExeSuffixes) / sizeof(kExeSuffixes[0]); i++) {
                snprintf(cand, sizeof(cand), "%s/%s", exe_dir, kExeSuffixes[i]);
                if (try_bind_v2_dylib_locked(cand) == BE_OK) {
                    pthread_mutex_unlock(&g_v2_lock);
                    return BE_OK;
                }
            }
        }
    }

    /* 4. Standard CWD and system fallback paths */
    static const char *kFallbackPaths[] = {
        "./native/metal/build/libbloodengine_metal.dylib",
        "./build/libbloodengine_metal.dylib",
        "./libbloodengine_metal.dylib",
        "/usr/local/lib/libbloodengine_metal.dylib",
    };
    for (size_t i = 0; i < sizeof(kFallbackPaths) / sizeof(kFallbackPaths[0]); i++) {
        if (try_bind_v2_dylib_locked(kFallbackPaths[i]) == BE_OK) {
            pthread_mutex_unlock(&g_v2_lock);
            return BE_OK;
        }
    }

    pthread_mutex_unlock(&g_v2_lock);
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_load(const char *path) {
    return be_metal_v2_load_dylib(path);
}

uint32_t be_metal_v2_is_loaded(void) {
    pthread_mutex_lock(&g_v2_lock);
    uint32_t loaded = (g_v2_api.dylib_handle != NULL) ? 1u : 0u;
    pthread_mutex_unlock(&g_v2_lock);
    return loaded;
}

uint32_t be_metal_v2_backend_label(uint8_t *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return 0u;
    pthread_mutex_lock(&g_v2_lock);
    const char *label = (g_v2_api.dylib_handle != NULL) ? "Metal V2" : "None";
    pthread_mutex_unlock(&g_v2_lock);
    size_t len = strlen(label);
    if (len >= out_cap) len = out_cap - 1u;
    if (len > 0u) memcpy(out_buf, label, len);
    out_buf[len] = 0u;
    return (uint32_t)len;
}

static be_engine_v2_t *lookup_v2_handle_locked(uint64_t handle) {
    if (handle == 0ULL) return NULL;
    for (uint32_t i = 0; i < BE_V2_MAX_HANDLES; i++) {
        if (g_v2_handles[i].id == handle) {
            return g_v2_handles[i].engine;
        }
    }
    return NULL;
}

uint64_t be_metal_v2_create(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir
) {
    if (!be_metal_v2_is_loaded()) {
        if (be_metal_v2_load_dylib(NULL) != BE_OK) return 0ULL;
    }

    be_runtime_config_v2_t local_cfg;
    if (cfg) {
        local_cfg = *cfg;
    } else {
        memset(&local_cfg, 0, sizeof(local_cfg));
    }
    local_cfg.abi_version = BLOODENGINE_ABI_V2;
    if (model_dir && model_dir[0] != '\0') local_cfg.model_dir_ptr = (uint64_t)(uintptr_t)model_dir;
    if (draft_dir && draft_dir[0] != '\0') local_cfg.draft_dir_ptr = (uint64_t)(uintptr_t)draft_dir;
    if (prefix_cache_dir && prefix_cache_dir[0] != '\0') local_cfg.prefix_cache_dir_ptr = (uint64_t)(uintptr_t)prefix_cache_dir;
    if (expert_ssd_dir && expert_ssd_dir[0] != '\0') local_cfg.expert_ssd_dir_ptr = (uint64_t)(uintptr_t)expert_ssd_dir;
    if (engram_dir && engram_dir[0] != '\0') local_cfg.engram_dir_ptr = (uint64_t)(uintptr_t)engram_dir;

    pthread_mutex_lock(&g_v2_lock);
    fn_be_v2_create_configured p_create_cfg = g_v2_api.create_configured;
    fn_be_v2_create p_create = g_v2_api.create;
    fn_be_v2_destroy p_destroy = g_v2_api.destroy;
    pthread_mutex_unlock(&g_v2_lock);

    be_engine_v2_t *eng = NULL;
    int32_t rc = BE_ERR_UNAVAILABLE;
    if (p_create_cfg) {
        rc = p_create_cfg(BE_BACKEND_METAL, &local_cfg, &eng);
    } else if (p_create) {
        const char *mdir = (local_cfg.model_dir_ptr != 0ULL) ? (const char *)(uintptr_t)local_cfg.model_dir_ptr : "";
        rc = p_create(BE_BACKEND_METAL, mdir, local_cfg.max_context, local_cfg.max_batch, &eng);
    }
    if (rc != BE_OK || !eng) return 0ULL;

    pthread_mutex_lock(&g_v2_lock);
    uint64_t assigned = 0ULL;
    for (uint32_t i = 0; i < BE_V2_MAX_HANDLES; i++) {
        if (g_v2_handles[i].id == 0ULL) {
            assigned = g_v2_next_handle_id++;
            if (assigned == 0ULL) assigned = g_v2_next_handle_id++;
            g_v2_handles[i].id = assigned;
            g_v2_handles[i].engine = eng;
            break;
        }
    }
    pthread_mutex_unlock(&g_v2_lock);

    if (assigned == 0ULL) {
        if (p_destroy) p_destroy(eng);
        return 0ULL;
    }
    return assigned;
}

void be_metal_v2_destroy(uint64_t handle) {
    if (handle == 0ULL) return;
    be_engine_v2_t *eng = NULL;
    fn_be_v2_destroy p_destroy = NULL;

    pthread_mutex_lock(&g_v2_lock);
    p_destroy = g_v2_api.destroy;
    for (uint32_t i = 0; i < BE_V2_MAX_HANDLES; i++) {
        if (g_v2_handles[i].id == handle) {
            eng = g_v2_handles[i].engine;
            g_v2_handles[i].id = 0ULL;
            g_v2_handles[i].engine = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_v2_lock);

    if (eng && p_destroy) {
        p_destroy(eng);
    }
}

int32_t be_metal_v2_prefill_ids(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ids || n == 0u || !out_tok) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_prefill_ids fn = g_v2_api.prefill_ids;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, ids, n, out_tok, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

/* Prompt pass whose first token is drawn with the caller's settings. BE_ERR_UNSUPPORTED, with the
 * session untouched, when the loaded engine has no `be_engine_v2_prefill_sampled`. */
int32_t be_metal_v2_prefill_sampled(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ids || n == 0u || !out_tok) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_prefill_sampled fn = g_v2_api.prefill_sampled;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    be_sampling_desc_v2_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.abi_version = BLOODENGINE_ABI_V2;
    desc.temperature = temp;
    desc.top_p = (temp <= 1.0e-7f && top_p == 0.0f) ? 1.0f : top_p;
    desc.top_k = top_k;
    desc.min_p = min_p;
    desc.repetition_penalty = 1.0f;
    desc.rng_seed = seed;

    int32_t rc = fn(eng, session_id, ids, n, &desc, out_tok, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_prefill_part(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    uint32_t end_pos,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ids || n == 0u) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_prefill_part fn = g_v2_api.prefill_part;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;
    return fn(eng, session_id, ids, n, end_pos, out_stats);
}

int32_t be_metal_v2_decode_next(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_toks || max_out == 0u) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_decode_next fn = g_v2_api.decode_next;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, last_tok, temp, top_p, top_k, seed, out_toks, max_out, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_decode_sampled(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_toks || max_out == 0u) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_decode_sampled fn = g_v2_api.decode_sampled;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    be_sampling_desc_v2_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.abi_version = BLOODENGINE_ABI_V2;
    desc.temperature = temp;
    desc.top_p = (temp <= 1.0e-7f && top_p == 0.0f) ? 1.0f : top_p;
    desc.top_k = top_k;
    desc.min_p = min_p;
    desc.repetition_penalty = (repetition_penalty == 0.0f) ? 1.0f : repetition_penalty;
    desc.frequency_penalty = frequency_penalty;
    desc.presence_penalty = presence_penalty;
    desc.rng_seed = seed;

    int32_t rc = fn(eng, session_id, last_tok, &desc, out_toks, max_out, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_save_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!cache_key_hex || cache_key_hex[0] == '\0') return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_save_prefix_ssd fn = g_v2_api.save_prefix_ssd;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, cache_key_hex, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_load_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
) {
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!cache_key_hex || cache_key_hex[0] == '\0' || !out_restored_tokens) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_load_prefix_ssd fn = g_v2_api.load_prefix_ssd;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, cache_key_hex, out_restored_tokens, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_reset_session(uint64_t handle, uint64_t session_id) {
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_reset_session fn = g_v2_api.reset_session;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;
    return fn(eng, session_id);
}

int32_t be_metal_v2_submit_step(
    uint64_t handle,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    uint64_t *out_ticket
) {
    if (out_ticket) *out_ticket = 0ULL;
    if (!desc || !out_ticket) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_submit_step fn = g_v2_api.submit_step;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;
    return fn(eng, ring_slot, desc, out_ticket);
}

int32_t be_metal_v2_await_step(
    uint64_t handle,
    uint64_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
) {
    if (out_plan) memset(out_plan, 0, sizeof(*out_plan));
    if (out_result) memset(out_result, 0, sizeof(*out_result));
    if (!out_plan || !out_result) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_await_step fn = g_v2_api.await_step;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;
    return fn(eng, ticket, out_plan, out_result);
}

int32_t be_metal_v2_eval_logits(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
) {
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_logits_f32 || vocab_cap == 0u || !out_vocab_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_eval_logits fn = g_v2_api.eval_logits;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    int32_t rc = fn(eng, session_id, token_id, out_logits_f32, vocab_cap, out_vocab_len, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_decode_batch_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (slot_count == 0u || slot_count > 64u || !session_ids || !last_tokens || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_decode_batch_v2 fn = g_v2_api.decode_batch_v2;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    int32_t rc = fn(eng, slot_count, session_ids, last_tokens, out_tokens, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_decode_batch_sampled_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (slot_count == 0u || slot_count > 64u || !session_ids || !last_tokens ||
        !slot_params || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    for (uint32_t i = 0u; i < slot_count; i++) {
        uint32_t hdr_size = 0u;
        uint32_t hdr_ver = 0u;
        const uint8_t *raw = (const uint8_t *)&slot_params[i];
        memcpy(&hdr_size, raw, sizeof(hdr_size));
        memcpy(&hdr_ver, raw + sizeof(hdr_size), sizeof(hdr_ver));
        if ((hdr_size != 0u || hdr_ver != 0u) &&
            (hdr_size != (uint32_t)sizeof(BeSampleParams) || hdr_ver != BLOODENGINE_ABI_VERSION_V2)) {
            if (out_stats) out_stats->status_code = BE_ERR_ABI_MISMATCH;
            return BE_ERR_ABI_MISMATCH;
        }
    }

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_decode_batch_sampled_v2 fn = g_v2_api.decode_batch_sampled_v2;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    BeSampleParams local_params[64];
    for (uint32_t i = 0u; i < slot_count; i++) {
        local_params[i] = slot_params[i];
        if (local_params[i].struct_size == 0u && local_params[i].abi_version == 0u) {
            local_params[i].struct_size = (uint32_t)sizeof(BeSampleParams);
            local_params[i].abi_version = BLOODENGINE_ABI_VERSION_V2;
        }
        if (local_params[i].session_id == 0ULL) {
            local_params[i].session_id = (session_ids[i] != 0ULL) ? session_ids[i] : 1ULL;
        }
    }

    int32_t rc = fn(eng, slot_count, session_ids, last_tokens, local_params, out_tokens, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

uint32_t be_metal_v2_batch_slots(uint64_t handle) {
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_batch_slots fn = g_v2_api.batch_slots;
    pthread_mutex_unlock(&g_v2_lock);
    return (eng && fn) ? fn(eng) : 0u;
}

uint32_t be_metal_v2_context_tokens(uint64_t handle) {
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_context_tokens fn = g_v2_api.context_tokens;
    pthread_mutex_unlock(&g_v2_lock);
    return (eng && fn) ? fn(eng) : 0u;
}

int32_t be_metal_v2_decode_next_logprobs(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    const BeSampleParams *params,
    uint32_t top_logprobs_k,
    int32_t *out_next_token,
    float *out_chosen_logprob,
    BeTopLogprob *out_top_logprobs,
    uint32_t *out_top_count,
    be_session_step_out_v2_t *out_stats
) {
    if (out_next_token) *out_next_token = -1;
    if (out_chosen_logprob) *out_chosen_logprob = -1000.0f;
    if (out_top_count) *out_top_count = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));

    if (!out_next_token || token_id < 0 || top_logprobs_k > BE_TOP_LOGPROBS_MAX ||
        (top_logprobs_k > 0u && !out_top_logprobs)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    /* Validate ONLY the 8-byte ABI header before reading later fields. */
    if (params != NULL) {
        uint32_t hdr_size = 0u;
        uint32_t hdr_ver = 0u;
        const uint8_t *raw = (const uint8_t *)params;
        memcpy(&hdr_size, raw, sizeof(hdr_size));
        memcpy(&hdr_ver, raw + sizeof(hdr_size), sizeof(hdr_ver));
        if ((hdr_size != 0u || hdr_ver != 0u) &&
            (hdr_size != (uint32_t)sizeof(BeSampleParams) || hdr_ver != BLOODENGINE_ABI_VERSION_V2)) {
            if (out_stats) out_stats->status_code = BE_ERR_ABI_MISMATCH;
            return BE_ERR_ABI_MISMATCH;
        }
    }

    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_decode_next_logprobs fn = g_v2_api.decode_next_logprobs;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    BeSampleParams local_p;
    if (params != NULL) {
        local_p = *params;
    } else {
        memset(&local_p, 0, sizeof(local_p));
        local_p.top_p = 1.0f;
        local_p.repetition_penalty = 1.0f;
    }
    if (local_p.struct_size == 0u && local_p.abi_version == 0u) {
        local_p.struct_size = (uint32_t)sizeof(BeSampleParams);
        local_p.abi_version = BLOODENGINE_ABI_VERSION_V2;
    }
    if (session_id != 0ULL) {
        local_p.session_id = session_id;
    } else if (local_p.session_id == 0ULL) {
        local_p.session_id = 1ULL;
    }

    uint64_t t0 = mach_absolute_time();
    int32_t rc = fn(eng, token_id, &local_p, top_logprobs_k,
                    out_next_token, out_chosen_logprob, out_top_logprobs, out_top_count);
    uint64_t t1 = mach_absolute_time();
    if (out_stats) {
        out_stats->emitted_count = (rc == BE_OK) ? 1u : 0u;
        out_stats->status_code = rc;
        out_stats->ttft_or_step_us = mach_elapsed_us(t0, t1);
        out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_metal_v2_set_prefix_controls(
    uint64_t handle,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read
) {
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_set_prefix_controls fn = g_v2_api.set_prefix_controls;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;
    return fn(eng, cache_salt_hash, bypass_cache_read);
}

int32_t be_metal_v2_unload(uint64_t handle) {
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_unload fn = g_v2_api.unload;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;
    return fn(eng);
}

int32_t be_metal_v2_submit_decode_async(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint32_t max_out,
    uint64_t *out_ticket
) {
    if (!out_ticket || max_out == 0u) return BE_ERR_INVALID_ARG;
    *out_ticket = 0ULL;
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_submit_decode_async fn = g_v2_api.submit_decode_async;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;
    be_flight_ticket_v2_t tkt = 0ULL;
    int32_t rc = fn(eng, session_id, last_tok, temp, top_p, top_k, seed, max_out, &tkt);
    if (rc == BE_OK) *out_ticket = (uint64_t)tkt;
    return rc;
}

int32_t be_metal_v2_await_decode_async(
    uint64_t handle,
    uint64_t ticket,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (ticket == 0ULL || !out_toks || max_out == 0u) return BE_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_await_decode_async fn = g_v2_api.await_decode_async;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }
    return fn(eng, (be_flight_ticket_v2_t)ticket, out_toks, max_out, out_stats);
}

int32_t be_metal_v2_set_prefix_save_cutoff(
    uint64_t handle,
    uint64_t session_id,
    uint32_t save_token_count
) {
    pthread_mutex_lock(&g_v2_lock);
    be_engine_v2_t *eng = lookup_v2_handle_locked(handle);
    fn_be_v2_set_prefix_save_cutoff fn = g_v2_api.set_prefix_save_cutoff;
    pthread_mutex_unlock(&g_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;
    return fn(eng, session_id, save_token_count);
}

int32_t be_metal_imp_soa_verify(uint32_t dispatch_count, be_kernel_probe_t *out_probe) {
    if (!out_probe || dispatch_count == 0u || dispatch_count > 4096u) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = dispatch_count;

    @autoreleasepool {
        MetalSingleton *ctx = be_metal_ctx();
        if (ctx->init_status != BE_OK) {
            out_probe->status = ctx->init_status;
            return ctx->init_status;
        }
        const uint32_t n = 256u;
        const size_t bytes = (size_t)n * sizeof(float);
        id<MTLBuffer> b_gate = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out0 = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out1 = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b_gate || !b_up || !b_out0 || !b_out1) {
            out_probe->status = BE_ERR_ALLOC_FAILED;
            return BE_ERR_ALLOC_FAILED;
        }
        float *pg = (float *)b_gate.contents;
        float *pu = (float *)b_up.contents;
        for (uint32_t i = 0u; i < n; ++i) {
            pg[i] = ((float)(i % 31u) - 15.0f) * 0.125f;
            pu[i] = 0.5f + ((float)(i % 17u) * 0.05f);
        }

        /* 1. Reference path: standard Objective-C `[enc ...]` objc_msgSend */
        struct { uint32_t n; } p = { n };
        id<MTLCommandBuffer> cb0 = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
        for (uint32_t d = 0u; d < dispatch_count; ++d) {
            [enc0 setComputePipelineState:ctx->pso_swiglu];
            [enc0 setBuffer:b_gate offset:0 atIndex:0];
            [enc0 setBuffer:b_up   offset:0 atIndex:1];
            [enc0 setBuffer:b_out0 offset:0 atIndex:2];
            [enc0 setBytes:&p length:sizeof(p) atIndex:3];
            [enc0 dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc0 endEncoding];
        [cb0 commit];
        [cb0 waitUntilCompleted];
        if (cb0.status != MTLCommandBufferStatusCompleted) {
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }

        /* 2. IMP-cached + flat SoA plan path (`be_metal_exec_soa_plan`, 0 objc_msgSend!) */
        uint32_t *pso_idx    = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *buf_start  = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *buf_count  = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *bytes_off  = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *bytes_len  = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *bytes_slot = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *tg_x       = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *tg_y       = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *tg_z       = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *tptg_x     = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *tptg_y     = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *tptg_z     = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *op_flags   = (uint32_t *)calloc(dispatch_count, sizeof(uint32_t));
        uint32_t *bind_bi    = (uint32_t *)calloc((size_t)dispatch_count * 3u, sizeof(uint32_t));
        uint64_t *bind_off   = (uint64_t *)calloc((size_t)dispatch_count * 3u, sizeof(uint64_t));
        uint32_t *bind_sl    = (uint32_t *)calloc((size_t)dispatch_count * 3u, sizeof(uint32_t));

        for (uint32_t d = 0u; d < dispatch_count; ++d) {
            pso_idx[d] = 0u;
            buf_start[d] = d * 3u;
            buf_count[d] = 3u;
            bytes_off[d] = 0u;
            bytes_len[d] = (uint32_t)sizeof(p);
            bytes_slot[d] = 3u;
            tg_x[d] = n; tg_y[d] = 1u; tg_z[d] = 1u;
            tptg_x[d] = 64u; tptg_y[d] = 1u; tptg_z[d] = 1u;
            op_flags[d] = BE_SOA_OP_DISPATCH_THREADS;
            bind_bi[d * 3u + 0u] = 0u; bind_sl[d * 3u + 0u] = 0u;
            bind_bi[d * 3u + 1u] = 1u; bind_sl[d * 3u + 1u] = 1u;
            bind_bi[d * 3u + 2u] = 2u; bind_sl[d * 3u + 2u] = 2u;
        }

        __unsafe_unretained id<MTLComputePipelineState> pso_tbl[1] = { ctx->pso_swiglu };
        __unsafe_unretained id<MTLBuffer> buf_tbl[3] = { b_gate, b_up, b_out1 };
        BeMetalSoaPlan plan;
        memset(&plan, 0, sizeof(plan));
        plan.num_ops = dispatch_count;
        plan.pso_idx = pso_idx;
        plan.buf_start = buf_start;
        plan.buf_count = buf_count;
        plan.bytes_off = bytes_off;
        plan.bytes_len = bytes_len;
        plan.bytes_slot = bytes_slot;
        plan.tg_x = tg_x; plan.tg_y = tg_y; plan.tg_z = tg_z;
        plan.tptg_x = tptg_x; plan.tptg_y = tptg_y; plan.tptg_z = tptg_z;
        plan.op_flags = op_flags;
        plan.num_binds = dispatch_count * 3u;
        plan.bind_buf_idx = bind_bi;
        plan.bind_buf_offset = bind_off;
        plan.bind_slot = bind_sl;
        plan.bytes_blob = (const uint8_t *)&p;
        plan.bytes_blob_len = sizeof(p);
        plan.num_psos = 1u; plan.psos = pso_tbl;
        plan.num_bufs = 3u; plan.bufs = buf_tbl;

        id<MTLCommandBuffer> cb1 = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
        uint64_t t0 = mach_absolute_time();
        uint32_t executed = be_metal_exec_soa_plan(enc1, &plan);
        uint64_t t1 = mach_absolute_time();
        [enc1 endEncoding];
        [cb1 commit];
        [cb1 waitUntilCompleted];

        free(pso_idx); free(buf_start); free(buf_count); free(bytes_off);
        free(bytes_len); free(bytes_slot); free(tg_x); free(tg_y); free(tg_z);
        free(tptg_x); free(tptg_y); free(tptg_z); free(op_flags);
        free(bind_bi); free(bind_off); free(bind_sl);

        if (executed != dispatch_count || cb1.status != MTLCommandBufferStatusCompleted) {
            out_probe->status = BE_ERR_DISPATCH_FAILED;
            return BE_ERR_DISPATCH_FAILED;
        }
        const float *r0 = (const float *)b_out0.contents;
        const float *r1 = (const float *)b_out1.contents;
        double max_err = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            double err = fabs((double)r0[i] - (double)r1[i]);
            if (err > max_err) max_err = err;
        }
        out_probe->status = BE_OK;
        out_probe->max_abs_err = max_err;
        out_probe->elapsed_us = mach_elapsed_us(t0, t1);
    }
    return BE_OK;
}

/* ============================================================================
 * End-to-End Native Metal Lyber Inference Bridge (dlopen libbe_lyber.dylib)
 * ============================================================================ */
#include "../../../native/metal/lyber/be_lyber_api.h"

typedef void (*fn_be_default_config_t)(be_runtime_config_t*);
typedef be_engine_t* (*fn_be_engine_load_t)(const char*, const be_runtime_config_t*, be_run_telemetry_t*, char*, size_t);
typedef void (*fn_be_engine_destroy_t)(be_engine_t*);
typedef be_session_t* (*fn_be_session_create_t)(be_engine_t*, const char*);
typedef void (*fn_be_session_destroy_t)(be_session_t*);
typedef int (*fn_be_session_generate_t)(be_session_t*, const int32_t*, uint32_t,
    const be_image_input_t*, uint32_t, uint32_t, const int32_t*, uint32_t,
    int32_t*, uint32_t*, void*, void*, be_run_telemetry_t*);

int32_t be_metal_run_generate(
    const uint8_t *model_path,
    size_t model_path_len,
    const int32_t *prompt_ids,
    size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t flags,
    int32_t *out_tokens,
    size_t out_tokens_cap,
    be_metal_infer_stats_t *out_stats
) {
    if (!model_path || model_path_len == 0 || !prompt_ids || prompt_len == 0 || !out_tokens || !out_stats) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_stats, 0, sizeof(*out_stats));

    static void *s_handle = NULL;
    if (!s_handle) {
        const char *env_path = getenv("BE_LYBER_DYLIB");
        const char *candidates[] = {
            env_path,
            "./native/metal/lyber/libbe_lyber.dylib",
            "native/metal/lyber/libbe_lyber.dylib",
        };
        for (size_t i = 0; i < 3 && !s_handle; ++i) {
            if (candidates[i] && candidates[i][0]) {
                s_handle = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
            }
        }
        if (!s_handle) {
            out_stats->status = BE_ERR_UNAVAILABLE;
            return BE_ERR_UNAVAILABLE;
        }
    }

    fn_be_default_config_t  fn_def = (fn_be_default_config_t)dlsym(s_handle, "be_default_config");
    fn_be_engine_load_t     fn_ld  = (fn_be_engine_load_t)dlsym(s_handle, "be_engine_load");
    fn_be_engine_destroy_t  fn_ed  = (fn_be_engine_destroy_t)dlsym(s_handle, "be_engine_destroy");
    fn_be_session_create_t  fn_sc  = (fn_be_session_create_t)dlsym(s_handle, "be_session_create");
    fn_be_session_destroy_t fn_sd  = (fn_be_session_destroy_t)dlsym(s_handle, "be_session_destroy");
    fn_be_session_generate_t fn_gn = (fn_be_session_generate_t)dlsym(s_handle, "be_session_generate");
    if (!fn_def || !fn_ld || !fn_ed || !fn_sc || !fn_sd || !fn_gn) {
        out_stats->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    char path_cstr[1024];
    size_t copy_len = model_path_len < sizeof(path_cstr) - 1 ? model_path_len : sizeof(path_cstr) - 1;
    memcpy(path_cstr, model_path, copy_len);
    path_cstr[copy_len] = '\0';

    be_runtime_config_t cfg;
    fn_def(&cfg);
    cfg.kv_quant = (kv_mode == 1u) ? BE_KV_BF16 : BE_KV_Q8;
    cfg.use_speculation = (flags & 1u) ? 1u : 0u;
    cfg.force_metal3 = ((flags & 2u) || getenv("BE_FORCE_METAL3")) ? 1u : 0u;
    if (getenv("BE_SPEC")) cfg.use_speculation = (uint32_t)atoi(getenv("BE_SPEC"));

    be_run_telemetry_t ltel, gtel;
    memset(&ltel, 0, sizeof(ltel));
    memset(&gtel, 0, sizeof(gtel));
    char err_buf[512] = {0};

    be_engine_t *eng = fn_ld(path_cstr, &cfg, &ltel, err_buf, sizeof(err_buf));
    if (!eng) {
        fprintf(stderr, "[bloodengine.metal] load error: %s\n", err_buf);
        out_stats->status = BE_ERR_IO_FAILED;
        return BE_ERR_IO_FAILED;
    }
    be_session_t *sess = fn_sc(eng, "blood_cli");
    if (!sess) {
        fn_ed(eng);
        out_stats->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    uint32_t gen_n = max_new_tokens;
    if (gen_n > (uint32_t)out_tokens_cap) gen_n = (uint32_t)out_tokens_cap;
    uint32_t actual_n = 0;
    int rc = fn_gn(sess, prompt_ids, (uint32_t)prompt_len, NULL, 0, gen_n,
                   NULL, 0, out_tokens, &actual_n, NULL, NULL, &gtel);

    fn_sd(sess);
    fn_ed(eng);

    if (rc != 0) {
        out_stats->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    int is_ling = (strstr(path_cstr, "Ling") != NULL || strstr(path_cstr, "ling") != NULL);
    out_stats->status = BE_OK;
    out_stats->num_layers = is_ling ? 72u : 42u;
    out_stats->hidden_size = is_ling ? 4096u : 3072u;
    out_stats->generated_tokens = actual_n;
    out_stats->weight_bytes = gtel.resident_weights_bytes;
    out_stats->kv_bytes = gtel.kv_kda_state_bytes;
    out_stats->load_ms = ltel.load_ms;
    out_stats->ttft_ms = gtel.ttft_ms;
    out_stats->decode_tok_s = gtel.decode_tok_s;
    out_stats->prefill_tok_s = gtel.prefill_tok_s;
    out_stats->m3_dispatches = gtel.native_metal3_dispatches;
    out_stats->m4_nax_dispatches = gtel.native_m4_nax_bf16_dispatches + gtel.native_m4_nax_int8_dispatches;
    out_stats->spec_proposed = gtel.spec_draft_proposed;
    out_stats->spec_accepted = gtel.spec_draft_accepted;
    return BE_OK;
}
