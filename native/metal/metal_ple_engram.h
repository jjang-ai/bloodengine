#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon Extreme PLE & N-Gram Engram GPU Engine
 *   (Metal 4.0 Apple10 M5 NAX & Metal 3.2 Apple7-9 — ALL GOLD / 0 CLIFF / 0 BC / 0 Alloca)
 *
 * Kernels:
 *   1. `be_m_ple_vram_hash_gather_m`:
 *        Universal 1-dispatch GPU-direct VRAM hash + multi-shard gather + dequant
 *        (`F32`, `BF16`, `FP16`, `Affine 2/3/4/5/6/8-bit U32+scale+bias`) across ALL:
 *          - Families: Qwen4 PLE (signed & GGUF unsigned), DeepSeek-V4.1 Engram (`ngram=4`,
 *            `24h`, compressed-vocab LUT, DEAD `-1` keep mask), Hy4.1 Engram (`HEADS=16`,
 *            `HEAD_DIM=96`, compressed-vocab LUT, exclusion mask), and Gemma-4 direct PLE.
 *          - Shapes & Modes: `M = 1..2048` prefill/decode, SpecDec tree (`tree_parent[m]`),
 *            and continuous ragged batching (`B = 1..16`, `slot_ids[m]`, per-slot history).
 *   2. `be_m_engram_vram_gather_m`:
 *        Token-coalesced multi-head GPU-direct VRAM hash + gather + dequant (1 TG = 1 token;
 *        computes token history & `z2/z3/z4` once per token and all head modulos in parallel
 *        across warp lanes — optimal for large `M` prefill!).
 *   3. `be_m_ple_ssd_dequant_scatter`:
 *        GPU-side SSD staged raw-row dequant + `weight_scale` + scatter directly from the
 *        3-slot UMA `MTLBuffer` staging ring written by `BeFastEngramReader` (eliminates 100%
 *        of CPU scalar dequant and cuts CPU->UMA memory traffic by 4-8x!).
 *   4. `be_m_ple_engram_gate_conv_inject`:
 *        Fused key/value RMSNorm gating (Qwen4 signed-sqrt & DeepSeek/Hy4.1 cosine-RMS) +
 *        depthwise `conv_k=4` dilated causal conv + in-place state update + residual injection
 *        with 0 B private alloca, 0 BC, 136 B TG SRAM, and zero intermediate DRAM buffers!
 *
 * Host Dispatcher:
 *   - `BeMetalPleUmaRing`: 3-slot zero-copy `MTLResourceStorageModeShared` ring wired to
 *     `BeEngramStageRing` with `addCompletedHandler:` GPU completion fences.
 *   - `BeMetalPleEngram`: AOT/BinaryArchive-ready Metal 4.0 + Metal 3.2 pipeline & encoder
 *     dispatcher ready for 1-line wiring into `metal_engine.mm`.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "../include/be_engram_fast.h"
#include "../include/be_metal_aot.h"

/* ============================================================================
 * Host / Device Shared ABI Constants & Parameter Structs
 * ============================================================================ */

enum BePleFamilyMode : uint32_t {
    BE_PLE_FAMILY_QWEN4_SIGNED   = 0u, /* EOS-segmented 64-bit hash, signed rem_euclid        */
    BE_PLE_FAMILY_QWEN4_UNSIGNED = 1u, /* EOS-segmented 64-bit hash, GGUF unsigned %          */
    BE_PLE_FAMILY_DSV41_ENGRAM   = 2u, /* DeepSeek-V4.1 ngram=4, 24h, vocab_lut, keep_mask    */
    BE_PLE_FAMILY_HY41_ENGRAM    = 3u, /* Hy4.1 ngram=3, 16h x 96, vocab_lut, excl mask       */
    BE_PLE_FAMILY_GEMMA4_PLE     = 4u  /* Gemma-4 direct per-token ID lookup (E2B/E4B)        */
};

enum BePleExecMode : uint32_t {
    BE_PLE_EXEC_SEQ        = 0u, /* Sequential prefill / decode (`M = 1..2048`)            */
    BE_PLE_EXEC_TREE       = 1u, /* SpecDec verification tree (`tree_parent[m]`)           */
    BE_PLE_EXEC_BATCH      = 2u, /* Continuous ragged batching (`slot_ids[m]` + slot_hist) */
    BE_PLE_EXEC_ASYNC_HIST = 3u  /* Autonomous GPU token-history ring (`b_tok_hist[sp+m]`) */
};

enum BePleElemDType : uint32_t {
    BE_PLE_DT_F32         = 0u,
    BE_PLE_DT_BF16        = 1u,
    BE_PLE_DT_FP16        = 2u,
    BE_PLE_DT_GGUF_Q8_0   = 3u,
    BE_PLE_DT_GGUF_IQ4_NL = 4u,
    BE_PLE_DT_GGUF_Q4_0   = 5u,
    BE_PLE_DT_GGUF_Q5_1   = 6u,
    BE_PLE_DT_FP8         = 8u  /* F8_E4M3; its scale comes separately (row_scale below) */
};

enum BePleGateMode : uint32_t {
    BE_PLE_GATE_QWEN4_SQRT   = 0u, /* sigmoid(sign(a) * sqrt(max(|a|, 1e-6))) */
    BE_PLE_GATE_ENGRAM_COS   = 1u  /* sigmoid(a)                              */
};

/* Exact 64-byte ABI match with `PleEngramShardDesc` in MSL and `PleShardDescHost` in metal_engine.mm */
struct BePleShardDescGpu {
    uint64_t sh_w = 0ULL;
    uint64_t sh_s = 0ULL;
    uint64_t sh_b = 0ULL;
    uint32_t is_affine = 0u;
    uint32_t bits = 0u;
    uint32_t gs = 1u;
    uint32_t wpr = 0u;
    uint32_t gpr = 1u;
    uint32_t w_dt = BE_PLE_DT_BF16;
    uint32_t s_dt = BE_PLE_DT_BF16;
    uint32_t b_dt = BE_PLE_DT_BF16;
    uint32_t row_scale = 0u; /* dense rows: 0 = none, 1 = sh_s holds one factor, 2 = one factor per row */
    uint32_t pad1 = 0u;
};
static_assert(sizeof(BePleShardDescGpu) == 64u, "BePleShardDescGpu must be 64 bytes");

struct BePleVramHashGatherParams {
    uint32_t M = 1u;
    uint32_t family_mode = BE_PLE_FAMILY_QWEN4_SIGNED;
    uint32_t exec_mode = BE_PLE_EXEC_SEQ;
    uint32_t ngram_size = 3u;
    uint32_t heads_per_ngram = 8u;
    uint32_t n_heads_tot = 16u;
    uint32_t head_dim = 128u;
    uint32_t ple_dim = 2048u;
    uint32_t n_shards = 1u;
    uint32_t vocab_size = 0u;
    uint32_t start_pos = 0u;
    uint32_t has_vocab_lut = 0u;
    uint32_t has_keep_mask = 0u;
    uint32_t apply_excl_mask = 0u;
    uint32_t has_weight_scale = 0u;
    float    weight_scale = 1.0f;
    int32_t  eos_or_pad_id = 0; /* Qwen4 eos_id, DS4.1/Hy4.1 compressed pad_id, Gemma-4 pad_id */
    int32_t  hist_prev1 = 0;    /* t-1 (raw for Qwen4; compressed for DS4.1/Hy4.1)             */
    int32_t  hist_prev2 = 0;    /* t-2                                                         */
    int32_t  hist_prev3 = 0;    /* t-3                                                         */
    int32_t  excl_id0 = -1;     /* Hy4.1 raw pad_id                                            */
    int32_t  excl_id1 = -1;     /* Hy4.1 image_token_id                                        */
    int32_t  excl_id2 = -1;     /* Hy4.1 video_token_id                                        */
    uint32_t gemma_layer_row_offset = 0u;
};

struct BePleSsdStageParams {
    uint32_t M = 1u;
    uint32_t n_heads_tot = 16u;
    uint32_t head_dim = 128u;
    uint32_t ple_dim = 2048u;
    uint32_t n_unique = 0u;
    uint32_t is_affine = 0u;
    uint32_t bits = 4u;
    uint32_t gs = 64u;
    uint32_t wpr = 16u;
    uint32_t gpr = 2u;
    uint32_t w_dt = BE_PLE_DT_BF16;
    uint32_t s_dt = BE_PLE_DT_BF16;
    uint32_t b_dt = BE_PLE_DT_BF16;
    uint32_t has_weight_scale = 0u;
    float    weight_scale = 1.0f;
    uint32_t row_scale = 0u; /* dense rows: raw_s holds one factor for each staged row */
};

struct BePleGateConvInjectParams {
    uint32_t M = 1u;          /* Sequence tokens (exec_mode==0) or batch size B (exec_mode==1) */
    uint32_t H = 2048u;       /* Hidden size per stream                                        */
    uint32_t hc_count = 4u;   /* Number of hyper-connection streams (1 for DS4.1/Hy4.1, 4 Q4)  */
    uint32_t conv_k = 4u;     /* Depthwise causal conv kernel width (typically 4)              */
    uint32_t dilation = 1u;   /* Causal dilation (typically 1 or ngram_size)                   */
    uint32_t exec_mode = 0u;  /* 0 = sequential M on single_slot; 1 = parallel ragged batch B  */
    uint32_t single_slot = 0u;
    uint32_t gate_mode = BE_PLE_GATE_QWEN4_SQRT;
    uint32_t unit_off = 0u;   /* 1 = Gemma/Qwen unit-offset RMSNorm (w + 1.0f), 0 = standard   */
    float    eps = 1e-6f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};

struct BeHy41EngramHeadNormParams {
    uint32_t M = 1u;
    uint32_t n_heads = 16u;
    uint32_t head_dim = 96u;
    float    eps = 1.1920929e-7f; /* FLT_EPSILON */
};

struct BeHy41EngramGateAddParams {
    uint32_t M = 1u;
    uint32_t H = 3072u;
    uint32_t hc_count = 4u;
    float    eps = 1.1920929e-7f; /* FLT_EPSILON */
    uint32_t has_mask = 1u;       /* 0=none, 1=uint8 mask[M], 2=int32 tokens[M] checked vs excl_id0..2 */
    int32_t  excl_id0 = -1;
    int32_t  excl_id1 = -1;
    int32_t  excl_id2 = -1;
};

/* Fused Hy4.1 Engram HeadRMSNorm + [V, K0..K3] projection (1 dispatch replaces 6 dispatches + 0 e_norm DRAM round-trip!). */
struct BeHy41EngramFusedVkParams {
    uint32_t M = 1u;
    uint32_t H = 3072u;
    uint32_t hc_count = 4u;       /* Total outputs N_tot = (1 + hc_count) * H */
    uint32_t n_heads = 16u;       /* <= 32 */
    uint32_t head_dim = 96u;      /* K = n_heads * head_dim */
    uint32_t w_dt = BE_PLE_DT_BF16; /* 0=F32, 1=BF16, 2=FP16 */
    float    eps = 1.1920929e-7f;
    uint32_t pad0 = 0u;
};

/* ============================================================================
 * Embedded Metal MSL Shaders (Valid Metal 3.2 & Metal 4.0, 0 Alloca, 0 BC, GOLD)
 * ============================================================================ */

static const char *kMetalPleEngramMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline __attribute__((always_inline)) float ple_bf16_to_f32(uint16_t u) {
    return as_type<float>(uint(u) << 16u);
}

static inline __attribute__((always_inline)) float ple_fp16_to_f32(uint16_t u) {
    return float(as_type<half>(u));
}

static inline __attribute__((always_inline)) float ple_fp8_to_f32(uint8_t b) { /* E4M3, 0x7F/0xFF = NaN -> 0 */
    uint e = (uint(b) >> 3u) & 15u, m = uint(b) & 7u;
    float v = (e == 0u) ? (float(m) * (1.0f / 512.0f)) : as_type<float>(((e + 120u) << 23u) | (m << 20u));
    if (e == 15u && m == 7u) v = 0.0f;
    return (b & 0x80u) ? -v : v;
}

static inline __attribute__((always_inline)) float ple_rd_elem(device const uint8_t *buf, uint dt, ulong idx) {
    if (dt == 0u) return ((device const float *)buf)[idx];
    if (dt == 1u) return ple_bf16_to_f32(((device const uint16_t *)buf)[idx]);
    if (dt == 8u) return ple_fp8_to_f32(buf[idx]);
    return ple_fp16_to_f32(((device const uint16_t *)buf)[idx]);
}

constant int8_t kPleSsdIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline __attribute__((always_inline)) float ple_rd_gguf_row_elem(
    device const uint8_t *buf, uint dt, ulong row, uint head_dim, uint d)
{
    uint blk = d >> 5u;
    uint loc = d & 31u;
    if (dt == 3u) {
        /* GGUF Q8_0: 34 B / 32 elems (2-byte FP16 scale d + 32 int8 quants) */
        ulong rb = ulong(head_dim >> 5u) * 34ul;
        device const uint8_t *bp = buf + row * rb + ulong(blk) * 34ul;
        float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
        return float(as_type<char>(bp[2u + loc])) * sc;
    }
    if (dt == 4u) {
        /* GGUF IQ4_NL: 18 B / 32 elems (2-byte FP16 scale d + 16 packed nib bytes) */
        ulong rb = ulong(head_dim >> 5u) * 18ul;
        device const uint8_t *bp = buf + row * rb + ulong(blk) * 18ul;
        float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
        uint8_t qb = bp[2u + (loc & 15u)];
        uint nib = (loc < 16u) ? (qb & 15u) : (qb >> 4u);
        return float(kPleSsdIq4Nl[nib]) * sc;
    }
    if (dt == 5u) {
        /* GGUF Q4_0: 18 B / 32 elems (2-byte FP16 scale d + 16 packed nib bytes) */
        ulong rb = ulong(head_dim >> 5u) * 18ul;
        device const uint8_t *bp = buf + row * rb + ulong(blk) * 18ul;
        float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
        uint8_t qb = bp[2u + (loc & 15u)];
        int q = int((loc < 16u) ? (qb & 15u) : (qb >> 4u)) - 8;
        return float(q) * sc;
    }
    /* dt == 6u: GGUF Q5_1: 24 B / 32 elems (fp16 d, fp16 m, u32 qh, 16 nib bytes) */
    ulong rb = ulong(head_dim >> 5u) * 24ul;
    device const uint8_t *bp = buf + row * rb + ulong(blk) * 24ul;
    float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
    float mn = float(as_type<half>(ushort(uint(bp[2]) | (uint(bp[3]) << 8u))));
    uint qh = uint(bp[4]) | (uint(bp[5]) << 8u) | (uint(bp[6]) << 16u) | (uint(bp[7]) << 24u);
    uint8_t qb = bp[8u + (loc & 15u)];
    uint q4 = (loc < 16u) ? (qb & 15u) : (qb >> 4u);
    uint q5 = q4 | (((qh >> loc) & 1u) << 4u);
    return fma(float(q5), sc, mn);
}

static inline __attribute__((always_inline)) float ple_sigmoid(float x) {
    return (x >= 0.0f)
        ? (1.0f / (1.0f + metal::precise::exp(-x)))
        : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

static inline __attribute__((always_inline)) float ple_silu(float x) {
    return x * ple_sigmoid(x);
}

struct PleEngramShardDesc {
    device const uint8_t *sh_w;
    device const uint8_t *sh_s;
    device const uint8_t *sh_b;
    uint is_affine;
    uint bits;
    uint gs;
    uint wpr;
    uint gpr;
    uint w_dt;
    uint s_dt;
    uint b_dt;
    uint row_scale;
    uint pad1;
};

struct PleEngramVramP {
    uint M;
    uint family_mode;
    uint exec_mode;
    uint ngram_size;
    uint heads_per_ngram;
    uint n_heads_tot;
    uint head_dim;
    uint ple_dim;
    uint n_shards;
    uint vocab_size;
    uint start_pos;
    uint has_vocab_lut;
    uint has_keep_mask;
    uint apply_excl_mask;
    uint has_weight_scale;
    float weight_scale;
    int eos_or_pad_id;
    int hist_prev1;
    int hist_prev2;
    int hist_prev3;
    int excl_id0;
    int excl_id1;
    int excl_id2;
    uint gemma_layer_row_offset;
};

static inline __attribute__((always_inline)) int ple_compress_tok(
    int raw_tok,
    uint m_idx,
    device const int *vocab_lut,
    device const uint8_t *keep_mask,
    constant PleEngramVramP &p)
{
    if (p.has_keep_mask != 0u && keep_mask[m_idx] == 0u) return -1;
    if (p.has_vocab_lut == 0u) return raw_tok;
    if (raw_tok < 0 || uint(raw_tok) >= p.vocab_size) return p.eos_or_pad_id;
    return vocab_lut[uint(raw_tok)];
}

struct PleTokHashOut {
    ulong z2;
    ulong z3;
    ulong z4;
    ulong direct_row;
    uint zero_mask;
};

/* Scalar-register (0 B private alloca!) history fetch + rolling-XOR hash builder for token `m`. */
static inline __attribute__((always_inline)) PleTokHashOut ple_compute_token_hashes(
    uint m,
    device const int *tokens,
    device const int *tree_parent,
    device const uint *slot_ids,
    device const int *slot_hist4,
    device const uint8_t *keep_mask,
    device const int *vocab_lut,
    device const long *mults,
    constant PleEngramVramP &p)
{
    PleTokHashOut res = { 0UL, 0UL, 0UL, 0UL, 0u };
    const uint tok_idx = (p.exec_mode == 3u) ? (p.start_pos + m) : m;
    int raw0 = tokens[tok_idx];

    /* Family 4: Gemma-4 direct per-token PLE lookup */
    if (p.family_mode == 4u) {
        uint tid_c = (raw0 >= 0 && uint(raw0) < p.vocab_size)
            ? uint(raw0)
            : uint((p.eos_or_pad_id >= 0) ? p.eos_or_pad_id : 0);
        res.direct_row = ulong(p.gemma_layer_row_offset) + ulong(tid_c);
        return res;
    }

    /* Hy4.1 exclusion mask check on raw token ID */
    if (p.family_mode == 3u && p.apply_excl_mask != 0u) {
        if (raw0 == p.excl_id0 || raw0 == p.excl_id1 || raw0 == p.excl_id2) {
            res.zero_mask = 1u;
            return res;
        }
    }

    const bool is_dsv41 = (p.family_mode == 2u);
    const bool is_hy41  = (p.family_mode == 3u);
    const bool use_comp = is_dsv41 || is_hy41;

    int t0 = use_comp ? ple_compress_tok(raw0, m, vocab_lut, keep_mask, p) : raw0;
    int p1 = p.eos_or_pad_id;
    int p2 = p.eos_or_pad_id;
    int p3 = p.eos_or_pad_id;
    uint eff_pos = p.start_pos + m;

    if (p.exec_mode == 3u) {
        /* Autonomous GPU token-history ring (`tokens` == `b_tok_hist`) */
        if (tok_idx >= 1u) {
            p1 = use_comp ? ple_compress_tok(tokens[tok_idx - 1u], tok_idx - 1u, vocab_lut, keep_mask, p) : tokens[tok_idx - 1u];
        }
        if (tok_idx >= 2u) {
            p2 = use_comp ? ple_compress_tok(tokens[tok_idx - 2u], tok_idx - 2u, vocab_lut, keep_mask, p) : tokens[tok_idx - 2u];
        }
        if (tok_idx >= 3u) {
            p3 = use_comp ? ple_compress_tok(tokens[tok_idx - 3u], tok_idx - 3u, vocab_lut, keep_mask, p) : tokens[tok_idx - 3u];
        }
    } else if (p.exec_mode == 2u) {
        /* Ragged continuous batching: per-slot history `{prev3, prev2, prev1, seq_pos}` */
        uint sl = slot_ids[m];
        ulong hb = ulong(sl) * 4UL;
        p3 = slot_hist4[hb + 0UL];
        p2 = slot_hist4[hb + 1UL];
        p1 = slot_hist4[hb + 2UL];
        int sp_i = slot_hist4[hb + 3UL];
        eff_pos = (sp_i > 0) ? uint(sp_i) : 0u;
    } else if (p.exec_mode == 1u) {
        /* SpecDec verification tree: walk `tree_parent` up to 3 steps + compute depth */
        int anc = tree_parent[m];
        uint past = 0u;

        /* Step 1 */
        if (anc >= 0 && uint(anc) < p.M) {
            uint ua = uint(anc);
            p1 = use_comp ? ple_compress_tok(tokens[ua], ua, vocab_lut, keep_mask, p) : tokens[ua];
            anc = tree_parent[ua];
        } else {
            past += 1u;
            p1 = p.hist_prev1;
        }

        /* Step 2 */
        if (anc >= 0 && uint(anc) < p.M) {
            uint ua = uint(anc);
            p2 = use_comp ? ple_compress_tok(tokens[ua], ua, vocab_lut, keep_mask, p) : tokens[ua];
            anc = tree_parent[ua];
        } else {
            past += 1u;
            p2 = (past == 1u) ? p.hist_prev1 : p.hist_prev2;
        }

        /* Step 3 */
        if (anc >= 0 && uint(anc) < p.M) {
            uint ua = uint(anc);
            p3 = use_comp ? ple_compress_tok(tokens[ua], ua, vocab_lut, keep_mask, p) : tokens[ua];
        } else {
            past += 1u;
            p3 = (past == 1u) ? p.hist_prev1 : ((past == 2u) ? p.hist_prev2 : p.hist_prev3);
        }

        if (is_dsv41) {
            uint depth = 0u;
            int w = tree_parent[m];
            while (w >= 0 && uint(w) < p.M && depth < p.M) {
                depth += 1u;
                w = tree_parent[uint(w)];
            }
            eff_pos = p.start_pos + depth;
        }
    } else {
        /* Sequential prefill / decode */
        if (m >= 1u) {
            p1 = use_comp ? ple_compress_tok(tokens[m - 1u], m - 1u, vocab_lut, keep_mask, p) : tokens[m - 1u];
        } else {
            p1 = p.hist_prev1;
        }
        if (m >= 2u) {
            p2 = use_comp ? ple_compress_tok(tokens[m - 2u], m - 2u, vocab_lut, keep_mask, p) : tokens[m - 2u];
        } else {
            p2 = (m == 1u) ? p.hist_prev1 : p.hist_prev2;
        }
        if (m >= 3u) {
            p3 = use_comp ? ple_compress_tok(tokens[m - 3u], m - 3u, vocab_lut, keep_mask, p) : tokens[m - 3u];
        } else {
            p3 = (m == 2u) ? p.hist_prev1 : ((m == 1u) ? p.hist_prev2 : p.hist_prev3);
        }
    }

    int sh0 = t0;
    int sh1 = p1;
    int sh2 = p2;
    int sh3 = p3;

    if (is_dsv41) {
        /* DeepSeek-V4.1 exact DEAD (-1) and start_pos < shift blocking */
        int pad_c = p.eos_or_pad_id;
        bool blk = (t0 == -1);
        sh0 = blk ? pad_c : t0;
        if (eff_pos < 1u || p1 == -1) blk = true;
        sh1 = blk ? pad_c : p1;
        if (eff_pos < 2u || p2 == -1) blk = true;
        sh2 = blk ? pad_c : p2;
        if (eff_pos < 3u || p3 == -1) blk = true;
        sh3 = blk ? pad_c : p3;
    } else if (!is_hy41) {
        /* Qwen4 EOS segmentation */
        int eos = p.eos_or_pad_id;
        bool hit_eos = false;
        sh0 = t0;
        if (p1 == eos) hit_eos = true;
        sh1 = hit_eos ? eos : p1;
        if (p2 == eos) hit_eos = true;
        sh2 = hit_eos ? eos : p2;
        if (p3 == eos) hit_eos = true;
        sh3 = hit_eos ? eos : p3;
    }

    ulong m0 = ulong(mults[0]);
    ulong m1 = ulong(mults[1]);
    ulong z2 = (ulong(long(sh0)) * m0) ^ (ulong(long(sh1)) * m1);
    ulong z3 = (p.ngram_size >= 3u) ? (z2 ^ (ulong(long(sh2)) * ulong(mults[2]))) : z2;
    ulong z4 = (p.ngram_size >= 4u) ? (z3 ^ (ulong(long(sh3)) * ulong(mults[3]))) : z3;
    res.z2 = z2;
    res.z3 = z3;
    res.z4 = z4;
    return res;
}

static inline __attribute__((always_inline)) uint2 ple_route_head_to_shard(
    uint h,
    ulong z2,
    ulong z3,
    ulong z4,
    ulong direct_row,
    device const long *sizes,
    device const long *offsets,
    device const ulong *shard_rows,
    constant PleEngramVramP &p)
{
    ulong grow = direct_row;
    if (p.family_mode != 4u) {
        uint ord_idx = (p.heads_per_ngram > 0u) ? (h / p.heads_per_ngram) : 0u;
        ulong mixed = (ord_idx == 0u) ? z2 : ((ord_idx == 1u) ? z3 : z4);
        long sz = sizes[h];
        ulong slot = 0UL;
        if (p.family_mode == 1u) {
            /* Qwen4 GGUF unsigned remainder */
            slot = mixed % ulong(sz);
        } else {
            /* Qwen4 signed / DeepSeek-V4.1 / Hy4.1 exact Euclidean remainder */
            long rem = long(mixed) % sz;
            if (rem < 0L) rem += sz;
            slot = ulong(rem);
        }
        grow = slot + ulong(offsets[h]);
    }

    uint sidx = 0u;
    while (sidx < p.n_shards && grow >= shard_rows[sidx]) {
        grow -= shard_rows[sidx];
        sidx += 1u;
    }
    if (sidx < p.n_shards) {
        return uint2(sidx, uint(grow));
    }
    return uint2(0xFFFFFFFFu, 0u);
}

static inline __attribute__((always_inline)) float ple_dequant_elem(
    device const PleEngramShardDesc &sd,
    ulong grow,
    uint d,
    uint head_dim,
    uint has_wsc,
    float wsc)
{
    float val;
    if (sd.is_affine != 0u) {
        device const uint *wp = ((device const uint *)sd.sh_w) + grow * ulong(sd.wpr);
        uint mask = (sd.bits >= 32u) ? 0xFFFFFFFFu : ((1u << sd.bits) - 1u);
        uint bit = d * sd.bits;
        uint wi  = bit >> 5u;
        uint sft = bit & 31u;
        uint q   = wp[wi] >> sft;
        if (sft + sd.bits > 32u) {
            q |= wp[wi + 1u] << (32u - sft);
        }
        uint g = d / sd.gs;
        float sc = ple_rd_elem(sd.sh_s, sd.s_dt, grow * ulong(sd.gpr) + ulong(g));
        float bi = ple_rd_elem(sd.sh_b, sd.b_dt, grow * ulong(sd.gpr) + ulong(g));
        val = fma(float(q & mask), sc, bi);
    } else if (sd.w_dt >= 3u && sd.w_dt <= 6u) {
        val = ple_rd_gguf_row_elem(sd.sh_w, sd.w_dt, grow, head_dim, d);
    } else {
        val = ple_rd_elem(sd.sh_w, sd.w_dt, grow * ulong(head_dim) + ulong(d));
        if (sd.row_scale != 0u) val *= ((device const float *)sd.sh_s)[(sd.row_scale == 2u) ? grow : 0ul];
    }
    return (has_wsc != 0u) ? (val * wsc) : val;
}

/* ============================================================================
 * Kernel 1: Universal GPU-Direct VRAM Hash + Gather + Dequant
 *   Grid = [n_heads_tot, M, 1], Threads = [128, 1, 1]
 *   TG SRAM = 16 B (0 BC), Private Alloca = 0 B, Occupancy = GOLD (Apple7-10)
 * ============================================================================ */
kernel void be_m_ple_vram_hash_gather_m(
    device const int *tokens [[buffer(0)]],
    device const int *tree_parent [[buffer(1)]],
    device const uint *slot_ids [[buffer(2)]],
    device const int *slot_hist4 [[buffer(3)]],
    device const uint8_t *keep_mask [[buffer(4)]],
    device const int *vocab_lut [[buffer(5)]],
    device const long *mults [[buffer(6)]],
    device const long *sizes [[buffer(7)]],
    device const long *offsets [[buffer(8)]],
    device const ulong *shard_rows [[buffer(9)]],
    device const PleEngramShardDesc *shards [[buffer(10)]],
    device float *out_emb [[buffer(11)]],
    constant PleEngramVramP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    uint tpg = tpg_v.x;
    if (m >= p.M || h >= p.n_heads_tot) return;

    threadgroup uint s_meta[4]; /* [0]=sidx, [1]=grow, [2]=zero_mask */
    if (tid == 0u) {
        PleTokHashOut ho = ple_compute_token_hashes(
            m, tokens, tree_parent, slot_ids, slot_hist4, keep_mask, vocab_lut, mults, p);
        uint2 sg_pair = uint2(0xFFFFFFFFu, 0u);
        if (ho.zero_mask == 0u) {
            sg_pair = ple_route_head_to_shard(
                h, ho.z2, ho.z3, ho.z4, ho.direct_row, sizes, offsets, shard_rows, p);
        }
        s_meta[0] = sg_pair.x;
        s_meta[1] = sg_pair.y;
        s_meta[2] = ho.zero_mask;
        s_meta[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sidx = s_meta[0];
    uint grow = s_meta[1];
    uint zero_mask = s_meta[2];
    ulong out_base = ulong(m) * ulong(p.ple_dim) + ulong(h) * ulong(p.head_dim);

    if (zero_mask != 0u || sidx >= p.n_shards) {
        for (uint d = tid; d < p.head_dim; d += tpg) {
            out_emb[out_base + ulong(d)] = 0.0f;
        }
        return;
    }

    device const PleEngramShardDesc &sd = shards[sidx];
    ulong grow_u64 = ulong(grow);
    for (uint d = tid; d < p.head_dim; d += tpg) {
        out_emb[out_base + ulong(d)] = ple_dequant_elem(
            sd, grow_u64, d, p.head_dim, p.has_weight_scale, p.weight_scale);
    }
}

/* ============================================================================
 * Kernel 2: Token-Coalesced Multi-Head GPU-Direct VRAM Engram Hash+Gather+Dequant
 *   Grid = [M, 1, 1], Threads = [256, 1, 1] (supports up to 32 heads per token!)
 *   Computes token history & z2/z3/z4 ONCE per token + all head modulos in 1 warp!
 *   TG SRAM = 304 B (0 BC), Private Alloca = 0 B, Occupancy = GOLD (Apple7-10)
 * ============================================================================ */
kernel void be_m_engram_vram_gather_m(
    device const int *tokens [[buffer(0)]],
    device const int *tree_parent [[buffer(1)]],
    device const uint *slot_ids [[buffer(2)]],
    device const int *slot_hist4 [[buffer(3)]],
    device const uint8_t *keep_mask [[buffer(4)]],
    device const int *vocab_lut [[buffer(5)]],
    device const long *mults [[buffer(6)]],
    device const long *sizes [[buffer(7)]],
    device const long *offsets [[buffer(8)]],
    device const ulong *shard_rows [[buffer(9)]],
    device const PleEngramShardDesc *shards [[buffer(10)]],
    device float *out_emb [[buffer(11)]],
    constant PleEngramVramP &p [[buffer(12)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (m >= p.M) return;

    threadgroup ulong s_z[4];      /* [0]=z2, [1]=z3, [2]=z4, [3]=direct_row */
    threadgroup uint  s_flag[4];   /* [0]=zero_mask                          */
    threadgroup uint  s_sidx[32];  /* 1 per head, up to 32 heads             */
    threadgroup uint  s_grow[32];

    if (tid == 0u) {
        PleTokHashOut ho = ple_compute_token_hashes(
            m, tokens, tree_parent, slot_ids, slot_hist4, keep_mask, vocab_lut, mults, p);
        s_z[0] = ho.z2;
        s_z[1] = ho.z3;
        s_z[2] = ho.z4;
        s_z[3] = ho.direct_row;
        s_flag[0] = ho.zero_mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint zero_mask = s_flag[0];
    uint n_h = min(p.n_heads_tot, 32u);
    if (tid < n_h) {
        if (zero_mask != 0u) {
            s_sidx[tid] = 0xFFFFFFFFu;
            s_grow[tid] = 0u;
        } else {
            uint2 sg_pair = ple_route_head_to_shard(
                tid, s_z[0], s_z[1], s_z[2], s_z[3], sizes, offsets, shard_rows, p);
            s_sidx[tid] = sg_pair.x;
            s_grow[tid] = sg_pair.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong tok_base = ulong(m) * ulong(p.ple_dim);
    uint total_elems = n_h * p.head_dim;

    for (uint idx = tid; idx < total_elems; idx += tpg) {
        uint h = idx / p.head_dim;
        uint d = idx - h * p.head_dim;
        uint sidx = s_sidx[h];
        float val = 0.0f;
        if (zero_mask == 0u && sidx < p.n_shards) {
            device const PleEngramShardDesc &sd = shards[sidx];
            val = ple_dequant_elem(
                sd, ulong(s_grow[h]), d, p.head_dim, p.has_weight_scale, p.weight_scale);
        }
        out_emb[tok_base + ulong(idx)] = val;
    }
}

/* ============================================================================
 * Kernel 3: GPU-Side SSD Staged Raw-Row Dequant + Scatter (Token-Coalesced)
 *   Grid = [M, 1, 1], Threads = [256, 1, 1]
 *   TG SRAM = 128 B (0 BC), Private Alloca = 0 B, Occupancy = GOLD (Apple7-10)
 * ============================================================================ */
struct PleEngramSsdStageP {
    uint M;
    uint n_heads_tot;
    uint head_dim;
    uint ple_dim;
    uint n_unique;
    uint is_affine;
    uint bits;
    uint gs;
    uint wpr;
    uint gpr;
    uint w_dt;
    uint s_dt;
    uint b_dt;
    uint has_weight_scale;
    float weight_scale;
    uint row_scale;
};

kernel void be_m_ple_ssd_dequant_scatter(
    device const uint8_t *raw_w [[buffer(0)]],
    device const uint8_t *raw_s [[buffer(1)]],
    device const uint8_t *raw_b [[buffer(2)]],
    device const uint *compact_ids [[buffer(3)]],
    device float *out_emb [[buffer(4)]],
    constant PleEngramSsdStageP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (m >= p.M) return;

    threadgroup uint s_uid[32];
    const uint n_h = p.n_heads_tot;
    const bool use_tg = (n_h <= 32u);
    const ulong slot_base = ulong(m) * ulong(n_h);

    if (use_tg) {
        if (tid < n_h) {
            s_uid[tid] = compact_ids[slot_base + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong tok_base = ulong(m) * ulong(p.ple_dim);
    const uint total_elems = n_h * p.head_dim;
    const uint mask = (p.bits >= 32u) ? 0xFFFFFFFFu : ((1u << p.bits) - 1u);

    for (uint idx = tid; idx < total_elems; idx += tpg) {
        uint h = idx / p.head_dim;
        uint d = idx - h * p.head_dim;
        uint uid = use_tg ? s_uid[h] : compact_ids[slot_base + ulong(h)];
        if (uid == 0xFFFFFFFFu || uid >= p.n_unique) {
            out_emb[tok_base + ulong(idx)] = 0.0f;
            continue;
        }
        ulong uid64 = ulong(uid);
        float val;
        if (p.is_affine != 0u) {
            device const uint *wp = ((device const uint *)raw_w) + uid64 * ulong(p.wpr);
            uint bit = d * p.bits;
            uint wi  = bit >> 5u;
            uint sft = bit & 31u;
            uint q   = wp[wi] >> sft;
            if (sft + p.bits > 32u) {
                q |= wp[wi + 1u] << (32u - sft);
            }
            uint g = d / p.gs;
            float sc = ple_rd_elem(raw_s, p.s_dt, uid64 * ulong(p.gpr) + ulong(g));
            float bi = ple_rd_elem(raw_b, p.b_dt, uid64 * ulong(p.gpr) + ulong(g));
            val = fma(float(q & mask), sc, bi);
        } else if (p.w_dt >= 3u && p.w_dt <= 6u) {
            val = ple_rd_gguf_row_elem(raw_w, p.w_dt, uid64, p.head_dim, d);
        } else {
            val = ple_rd_elem(raw_w, p.w_dt, uid64 * ulong(p.head_dim) + ulong(d));
            if (p.row_scale != 0u) val *= ((device const float *)raw_s)[uid64];
        }
        out_emb[tok_base + ulong(idx)] = (p.has_weight_scale != 0u) ? (val * p.weight_scale) : val;
    }
}

/* ============================================================================
 * Kernel 4: Fused PLE/Engram Gate + Depthwise conv_k=4 State Update + Inject
 *   exec_mode == 0: Grid = [hc_count, 1, 1], Threads = [256, 1, 1] (sequential M)
 *   exec_mode == 1: Grid = [hc_count, B, 1], Threads = [256, 1, 1] (parallel ragged batch)
 *   TG SRAM = 136 B (0 BC), Private Alloca = 0 B, Occupancy = GOLD (Apple7-10)
 * ============================================================================ */
struct PleEngramInjectP {
    uint M;
    uint H;
    uint hc_count;
    uint conv_k;
    uint dilation;
    uint exec_mode;
    uint single_slot;
    uint gate_mode;
    uint unit_off;
    float eps;
    uint pad0;
    uint pad1;
};

kernel void be_m_ple_engram_gate_conv_inject(
    device float *hc [[buffer(0)]],
    device const float *k_raw [[buffer(1)]],
    device const float *v_base [[buffer(2)]],
    device const float *nk_w [[buffer(3)]],
    device const float *nq_w [[buffer(4)]],
    device const float *nc_w [[buffer(5)]],
    device const float *conv_w [[buffer(6)]],
    device float *conv_st [[buffer(7)]],
    device const uint *slot_ids [[buffer(8)]],
    constant PleEngramInjectP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x;
    uint b = tgid.y;
    if (s >= p.hc_count) return;
    if (p.exec_mode != 0u && b >= p.M) return;

    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    threadgroup float sm_dot[8];
    threadgroup float sm_out[2];

    uint hist_len = (p.conv_k > 1u) ? ((p.conv_k - 1u) * p.dilation) : 0u;
    uint hd_tot = p.hc_count * p.H;
    ulong woff = ulong(s) * ulong(p.H);
    float uo = (p.unit_off != 0u) ? 1.0f : 0.0f;

    uint m_begin = (p.exec_mode != 0u) ? b : 0u;
    uint m_end   = (p.exec_mode != 0u) ? (b + 1u) : p.M;
    uint slot    = (p.exec_mode != 0u) ? slot_ids[b] : p.single_slot;
    ulong slot_ch_base = ulong(slot) * ulong(hd_tot);

    for (uint m = m_begin; m < m_end; ++m) {
        ulong hbase = (ulong(m) * ulong(p.hc_count) + ulong(s)) * ulong(p.H);
        ulong vbase = ulong(m) * ulong(p.H);

        float sk = 0.0f, sq = 0.0f, sv = 0.0f;
        for (uint i = tid; i < p.H; i += 256u) {
            float kv = k_raw[hbase + ulong(i)];
            float qv = hc[hbase + ulong(i)];
            float vv = v_base[vbase + ulong(i)];
            sk = fma(kv, kv, sk);
            sq = fma(qv, qv, sq);
            sv = fma(vv, vv, sv);
        }
        sk = simd_sum(sk);
        sq = simd_sum(sq);
        sv = simd_sum(sv);
        if (lane == 0u) {
            sm0[sg] = sk;
            sm1[sg] = sq;
            sm2[sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tk = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
            float tq = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
            float tv = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
            if (lane == 0u) {
                sm0[0] = rsqrt(tk / float(p.H) + p.eps);
                sm1[0] = rsqrt(tq / float(p.H) + p.eps);
                sm2[0] = tv / float(p.H);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_k = sm0[0];
        float inv_q = sm1[0];
        float mean_v2 = sm2[0];

        float dot_acc = 0.0f;
        for (uint i = tid; i < p.H; i += 256u) {
            float kn = k_raw[hbase + ulong(i)] * inv_k * (nk_w[woff + ulong(i)] + uo);
            float qn = hc[hbase + ulong(i)] * inv_q * (nq_w[woff + ulong(i)] + uo);
            dot_acc = fma(kn, qn, dot_acc);
        }
        dot_acc = simd_sum(dot_acc);
        if (lane == 0u) sm_dot[sg] = dot_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float td = simd_sum((lane < 8u) ? sm_dot[lane] : 0.0f);
            if (lane == 0u) {
                float a = td * rsqrt(float(p.H));
                float gate_in = a;
                if (p.gate_mode == 0u) {
                    float abs_a = fabs(a);
                    float clamped_a = (abs_a < 1e-6f) ? 1e-6f : abs_a;
                    gate_in = (a == 0.0f) ? 0.0f : ((a > 0.0f ? 1.0f : -1.0f) * sqrt(clamped_a));
                }
                float gamma = ple_sigmoid(gate_in);
                sm_out[0] = gamma;
                sm_out[1] = rsqrt(gamma * gamma * mean_v2 + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gamma = sm_out[0];
        float inv_vc = sm_out[1];
        for (uint i = tid; i < p.H; i += 256u) {
            uint ch = s * p.H + i;
            float vs = gamma * v_base[vbase + ulong(i)];
            float uc = vs * inv_vc * (nc_w[woff + ulong(i)] + uo);
            device const float *cw = conv_w + ulong(ch) * ulong(p.conv_k);
            float cacc = uc * cw[p.conv_k - 1u];
            if (hist_len > 0u) {
                device float *cst = conv_st + (slot_ch_base + ulong(ch)) * ulong(hist_len);
                for (uint k = 0u; k + 1u < p.conv_k; ++k) {
                    uint tap = k * p.dilation;
                    cacc = fma(cst[tap], cw[k], cacc);
                }
                for (uint hidx = 0u; hidx + 1u < hist_len; ++hidx) {
                    cst[hidx] = cst[hidx + 1u];
                }
                cst[hist_len - 1u] = uc;
            }
            hc[hbase + ulong(i)] += vs + ple_silu(cacc);
        }
        if (m + 1u < m_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* ============================================================================
 * Kernel 5: Hy4.1 Engram Per-Head RMSNorm (`[M, 16, 96]` -> `[M, 1536]`)
 *   Grid = [n_heads, M, 1], Threads = [32, 1, 1], TG SRAM = 0 B (GOLD, 0 BC!)
 * ============================================================================ */
struct Hy41EngramHeadNormP {
    uint M;
    uint n_heads;
    uint head_dim;
    float eps;
};

kernel void be_m_hy41_engram_headnorm(
    device const float *e_raw [[buffer(0)]],
    device const float *head_norms [[buffer(1)]],
    device float *e_norm [[buffer(2)]],
    constant Hy41EngramHeadNormP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || h >= p.n_heads) return;

    ulong base = (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    ulong woff = ulong(h) * ulong(p.head_dim);
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = e_raw[base + ulong(d)];
        ss = fma(v, v, ss);
    }
    float inv_rms = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
    for (uint d = lane; d < p.head_dim; d += 32u) {
        e_norm[base + ulong(d)] = e_raw[base + ulong(d)] * inv_rms * head_norms[woff + ulong(d)];
    }
}

/* ============================================================================
 * Kernel 6: Hy4.1 Engram 4-Stream Signed-Sqrt Cosine Gate + Residual Add
 *   mv = RMSNorm(val, eps) * pre_gamma
 *   For each stream c in 0..3:
 *     d = dot(RMSNorm(keys[c], norm_key[c]), RMSNorm(hc[c], norm_query[c])) / sqrt(H)
 *     g = sigmoid(copysign(sqrt(max(|d|, 1e-6)), d))
 *     hc[c] += mask[m] * (g + per_hc_scales[c]) * mv
 *   Grid = [M, 1, 1], Threads = [256, 1, 1], TG SRAM = 128 B (GOLD, 0 BC!)
 * ============================================================================ */
struct Hy41EngramGateAddP {
    uint M;
    uint H;
    uint hc_count;
    float eps;
    uint has_mask;
    int excl_id0;
    int excl_id1;
    int excl_id2;
};

kernel void be_m_hy41_engram_gate_add_4stream(
    device float *hc [[buffer(0)]],              /* [M, hc_count, H] in-place */
    device const float *keys [[buffer(1)]],      /* [hc_count, M, H] (contiguous per-stream enc_lin output!) */
    device const float *val [[buffer(2)]],       /* [M, H] */
    device const float *norm_key [[buffer(3)]],  /* [hc_count, H] */
    device const float *norm_query [[buffer(4)]],/* [hc_count, H] */
    device const float *pre_gamma [[buffer(5)]], /* [H] */
    device const float *per_hc_sc [[buffer(6)]], /* [hc_count, H] */
    device const uint8_t *mask [[buffer(7)]],    /* [M] uint8 mask (has_mask==1) or int32 tokens (has_mask==2) */
    constant Hy41EngramGateAddP &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    if (p.has_mask == 1u && mask[m] == 0u) return;
    if (p.has_mask == 2u) {
        int raw_t = ((device const int *)mask)[m];
        if (raw_t == p.excl_id0 || raw_t == p.excl_id1 || raw_t == p.excl_id2) return;
    }

    threadgroup float sm_a[8];
    threadgroup float sm_b[8];
    threadgroup float sm_c[8];
    threadgroup float sm_out[4]; /* 112 B total TG SRAM -> GOLD! */

    ulong vbase = ulong(m) * ulong(p.H);
    const bool use_vec4 = ((p.H & 3u) == 0u);
    const uint h4 = p.H >> 2u;
    float sv = 0.0f;
    if (use_vec4) {
        device const float4 *val4 = (device const float4 *)(val + vbase);
        for (uint i4 = tid; i4 < h4; i4 += 256u) {
            float4 xv = val4[i4];
            sv += dot(xv, xv);
        }
    } else {
        for (uint i = tid; i < p.H; i += 256u) {
            float x = val[vbase + ulong(i)];
            sv = fma(x, x, sv);
        }
    }
    sv = simd_sum(sv);
    if (lane == 0u) sm_a[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = simd_sum((lane < 8u) ? sm_a[lane] : 0.0f);
        if (lane == 0u) sm_out[0] = rsqrt(tv / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_v = sm_out[0];
    float inv_sqrt_h = rsqrt(float(p.H));

    for (uint s = 0u; s < p.hc_count; ++s) {
        ulong hbase = (ulong(m) * ulong(p.hc_count) + ulong(s)) * ulong(p.H);
        ulong kbase = (ulong(s) * ulong(p.M) + ulong(m)) * ulong(p.H);
        ulong woff = ulong(s) * ulong(p.H);

        float sk = 0.0f, sq = 0.0f;
        if (use_vec4) {
            device const float4 *k4 = (device const float4 *)(keys + kbase);
            device const float4 *q4 = (device const float4 *)(hc + hbase);
            for (uint i4 = tid; i4 < h4; i4 += 256u) {
                float4 kv = k4[i4];
                float4 qv = q4[i4];
                sk += dot(kv, kv);
                sq += dot(qv, qv);
            }
        } else {
            for (uint i = tid; i < p.H; i += 256u) {
                float kv = keys[kbase + ulong(i)];
                float qv = hc[hbase + ulong(i)];
                sk = fma(kv, kv, sk);
                sq = fma(qv, qv, sq);
            }
        }
        sk = simd_sum(sk);
        sq = simd_sum(sq);
        if (lane == 0u) {
            sm_a[sg] = sk;
            sm_b[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tk = simd_sum((lane < 8u) ? sm_a[lane] : 0.0f);
            float tq = simd_sum((lane < 8u) ? sm_b[lane] : 0.0f);
            if (lane == 0u) {
                sm_out[1] = rsqrt(tk / float(p.H) + p.eps);
                sm_out[2] = rsqrt(tq / float(p.H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_k = sm_out[1];
        float inv_q = sm_out[2];
        float dp = 0.0f;
        if (use_vec4) {
            device const float4 *k4  = (device const float4 *)(keys + kbase);
            device const float4 *q4  = (device const float4 *)(hc + hbase);
            device const float4 *nk4 = (device const float4 *)(norm_key + woff);
            device const float4 *nq4 = (device const float4 *)(norm_query + woff);
            float inv_kq = inv_k * inv_q;
            for (uint i4 = tid; i4 < h4; i4 += 256u) {
                float4 kn = k4[i4] * nk4[i4];
                float4 qn = q4[i4] * nq4[i4];
                dp += dot(kn, qn);
            }
            dp *= inv_kq;
        } else {
            for (uint i = tid; i < p.H; i += 256u) {
                float kn = keys[kbase + ulong(i)] * inv_k * norm_key[woff + ulong(i)];
                float qn = hc[hbase + ulong(i)] * inv_q * norm_query[woff + ulong(i)];
                dp = fma(kn, qn, dp);
            }
        }
        dp = simd_sum(dp);
        if (lane == 0u) sm_c[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float td = simd_sum((lane < 8u) ? sm_c[lane] : 0.0f);
            if (lane == 0u) {
                float a = td * inv_sqrt_h;
                float abs_a = fabs(a);
                float sq_a = sqrt((abs_a < 1e-6f) ? 1e-6f : abs_a);
                float signed_a = (a < 0.0f) ? -sq_a : sq_a;
                sm_out[3] = ple_sigmoid(signed_a);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gate = sm_out[3];
        if (use_vec4) {
            device float4       *h4p = (device float4 *)(hc + hbase);
            device const float4 *v4p = (device const float4 *)(val + vbase);
            device const float4 *pg4 = (device const float4 *)pre_gamma;
            device const float4 *sc4 = (device const float4 *)(per_hc_sc + woff);
            float4 v_inv = float4(inv_v);
            float4 v_gate = float4(gate);
            for (uint i4 = tid; i4 < h4; i4 += 256u) {
                float4 mv = v4p[i4] * v_inv * pg4[i4];
                float4 sc = v_gate + sc4[i4];
                h4p[i4] = fma(sc, mv, h4p[i4]);
            }
        } else {
            for (uint i = tid; i < p.H; i += 256u) {
                float mv = val[vbase + ulong(i)] * inv_v * pre_gamma[i];
                float sc = gate + per_hc_sc[woff + ulong(i)];
                hc[hbase + ulong(i)] = fma(sc, mv, hc[hbase + ulong(i)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Kernel 7: Fused Hy4.1 Engram HeadRMSNorm + [V, K0..K3] Decode GEMV (M <= 4)
 *   Eliminates `e_norm` DRAM round-trip and merges 5 projections [V, K0..K3] into 1!
 *   Grid = [ceil(N_tot / 4), M, 1], Threads = [128, 1, 1] (4 SGs = 4 output rows/TG)
 *   TG SRAM = 128 B (0 BC), Private Alloca = 0 B, Occupancy = GOLD (Apple7-10)
 * ============================================================================ */
struct Hy41EngramFusedVkP {
    uint  M;
    uint  H;
    uint  hc_count;
    uint  n_heads;
    uint  head_dim;
    uint  w_dt; /* 0=F32, 1=BF16, 2=FP16 */
    float eps;
    uint  pad0;
};

kernel void be_m_hy41_engram_headnorm_vk_gemv(
    device const float   *e_raw      [[buffer(0)]], /* [M, K] where K = n_heads * head_dim */
    device const float   *head_norms [[buffer(1)]], /* [K] */
    device const uint8_t *w_vk       [[buffer(2)]], /* [(1 + hc_count) * H, K] in F32/BF16/FP16 */
    device float         *out_val    [[buffer(3)]], /* [M, H] */
    device float         *out_keys   [[buffer(4)]], /* [hc_count, M, H] */
    constant Hy41EngramFusedVkP &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m = tgid.y;
    const uint n_tot = (1u + p.hc_count) * p.H;
    const uint row = tgid.x * 4u + sg;
    if (m >= p.M) return;

    const uint K = p.n_heads * p.head_dim;
    const ulong ebase = ulong(m) * ulong(K);

    threadgroup float s_inv_rms[32]; /* 128 B GOLD, 0 BC */
    const uint nh = min(p.n_heads, 32u);
    for (uint h = sg; h < nh; h += 4u) {
        ulong hb = ebase + ulong(h) * ulong(p.head_dim);
        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = e_raw[hb + ulong(d)];
            ss = fma(v, v, ss);
        }
        float inv = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
        if (lane == 0u) s_inv_rms[h] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= n_tot) return;

    const ulong wbase = ulong(row) * ulong(K);
    float acc = 0.0f;
    for (uint h = 0u; h < nh; ++h) {
        float inv = s_inv_rms[h];
        uint k_off = h * p.head_dim;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            uint k = k_off + d;
            float xn = e_raw[ebase + ulong(k)] * inv * head_norms[k];
            float wv = ple_rd_elem(w_vk, p.w_dt, wbase + ulong(k));
            acc = fma(xn, wv, acc);
        }
    }
    float out_v = simd_sum(acc);
    if (lane == 0u) {
        if (row < p.H) {
            out_val[ulong(m) * ulong(p.H) + ulong(row)] = out_v;
        } else {
            uint rem = row - p.H;
            uint s = rem / p.H;
            uint c = rem - s * p.H;
            out_keys[(ulong(s) * ulong(p.M) + ulong(m)) * ulong(p.H) + ulong(c)] = out_v;
        }
    }
}

/* ============================================================================
 * Kernel 8: Fused Hy4.1 Engram HeadRMSNorm + [V, K0..K3] Prefill GEMM (Metal 3.2)
 *   BM = 16, BN = 64, BK = 32, 4 SGs = 128 threads (each SG owns 16x16 output).
 *   Grid = [ceil(N_tot / 64), ceil(M / 16), 1], Threads = [128, 1, 1]
 *   TG SRAM: Xs[16*32] (1 KiB) + Ws[64*32] (4 KiB) + s_inv[16*32] (2 KiB) = 7.00 KiB GOLD!
 *   0 B Private Alloca, 0 Bank Conflicts, Reuses Ws (4 KiB) for 16x64 float epilogue!
 * ============================================================================ */
kernel void be_m_hy41_engram_headnorm_vk_m3(
    device const float   *e_raw      [[buffer(0)]],
    device const float   *head_norms [[buffer(1)]],
    device const uint8_t *w_vk       [[buffer(2)]],
    device float         *out_val    [[buffer(3)]],
    device float         *out_keys   [[buffer(4)]],
    constant Hy41EngramFusedVkP &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 16u;
    const uint n_tot = (1u + p.hc_count) * p.H;
    if (n0 >= n_tot || m0 >= p.M) return;

    const uint K = p.n_heads * p.head_dim;
    const uint nh = min(p.n_heads, 32u);

    alignas(16) threadgroup half  Xs[16 * 32];
    alignas(16) threadgroup half  Ws[64 * 32];
    alignas(16) threadgroup float s_inv[16 * 32]; /* 7,168 B = 7.00 KiB GOLD! */

    /* Precompute per-(row, head) inv_rms across 16 rows x nh heads using all 4 SGs */
    const uint m_valid = min(16u, p.M - m0);
    const uint n_pairs = m_valid * nh;
    for (uint idx = sg; idx < n_pairs; idx += 4u) {
        uint lr = idx / nh;
        uint h  = idx - lr * nh;
        ulong hb = ulong(m0 + lr) * ulong(K) + ulong(h) * ulong(p.head_dim);
        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = e_raw[hb + ulong(d)];
            ss = fma(v, v, ss);
        }
        float inv = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
        if (lane == 0u) s_inv[lr * 32u + h] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_n = sg * 16u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        /* Load 16x32 HeadRMSNorm-fused X into Xs */
        uint kp = tid & 15u;
        uint r0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint lr = r0 + pass * 8u;
            uint gk0 = k0 + kp * 2u;
            half2 xh = half2(0.0h);
            if (lr < m_valid) {
                ulong row_off = ulong(m0 + lr) * ulong(K);
                float v0 = 0.0f, v1 = 0.0f;
                if (gk0 < K) {
                    uint h0 = gk0 / p.head_dim;
                    v0 = e_raw[row_off + ulong(gk0)] * s_inv[lr * 32u + h0] * head_norms[gk0];
                }
                if (gk0 + 1u < K) {
                    uint h1 = (gk0 + 1u) / p.head_dim;
                    v1 = e_raw[row_off + ulong(gk0 + 1u)] * s_inv[lr * 32u + h1] * head_norms[gk0 + 1u];
                }
                xh = half2(half(v0), half(v1));
            }
            *(threadgroup half2 *)(Xs + lr * 32u + kp * 2u) = xh;
        }

        /* Load 64x32 weights from w_vk into Ws */
        uint wp = tid & 15u;
        uint nr0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint nr = nr0 + pass * 8u;
            uint gn = n0 + nr;
            uint gk0 = k0 + wp * 2u;
            half2 wh = half2(0.0h);
            if (gn < n_tot) {
                ulong wb = ulong(gn) * ulong(K);
                float w0 = (gk0 < K) ? ple_rd_elem(w_vk, p.w_dt, wb + ulong(gk0)) : 0.0f;
                float w1 = (gk0 + 1u < K) ? ple_rd_elem(w_vk, p.w_dt, wb + ulong(gk0 + 1u)) : 0.0f;
                wh = half2(half(w0), half(w1));
            }
            *(threadgroup half2 *)(Ws + nr * 32u + wp * 2u) = wh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, Xs + 0u * 32u + ks, 32);
            simdgroup_load(a1, Xs + 8u * 32u + ks, 32);
            simdgroup_load(b0, Ws + (sg_n + 0u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_load(b1, Ws + (sg_n + 8u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Reuse Ws (4,096 B = 16x64 floats) for coalesced [V, K0..K3] split epilogue */
    threadgroup float *Est = (threadgroup float *)Ws;
    simdgroup_store(c00, Est + 0u * 64u + sg_n + 0u, 64);
    simdgroup_store(c01, Est + 0u * 64u + sg_n + 8u, 64);
    simdgroup_store(c10, Est + 8u * 64u + sg_n + 0u, 64);
    simdgroup_store(c11, Est + 8u * 64u + sg_n + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col0 = tid & 31u;
    uint r0 = tid >> 5u;
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint lr = r0 + pass * 4u;
        if (lr < m_valid) {
            uint gm = m0 + lr;
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 2u; ++ch) {
                uint col = col0 + ch * 32u;
                uint gn = n0 + col;
                if (gn < n_tot) {
                    float v = Est[lr * 64u + col];
                    if (gn < p.H) {
                        out_val[ulong(gm) * ulong(p.H) + ulong(gn)] = v;
                    } else {
                        uint rem = gn - p.H;
                        uint s = rem / p.H;
                        uint c = rem - s * p.H;
                        out_keys[(ulong(s) * ulong(p.M) + ulong(gm)) * ulong(p.H) + ulong(c)] = v;
                    }
                }
            }
        }
    }
}
)MSL";

/* ============================================================================
 * Zero-Copy 3-Slot Metal UMA Staging Ring (`BeMetalPleUmaRing`)
 *   Binds 3 `MTLResourceStorageModeShared` buffers directly into `BeEngramStageRing`
 *   so `BeFastEngramReader` & `BeEngramAsyncPrefetcher` land SSD bytes directly in
 *   GPU-visible unified memory with automatic Metal `addCompletedHandler:` fences!
 * ============================================================================ */

class BeMetalPleUmaRing {
public:
    BeMetalPleUmaRing() = default;
    ~BeMetalPleUmaRing() { destroy(); }

    BeMetalPleUmaRing(const BeMetalPleUmaRing&) = delete;
    BeMetalPleUmaRing& operator=(const BeMetalPleUmaRing&) = delete;

    int init(id<MTLDevice> dev, size_t bytes_per_slot) {
        return init_slots(dev, bytes_per_slot, BeEngramStageRing::kNumSlots);
    }

    /*
     * Double-buffered UMA ring for cross-chunk Engram read-ahead (`engram_raw[2][layers_per_bank]`).
     * For Hy4.1 (4 Engram layers), allocates 8 zero-copy shared MTLBuffers (2 banks x 4 layers)
     * so chunk N+1 can read ahead into the inactive bank while the GPU executes chunk N.
     */
    int init_double_buffered(id<MTLDevice> dev, size_t bytes_per_slot, uint32_t layers_per_bank = 4u) {
        const uint32_t want = std::min<uint32_t>(
            BeEngramStageRing::kMaxSlots,
            std::max<uint32_t>(BeEngramStageRing::kNumSlots, layers_per_bank * 2u));
        return init_slots(dev, bytes_per_slot, want);
    }

    int init_slots(id<MTLDevice> dev, size_t bytes_per_slot, uint32_t num_slots) {
        destroy();
        if (!dev || bytes_per_slot == 0u) return -EINVAL;
        const uint32_t n = std::min<uint32_t>(
            BeEngramStageRing::kMaxSlots,
            std::max<uint32_t>(1u, num_slots));
        const size_t aligned = (bytes_per_slot + 4095u) & ~size_t(4095u);
        uint8_t* ptrs[BeEngramStageRing::kMaxSlots] = {};
        for (uint32_t i = 0u; i < n; ++i) {
            slot_bufs_[i] = [dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
            if (!slot_bufs_[i]) {
                destroy();
                return -ENOMEM;
            }
            memset([slot_bufs_[i] contents], 0, aligned);
            ptrs[i] = static_cast<uint8_t*>([slot_bufs_[i] contents]);
        }
        num_slots_ = n;
        int rc = ring_.init_slots(aligned, n, ptrs);
        if (rc != 0) {
            destroy();
            return rc;
        }
        return 0;
    }

    void destroy() {
        ring_.destroy();
        for (uint32_t i = 0u; i < BeEngramStageRing::kMaxSlots; ++i) {
            slot_bufs_[i] = nil;
        }
        num_slots_ = 0u;
    }

    /*
     * Early command-buffer submission helper: commits work encoded BEFORE an Engram layer
     * BEFORE awaiting SSD pread completion, returning a fresh command buffer for post-wait
     * encoding so GPU execution overlaps 100% with Engram NVMe I/O!
     */
    static id<MTLCommandBuffer> commit_pre_engram_cb(
        id<MTLCommandBuffer> pre_cb,
        id<MTLCommandQueue> queue)
    {
        if (pre_cb) {
            [pre_cb commit];
        }
        return queue ? [queue commandBuffer] : nil;
    }

    /*
     * Bind a slot to an in-flight Metal command buffer so `BeEngramStageRing::is_idle()`
     * blocks slot reuse until the GPU finishes reading it, then drops the caller's CPU ref.
     */
    uint64_t bind_gpu_fence(id<MTLCommandBuffer> cb, uint32_t slot_idx) {
        const uint64_t fence_val = next_fence_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        ring_.attach_gpu_fence(slot_idx, fence_val);
        BeEngramStageRing* rptr = &ring_;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull) {
            rptr->release_slot(slot_idx, fence_val);
        }];
        /* Release CPU acquisition reference; GPU fence holds refcount until completion handler runs. */
        ring_.release_slot(slot_idx, 0ULL);
        return fence_val;
    }

    id<MTLBuffer> slot_buffer(uint32_t slot_idx) const {
        return (slot_idx < num_slots_) ? slot_bufs_[slot_idx] : nil;
    }

    uint32_t num_slots() const { return num_slots_; }

    BeEngramStageRing& ring() { return ring_; }
    const BeEngramStageRing& ring() const { return ring_; }

private:
    id<MTLBuffer> slot_bufs_[BeEngramStageRing::kMaxSlots] = {};
    uint32_t num_slots_ = 0u;
    BeEngramStageRing ring_;
    std::atomic<uint64_t> next_fence_{0ULL};
};

/* ============================================================================
 * C++ / Obj-C++ Metal 4.0 + Metal 3.2 Dispatcher (`BeMetalPleEngram`)
 * ============================================================================ */

class BeMetalPleEngram {
public:
    id<MTLComputePipelineState> p_vram_hash_gather_m = nil;
    id<MTLComputePipelineState> p_engram_vram_gather_m = nil;
    id<MTLComputePipelineState> p_ssd_dequant_scatter = nil;
    id<MTLComputePipelineState> p_gate_conv_inject = nil;
    id<MTLComputePipelineState> p_hy41_headnorm = nil;
    id<MTLComputePipelineState> p_hy41_gate_add = nil;
    id<MTLComputePipelineState> p_hy41_fused_vk_gemv = nil;
    id<MTLComputePipelineState> p_hy41_fused_vk_m3 = nil;
    id<MTLBuffer> b_dummy = nil;
    bool using_metal4 = false;
    bool ready = false;

    template <typename AotCacheT = void>
    bool init_pipelines(id<MTLDevice> dev, AotCacheT* aot_cache = nullptr) {
        if (!dev) return false;
        b_dummy = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        if (!b_dummy) return false;
        memset([b_dummy contents], 0, 64u);

        /* `ple_engram` is a universal Metal 3.2 GOLD unit (hits `ple_engram_base.metallib` AOT on M1-M5!). */
        const bool want_m4 = false;
        id<MTLLibrary> lib = nil;
        NSError* aot_err = nil;
        if constexpr (!std::is_same_v<AotCacheT, void>) {
            if (aot_cache) {
                lib = aot_cache->load_library("ple_engram", kMetalPleEngramMSL, want_m4, true, true, nullptr, &aot_err);
                if (lib) using_metal4 = want_m4;
            }
        }
        if (!lib) {
            lib = compile_library(dev, false);
            using_metal4 = false;
        }
        if (!lib) return false;

        auto mk = [&](const char* fn_name) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_same_v<AotCacheT, void>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> cached = aot_cache->get_pso("ple_engram", lib, fn_name, using_metal4);
                    if (cached) return cached;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (!fn) return nil;
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso && err) {
                fprintf(stderr, "[BeMetalPleEngram] PSO build failed for %s: %s\n",
                        fn_name, [[err localizedDescription] UTF8String]);
            }
            return pso;
        };

        p_vram_hash_gather_m   = mk("be_m_ple_vram_hash_gather_m");
        p_engram_vram_gather_m = mk("be_m_engram_vram_gather_m");
        p_ssd_dequant_scatter  = mk("be_m_ple_ssd_dequant_scatter");
        p_gate_conv_inject     = mk("be_m_ple_engram_gate_conv_inject");
        p_hy41_headnorm        = mk("be_m_hy41_engram_headnorm");
        p_hy41_gate_add        = mk("be_m_hy41_engram_gate_add_4stream");
        p_hy41_fused_vk_gemv   = mk("be_m_hy41_engram_headnorm_vk_gemv");
        p_hy41_fused_vk_m3     = mk("be_m_hy41_engram_headnorm_vk_m3");

        ready = (p_vram_hash_gather_m != nil &&
                 p_engram_vram_gather_m != nil &&
                 p_ssd_dequant_scatter != nil &&
                 p_gate_conv_inject != nil &&
                 p_hy41_headnorm != nil &&
                 p_hy41_gate_add != nil &&
                 p_hy41_fused_vk_gemv != nil &&
                 p_hy41_fused_vk_m3 != nil);
        return ready;
    }

    /*
     * Encode 1-dispatch GPU-Direct VRAM Hash + Gather + Dequant (`M = 1..2048` + SpecDec Tree + Batch).
     *   - `force_kernel`: 0 = auto (`be_m_engram_vram_gather_m` for `M >= 32 && n_heads <= 32`,
     *     else `be_m_ple_vram_hash_gather_m`), 1 = force per-(m,h), 2 = force token-coalesced.
     */
    void enc_vram_hash_gather(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_tokens,
        id<MTLBuffer> b_tree_parent,
        id<MTLBuffer> b_slot_ids,
        id<MTLBuffer> b_slot_hist4,
        id<MTLBuffer> b_keep_mask,
        id<MTLBuffer> b_vocab_lut,
        id<MTLBuffer> b_mults,
        id<MTLBuffer> b_sizes,
        id<MTLBuffer> b_offsets,
        id<MTLBuffer> b_shard_rows,
        id<MTLBuffer> b_shard_table,
        id<MTLBuffer> b_out_emb,
        const BePleVramHashGatherParams& params,
        const std::vector<__unsafe_unretained id<MTLResource>>* resident_shard_bufs = nullptr,
        uint32_t force_kernel = 0u
    ) const {
        if (!ready || !enc || params.M == 0u || params.n_heads_tot == 0u) return;

        if (resident_shard_bufs && !resident_shard_bufs->empty()) {
            [enc useResources:resident_shard_bufs->data()
                        count:resident_shard_bufs->size()
                        usage:MTLResourceUsageRead];
        }

        const bool use_coalesced =
            (force_kernel == 2u) ||
            (force_kernel == 0u && params.M >= 32u && params.n_heads_tot <= 32u && params.family_mode != BE_PLE_FAMILY_GEMMA4_PLE);

        [enc setComputePipelineState:(use_coalesced ? p_engram_vram_gather_m : p_vram_hash_gather_m)];
        [enc setBuffer:(b_tokens      ? b_tokens      : b_dummy) offset:0 atIndex:0];
        [enc setBuffer:(b_tree_parent ? b_tree_parent : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:(b_slot_ids    ? b_slot_ids    : b_dummy) offset:0 atIndex:2];
        [enc setBuffer:(b_slot_hist4  ? b_slot_hist4  : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:(b_keep_mask   ? b_keep_mask   : b_dummy) offset:0 atIndex:4];
        [enc setBuffer:(b_vocab_lut   ? b_vocab_lut   : b_dummy) offset:0 atIndex:5];
        [enc setBuffer:(b_mults       ? b_mults       : b_dummy) offset:0 atIndex:6];
        [enc setBuffer:(b_sizes       ? b_sizes       : b_dummy) offset:0 atIndex:7];
        [enc setBuffer:(b_offsets     ? b_offsets     : b_dummy) offset:0 atIndex:8];
        [enc setBuffer:(b_shard_rows  ? b_shard_rows  : b_dummy) offset:0 atIndex:9];
        [enc setBuffer:(b_shard_table ? b_shard_table : b_dummy) offset:0 atIndex:10];
        [enc setBuffer:b_out_emb offset:0 atIndex:11];
        [enc setBytes:&params length:sizeof(params) atIndex:12];

        if (use_coalesced) {
            [enc dispatchThreadgroups:MTLSizeMake(params.M, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            const NSUInteger tpg = (params.head_dim <= 64u) ? 64u : ((params.head_dim <= 128u) ? 128u : 256u);
            [enc dispatchThreadgroups:MTLSizeMake(params.n_heads_tot, params.M, 1u)
                threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
        }
    }

    /*
     * Encode GPU-side SSD staged raw-row dequant + scatter from UMA staging buffer(s) straight
     * into `b_out_emb` (`[M, ple_dim]` FP32).
     */
    void enc_ssd_dequant_scatter(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_raw_w,
        NSUInteger off_w,
        id<MTLBuffer> b_raw_s,
        NSUInteger off_s,
        id<MTLBuffer> b_raw_b,
        NSUInteger off_b,
        id<MTLBuffer> b_compact_ids,
        NSUInteger off_ids,
        id<MTLBuffer> b_out_emb,
        const BePleSsdStageParams& params
    ) const {
        if (!ready || !enc || params.M == 0u || params.n_heads_tot == 0u) return;

        [enc setComputePipelineState:p_ssd_dequant_scatter];
        [enc setBuffer:(b_raw_w       ? b_raw_w       : b_dummy) offset:(b_raw_w ? off_w : 0u) atIndex:0];
        [enc setBuffer:(b_raw_s       ? b_raw_s       : b_dummy) offset:(b_raw_s ? off_s : 0u) atIndex:1];
        [enc setBuffer:(b_raw_b       ? b_raw_b       : b_dummy) offset:(b_raw_b ? off_b : 0u) atIndex:2];
        [enc setBuffer:(b_compact_ids ? b_compact_ids : b_dummy) offset:(b_compact_ids ? off_ids : 0u) atIndex:3];
        [enc setBuffer:b_out_emb offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];

        [enc dispatchThreadgroups:MTLSizeMake(params.M, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    /* Convenience overload dispatching directly from an active `BeMetalPleUmaRing` slot! */
    void enc_ssd_dequant_scatter_from_ring(
        id<MTLComputeCommandEncoder> enc,
        const BeMetalPleUmaRing& uma_ring,
        uint32_t slot_idx,
        id<MTLBuffer> b_out_emb,
        const BePleSsdStageParams& params
    ) const {
        id<MTLBuffer> sbuf = uma_ring.slot_buffer(slot_idx);
        const BeEngramStageRing::Slot& s = uma_ring.ring().slot(slot_idx);
        BePleSsdStageParams p = params;
        if (p.n_unique == 0u) p.n_unique = s.unique_rows;
        enc_ssd_dequant_scatter(
            enc,
            sbuf, s.comp_offset[0],
            (p.is_affine || p.row_scale) ? sbuf : nil, (p.is_affine || p.row_scale) ? s.comp_offset[1] : 0u,
            p.is_affine ? sbuf : nil, p.is_affine ? s.comp_offset[2] : 0u,
            sbuf, s.comp_offset[3],
            b_out_emb, p);
    }

    /*
     * Encode Fused PLE/Engram Key/Value RMSNorm Gating + Depthwise `conv_k=4` State Update + Inject.
     */
    void enc_gate_conv_inject(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_hc,
        id<MTLBuffer> b_k_raw,
        id<MTLBuffer> b_v_base,
        id<MTLBuffer> b_nk_w,
        id<MTLBuffer> b_nq_w,
        id<MTLBuffer> b_nc_w,
        id<MTLBuffer> b_conv_w,
        id<MTLBuffer> b_conv_st,
        id<MTLBuffer> b_slot_ids,
        const BePleGateConvInjectParams& params
    ) const {
        if (!ready || !enc || params.M == 0u || params.hc_count == 0u || params.H == 0u) return;

        [enc setComputePipelineState:p_gate_conv_inject];
        [enc setBuffer:b_hc      offset:0 atIndex:0];
        [enc setBuffer:b_k_raw   offset:0 atIndex:1];
        [enc setBuffer:b_v_base  offset:0 atIndex:2];
        [enc setBuffer:b_nk_w    offset:0 atIndex:3];
        [enc setBuffer:b_nq_w    offset:0 atIndex:4];
        [enc setBuffer:b_nc_w    offset:0 atIndex:5];
        [enc setBuffer:b_conv_w  offset:0 atIndex:6];
        [enc setBuffer:b_conv_st offset:0 atIndex:7];
        [enc setBuffer:(b_slot_ids ? b_slot_ids : b_dummy) offset:0 atIndex:8];
        [enc setBytes:&params length:sizeof(params) atIndex:9];

        const NSUInteger grid_y = (params.exec_mode != 0u) ? params.M : 1u;
        [enc dispatchThreadgroups:MTLSizeMake(params.hc_count, grid_y, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void enc_hy41_headnorm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_e_raw,
        id<MTLBuffer> b_head_norms,
        id<MTLBuffer> b_e_norm,
        const BeHy41EngramHeadNormParams& params
    ) const {
        if (!ready || !enc || !p_hy41_headnorm || params.M == 0u || params.n_heads == 0u) return;
        [enc setComputePipelineState:p_hy41_headnorm];
        [enc setBuffer:b_e_raw offset:0 atIndex:0];
        [enc setBuffer:b_head_norms offset:0 atIndex:1];
        [enc setBuffer:b_e_norm offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(params.n_heads, params.M, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    void enc_hy41_gate_add_4stream(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_hc,
        id<MTLBuffer> b_keys,
        id<MTLBuffer> b_val,
        id<MTLBuffer> b_norm_key,
        id<MTLBuffer> b_norm_query,
        id<MTLBuffer> b_pre_gamma,
        id<MTLBuffer> b_per_hc_scales,
        id<MTLBuffer> b_mask,
        const BeHy41EngramGateAddParams& params,
        NSUInteger mask_off = 0u
    ) const {
        if (!ready || !enc || !p_hy41_gate_add || params.M == 0u || params.H == 0u) return;
        [enc setComputePipelineState:p_hy41_gate_add];
        [enc setBuffer:b_hc offset:0 atIndex:0];
        [enc setBuffer:b_keys offset:0 atIndex:1];
        [enc setBuffer:b_val offset:0 atIndex:2];
        [enc setBuffer:b_norm_key offset:0 atIndex:3];
        [enc setBuffer:b_norm_query offset:0 atIndex:4];
        [enc setBuffer:b_pre_gamma offset:0 atIndex:5];
        [enc setBuffer:b_per_hc_scales offset:0 atIndex:6];
        [enc setBuffer:(b_mask ? b_mask : b_dummy) offset:(b_mask ? mask_off : 0u) atIndex:7];
        [enc setBytes:&params length:sizeof(params) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(params.M, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    /*
     * Encode Fused Hy4.1 Engram HeadRMSNorm + [V, K0..K3] Projection.
     *   - Automatically routes M <= 4 to decode GEMV and M > 4 to Metal 3.2 simdgroup GEMM
     *     (or optional M5 NAX `p_nax_override` when passed for large M >= 16!).
     */
    void enc_hy41_fused_vk(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_e_raw,
        id<MTLBuffer> b_head_norms,
        id<MTLBuffer> b_w_vk,
        id<MTLBuffer> b_out_val,
        id<MTLBuffer> b_out_keys,
        const BeHy41EngramFusedVkParams& params,
        id<MTLComputePipelineState> p_nax_override = nil
    ) const {
        if (!ready || !enc || params.M == 0u || params.H == 0u || params.n_heads == 0u) return;
        const uint32_t n_tot = (1u + params.hc_count) * params.H;
        if (params.M <= 4u && p_hy41_fused_vk_gemv) {
            [enc setComputePipelineState:p_hy41_fused_vk_gemv];
            [enc setBuffer:b_e_raw offset:0 atIndex:0];
            [enc setBuffer:b_head_norms offset:0 atIndex:1];
            [enc setBuffer:b_w_vk offset:0 atIndex:2];
            [enc setBuffer:b_out_val offset:0 atIndex:3];
            [enc setBuffer:b_out_keys offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_tot + 3u) / 4u, params.M, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (p_nax_override && params.M >= 16u && params.n_heads <= 16u) {
            [enc setComputePipelineState:p_nax_override];
            [enc setBuffer:b_e_raw offset:0 atIndex:0];
            [enc setBuffer:b_head_norms offset:0 atIndex:1];
            [enc setBuffer:b_w_vk offset:0 atIndex:2];
            [enc setBuffer:b_out_val offset:0 atIndex:3];
            [enc setBuffer:b_out_keys offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_tot + 63u) / 64u, (params.M + 63u) / 64u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (p_hy41_fused_vk_m3) {
            [enc setComputePipelineState:p_hy41_fused_vk_m3];
            [enc setBuffer:b_e_raw offset:0 atIndex:0];
            [enc setBuffer:b_head_norms offset:0 atIndex:1];
            [enc setBuffer:b_w_vk offset:0 atIndex:2];
            [enc setBuffer:b_out_val offset:0 atIndex:3];
            [enc setBuffer:b_out_keys offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_tot + 63u) / 64u, (params.M + 15u) / 16u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    }

private:
    static id<MTLLibrary> compile_library(id<MTLDevice> dev, bool use_metal4) {
        MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_26_0) || defined(MTL_LANGUAGE_VERSION_4_0)
        if (use_metal4) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_0;
            } else if (@available(macOS 15.0, iOS 18.0, *)) {
                opts.languageVersion = MTLLanguageVersion3_2;
            } else {
                opts.languageVersion = MTLLanguageVersion3_1;
            }
        } else if (@available(macOS 15.0, iOS 18.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
#else
        (void)use_metal4;
        if (@available(macOS 15.0, iOS 18.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
#endif
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalPleEngramMSL];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib && err) {
            fprintf(stderr, "[BeMetalPleEngram] MSL compile failed (m4=%d): %s\n",
                    use_metal4 ? 1 : 0, [[err localizedDescription] UTF8String]);
        }
        return lib;
    }
};
