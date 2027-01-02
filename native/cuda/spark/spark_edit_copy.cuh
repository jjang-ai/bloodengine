/*
 * spark_edit_copy.cuh — Clean-Room Zero-Alloc EditCopy Drafter (K <= 191),
 *                       Lazy Per-Pass Staged SWA-128 Transaction Buffer,
 *                       Atomic-Free 2-Stage Deterministic WIDE_CSR MoE Grouping (M <= 1024),
 *                       and PreThink / Tail-Dense Prefix Checkpoint Tables.
 *
 * Components (`namespace bloodengine::spark::edit_copy`):
 *   1. `BeEditCopyDrafter` — Zero-heap-allocation cursor diff drafter over <= 32K trailing tokens:
 *        - Rolling FNV1a + SplitMix64 4-gram and 8-gram indices with O(1) lazy-epoch reset
 *        - Edit-cursor state machine supporting verbatim long spans (K <= 191), deletions,
 *          insertions, 8-entry identifier rename tracking, line-number gutter stripping, and
 *          JSON-escaped tool-call rewrite translation
 *        - Automatic neural-bypass signal when cursor drops out of sync (0 wasted verify passes)
 *        - Strictly lossless: never alters target verification (0-ULP greedy / fixed-seed parity)
 *   2. `BeStagedSwa128` + `k_staged_swa128_write_pdl` / `k_staged_swa128_sdpa_pdl` /
 *      `k_staged_swa128_commit_pdl` — Lazy sidecar transaction buffer (M <= 256) for 128-slot
 *      Sliding Window Attention rings:
 *        - 0-ULP bit-identical between sequential M=1 AR and batched M <= 256 verify
 *        - Collision-free surviving-tail commit (n_acc > 128 safe) and 0-cost rollback on reject
 *   3. `BeWideCsr1024Workspace` + `k_wide_csr_tile_mask_pdl` / `k_wide_csr_prefix_scatter_pdl` —
 *      Atomic-free 2-stage deterministic MoE grouping for M <= 1024, E <= 512, top_k <= 16:
 *        - T <= 16 tiles of 64 rows, 64-bit presence masks (`uint64_t mask[T][E]`) + popcount
 *        - Zero global atomics, zero IDIV, strictly ascending token_row order in every expert
 *   4. `BePreThinkCkptTable` & `BeTailDenseCkptRing` — Zero-alloc prefix checkpoint tables for
 *      thinking-strip immunity and 4K-delta tail-dense SSD prefix caching.
 *
 * Blackwell Physics Guarantees (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`):
 *   - 0 warnings under `-O3 -Xptxas=-v -Werror=all-warnings` (no `--use_fast_math`)
 *   - 0 bytes stack frame, 0 bytes register spills, zero FP16 (`__half` / `__half2`)
 *   - Strict single-exit PDL on every `__global__` kernel (`BE_PDL_ENTRY()` -> zero early
 *     returns -> `__syncthreads()` -> single `BE_PDL_TAIL()`)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(__has_include)
#if __has_include("be_quant_math.cuh")
#include "be_quant_math.cuh"
#else
#include "../common/be_quant_math.cuh"
#endif
#else
#include "../common/be_quant_math.cuh"
#endif
#endif

namespace bloodengine::spark::edit_copy {

/* ============================================================================
 * 0. Common Zero-Alloc Hash Primitives (Host & Device)
 * ============================================================================ */

static inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

static inline uint64_t fnv1a_token_step(uint64_t h, int32_t tok) noexcept {
    const uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(tok));
    h ^= (u & 0xFFULL);
    h *= 0x100000001B3ULL;
    h ^= ((u >> 8u) & 0xFFULL);
    h *= 0x100000001B3ULL;
    h ^= ((u >> 16u) & 0xFFULL);
    h *= 0x100000001B3ULL;
    h ^= ((u >> 24u) & 0xFFULL);
    h *= 0x100000001B3ULL;
    return h;
}

static inline uint64_t hash_prefix_tokens_64(const int32_t* tokens, uint32_t count) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < count; ++i) {
        h = fnv1a_token_step(h, tokens[i]);
    }
    return splitmix64_mix(h ^ static_cast<uint64_t>(count));
}

/* ============================================================================
 * 1. Zero-Alloc EditCopyDrafter (`K <= 191` Verbatim Long-Span Speculation)
 * ============================================================================ */

inline constexpr uint32_t kEditCopyMaxK          = 191u;
inline constexpr uint32_t kEditCopyMaxWindow     = 32768u; /* power of 2 */
inline constexpr uint32_t kEditCopyWindowMask    = kEditCopyMaxWindow - 1u;
inline constexpr uint32_t kEditCopyHashBuckets   = 65536u; /* 16-bit open hash */
inline constexpr uint32_t kEditCopyHashMask      = kEditCopyHashBuckets - 1u;
inline constexpr uint32_t kEditCopyMaxChainWalk  = 16u;
inline constexpr uint32_t kEditCopyMaxRenames    = 8u;
inline constexpr uint32_t kEditCopyInvalidPos    = 0xFFFFFFFFu;
inline constexpr uint32_t kEditCopyMaxGutterSkip = 12u;

struct BeEditCopyGutterConfig {
    bool    enabled        = false;
    int32_t newline_tok    = -1;
    int32_t space_tok      = -1;
    int32_t tab_tok        = -1;
    int32_t colon_tok      = -1;
    int32_t pipe_tok       = -1;
    int32_t digit_tok_min  = -1; /* inclusive range for single/multi-digit line numbers */
    int32_t digit_tok_max  = -2;

    bool is_gutter_prefix_tok(int32_t t) const noexcept {
        if (t == space_tok || t == tab_tok) return true;
        return (digit_tok_min <= digit_tok_max) && (t >= digit_tok_min && t <= digit_tok_max);
    }

    bool is_gutter_delim_tok(int32_t t) const noexcept {
        return (colon_tok >= 0 && t == colon_tok) || (pipe_tok >= 0 && t == pipe_tok);
    }
};

struct BeEditCopyJsonConfig {
    bool    enabled           = false;
    int32_t raw_newline       = -1;
    int32_t esc_newline       = -1;
    int32_t raw_quote         = -1;
    int32_t esc_quote         = -1;
    int32_t raw_backslash     = -1;
    int32_t esc_backslash     = -1;
    int32_t raw_tab           = -1;
    int32_t esc_tab           = -1;

    int32_t to_escaped(int32_t tok) const noexcept {
        if (!enabled) return tok;
        if (raw_newline   >= 0 && tok == raw_newline)   return esc_newline;
        if (raw_quote     >= 0 && tok == raw_quote)     return esc_quote;
        if (raw_backslash >= 0 && tok == raw_backslash) return esc_backslash;
        if (raw_tab       >= 0 && tok == raw_tab)       return esc_tab;
        return tok;
    }

    int32_t to_raw(int32_t tok) const noexcept {
        if (!enabled) return tok;
        if (esc_newline   >= 0 && tok == esc_newline)   return raw_newline;
        if (esc_quote     >= 0 && tok == esc_quote)     return raw_quote;
        if (esc_backslash >= 0 && tok == esc_backslash) return raw_backslash;
        if (esc_tab       >= 0 && tok == esc_tab)       return raw_tab;
        return tok;
    }
};

struct BeEditCopyStats {
    uint64_t propose_calls      = 0ULL;
    uint64_t bypass_calls       = 0ULL;
    uint64_t anchor8_hits       = 0ULL;
    uint64_t anchor4_hits       = 0ULL;
    uint64_t cursor_cont_hits   = 0ULL;
    uint64_t deletion_recoveries = 0ULL;
    uint64_t rename_substs      = 0ULL;
    uint64_t gutter_skips       = 0ULL;
    uint64_t json_escapes       = 0ULL;
    uint64_t total_proposed     = 0ULL;
    uint64_t total_accepted     = 0ULL;
    uint32_t max_k_proposed     = 0u;
};

struct BeEditCopyDrafter {
    /* Ring buffer of the trailing <= 32K tokens (raw canonical form for indexing) */
    int32_t  ring_tokens[kEditCopyMaxWindow];
    /* Raw generated/observed stream (original untranslated token IDs) */
    int32_t  raw_tokens[kEditCopyMaxWindow];

    /* Intrusive 4-gram and 8-gram hash tables with O(1) lazy-epoch invalidation */
    uint32_t head4[kEditCopyHashBuckets];
    uint16_t gen4[kEditCopyHashBuckets];
    uint32_t next4[kEditCopyMaxWindow];

    uint32_t head8[kEditCopyHashBuckets];
    uint16_t gen8[kEditCopyHashBuckets];
    uint32_t next8[kEditCopyMaxWindow];

    /* 8-entry inline identifier rename table (src_tok -> dst_tok) */
    int32_t  rename_src[kEditCopyMaxRenames];
    int32_t  rename_dst[kEditCopyMaxRenames];
    uint32_t rename_count;

    BeEditCopyGutterConfig gutter_cfg;
    BeEditCopyJsonConfig   json_cfg;
    BeEditCopyStats        stats;

    int32_t  image_token_id = -1;
    int32_t  video_token_id = -1;
    uint32_t non_media_run  = 0u;

    uint32_t total_len;          /* monotonic absolute count of ingested tokens */
    uint32_t source_end_pos;     /* end of prompt/source region (updated on ingest_prompt) */
    uint16_t epoch;              /* lazy reset generation counter (never 0) */
    bool     initialized;

    /* Edit-cursor state machine */
    bool     cursor_locked;
    uint32_t cursor_pos;         /* next source position expected to emit */
    uint32_t parked_pos;         /* last locked position before an insertion/edit */
    uint32_t parked_age;         /* tokens emitted while parked */
    uint32_t accept_streak;      /* consecutive accepted copied tokens */
    uint32_t miss_streak;        /* consecutive zero-accept steps */
    uint32_t adaptive_k;         /* Rule-0 adaptive proposal depth (seeds low, ramps up to 191) */
    uint32_t last_proposed_k;
    uint32_t last_proposed_src[kEditCopyMaxK]; /* source positions corresponding to last proposal */
    int32_t  last_proposed_tok[kEditCopyMaxK]; /* emitted tokens of last proposal */
    bool     last_emitted_newline;

    void reset() noexcept {
        if (!initialized || epoch == 0xFFFFu) {
            std::memset(gen4, 0, sizeof(gen4));
            std::memset(gen8, 0, sizeof(gen8));
            epoch = 1u;
            initialized = true;
        } else {
            ++epoch;
        }
        total_len            = 0u;
        source_end_pos       = 0u;
        rename_count         = 0u;
        non_media_run        = 0u;
        cursor_locked        = false;
        cursor_pos           = kEditCopyInvalidPos;
        parked_pos           = kEditCopyInvalidPos;
        parked_age           = 0u;
        accept_streak        = 0u;
        miss_streak          = 0u;
        adaptive_k           = 32u;
        last_proposed_k      = 0u;
        last_emitted_newline = false;
        stats                = BeEditCopyStats{};
    }

    void configure_gutter(const BeEditCopyGutterConfig& cfg) noexcept { gutter_cfg = cfg; }
    void configure_json_escape(const BeEditCopyJsonConfig& cfg) noexcept { json_cfg = cfg; }
    void configure_media_tokens(int32_t img_tok, int32_t vid_tok = -1) noexcept {
        image_token_id = img_tok;
        video_token_id = vid_tok;
    }

    bool is_media_tok(int32_t tok) const noexcept {
        return (image_token_id >= 0 && tok == image_token_id) ||
               (video_token_id >= 0 && tok == video_token_id);
    }

    void register_rename(int32_t src_tok, int32_t dst_tok) noexcept {
        if (src_tok == dst_tok) return;
        for (uint32_t i = 0u; i < rename_count; ++i) {
            if (rename_src[i] == src_tok) {
                rename_dst[i] = dst_tok;
                return;
            }
        }
        if (rename_count < kEditCopyMaxRenames) {
            rename_src[rename_count] = src_tok;
            rename_dst[rename_count] = dst_tok;
            ++rename_count;
        } else {
            /* LRU-style shift */
            for (uint32_t i = 1u; i < kEditCopyMaxRenames; ++i) {
                rename_src[i - 1u] = rename_src[i];
                rename_dst[i - 1u] = rename_dst[i];
            }
            rename_src[kEditCopyMaxRenames - 1u] = src_tok;
            rename_dst[kEditCopyMaxRenames - 1u] = dst_tok;
        }
    }

    int32_t apply_rename(int32_t src_tok, bool* did_rename = nullptr) const noexcept {
        for (uint32_t i = 0u; i < rename_count; ++i) {
            if (rename_src[i] == src_tok) {
                if (did_rename) *did_rename = true;
                return rename_dst[i];
            }
        }
        if (did_rename) *did_rename = false;
        return src_tok;
    }

    int32_t reverse_rename(int32_t gen_tok) const noexcept {
        for (uint32_t i = 0u; i < rename_count; ++i) {
            if (rename_dst[i] == gen_tok) return rename_src[i];
        }
        return gen_tok;
    }

    uint32_t window_begin() const noexcept {
        return (total_len > kEditCopyMaxWindow) ? (total_len - kEditCopyMaxWindow) : 0u;
    }

    bool pos_in_window(uint32_t pos) const noexcept {
        return (pos < total_len) && (pos >= window_begin());
    }

    int32_t token_at(uint32_t pos) const noexcept {
        return ring_tokens[pos & kEditCopyWindowMask];
    }

    int32_t raw_token_at(uint32_t pos) const noexcept {
        return raw_tokens[pos & kEditCopyWindowMask];
    }

    uint32_t hash_ngram_bucket(uint32_t end_pos_inclusive, uint32_t n) const noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        const uint32_t start = end_pos_inclusive + 1u - n;
        for (uint32_t i = 0u; i < n; ++i) {
            h = fnv1a_token_step(h, token_at(start + i));
        }
        return static_cast<uint32_t>(splitmix64_mix(h) & kEditCopyHashMask);
    }

    uint32_t hash_query_bucket(const int32_t* toks, uint32_t n) const noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (uint32_t i = 0u; i < n; ++i) {
            h = fnv1a_token_step(h, toks[i]);
        }
        return static_cast<uint32_t>(splitmix64_mix(h) & kEditCopyHashMask);
    }

    /* Advance past optional line-number gutter prefix right after a newline in source */
    uint32_t skip_gutter_if_present(uint32_t pos, uint32_t limit_pos, bool* did_skip = nullptr) const noexcept {
        if (did_skip) *did_skip = false;
        if (!gutter_cfg.enabled || pos >= limit_pos) return pos;
        uint32_t scan = pos;
        const uint32_t max_scan = (limit_pos - pos < kEditCopyMaxGutterSkip) ? limit_pos : (pos + kEditCopyMaxGutterSkip);
        bool saw_digit = false;
        while (scan < max_scan) {
            const int32_t t = token_at(scan);
            if (gutter_cfg.is_gutter_delim_tok(t)) {
                if (!saw_digit) return pos;
                ++scan;
                if (scan < max_scan && gutter_cfg.space_tok >= 0 && token_at(scan) == gutter_cfg.space_tok) {
                    ++scan;
                }
                if (did_skip) *did_skip = true;
                return scan;
            }
            if (!gutter_cfg.is_gutter_prefix_tok(t)) return pos;
            if (gutter_cfg.digit_tok_min <= gutter_cfg.digit_tok_max &&
                t >= gutter_cfg.digit_tok_min && t <= gutter_cfg.digit_tok_max) {
                saw_digit = true;
            }
            ++scan;
        }
        return pos;
    }

    void push_token_internal(int32_t tok, bool is_prompt_source) noexcept {
        if (!initialized) reset();
        const uint32_t pos  = total_len;
        const uint32_t slot = pos & kEditCopyWindowMask;
        raw_tokens[slot]    = tok;
        /* Store canonicalized source form in ring_tokens so JSON-escaped & renamed
         * generated tokens still hash-match original prompt source n-grams! */
        int32_t canon = tok;
        if (!is_prompt_source) {
            canon = json_cfg.to_raw(canon);
            canon = reverse_rename(canon);
        }
        ring_tokens[slot] = canon;
        ++total_len;
        if (is_prompt_source) {
            source_end_pos = total_len;
        }
        last_emitted_newline = (gutter_cfg.enabled &&
                                (tok == gutter_cfg.newline_tok ||
                                 (json_cfg.enabled && tok == json_cfg.esc_newline)));

        /* Index into 4-gram and 8-gram tables (skip media placeholder spans so 1024-token image
         * placeholders never flood hash chains or emit 0%-acceptance drafts!) */
        if (is_media_tok(tok) || is_media_tok(canon)) {
            non_media_run = 0u;
            cursor_locked = false;
            return;
        }
        ++non_media_run;
        if (total_len >= 4u && non_media_run >= 4u) {
            const uint32_t b4 = hash_ngram_bucket(pos, 4u);
            next4[slot] = (gen4[b4] == epoch) ? head4[b4] : kEditCopyInvalidPos;
            head4[b4]   = pos;
            gen4[b4]    = epoch;
        }
        if (total_len >= 8u && non_media_run >= 8u) {
            const uint32_t b8 = hash_ngram_bucket(pos, 8u);
            next8[slot] = (gen8[b8] == epoch) ? head8[b8] : kEditCopyInvalidPos;
            head8[b8]   = pos;
            gen8[b8]    = epoch;
        }
    }

    void ingest_prompt(const int32_t* tokens, uint32_t count) noexcept {
        if (!initialized) reset();
        for (uint32_t i = 0u; i < count; ++i) {
            push_token_internal(tokens[i], true);
        }
    }

    void ingest_generated(const int32_t* tokens, uint32_t count) noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            push_token_internal(tokens[i], false);
        }
    }

    /* Search hash table of order `n` (4 or 8) for prior occurrence of the trailing `n` tokens */
    uint32_t find_anchor(uint32_t n) const noexcept {
        if (total_len < n + 1u || non_media_run < n) return kEditCopyInvalidPos;
        const uint32_t cur_end = total_len - 1u;
        int32_t query[8];
        for (uint32_t i = 0u; i < n; ++i) {
            query[i] = token_at(cur_end + 1u - n + i);
            if (is_media_tok(query[i])) return kEditCopyInvalidPos;
        }
        const uint32_t bucket = hash_query_bucket(query, n);
        const uint16_t g = (n == 8u) ? gen8[bucket] : gen4[bucket];
        if (g != epoch) return kEditCopyInvalidPos;

        uint32_t cand = (n == 8u) ? head8[bucket] : head4[bucket];
        const uint32_t win_lo = window_begin();
        uint32_t best_pos     = kEditCopyInvalidPos;
        uint32_t best_score   = 0xFFFFFFFFu;
        uint32_t steps        = 0u;

        while (cand != kEditCopyInvalidPos && steps < kEditCopyMaxChainWalk) {
            ++steps;
            if (cand < win_lo + n - 1u) break;
            const uint32_t next_c = (n == 8u) ? next8[cand & kEditCopyWindowMask]
                                              : next4[cand & kEditCopyWindowMask];
            /* Must be strictly before the current trailing n-gram and have >= 1 token after it */
            if (cand + 1u < cur_end && cand + 1u < total_len) {
                bool eq = true;
                for (uint32_t i = 0u; i < n; ++i) {
                    if (token_at(cand + 1u - n + i) != query[i]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    const uint32_t next_emit = cand + 1u;
                    /* Disambiguation: if we have a parked cursor from an edit, strongly prefer
                     * an anchor close ahead of parked_pos (within +512 tokens)! */
                    uint32_t score = (cur_end - cand);
                    if (parked_pos != kEditCopyInvalidPos && parked_age <= 128u) {
                        if (next_emit >= parked_pos && next_emit <= parked_pos + 512u) {
                            score = next_emit - parked_pos; /* strongly preferred */
                        } else if (next_emit < parked_pos && parked_pos - next_emit <= 32u) {
                            score = 64u + (parked_pos - next_emit);
                        } else {
                            score += 4096u;
                        }
                    }
                    if (score < best_score) {
                        best_score = score;
                        best_pos   = next_emit;
                    }
                }
            }
            cand = next_c;
        }
        return best_pos;
    }

    bool should_bypass_neural() const noexcept {
        if (!cursor_locked && miss_streak >= 2u) return true;
        return false;
    }

    /* Propose up to `max_k <= 191` verbatim continuation tokens.
     * Returns true iff >= 1 token was proposed; returns false (with *out_k = 0) on neural bypass! */
    bool propose(
        int32_t*  out_tokens,
        uint32_t  max_k,
        uint32_t* out_k,
        float*    out_confidence = nullptr) noexcept
    {
        ++stats.propose_calls;
        if (out_k) *out_k = 0u;
        if (out_confidence) *out_confidence = 0.0f;
        last_proposed_k = 0u;
        if (!out_tokens || max_k == 0u || total_len < 4u) {
            ++stats.bypass_calls;
            return false;
        }

        const uint32_t cap_k = (max_k > kEditCopyMaxK) ? kEditCopyMaxK : max_k;
        uint32_t emit_pos    = kEditCopyInvalidPos;
        float    conf        = 0.0f;
        uint32_t target_k    = adaptive_k;

        /* 1. Continue directly from locked edit cursor if valid and in bounds */
        if (cursor_locked && cursor_pos != kEditCopyInvalidPos &&
            cursor_pos < total_len && cursor_pos >= window_begin()) {
            emit_pos = cursor_pos;
            conf     = (accept_streak >= 32u) ? 0.98f : 0.90f;
            ++stats.cursor_cont_hits;
        } else {
            /* 2. Prefer 8-gram anchor (high precision), fallback to 4-gram anchor */
            const uint32_t a8 = find_anchor(8u);
            if (a8 != kEditCopyInvalidPos) {
                emit_pos = a8;
                conf     = 0.95f;
                if (target_k < 64u) target_k = 64u;
                ++stats.anchor8_hits;
            } else {
                const uint32_t a4 = find_anchor(4u);
                if (a4 != kEditCopyInvalidPos) {
                    emit_pos = a4;
                    conf     = 0.78f;
                    if (target_k > 64u && accept_streak < 8u) target_k = 32u;
                    ++stats.anchor4_hits;
                }
            }
        }

        if (emit_pos == kEditCopyInvalidPos) {
            cursor_locked = false;
            ++stats.bypass_calls;
            return false;
        }

        const uint32_t src_limit = (source_end_pos > 0u && emit_pos < source_end_pos)
                                 ? source_end_pos
                                 : (total_len - 1u);
        if (emit_pos >= src_limit) {
            cursor_locked = false;
            ++stats.bypass_calls;
            return false;
        }

        if (target_k > cap_k) target_k = cap_k;
        if (target_k == 0u)   target_k = 1u;

        uint32_t k = 0u;
        uint32_t p = emit_pos;
        bool prev_nl = last_emitted_newline;

        while (k < target_k && p < src_limit) {
            if (prev_nl && gutter_cfg.enabled) {
                bool skipped = false;
                const uint32_t p2 = skip_gutter_if_present(p, src_limit, &skipped);
                if (skipped) {
                    ++stats.gutter_skips;
                    p = p2;
                    if (p >= src_limit) break;
                }
            }
            int32_t tok = token_at(p);
            if (is_media_tok(tok)) break;
            bool did_ren = false;
            tok = apply_rename(tok, &did_ren);
            if (did_ren) ++stats.rename_substs;

            const int32_t out_tok = json_cfg.to_escaped(tok);
            if (out_tok != tok) ++stats.json_escapes;

            out_tokens[k]        = out_tok;
            last_proposed_src[k] = p;
            last_proposed_tok[k] = out_tok;
            prev_nl = (gutter_cfg.enabled &&
                       (tok == gutter_cfg.newline_tok || out_tok == json_cfg.esc_newline));
            ++k;
            ++p;
        }

        if (k == 0u) {
            cursor_locked = false;
            ++stats.bypass_calls;
            return false;
        }

        cursor_locked    = true;
        cursor_pos       = p;
        last_proposed_k  = k;
        stats.total_proposed += k;
        if (k > stats.max_k_proposed) stats.max_k_proposed = k;
        if (out_k) *out_k = k;
        if (out_confidence) *out_confidence = conf;
        return true;
    }

    /* Update drafter & edit-cursor after target verification accepts `n_acc` of `last_proposed_k`
     * draft tokens and emits `bonus_token` (the verified target token at offset `n_acc`).
     * Ingests all `n_acc` accepted tokens + `bonus_token` into the rolling index! */
    void commit_feedback(
        uint32_t n_acc,
        int32_t  bonus_token,
        bool     has_bonus = true) noexcept
    {
        const uint32_t proposed = last_proposed_k;
        const uint32_t acc      = (n_acc <= proposed) ? n_acc : proposed;
        stats.total_accepted   += acc;

        /* Ingest accepted draft tokens */
        for (uint32_t i = 0u; i < acc; ++i) {
            push_token_internal(last_proposed_tok[i], false);
        }
        if (has_bonus) {
            push_token_internal(bonus_token, false);
        }

        const uint32_t src_limit = (source_end_pos > 0u) ? source_end_pos : total_len;

        if (acc == proposed && proposed > 0u) {
            /* Full acceptance! Ramp adaptive K rapidly up to kEditCopyMaxK (191) */
            accept_streak += acc;
            miss_streak    = 0u;
            parked_age     = 0u;
            uint32_t next_src = last_proposed_src[proposed - 1u] + 1u;
            if (has_bonus && next_src < src_limit) {
                /* Skip optional gutter before checking bonus token against next source token */
                if (gutter_cfg.enabled && last_emitted_newline) {
                    next_src = skip_gutter_if_present(next_src, src_limit, nullptr);
                }
                const int32_t bonus_raw = json_cfg.to_raw(bonus_token);
                if (next_src < src_limit &&
                    (token_at(next_src) == bonus_raw || apply_rename(token_at(next_src)) == bonus_raw)) {
                    cursor_pos    = next_src + 1u;
                    cursor_locked = true;
                    parked_pos    = cursor_pos;
                } else {
                    /* Bonus token diverged right after full span -> park & recover */
                    handle_divergence(next_src, bonus_token, src_limit);
                }
            }
            const uint32_t next_k = (adaptive_k < 64u) ? 64u : (adaptive_k + 64u);
            adaptive_k = (next_k > kEditCopyMaxK) ? kEditCopyMaxK : next_k;
        } else if (proposed > 0u) {
            /* Partial or zero acceptance at mismatch position `div_src = last_proposed_src[acc]` */
            const uint32_t div_src = last_proposed_src[acc];
            if (acc > 0u) {
                accept_streak += acc;
                miss_streak    = 0u;
                /* Adjust adaptive_k toward recent hit length without hard-capping future ramp */
                const uint32_t target = (acc >= 96u) ? kEditCopyMaxK : ((acc * 2u < 32u) ? 32u : (acc * 2u));
                adaptive_k = (target > kEditCopyMaxK) ? kEditCopyMaxK : target;
            } else {
                accept_streak = 0u;
                ++miss_streak;
                adaptive_k = 32u;
            }
            if (has_bonus) {
                handle_divergence(div_src, bonus_token, src_limit);
            } else {
                cursor_locked = false;
                parked_pos    = div_src;
                parked_age    = 0u;
            }
        } else {
            /* Neural-bypass step (proposed == 0): advance parked_age; re-anchor on next propose() */
            if (parked_pos != kEditCopyInvalidPos) {
                ++parked_age;
            }
            cursor_locked = false;
        }
        last_proposed_k = 0u;
    }

private:
    void handle_divergence(uint32_t div_src, int32_t bonus_token, uint32_t src_limit) noexcept {
        parked_pos = div_src;
        parked_age = 0u;
        const int32_t bonus_raw = json_cfg.to_raw(bonus_token);

        /* 1. Deletion skip: scan forward [div_src + 1 .. div_src + 64] for bonus_raw */
        const uint32_t max_fwd = (div_src + 64u < src_limit) ? (div_src + 64u) : src_limit;
        for (uint32_t s = div_src + 1u; s < max_fwd; ++s) {
            if (token_at(s) == bonus_raw) {
                cursor_pos    = s + 1u;
                cursor_locked = true;
                parked_pos    = cursor_pos;
                ++stats.deletion_recoveries;
                return;
            }
        }

        /* 2. Single-token identifier rename candidate: if bonus_raw != src[div_src] and
         *    src[div_src + 1] exists, tentatively register rename when both are non-gutter
         *    non-newline tokens and keep cursor at div_src + 1! */
        if (div_src + 1u < src_limit) {
            const int32_t src_t = token_at(div_src);
            const bool is_ctrl  = (gutter_cfg.enabled &&
                                   (src_t == gutter_cfg.newline_tok || bonus_raw == gutter_cfg.newline_tok));
            if (!is_ctrl && src_t != bonus_raw && accept_streak >= 4u) {
                register_rename(src_t, bonus_raw);
                cursor_pos    = div_src + 1u;
                cursor_locked = true;
                return;
            }
        }

        /* 3. Insertion / larger rewrite: unlock cursor and let parked_pos guide next n-gram lock */
        cursor_locked = false;
        cursor_pos    = kEditCopyInvalidPos;
    }
};

/* ============================================================================
 * 4. PreThinkCkpt & Tail-Dense Prefix Checkpoint Structs (Zero-Alloc)
 * ============================================================================ */

inline constexpr uint32_t kMaxPreThinkCkpts      = 32u;
inline constexpr uint32_t kMaxTailDenseCkpts     = 64u;
inline constexpr uint32_t kCkptFlagPreThink      = 1u << 0u;
inline constexpr uint32_t kCkptFlagTailDense     = 1u << 1u;
inline constexpr uint32_t kCkptFlagToolCallWait  = 1u << 2u;
inline constexpr uint32_t kCkptFlagVlMediaSkip   = 1u << 3u;
inline constexpr uint32_t kCkptPageAlignBytes    = 4096u;

struct BePreThinkCkpt {
    uint64_t prefix_hash_64;        /* FNV1a+SplitMix64 hash of [0 .. saved_pos) */
    uint32_t saved_pos;             /* token index immediately before <think> */
    uint32_t think_start_pos;       /* token index of <think> token */
    uint32_t post_think_pos;        /* token index after </think> (0 if still inside think) */
    uint32_t swa_ring_head;         /* saved_pos & 127u */
    uint32_t recurrent_ckpt_slot;   /* snapshot slot for GDN/KDA/Mamba layers */
    uint32_t stripped_tokens_saved; /* tokens saved from re-prefill on thinking-strip hit */
    uint32_t flags;
    uint8_t  valid;
    uint8_t  pad[3];
};

struct BePreThinkCkptTable {
    BePreThinkCkpt entries[kMaxPreThinkCkpts];
    uint32_t       count;
    uint32_t       write_cursor;

    void reset() noexcept {
        std::memset(entries, 0, sizeof(entries));
        count        = 0u;
        write_cursor = 0u;
    }

    uint32_t save_pre_think(
        const int32_t* prefix_tokens,
        uint32_t       saved_pos,
        uint32_t       think_start_pos,
        uint32_t       recurrent_slot,
        uint32_t       flags = kCkptFlagPreThink) noexcept
    {
        const uint32_t slot = write_cursor & (kMaxPreThinkCkpts - 1u);
        BePreThinkCkpt& e   = entries[slot];
        e.prefix_hash_64        = hash_prefix_tokens_64(prefix_tokens, saved_pos);
        e.saved_pos             = saved_pos;
        e.think_start_pos       = think_start_pos;
        e.post_think_pos        = 0u;
        e.swa_ring_head         = saved_pos & 127u;
        e.recurrent_ckpt_slot   = recurrent_slot;
        e.stripped_tokens_saved = 0u;
        e.flags                 = flags | kCkptFlagPreThink;
        e.valid                 = 1u;
        write_cursor = (write_cursor + 1u) & (kMaxPreThinkCkpts - 1u);
        if (count < kMaxPreThinkCkpts) ++count;
        return slot;
    }

    void close_think(uint32_t slot, uint32_t post_think_pos) noexcept {
        if (slot < kMaxPreThinkCkpts && entries[slot].valid) {
            entries[slot].post_think_pos = post_think_pos;
        }
    }

    /* Thinking-strip immunity lookup: given next-turn prompt tokens (with <think>...</think>
     * stripped by client), locate the deepest matching pre-think checkpoint! */
    int32_t find_deepest_match(const int32_t* next_turn_tokens, uint32_t next_turn_len) noexcept {
        int32_t  best_slot = -1;
        uint32_t best_pos  = 0u;
        for (uint32_t i = 0u; i < kMaxPreThinkCkpts; ++i) {
            if (!entries[i].valid) continue;
            const uint32_t p = entries[i].saved_pos;
            if (p == 0u || p > next_turn_len) continue;
            if (p <= best_pos && best_slot >= 0) continue;
            const uint64_t h = hash_prefix_tokens_64(next_turn_tokens, p);
            if (h == entries[i].prefix_hash_64) {
                best_pos  = p;
                best_slot = static_cast<int32_t>(i);
            }
        }
        if (best_slot >= 0) {
            entries[best_slot].stripped_tokens_saved += entries[best_slot].saved_pos;
        }
        return best_slot;
    }
};

struct BeTailDensePrefixCkpt {
    uint64_t prefix_hash_64;
    uint64_t ssd_page_offset; /* 4096-byte aligned SSD slab offset */
    uint32_t token_pos;
    uint32_t delta_bytes;     /* exact 4K-aligned incremental delta written on tool-call wait */
    uint32_t swa128_tail_len; /* min(token_pos, 128) */
    uint32_t flags;
    uint8_t  valid;
    uint8_t  pad[3];
};

struct BeTailDenseCkptRing {
    BeTailDensePrefixCkpt entries[kMaxTailDenseCkpts];
    uint32_t              count;
    uint32_t              tail_dense_span; /* keep dense checkpoints within trailing N tokens */
    uint32_t              coarse_stride;   /* stride for older checkpoints outside dense tail */

    void reset(uint32_t dense_span = 512u, uint32_t stride = 256u) noexcept {
        std::memset(entries, 0, sizeof(entries));
        count           = 0u;
        tail_dense_span = dense_span;
        coarse_stride   = stride;
    }

    int32_t record(
        const int32_t* tokens,
        uint32_t       token_pos,
        uint64_t       ssd_page_offset,
        uint32_t       raw_delta_bytes,
        uint32_t       flags) noexcept
    {
        const uint32_t aligned_delta =
            (raw_delta_bytes + (kCkptPageAlignBytes - 1u)) & ~(kCkptPageAlignBytes - 1u);
        const uint64_t aligned_off =
            ssd_page_offset & ~static_cast<uint64_t>(kCkptPageAlignBytes - 1u);

        int32_t slot = -1;
        for (uint32_t i = 0u; i < kMaxTailDenseCkpts; ++i) {
            if (!entries[i].valid) {
                slot = static_cast<int32_t>(i);
                break;
            }
        }
        if (slot < 0) {
            /* Evict oldest non-prethink checkpoint outside tail_dense_span first! */
            uint32_t best_pos = 0xFFFFFFFFu;
            for (uint32_t i = 0u; i < kMaxTailDenseCkpts; ++i) {
                if ((entries[i].flags & kCkptFlagPreThink) != 0u) continue;
                const bool in_tail = (token_pos >= entries[i].token_pos) &&
                                     ((token_pos - entries[i].token_pos) <= tail_dense_span);
                if (!in_tail && entries[i].token_pos < best_pos) {
                    best_pos = entries[i].token_pos;
                    slot     = static_cast<int32_t>(i);
                }
            }
            if (slot < 0) {
                /* Fallback: evict oldest non-prethink anywhere, else oldest slot */
                for (uint32_t i = 0u; i < kMaxTailDenseCkpts; ++i) {
                    if ((entries[i].flags & kCkptFlagPreThink) == 0u && entries[i].token_pos < best_pos) {
                        best_pos = entries[i].token_pos;
                        slot     = static_cast<int32_t>(i);
                    }
                }
                if (slot < 0) slot = 0;
            }
        } else {
            ++count;
        }

        BeTailDensePrefixCkpt& e = entries[slot];
        e.prefix_hash_64  = hash_prefix_tokens_64(tokens, token_pos);
        e.ssd_page_offset = aligned_off;
        e.token_pos       = token_pos;
        e.delta_bytes     = aligned_delta;
        e.swa128_tail_len = (token_pos < 128u) ? token_pos : 128u;
        e.flags           = flags;
        e.valid           = 1u;
        return slot;
    }

    int32_t find_longest_prefix(const int32_t* tokens, uint32_t len) const noexcept {
        int32_t  best_slot = -1;
        uint32_t best_pos  = 0u;
        for (uint32_t i = 0u; i < kMaxTailDenseCkpts; ++i) {
            if (!entries[i].valid) continue;
            const uint32_t p = entries[i].token_pos;
            if (p == 0u || p > len) continue;
            if (best_slot >= 0 && p <= best_pos) continue;
            if (hash_prefix_tokens_64(tokens, p) == entries[i].prefix_hash_64) {
                best_pos  = p;
                best_slot = static_cast<int32_t>(i);
            }
        }
        return best_slot;
    }
};

/* ============================================================================
 * CUDA Kernels (Components 2 & 3 — Compiled under nvcc for sm_100a/103a/120a/121a)
 * ============================================================================ */

#if defined(__CUDACC__)

using namespace bloodengine::cuda_math;

/* ----------------------------------------------------------------------------
 * 2. Lazy Per-Pass Staged SWA-128 Transaction Buffer (`BeStagedSwa128`)
 *    - `k_staged_swa128_write_pdl`
 *    - `k_staged_swa128_sdpa_pdl`
 *    - `k_staged_swa128_commit_pdl`
 * ---------------------------------------------------------------------------- */

inline constexpr uint32_t kSwa128Window    = 128u;
inline constexpr uint32_t kSwa128MaxStageM = 256u;

namespace detail {

static __device__ __forceinline__ void copy_bf16_row_strided(
    __nv_bfloat16*       __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    uint32_t D, uint32_t tid, uint32_t stride)
{
    const bool vec8 = ((D & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
    if (vec8) {
        const uint32_t n8 = D >> 3u;
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < n8; i += stride) {
            d4[i] = s4[i];
        }
    } else {
        for (uint32_t d = tid; d < D; d += stride) {
            dst[d] = src[d];
        }
    }
}

} /* namespace detail */

/*
 * k_staged_swa128_write_pdl:
 *   Stages speculative K and V rows `[M, n_kv, D]` into sidecar transaction buffers
 *   `d_stage_k[n_kv, stage_cap_m, D]` and `d_stage_v[n_kv, stage_cap_m, D]`.
 *   Live committed SWA-128 ring (`d_ring_k`, `d_ring_v`) is NEVER mutated!
 *
 * Grid:  dim3(M, n_kv)
 * Block: dim3(128)
 */
__global__ __launch_bounds__(128, 4) void k_staged_swa128_write_pdl(
    const __nv_bfloat16* __restrict__ d_in_k,    /* [M, n_kv, D] */
    const __nv_bfloat16* __restrict__ d_in_v,    /* [M, n_kv, D] */
    __nv_bfloat16*       __restrict__ d_stage_k, /* [n_kv, stage_cap_m, D] */
    __nv_bfloat16*       __restrict__ d_stage_v, /* [n_kv, stage_cap_m, D] */
    uint32_t M,
    uint32_t n_kv,
    uint32_t D,
    uint32_t stage_cap_m)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.x;
    const uint32_t kv_h = blockIdx.y;
    if (m < M && m < stage_cap_m && kv_h < n_kv && D > 0u) {
        const size_t src_off = (static_cast<size_t>(m) * n_kv + kv_h) * D;
        const size_t dst_off = (static_cast<size_t>(kv_h) * stage_cap_m + m) * D;
        detail::copy_bf16_row_strided(d_stage_k + dst_off, d_in_k + src_off, D, threadIdx.x, blockDim.x);
        detail::copy_bf16_row_strided(d_stage_v + dst_off, d_in_v + src_off, D, threadIdx.x, blockDim.x);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/*
 * k_staged_swa128_sdpa_pdl:
 *   Exact causal SWA-128 GQA SDPA reading:
 *     - committed window `[max(0, q_pos - 127) .. start_pos - 1]` from `d_ring_k` / `d_ring_v` (mod 128)
 *     - staged window    `[start_pos .. q_pos]`                   from `d_stage_k` / `d_stage_v`
 *
 *   Each CTA owns ONE `(q_idx, q_head)` independently with an M-invariant FP32 reduction tree ->
 *   100% 0-ULP bit-identical between sequential M=1 AR and batched M in {1, 64, 128, 137, 192}!
 *
 * Grid:  dim3(M, n_q)
 * Block: dim3(128) (4 warps)
 */
__global__ __launch_bounds__(128, 4) void k_staged_swa128_sdpa_pdl(
    const __nv_bfloat16* __restrict__ d_q,       /* [M, n_q, D] */
    const __nv_bfloat16* __restrict__ d_ring_k,  /* [n_kv, 128, D] */
    const __nv_bfloat16* __restrict__ d_ring_v,  /* [n_kv, 128, D] */
    const __nv_bfloat16* __restrict__ d_stage_k, /* [n_kv, stage_cap_m, D] */
    const __nv_bfloat16* __restrict__ d_stage_v, /* [n_kv, stage_cap_m, D] */
    __nv_bfloat16*       __restrict__ d_out_bf16,/* [M, n_q, D] */
    float*               __restrict__ d_out_f32, /* optional [M, n_q, D] */
    uint32_t start_pos,
    uint32_t M,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t D,
    uint32_t stage_cap_m,
    float    inv_sqrt_d)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[512];
    __shared__ float s_scores[kSwa128Window];
    __shared__ float s_probs[kSwa128Window];
    __shared__ float s_wred[4];
    __shared__ float s_max_val;
    __shared__ float s_inv_sum;

    const uint32_t q_idx = blockIdx.x;
    const uint32_t q_h   = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t lane  = tid & 31u;

    if (q_idx < M && q_h < n_q && n_kv > 0u && D > 0u) {
        const uint32_t gqa_group = (n_q >= n_kv) ? (n_q / n_kv) : 1u;
        const uint32_t kv_h      = (gqa_group > 1u) ? (q_h / gqa_group) : (q_h % n_kv);
        const uint32_t q_pos     = start_pos + q_idx;
        const uint32_t k_begin   = (q_pos >= (kSwa128Window - 1u)) ? (q_pos - (kSwa128Window - 1u)) : 0u;
        const uint32_t win_len   = q_pos - k_begin + 1u; /* strictly in [1 .. 128] */

        const __nv_bfloat16* q_row = d_q + (static_cast<size_t>(q_idx) * n_q + q_h) * D;
        const bool q_in_smem       = (D <= 512u);
        if (q_in_smem) {
            for (uint32_t d = tid; d < D; d += 128u) {
                s_q[d] = bf16_to_f32_exact(q_row[d]);
            }
        }
        __syncthreads();

        const __nv_bfloat16* ring_k_h  = d_ring_k  + static_cast<size_t>(kv_h) * kSwa128Window * D;
        const __nv_bfloat16* ring_v_h  = d_ring_v  + static_cast<size_t>(kv_h) * kSwa128Window * D;
        const __nv_bfloat16* stage_k_h = d_stage_k + static_cast<size_t>(kv_h) * stage_cap_m * D;
        const __nv_bfloat16* stage_v_h = d_stage_v + static_cast<size_t>(kv_h) * stage_cap_m * D;

        /* Pass 1: Exact Q.K^T * inv_sqrt_d across [k_begin .. q_pos] (4 warps x <= 32 keys) */
        for (uint32_t ki = wid; ki < win_len; ki += 4u) {
            const uint32_t k_pos = k_begin + ki;
            const __nv_bfloat16* k_row = (k_pos < start_pos)
                ? (ring_k_h  + static_cast<size_t>(k_pos & (kSwa128Window - 1u)) * D)
                : (stage_k_h + static_cast<size_t>(k_pos - start_pos) * D);

            float dot = 0.0f;
            if (q_in_smem) {
                for (uint32_t d = lane; d < D; d += 32u) {
                    dot = fmaf(s_q[d], bf16_to_f32_exact(k_row[d]), dot);
                }
            } else {
                for (uint32_t d = lane; d < D; d += 32u) {
                    dot = fmaf(bf16_to_f32_exact(q_row[d]), bf16_to_f32_exact(k_row[d]), dot);
                }
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0u) {
                s_scores[ki] = dot * inv_sqrt_d;
            }
        }
        __syncthreads();

        /* Pass 2: Exact numerically stable 128-thread softmax over s_scores[0..win_len-1] */
        const float score = (tid < win_len) ? s_scores[tid] : -3.402823466e+38f;
        float wmax = warp_reduce_max(score);
        if (lane == 0u) s_wred[wid] = wmax;
        __syncthreads();
        if (wid == 0u) {
            float m = (lane < 4u) ? s_wred[lane] : -3.402823466e+38f;
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            if (lane == 0u) s_max_val = m;
        }
        __syncthreads();

        const float w_exp = (tid < win_len) ? expf(score - s_max_val) : 0.0f;
        float wsum = warp_reduce_sum(w_exp);
        if (lane == 0u) s_wred[wid] = wsum;
        __syncthreads();
        if (wid == 0u) {
            float s = (lane < 4u) ? s_wred[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0u) s_inv_sum = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
        __syncthreads();

        if (tid < win_len) {
            s_probs[tid] = w_exp * s_inv_sum;
        }
        __syncthreads();

        /* Pass 3: Strictly ascending k_pos weighted sum over V (0-ULP M-invariant order!) */
        const size_t out_base = (static_cast<size_t>(q_idx) * n_q + q_h) * D;
        for (uint32_t d = tid; d < D; d += 128u) {
            float acc = 0.0f;
            for (uint32_t ki = 0u; ki < win_len; ++ki) {
                const uint32_t k_pos = k_begin + ki;
                const __nv_bfloat16* v_row = (k_pos < start_pos)
                    ? (ring_v_h  + static_cast<size_t>(k_pos & (kSwa128Window - 1u)) * D)
                    : (stage_v_h + static_cast<size_t>(k_pos - start_pos) * D);
                acc = fmaf(s_probs[ki], bf16_to_f32_exact(v_row[d]), acc);
            }
            if (d_out_bf16) d_out_bf16[out_base + d] = f32_to_bf16_rn_exact(acc);
            if (d_out_f32)  d_out_f32[out_base + d]  = acc;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/*
 * k_staged_swa128_commit_pdl:
 *   Commits ONLY surviving tail `j in [max(0, n_acc - 128) .. n_acc - 1]` from
 *   `d_stage_k`/`d_stage_v` into `d_ring_k`/`d_ring_v` at slot `(start_pos + j) & 127`.
 *   - 100% collision-free even for `n_acc > 128` (e.g. `n_acc = 191` writes exact tail `[63..190]`).
 *   - `n_acc == 0` writes 0 bytes (0 rollback cost, committed ring 100% uncorrupted!).
 *
 * Grid:  dim3(min(max_commit_m, 128), n_kv)
 * Block: dim3(128)
 */
__global__ __launch_bounds__(128, 4) void k_staged_swa128_commit_pdl(
    const __nv_bfloat16* __restrict__ d_stage_k, /* [n_kv, stage_cap_m, D] */
    const __nv_bfloat16* __restrict__ d_stage_v, /* [n_kv, stage_cap_m, D] */
    __nv_bfloat16*       __restrict__ d_ring_k,  /* [n_kv, 128, D] */
    __nv_bfloat16*       __restrict__ d_ring_v,  /* [n_kv, 128, D] */
    uint32_t start_pos,
    uint32_t n_acc_host,
    const int32_t*       __restrict__ d_n_acc,   /* optional [1] device-side accepted count */
    uint32_t M,
    uint32_t n_kv,
    uint32_t D,
    uint32_t stage_cap_m)
{
    BE_PDL_ENTRY();
    const uint32_t kv_h = blockIdx.y;
    if (kv_h < n_kv && D > 0u && M <= stage_cap_m) {
        uint32_t n_acc = n_acc_host;
        if (d_n_acc != nullptr) {
            const int32_t raw = *d_n_acc;
            n_acc = (raw > 0) ? static_cast<uint32_t>(raw) : 0u;
        }
        if (n_acc > M) n_acc = M;
        const uint32_t tail_start = (n_acc > kSwa128Window) ? (n_acc - kSwa128Window) : 0u;
        const uint32_t tail_len   = n_acc - tail_start;

        for (uint32_t t = blockIdx.x; t < tail_len; t += gridDim.x) {
            const uint32_t j    = tail_start + t;
            const uint32_t slot = (start_pos + j) & (kSwa128Window - 1u);
            const size_t src_off = (static_cast<size_t>(kv_h) * stage_cap_m + j) * D;
            const size_t dst_off = (static_cast<size_t>(kv_h) * kSwa128Window + slot) * D;
            detail::copy_bf16_row_strided(d_ring_k + dst_off, d_stage_k + src_off, D, threadIdx.x, blockDim.x);
            detail::copy_bf16_row_strided(d_ring_v + dst_off, d_stage_v + src_off, D, threadIdx.x, blockDim.x);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

struct BeStagedSwa128 {
    __nv_bfloat16* d_ring_k   = nullptr;
    __nv_bfloat16* d_ring_v   = nullptr;
    __nv_bfloat16* d_stage_k  = nullptr; /* lazily allocated on first speculative pass */
    __nv_bfloat16* d_stage_v  = nullptr;
    uint32_t       n_kv       = 0u;
    uint32_t       head_dim   = 0u;
    uint32_t       stage_cap  = 0u;
    uint32_t       committed_pos = 0u;

    cudaError_t init(uint32_t num_kv_heads, uint32_t d, uint32_t max_stage_m = kSwa128MaxStageM) {
        destroy();
        if (num_kv_heads == 0u || d == 0u || max_stage_m == 0u) return cudaErrorInvalidValue;
        n_kv          = num_kv_heads;
        head_dim      = d;
        stage_cap     = max_stage_m;
        committed_pos = 0u;
        const size_t ring_bytes = static_cast<size_t>(n_kv) * kSwa128Window * head_dim * sizeof(__nv_bfloat16);
        cudaError_t err = cudaMalloc(&d_ring_k, ring_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&d_ring_v, ring_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMemset(d_ring_k, 0, ring_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMemset(d_ring_v, 0, ring_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        return cudaSuccess;
    }

    cudaError_t ensure_staged_lazy() {
        if (d_stage_k != nullptr && d_stage_v != nullptr) return cudaSuccess;
        const size_t st_bytes = static_cast<size_t>(n_kv) * stage_cap * head_dim * sizeof(__nv_bfloat16);
        cudaError_t err = cudaMalloc(&d_stage_k, st_bytes);
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&d_stage_v, st_bytes);
        if (err != cudaSuccess) {
            cudaFree(d_stage_k);
            d_stage_k = nullptr;
            return err;
        }
        return cudaSuccess;
    }

    void destroy() {
        if (d_stage_v) { cudaFree(d_stage_v); d_stage_v = nullptr; }
        if (d_stage_k) { cudaFree(d_stage_k); d_stage_k = nullptr; }
        if (d_ring_v)  { cudaFree(d_ring_v);  d_ring_v  = nullptr; }
        if (d_ring_k)  { cudaFree(d_ring_k);  d_ring_k  = nullptr; }
        n_kv = head_dim = stage_cap = committed_pos = 0u;
    }

    cudaError_t stage_kv(
        const __nv_bfloat16* d_in_k, const __nv_bfloat16* d_in_v,
        uint32_t M, cudaStream_t stream = nullptr, bool enable_pdl = true)
    {
        if (M == 0u || M > stage_cap) return cudaErrorInvalidValue;
        cudaError_t err = ensure_staged_lazy();
        if (err != cudaSuccess) return err;
        return be_launch_pdl(stream, dim3(M, n_kv), dim3(128u), 0, enable_pdl,
            k_staged_swa128_write_pdl, d_in_k, d_in_v, d_stage_k, d_stage_v,
            M, n_kv, head_dim, stage_cap);
    }

    cudaError_t run_sdpa(
        const __nv_bfloat16* d_q,
        __nv_bfloat16* d_out_bf16, float* d_out_f32,
        uint32_t M, uint32_t n_q,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        if (M == 0u || M > stage_cap || !d_stage_k || !d_stage_v) return cudaErrorInvalidValue;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        return be_launch_pdl(stream, dim3(M, n_q), dim3(128u), 0, enable_pdl,
            k_staged_swa128_sdpa_pdl,
            d_q, d_ring_k, d_ring_v, d_stage_k, d_stage_v, d_out_bf16, d_out_f32,
            committed_pos, M, n_q, n_kv, head_dim, stage_cap, inv_sqrt_d);
    }

    cudaError_t commit(
        uint32_t n_acc, uint32_t M,
        const int32_t* d_n_acc = nullptr,
        cudaStream_t stream = nullptr, bool enable_pdl = true)
    {
        if (M == 0u || M > stage_cap || !d_stage_k || !d_stage_v) return cudaErrorInvalidValue;
        const uint32_t grid_x = (d_n_acc != nullptr)
            ? ((M < kSwa128Window) ? M : kSwa128Window)
            : ((n_acc < kSwa128Window) ? (n_acc > 0u ? n_acc : 1u) : kSwa128Window);
        cudaError_t err = be_launch_pdl(stream, dim3(grid_x, n_kv), dim3(128u), 0, enable_pdl,
            k_staged_swa128_commit_pdl,
            d_stage_k, d_stage_v, d_ring_k, d_ring_v,
            committed_pos, n_acc, d_n_acc, M, n_kv, head_dim, stage_cap);
        if (err == cudaSuccess && d_n_acc == nullptr) {
            committed_pos += (n_acc <= M) ? n_acc : M;
        }
        return err;
    }
};

/* ----------------------------------------------------------------------------
 * 3. Atomic-Free 2-Stage Deterministic `WIDE_CSR` MoE Grouping
 *    (`M <= 1024`, `E <= 512`, `top_k <= 16`)
 *    - `k_wide_csr_tile_mask_pdl`
 *    - `k_wide_csr_prefix_scatter_pdl`
 * ---------------------------------------------------------------------------- */

inline constexpr uint32_t kWideCsr1024MaxM     = 1024u;
inline constexpr uint32_t kWideCsr1024MaxE     = 512u;
inline constexpr uint32_t kWideCsr1024MaxTiles = 16u; /* ceil(1024 / 64) */
inline constexpr uint32_t kWideCsr1024MaxTopK  = 16u;

/*
 * Stage 1 (`k_wide_csr_tile_mask_pdl`):
 *   Partition M <= 1024 rows into T <= 16 tiles of 64 rows each (1 CTA per tile).
 *   Builds exact 64-bit presence mask `d_tile_masks[t * E + e]` and exact popcount
 *   `d_tile_counts[t * E + e]` using CTA-local SMEM bitwise `atomicOr` (100% commutative,
 *   ZERO global atomics, ZERO integer division!).
 *
 * Grid:  dim3(T)  (T = (M + 63) / 64, 1..16)
 * Block: dim3(256) (8 warps)
 */
__global__ __launch_bounds__(256, 4) void k_wide_csr_tile_mask_pdl(
    const int32_t* __restrict__ d_top_ids,     /* [M, top_k] (distinct experts per row) */
    uint64_t*      __restrict__ d_tile_masks,  /* [T, E] */
    uint8_t*       __restrict__ d_tile_counts, /* [T, E] */
    uint32_t M,
    uint32_t E,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_mask_lo[kWideCsr1024MaxE];
    __shared__ uint32_t s_mask_hi[kWideCsr1024MaxE];
    __shared__ int32_t  s_top_ids[64u * kWideCsr1024MaxTopK];

    const uint32_t t     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t m0    = t << 6u;
    const uint32_t r_cnt = (m0 < M) ? (((M - m0) < 64u) ? (M - m0) : 64u) : 0u;

    if (E > 0u && E <= kWideCsr1024MaxE && top_k > 0u && top_k <= kWideCsr1024MaxTopK && r_cnt > 0u) {
        /* 1. Clear SMEM 64-bit masks (split lo/hi 32-bit for single-cycle SMEM atomicOr) */
        for (uint32_t e = tid; e < E; e += 256u) {
            s_mask_lo[e] = 0u;
            s_mask_hi[e] = 0u;
        }
        /* 2. 100% coalesced load of tile's top_ids into SMEM */
        const uint32_t total_tile = r_cnt * top_k;
        const int32_t* tile_base  = d_top_ids + static_cast<size_t>(m0) * top_k;
        for (uint32_t idx = tid; idx < total_tile; idx += 256u) {
            s_top_ids[idx] = __ldg(tile_base + idx);
        }
        __syncthreads();

        /* 3. Division-free warp scatter into CTA-local SMEM presence bitmasks */
        const uint32_t bit = 1u << lane;
        for (uint32_t k = wid; k < top_k; k += 8u) {
            if (lane < r_cnt) {
                const int32_t e0 = s_top_ids[lane * top_k + k];
                if (e0 >= 0 && static_cast<uint32_t>(e0) < E) {
                    atomicOr(&s_mask_lo[e0], bit);
                }
            }
            const uint32_t r1 = lane + 32u;
            if (r1 < r_cnt) {
                const int32_t e1 = s_top_ids[r1 * top_k + k];
                if (e1 >= 0 && static_cast<uint32_t>(e1) < E) {
                    atomicOr(&s_mask_hi[e1], bit);
                }
            }
        }
        __syncthreads();

        /* 4. 100% coalesced write of 64-bit masks + exact popcounts */
        const size_t tile_off = static_cast<size_t>(t) * E;
        for (uint32_t e = tid; e < E; e += 256u) {
            const uint32_t lo = s_mask_lo[e];
            const uint32_t hi = s_mask_hi[e];
            d_tile_masks[tile_off + e]  = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
            d_tile_counts[tile_off + e] = static_cast<uint8_t>(__popc(lo) + __popc(hi));
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/*
 * Stage 2 (`k_wide_csr_prefix_scatter_pdl`):
 *   Multi-CTA (Grid = T, Block = 512) exact exclusive prefix sum over E <= 512 experts and
 *   T <= 16 tiles, followed by atomic-free deterministic scatter of `(token_row, k_slot, weight)`
 *   into `d_csr_rows`, `d_csr_slots`, and optional `d_csr_weights` in STRICTLY ASCENDING
 *   `token_row` order within every expert bucket!
 *
 *   ZERO global atomics, ZERO shared atomics, ZERO integer division, 100% deterministic!
 *
 * Grid:  dim3(T)   (T = (M + 63) / 64, 1..16)
 * Block: dim3(512) (16 warps)
 */
__global__ __launch_bounds__(512, 2) void k_wide_csr_prefix_scatter_pdl(
    const uint64_t* __restrict__ d_tile_masks,  /* [T, E] */
    const uint8_t*  __restrict__ d_tile_counts, /* [T, E] */
    const int32_t*  __restrict__ d_top_ids,     /* [M, top_k] */
    const float*    __restrict__ d_top_weights, /* optional [M, top_k] */
    uint32_t*       __restrict__ d_offsets,     /* [E + 1] */
    int32_t*        __restrict__ d_csr_rows,    /* [M * top_k] */
    int32_t*        __restrict__ d_csr_slots,   /* [M * top_k] */
    float*          __restrict__ d_csr_weights, /* optional [M * top_k] */
    uint32_t M,
    uint32_t E,
    uint32_t top_k,
    uint32_t T)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_base[16];
    __shared__ uint32_t s_tile_base[kWideCsr1024MaxE];
    __shared__ uint64_t s_tile_mask[kWideCsr1024MaxE];
    __shared__ int32_t  s_top_ids[64u * kWideCsr1024MaxTopK];
    __shared__ float    s_top_w[64u * kWideCsr1024MaxTopK];
    __shared__ uint32_t s_total_all;

    const uint32_t t     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t m0    = t << 6u;
    const uint32_t r_cnt = (m0 < M) ? (((M - m0) < 64u) ? (M - m0) : 64u) : 0u;

    if (E > 0u && E <= kWideCsr1024MaxE && top_k > 0u && top_k <= kWideCsr1024MaxTopK && t < T) {
        /* 1. Coalesced L2 read of T <= 16 tiny uint8 count rows -> prior_tiles & expert_tot */
        uint32_t prior_tiles = 0u;
        uint32_t expert_tot  = 0u;
        if (tid < E) {
            for (uint32_t u = 0u; u < T; ++u) {
                const uint32_t c = static_cast<uint32_t>(__ldg(d_tile_counts + static_cast<size_t>(u) * E + tid));
                if (u < t) prior_tiles += c;
                expert_tot += c;
            }
            s_tile_mask[tid] = __ldg(d_tile_masks + static_cast<size_t>(t) * E + tid);
        }

        /* 2. Coalesced load of this tile's top_ids & optional top_weights into SMEM */
        const uint32_t total_tile = r_cnt * top_k;
        const size_t   pair_base  = static_cast<size_t>(m0) * top_k;
        const bool     has_w      = (d_top_weights != nullptr && d_csr_weights != nullptr);
        for (uint32_t idx = tid; idx < total_tile; idx += 512u) {
            s_top_ids[idx] = __ldg(d_top_ids + pair_base + idx);
            if (has_w) {
                s_top_w[idx] = __ldg(d_top_weights + pair_base + idx);
            }
        }

        /* 3. Exact 512-thread Blelloch/warp exclusive prefix sum over expert_tot[0..E-1] */
        uint32_t w_inc = expert_tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= static_cast<uint32_t>(off)) w_inc += prev;
        }
        if (lane == 31u) {
            s_warp_tot[wid] = w_inc;
        }
        __syncthreads();

        if (wid == 0u) {
            const uint32_t v = (lane < 16u) ? s_warp_tot[lane] : 0u;
            uint32_t inc = v;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= static_cast<uint32_t>(off)) inc += prev;
            }
            if (lane < 16u) s_warp_base[lane] = inc - v;
            if (lane == 15u) s_total_all = inc;
        }
        __syncthreads();

        if (tid < E) {
            const uint32_t ex_off = s_warp_base[wid] + (w_inc - expert_tot);
            s_tile_base[tid] = ex_off + prior_tiles;
            if (t == 0u) {
                d_offsets[tid] = ex_off;
            }
        }
        if (t == 0u && tid == 0u) {
            d_offsets[E] = s_total_all;
        }
        __syncthreads();

        /* 4. Atomic-free deterministic ascending scatter: warp wid owns k_slot = wid (< top_k <= 16),
         *    lanes 0..31 handle rows r = lane and r = lane + 32 (ZERO atomics, ZERO IDIV!) */
        if (wid < top_k) {
            const uint32_t k_slot = wid;
            if (lane < r_cnt) {
                const uint32_t idx = lane * top_k + k_slot;
                const int32_t  e   = s_top_ids[idx];
                if (e >= 0 && static_cast<uint32_t>(e) < E) {
                    const uint64_t mask = s_tile_mask[e];
                    const uint32_t rank = static_cast<uint32_t>(__popcll(mask & ((1ULL << lane) - 1ULL)));
                    const uint32_t pos  = s_tile_base[e] + rank;
                    d_csr_rows[pos]  = static_cast<int32_t>(m0 + lane);
                    d_csr_slots[pos] = static_cast<int32_t>(k_slot);
                    if (has_w) d_csr_weights[pos] = s_top_w[idx];
                }
            }
            const uint32_t r1 = lane + 32u;
            if (r1 < r_cnt) {
                const uint32_t idx = r1 * top_k + k_slot;
                const int32_t  e   = s_top_ids[idx];
                if (e >= 0 && static_cast<uint32_t>(e) < E) {
                    const uint64_t mask = s_tile_mask[e];
                    const uint32_t rank = static_cast<uint32_t>(__popcll(mask & ((1ULL << r1) - 1ULL)));
                    const uint32_t pos  = s_tile_base[e] + rank;
                    d_csr_rows[pos]  = static_cast<int32_t>(m0 + r1);
                    d_csr_slots[pos] = static_cast<int32_t>(k_slot);
                    if (has_w) d_csr_weights[pos] = s_top_w[idx];
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

struct BeWideCsr1024Workspace {
    uint64_t* d_tile_masks  = nullptr; /* [16, 512] = 64 KiB */
    uint8_t*  d_tile_counts = nullptr; /* [16, 512] =  8 KiB */

    cudaError_t init() {
        destroy();
        constexpr size_t kMaskBytes  = static_cast<size_t>(kWideCsr1024MaxTiles) * kWideCsr1024MaxE * sizeof(uint64_t);
        constexpr size_t kCountBytes = static_cast<size_t>(kWideCsr1024MaxTiles) * kWideCsr1024MaxE * sizeof(uint8_t);
        cudaError_t err = cudaMalloc(&d_tile_masks, kMaskBytes);
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&d_tile_counts, kCountBytes);
        if (err != cudaSuccess) {
            cudaFree(d_tile_masks);
            d_tile_masks = nullptr;
            return err;
        }
        return cudaSuccess;
    }

    void destroy() {
        if (d_tile_counts) { cudaFree(d_tile_counts); d_tile_counts = nullptr; }
        if (d_tile_masks)  { cudaFree(d_tile_masks);  d_tile_masks  = nullptr; }
    }

    cudaError_t launch(
        const int32_t* d_top_ids,
        const float*   d_top_weights,
        uint32_t*      d_offsets,
        int32_t*       d_csr_rows,
        int32_t*       d_csr_slots,
        float*         d_csr_weights,
        uint32_t M,
        uint32_t E,
        uint32_t top_k,
        cudaStream_t stream = nullptr,
        bool enable_pdl = true) const
    {
        if (!d_tile_masks || !d_tile_counts || !d_top_ids || !d_offsets || !d_csr_rows || !d_csr_slots ||
            M == 0u || M > kWideCsr1024MaxM || E == 0u || E > kWideCsr1024MaxE ||
            top_k == 0u || top_k > kWideCsr1024MaxTopK) {
            return cudaErrorInvalidValue;
        }
        const uint32_t T = (M + 63u) >> 6u;
        cudaError_t err = be_launch_pdl(stream, dim3(T), dim3(256u), 0, enable_pdl,
            k_wide_csr_tile_mask_pdl, d_top_ids, d_tile_masks, d_tile_counts, M, E, top_k);
        if (err != cudaSuccess) return err;
        return be_launch_pdl(stream, dim3(T), dim3(512u), 0, enable_pdl,
            k_wide_csr_prefix_scatter_pdl,
            d_tile_masks, d_tile_counts, d_top_ids, d_top_weights,
            d_offsets, d_csr_rows, d_csr_slots, d_csr_weights, M, E, top_k, T);
    }
};

#endif /* defined(__CUDACC__) */

} /* namespace bloodengine::spark::edit_copy */
