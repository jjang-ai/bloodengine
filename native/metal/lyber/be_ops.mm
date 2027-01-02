#import "be_ops.h"
#include <algorithm>
#include <cstring>

namespace be {

struct LinearParamsGPU {
    uint32_t T, N, K, gs, has_bias, accum_add;
};

struct IhcParamsGPU {
    uint32_t D;
    float rms_eps, hc_eps, hc_mag, norm_eps;
};

struct RopeParamsGPU {
    uint32_t T, H, head_stride, rope_offset, rope_dim, pos_offset;
    float theta;
};

struct KvWriteParamsGPU {
    uint32_t T, kv_dim, pe_dim, write_pos, max_seq, is_ring, quant_q8;
};

struct MlaProjParamsGPU {
    uint32_t T, H, nope_dim, v_dim, kv_dim, q_stride;
};

struct MlaAttnParamsGPU {
    uint32_t T, H, kv_dim, pe_dim, q_stride, rope_offset, q_pos0, kv_len, max_seq;
    uint32_t swa_window, quant_q8, has_sink, use_sparse, sparse_k;
    float scale;
};

struct KdaParamsGPU {
    uint32_t T, H, D, save_snaps;
    float scale;
};

struct RouterParamsGPU {
    uint32_t T, E, top_k, n_group, topk_group, norm_topk_prob;
    float scale;
};

struct JangH3MoEParamsGPU {
    uint32_t T, top_k, K, I;
    float swiglu_lim;
    uint32_t x_is_bf16, y_is_bf16;
};

struct JangTProjParamsGPU {
    uint32_t T, top_k, N, K, words_per_row, k_mode, mult;
    float mu0, mu1, isd0, isd1;
    uint32_t has_cs, n_out, x_is_bf16, y_is_bf16;
    float swiglu_lim;
};

struct NaxGemmParamsGPU {
    uint32_t M, N, K;
};

bool Ops::init(std::string& err) {
    dummy_ = ctx_.alloc_shared(256);
    if (!dummy_) { err = "Failed to alloc dummy MTLBuffer"; return false; }

    auto ops_pso = [&](__strong id<MTLComputePipelineState>& dst, const char* name) -> bool {
        dst = ctx_.pso_ops(name, err);
        return dst != nil;
    };
    auto m3_pso = [&](__strong id<MTLComputePipelineState>& dst, const char* name) -> bool {
        dst = ctx_.pso_m3(name, err);
        return dst != nil;
    };

    if (!ops_pso(p_embed_q8_, "embed_q8_m3")) return false;
    if (!ops_pso(p_embed_bf16_, "embed_bf16_m3")) return false;
    if (!ops_pso(p_f32_to_bf16_, "f32_to_bf16_m3")) return false;
    if (!ops_pso(p_dequant_q8_bf16_, "dequant_q8_to_bf16_m3")) return false;
    if (!ops_pso(p_dequant_q4_bf16_, "dequant_q4_to_bf16_m3")) return false;
    if (!ops_pso(p_lin_q8_, "linear_q8_gemv_m3")) return false;
    if (!ops_pso(p_lin_q8_mt_, "linear_q8_gemv_mt_m3")) return false;
    if (!ops_pso(p_lin_q8_multi6_, "linear_q8_gemv_multi6_m3")) return false;
    if (!ops_pso(p_lin_bf16_, "linear_bf16_gemv_m3")) return false;
    if (!ops_pso(p_lin_bf16_mt_, "linear_bf16_gemv_mt_m3")) return false;
    if (!ops_pso(p_lin_f32_, "linear_f32_gemv_m3")) return false;
    if (!ops_pso(p_add_bias_res_, "add_bias_res_m3")) return false;
    if (!ops_pso(p_gemm_bf16_m3_, "gemm_bf16_tiled_m3")) return false;
    if (!ops_pso(p_rmsnorm_, "rmsnorm_f32_m3")) return false;
    if (!ops_pso(p_rmsnorm_heads_, "rmsnorm_heads_m3")) return false;
    if (!ops_pso(p_layernorm_, "layernorm_f32_m3")) return false;
    if (!ops_pso(p_ihc_broadcast_, "ihc_broadcast_m3")) return false;
    if (!ops_pso(p_ihc_pre_norm_, "ihc_pre_norm_m3")) return false;
    if (!ops_pso(p_ihc_post_add_, "ihc_post_add_m3")) return false;
    if (!ops_pso(p_rmsnorm_ihc_post_add_, "rmsnorm_ihc_post_add_m3")) return false;
    if (!ops_pso(p_ihc_head_collapse_, "ihc_head_collapse_m3")) return false;
    if (!ops_pso(p_engram_gate_add_, "engram_gate_add_m3")) return false;
    if (!ops_pso(p_engram_val_prenorm_, "engram_val_prenorm_m3")) return false;
    if (!ops_pso(p_split_2d_, "split_2d_m3")) return false;
    if (!ops_pso(p_rope_interleaved_, "rope_interleaved_m3")) return false;
    if (!ops_pso(p_kv_append_, "kv_cache_append_m3")) return false;
    if (!ops_pso(p_mla_absorb_q_, "mla_absorb_q_m3")) return false;
    if (!ops_pso(p_mla_flash_attn_, "mla_flash_attn_m3")) return false;
    if (!ops_pso(p_mla_flash_splitk_, "mla_flash_splitk_m3")) return false;
    if (!ops_pso(p_mla_flash_splitk_red_, "mla_flash_splitk_reduce_m3")) return false;
    if (!ops_pso(p_mla_unembed_out_, "mla_unembed_out_m3")) return false;
    if (!ops_pso(p_kda_conv_, "kda_short_conv_silu_m3")) return false;
    if (!ops_pso(p_kda_conv_qkv_, "kda_short_conv_silu_qkv_m3")) return false;
    if (!ops_pso(p_kda_rec_, "kda_recurrent_m3")) return false;
    if (!ops_pso(p_kda_onorm_, "kda_o_norm_gate_m3")) return false;
    if (!ops_pso(p_router_topk_, "router_topk_m3")) return false;
    if (!ops_pso(p_swiglu_, "swiglu_split_m3")) return false;
    if (!ops_pso(p_moe_reduce_, "moe_weighted_reduce_m3")) return false;
    if (!ops_pso(p_add_inplace_, "add_inplace_m3")) return false;
    if (!ops_pso(p_sig_gate_, "sigmoid_gate_mul_m3")) return false;
    if (!ops_pso(p_head_sig_gate_, "head_sigmoid_gate_mul_m3")) return false;
    if (!ops_pso(p_argmax_, "argmax_f32_m3")) return false;
    if (!ops_pso(p_gelu_tanh_, "gelu_tanh_m3")) return false;
    if (!ops_pso(p_gelu_exact_, "gelu_exact_m3")) return false;
    if (!ops_pso(p_vit_rope_2d_, "vit_rope_2d_m3")) return false;
    if (!ops_pso(p_vit_qkv_split_, "vit_qkv_split_m3")) return false;
    if (!ops_pso(p_vit_attn_, "vit_bidir_attn_m3")) return false;
    if (!ops_pso(p_concat_last_, "concat_last_dim_m3")) return false;
    if (!ops_pso(p_hy4_dfly_fuse012_, "hy4_dfly_fuse012_m3")) return false;

    if (!m3_pso(p_affine_q4_gu_, "affine_q4_gate_up_m3")) return false;
    if (!m3_pso(p_affine_q4_down_, "affine_q4_down_m3")) return false;
    if (!m3_pso(p_affine_q3_gu_, "affine_q3_gate_up_m3")) return false;
    if (!m3_pso(p_affine_q3_down_, "affine_q3_down_m3")) return false;
    if (!m3_pso(p_affine_q2_gu_, "affine_q2_gate_up_m3")) return false;
    if (!m3_pso(p_affine_q2_down_, "affine_q2_down_m3")) return false;
    if (!m3_pso(p_jangh3_h32_rows_, "jangh3_h32_rows_m3")) return false;
    if (!m3_pso(p_jangh3_h32_rows_bf16_, "jangh3_h32_rows_bf16_m3")) return false;
    if (!m3_pso(p_jangh3_fused_gu_, "jangh3_fused_gate_up_swiglu_m3")) return false;
    if (!m3_pso(p_jangh3_fused_dn_, "jangh3_fused_down_reduce_m3")) return false;
    if (!m3_pso(p_jangt_rot_, "jangt_rotate_h128_rows")) return false;
    if (!m3_pso(p_jangt_rot_base_bf16_, "jangt_rotate_h128_base_bf16")) return false;
    if (!m3_pso(p_jangt_gemv_, "jangt_gather_gemv_m3")) return false;
    if (!m3_pso(p_jangt_fused_gu_, "jangt_fused_gate_up_swiglu_m3")) return false;
    if (!m3_pso(p_jangt_fused_dn_, "jangt_fused_down_reduce_m3")) return false;
    if (!m3_pso(p_moe_buckets_, "moe_build_buckets_m3")) return false;
    if (!m3_pso(p_moe_buckets16_, "moe_build_buckets16_m3")) return false;
    if (!m3_pso(p_moe_buckets32_, "moe_build_buckets32_m3")) return false;
    if (!m3_pso(p_moe_buckets64_, "moe_build_buckets64_m3")) return false;
    if (!m3_pso(p_affine_q4_grp_gu_, "affine_q4_grouped_gu_m3")) return false;
    if (!m3_pso(p_affine_q4_grp_dn_, "affine_q4_grouped_dn_m3")) return false;
    if (!m3_pso(p_jangh3_grp_gu_, "jangh3_grouped_gate_up_swiglu_m3")) return false;
    if (!m3_pso(p_jangh3_grp_dn_, "jangh3_grouped_down_m3")) return false;
    if (!m3_pso(p_jangt_grp_gu_, "jangt_grouped_gate_up_swiglu_m3")) return false;
    if (!m3_pso(p_jangt_grp_dn_, "jangt_grouped_down_m3")) return false;

    if (ctx_.use_nax_bf16()) {
        std::string m4err;
        p_nax_gemm_bf16_m4_         = ctx_.pso_m4("nax_gemm_bf16_m4", m4err);
        p_nax_gemm_q8_m4_           = ctx_.pso_m4("nax_gemm_affine_q8_m4", m4err);
        p_nax_gemm_q8_bm128_m4_     = ctx_.pso_m4("nax_gemm_affine_q8_bm128_m4", m4err);
        p_nax_gemm_f32_m4_          = ctx_.pso_m4("nax_gemm_f32_m4", m4err);
        p_nax_kda_prep_m4_          = ctx_.pso_m4("kda_chunk32_prep_m4", m4err);
        p_nax_kda_state_m4_         = ctx_.pso_m4("kda_chunk32_state_m4", m4err);
        p_nax_kda_out_m4_           = ctx_.pso_m4("kda_chunk32_out_m4", m4err);
        p_nax_mla_absorb_m4_        = ctx_.pso_m4("nax_mla_absorb_q_m4", m4err);
        p_nax_mla_unembed_m4_       = ctx_.pso_m4("nax_mla_unembed_out_m4", m4err);
        p_nax_mla_flash_prefill_m4_      = ctx_.pso_m4("nax_mla_flash_prefill_m4", m4err);
        p_nax_mla_flash_prefill_bq32_m4_ = ctx_.pso_m4("nax_mla_flash_prefill_bq32_m4", m4err);
        p_nax_mla_flash_prefill_qpin_m4_ = ctx_.pso_m4("nax_mla_flash_prefill_qpin_m4", m4err);
        p_nax_mla_expand_kv_m4_          = ctx_.pso_m4("nax_mla_expand_kv_m4", m4err);
        p_nax_mla_q_to_bf16_m4_          = ctx_.pso_m4("nax_mla_q_f32_to_bf16_hm_m4", m4err);
        p_nax_mla_nonabs_fa2_bq64_m4_    = ctx_.pso_m4("nax_mla_nonabs_fa2_bq64_m4", m4err);
        p_nax_jangh3_grp_gu_m4_          = ctx_.pso_m4("nax_jangh3_grouped_gu_m4", m4err);
        p_nax_jangh3_grp_dn_m4_          = ctx_.pso_m4("nax_jangh3_grouped_dn_m4", m4err);
        p_nax_jangh3_grp_gu_bm32_m4_     = ctx_.pso_m4("nax_jangh3_grouped_gu_bm32_m4", m4err);
        p_nax_jangh3_grp_dn_bm32_m4_     = ctx_.pso_m4("nax_jangh3_grouped_dn_bm32_m4", m4err);
        p_nax_jangh3_grp_dn_bm64_m4_     = ctx_.pso_m4("nax_jangh3_grouped_dn_bm64_m4", m4err);
        p_nax_affine_q4_grp_gu_m4_       = ctx_.pso_m4("nax_affine_q4_grouped_gu_m4", m4err);
        p_nax_affine_q4_grp_dn_m4_       = ctx_.pso_m4("nax_affine_q4_grouped_dn_m4", m4err);
        p_nax_affine_q3_grp_gu_m4_       = ctx_.pso_m4("nax_affine_q3_grouped_gu_m4", m4err);
        p_nax_affine_q3_grp_dn_m4_       = ctx_.pso_m4("nax_affine_q3_grouped_dn_m4", m4err);
        p_nax_affine_q2_grp_gu_m4_       = ctx_.pso_m4("nax_affine_q2_grouped_gu_m4", m4err);
        p_nax_affine_q2_grp_dn_m4_       = ctx_.pso_m4("nax_affine_q2_grouped_dn_m4", m4err);
        p_nax_jangt_grp_gu_m4_           = ctx_.pso_m4("nax_jangt_grouped_gu_m4", m4err);
        p_nax_jangt_grp_dn_m4_           = ctx_.pso_m4("nax_jangt_grouped_dn_m4", m4err);
        p_nax_jangt_grp_gu_bm32_m4_      = ctx_.pso_m4("nax_jangt_grouped_gu_bm32_m4", m4err);
        p_nax_jangt_grp_dn_bm32_m4_      = ctx_.pso_m4("nax_jangt_grouped_dn_bm32_m4", m4err);
        p_nax_jangt_grp_gu_bm64_m4_      = ctx_.pso_m4("nax_jangt_grouped_gu_bm64_m4", m4err);
    }
    return true;
}

id<MTLBuffer> Ops::scratch_bf16_a(size_t bytes) {
    if (!scratch_a_ || [scratch_a_ length] < bytes) {
        size_t alloc_sz = std::max<size_t>(bytes, 16ULL * 1024 * 1024);
        scratch_a_ = ctx_.alloc_shared(alloc_sz);
    }
    return scratch_a_;
}

id<MTLBuffer> Ops::scratch_bf16_w(size_t bytes) {
    if (!scratch_w_ || [scratch_w_ length] < bytes) {
        size_t alloc_sz = std::max<size_t>(bytes, 64ULL * 1024 * 1024);
        scratch_w_ = ctx_.alloc_shared(alloc_sz);
    }
    return scratch_w_;
}

void Ops::embed(id<MTLComputeCommandEncoder> enc, const QuantMatrix& emb,
                id<MTLBuffer> tok_ids, uint64_t tok_off,
                id<MTLBuffer> out, uint64_t out_off, uint32_t T) {
    uint32_t D = emb.K;
    if (emb.kind == QuantMatrix::AFFINE_Q8) {
        uint32_t gs = emb.group_size;
        [enc setComputePipelineState:p_embed_q8_];
        [enc setBuffer:tok_ids offset:tok_off atIndex:0];
        [enc setBuffer:emb.weight offset:0 atIndex:1];
        [enc setBuffer:emb.scales offset:0 atIndex:2];
        [enc setBuffer:emb.biases offset:0 atIndex:3];
        [enc setBuffer:out offset:out_off atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc setBytes:&gs length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(D / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        [enc setComputePipelineState:p_embed_bf16_];
        [enc setBuffer:tok_ids offset:tok_off atIndex:0];
        [enc setBuffer:emb.weight offset:0 atIndex:1];
        [enc setBuffer:out offset:out_off atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::linear(id<MTLComputeCommandEncoder> enc, const QuantMatrix& mat,
                 id<MTLBuffer> x, uint64_t x_off,
                 id<MTLBuffer> y, uint64_t y_off,
                 uint32_t T, bool accum_add, uint32_t nax_threshold) {
    uint32_t N = mat.N, K = mat.K;

    // Fast GEMM path for prefill / vision / speculative verify (T >= nax_threshold, BF16 or Q8!)
    // Uses M5 NAX Metal 4.0 MPP (on-chip zero-dequant `nax_gemm_affine_q8_m4` for Q8, direct
    // `nax_gemm_bf16_m4` for BF16, both with native accum_add!) or portable M3 tiled GEMM!
    bool use_m4_q8 = (T >= std::max(nax_threshold, 24u)) && (mat.kind == QuantMatrix::AFFINE_Q8) &&
                     p_nax_gemm_q8_m4_ && ctx_.use_nax_bf16();
    if (use_m4_q8) {
        struct {
            uint32_t M, N, K;
            uint32_t x_is_bf16, y_is_bf16, has_bias, group_size, scales_is_bf16;
        } gp = {T, N, K, 0u, accum_add ? 2u : 0u, mat.bias ? 1u : 0u, mat.group_size, 1u};
        static const bool opt_bm128 = (getenv("BE_Q8_BM128") && getenv("BE_Q8_BM128")[0] == '1');
        const bool use_bm128 = (opt_bm128 && T >= 128u && mat.group_size == 64u && p_nax_gemm_q8_bm128_m4_ != nil);
        [enc setComputePipelineState:(use_bm128 ? p_nax_gemm_q8_bm128_m4_ : p_nax_gemm_q8_m4_)];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:mat.weight offset:0 atIndex:1];
        [enc setBuffer:mat.scales offset:0 atIndex:2];
        [enc setBuffer:mat.biases offset:0 atIndex:3];
        [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, use_bm128 ? ((T + 127u) / 128u) : ((T + 63u) / 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_int8_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Fast M5 NAX GEMM for F32 weights (e.g. Ling-3.3 FP32 MoE router -> ~20x faster prefill!)
    if (T >= std::max(nax_threshold, 24u) && mat.kind == QuantMatrix::F32 &&
        p_nax_gemm_f32_m4_ && ctx_.use_nax_bf16()) {
        struct {
            uint32_t M, N, K;
            uint32_t x_is_bf16, y_is_bf16, has_bias, group_size, scales_is_bf16;
        } gp = {T, N, K, 0u, accum_add ? 2u : 0u, mat.bias ? 1u : 0u, 0u, 1u};
        [enc setComputePipelineState:p_nax_gemm_f32_m4_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:mat.weight offset:0 atIndex:1];
        [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    bool can_gemm = (T >= nax_threshold) &&
                    ((mat.kind == QuantMatrix::BF16) ||
                     (!accum_add && mat.kind == QuantMatrix::AFFINE_Q8)) &&
                    ((uint64_t)N * K * 2ULL <= 768ULL * 1024 * 1024);
    if (can_gemm && !(accum_add && !(p_nax_gemm_bf16_m4_ && ctx_.use_nax_bf16()))) {
        // 1. Cast x [T, K] f32 -> bf16 scratch
        uint32_t x_elems = T * K;
        id<MTLBuffer> a_bf16 = scratch_bf16_a((size_t)x_elems * 2ULL);
        [enc setComputePipelineState:p_f32_to_bf16_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:a_bf16 offset:0 atIndex:1];
        [enc setBytes:&x_elems length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(x_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

        // 2. Weight BF16 buffer (zero-copy if already BF16, or fast GPU Q8->BF16 dequant for M3 fallback!)
        id<MTLBuffer> w_bf16 = mat.weight;
        if (mat.kind == QuantMatrix::AFFINE_Q8) {
            w_bf16 = scratch_bf16_w((size_t)N * K * 2ULL);
            uint32_t gs = mat.group_size;
            [enc setComputePipelineState:p_dequant_q8_bf16_];
            [enc setBuffer:mat.weight offset:0 atIndex:0];
            [enc setBuffer:mat.scales offset:0 atIndex:1];
            [enc setBuffer:mat.biases offset:0 atIndex:2];
            [enc setBuffer:w_bf16 offset:0 atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc setBytes:&gs length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(K / 4u, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }

        // 3. Dispatch M5 NAX Metal 4.0 MPP `nax_gemm_bf16_m4` OR portable M3 tiled GEMM!
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (p_nax_gemm_bf16_m4_ && ctx_.use_nax_bf16()) {
            struct {
                uint32_t M, N, K;
                uint32_t x_is_bf16, y_is_bf16, has_bias, group_size, scales_is_bf16;
            } gp = {T, N, K, 1u, accum_add ? 2u : 0u, mat.bias ? 1u : 0u, 0u, 1u};
            [enc setComputePipelineState:p_nax_gemm_bf16_m4_];
            [enc setBuffer:a_bf16 offset:0 atIndex:0];
            [enc setBuffer:w_bf16 offset:0 atIndex:1];
            [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
            return;
        } else {
            [enc setComputePipelineState:p_gemm_bf16_m3_];
            [enc setBuffer:a_bf16 offset:0 atIndex:0];
            [enc setBuffer:w_bf16 offset:0 atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&T length:4 atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (T + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }

        if (mat.bias) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t hb = 1, hr = 0;
            [enc setComputePipelineState:p_add_bias_res_];
            [enc setBuffer:y offset:y_off atIndex:0];
            [enc setBuffer:mat.bias offset:0 atIndex:1];
            [enc setBuffer:dummy_ offset:0 atIndex:2];
            [enc setBytes:&T length:4 atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&hb length:4 atIndex:5];
            [enc setBytes:&hr length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(N, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    // Fast Decode / Small-T GEMV path (zero dequant staging, single dispatch!)
    LinearParamsGPU p = {T, N, K, mat.group_size, mat.bias ? 1u : 0u, accum_add ? 1u : 0u};
    static const bool disable_mt_gemv = (getenv("BE_DISABLE_MT_GEMV") && getenv("BE_DISABLE_MT_GEMV")[0] == '1');
    MTLSize grid = MTLSizeMake((N + 7u) / 8u, T, 1);
    MTLSize tg   = MTLSizeMake(64, 1, 1);

    if (mat.kind == QuantMatrix::AFFINE_Q8) {
        if (!disable_mt_gemv && T >= 2 && T <= 8 && (K & 15u) == 0u && mat.group_size >= 16u) {
            [enc setComputePipelineState:p_lin_q8_mt_];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:mat.weight offset:0 atIndex:1];
            [enc setBuffer:mat.scales offset:0 atIndex:2];
            [enc setBuffer:mat.biases offset:0 atIndex:3];
            [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_lin_q8_];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:mat.weight offset:0 atIndex:1];
            [enc setBuffer:mat.scales offset:0 atIndex:2];
            [enc setBuffer:mat.biases offset:0 atIndex:3];
            [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (mat.kind == QuantMatrix::BF16) {
        if (!disable_mt_gemv && T >= 2 && T <= 8 && (K & 3u) == 0u) {
            [enc setComputePipelineState:p_lin_bf16_mt_];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:mat.weight offset:0 atIndex:1];
            [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_lin_bf16_];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:mat.weight offset:0 atIndex:1];
            [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    } else {
        [enc setComputePipelineState:p_lin_f32_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:mat.weight offset:0 atIndex:1];
        [enc setBuffer:(mat.bias ? mat.bias : dummy_) offset:0 atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::linear_multi(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t T,
                       const QuantMatrix* const* mats, id<MTLBuffer> const* outs, uint32_t count) {
    bool can_fuse = (T == 1u && count >= 2u && count <= 6u && p_lin_q8_multi6_ != nil);
    uint32_t K0 = count ? mats[0]->K : 0u;
    uint32_t gs0 = count ? mats[0]->group_size : 0u;
    if (can_fuse && ((K0 & 15u) != 0u || gs0 < 16u)) can_fuse = false;
    for (uint32_t i = 0; can_fuse && i < count; ++i) {
        const QuantMatrix& m = *mats[i];
        if (m.kind != QuantMatrix::AFFINE_Q8 || m.K != K0 || m.group_size != gs0 || m.bias != nil) {
            can_fuse = false;
        }
    }
    if (!can_fuse) {
        for (uint32_t i = 0; i < count; ++i) linear(enc, *mats[i], x, 0, outs[i], 0, T, false);
        return;
    }
    struct {
        uint32_t K, gs, n_proj;
        uint32_t N[6];
        uint32_t tg_end[6];
    } mp{};
    mp.K = K0; mp.gs = gs0; mp.n_proj = count;
    uint32_t acc_tg = 0u;
    for (uint32_t i = 0; i < 6u; ++i) {
        if (i < count) {
            mp.N[i] = mats[i]->N;
            acc_tg += (mats[i]->N + 7u) / 8u;
            mp.tg_end[i] = acc_tg;
        } else {
            mp.N[i] = 0u;
            mp.tg_end[i] = acc_tg;
        }
    }
    [enc setComputePipelineState:p_lin_q8_multi6_];
    [enc setBuffer:x offset:0 atIndex:0];
    for (uint32_t i = 0; i < 6u; ++i) {
        uint32_t si = (i < count) ? i : 0u;
        [enc setBuffer:mats[si]->weight offset:0 atIndex:1u + i];
        [enc setBuffer:mats[si]->scales offset:0 atIndex:7u + i];
        [enc setBuffer:mats[si]->biases offset:0 atIndex:13u + i];
        [enc setBuffer:outs[si]         offset:0 atIndex:19u + i];
    }
    [enc setBytes:&mp length:sizeof(mp) atIndex:25];
    [enc dispatchThreadgroups:MTLSizeMake(acc_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::rmsnorm(id<MTLComputeCommandEncoder> enc,
                  id<MTLBuffer> x, uint64_t x_off,
                  id<MTLBuffer> w, uint64_t w_off, bool w_is_f32,
                  id<MTLBuffer> out, uint64_t out_off,
                  uint32_t rows, uint32_t D, float eps) {
    uint32_t wf = w_is_f32 ? 1u : 0u;
    [enc setComputePipelineState:p_rmsnorm_];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:w offset:w_off atIndex:1];
    [enc setBuffer:out offset:out_off atIndex:2];
    [enc setBytes:&D length:4 atIndex:3];
    [enc setBytes:&eps length:4 atIndex:4];
    [enc setBytes:&wf length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::rmsnorm_heads(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x, uint64_t x_off,
                        id<MTLBuffer> w, uint64_t w_off, bool per_head_w,
                        id<MTLBuffer> out, uint64_t out_off,
                        uint32_t T, uint32_t H, uint32_t D, float eps) {
    uint32_t ph = per_head_w ? 1u : 0u;
    [enc setComputePipelineState:p_rmsnorm_heads_];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:w offset:w_off atIndex:1];
    [enc setBuffer:out offset:out_off atIndex:2];
    [enc setBytes:&H length:4 atIndex:3];
    [enc setBytes:&D length:4 atIndex:4];
    [enc setBytes:&eps length:4 atIndex:5];
    [enc setBytes:&ph length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::layernorm(id<MTLComputeCommandEncoder> enc,
                    id<MTLBuffer> x, uint64_t x_off,
                    id<MTLBuffer> w, uint64_t w_off,
                    id<MTLBuffer> b, uint64_t b_off,
                    id<MTLBuffer> out, uint64_t out_off,
                    uint32_t rows, uint32_t D, float eps) {
    [enc setComputePipelineState:p_layernorm_];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:w offset:w_off atIndex:1];
    [enc setBuffer:b offset:b_off atIndex:2];
    [enc setBuffer:out offset:out_off atIndex:3];
    [enc setBytes:&D length:4 atIndex:4];
    [enc setBytes:&eps length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::ihc_broadcast(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x, uint64_t x_off,
                        id<MTLBuffer> out_hc, uint64_t out_off,
                        uint32_t T, uint32_t D) {
    [enc setComputePipelineState:p_ihc_broadcast_];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:out_hc offset:out_off atIndex:1];
    [enc setBytes:&D length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::ihc_pre_norm(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_hc, id<MTLBuffer> hc_fn, id<MTLBuffer> hc_base,
                       id<MTLBuffer> hc_scale, id<MTLBuffer> norm_w,
                       id<MTLBuffer> u_out, id<MTLBuffer> g_post,
                       uint32_t T, uint32_t D, float rms_eps, float hc_eps, float hc_mag, float norm_eps) {
    IhcParamsGPU p = {D, rms_eps, hc_eps, hc_mag, norm_eps};
    [enc setComputePipelineState:p_ihc_pre_norm_];
    [enc setBuffer:x_hc offset:0 atIndex:0];
    [enc setBuffer:hc_fn offset:0 atIndex:1];
    [enc setBuffer:hc_base offset:0 atIndex:2];
    [enc setBuffer:hc_scale offset:0 atIndex:3];
    [enc setBuffer:norm_w offset:0 atIndex:4];
    [enc setBuffer:u_out offset:0 atIndex:5];
    [enc setBuffer:g_post offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::ihc_post_add(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_hc, id<MTLBuffer> y, id<MTLBuffer> g_post,
                       uint32_t T, uint32_t D) {
    [enc setComputePipelineState:p_ihc_post_add_];
    [enc setBuffer:x_hc offset:0 atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc setBuffer:g_post offset:0 atIndex:2];
    [enc setBytes:&D length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::rmsnorm_ihc_post_add(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> x_hc, id<MTLBuffer> a, id<MTLBuffer> b_opt,
                               id<MTLBuffer> norm_w, id<MTLBuffer> g_post,
                               uint32_t T, uint32_t D, float eps) {
    uint32_t has_add = b_opt ? 1u : 0u;
    [enc setComputePipelineState:p_rmsnorm_ihc_post_add_];
    [enc setBuffer:x_hc offset:0 atIndex:0];
    [enc setBuffer:a offset:0 atIndex:1];
    [enc setBuffer:(b_opt ? b_opt : dummy_) offset:0 atIndex:2];
    [enc setBuffer:norm_w offset:0 atIndex:3];
    [enc setBuffer:g_post offset:0 atIndex:4];
    [enc setBytes:&D length:4 atIndex:5];
    [enc setBytes:&eps length:4 atIndex:6];
    [enc setBytes:&has_add length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::ihc_head_collapse(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> x_hc, id<MTLBuffer> hc_fn, id<MTLBuffer> hc_base,
                            id<MTLBuffer> hc_scale, id<MTLBuffer> norm_w,
                            id<MTLBuffer> out, uint32_t T, uint32_t D,
                            float rms_eps, float hc_eps, float norm_eps) {
    IhcParamsGPU p = {D, rms_eps, hc_eps, 0.0f, norm_eps};
    [enc setComputePipelineState:p_ihc_head_collapse_];
    [enc setBuffer:x_hc offset:0 atIndex:0];
    [enc setBuffer:hc_fn offset:0 atIndex:1];
    [enc setBuffer:hc_base offset:0 atIndex:2];
    [enc setBuffer:hc_scale offset:0 atIndex:3];
    [enc setBuffer:norm_w offset:0 atIndex:4];
    [enc setBuffer:out offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::engram_val_prenorm(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> vk_out, id<MTLBuffer> pre_gamma,
                             uint32_t T, uint32_t D, float eps) {
    [enc setComputePipelineState:p_engram_val_prenorm_];
    [enc setBuffer:vk_out offset:0 atIndex:0];
    [enc setBuffer:pre_gamma offset:0 atIndex:1];
    [enc setBytes:&D length:4 atIndex:2];
    [enc setBytes:&eps length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::engram_gate_add(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> hidden_hc, id<MTLBuffer> vk_out,
                          id<MTLBuffer> norm_k, id<MTLBuffer> norm_q,
                          id<MTLBuffer> hc_scales, id<MTLBuffer> mask,
                          uint32_t T, uint32_t D, float eps) {
    [enc setComputePipelineState:p_engram_gate_add_];
    [enc setBuffer:hidden_hc offset:0 atIndex:0];
    [enc setBuffer:vk_out offset:0 atIndex:1];
    [enc setBuffer:norm_k offset:0 atIndex:2];
    [enc setBuffer:norm_q offset:0 atIndex:3];
    [enc setBuffer:hc_scales offset:0 atIndex:4];
    [enc setBuffer:mask offset:0 atIndex:5];
    [enc setBytes:&T length:4 atIndex:6];
    [enc setBytes:&D length:4 atIndex:7];
    [enc setBytes:&eps length:4 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::split_2d(id<MTLComputeCommandEncoder> enc,
                   id<MTLBuffer> src, id<MTLBuffer> a, id<MTLBuffer> b,
                   uint32_t T, uint32_t A, uint32_t B) {
    [enc setComputePipelineState:p_split_2d_];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:a offset:0 atIndex:1];
    [enc setBuffer:b offset:0 atIndex:2];
    [enc setBytes:&A length:4 atIndex:3];
    [enc setBytes:&B length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(A + B, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::rope_interleaved(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> x, uint64_t x_off,
                           uint32_t T, uint32_t H, uint32_t head_stride,
                           uint32_t rope_offset, uint32_t rope_dim,
                           uint32_t pos_offset, float theta) {
    RopeParamsGPU p = {T, H, head_stride, rope_offset, rope_dim, pos_offset, theta};
    [enc setComputePipelineState:p_rope_interleaved_];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(rope_dim / 2u, H, T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::kv_cache_append(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> c_kv, id<MTLBuffer> k_pe,
                          id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                          id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                          uint32_t T, uint32_t kv_dim, uint32_t pe_dim,
                          uint32_t write_pos, uint32_t max_seq, bool is_ring, bool quant_q8) {
    KvWriteParamsGPU p = {T, kv_dim, pe_dim, write_pos, max_seq, is_ring ? 1u : 0u, quant_q8 ? 1u : 0u};
    [enc setComputePipelineState:p_kv_append_];
    [enc setBuffer:c_kv offset:0 atIndex:0];
    [enc setBuffer:k_pe offset:0 atIndex:1];
    [enc setBuffer:(cache_ckv_bf16 ? cache_ckv_bf16 : dummy_) offset:0 atIndex:2];
    [enc setBuffer:(cache_ckv_q8   ? cache_ckv_q8   : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(cache_ckv_sc   ? cache_ckv_sc   : dummy_) offset:0 atIndex:4];
    [enc setBuffer:cache_kpe_bf16 offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::mla_absorb_q(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> q_full, id<MTLBuffer> kv_b_bf16, id<MTLBuffer> q_abs,
                       uint32_t T, uint32_t H, uint32_t nope_dim, uint32_t v_dim,
                       uint32_t kv_dim, uint32_t q_stride) {
    MlaProjParamsGPU p = {T, H, nope_dim, v_dim, kv_dim, q_stride};
    static const bool disable_nax_mla = (std::getenv("BE_DISABLE_NAX_MLA") != nullptr &&
                                         std::getenv("BE_DISABLE_NAX_MLA")[0] == '1');
    if (!disable_nax_mla && T >= 16u && p_nax_mla_absorb_m4_ && ctx_.use_nax_bf16() &&
        (kv_dim % 64u) == 0u && (nope_dim % 64u) == 0u) {
        [enc setComputePipelineState:p_nax_mla_absorb_m4_];
        [enc setBuffer:q_full offset:0 atIndex:0];
        [enc setBuffer:kv_b_bf16 offset:0 atIndex:1];
        [enc setBuffer:q_abs offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kv_dim / 64u, (T + 63u) / 64u, H)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    [enc setComputePipelineState:p_mla_absorb_q_];
    [enc setBuffer:q_full offset:0 atIndex:0];
    [enc setBuffer:kv_b_bf16 offset:0 atIndex:1];
    [enc setBuffer:q_abs offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(kv_dim / 4u, H, T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::ensure_mla_splitk(uint32_t total_splits) {
    size_t o_bytes = size_t(total_splits) * 512u * sizeof(float);
    size_t m_bytes = size_t(total_splits) * sizeof(float);
    if (!mla_part_O_ || [mla_part_O_ length] < o_bytes) {
        mla_part_O_ = ctx_.alloc_private(std::max<size_t>(o_bytes, 4ULL * 1024 * 1024));
    }
    if (!mla_part_m_ || [mla_part_m_ length] < m_bytes) {
        mla_part_m_ = ctx_.alloc_private(std::max<size_t>(m_bytes, 64ULL * 1024));
    }
    if (!mla_part_l_ || [mla_part_l_ length] < m_bytes) {
        mla_part_l_ = ctx_.alloc_private(std::max<size_t>(m_bytes, 64ULL * 1024));
    }
}

void Ops::mla_flash_attn(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> q_abs, id<MTLBuffer> q_full,
                         id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                         id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                         id<MTLBuffer> sink_param, id<MTLBuffer> sparse_idx,
                         id<MTLBuffer> out_lat,
                         uint32_t T, uint32_t H, uint32_t kv_dim, uint32_t pe_dim,
                         uint32_t q_stride, uint32_t rope_offset, uint32_t q_pos0,
                         uint32_t kv_len, uint32_t max_seq, uint32_t swa_window,
                         bool quant_q8, bool has_sink, bool use_sparse, uint32_t sparse_k,
                         float scale) {
    MlaAttnParamsGPU p = {
        T, H, kv_dim, pe_dim, q_stride, rope_offset, q_pos0, kv_len, max_seq,
        swa_window, quant_q8 ? 1u : 0u, has_sink ? 1u : 0u, use_sparse ? 1u : 0u, sparse_k, scale
    };
    static const bool disable_nax_mla = (std::getenv("BE_DISABLE_NAX_MLA") != nullptr &&
                                         std::getenv("BE_DISABLE_NAX_MLA")[0] == '1');
    static const bool disable_splitk = (std::getenv("BE_DISABLE_MLA_SPLITK") != nullptr &&
                                        std::getenv("BE_DISABLE_MLA_SPLITK")[0] == '1');

    // Path 1: M5 NAX Batched Flash-MLA Prefill (Q-pinned BQ=16 eliminates 128x-512x Q DRAM reads!)
    if (!disable_nax_mla && !use_sparse && T >= 16u && kv_dim == 512u && pe_dim == 64u &&
        p_nax_mla_flash_prefill_m4_ && ctx_.use_nax_bf16()) {
        static const bool opt_qpin = (getenv("BE_MLA_QPIN") && getenv("BE_MLA_QPIN")[0] == '1');
        static const bool disable_bq32 = (getenv("BE_DISABLE_MLA_BQ32") && getenv("BE_DISABLE_MLA_BQ32")[0] == '1');
        const bool use_qpin = (opt_qpin && p_nax_mla_flash_prefill_qpin_m4_ != nil);
        const bool use_bq32 = (!use_qpin && !disable_bq32 && T >= 32u && p_nax_mla_flash_prefill_bq32_m4_ != nil);
        [enc setComputePipelineState:(use_qpin ? p_nax_mla_flash_prefill_qpin_m4_
                                               : (use_bq32 ? p_nax_mla_flash_prefill_bq32_m4_ : p_nax_mla_flash_prefill_m4_))];
        [enc setBuffer:q_abs offset:0 atIndex:0];
        [enc setBuffer:q_full offset:0 atIndex:1];
        [enc setBuffer:(cache_ckv_bf16 ? cache_ckv_bf16 : dummy_) offset:0 atIndex:2];
        [enc setBuffer:(cache_ckv_q8   ? cache_ckv_q8   : dummy_) offset:0 atIndex:3];
        [enc setBuffer:(cache_ckv_sc   ? cache_ckv_sc   : dummy_) offset:0 atIndex:4];
        [enc setBuffer:cache_kpe_bf16 offset:0 atIndex:5];
        [enc setBuffer:(sink_param ? sink_param : dummy_) offset:0 atIndex:6];
        [enc setBuffer:out_lat offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        uint32_t gy = use_bq32 ? ((T + 31u) / 32u) : ((T + 15u) / 16u);
        [enc dispatchThreadgroups:MTLSizeMake(H, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Path 2: Split-K Flash-MLA Decode (parallelizes long KV across all GPU cores!)
    uint32_t eff_k = kv_len;
    if (swa_window > 0u && eff_k > swa_window) eff_k = swa_window;
    if (!disable_splitk && !use_sparse && T <= 8u && kv_dim == 512u && pe_dim == 64u &&
        eff_k >= 512u && p_mla_flash_splitk_ && p_mla_flash_splitk_red_) {
        uint32_t num_splits = std::min<uint32_t>(32u, std::max<uint32_t>(4u, (eff_k + 255u) / 256u));
        ensure_mla_splitk(T * H * num_splits);

        [enc setComputePipelineState:p_mla_flash_splitk_];
        [enc setBuffer:q_abs offset:0 atIndex:0];
        [enc setBuffer:q_full offset:0 atIndex:1];
        [enc setBuffer:(cache_ckv_bf16 ? cache_ckv_bf16 : dummy_) offset:0 atIndex:2];
        [enc setBuffer:(cache_ckv_q8   ? cache_ckv_q8   : dummy_) offset:0 atIndex:3];
        [enc setBuffer:(cache_ckv_sc   ? cache_ckv_sc   : dummy_) offset:0 atIndex:4];
        [enc setBuffer:cache_kpe_bf16 offset:0 atIndex:5];
        [enc setBuffer:(sink_param ? sink_param : dummy_) offset:0 atIndex:6];
        [enc setBuffer:mla_part_O_ offset:0 atIndex:7];
        [enc setBuffer:mla_part_m_ offset:0 atIndex:8];
        [enc setBuffer:mla_part_l_ offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc setBytes:&num_splits length:4 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(H, T, num_splits)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_mla_flash_splitk_red_];
        [enc setBuffer:mla_part_O_ offset:0 atIndex:0];
        [enc setBuffer:mla_part_m_ offset:0 atIndex:1];
        [enc setBuffer:mla_part_l_ offset:0 atIndex:2];
        [enc setBuffer:out_lat offset:0 atIndex:3];
        [enc setBytes:&H length:4 atIndex:4];
        [enc setBytes:&T length:4 atIndex:5];
        [enc setBytes:&num_splits length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(H, T, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(2, std::memory_order_relaxed);
        return;
    }

    [enc setComputePipelineState:p_mla_flash_attn_];
    [enc setBuffer:q_abs offset:0 atIndex:0];
    [enc setBuffer:q_full offset:0 atIndex:1];
    [enc setBuffer:(cache_ckv_bf16 ? cache_ckv_bf16 : dummy_) offset:0 atIndex:2];
    [enc setBuffer:(cache_ckv_q8   ? cache_ckv_q8   : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(cache_ckv_sc   ? cache_ckv_sc   : dummy_) offset:0 atIndex:4];
    [enc setBuffer:cache_kpe_bf16 offset:0 atIndex:5];
    [enc setBuffer:(sink_param ? sink_param : dummy_) offset:0 atIndex:6];
    [enc setBuffer:(sparse_idx ? sparse_idx : dummy_) offset:0 atIndex:7];
    [enc setBuffer:out_lat offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::mla_unembed_out(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> attn_lat, id<MTLBuffer> kv_b_bf16, id<MTLBuffer> out,
                          uint32_t T, uint32_t H, uint32_t nope_dim, uint32_t v_dim,
                          uint32_t kv_dim, uint32_t q_stride) {
    MlaProjParamsGPU p = {T, H, nope_dim, v_dim, kv_dim, q_stride};
    static const bool disable_nax_mla = (std::getenv("BE_DISABLE_NAX_MLA") != nullptr &&
                                         std::getenv("BE_DISABLE_NAX_MLA")[0] == '1');
    if (!disable_nax_mla && T >= 16u && p_nax_mla_unembed_m4_ && ctx_.use_nax_bf16() &&
        (v_dim % 64u) == 0u && (kv_dim % 64u) == 0u) {
        [enc setComputePipelineState:p_nax_mla_unembed_m4_];
        [enc setBuffer:attn_lat offset:0 atIndex:0];
        [enc setBuffer:kv_b_bf16 offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(v_dim / 64u, (T + 63u) / 64u, H)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    [enc setComputePipelineState:p_mla_unembed_out_];
    [enc setBuffer:attn_lat offset:0 atIndex:0];
    [enc setBuffer:kv_b_bf16 offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((v_dim + 3u) / 4u, H, T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

bool Ops::mla_prefill_nonabs(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> q_full, id<MTLBuffer> kv_b_bf16,
                             id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                             id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                             id<MTLBuffer> sink_param, id<MTLBuffer> out,
                             uint32_t T, uint32_t H, uint32_t nope_dim, uint32_t pe_dim,
                             uint32_t v_dim, uint32_t kv_dim, uint32_t q_stride,
                             uint32_t q_pos0, uint32_t kv_len, uint32_t max_seq,
                             uint32_t swa_window, bool quant_q8, bool has_sink, float scale) {
    static const bool disable_nax_mla = (std::getenv("BE_DISABLE_NAX_MLA") != nullptr &&
                                         std::getenv("BE_DISABLE_NAX_MLA")[0] == '1');
    static const bool disable_nonabs  = (std::getenv("BE_DISABLE_MLA_NONABS") != nullptr &&
                                         std::getenv("BE_DISABLE_MLA_NONABS")[0] == '1');
    if (disable_nax_mla || disable_nonabs || T < 512u || !ctx_.use_nax_bf16() ||
        !p_nax_mla_expand_kv_m4_ || !p_nax_mla_q_to_bf16_m4_ || !p_nax_mla_nonabs_fa2_bq64_m4_ ||
        kv_dim != 512u || pe_dim != 64u ||
        (nope_dim % 64u) != 0u || (v_dim % 64u) != 0u || nope_dim == 0u || v_dim == 0u || v_dim > 256u) {
        return false;
    }

    uint32_t k_start = (swa_window > 0u && q_pos0 + 1u > swa_window) ? (q_pos0 + 1u - swa_window) : 0u;
    uint32_t k_end = std::min(kv_len, q_pos0 + T);
    if (k_end <= k_start) return false;
    uint32_t k_span = k_end - k_start;
    uint32_t k_span_pad = (k_span + 63u) & ~63u;
    uint32_t T_pad = (T + 63u) & ~63u;

    // Bound K+V scratch to <= 256 MiB while maximizing heads per pass:
    // HY4.1 SWA (k_span<=2560): all 64 heads in 1 pass (147 MiB)!
    // HY4.1 DSA 8K (k_span=8192): all 32 heads in 1 pass (235 MiB)!
    // HY4.1 DSA 32K (k_span=32768): 8 heads/pass (235 MiB)!
    size_t per_head_bytes = (size_t)k_span_pad * (nope_dim + v_dim) * sizeof(uint16_t);
    uint32_t H_grp_max = std::max<uint32_t>(1u, (uint32_t)((256ULL * 1024 * 1024) / std::max<size_t>(per_head_bytes, 1)));
    if (H_grp_max > H) H_grp_max = H;

    size_t q_bytes = (size_t)H * T_pad * q_stride * sizeof(uint16_t);
    size_t k_bytes = (size_t)H_grp_max * k_span_pad * nope_dim * sizeof(uint16_t);
    size_t v_bytes = (size_t)H_grp_max * k_span_pad * v_dim * sizeof(uint16_t);
    if (!mla_q_bf16_ || [mla_q_bf16_ length] < q_bytes) {
        mla_q_bf16_ = ctx_.alloc_private(std::max<size_t>(q_bytes, 16ULL * 1024 * 1024));
    }
    if (!mla_k_exp_ || [mla_k_exp_ length] < k_bytes) {
        mla_k_exp_ = ctx_.alloc_private(std::max<size_t>(k_bytes, 16ULL * 1024 * 1024));
    }
    if (!mla_v_exp_ || [mla_v_exp_ length] < v_bytes) {
        mla_v_exp_ = ctx_.alloc_private(std::max<size_t>(v_bytes, 16ULL * 1024 * 1024));
    }
    if (!mla_q_bf16_ || !mla_k_exp_ || !mla_v_exp_) return false;

    // Transpose & cast q_full [T, H, q_stride] (FP32) -> mla_q_bf16_ [H, T_pad, q_stride] (BF16) ONCE
    {
        struct { uint32_t T, T_pad, H, q_stride; } qp = {T, T_pad, H, q_stride};
        [enc setComputePipelineState:p_nax_mla_q_to_bf16_m4_];
        [enc setBuffer:q_full offset:0 atIndex:0];
        [enc setBuffer:mla_q_bf16_ offset:0 atIndex:1];
        [enc setBytes:&qp length:sizeof(qp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(H, T_pad, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    struct MlaNonAbsParamsGPU {
        uint32_t T, T_pad, H, h0, H_grp, nope_dim, pe_dim, v_dim, kv_dim, q_stride;
        uint32_t q_pos0, kv_len, max_seq, swa_window;
        uint32_t k_start, k_span, k_span_pad, quant_q8, has_sink;
        float    scale;
    };

    for (uint32_t h0 = 0u; h0 < H; h0 += H_grp_max) {
        uint32_t H_grp = std::min(H_grp_max, H - h0);
        MlaNonAbsParamsGPU p = {
            T, T_pad, H, h0, H_grp, nope_dim, pe_dim, v_dim, kv_dim, q_stride,
            q_pos0, kv_len, max_seq, swa_window,
            k_start, k_span, k_span_pad, quant_q8 ? 1u : 0u, has_sink ? 1u : 0u, scale
        };

        // Stage A: Expand c_kv -> K_exp + V_exp for heads [h0, h0 + H_grp) (runs concurrently with q_to_bf16 on h0==0!)
        [enc setComputePipelineState:p_nax_mla_expand_kv_m4_];
        [enc setBuffer:(cache_ckv_bf16 ? cache_ckv_bf16 : dummy_) offset:0 atIndex:0];
        [enc setBuffer:(cache_ckv_q8   ? cache_ckv_q8   : dummy_) offset:0 atIndex:1];
        [enc setBuffer:(cache_ckv_sc   ? cache_ckv_sc   : dummy_) offset:0 atIndex:2];
        [enc setBuffer:kv_b_bf16 offset:0 atIndex:3];
        [enc setBuffer:mla_k_exp_ offset:0 atIndex:4];
        [enc setBuffer:mla_v_exp_ offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((nope_dim + v_dim) / 64u, k_span_pad / 64u, H_grp)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage B: BQ=64 NAX FlashAttention2 directly on Q_bf16 + K_exp + V_exp + Kpe (ZERO Q/K/V TG copies!)
        [enc setComputePipelineState:p_nax_mla_nonabs_fa2_bq64_m4_];
        [enc setBuffer:mla_q_bf16_ offset:0 atIndex:0];
        [enc setBuffer:mla_k_exp_ offset:0 atIndex:1];
        [enc setBuffer:mla_v_exp_ offset:0 atIndex:2];
        [enc setBuffer:cache_kpe_bf16 offset:0 atIndex:3];
        [enc setBuffer:(sink_param ? sink_param : dummy_) offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(H_grp, (T + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (h0 + H_grp < H) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(2, std::memory_order_relaxed);
    }
    return true;
}

void Ops::kda_short_conv_silu(id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> x, id<MTLBuffer> w_bf16,
                              id<MTLBuffer> state, id<MTLBuffer> y,
                              id<MTLBuffer> snap_conv,
                              uint32_t T, uint32_t C, bool save_snaps) {
    uint32_t ss = save_snaps ? 1u : 0u;
    [enc setComputePipelineState:p_kda_conv_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w_bf16 offset:0 atIndex:1];
    [enc setBuffer:state offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBuffer:(snap_conv ? snap_conv : dummy_) offset:0 atIndex:4];
    [enc setBytes:&T length:4 atIndex:5];
    [enc setBytes:&C length:4 atIndex:6];
    [enc setBytes:&ss length:4 atIndex:7];
    [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::kda_short_conv_silu_qkv(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> xq, id<MTLBuffer> xk, id<MTLBuffer> xv,
                                  id<MTLBuffer> wq, id<MTLBuffer> wk, id<MTLBuffer> wv,
                                  id<MTLBuffer> sq, id<MTLBuffer> sk, id<MTLBuffer> sv,
                                  id<MTLBuffer> yq, id<MTLBuffer> yk, id<MTLBuffer> yv,
                                  uint32_t T, uint32_t C) {
    [enc setComputePipelineState:p_kda_conv_qkv_];
    [enc setBuffer:xq offset:0 atIndex:0];  [enc setBuffer:xk offset:0 atIndex:1];  [enc setBuffer:xv offset:0 atIndex:2];
    [enc setBuffer:wq offset:0 atIndex:3];  [enc setBuffer:wk offset:0 atIndex:4];  [enc setBuffer:wv offset:0 atIndex:5];
    [enc setBuffer:sq offset:0 atIndex:6];  [enc setBuffer:sk offset:0 atIndex:7];  [enc setBuffer:sv offset:0 atIndex:8];
    [enc setBuffer:yq offset:0 atIndex:9];  [enc setBuffer:yk offset:0 atIndex:10]; [enc setBuffer:yv offset:0 atIndex:11];
    [enc setBytes:&T length:4 atIndex:12];
    [enc setBytes:&C length:4 atIndex:13];
    [enc dispatchThreads:MTLSizeMake(C, 3, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::kda_recurrent(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
                        id<MTLBuffer> f, id<MTLBuffer> b,
                        id<MTLBuffer> A_log, id<MTLBuffer> dt_bias,
                        id<MTLBuffer> S_state, id<MTLBuffer> out_y,
                        id<MTLBuffer> snap_S,
                        uint32_t T, uint32_t H, uint32_t D, bool save_snaps, float scale) {
    static const bool disable_nax_kda = (getenv("BE_DISABLE_NAX_KDA") && getenv("BE_DISABLE_NAX_KDA")[0] == '1');
    if (!disable_nax_kda && !save_snaps && T >= 64u && D == 128u && ctx_.use_nax_bf16() &&
        p_nax_kda_prep_m4_ && p_nax_kda_state_m4_ && p_nax_kda_out_m4_) {
        uint32_t n_chunks = (T + 31u) / 32u;
        size_t ch = (size_t)n_chunks * H;
        size_t bf_cd = ch * 32ULL * 128ULL * 2ULL;
        size_t f32_cd = ch * 32ULL * 128ULL * 4ULL;
        size_t gend_b = ch * 128ULL * 4ULL;
        size_t attn_b = ch * 32ULL * 32ULL * 2ULL;
        size_t shist_b = ch * 128ULL * 128ULL * 2ULL;
        auto ensure_p = [&](__strong id<MTLBuffer>& buf, size_t need) {
            if (!buf || [buf length] < need) buf = ctx_.alloc_private(need);
        };
        ensure_p(kda_w_, bf_cd);
        ensure_p(kda_u_, f32_cd);
        ensure_p(kda_qdec_, bf_cd);
        ensure_p(kda_kend_, bf_cd);
        ensure_p(kda_gend_, gend_b);
        ensure_p(kda_attn_, attn_b);
        ensure_p(kda_shist_, shist_b);
        ensure_p(kda_vnew_, bf_cd);

        struct { uint32_t T, H, D, n_chunks; float scale; } kp = {T, H, D, n_chunks, scale};
        [enc setComputePipelineState:p_nax_kda_prep_m4_];
        [enc setBuffer:q offset:0 atIndex:0];       [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2];       [enc setBuffer:f offset:0 atIndex:3];
        [enc setBuffer:b offset:0 atIndex:4];       [enc setBuffer:A_log offset:0 atIndex:5];
        [enc setBuffer:dt_bias offset:0 atIndex:6]; [enc setBuffer:kda_w_ offset:0 atIndex:7];
        [enc setBuffer:kda_u_ offset:0 atIndex:8];  [enc setBuffer:kda_qdec_ offset:0 atIndex:9];
        [enc setBuffer:kda_kend_ offset:0 atIndex:10]; [enc setBuffer:kda_gend_ offset:0 atIndex:11];
        [enc setBuffer:kda_attn_ offset:0 atIndex:12]; [enc setBytes:&kp length:sizeof(kp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(n_chunks, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_nax_kda_state_m4_];
        [enc setBuffer:kda_w_ offset:0 atIndex:0];    [enc setBuffer:kda_u_ offset:0 atIndex:1];
        [enc setBuffer:kda_kend_ offset:0 atIndex:2]; [enc setBuffer:kda_gend_ offset:0 atIndex:3];
        [enc setBuffer:S_state offset:0 atIndex:4];   [enc setBuffer:kda_shist_ offset:0 atIndex:5];
        [enc setBuffer:kda_vnew_ offset:0 atIndex:6]; [enc setBytes:&kp length:sizeof(kp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(2, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_nax_kda_out_m4_];
        [enc setBuffer:kda_qdec_ offset:0 atIndex:0]; [enc setBuffer:kda_shist_ offset:0 atIndex:1];
        [enc setBuffer:kda_attn_ offset:0 atIndex:2]; [enc setBuffer:kda_vnew_ offset:0 atIndex:3];
        [enc setBuffer:out_y offset:0 atIndex:4];     [enc setBytes:&kp length:sizeof(kp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_chunks, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(3, std::memory_order_relaxed);
        return;
    }
    KdaParamsGPU p = {T, H, D, save_snaps ? 1u : 0u, scale};
    [enc setComputePipelineState:p_kda_rec_];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:f offset:0 atIndex:3];
    [enc setBuffer:b offset:0 atIndex:4];
    [enc setBuffer:A_log offset:0 atIndex:5];
    [enc setBuffer:dt_bias offset:0 atIndex:6];
    [enc setBuffer:S_state offset:0 atIndex:7];
    [enc setBuffer:out_y offset:0 atIndex:8];
    [enc setBuffer:(snap_S ? snap_S : dummy_) offset:0 atIndex:9];
    [enc setBytes:&p length:sizeof(p) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::kda_o_norm_gate(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> y, id<MTLBuffer> g, id<MTLBuffer> o_norm,
                          id<MTLBuffer> out, uint32_t T, uint32_t H, uint32_t D, float eps) {
    [enc setComputePipelineState:p_kda_onorm_];
    [enc setBuffer:y offset:0 atIndex:0];
    [enc setBuffer:g offset:0 atIndex:1];
    [enc setBuffer:o_norm offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&H length:4 atIndex:4];
    [enc setBytes:&D length:4 atIndex:5];
    [enc setBytes:&eps length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::router_topk(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> logits, id<MTLBuffer> bias,
                      id<MTLBuffer> ids, id<MTLBuffer> wts,
                      uint32_t T, uint32_t E, uint32_t top_k,
                      uint32_t n_group, uint32_t topk_group,
                      bool norm_topk_prob, float scale) {
    RouterParamsGPU p = {T, E, top_k, n_group, topk_group, norm_topk_prob ? 1u : 0u, scale};
    [enc setComputePipelineState:p_router_topk_];
    [enc setBuffer:logits offset:0 atIndex:0];
    [enc setBuffer:bias offset:0 atIndex:1];
    [enc setBuffer:ids offset:0 atIndex:2];
    [enc setBuffer:wts offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::ensure_moe_grouped(uint32_t M, size_t d_tmp_bytes) {
    size_t b_bytes = std::max<size_t>(M, 64u) * 32ULL;
    if (!moe_buckets_ || [moe_buckets_ length] < b_bytes) {
        moe_buckets_ = ctx_.alloc_shared(std::max<size_t>(b_bytes, 64ULL * 1024));
    }
    // MoEBucket16 = 72 bytes; worst case <= M/16 + E <= M + 512 buckets
    size_t b16_bytes = (size_t)(M + 512u) * 72ULL;
    if (!moe_buckets16_ || [moe_buckets16_ length] < b16_bytes) {
        moe_buckets16_ = ctx_.alloc_shared(std::max<size_t>(b16_bytes, 256ULL * 1024));
    }
    // MoEBucket32 = 136 bytes; worst case <= M/32 + E <= M + 512 buckets
    size_t b32_bytes = (size_t)(M + 512u) * 136ULL;
    if (!moe_buckets32_ || [moe_buckets32_ length] < b32_bytes) {
        moe_buckets32_ = ctx_.alloc_shared(std::max<size_t>(b32_bytes, 256ULL * 1024));
    }
    // MoEBucket64 = 264 bytes; worst case <= M/64 + E <= (M/64 + 512) buckets
    size_t b64_bytes = (size_t)(M / 64u + 512u + 64u) * 264ULL;
    if (!moe_buckets64_ || [moe_buckets64_ length] < b64_bytes) {
        moe_buckets64_ = ctx_.alloc_shared(std::max<size_t>(b64_bytes, 256ULL * 1024));
    }
    if (!moe_indirect_) {
        moe_indirect_ = ctx_.alloc_shared(64);
    }
    if (d_tmp_bytes > 0 && (!moe_d_tmp_ || [moe_d_tmp_ length] < d_tmp_bytes)) {
        moe_d_tmp_ = ctx_.alloc_shared(std::max<size_t>(d_tmp_bytes, 4ULL * 1024 * 1024));
    }
}

void Ops::affine_q4_moe(id<MTLComputeCommandEncoder> enc,
                        const QuantMatrix& gate, const QuantMatrix* up, const QuantMatrix& down,
                        id<MTLBuffer> x, id<MTLBuffer> ids, id<MTLBuffer> router_w,
                        id<MTLBuffer> h, id<MTLBuffer> y, id<MTLBuffer> out,
                        uint32_t T, uint32_t top_k, float limit) {
    struct { uint32_t top_k, K, I, fused_gu; float limit; } p{
        top_k, gate.K, down.K, up ? 0u : 1u, limit
    };
    const uint32_t slots = T * top_k;
    if (!y) { // DSpark has no dedicated down-projection scratch.
        ensure_moe_grouped(slots, (size_t)slots * p.K * sizeof(float));
        y = moe_d_tmp_;
    }
    auto bind = [&](const QuantMatrix& mat, NSUInteger idx) {
        [enc setBuffer:mat.weight offset:0 atIndex:idx];
        [enc setBuffer:mat.scales offset:0 atIndex:idx+1];
        [enc setBuffer:mat.biases offset:0 atIndex:idx+2];
    };
    static const bool disable_nax_moe = (getenv("BE_DISABLE_NAX_MOE") && getenv("BE_DISABLE_NAX_MOE")[0] == '1');
    static const bool disable_grp_moe = (getenv("BE_DISABLE_GROUPED_MOE") && getenv("BE_DISABLE_GROUPED_MOE")[0] == '1');
    const uint32_t E_val = gate.E ? gate.E : 512u;

    auto pick_nax_gu = [&](QuantMatrix::Kind k) -> id<MTLComputePipelineState> {
        if (k == QuantMatrix::AFFINE_Q4) return p_nax_affine_q4_grp_gu_m4_;
        if (k == QuantMatrix::AFFINE_Q3) return p_nax_affine_q3_grp_gu_m4_;
        if (k == QuantMatrix::AFFINE_Q2) return p_nax_affine_q2_grp_gu_m4_;
        return nil;
    };
    auto pick_nax_dn = [&](QuantMatrix::Kind k) -> id<MTLComputePipelineState> {
        if (k == QuantMatrix::AFFINE_Q4) return p_nax_affine_q4_grp_dn_m4_;
        if (k == QuantMatrix::AFFINE_Q3) return p_nax_affine_q3_grp_dn_m4_;
        if (k == QuantMatrix::AFFINE_Q2) return p_nax_affine_q2_grp_dn_m4_;
        return nil;
    };
    auto pick_m3_gu = [&](QuantMatrix::Kind k) -> id<MTLComputePipelineState> {
        if (k == QuantMatrix::AFFINE_Q3) return p_affine_q3_gu_;
        if (k == QuantMatrix::AFFINE_Q2) return p_affine_q2_gu_;
        return p_affine_q4_gu_;
    };
    auto pick_m3_dn = [&](QuantMatrix::Kind k) -> id<MTLComputePipelineState> {
        if (k == QuantMatrix::AFFINE_Q3) return p_affine_q3_down_;
        if (k == QuantMatrix::AFFINE_Q2) return p_affine_q2_down_;
        return p_affine_q4_down_;
    };

    id<MTLComputePipelineState> nax_gu = pick_nax_gu(gate.kind);
    id<MTLComputePipelineState> nax_dn = pick_nax_dn(down.kind);

    // Path 1: M5 NAX BM=16 grouped MLX Affine Q4 / Q3 / Q2 MoE (T >= 64 keeps avg bucket fill >= 2!)
    if (!disable_nax_moe && !disable_grp_moe && T >= 64 && E_val <= 512 &&
        (p.K % 64u == 0u) && (p.I % 64u == 0u) &&
        ctx_.use_nax_bf16() && nax_gu && nax_dn && (!up || up->kind == gate.kind)) {
        ensure_moe_grouped(slots, 0);
        uint32_t gx_gu = (p.I + 63u) / 64u;
        uint32_t gx_dn = (p.K + 63u) / 64u;
        [enc setComputePipelineState:p_moe_buckets16_];
        [enc setBuffer:ids offset:0 atIndex:0];
        [enc setBuffer:moe_buckets16_ offset:0 atIndex:1];
        [enc setBuffer:moe_indirect_ offset:0 atIndex:2];
        [enc setBytes:&slots length:4 atIndex:3];
        [enc setBytes:&E_val length:4 atIndex:4];
        [enc setBytes:&gx_gu length:4 atIndex:5];
        [enc setBytes:&gx_dn length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:nax_gu];
        [enc setBuffer:x offset:0 atIndex:0];
        bind(gate, 1);
        bind(up ? *up : gate, 4);
        [enc setBuffer:moe_buckets16_ offset:0 atIndex:7];
        [enc setBuffer:h offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:nax_dn];
        [enc setBuffer:h offset:0 atIndex:0];
        bind(down, 1);
        [enc setBuffer:moe_buckets16_ offset:0 atIndex:4];
        [enc setBuffer:y offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(2, std::memory_order_relaxed);
        moe_weighted_reduce(enc, y, router_w, nil, out, T, top_k, p.K);
        return;
    }

    // Path 2: Portable Metal 3.2 4-slot grouped Affine Q4 MoE (T >= 4)
    if (!disable_grp_moe && T >= 4 && E_val <= 512 &&
        gate.kind == QuantMatrix::AFFINE_Q4 && down.kind == QuantMatrix::AFFINE_Q4 &&
        (!up || up->kind == QuantMatrix::AFFINE_Q4) && p_affine_q4_grp_gu_ && p_affine_q4_grp_dn_) {
        ensure_moe_grouped(slots, 0);
        uint32_t gx_gu = (p.I + 3u) / 4u;
        uint32_t gx_dn = (p.K + 3u) / 4u;
        [enc setComputePipelineState:p_moe_buckets_];
        [enc setBuffer:ids offset:0 atIndex:0];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:1];
        [enc setBuffer:moe_indirect_ offset:0 atIndex:2];
        [enc setBytes:&slots length:4 atIndex:3];
        [enc setBytes:&E_val length:4 atIndex:4];
        [enc setBytes:&gx_gu length:4 atIndex:5];
        [enc setBytes:&gx_dn length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_affine_q4_grp_gu_];
        [enc setBuffer:x offset:0 atIndex:0];
        bind(gate, 1);
        bind(up ? *up : gate, 4);
        [enc setBuffer:moe_buckets_ offset:0 atIndex:7];
        [enc setBuffer:h offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_affine_q4_grp_dn_];
        [enc setBuffer:h offset:0 atIndex:0];
        bind(down, 1);
        [enc setBuffer:moe_buckets_ offset:0 atIndex:4];
        [enc setBuffer:y offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(3, std::memory_order_relaxed);
        moe_weighted_reduce(enc, y, router_w, nil, out, T, top_k, p.K);
        return;
    }

    // Path 3: Single-token / small-batch vectorized GEMV (Q4 / Q3 / Q2!)
    [enc setComputePipelineState:pick_m3_gu(gate.kind)];
    [enc setBuffer:x offset:0 atIndex:0];
    bind(gate, 1);
    bind(up ? *up : gate, 4);
    [enc setBuffer:ids offset:0 atIndex:7];
    [enc setBuffer:h offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((p.I + 3u) / 4u, slots, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:pick_m3_dn(down.kind)];
    [enc setBuffer:h offset:0 atIndex:0];
    bind(down, 1);
    [enc setBuffer:ids offset:0 atIndex:4];
    [enc setBuffer:y offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((p.K + 3u) / 4u, slots, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(2, std::memory_order_relaxed);
    moe_weighted_reduce(enc, y, router_w, nil, out, T, top_k, p.K);
}

void Ops::jangh3_moe(id<MTLComputeCommandEncoder> enc,
                     const QuantMatrix& gate_up, const QuantMatrix& down,
                     id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> router_w,
                     id<MTLBuffer> h_scratch, id<MTLBuffer> y_scratch,
                     id<MTLBuffer> y_out,
                     uint32_t T, uint32_t top_k, float swiglu_lim, bool use_fused) {
    if (gate_up.is_affine_lowbit()) {
        affine_q4_moe(enc, gate_up, nullptr, down, x, expert_ids, router_w,
                      h_scratch, y_scratch, y_out, T, top_k, swiglu_lim);
        return;
    }
    uint32_t K = gate_up.K;
    uint32_t I = gate_up.N / 2u;
    uint32_t M = T * top_k;
    JangH3MoEParamsGPU p = {T, top_k, K, I, swiglu_lim, 0u, 0u};
    static const bool disable_grp = (getenv("BE_DISABLE_GROUPED_MOE") && getenv("BE_DISABLE_GROUPED_MOE")[0] == '1');
    static const bool disable_nax_moe = (getenv("BE_DISABLE_NAX_MOE") && getenv("BE_DISABLE_NAX_MOE")[0] == '1');

    // Path 1: M5 NAX BM=32 (T>=128) or BM=16 grouped JANGH3 MoE with pre-rotated H32 inputs + constant LUT!
    if (!disable_nax_moe && !disable_grp && use_fused && T >= 64 && (K % 64u == 0u) && (I % 64u == 0u) &&
        gate_up.E <= 512 && ctx_.use_nax_bf16() && p_nax_jangh3_grp_gu_m4_ && p_nax_jangh3_grp_dn_m4_) {
        const bool use_bm32 = (T >= 128 && p_moe_buckets32_ && p_nax_jangh3_grp_gu_bm32_m4_ && p_nax_jangh3_grp_dn_bm32_m4_);
        ensure_moe_grouped(M, 0);
        size_t rot_bytes = std::max<size_t>((size_t)T * K, (size_t)M * I) * sizeof(float);
        if (!h32_rot_tmp_ || [h32_rot_tmp_ length] < rot_bytes) {
            h32_rot_tmp_ = ctx_.alloc_shared(std::max<size_t>(rot_bytes, 16ULL * 1024 * 1024));
        }
        uint32_t gx_gu = (I + 63u) / 64u;
        uint32_t gx_dn = (K + 63u) / 64u;
        uint32_t E_val = gate_up.E ? gate_up.E : 512u;
        id<MTLBuffer> bk_buf = use_bm32 ? moe_buckets32_ : moe_buckets16_;
        [enc setComputePipelineState:(use_bm32 ? p_moe_buckets32_ : p_moe_buckets16_)];
        [enc setBuffer:expert_ids offset:0 atIndex:0];
        [enc setBuffer:bk_buf offset:0 atIndex:1];
        [enc setBuffer:moe_indirect_ offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc setBytes:&E_val length:4 atIndex:4];
        [enc setBytes:&gx_gu length:4 atIndex:5];
        [enc setBytes:&gx_dn length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Pre-rotate x [T, K] with H32 ONCE (eliminates 24x redundant H32 per bucket!)
        [enc setComputePipelineState:p_jangh3_h32_rows_];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:h32_rot_tmp_ offset:0 atIndex:1];
        [enc setBytes:&K length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(K / 32u, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:(use_bm32 ? p_nax_jangh3_grp_gu_bm32_m4_ : p_nax_jangh3_grp_gu_m4_)];
        [enc setBuffer:h32_rot_tmp_ offset:0 atIndex:0];
        [enc setBuffer:gate_up.weight offset:0 atIndex:1];
        [enc setBuffer:gate_up.scales offset:0 atIndex:2];
        [enc setBuffer:bk_buf offset:0 atIndex:3];
        [enc setBuffer:h_scratch offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Pre-rotate h_scratch [M, I] with H32 ONCE before down_proj!
        [enc setComputePipelineState:p_jangh3_h32_rows_];
        [enc setBuffer:h_scratch offset:0 atIndex:0];
        [enc setBuffer:h32_rot_tmp_ offset:0 atIndex:1];
        [enc setBytes:&I length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(I / 32u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:(use_bm32 ? p_nax_jangh3_grp_dn_bm32_m4_ : p_nax_jangh3_grp_dn_m4_)];
        [enc setBuffer:h32_rot_tmp_ offset:0 atIndex:0];
        [enc setBuffer:down.weight offset:0 atIndex:1];
        [enc setBuffer:down.scales offset:0 atIndex:2];
        [enc setBuffer:bk_buf offset:0 atIndex:3];
        [enc setBuffer:y_scratch offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(3, std::memory_order_relaxed);
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(2, std::memory_order_relaxed);
        moe_weighted_reduce(enc, y_scratch, router_w, nil, y_out, T, top_k, K);
        return;
    }

    // Path 2: Portable Metal 3.2 4-slot grouped JANGH3 kernel (K <= 1536)
    if (!disable_grp && use_fused && T >= 64 && K <= 1536 && I <= 1536 && gate_up.E <= 512) {
        ensure_moe_grouped(M, 0);
        uint32_t gx_gu = (I + 15u) / 16u;
        uint32_t gx_dn = (K + 15u) / 16u;
        uint32_t E_val = gate_up.E ? gate_up.E : 512u;
        [enc setComputePipelineState:p_moe_buckets_];
        [enc setBuffer:expert_ids offset:0 atIndex:0];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:1];
        [enc setBuffer:moe_indirect_ offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc setBytes:&E_val length:4 atIndex:4];
        [enc setBytes:&gx_gu length:4 atIndex:5];
        [enc setBytes:&gx_dn length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_jangh3_grp_gu_];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:gate_up.weight offset:0 atIndex:1];
        [enc setBuffer:gate_up.scales offset:0 atIndex:2];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:3];
        [enc setBuffer:h_scratch offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_jangh3_grp_dn_];
        [enc setBuffer:h_scratch offset:0 atIndex:0];
        [enc setBuffer:down.weight offset:0 atIndex:1];
        [enc setBuffer:down.scales offset:0 atIndex:2];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:3];
        [enc setBuffer:y_scratch offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(3, std::memory_order_relaxed);

        moe_weighted_reduce(enc, y_scratch, router_w, nil, y_out, T, top_k, K);
        return;
    }

    // Pass 1: ULTRA-FAST Hadamard-Dual Coalesced Gate+Up+ClampedSwiGLU (128 threads = 16 rows/TG)
    [enc setComputePipelineState:p_jangh3_fused_gu_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:gate_up.weight offset:0 atIndex:1];
    [enc setBuffer:gate_up.scales offset:0 atIndex:2];
    [enc setBuffer:expert_ids offset:0 atIndex:3];
    [enc setBuffer:h_scratch offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, T * top_k, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

    // Pass 2: ULTRA-FAST Parallel Per-Slot Hadamard-Dual Down Projection -> y_scratch[T, top_k, K]
    (void)use_fused;
    [enc setComputePipelineState:p_jangh3_fused_dn_];
    [enc setBuffer:h_scratch offset:0 atIndex:0];
    [enc setBuffer:down.weight offset:0 atIndex:1];
    [enc setBuffer:down.scales offset:0 atIndex:2];
    [enc setBuffer:expert_ids offset:0 atIndex:3];
    [enc setBuffer:router_w offset:0 atIndex:4];
    [enc setBuffer:y_scratch offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((K + 15u) / 16u, T * top_k, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

    // Pass 3: Fast router-weighted reduction [T, top_k, K] -> [T, K] (0.01ms)
    moe_weighted_reduce(enc, y_scratch, router_w, nil, y_out, T, top_k, K);
}

static JangTProjParamsGPU make_jt_params(const QuantMatrix& mat, uint32_t T, uint32_t top_k, float swiglu_lim) {
    JangTProjParamsGPU p{};
    p.T = T; p.top_k = top_k; p.N = mat.N; p.K = mat.K; p.words_per_row = mat.words_per_row;
    jangt_code_stats(mat.jt_kbits, p.k_mode, p.mult, p.mu0, p.mu1, p.isd0, p.isd1);
    p.has_cs = mat.jt_cs ? 1u : 0u;
    p.n_out = mat.jt_n_out;
    p.x_is_bf16 = 0u; p.y_is_bf16 = 0u;
    p.swiglu_lim = swiglu_lim;
    return p;
}

void Ops::jangt_moe(id<MTLComputeCommandEncoder> enc,
                    const QuantMatrix& gate, const QuantMatrix& up, const QuantMatrix& down,
                    id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> router_w,
                    id<MTLBuffer> xr_g_buf, id<MTLBuffer> xr_u_buf, id<MTLBuffer> xr_d_buf,
                    id<MTLBuffer> h_buf, id<MTLBuffer> g_buf, id<MTLBuffer> u_buf, id<MTLBuffer> d_buf,
                    id<MTLBuffer> y_out,
                    uint32_t T, uint32_t top_k, float swiglu_lim, bool use_fused) {
    uint32_t M = T * top_k;
    if (gate.is_affine_lowbit()) {
        affine_q4_moe(enc, gate, &up, down, x, expert_ids, router_w,
                      h_buf, d_buf, y_out, T, top_k, swiglu_lim);
        return;
    }
    JangTProjParamsGPU pg = make_jt_params(gate, T, top_k, swiglu_lim);
    JangTProjParamsGPU pu = make_jt_params(up,   T, top_k, swiglu_lim);
    const bool down_is_jangh3 = (down.kind == QuantMatrix::JANGH3);
    JangTProjParamsGPU pd = down_is_jangh3 ? JangTProjParamsGPU{} : make_jt_params(down, T, top_k, 0.0f);
    if (down_is_jangh3) {
        pd.T = T; pd.top_k = top_k; pd.N = down.N; pd.K = down.K;
    }

    // Decide NAX path BEFORE H128 rotation so BM=32 NAX can use 2x smaller BF16 rotated intermediates!
    static const bool disable_grp_jt = (getenv("BE_DISABLE_GROUPED_MOE") && getenv("BE_DISABLE_GROUPED_MOE")[0] == '1');
    static const bool disable_nax_jt = (getenv("BE_DISABLE_NAX_MOE") && getenv("BE_DISABLE_NAX_MOE")[0] == '1');
    const bool use_nax_jt = (!disable_nax_jt && !disable_grp_jt && use_fused && T >= 64 &&
                             (pg.K % 64u == 0u) && (pd.K % 64u == 0u) && (!down_is_jangh3 || (pd.N % 64u == 0u)) &&
                             gate.E <= 512 && ctx_.use_nax_bf16() && p_nax_jangt_grp_gu_m4_ &&
                             (down_is_jangh3 ? (p_nax_jangh3_grp_dn_m4_ != nil && p_jangh3_h32_rows_ != nil)
                                             : (p_nax_jangt_grp_dn_m4_ != nil)));
    const bool use_grouped_jt = (!use_nax_jt && !disable_grp_jt && use_fused && T >= 2 && gate.E <= 512);
    const bool use_bm64_jt = (use_nax_jt && T >= 256 && pg.K >= 2048u && down_is_jangh3 && p_moe_buckets64_ &&
                              p_nax_jangt_grp_gu_bm64_m4_ != nil && p_nax_jangh3_grp_dn_bm64_m4_ != nil);
    const bool use_bm32_jt = (!use_bm64_jt && use_nax_jt && T >= 128 && p_moe_buckets32_ && p_nax_jangt_grp_gu_bm32_m4_ &&
                              (down_is_jangh3 ? (p_nax_jangh3_grp_dn_bm32_m4_ != nil) : (p_nax_jangt_grp_dn_bm32_m4_ != nil)));
    const bool use_base_h128 = ((use_bm64_jt || use_bm32_jt) && p_jangt_rot_base_bf16_ != nil &&
                                !gate.jt_cs && !up.jt_cs && pg.n_out <= 8u && pu.n_out <= 8u);
    if (use_bm64_jt || use_bm32_jt) {
        pg.y_is_bf16 = use_base_h128 ? 3u : 1u;
        pu.y_is_bf16 = use_base_h128 ? 3u : 1u;
    }

    // 1. Rotate input x by H128 * jt_su: T-row base BF16 (16x less DRAM, L2-resident!) when has_cs==0!
    uint32_t x_per_row_0 = 0u;
    if (use_base_h128) {
        [enc setComputePipelineState:p_jangt_rot_base_bf16_];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:gate.jt_su offset:0 atIndex:1];
        [enc setBuffer:xr_g_buf offset:0 atIndex:2];
        [enc setBytes:&pg.K length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(pg.K / 128u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setBuffer:up.jt_su offset:0 atIndex:1];
        [enc setBuffer:xr_u_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(pu.K / 128u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(2, std::memory_order_relaxed);
    } else {
        [enc setComputePipelineState:p_jangt_rot_];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:gate.jt_su offset:0 atIndex:1];
        [enc setBuffer:(gate.jt_cs ? gate.jt_cs : dummy_) offset:0 atIndex:2];
        [enc setBuffer:(gate.jt_ocol ? gate.jt_ocol : dummy_) offset:0 atIndex:3];
        [enc setBuffer:expert_ids offset:0 atIndex:4];
        [enc setBuffer:xr_g_buf offset:0 atIndex:5];
        [enc setBytes:&pg length:sizeof(pg) atIndex:6];
        [enc setBytes:&x_per_row_0 length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(pg.K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

        [enc setComputePipelineState:p_jangt_rot_];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:up.jt_su offset:0 atIndex:1];
        [enc setBuffer:(up.jt_cs ? up.jt_cs : dummy_) offset:0 atIndex:2];
        [enc setBuffer:(up.jt_ocol ? up.jt_ocol : dummy_) offset:0 atIndex:3];
        [enc setBuffer:expert_ids offset:0 atIndex:4];
        [enc setBuffer:xr_u_buf offset:0 atIndex:5];
        [enc setBytes:&pu length:sizeof(pu) atIndex:6];
        [enc setBytes:&x_per_row_0 length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(pu.K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
    }

    // 2. Gate + Up + SwiGLU (M5 NAX 32-slot grouped vs M3 4-slot grouped vs fused vs unfused!)
    id<MTLBuffer> jt_bk_buf = nil;
    if (use_nax_jt) {
        size_t d_bytes = (size_t)M * pd.N * sizeof(float);
        ensure_moe_grouped(M, d_buf ? 0 : d_bytes);
        jt_bk_buf = use_bm64_jt ? moe_buckets64_ : (use_bm32_jt ? moe_buckets32_ : moe_buckets16_);
        uint32_t gx_gu = (pg.N + 63u) / 64u;
        uint32_t gx_dn = (pd.N + 63u) / 64u;
        uint32_t E_val = gate.E ? gate.E : 512u;
        [enc setComputePipelineState:(use_bm64_jt ? p_moe_buckets64_ : (use_bm32_jt ? p_moe_buckets32_ : p_moe_buckets16_))];
        [enc setBuffer:expert_ids offset:0 atIndex:0];
        [enc setBuffer:jt_bk_buf offset:0 atIndex:1];
        [enc setBuffer:moe_indirect_ offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc setBytes:&E_val length:4 atIndex:4];
        [enc setBytes:&gx_gu length:4 atIndex:5];
        [enc setBytes:&gx_dn length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:(use_bm64_jt ? p_nax_jangt_grp_gu_bm64_m4_ : (use_bm32_jt ? p_nax_jangt_grp_gu_bm32_m4_ : p_nax_jangt_grp_gu_m4_))];
        [enc setBuffer:xr_g_buf offset:0 atIndex:0];
        [enc setBuffer:xr_u_buf offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:gate.weight offset:0 atIndex:3];
        [enc setBuffer:gate.scales offset:0 atIndex:4];
        [enc setBuffer:(gate.jt_ocol ? gate.jt_ocol : dummy_) offset:0 atIndex:5];
        [enc setBuffer:(gate.jt_wout ? gate.jt_wout : dummy_) offset:0 atIndex:6];
        [enc setBuffer:up.weight offset:0 atIndex:7];
        [enc setBuffer:up.scales offset:0 atIndex:8];
        [enc setBuffer:(up.jt_ocol ? up.jt_ocol : dummy_) offset:0 atIndex:9];
        [enc setBuffer:(up.jt_wout ? up.jt_wout : dummy_) offset:0 atIndex:10];
        [enc setBuffer:jt_bk_buf offset:0 atIndex:11];
        [enc setBuffer:h_buf offset:0 atIndex:12];
        [enc setBytes:&pg length:sizeof(pg) atIndex:13];
        [enc setBytes:&pu length:sizeof(pu) atIndex:14];
        if (use_bm64_jt || use_bm32_jt) {
            [enc setBuffer:gate.jt_su offset:0 atIndex:15];
            [enc setBuffer:up.jt_su offset:0 atIndex:16];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
    } else if (use_grouped_jt) {
        size_t d_bytes = (size_t)M * pd.N * sizeof(float);
        ensure_moe_grouped(M, d_buf ? 0 : d_bytes);
        uint32_t gx_gu = (pg.N + 3u) / 4u;
        uint32_t gx_dn = down_is_jangh3 ? ((pd.N + 15u) / 16u) : ((pd.N + 3u) / 4u);
        uint32_t E_val = gate.E ? gate.E : 512u;
        [enc setComputePipelineState:p_moe_buckets_];
        [enc setBuffer:expert_ids offset:0 atIndex:0];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:1];
        [enc setBuffer:moe_indirect_ offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc setBytes:&E_val length:4 atIndex:4];
        [enc setBytes:&gx_gu length:4 atIndex:5];
        [enc setBytes:&gx_dn length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_jangt_grp_gu_];
        [enc setBuffer:xr_g_buf offset:0 atIndex:0];
        [enc setBuffer:xr_u_buf offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:gate.weight offset:0 atIndex:3];
        [enc setBuffer:gate.scales offset:0 atIndex:4];
        [enc setBuffer:(gate.jt_ocol ? gate.jt_ocol : dummy_) offset:0 atIndex:5];
        [enc setBuffer:(gate.jt_wout ? gate.jt_wout : dummy_) offset:0 atIndex:6];
        [enc setBuffer:up.weight offset:0 atIndex:7];
        [enc setBuffer:up.scales offset:0 atIndex:8];
        [enc setBuffer:(up.jt_ocol ? up.jt_ocol : dummy_) offset:0 atIndex:9];
        [enc setBuffer:(up.jt_wout ? up.jt_wout : dummy_) offset:0 atIndex:10];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:11];
        [enc setBuffer:h_buf offset:0 atIndex:12];
        [enc setBytes:&pg length:sizeof(pg) atIndex:13];
        [enc setBytes:&pu length:sizeof(pu) atIndex:14];
        if (use_bm64_jt || use_bm32_jt) {
            [enc setBuffer:gate.jt_su offset:0 atIndex:15];
            [enc setBuffer:up.jt_su offset:0 atIndex:16];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(2, std::memory_order_relaxed);
    } else if (use_fused) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_jangt_fused_gu_];
        [enc setBuffer:xr_g_buf offset:0 atIndex:0];
        [enc setBuffer:xr_u_buf offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:gate.weight offset:0 atIndex:3];
        [enc setBuffer:gate.scales offset:0 atIndex:4];
        [enc setBuffer:(gate.jt_ocol ? gate.jt_ocol : dummy_) offset:0 atIndex:5];
        [enc setBuffer:(gate.jt_wout ? gate.jt_wout : dummy_) offset:0 atIndex:6];
        [enc setBuffer:up.weight offset:0 atIndex:7];
        [enc setBuffer:up.scales offset:0 atIndex:8];
        [enc setBuffer:(up.jt_ocol ? up.jt_ocol : dummy_) offset:0 atIndex:9];
        [enc setBuffer:(up.jt_wout ? up.jt_wout : dummy_) offset:0 atIndex:10];
        [enc setBuffer:expert_ids offset:0 atIndex:11];
        [enc setBuffer:h_buf offset:0 atIndex:12];
        [enc setBytes:&pg length:sizeof(pg) atIndex:13];
        [enc setBytes:&pu length:sizeof(pu) atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake((pg.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
    } else {
        // Unfused reference path: separate gate GEMV, up GEMV, swiglu
        [enc setComputePipelineState:p_jangt_gemv_];
        [enc setBuffer:xr_g_buf offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:gate.weight offset:0 atIndex:2];
        [enc setBuffer:gate.scales offset:0 atIndex:3];
        [enc setBuffer:(gate.jt_ocol ? gate.jt_ocol : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(gate.jt_wout ? gate.jt_wout : dummy_) offset:0 atIndex:5];
        [enc setBuffer:expert_ids offset:0 atIndex:6];
        [enc setBuffer:g_buf offset:0 atIndex:7];
        [enc setBytes:&pg length:sizeof(pg) atIndex:8];
        [enc setBytes:&x_per_row_0 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((pg.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

        [enc setComputePipelineState:p_jangt_gemv_];
        [enc setBuffer:xr_u_buf offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:up.weight offset:0 atIndex:2];
        [enc setBuffer:up.scales offset:0 atIndex:3];
        [enc setBuffer:(up.jt_ocol ? up.jt_ocol : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(up.jt_wout ? up.jt_wout : dummy_) offset:0 atIndex:5];
        [enc setBuffer:expert_ids offset:0 atIndex:6];
        [enc setBuffer:u_buf offset:0 atIndex:7];
        [enc setBytes:&pu length:sizeof(pu) atIndex:8];
        [enc setBytes:&x_per_row_0 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((pu.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

        swiglu(enc, g_buf, u_buf, h_buf, M * pg.N, (swiglu_lim > 0.0f) ? 2u : 0u, swiglu_lim);
    }

    // 3. Hybrid JANGHT path: JANGT gate/up + JANGH3 (H32 3-bit) down_proj!
    if (down_is_jangh3) {
        JangH3MoEParamsGPU ph = {T, top_k, down.N, down.K, 0.0f, 0u, 0u};
        size_t d_bytes = (size_t)M * down.N * sizeof(float);
        if (!d_buf) ensure_moe_grouped(M, d_bytes);
        id<MTLBuffer> d_target = d_buf ? d_buf : moe_d_tmp_;
        if (use_nax_jt) {
            const bool use_bf16_rot = ((use_bm64_jt || use_bm32_jt) && p_jangh3_h32_rows_bf16_ != nil);
            size_t rot_bytes = (size_t)M * down.K * (use_bf16_rot ? sizeof(uint16_t) : sizeof(float));
            if (!h32_rot_tmp_ || [h32_rot_tmp_ length] < rot_bytes) {
                h32_rot_tmp_ = ctx_.alloc_private(std::max<size_t>(rot_bytes, 16ULL * 1024 * 1024));
            }
            if (use_bf16_rot) ph.x_is_bf16 = 1u;
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(use_bf16_rot ? p_jangh3_h32_rows_bf16_ : p_jangh3_h32_rows_)];
            [enc setBuffer:h_buf offset:0 atIndex:0];
            [enc setBuffer:h32_rot_tmp_ offset:0 atIndex:1];
            [enc setBytes:&down.K length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(down.K / 32u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:(use_bm64_jt ? p_nax_jangh3_grp_dn_bm64_m4_ : (use_bm32_jt ? p_nax_jangh3_grp_dn_bm32_m4_ : p_nax_jangh3_grp_dn_m4_))];
            [enc setBuffer:h32_rot_tmp_ offset:0 atIndex:0];
            [enc setBuffer:down.weight offset:0 atIndex:1];
            [enc setBuffer:down.scales offset:0 atIndex:2];
            [enc setBuffer:jt_bk_buf offset:0 atIndex:3];
            [enc setBuffer:d_target offset:0 atIndex:4];
            [enc setBytes:&ph length:sizeof(ph) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
            ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
        } else if (use_grouped_jt && down.K <= 1536 && down.N <= 1536) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_jangh3_grp_dn_];
            [enc setBuffer:h_buf offset:0 atIndex:0];
            [enc setBuffer:down.weight offset:0 atIndex:1];
            [enc setBuffer:down.scales offset:0 atIndex:2];
            [enc setBuffer:moe_buckets_ offset:0 atIndex:3];
            [enc setBuffer:d_target offset:0 atIndex:4];
            [enc setBytes:&ph length:sizeof(ph) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        } else {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_jangh3_fused_dn_];
            [enc setBuffer:h_buf offset:0 atIndex:0];
            [enc setBuffer:down.weight offset:0 atIndex:1];
            [enc setBuffer:down.scales offset:0 atIndex:2];
            [enc setBuffer:expert_ids offset:0 atIndex:3];
            [enc setBuffer:router_w offset:0 atIndex:4];
            [enc setBuffer:d_target offset:0 atIndex:5];
            [enc setBytes:&ph length:sizeof(ph) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((down.N + 15u) / 16u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        moe_weighted_reduce(enc, d_target, router_w, nil, y_out, T, top_k, down.N);
        return;
    }

    // 3. Rotate h [M, I] for down_proj (with jt_su * jt_cs and outlier col masking)
    uint32_t x_per_row_1 = 1u;
    [enc setComputePipelineState:p_jangt_rot_];
    [enc setBuffer:h_buf offset:0 atIndex:0];
    [enc setBuffer:down.jt_su offset:0 atIndex:1];
    [enc setBuffer:(down.jt_cs ? down.jt_cs : dummy_) offset:0 atIndex:2];
    [enc setBuffer:(down.jt_ocol ? down.jt_ocol : dummy_) offset:0 atIndex:3];
    [enc setBuffer:expert_ids offset:0 atIndex:4];
    [enc setBuffer:xr_d_buf offset:0 atIndex:5];
    [enc setBytes:&pd length:sizeof(pd) atIndex:6];
    [enc setBytes:&x_per_row_1 length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(pd.K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

    // 4. Down proj + weighted reduce (M5 NAX 32-slot grouped vs M3 4-slot grouped vs fused vs unfused!)
    if (use_nax_jt) {
        id<MTLBuffer> d_target = d_buf ? d_buf : moe_d_tmp_;
        [enc setComputePipelineState:(use_bm32_jt ? p_nax_jangt_grp_dn_bm32_m4_ : p_nax_jangt_grp_dn_m4_)];
        [enc setBuffer:xr_d_buf offset:0 atIndex:0];
        [enc setBuffer:h_buf offset:0 atIndex:1];
        [enc setBuffer:down.weight offset:0 atIndex:2];
        [enc setBuffer:down.scales offset:0 atIndex:3];
        [enc setBuffer:(down.jt_ocol ? down.jt_ocol : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(down.jt_wout ? down.jt_wout : dummy_) offset:0 atIndex:5];
        [enc setBuffer:jt_bk_buf offset:0 atIndex:6];
        [enc setBuffer:d_target offset:0 atIndex:7];
        [enc setBytes:&pd length:sizeof(pd) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx_.counters.m4_nax_bf16_dispatches.fetch_add(1, std::memory_order_relaxed);
        moe_weighted_reduce(enc, d_target, router_w, nil, y_out, T, top_k, pd.N);
    } else if (use_grouped_jt) {
        id<MTLBuffer> d_target = d_buf ? d_buf : moe_d_tmp_;
        [enc setComputePipelineState:p_jangt_grp_dn_];
        [enc setBuffer:xr_d_buf offset:0 atIndex:0];
        [enc setBuffer:h_buf offset:0 atIndex:1];
        [enc setBuffer:down.weight offset:0 atIndex:2];
        [enc setBuffer:down.scales offset:0 atIndex:3];
        [enc setBuffer:(down.jt_ocol ? down.jt_ocol : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(down.jt_wout ? down.jt_wout : dummy_) offset:0 atIndex:5];
        [enc setBuffer:moe_buckets_ offset:0 atIndex:6];
        [enc setBuffer:d_target offset:0 atIndex:7];
        [enc setBytes:&pd length:sizeof(pd) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_ indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

        moe_weighted_reduce(enc, d_target, router_w, nil, y_out, T, top_k, pd.N);
    } else if (use_fused) {
        [enc setComputePipelineState:p_jangt_fused_dn_];
        [enc setBuffer:xr_d_buf offset:0 atIndex:0];
        [enc setBuffer:h_buf offset:0 atIndex:1];
        [enc setBuffer:down.weight offset:0 atIndex:2];
        [enc setBuffer:down.scales offset:0 atIndex:3];
        [enc setBuffer:(down.jt_ocol ? down.jt_ocol : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(down.jt_wout ? down.jt_wout : dummy_) offset:0 atIndex:5];
        [enc setBuffer:expert_ids offset:0 atIndex:6];
        [enc setBuffer:router_w offset:0 atIndex:7];
        [enc setBuffer:y_out offset:0 atIndex:8];
        [enc setBytes:&pd length:sizeof(pd) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((pd.N + 7u) / 8u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
    } else {
        [enc setComputePipelineState:p_jangt_gemv_];
        [enc setBuffer:xr_d_buf offset:0 atIndex:0];
        [enc setBuffer:h_buf offset:0 atIndex:1];
        [enc setBuffer:down.weight offset:0 atIndex:2];
        [enc setBuffer:down.scales offset:0 atIndex:3];
        [enc setBuffer:(down.jt_ocol ? down.jt_ocol : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(down.jt_wout ? down.jt_wout : dummy_) offset:0 atIndex:5];
        [enc setBuffer:expert_ids offset:0 atIndex:6];
        [enc setBuffer:d_buf offset:0 atIndex:7];
        [enc setBytes:&pd length:sizeof(pd) atIndex:8];
        [enc setBytes:&x_per_row_1 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((pd.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);

        moe_weighted_reduce(enc, d_buf, router_w, nil, y_out, T, top_k, pd.N);
    }
}

void Ops::swiglu(id<MTLComputeCommandEncoder> enc,
                 id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> out,
                 uint32_t total, uint32_t act_mode, float limit) {
    [enc setComputePipelineState:p_swiglu_];
    [enc setBuffer:gate offset:0 atIndex:0];
    [enc setBuffer:up offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&total length:4 atIndex:3];
    [enc setBytes:&act_mode length:4 atIndex:4];
    [enc setBytes:&limit length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::moe_weighted_reduce(id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> expert_y, id<MTLBuffer> wts,
                              id<MTLBuffer> add_in, id<MTLBuffer> out,
                              uint32_t T, uint32_t top_k, uint32_t D) {
    uint32_t ha = add_in ? 1u : 0u;
    [enc setComputePipelineState:p_moe_reduce_];
    [enc setBuffer:expert_y offset:0 atIndex:0];
    [enc setBuffer:wts offset:0 atIndex:1];
    [enc setBuffer:(add_in ? add_in : dummy_) offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&T length:4 atIndex:4];
    [enc setBytes:&top_k length:4 atIndex:5];
    [enc setBytes:&D length:4 atIndex:6];
    [enc setBytes:&ha length:4 atIndex:7];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::add_inplace(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> a, id<MTLBuffer> b, uint32_t N) {
    [enc setComputePipelineState:p_add_inplace_];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBytes:&N length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::sigmoid_gate_mul(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> x, id<MTLBuffer> gate, id<MTLBuffer> out, uint32_t N) {
    [enc setComputePipelineState:p_sig_gate_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:gate offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&N length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::head_sigmoid_gate_mul(id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> x, id<MTLBuffer> gate, id<MTLBuffer> out,
                                uint32_t T, uint32_t H, uint32_t D) {
    [enc setComputePipelineState:p_head_sig_gate_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:gate offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&T length:4 atIndex:3];
    [enc setBytes:&H length:4 atIndex:4];
    [enc setBytes:&D length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(D, H, T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::argmax(id<MTLComputeCommandEncoder> enc,
                 id<MTLBuffer> logits, uint64_t logits_off,
                 id<MTLBuffer> out_id, id<MTLBuffer> out_val, uint32_t V) {
    [enc setComputePipelineState:p_argmax_];
    [enc setBuffer:logits offset:logits_off atIndex:0];
    [enc setBuffer:out_id offset:0 atIndex:1];
    [enc setBuffer:out_val offset:0 atIndex:2];
    [enc setBytes:&V length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::gelu_tanh(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t N) {
    [enc setComputePipelineState:p_gelu_tanh_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBytes:&N length:4 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::gelu_exact(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t N) {
    [enc setComputePipelineState:p_gelu_exact_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBytes:&N length:4 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::vit_rope_2d(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> x, id<MTLBuffer> cs, id<MTLBuffer> sn,
                      uint32_t N, uint32_t H, uint32_t D) {
    [enc setComputePipelineState:p_vit_rope_2d_];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:cs offset:0 atIndex:1];
    [enc setBuffer:sn offset:0 atIndex:2];
    [enc setBytes:&N length:4 atIndex:3];
    [enc setBytes:&H length:4 atIndex:4];
    [enc setBytes:&D length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(D >> 1, H, N) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::vit_qkv_split(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> qkv, id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
                        uint32_t N, uint32_t HD) {
    [enc setComputePipelineState:p_vit_qkv_split_];
    [enc setBuffer:qkv offset:0 atIndex:0];
    [enc setBuffer:q offset:0 atIndex:1];
    [enc setBuffer:k offset:0 atIndex:2];
    [enc setBuffer:v offset:0 atIndex:3];
    [enc setBytes:&N length:4 atIndex:4];
    [enc setBytes:&HD length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(HD, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::vit_bidir_attn(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> out,
                         uint32_t N, uint32_t H, uint32_t D, float scale) {
    [enc setComputePipelineState:p_vit_attn_];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&N length:4 atIndex:4];
    [enc setBytes:&H length:4 atIndex:5];
    [enc setBytes:&D length:4 atIndex:6];
    [enc setBytes:&scale length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(H, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::concat_last_dim(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c,
                          id<MTLBuffer> out, uint32_t T, uint32_t D, uint32_t count) {
    [enc setComputePipelineState:p_concat_last_];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:(c ? c : dummy_) offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&T length:4 atIndex:4];
    [enc setBytes:&D length:4 atIndex:5];
    [enc setBytes:&count length:4 atIndex:6];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::hy4_dfly_fuse012(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> e_block, id<MTLBuffer> fused,
                           id<MTLBuffer> g0, id<MTLBuffer> g1, id<MTLBuffer> g2,
                           id<MTLBuffer> out, uint32_t W, uint32_t D) {
    [enc setComputePipelineState:p_hy4_dfly_fuse012_];
    [enc setBuffer:e_block offset:0 atIndex:0];
    [enc setBuffer:fused offset:0 atIndex:1];
    [enc setBuffer:g0 offset:0 atIndex:2];
    [enc setBuffer:g1 offset:0 atIndex:3];
    [enc setBuffer:g2 offset:0 atIndex:4];
    [enc setBuffer:out offset:0 atIndex:5];
    [enc setBytes:&W length:4 atIndex:6];
    [enc setBytes:&D length:4 atIndex:7];
    [enc dispatchThreads:MTLSizeMake(D, W, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void Ops::mla_flash_attn_noncausal(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> q_abs, id<MTLBuffer> q_full,
                                   id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                                   id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                                   id<MTLBuffer> out_lat,
                                   uint32_t T, uint32_t H, uint32_t kv_dim, uint32_t pe_dim,
                                   uint32_t q_stride, uint32_t rope_offset, uint32_t q_pos0,
                                   uint32_t kv_len, uint32_t max_seq, uint32_t swa_window,
                                   bool quant_q8, float scale) {
    MlaAttnParamsGPU p = {
        T, H, kv_dim, pe_dim, q_stride, rope_offset, q_pos0, kv_len, max_seq,
        swa_window, quant_q8 ? 1u : 0u, 0u, 2u /* non-causal */, 0u, scale
    };
    [enc setComputePipelineState:p_mla_flash_attn_];
    [enc setBuffer:q_abs offset:0 atIndex:0];
    [enc setBuffer:q_full offset:0 atIndex:1];
    [enc setBuffer:(cache_ckv_bf16 ? cache_ckv_bf16 : dummy_) offset:0 atIndex:2];
    [enc setBuffer:(cache_ckv_q8   ? cache_ckv_q8   : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(cache_ckv_sc   ? cache_ckv_sc   : dummy_) offset:0 atIndex:4];
    [enc setBuffer:cache_kpe_bf16 offset:0 atIndex:5];
    [enc setBuffer:dummy_ offset:0 atIndex:6];
    [enc setBuffer:dummy_ offset:0 atIndex:7];
    [enc setBuffer:out_lat offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx_.counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
}

id<MTLBuffer> Ops::materialize_bf16(const QuantMatrix& mat, std::string& err) {
    if (mat.kind == QuantMatrix::BF16) return mat.weight;
    id<MTLBuffer> out = ctx_.alloc_shared((size_t)mat.N * mat.K * 2ULL);
    if (!out) { err = "Failed to alloc materialize_bf16 buffer"; return nil; }
    id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    uint32_t N = mat.N, K = mat.K, gs = mat.group_size;
    if (mat.kind == QuantMatrix::AFFINE_Q8) {
        [enc setComputePipelineState:p_dequant_q8_bf16_];
        [enc setBuffer:mat.weight offset:0 atIndex:0];
        [enc setBuffer:mat.scales offset:0 atIndex:1];
        [enc setBuffer:mat.biases offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&N length:4 atIndex:4];
        [enc setBytes:&K length:4 atIndex:5];
        [enc setBytes:&gs length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(K / 4u, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    } else if (mat.kind == QuantMatrix::AFFINE_Q4) {
        [enc setComputePipelineState:p_dequant_q4_bf16_];
        [enc setBuffer:mat.weight offset:0 atIndex:0];
        [enc setBuffer:mat.scales offset:0 atIndex:1];
        [enc setBuffer:mat.biases offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&N length:4 atIndex:4];
        [enc setBytes:&K length:4 atIndex:5];
        [enc setBytes:&gs length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(K / 8u, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    } else {
        [enc endEncoding];
        err = "materialize_bf16: unsupported kind";
        return nil;
    }
    [enc endEncoding];
    ctx_.commit_and_wait(cb);
    return out;
}

} // namespace be
