#ifndef BLOODENGINE_OPS_H
#define BLOODENGINE_OPS_H

#include "be_metal_ctx.h"
#include <string>
#include <cstdlib>
#include <cstring>

namespace be {
// Per-process opt-in, fixed before first model load. Keep legacy default.
inline uint32_t jang_prefill_size() {
    static const uint32_t cap = []() -> uint32_t {
        const auto *s = std::getenv("BE_JANG_CHUNK");
        if (!s || !std::strcmp(s, "512")) return 512u;
        if (!std::strcmp(s, "1024")) return 1024u;
        if (!std::strcmp(s, "2048")) return 2048u;
        return 0u;
    }();
    return cap;
}

// Reusable GPU scratch arena + high-level Metal 3.2 / Metal 4.0 NAX compute dispatcher.
// All tensor activations flow in FP32 (`float`) unless explicitly packed into BF16/Q8 KV cache
// or BF16 staging buffers for M5 NAX Metal 4.0 prefill GEMMs (`T >= 16`).
class Ops {
public:
    explicit Ops(MetalContext& ctx) : ctx_(ctx) {}

    bool init(std::string& err);

    MetalContext& ctx() { return ctx_; }

    // Ensure scratch buffers have at least `bytes` capacity
    id<MTLBuffer> scratch_bf16_a(size_t bytes);
    id<MTLBuffer> scratch_bf16_w(size_t bytes);
    id<MTLBuffer> dummy_buf() const { return dummy_; }

    // 1. Embeddings: token_ids[T] (uint32) -> out[T, D] (f32)
    void embed(id<MTLComputeCommandEncoder> enc, const QuantMatrix& emb,
               id<MTLBuffer> tok_ids, uint64_t tok_off,
               id<MTLBuffer> out, uint64_t out_off, uint32_t T);

    // 2. Linear: y[T, N] = x[T, K] @ W[N, K]^T (+ bias) (+ residual if accum_add)
    //    Automatically uses:
    //      - M3 zero-dequant GEMV for T < nax_threshold (default 16)
    //      - M5 NAX Metal 4.0 `nax_gemm_bf16_m4` for T >= nax_threshold when ctx.use_nax_bf16()
    //      - Portable M3 tiled `gemm_bf16_tiled_m3` for T >= nax_threshold on M1-M4 or --force-metal3!
    void linear(id<MTLComputeCommandEncoder> enc, const QuantMatrix& mat,
                id<MTLBuffer> x, uint64_t x_off,
                id<MTLBuffer> y, uint64_t y_off,
                uint32_t T, bool accum_add = false, uint32_t nax_threshold = 16);

    // Fused multi-projection linear sharing input x (1 dispatch for up to 6 Q8 matrices at T=1; falls back cleanly).
    void linear_multi(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t T,
                      const QuantMatrix* const* mats, id<MTLBuffer> const* outs, uint32_t count);

    // 3. Norms
    void rmsnorm(id<MTLComputeCommandEncoder> enc,
                 id<MTLBuffer> x, uint64_t x_off,
                 id<MTLBuffer> w, uint64_t w_off, bool w_is_f32,
                 id<MTLBuffer> out, uint64_t out_off,
                 uint32_t rows, uint32_t D, float eps);

    void rmsnorm_heads(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x, uint64_t x_off,
                       id<MTLBuffer> w, uint64_t w_off, bool per_head_w,
                       id<MTLBuffer> out, uint64_t out_off,
                       uint32_t T, uint32_t H, uint32_t D, float eps);

    void layernorm(id<MTLComputeCommandEncoder> enc,
                   id<MTLBuffer> x, uint64_t x_off,
                   id<MTLBuffer> w, uint64_t w_off,
                   id<MTLBuffer> b, uint64_t b_off,
                   id<MTLBuffer> out, uint64_t out_off,
                   uint32_t rows, uint32_t D, float eps);

    // 4. HY4.1 4-stream iHC & Engram
    void ihc_broadcast(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x, uint64_t x_off,
                       id<MTLBuffer> out_hc, uint64_t out_off,
                       uint32_t T, uint32_t D);

    void ihc_pre_norm(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> x_hc, id<MTLBuffer> hc_fn, id<MTLBuffer> hc_base,
                      id<MTLBuffer> hc_scale, id<MTLBuffer> norm_w,
                      id<MTLBuffer> u_out, id<MTLBuffer> g_post,
                      uint32_t T, uint32_t D, float rms_eps, float hc_eps, float hc_mag, float norm_eps);

    void ihc_post_add(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> x_hc, id<MTLBuffer> y, id<MTLBuffer> g_post,
                      uint32_t T, uint32_t D);

    void rmsnorm_ihc_post_add(id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> x_hc, id<MTLBuffer> a, id<MTLBuffer> b_opt,
                              id<MTLBuffer> norm_w, id<MTLBuffer> g_post,
                              uint32_t T, uint32_t D, float eps);

    void ihc_head_collapse(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> x_hc, id<MTLBuffer> hc_fn, id<MTLBuffer> hc_base,
                           id<MTLBuffer> hc_scale, id<MTLBuffer> norm_w,
                           id<MTLBuffer> out, uint32_t T, uint32_t D,
                           float rms_eps, float hc_eps, float norm_eps);

    void engram_val_prenorm(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> vk_out, id<MTLBuffer> pre_gamma,
                            uint32_t T, uint32_t D, float eps);

    void engram_gate_add(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> hidden_hc, id<MTLBuffer> vk_out,
                         id<MTLBuffer> norm_k, id<MTLBuffer> norm_q,
                         id<MTLBuffer> hc_scales, id<MTLBuffer> mask,
                         uint32_t T, uint32_t D, float eps);

    void split_2d(id<MTLComputeCommandEncoder> enc,
                  id<MTLBuffer> src, id<MTLBuffer> a, id<MTLBuffer> b,
                  uint32_t T, uint32_t A, uint32_t B);

    // 5. RoPE + Absorbed MLA Attention + BF16/Q8 KV Cache
    void rope_interleaved(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> x, uint64_t x_off,
                          uint32_t T, uint32_t H, uint32_t head_stride,
                          uint32_t rope_offset, uint32_t rope_dim,
                          uint32_t pos_offset, float theta);

    void kv_cache_append(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> c_kv, id<MTLBuffer> k_pe,
                         id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                         id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                         uint32_t T, uint32_t kv_dim, uint32_t pe_dim,
                         uint32_t write_pos, uint32_t max_seq, bool is_ring, bool quant_q8);

    void mla_absorb_q(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> q_full, id<MTLBuffer> kv_b_bf16, id<MTLBuffer> q_abs,
                      uint32_t T, uint32_t H, uint32_t nope_dim, uint32_t v_dim,
                      uint32_t kv_dim, uint32_t q_stride);

    void mla_flash_attn(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> q_abs, id<MTLBuffer> q_full,
                        id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                        id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                        id<MTLBuffer> sink_param, id<MTLBuffer> sparse_idx,
                        id<MTLBuffer> out_lat,
                        uint32_t T, uint32_t H, uint32_t kv_dim, uint32_t pe_dim,
                        uint32_t q_stride, uint32_t rope_offset, uint32_t q_pos0,
                        uint32_t kv_len, uint32_t max_seq, uint32_t swa_window,
                        bool quant_q8, bool has_sink, bool use_sparse, uint32_t sparse_k,
                        float scale);

    void mla_unembed_out(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> attn_lat, id<MTLBuffer> kv_b_bf16, id<MTLBuffer> out,
                         uint32_t T, uint32_t H, uint32_t nope_dim, uint32_t v_dim,
                         uint32_t kv_dim, uint32_t q_stride);

    // Non-absorbed BQ=64 M5 NAX FlashAttention2 MLA Prefill (returns true if dispatched)
    bool mla_prefill_nonabs(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> q_full, id<MTLBuffer> kv_b_bf16,
                            id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                            id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                            id<MTLBuffer> sink_param, id<MTLBuffer> out,
                            uint32_t T, uint32_t H, uint32_t nope_dim, uint32_t pe_dim,
                            uint32_t v_dim, uint32_t kv_dim, uint32_t q_stride,
                            uint32_t q_pos0, uint32_t kv_len, uint32_t max_seq,
                            uint32_t swa_window, bool quant_q8, bool has_sink, float scale);

    // 6. Ling-3.3 KDA Linear Attention
    void kda_short_conv_silu(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> x, id<MTLBuffer> w_bf16,
                             id<MTLBuffer> state, id<MTLBuffer> y,
                             id<MTLBuffer> snap_conv,
                             uint32_t T, uint32_t C, bool save_snaps);

    void kda_short_conv_silu_qkv(id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> xq, id<MTLBuffer> xk, id<MTLBuffer> xv,
                                 id<MTLBuffer> wq, id<MTLBuffer> wk, id<MTLBuffer> wv,
                                 id<MTLBuffer> sq, id<MTLBuffer> sk, id<MTLBuffer> sv,
                                 id<MTLBuffer> yq, id<MTLBuffer> yk, id<MTLBuffer> yv,
                                 uint32_t T, uint32_t C);

    void kda_recurrent(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
                       id<MTLBuffer> f, id<MTLBuffer> b,
                       id<MTLBuffer> A_log, id<MTLBuffer> dt_bias,
                       id<MTLBuffer> S_state, id<MTLBuffer> out_y,
                       id<MTLBuffer> snap_S,
                       uint32_t T, uint32_t H, uint32_t D, bool save_snaps, float scale);

    void kda_o_norm_gate(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> y, id<MTLBuffer> g, id<MTLBuffer> o_norm,
                         id<MTLBuffer> out, uint32_t T, uint32_t H, uint32_t D, float eps);

    // 7. Routers & MoE (Fused vs Unfused switches for A/B ablations!)
    void router_topk(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> logits, id<MTLBuffer> bias,
                     id<MTLBuffer> ids, id<MTLBuffer> wts,
                     uint32_t T, uint32_t E, uint32_t top_k,
                     uint32_t n_group, uint32_t topk_group,
                     bool norm_topk_prob, float scale);

    // A null up matrix selects HY's concatenated [gate,up] projection.
    void affine_q4_moe(id<MTLComputeCommandEncoder> enc,
                       const QuantMatrix& gate, const QuantMatrix* up, const QuantMatrix& down,
                       id<MTLBuffer> x, id<MTLBuffer> ids, id<MTLBuffer> router_w,
                       id<MTLBuffer> h, id<MTLBuffer> y, id<MTLBuffer> out,
                       uint32_t T, uint32_t top_k, float limit);

    // JANGH3 MoE (HY4.1): fused_moe=true uses fused gate_up_swiglu + fused down_reduce!
    void jangh3_moe(id<MTLComputeCommandEncoder> enc,
                    const QuantMatrix& gate_up, const QuantMatrix& down,
                    id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> router_w,
                    id<MTLBuffer> h_scratch, id<MTLBuffer> y_scratch,
                    id<MTLBuffer> y_out,
                    uint32_t T, uint32_t top_k, float swiglu_lim, bool use_fused);

    // JANGT15 MoE (Ling-3.3): fused_moe=true uses fused gate_up_swiglu + fused down_reduce!
    void jangt_moe(id<MTLComputeCommandEncoder> enc,
                   const QuantMatrix& gate, const QuantMatrix& up, const QuantMatrix& down,
                   id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> router_w,
                   id<MTLBuffer> xr_g_buf, id<MTLBuffer> xr_u_buf, id<MTLBuffer> xr_d_buf,
                   id<MTLBuffer> h_buf, id<MTLBuffer> g_buf, id<MTLBuffer> u_buf, id<MTLBuffer> d_buf,
                   id<MTLBuffer> y_out,
                   uint32_t T, uint32_t top_k, float swiglu_lim, bool use_fused);

    // 8. Activations, Gates, Residuals, Sampling, ViT
    void swiglu(id<MTLComputeCommandEncoder> enc,
                id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> out,
                uint32_t total, uint32_t act_mode, float limit);

    void moe_weighted_reduce(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> expert_y, id<MTLBuffer> wts,
                             id<MTLBuffer> add_in, id<MTLBuffer> out,
                             uint32_t T, uint32_t top_k, uint32_t D);

    void add_inplace(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> a, id<MTLBuffer> b, uint32_t N);

    void sigmoid_gate_mul(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> x, id<MTLBuffer> gate, id<MTLBuffer> out, uint32_t N);

    void head_sigmoid_gate_mul(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> x, id<MTLBuffer> gate, id<MTLBuffer> out,
                               uint32_t T, uint32_t H, uint32_t D);

    void argmax(id<MTLComputeCommandEncoder> enc,
                id<MTLBuffer> logits, uint64_t logits_off,
                id<MTLBuffer> out_id, id<MTLBuffer> out_val, uint32_t V);

    void gelu_tanh(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t N);
    void gelu_exact(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t N);

    void vit_rope_2d(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x, id<MTLBuffer> cs, id<MTLBuffer> sn,
                     uint32_t N, uint32_t H, uint32_t D);

    void vit_qkv_split(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> qkv, id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
                       uint32_t N, uint32_t HD);

    void vit_bidir_attn(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> out,
                        uint32_t N, uint32_t H, uint32_t D, float scale);

    void concat_last_dim(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c,
                         id<MTLBuffer> out, uint32_t T, uint32_t D, uint32_t count);

    void hy4_dfly_fuse012(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> e_block, id<MTLBuffer> fused,
                          id<MTLBuffer> g0, id<MTLBuffer> g1, id<MTLBuffer> g2,
                          id<MTLBuffer> out, uint32_t W, uint32_t D);

    void mla_flash_attn_noncausal(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> q_abs, id<MTLBuffer> q_full,
                                  id<MTLBuffer> cache_ckv_bf16, id<MTLBuffer> cache_ckv_q8,
                                  id<MTLBuffer> cache_ckv_sc, id<MTLBuffer> cache_kpe_bf16,
                                  id<MTLBuffer> out_lat,
                                  uint32_t T, uint32_t H, uint32_t kv_dim, uint32_t pe_dim,
                                  uint32_t q_stride, uint32_t rope_offset, uint32_t q_pos0,
                                  uint32_t kv_len, uint32_t max_seq, uint32_t swa_window,
                                  bool quant_q8, float scale);

    // Dequantize a QuantMatrix (AFFINE_Q8 / AFFINE_Q4 / BF16) to BF16 buffer once at load time (e.g. kv_b_proj!)
    id<MTLBuffer> materialize_bf16(const QuantMatrix& mat, std::string& err);

private:
    MetalContext& ctx_;
    id<MTLBuffer> dummy_ = nil;
    id<MTLBuffer> scratch_a_ = nil;
    id<MTLBuffer> scratch_w_ = nil;

    // Pre-cached PSOs (zero mutex lock in hot decode loop!)
    id<MTLComputePipelineState> p_embed_q8_ = nil;
    id<MTLComputePipelineState> p_embed_bf16_ = nil;
    id<MTLComputePipelineState> p_f32_to_bf16_ = nil;
    id<MTLComputePipelineState> p_dequant_q8_bf16_ = nil;
    id<MTLComputePipelineState> p_dequant_q4_bf16_ = nil;
    id<MTLComputePipelineState> p_lin_q8_ = nil;
    id<MTLComputePipelineState> p_lin_q8_mt_ = nil;
    id<MTLComputePipelineState> p_lin_q8_multi6_ = nil;
    id<MTLComputePipelineState> p_lin_bf16_ = nil;
    id<MTLComputePipelineState> p_lin_bf16_mt_ = nil;
    id<MTLComputePipelineState> p_lin_f32_ = nil;
    id<MTLComputePipelineState> p_add_bias_res_ = nil;
    id<MTLComputePipelineState> p_gemm_bf16_m3_ = nil;
    id<MTLComputePipelineState> p_nax_gemm_bf16_m4_ = nil;
    id<MTLComputePipelineState> p_nax_gemm_q8_m4_ = nil;
    id<MTLComputePipelineState> p_nax_gemm_q8_bm128_m4_ = nil;
    id<MTLComputePipelineState> p_nax_gemm_f32_m4_ = nil;
    id<MTLComputePipelineState> p_nax_kda_prep_m4_ = nil;
    id<MTLComputePipelineState> p_nax_kda_state_m4_ = nil;
    id<MTLComputePipelineState> p_nax_kda_out_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_absorb_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_unembed_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_flash_prefill_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_flash_prefill_bq32_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_flash_prefill_qpin_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_expand_kv_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_q_to_bf16_m4_ = nil;
    id<MTLComputePipelineState> p_nax_mla_nonabs_fa2_bq64_m4_ = nil;
    id<MTLComputePipelineState> p_nax_jangh3_grp_gu_m4_     = nil;
    id<MTLComputePipelineState> p_nax_jangh3_grp_dn_m4_     = nil;
    id<MTLComputePipelineState> p_nax_jangh3_grp_gu_bm32_m4_ = nil;
    id<MTLComputePipelineState> p_nax_jangh3_grp_dn_bm32_m4_ = nil;
    id<MTLComputePipelineState> p_nax_jangh3_grp_dn_bm64_m4_ = nil;
    id<MTLComputePipelineState> p_nax_affine_q4_grp_gu_m4_  = nil;
    id<MTLComputePipelineState> p_nax_affine_q4_grp_dn_m4_  = nil;
    id<MTLComputePipelineState> p_nax_affine_q3_grp_gu_m4_  = nil;
    id<MTLComputePipelineState> p_nax_affine_q3_grp_dn_m4_  = nil;
    id<MTLComputePipelineState> p_nax_affine_q2_grp_gu_m4_  = nil;
    id<MTLComputePipelineState> p_nax_affine_q2_grp_dn_m4_  = nil;
    id<MTLComputePipelineState> p_nax_jangt_grp_gu_m4_      = nil;
    id<MTLComputePipelineState> p_nax_jangt_grp_dn_m4_      = nil;
    id<MTLComputePipelineState> p_nax_jangt_grp_gu_bm32_m4_ = nil;
    id<MTLComputePipelineState> p_nax_jangt_grp_dn_bm32_m4_ = nil;
    id<MTLComputePipelineState> p_nax_jangt_grp_gu_bm64_m4_ = nil;
    id<MTLComputePipelineState> p_rmsnorm_ = nil;
    id<MTLComputePipelineState> p_rmsnorm_heads_ = nil;
    id<MTLComputePipelineState> p_layernorm_ = nil;
    id<MTLComputePipelineState> p_ihc_broadcast_ = nil;
    id<MTLComputePipelineState> p_ihc_pre_norm_ = nil;
    id<MTLComputePipelineState> p_ihc_post_add_ = nil;
    id<MTLComputePipelineState> p_rmsnorm_ihc_post_add_ = nil;
    id<MTLComputePipelineState> p_ihc_head_collapse_ = nil;
    id<MTLComputePipelineState> p_engram_gate_add_ = nil;
    id<MTLComputePipelineState> p_engram_val_prenorm_ = nil;
    id<MTLComputePipelineState> p_split_2d_ = nil;
    id<MTLComputePipelineState> p_rope_interleaved_ = nil;
    id<MTLComputePipelineState> p_kv_append_ = nil;
    id<MTLComputePipelineState> p_mla_absorb_q_ = nil;
    id<MTLComputePipelineState> p_mla_flash_attn_ = nil;
    id<MTLComputePipelineState> p_mla_flash_splitk_ = nil;
    id<MTLComputePipelineState> p_mla_flash_splitk_red_ = nil;
    id<MTLComputePipelineState> p_mla_unembed_out_ = nil;
    id<MTLComputePipelineState> p_kda_conv_ = nil;
    id<MTLComputePipelineState> p_kda_conv_qkv_ = nil;
    id<MTLComputePipelineState> p_kda_rec_ = nil;
    id<MTLComputePipelineState> p_kda_onorm_ = nil;
    id<MTLComputePipelineState> p_router_topk_ = nil;
    id<MTLComputePipelineState> p_swiglu_ = nil;
    id<MTLComputePipelineState> p_moe_reduce_ = nil;
    id<MTLComputePipelineState> p_add_inplace_ = nil;
    id<MTLComputePipelineState> p_sig_gate_ = nil;
    id<MTLComputePipelineState> p_head_sig_gate_ = nil;
    id<MTLComputePipelineState> p_argmax_ = nil;
    id<MTLComputePipelineState> p_gelu_tanh_ = nil;
    id<MTLComputePipelineState> p_gelu_exact_ = nil;
    id<MTLComputePipelineState> p_vit_rope_2d_ = nil;
    id<MTLComputePipelineState> p_vit_qkv_split_ = nil;
    id<MTLComputePipelineState> p_vit_attn_ = nil;
    id<MTLComputePipelineState> p_concat_last_ = nil;
    id<MTLComputePipelineState> p_hy4_dfly_fuse012_ = nil;

    // From lib_m3_ (JANGH3 + JANGT15 + MLX Affine Q4/Q3/Q2 quant/MoE kernels)
    id<MTLComputePipelineState> p_affine_q4_gu_ = nil;
    id<MTLComputePipelineState> p_affine_q4_down_ = nil;
    id<MTLComputePipelineState> p_affine_q3_gu_ = nil;
    id<MTLComputePipelineState> p_affine_q3_down_ = nil;
    id<MTLComputePipelineState> p_affine_q2_gu_ = nil;
    id<MTLComputePipelineState> p_affine_q2_down_ = nil;
    id<MTLComputePipelineState> p_jangh3_h32_rows_ = nil;
    id<MTLComputePipelineState> p_jangh3_h32_rows_bf16_ = nil;
    id<MTLComputePipelineState> p_jangh3_fused_gu_ = nil;
    id<MTLComputePipelineState> p_jangh3_fused_dn_ = nil;
    id<MTLComputePipelineState> p_jangt_rot_ = nil;
    id<MTLComputePipelineState> p_jangt_rot_base_bf16_ = nil;
    id<MTLComputePipelineState> p_jangt_gemv_ = nil;
    id<MTLComputePipelineState> p_jangt_fused_gu_ = nil;
    id<MTLComputePipelineState> p_jangt_fused_dn_ = nil;
    id<MTLComputePipelineState> p_moe_buckets_ = nil;
    id<MTLComputePipelineState> p_moe_buckets16_ = nil;
    id<MTLComputePipelineState> p_moe_buckets32_ = nil;
    id<MTLComputePipelineState> p_moe_buckets64_ = nil;
    id<MTLComputePipelineState> p_affine_q4_grp_gu_ = nil;
    id<MTLComputePipelineState> p_affine_q4_grp_dn_ = nil;
    id<MTLComputePipelineState> p_jangh3_grp_gu_ = nil;
    id<MTLComputePipelineState> p_jangh3_grp_dn_ = nil;
    id<MTLComputePipelineState> p_jangt_grp_gu_ = nil;
    id<MTLComputePipelineState> p_jangt_grp_dn_ = nil;

    id<MTLBuffer> moe_buckets_ = nil;
    id<MTLBuffer> moe_buckets16_ = nil;
    id<MTLBuffer> moe_buckets32_ = nil;
    id<MTLBuffer> moe_buckets64_ = nil;
    id<MTLBuffer> moe_indirect_ = nil;
    id<MTLBuffer> moe_d_tmp_ = nil;
    id<MTLBuffer> h32_rot_tmp_ = nil;
    // Private scratch buffers for Non-Absorbed MLA Prefill (Q_bf16 + K_exp + V_exp)
    id<MTLBuffer> mla_q_bf16_ = nil;
    id<MTLBuffer> mla_k_exp_ = nil;
    id<MTLBuffer> mla_v_exp_ = nil;
    // Private scratch buffers for Chunkwise-Parallel NAX KDA (C=32)
    id<MTLBuffer> kda_w_ = nil, kda_u_ = nil, kda_qdec_ = nil, kda_kend_ = nil;
    id<MTLBuffer> kda_gend_ = nil, kda_attn_ = nil, kda_shist_ = nil, kda_vnew_ = nil;
    id<MTLBuffer> mla_part_O_ = nil;
    id<MTLBuffer> mla_part_m_ = nil;
    id<MTLBuffer> mla_part_l_ = nil;
    void ensure_moe_grouped(uint32_t M, size_t d_tmp_bytes);
    void ensure_mla_splitk(uint32_t total_splits);
};

} // namespace be

#endif // BLOODENGINE_OPS_H
