// BloodEngine HIP backend: Qwen4 hybrid (MoE / Gated DeltaNet / mHC) decode operators for
// CDNA2 (gfx90a, wave64). Public header.
// Licensed under the MIT License.
//
// Pure C/C++ header: safe to include from CPU-only host code (no HIP runtime needed).
// All launchers are asynchronous on `hip_stream` (nullptr = default stream) and return
// 0 on success, -1 on invalid arguments, -2 on a misaligned pointer that the kernel cannot
// handle, -3 on a HIP launch error. Zero-sized work is a no-op that returns 0.
#ifndef BE_HIP_QWEN4_OPS_H
#define BE_HIP_QWEN4_OPS_H

#include <stddef.h>
#include <stdint.h>

// Threads per workgroup for the element-wise / row kernels (4 x wave64).
#define BE_HIP_Q4_THREADS 256u
// Router limits (single 256-thread workgroup, 4 logits per thread).
#define BE_HIP_MOE_MAX_EXPERTS 1024u
#define BE_HIP_MOE_MAX_TOPK 32u
// Grouped MoE GEMV: grid.y = top_k.
#define BE_HIP_MOE_MAX_SLOTS 65535u
// Gated DeltaNet limits.
#define BE_HIP_GDN_MAX_DK 256u
#define BE_HIP_GDN_MAX_KCONV 8u

#ifdef __cplusplus
extern "C" {
#endif

// y[N] = W[N x K] (row-major F32) * x[K]. One wave64 per row; float4 path when K % 4 == 0 and
// both W and x are 16-byte aligned, scalar path otherwise.
int32_t be_hip_gemv_f32_f32(const float* d_w, const float* d_x, float* d_y, uint32_t N, uint32_t K,
                            void* hip_stream);

// y[N] = W[N x K] (row-major BF16 bits) * x[K]. 8 BF16 per lane per step when K % 8 == 0 and
// both W and x are 16-byte aligned, scalar path otherwise.
int32_t be_hip_gemv_bf16_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y, uint32_t N,
                             uint32_t K, void* hip_stream);

// Softmax over n_experts logits (NaN -> -inf, +inf -> FLT_MAX), then exact top_k selection by
// logit (ties: lowest index first). d_topk_ids[k] / d_topk_weights[k] are ordered best-first;
// weights are softmax probabilities, renormalised to sum 1 when renorm != 0 (left untouched if
// their sum is 0). 1 <= n_experts <= 1024, 1 <= top_k <= min(32, n_experts).
int32_t be_hip_moe_topk_router_f32(const float* d_logits, uint32_t n_experts, uint32_t top_k,
                                   uint32_t renorm, int32_t* d_topk_ids, float* d_topk_weights,
                                   void* hip_stream);

// Single-launch grouped MoE Q8_0 GEMV over a 3D SoA expert tensor (nb = (K + 31) / 32):
//   expert e rows: qs at d_qs_3d + e*N*nb*32, fp16 scales at d_scales_3d + e*N*nb
//   slot k in [0, top_k): e = d_expert_ids[k]; x = x_per_expert ? d_x + k*K : d_x;
//                         d_y[k*N + n] = W_e[n, :] . x   (0 if e is outside [0, n_experts)).
// d_qs_3d must be 16-byte aligned (-2 otherwise); x may have any float alignment.
int32_t be_hip_moe_gemv_q8_0_soa_f32(const int8_t* d_qs_3d, const uint16_t* d_scales_3d,
                                     const float* d_x, const int32_t* d_expert_ids, uint32_t top_k,
                                     uint32_t n_experts, uint32_t N, uint32_t K,
                                     uint32_t x_per_expert, float* d_y, void* hip_stream);

// out[d] = sum_k w[k] * outs[k*hidden + d]
//          + (shexp ? (gate_logit ? sigmoid(*gate_logit) : 1) * shexp[d] : 0).
int32_t be_hip_moe_weighted_reduce_f32(const float* d_expert_outs, const float* d_weights,
                                       uint32_t top_k, uint32_t hidden, const float* d_shexp_out,
                                       const float* d_shexp_gate_logit, float* d_out,
                                       void* hip_stream);

// Causal depthwise conv1d over M tokens of C channels (x/y: [M][C]), weights w[c*K_conv + k]
// (k = K_conv-1 multiplies the newest token), rolling state[k*C + c] for k in [0, K_conv-1)
// (oldest first, updated in place; may be nullptr when K_conv == 1). Optional SiLU.
// 1 <= K_conv <= 8. d_y may alias d_x.
int32_t be_hip_gdn_conv1d_silu_f32(const float* d_x, const float* d_w, float* d_state, float* d_y,
                                   uint32_t M, uint32_t C, uint32_t K_conv, uint32_t apply_silu,
                                   void* hip_stream);

// Gated DeltaNet recurrent step(s). Per token m, d_qkv row (stride 2*H_k*D_k + H_v*D_v) holds
// [q: H_k x D_k][k: H_k x D_k][v: H_v x D_v]; d_a_proj / d_b_proj are [M][H_v];
// d_state is [H_v][D_k][D_v] (updated in place); d_out_y is [M][H_v][D_v].
//   hk   = tiled_v ? hv % H_k : hv / (H_v / H_k)
//   q    = q * inv_sqrt_dk / sqrt(sum q^2 + l2_eps),  k = k / sqrt(sum k^2 + l2_eps)
//   dec  = exp(-exp(A_log[hv]) * softplus(a + dt_bias[hv])),  beta = sigmoid(b)
//   pred = sum_j k[j] * S[j,c] * dec;  S[j,c] = S[j,c]*dec + k[j]*beta*(v[c] - pred)
//   y[c] = sum_j q[j] * S[j,c]
// Requires H_v % H_k == 0, 1 <= D_k <= 256, D_v >= 1.
int32_t be_hip_gdn_recurrence_f32(const float* d_qkv, const float* d_a_proj, const float* d_b_proj,
                                  const float* d_A_log, const float* d_dt_bias, float* d_state,
                                  float* d_out_y, uint32_t M, uint32_t H_k, uint32_t H_v,
                                  uint32_t D_k, uint32_t D_v, uint32_t tiled_v, float l2_eps,
                                  void* hip_stream);

// out[r, d] = y[r, d] * rsqrt(mean_d(y[r]^2) + eps) * norm_w[d] * g(z[r, d]) for r in [0, M*H_v),
// g = sigmoid (z_sigmoid != 0, Qwen4) or silu (Qwen3.5). d_out_y may alias d_y_in.
int32_t be_hip_gdn_gated_rmsnorm_f32(const float* d_y_in, const float* d_z_gate,
                                     const float* d_norm_w, float* d_out_y, uint32_t M,
                                     uint32_t H_v, uint32_t D_v, float eps, uint32_t z_sigmoid,
                                     void* hip_stream);

// mHC: per-stream RMSNorm. h, u: [M][hc_count][D]; norm_w: [hc_count][D];
// u = h * rsqrt(mean(h^2) + eps) * (unit_offset ? 1 + w : w). d_u_flat may alias d_h.
int32_t be_hip_mhc_rmsnorm_f32(const float* d_h, const float* d_norm_w, float* d_u_flat,
                               uint32_t M, uint32_t D, uint32_t hc_count, float eps,
                               uint32_t unit_offset, void* hip_stream);

// mHC: a[i] = silu(a[i] / hc_count), in place.
int32_t be_hip_mhc_scale_silu_f32(float* d_a, uint32_t total_elems, uint32_t hc_count,
                                  void* hip_stream);

// mHC: x_out[m, d] = (1 / hc_count) * sum_s sigmoid(m_pre[m, s, d]) * u[m, s, d].
int32_t be_hip_mhc_sigmoid_mix_f32(const float* d_m_pre, const float* d_u, float* d_x_out,
                                   uint32_t M, uint32_t D, uint32_t hc_count, void* hip_stream);

// mHC: h[m, s, d] += 2 * sigmoid(inj_pre[m, s] / hc_count) * block_out[m, d].
int32_t be_hip_mhc_inject_add_f32(float* d_h, const float* d_inj_pre, const float* d_block_out,
                                  uint32_t M, uint32_t D, uint32_t hc_count, void* hip_stream);

// x[i] *= sigmoid(gate[i]).
int32_t be_hip_mul_sigmoid_gate_f32(float* d_x, const float* d_gate, uint32_t n, void* hip_stream);

#ifdef __cplusplus
}
#endif

#endif  // BE_HIP_QWEN4_OPS_H
