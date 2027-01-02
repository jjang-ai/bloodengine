// BloodEngine HIP backend: dense transformer decode operators (gfx90a wave64) public header.
// Licensed under the MIT License.
//
// Pure C/C++ header: safe to include from CPU-only host code (no HIP runtime needed).
// All launchers are asynchronous on `hip_stream` (nullptr = default stream) and return
// 0 on success, -1 on invalid arguments, -3 on a HIP launch error. Zero-sized work is a no-op.
#ifndef BE_HIP_DENSE_OPS_H
#define BE_HIP_DENSE_OPS_H

#include <stddef.h>
#include <stdint.h>

// Threads per workgroup for every dense kernel (4 x wave64).
#define BE_HIP_DENSE_THREADS 256u
// Largest head_dim supported by be_hip_sdpa_decode_f32 (4 dims per lane x 64 lanes).
#define BE_HIP_SDPA_MAX_HEAD_DIM 256u
// Stage-1 workgroup cap for be_hip_argmax_f32; scratch buffers need this many entries.
#define BE_HIP_ARGMAX_MAX_SPLITS 64u

#ifdef __cplusplus
extern "C" {
#endif

// d_out[0..hidden) = dequant(row token_id) of a lossless SoA Q8_0 table laid out as
// qs[row*nb*32 + b*32 + i], scales[row*nb + b] (fp16 bits), nb = (hidden + 31) / 32.
int32_t be_hip_embed_q8_0_soa_f32(const int8_t* d_qs, const uint16_t* d_scales, uint32_t token_id,
                                  uint32_t hidden, float* d_out, void* hip_stream);

// out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]; single vector, any n. d_out may alias d_x.
int32_t be_hip_rmsnorm_f32(const float* d_x, const float* d_w, float* d_out, uint32_t n, float eps,
                           void* hip_stream);

// In place, per head: optional RMSNorm (d_q_norm / d_k_norm may be nullptr) then NEOX split-half
// RoPE on dims [0, rope_dims). K and V heads are stored to the caches at row `pos`:
//   cache[(pos * n_kv_heads + h) * head_dim + d].
// rope_dims must be even and <= head_dim; rope_freq_base must be finite and > 0.
int32_t be_hip_qk_norm_rope_kv_f32(float* d_q, float* d_k, const float* d_v, const float* d_q_norm,
                                   const float* d_k_norm, float* d_k_cache, float* d_v_cache,
                                   uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                   uint32_t rope_dims, uint32_t pos, float rope_freq_base,
                                   float eps, void* hip_stream);

// Single-token GQA attention over cache rows [0, seq_len): out[h] = softmax(scale * q.K) V,
// kv head = h / (n_heads / n_kv_heads). Requires n_heads % n_kv_heads == 0,
// 1 <= head_dim <= BE_HIP_SDPA_MAX_HEAD_DIM, seq_len >= 1.
int32_t be_hip_sdpa_decode_f32(const float* d_q, const float* d_k_cache, const float* d_v_cache,
                               float* d_out, uint32_t n_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t seq_len, float scale, void* hip_stream);

// out[i] = silu(gate[i]) * up[i]. d_out may alias either input.
int32_t be_hip_swiglu_f32(const float* d_gate, const float* d_up, float* d_out, uint32_t n,
                          void* hip_stream);

// dst[i] += src[i].
int32_t be_hip_add_f32(float* d_dst, const float* d_src, uint32_t n, void* hip_stream);

// *d_out_idx = index of the largest non-NaN logit (lowest index wins ties; 0 if every logit is
// NaN). Scratch arrays need BE_HIP_ARGMAX_MAX_SPLITS entries. n must be <= INT32_MAX.
int32_t be_hip_argmax_f32(const float* d_logits, uint32_t n, float* d_scratch_val,
                          int32_t* d_scratch_idx, int32_t* d_out_idx, void* hip_stream);

#ifdef __cplusplus
}
#endif

#endif  // BE_HIP_DENSE_OPS_H
