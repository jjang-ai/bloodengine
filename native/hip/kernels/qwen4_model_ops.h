// BloodEngine HIP backend: Qwen4 single-token model operators.
// Licensed under the MIT License.
//
// Pure C/C++ header. Launches are asynchronous (null stream uses the default stream).
// Returns 0 on success or empty work, -1 on invalid arguments, -3 on HIP launch error.
#ifndef BE_HIP_QWEN4_MODEL_OPS_H
#define BE_HIP_QWEN4_MODEL_OPS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Copy x[D] into every row of h[hc_count][D].
int32_t be_hip_tile_embed_f32(const float* d_x, float* d_h, uint32_t D, uint32_t hc_count,
                             void* hip_stream);

// Split q_proj[n_heads][2][head_dim] into q and gate, each [n_heads][head_dim].
int32_t be_hip_split_q_gate_f32(const float* d_q_proj, float* d_q, float* d_gate, uint32_t n_heads,
                               uint32_t head_dim, void* hip_stream);

// Apply the PLE gate and causal depthwise convolution to h[hc_count][D] in place.
// e_v is shared across streams. Convolution weights are [hc_count * D][conv_k].
// State is oldest first, [(conv_k - 1) * dilation][hc_count * D], and may be null for conv_k == 1.
int32_t be_hip_ple_apply_f32(const float* d_e_kv_k, const float* d_e_v, float* d_h,
                            const float* d_norm_key, const float* d_norm_query,
                            const float* d_norm_conv, const float* d_conv_w, float* d_conv_st,
                            uint32_t D, uint32_t hc_count, uint32_t conv_k, uint32_t dilation,
                            float eps, uint32_t unit_offset, void* hip_stream);

#ifdef __cplusplus
}
#endif

#endif  // BE_HIP_QWEN4_MODEL_OPS_H
