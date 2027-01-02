/*
 * weights.h — the weight matrices of a model on a Vulkan device: loading, freeing and multiplying them.
 * Shared by every model class.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VULKAN_WEIGHTS_H
#define BLOODENGINE_VULKAN_WEIGHTS_H

#include "safetensors_map.h"
#include "vk_context.h"

#include <string>
#include <vector>

namespace bloodengine::vulkan {

enum WeightFormat : uint32_t { FMT_BF16 = 0, FMT_F16 = 1, FMT_F32 = 2, FMT_AFFINE = 3, FMT_FP8 = 4 };

/* One weight matrix. A matrix over the device's buffer limit is cut into row ranges. */
struct Matrix {
    struct Part { Buf w, s, b; uint32_t row0 = 0, rows = 0; };
    uint32_t N = 0, K = 0;
    uint32_t fmt = FMT_BF16, bits = 0, gs = 1, wpr = 0, gpr = 0, sb_fmt = 0;
    std::vector<Part> parts;
    Buf bias; /* FP32, empty without a bias */
};

void record_linear(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Matrix& m,
                   const Buf& x, const Buf& y, uint32_t M, uint32_t x_row0, float y_scale = 1.0f);
void record_expert_linear(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Matrix& m,
                          const Buf& x, const Buf& y, const Buf& expert_ids,
                          uint32_t M, uint32_t chosen, uint32_t rows, bool x_per_choice);

/* These throw std::invalid_argument for a tensor that is missing, has another shape or a type we can't compute,
 * and mark what they read as used. `base` is a name without ".weight". The caller frees the result. */
Matrix load_matrix(Context& ctx, TensorModel& st, const std::string& base, uint64_t N, uint64_t K, bool need_bias);
/* Equal matrices below each other, as the experts of a layer are. Only a stack of one can have a bias. */
Matrix load_stack(Context& ctx, TensorModel& st, const std::vector<std::string>& bases, uint64_t N, uint64_t K, bool need_bias,
                  uint64_t expert_rows = 0); /* expert_rows: one 3D GGUF expert tensor, cut between experts */
/* A vector of n values, FP32 on the device. */
Buf load_vector(Context& ctx, TensorModel& st, const std::string& name, uint64_t n);
void free_matrix(Context& ctx, Matrix& m);

/* Settings from config.json. */
[[noreturn]] void refuse(const std::string& message);
uint32_t cfg_u32(const Json& c, const char* key, uint64_t def, uint64_t max); /* 0 is refused */
double cfg_num(const Json* c, const char* key, double def);
bool cfg_bool(const Json& c, const char* key, bool def);
std::string cfg_str(const Json* c, const char* key, const char* def);

} // namespace bloodengine::vulkan

#endif
