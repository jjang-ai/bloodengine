// BloodEngine HIP backend: Qwen4 hybrid MoE / Gated DeltaNet / mHC GGUF model (one AMD GPU).
// Licensed under the MIT License.
//
// Pure C++ header: no HIP headers. The GPU implementation lives in hip_qwen4_model.hip.
#ifndef BE_HIP_QWEN4_MODEL_H
#define BE_HIP_QWEN4_MODEL_H

#include "hip_model_base.h"

#include <cstdint>
#include <memory>
#include <string>

namespace bloodengine::hip {

// Unsupported model files or configurations throw std::invalid_argument.
class Qwen4Model : public HipModel {
public:
    // model_path: a single .gguf, the first shard of a split GGUF, or a directory holding one.
    // max_context 0 = min(n_ctx_train, 4096); max_batch 0 = 1 slot (capped at 64).
    Qwen4Model(const std::string& model_path, uint32_t max_context, uint32_t max_batch);
    ~Qwen4Model() override;
    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    uint32_t vocab() const override;
    uint32_t max_context() const override;
    uint32_t max_slots() const override;
    uint64_t kv_bytes() const override;
    bool supports_prefix_truncate() const override { return false; }

    int32_t step(uint32_t slot, int32_t token_id, uint32_t pos, bool want_logits,
                 float* out_logits_host) override;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace bloodengine::hip

#endif  // BE_HIP_QWEN4_MODEL_H
