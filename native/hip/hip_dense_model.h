// BloodEngine HIP backend: dense Q8_0 GGUF model (single-token decode on one AMD GPU).
// Licensed under the MIT License.
//
// Pure C++ header: no HIP headers, so the C ABI layer and CPU-only test doubles can include it.
// The GPU implementation lives in hip_dense_model.hip; CPU-only builds provide a stub that
// reports the model as unsupported.
#ifndef BE_HIP_DENSE_MODEL_H
#define BE_HIP_DENSE_MODEL_H

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace bloodengine::hip {

// The GPU or HIP runtime can't be used right now (no device, bad BE_HIP_DEVICE, driver error).
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A device allocation failed.
struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Unsupported model files or configurations throw std::invalid_argument.
class DenseModel {
public:
    // model_path: a single-file Q8_0 GGUF, or a directory holding exactly one .gguf file.
    // max_context 0 = min(n_ctx_train, 4096); max_batch 0 = 1 slot (capped at 64).
    DenseModel(const std::string& model_path, uint32_t max_context, uint32_t max_batch);
    ~DenseModel();
    DenseModel(const DenseModel&) = delete;
    DenseModel& operator=(const DenseModel&) = delete;

    uint32_t vocab() const;
    uint32_t max_context() const;
    uint32_t max_slots() const;
    uint64_t kv_bytes() const;

    // Runs token_id at row `pos` of KV slot `slot` (rows [0, pos) must already hold the same
    // chat). With want_logits, returns the greedy next token and, when out_logits_host is
    // non-null, copies vocab() fp32 logits there; otherwise returns 0 without synchronizing.
    int32_t step(uint32_t slot, int32_t token_id, uint32_t pos, bool want_logits,
                 float* out_logits_host);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace bloodengine::hip

#endif  // BE_HIP_DENSE_MODEL_H
