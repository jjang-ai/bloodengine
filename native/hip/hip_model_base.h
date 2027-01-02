// BloodEngine HIP backend: common interface and error types for GPU decode models.
// Licensed under the MIT License.
//
// Pure C++ header: no HIP headers, so the C ABI layer and CPU-only test doubles can include it.
#ifndef BE_HIP_MODEL_BASE_H
#define BE_HIP_MODEL_BASE_H

#include <cstdint>
#include <stdexcept>

namespace bloodengine::hip {

// The GPU or HIP runtime can't be used right now (no device, bad BE_HIP_DEVICE, driver error).
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A device allocation failed.
struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class HipModel {
public:
    virtual ~HipModel() = default;

    virtual uint32_t vocab() const = 0;
    virtual uint32_t max_context() const = 0;
    virtual uint32_t max_slots() const = 0;
    virtual uint64_t kv_bytes() const = 0;

    // False when per-slot recurrent state prevents rewinding a slot to an earlier position.
    virtual bool supports_prefix_truncate() const { return true; }

    // Runs token_id at row `pos` of slot `slot`. With want_logits, returns the greedy next token
    // and, when out_logits_host is non-null, copies vocab() fp32 logits there; otherwise returns
    // 0 without synchronizing.
    virtual int32_t step(uint32_t slot, int32_t token_id, uint32_t pos, bool want_logits,
                         float* out_logits_host) = 0;
};

}  // namespace bloodengine::hip

#endif  // BE_HIP_MODEL_BASE_H
