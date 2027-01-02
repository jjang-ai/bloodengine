/*
 * vulkan_config_test.cpp — ABI configuration preflight, no GPU or model loading.
 *
 * Licensed under the MIT License.
 */
#include "bloodengine_engine_abi.h"
#include "dense_model.h"
#include "qwen4_model.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <cstdint>

// Link the production ABI translation unit against a constructor double.
// Its initializer expression throws before Context (which initializes Vulkan)
// is constructed. Count attempts to distinguish preflight from construction.
namespace {
int construction_attempts = 0;
}
namespace bloodengine::vulkan {
SiglipVisionEncoder::~SiglipVisionEncoder() {}
// Explicit member initializer expression throws before Context is constructed.
DenseModel::DenseModel(const std::string&, uint32_t, uint32_t)
    : ctx_((++construction_attempts, throw std::runtime_error("expected no-GPU construction sentinel"), false)) {}
DenseModel::DenseModel(const std::string&, uint32_t, uint32_t, bool)
    : ctx_((++construction_attempts, throw std::runtime_error("expected no-GPU construction sentinel"), false)) {}
DenseModel::~DenseModel() {}
uint32_t DenseModel::vision_tokens() const { return 0; }
void DenseModel::encode_image(const float*, uint32_t, uint32_t, float*) {
    throw std::runtime_error("unexpected encode_image");
}
void DenseModel::step(const int32_t*, const uint32_t*, uint32_t, const Group*, uint32_t, uint32_t, bool) {
    throw std::runtime_error("unexpected step");
}
void DenseModel::step_multimodal(const int32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const float*, uint32_t,
                                 uint32_t, const Group*, uint32_t, uint32_t, bool) {
    throw std::runtime_error("unexpected step_multimodal");
}
Qwen4Model::Qwen4Model(const std::string&, uint32_t)
    : ctx_((++construction_attempts, throw std::runtime_error("expected no-GPU construction sentinel"), false)) {}
Qwen4Model::~Qwen4Model() {}
void Qwen4Model::reset_state() {}
void Qwen4Model::step(const int32_t*, uint32_t, uint32_t, bool) {
    throw std::runtime_error("unexpected step");
}
}

int main() {
    const char model[] = "no-model-path-needed";
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 32;
    cfg.max_batch = 1;
    cfg.model_dir_ptr = reinterpret_cast<uintptr_t>(model);
    struct Case {uint32_t mode; int32_t expected; int delta; const char* name;};
    const Case cases[] = {
        {999, BE_ERR_INVALID_ARG, 0, "undefined prefix mode"},
        {UINT32_MAX, BE_ERR_INVALID_ARG, 0, "UINT32_MAX prefix mode"},
        {BE_PREFIX_CACHE_SSD, BE_ERR_UNSUPPORTED, 0, "SSD prefix mode"},
        {BE_PREFIX_CACHE_AUTO, BE_ERR_DISPATCH_FAILED, 1, "AUTO reaches construction"},
        {BE_PREFIX_CACHE_OFF, BE_ERR_DISPATCH_FAILED, 1, "OFF reaches construction"},
        {BE_PREFIX_CACHE_RAM, BE_ERR_DISPATCH_FAILED, 1, "RAM reaches construction"},
    };
    int failed = 0;
    // The ABI must clear the output handle on every rejected request.
    uintptr_t sentinel_storage = 0;
    for (const auto& c : cases) {
        cfg.prefix_cache_mode = c.mode;
        be_engine_v2_t* out = reinterpret_cast<be_engine_v2_t*>(&sentinel_storage);
        const int before = construction_attempts;
        const int32_t rc = be_engine_v2_create_configured(BE_BACKEND_VULKAN, &cfg, &out);
        const bool ok = rc == c.expected && out == nullptr && construction_attempts-before == c.delta;
        std::printf("%s %s: rc=%d expected=%d null=%d constructor_attempts=%d\n",
            ok ? "PASS" : "FAIL", c.name, rc, c.expected, out == nullptr, construction_attempts-before);
        if (!ok) ++failed;
    }
    std::printf("%zu cases, %d failed; no GPU or model was used\n", sizeof(cases)/sizeof(cases[0]), failed);
    return failed ? 1 : 0;
}
