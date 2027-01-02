#ifndef BLOODENGINE_METAL_CTX_H
#define BLOODENGINE_METAL_CTX_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "be_lyber_api.h"
#include "be_safetensors.h"

#define BE_FORWARD_CHECKS 1
#include <stdexcept>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace be {

// Query macOS task_vm_info phys_footprint (actual unified memory footprint, no double-counting)
uint64_t query_phys_footprint_bytes();

// High-resolution monotonic clock in milliseconds
double now_ms();

// Compute exact JANGT v2_halfbits L=12 code stats (mu0, mu1, isd0, isd1)
void jangt_code_stats(float kbits, uint32_t& out_kmode, uint32_t& out_mult,
                      float& mu0, float& mu1, float& isd0, float& isd1);

struct QuantMatrix {
    enum Kind : uint8_t {
        NONE      = 0,
        BF16      = 1,
        F16       = 2,
        F32       = 3,
        AFFINE_Q8 = 4, // MLX affine group_size=64, bits=8 (weight u32, scales, biases)
        AFFINE_Q4 = 5, // MLX affine group_size=64, bits=4
        JANGH3    = 6, // OddCubicV2 3-bit H32 (tq2_packed u32, tq2_scales f16)
        JANGT15   = 7, // v2_halfbits L=12 K in {1, 1.5, 2} H128 (jt_packed u32, jt_scale f16, jt_su f16, optional jt_cs, jt_ocol, jt_wout)
        AFFINE_Q3 = 8, // MLX affine group_size=64, bits=3 (3 u32 words / 32 weights)
        AFFINE_Q2 = 9, // MLX affine group_size=64, bits=2 (1 u32 word / 16 weights)
    };
    bool is_affine_lowbit() const {
        return kind == AFFINE_Q4 || kind == AFFINE_Q3 || kind == AFFINE_Q2;
    }
    Kind     kind = NONE;
    uint32_t E = 1;       // Number of experts (1 for dense matrix)
    uint32_t N = 0;       // Output rows per expert
    uint32_t K = 0;       // Input cols
    uint32_t group_size = 64;
    uint32_t bits = 8;
    float    jt_kbits = 0.0f; // 1.0, 1.5, 2.0 for JANGT15
    uint32_t jt_n_out = 0;    // Outlier columns per expert (0, 4, 8)
    uint32_t words_per_row = 0;

    id<MTLBuffer> weight = nil;   // BF16/F16/F32 or packed u32 (affine / tq2_packed / jt_packed)
    id<MTLBuffer> scales = nil;   // affine scales / tq2_scales / jt_scale
    id<MTLBuffer> biases = nil;   // affine biases
    id<MTLBuffer> jt_su  = nil;   // [K] f16 H128 input signs
    id<MTLBuffer> jt_cs  = nil;   // [E, K] f16 optional down_proj channel scales
    id<MTLBuffer> jt_ocol = nil;  // [E, n_out] i16/i32 outlier col indices
    id<MTLBuffer> jt_wout = nil;  // [E, N, n_out] f16 outlier weights
    id<MTLBuffer> bias   = nil;   // Optional additive bias [N]

    // The pager stores each MLX projection as a (weight, scales, biases) triple.
    QuantMatrix staged_affine(const std::vector<id<MTLBuffer>>& buffers, size_t offset, uint32_t experts) const {
        QuantMatrix staged = *this;
        staged.E = experts;
        staged.weight = buffers[offset];
        staged.scales = buffers[offset+1];
        staged.biases = buffers[offset+2];
        return staged;
    }

    uint64_t resident_bytes = 0;
    DType    scales_dtype = DType::BF16;
    DType    weight_dtype = DType::BF16;
};

struct MetalTelemetryCounters {
    std::atomic<uint64_t> metal3_dispatches{0};
    std::atomic<uint64_t> m4_nax_bf16_dispatches{0};
    std::atomic<uint64_t> m4_nax_int8_dispatches{0};
    std::atomic<uint64_t> cpu_fallback_ops{0};
    std::atomic<uint64_t> cmd_buffers{0};
    std::atomic<uint64_t> sync_waits{0};
    double gpu_time_ms = 0.0;

    void reset() {
        metal3_dispatches.store(0);
        m4_nax_bf16_dispatches.store(0);
        m4_nax_int8_dispatches.store(0);
        cpu_fallback_ops.store(0);
        cmd_buffers.store(0);
        sync_waits.store(0);
        gpu_time_ms = 0.0;
    }
};

class MetalContext {
public:
    MetalContext() = default;
    // Only native forward passes opt in. Importers retain their existing nil/error API.
    struct ForwardError : std::runtime_error { using std::runtime_error::runtime_error; };
    class ForwardChecks {
        MetalContext* prev_;
    public:
        explicit ForwardChecks(MetalContext& ctx) : prev_(active_) {
            if (ctx.failed_.load()) throw ForwardError("Metal failure: reload engine");
            active_ = &ctx;
        }
        ForwardChecks(const ForwardChecks&) = delete;
        ForwardChecks& operator=(const ForwardChecks&) = delete;
        ~ForwardChecks() { active_ = prev_; }
    };
    void require_completed(id<MTLCommandBuffer> cb) {
        if (active_ == this && (!cb || cb.status != MTLCommandBufferStatusCompleted)) {
            failed_.store(true);
            throw ForwardError("Metal command did not complete; reload engine");
        }
    }
private:
    inline static thread_local MetalContext* active_ = nullptr;
    std::atomic<bool> failed_{false};
public:
    ~MetalContext() = default;

    bool init(uint32_t force_metal3, std::string& err);

    id<MTLDevice>       device() const { return device_; }
    id<MTLCommandQueue> queue()  const { return queue_; }
    const be_device_caps_t& caps() const { return caps_; }
    bool use_nax_bf16() const { return caps_.has_nax_mpp != 0 && !caps_.force_metal3; }
    bool use_nax_int8() const { return caps_.has_nax_int8 != 0 && !caps_.force_metal3; }

    id<MTLComputePipelineState> pso_m3(const std::string& name, std::string& err);
    id<MTLComputePipelineState> pso_ops(const std::string& name, std::string& err);
    id<MTLComputePipelineState> pso_m4(const std::string& name, std::string& err);

    // Load a complete QuantMatrix (BF16 / F32 / AFFINE_Q8 / AFFINE_Q4 / JANGH3 / JANGT15) by prefix!
    // Automatically detects format from SafetensorsRepo keys; fails loudly if prefix not found.
    bool load_quant_matrix(const SafetensorsRepo& repo, const std::string& prefix,
                           QuantMatrix& out_mat, bool nocache, std::string& err,
                           uint64_t* bytes_counter = nullptr, bool load_bias = false,
                           bool skip_weights = false);

    // Validate all three stacked tensors even in nonresident mode.
    bool load_affine_expert(const SafetensorsRepo& repo, const std::string& prefix,
                            QuantMatrix& out, uint32_t E, uint32_t N, uint32_t K,
                            std::string& err, std::vector<std::string>* page_keys = nullptr,
                            uint64_t* bytes_counter = nullptr);

    // Allocate unified-memory MTLBuffer (StorageModeShared)
    id<MTLBuffer> alloc_shared(size_t nbytes, const void* init_data = nullptr);

    // Allocate GPU-private MTLBuffer (StorageModePrivate, zero CPU coherence overhead)
    id<MTLBuffer> alloc_private(size_t nbytes);

    // Load a safetensors tensor directly into unified MTLBuffer (via pread, optionally F_NOCACHE)
    id<MTLBuffer> load_tensor_buf(const SafetensorsRepo& repo, const std::string& name,
                                  const TensorInfo** out_ti, bool nocache, std::string& err,
                                  uint64_t* bytes_counter = nullptr);

    // Submit command buffer, wait for completion, and record GPU hardware timestamps!
    void commit_and_wait(id<MTLCommandBuffer> cb, double* out_gpu_ms = nullptr);

    // Core dispatch helpers (record Metal 3 vs Metal 4 NAX counters automatically!)
    void dispatch_linear(id<MTLComputeCommandEncoder> enc,
                         const QuantMatrix& mat,
                         id<MTLBuffer> x_buf, uint64_t x_off, DType x_dtype,
                         id<MTLBuffer> y_buf, uint64_t y_off, DType y_dtype,
                         uint32_t M,
                         bool use_fused,
                         bool allow_nax_int8,
                         id<MTLBuffer> scratch_buf = nil);

    // Direct tensor unpack to FP32 on GPU (for numerical verification against vMLX!)
    bool dequant_rows_gpu(const QuantMatrix& mat,
                          uint32_t expert_idx,
                          uint32_t row_start,
                          uint32_t num_rows,
                          std::vector<float>& out_f32,
                          std::string& err);

    // Run numerical probe on Metal 4 NAX MPP BF16 and INT8 kernels before enabling!
    bool run_nax_numerical_probe(float& out_bf16_err, float& out_int8_err, std::string& err);

    MetalTelemetryCounters counters;

private:
    id<MTLDevice>        device_ = nil;
    id<MTLCommandQueue>  queue_ = nil;
    id<MTLLibrary>       lib_m3_ = nil;
    id<MTLLibrary>       lib_ops_ = nil;
    id<MTLLibrary>       lib_m4_ = nil;
    be_device_caps_t     caps_{};

    std::mutex pso_mu_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_m3_cache_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_ops_cache_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_m4_cache_;
};

// Utility to locate precompiled .metallib alongside dylib or worktree
std::string locate_metallib(const char* filename);

} // namespace be

#endif // BLOODENGINE_METAL_CTX_H
