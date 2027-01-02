#import "be_metal_ctx.h"

#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <sstream>

namespace be {

uint64_t query_phys_footprint_bytes() {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count);
    if (kr == KERN_SUCCESS) {
        return (uint64_t)vm_info.phys_footprint;
    }
    return 0;
}

double now_ms() {
    static mach_timebase_info_data_t tb{};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) * 1e-6;
}

static std::string sysctl_str(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "";
    std::string out(len, '\0');
    if (sysctlbyname(name, &out[0], &len, nullptr, 0) != 0) return "";
    while (!out.empty() && (out.back() == '\0' || out.back() == '\n')) out.pop_back();
    return out;
}

std::string locate_metallib(const char* filename) {
    const char* env_dir = getenv("BE_METALLIB_DIR");
    if (env_dir && env_dir[0]) {
        std::string p = std::string(env_dir) + "/" + filename;
        if (access(p.c_str(), R_OK) == 0) return p;
    }
    Dl_info dli{};
    if (dladdr((const void*)&locate_metallib, &dli) && dli.dli_fname) {
        std::string path(dli.dli_fname);
        size_t slash = path.find_last_of('/');
        if (slash != std::string::npos) {
            std::string cand = path.substr(0, slash + 1) + filename;
            if (access(cand.c_str(), R_OK) == 0) return cand;
        }
    }
    const char* fallbacks[] = {
        "./native/metal/lyber",
        "."
    };
    for (const char* dir : fallbacks) {
        std::string cand = std::string(dir) + "/" + filename;
        if (access(cand.c_str(), R_OK) == 0) return cand;
    }
    return filename;
}

// Compute exact JANGT v2_halfbits code stats (mu0, mu1, isd0, isd1) over all 4096 12-bit states!
void jangt_code_stats(float kbits, uint32_t& out_kmode, uint32_t& out_mult,
                      float& mu0, float& mu1, float& isd0, float& isd1) {
    if (kbits < 1.25f) {
        out_kmode = 0; out_mult = 590428815u;
    } else if (kbits < 1.75f) {
        out_kmode = 1; out_mult = 2124823417u;
    } else {
        out_kmode = 2; out_mult = 636231159u;
    }
    double sum0 = 0.0, sum1 = 0.0;
    std::vector<double> c0(4096), c1(4096);
    auto f16_to_f64 = [](uint16_t h) -> double {
        uint32_t sign = (h >> 15) & 1u;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        double val = 0.0;
        if (exp == 0) val = ldexp((double)mant, -24);
        else if (exp == 31) val = mant ? NAN : INFINITY;
        else val = ldexp((double)(1024u + mant), (int)exp - 25);
        return sign ? -val : val;
    };
    for (uint32_t s = 0; s < 4096; ++s) {
        uint32_t p = ((s * out_mult) & 0x8FFF8FFFu) | 0x30003000u;
        double v0 = f16_to_f64((uint16_t)(p & 0xFFFFu));
        double v1 = f16_to_f64((uint16_t)(p >> 16));
        c0[s] = v0; c1[s] = v1;
        sum0 += v0; sum1 += v1;
    }
    double m0 = sum0 / 4096.0, m1 = sum1 / 4096.0;
    double var0 = 0.0, var1 = 0.0;
    for (uint32_t s = 0; s < 4096; ++s) {
        double d0 = c0[s] - m0;
        double d1 = c1[s] - m1;
        var0 += d0 * d0;
        var1 += d1 * d1;
    }
    mu0  = (float)m0;
    mu1  = (float)m1;
    isd0 = (float)(1.0 / sqrt(var0 / 4096.0));
    isd1 = (float)(1.0 / sqrt(var1 / 4096.0));
}

bool MetalContext::init(uint32_t force_metal3, std::string& err) {
    memset(&caps_, 0, sizeof(caps_));
    caps_.force_metal3 = force_metal3 ? 1u : 0u;

    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
        err = "MTLCreateSystemDefaultDevice() returned nil";
        return false;
    }
    queue_ = [device_ newCommandQueue];
    if (!queue_) {
        err = "newCommandQueue returned nil";
        return false;
    }

    NSString* dname = [device_ name];
    strlcpy(caps_.device_name, dname ? [dname UTF8String] : "Unknown Metal GPU", sizeof(caps_.device_name));

    std::string os_prod = sysctl_str("kern.osproductversion");
    std::string os_build = sysctl_str("kern.osversion");
    snprintf(caps_.os_version, sizeof(caps_.os_version), "macOS %s (%s)", os_prod.c_str(), os_build.c_str());
    strlcpy(caps_.metal_sdk_version, "Metal 3.2 + Metal 4.0 MPP", sizeof(caps_.metal_sdk_version));

    uint64_t memsize = 0;
    size_t mlen = sizeof(memsize);
    sysctlbyname("hw.memsize", &memsize, &mlen, nullptr, 0);
    caps_.unified_memory_bytes = memsize;
    caps_.recommended_working_set_bytes = (uint64_t)[device_ recommendedMaxWorkingSetSize];

    std::string dn_s(caps_.device_name);
    if (dn_s.find("M5") != std::string::npos)      caps_.chip_generation = 5;
    else if (dn_s.find("M4") != std::string::npos) caps_.chip_generation = 4;
    else if (dn_s.find("M3") != std::string::npos) caps_.chip_generation = 3;
    else if (dn_s.find("M2") != std::string::npos) caps_.chip_generation = 2;
    else if (dn_s.find("M1") != std::string::npos) caps_.chip_generation = 1;
    caps_.dual_die_ultra = (dn_s.find("Ultra") != std::string::npos) ? 1u : 0u;

    caps_.has_metal3 = [device_ supportsFamily:MTLGPUFamilyMetal3] ? 1u : 0u;
    if ([device_ supportsFamily:MTLGPUFamilyApple9]) caps_.gpu_family_gen = 9;
    if (caps_.chip_generation >= 5) caps_.gpu_family_gen = 10;

    // Load portable Metal 3.2 metallib (always required)
    std::string m3_path = locate_metallib("be_kernels_m3.metallib");
    strlcpy(caps_.metallib_m3_path, m3_path.c_str(), sizeof(caps_.metallib_m3_path));
    NSError* nserr = nil;
    NSURL* m3_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:m3_path.c_str()]];
    lib_m3_ = [device_ newLibraryWithURL:m3_url error:&nserr];
    if (!lib_m3_) {
        err = "Failed to load Metal 3.2 metallib at " + m3_path + ": " +
              (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
        return false;
    }

    // Load portable Metal 3.2 core ops metallib (be_kernels_ops.metallib)
    std::string ops_path = locate_metallib("be_kernels_ops.metallib");
    nserr = nil;
    NSURL* ops_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:ops_path.c_str()]];
    lib_ops_ = [device_ newLibraryWithURL:ops_url error:&nserr];
    if (!lib_ops_) {
        err = "Failed to load Metal 3.2 ops metallib at " + ops_path + ": " +
              (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
        return false;
    }

    // Attempt Metal 4.0 NAX/MPP metallib ONLY on M5+ and when !force_metal3
    caps_.has_metal4 = 0;
    caps_.has_nax_mpp = 0;
    caps_.has_nax_int8 = 0;
    if (!caps_.force_metal3 && caps_.chip_generation >= 5) {
        std::string m4_path = locate_metallib("be_kernels_m4_nax.metallib");
        strlcpy(caps_.metallib_m4_path, m4_path.c_str(), sizeof(caps_.metallib_m4_path));
        if (access(m4_path.c_str(), R_OK) == 0) {
            nserr = nil;
            NSURL* m4_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:m4_path.c_str()]];
            lib_m4_ = [device_ newLibraryWithURL:m4_url error:&nserr];
            if (lib_m4_) {
                caps_.has_metal4 = 1;
                float bf16_err = 999.0f, int8_err = 999.0f;
                std::string probe_err;
                if (run_nax_numerical_probe(bf16_err, int8_err, probe_err)) {
                    caps_.nax_bf16_probe_max_err = bf16_err;
                    caps_.nax_int8_probe_max_err = int8_err;
                    if (bf16_err < 1e-2f) caps_.has_nax_mpp = 1;
                    if (int8_err < 1e-3f) caps_.has_nax_int8 = 1;
                }
            }
        }
    }
    return true;
}

id<MTLComputePipelineState> MetalContext::pso_m3(const std::string& name, std::string& err) {
    std::lock_guard<std::mutex> lk(pso_mu_);
    auto it = pso_m3_cache_.find(name);
    if (it != pso_m3_cache_.end()) return it->second;
    id<MTLFunction> fn = [lib_m3_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { err = "Metal 3 function not found: " + name; return nil; }
    NSError* nserr = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        err = "Metal 3 PSO build failed for " + name + ": " +
              (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    pso_m3_cache_[name] = pso;
    return pso;
}

id<MTLComputePipelineState> MetalContext::pso_ops(const std::string& name, std::string& err) {
    if (!lib_ops_) { err = "Metal 3.2 ops library not loaded"; return nil; }
    std::lock_guard<std::mutex> lk(pso_mu_);
    auto it = pso_ops_cache_.find(name);
    if (it != pso_ops_cache_.end()) return it->second;
    id<MTLFunction> fn = [lib_ops_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { err = "Metal 3.2 ops function not found: " + name; return nil; }
    NSError* nserr = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        err = "Metal 3.2 ops PSO build failed for " + name + ": " +
              (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    pso_ops_cache_[name] = pso;
    return pso;
}

id<MTLComputePipelineState> MetalContext::pso_m4(const std::string& name, std::string& err) {
    if (!lib_m4_) { err = "Metal 4 library not loaded"; return nil; }
    std::lock_guard<std::mutex> lk(pso_mu_);
    auto it = pso_m4_cache_.find(name);
    if (it != pso_m4_cache_.end()) return it->second;
    id<MTLFunction> fn = [lib_m4_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { err = "Metal 4 function not found: " + name; return nil; }
    NSError* nserr = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        err = "Metal 4 PSO build failed for " + name + ": " +
              (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    pso_m4_cache_[name] = pso;
    return pso;
}

id<MTLBuffer> MetalContext::alloc_shared(size_t nbytes, const void* init_data) {
    size_t sz = nbytes ? nbytes : 16;
    if (!device_ || sz > [device_ maxBufferLength]) {
        if (active_ == this) {
            failed_.store(true);
            throw ForwardError("Metal allocation exceeds device limit or missing device");
        }
        return nil;
    }
    id<MTLBuffer> result = init_data && nbytes > 0
        ? [device_ newBufferWithBytes:init_data length:sz options:MTLResourceStorageModeShared]
        : [device_ newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (active_ == this && !result) {
        failed_.store(true);
        throw ForwardError("Metal scratch allocation failed; reload engine");
    }
    return result;
}

id<MTLBuffer> MetalContext::alloc_private(size_t nbytes) {
    size_t sz = nbytes ? nbytes : 16;
    if (!device_ || sz > [device_ maxBufferLength]) {
        if (active_ == this) {
            failed_.store(true);
            throw ForwardError("Metal private allocation exceeds device limit or missing device");
        }
        return nil;
    }
    id<MTLBuffer> result = [device_ newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (active_ == this && !result) {
        failed_.store(true);
        throw ForwardError("Metal private scratch allocation failed; reload engine");
    }
    return result;
}

id<MTLBuffer> MetalContext::load_tensor_buf(const SafetensorsRepo& repo, const std::string& name,
                                            const TensorInfo** out_ti, bool nocache, std::string& err,
                                            uint64_t* bytes_counter) {
    const TensorInfo* ti = repo.find(name);
    if (!ti) { err = "missing required tensor: " + name; return nil; }
    if (out_ti) *out_ti = ti;
    id<MTLBuffer> buf = alloc_shared((size_t)ti->nbytes);
    if (!buf) { err = "MTLBuffer allocation failed for " + name; return nil; }
    if (!repo.read_tensor_bytes(*ti, [buf contents], 0, ti->nbytes, nocache, err)) {
        return nil;
    }
    if (bytes_counter) *bytes_counter += ti->nbytes;
    return buf;
}

void MetalContext::commit_and_wait(id<MTLCommandBuffer> cb, double* out_gpu_ms) {
    counters.cmd_buffers.fetch_add(1, std::memory_order_relaxed);
    counters.sync_waits.fetch_add(1, std::memory_order_relaxed);
    [cb commit];
    [cb waitUntilCompleted];
    require_completed(cb);
    double gs = [cb GPUStartTime];
    double ge = [cb GPUEndTime];
    double dur = (ge > gs && gs > 0.0) ? (ge - gs) * 1000.0 : 0.0;
    counters.gpu_time_ms += dur;
    if (out_gpu_ms) *out_gpu_ms += dur;
}

static inline uint16_t f32_to_bf16_host(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

bool MetalContext::run_nax_numerical_probe(float& out_bf16_err, float& out_int8_err, std::string& err) {
    // 1. BF16 NAX probe: 64x64 @ 64x64^T against exact FP32 CPU reference
    const uint32_t M = 64, N = 64, K = 64;
    std::vector<uint16_t> a_bf(M * K), b_bf(N * K);
    for (uint32_t i = 0; i < M * K; ++i) {
        float v = ((int)((i * 37u + 11u) % 23u) - 11) * 0.125f;
        a_bf[i] = f32_to_bf16_host(v);
    }
    for (uint32_t i = 0; i < N * K; ++i) {
        float v = ((int)((i * 53u + 7u) % 19u) - 9) * 0.125f;
        b_bf[i] = f32_to_bf16_host(v);
    }

    id<MTLComputePipelineState> pso_bf = pso_m4("nax_gemm_bf16_m4", err);
    if (!pso_bf) return false;

    id<MTLBuffer> bufA = alloc_shared(a_bf.size() * 2, a_bf.data());
    id<MTLBuffer> bufB = alloc_shared(b_bf.size() * 2, b_bf.data());
    id<MTLBuffer> bufBias = alloc_shared(N * 2);
    id<MTLBuffer> bufC = alloc_shared(M * N * 4);
    struct { uint32_t M, N, K, x_bf, y_bf, has_bias, gs, sc_bf; } params = {M, N, K, 1, 0, 0, 64, 1};

    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_bf];
    [enc setBuffer:bufA offset:0 atIndex:0];
    [enc setBuffer:bufB offset:0 atIndex:1];
    [enc setBuffer:bufBias offset:0 atIndex:2];
    [enc setBuffer:bufC offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    commit_and_wait(cb);

    const float* got_bf = (const float*)[bufC contents];
    float max_bf = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ref += bf16_to_f32_host(a_bf[m * K + k]) * bf16_to_f32_host(b_bf[n * K + k]);
            }
            float d = fabsf(got_bf[m * N + n] - ref);
            if (d > max_bf) max_bf = d;
        }
    }
    out_bf16_err = max_bf;

    // 2. INT8 NAX probe: exact integer dot products scaled to float
    std::vector<int8_t> a_i8(M * K), b_i8(N * K);
    std::vector<float> a_sc(M, 0.05f), b_sc(N, 0.05f);
    for (uint32_t i = 0; i < M * K; ++i) a_i8[i] = (int8_t)((int)((i * 29u + 3u) % 31u) - 15);
    for (uint32_t i = 0; i < N * K; ++i) b_i8[i] = (int8_t)((int)((i * 41u + 5u) % 29u) - 14);

    id<MTLComputePipelineState> pso_i8 = pso_m4("nax_gemm_int8_m4", err);
    if (!pso_i8) return false;
    id<MTLBuffer> bAi = alloc_shared(a_i8.size(), a_i8.data());
    id<MTLBuffer> bAs = alloc_shared(a_sc.size() * 4, a_sc.data());
    id<MTLBuffer> bBi = alloc_shared(b_i8.size(), b_i8.data());
    id<MTLBuffer> bBs = alloc_shared(b_sc.size() * 4, b_sc.data());
    id<MTLBuffer> bCi = alloc_shared(M * N * 4);

    cb = [queue_ commandBuffer];
    enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_i8];
    [enc setBuffer:bAi offset:0 atIndex:0];
    [enc setBuffer:bAs offset:0 atIndex:1];
    [enc setBuffer:bBi offset:0 atIndex:2];
    [enc setBuffer:bBs offset:0 atIndex:3];
    [enc setBuffer:bCi offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    commit_and_wait(cb);

    const float* got_i8 = (const float*)[bCi contents];
    float max_i8 = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (uint32_t k = 0; k < K; ++k) acc += (int32_t)a_i8[m * K + k] * (int32_t)b_i8[n * K + k];
            float ref = (float)acc * a_sc[m] * b_sc[n];
            float d = fabsf(got_i8[m * N + n] - ref);
            if (d > max_i8) max_i8 = d;
        }
    }
    out_int8_err = max_i8;
    return true;
}

bool MetalContext::dequant_rows_gpu(const QuantMatrix& mat,
                                    uint32_t expert_idx,
                                    uint32_t row_start,
                                    uint32_t num_rows,
                                    std::vector<float>& out_f32,
                                    std::string& err) {
    if (expert_idx >= mat.E || row_start + num_rows > mat.N) {
        err = "dequant_rows_gpu bounds error";
        return false;
    }
    out_f32.resize((size_t)num_rows * mat.K);
    id<MTLBuffer> out_buf = alloc_shared(out_f32.size() * sizeof(float));
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    if (mat.kind == QuantMatrix::AFFINE_Q8 || mat.kind == QuantMatrix::AFFINE_Q4) {
        id<MTLComputePipelineState> pso = pso_m3("dequant_affine_rows", err);
        if (!pso) return false;
        uint32_t vpw = 32u / mat.bits;
        uint64_t w_off = (uint64_t)expert_idx * mat.N * (mat.K / vpw) * 4ULL;
        uint64_t s_off = (uint64_t)expert_idx * mat.N * (mat.K / mat.group_size) * 2ULL;
        struct { uint32_t N, K, gs, bits, sc_bf, r0, nr; } p = {
            mat.N, mat.K, mat.group_size, mat.bits, mat.scales_dtype == DType::BF16 ? 1u : 0u, row_start, num_rows
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:mat.weight offset:w_off atIndex:0];
        [enc setBuffer:mat.scales offset:s_off atIndex:1];
        [enc setBuffer:mat.biases offset:s_off atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(mat.K, num_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
    } else if (mat.kind == QuantMatrix::JANGH3) {
        id<MTLComputePipelineState> pso = pso_m3("dequant_jangh3_rows", err);
        if (!pso) return false;
        uint64_t wpr = ((uint64_t)mat.K * 3ULL) / 32ULL;
        uint64_t w_off = (uint64_t)expert_idx * mat.N * wpr * 4ULL;
        uint64_t s_off = (uint64_t)expert_idx * mat.N * 2ULL;
        struct { uint32_t N, K, r0, nr, unrot; } p = { mat.N, mat.K, row_start, num_rows, 1u };
        [enc setComputePipelineState:pso];
        [enc setBuffer:mat.weight offset:w_off atIndex:0];
        [enc setBuffer:mat.scales offset:s_off atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mat.K / 32u, num_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
    } else if (mat.kind == QuantMatrix::JANGT15) {
        id<MTLComputePipelineState> pso = pso_m3("dequant_jangt_rows", err);
        if (!pso) return false;
        uint32_t kmode = 0, mult = 0;
        float mu0 = 0, mu1 = 0, isd0 = 0, isd1 = 0;
        jangt_code_stats(mat.jt_kbits, kmode, mult, mu0, mu1, isd0, isd1);
        uint64_t w_off = (uint64_t)expert_idx * mat.N * mat.words_per_row * 4ULL;
        uint64_t s_off = (uint64_t)expert_idx * mat.N * 4ULL;
        uint64_t cs_off = mat.jt_cs ? (uint64_t)expert_idx * mat.K * 4ULL : 0ULL;
        uint64_t oc_off = mat.jt_ocol ? (uint64_t)expert_idx * mat.jt_n_out * 4ULL : 0ULL;
        uint64_t wo_off = mat.jt_wout ? (uint64_t)expert_idx * mat.N * mat.jt_n_out * 2ULL : 0ULL;
        id<MTLBuffer> dummy = alloc_shared(64);
        struct {
            uint32_t N, K, wpr, r0, nr, k_mode, mult;
            float mu0, mu1, isd0, isd1;
            uint32_t has_cs, n_out, unrot;
        } p = {
            mat.N, mat.K, mat.words_per_row, row_start, num_rows, kmode, mult,
            mu0, mu1, isd0, isd1, mat.jt_cs ? 1u : 0u, mat.jt_n_out, 1u
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:mat.weight offset:w_off atIndex:0];
        [enc setBuffer:mat.scales offset:s_off atIndex:1];
        [enc setBuffer:mat.jt_su offset:0 atIndex:2];
        [enc setBuffer:(mat.jt_cs ? mat.jt_cs : dummy) offset:cs_off atIndex:3];
        [enc setBuffer:(mat.jt_ocol ? mat.jt_ocol : dummy) offset:oc_off atIndex:4];
        [enc setBuffer:(mat.jt_wout ? mat.jt_wout : dummy) offset:wo_off atIndex:5];
        [enc setBuffer:out_buf offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(mat.K / 128u, num_rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        counters.metal3_dispatches.fetch_add(1, std::memory_order_relaxed);
    } else {
        err = "unsupported QuantMatrix kind for dequant_rows_gpu";
        [enc endEncoding];
        return false;
    }

    [enc endEncoding];
    commit_and_wait(cb);
    memcpy(out_f32.data(), [out_buf contents], out_f32.size() * sizeof(float));
    return true;
}

bool MetalContext::load_affine_expert(const SafetensorsRepo& repo, const std::string& prefix,
                                       QuantMatrix& out, uint32_t E, uint32_t N, uint32_t K,
                                       std::string& err, std::vector<std::string>* page_keys,
                                       uint64_t* bytes_counter) {
    // Support MLX group_size=64 affine experts at 4-bit (K/8), 3-bit (K*3/32), or 2-bit (K/16).
    if (!E || !N || !K || K % 64) {
        err = "Unsupported MLX affine expert geometry at " + prefix;
        return false;
    }
    const TensorInfo* wt = repo.find(prefix + ".weight");
    if (!wt || wt->shape.size() != 3 || wt->shape[0] != (int64_t)E || wt->shape[1] != (int64_t)N || wt->dtype != DType::U32) {
        err = "Invalid or missing MLX affine expert weight tensor " + prefix + ".weight";
        return false;
    }
    // Both fused gate/up paths use one packed-row stride. Validate before registering any page keys.
    for (const std::string& suffix : {std::string(".gate_proj"),std::string(".up_proj")}) {
        if (!prefix.ends_with(suffix)) continue;
        const std::string other=prefix.substr(0,prefix.size()-suffix.size())+
            (suffix==".gate_proj" ? ".up_proj.weight" : ".gate_proj.weight");
        const auto* sibling=repo.find(other);
        if (sibling && (sibling->shape!=wt->shape || sibling->dtype!=wt->dtype)) {
            err="MLX affine gate/up width or shape mismatch at "+prefix;return false;
        }
    }
    uint32_t w_stride = (uint32_t)wt->shape[2];
    uint32_t bits = 0;
    QuantMatrix::Kind kind = QuantMatrix::NONE;
    if (w_stride == K / 8u)       { bits = 4; kind = QuantMatrix::AFFINE_Q4; }
    else if (w_stride == (K / 32u) * 3u) { bits = 3; kind = QuantMatrix::AFFINE_Q3; }
    else if (w_stride == K / 16u) { bits = 2; kind = QuantMatrix::AFFINE_Q2; }
    else {
        err = "Unsupported MLX affine expert bit-width (stride=" + std::to_string(w_stride) + ") at " + prefix;
        return false;
    }
    if ((uint64_t)E * N > UINT32_MAX / w_stride) {
        err = "MLX affine expert exceeds 32-bit word indexing at " + prefix;
        return false;
    }
    for (const char* suffix : {".weight", ".scales", ".biases"}) {
        const std::string key = prefix + suffix;
        const TensorInfo* t = repo.find(key);
        const bool weight = suffix[1] == 'w';
        const uint32_t stride = weight ? w_stride : (K / 64u);
        if (!t || t->shape != std::vector<int64_t>{E, N, stride} ||
            t->dtype != (weight ? DType::U32 : DType::BF16) ||
            t->nbytes != (uint64_t)E * N * stride * (weight ? 4 : 2)) {
            err = "Invalid or missing MLX affine group-64 expert tensor " + key;
            return false;
        }
        if (page_keys) page_keys->push_back(key);
    }
    if (repo.has(prefix + ".jt_packed") || repo.has(prefix + ".tq2_packed")) {
        err = "Ambiguous MLX and JANG tensors at " + prefix;
        return false;
    }
    if (!page_keys) return load_quant_matrix(repo, prefix, out, true, err, bytes_counter);
    out = QuantMatrix{};
    out.kind = kind;
    out.bits = bits;
    out.E = E; out.N = N; out.K = K;
    out.words_per_row = w_stride;
    return true;
}

bool MetalContext::load_quant_matrix(const SafetensorsRepo& repo, const std::string& prefix,
                                     QuantMatrix& m, bool nocache, std::string& err,
                                     uint64_t* bytes_counter, bool load_bias,
                                     bool skip_weights) {
    m = QuantMatrix{};
    auto load_opt = [&](const std::string& key, const TensorInfo** ti_out) -> id<MTLBuffer> {
        if (!repo.has(key)) return nil;
        uint64_t b = 0;
        id<MTLBuffer> buf = load_tensor_buf(repo, key, ti_out, nocache, err, &b);
        if (buf) {
            m.resident_bytes += b;
            if (bytes_counter) *bytes_counter += b;
        }
        return buf;
    };

    if (repo.has(prefix + ".tq2_packed")) {
        m.kind = QuantMatrix::JANGH3;
        const TensorInfo* ti = repo.find(prefix + ".tq2_packed");
        const TensorInfo* si = repo.find(prefix + ".tq2_scales");
        if (!ti || !si || ti->shape.size() < 2) { err = "Bad JANGH3 shape at " + prefix; return false; }
        if (ti->shape.size() == 3) {
            m.E = (uint32_t)ti->shape[0];
            m.N = (uint32_t)ti->shape[1];
            m.words_per_row = (uint32_t)ti->shape[2];
        } else {
            m.E = 1;
            m.N = (uint32_t)ti->shape[0];
            m.words_per_row = (uint32_t)ti->shape[1];
        }
        m.K = (m.words_per_row * 32u) / 3u;
        m.bits = 3;
        m.scales_dtype = si->dtype;
        if (!skip_weights) {
            m.weight = load_opt(prefix + ".tq2_packed", nullptr);
            if (!m.weight) return false;
        }
        m.scales = load_opt(prefix + ".tq2_scales", nullptr);
        if (!m.scales) return false;
        return true;
    }

    if (repo.has(prefix + ".jt_packed")) {
        m.kind = QuantMatrix::JANGT15;
        const TensorInfo* ti = repo.find(prefix + ".jt_packed");
        const TensorInfo* si = repo.find(prefix + ".jt_scale");
        const TensorInfo* ui = repo.find(prefix + ".jt_su");
        if (!ti || !si || !ui || ti->shape.size() < 2) { err = "Bad JANGT15 shape at " + prefix; return false; }
        if (ti->shape.size() == 3) {
            m.E = (uint32_t)ti->shape[0];
            m.N = (uint32_t)ti->shape[1];
            m.words_per_row = (uint32_t)ti->shape[2];
        } else {
            m.E = 1;
            m.N = (uint32_t)ti->shape[0];
            m.words_per_row = (uint32_t)ti->shape[1];
        }
        m.K = (uint32_t)ui->shape.back();
        // Infer exact JANGT K in {1.0, 1.5, 2.0} from (K, words_per_row):
        // Works for ANY K (including K=4096 -> {130, 194, 258} AND K=1280 -> {42, 62, 82})!
        uint32_t wpr_10 = (m.K + 12u + 31u) / 32u + 1u;
        uint32_t wpr_15 = ((m.K * 3u) / 2u + 12u + 31u) / 32u + 1u;
        uint32_t wpr_20 = (m.K * 2u + 12u + 31u) / 32u + 1u;
        if (m.words_per_row == wpr_10)      m.jt_kbits = 1.0f;
        else if (m.words_per_row == wpr_15) m.jt_kbits = 1.5f;
        else if (m.words_per_row == wpr_20) m.jt_kbits = 2.0f;
        else {
            // Fallback closest match
            float d10 = fabsf((float)m.words_per_row - (float)wpr_10);
            float d15 = fabsf((float)m.words_per_row - (float)wpr_15);
            float d20 = fabsf((float)m.words_per_row - (float)wpr_20);
            m.jt_kbits = (d10 <= d15 && d10 <= d20) ? 1.0f : ((d15 <= d20) ? 1.5f : 2.0f);
        }
        if (!skip_weights) {
            m.weight = load_opt(prefix + ".jt_packed", nullptr);
            if (!m.weight) return false;
        }
        m.scales = load_opt(prefix + ".jt_scale", nullptr);
        m.jt_su  = load_opt(prefix + ".jt_su", nullptr);
        if (!m.scales || !m.jt_su) return false;
        if (repo.has(prefix + ".jt_cs"))   m.jt_cs   = load_opt(prefix + ".jt_cs", nullptr);
        if (repo.has(prefix + ".jt_ocol")) {
            const TensorInfo* oi = nullptr;
            m.jt_ocol = load_opt(prefix + ".jt_ocol", &oi);
            if (oi && !oi->shape.empty()) m.jt_n_out = (uint32_t)oi->shape.back();
        }
        if (repo.has(prefix + ".jt_wout")) m.jt_wout = load_opt(prefix + ".jt_wout", nullptr);
        return true;
    }

    if (repo.has(prefix + ".scales") && repo.has(prefix + ".weight")) {
        const TensorInfo* wi = repo.find(prefix + ".weight");
        const TensorInfo* si = repo.find(prefix + ".scales");
        auto bi=repo.find(prefix+".biases");
        if (!wi || !si || !bi || (wi->shape.size()!=2 && wi->shape.size()!=3) ||
            si->shape.size()!=wi->shape.size() || bi->shape!=si->shape || wi->dtype!=DType::U32 ||
            bi->dtype!=si->dtype || (si->dtype!=DType::BF16 && si->dtype!=DType::F16) ||
            !std::equal(wi->shape.begin(),wi->shape.end()-1,si->shape.begin()) ||
            si->shape.back()<=0 || si->shape.back()>UINT32_MAX/64 || wi->shape.back()<=0 || wi->shape.back()>UINT32_MAX) {
            err="Bad affine quant shape or dtype at "+prefix;return false;
        }
        if (wi->shape.size()==2 && wi->shape.back()!=si->shape.back()*16) {
            err="unsupported dense affine width (only Q8 g64) at "+prefix;return false;
        }
        if (wi->shape.size() == 3) {
            m.E = (uint32_t)wi->shape[0];
            m.N = (uint32_t)wi->shape[1];
            m.words_per_row = (uint32_t)wi->shape[2];
        } else {
            m.E = 1;
            m.N = (uint32_t)wi->shape[0];
            m.words_per_row = (uint32_t)wi->shape[1];
        }
        uint32_t ng = (uint32_t)si->shape.back();
        // group_size=64: 8-bit => wpr = ng*16; 4-bit => ng*8; 3-bit => ng*6; 2-bit => ng*4
        if (m.words_per_row == ng * 16u) {
            m.kind = QuantMatrix::AFFINE_Q8; m.bits = 8; m.group_size = 64; m.K = m.words_per_row * 4u;
        } else if (m.words_per_row == ng * 8u) {
            m.kind = QuantMatrix::AFFINE_Q4; m.bits = 4; m.group_size = 64; m.K = m.words_per_row * 8u;
        } else if (m.words_per_row == ng * 6u) {
            m.kind = QuantMatrix::AFFINE_Q3; m.bits = 3; m.group_size = 64; m.K = ng * 64u;
        } else if (m.words_per_row == ng * 4u) {
            m.kind = QuantMatrix::AFFINE_Q2; m.bits = 2; m.group_size = 64; m.K = m.words_per_row * 16u;
        } else {
            err="Unsupported affine width at "+prefix;return false;
        }
        m.scales_dtype = si->dtype;
        if (!skip_weights) {
            m.weight = load_opt(prefix + ".weight", nullptr);
            if (!m.weight) return false;
        }
        m.scales = load_opt(prefix + ".scales", nullptr);
        m.biases = load_opt(prefix + ".biases", nullptr);
        if (!m.scales || !m.biases) return false;
        if (load_bias && repo.has(prefix + ".bias")) m.bias = load_opt(prefix + ".bias", nullptr);
        return true;
    }

    if (repo.has(prefix + ".weight")) {
        const TensorInfo* wi = repo.find(prefix + ".weight");
        if (!wi || wi->shape.size() < 2) { err = "Bad dense weight shape at " + prefix; return false; }
        m.E = (wi->shape.size() == 3) ? (uint32_t)wi->shape[0] : 1u;
        m.N = (uint32_t)wi->shape[wi->shape.size() - 2];
        m.K = (uint32_t)wi->shape[wi->shape.size() - 1];
        m.weight_dtype = wi->dtype;
        if (wi->dtype == DType::BF16) m.kind = QuantMatrix::BF16;
        else if (wi->dtype == DType::F16) m.kind = QuantMatrix::F16;
        else if (wi->dtype == DType::F32) m.kind = QuantMatrix::F32;
        else { err = "Unsupported dense weight dtype at " + prefix; return false; }
        if (!skip_weights) {
            m.weight = load_opt(prefix + ".weight", nullptr);
            if (!m.weight) return false;
        }
        if (load_bias && repo.has(prefix + ".bias")) m.bias = load_opt(prefix + ".bias", nullptr);
        return true;
    }

    err = "Missing required matrix tensor prefix: " + prefix;
    return false;
}

} // namespace be