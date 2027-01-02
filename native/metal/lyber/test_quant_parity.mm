#import "be_metal_ctx.h"
#import "be_safetensors.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace be;

static bool dump_bin(const std::string& path, const std::vector<float>& data) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t n = fwrite(data.data(), sizeof(float), data.size(), f);
    fclose(f);
    return n == data.size();
}

int main(int argc, char** argv) {
    @autoreleasepool {
        uint32_t force_m3 = 0;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--force-metal3") == 0) force_m3 = 1;
        }
        MetalContext ctx;
        std::string err;
        if (!ctx.init(force_m3, err)) {
            fprintf(stderr, "MetalContext::init FAILED: %s\n", err.c_str());
            return 1;
        }
        const auto& c = ctx.caps();
        printf("Device: %s | %s | unified=%.1f GiB | chip=M%u | ultra=%u | M3=%u | M4=%u | NAX_BF16=%u (err=%.6g) | NAX_INT8=%u (err=%.6g) | force_m3=%u\n",
               c.device_name, c.os_version, c.unified_memory_bytes / 1073741824.0,
               c.chip_generation, c.dual_die_ultra, c.has_metal3, c.has_metal4,
               c.has_nax_mpp, c.nax_bf16_probe_max_err,
               c.has_nax_int8, c.nax_int8_probe_max_err, c.force_metal3);

        // Mode: --dequant <model_dir> <kind:affine|jangh3|jangt> <prefix> <expert> <row0> <nrows> <kbits> <out_bin>
        if (argc >= 10 && strcmp(argv[1], "--dequant") == 0) {
            std::string model_dir = argv[2];
            std::string kind_s = argv[3];
            std::string pref = argv[4];
            uint32_t expert = (uint32_t)atoi(argv[5]);
            uint32_t row0 = (uint32_t)atoi(argv[6]);
            uint32_t nrows = (uint32_t)atoi(argv[7]);
            float kbits = (float)atof(argv[8]);
            std::string out_bin = argv[9];

            SafetensorsRepo repo;
            if (!repo.open(model_dir, err, true)) {
                fprintf(stderr, "SafetensorsRepo::open FAILED: %s\n", err.c_str());
                return 2;
            }

            QuantMatrix mat;
            const TensorInfo* ti = nullptr;
            if (kind_s == "affine") {
                mat.kind = QuantMatrix::AFFINE_Q8;
                mat.bits = 8; mat.group_size = 64;
                mat.weight = ctx.load_tensor_buf(repo, pref + ".weight", &ti, true, err);
                if (!mat.weight) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
                const TensorInfo* sti = nullptr;
                mat.scales = ctx.load_tensor_buf(repo, pref + ".scales", &sti, true, err);
                mat.biases = ctx.load_tensor_buf(repo, pref + ".biases", nullptr, true, err);
                if (!mat.scales || !mat.biases) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
                mat.scales_dtype = sti->dtype;
                if (ti->shape.size() == 2) {
                    mat.E = 1; mat.N = (uint32_t)ti->shape[0]; mat.K = (uint32_t)(ti->shape[1] * 4);
                } else {
                    mat.E = (uint32_t)ti->shape[0]; mat.N = (uint32_t)ti->shape[1]; mat.K = (uint32_t)(ti->shape[2] * 4);
                }
            } else if (kind_s == "jangh3") {
                mat.kind = QuantMatrix::JANGH3;
                mat.weight = ctx.load_tensor_buf(repo, pref + ".tq2_packed", &ti, true, err);
                mat.scales = ctx.load_tensor_buf(repo, pref + ".tq2_scales", nullptr, true, err);
                if (!mat.weight || !mat.scales) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
                mat.E = (uint32_t)ti->shape[0];
                mat.N = (uint32_t)ti->shape[1];
                mat.K = (uint32_t)((ti->shape[2] * 32) / 3);
            } else if (kind_s == "jangt") {
                mat.kind = QuantMatrix::JANGT15;
                mat.jt_kbits = kbits;
                mat.weight = ctx.load_tensor_buf(repo, pref + ".jt_packed", &ti, true, err);
                mat.scales = ctx.load_tensor_buf(repo, pref + ".jt_scale", nullptr, true, err);
                const TensorInfo* suti = nullptr;
                mat.jt_su = ctx.load_tensor_buf(repo, pref + ".jt_su", &suti, true, err);
                if (!mat.weight || !mat.scales || !mat.jt_su) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
                mat.E = (uint32_t)ti->shape[0];
                mat.N = (uint32_t)ti->shape[1];
                mat.words_per_row = (uint32_t)ti->shape[2];
                mat.K = (uint32_t)suti->shape[0];
                if (repo.has(pref + ".jt_cs")) {
                    mat.jt_cs = ctx.load_tensor_buf(repo, pref + ".jt_cs", nullptr, true, err);
                }
                if (repo.has(pref + ".jt_ocol")) {
                    const TensorInfo* oti = nullptr;
                    mat.jt_ocol = ctx.load_tensor_buf(repo, pref + ".jt_ocol", &oti, true, err);
                    mat.jt_wout = ctx.load_tensor_buf(repo, pref + ".jt_wout", nullptr, true, err);
                    mat.jt_n_out = (uint32_t)oti->shape[1];
                }
            } else {
                fprintf(stderr, "Unknown kind: %s\n", kind_s.c_str());
                return 4;
            }

            std::vector<float> out_f32;
            if (!ctx.dequant_rows_gpu(mat, expert, row0, nrows, out_f32, err)) {
                fprintf(stderr, "dequant_rows_gpu FAILED: %s\n", err.c_str());
                return 5;
            }
            if (!dump_bin(out_bin, out_f32)) {
                fprintf(stderr, "dump_bin failed\n");
                return 6;
            }
            printf("OK dequant %s [%u, %u, %u] exp=%u rows=%u..%u -> %zu floats (%s)\n",
                   kind_s.c_str(), mat.E, mat.N, mat.K, expert, row0, row0 + nrows, out_f32.size(), out_bin.c_str());
            return 0;
        }

        // Default mode: run M3 vs M4 NAX GEMM microbenchmark (M=512, N=3072, K=3072)
        const uint32_t M = 512, N = 3072, K = 3072;
        std::vector<uint16_t> a_bf(M * K, 0x3C00), b_bf(N * K, 0x3C00);
        id<MTLBuffer> bufA = ctx.alloc_shared(a_bf.size() * 2, a_bf.data());
        id<MTLBuffer> bufB = ctx.alloc_shared(b_bf.size() * 2, b_bf.data());
        id<MTLBuffer> bufBias = ctx.alloc_shared(N * 2);
        id<MTLBuffer> bufC = ctx.alloc_shared(M * N * 4);
        struct { uint32_t M, N, K, x_bf, y_bf, has_bias, gs, sc_bf; } p4 = {M, N, K, 1, 0, 0, 64, 1};
        struct { uint32_t M, N, K, gs, bits, x_bf, y_bf, sc_bf, has_bias; } p3 = {M, N, K, 64, 8, 1, 0, 1, 0};

        // Metal 3.2 tiled GEMM timing
        id<MTLComputePipelineState> pso_m3 = ctx.pso_m3("gemm_bf16_tiled_m3", err);
        if (!pso_m3) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        double m3_gpu_ms = 0.0;
        for (int it = 0; it < 6; ++it) {
            id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_m3];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufBias offset:0 atIndex:2];
            [enc setBuffer:bufC offset:0 atIndex:3];
            [enc setBytes:&p3 length:sizeof(p3) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31)/32, (M + 31)/32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            double g = 0.0;
            ctx.commit_and_wait(cb, &g);
            if (it >= 1) m3_gpu_ms += g;
        }
        m3_gpu_ms /= 5.0;
        double flops = 2.0 * M * N * K;
        printf("M3  BF16 Tiled GEMM (%ux%ux%u): %.3f ms (%.2f TFLOP/s)\n", M, N, K, m3_gpu_ms, flops / (m3_gpu_ms * 1e9));

        if (ctx.use_nax_bf16()) {
            id<MTLComputePipelineState> pso_m4 = ctx.pso_m4("nax_gemm_bf16_m4", err);
            double m4_gpu_ms = 0.0;
            for (int it = 0; it < 6; ++it) {
                id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_m4];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufBias offset:0 atIndex:2];
                [enc setBuffer:bufC offset:0 atIndex:3];
                [enc setBytes:&p4 length:sizeof(p4) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63)/64, (M + 63)/64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                double g = 0.0;
                ctx.commit_and_wait(cb, &g);
                if (it >= 1) m4_gpu_ms += g;
            }
            m4_gpu_ms /= 5.0;
            printf("M4  NAX BF16   GEMM (%ux%ux%u): %.3f ms (%.2f TFLOP/s) -> %.2fx vs M3!\n",
                   M, N, K, m4_gpu_ms, flops / (m4_gpu_ms * 1e9), m3_gpu_ms / m4_gpu_ms);
        }
        if (ctx.use_nax_int8()) {
            id<MTLBuffer> bAi = ctx.alloc_shared(M * K);
            id<MTLBuffer> bAs = ctx.alloc_shared(M * 4);
            id<MTLBuffer> bBi = ctx.alloc_shared(N * K);
            id<MTLBuffer> bBs = ctx.alloc_shared(N * 4);
            id<MTLComputePipelineState> pso_i8 = ctx.pso_m4("nax_gemm_int8_m4", err);
            double i8_gpu_ms = 0.0;
            for (int it = 0; it < 6; ++it) {
                id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_i8];
                [enc setBuffer:bAi offset:0 atIndex:0];
                [enc setBuffer:bAs offset:0 atIndex:1];
                [enc setBuffer:bBi offset:0 atIndex:2];
                [enc setBuffer:bBs offset:0 atIndex:3];
                [enc setBuffer:bufC offset:0 atIndex:4];
                [enc setBytes:&p4 length:sizeof(p4) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63)/64, (M + 63)/64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                double g = 0.0;
                ctx.commit_and_wait(cb, &g);
                if (it >= 1) i8_gpu_ms += g;
            }
            i8_gpu_ms /= 5.0;
            printf("M4  NAX INT8   GEMM (%ux%ux%u): %.3f ms (%.2f TOP/s)  -> %.2fx vs M3!\n",
                   M, N, K, i8_gpu_ms, flops / (i8_gpu_ms * 1e9), m3_gpu_ms / i8_gpu_ms);
        }
        return 0;
    }
}
