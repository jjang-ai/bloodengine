"""Run python3 metal_in_place_mix.py on any Mac: a few seconds, no model, nothing is changed.
GLM-5.3's stream mix and Raptor's shared-expert gate, written over their own input as the engine does, against the same
sums on the CPU in double precision. Needs Apple's command line tools (clang++)."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

header = (Path(__file__).resolve().parents[1] / "metal_frontier_families.h").read_text()
start = header.index("static const char *kMetalFrontierFamiliesMSL")
shaders = header[start:header.index(')MSL";', start) + len(')MSL";')]
MAIN = "#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n#include <algorithm>\n#include <cmath>\n#include <cstdio>\n#include <vector>\n" + shaders + r"""
int main() { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no GPU found\n"); return 2; }
    printf("%s\n", dev.name.UTF8String);
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = (MTLLanguageVersion)0x30002;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalFrontierFamiliesMSL] options:opt error:&err];
    if (!lib) { printf("the kernels don't build: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    auto kernel = [&](NSString *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        return fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    };
    id<MTLComputePipelineState> mix = kernel(@"be_ff_glm53_hc_mix"), gate = kernel(@"be_ff_raptor_router_shared_gate");
    if (!mix || !gate) { printf("a kernel is missing\n"); return 2; }
    uint32_t r = 12345u;
    auto values = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float &f : v) { r = r * 1664525u + 1013904223u; f = (float(r >> 16) / 32768.0f - 1.0f) * scale; }
        return v;
    };
    auto buf = [&](const std::vector<float> &v) { return [dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared]; };
    auto run = [&](id<MTLComputePipelineState> pso, const std::vector<id<MTLBuffer>> &bufs, const void *p, size_t n, uint32_t groups) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (size_t i = 0; i < bufs.size(); ++i) [enc setBuffer:bufs[i] offset:0 atIndex:i];
        [enc setBytes:p length:n atIndex:bufs.size()];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return cb.error == nil;
    };
    int bad = 0;
    auto check = [&](const char *what, uint32_t a, uint32_t b, id<MTLBuffer> got, const std::vector<double> &want) {
        double worst = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            const double off = std::fabs(double(((const float *)got.contents)[i]) - want[i]);
            worst = std::isfinite(off) ? std::max(worst, off) : INFINITY;
            if (!std::isfinite(worst)) break;
        }
        const bool wrong = !(worst < 1e-4);
        bad += wrong;
        printf("%s, %u wide, %u: off by at most %.6f  %s\n", what, a, b, worst, wrong ? "<-- WRONG" : "ok");
    };
    const uint32_t M = 3;
    for (uint32_t D : {1u, 137u, 256u, 317u, 1025u}) {
        for (uint32_t S : {1u, 2u, 3u, 4u, 8u}) {
            const auto x = values(size_t(M) * S * D, 2), sub = values(size_t(M) * D, 2), post = values(M * S, 1), comb = values(M * S * S, 1);
            std::vector<double> want(x.size());
            for (uint32_t m = 0; m < M; ++m) for (uint32_t d = 0; d < S; ++d) for (uint32_t j = 0; j < D; ++j) {
                double v = double(post[m * S + d]) * sub[size_t(m) * D + j];
                for (uint32_t s = 0; s < S; ++s) v += double(comb[(size_t(m) * S + s) * S + d]) * x[(size_t(m) * S + s) * D + j];
                want[(size_t(m) * S + d) * D + j] = v;
            }
            id<MTLBuffer> xb = buf(x), none = buf({0.0f});
            struct { uint32_t M, D, S, iters, mode, norm; float a, b, c; } p = {M, D, S, 20u, 1u, 0u, 1e-6f, 1e-6f, 1e-6f};
            if (!run(mix, {xb, none, none, none, buf(sub), xb, buf(post), buf(comb)}, &p, sizeof(p), M)) { printf("GPU error\n"); return 2; }
            check("GLM-5.3 mix", D, S, xb, want);
        }
        const auto shared = values(size_t(M) * D, 2), routed = values(size_t(M) * D, 2), logit = values(M, 4);
        std::vector<double> want(routed.size());
        for (uint32_t m = 0; m < M; ++m) for (uint32_t j = 0; j < D; ++j)
            want[size_t(m) * D + j] = routed[size_t(m) * D + j] + shared[size_t(m) * D + j] / (1.0 + std::exp(-double(logit[m])));
        id<MTLBuffer> rb = buf(routed), none = buf({0.0f});
        struct { uint32_t M, H, compute; float bias; } p = {M, D, 0u, 0.0f};
        if (!run(gate, {buf(shared), rb, buf(logit), none, none, rb}, &p, sizeof(p), M)) { printf("GPU error\n"); return 2; }
        check("Raptor gate", D, 1u, rb, want);
    }
    printf("%d wrong\n", bad);
    return bad != 0;
} }
"""
with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "main.mm").write_text(MAIN)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-w", tmp / "main.mm", "-framework", "Foundation", "-framework", "Metal", "-o", tmp / "main"], check=True)
    raise SystemExit(subprocess.run([tmp / "main"]).returncode)
