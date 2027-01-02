"""Run python3 metal_m5_slices.py on a Mac with an M5 and macOS 26.2 or later: a few seconds, no model, nothing is changed.
One small matrix product per size on the GPU, cut into 8 slices as the engine does, against the same product on the CPU.
Needs Apple's command line tools (clang++)."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

header = (Path(__file__).resolve().parents[1] / "metal_nax_int8.h").read_text()
start = header.index("static const char *kMetalNaxInt8MSL")
shaders = header[start:header.index(')MSL";', start) + len(')MSL";')]
MAIN = "#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n#include <algorithm>\n#include <cmath>\n#include <cstring>\n#include <vector>\n" + shaders + r"""
static uint16_t bf16(float v) { uint32_t u; memcpy(&u, &v, 4); return uint16_t(u >> 16); }
int main() { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no GPU found\n"); return 2; }
    printf("%s, %s\n", dev.name.UTF8String, dev.architecture.name.UTF8String);
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = (MTLLanguageVersion)0x40000;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalNaxInt8MSL] options:opt error:&err];
    if (!lib) { printf("this Mac can't build the M5 kernels: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    const uint32_t M = 9, N = 256, SK = 8, GS = 64;
    int bad = 0;
    for (uint32_t bits : {4u, 6u, 8u}) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"be_m5_qmm_aff_bm16_db64_b%u", bits]];
        id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!pso) { printf("%u bits: no kernel: %s\n", bits, err.localizedDescription.UTF8String); return 2; }
        for (uint32_t K : {2048u, 2112u, 2176u, 2240u, 2624u, 2688u, 3136u}) {
            const uint32_t wpr = K * bits / 32u, groups = K / GS, top = (1u << bits) - 1u;
            std::vector<uint32_t> w(size_t(N) * wpr, 0u), q(size_t(N) * K);
            std::vector<uint16_t> s(size_t(N) * groups), b(size_t(N) * groups);
            std::vector<float> x(size_t(M) * K);
            uint32_t r = 12345u;
            auto next = [&] { r = r * 1664525u + 1013904223u; return r >> 16; };
            for (uint32_t n = 0; n < N; ++n) for (uint32_t k = 0; k < K; ++k) {
                const uint32_t v = next() & top, at = k * bits;
                q[size_t(n) * K + k] = v;
                w[size_t(n) * wpr + at / 32u] |= v << (at % 32u);
                if (at % 32u + bits > 32u) w[size_t(n) * wpr + at / 32u + 1u] |= v >> (32u - at % 32u);
            }
            for (size_t i = 0; i < s.size(); ++i) { s[i] = bf16((1 + next() % 4) / (16.0f * top)); b[i] = bf16(-(float)(next() % 8) / 64.0f); }
            for (float &v : x) v = (int(next() % 129) - 64) / 64.0f;
            auto buf = [&](const void *p, size_t n) { return [dev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared]; };
            const size_t cells = size_t(M) * N;
            std::vector<float> old(SK * cells, 1000.0f); /* what an earlier product left behind */
            id<MTLBuffer> y = buf(old.data(), old.size() * 4);
            struct { uint32_t M, N, K, bits, wpr, gsh, sk, cs; } p = {M, N, K, bits, wpr, 6u, SK, 0u};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf(w.data(), w.size() * 4) offset:0 atIndex:0];
            [enc setBuffer:buf(s.data(), s.size() * 2) offset:0 atIndex:1];
            [enc setBuffer:buf(b.data(), b.size() * 2) offset:0 atIndex:2];
            [enc setBuffer:buf(x.data(), x.size() * 4) offset:0 atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, 1, SK) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { printf("GPU error: %s\n", cb.error.localizedDescription.UTF8String); return 2; }
            const float *got = (const float *)y.contents;
            double worst = 0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double want = 0, have = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t g = size_t(n) * groups + k / GS;
                    float sc, bi; uint32_t us = uint32_t(s[g]) << 16, ub = uint32_t(b[g]) << 16;
                    memcpy(&sc, &us, 4); memcpy(&bi, &ub, 4);
                    want += double(x[size_t(m) * K + k]) * (double(q[size_t(n) * K + k]) * sc + bi);
                }
                for (uint32_t j = 0; j < SK; ++j) have += got[j * cells + size_t(m) * N + n];
                const double off = std::fabs(have - want);
                worst = std::isfinite(off) ? std::max(worst, off) : INFINITY; /* NaN counts as wrong too */
            }
            const bool wrong = !(worst < 0.5);
            bad += wrong;
            printf("%u bits, %u inputs: off by at most %.4f  %s\n", bits, K, worst, wrong ? "<-- WRONG" : "ok");
        }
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
