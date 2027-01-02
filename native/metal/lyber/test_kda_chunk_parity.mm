#import <Metal/Metal.h>
#include "be_ops.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double rel_l2(const float* a, const float* b, size_t n) {
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = double(a[i]) - double(b[i]);
        e += d * d;
        r += double(b[i]) * double(b[i]);
    }
    return std::sqrt(e / std::max(r, 1e-20));
}

int main() {
    be::MetalContext ctx;
    std::string err;
    if (!ctx.init(0, err)) { fprintf(stderr, "ctx.init: %s\n", err.c_str()); return 1; }
    be::Ops ops(ctx);
    if (!ops.init(err)) { fprintf(stderr, "ops.init: %s\n", err.c_str()); return 1; }

    auto run_bench = [&](uint32_t T, uint32_t H, bool check_parity) {
        const uint32_t D = 128;
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        auto mk = [&](size_t n, float sc = 1.0f) {
            std::vector<float> v(n);
            for (auto& x : v) x = nd(rng) * sc;
            return ctx.alloc_shared(n * 4, v.data());
        };
        id<MTLBuffer> q = mk((size_t)T*H*D), k = mk((size_t)T*H*D), v = mk((size_t)T*H*D);
        id<MTLBuffer> f = mk((size_t)T*H*D, 0.5f), b = mk((size_t)T*H, 0.5f);
        id<MTLBuffer> A_log = mk(H, 0.2f), dt_bias = mk((size_t)H*D, 0.2f);
        std::vector<float> S0((size_t)H*D*D);
        for (auto& x : S0) x = nd(rng) * 0.1f;
        id<MTLBuffer> S_nax = ctx.alloc_shared(S0.size()*4, S0.data());
        id<MTLBuffer> S_ref = ctx.alloc_shared(S0.size()*4, S0.data());
        id<MTLBuffer> y_nax = ctx.alloc_shared((size_t)T*H*D*4);
        id<MTLBuffer> y_ref = ctx.alloc_shared((size_t)T*H*D*4);
        float scale = 1.0f / std::sqrt(float(D));

        // 1. NAX chunk32
        unsetenv("BE_DISABLE_NAX_KDA");
        double ms_nax = 0.0;
        {
            id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ops.kda_recurrent(enc, q, k, v, f, b, A_log, dt_bias, S_nax, y_nax, nil, T, H, D, false, scale);
            [enc endEncoding];
            ctx.commit_and_wait(cb, &ms_nax);
            // Warmed-up 2nd run (no private buffer alloc / page-fault!)
            memcpy([S_nax contents], S0.data(), S0.size()*4);
            cb = [ctx.queue() commandBuffer];
            enc = [cb computeCommandEncoder];
            ops.kda_recurrent(enc, q, k, v, f, b, A_log, dt_bias, S_nax, y_nax, nil, T, H, D, false, scale);
            [enc endEncoding];
            ctx.commit_and_wait(cb, &ms_nax);
        }
        // 2. Reference scalar kda_recurrent_m3 (via a fresh Ops with BE_DISABLE_NAX_KDA=1? static bool -> call directly? No, test with 2nd run!)
        // Wait: static bool in Ops::kda_recurrent caches getenv on first call, so test reference via pso_ops directly!
        id<MTLComputePipelineState> p_ref = ctx.pso_ops("kda_recurrent_m3", err);
        struct { uint32_t T, H, D, save_snaps; float scale; } rp = {T, H, D, 0u, scale};
        double ms_ref = 0.0;
        {
            id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_ref];
            [enc setBuffer:q offset:0 atIndex:0]; [enc setBuffer:k offset:0 atIndex:1];
            [enc setBuffer:v offset:0 atIndex:2]; [enc setBuffer:f offset:0 atIndex:3];
            [enc setBuffer:b offset:0 atIndex:4]; [enc setBuffer:A_log offset:0 atIndex:5];
            [enc setBuffer:dt_bias offset:0 atIndex:6]; [enc setBuffer:S_ref offset:0 atIndex:7];
            [enc setBuffer:y_ref offset:0 atIndex:8]; [enc setBuffer:ops.dummy_buf() offset:0 atIndex:9];
            [enc setBytes:&rp length:sizeof(rp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(4, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            ctx.commit_and_wait(cb, &ms_ref);
        }
        double yr = rel_l2((const float*)[y_nax contents], (const float*)[y_ref contents], (size_t)T*H*D);
        double sr = rel_l2((const float*)[S_nax contents], (const float*)[S_ref contents], (size_t)H*D*D);
        bool ok = (!check_parity) || (yr < 0.01 && sr < 0.01);
        printf("[%s] T=%4u H=%2u | y_rel=%.6f S_rel=%.6f | ref=%.2fms nax=%.2fms (%.2fx speedup!)\n",
               ok ? "PASS" : "FAIL", T, H, yr, sr, ms_ref, ms_nax, ms_ref / std::max(ms_nax, 0.001));
        return ok;
    };

    bool ok = true;
    ok &= run_bench(128,  16, true);
    ok &= run_bench(145,  16, true); // non-multiple of 32!
    ok &= run_bench(2048, 64, true); // full Ling-3.3 2048-token chunk!
    
    // STAGE_TIMING for T=2048, H=64
    {
        uint32_t T=2048, H=64, D=128, nc=64;
        id<MTLBuffer> q=ctx.alloc_private(T*H*D*4), k=ctx.alloc_private(T*H*D*4), v=ctx.alloc_private(T*H*D*4);
        id<MTLBuffer> f=ctx.alloc_private(T*H*D*4), b=ctx.alloc_private(T*H*4), Al=ctx.alloc_private(H*4), dt=ctx.alloc_private(H*D*4);
        id<MTLBuffer> S=ctx.alloc_private(H*D*D*4), y=ctx.alloc_private(T*H*D*4);
        id<MTLBuffer> w=ctx.alloc_private(nc*H*32*128*2), u=ctx.alloc_private(nc*H*32*128*4);
        id<MTLBuffer> qd=ctx.alloc_private(nc*H*32*128*2), ke=ctx.alloc_private(nc*H*32*128*2);
        id<MTLBuffer> ge=ctx.alloc_private(nc*H*128*4), at=ctx.alloc_private(nc*H*32*32*2);
        id<MTLBuffer> sh=ctx.alloc_private(nc*H*128*128*2), vn=ctx.alloc_private(nc*H*32*128*2);
        struct { uint32_t T,H,D,nc; float sc; } kp={T,H,D,nc,0.088388f};
        auto p1=ctx.pso_m4("kda_chunk32_prep_m4",err), p2=ctx.pso_m4("kda_chunk32_state_m4",err), p3=ctx.pso_m4("kda_chunk32_out_m4",err);
        double m1=0,m2=0,m3=0;
        { auto cb=[ctx.queue() commandBuffer]; auto e=[cb computeCommandEncoder]; [e setComputePipelineState:p1];
          [e setBuffer:q offset:0 atIndex:0]; [e setBuffer:k offset:0 atIndex:1]; [e setBuffer:v offset:0 atIndex:2];
          [e setBuffer:f offset:0 atIndex:3]; [e setBuffer:b offset:0 atIndex:4]; [e setBuffer:Al offset:0 atIndex:5];
          [e setBuffer:dt offset:0 atIndex:6]; [e setBuffer:w offset:0 atIndex:7]; [e setBuffer:u offset:0 atIndex:8];
          [e setBuffer:qd offset:0 atIndex:9]; [e setBuffer:ke offset:0 atIndex:10]; [e setBuffer:ge offset:0 atIndex:11];
          [e setBuffer:at offset:0 atIndex:12]; [e setBytes:&kp length:sizeof(kp) atIndex:13];
          [e dispatchThreadgroups:MTLSizeMake(nc,H,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; [e endEncoding]; ctx.commit_and_wait(cb,&m1); }
        { auto cb=[ctx.queue() commandBuffer]; auto e=[cb computeCommandEncoder]; [e setComputePipelineState:p2];
          [e setBuffer:w offset:0 atIndex:0]; [e setBuffer:u offset:0 atIndex:1]; [e setBuffer:ke offset:0 atIndex:2];
          [e setBuffer:ge offset:0 atIndex:3]; [e setBuffer:S offset:0 atIndex:4]; [e setBuffer:sh offset:0 atIndex:5];
          [e setBuffer:vn offset:0 atIndex:6]; [e setBytes:&kp length:sizeof(kp) atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(2,H,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; [e endEncoding]; ctx.commit_and_wait(cb,&m2); }
        { auto cb=[ctx.queue() commandBuffer]; auto e=[cb computeCommandEncoder]; [e setComputePipelineState:p3];
          [e setBuffer:qd offset:0 atIndex:0]; [e setBuffer:sh offset:0 atIndex:1]; [e setBuffer:at offset:0 atIndex:2];
          [e setBuffer:vn offset:0 atIndex:3]; [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&kp length:sizeof(kp) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(nc,H,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; [e endEncoding]; ctx.commit_and_wait(cb,&m3); }
        printf("STAGES T=2048 H=64: prep=%.2fms state=%.2fms out=%.2fms tot=%.2fms\n", m1, m2, m3, m1+m2+m3);
    }
return ok ? 0 : 1;
}
