/*
 * hip_stream_bench.hip — standalone STREAM (copy/scale/add/triad) HBM bandwidth probe on double2 vectors.
 *
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at line %d: %s\n", #x, __LINE__, hipGetErrorString(e_)); std::exit(2); } } while (0)

static constexpr int kThreads = 256;
static constexpr double kScalar = 3.0;

static constexpr int kUnroll = 4;
static constexpr size_t kTile = (size_t)kUnroll * kThreads;  /* double2 elements per block */

/*
 * Each block owns one contiguous tile of kUnroll * kThreads elements; thread t touches
 * t, t + kThreads, ... (coalesced per wave). All kUnroll loads are issued before any store so
 * four independent 16 B requests per thread are in flight. The grid covers n exactly once.
 */
template <typename Op, int NIn>
__device__ __forceinline__ void stream_tile(const double2* __restrict__ p, const double2* __restrict__ q,
                                            double2* __restrict__ out, size_t n, Op op) {
    const size_t i0 = blockIdx.x * kTile + threadIdx.x;
    if (i0 + (size_t)(kUnroll - 1) * kThreads < n) {
        double2 u[kUnroll], v[kUnroll];
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            u[k] = p[i0 + (size_t)k * kThreads];
            if (NIn == 2) v[k] = q[i0 + (size_t)k * kThreads];
        }
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) out[i0 + (size_t)k * kThreads] = op(u[k], v[k]);
    } else {
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            const size_t i = i0 + (size_t)k * kThreads;
            if (i < n) out[i] = op(p[i], NIn == 2 ? q[i] : p[i]);
        }
    }
}

struct OpCopy { __device__ double2 operator()(double2 x, double2) const { return x; } };
struct OpScale {
    __device__ double2 operator()(double2 x, double2) const { return make_double2(kScalar * x.x, kScalar * x.y); }
};
struct OpAdd { __device__ double2 operator()(double2 x, double2 y) const { return make_double2(x.x + y.x, x.y + y.y); } };
struct OpTriad {
    __device__ double2 operator()(double2 x, double2 y) const {
        return make_double2(x.x + kScalar * y.x, x.y + kScalar * y.y);
    }
};

__global__ __launch_bounds__(kThreads) void k_copy(const double2* __restrict__ a, double2* __restrict__ c, size_t n) {
    stream_tile<OpCopy, 1>(a, a, c, n, OpCopy{});
}
__global__ __launch_bounds__(kThreads) void k_scale(double2* __restrict__ b, const double2* __restrict__ c, size_t n) {
    stream_tile<OpScale, 1>(c, c, b, n, OpScale{});
}
__global__ __launch_bounds__(kThreads) void k_add(const double2* __restrict__ a, const double2* __restrict__ b,
                                                  double2* __restrict__ c, size_t n) {
    stream_tile<OpAdd, 2>(a, b, c, n, OpAdd{});
}
__global__ __launch_bounds__(kThreads) void k_triad(double2* __restrict__ a, const double2* __restrict__ b,
                                                    const double2* __restrict__ c, size_t n) {
    stream_tile<OpTriad, 2>(b, c, a, n, OpTriad{});
}
__global__ void k_init(double2* a, double2* b, double2* c, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { a[i] = make_double2(1.0, 1.0); b[i] = make_double2(2.0, 2.0); c[i] = make_double2(0.0, 0.0); }
}
__global__ void k_check(const double2* a, const double2* b, const double2* c, size_t n,
                        double ea, double eb, double ec, double* maxerr) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    double e = fmax(fmax(fabs(a[i].x - ea), fabs(a[i].y - ea)),
               fmax(fmax(fabs(b[i].x - eb), fabs(b[i].y - eb)), fmax(fabs(c[i].x - ec), fabs(c[i].y - ec))));
    if (!(e == 0.0)) {
        const double v = isnan(e) ? 1e300 : e;
        atomicMax(reinterpret_cast<unsigned long long*>(maxerr), __double_as_longlong(v));  /* v > 0: order preserved */
    }
}

int main(int argc, char** argv) {
    int dev = 0, size_mb = 512, warmup = 10, iters = 50, probes = 5;
    for (int i = 1; i < argc; ++i) {
        auto next = [&](int& v) { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); std::exit(1); } v = std::atoi(argv[++i]); };
        if (!std::strcmp(argv[i], "--device")) next(dev);
        else if (!std::strcmp(argv[i], "--size-mb")) next(size_mb);
        else if (!std::strcmp(argv[i], "--warmup")) next(warmup);
        else if (!std::strcmp(argv[i], "--iters")) next(iters);
        else if (!std::strcmp(argv[i], "--probes")) next(probes);
        else { std::fprintf(stderr, "usage: %s [--device N] [--size-mb N] [--warmup N] [--iters N] [--probes N]\n", argv[0]); return 1; }
    }
    if (size_mb < 1 || warmup < 0 || iters < 1 || probes < 1) { std::fprintf(stderr, "invalid argument\n"); return 1; }
    HIP_OK(hipSetDevice(dev));
    hipDeviceProp_t prop;
    HIP_OK(hipGetDeviceProperties(&prop, dev));
    std::printf("device: %s\narch: %s\ncompute units: %d\narray: %d MiB x3\n", prop.name, prop.gcnArchName, prop.multiProcessorCount, size_mb);

    const size_t n = (size_t)size_mb * 1024 * 1024 / sizeof(double2);
    const size_t bytes = n * sizeof(double2);
    double2 *a, *b, *c;
    double* err;
    HIP_OK(hipMalloc(&a, bytes)); HIP_OK(hipMalloc(&b, bytes)); HIP_OK(hipMalloc(&c, bytes));
    HIP_OK(hipMalloc(&err, sizeof(double))); HIP_OK(hipMemset(err, 0, sizeof(double)));
    const unsigned grid = (unsigned)((n + kTile - 1) / kTile);  /* one tile per block, full coverage */
    hipLaunchKernelGGL(k_init, dim3((unsigned)((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, 0, a, b, c, n);
    HIP_OK(hipGetLastError());

    auto launch = [&](int k) {
        switch (k) {
        case 0: hipLaunchKernelGGL(k_copy, dim3(grid), dim3(kThreads), 0, 0, (const double2*)a, c, n); break;
        case 1: hipLaunchKernelGGL(k_scale, dim3(grid), dim3(kThreads), 0, 0, b, (const double2*)c, n); break;
        case 2: hipLaunchKernelGGL(k_add, dim3(grid), dim3(kThreads), 0, 0, (const double2*)a, (const double2*)b, c, n); break;
        default: hipLaunchKernelGGL(k_triad, dim3(grid), dim3(kThreads), 0, 0, a, (const double2*)b, (const double2*)c, n); break;
        }
    };
    const char* names[4] = {"copy", "scale", "add", "triad"};
    const double moved[4] = {2.0 * bytes, 2.0 * bytes, 3.0 * bytes, 3.0 * bytes};
    /* Host-side exact model of the values; each full pass applies copy, scale, add, triad in order. */
    double ea = 1.0, eb = 2.0, ec = 0.0;
    auto model_pass = [&]() { ec = ea; eb = kScalar * ec; ec = ea + eb; ea = eb + kScalar * ec; };

    hipEvent_t t0, t1;
    HIP_OK(hipEventCreate(&t0)); HIP_OK(hipEventCreate(&t1));
    std::vector<double> gbs[4];
    for (int k = 0; k < 4; ++k) {
        for (int w = 0; w < warmup; ++w) launch(k);
        HIP_OK(hipDeviceSynchronize());
        for (int p = 0; p < probes; ++p) {
            HIP_OK(hipEventRecord(t0));
            for (int it = 0; it < iters; ++it) launch(k);
            HIP_OK(hipEventRecord(t1));
            HIP_OK(hipEventSynchronize(t1));
            float ms = 0;
            HIP_OK(hipEventElapsedTime(&ms, t0, t1));
            gbs[k].push_back(moved[k] * iters / (ms * 1e-3) / 1e9);
        }
    }
    (void)model_pass;
    HIP_OK(hipGetLastError());

    /* Exact verification: re-initialise, run one pass of each kernel once, compare against the host model. */
    hipLaunchKernelGGL(k_init, dim3((unsigned)((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, 0, a, b, c, n);
    for (int k = 0; k < 4; ++k) launch(k);
    model_pass();
    hipLaunchKernelGGL(k_check, dim3((unsigned)((n + kThreads - 1) / kThreads)), dim3(kThreads), 0, 0,
                       (const double2*)a, (const double2*)b, (const double2*)c, n, ea, eb, ec, err);
    HIP_OK(hipGetLastError());
    double max_err = 0;
    HIP_OK(hipMemcpy(&max_err, err, sizeof(double), hipMemcpyDeviceToHost));

    for (int k = 0; k < 4; ++k) {
        std::sort(gbs[k].begin(), gbs[k].end());
        const double med = gbs[k][gbs[k].size() / 2], best = gbs[k].back();
        std::printf("%-6s median %8.1f GB/s   best %8.1f GB/s\n", names[k], med, best);
    }
    std::printf("max_abs_err: %.3e\n", max_err);
    HIP_OK(hipEventDestroy(t0)); HIP_OK(hipEventDestroy(t1));
    HIP_OK(hipFree(a)); HIP_OK(hipFree(b)); HIP_OK(hipFree(c)); HIP_OK(hipFree(err));
    if (max_err != 0.0) { std::fprintf(stderr, "verification FAILED\n"); return 3; }
    return 0;
}
