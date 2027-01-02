// ============================================================================
// BloodEngine Native Portable Metal 3.2 Kernel Library (-std=metal3.2)
// Works identically on Apple Silicon M1, M2, M3, M4, and M5 (Metal 3 fallback).
// Contains ZERO Metal 4 / MPP / NAX references so older macOS/chips always build.
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---- Shared numeric helpers ----
constant float kJangH3Cb[8] = {
    -2.1467249393463135f, -1.359375f, -0.746025025844574f, -0.23707500100135803f,
     0.23707500100135803f, 0.746025025844574f, 1.359375f,  2.1467249393463135f
};

inline float jangh3_level(uint q) {
    uint mag = (q & 4u) ? (q & 3u) : (3u - (q & 3u));
    float lo = (mag & 1u) ? 0.746025025844574f : 0.23707500100135803f;
    float hi = (mag & 1u) ? 2.1467249393463135f : 1.359375f;
    float v = (mag & 2u) ? hi : lo;
    return (q & 4u) ? v : -v;
}

// Fast 32-wide normalized Walsh-Hadamard transform across one SIMD-group (32 lanes)
inline float simd_h32(float v, uint lane) {
    v = ((lane & 1u)  ? -v : v) + simd_shuffle_xor(v, 1u);
    v = ((lane & 2u)  ? -v : v) + simd_shuffle_xor(v, 2u);
    v = ((lane & 4u)  ? -v : v) + simd_shuffle_xor(v, 4u);
    v = ((lane & 8u)  ? -v : v) + simd_shuffle_xor(v, 8u);
    v = ((lane & 16u) ? -v : v) + simd_shuffle_xor(v, 16u);
    return v * 0.1767766952966369f; // 1 / sqrt(32)
}

inline float load_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort store_bf16(float x) {
    uint u = as_type<uint>(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float clamped_swiglu_f32(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = min(gate, limit);
        up = clamp(up, -limit, limit);
    }
    return silu_f32(gate) * up;
}

// ---- Exact JANGT v2_halfbits L=12 decode helper ----
// K=1.0: MULT=590428815u,  kpat=(2,2), step_offsets={0,2,4,6,8,10,12,14}, PL=16
// K=1.5: MULT=2124823417u, kpat=(4,2), step_offsets={0,4,6,10,12,16,18,22}, PL=24
// K=2.0: MULT=636231159u,  kpat=(4,4), step_offsets={0,4,8,12,16,20,24,28}, PL=32
inline float2 jangt_decode_pair_fma(uint state12, uint mult, float isd0, float isd1, float b0, float b1) {
    uint p = ((state12 * mult) & 0x8FFF8FFFu) | 0x30003000u;
    half2 hv = as_type<half2>(p);
    return float2(fma(float(hv.x), isd0, b0), fma(float(hv.y), isd1, b1));
}

inline float2 jangt_decode_pair(uint state12, uint mult, float mu0, float mu1, float isd0, float isd1) {
    return jangt_decode_pair_fma(state12, mult, isd0, isd1, -mu0 * isd0, -mu1 * isd1);
}

inline uint jangt_extract_state12(const device uint* wr, uint bit_pos) {
    uint wi = bit_pos >> 5;
    uint sh = bit_pos & 31u;
    uint w0 = wr[wi];
    if (sh <= 20u) {
        return (w0 >> sh) & 0xFFFu;
    }
    uint w1 = wr[wi + 1u];
    return ((w0 >> sh) | (w1 << (32u - sh))) & 0xFFFu;
}

// ============================================================================
// 1. Direct Dequantization Kernels (also used by Parity Verification Gate!)
// ============================================================================

struct DequantAffineParams {
    uint N;
    uint K;
    uint group_size;
    uint bits;
    uint scales_is_bf16; // 1 = bf16, 0 = f16
    uint row_start;
    uint num_rows;
};

kernel void dequant_affine_rows(
    const device uint*   weight [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device float*        out_f32 [[buffer(3)]],
    constant DequantAffineParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint r_local = gid.y;
    if (col >= p.K || r_local >= p.num_rows) return;
    uint row = p.row_start + r_local;
    uint vpw = 32u / p.bits; // 4 for 8-bit, 8 for 4-bit
    uint wpr = p.K / vpw;
    uint mask = (1u << p.bits) - 1u;
    uint w = weight[row * wpr + (col / vpw)];
    uint q = (w >> ((col % vpw) * p.bits)) & mask;

    uint gpr = p.K / p.group_size;
    uint gidx = row * gpr + (col / p.group_size);
    float sc = p.scales_is_bf16 ? load_bf16(scales[gidx]) : float(as_type<half>(scales[gidx]));
    float bi = p.scales_is_bf16 ? load_bf16(biases[gidx]) : float(as_type<half>(biases[gidx]));
    out_f32[r_local * p.K + col] = float(q) * sc + bi;
}

struct DequantJangH3Params {
    uint N;
    uint K;
    uint row_start;
    uint num_rows;
    uint unrotate_h32; // 1 = apply H32 to output to recover original unrotated W
};

kernel void dequant_jangh3_rows(
    const device uint*   packed [[buffer(0)]],
    const device half*   scales [[buffer(1)]],
    device float*        out_f32 [[buffer(2)]],
    constant DequantJangH3Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // Each simdgroup processes one 32-wide block (col_block = tgid.x, r_local = tgid.y)
    uint blk = tgid.x;
    uint r_local = tgid.y;
    uint col = blk * 32u + lane;
    if (col >= p.K || r_local >= p.num_rows) return;
    uint row = p.row_start + r_local;
    uint wpr = (p.K * 3u) / 32u;
    const device uint* grp = packed + row * wpr + blk * 3u;
    uint bit_start = lane * 3u;
    uint wi = bit_start >> 5;
    uint off = bit_start & 31u;
    uint v = grp[wi] >> off;
    if (off + 3u > 32u) {
        v |= grp[wi + 1u] << (32u - off);
    }
    uint q = v & 7u;
    float sc = float(scales[row]);
    float val = jangh3_level(q) * sc;
    if (p.unrotate_h32 != 0u) {
        val = simd_h32(val, lane);
    }
    out_f32[r_local * p.K + col] = val;
}

struct DequantJangTParams {
    uint  N;
    uint  K;
    uint  words_per_row;
    uint  row_start;
    uint  num_rows;
    uint  k_mode;   // 0 = K=1.0, 1 = K=1.5, 2 = K=2.0
    uint  mult;
    float mu0;
    float mu1;
    float isd0;
    float isd1;
    uint  has_cs;
    uint  n_out;
    uint  unrotate_h128; // 1 = apply H128 * su (* cs) + outlier cols to recover original W
};

// Fast 128-wide normalized Walsh-Hadamard transform using threadgroup memory (128 threads/TG)
inline void tg_h128(threadgroup float* buf, uint tid) {
    // 7 stages: stride 1, 2, 4, 8, 16, 32, 64
    for (uint s = 1u; s < 128u; s <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint partner = tid ^ s;
        float a = buf[tid];
        float b = buf[partner];
        float res = (tid & s) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[tid] *= 0.08838834764831845f; // 1 / sqrt(128)
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dequant_jangt_rows(
    const device uint*   packed [[buffer(0)]],
    const device float*  scales [[buffer(1)]],
    const device float*  su     [[buffer(2)]],
    const device float*  cs     [[buffer(3)]],
    const device int*    ocol   [[buffer(4)]],
    const device half*   wout   [[buffer(5)]],
    device float*        out_f32 [[buffer(6)]],
    constant DequantJangTParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    // Each threadgroup (128 threads) decodes one 128-wide H128 block of one row!
    uint blk128 = tgid.x;
    uint r_local = tgid.y;
    if (r_local >= p.num_rows) return;
    uint row = p.row_start + r_local;
    uint col = blk128 * 128u + tid;
    if (col >= p.K) return;

    threadgroup float smem[128];

    // Each even tid decodes one trellis pair (tid, tid+1)
    if ((tid & 1u) == 0u) {
        uint step = col >> 1; // pair index in [0, K/2)
        uint bit_pos = 0u;
        if (p.k_mode == 0u) {
            bit_pos = step * 2u;                  // K=1.0: 2 bits/step
        } else if (p.k_mode == 1u) {
            bit_pos = (step >> 1) * 6u + ((step & 1u) ? 2u : 0u); // K=1.5: offsets [0,2,6,8,12,14,...]
        } else {
            bit_pos = step * 4u;                  // K=2.0: 4 bits/step
        }
        const device uint* wr = packed + row * p.words_per_row;
        uint st = jangt_extract_state12(wr, bit_pos);
        float2 dv = jangt_decode_pair(st, p.mult, p.mu0, p.mu1, p.isd0, p.isd1);
        float sc = float(scales[row]);
        smem[tid]      = dv.x * sc;
        smem[tid + 1u] = dv.y * sc;
    }

    if (p.unrotate_h128 != 0u) {
        tg_h128(smem, tid);
        float val = smem[tid] * float(su[col]);
        if (p.has_cs != 0u) {
            val *= float(cs[col]);
        }
        // Check if this column is one of the outlier columns (replaced directly by wout!)
        for (uint j = 0u; j < p.n_out; ++j) {
            int oc = int(ocol[j]);
            if (oc == int(col)) {
                val = float(wout[row * p.n_out + j]);
            }
        }
        out_f32[r_local * p.K + col] = val;
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_f32[r_local * p.K + col] = smem[tid];
    }
}

// ============================================================================
// 2. High-Performance Portable Metal 3.2 Linear & Quantized GEMV/GEMM Kernels
// ============================================================================

struct LinearParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint bits;
    uint x_is_bf16;      // 0 = f32, 1 = bf16, 2 = f16
    uint y_is_bf16;      // 0 = f32, 1 = bf16, 2 = f16
    uint scales_is_bf16; // 1 = bf16, 0 = f16
    uint has_bias;
};

inline float read_x_elem(const device void* x_ptr, uint idx, uint x_dtype) {
    if (x_dtype == 1u) return load_bf16(((const device ushort*)x_ptr)[idx]);
    if (x_dtype == 2u) return float(((const device half*)x_ptr)[idx]);
    return ((const device float*)x_ptr)[idx];
}

inline void write_y_elem(device void* y_ptr, uint idx, float val, uint y_dtype) {
    if (y_dtype == 1u) ((device ushort*)y_ptr)[idx] = store_bf16(val);
    else if (y_dtype == 2u) ((device half*)y_ptr)[idx] = half(val);
    else ((device float*)y_ptr)[idx] = val;
}

// Portable Metal 3.2 BF16/F16 GEMV (2 simdgroups x 4 rows/sg = 8 rows per threadgroup)
kernel void gemv_bf16_m3(
    const device void*   x_ptr  [[buffer(0)]],
    const device ushort* w_ptr  [[buffer(1)]],
    const device ushort* b_ptr  [[buffer(2)]],
    device void*         y_ptr  [[buffer(3)]],
    constant LinearParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (m >= p.M || row0 >= p.N) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint x_base = m * p.K;
    for (uint k = lane * 4u; k < p.K; k += 128u) {
        float x0 = read_x_elem(x_ptr, x_base + k + 0u, p.x_is_bf16);
        float x1 = read_x_elem(x_ptr, x_base + k + 1u, p.x_is_bf16);
        float x2 = read_x_elem(x_ptr, x_base + k + 2u, p.x_is_bf16);
        float x3 = read_x_elem(x_ptr, x_base + k + 3u, p.x_is_bf16);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            uint row = row0 + r;
            if (row < p.N) {
                const device ushort* wr = w_ptr + row * p.K + k;
                acc[r] = fma(load_bf16(wr[0]), x0, acc[r]);
                acc[r] = fma(load_bf16(wr[1]), x1, acc[r]);
                acc[r] = fma(load_bf16(wr[2]), x2, acc[r]);
                acc[r] = fma(load_bf16(wr[3]), x3, acc[r]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        uint row = row0 + r;
        float sum = simd_sum(acc[r]);
        if (lane == 0u && row < p.N) {
            if (p.has_bias) sum += load_bf16(b_ptr[row]);
            write_y_elem(y_ptr, m * p.N + row, sum, p.y_is_bf16);
        }
    }
}

// Portable Metal 3.2 Affine Q8/Q4 GEMV (decode fast path: 2 simdgroups x 4 rows)
kernel void gemv_affine_m3(
    const device void*   x_ptr  [[buffer(0)]],
    const device uint*   w_ptr  [[buffer(1)]],
    const device ushort* sc_ptr [[buffer(2)]],
    const device ushort* bi_ptr [[buffer(3)]],
    const device ushort* b_ptr  [[buffer(4)]],
    device void*         y_ptr  [[buffer(5)]],
    constant LinearParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (m >= p.M || row0 >= p.N) return;

    const uint vpw = 32u / p.bits; // 4 for Q8, 8 for Q4
    const uint wpr = p.K / vpw;
    const uint gpr = p.K / p.group_size;
    const uint x_base = m * p.K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.bits == 8u) {
        // Each lane loads 1 uint32 (4 bytes = 4 weights) per stride of 128 elements (2 groups of 64)
        for (uint k = lane * 4u; k < p.K; k += 128u) {
            float x0 = read_x_elem(x_ptr, x_base + k + 0u, p.x_is_bf16);
            float x1 = read_x_elem(x_ptr, x_base + k + 1u, p.x_is_bf16);
            float x2 = read_x_elem(x_ptr, x_base + k + 2u, p.x_is_bf16);
            float x3 = read_x_elem(x_ptr, x_base + k + 3u, p.x_is_bf16);
            float xsum = x0 + x1 + x2 + x3;
            uint gcol = k / p.group_size;
            uint wcol = k >> 2;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                uint row = row0 + r;
                if (row < p.N) {
                    uint pw = w_ptr[row * wpr + wcol];
                    uint gi = row * gpr + gcol;
                    float sc = p.scales_is_bf16 ? load_bf16(sc_ptr[gi]) : float(as_type<half>(sc_ptr[gi]));
                    float bi = p.scales_is_bf16 ? load_bf16(bi_ptr[gi]) : float(as_type<half>(bi_ptr[gi]));
                    float dot = float(pw & 0xFFu) * x0
                              + float((pw >> 8) & 0xFFu) * x1
                              + float((pw >> 16) & 0xFFu) * x2
                              + float((pw >> 24) & 0xFFu) * x3;
                    acc[r] += dot * sc + bi * xsum;
                }
            }
        }
    } else {
        // 4-bit: 8 weights per uint32
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                xv[j] = read_x_elem(x_ptr, x_base + k + j, p.x_is_bf16);
                xsum += xv[j];
            }
            uint gcol = k / p.group_size;
            uint wcol = k >> 3;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                uint row = row0 + r;
                if (row < p.N) {
                    uint pw = w_ptr[row * wpr + wcol];
                    uint gi = row * gpr + gcol;
                    float sc = p.scales_is_bf16 ? load_bf16(sc_ptr[gi]) : float(as_type<half>(sc_ptr[gi]));
                    float bi = p.scales_is_bf16 ? load_bf16(bi_ptr[gi]) : float(as_type<half>(bi_ptr[gi]));
                    float dot = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        dot = fma(float((pw >> (j * 4u)) & 0xFu), xv[j], dot);
                    }
                    acc[r] += dot * sc + bi * xsum;
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        uint row = row0 + r;
        float sum = simd_sum(acc[r]);
        if (lane == 0u && row < p.N) {
            if (p.has_bias) sum += load_bf16(b_ptr[row]);
            write_y_elem(y_ptr, m * p.N + row, sum, p.y_is_bf16);
        }
    }
}

// Portable Metal 3.2 Tiled BF16 SIMD-Group Matrix Multiply (for M >= 8 prefill on M1-M4 & forced-M3!)
// Computes C[M, N] = A[M, K] @ B[N, K]^T using 32x32 tiles with simdgroup_half8x8 MMA
kernel void gemm_bf16_tiled_m3(
    const device void*   x_ptr  [[buffer(0)]],
    const device ushort* w_ptr  [[buffer(1)]],
    const device ushort* b_ptr  [[buffer(2)]],
    device void*         y_ptr  [[buffer(3)]],
    constant LinearParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    // 4 simdgroups (128 threads), 32x32 output tile, BK=32
    constexpr uint BM = 32u, BN = 32u, BK = 32u;
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half As[BM][BK + 4];
    threadgroup half Bs[BN][BK + 4];

    // 2x2 simdgroup partition: each SG computes a 16x16 subtile using 2x2 of 8x8 accumulators
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        // Cooperative load of As (32x32) and Bs (32x32): 1024 elems / 128 threads = 8 elems/thread
        for (uint e = tid; e < BM * BK; e += 128u) {
            uint r = e >> 5;
            uint c = e & 31u;
            uint gm = m0 + r;
            uint gk = k0 + c;
            As[r][c] = (gm < p.M && gk < p.K) ? half(read_x_elem(x_ptr, gm * p.K + gk, p.x_is_bf16)) : half(0.0h);
            uint gn = n0 + r;
            Bs[r][c] = (gn < p.N && gk < p.K) ? half(load_bf16(w_ptr[gn * p.K + gk])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 ma[2], mb[2];
            simdgroup_load(ma[0], &As[sg_m + 0u][kk], BK + 4, ulong2(0, 0), false);
            simdgroup_load(ma[1], &As[sg_m + 8u][kk], BK + 4, ulong2(0, 0), false);
            // Bs is [BN][BK], we want Bs^T [BK][BN] -> transpose=true!
            simdgroup_load(mb[0], &Bs[sg_n + 0u][kk], BK + 4, ulong2(0, 0), true);
            simdgroup_load(mb[1], &Bs[sg_n + 8u][kk], BK + 4, ulong2(0, 0), true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM][BN];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            simdgroup_store(acc[i][j], &Cs[sg_m + i * 8u][sg_n + j * 8u], BN, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < BM * BN; e += 128u) {
        uint r = e >> 5;
        uint c = e & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = Cs[r][c];
            if (p.has_bias) v += load_bf16(b_ptr[gn]);
            write_y_elem(y_ptr, gm * p.N + gn, v, p.y_is_bf16);
        }
    }
}

// ============================================================================
// 3. Fused & Unfused JANGH3 MoE Kernels (HY4.1 Flash)
// ============================================================================

// Standalone H32 rotation on rows [T, K] (used by unfused reference & prefill)
kernel void h32_rows_f32(
    const device void* x_ptr [[buffer(0)]],
    device float*      y_ptr [[buffer(1)]],
    constant uint&     T     [[buffer(2)]],
    constant uint&     K     [[buffer(3)]],
    constant uint&     x_dt  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint t = tgid.y;
    uint col = blk * 32u + lane;
    if (t >= T || col >= K) return;
    float v = read_x_elem(x_ptr, t * K + col, x_dt);
    y_ptr[t * K + col] = simd_h32(v, lane);
}

struct JangH3MoEParams {
    uint  T;          // tokens
    uint  top_k;      // 16
    uint  K;          // 1536
    uint  I;          // 1536 (half of gate_up's 3072)
    float swiglu_lim; // 10.0
    uint  x_is_bf16;
    uint  y_is_bf16;
};

// Decode 32 3-bit OddCubicV2 weights ONCE into registers (amortized across all tokens in a MoE bucket!)
inline void jangh3_unpack32(uint w0, uint w1, uint w2, thread float w[32]) {
    w[ 0] = kJangH3Cb[(w0 >>  0u) & 7u]; w[ 1] = kJangH3Cb[(w0 >>  3u) & 7u];
    w[ 2] = kJangH3Cb[(w0 >>  6u) & 7u]; w[ 3] = kJangH3Cb[(w0 >>  9u) & 7u];
    w[ 4] = kJangH3Cb[(w0 >> 12u) & 7u]; w[ 5] = kJangH3Cb[(w0 >> 15u) & 7u];
    w[ 6] = kJangH3Cb[(w0 >> 18u) & 7u]; w[ 7] = kJangH3Cb[(w0 >> 21u) & 7u];
    w[ 8] = kJangH3Cb[(w0 >> 24u) & 7u]; w[ 9] = kJangH3Cb[(w0 >> 27u) & 7u];
    w[10] = kJangH3Cb[((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u];
    w[11] = kJangH3Cb[(w1 >>  1u) & 7u]; w[12] = kJangH3Cb[(w1 >>  4u) & 7u];
    w[13] = kJangH3Cb[(w1 >>  7u) & 7u]; w[14] = kJangH3Cb[(w1 >> 10u) & 7u];
    w[15] = kJangH3Cb[(w1 >> 13u) & 7u]; w[16] = kJangH3Cb[(w1 >> 16u) & 7u];
    w[17] = kJangH3Cb[(w1 >> 19u) & 7u]; w[18] = kJangH3Cb[(w1 >> 22u) & 7u];
    w[19] = kJangH3Cb[(w1 >> 25u) & 7u]; w[20] = kJangH3Cb[(w1 >> 28u) & 7u];
    w[21] = kJangH3Cb[((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u];
    w[22] = kJangH3Cb[(w2 >>  2u) & 7u]; w[23] = kJangH3Cb[(w2 >>  5u) & 7u];
    w[24] = kJangH3Cb[(w2 >>  8u) & 7u]; w[25] = kJangH3Cb[(w2 >> 11u) & 7u];
    w[26] = kJangH3Cb[(w2 >> 14u) & 7u]; w[27] = kJangH3Cb[(w2 >> 17u) & 7u];
    w[28] = kJangH3Cb[(w2 >> 20u) & 7u]; w[29] = kJangH3Cb[(w2 >> 23u) & 7u];
    w[30] = kJangH3Cb[(w2 >> 26u) & 7u]; w[31] = kJangH3Cb[(w2 >> 29u) & 7u];
}

inline float dot32_reg_half(const thread float w[32], const threadgroup half* xr) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const threadgroup half4* x4 = (const threadgroup half4*)xr;
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 8u; ++q) {
        float4 xv = float4(x4[q]);
        a0 = fma(w[q * 4u + 0u], xv.x, a0);
        a1 = fma(w[q * 4u + 1u], xv.y, a1);
        a2 = fma(w[q * 4u + 2u], xv.z, a2);
        a3 = fma(w[q * 4u + 3u], xv.w, a3);
    }
    return (a0 + a1) + (a2 + a3);
}

// Helper: accumulate 32 3-bit OddCubicV2 weights using 1-cycle LUT kJangH3Cb against 32 x_rot values in TG SRAM!
inline float jangh3_dot32_sram(uint w0, uint w1, uint w2, const threadgroup float* xr) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    a0 = fma(kJangH3Cb[(w0 >>  0u) & 7u], xr[ 0], a0);
    a1 = fma(kJangH3Cb[(w0 >>  3u) & 7u], xr[ 1], a1);
    a2 = fma(kJangH3Cb[(w0 >>  6u) & 7u], xr[ 2], a2);
    a3 = fma(kJangH3Cb[(w0 >>  9u) & 7u], xr[ 3], a3);
    a0 = fma(kJangH3Cb[(w0 >> 12u) & 7u], xr[ 4], a0);
    a1 = fma(kJangH3Cb[(w0 >> 15u) & 7u], xr[ 5], a1);
    a2 = fma(kJangH3Cb[(w0 >> 18u) & 7u], xr[ 6], a2);
    a3 = fma(kJangH3Cb[(w0 >> 21u) & 7u], xr[ 7], a3);
    a0 = fma(kJangH3Cb[(w0 >> 24u) & 7u], xr[ 8], a0);
    a1 = fma(kJangH3Cb[(w0 >> 27u) & 7u], xr[ 9], a1);
    a2 = fma(kJangH3Cb[((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u], xr[10], a2);
    a3 = fma(kJangH3Cb[(w1 >>  1u) & 7u], xr[11], a3);
    a0 = fma(kJangH3Cb[(w1 >>  4u) & 7u], xr[12], a0);
    a1 = fma(kJangH3Cb[(w1 >>  7u) & 7u], xr[13], a1);
    a2 = fma(kJangH3Cb[(w1 >> 10u) & 7u], xr[14], a2);
    a3 = fma(kJangH3Cb[(w1 >> 13u) & 7u], xr[15], a3);
    a0 = fma(kJangH3Cb[(w1 >> 16u) & 7u], xr[16], a0);
    a1 = fma(kJangH3Cb[(w1 >> 19u) & 7u], xr[17], a1);
    a2 = fma(kJangH3Cb[(w1 >> 22u) & 7u], xr[18], a2);
    a3 = fma(kJangH3Cb[(w1 >> 25u) & 7u], xr[19], a3);
    a0 = fma(kJangH3Cb[(w1 >> 28u) & 7u], xr[20], a0);
    a1 = fma(kJangH3Cb[((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u], xr[21], a1);
    a2 = fma(kJangH3Cb[(w2 >>  2u) & 7u], xr[22], a2);
    a3 = fma(kJangH3Cb[(w2 >>  5u) & 7u], xr[23], a3);
    a0 = fma(kJangH3Cb[(w2 >>  8u) & 7u], xr[24], a0);
    a1 = fma(kJangH3Cb[(w2 >> 11u) & 7u], xr[25], a1);
    a2 = fma(kJangH3Cb[(w2 >> 14u) & 7u], xr[26], a2);
    a3 = fma(kJangH3Cb[(w2 >> 17u) & 7u], xr[27], a3);
    a0 = fma(kJangH3Cb[(w2 >> 20u) & 7u], xr[28], a0);
    a1 = fma(kJangH3Cb[(w2 >> 23u) & 7u], xr[29], a1);
    a2 = fma(kJangH3Cb[(w2 >> 26u) & 7u], xr[30], a2);
    a3 = fma(kJangH3Cb[(w2 >> 29u) & 7u], xr[31], a3);
    return (a0 + a1) + (a2 + a3);
}

inline float simd_sum16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// ULTRA-FAST Fused JANGH3 Gate+Up+Clamped-SwiGLU Kernel (16 lanes/row = 100% utilization on K=1536!)
// 4 simdgroups = 8 half-warps x 2 rows = 16 output pairs/TG; each half-warp processes 3 full blocks/lane (48 exact)!
// Grid: (ceil(I / 16), T * top_k, 1), TG: (128, 1, 1)
kernel void jangh3_fused_gate_up_swiglu_m3(
    const device void*   x_ptr      [[buffer(0)]], // [T, K] unrotated
    const device uint*   gu_packed  [[buffer(1)]], // [E, 2*I, K*3/32]
    const device half*   gu_scales  [[buffer(2)]], // [E, 2*I]
    const device uint*   expert_ids [[buffer(3)]], // [T, top_k]
    device float*        h_out      [[buffer(4)]], // [T, top_k, I]
    constant JangH3MoEParams& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k) return;
    uint tok = slot / p.top_k;
    uint exp_id = expert_ids[slot];

    const uint n_blks = p.K >> 5; // 48 for K=1536
    threadgroup float x_rot[2048];
    for (uint blk = sg; blk < n_blks; blk += 4u) {
        uint col = (blk << 5) + lane;
        float xv = read_x_elem(x_ptr, tok * p.K + col, p.x_is_bf16);
        x_rot[col] = simd_h32(xv, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw    = (sg << 1) | (lane >> 4); // 0..7 half-warp index
    uint hlane = lane & 15u;              // 0..15 lane within half-warp
    uint row0  = tgid.x * 16u + hw * 2u;
    if (row0 >= p.I) return;

    const uint wpr = n_blks * 3u;
    const uint exp_row_stride = 2u * p.I;
    const device uint* exp_w = gu_packed + uint64_t(exp_id) * uint64_t(exp_row_stride) * uint64_t(wpr);
    const device half* exp_s = gu_scales + uint64_t(exp_id) * uint64_t(exp_row_stride);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    bool has1 = (row0 + 1u) < p.I;

    for (uint blk = hlane; blk < n_blks; blk += 16u) {
        const threadgroup float* xr = x_rot + (blk << 5);
        uint woff = blk * 3u;
        const device uint* gw0 = exp_w + uint64_t(row0) * wpr + woff;
        g0 += jangh3_dot32_sram(gw0[0], gw0[1], gw0[2], xr);
        const device uint* uw0 = exp_w + uint64_t(row0 + p.I) * wpr + woff;
        u0 += jangh3_dot32_sram(uw0[0], uw0[1], uw0[2], xr);
        if (has1) {
            const device uint* gw1 = exp_w + uint64_t(row0 + 1u) * wpr + woff;
            g1 += jangh3_dot32_sram(gw1[0], gw1[1], gw1[2], xr);
            const device uint* uw1 = exp_w + uint64_t(row0 + 1u + p.I) * wpr + woff;
            u1 += jangh3_dot32_sram(uw1[0], uw1[1], uw1[2], xr);
        }
    }

    float gs0 = simd_sum16(g0), us0 = simd_sum16(u0);
    float gs1 = simd_sum16(g1), us1 = simd_sum16(u1);
    if (hlane == 0u) {
        h_out[uint64_t(slot) * p.I + row0] = clamped_swiglu_f32(gs0 * float(exp_s[row0]), us0 * float(exp_s[row0 + p.I]), p.swiglu_lim);
        if (has1) {
            h_out[uint64_t(slot) * p.I + row0 + 1u] = clamped_swiglu_f32(gs1 * float(exp_s[row0 + 1u]), us1 * float(exp_s[row0 + 1u + p.I]), p.swiglu_lim);
        }
    }
}

// ULTRA-FAST Parallel Per-Slot JANGH3 Down Projection (16 lanes/row = 100% utilization on I=1536!)
// Grid: (ceil(K / 16), T * top_k, 1), TG: (128, 1, 1)
kernel void jangh3_fused_down_reduce_m3(
    const device float*  h_in       [[buffer(0)]], // [T, top_k, I]
    const device uint*   dn_packed  [[buffer(1)]], // [E, K, I*3/32]
    const device half*   dn_scales  [[buffer(2)]], // [E, K]
    const device uint*   expert_ids [[buffer(3)]], // [T, top_k]
    const device float*  router_w   [[buffer(4)]], // [T, top_k]
    device float*        y_slots    [[buffer(5)]], // [T, top_k, K] f32
    constant JangH3MoEParams& p     [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k) return;
    uint exp_id = expert_ids[slot];

    const uint n_blks = p.I >> 5;
    threadgroup float h_rot[2048];
    const device float* hs = h_in + uint64_t(slot) * p.I;
    for (uint blk = sg; blk < n_blks; blk += 4u) {
        uint col = (blk << 5) + lane;
        h_rot[col] = simd_h32(hs[col], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw    = (sg << 1) | (lane >> 4);
    uint hlane = lane & 15u;
    uint row0  = tgid.x * 16u + hw * 2u;
    if (row0 >= p.K) return;

    const uint wpr = n_blks * 3u;
    const device uint* exp_w = dn_packed + uint64_t(exp_id) * uint64_t(p.K) * uint64_t(wpr);
    const device half* exp_s = dn_scales + uint64_t(exp_id) * uint64_t(p.K);

    float a0 = 0.0f, a1 = 0.0f;
    bool has1 = (row0 + 1u) < p.K;
    for (uint blk = hlane; blk < n_blks; blk += 16u) {
        const threadgroup float* hr = h_rot + (blk << 5);
        uint woff = blk * 3u;
        const device uint* dw0 = exp_w + uint64_t(row0) * wpr + woff;
        a0 += jangh3_dot32_sram(dw0[0], dw0[1], dw0[2], hr);
        if (has1) {
            const device uint* dw1 = exp_w + uint64_t(row0 + 1u) * wpr + woff;
            a1 += jangh3_dot32_sram(dw1[0], dw1[1], dw1[2], hr);
        }
    }

    float s0 = simd_sum16(a0), s1 = simd_sum16(a1);
    if (hlane == 0u) {
        y_slots[uint64_t(slot) * p.K + row0] = s0 * float(exp_s[row0]);
        if (has1) y_slots[uint64_t(slot) * p.K + row0 + 1u] = s1 * float(exp_s[row0 + 1u]);
    }
}

// ============================================================================
// 4. Fused & Unfused JANGT15 MoE Kernels (Ling-3.3 Flash, K in {1.0, 1.5, 2.0})
// ============================================================================

struct JangTProjParams {
    uint  T;
    uint  top_k;
    uint  N;
    uint  K;
    uint  words_per_row;
    uint  k_mode;   // 0=1.0, 1=1.5, 2=2.0
    uint  mult;
    float mu0;
    float mu1;
    float isd0;
    float isd1;
    uint  has_cs;
    uint  n_out;
    uint  x_is_bf16;
    uint  y_is_bf16;
    float swiglu_lim; // >0 => Ling-3.3 bailing clamp: min(silu(g), lim) * clamp(u, -lim, lim)
};

// Rotate rows by blockwise H128 * su[col] (* cs[exp, col]) with outlier cols zero-masked!
// Grid: (K/128, M, 1), TG: (128, 1, 1)
kernel void jangt_rotate_h128_rows(
    const device void*  x_ptr  [[buffer(0)]], // [T, K] or [M, K]
    const device float* su     [[buffer(1)]], // [K] float32
    const device float* cs     [[buffer(2)]], // [E, K] float32 (when has_cs=1)
    const device int*   ocol   [[buffer(3)]], // [E, n_out] int32
    const device uint*  e_ids  [[buffer(4)]], // [M] expert id per row
    device float*       xr_out [[buffer(5)]], // [M, K] rotated float32
    constant JangTProjParams& p [[buffer(6)]],
    constant uint&      x_per_row [[buffer(7)]], // 0 = index x by row/top_k, 1 = index x by row
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint blk128 = tgid.x;
    uint m = tgid.y;
    uint col = blk128 * 128u + tid;
    if (col >= p.K) return;

    uint exp_id = e_ids[m];
    uint x_row = x_per_row ? m : (m / p.top_k);
    float val = read_x_elem(x_ptr, x_row * p.K + col, p.x_is_bf16);

    // Mask out outlier columns before rotation (exact JANGT contract!)
    bool is_out = false;
    for (uint j = 0u; j < p.n_out; ++j) {
        if (int(ocol[exp_id * p.n_out + j]) == int(col)) {
            is_out = true;
            break;
        }
    }
    if (is_out) {
        val = 0.0f;
    } else {
        val *= float(su[col]);
        if (p.has_cs != 0u) {
            val *= float(cs[exp_id * p.K + col]);
        }
    }

    threadgroup float smem[128];
    smem[tid] = val;
    tg_h128(smem, tid);
    if (p.y_is_bf16 != 0u) {
        uint u = as_type<uint>(smem[tid]);
        ((device ushort*)xr_out)[uint64_t(m) * p.K + col] = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    } else {
        xr_out[uint64_t(m) * p.K + col] = smem[tid];
    }
}

// T-row Base H128 rotation (BF16 output): rotates ONLY T rows instead of M=T*top_k!
// 16x less work & DRAM on HY4.1 (6 MB -> 100% L2 resident), 8x less on Ling-3.3 (16 MB -> 100% L2 resident)!
// Per-expert outlier column masking is applied on-the-fly via exact Walsh-Hadamard popcount in NAX MoE!
// Grid: (K/128, T, 1), TG: (128, 1, 1)
kernel void jangt_rotate_h128_base_bf16(
    const device float* x_in   [[buffer(0)]], // [T, K] f32
    const device float* su     [[buffer(1)]], // [K] f32
    device ushort*      xr_out [[buffer(2)]], // [T, K] bf16
    constant uint&      K      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint t = tgid.y;
    uint col = tgid.x * 128u + tid;
    if (col >= K) return;
    threadgroup float smem[128];
    smem[tid] = x_in[uint64_t(t) * K + col] * su[col];
    tg_h128(smem, tid);
    uint u = as_type<uint>(smem[tid]);
    xr_out[uint64_t(t) * K + col] = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Gather JANGT GEMV for expert-routed projection + outlier columns
// Grid: (ceil(N / 8), M, 1), TG: (64, 1, 1) -> 2 simdgroups x 4 rows/sg
kernel void jangt_gather_gemv_m3(
    const device float*  xr_in   [[buffer(0)]], // [M, K] H128-rotated
    const device void*   x_raw   [[buffer(1)]], // [T, K] or [M, K] raw unrotated (for outliers)
    const device uint*   packed  [[buffer(2)]], // [E, N, words_per_row]
    const device float*  scales  [[buffer(3)]], // [E, N] float32
    const device int*    ocol    [[buffer(4)]], // [E, n_out] int32
    const device half*   wout    [[buffer(5)]], // [E, N, n_out] float16
    const device uint*   e_ids   [[buffer(6)]], // [M]
    device float*        y_out   [[buffer(7)]], // [M, N]
    constant JangTProjParams& p  [[buffer(8)]],
    constant uint&       x_per_row [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (row0 >= p.N) return;

    uint exp_id = e_ids[m];
    uint x_row = x_per_row ? m : (m / p.top_k);
    const device uint* exp_w = packed + uint64_t(exp_id) * uint64_t(p.N) * uint64_t(p.words_per_row);
    const device float* exp_s = scales + uint64_t(exp_id) * uint64_t(p.N);
    const device float* xr = xr_in + m * p.K;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_steps = p.K >> 1; // 2 weights per step

    // Each lane processes steps lane, lane+32, lane+64, ...
    for (uint step = lane; step < n_steps; step += 32u) {
        float x0 = xr[step * 2u + 0u];
        float x1 = xr[step * 2u + 1u];
        uint bit_pos = 0u;
        if (p.k_mode == 0u) bit_pos = step * 2u;
        else if (p.k_mode == 1u) bit_pos = (step >> 1) * 6u + ((step & 1u) ? 2u : 0u);
        else bit_pos = step * 4u;

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            uint row = row0 + r;
            if (row < p.N) {
                uint st = jangt_extract_state12(exp_w + row * p.words_per_row, bit_pos);
                float2 dv = jangt_decode_pair(st, p.mult, p.mu0, p.mu1, p.isd0, p.isd1);
                acc[r] = fma(dv.x, x0, fma(dv.y, x1, acc[r]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        uint row = row0 + r;
        float sum = simd_sum(acc[r]);
        if (lane == 0u && row < p.N) {
            float val = sum * float(exp_s[row]);
            // Add exact outlier column contribution
            if (p.n_out > 0u) {
                const device int* oc = ocol + uint64_t(exp_id) * uint64_t(p.n_out);
                const device half* wo = wout + (uint64_t(exp_id) * uint64_t(p.N) + uint64_t(row)) * uint64_t(p.n_out);
                for (uint j = 0u; j < p.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) {
                        val = fma(read_x_elem(x_raw, x_row * p.K + uint(col), p.x_is_bf16), float(wo[j]), val);
                    }
                }
            }
            y_out[m * p.N + row] = val;
        }
    }
}

// Fused JANGT Gate+Up+SwiGLU (shares H128-rotated xr across both gate & up rows!)
kernel void jangt_fused_gate_up_swiglu_m3(
    const device float*  xr_g    [[buffer(0)]], // [M, K] rotated for gate
    const device float*  xr_u    [[buffer(1)]], // [M, K] rotated for up (may alias xr_g)
    const device void*   x_raw   [[buffer(2)]], // [T, K] raw unrotated
    const device uint*   g_pack  [[buffer(3)]],
    const device float*  g_sc    [[buffer(4)]],
    const device int*    g_ocol  [[buffer(5)]],
    const device half*   g_wout  [[buffer(6)]],
    const device uint*   u_pack  [[buffer(7)]],
    const device float*  u_sc    [[buffer(8)]],
    const device int*    u_ocol  [[buffer(9)]],
    const device half*   u_wout  [[buffer(10)]],
    const device uint*   e_ids   [[buffer(11)]],
    device float*        h_out   [[buffer(12)]], // [M, N]
    constant JangTProjParams& pg [[buffer(13)]],
    constant JangTProjParams& pu [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (row0 >= pg.N) return;

    uint exp_id = e_ids[m];
    uint tok = m / pg.top_k;
    const device uint* gw = g_pack + uint64_t(exp_id) * uint64_t(pg.N) * uint64_t(pg.words_per_row);
    const device float* gs = g_sc  + uint64_t(exp_id) * uint64_t(pg.N);
    const device uint* uw = u_pack + uint64_t(exp_id) * uint64_t(pu.N) * uint64_t(pu.words_per_row);
    const device float* us = u_sc  + uint64_t(exp_id) * uint64_t(pu.N);
    const device float* xrg = xr_g + m * pg.K;
    const device float* xru = xr_u + m * pu.K;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_blk16 = pg.K >> 4; // 16 elements = 8 pairs per lane iteration (4096 -> 256)
    const uint pl_g = (pg.k_mode == 0u) ? 16u : ((pg.k_mode == 1u) ? 24u : 32u);
    const uint pl_u = (pu.k_mode == 0u) ? 16u : ((pu.k_mode == 1u) ? 24u : 32u);

    const float gb0 = -pg.mu0 * pg.isd0, gb1 = -pg.mu1 * pg.isd1;
    const float ub0 = -pu.mu0 * pu.isd0, ub1 = -pu.mu1 * pu.isd1;
    const bool both_k2 = (pg.k_mode == 2u && pu.k_mode == 2u);

    for (uint blk = lane; blk < n_blk16; blk += 32u) {
        uint xbase = blk << 4;
        const device float4* xrg4 = (const device float4*)(xrg + xbase);
        const device float4* xru4 = (const device float4*)(xru + xbase);
        float4 xg0 = xrg4[0], xg1 = xrg4[1], xg2 = xrg4[2], xg3 = xrg4[3];
        float4 xu0 = xru4[0], xu1 = xru4[1], xu2 = xru4[2], xu3 = xru4[3];
        float xga[16] = {xg0.x, xg0.y, xg0.z, xg0.w, xg1.x, xg1.y, xg1.z, xg1.w,
                         xg2.x, xg2.y, xg2.z, xg2.w, xg3.x, xg3.y, xg3.z, xg3.w};
        float xua[16] = {xu0.x, xu0.y, xu0.z, xu0.w, xu1.x, xu1.y, xu1.z, xu1.w,
                         xu2.x, xu2.y, xu2.z, xu2.w, xu3.x, xu3.y, xu3.z, xu3.w};

        if (both_k2) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                uint row = row0 + r;
                if (row < pg.N) {
                    const device uint* gr = gw + uint64_t(row) * pg.words_per_row;
                    uint64_t gb = (uint64_t(gr[blk + 1u]) << 32) | uint64_t(gr[blk]);
                    const device uint* ur = uw + uint64_t(row) * pu.words_per_row;
                    uint64_t ub = (uint64_t(ur[blk + 1u]) << 32) | uint64_t(ur[blk]);
                    #pragma clang loop unroll(full)
                    for (uint p = 0u; p < 8u; ++p) {
                        float2 dg = jangt_decode_pair_fma(uint(gb) & 0xFFFu, pg.mult, pg.isd0, pg.isd1, gb0, gb1);
                        ga[r] = fma(dg.x, xga[p * 2u], fma(dg.y, xga[p * 2u + 1u], ga[r]));
                        gb >>= 4u;
                        float2 du = jangt_decode_pair_fma(uint(ub) & 0xFFFu, pu.mult, pu.isd0, pu.isd1, ub0, ub1);
                        ua[r] = fma(du.x, xua[p * 2u], fma(du.y, xua[p * 2u + 1u], ua[r]));
                        ub >>= 4u;
                    }
                }
            }
        } else {
            uint bg0 = blk * pl_g;
            uint wg_i = bg0 >> 5, wg_o = bg0 & 31u;
            uint bu0 = blk * pl_u;
            uint wu_i = bu0 >> 5, wu_o = bu0 & 31u;

            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                uint row = row0 + r;
                if (row < pg.N) {
                    const device uint* gr = gw + uint64_t(row) * pg.words_per_row;
                    uint64_t gb = ((uint64_t(gr[wg_i + 1u]) << 32) | uint64_t(gr[wg_i])) >> wg_o;
                    const device uint* ur = uw + uint64_t(row) * pu.words_per_row;
                    uint64_t ub = ((uint64_t(ur[wu_i + 1u]) << 32) | uint64_t(ur[wu_i])) >> wu_o;

                    #pragma clang loop unroll(full)
                    for (uint p = 0u; p < 8u; ++p) {
                        float2 dg = jangt_decode_pair_fma(uint(gb) & 0xFFFu, pg.mult, pg.isd0, pg.isd1, gb0, gb1);
                        ga[r] = fma(dg.x, xga[p * 2u], fma(dg.y, xga[p * 2u + 1u], ga[r]));
                        gb >>= (pg.k_mode == 0u) ? 2u : ((pg.k_mode == 1u) ? ((p & 1u) ? 4u : 2u) : 4u);

                        float2 du = jangt_decode_pair_fma(uint(ub) & 0xFFFu, pu.mult, pu.isd0, pu.isd1, ub0, ub1);
                        ua[r] = fma(du.x, xua[p * 2u], fma(du.y, xua[p * 2u + 1u], ua[r]));
                        ub >>= (pu.k_mode == 0u) ? 2u : ((pu.k_mode == 1u) ? ((p & 1u) ? 4u : 2u) : 4u);
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        uint row = row0 + r;
        float gsum = simd_sum(ga[r]);
        float usum = simd_sum(ua[r]);
        if (lane == 0u && row < pg.N) {
            float gv = gsum * float(gs[row]);
            float uv = usum * float(us[row]);
            if (pg.n_out > 0u) {
                const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
                const device half* wo = g_wout + (uint64_t(exp_id) * uint64_t(pg.N) + uint64_t(row)) * uint64_t(pg.n_out);
                for (uint j = 0u; j < pg.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) gv = fma(read_x_elem(x_raw, tok * pg.K + uint(col), pg.x_is_bf16), float(wo[j]), gv);
                }
            }
            if (pu.n_out > 0u) {
                const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
                const device half* wo = u_wout + (uint64_t(exp_id) * uint64_t(pu.N) + uint64_t(row)) * uint64_t(pu.n_out);
                for (uint j = 0u; j < pu.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) uv = fma(read_x_elem(x_raw, tok * pu.K + uint(col), pu.x_is_bf16), float(wo[j]), uv);
                }
            }
            if (pg.swiglu_lim > 0.0f) {
                float sg = min(silu_f32(gv), pg.swiglu_lim);
                uv = clamp(uv, -pg.swiglu_lim, pg.swiglu_lim);
                h_out[m * pg.N + row] = sg * uv;
            } else {
                h_out[m * pg.N + row] = silu_f32(gv) * uv;
            }
        }
    }
}

// Fused JANGT Down + Router-Weighted Reduction over top_k!
// Grid: (ceil(N / 8), T, 1), TG: (64, 1, 1)
kernel void jangt_fused_down_reduce_m3(
    const device float*  xr_in   [[buffer(0)]], // [T*top_k, K] H128-rotated h
    const device float*  x_raw   [[buffer(1)]], // [T*top_k, K] raw h (for outliers)
    const device uint*   packed  [[buffer(2)]], // [E, N, words_per_row]
    const device float*  scales  [[buffer(3)]], // [E, N] float32
    const device int*    ocol    [[buffer(4)]], // [E, n_out] int32
    const device half*   wout    [[buffer(5)]], // [E, N, n_out] float16
    const device uint*   e_ids   [[buffer(6)]], // [T, top_k]
    const device float*  wts     [[buffer(7)]], // [T, top_k]
    device float*        y_out   [[buffer(8)]], // [T, N]
    constant JangTProjParams& p  [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint tok = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (tok >= p.T || row0 >= p.N) return;

    const uint n_blk16 = p.K >> 4; // Exact for ANY K multiple of 16 (1280 -> 80, 4096 -> 256)
    const uint pl = (p.k_mode == 0u) ? 16u : ((p.k_mode == 1u) ? 24u : 32u);
    float y_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint s = 0u; s < p.top_k; ++s) {
        uint m = tok * p.top_k + s;
        uint exp_id = e_ids[m];
        float rw = wts[m];
        const device uint* exp_w = packed + uint64_t(exp_id) * uint64_t(p.N) * uint64_t(p.words_per_row);
        const device float* exp_s = scales + uint64_t(exp_id) * uint64_t(p.N);
        const device float* xr = xr_in + uint64_t(m) * p.K;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint blk = lane; blk < n_blk16; blk += 32u) {
            uint xbase = blk << 4;
            const device float4* xr4 = (const device float4*)(xr + xbase);
            float4 x0 = xr4[0], x1 = xr4[1], x2 = xr4[2], x3 = xr4[3];
            float xa[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                            x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
            uint b0 = blk * pl;
            uint wi = b0 >> 5, wo = b0 & 31u;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                uint row = row0 + r;
                if (row < p.N) {
                    const device uint* wr = exp_w + uint64_t(row) * p.words_per_row;
                    uint64_t bits = ((uint64_t(wr[wi + 1u]) << 32) | uint64_t(wr[wi])) >> wo;
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 8u; ++q) {
                        float2 dv = jangt_decode_pair(uint(bits) & 0xFFFu, p.mult, p.mu0, p.mu1, p.isd0, p.isd1);
                        acc[r] = fma(dv.x, xa[q * 2u], fma(dv.y, xa[q * 2u + 1u], acc[r]));
                        bits >>= (p.k_mode == 0u) ? 2u : ((p.k_mode == 1u) ? ((q & 1u) ? 4u : 2u) : 4u);
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            uint row = row0 + r;
            float sum = simd_sum(acc[r]);
            if (lane == 0u && row < p.N) {
                float val = sum * exp_s[row];
                if (p.n_out > 0u) {
                    const device int* oc = ocol + uint64_t(exp_id) * uint64_t(p.n_out);
                    const device half* wo = wout + (uint64_t(exp_id) * uint64_t(p.N) + uint64_t(row)) * uint64_t(p.n_out);
                    for (uint j = 0u; j < p.n_out; ++j) {
                        int col = oc[j];
                        if (col >= 0) val = fma(x_raw[uint64_t(m) * p.K + uint(col)], float(wo[j]), val);
                    }
                }
                y_tot[r] = fma(val, rw, y_tot[r]);
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            uint row = row0 + r;
            if (row < p.N) y_out[uint64_t(tok) * p.N + row] = y_tot[r];
        }
    }
}

// ============================================================================
// 4B. GPU-Indirect Expert-Grouped JANGH3 & JANGT15 MoE Kernels (T >= 2!)
//     Zero CPU sync: packs slots sharing expert_id into <=4-slot buckets and
//     reads/decodes each expert weight matrix ONCE per bucket (up to 4x less
//     DRAM + unpack ALU on prefill chunks and speculative verification!).
// ============================================================================

struct MoEBucket {
    uint expert_id;
    uint count;
    uint slots[4];
    uint pad[2];
};

struct IndirectArgs {
    uint x;
    uint y;
    uint z;
};

// Grid: (1, 1, 1), TG: (256, 1, 1) — builds <=4-slot buckets for E <= 512 in ~3 us!
kernel void moe_build_buckets_m3(
    const device uint*   expert_ids [[buffer(0)]],
    device MoEBucket*    buckets    [[buffer(1)]],
    device IndirectArgs* indirect   [[buffer(2)]], // [0]=gu, [1]=dn
    constant uint&       M          [[buffer(3)]],
    constant uint&       E          [[buffer(4)]],
    constant uint&       grid_x_gu  [[buffer(5)]],
    constant uint&       grid_x_dn  [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup uint        b_off[512];
    threadgroup atomic_uint fill[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&fill[e],   0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < M; i += 256u) {
        uint e = expert_ids[i];
        if (e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = 0u;
        for (uint e = 0u; e < E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            b_off[e] = total;
            total += (c + 3u) >> 2;
        }
        indirect[0].x = grid_x_gu; indirect[0].y = total; indirect[0].z = 1u;
        indirect[1].x = grid_x_dn; indirect[1].y = total; indirect[1].z = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < M; i += 256u) {
        uint e = expert_ids[i];
        if (e >= E) continue;
        uint pos = atomic_fetch_add_explicit(&fill[e], 1u, memory_order_relaxed);
        uint b   = b_off[e] + (pos >> 2);
        uint k   = pos & 3u;
        buckets[b].slots[k] = i;
        if (k == 0u) {
            uint total_c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            buckets[b].expert_id = e;
            buckets[b].count = min(4u, total_c - (pos & ~3u));
        }
    }
}

// 32-slot bucket for M5 NAX Grouped MoE (136 bytes; builds <=32-slot buckets in ~3 us!)
struct MoEBucket32 {
    uint expert_id;
    uint count;
    uint slots[32];
};

kernel void moe_build_buckets32_m3(
    const device uint*    expert_ids [[buffer(0)]],
    device MoEBucket32*   buckets    [[buffer(1)]],
    device IndirectArgs*  indirect   [[buffer(2)]], // [0]=gu, [1]=dn
    constant uint&        M          [[buffer(3)]],
    constant uint&        E          [[buffer(4)]],
    constant uint&        grid_x_gu  [[buffer(5)]],
    constant uint&        grid_x_dn  [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup uint        b_off[512];
    threadgroup atomic_uint fill[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&fill[e],   0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < M; i += 256u) {
        uint e = expert_ids[i];
        if (e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = 0u;
        for (uint e = 0u; e < E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            b_off[e] = total;
            total += (c + 31u) >> 5;
        }
        indirect[0].x = grid_x_gu; indirect[0].y = total; indirect[0].z = 1u;
        indirect[1].x = grid_x_dn; indirect[1].y = total; indirect[1].z = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < M; i += 256u) {
        uint e = expert_ids[i];
        if (e >= E) continue;
        uint pos = atomic_fetch_add_explicit(&fill[e], 1u, memory_order_relaxed);
        uint b   = b_off[e] + (pos >> 5);
        uint k   = pos & 31u;
        buckets[b].slots[k] = i;
        if (k == 0u) {
            uint total_c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            buckets[b].expert_id = e;
            buckets[b].count = min(32u, total_c - (pos & ~31u));
        }
    }
}

// Grouped JANGH3 Gate+Up+ClampedSwiGLU (K <= 1536, reads each expert ONCE for up to 4 tokens!)
// Grid: indirect[0] = (ceil(I / 16), num_buckets, 1), TG: (128, 1, 1)
kernel void jangh3_grouped_gate_up_swiglu_m3(
    const device void*      x_ptr     [[buffer(0)]], // [T, K]
    const device uint*      gu_packed [[buffer(1)]], // [E, 2*I, K*3/32]
    const device half*      gu_scales [[buffer(2)]], // [E, 2*I]
    const device MoEBucket* buckets   [[buffer(3)]],
    device float*           h_out     [[buffer(4)]], // [T*top_k, I]
    constant JangH3MoEParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    MoEBucket bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    const uint n_blks = p.K >> 5;

    threadgroup half x_rot[4 * 1536];
    for (uint b = 0u; b < c; ++b) {
        uint tok = bk.slots[b] / p.top_k;
        uint dst_base = b * p.K;
        for (uint blk = sg; blk < n_blks; blk += 4u) {
            uint col = (blk << 5) + lane;
            float xv = read_x_elem(x_ptr, tok * p.K + col, p.x_is_bf16);
            x_rot[dst_base + col] = half(simd_h32(xv, lane));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw    = (sg << 1) | (lane >> 4);
    uint hlane = lane & 15u;
    uint row0  = tgid.x * 16u + hw * 2u;
    if (row0 >= p.I) return;

    const uint wpr = n_blks * 3u;
    const uint exp_row_stride = 2u * p.I;
    const device uint* exp_w = gu_packed + uint64_t(exp_id) * uint64_t(exp_row_stride) * uint64_t(wpr);
    const device half* exp_s = gu_scales + uint64_t(exp_id) * uint64_t(exp_row_stride);

    float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0};
    float g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
    bool has1 = (row0 + 1u) < p.I;

    for (uint blk = hlane; blk < n_blks; blk += 16u) {
        uint woff = blk * 3u;
        float wbuf[32];
        const device uint* gw0 = exp_w + uint64_t(row0) * wpr + woff;
        jangh3_unpack32(gw0[0], gw0[1], gw0[2], wbuf);
        for (uint b = 0u; b < c; ++b) g0[b] += dot32_reg_half(wbuf, x_rot + b * p.K + (blk << 5));
        const device uint* uw0 = exp_w + uint64_t(row0 + p.I) * wpr + woff;
        jangh3_unpack32(uw0[0], uw0[1], uw0[2], wbuf);
        for (uint b = 0u; b < c; ++b) u0[b] += dot32_reg_half(wbuf, x_rot + b * p.K + (blk << 5));
        if (has1) {
            const device uint* gw1 = exp_w + uint64_t(row0 + 1u) * wpr + woff;
            jangh3_unpack32(gw1[0], gw1[1], gw1[2], wbuf);
            for (uint b = 0u; b < c; ++b) g1[b] += dot32_reg_half(wbuf, x_rot + b * p.K + (blk << 5));
            const device uint* uw1 = exp_w + uint64_t(row0 + 1u + p.I) * wpr + woff;
            jangh3_unpack32(uw1[0], uw1[1], uw1[2], wbuf);
            for (uint b = 0u; b < c; ++b) u1[b] += dot32_reg_half(wbuf, x_rot + b * p.K + (blk << 5));
        }
    }

    float sc_g0 = float(exp_s[row0]), sc_u0 = float(exp_s[row0 + p.I]);
    float sc_g1 = has1 ? float(exp_s[row0 + 1u]) : 0.0f;
    float sc_u1 = has1 ? float(exp_s[row0 + 1u + p.I]) : 0.0f;
    for (uint b = 0u; b < c; ++b) {
        float gs0 = simd_sum16(g0[b]), us0 = simd_sum16(u0[b]);
        float gs1 = simd_sum16(g1[b]), us1 = simd_sum16(u1[b]);
        if (hlane == 0u) {
            uint slot = bk.slots[b];
            h_out[uint64_t(slot) * p.I + row0] = clamped_swiglu_f32(gs0 * sc_g0, us0 * sc_u0, p.swiglu_lim);
            if (has1) {
                h_out[uint64_t(slot) * p.I + row0 + 1u] = clamped_swiglu_f32(gs1 * sc_g1, us1 * sc_u1, p.swiglu_lim);
            }
        }
    }
}

// Grouped JANGH3 Down Projection (I <= 1536, reads each expert ONCE for up to 4 slots!)
// Grid: indirect[1] = (ceil(K / 16), num_buckets, 1), TG: (128, 1, 1)
kernel void jangh3_grouped_down_m3(
    const device float*     h_in      [[buffer(0)]], // [T*top_k, I]
    const device uint*      dn_packed [[buffer(1)]], // [E, K, I*3/32]
    const device half*      dn_scales [[buffer(2)]], // [E, K]
    const device MoEBucket* buckets   [[buffer(3)]],
    device float*           y_slots   [[buffer(4)]], // [T*top_k, K]
    constant JangH3MoEParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    MoEBucket bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    const uint n_blks = p.I >> 5;

    threadgroup half h_rot[4 * 1536];
    for (uint b = 0u; b < c; ++b) {
        const device float* hs = h_in + uint64_t(bk.slots[b]) * p.I;
        uint dst_base = b * p.I;
        for (uint blk = sg; blk < n_blks; blk += 4u) {
            uint col = (blk << 5) + lane;
            h_rot[dst_base + col] = half(simd_h32(hs[col], lane));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw    = (sg << 1) | (lane >> 4);
    uint hlane = lane & 15u;
    uint row0  = tgid.x * 16u + hw * 2u;
    if (row0 >= p.K) return;

    const uint wpr = n_blks * 3u;
    const device uint* exp_w = dn_packed + uint64_t(exp_id) * uint64_t(p.K) * uint64_t(wpr);
    const device half* exp_s = dn_scales + uint64_t(exp_id) * uint64_t(p.K);

    float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0};
    bool has1 = (row0 + 1u) < p.K;

    for (uint blk = hlane; blk < n_blks; blk += 16u) {
        uint woff = blk * 3u;
        float wbuf[32];
        const device uint* dw0 = exp_w + uint64_t(row0) * wpr + woff;
        jangh3_unpack32(dw0[0], dw0[1], dw0[2], wbuf);
        for (uint b = 0u; b < c; ++b) d0[b] += dot32_reg_half(wbuf, h_rot + b * p.I + (blk << 5));
        if (has1) {
            const device uint* dw1 = exp_w + uint64_t(row0 + 1u) * wpr + woff;
            jangh3_unpack32(dw1[0], dw1[1], dw1[2], wbuf);
            for (uint b = 0u; b < c; ++b) d1[b] += dot32_reg_half(wbuf, h_rot + b * p.I + (blk << 5));
        }
    }

    float sc0 = float(exp_s[row0]);
    float sc1 = has1 ? float(exp_s[row0 + 1u]) : 0.0f;
    for (uint b = 0u; b < c; ++b) {
        float s0 = simd_sum16(d0[b]);
        float s1 = simd_sum16(d1[b]);
        if (hlane == 0u) {
            uint slot = bk.slots[b];
            y_slots[uint64_t(slot) * p.K + row0] = s0 * sc0;
            if (has1) y_slots[uint64_t(slot) * p.K + row0 + 1u] = s1 * sc1;
        }
    }
}

// Grouped JANGT15 Gate+Up+SwiGLU: decodes 1.5-bit trellis weights ONCE per <=4-slot bucket!
// Grid: indirect[0] = (ceil(N / 4), num_buckets, 1), TG: (64, 1, 1) -> 2 SGs x 2 rows/SG = 4 rows/TG.
kernel void jangt_grouped_gate_up_swiglu_m3(
    const device float*     xr_g   [[buffer(0)]],
    const device float*     xr_u   [[buffer(1)]],
    const device void*      x_raw  [[buffer(2)]],
    const device uint*      g_pack [[buffer(3)]],
    const device float*     g_sc   [[buffer(4)]],
    const device int*       g_ocol [[buffer(5)]],
    const device half*      g_wout [[buffer(6)]],
    const device uint*      u_pack [[buffer(7)]],
    const device float*     u_sc   [[buffer(8)]],
    const device int*       u_ocol [[buffer(9)]],
    const device half*      u_wout [[buffer(10)]],
    const device MoEBucket* buckets[[buffer(11)]],
    device float*           h_out  [[buffer(12)]],
    constant JangTProjParams& pg   [[buffer(13)]],
    constant JangTProjParams& pu   [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    MoEBucket bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint row0 = (tgid.x * 2u + sg) * 2u;
    if (row0 >= pg.N) return;
    bool has1 = (row0 + 1u) < pg.N;

    const device uint*  gw = g_pack + uint64_t(exp_id) * uint64_t(pg.N) * uint64_t(pg.words_per_row);
    const device float* gs = g_sc   + uint64_t(exp_id) * uint64_t(pg.N);
    const device uint*  uw = u_pack + uint64_t(exp_id) * uint64_t(pu.N) * uint64_t(pu.words_per_row);
    const device float* us = u_sc   + uint64_t(exp_id) * uint64_t(pu.N);

    float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
    float ua0[4] = {0,0,0,0}, ua1[4] = {0,0,0,0};
    const uint n_blk16 = pg.K >> 4;
    const uint pl_g = (pg.k_mode == 0u) ? 16u : ((pg.k_mode == 1u) ? 24u : 32u);
    const uint pl_u = (pu.k_mode == 0u) ? 16u : ((pu.k_mode == 1u) ? 24u : 32u);

    const device uint* gr0 = gw + uint64_t(row0) * pg.words_per_row;
    const device uint* ur0 = uw + uint64_t(row0) * pu.words_per_row;
    const device uint* gr1 = has1 ? (gw + uint64_t(row0 + 1u) * pg.words_per_row) : gr0;
    const device uint* ur1 = has1 ? (uw + uint64_t(row0 + 1u) * pu.words_per_row) : ur0;

    for (uint blk = lane; blk < n_blk16; blk += 32u) {
        uint xbase = blk << 4;
        uint bg0 = blk * pl_g; uint wg_i = bg0 >> 5, wg_o = bg0 & 31u;
        uint bu0 = blk * pl_u; uint wu_i = bu0 >> 5, wu_o = bu0 & 31u;

        uint64_t gb0 = ((uint64_t(gr0[wg_i + 1u]) << 32) | uint64_t(gr0[wg_i])) >> wg_o;
        uint64_t ub0 = ((uint64_t(ur0[wu_i + 1u]) << 32) | uint64_t(ur0[wu_i])) >> wu_o;
        uint64_t gb1 = has1 ? (((uint64_t(gr1[wg_i + 1u]) << 32) | uint64_t(gr1[wg_i])) >> wg_o) : 0ull;
        uint64_t ub1 = has1 ? (((uint64_t(ur1[wu_i + 1u]) << 32) | uint64_t(ur1[wu_i])) >> wu_o) : 0ull;

        float2 dg0[8], du0[8], dg1[8], du1[8];
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) {
            uint shg = (pg.k_mode == 0u) ? 2u : ((pg.k_mode == 1u) ? ((q & 1u) ? 4u : 2u) : 4u);
            uint shu = (pu.k_mode == 0u) ? 2u : ((pu.k_mode == 1u) ? ((q & 1u) ? 4u : 2u) : 4u);
            dg0[q] = jangt_decode_pair(uint(gb0) & 0xFFFu, pg.mult, pg.mu0, pg.mu1, pg.isd0, pg.isd1); gb0 >>= shg;
            du0[q] = jangt_decode_pair(uint(ub0) & 0xFFFu, pu.mult, pu.mu0, pu.mu1, pu.isd0, pu.isd1); ub0 >>= shu;
            if (has1) {
                dg1[q] = jangt_decode_pair(uint(gb1) & 0xFFFu, pg.mult, pg.mu0, pg.mu1, pg.isd0, pg.isd1); gb1 >>= shg;
                du1[q] = jangt_decode_pair(uint(ub1) & 0xFFFu, pu.mult, pu.mu0, pu.mu1, pu.isd0, pu.isd1); ub1 >>= shu;
            }
        }

        for (uint b = 0u; b < c; ++b) {
            uint m = bk.slots[b];
            const device float4* xrg4 = (const device float4*)(xr_g + uint64_t(m) * pg.K + xbase);
            const device float4* xru4 = (const device float4*)(xr_u + uint64_t(m) * pu.K + xbase);
            float4 xg0 = xrg4[0], xg1 = xrg4[1], xg2 = xrg4[2], xg3 = xrg4[3];
            float4 xu0 = xru4[0], xu1 = xru4[1], xu2 = xru4[2], xu3 = xru4[3];
            float xga[16] = {xg0.x, xg0.y, xg0.z, xg0.w, xg1.x, xg1.y, xg1.z, xg1.w,
                             xg2.x, xg2.y, xg2.z, xg2.w, xg3.x, xg3.y, xg3.z, xg3.w};
            float xua[16] = {xu0.x, xu0.y, xu0.z, xu0.w, xu1.x, xu1.y, xu1.z, xu1.w,
                             xu2.x, xu2.y, xu2.z, xu2.w, xu3.x, xu3.y, xu3.z, xu3.w};
            float s_g0 = ga0[b], s_u0 = ua0[b], s_g1 = ga1[b], s_u1 = ua1[b];
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 8u; ++q) {
                float gx0 = xga[q * 2u], gx1 = xga[q * 2u + 1u];
                float ux0 = xua[q * 2u], ux1 = xua[q * 2u + 1u];
                s_g0 = fma(dg0[q].x, gx0, fma(dg0[q].y, gx1, s_g0));
                s_u0 = fma(du0[q].x, ux0, fma(du0[q].y, ux1, s_u0));
                if (has1) {
                    s_g1 = fma(dg1[q].x, gx0, fma(dg1[q].y, gx1, s_g1));
                    s_u1 = fma(du1[q].x, ux0, fma(du1[q].y, ux1, s_u1));
                }
            }
            ga0[b] = s_g0; ua0[b] = s_u0; ga1[b] = s_g1; ua1[b] = s_u1;
        }
    }

    for (uint b = 0u; b < c; ++b) {
        uint m = bk.slots[b];
        uint tok = m / pg.top_k;
        float gsum0 = simd_sum(ga0[b]), usum0 = simd_sum(ua0[b]);
        float gsum1 = simd_sum(ga1[b]), usum1 = simd_sum(ua1[b]);
        if (lane == 0u) {
            for (uint r = 0u; r < (has1 ? 2u : 1u); ++r) {
                uint row = row0 + r;
                float gv = (r == 0u ? gsum0 : gsum1) * float(gs[row]);
                float uv = (r == 0u ? usum0 : usum1) * float(us[row]);
                if (pg.n_out > 0u) {
                    const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
                    const device half* wo = g_wout + (uint64_t(exp_id) * uint64_t(pg.N) + uint64_t(row)) * uint64_t(pg.n_out);
                    for (uint j = 0u; j < pg.n_out; ++j) {
                        int col = oc[j];
                        if (col >= 0) gv = fma(read_x_elem(x_raw, tok * pg.K + uint(col), pg.x_is_bf16), float(wo[j]), gv);
                    }
                }
                if (pu.n_out > 0u) {
                    const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
                    const device half* wo = u_wout + (uint64_t(exp_id) * uint64_t(pu.N) + uint64_t(row)) * uint64_t(pu.n_out);
                    for (uint j = 0u; j < pu.n_out; ++j) {
                        int col = oc[j];
                        if (col >= 0) uv = fma(read_x_elem(x_raw, tok * pu.K + uint(col), pu.x_is_bf16), float(wo[j]), uv);
                    }
                }
                if (pg.swiglu_lim > 0.0f) {
                    float sgv = min(silu_f32(gv), pg.swiglu_lim);
                    uv = clamp(uv, -pg.swiglu_lim, pg.swiglu_lim);
                    h_out[uint64_t(m) * pg.N + row] = sgv * uv;
                } else {
                    h_out[uint64_t(m) * pg.N + row] = silu_f32(gv) * uv;
                }
            }
        }
    }
}

// Grouped JANGT15 Down Projection: decodes 1.5-bit trellis weights ONCE per <=4-slot bucket -> d_buf[M, N]!
// Grid: indirect[1] = (ceil(N / 4), num_buckets, 1), TG: (64, 1, 1)
kernel void jangt_grouped_down_m3(
    const device float*     xr_in  [[buffer(0)]],
    const device float*     x_raw  [[buffer(1)]],
    const device uint*      packed [[buffer(2)]],
    const device float*     scales [[buffer(3)]],
    const device int*       ocol   [[buffer(4)]],
    const device half*      wout   [[buffer(5)]],
    const device MoEBucket* buckets[[buffer(6)]],
    device float*           d_out  [[buffer(7)]], // [M, N]
    constant JangTProjParams& p    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    MoEBucket bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint row0 = (tgid.x * 2u + sg) * 2u;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1u) < p.N;

    const device uint*  exp_w = packed + uint64_t(exp_id) * uint64_t(p.N) * uint64_t(p.words_per_row);
    const device float* exp_s = scales + uint64_t(exp_id) * uint64_t(p.N);
    const device uint*  wr0 = exp_w + uint64_t(row0) * p.words_per_row;
    const device uint*  wr1 = has1 ? (exp_w + uint64_t(row0 + 1u) * p.words_per_row) : wr0;

    float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
    const uint n_blk16 = p.K >> 4;
    const uint pl = (p.k_mode == 0u) ? 16u : ((p.k_mode == 1u) ? 24u : 32u);

    for (uint blk = lane; blk < n_blk16; blk += 32u) {
        uint xbase = blk << 4;
        uint b0 = blk * pl; uint wi = b0 >> 5, wo = b0 & 31u;
        uint64_t bits0 = ((uint64_t(wr0[wi + 1u]) << 32) | uint64_t(wr0[wi])) >> wo;
        uint64_t bits1 = has1 ? (((uint64_t(wr1[wi + 1u]) << 32) | uint64_t(wr1[wi])) >> wo) : 0ull;

        float2 dv0[8], dv1[8];
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) {
            uint sh = (p.k_mode == 0u) ? 2u : ((p.k_mode == 1u) ? ((q & 1u) ? 4u : 2u) : 4u);
            dv0[q] = jangt_decode_pair(uint(bits0) & 0xFFFu, p.mult, p.mu0, p.mu1, p.isd0, p.isd1); bits0 >>= sh;
            if (has1) {
                dv1[q] = jangt_decode_pair(uint(bits1) & 0xFFFu, p.mult, p.mu0, p.mu1, p.isd0, p.isd1); bits1 >>= sh;
            }
        }

        for (uint b = 0u; b < c; ++b) {
            uint m = bk.slots[b];
            const device float4* xr4 = (const device float4*)(xr_in + uint64_t(m) * p.K + xbase);
            float4 x0 = xr4[0], x1 = xr4[1], x2 = xr4[2], x3 = xr4[3];
            float xa[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                            x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
            float s0 = a0[b], s1 = a1[b];
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 8u; ++q) {
                float v0 = xa[q * 2u], v1 = xa[q * 2u + 1u];
                s0 = fma(dv0[q].x, v0, fma(dv0[q].y, v1, s0));
                if (has1) s1 = fma(dv1[q].x, v0, fma(dv1[q].y, v1, s1));
            }
            a0[b] = s0; a1[b] = s1;
        }
    }

    for (uint b = 0u; b < c; ++b) {
        uint m = bk.slots[b];
        float s0 = simd_sum(a0[b]);
        float s1 = simd_sum(a1[b]);
        if (lane == 0u) {
            for (uint r = 0u; r < (has1 ? 2u : 1u); ++r) {
                uint row = row0 + r;
                float val = (r == 0u ? s0 : s1) * exp_s[row];
                if (p.n_out > 0u) {
                    const device int* oc = ocol + uint64_t(exp_id) * uint64_t(p.n_out);
                    const device half* wo = wout + (uint64_t(exp_id) * uint64_t(p.N) + uint64_t(row)) * uint64_t(p.n_out);
                    for (uint j = 0u; j < p.n_out; ++j) {
                        int col = oc[j];
                        if (col >= 0) val = fma(x_raw[uint64_t(m) * p.K + uint(col)], float(wo[j]), val);
                    }
                }
                d_out[uint64_t(m) * p.N + row] = val;
            }
        }
    }
}

// ============================================================================
// 5. Core Normalization, Elementwise, Embedding & Weighted Reduction Kernels
// ============================================================================

kernel void rms_norm_f32_bf16(
    const device void*   x_ptr [[buffer(0)]],
    const device ushort* w_ptr [[buffer(1)]], // BF16 weight
    device void*         y_ptr [[buffer(2)]],
    constant uint&       T     [[buffer(3)]],
    constant uint&       D     [[buffer(4)]],
    constant float&      eps   [[buffer(5)]],
    constant uint&       x_dt  [[buffer(6)]],
    constant uint&       y_dt  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    if (tgid >= T) return;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = read_x_elem(x_ptr, tgid * D + i, x_dt);
        ss = fma(v, v, ss);
    }
    threadgroup float sm[8];
    float sg_s = simd_sum(ss);
    if ((tid & 31u) == 0u) sm[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (tid < 8u) total = sm[tid];
    total = simd_sum(total);
    if (tid == 0u) sm[0] = rsqrt(total / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];

    for (uint i = tid; i < D; i += 256u) {
        float v = read_x_elem(x_ptr, tgid * D + i, x_dt) * inv * load_bf16(w_ptr[i]);
        write_y_elem(y_ptr, tgid * D + i, v, y_dt);
    }
}

kernel void embed_affine_lookup(
    const device int*    token_ids [[buffer(0)]],
    const device uint*   weight    [[buffer(1)]],
    const device ushort* scales    [[buffer(2)]],
    const device ushort* biases    [[buffer(3)]],
    device void*         out_ptr   [[buffer(4)]],
    constant uint&       T         [[buffer(5)]],
    constant uint&       D         [[buffer(6)]],
    constant uint&       group_sz  [[buffer(7)]],
    constant uint&       bits      [[buffer(8)]],
    constant uint&       sc_bf16   [[buffer(9)]],
    constant uint&       out_dt    [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint t = gid.y;
    if (t >= T || col >= D) return;
    uint row = uint(max(0, token_ids[t]));
    uint vpw = 32u / bits;
    uint wpr = D / vpw;
    uint gpr = D / group_sz;
    uint mask = (1u << bits) - 1u;
    uint pw = weight[row * wpr + (col / vpw)];
    uint q = (pw >> ((col % vpw) * bits)) & mask;
    uint gi = row * gpr + (col / group_sz);
    float sc = sc_bf16 ? load_bf16(scales[gi]) : float(as_type<half>(scales[gi]));
    float bi = sc_bf16 ? load_bf16(biases[gi]) : float(as_type<half>(biases[gi]));
    write_y_elem(out_ptr, t * D + col, float(q) * sc + bi, out_dt);
}

kernel void weighted_sum_topk(
    const device float* x_in   [[buffer(0)]], // [T, top_k, D]
    const device float* w_in   [[buffer(1)]], // [T, top_k]
    device void*        y_out  [[buffer(2)]], // [T, D]
    constant uint&      T      [[buffer(3)]],
    constant uint&      top_k  [[buffer(4)]],
    constant uint&      D      [[buffer(5)]],
    constant uint&      y_dt   [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint t = gid.y;
    if (t >= T || col >= D) return;
    float acc = 0.0f;
    for (uint s = 0u; s < top_k; ++s) {
        acc = fma(x_in[(t * top_k + s) * D + col], w_in[t * top_k + s], acc);
    }
    write_y_elem(y_out, t * D + col, acc, y_dt);
}

// MLX affine 4-bit routed experts. Each lane consumes one packed uint32:
// the least significant nibble is the first input channel. Eight words
// share an affine group. Accumulate directly in FP32 without a dense copy.
struct AffineMoEParams {
    uint top_k, K, I, fused_gu;
    float limit;
};

inline float affine_q4_word(uint w, float4 x0, float4 x1, float sum_x,
                            ushort scale, ushort bias) {
    const uint4 shifts = uint4(0u, 4u, 8u, 12u);
    float4 q0 = float4((uint4(w) >> shifts) & 15u);
    float4 q1 = float4((uint4(w >> 16u) >> shifts) & 15u);
    return fma(load_bf16(scale), dot(q0, x0) + dot(q1, x1), load_bf16(bias) * sum_x);
}

inline float affine_q4_u4_dot(uint4 w, const device float4* xp, ushort scale, ushort bias) {
    const uint4 sh = uint4(0u, 4u, 8u, 12u);
    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    float sx = dot((x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7), float4(1.0f));
    float d = dot(float4((uint4(w.x) >> sh) & 15u), x0) + dot(float4((uint4(w.x >> 16u) >> sh) & 15u), x1)
            + dot(float4((uint4(w.y) >> sh) & 15u), x2) + dot(float4((uint4(w.y >> 16u) >> sh) & 15u), x3)
            + dot(float4((uint4(w.z) >> sh) & 15u), x4) + dot(float4((uint4(w.z >> 16u) >> sh) & 15u), x5)
            + dot(float4((uint4(w.w) >> sh) & 15u), x6) + dot(float4((uint4(w.w >> 16u) >> sh) & 15u), x7);
    return fma(load_bf16(scale), d, load_bf16(bias) * sx);
}

inline float affine_q3_blk32_dot(uint w0, uint w1, uint w2, const device float4* xp, ushort scale, ushort bias) {
    float d = 0.0f, sx = 0.0f;
    float xv[32];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float4 f = xp[j];
        xv[j*4u+0u] = f.x; xv[j*4u+1u] = f.y; xv[j*4u+2u] = f.z; xv[j*4u+3u] = f.w;
        sx += f.x + f.y + f.z + f.w;
    }
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) d = fma(float((w0 >> (i * 3u)) & 7u), xv[i], d);
    d = fma(float(((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u), xv[10], d);
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) d = fma(float((w1 >> (1u + i * 3u)) & 7u), xv[11u + i], d);
    d = fma(float(((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u), xv[21], d);
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) d = fma(float((w2 >> (2u + i * 3u)) & 7u), xv[22u + i], d);
    return fma(load_bf16(scale), d, load_bf16(bias) * sx);
}

inline float affine_q2_u4_dot(uint4 w, const device float4* xp, ushort scale, ushort bias) {
    const uint4 sh = uint4(0u, 2u, 4u, 6u);
    uint ws[4] = {w.x, w.y, w.z, w.w};
    float d = 0.0f, sx = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint pw = ws[k];
        float4 a0 = xp[k*4u+0u], a1 = xp[k*4u+1u], a2 = xp[k*4u+2u], a3 = xp[k*4u+3u];
        sx += dot((a0 + a1) + (a2 + a3), float4(1.0f));
        d += dot(float4((uint4(pw)        >> sh) & 3u), a0)
           + dot(float4((uint4(pw >>  8u) >> sh) & 3u), a1)
           + dot(float4((uint4(pw >> 16u) >> sh) & 3u), a2)
           + dot(float4((uint4(pw >> 24u) >> sh) & 3u), a3);
    }
    return fma(load_bf16(scale), d, load_bf16(bias) * sx);
}

kernel void affine_q4_gate_up_m3(
    const device float4* x       [[buffer(0)]],
    const device uint* gw        [[buffer(1)]],
    const device ushort* gs      [[buffer(2)]],
    const device ushort* gb      [[buffer(3)]],
    const device uint* uw        [[buffer(4)]],
    const device ushort* us      [[buffer(5)]],
    const device ushort* ub      [[buffer(6)]],
    const device uint* ids       [[buffer(7)]],
    device float* h              [[buffer(8)]],
    constant AffineMoEParams& p  [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint row = group.x * 4u + simd;
    if (row >= p.I) return;
    const uint gate = ids[slot] * (p.fused_gu ? 2u : 1u) * p.I + row;
    const uint up = p.fused_gu ? gate + p.I : gate;
    const uint n_u4 = p.K >> 5u; // 32 weights (4 u32 words) per uint4
    const uint gpr  = p.K >> 6u;
    const uint x_base = (slot / p.top_k) * (p.K >> 2u);
    const device uint4* gw4 = (const device uint4*)gw + uint64_t(gate) * n_u4;
    const device uint4* uw4 = (const device uint4*)uw + uint64_t(up) * n_u4;
    const device ushort* gsr = gs + uint64_t(gate) * gpr;
    const device ushort* gbr = gb + uint64_t(gate) * gpr;
    const device ushort* usr = us + uint64_t(up) * gpr;
    const device ushort* ubr = ub + uint64_t(up) * gpr;
    float g = 0.0f, u = 0.0f;
    for (uint i = lane; i < n_u4; i += 32u) {
        const device float4* xp = x + x_base + i * 8u;
        uint gi = i >> 1u;
        g += affine_q4_u4_dot(gw4[i], xp, gsr[gi], gbr[gi]);
        u += affine_q4_u4_dot(uw4[i], xp, usr[gi], ubr[gi]);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0u) {
        float v = p.fused_gu ? clamped_swiglu_f32(g, u, p.limit)
                  : p.limit > 0.0f ? min(silu_f32(g), p.limit) * clamp(u, -p.limit, p.limit)
                  : silu_f32(g) * u;
        h[slot * p.I + row] = v;
    }
}

kernel void affine_q4_down_m3(
    const device float4* h      [[buffer(0)]],
    const device uint* w        [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    const device uint* ids      [[buffer(4)]],
    device float* y             [[buffer(5)]],
    constant AffineMoEParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint row = group.x * 4u + simd;
    if (row >= p.K) return;
    const uint n_u4 = p.I >> 5u;
    const uint gpr  = p.I >> 6u;
    const uint h_base = slot * (p.I >> 2u);
    const uint w_row = ids[slot] * p.K + row;
    const device uint4* w4 = (const device uint4*)w + uint64_t(w_row) * n_u4;
    const device ushort* sr = scales + uint64_t(w_row) * gpr;
    const device ushort* br = biases + uint64_t(w_row) * gpr;
    float out = 0.0f;
    for (uint i = lane; i < n_u4; i += 32u) {
        uint gi = i >> 1u;
        out += affine_q4_u4_dot(w4[i], h + h_base + i * 8u, sr[gi], br[gi]);
    }
    out = simd_sum(out);
    if (lane == 0u) y[slot * p.K + row] = out;
}

kernel void affine_q3_gate_up_m3(
    const device float4* x       [[buffer(0)]],
    const device uint* gw        [[buffer(1)]],
    const device ushort* gs      [[buffer(2)]],
    const device ushort* gb      [[buffer(3)]],
    const device uint* uw        [[buffer(4)]],
    const device ushort* us      [[buffer(5)]],
    const device ushort* ub      [[buffer(6)]],
    const device uint* ids       [[buffer(7)]],
    device float* h              [[buffer(8)]],
    constant AffineMoEParams& p  [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint row = group.x * 4u + simd;
    if (row >= p.I) return;
    const uint gate = ids[slot] * (p.fused_gu ? 2u : 1u) * p.I + row;
    const uint up = p.fused_gu ? gate + p.I : gate;
    const uint n_b32 = p.K >> 5u;
    const uint wpr   = n_b32 * 3u;
    const uint gpr   = p.K >> 6u;
    const uint x_base = (slot / p.top_k) * (p.K >> 2u);
    const device uint* gwr = gw + uint64_t(gate) * wpr;
    const device uint* uwr = uw + uint64_t(up) * wpr;
    const device ushort* gsr = gs + uint64_t(gate) * gpr;
    const device ushort* gbr = gb + uint64_t(gate) * gpr;
    const device ushort* usr = us + uint64_t(up) * gpr;
    const device ushort* ubr = ub + uint64_t(up) * gpr;
    float g = 0.0f, u = 0.0f;
    for (uint b = lane; b < n_b32; b += 32u) {
        const device float4* xp = x + x_base + b * 8u;
        uint gi = b >> 1u;
        uint wo = b * 3u;
        g += affine_q3_blk32_dot(gwr[wo], gwr[wo+1u], gwr[wo+2u], xp, gsr[gi], gbr[gi]);
        u += affine_q3_blk32_dot(uwr[wo], uwr[wo+1u], uwr[wo+2u], xp, usr[gi], ubr[gi]);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0u) {
        float v = p.fused_gu ? clamped_swiglu_f32(g, u, p.limit)
                  : p.limit > 0.0f ? min(silu_f32(g), p.limit) * clamp(u, -p.limit, p.limit)
                  : silu_f32(g) * u;
        h[slot * p.I + row] = v;
    }
}

kernel void affine_q3_down_m3(
    const device float4* h      [[buffer(0)]],
    const device uint* w        [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    const device uint* ids      [[buffer(4)]],
    device float* y             [[buffer(5)]],
    constant AffineMoEParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint row = group.x * 4u + simd;
    if (row >= p.K) return;
    const uint n_b32 = p.I >> 5u;
    const uint wpr   = n_b32 * 3u;
    const uint gpr   = p.I >> 6u;
    const uint h_base = slot * (p.I >> 2u);
    const uint w_row = ids[slot] * p.K + row;
    const device uint* wr = w + uint64_t(w_row) * wpr;
    const device ushort* sr = scales + uint64_t(w_row) * gpr;
    const device ushort* br = biases + uint64_t(w_row) * gpr;
    float out = 0.0f;
    for (uint b = lane; b < n_b32; b += 32u) {
        uint gi = b >> 1u;
        uint wo = b * 3u;
        out += affine_q3_blk32_dot(wr[wo], wr[wo+1u], wr[wo+2u], h + h_base + b * 8u, sr[gi], br[gi]);
    }
    out = simd_sum(out);
    if (lane == 0u) y[slot * p.K + row] = out;
}

kernel void affine_q2_gate_up_m3(
    const device float4* x       [[buffer(0)]],
    const device uint* gw        [[buffer(1)]],
    const device ushort* gs      [[buffer(2)]],
    const device ushort* gb      [[buffer(3)]],
    const device uint* uw        [[buffer(4)]],
    const device ushort* us      [[buffer(5)]],
    const device ushort* ub      [[buffer(6)]],
    const device uint* ids       [[buffer(7)]],
    device float* h              [[buffer(8)]],
    constant AffineMoEParams& p  [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint row = group.x * 4u + simd;
    if (row >= p.I) return;
    const uint gate = ids[slot] * (p.fused_gu ? 2u : 1u) * p.I + row;
    const uint up = p.fused_gu ? gate + p.I : gate;
    const uint gpr = p.K >> 6u; // 1 uint4 = 64 2-bit weights = 1 full group!
    const uint x_base = (slot / p.top_k) * (p.K >> 2u);
    const device uint4* gw4 = (const device uint4*)gw + uint64_t(gate) * gpr;
    const device uint4* uw4 = (const device uint4*)uw + uint64_t(up) * gpr;
    const device ushort* gsr = gs + uint64_t(gate) * gpr;
    const device ushort* gbr = gb + uint64_t(gate) * gpr;
    const device ushort* usr = us + uint64_t(up) * gpr;
    const device ushort* ubr = ub + uint64_t(up) * gpr;
    float g = 0.0f, u = 0.0f;
    for (uint i = lane; i < gpr; i += 32u) {
        const device float4* xp = x + x_base + i * 16u;
        g += affine_q2_u4_dot(gw4[i], xp, gsr[i], gbr[i]);
        u += affine_q2_u4_dot(uw4[i], xp, usr[i], ubr[i]);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0u) {
        float v = p.fused_gu ? clamped_swiglu_f32(g, u, p.limit)
                  : p.limit > 0.0f ? min(silu_f32(g), p.limit) * clamp(u, -p.limit, p.limit)
                  : silu_f32(g) * u;
        h[slot * p.I + row] = v;
    }
}

kernel void affine_q2_down_m3(
    const device float4* h      [[buffer(0)]],
    const device uint* w        [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    const device uint* ids      [[buffer(4)]],
    device float* y             [[buffer(5)]],
    constant AffineMoEParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint row = group.x * 4u + simd;
    if (row >= p.K) return;
    const uint gpr = p.I >> 6u;
    const uint h_base = slot * (p.I >> 2u);
    const uint w_row = ids[slot] * p.K + row;
    const device uint4* w4 = (const device uint4*)w + uint64_t(w_row) * gpr;
    const device ushort* sr = scales + uint64_t(w_row) * gpr;
    const device ushort* br = biases + uint64_t(w_row) * gpr;
    float out = 0.0f;
    for (uint i = lane; i < gpr; i += 32u) {
        out += affine_q2_u4_dot(w4[i], h + h_base + i * 16u, sr[i], br[i]);
    }
    out = simd_sum(out);
    if (lane == 0u) y[slot * p.K + row] = out;
}

// Pre-rotate [M, K] with H32 once per layer so NAX JANGH3 grouped kernels do zero redundant H32!
// Grid: (K / 32, M, 1), TG: (32, 1, 1)
kernel void jangh3_h32_rows_m3(
    const device float* x_in   [[buffer(0)]],
    device float*       x_out  [[buffer(1)]],
    constant uint&      K      [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint64_t idx = uint64_t(tgid.y) * uint64_t(K) + uint64_t(tgid.x) * 32u + lane;
    x_out[idx] = simd_h32(x_in[idx], lane);
}

// BF16 output variant: cuts H32 pre-rotated intermediate DRAM bandwidth in HALF for M5 NAX!
kernel void jangh3_h32_rows_bf16_m3(
    const device float* x_in   [[buffer(0)]],
    device ushort*      x_out  [[buffer(1)]],
    constant uint&      K      [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint64_t idx = uint64_t(tgid.y) * uint64_t(K) + uint64_t(tgid.x) * 32u + lane;
    float v = simd_h32(x_in[idx], lane);
    uint u = as_type<uint>(v);
    x_out[idx] = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// 16-slot MoE bucket builder for BM=16 M5 NAX Grouped MoE!
struct MoEBucket16 {
    uint expert_id;
    uint count;
    uint slots[16];
};

kernel void moe_build_buckets16_m3(
    const device uint*   expert_ids [[buffer(0)]],
    device MoEBucket16*  buckets    [[buffer(1)]],
    device uint*         indirect   [[buffer(2)]],
    constant uint&       M          [[buffer(3)]],
    constant uint&       E          [[buffer(4)]],
    constant uint&       gx_gu      [[buffer(5)]],
    constant uint&       gx_dn      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    // One 256-thread group. Preserve each route's original slot; the scatter
    // order within an expert is immaterial because results use that slot ID.
    threadgroup atomic_uint hist[512];
    threadgroup uint offsets[512];
    threadgroup uint scan[256];
    const uint a = 2u * tid, b = a + 1u;
    atomic_store_explicit(&hist[a], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = tid; m < M; m += 256u) {
        uint e = expert_ids[m];
        if (e < E) atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ca = atomic_load_explicit(&hist[a], memory_order_relaxed);
    const uint cb = atomic_load_explicit(&hist[b], memory_order_relaxed);
    const uint na = (ca + 15u) >> 4u;
    uint sum = na + ((cb + 15u) >> 4u);
    scan[tid] = sum;
    for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= stride) sum += scan[tid - stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] = sum;
    }
    const uint ob = sum - ((cb + 15u) >> 4u);
    offsets[a] = ob - na; offsets[b] = ob;
    atomic_store_explicit(&hist[a], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    if (tid == 255u) {
        indirect[0] = gx_gu; indirect[1] = sum; indirect[2] = 1u;
        indirect[3] = gx_dn; indirect[4] = sum; indirect[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = tid; m < M; m += 256u) {
        const uint e = expert_ids[m];
        if (e >= E) continue;
        const uint pos = atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
        const uint idx = offsets[e] + (pos >> 4u);
        buckets[idx].slots[pos & 15u] = m;
        if ((pos & 15u) == 0u) buckets[idx].expert_id = e;
    }
    // Each expert owns its header counts, no device read-modify-write.
    for (uint pos = 0; pos < ca; pos += 16u)
        buckets[ob - na + (pos >> 4u)].count = min(16u, ca - pos);
    for (uint pos = 0; pos < cb; pos += 16u)
        buckets[ob + (pos >> 4u)].count = min(16u, cb - pos);
}

// 64-slot MoE bucket builder for BM=64 M5 NAX Grouped MoE (2x less expert weight reads & dequant at T>=256!)
struct MoEBucket64 {
    uint expert_id;
    uint count;
    uint slots[64];
};

kernel void moe_build_buckets64_m3(
    const device uint*  expert_ids [[buffer(0)]],
    device MoEBucket64* buckets    [[buffer(1)]],
    device uint*        indirect   [[buffer(2)]],
    constant uint&      M          [[buffer(3)]],
    constant uint&      E          [[buffer(4)]],
    constant uint&      gx_gu      [[buffer(5)]],
    constant uint&      gx_dn      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[512];
    threadgroup uint offsets[512];
    threadgroup uint scan[256];
    const uint a = 2u * tid, b = a + 1u;
    atomic_store_explicit(&hist[a], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = tid; m < M; m += 256u) {
        uint e = expert_ids[m];
        if (e < E) atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ca = atomic_load_explicit(&hist[a], memory_order_relaxed);
    const uint cb = atomic_load_explicit(&hist[b], memory_order_relaxed);
    const uint na = (ca + 63u) >> 6u;
    uint sum = na + ((cb + 63u) >> 6u);
    scan[tid] = sum;
    for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= stride) sum += scan[tid - stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] = sum;
    }
    const uint ob = sum - ((cb + 63u) >> 6u);
    offsets[a] = ob - na; offsets[b] = ob;
    atomic_store_explicit(&hist[a], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    if (tid == 255u) {
        indirect[0] = gx_gu; indirect[1] = sum; indirect[2] = 1u;
        indirect[3] = gx_dn; indirect[4] = sum; indirect[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = tid; m < M; m += 256u) {
        const uint e = expert_ids[m];
        if (e >= E) continue;
        const uint pos = atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
        const uint idx = offsets[e] + (pos >> 6u);
        buckets[idx].slots[pos & 63u] = m;
        if ((pos & 63u) == 0u) buckets[idx].expert_id = e;
    }
    for (uint pos = 0; pos < ca; pos += 64u)
        buckets[ob - na + (pos >> 6u)].count = min(64u, ca - pos);
    for (uint pos = 0; pos < cb; pos += 64u)
        buckets[ob + (pos >> 6u)].count = min(64u, cb - pos);
}

// Portable Metal 3.2 Grouped MLX Affine Q4 MoE (<=4 slots per bucket -> 4x less weight bandwidth!)
// Grid: indirect[0] = (ceil(I / 4), num_buckets, 1), TG: (128, 1, 1)
kernel void affine_q4_grouped_gu_m3(
    const device float4*    x       [[buffer(0)]],
    const device uint*      gw      [[buffer(1)]],
    const device ushort*    gs      [[buffer(2)]],
    const device ushort*    gb      [[buffer(3)]],
    const device uint*      uw      [[buffer(4)]],
    const device ushort*    us      [[buffer(5)]],
    const device ushort*    ub      [[buffer(6)]],
    const device MoEBucket* buckets [[buffer(7)]],
    device float*           h       [[buffer(8)]],
    constant AffineMoEParams& p     [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint  simd  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    MoEBucket bk = buckets[group.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    const uint row = group.x * 4u + simd;
    if (row >= p.I) return;
    const uint gate = exp_id * (p.fused_gu ? 2u : 1u) * p.I + row;
    const uint up   = p.fused_gu ? (gate + p.I) : gate;
    const uint words = p.K >> 3;
    float g[4] = {0,0,0,0}, u[4] = {0,0,0,0};
    for (uint i = lane; i < words; i += 32u) {
        uint gi = gate * words + i, ui = up * words + i;
        uint gword = gw[gi], uword = uw[ui];
        ushort gsc = gs[gi >> 3u], gbi = gb[gi >> 3u];
        ushort usc = us[ui >> 3u], ubi = ub[ui >> 3u];
        for (uint b = 0u; b < c; ++b) {
            uint xb = (bk.slots[b] / p.top_k) * (p.K >> 2);
            float4 a0 = x[xb + i * 2u], a1 = x[xb + i * 2u + 1u];
            float sx = dot(a0 + a1, float4(1.0f));
            g[b] += affine_q4_word(gword, a0, a1, sx, gsc, gbi);
            u[b] += affine_q4_word(uword, a0, a1, sx, usc, ubi);
        }
    }
    for (uint b = 0u; b < c; ++b) {
        float gv = simd_sum(g[b]);
        float uv = simd_sum(u[b]);
        if (lane == 0u) {
            float v = p.fused_gu ? clamped_swiglu_f32(gv, uv, p.limit)
                      : p.limit > 0.0f ? min(silu_f32(gv), p.limit) * clamp(uv, -p.limit, p.limit)
                      : silu_f32(gv) * uv;
            h[uint64_t(bk.slots[b]) * p.I + row] = v;
        }
    }
}

kernel void affine_q4_grouped_dn_m3(
    const device float4*    h       [[buffer(0)]],
    const device uint*      w       [[buffer(1)]],
    const device ushort*    scales  [[buffer(2)]],
    const device ushort*    biases  [[buffer(3)]],
    const device MoEBucket* buckets [[buffer(4)]],
    device float*           y       [[buffer(5)]],
    constant AffineMoEParams& p     [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint  simd  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    MoEBucket bk = buckets[group.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    const uint row = group.x * 4u + simd;
    if (row >= p.K) return;
    const uint words = p.I >> 3;
    const uint w_base = (exp_id * p.K + row) * words;
    float acc[4] = {0,0,0,0};
    for (uint i = lane; i < words; i += 32u) {
        uint wi = w_base + i;
        uint word = w[wi];
        ushort sc = scales[wi >> 3u], bi = biases[wi >> 3u];
        for (uint b = 0u; b < c; ++b) {
            uint hb = bk.slots[b] * (p.I >> 2);
            float4 a0 = h[hb + i * 2u], a1 = h[hb + i * 2u + 1u];
            acc[b] += affine_q4_word(word, a0, a1, dot(a0 + a1, float4(1.0f)), sc, bi);
        }
    }
    for (uint b = 0u; b < c; ++b) {
        float v = simd_sum(acc[b]);
        if (lane == 0u) y[uint64_t(bk.slots[b]) * p.K + row] = v;
    }
}
