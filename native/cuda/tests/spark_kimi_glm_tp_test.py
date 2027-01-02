"""Host C++17 + CPU FP64 unit tests for Kimi-K3.1, GLM-5.4, and spark_frontier_common:
  1. 2x/3x/4x Sparks MXFP8 RoCE ReduceScatter/AllGather staging sizing (no /4 overflow!) + odd shapes (137, 317, 1025) vs FP64
  2. MLX .switch_mlp 3D MoE detection in Kimi-K3.1 & GLM-5.4 (plus stacked 3D BF16 loader)
  3. 5/6/8-bit JANGH2 support in spark_frontier_common.cuh (load_moe3d_stacked_proj + TC LUT guard) vs FP64
  4. TP=3 EXL3 128-alignment for q_b_proj (H_loc * 192 % 128 == 0) in Kimi-K3.1
  5. GLM-5.4 DFlash2 universal 1x/2x/3x/4x sharding & clean replication fallback
"""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPARK = ROOT / "spark"
COMMON = ROOT.parent / "common"

k31_src = (SPARK / "spark_frontier_kimi31.cuh").read_text()
glm_src = (SPARK / "spark_frontier_glm54.cuh").read_text()
fc_src = (SPARK / "spark_frontier_common.cuh").read_text()
iq_src = (COMMON / "be_gguf_iq_grids.h").read_text()


def extract_block(src: str, start_marker: str, end_marker: str) -> str:
    i = src.index(start_marker)
    j = src.index(end_marker, i)
    return src[i:j]


def extract_func(src: str, sig_prefix: str) -> str:
    i = src.index(sig_prefix)
    # Find matching closing brace for the function body
    brace = src.index("{", i)
    depth = 0
    pos = brace
    while pos < len(src):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[i : pos + 1] + "\n"
        pos += 1
    raise RuntimeError(f"Unmatched braces for {sig_prefix}")


# Static structural checks directly on the owned headers
assert "k31_roce_shard_cap(kRoceRelayFreeChunk, tp_ws)" in k31_src, "Kimi31 missing dynamic roce_shard_cap!"
assert "if (tp_ws >= 2u)" in k31_src[k31_src.index("roce_shard_cap = k31_roce_shard_cap") - 80 : k31_src.index("roce_shard_cap = k31_roce_shard_cap")], "Kimi31 RoCE staging must allocate for tp_ws >= 2!"
assert "glm54_roce_shard_cap(kRoceRelayFreeChunk, tp_ws)" in glm_src, "GLM54 missing dynamic roce_shard_cap!"
assert "if (tp_ws >= 2u)" in glm_src[glm_src.index("roce_shard_cap = glm54_roce_shard_cap") - 80 : glm_src.index("roce_shard_cap = glm54_roce_shard_cap")], "GLM54 RoCE staging must allocate for tp_ws >= 2!"
assert "k31_resolve_moe_experts_prefix(ts, mp, ep_start)" in k31_src, "Kimi31 missing .switch_mlp resolver!"
assert "glm54_resolve_moe_experts_prefix(ts, mp, e0)" in glm_src, "GLM54 missing .switch_mlp resolver!"
assert "head_align = ((num_heads % 2u) == 0u) ? 2u : 1u" in k31_src, "Kimi31 missing align=2 head partition!"
assert "df2_replicated" in glm_src and "!df2_replicated && tp_ws > 1u" in glm_src, "GLM54 missing DFlash2 TP=3 split/replication!"
assert "(df2_q_heads % tp_ws) != 0u" not in glm_src, "GLM54 still has hard df2_q_heads % tp_ws reject!"
assert "(df2_kv_heads % tp_ws) != 0u" not in glm_src, "GLM54 still has hard df2_kv_heads % tp_ws reject!"
assert "(df2_inter_size % tp_ws) != 0u" not in glm_src, "GLM54 still has hard df2_inter_size % tp_ws reject!"
assert "jangh2_tc_safe" in fc_src and "bits != 5u && bits != 6u && bits != 8u" in fc_src, "spark_frontier_common missing 5/6/8-bit JANGH2!"

# Extract actual functions from headers to compile & execute against FP64 references
k31_helpers = (
    extract_func(k31_src, "static inline size_t k31_roce_shard_cap(")
    + extract_func(k31_src, "static inline std::string k31_resolve_moe_experts_prefix(")
    + extract_func(k31_src, "static inline bool k31_tp_partition(")
)
glm_helpers = (
    extract_func(glm_src, "static inline size_t glm54_roce_shard_cap(")
    + extract_func(glm_src, "static inline std::string glm54_resolve_moe_experts_prefix(")
    + extract_func(glm_src, "static inline bool glm54_tp_partition(")
)
cubic_fn = extract_func(iq_src, "static inline BE_HD void be_jangh_cubic_params(")

# Extract the JANGH2 block of load_moe3d_stacked_proj directly from spark_frontier_common.cuh
jh2_block = extract_block(
    fc_src,
    "    /* 2. JANGH2 (.tq2_packed U32 + .tq2_scales F16;",
    "    /* 3. JANG Affine (.weight U32 + .scales + .biases) */",
)
# Extract the Kimi31 and GLM54 MXFP8 RoCE bodies to run directly with bounds-checked staging buffers
k31_mxfp8_fn = extract_func(k31_src, "    bool k31_combine_rs4_mxfp8(")
glm_mxfp8_fn = extract_func(glm_src, "    bool glm54_reduce_scatter_bf16_fp8_ag(")

cpp = f"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define BE_HD
#define BE_OK 0
#define BE_ERR_INVALID_ARG -2

using __nv_bfloat16 = uint16_t;
using cudaStream_t = void*;
struct dim3 {{ unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){{}} }};
enum cudaMemcpyKind {{ cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 }};
static inline int cudaMalloc(void** p, size_t n) {{ *p = malloc(n ? n : 1); return *p ? 0 : 1; }}
static inline void cudaFree(void* p) {{ free(p); }}
static inline int cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {{ memcpy(d, s, n); return 0; }}

static inline uint16_t f32_to_bf16(float f) {{
    uint32_t u = 0; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}}
static inline float bf16_to_f32(uint16_t b) {{
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0; memcpy(&f, &u, 4);
    return f;
}}
static inline uint16_t host_f32_to_fp16_bits(float v) {{
    uint32_t u = 0; memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}}
static inline float fp16_bits_to_f32(uint16_t h) {{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = (exp == 0u) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f = 0; memcpy(&f, &u, 4);
    return f;
}}
static inline float host_elem_to_f32(const uint8_t* p, const std::string& dt, size_t idx) {{
    if (dt == "F32") {{ float v; memcpy(&v, p + idx * 4, 4); return v; }}
    if (dt == "F16") {{ uint16_t h; memcpy(&h, p + idx * 2, 2); return fp16_bits_to_f32(h); }}
    uint16_t b; memcpy(&b, p + idx * 2, 2); return bf16_to_f32(b);
}}

struct TensorEntry {{
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
}};

struct TensorStore {{
    std::unordered_map<std::string, TensorEntry> m;
    bool has(const std::string& k) const {{ return m.count(k) != 0; }}
    const TensorEntry* get(const std::string& k) const {{
        auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }}
    void read_named(const std::string& k, uint64_t off, void* dst, size_t len) const {{
        const auto& e = m.at(k);
        assert(off + len <= e.data.size());
        memcpy(dst, e.data.data() + off, len);
    }}
}};

namespace bloodengine::spark::moe3d {{
enum Moe3DKind : uint32_t {{ MOE3D_NONE = 0, MOE3D_JANGH2 = 2 }};
struct Moe3DProj {{
    Moe3DKind kind = MOE3D_NONE;
    uint32_t E=0, N=0, K=0, bits=0, gs=0, wpr=0, row_offset=0, stride_n=0;
    void* d_w = nullptr;
    void* d_s = nullptr;
}};
static inline bool moe3d_stream_is_capturing(cudaStream_t) {{ return false; }}
}}

{cubic_fn}
{k31_helpers}
{glm_helpers}

/* Host wrapper compiling the EXACT JANGH2 loader block from spark_frontier_common.cuh */
static bool load_jangh2_from_common(
    const TensorStore& ts, const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    bloodengine::spark::moe3d::Moe3DProj& out, uint64_t& tot_bytes)
{{
    out = {{}};
{jh2_block}
    return false;
}}

/* Bounds-checked OCP MXFP8 (E4M3 + UE8M0 group-32) multi-rank RoCE simulator */
struct MockRoce {{
    uint32_t ws = 1u;
    uint32_t rank = 0u;
    size_t loc_cap_elems = 0u;
    size_t full_cap_elems = 0u;
    const __nv_bfloat16* loc_base = nullptr;
    const __nv_bfloat16* full_base = nullptr;
    /* Simulated per-rank global input buffer [ws][total_count] for multi-rank exact check */
    std::vector<std::vector<float>> peer_inputs;
    size_t cur_global_off = 0u;
    uint64_t rs_calls = 0u, ag_calls = 0u, ar_calls = 0u;
}};

struct be_engine {{
    MockRoce* roce = nullptr;
    cudaStream_t stream = nullptr;
    uint64_t cur_launches = 0u;
}};

static inline bool frontier_pdl_enabled() {{ return true; }}
namespace bloodengine::spark::glm54_rt {{ static inline bool glm54_pdl_enabled() {{ return true; }} }}

static inline float q_e4m3_ue8m0(float v, float scale) {{
    if (scale <= 0.0f) return 0.0f;
    float x = v / scale;
    float ax = std::fabs(x);
    if (ax == 0.0f) return 0.0f;
    if (ax > 448.0f) x = (x > 0.0f) ? 448.0f : -448.0f;
    /* Simulate E4M3FN rounding (~3 mantissa bits) */
    int e = 0;
    float m = std::frexp(std::fabs(x), &e);
    float qm = std::round(m * 16.0f) / 16.0f;
    float q = std::ldexp(qm, e);
    return (x < 0.0f ? -q : q) * scale;
}}

static inline void mxfp8_roundtrip_blk32(const float* in32, float* out32) {{
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(in32[i]));
    if (amax == 0.0f) {{ for (int i = 0; i < 32; ++i) out32[i] = 0.0f; return; }}
    int e = 0;
    std::frexp(amax / 448.0f, &e);
    float sc = std::ldexp(1.0f, e);
    for (int i = 0; i < 32; ++i) out32[i] = q_e4m3_ue8m0(in32[i], sc);
}}

static inline void k_eng_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {{
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}}
static inline void k_eng_bf16_to_f32(const __nv_bfloat16* src, float* dst, size_t n) {{
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}}

namespace bloodengine::cuda_math {{
template <typename Fn, typename... Args>
static inline void be_launch_pdl(cudaStream_t, dim3, dim3, size_t, bool, Fn fn, Args... args) {{
    fn(args...);
}}
}}
using bloodengine::cuda_math::be_launch_pdl;

static inline bool check_roce_rc(be_engine*, int32_t rc, const char*) {{ return rc == BE_OK; }}

static inline int32_t be_roce_reduce_scatter_mxfp8(
    MockRoce* c, const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t ck, cudaStream_t)
{{
    if (!c || !d_in || !d_out) return BE_ERR_INVALID_ARG;
    if ((ck % (32ULL * c->ws)) != 0ULL) return BE_ERR_INVALID_ARG;
    const size_t sh = ck / c->ws;
    /* STRICT BOUNDS CHECK: catches the /4 overflow bug on TP=2 and TP=3 immediately! */
    assert(d_in == c->full_base && ck <= c->full_cap_elems);
    assert(d_out == c->loc_base && sh <= c->loc_cap_elems);
    const size_t shard_beg = c->cur_global_off + static_cast<size_t>(c->rank) * sh;
    for (size_t b = 0; b < sh; b += 32u) {{
        float sum32[32] = {{}};
        for (uint32_t r = 0; r < c->ws; ++r) {{
            float in32[32], q32[32];
            for (size_t j = 0; j < 32; ++j) {{
                const float v = (r == c->rank)
                    ? bf16_to_f32(d_in[static_cast<size_t>(c->rank) * sh + b + j])
                    : bf16_to_f32(f32_to_bf16(c->peer_inputs[r][shard_beg + b + j]));
                in32[j] = v;
            }}
            mxfp8_roundtrip_blk32(in32, q32);
            for (size_t j = 0; j < 32; ++j) sum32[j] += q32[j];
        }}
        for (size_t j = 0; j < 32; ++j) d_out[b + j] = f32_to_bf16(sum32[j]);
    }}
    ++c->rs_calls;
    return BE_OK;
}}

static inline int32_t mock_allgather_bf16(MockRoce* c, const __nv_bfloat16* d_loc, __nv_bfloat16* d_full, size_t sh) {{
    assert(d_loc == c->loc_base && sh <= c->loc_cap_elems);
    assert(d_full == c->full_base && sh * c->ws <= c->full_cap_elems);
    for (uint32_t r = 0; r < c->ws; ++r) {{
        const size_t shard_beg = c->cur_global_off + static_cast<size_t>(r) * sh;
        for (size_t b = 0; b < sh; b += 32u) {{
            float sum32[32] = {{}};
            for (uint32_t src_r = 0; src_r < c->ws; ++src_r) {{
                float in32[32], q32[32];
                for (size_t j = 0; j < 32; ++j) in32[j] = bf16_to_f32(f32_to_bf16(c->peer_inputs[src_r][shard_beg + b + j]));
                mxfp8_roundtrip_blk32(in32, q32);
                for (size_t j = 0; j < 32; ++j) sum32[j] += q32[j];
            }}
            for (size_t j = 0; j < 32; ++j) d_full[static_cast<size_t>(r) * sh + b + j] = f32_to_bf16(sum32[j]);
        }}
    }}
    c->cur_global_off += sh * c->ws;
    ++c->ag_calls;
    return BE_OK;
}}

static inline int32_t be_roce_allgather_bf16_relayfree_4(MockRoce* c, const __nv_bfloat16* l, __nv_bfloat16* f, size_t sh, cudaStream_t) {{
    assert(c->ws == 4u); return mock_allgather_bf16(c, l, f, sh);
}}
static inline int32_t be_roce_allgather_bf16_triangle_3(MockRoce* c, const __nv_bfloat16* l, __nv_bfloat16* f, size_t sh, cudaStream_t) {{
    assert(c->ws == 3u); return mock_allgather_bf16(c, l, f, sh);
}}
static inline int32_t be_roce_allgather_fp8(MockRoce* c, const __nv_bfloat16* l, __nv_bfloat16* f, size_t loc_bytes, cudaStream_t) {{
    assert(loc_bytes % sizeof(__nv_bfloat16) == 0u);
    return mock_allgather_bf16(c, l, f, loc_bytes / sizeof(__nv_bfloat16));
}}

static inline bool frontier_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char*) {{
    MockRoce* c = e->roce;
    for (size_t i = 0; i < count; ++i) {{
        double s = 0.0;
        for (uint32_t r = 0; r < c->ws; ++r) s += static_cast<double>(c->peer_inputs[r][c->cur_global_off + i]);
        d_buf[i] = static_cast<float>(s);
    }}
    c->cur_global_off += count;
    ++c->ar_calls;
    return true;
}}

struct K31RoceHarness {{
    static constexpr size_t kRoceRelayFreeChunk = 1048576ULL;
    uint32_t tp_ws = 1u;
    size_t roce_shard_cap = 0u;
    __nv_bfloat16* d_roce_ag_loc_bf16 = nullptr;
    __nv_bfloat16* d_roce_ag_full_bf16 = nullptr;
    bool k31_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {{
        return frontier_allreduce_f32(e, d_buf, count, tag);
    }}
{k31_mxfp8_fn}
}};

struct Glm54RoceHarness {{
    static constexpr size_t kRoceRelayFreeChunk = 1048576ULL;
    uint32_t tp_ws = 1u;
    size_t roce_shard_cap = 0u;
    __nv_bfloat16* d_roce_ag_loc_bf16 = nullptr;
    __nv_bfloat16* d_roce_ag_full_bf16 = nullptr;
{glm_mxfp8_fn}
}};

static void test_roce_mxfp8_all_tp() {{
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {{
        {{64u, 7168u}},
        {{137u, 137u}},
        {{137u, 7168u}},
        {{317u, 317u}},
        {{317u, 6144u}},
        {{1025u, 1025u}},
        {{1025u, 1152u}}, /* > kRoceRelayFreeChunk (1,180,800 > 1,048,576) -> exercises multi-chunk! */
    }};
    for (uint32_t ws : {{2u, 3u, 4u}}) {{
        const size_t cap_k31 = k31_roce_shard_cap(K31RoceHarness::kRoceRelayFreeChunk, ws);
        const size_t cap_glm = glm54_roce_shard_cap(Glm54RoceHarness::kRoceRelayFreeChunk, ws);
        assert(cap_k31 == cap_glm);
        assert(cap_k31 * ws >= K31RoceHarness::kRoceRelayFreeChunk);
        if (ws == 2u) assert(cap_k31 >= 524288u);
        if (ws == 3u) assert(cap_k31 >= 349526u);
        if (ws == 4u) assert(cap_k31 >= 262144u);

        std::vector<__nv_bfloat16> loc_buf(cap_k31 + 64u, 0xBEEFu);
        std::vector<__nv_bfloat16> full_buf(K31RoceHarness::kRoceRelayFreeChunk + 64u, 0xCAFEu);

        for (auto [M, H] : shapes) {{
            const size_t count = static_cast<size_t>(M) * H;
            std::vector<std::vector<float>> peers(ws, std::vector<float>(count));
            std::vector<double> ref_fp64(count, 0.0);
            for (uint32_t r = 0; r < ws; ++r) {{
                for (size_t i = 0; i < count; ++i) {{
                    const float v = std::sin(static_cast<double>(i * 7u + r * 31u) * 0.013) * 1.5 + 0.1 * (r + 1);
                    peers[r][i] = v;
                    ref_fp64[i] += static_cast<double>(v);
                }}
            }}
            for (int which = 0; which < 2; ++which) {{
                MockRoce mr{{}};
                mr.ws = ws; mr.rank = ws - 1u;
                mr.loc_cap_elems = cap_k31; mr.full_cap_elems = K31RoceHarness::kRoceRelayFreeChunk;
                mr.loc_base = loc_buf.data(); mr.full_base = full_buf.data();
                mr.peer_inputs = peers;
                be_engine eng{{&mr, nullptr, 0u}};
                std::vector<float> buf = peers[mr.rank];
                bool ok = false;
                if (which == 0) {{
                    K31RoceHarness h; h.tp_ws = ws; h.roce_shard_cap = cap_k31;
                    h.d_roce_ag_loc_bf16 = loc_buf.data(); h.d_roce_ag_full_bf16 = full_buf.data();
                    ok = h.k31_combine_rs4_mxfp8(&eng, buf.data(), count, M, "test_k31");
                }} else {{
                    Glm54RoceHarness h; h.tp_ws = ws; h.roce_shard_cap = cap_glm;
                    h.d_roce_ag_loc_bf16 = loc_buf.data(); h.d_roce_ag_full_bf16 = full_buf.data();
                    ok = h.glm54_reduce_scatter_bf16_fp8_ag(&eng, buf.data(), count, "test_glm");
                }}
                assert(ok);
                /* Verify redzones untouched (0 buffer overflow!) */
                for (size_t g = cap_k31; g < loc_buf.size(); ++g) assert(loc_buf[g] == 0xBEEFu);
                for (size_t g = K31RoceHarness::kRoceRelayFreeChunk; g < full_buf.size(); ++g) assert(full_buf[g] == 0xCAFEu);
                assert(mr.rs_calls >= 1u && mr.ag_calls == mr.rs_calls);
                assert(mr.cur_global_off == count);

                double max_abs = 0.0;
                for (size_t i = 0; i < count; ++i) {{
                    assert(std::isfinite(buf[i]));
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(buf[i]) - ref_fp64[i]));
                }}
                /* E4M3FN has ~6.25% max rel step; sum of ws<=4 values in [-1.9,1.9] has max_abs < 0.65 */
                assert(max_abs < 0.65);
            }}
        }}
    }}
    printf("PASS: RoCE MXFP8 TP=2,3,4 staging & odd-shapes (137, 317, 1025) vs FP64\\n");
}}

static void test_switch_mlp_detection() {{
    const std::string mp = "model.layers.3.mlp";
    {{
        TensorStore ts;
        ts.m[mp + ".experts.gate_proj.weight"] = TensorEntry{{"BF16", {{4, 16, 32}}, {{}}}};
        assert(k31_resolve_moe_experts_prefix(ts, mp, 0u) == mp + ".experts");
        assert(glm54_resolve_moe_experts_prefix(ts, mp, 0u) == mp + ".experts");
    }}
    for (const char* sfx : {{
            ".switch_mlp.gate_proj.weight",
            ".switch_mlp.gate_proj.tq2_packed",
            ".switch_mlp.gate_proj.jt_packed",
            ".switch_mlp.gate_proj.trellis",
            ".switch_mlp.gate_up_proj.weight",
            ".switch_mlp.w1.jt_packed",
            ".switch_mlp.0.gate_proj.weight"}}) {{
        TensorStore ts;
        ts.m[mp + sfx] = TensorEntry{{"U32", {{4, 16, 4}}, {{}}}};
        assert(k31_resolve_moe_experts_prefix(ts, mp, 0u) == mp + ".switch_mlp");
        assert(glm54_resolve_moe_experts_prefix(ts, mp, 0u) == mp + ".switch_mlp");
    }}
    printf("PASS: MLX .switch_mlp 3D MoE detection in Kimi-K3.1 & GLM-5.4\\n");
}}

static void test_jangh2_568_bit() {{
    for (uint32_t bits : {{2u, 3u, 4u, 5u, 6u, 8u}}) {{
        const uint32_t E = 3u, N = 137u, K = 320u; /* odd N=137, K multiple of 32 */
        const uint32_t full_w = (K * bits) / 32u;
        const uint32_t mask = (1u << bits) - 1u;
        const double center = 0.5 * static_cast<double>(mask);
        float alpha = 0.0f, beta = 0.0f;
        be_jangh_cubic_params(bits, &alpha, &beta);

        std::vector<uint32_t> packed(static_cast<size_t>(E) * N * full_w, 0u);
        std::vector<uint16_t> scales(static_cast<size_t>(E) * N, 0u);
        std::vector<double> ref_w(static_cast<size_t>(E) * N * K, 0.0);

        for (uint32_t e = 0; e < E; ++e) {{
            for (uint32_t r = 0; r < N; ++r) {{
                const float sc_f = 0.05f + 0.01f * static_cast<float>((e * 17u + r * 5u) % 23u);
                const uint16_t sc_h = host_f32_to_fp16_bits(sc_f);
                scales[static_cast<size_t>(e) * N + r] = sc_h;
                const double sc_d = static_cast<double>(fp16_bits_to_f32(sc_h));
                uint32_t* wr = packed.data() + (static_cast<size_t>(e) * N + r) * full_w;
                for (uint32_t c = 0; c < K; ++c) {{
                    const uint32_t q = (e * 131u + r * 37u + c * 17u + 3u) & mask;
                    const uint32_t bit = c * bits;
                    const uint32_t wi = bit >> 5u;
                    const uint32_t sh = bit & 31u;
                    wr[wi] |= (q << sh);
                    if (sh + bits > 32u) wr[wi + 1u] |= (q >> (32u - sh));
                    const double u = static_cast<double>(q) - center;
                    const double w_val = (bits == 2u)
                        ? ((((q ^ (q >> 1u)) & 1u) ? 0.45283125 : 1.51044375) * ((q & 2u) ? 1.0 : -1.0))
                        : (u * (static_cast<double>(alpha) + static_cast<double>(beta) * u * u));
                    ref_w[(static_cast<size_t>(e) * N + r) * K + c] = w_val * sc_d;
                }}
            }}
        }}

        TensorStore ts;
        TensorEntry tw{{"U32", {{E, N, full_w}}, std::vector<uint8_t>(packed.size() * 4u)}};
        memcpy(tw.data.data(), packed.data(), packed.size() * 4u);
        TensorEntry tsc{{"F16", {{E, N}}, std::vector<uint8_t>(scales.size() * 2u)}};
        memcpy(tsc.data.data(), scales.data(), scales.size() * 2u);
        ts.m["p.tq2_packed"] = std::move(tw);
        ts.m["p.tq2_scales"] = std::move(tsc);

        /* Test both full slice and TP-sliced (e_start=1, r_start=19, r_count=67, c_start=64, c_count=192) */
        for (int sliced = 0; sliced < 2; ++sliced) {{
            const uint32_t e0 = sliced ? 1u : 0u, ec = sliced ? 2u : E;
            const uint32_t r0 = sliced ? 19u : 0u, rc = sliced ? 67u : N;
            const uint32_t c0 = sliced ? 64u : 0u, cc = sliced ? 192u : K;
            bloodengine::spark::moe3d::Moe3DProj proj{{}};
            uint64_t tb = 0u;
            assert(load_jangh2_from_common(ts, "p", e0, ec, N, r0, rc, K, c0, cc, proj, tb));
            assert(proj.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
            assert(proj.bits == bits && proj.E == ec && proj.N == rc && proj.K == cc);
            assert(proj.wpr == (cc * bits) / 32u);

            const uint32_t* dw = static_cast<const uint32_t*>(proj.d_w);
            const uint16_t* ds = static_cast<const uint16_t*>(proj.d_s);
            double max_err = 0.0;
            for (uint32_t ei = 0; ei < ec; ++ei) {{
                for (uint32_t r = 0; r < rc; ++r) {{
                    const uint32_t* wr = dw + (static_cast<size_t>(ei) * rc + r) * proj.wpr;
                    const float sc = fp16_bits_to_f32(ds[static_cast<size_t>(ei) * rc + r]);
                    for (uint32_t c = 0; c < cc; ++c) {{
                        const uint32_t bit = c * bits;
                        const uint32_t wi = bit >> 5u;
                        const uint32_t sh = bit & 31u;
                        uint32_t q = wr[wi] >> sh;
                        if (sh + bits > 32u && wi + 1u < proj.wpr) q |= wr[wi + 1u] << (32u - sh);
                        q &= mask;
                        const float uf = static_cast<float>(q) - static_cast<float>(center);
                        const float wv = (bits == 2u)
                            ? ((((q ^ (q >> 1u)) & 1u) ? 0.45283125f : 1.51044375f) * ((q & 2u) ? 1.0f : -1.0f))
                            : (uf * std::fmaf(beta, uf * uf, alpha));
                        const double got = static_cast<double>(wv * sc);
                        const double exp = ref_w[(static_cast<size_t>(e0 + ei) * N + (r0 + r)) * K + (c0 + c)];
                        max_err = std::max(max_err, std::fabs(got - exp));
                    }}
                }}
            }}
            assert(max_err < 1e-6);
            cudaFree(proj.d_w); cudaFree(proj.d_s);
        }}
    }}
    /* Reject unsupported bit width 7 */
    {{
        TensorStore ts;
        ts.m["bad.tq2_packed"] = TensorEntry{{"U32", {{1, 8, 28}}, std::vector<uint8_t>(1 * 8 * 28 * 4, 0)}};
        ts.m["bad.tq2_scales"] = TensorEntry{{"F16", {{1, 8}}, std::vector<uint8_t>(1 * 8 * 2, 0)}};
        bloodengine::spark::moe3d::Moe3DProj proj{{}}; uint64_t tb = 0u;
        assert(!load_jangh2_from_common(ts, "bad", 0, 1, 8, 0, 8, 128, 0, 128, proj, tb));
    }}
    printf("PASS: 2/3/4/5/6/8-bit JANGH2 loader & FP64 dequant parity (full + sliced, odd N=137)\\n");
}}

static void test_kimi31_tp3_exl3_alignment() {{
    for (uint32_t nh : {{32u, 64u, 80u, 96u, 128u}}) {{
        for (uint32_t ws : {{1u, 2u, 3u, 4u}}) {{
            uint32_t total = 0u;
            uint32_t expected_start = 0u;
            const uint32_t align = ((nh % 2u) == 0u) ? 2u : 1u;
            for (uint32_t r = 0; r < ws; ++r) {{
                uint32_t hs = 0u, hc = 0u;
                assert(k31_tp_partition(nh, align, r, ws, hs, hc));
                assert(hs == expected_start);
                assert((hs % 2u) == 0u && (hc % 2u) == 0u);
                /* q_b_proj has 192 rows/head -> even head_start & H_loc guarantees 128-alignment for EXL3! */
                assert(((hs * 192u) % 128u) == 0u);
                assert(((hc * 192u) % 128u) == 0u);
                expected_start += hc;
                total += hc;
            }}
            assert(total == nh);
        }}
    }}
    printf("PASS: Kimi-K3.1 TP=1/2/3/4 align=2 head split (q_b_proj 128-aligned for EXL3)\\n");
}}

static void test_glm54_dflash2_tp1234() {{
    struct Df2Cfg {{ uint32_t qh, kvh, inter; bool expect_rep_tp3; bool expect_rep_tp4; }};
    const std::vector<Df2Cfg> cfgs = {{
        {{96u, 12u, 12288u, false, false}},
        {{96u, 12u, 14336u, false, false}},
        {{64u,  8u, 16384u, false, false}},
        {{32u,  4u, 14336u, false, false}},
        {{16u,  2u, 12288u, true,  true}}, /* kv_heads < tp_ws -> clean replicated fallback! */
    }};
    for (const auto& cfg : cfgs) {{
        const uint32_t gqa = cfg.qh / cfg.kvh;
        for (uint32_t ws : {{1u, 2u, 3u, 4u}}) {{
            uint32_t sum_q = 0u, sum_kv = 0u, sum_i = 0u;
            uint32_t prev_q = 0u, prev_kv = 0u, prev_i = 0u;
            bool any_rep = false;
            for (uint32_t r = 0; r < ws; ++r) {{
                uint32_t kv0 = 0u, kvc = cfg.kvh;
                uint32_t i0 = 0u, ic = cfg.inter;
                const bool kv_ok = (ws == 1u) || glm54_tp_partition(cfg.kvh, 1u, r, ws, kv0, kvc);
                const bool i_ok  = (ws == 1u) ||
                    glm54_tp_partition(cfg.inter, 128u, r, ws, i0, ic) ||
                    glm54_tp_partition(cfg.inter,  32u, r, ws, i0, ic) ||
                    glm54_tp_partition(cfg.inter,   1u, r, ws, i0, ic);
                bool rep = false;
                uint32_t q0 = 0u, qc = cfg.qh;
                if (ws > 1u && kv_ok && i_ok) {{
                    q0 = kv0 * gqa; qc = kvc * gqa;
                }} else {{
                    rep = (ws > 1u);
                    q0 = kv0 = i0 = 0u;
                    qc = cfg.qh; kvc = cfg.kvh; ic = cfg.inter;
                }}
                any_rep |= rep;
                assert(qc % kvc == 0u && (qc / kvc) == gqa);
                if (!rep) {{
                    assert(q0 == prev_q && kv0 == prev_kv && i0 == prev_i);
                    if ((cfg.inter % 128u) == 0u && cfg.inter >= 128u * ws) {{
                        assert((i0 % 128u) == 0u && (ic % 128u) == 0u);
                    }}
                    prev_q += qc; prev_kv += kvc; prev_i += ic;
                    sum_q += qc; sum_kv += kvc; sum_i += ic;
                }} else {{
                    assert(qc == cfg.qh && kvc == cfg.kvh && ic == cfg.inter);
                }}
            }}
            if (ws == 3u) assert(any_rep == cfg.expect_rep_tp3);
            if (ws == 4u) assert(any_rep == cfg.expect_rep_tp4);
            if (!any_rep) {{
                assert(sum_q == cfg.qh && sum_kv == cfg.kvh && sum_i == cfg.inter);
            }}
        }}
    }}
    printf("PASS: GLM-5.4 DFlash2 universal TP=1/2/3/4 aligned split & replication fallback\\n");
}}

int main() {{
    test_roce_mxfp8_all_tp();
    test_switch_mlp_detection();
    test_jangh2_568_bit();
    test_kimi31_tp3_exl3_alignment();
    test_glm54_dflash2_tp1234();
    printf("ALL_KIMI_GLM_TP_TESTS=PASS\\n");
    return 0;
}}
"""

with TemporaryDirectory() as tmp:
    exe = Path(tmp) / "spark_kimi_glm_tp_test"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", str(exe)],
        input=cpp,
        text=True,
        check=True,
    )
    subprocess.run([str(exe)], check=True)
