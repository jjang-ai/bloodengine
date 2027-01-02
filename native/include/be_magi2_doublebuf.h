#pragma once
/*
 * be_magi2_doublebuf.h — Quantized Mac MAGI-2 (482B / 114B-preview) Architecture Config,
 * 4-Stream Sinkhorn-Knopp mHC Math, 3D Multi-Head Latent MoE (16h x 256e top-8) Router,
 * and 2-Slot F_NOCACHE QOS_CLASS_USER_INITIATED Layerwise NVMe Double-Buffer Engine.
 *
 * Pure C++20 + POSIX (F_NOCACHE pread + pthread QoS) header with zero Objective-C/Metal
 * dependency so production streaming & routing logic is verified directly under TSan!
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

namespace be_magi2 {

/* ============================================================================
 * 1. Verified sand-ai/MAGI-2 (482B) & MAGI-2-preview (114B) Architecture Spec
 * ============================================================================ */
struct Magi2Config {
    bool     is_preview            = false;
    uint32_t num_layers            = 40u;     /* [0,1,38,39] dense mm + [2..37] 36 MHL-MoE */
    uint32_t num_moe_layers        = 36u;
    uint32_t moe_layer_start       = 2u;
    uint32_t moe_layer_end         = 38u;     /* exclusive */
    uint32_t hidden_size           = 6144u;
    uint32_t head_dim              = 128u;
    uint32_t num_q_heads           = 64u;     /* GQA-8: 64 Q / 8 KV */
    uint32_t num_kv_heads          = 8u;
    uint32_t mhc_streams           = 4u;      /* 4-stream Sinkhorn-Knopp mHC (HS = 24,576) */
    uint32_t mhc_sinkhorn_iters    = 20u;
    uint32_t moe_split_dim         = 8192u;   /* 16 heads * 512 */
    uint32_t moe_num_heads         = 16u;
    uint32_t moe_head_dim          = 512u;
    uint32_t moe_experts_per_head  = 256u;    /* 16 * 256 = 4,096 head-experts/layer */
    uint32_t moe_top_k             = 8u;
    uint32_t moe_expert_inter      = 2048u;   /* W_gate_up [4096, 512] + W_down [512, 2048] */
    uint32_t shared_mlp_inter      = 2048u;
    uint32_t text_in_channels      = 5120u;   /* Qwen3.5-27B hidden dim (evicted before DiT) */
    uint32_t video_latent_ch       = 48u;     /* MAGI-2-TurboVAED 48ch 16x16x4 patch_size=2 */
    uint32_t video_spatial_scale   = 16u;
    uint32_t video_temporal_scale  = 4u;
    uint32_t video_patch_size      = 2u;
    uint32_t turbo_vaed_chunk      = 7u;      /* first_chunk_size=7, step_size=7 non-causal */
    uint32_t audio_latent_ch       = 64u;     /* EAR_VAE 64ch -> 44.1 kHz stereo */
    uint32_t audio_sample_rate     = 44100u;
    uint32_t default_steps         = 16u;     /* 16 no-CFG steps (B = 1) */
    float    route_scale           = 5.16f;
    bool     use_cfg               = false;   /* MAGI-2 uses NO CFG (B = 1)! */
    bool     has_sinks             = true;
    bool     has_sigmoid_gate      = true;

    static Magi2Config flagship_482b() {
        return Magi2Config{};
    }

    static Magi2Config preview_114b() {
        Magi2Config c;
        c.is_preview           = true;
        c.num_layers           = 32u;
        c.moe_layer_start      = 2u;
        c.moe_layer_end        = 30u;
        c.num_moe_layers       = 28u;
        c.hidden_size          = 3072u;
        c.head_dim             = 128u;
        c.num_q_heads          = 24u;
        c.num_kv_heads         = 8u;
        c.moe_split_dim        = 4096u;
        c.moe_num_heads        = 16u;
        c.moe_head_dim         = 256u;
        c.moe_experts_per_head = 128u;
        c.moe_top_k            = 8u;
        c.moe_expert_inter     = 1024u;
        c.shared_mlp_inter     = 1024u;
        return c;
    }

    inline bool is_moe_layer(uint32_t li) const {
        return (li >= moe_layer_start && li < moe_layer_end);
    }

    inline uint32_t mhc_total_dim() const {
        return mhc_streams * hidden_size;
    }

    inline uint32_t total_head_experts_per_layer() const {
        return moe_num_heads * moe_experts_per_head;
    }

    /* Bytes for ONE MHL-MoE layer's routed expert slab at `bpw` bits/weight */
    inline uint64_t moe_slab_bytes_at_bpw(double bpw) const {
        /* Per head-expert: W_gate_up [2 * inter, head_dim] + W_down [head_dim, inter] = 3 * inter * head_dim */
        const uint64_t params_per_exp = 3ULL * (uint64_t)moe_expert_inter * (uint64_t)moe_head_dim;
        const uint64_t layer_params   = (uint64_t)total_head_experts_per_layer() * params_per_exp;
        return static_cast<uint64_t>(std::ceil(static_cast<double>(layer_params) * (bpw / 8.0)));
    }
};

/* ============================================================================
 * 2. Hybrid RAM Pinning + Layerwise NVMe Streaming Budget Planner
 * ============================================================================ */
struct HybridPinPlan {
    uint32_t num_moe_layers     = 0u;
    uint32_t pinned_moe_layers  = 0u;
    uint32_t streamed_layers    = 0u;
    uint32_t ring_slots         = 0u;   /* 0 when 100% resident, 2 when streaming */
    uint64_t dense_core_bytes   = 0ULL;
    uint64_t pinned_bytes       = 0ULL;
    uint64_t ring_buffer_bytes  = 0ULL;
    uint64_t scratch_bytes      = 0ULL;
    uint64_t peak_ram_bytes     = 0ULL;
    bool     fully_resident     = false;
};

/* Plan how many MHL-MoE layers pin in unified RAM vs stream via 2-slot F_NOCACHE ping-pong.
 * `explicit_cache_gb`: <0 means auto; 0 means pure 2-slot layerwise streaming (0 pinned MoE);
 * >0 pins up to that many GiB of MoE layers. */
static inline HybridPinPlan plan_hybrid_pinning(
    uint64_t host_ram_bytes,
    uint64_t dense_core_bytes,
    uint32_t num_moe_layers,
    uint64_t slab_bytes,
    double   explicit_cache_gb = -1.0,
    uint64_t activation_scratch_bytes = (3ULL << 30))
{
    HybridPinPlan p{};
    p.num_moe_layers   = num_moe_layers;
    p.dense_core_bytes = dense_core_bytes;
    p.scratch_bytes    = activation_scratch_bytes;
    if (num_moe_layers == 0u || slab_bytes == 0ULL) {
        p.fully_resident = true;
        p.peak_ram_bytes = dense_core_bytes + activation_scratch_bytes;
        return p;
    }

    /* Reserve macOS kernel/compositor headroom so swap stays strictly 0 MiB */
    const uint64_t os_reserve =
        (host_ram_bytes >= (192ULL << 30)) ? (28ULL << 30) :
        ((host_ram_bytes >= (96ULL << 30)) ? (16ULL << 30) : (12ULL << 30));
    const uint64_t usable_ram = (host_ram_bytes > os_reserve) ? (host_ram_bytes - os_reserve) : (host_ram_bytes / 2ULL);

    /* Full residency check (0 streaming I/O, 0 ring slots!) */
    const uint64_t full_need = dense_core_bytes + (uint64_t)num_moe_layers * slab_bytes + activation_scratch_bytes;
    if (explicit_cache_gb < 0.0 && full_need <= usable_ram) {
        p.pinned_moe_layers = num_moe_layers;
        p.streamed_layers   = 0u;
        p.ring_slots        = 0u;
        p.pinned_bytes      = (uint64_t)num_moe_layers * slab_bytes;
        p.ring_buffer_bytes = 0ULL;
        p.peak_ram_bytes    = full_need;
        p.fully_resident    = true;
        return p;
    }

    /* Streaming / Hybrid mode: keep dense core + 2 ping-pong ring slots + K pinned layers */
    p.ring_slots        = 2u;
    p.ring_buffer_bytes = 2ULL * slab_bytes;
    const uint64_t base_floor = dense_core_bytes + p.ring_buffer_bytes + activation_scratch_bytes;

    uint32_t k_pin = 0u;
    if (explicit_cache_gb == 0.0) {
        k_pin = 0u;
    } else if (explicit_cache_gb > 0.0) {
        const uint64_t user_b = static_cast<uint64_t>(explicit_cache_gb * 1024.0 * 1024.0 * 1024.0);
        k_pin = static_cast<uint32_t>(std::min<uint64_t>(num_moe_layers, user_b / slab_bytes));
    } else if (usable_ram > base_floor) {
        /* On 64 GiB Macs where base_floor ~ 21.7 GiB, keep peak strictly < 24 GiB when streaming full 482B! */
        const uint64_t avail = usable_ram - base_floor;
        const uint64_t cap_pin = (host_ram_bytes <= (64ULL << 30)) ? 0ULL : avail;
        k_pin = static_cast<uint32_t>(std::min<uint64_t>(num_moe_layers, cap_pin / slab_bytes));
    }

    if (k_pin >= num_moe_layers) {
        p.pinned_moe_layers = num_moe_layers;
        p.streamed_layers   = 0u;
        p.ring_slots        = 0u;
        p.ring_buffer_bytes = 0ULL;
        p.pinned_bytes      = (uint64_t)num_moe_layers * slab_bytes;
        p.peak_ram_bytes    = dense_core_bytes + p.pinned_bytes + activation_scratch_bytes;
        p.fully_resident    = true;
        return p;
    }

    p.pinned_moe_layers = k_pin;
    p.streamed_layers   = num_moe_layers - k_pin;
    p.pinned_bytes      = (uint64_t)k_pin * slab_bytes;
    p.peak_ram_bytes    = dense_core_bytes + p.pinned_bytes + p.ring_buffer_bytes + activation_scratch_bytes;
    p.fully_resident    = false;
    return p;
}

/* ============================================================================
 * 3. Pure-CPU Reference Math: 4-Stream Sinkhorn-Knopp mHC & 3D MHL-MoE Top-8
 * ============================================================================ */

/* Project a 4x4 raw log-affinity matrix H_raw onto the Birkhoff polytope
 * (doubly-stochastic: every row sum == 1, every column sum == 1, all entries >= 0)
 * via Sinkhorn-Knopp iterations. Matches Metal kernel `be_magi2_mhc_sinkhorn_mix`! */
static inline void sinkhorn_knopp_4x4(const float H_raw[16], float H_ds[16], uint32_t iters = 20u) {
    float max_v = H_raw[0];
    for (int i = 1; i < 16; ++i) max_v = std::max(max_v, H_raw[i]);
    for (int i = 0; i < 16; ++i) H_ds[i] = std::exp(H_raw[i] - max_v);

    for (uint32_t it = 0u; it < iters; ++it) {
        /* Row normalize */
        for (int r = 0; r < 4; ++r) {
            float rs = H_ds[r * 4 + 0] + H_ds[r * 4 + 1] + H_ds[r * 4 + 2] + H_ds[r * 4 + 3];
            float inv = (rs > 1e-12f) ? (1.0f / rs) : 0.25f;
            for (int c = 0; c < 4; ++c) H_ds[r * 4 + c] *= inv;
        }
        /* Column normalize */
        for (int c = 0; c < 4; ++c) {
            float cs = H_ds[0 * 4 + c] + H_ds[1 * 4 + c] + H_ds[2 * 4 + c] + H_ds[3 * 4 + c];
            float inv = (cs > 1e-12f) ? (1.0f / cs) : 0.25f;
            for (int r = 0; r < 4; ++r) H_ds[r * 4 + c] *= inv;
        }
    }
}

/* Fused 4-stream mHC residual update:
 *   x_streams: [4, D] (4 hyper-streams of width D, HS = 4*D = 24,576)
 *   branch_out: [D]   (sublayer output to inject via h_post[4])
 *   h_pre[4]:   readout mixing weights for next sublayer input
 *   h_post[4]:  injection weights into the 4 residual streams
 *   h_res[16]:  doubly-stochastic 4x4 Sinkhorn mixing matrix
 * Updates `x_streams` in-place and produces collapsed `sublayer_in[D]` in 1 pass! */
static inline void mhc_4stream_mix_cpu(
    float*       x_streams,   /* [4 * D], updated in place */
    const float* branch_out,  /* [D] (may be nullptr for pre-mix only) */
    float*       sublayer_in, /* [D] (may be nullptr for post-mix only) */
    uint32_t     D,
    const float  h_res_ds[16],
    const float  h_pre[4],
    const float  h_post[4])
{
    for (uint32_t d = 0u; d < D; ++d) {
        const float s0 = x_streams[0u * D + d];
        const float s1 = x_streams[1u * D + d];
        const float s2 = x_streams[2u * D + d];
        const float s3 = x_streams[3u * D + d];
        const float b  = branch_out ? branch_out[d] : 0.0f;

        const float n0 = h_res_ds[ 0] * s0 + h_res_ds[ 1] * s1 + h_res_ds[ 2] * s2 + h_res_ds[ 3] * s3 + h_post[0] * b;
        const float n1 = h_res_ds[ 4] * s0 + h_res_ds[ 5] * s1 + h_res_ds[ 6] * s2 + h_res_ds[ 7] * s3 + h_post[1] * b;
        const float n2 = h_res_ds[ 8] * s0 + h_res_ds[ 9] * s1 + h_res_ds[10] * s2 + h_res_ds[11] * s3 + h_post[2] * b;
        const float n3 = h_res_ds[12] * s0 + h_res_ds[13] * s1 + h_res_ds[14] * s2 + h_res_ds[15] * s3 + h_post[3] * b;

        x_streams[0u * D + d] = n0;
        x_streams[1u * D + d] = n1;
        x_streams[2u * D + d] = n2;
        x_streams[3u * D + d] = n3;

        if (sublayer_in) {
            sublayer_in[d] = h_pre[0] * n0 + h_pre[1] * n1 + h_pre[2] * n2 + h_pre[3] * n3;
        }
    }
}

/* 3D MHL-MoE Per-Head Top-K Router (`16 heads x 256 experts`, `top_k = 8`, `route_scale = 5.16`).
 * For each `(tok, head)`: computes sigmoid/softmax probabilities over `num_experts`, selects
 * top-k expert indices in descending score order (deterministic tie-break: lower expert id wins),
 * renormalizes top-k weights to sum to 1, and multiplies by `route_scale`. */
struct MhlRouteTopK {
    uint32_t expert_id[8];
    float    weight[8];
};

static inline void mhl_moe_route_head_top8(
    const float* logits,        /* [num_experts] */
    uint32_t     num_experts,
    uint32_t     top_k,
    float        route_scale,
    bool         use_sigmoid,
    MhlRouteTopK& out)
{
    const uint32_t K = std::min<uint32_t>(top_k, 8u);
    float best_v[8];
    uint32_t best_i[8];
    for (uint32_t k = 0u; k < 8u; ++k) { best_v[k] = -1e30f; best_i[k] = 0u; out.expert_id[k] = 0u; out.weight[k] = 0.0f; }

    float max_l = -1e30f;
    if (!use_sigmoid) {
        for (uint32_t e = 0u; e < num_experts; ++e) max_l = std::max(max_l, logits[e]);
    }
    float exp_sum = 0.0f;
    if (!use_sigmoid) {
        for (uint32_t e = 0u; e < num_experts; ++e) exp_sum += std::exp(logits[e] - max_l);
    }

    for (uint32_t e = 0u; e < num_experts; ++e) {
        const float prob = use_sigmoid
            ? (1.0f / (1.0f + std::exp(-logits[e])))
            : (std::exp(logits[e] - max_l) / std::max(exp_sum, 1e-12f));
        if (prob > best_v[K - 1u]) {
            uint32_t pos = K - 1u;
            while (pos > 0u && prob > best_v[pos - 1u]) {
                best_v[pos] = best_v[pos - 1u];
                best_i[pos] = best_i[pos - 1u];
                --pos;
            }
            best_v[pos] = prob;
            best_i[pos] = e;
        }
    }

    float wsum = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) wsum += best_v[k];
    const float inv = (wsum > 1e-12f) ? (route_scale / wsum) : 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        out.expert_id[k] = best_i[k];
        out.weight[k]    = best_v[k] * inv;
    }
}

/* ============================================================================
 * 4. 2-Slot F_NOCACHE QOS_CLASS_USER_INITIATED Layerwise NVMe Double-Buffer
 * ============================================================================ */
struct Magi2LayerSlabDesc {
    uint32_t    layer_id  = 0u;
    std::string file_path;
    uint64_t    file_off  = 0ULL;
    size_t      byte_len  = 0u;
};

struct Magi2DoubleBufferStats {
    uint64_t total_reads       = 0ULL;
    uint64_t total_bytes_read  = 0ULL;
    uint64_t cache_hits        = 0ULL; /* pinned or already resident in slot */
    uint64_t prefetch_waits    = 0ULL;
    double   read_amplification = 1.0;
};

/* Thread-safe 2-slot ping-pong NVMe layer streamer:
 *   - Opens slab files with O_RDONLY + fcntl(fd, F_NOCACHE, 1) (0 page-cache bloat, 0 swap!)
 *   - Dedicated background I/O thread elevated to QOS_CLASS_USER_INITIATED (Apple P-core fast I/O)
 *   - Strictly overlaps NVMe pread of layer L+1 into ring[(L+1)&1] while Metal GPU runs layer L
 *     from ring[L&1]. Zero data races under ThreadSanitizer! */
class BeMagi2LayerDoubleBuffer {
public:
    BeMagi2LayerDoubleBuffer() = default;
    ~BeMagi2LayerDoubleBuffer() { shutdown(); }

    BeMagi2LayerDoubleBuffer(const BeMagi2LayerDoubleBuffer&) = delete;
    BeMagi2LayerDoubleBuffer& operator=(const BeMagi2LayerDoubleBuffer&) = delete;

    /* Initialize with 2 caller-provided (or internally allocated) ring buffers of size `slot_bytes`.
     * When `ext_slot0` and `ext_slot1` are non-null (e.g., [MTLBuffer contents] on Apple Silicon UMA),
     * pread writes DIRECTLY into GPU-visible unified memory with ZERO host copy! */
    bool init(size_t slot_bytes, uint8_t* ext_slot0 = nullptr, uint8_t* ext_slot1 = nullptr) {
        shutdown();
        if (slot_bytes == 0u) return false;
        slot_cap_ = slot_bytes;
        if (ext_slot0 && ext_slot1) {
            slot_ptr_[0] = ext_slot0;
            slot_ptr_[1] = ext_slot1;
            owns_mem_ = false;
        } else {
            owned_[0].assign(slot_bytes, 0u);
            owned_[1].assign(slot_bytes, 0u);
            slot_ptr_[0] = owned_[0].data();
            slot_ptr_[1] = owned_[1].data();
            owns_mem_ = true;
        }
        for (int s = 0; s < 2; ++s) {
            slot_state_[s]    = SLOT_FREE;
            slot_layer_id_[s] = UINT32_MAX;
            slot_valid_len_[s] = 0u;
            slot_err_[s]      = false;
        }
        stop_flag_ = false;
        total_reads_.store(0ULL, std::memory_order_relaxed);
        total_bytes_read_.store(0ULL, std::memory_order_relaxed);
        cache_hits_.store(0ULL, std::memory_order_relaxed);
        prefetch_waits_.store(0ULL, std::memory_order_relaxed);
        worker_ = std::thread([this]() { this->io_worker_loop(); });
        running_ = true;
        return true;
    }

    void shutdown() {
        if (running_) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_flag_ = true;
            }
            cv_req_.notify_all();
            cv_done_.notify_all();
            if (worker_.joinable()) worker_.join();
            running_ = false;
        }
        {
            std::lock_guard<std::mutex> lk(fd_mu_);
            for (auto& kv : open_fds_) {
                if (kv.second >= 0) close(kv.second);
            }
            open_fds_.clear();
        }
        if (owns_mem_) {
            owned_[0].clear();
            owned_[1].clear();
            owns_mem_ = false;
        }
        slot_ptr_[0] = nullptr;
        slot_ptr_[1] = nullptr;
        slot_cap_ = 0u;
    }

    /* Enqueue asynchronous F_NOCACHE pread of `desc` into `slot` (0 or 1).
     * Blocks ONLY if `slot` is still `SLOT_IN_USE` by GPU compute. */
    bool prefetch_async(uint32_t slot, const Magi2LayerSlabDesc& desc) {
        if (!running_ || slot >= 2u || desc.byte_len > slot_cap_) return false;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return stop_flag_ || slot_state_[slot] == SLOT_FREE || slot_state_[slot] == SLOT_READY; });
        if (stop_flag_) return false;
        if (slot_state_[slot] == SLOT_READY && slot_layer_id_[slot] == desc.layer_id &&
            slot_valid_len_[slot] == desc.byte_len && !slot_err_[slot]) {
            cache_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            return true;
        }
        slot_state_[slot]     = SLOT_QUEUED;
        slot_req_[slot]       = desc;
        slot_layer_id_[slot]  = desc.layer_id;
        slot_valid_len_[slot] = 0u;
        slot_err_[slot]       = false;
        lk.unlock();
        cv_req_.notify_one();
        return true;
    }

    /* Wait until `slot` finishes loading `expected_layer_id` and mark it `SLOT_IN_USE` for compute.
     * Returns pointer to the loaded UMA slab, or nullptr on I/O error. */
    const uint8_t* acquire_ready(uint32_t slot, uint32_t expected_layer_id, size_t* out_len = nullptr) {
        if (!running_ || slot >= 2u) return nullptr;
        std::unique_lock<std::mutex> lk(mu_);
        if (slot_state_[slot] == SLOT_QUEUED || slot_state_[slot] == SLOT_LOADING) {
            prefetch_waits_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        cv_done_.wait(lk, [&]() {
            return stop_flag_ || slot_state_[slot] == SLOT_READY || slot_state_[slot] == SLOT_ERROR;
        });
        if (stop_flag_ || slot_state_[slot] != SLOT_READY || slot_err_[slot] || slot_layer_id_[slot] != expected_layer_id) {
            return nullptr;
        }
        slot_state_[slot] = SLOT_IN_USE;
        if (out_len) *out_len = slot_valid_len_[slot];
        return slot_ptr_[slot];
    }

    /* Release `slot` after GPU compute on layer L has completed, allowing layer L+2 prefetch. */
    void release_slot(uint32_t slot) {
        if (!running_ || slot >= 2u) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (slot_state_[slot] == SLOT_IN_USE) {
                slot_state_[slot] = SLOT_FREE;
            }
        }
        cv_done_.notify_all();
    }

    Magi2DoubleBufferStats stats(uint64_t expected_logical_bytes = 0ULL) const {
        Magi2DoubleBufferStats st{};
        st.total_reads      = total_reads_.load(std::memory_order_relaxed);
        st.total_bytes_read = total_bytes_read_.load(std::memory_order_relaxed);
        st.cache_hits       = cache_hits_.load(std::memory_order_relaxed);
        st.prefetch_waits   = prefetch_waits_.load(std::memory_order_relaxed);
        st.read_amplification = (expected_logical_bytes > 0ULL)
            ? (static_cast<double>(st.total_bytes_read) / static_cast<double>(expected_logical_bytes))
            : 1.0;
        return st;
    }

private:
    enum SlotState : uint32_t {
        SLOT_FREE    = 0u,
        SLOT_QUEUED  = 1u,
        SLOT_LOADING = 2u,
        SLOT_READY   = 3u,
        SLOT_IN_USE  = 4u,
        SLOT_ERROR   = 5u,
    };

    int open_nocache_fd(const std::string& path) {
        std::lock_guard<std::mutex> lk(fd_mu_);
        for (const auto& kv : open_fds_) {
            if (kv.first == path) return kv.second;
        }
        int fd = -1;
        do {
            fd = open(path.c_str(), O_RDONLY);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) return -1;
#if defined(F_NOCACHE)
        (void)fcntl(fd, F_NOCACHE, 1);
#endif
#if defined(F_RDAHEAD)
        (void)fcntl(fd, F_RDAHEAD, 0);
#endif
        open_fds_.push_back({ path, fd });
        return fd;
    }

    static bool pread_full(int fd, uint8_t* dst, size_t len, uint64_t off) {
        size_t done = 0u;
        while (done < len) {
            ssize_t n = pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }

    void io_worker_loop() {
#if defined(__APPLE__)
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        for (;;) {
            uint32_t pick = 2u;
            Magi2LayerSlabDesc req{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_req_.wait(lk, [&]() {
                    return stop_flag_ || slot_state_[0] == SLOT_QUEUED || slot_state_[1] == SLOT_QUEUED;
                });
                if (stop_flag_) break;
                if (slot_state_[0] == SLOT_QUEUED) pick = 0u;
                else if (slot_state_[1] == SLOT_QUEUED) pick = 1u;
                else continue;
                slot_state_[pick] = SLOT_LOADING;
                req = slot_req_[pick];
            }

            bool ok = false;
            if (req.byte_len == 0u) {
                ok = true;
            } else {
                int fd = open_nocache_fd(req.file_path);
                if (fd >= 0 && slot_ptr_[pick] != nullptr && req.byte_len <= slot_cap_) {
                    ok = pread_full(fd, slot_ptr_[pick], req.byte_len, req.file_off);
                }
            }

            if (ok) {
                total_reads_.fetch_add(1ULL, std::memory_order_relaxed);
                total_bytes_read_.fetch_add(static_cast<uint64_t>(req.byte_len), std::memory_order_relaxed);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                slot_valid_len_[pick] = ok ? req.byte_len : 0u;
                slot_err_[pick]       = !ok;
                slot_state_[pick]     = ok ? SLOT_READY : SLOT_ERROR;
            }
            cv_done_.notify_all();
        }
    }

    size_t   slot_cap_ = 0u;
    bool     owns_mem_ = false;
    bool     running_  = false;
    std::vector<uint8_t> owned_[2];
    uint8_t* slot_ptr_[2] = { nullptr, nullptr };

    std::mutex              mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    bool                    stop_flag_ = false;
    SlotState               slot_state_[2]     = { SLOT_FREE, SLOT_FREE };
    uint32_t                slot_layer_id_[2]  = { UINT32_MAX, UINT32_MAX };
    size_t                  slot_valid_len_[2] = { 0u, 0u };
    bool                    slot_err_[2]       = { false, false };
    Magi2LayerSlabDesc      slot_req_[2];

    std::mutex fd_mu_;
    std::vector<std::pair<std::string, int>> open_fds_;

    std::atomic<uint64_t> total_reads_{0ULL};
    std::atomic<uint64_t> total_bytes_read_{0ULL};
    std::atomic<uint64_t> cache_hits_{0ULL};
    std::atomic<uint64_t> prefetch_waits_{0ULL};
    std::thread           worker_;
};

} // namespace be_magi2
