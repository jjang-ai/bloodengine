/*
 * spark_roce.cpp — Lock-free 2-WR Trailer-Poll DirectComm ConnectX-7 RoCEv2 Transport
 *                  for TP=2 (400 Gbps), 3-Node, & Switchless 2-Hop Ring TP=4 (800 Gbps).
 *
 * Features:
 *   - Automatic active RoCEv2 HCA + IPv4-mapped GID enumeration (`be_roce_autodiscover`),
 *     direct /24 subnet pairing, and zero-packet POSIX UDP route source-IP discovery for
 *     L3-routed diagonal RoCEv2 links (zero hardcoded hostnames or IPs).
 *   - Lock-free chained 2-WR (`IBV_WR_RDMA_WRITE` payload + inline 8B monotonic trailer tag)
 *     over Thread-Domain RC QPs and 4 rotating NIC-coherent GB10 UMA slabs, with single-rail
 *     fast path for `<= 16 KiB` decode collectives and multi-rail striping above `16 KiB`.
 *   - Strict `gpu_ready_seq -> 2-WR RDMA + send-CQ slot-wrap drain + concurrent CW/CCW RX
 *     trailer poll -> cpu_done_seq` host-proxy handshake with idle backoff (`100M` spins ->
 *     `usleep(50)`), hardware `packet_seq_err` diagnostics, and deadlock-free teardown.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "spark_roce.h"
#include "bloodengine_abi.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if !defined(_WIN32) /* Windows has no RoCE support: it builds the unavailable branch below. */
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__linux__) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#define BE_HAS_IBVERBS 1
#include <infiniband/verbs.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

/* Shared mapped GPU <-> Host-Proxy ring control & 4-slot slab table (matches spark_roce_kernels.cu) */
struct alignas(64) BeRoceGpuCtx {
    /* Cachelines 0..1: GPU -> Host-Proxy doorbell & per-seq ring descriptors */
    volatile uint64_t gpu_ready_seq;
    volatile uint64_t dev_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;
    volatile uint32_t ring_slot[4];   /* explicit slab slot [0..3] for each ring entry (seq-1)&3 */
    volatile uint32_t ring_nbytes[4]; /* wire payload bytes for each ring entry (seq-1)&3 */
    volatile uint32_t ring_op[4];     /* 0 = AllGather/Exchange, 1 = RS4/RS3,
                                       * 2 = Direct 1-Hop BiDir Same (CW+CCW, 0 relay),
                                       * 3 = Direct 1-Hop Pair-Edge (0<->1, 2<->3),
                                       * 4 = Direct 1-Hop Cross-Edge (1<->2, 3<->0),
                                       * 5 = Direct 1-Hop BiDir Split-Half (lo CW, hi CCW) */
    uint32_t          pad_cl0[5];

    /* Cacheline 2: Host-Proxy -> GPU completion & fault status (isolated 64B cacheline!) */
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint32_t          rank;
    uint32_t          world_size;
    uint32_t          num_cw_rails;
    uint32_t          num_ccw_rails;
    uint32_t          pad_cl1;
    uint64_t          buf_bytes;
    uint32_t*         d_bar;
    uint32_t          pad_cl1b[4];

    /* Cachelines 3..4: Device-mapped UMA slab pointers for 4 rotating slots */
    void*             d_send[4];
    void*             d_recv[4][3];
};

extern "C" {
void be_roce_launch_allreduce_bf16_zerosync(BeRoceGpuCtx* ctx, void* d_buf, size_t elems, cudaStream_t stream);
void be_roce_launch_allreduce_f32_zerosync(BeRoceGpuCtx* ctx, float* d_buf, size_t elems, cudaStream_t stream);
void be_roce_launch_allreduce_rmsnorm_bf16(
    BeRoceGpuCtx* ctx, const void* d_local, const void* d_extra, void* d_residual,
    const void* d_norm_w, void* d_out, uint32_t rows, uint32_t cols, float eps, cudaStream_t stream);
void be_roce_launch_allreduce_rmsnorm_fp8(
    BeRoceGpuCtx* ctx, const void* d_local, const void* d_extra, void* d_residual,
    const void* d_norm_w, void* d_out_fp8, void* d_out_scales,
    uint32_t rows, uint32_t cols, float eps, cudaStream_t stream);
void be_roce_launch_allreduce_f32_bf16wire_resnorm(
    BeRoceGpuCtx* ctx,
    const float* d_local_f32, float* d_x_res_f32,
    const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, void* d_out_fp8, float* d_out_sx,
    uint32_t rows, uint32_t rows_pad, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream);
void be_roce_launch_allreduce_f32_bf16wire_resnorm_q8(
    BeRoceGpuCtx* ctx,
    const float* d_local_f32, float* d_x_res_f32,
    const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, int8_t* d_out_q8, float* d_out_qsc, float* d_out_qsum,
    uint32_t rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream);
void be_roce_launch_allreduce_f32_bf16wire_resnorm_fp8_g128(
    BeRoceGpuCtx* ctx,
    const float* d_local_f32, float* d_x_res_f32,
    const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, void* d_out_fp8, float* d_out_g128_sc,
    uint32_t rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream);
void be_roce_launch_allreduce_c0_mxfp8wire_resnorm(
    BeRoceGpuCtx* h_ctx, BeRoceGpuCtx* d_ctx, uint32_t* host_next_slot,
    const void* d_c0_bf16, const float* d_sx_in, const float* d_sw_in, const float* d_bias,
    void* d_x_res, uint32_t x_is_bf16, const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, void* d_out_fp8, float* d_out_sx,
    uint32_t rows, uint32_t rows_pad, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream);
void be_roce_launch_argmax_allgather_u64(
    BeRoceGpuCtx* ctx, const uint64_t* d_local_pairs, int32_t* d_out_argmax, uint32_t rows, cudaStream_t stream);
void be_roce_launch_allgather_u64_ring(
    BeRoceGpuCtx* ctx, const uint64_t* d_local_u64, uint64_t* d_out_all_u64, uint32_t count_u64, cudaStream_t stream);
void be_roce_launch_stage_to_nic(void* dst_nic, const void* src_gpu, size_t nbytes, cudaStream_t stream);
void be_roce_launch_copy_from_nic(void* dst_gpu, const void* src_nic, size_t nbytes, cudaStream_t stream);
void be_roce_launch_reduce_bf16_tp2(void* d_buf, const void* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_reduce_f32_tp2(float* d_buf, const float* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_pack_mxfp8(const void* src_bf16, uint8_t* dst_fp8_nic, uint8_t* dst_sc_nic, size_t elems, cudaStream_t stream);
void be_roce_launch_reduce_mxfp8_tp2(const void* local_bf16, const uint8_t* peer_fp8_nic, const uint8_t* peer_sc_nic, void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_reduce_mxfp8_ws3(
    const void* local_bf16,
    const uint8_t* cw_fp8_nic,  const uint8_t* cw_sc_nic,
    const uint8_t* ccw_fp8_nic, const uint8_t* ccw_sc_nic,
    void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_reduce_mxfp8_ws4(
    const void* local_bf16,
    const uint8_t* cw_fp8_nic,  const uint8_t* cw_sc_nic,
    const uint8_t* ccw_fp8_nic, const uint8_t* ccw_sc_nic,
    const uint8_t* opp_fp8_nic, const uint8_t* opp_sc_nic,
    void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_bcast_bytes_zerosync(
    BeRoceGpuCtx* ctx, void* d_buf, uint32_t nbytes, uint32_t root_rank, cudaStream_t stream);
void be_roce_launch_allgather_bytes_zerosync(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full,
    uint32_t chunk_bytes, uint64_t dst_off, uint64_t rank_stride, cudaStream_t stream);
void be_roce_launch_allgather_bf16_relayfree_4(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full, size_t shard_elems, cudaStream_t stream);
void be_roce_launch_reducescatter_fp32_paired_4(
    BeRoceGpuCtx* ctx, const float* d_in_full, float* d_out_shard, size_t shard_elems, cudaStream_t stream);
void be_roce_launch_allreduce_bf16_mxfp8_4(
    BeRoceGpuCtx* ctx, void* d_buf, size_t elems, size_t q_elems, size_t half_wire, cudaStream_t stream);
void be_roce_launch_reducescatter_bf16_mxfp8_4(
    BeRoceGpuCtx* ctx, const void* d_in_full, void* d_out_shard, const void* d_add_opt,
    size_t part_stride, size_t chunk_elems, size_t q_elems, size_t half_wire, cudaStream_t stream);
void be_roce_launch_moe_combine_mxfp8_half_rs4_pack(
    BeRoceGpuCtx* ctx,
    const uint8_t* down_fp8, const uint8_t* down_sc, const int32_t* inv_sorted,
    const int32_t* top_ids, const float* top_w, void* d_own_shard_bf16,
    int32_t M_loc, int32_t M_h_loc, int32_t half_idx, int32_t D, int32_t topk,
    int32_t ep_start, int32_t ep_end, size_t q_elems, size_t half_wire, cudaStream_t stream);
void be_roce_launch_rs4_mxfp8_finish_prepacked(
    BeRoceGpuCtx* ctx, const void* d_own_shard_bf16, void* d_out_shard, const void* d_add_opt,
    size_t chunk_elems, size_t q_elems, size_t half_wire, cudaEvent_t ev_after_xchg, cudaStream_t stream);
void be_roce_launch_allgather_bytes_relayfree_4_chunk(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full,
    size_t chunk_bytes, size_t dst_off, size_t rank_stride, cudaStream_t stream);
void be_roce_launch_allreduce_bf16_triangle_3(
    BeRoceGpuCtx* ctx, void* d_buf, size_t elems, cudaStream_t stream);
void be_roce_launch_allgather_bf16_triangle_3(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full, size_t shard_elems, cudaStream_t stream);
}

#if defined(BE_HAS_IBVERBS)

namespace {

constexpr int      kMaxRails         = 4;
constexpr int      kRingSlots        = 4;
constexpr int      kMaxPeers         = 3; /* 0 = CW, 1 = CCW, 2 = OPP */
constexpr int      kMaxWorld         = 4;
constexpr size_t   kDualRailMinBytes = 16384ULL; /* <= 16 KiB (incl. 13.3 KiB M=1 decode) uses 1 doorbell! */
constexpr size_t   kTrailerPadBytes  = 2048ULL;  /* 32 x 64B trailer slots supporting P=4 pipelining x 4 rails */
constexpr uint64_t kRoceTrailerMagic = 0x5A3C96E100000000ULL;
constexpr uint32_t kBootstrapMagic   = 0x42455243u; /* 'BERC' */

static inline void cpu_relax() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

static inline void dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#endif
}

static void pin_proxy_to_pcore() noexcept {
#if defined(__linux__)
    cpu_set_t avail;
    CPU_ZERO(&avail);
    if (::sched_getaffinity(0, sizeof(avail), &avail) != 0) return;
    int best_cpu = -1;
    unsigned long best_freq = 0UL;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &avail)) continue;
        unsigned long freq = 1UL;
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
        if (FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%lu", &freq) != 1) freq = 1UL;
            std::fclose(f);
        }
        /* Prefer highest-MHz P-core (and avoid CPU 0 IRQ0 jitter when tied). */
        if (freq > best_freq || (freq == best_freq && best_cpu == 0 && cpu > 0)) {
            best_freq = freq;
            best_cpu  = cpu;
        }
    }
    if (best_cpu >= 0) {
        cpu_set_t pin;
        CPU_ZERO(&pin);
        CPU_SET(best_cpu, &pin);
        ::pthread_setaffinity_np(::pthread_self(), sizeof(pin), &pin);
    }
#endif
}

static uint64_t read_ib_hw_counter(const std::string& dev_name, const char* counter_name) {
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/hw_counters/%s",
                  dev_name.c_str(), counter_name);
    FILE* f = std::fopen(path, "r");
    if (!f) return 0ULL;
    unsigned long long val = 0ULL;
    if (std::fscanf(f, "%llu", &val) != 1) val = 0ULL;
    std::fclose(f);
    return static_cast<uint64_t>(val);
}

struct NicWire {
    char     hca_name[32];
    char     netdev_name[32];
    uint32_t ipv4;
    uint32_t net24;
    uint32_t gid_idx;
    uint32_t active_mtu;
    uint32_t speed_gbps;
};

struct QpWire {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t mtu_code;
    uint8_t  gid[16];
    uint32_t rkey_recv[kRingSlots][kMaxPeers];
    uint64_t raddr_recv[kRingSlots][kMaxPeers];
};

static int64_t roce_env_timeout_ms(const char* name, int64_t def_ms, int64_t min_ms, int64_t max_ms) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_ms;
    char* end = nullptr;
    long long parsed = std::strtoll(v, &end, 10);
    if (end == v || parsed < min_ms) return min_ms;
    if (parsed > max_ms) return max_ms;
    return static_cast<int64_t>(parsed);
}

/* Controls all host-proxy & host-exchange collective waits (ms). Shortening this enables
 * faster fail-over on Spark; lengthening beyond the GPU kernel's fixed kRoceMaxSpinIters
 * (120M spins in spark_roce_kernels.cu) is still bounded by the GPU kernel watchdog. */
static int64_t roce_collective_timeout_ms() {
    static const int64_t ms = roce_env_timeout_ms("BE_ROCE_TIMEOUT_MS", 30000, 500, 600000);
    return ms;
}

/* Optional overall bootstrap deadline in ms. Unset or <= 0 preserves upstream behavior:
 * rank 0 waits indefinitely for peers (e.g. manual multi-Spark startup) while still bounding
 * each individual client's 8-byte magic handshake so a silent connection cannot wedge it;
 * worker ranks keep the existing 15 s connect retry window. */
static int64_t roce_bootstrap_timeout_ms() {
    const char* v = std::getenv("BE_ROCE_BOOTSTRAP_TIMEOUT_MS");
    if (!v || !v[0]) return 0;
    char* end = nullptr;
    long long parsed = std::strtoll(v, &end, 10);
    if (end == v || parsed <= 0) return 0;
    if (parsed < 100) return 100;
    if (parsed > 600000) return 600000;
    return static_cast<int64_t>(parsed);
}

static void set_sock_timeout_ms(int fd, int64_t ms) {
    if (ms < 0) ms = 1;  // 0 means no limit
    struct timeval tv{};
    tv.tv_sec  = static_cast<time_t>(ms / 1000);
    tv.tv_usec = static_cast<suseconds_t>((ms % 1000) * 1000);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static bool tcp_send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool tcp_recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

// One time limit for the whole message, so a peer that sends it in small pieces can't stretch it.
static bool tcp_recv_by(int fd, void* buf, size_t len, std::chrono::steady_clock::time_point deadline) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    for (size_t got = 0; got < len;) {
        const int64_t rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem_ms <= 0) return false;
        struct pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem_ms));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) return false;
        const ssize_t n = ::recv(fd, p + got, len - got, MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

static bool tcp_bootstrap_star(
    uint32_t rank, uint32_t world_size, const char* rank0_host, uint32_t port, int out_fds[kMaxWorld])
{
    for (int i = 0; i < kMaxWorld; ++i) out_fds[i] = -1;
    constexpr int64_t kRank0HandshakeMs  = 1000; /* strict < kWorkerHandshakeMs so queued workers don't time out behind a stray client */
    constexpr int64_t kWorkerHandshakeMs = 5000;
    const int64_t timeout_ms = roce_bootstrap_timeout_ms();
    const bool bounded = (timeout_ms > 0);
    const int64_t post_hs_timeout_ms = bounded ? timeout_ms : 0;  // 0: a joined worker may wait for a slow third or fourth Spark
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(bounded ? timeout_ms : 0);
    int one = 1;
    if (rank == 0u) {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) return false;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        if (const char* bind_ip = std::getenv("BE_ROCE_BIND_ADDR"); bind_ip && bind_ip[0]) {
            if (::inet_pton(AF_INET, bind_ip, &addr.sin_addr) != 1) {
                std::fprintf(stderr, "[spark_roce] invalid BE_ROCE_BIND_ADDR '%s'\n", bind_ip);
                ::close(srv);
                return false;
            }
        }
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(srv, 8) != 0) {
            ::close(srv);
            return false;
        }
        uint32_t joined = 1u;
        while (joined < world_size) {
            int wait_ms = 250;
            if (bounded) {
                const auto now = std::chrono::steady_clock::now();
                const int64_t rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                if (rem_ms <= 0) {
                    std::fprintf(stderr, "[spark_roce] bootstrap timed out after %lld ms (%u/%u ranks joined)\n",
                                 static_cast<long long>(timeout_ms), joined, world_size);
                    ::close(srv);
                    for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                    return false;
                }
                wait_ms = static_cast<int>(std::min<int64_t>(rem_ms, 250));
            }
            struct pollfd pfd{};
            pfd.fd = srv;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, wait_ms);
            if (pr == 0) continue;
            if (pr < 0) {
                if (errno == EINTR) continue;
                ::close(srv);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            int cli = ::accept(srv, nullptr, nullptr);
            if (cli < 0) {
                if (errno == EINTR) continue;
                ::close(srv);
                for (int i = 0; i < kMaxWorld; ++i) {
                    if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                }
                return false;
            }
            ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            int64_t hs_ms = kRank0HandshakeMs;
            if (bounded) {
                hs_ms = std::max<int64_t>(
                    1, std::min<int64_t>(kRank0HandshakeMs, std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now()).count()));
            }
            set_sock_timeout_ms(cli, hs_ms);
            uint32_t hdr[2]{};
            const auto hello_by = std::chrono::steady_clock::now() + std::chrono::milliseconds(hs_ms);
            if (!tcp_recv_by(cli, hdr, sizeof(hdr), hello_by) || hdr[0] != kBootstrapMagic ||
                hdr[1] == 0u || hdr[1] >= world_size || out_fds[hdr[1]] >= 0) {
                ::close(cli);
                continue;
            }
            uint32_t ack = kBootstrapMagic;
            if (!tcp_send_all(cli, &ack, sizeof(ack))) {
                ::close(cli);
                continue;
            }
            set_sock_timeout_ms(cli, post_hs_timeout_ms);
            out_fds[hdr[1]] = cli;
            ++joined;
        }
        ::close(srv);
        return true;
    } else {
        if (!rank0_host || !rank0_host[0]) return false;
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        char pbuf[16];
        std::snprintf(pbuf, sizeof(pbuf), "%u", port);
        if (::getaddrinfo(rank0_host, pbuf, &hints, &res) != 0 || !res) return false;

        const int64_t worker_timeout_ms = bounded ? timeout_ms : 15000;
        const auto worker_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(worker_timeout_ms);
        int cli = -1;
        while (std::chrono::steady_clock::now() < worker_deadline) {
            const int64_t rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                worker_deadline - std::chrono::steady_clock::now()).count();
            if (rem_ms <= 0) break;
            cli = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (cli >= 0) {
                set_sock_timeout_ms(cli, std::min<int64_t>(rem_ms, kWorkerHandshakeMs));
                if (::connect(cli, res->ai_addr, res->ai_addrlen) == 0) {
                    ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    uint32_t hdr[2] = {kBootstrapMagic, rank};
                    uint32_t ack = 0;
                    if (tcp_send_all(cli, hdr, sizeof(hdr)) && tcp_recv_all(cli, &ack, sizeof(ack)) &&
                        ack == kBootstrapMagic) {
                        set_sock_timeout_ms(cli, post_hs_timeout_ms);
                        break;
                    }
                }
                ::close(cli);
                cli = -1;
            }
            const int64_t sleep_ms = std::min<int64_t>(
                50, std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
                    worker_deadline - std::chrono::steady_clock::now()).count()));
            if (sleep_ms > 0) ::usleep(static_cast<useconds_t>(sleep_ms * 1000));
        }
        ::freeaddrinfo(res);
        if (cli < 0) return false;
        out_fds[0] = cli;
        return true;
    }
}

static std::string netdev_for_ib(const char* dev) {
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/0", dev);
    if (FILE* f = std::fopen(path, "r")) {
        char buf[64]{};
        if (std::fgets(buf, sizeof(buf), f)) {
            std::fclose(f);
            size_t len = std::strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ')) buf[--len] = '\0';
            if (len > 0) return std::string(buf);
        } else {
            std::fclose(f);
        }
    }
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", dev);
    DIR* d = ::opendir(path);
    if (!d) return "";
    std::string res;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] != '.') { res = e->d_name; break; }
    }
    ::closedir(d);
    return res;
}

static uint32_t ipv4_for_netdev(const std::string& ndev) {
    if (ndev.empty()) return 0u;
    struct ifaddrs* ifa = nullptr;
    if (::getifaddrs(&ifa) != 0 || !ifa) return 0u;
    uint32_t ip = 0u;
    for (struct ifaddrs* cur = ifa; cur; cur = cur->ifa_next) {
        if (cur->ifa_addr && cur->ifa_addr->sa_family == AF_INET && ndev == cur->ifa_name) {
            ip = ntohl(reinterpret_cast<struct sockaddr_in*>(cur->ifa_addr)->sin_addr.s_addr);
            if (ip != 0u) break;
        }
    }
    ::freeifaddrs(ifa);
    return ip;
}

static uint32_t mtu_code_to_bytes(uint16_t code) {
    switch (static_cast<enum ibv_mtu>(code)) {
        case IBV_MTU_256:  return 256u;
        case IBV_MTU_512:  return 512u;
        case IBV_MTU_1024: return 1024u;
        case IBV_MTU_2048: return 2048u;
        case IBV_MTU_4096: return 4096u;
        default:           return 1024u;
    }
}

static uint32_t port_speed_gbps(const struct ibv_port_attr& pattr) {
    int width = 1;
    switch (pattr.active_width) {
        case 1:  width = 1; break;
        case 2:  width = 4; break;
        case 4:  width = 8; break;
        case 8:  width = 12; break;
        case 16: width = 2; break;
        default: width = 4; break;
    }
    double lane_gbps = 25.0;
    if (pattr.active_speed >= 64)      lane_gbps = 100.0;
    else if (pattr.active_speed >= 32) lane_gbps = 50.0;
    else if (pattr.active_speed >= 16) lane_gbps = 25.0;
    else if (pattr.active_speed >= 8)  lane_gbps = 14.0;
    else if (pattr.active_speed >= 4)  lane_gbps = 10.0;
    return static_cast<uint32_t>(lane_gbps * width + 0.5);
}

static int select_rocev2_gid(struct ibv_context* ctx, int port) {
    struct ibv_port_attr pattr{};
    if (ibv_query_port(ctx, port, &pattr) != 0) return 0;
    int fallback = 0;
    for (int i = 0; i < pattr.gid_tbl_len && i < 64; ++i) {
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, port, i, &gid) != 0) continue;
        bool zero = true;
        for (int b = 0; b < 16; ++b) if (gid.raw[b] != 0) { zero = false; break; }
        if (zero) continue;
        char path[256];
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                      ibv_get_device_name(ctx->device), port, i);
        bool is_v2 = false;
        if (FILE* f = std::fopen(path, "r")) {
            char line[64]{};
            if (std::fgets(line, sizeof(line), f)) is_v2 = (std::strstr(line, "v2") != nullptr);
            std::fclose(f);
        }
        bool is_v4 = (gid.raw[10] == 0xFF && gid.raw[11] == 0xFF);
        for (int b = 0; b < 10; ++b) if (gid.raw[b] != 0) is_v4 = false;
        if (is_v2 && is_v4) return i;
        if (is_v2 && fallback == 0) fallback = i;
    }
    return fallback;
}

static std::vector<NicWire> enumerate_active_nics(const char* hca_filter_csv = nullptr) {
    std::vector<std::string> allowed;
    if (hca_filter_csv && hca_filter_csv[0]) {
        const char* p = hca_filter_csv;
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ',' && *e != ' ') ++e;
            if (e > p) allowed.emplace_back(p, static_cast<size_t>(e - p));
            p = e;
        }
    }
    std::vector<NicWire> out;
    int n = 0;
    struct ibv_device** list = ibv_get_device_list(&n);
    if (!list) return out;
    for (int i = 0; i < n; ++i) {
        const char* name = ibv_get_device_name(list[i]);
        if (!allowed.empty()) {
            bool ok = false;
            for (const auto& a : allowed) if (a == name) { ok = true; break; }
            if (!ok) continue;
        }
        struct ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
            std::string nd = netdev_for_ib(name);
            uint32_t ip = ipv4_for_netdev(nd);
            NicWire info{};
            std::snprintf(info.hca_name, sizeof(info.hca_name), "%s", name);
            std::snprintf(info.netdev_name, sizeof(info.netdev_name), "%s", nd.c_str());
            info.ipv4       = ip;
            info.net24      = ip & 0xFFFFFF00u;
            info.gid_idx    = static_cast<uint32_t>(select_rocev2_gid(ctx, 1));
            info.active_mtu = mtu_code_to_bytes(static_cast<uint16_t>(pattr.active_mtu));
            info.speed_gbps = port_speed_gbps(pattr);
            out.push_back(info);
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    std::sort(out.begin(), out.end(), [](const NicWire& a, const NicWire& b) {
        if (a.net24 != b.net24) return a.net24 < b.net24;
        return std::strcmp(a.hca_name, b.hca_name) < 0;
    });
    return out;
}

static uint32_t probe_route_src_ipv4(uint32_t dst_ip) {
    if (dst_ip == 0u) return 0u;
    int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return 0u;
    struct sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(9);
    dst.sin_addr.s_addr = htonl(dst_ip);
    uint32_t src_ip = 0u;
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&dst), sizeof(dst)) == 0) {
        struct sockaddr_in loc{};
        socklen_t len = sizeof(loc);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&loc), &len) == 0) {
            src_ip = ntohl(loc.sin_addr.s_addr);
        }
    }
    ::close(fd);
    return src_ip;
}

struct PairedRailSpec {
    std::string local_hca;
    uint32_t    sort_key_lo_rank_ip;
    uint32_t    sort_key_hi_rank_ip;
};

static std::vector<std::string> pair_peer_rails_direct(
    uint32_t my_rank, uint32_t peer_rank,
    const std::vector<NicWire>& loc_nics,
    const std::vector<NicWire>& rem_nics)
{
    std::vector<PairedRailSpec> specs;
    std::vector<bool> used_loc(loc_nics.size(), false);
    std::vector<bool> used_rem(rem_nics.size(), false);

    for (size_t i = 0; i < loc_nics.size(); ++i) {
        if (loc_nics[i].net24 == 0u) continue;
        for (size_t j = 0; j < rem_nics.size(); ++j) {
            if (used_rem[j]) continue;
            if (loc_nics[i].net24 == rem_nics[j].net24 && loc_nics[i].ipv4 != rem_nics[j].ipv4) {
                used_loc[i] = true;
                used_rem[j] = true;
                uint32_t lo_ip = (my_rank < peer_rank) ? loc_nics[i].ipv4 : rem_nics[j].ipv4;
                uint32_t hi_ip = (my_rank < peer_rank) ? rem_nics[j].ipv4 : loc_nics[i].ipv4;
                specs.push_back({loc_nics[i].hca_name, lo_ip, hi_ip});
                break;
            }
        }
    }

    std::sort(specs.begin(), specs.end(), [](const PairedRailSpec& a, const PairedRailSpec& b) {
        if (a.sort_key_lo_rank_ip != b.sort_key_lo_rank_ip) return a.sort_key_lo_rank_ip < b.sort_key_lo_rank_ip;
        return a.sort_key_hi_rank_ip < b.sort_key_hi_rank_ip;
    });
    if (specs.size() > static_cast<size_t>(kMaxRails)) specs.resize(kMaxRails);

    std::vector<std::string> out;
    out.reserve(specs.size());
    for (const auto& s : specs) out.push_back(s.local_hca);
    return out;
}

static std::vector<std::string> pair_peer_rails_routed(
    uint32_t my_rank, uint32_t peer_rank,
    const std::vector<NicWire>& loc_nics,
    const std::vector<NicWire>& rem_nics,
    const std::vector<uint32_t>& my_src_for_rem,
    const std::vector<uint32_t>& rem_src_for_loc)
{
    std::vector<PairedRailSpec> specs;
    std::vector<bool> used_loc(loc_nics.size(), false);
    std::vector<bool> used_rem(rem_nics.size(), false);

    for (size_t i = 0; i < loc_nics.size(); ++i) {
        if (used_loc[i] || loc_nics[i].ipv4 == 0u) continue;
        for (size_t j = 0; j < rem_nics.size(); ++j) {
            if (used_rem[j] || rem_nics[j].ipv4 == 0u) continue;
            if (j < my_src_for_rem.size() && i < rem_src_for_loc.size() &&
                my_src_for_rem[j] == loc_nics[i].ipv4 &&
                rem_src_for_loc[i] == rem_nics[j].ipv4) {
                used_loc[i] = true;
                used_rem[j] = true;
                uint32_t lo_ip = (my_rank < peer_rank) ? loc_nics[i].ipv4 : rem_nics[j].ipv4;
                uint32_t hi_ip = (my_rank < peer_rank) ? rem_nics[j].ipv4 : loc_nics[i].ipv4;
                specs.push_back({loc_nics[i].hca_name, lo_ip, hi_ip});
                break;
            }
        }
    }

    std::sort(specs.begin(), specs.end(), [](const PairedRailSpec& a, const PairedRailSpec& b) {
        if (a.sort_key_lo_rank_ip != b.sort_key_lo_rank_ip) return a.sort_key_lo_rank_ip < b.sort_key_lo_rank_ip;
        return a.sort_key_hi_rank_ip < b.sort_key_hi_rank_ip;
    });
    if (specs.size() > static_cast<size_t>(kMaxRails)) specs.resize(kMaxRails);

    std::vector<std::string> out;
    out.reserve(specs.size());
    for (const auto& s : specs) out.push_back(s.local_hca);
    return out;
}

static std::vector<std::string> pair_peer_rails(
    uint32_t my_rank, uint32_t peer_rank,
    const std::vector<NicWire>& loc_nics,
    const std::vector<NicWire>& rem_nics,
    const std::vector<uint32_t>& my_src_for_rem,
    const std::vector<uint32_t>& rem_src_for_loc)
{
    auto direct = pair_peer_rails_direct(my_rank, peer_rank, loc_nics, rem_nics);
    if (!direct.empty()) return direct;
    return pair_peer_rails_routed(my_rank, peer_rank, loc_nics, rem_nics, my_src_for_rem, rem_src_for_loc);
}

enum class SrcSlab : uint8_t {
    Send    = 0,
    RecvCw  = 1,
    RecvCcw = 2,
};

struct Rail {
    std::string         dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_td*      td  = nullptr;
    struct ibv_pd*      parent_pd = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send[kRingSlots]{};
    struct ibv_mr*      mr_recv[kRingSlots][kMaxPeers]{};
    QpWire              local{};
    QpWire              remote{};
    int                 gid_idx = 0;
    uint32_t            max_inline = 256;
    uint32_t            negotiated_mtu = 4096;
    uint32_t            send_cnt = 0;
    int                 pending_send = 0;
    uint64_t            init_pkt_seq_err = 0;
    uint64_t            init_roce_retrans = 0;
    const std::atomic<bool>* rail_stop_flag = nullptr;

    bool init_local(const std::string& name,
                    void* h_send[kRingSlots],
                    void* h_recv[kRingSlots][kMaxPeers],
                    size_t alloc_bytes, uint32_t active_peers,
                    uint32_t rank, uint32_t salt)
    {
        dev_name = name;
        int n = 0;
        struct ibv_device** list = ibv_get_device_list(&n);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < n; ++i) {
            if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;
        init_pkt_seq_err  = read_ib_hw_counter(dev_name, "packet_seq_err");
        init_roce_retrans = read_ib_hw_counter(dev_name, "roce_adp_retrans");
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;

        struct ibv_td_init_attr td_attr{};
        td = ibv_alloc_td(ctx, &td_attr);
        if (td) {
            struct ibv_parent_domain_init_attr pda{};
            pda.pd = pd; pda.td = td;
            parent_pd = ibv_alloc_parent_domain(ctx, &pda);
        }
        struct ibv_pd* qp_pd = parent_pd ? parent_pd : pd;
        for (uint32_t inl : {512u, 256u}) {
            struct ibv_qp_init_attr_ex qex{};
            qex.send_cq = cq; qex.recv_cq = cq; qex.qp_type = IBV_QPT_RC;
            qex.cap.max_send_wr = 128; qex.cap.max_recv_wr = 16;
            qex.cap.max_send_sge = 1;  qex.cap.max_recv_sge = 1;
            qex.cap.max_inline_data = inl;
            qex.comp_mask = IBV_QP_INIT_ATTR_PD;
            qex.pd = qp_pd;
            qp = ibv_create_qp_ex(ctx, &qex);
            if (qp) { max_inline = std::min(inl, qex.cap.max_inline_data); break; }
        }
        if (!qp) {
            struct ibv_qp_init_attr qinit{};
            qinit.send_cq = cq; qinit.recv_cq = cq; qinit.qp_type = IBV_QPT_RC;
            qinit.cap.max_send_wr = 128; qinit.cap.max_recv_wr = 16;
            qinit.cap.max_send_sge = 1;  qinit.cap.max_recv_sge = 1;
            qinit.cap.max_inline_data = 256;
            qp = ibv_create_qp(pd, &qinit);
            if (qp) max_inline = std::min(256u, qinit.cap.max_inline_data);
        }
        if (!qp) return false;

        const int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
#ifdef IBV_ACCESS_RELAXED_ORDERING
        const int acc_send = acc | IBV_ACCESS_RELAXED_ORDERING;
#else
        const int acc_send = acc;
#endif
        for (int s = 0; s < kRingSlots; ++s) {
            mr_send[s] = ibv_reg_mr(pd, h_send[s], alloc_bytes, acc_send);
            if (!mr_send[s] && acc_send != acc) mr_send[s] = ibv_reg_mr(pd, h_send[s], alloc_bytes, acc);
            if (!mr_send[s]) return false;
            for (uint32_t p = 0; p < active_peers; ++p) {
                /* Keep RX MRs strictly ordered so inline RDMA trailer tags NEVER overtake payload! */
                mr_recv[s][p] = ibv_reg_mr(pd, h_recv[s][p], alloc_bytes, acc);
                if (!mr_recv[s][p]) return false;
            }
        }

        gid_idx = select_rocev2_gid(ctx, 1);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = acc;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }

        const uint32_t ent = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(::getpid()) << 9));
        local.qpn = qp->qp_num;
        local.psn = (0x202600u + rank * 41u + salt * 17u + (ent & 0xFFFFu)) & 0xFFFFFFu;
        local.lid = pattr.lid;
        local.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        std::memcpy(local.gid, gid.raw, 16);
        for (int s = 0; s < kRingSlots; ++s) {
            for (uint32_t p = 0; p < active_peers; ++p) {
                local.rkey_recv[s][p]  = mr_recv[s][p]->rkey;
                local.raddr_recv[s][p] = reinterpret_cast<uint64_t>(h_recv[s][p]);
            }
        }
        return true;
    }

    bool connect_remote(const QpWire& rem) {
        remote = rem;
        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        uint16_t neg = std::min(local.mtu_code, rem.mtu_code);
        negotiated_mtu = mtu_code_to_bytes(neg);
        attr.path_mtu = static_cast<enum ibv_mtu>(neg);
        attr.dest_qp_num = rem.qpn;
        attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        const int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                             IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                             IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 18;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local.psn;
        attr.max_rd_atomic = 1;
        const int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                             IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        return ibv_modify_qp(qp, &attr, rts_mask) == 0;
    }

    bool poll_send_cq() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                uint64_t seq_err = read_ib_hw_counter(dev_name, "packet_seq_err") - init_pkt_seq_err;
                uint64_t retrans = read_ib_hw_counter(dev_name, "roce_adp_retrans") - init_roce_retrans;
                std::fprintf(stderr, "[spark_roce] RDMA WC error=%d on %s (active_mtu=%u, packet_seq_err_delta=%llu, roce_adp_retrans_delta=%llu)\n",
                             static_cast<int>(wc[i].status), dev_name.c_str(), negotiated_mtu,
                             static_cast<unsigned long long>(seq_err), static_cast<unsigned long long>(retrans));
                return false;
            }
            if (pending_send > 0) --pending_send;
        }
        return true;
    }

    bool drain_sends(const std::atomic<bool>& stop_flag) {
        const int64_t timeout_ms = roce_collective_timeout_ms();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t spins = 0;
        while (pending_send > 0) {
            if (stop_flag.load(std::memory_order_relaxed)) return false;
            if (!poll_send_cq()) return false;
            cpu_relax();
            if ((++spins & 65535ULL) == 0ULL) {
                if (std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                    return false;
                }
            }
        }
        return true;
    }

    /* Chained 2-WR Lock-Free RDMA_WRITE (payload) + Inline 8B RDMA_WRITE (monotonic trailer tag) */
    bool post_write_2wr_trailer(
        SrcSlab src_kind, int slot, size_t src_off,
        int dst_peer, size_t dst_off, size_t len,
        size_t tr_byte_off, uint64_t tr_tag, bool force_signal = false,
        const std::atomic<bool>* stop_flag = nullptr)
    {
        const std::atomic<bool>* eff_stop = stop_flag ? stop_flag : rail_stop_flag;
        const int64_t timeout_ms = roce_collective_timeout_ms();
        auto t_spin = std::chrono::steady_clock::now();
        uint64_t spins = 0;
        while (pending_send >= 24) {
            if (eff_stop && eff_stop->load(std::memory_order_relaxed)) return false;
            if (!poll_send_cq()) return false;
            cpu_relax();
            if ((++spins & 65535ULL) == 0ULL &&
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_spin).count() >= timeout_ms) {
                return false;
            }
        }
        struct ibv_mr* smr = (src_kind == SrcSlab::Send)   ? mr_send[slot]
                           : (src_kind == SrcSlab::RecvCw) ? mr_recv[slot][0]
                                                           : mr_recv[slot][1];
        struct ibv_sge sge[2]{};
        struct ibv_send_wr wr[2]{}, *bad = nullptr;

        if (len > 0) {
            sge[0].addr   = reinterpret_cast<uint64_t>(smr->addr) + src_off;
            sge[0].length = static_cast<uint32_t>(len);
            sge[0].lkey   = smr->lkey;
            wr[0].sg_list = &sge[0];
            wr[0].num_sge = 1;
        } else {
            wr[0].sg_list = nullptr;
            wr[0].num_sge = 0;
        }
        wr[0].wr_id = 0x1000ULL;
        wr[0].opcode = IBV_WR_RDMA_WRITE;
        wr[0].send_flags = (len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
        wr[0].wr.rdma.remote_addr = remote.raddr_recv[slot][dst_peer] + dst_off;
        wr[0].wr.rdma.rkey        = remote.rkey_recv[slot][dst_peer];
        wr[0].next = &wr[1];

        sge[1].addr   = reinterpret_cast<uint64_t>(&tr_tag);
        sge[1].length = sizeof(uint64_t);
        sge[1].lkey   = 0;
        wr[1].wr_id   = 0x1001ULL;
        wr[1].sg_list = &sge[1];
        wr[1].num_sge = 1;
        wr[1].opcode  = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        /* Signal 1-in-8 on small <=16 KiB single-rail decode, ALWAYS on >16 KiB dual-rail payloads or wrap slot! */
        const bool sig = force_signal || (len > kDualRailMinBytes) || ((send_cnt & 7u) == 0u);
        wr[1].send_flags = static_cast<unsigned int>(IBV_SEND_INLINE) |
                           (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u);
        wr[1].wr.rdma.remote_addr = remote.raddr_recv[slot][dst_peer] + tr_byte_off;
        wr[1].wr.rdma.rkey        = remote.rkey_recv[slot][dst_peer];
        wr[1].next = nullptr;

        struct ibv_send_wr* head_wr = (len > 0) ? &wr[0] : &wr[1];
        if (ibv_post_send(qp, head_wr, &bad) != 0) return false;
        if (sig) ++pending_send;
        return true;
    }

    void destroy() {
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kRingSlots; ++s) {
            if (mr_send[s]) { ibv_dereg_mr(mr_send[s]); mr_send[s] = nullptr; }
            for (int p = 0; p < kMaxPeers; ++p) {
                if (mr_recv[s][p]) { ibv_dereg_mr(mr_recv[s][p]); mr_recv[s][p] = nullptr; }
            }
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (parent_pd) { ibv_dealloc_pd(parent_pd); parent_pd = nullptr; }
        if (td) { ibv_dealloc_td(td); td = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }
};

static inline uint32_t active_rails_for_len(uint32_t num_rails, size_t len) noexcept {
    return (len <= kDualRailMinBytes || num_rails <= 1u) ? 1u : num_rails;
}

static inline uint32_t active_rails_for_chunk(uint32_t num_rails, size_t chunk_len, size_t total_len) noexcept {
    if (num_rails <= 1u) return 1u;
    if (chunk_len > kDualRailMinBytes) return num_rails;
    return (total_len > kDualRailMinBytes && chunk_len >= 8192ULL) ? num_rails : 1u;
}

static bool post_striped_2wr_off_n(
    Rail* rails, uint32_t used,
    SrcSlab src_kind, int slot, size_t src_base_off,
    int dst_peer, size_t dst_base_off, size_t len, size_t buf_bytes, uint32_t tr_slot0, uint64_t tag, bool force_sig)
{
    if (used <= 1u) {
        const size_t tr_off = buf_bytes + static_cast<size_t>(tr_slot0) * 64ULL;
        return rails[0].post_write_2wr_trailer(src_kind, slot, src_base_off, dst_peer, dst_base_off, len, tr_off, tag, force_sig);
    }
    const size_t chunk = ((len / used) + 63ULL) & ~63ULL;
    for (uint32_t r = 0; r < used; ++r) {
        const size_t sub_off = static_cast<size_t>(r) * chunk;
        const size_t sub_len = (sub_off < len) ? std::min(chunk, len - sub_off) : 0ULL;
        const size_t tr_off  = buf_bytes + static_cast<size_t>(tr_slot0 + r) * 64ULL;
        if (!rails[r].post_write_2wr_trailer(
                src_kind, slot, src_base_off + sub_off, dst_peer, dst_base_off + sub_off, sub_len, tr_off, tag, force_sig)) {
            return false;
        }
    }
    return true;
}

static bool post_striped_2wr_off(
    Rail* rails, uint32_t num_rails,
    SrcSlab src_kind, int slot, size_t src_base_off,
    int dst_peer, size_t dst_base_off, size_t len, size_t buf_bytes, uint32_t tr_slot0, uint64_t tag, bool force_sig)
{
    return post_striped_2wr_off_n(
        rails, active_rails_for_len(num_rails, len),
        src_kind, slot, src_base_off, dst_peer, dst_base_off, len, buf_bytes, tr_slot0, tag, force_sig);
}

static bool post_striped_2wr(
    Rail* rails, uint32_t num_rails,
    SrcSlab src_kind, int slot, size_t base_off,
    int dst_peer, size_t len, size_t buf_bytes, uint32_t tr_slot0, uint64_t tag, bool force_sig)
{
    return post_striped_2wr_off(rails, num_rails, src_kind, slot, base_off, dst_peer, base_off, len, buf_bytes, tr_slot0, tag, force_sig);
}

static inline bool trailers_ready_nonblocking(
    const void* recv_slab, size_t buf_bytes, uint32_t tr_slot0, uint32_t n_rails, uint64_t expected_tag) noexcept
{
    const uint8_t* base = static_cast<const uint8_t*>(recv_slab) + buf_bytes;
    for (uint32_t r = 0; r < n_rails; ++r) {
        const uint64_t* tp = reinterpret_cast<const uint64_t*>(base + static_cast<size_t>(tr_slot0 + r) * 64ULL);
        if (__atomic_load_n(tp, __ATOMIC_ACQUIRE) != expected_tag) return false;
    }
    return true;
}

enum class Tp3Topology : uint8_t {
    None  = 0,
    Ring  = 1,
    Chain = 2,
};

static uint32_t parse_tp3_mode_env() {
    const char* env = std::getenv("BE_ROCE_TP3_MODE");
    if (!env || !env[0]) return 0u; /* auto */
    if (std::strcmp(env, "chain") == 0 || std::strcmp(env, "CHAIN") == 0) return 1u;
    if (std::strcmp(env, "ring")  == 0 || std::strcmp(env, "RING")  == 0) return 2u;
    return 0u; /* auto */
}

} // namespace

struct be_roce_comm {
    uint32_t       rank = 0;
    uint32_t       world_size = 1;
    uint32_t       active_peers = 0;
    uint32_t       num_cw_rails = 0;
    uint32_t       num_ccw_rails = 0;
    Tp3Topology    tp3_topo = Tp3Topology::None;
    uint32_t       tp3_relay_rank = 0xFFFFFFFFu;
    bool           tp3_has_routed_edge = false;
    size_t         buf_bytes = 0;
    size_t         alloc_bytes = 0;

    void*          h_send[kRingSlots]{};
    void*          d_send[kRingSlots]{};
    void*          h_recv[kRingSlots][kMaxPeers]{};
    void*          d_recv[kRingSlots][kMaxPeers]{};

    BeRoceGpuCtx*  h_ctx = nullptr;
    BeRoceGpuCtx*  d_ctx = nullptr;
    uint32_t*      d_bar = nullptr;
    uint32_t       pipe_next_slot = 0;
    cudaEvent_t    ev{};
    void*          d_agv_in = nullptr;
    size_t         d_agv_in_cap = 0;
    void*          d_agv_out = nullptr;
    size_t         d_agv_out_cap = 0;
    float*         d_rs4_pack = nullptr;
    size_t         d_rs4_pack_cap = 0;

    Rail           cw_rails[kMaxRails];
    Rail           ccw_rails[kMaxRails];
    bool           slot_ever_used[kRingSlots]{false, false, false, false};

    std::atomic<bool> stop_proxy{false};
    std::atomic<bool> stop_watcher{false};
    std::thread       proxy_thread;
    std::thread       watcher_thread;
    int               ctrl_fds[kMaxWorld]{-1, -1, -1, -1};
    int               wake_pipe[2]{-1, -1};

    void watcher_loop() {
        struct pollfd pfds[kMaxWorld + 1];
        int peer_ranks[kMaxWorld];
        int nfds = 0;
        if (wake_pipe[0] >= 0) {
            pfds[nfds].fd = wake_pipe[0];
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            ++nfds;
        }
        const int first_peer_idx = nfds;
        for (int i = 0; i < kMaxWorld; ++i) {
            if (ctrl_fds[i] >= 0) {
                pfds[nfds].fd = ctrl_fds[i];
                pfds[nfds].events = POLLIN
#ifdef POLLRDHUP
                                  | POLLRDHUP
#endif
                                  ;
                pfds[nfds].revents = 0;
                peer_ranks[nfds - first_peer_idx] = i;
                ++nfds;
            }
        }
        if (nfds <= first_peer_idx) return;

        auto last_hb = std::chrono::steady_clock::now();
        const int sflags = MSG_DONTWAIT
#ifdef MSG_NOSIGNAL
                         | MSG_NOSIGNAL
#endif
                         ;

        while (!stop_watcher.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_hb).count() >= 500) {
                last_hb = now;
                const char hb = 'H';
                for (int i = first_peer_idx; i < nfds; ++i) {
                    ssize_t sw = ::send(pfds[i].fd, &hb, 1, sflags);
                    (void)sw;
                }
            }
            for (int i = 0; i < nfds; ++i) pfds[i].revents = 0;
            int rc = ::poll(pfds, static_cast<nfds_t>(nfds), 250);
            if (stop_watcher.load(std::memory_order_acquire)) break;
            if (rc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (rc == 0) continue;
            if (first_peer_idx > 0 && (pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
                break; /* clean shutdown wakeup */
            }
            bool peer_lost = false;
            bool clean_bye = false;
            int lost_rank = -1;
            short lost_revents = 0;
            int lost_so_err = 0;
            for (int i = first_peer_idx; i < nfds; ++i) {
                const short ev = pfds[i].revents;
                if (ev == 0) continue;
                bool dead = (ev & (POLLERR | POLLNVAL)) != 0;
                if (dead) {
                    socklen_t sl = sizeof(lost_so_err);
                    (void)::getsockopt(pfds[i].fd, SOL_SOCKET, SO_ERROR, &lost_so_err, &sl);
                }
                if (!dead && (ev & (POLLIN | POLLHUP
#ifdef POLLRDHUP
                                  | POLLRDHUP
#endif
                                   )) != 0) {
                    char buf[64];
                    ssize_t n = ::recv(pfds[i].fd, buf, sizeof(buf), MSG_DONTWAIT);
                    if (n > 0) {
                        for (ssize_t k = 0; k < n; ++k) {
                            if (buf[k] == 'Q') {
                                peer_lost = true;
                                clean_bye = true;
                                lost_rank = peer_ranks[i - first_peer_idx];
                                lost_revents = ev;
                                break;
                            }
                        }
                        if (clean_bye) break;
                        /* Heartbeat 'H' bytes received: peer is alive unless peer also closed write half! */
                        if ((ev & POLLHUP) != 0
#ifdef POLLRDHUP
                            || (ev & POLLRDHUP) != 0
#endif
                        ) {
                            dead = true;
                        }
                    } else if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                        dead = true;
                        if (n < 0) lost_so_err = errno;
                    } else if ((ev & POLLHUP) != 0
#ifdef POLLRDHUP
                               || (ev & POLLRDHUP) != 0
#endif
                    ) {
                        dead = true;
                    }
                }
                if (dead) {
                    peer_lost = true;
                    lost_rank = peer_ranks[i - first_peer_idx];
                    lost_revents = ev;
                    break;
                }
            }
            if (peer_lost) {
                if (!stop_watcher.load(std::memory_order_acquire)) {
                    if (!clean_bye) {
                        std::fprintf(stderr,
                                     "[spark_roce] rank=%u/%u WATCHDOG: peer rank=%d TCP link lost (revents=0x%x so_err=%d); faulting immediately\n",
                                     rank, world_size, lost_rank,
                                     static_cast<unsigned>(static_cast<uint16_t>(lost_revents)), lost_so_err);
                    }
                    if (h_ctx) {
                        __atomic_store_n(const_cast<uint32_t*>(&h_ctx->fault), 1u, __ATOMIC_RELEASE);
                    }
                    stop_proxy.store(true, std::memory_order_release);
                    /* Propagate peer-loss / teardown across the bootstrap star so sibling workers exit in < 1 ms too! */
                    const char bye_byte = 'Q';
                    for (int i = 0; i < kMaxWorld; ++i) {
                        if (i != lost_rank && ctrl_fds[i] >= 0) {
                            if (clean_bye) {
                                ssize_t sw = ::send(ctrl_fds[i], &bye_byte, 1, sflags);
                                (void)sw;
                            }
                            (void)::shutdown(ctrl_fds[i], SHUT_RDWR);
                        }
                    }
                }
                break;
            }
        }
    }

    const Rail* first_rail() const noexcept {
        if (num_cw_rails > 0u)  return &cw_rails[0];
        if (num_ccw_rails > 0u) return &ccw_rails[0];
        return nullptr;
    }

    bool drain_all_sends() {
        for (uint32_t r = 0; r < num_cw_rails; ++r) {
            if (!cw_rails[r].drain_sends(stop_proxy)) return false;
        }
        for (uint32_t r = 0; r < num_ccw_rails; ++r) {
            if (!ccw_rails[r].drain_sends(stop_proxy)) return false;
        }
        return true;
    }

    /* Executes full lock-free 2-WR RDMA exchange + concurrent CW/CCW RX trailer poll before releasing cpu_done_seq */
    bool execute_ring_step(int slot, size_t nbytes, uint64_t seq) {
        slot_ever_used[slot] = true;
        /* Drain sends on wrap slot 3, AND on half-ring slot 1 for large pipelined slices (>= 128 KiB)
         * so PIPE-4 rolling slot reuse can NEVER overwrite d_send while CX7 DMA still reads it. */
        const bool is_wrap_slot = (slot == (kRingSlots - 1));
        const bool force_sig = is_wrap_slot || (slot == 1 && nbytes >= 131072ULL);
        const uint64_t tag = kRoceTrailerMagic | seq;
        const auto t0 = std::chrono::steady_clock::now();

        auto finish_step = [&]() -> bool {
            if (force_sig) {
                if (!drain_all_sends()) return false;
            }
            dma_fence();
            return true;
        };

        static const bool env_timeout_set = []() {
            const char* v = std::getenv("BE_ROCE_TIMEOUT_MS");
            return v != nullptr && v[0] != '\0';
        }();
        const int64_t timeout_ms = (nbytes == 64ULL && !env_timeout_set) ? 1200000 : roce_collective_timeout_ms();
        auto check_timeout = [&](uint64_t& spins) -> bool {
            if (stop_proxy.load(std::memory_order_relaxed)) return false;
            cpu_relax();
            if ((++spins & 63ULL) == 0ULL) {
                for (uint32_t r = 0; r < num_cw_rails; ++r)  if (!cw_rails[r].poll_send_cq()) return false;
                for (uint32_t r = 0; r < num_ccw_rails; ++r) if (!ccw_rails[r].poll_send_cq()) return false;
                if ((spins & 65535ULL) == 0ULL &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                    return false;
                }
            }
            return true;
        };

        if (world_size == 2u) {
            const uint32_t cw_used = active_rails_for_len(num_cw_rails, nbytes);
            if (!post_striped_2wr(cw_rails, num_cw_rails, SrcSlab::Send, slot, 0ULL, 0, nbytes, buf_bytes, 0u, tag, force_sig)) {
                return false;
            }
            uint64_t spins = 0;
            while (!trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, cw_used, tag)) {
                if (!check_timeout(spins)) return false;
            }
            return finish_step();
        }

        if (world_size == 3u) {
            if (tp3_topo == Tp3Topology::Chain) {
                /* Switchless 3-Node Open-Chain: L <-> H <-> R (H = tp3_relay_rank, L = (H+2)%3, R = (H+1)%3).
                 * Delivers CW=(rank+1)%3 into h_recv[slot][0] and CCW=(rank+2)%3 into h_recv[slot][1]
                 * so ALL GPU kernels remain 100% topology-agnostic and 0-ULP ((r0+r1)+r2) deterministic! */
                const uint32_t H = tp3_relay_rank;
                const uint32_t L = (H + 2u) % 3u;
                const uint32_t R = (H + 1u) % 3u;

                if (nbytes < 32768ULL) {
                    /* Small messages (< 32 KiB): 1-shot concurrent send to H + H simultaneous own-send & inline relay! */
                    if (rank == L) {
                        const uint32_t u = active_rails_for_len(num_cw_rails, nbytes);
                        if (!post_striped_2wr_off_n(cw_rails, u, SrcSlab::Send, slot, 0ULL, 1, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) {
                            return false;
                        }
                        bool got_h = false, got_r = false;
                        uint64_t spins = 0;
                        while (!got_h || !got_r) {
                            if (!got_h && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u, tag)) got_h = true;
                            if (!got_r && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u, tag)) got_r = true;
                            if (!got_h || !got_r) { if (!check_timeout(spins)) return false; }
                        }
                        return finish_step();
                    } else if (rank == R) {
                        const uint32_t u = active_rails_for_len(num_ccw_rails, nbytes);
                        if (!post_striped_2wr_off_n(ccw_rails, u, SrcSlab::Send, slot, 0ULL, 0, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) {
                            return false;
                        }
                        bool got_l = false, got_h = false;
                        uint64_t spins = 0;
                        while (!got_l || !got_h) {
                            if (!got_l && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u, tag)) got_l = true;
                            if (!got_h && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u, tag)) got_h = true;
                            if (!got_l || !got_h) { if (!check_timeout(spins)) return false; }
                        }
                        return finish_step();
                    } else {
                        /* Hub rank H: send own payload to BOTH L and R at t=0, relay each endpoint inline upon arrival! */
                        const uint32_t u_rh = active_rails_for_len(num_cw_rails,  nbytes);
                        const uint32_t u_lh = active_rails_for_len(num_ccw_rails, nbytes);
                        if (!post_striped_2wr_off_n(ccw_rails, u_lh, SrcSlab::Send, slot, 0ULL, 0, 0ULL, nbytes, buf_bytes, 0u, tag, false)) return false;
                        if (!post_striped_2wr_off_n(cw_rails,  u_rh, SrcSlab::Send, slot, 0ULL, 1, 0ULL, nbytes, buf_bytes, 0u, tag, false)) return false;
                        bool got_l = false, got_r = false;
                        uint64_t spins = 0;
                        while (!got_l || !got_r) {
                            if (!got_l && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_lh, tag)) {
                                got_l = true;
                                dma_fence();
                                if (!post_striped_2wr_off_n(cw_rails, u_rh, SrcSlab::RecvCcw, slot, 0ULL, 0, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) {
                                    return false;
                                }
                            }
                            if (!got_r && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_rh, tag)) {
                                got_r = true;
                                dma_fence();
                                if (!post_striped_2wr_off_n(ccw_rails, u_lh, SrcSlab::RecvCw, slot, 0ULL, 1, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) {
                                    return false;
                                }
                            }
                            if (!got_l || !got_r) { if (!check_timeout(spins)) return false; }
                        }
                        return finish_step();
                    }
                }

                /* Large messages (>= 32 KiB) on Switchless Open-Chain: P=2 (>=32K) / P=4 (>=256K) pipelined relay!
                 * H saturates H->L and H->R with its own payload during [0..T] while L/R stream P chunks into H;
                 * H queues each relay chunk immediately upon arrival so H->L and H->R stay 100% full for [0..2T]! */
                const uint32_t P = (nbytes >= 262144ULL) ? 4u : 2u;
                size_t c_off[4]{}, c_len[4]{};
                const size_t base_c = ((nbytes / P) + 63ULL) & ~63ULL;
                uint32_t active_p = 0u;
                for (uint32_t p = 0; p < P; ++p) {
                    c_off[p] = static_cast<size_t>(p) * base_c;
                    c_len[p] = (c_off[p] < nbytes) ? std::min(base_c, nbytes - c_off[p]) : 0ULL;
                    if (c_len[p] > 0ULL) ++active_p;
                }
                if (rank == L) {
                    const uint32_t u_full = active_rails_for_len(num_cw_rails, nbytes);
                    for (uint32_t p = 0; p < P; ++p) {
                        if (c_len[p] == 0ULL) continue;
                        const uint32_t up = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                        const bool sig_p = force_sig && (p + 1u == active_p);
                        if (!post_striped_2wr_off_n(cw_rails, up, SrcSlab::Send, slot, c_off[p], 1, c_off[p], c_len[p], buf_bytes, p * 4u, tag, sig_p)) {
                            return false;
                        }
                    }
                    bool got_h = false;
                    bool got_r_p[4]{};
                    uint32_t rem_r = active_p;
                    for (uint32_t p = 0; p < P; ++p) if (c_len[p] == 0ULL) got_r_p[p] = true;
                    uint64_t spins = 0;
                    while (!got_h || rem_r > 0u) {
                        bool prog = false;
                        if (!got_h && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_full, tag)) {
                            got_h = true; prog = true;
                        }
                        for (uint32_t p = 0; p < P; ++p) {
                            if (!got_r_p[p]) {
                                const uint32_t up = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                                if (trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, p * 4u, up, tag)) {
                                    got_r_p[p] = true; --rem_r; prog = true;
                                }
                            }
                        }
                        if (!prog && !check_timeout(spins)) return false;
                    }
                    return finish_step();
                } else if (rank == R) {
                    const uint32_t u_full = active_rails_for_len(num_ccw_rails, nbytes);
                    for (uint32_t p = 0; p < P; ++p) {
                        if (c_len[p] == 0ULL) continue;
                        const uint32_t up = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                        const bool sig_p = force_sig && (p + 1u == active_p);
                        if (!post_striped_2wr_off_n(ccw_rails, up, SrcSlab::Send, slot, c_off[p], 0, c_off[p], c_len[p], buf_bytes, p * 4u, tag, sig_p)) {
                            return false;
                        }
                    }
                    bool got_h = false;
                    bool got_l_p[4]{};
                    uint32_t rem_l = active_p;
                    for (uint32_t p = 0; p < P; ++p) if (c_len[p] == 0ULL) got_l_p[p] = true;
                    uint64_t spins = 0;
                    while (!got_h || rem_l > 0u) {
                        bool prog = false;
                        if (!got_h && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_full, tag)) {
                            got_h = true; prog = true;
                        }
                        for (uint32_t p = 0; p < P; ++p) {
                            if (!got_l_p[p]) {
                                const uint32_t up = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                                if (trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, p * 4u, up, tag)) {
                                    got_l_p[p] = true; --rem_l; prog = true;
                                }
                            }
                        }
                        if (!prog && !check_timeout(spins)) return false;
                    }
                    return finish_step();
                } else {
                    const uint32_t u_rh_full = active_rails_for_len(num_cw_rails,  nbytes);
                    const uint32_t u_lh_full = active_rails_for_len(num_ccw_rails, nbytes);
                    if (!post_striped_2wr_off_n(ccw_rails, u_lh_full, SrcSlab::Send, slot, 0ULL, 0, 0ULL, nbytes, buf_bytes, 0u, tag, false)) return false;
                    if (!post_striped_2wr_off_n(cw_rails,  u_rh_full, SrcSlab::Send, slot, 0ULL, 1, 0ULL, nbytes, buf_bytes, 0u, tag, false)) return false;
                    bool got_l_p[4]{}, got_r_p[4]{};
                    uint32_t rem_l = active_p, rem_r = active_p;
                    for (uint32_t p = 0; p < P; ++p) {
                        if (c_len[p] == 0ULL) { got_l_p[p] = got_r_p[p] = true; }
                    }
                    uint64_t spins = 0;
                    while (rem_l > 0u || rem_r > 0u) {
                        bool prog = false;
                        for (uint32_t p = 0; p < P; ++p) {
                            if (!got_l_p[p]) {
                                const uint32_t up_lh = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                                if (trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, p * 4u, up_lh, tag)) {
                                    got_l_p[p] = true; --rem_l; prog = true;
                                    dma_fence();
                                    const uint32_t up_rh = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                                    if (!post_striped_2wr_off_n(cw_rails, up_rh, SrcSlab::RecvCcw, slot, c_off[p], 0, c_off[p], c_len[p], buf_bytes, p * 4u, tag, force_sig && (rem_l == 0u))) {
                                        return false;
                                    }
                                }
                            }
                            if (!got_r_p[p]) {
                                const uint32_t up_rh = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                                if (trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, p * 4u, up_rh, tag)) {
                                    got_r_p[p] = true; --rem_r; prog = true;
                                    dma_fence();
                                    const uint32_t up_lh = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                                    if (!post_striped_2wr_off_n(ccw_rails, up_lh, SrcSlab::RecvCw, slot, c_off[p], 1, c_off[p], c_len[p], buf_bytes, p * 4u, tag, force_sig && (rem_r == 0u))) {
                                        return false;
                                    }
                                }
                            }
                        }
                        if (!prog && !check_timeout(spins)) return false;
                    }
                    return finish_step();
                }
            }

            /* Closed 3-Ring (direct triangle OR verified L3 RoCEv2 GID reachability): 1-hop full-duplex! */
            const uint32_t cw_used  = active_rails_for_len(num_cw_rails,  nbytes);
            const uint32_t ccw_used = active_rails_for_len(num_ccw_rails, nbytes);
            if (!post_striped_2wr(cw_rails,  num_cw_rails,  SrcSlab::Send, slot, 0ULL, 1, nbytes, buf_bytes, 0u, tag, force_sig)) return false;
            if (!post_striped_2wr(ccw_rails, num_ccw_rails, SrcSlab::Send, slot, 0ULL, 0, nbytes, buf_bytes, 0u, tag, force_sig)) return false;
            bool got_cw = false, got_ccw = false;
            uint64_t spins = 0;
            while (!got_cw || !got_ccw) {
                if (!got_cw  && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, cw_used,  tag)) got_cw  = true;
                if (!got_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, ccw_used, tag)) got_ccw = true;
                if (!got_cw || !got_ccw) {
                    if (!check_timeout(spins)) return false;
                }
            }
            return finish_step();
        }

        /* W == 4 Switchless 2-Hop Ring:
         * - For nbytes >= 32 KiB: True Relay-First P=2 (>=32K) / P=4 (>=256K) pipelining!
         *   Posts relayed chunks (even on CW, odd on CCW) FIRST so Hop-2 fires at t=T/P with ZERO tail bubble!
         * - For small messages (< 32 KiB): 1-shot concurrent CW/CCW Hop-1 + immediate Hop-2 relay. */
        if (nbytes >= 32768ULL) {
            const uint32_t P = (nbytes >= 262144ULL) ? 4u : 2u;
            size_t c_off[4]{}, c_len[4]{};
            const size_t base_c = ((nbytes / P) + 63ULL) & ~63ULL;
            for (uint32_t p = 0; p < P; ++p) {
                c_off[p] = static_cast<size_t>(p) * base_c;
                c_len[p] = (c_off[p] < nbytes) ? std::min(base_c, nbytes - c_off[p]) : 0ULL;
            }
            /* Relay-First pass 1: CW sends even chunks (0, 2); CCW sends odd chunks (1, 3) */
            for (uint32_t p = 0; p < P; ++p) {
                if (c_len[p] == 0ULL) continue;
                if ((p & 1u) == 0u) {
                    const uint32_t u = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                    if (!post_striped_2wr_off_n(cw_rails, u, SrcSlab::Send, slot, c_off[p], 1, c_off[p], c_len[p], buf_bytes, p * 4u, tag, false)) return false;
                } else {
                    const uint32_t u = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                    if (!post_striped_2wr_off_n(ccw_rails, u, SrcSlab::Send, slot, c_off[p], 0, c_off[p], c_len[p], buf_bytes, p * 4u, tag, false)) return false;
                }
            }
            /* Relay-First pass 2: CW sends odd chunks (1, 3); CCW sends even chunks (0, 2) */
            for (uint32_t p = 0; p < P; ++p) {
                if (c_len[p] == 0ULL) continue;
                const bool sig_p = force_sig && (p + 2u >= P);
                if ((p & 1u) == 1u) {
                    const uint32_t u = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                    if (!post_striped_2wr_off_n(cw_rails, u, SrcSlab::Send, slot, c_off[p], 1, c_off[p], c_len[p], buf_bytes, p * 4u, tag, sig_p)) return false;
                } else {
                    const uint32_t u = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                    if (!post_striped_2wr_off_n(ccw_rails, u, SrcSlab::Send, slot, c_off[p], 0, c_off[p], c_len[p], buf_bytes, p * 4u, tag, sig_p)) return false;
                }
            }
            bool got_cw_p[4]{}, got_ccw_p[4]{}, got_opp_p[4]{};
            uint32_t rem_cw = 0, rem_ccw = 0, rem_opp = 0;
            for (uint32_t p = 0; p < P; ++p) {
                if (c_len[p] > 0ULL) { ++rem_cw; ++rem_ccw; ++rem_opp; }
                else { got_cw_p[p] = got_ccw_p[p] = got_opp_p[p] = true; }
            }
            uint64_t spins = 0;
            while (rem_cw > 0 || rem_ccw > 0 || rem_opp > 0) {
                bool progressed = false;
                for (uint32_t p = 0; p < P; ++p) {
                    if (!got_ccw_p[p]) {
                        const uint32_t u = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                        if (trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, p * 4u, u, tag)) {
                            got_ccw_p[p] = true; --rem_ccw; progressed = true;
                            if ((p & 1u) == 0u) {
                                dma_fence();
                                const uint32_t u_out = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                                if (!post_striped_2wr_off_n(cw_rails, u_out, SrcSlab::RecvCcw, slot, c_off[p], 2, c_off[p], c_len[p], buf_bytes, p * 4u, tag, force_sig && (p + 2u >= P))) {
                                    return false;
                                }
                            }
                        }
                    }
                    if (!got_cw_p[p]) {
                        const uint32_t u = active_rails_for_chunk(num_cw_rails, c_len[p], nbytes);
                        if (trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, p * 4u, u, tag)) {
                            got_cw_p[p] = true; --rem_cw; progressed = true;
                            if ((p & 1u) == 1u) {
                                dma_fence();
                                const uint32_t u_out = active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes);
                                if (!post_striped_2wr_off_n(ccw_rails, u_out, SrcSlab::RecvCw, slot, c_off[p], 2, c_off[p], c_len[p], buf_bytes, p * 4u, tag, force_sig && (p + 2u >= P))) {
                                    return false;
                                }
                            }
                        }
                    }
                    if (!got_opp_p[p]) {
                        const uint32_t u = ((p & 1u) == 0u)
                            ? active_rails_for_chunk(num_ccw_rails, c_len[p], nbytes)
                            : active_rails_for_chunk(num_cw_rails,  c_len[p], nbytes);
                        if (trailers_ready_nonblocking(h_recv[slot][2], buf_bytes, p * 4u, u, tag)) {
                            got_opp_p[p] = true; --rem_opp; progressed = true;
                        }
                    }
                }
                if (!progressed) {
                    if (!check_timeout(spins)) return false;
                }
            }
            return finish_step();
        }

        /* Small-msg W == 4 (< 32 KiB): single Hop-1 + immediate Hop-2 relay */
        const uint32_t cw_used  = active_rails_for_len(num_cw_rails,  nbytes);
        const uint32_t ccw_used = active_rails_for_len(num_ccw_rails, nbytes);
        if (!post_striped_2wr(cw_rails,  num_cw_rails,  SrcSlab::Send, slot, 0ULL, 1, nbytes, buf_bytes, 0u, tag, force_sig)) return false;
        if (!post_striped_2wr(ccw_rails, num_ccw_rails, SrcSlab::Send, slot, 0ULL, 0, nbytes, buf_bytes, 0u, tag, force_sig)) return false;

        const size_t s0 = (nbytes >= 128ULL) ? ((nbytes / 2ULL) & ~63ULL) : (nbytes / 2ULL);
        const size_t s1 = nbytes - s0;
        const uint32_t h2_ccw = active_rails_for_len(num_ccw_rails, s0);
        const uint32_t h2_cw  = active_rails_for_len(num_cw_rails,  s1);

        bool got_ccw = false, got_cw = false;
        uint64_t spins = 0;
        while (!got_ccw || !got_cw) {
            if (!got_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, ccw_used, tag)) {
                got_ccw = true;
                dma_fence();
                if (!post_striped_2wr(cw_rails, num_cw_rails, SrcSlab::RecvCcw, slot, 0ULL, 2, s0, buf_bytes, 0u, tag, force_sig)) {
                    return false;
                }
            }
            if (!got_cw && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, cw_used, tag)) {
                got_cw = true;
                dma_fence();
                if (!post_striped_2wr(ccw_rails, num_ccw_rails, SrcSlab::RecvCw, slot, s0, 2, s1, buf_bytes, 4u, tag, force_sig)) {
                    return false;
                }
            }
            if (!got_ccw || !got_cw) {
                if (!check_timeout(spins)) return false;
            }
        }

        bool got_opp0 = false, got_opp1 = false;
        while (!got_opp0 || !got_opp1) {
            if (!got_opp0 && trailers_ready_nonblocking(h_recv[slot][2], buf_bytes, 0u, h2_ccw, tag)) got_opp0 = true;
            if (!got_opp1 && trailers_ready_nonblocking(h_recv[slot][2], buf_bytes, 4u, h2_cw,  tag)) got_opp1 = true;
            if (!got_opp0 || !got_opp1) {
                if (!check_timeout(spins)) return false;
            }
        }
        return finish_step();
    }

    /* TP=3 Balanced 3-Way Reduce-Scatter (RS3) — works on BOTH Closed 3-Ring & Switchless Open-Chain!
     *   d_send[slot] packs 2 peer thirds of size q_bytes (64B-aligned, 2*q_bytes <= buf_bytes):
     *     [0 .. q)   -> CW  peer (rank+1)%3
     *     [q .. 2q)  -> CCW peer (rank+2)%3
     *   Result: every rank gets peer contributions to its OWN third in d_recv[slot][0=CW, 1=CCW][0..q)!
     *   In Open-Chain mode, every physical link direction carries EXACTLY 2*q (100% full-duplex balanced,
     *   Relay-First P=2/P=4 overlapped -> saturates 400Gbps links with ZERO pipeline bubble!). */
    bool execute_rs3_step(int slot, size_t q_bytes, uint64_t seq) {
        if (world_size != 3u || q_bytes == 0ULL || q_bytes * 2ULL > buf_bytes) return false;
        slot_ever_used[slot] = true;
        const bool force_sig = (slot == 1 || slot == (kRingSlots - 1));
        const uint64_t tag = kRoceTrailerMagic | seq;
        const auto t0 = std::chrono::steady_clock::now();

        auto finish_step = [&]() -> bool {
            if (force_sig && !drain_all_sends()) return false;
            dma_fence();
            return true;
        };

        const int64_t timeout_ms = roce_collective_timeout_ms();
        auto check_timeout = [&](uint64_t& spins) -> bool {
            if (stop_proxy.load(std::memory_order_relaxed)) return false;
            cpu_relax();
            if ((++spins & 63ULL) == 0ULL) {
                for (uint32_t r = 0; r < num_cw_rails; ++r)  if (!cw_rails[r].poll_send_cq()) return false;
                for (uint32_t r = 0; r < num_ccw_rails; ++r) if (!ccw_rails[r].poll_send_cq()) return false;
                if ((spins & 65535ULL) == 0ULL &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                    return false;
                }
            }
            return true;
        };

        if (tp3_topo != Tp3Topology::Chain) {
            /* Closed 3-Ring RS3: 1-hop direct, 1.0*q per link per direction! */
            const uint32_t u_cw  = active_rails_for_len(num_cw_rails,  q_bytes);
            const uint32_t u_ccw = active_rails_for_len(num_ccw_rails, q_bytes);
            if (!post_striped_2wr_off_n(cw_rails,  u_cw,  SrcSlab::Send, slot, 0ULL,    1, 0ULL, q_bytes, buf_bytes, 0u, tag, force_sig)) return false;
            if (!post_striped_2wr_off_n(ccw_rails, u_ccw, SrcSlab::Send, slot, q_bytes, 0, 0ULL, q_bytes, buf_bytes, 0u, tag, force_sig)) return false;
            bool got_cw = false, got_ccw = false;
            uint64_t spins = 0;
            while (!got_cw || !got_ccw) {
                if (!got_cw  && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_cw,  tag)) got_cw  = true;
                if (!got_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_ccw, tag)) got_ccw = true;
                if (!got_cw || !got_ccw) { if (!check_timeout(spins)) return false; }
            }
            return finish_step();
        }

        /* Switchless Open-Chain RS3: L <-> H <-> R with Relay-First P=1/2/4 chunking! */
        const uint32_t H = tp3_relay_rank;
        const uint32_t L = (H + 2u) % 3u;
        const uint32_t R = (H + 1u) % 3u;
        const uint32_t P = (q_bytes >= 262144ULL) ? 4u : ((q_bytes >= 32768ULL) ? 2u : 1u);
        size_t c_off[4]{}, c_len[4]{};
        const size_t base_c = (P == 1u) ? q_bytes : (((q_bytes / P) + 63ULL) & ~63ULL);
        uint32_t active_p = 0u;
        for (uint32_t p = 0; p < P; ++p) {
            c_off[p] = static_cast<size_t>(p) * base_c;
            c_len[p] = (c_off[p] < q_bytes) ? std::min(base_c, q_bytes - c_off[p]) : 0ULL;
            if (c_len[p] > 0ULL) ++active_p;
        }

        if (rank == L) {
            /* L: [0..q) -> H (direct), [q..2q) -> R (relay via H, posted FIRST!) */
            const uint32_t u_q = active_rails_for_len(num_cw_rails, q_bytes);
            for (uint32_t p = 0; p < P; ++p) {
                if (c_len[p] == 0ULL) continue;
                const uint32_t up = active_rails_for_chunk(num_cw_rails, c_len[p], q_bytes);
                if (!post_striped_2wr_off_n(cw_rails, up, SrcSlab::Send, slot, q_bytes + c_off[p], 1, q_bytes + c_off[p], c_len[p], buf_bytes, 4u + p * 4u, tag, false)) {
                    return false;
                }
            }
            if (!post_striped_2wr_off_n(cw_rails, u_q, SrcSlab::Send, slot, 0ULL, 1, 0ULL, q_bytes, buf_bytes, 0u, tag, force_sig)) {
                return false;
            }
            bool got_h = false;
            bool got_r_p[4]{};
            uint32_t rem_r = active_p;
            for (uint32_t p = 0; p < P; ++p) if (c_len[p] == 0ULL) got_r_p[p] = true;
            uint64_t spins = 0;
            while (!got_h || rem_r > 0u) {
                bool prog = false;
                if (!got_h && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_q, tag)) {
                    got_h = true; prog = true;
                }
                for (uint32_t p = 0; p < P; ++p) {
                    if (!got_r_p[p]) {
                        const uint32_t up = active_rails_for_chunk(num_cw_rails, c_len[p], q_bytes);
                        if (trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 4u + p * 4u, up, tag)) {
                            got_r_p[p] = true; --rem_r; prog = true;
                        }
                    }
                }
                if (!prog && !check_timeout(spins)) return false;
            }
            return finish_step();
        } else if (rank == R) {
            /* R: [0..q) -> L (relay via H, posted FIRST!), [q..2q) -> H (direct) */
            const uint32_t u_q = active_rails_for_len(num_ccw_rails, q_bytes);
            for (uint32_t p = 0; p < P; ++p) {
                if (c_len[p] == 0ULL) continue;
                const uint32_t up = active_rails_for_chunk(num_ccw_rails, c_len[p], q_bytes);
                if (!post_striped_2wr_off_n(ccw_rails, up, SrcSlab::Send, slot, c_off[p], 0, q_bytes + c_off[p], c_len[p], buf_bytes, 4u + p * 4u, tag, false)) {
                    return false;
                }
            }
            if (!post_striped_2wr_off_n(ccw_rails, u_q, SrcSlab::Send, slot, q_bytes, 0, 0ULL, q_bytes, buf_bytes, 0u, tag, force_sig)) {
                return false;
            }
            bool got_h = false;
            bool got_l_p[4]{};
            uint32_t rem_l = active_p;
            for (uint32_t p = 0; p < P; ++p) if (c_len[p] == 0ULL) got_l_p[p] = true;
            uint64_t spins = 0;
            while (!got_h || rem_l > 0u) {
                bool prog = false;
                if (!got_h && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_q, tag)) {
                    got_h = true; prog = true;
                }
                for (uint32_t p = 0; p < P; ++p) {
                    if (!got_l_p[p]) {
                        const uint32_t up = active_rails_for_chunk(num_ccw_rails, c_len[p], q_bytes);
                        if (trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 4u + p * 4u, up, tag)) {
                            got_l_p[p] = true; --rem_l; prog = true;
                        }
                    }
                }
                if (!prog && !check_timeout(spins)) return false;
            }
            return finish_step();
        } else {
            /* H: [0..q) -> R (direct), [q..2q) -> L (direct); relays L's [q..2q) -> R and R's [q..2q) -> L in flight! */
            const uint32_t u_rh_q = active_rails_for_len(num_cw_rails,  q_bytes);
            const uint32_t u_lh_q = active_rails_for_len(num_ccw_rails, q_bytes);
            if (!post_striped_2wr_off_n(cw_rails,  u_rh_q, SrcSlab::Send, slot, 0ULL,    1, 0ULL, q_bytes, buf_bytes, 0u, tag, false)) return false;
            if (!post_striped_2wr_off_n(ccw_rails, u_lh_q, SrcSlab::Send, slot, q_bytes, 0, 0ULL, q_bytes, buf_bytes, 0u, tag, false)) return false;

            bool got_dir_l = false, got_dir_r = false;
            bool got_rel_l[4]{}, got_rel_r[4]{};
            uint32_t rem_rel_l = active_p, rem_rel_r = active_p;
            for (uint32_t p = 0; p < P; ++p) {
                if (c_len[p] == 0ULL) { got_rel_l[p] = got_rel_r[p] = true; }
            }
            uint64_t spins = 0;
            while (!got_dir_l || !got_dir_r || rem_rel_l > 0u || rem_rel_r > 0u) {
                bool prog = false;
                for (uint32_t p = 0; p < P; ++p) {
                    if (!got_rel_l[p]) {
                        const uint32_t up_lh = active_rails_for_chunk(num_ccw_rails, c_len[p], q_bytes);
                        if (trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 4u + p * 4u, up_lh, tag)) {
                            got_rel_l[p] = true; --rem_rel_l; prog = true;
                            dma_fence();
                            const uint32_t up_rh = active_rails_for_chunk(num_cw_rails, c_len[p], q_bytes);
                            if (!post_striped_2wr_off_n(cw_rails, up_rh, SrcSlab::RecvCcw, slot, q_bytes + c_off[p], 0, c_off[p], c_len[p], buf_bytes, 4u + p * 4u, tag, force_sig && (rem_rel_l == 0u))) {
                                return false;
                            }
                        }
                    }
                    if (!got_rel_r[p]) {
                        const uint32_t up_rh = active_rails_for_chunk(num_cw_rails, c_len[p], q_bytes);
                        if (trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 4u + p * 4u, up_rh, tag)) {
                            got_rel_r[p] = true; --rem_rel_r; prog = true;
                            dma_fence();
                            const uint32_t up_lh = active_rails_for_chunk(num_ccw_rails, c_len[p], q_bytes);
                            if (!post_striped_2wr_off_n(ccw_rails, up_lh, SrcSlab::RecvCw, slot, q_bytes + c_off[p], 1, c_off[p], c_len[p], buf_bytes, 4u + p * 4u, tag, force_sig && (rem_rel_r == 0u))) {
                                return false;
                            }
                        }
                    }
                }
                if (!got_dir_l && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_lh_q, tag)) {
                    got_dir_l = true; prog = true;
                }
                if (!got_dir_r && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_rh_q, tag)) {
                    got_dir_r = true; prog = true;
                }
                if (!prog && !check_timeout(spins)) return false;
            }
            return finish_step();
        }
    }

    /* TP=4 800Gbps Balanced 4-Rail Reduce-Scatter (RS4):
     *   d_send[slot] packs 3 quarters of size q_bytes (64B-aligned, 3*q_bytes <= buf_bytes):
     *     [0 .. q)         -> CW  peer's RecvCcw[0 .. q)
     *     [q .. 2q)        -> CCW peer's RecvCw[0 .. q)
     *     [2q .. 2q+s0)    -> CW  peer's RecvCcw[q .. q+s0)  -> relayed CW  -> OPP's RecvOpp[0 .. s0)
     *     [2q+s0 .. 3q)    -> CCW peer's RecvCw[q+s0 .. 2q)  -> relayed CCW -> OPP's RecvOpp[s0 .. q)
     *   Result: every rank gets peer contributions to its OWN quarter in d_recv[slot][0=CW, 1=CCW, 2=OPP][0..q)! */
    bool execute_rs4_step(int slot, size_t q_bytes, uint64_t seq) {
        if (world_size != 4u || q_bytes == 0ULL || q_bytes * 3ULL > buf_bytes) return false;
        slot_ever_used[slot] = true;
        /* Drain at half-ring boundaries (slot 1 and slot 3) so PIPE-4 slot reuse is 100% safe without stalling s0/s2! */
        const bool force_sig = (slot == 1 || slot == (kRingSlots - 1));
        const uint64_t tag = kRoceTrailerMagic | seq;
        const auto t0 = std::chrono::steady_clock::now();

        const size_t s0 = (q_bytes >= 128ULL) ? ((q_bytes / 2ULL) & ~63ULL) : (q_bytes / 2ULL);
        const size_t s1 = q_bytes - s0;
        const uint32_t u_cw_q   = active_rails_for_len(num_cw_rails,  q_bytes);
        const uint32_t u_ccw_q  = active_rails_for_len(num_ccw_rails, q_bytes);
        const uint32_t u_ccw_s0 = active_rails_for_len(num_ccw_rails, s0);
        const uint32_t u_cw_s1  = active_rails_for_len(num_cw_rails,  s1);

        /* Hop-1: 4 balanced striped writes (1.5*q CW + 1.5*q CCW). Post OPP halves FIRST so Hop-2 fires immediately! */
        if (s0 > 0ULL && !post_striped_2wr_off(cw_rails,  num_cw_rails,  SrcSlab::Send, slot, 2ULL * q_bytes,      1, q_bytes,      s0, buf_bytes, 4u, tag, false)) return false;
        if (s1 > 0ULL && !post_striped_2wr_off(ccw_rails, num_ccw_rails, SrcSlab::Send, slot, 2ULL * q_bytes + s0, 0, q_bytes + s0, s1, buf_bytes, 4u, tag, false)) return false;
        if (!post_striped_2wr_off(cw_rails,  num_cw_rails,  SrcSlab::Send, slot, 0ULL,    1, 0ULL, q_bytes, buf_bytes, 0u, tag, force_sig)) return false;
        if (!post_striped_2wr_off(ccw_rails, num_ccw_rails, SrcSlab::Send, slot, q_bytes, 0, 0ULL, q_bytes, buf_bytes, 0u, tag, force_sig)) return false;

        bool got_rel_ccw = (s0 == 0ULL), got_rel_cw = (s1 == 0ULL);
        bool got_dir_cw = false, got_dir_ccw = false;
        bool got_opp0 = (s0 == 0ULL), got_opp1 = (s1 == 0ULL);
        uint64_t spins = 0;

        const int64_t timeout_ms = roce_collective_timeout_ms();
        auto check_timeout = [&]() -> bool {
            if (stop_proxy.load(std::memory_order_relaxed)) return false;
            cpu_relax();
            if ((++spins & 63ULL) == 0ULL) {
                for (uint32_t r = 0; r < num_cw_rails; ++r)  if (!cw_rails[r].poll_send_cq()) return false;
                for (uint32_t r = 0; r < num_ccw_rails; ++r) if (!ccw_rails[r].poll_send_cq()) return false;
                if ((spins & 65535ULL) == 0ULL &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                    return false;
                }
            }
            return true;
        };

        while (!got_rel_ccw || !got_rel_cw || !got_dir_cw || !got_dir_ccw || !got_opp0 || !got_opp1) {
            bool prog = false;
            if (!got_rel_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 4u, u_ccw_s0, tag)) {
                got_rel_ccw = true; prog = true;
                dma_fence();
                if (!post_striped_2wr_off(cw_rails, num_cw_rails, SrcSlab::RecvCcw, slot, q_bytes, 2, 0ULL, s0, buf_bytes, 0u, tag, force_sig)) {
                    return false;
                }
            }
            if (!got_rel_cw && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 4u, u_cw_s1, tag)) {
                got_rel_cw = true; prog = true;
                dma_fence();
                if (!post_striped_2wr_off(ccw_rails, num_ccw_rails, SrcSlab::RecvCw, slot, q_bytes + s0, 2, s0, s1, buf_bytes, 4u, tag, force_sig)) {
                    return false;
                }
            }
            if (!got_dir_cw  && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_cw_q,   tag)) { got_dir_cw  = true; prog = true; }
            if (!got_dir_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_ccw_q,  tag)) { got_dir_ccw = true; prog = true; }
            if (!got_opp0    && trailers_ready_nonblocking(h_recv[slot][2], buf_bytes, 0u, u_ccw_s0, tag)) { got_opp0    = true; prog = true; }
            if (!got_opp1    && trailers_ready_nonblocking(h_recv[slot][2], buf_bytes, 4u, u_cw_s1,  tag)) { got_opp1    = true; prog = true; }
            if (!prog && !check_timeout()) return false;
        }
        if (force_sig && !drain_all_sends()) return false;
        dma_fence();
        return true;
    }

    /* Zero-CPU-Relay Direct 1-Hop Switchless Primitives (op in {2, 3, 4, 5}):
     *   op == 2: Direct 1-Hop BiDir Same-Buffer (CW + CCW simultaneously; WS=3 triangle or WS=4 R1)
     *   op == 3: Direct 1-Hop Pair-Edge (0<->1 and 2<->3 on WS=4)
     *   op == 4: Direct 1-Hop Cross-Edge (0<->3 and 1<->2 on WS=4)
     *   op == 5: Direct 1-Hop BiDir Split-Half (lo_bytes CW, hi_bytes CCW on WS=4 R2 -> 3S total!) */
    bool execute_direct_1hop_step(int slot, size_t nbytes, uint64_t seq, uint32_t op) {
        if (nbytes == 0ULL || nbytes > buf_bytes) return false;
        slot_ever_used[slot] = true;
        const bool is_wrap_slot = (slot == (kRingSlots - 1));
        const bool force_sig = is_wrap_slot || (slot == 1 && nbytes >= 131072ULL);
        const uint64_t tag = kRoceTrailerMagic | seq;
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t timeout_ms = roce_collective_timeout_ms();

        auto check_timeout = [&](uint64_t& spins) -> bool {
            if (stop_proxy.load(std::memory_order_relaxed)) return false;
            cpu_relax();
            if ((++spins & 63ULL) == 0ULL) {
                for (uint32_t r = 0; r < num_cw_rails;  ++r) if (!cw_rails[r].poll_send_cq()) return false;
                for (uint32_t r = 0; r < num_ccw_rails; ++r) if (!ccw_rails[r].poll_send_cq()) return false;
                if ((spins & 65535ULL) == 0ULL &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                    return false;
                }
            }
            return true;
        };

        auto finish_step = [&]() -> bool {
            if (force_sig && !drain_all_sends()) return false;
            dma_fence();
            return true;
        };

        if (op == 2u) {
            /* Direct 1-hop full-duplex neighbor exchange (requires both CW and CCW direct links) */
            if (num_cw_rails == 0u || num_ccw_rails == 0u) return false;
            const uint32_t cw_used  = active_rails_for_len(num_cw_rails,  nbytes);
            const uint32_t ccw_used = active_rails_for_len(num_ccw_rails, nbytes);
            if (!post_striped_2wr_off_n(cw_rails,  cw_used,  SrcSlab::Send, slot, 0ULL, 1, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) return false;
            if (!post_striped_2wr_off_n(ccw_rails, ccw_used, SrcSlab::Send, slot, 0ULL, 0, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) return false;
            bool got_cw = false, got_ccw = false;
            uint64_t spins = 0;
            while (!got_cw || !got_ccw) {
                if (!got_cw  && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, cw_used,  tag)) got_cw  = true;
                if (!got_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, ccw_used, tag)) got_ccw = true;
                if (!got_cw || !got_ccw) { if (!check_timeout(spins)) return false; }
            }
            return finish_step();
        }

        if (op == 5u) {
            /* Switchless 4-ring Round 2 half-split: [0..lo) -> CW, [lo..nbytes) -> CCW */
            if (world_size != 4u || num_cw_rails == 0u || num_ccw_rails == 0u) return false;
            const size_t   lo_bytes = (nbytes >> 1u) & ~1ULL;
            const size_t   hi_bytes = nbytes - lo_bytes;
            const uint32_t u_tx_cw  = active_rails_for_len(num_cw_rails,  lo_bytes);
            const uint32_t u_tx_ccw = active_rails_for_len(num_ccw_rails, hi_bytes);
            const uint32_t u_rx_ccw = active_rails_for_len(num_ccw_rails, lo_bytes);
            const uint32_t u_rx_cw  = active_rails_for_len(num_cw_rails,  hi_bytes);
            if (!post_striped_2wr_off_n(cw_rails,  u_tx_cw,  SrcSlab::Send, slot, 0ULL,     1, 0ULL, lo_bytes, buf_bytes, 0u, tag, force_sig)) return false;
            if (!post_striped_2wr_off_n(ccw_rails, u_tx_ccw, SrcSlab::Send, slot, lo_bytes, 0, 0ULL, hi_bytes, buf_bytes, 0u, tag, force_sig)) return false;
            bool got_cw = false, got_ccw = false;
            uint64_t spins = 0;
            while (!got_cw || !got_ccw) {
                if (!got_ccw && trailers_ready_nonblocking(h_recv[slot][1], buf_bytes, 0u, u_rx_ccw, tag)) got_ccw = true;
                if (!got_cw  && trailers_ready_nonblocking(h_recv[slot][0], buf_bytes, 0u, u_rx_cw,  tag)) got_cw  = true;
                if (!got_cw || !got_ccw) { if (!check_timeout(spins)) return false; }
            }
            return finish_step();
        }

        if (op == 3u || op == 4u) {
            /* Pair-edge (op=3: 0<->1, 2<->3) or Cross-edge (op=4: 0<->3, 1<->2) on WS=4 */
            if (world_size != 4u || num_cw_rails == 0u || num_ccw_rails == 0u) return false;
            const bool is_even = ((rank & 1u) == 0u);
            const bool use_cw  = (op == 3u) ? is_even : !is_even;
            Rail*          tx_rails = use_cw ? cw_rails      : ccw_rails;
            const uint32_t tx_n     = use_cw ? num_cw_rails  : num_ccw_rails;
            const int      dst_peer = use_cw ? 1             : 0;
            const int      rx_slot  = use_cw ? 0             : 1;
            const uint32_t used     = active_rails_for_len(tx_n, nbytes);
            if (!post_striped_2wr_off_n(tx_rails, used, SrcSlab::Send, slot, 0ULL, dst_peer, 0ULL, nbytes, buf_bytes, 0u, tag, force_sig)) {
                return false;
            }
            uint64_t spins = 0;
            while (!trailers_ready_nonblocking(h_recv[slot][rx_slot], buf_bytes, 0u, used, tag)) {
                if (!check_timeout(spins)) return false;
            }
            return finish_step();
        }

        return false;
    }

    void proxy_loop() {
        pin_proxy_to_pcore();
        uint64_t cur_seq = 0ULL;
        uint32_t idle = 0u;
        while (!stop_proxy.load(std::memory_order_relaxed)) {
            const uint64_t rdy = __atomic_load_n(const_cast<const uint64_t*>(&h_ctx->gpu_ready_seq), __ATOMIC_ACQUIRE);
            if (rdy > cur_seq) {
                const uint64_t next_seq = cur_seq + 1ULL;
                const uint32_t q        = static_cast<uint32_t>((next_seq - 1ULL) & 3ULL);
                const int      slot     = static_cast<int>(__atomic_load_n(const_cast<const uint32_t*>(&h_ctx->ring_slot[q]), __ATOMIC_ACQUIRE) & 3u);
                const uint32_t op       = __atomic_load_n(const_cast<const uint32_t*>(&h_ctx->ring_op[q]), __ATOMIC_ACQUIRE);
                const uint32_t sb       = __atomic_load_n(const_cast<const uint32_t*>(&h_ctx->ring_nbytes[q]), __ATOMIC_ACQUIRE);
                const size_t   nbytes   = (sb > 0u) ? static_cast<size_t>(sb) : static_cast<size_t>(h_ctx->gpu_nbytes);
                bool ok = false;
                if (op == 1u && world_size == 4u)      ok = execute_rs4_step(slot, nbytes, next_seq);
                else if (op == 1u && world_size == 3u) ok = execute_rs3_step(slot, nbytes, next_seq);
                else if (op >= 2u && op <= 5u)         ok = execute_direct_1hop_step(slot, nbytes, next_seq, op);
                else                                   ok = execute_ring_step(slot, nbytes, next_seq);
                if (!ok) {
                    if (__atomic_load_n(const_cast<const uint32_t*>(&h_ctx->fault), __ATOMIC_ACQUIRE) == 0u) {
                        __atomic_store_n(const_cast<uint32_t*>(&h_ctx->fault), 2u, __ATOMIC_RELEASE);
                    }
                    break;
                }
                cur_seq = next_seq;
                __atomic_store_n(const_cast<uint64_t*>(&h_ctx->cpu_done_seq), cur_seq, __ATOMIC_RELEASE);
                idle = 0u;
            } else {
                /* Spin ~150 ms during active inference (0 wakeup tax between layers), sleep 50 us when genuinely idle */
                if (++idle > 100000000u) ::usleep(50);
                else cpu_relax();
            }
        }
    }

    /* Host-driven exchange for MXFP8 RS / FP8 AG / 64B control broadcast (only called after stream sync) */
    bool host_exchange_bytes_op(int& out_slot, size_t nbytes, uint32_t ring_op) {
        if (world_size <= 1u) { out_slot = 0; return true; }
        const uint64_t prev = __atomic_load_n(const_cast<const uint64_t*>(&h_ctx->dev_seq), __ATOMIC_ACQUIRE);
        const uint64_t seq  = prev + 1ULL;
        const int      slot = static_cast<int>(prev & 3ULL);
        h_ctx->gpu_slot          = static_cast<uint32_t>(slot);
        h_ctx->gpu_nbytes        = static_cast<uint32_t>(nbytes);
        h_ctx->gpu_op            = ring_op ? 2u : 1u;
        h_ctx->ring_slot[slot]   = static_cast<uint32_t>(slot);
        h_ctx->ring_nbytes[slot] = static_cast<uint32_t>(nbytes);
        h_ctx->ring_op[slot]     = ring_op;
        __atomic_store_n(const_cast<uint64_t*>(&h_ctx->dev_seq), seq, __ATOMIC_RELEASE);
        if (d_bar) {
            cudaMemcpy(reinterpret_cast<uint64_t*>(d_bar) + 1, &seq, sizeof(uint64_t), cudaMemcpyHostToDevice);
        }
        dma_fence();
        __atomic_store_n(const_cast<uint64_t*>(&h_ctx->gpu_ready_seq), seq, __ATOMIC_RELEASE);

        static const bool env_timeout_set = []() {
            const char* v = std::getenv("BE_ROCE_TIMEOUT_MS");
            return v != nullptr && v[0] != '\0';
        }();
        const int64_t timeout_ms = (nbytes == 64ULL && !env_timeout_set) ? 1200000 : roce_collective_timeout_ms();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t spins = 0;
        while (__atomic_load_n(const_cast<const uint64_t*>(&h_ctx->cpu_done_seq), __ATOMIC_ACQUIRE) < seq) {
            if (__atomic_load_n(const_cast<const uint32_t*>(&h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) return false;
            cpu_relax();
            if ((++spins & 65535ULL) == 0ULL) {
                if (std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                    if (__atomic_load_n(const_cast<const uint32_t*>(&h_ctx->fault), __ATOMIC_ACQUIRE) == 0u) {
                        __atomic_store_n(const_cast<uint32_t*>(&h_ctx->fault), 2u, __ATOMIC_RELEASE);
                    }
                    return false;
                }
            }
        }
        dma_fence();
        out_slot = slot;
        return true;
    }

    bool host_exchange_bytes(int& out_slot, size_t nbytes) {
        return host_exchange_bytes_op(out_slot, nbytes, 0u);
    }

    /* Fail-fast 2-second live RoCEv2 GID reachability check for L3-routed TP=3 Ring edges. */
    bool verify_ring_l3_reachability() {
        const uint64_t probe_tag = 0x50524F4200000001ULL;
        const uint64_t my_magic  = 0x50524F4200000100ULL | static_cast<uint64_t>(rank);
        std::memcpy(h_send[0], &my_magic, sizeof(my_magic));
        dma_fence();
        for (uint32_t r = 0; r < num_cw_rails; ++r) {
            const size_t tr_off = buf_bytes + static_cast<size_t>(r) * 64ULL;
            if (!cw_rails[r].post_write_2wr_trailer(SrcSlab::Send, 0, 0ULL, 1, 0ULL, 64ULL, tr_off, probe_tag, true)) {
                return false;
            }
        }
        for (uint32_t r = 0; r < num_ccw_rails; ++r) {
            const size_t tr_off = buf_bytes + static_cast<size_t>(r) * 64ULL;
            if (!ccw_rails[r].post_write_2wr_trailer(SrcSlab::Send, 0, 0ULL, 0, 0ULL, 64ULL, tr_off, probe_tag, true)) {
                return false;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool got_cw = (num_cw_rails == 0u), got_ccw = (num_ccw_rails == 0u);
        uint64_t spins = 0;
        while (!got_cw || !got_ccw) {
            if (!got_cw  && trailers_ready_nonblocking(h_recv[0][0], buf_bytes, 0u, num_cw_rails,  probe_tag)) got_cw  = true;
            if (!got_ccw && trailers_ready_nonblocking(h_recv[0][1], buf_bytes, 0u, num_ccw_rails, probe_tag)) got_ccw = true;
            for (uint32_t r = 0; r < num_cw_rails; ++r)  if (!cw_rails[r].poll_send_cq()) return false;
            for (uint32_t r = 0; r < num_ccw_rails; ++r) if (!ccw_rails[r].poll_send_cq()) return false;
            if (!got_cw || !got_ccw) {
                cpu_relax();
                if ((++spins & 4095ULL) == 0ULL &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count() >= 2000) {
                    return false;
                }
            }
        }
        /* Wait for send CQ completion with 2-second deadline */
        while (true) {
            int rem = 0;
            for (uint32_t r = 0; r < num_cw_rails; ++r)  { if (!cw_rails[r].poll_send_cq()) return false; rem += cw_rails[r].pending_send; }
            for (uint32_t r = 0; r < num_ccw_rails; ++r) { if (!ccw_rails[r].poll_send_cq()) return false; rem += ccw_rails[r].pending_send; }
            if (rem == 0) break;
            cpu_relax();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count() >= 2000) {
                return false;
            }
        }
        dma_fence();
        uint64_t got0 = 0ULL, got1 = 0ULL;
        std::memcpy(&got0, h_recv[0][0], sizeof(got0));
        std::memcpy(&got1, h_recv[0][1], sizeof(got1));
        const uint64_t exp_cw  = 0x50524F4200000100ULL | static_cast<uint64_t>((rank + 1u) % world_size);
        const uint64_t exp_ccw = 0x50524F4200000100ULL | static_cast<uint64_t>((rank + world_size - 1u) % world_size);
        if (got0 != exp_cw || got1 != exp_ccw) return false;
        /* Reset probe buffers & trailers cleanly before normal sequence 1.. starts */
        std::memset(h_send[0], 0, 64);
        for (uint32_t p = 0; p < active_peers; ++p) {
            std::memset(h_recv[0][p], 0, 64);
            std::memset(static_cast<uint8_t*>(h_recv[0][p]) + buf_bytes, 0, kTrailerPadBytes);
        }
        dma_fence();
        return true;
    }
};

extern "C" int32_t be_roce_autodiscover(be_roce_nic_info_t *out_nics, uint32_t max_nics, uint32_t *out_count) {
    if (!out_count) return BE_ERR_INVALID_ARG;
    std::vector<NicWire> nics = enumerate_active_nics(nullptr);
    *out_count = static_cast<uint32_t>(nics.size());
    if (out_nics && max_nics > 0u) {
        const uint32_t n = std::min<uint32_t>(max_nics, static_cast<uint32_t>(nics.size()));
        for (uint32_t i = 0; i < n; ++i) {
            std::memset(&out_nics[i], 0, sizeof(out_nics[i]));
            std::snprintf(out_nics[i].hca_name, sizeof(out_nics[i].hca_name), "%s", nics[i].hca_name);
            std::snprintf(out_nics[i].netdev_name, sizeof(out_nics[i].netdev_name), "%s", nics[i].netdev_name);
            out_nics[i].ipv4_addr       = nics[i].ipv4;
            out_nics[i].ipv4_net24      = nics[i].net24;
            out_nics[i].gid_index       = nics[i].gid_idx;
            out_nics[i].active_mtu      = nics[i].active_mtu;
            out_nics[i].link_speed_gbps = nics[i].speed_gbps;
        }
    }
    return BE_OK;
}

static void configure_peer_watchdog_sock(int fd) noexcept {
    if (fd < 0) return;
    set_sock_timeout_ms(fd, 0);
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(__linux__)
    int idle = 5;
    int intvl = 2;
    int cnt = 3;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#ifdef TCP_USER_TIMEOUT
    unsigned int user_timeout_ms = 10000u;
    if (const char* env = std::getenv("BE_ROCE_WATCHDOG_MS")) {
        long v = std::strtol(env, nullptr, 10);
        if (v >= 3000L && v <= 120000L) user_timeout_ms = static_cast<unsigned int>(v);
    }
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_timeout_ms, sizeof(user_timeout_ms));
#endif
#endif
}

extern "C" int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm) {
    if (!cfg || !out_comm) return BE_ERR_INVALID_ARG;
    *out_comm = nullptr;
    const uint32_t ws = cfg->world_size ? cfg->world_size : 1u;
    if (ws < 1u || ws > 4u || cfg->rank >= ws) return BE_ERR_INVALID_ARG;

    auto *c = new be_roce_comm();
    c->rank        = cfg->rank;
    c->world_size  = ws;
    c->buf_bytes   = ((cfg->max_msg_bytes ? cfg->max_msg_bytes : (16ULL << 20)) + 255ULL) & ~255ULL;
    c->alloc_bytes = c->buf_bytes + kTrailerPadBytes;
    c->active_peers = (ws == 1u) ? 0u : (ws - 1u);

    if (cudaHostAlloc(reinterpret_cast<void**>(&c->h_ctx), sizeof(BeRoceGpuCtx), cudaHostAllocMapped) != cudaSuccess) {
        delete c;
        return BE_ERR_ALLOC_FAILED;
    }
    std::memset(c->h_ctx, 0, sizeof(BeRoceGpuCtx));
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&c->d_ctx), c->h_ctx, 0);
    if (cudaMalloc(&c->d_bar, 8 * sizeof(uint32_t)) != cudaSuccess) {
        be_roce_close(c);
        return BE_ERR_ALLOC_FAILED;
    }
    cudaMemset(c->d_bar, 0, 8 * sizeof(uint32_t));

    c->h_ctx->d_bar      = c->d_bar;
    c->h_ctx->rank       = c->rank;
    c->h_ctx->world_size = c->world_size;
    c->h_ctx->buf_bytes  = c->buf_bytes;

    if (ws == 1u) {
        *out_comm = c;
        return BE_OK;
    }

    for (int s = 0; s < kRingSlots; ++s) {
        if (cudaHostAlloc(&c->h_send[s], c->alloc_bytes, cudaHostAllocMapped) != cudaSuccess) {
            be_roce_close(c);
            return BE_ERR_ALLOC_FAILED;
        }
        std::memset(c->h_send[s], 0, c->alloc_bytes);
        cudaHostGetDevicePointer(&c->d_send[s], c->h_send[s], 0);
        c->h_ctx->d_send[s] = c->d_send[s];
        for (uint32_t p = 0; p < c->active_peers; ++p) {
            if (cudaHostAlloc(&c->h_recv[s][p], c->alloc_bytes, cudaHostAllocMapped) != cudaSuccess) {
                be_roce_close(c);
                return BE_ERR_ALLOC_FAILED;
            }
            std::memset(c->h_recv[s][p], 0, c->alloc_bytes);
            cudaHostGetDevicePointer(&c->d_recv[s][p], c->h_recv[s][p], 0);
            c->h_ctx->d_recv[s][p] = c->d_recv[s][p];
        }
    }
    cudaEventCreateWithFlags(&c->ev, cudaEventDisableTiming);

    const uint32_t port = cfg->bootstrap_port ? cfg->bootstrap_port : 29500u;
    int fds[kMaxWorld];
    if (!tcp_bootstrap_star(c->rank, ws, cfg->peer_host, port, fds)) {
        be_roce_close(c);
        return BE_ERR_COMM_FAILED;
    }
    auto close_fds = [&]() {
        for (int i = 0; i < kMaxWorld; ++i) if (fds[i] >= 0) { ::close(fds[i]); fds[i] = -1; }
    };

    constexpr uint32_t kMaxNicsPerNode = 8;
    struct NodeNicTable {
        uint32_t count;
        NicWire  nics[kMaxNicsPerNode];
    };
    NodeNicTable tables[kMaxWorld]{};
    std::vector<NicWire> my_nics = enumerate_active_nics(cfg->verbs_hca_csv);
    tables[c->rank].count = std::min<uint32_t>(kMaxNicsPerNode, static_cast<uint32_t>(my_nics.size()));
    for (uint32_t i = 0; i < tables[c->rank].count; ++i) tables[c->rank].nics[i] = my_nics[i];

    bool tok = true;
    if (c->rank == 0u) {
        for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_recv_all(fds[r], &tables[r], sizeof(NodeNicTable));
        for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_send_all(fds[r], tables, ws * sizeof(NodeNicTable));
    } else {
        tok = tcp_send_all(fds[0], &tables[c->rank], sizeof(NodeNicTable)) &&
              tcp_recv_all(fds[0], tables, ws * sizeof(NodeNicTable));
    }
    if (!tok) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }

    struct RouteProbeTable {
        uint32_t src_ip[kMaxWorld][kMaxNicsPerNode];
    };
    RouteProbeTable probes[kMaxWorld]{};
    for (uint32_t r = 0; r < ws; ++r) {
        if (r == c->rank) continue;
        for (uint32_t j = 0; j < tables[r].count; ++j) {
            probes[c->rank].src_ip[r][j] = probe_route_src_ipv4(tables[r].nics[j].ipv4);
        }
    }
    if (c->rank == 0u) {
        for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_recv_all(fds[r], &probes[r], sizeof(RouteProbeTable));
        for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_send_all(fds[r], probes, ws * sizeof(RouteProbeTable));
    } else {
        tok = tcp_send_all(fds[0], &probes[c->rank], sizeof(RouteProbeTable)) &&
              tcp_recv_all(fds[0], probes, ws * sizeof(RouteProbeTable));
    }
    if (!tok) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }

    auto vec_nics = [&](uint32_t r) {
        return std::vector<NicWire>(tables[r].nics, tables[r].nics + tables[r].count);
    };
    auto vec_probes = [&](uint32_t src_r, uint32_t dst_r) {
        return std::vector<uint32_t>(
            probes[src_r].src_ip[dst_r], probes[src_r].src_ip[dst_r] + tables[dst_r].count);
    };

    const uint32_t r_cw  = (c->rank + 1u) % ws;
    const uint32_t r_ccw = (c->rank + ws - 1u) % ws;

    std::vector<std::string> cw_hcas;
    std::vector<std::string> ccw_hcas;

    if (ws == 3u) {
        /* Exchange BE_ROCE_TP3_MODE across all 3 ranks (0=auto, 1=chain, 2=ring). */
        uint32_t mode_votes[kMaxWorld]{};
        mode_votes[c->rank] = parse_tp3_mode_env();
        if (c->rank == 0u) {
            for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_recv_all(fds[r], &mode_votes[r], sizeof(uint32_t));
            for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_send_all(fds[r], mode_votes, ws * sizeof(uint32_t));
        } else {
            tok = tcp_send_all(fds[0], &mode_votes[c->rank], sizeof(uint32_t)) &&
                  tcp_recv_all(fds[0], mode_votes, ws * sizeof(uint32_t));
        }
        if (!tok) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }

        uint32_t req_mode = mode_votes[0];
        for (uint32_t r = 1; r < ws; ++r) {
            if (mode_votes[r] != 0u) {
                if (req_mode == 0u) req_mode = mode_votes[r];
                else if (req_mode != mode_votes[r]) {
                    std::fprintf(stderr, "[spark_roce] rank=%u conflicting BE_ROCE_TP3_MODE across ranks\n", c->rank);
                    close_fds(); be_roce_close(c); return BE_ERR_INVALID_ARG;
                }
            }
        }

        /* Compute deterministic 3x3 direct (/24) & L3-routed adjacency identically on all 3 ranks. */
        bool d_adj[3][3]{};
        bool a_adj[3][3]{};
        for (uint32_t a = 0; a < 3u; ++a) {
            for (uint32_t b = 0; b < 3u; ++b) {
                if (a == b) continue;
                auto dp = pair_peer_rails_direct(a, b, vec_nics(a), vec_nics(b));
                auto rp = dp.empty() ? pair_peer_rails_routed(a, b, vec_nics(a), vec_nics(b), vec_probes(a, b), vec_probes(b, a))
                                     : std::vector<std::string>{};
                d_adj[a][b] = !dp.empty();
                a_adj[a][b] = !dp.empty() || !rp.empty();
            }
        }
        const bool d01 = d_adj[0][1] && d_adj[1][0];
        const bool d12 = d_adj[1][2] && d_adj[2][1];
        const bool d20 = d_adj[2][0] && d_adj[0][2];
        const bool a01 = a_adj[0][1] && a_adj[1][0];
        const bool a12 = a_adj[1][2] && a_adj[2][1];
        const bool a20 = a_adj[2][0] && a_adj[0][2];

        auto pick_chain_hub = [&](bool direct_only) -> uint32_t {
            const bool e01 = direct_only ? d01 : a01;
            const bool e12 = direct_only ? d12 : a12;
            const bool e20 = direct_only ? d20 : a20;
            if (e01 && e12) return 1u; /* canonical 0 <-> 1 <-> 2 */
            if (e01 && e20) return 0u; /* 2 <-> 0 <-> 1 */
            if (e12 && e20) return 2u; /* 1 <-> 2 <-> 0 */
            return 0xFFFFFFFFu;
        };

        if (req_mode == 2u) {
            /* Explicit BE_ROCE_TP3_MODE=ring */
            if (!(a01 && a12 && a20)) {
                std::fprintf(stderr, "[spark_roce] rank=%u BE_ROCE_TP3_MODE=ring requires 3-way reachability (d01=%d d12=%d d20=%d a01=%d a12=%d a20=%d)\n",
                             c->rank, (int)d01, (int)d12, (int)d20, (int)a01, (int)a12, (int)a20);
                close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
            }
            c->tp3_topo = Tp3Topology::Ring;
            c->tp3_has_routed_edge = !(d01 && d12 && d20);
        } else if (req_mode == 1u) {
            /* Explicit BE_ROCE_TP3_MODE=chain */
            uint32_t hub = pick_chain_hub(true);
            if (hub == 0xFFFFFFFFu) hub = pick_chain_hub(false);
            if (hub == 0xFFFFFFFFu) {
                std::fprintf(stderr, "[spark_roce] rank=%u BE_ROCE_TP3_MODE=chain could not find connected 3-node chain\n", c->rank);
                close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
            }
            c->tp3_topo = Tp3Topology::Chain;
            c->tp3_relay_rank = hub;
        } else {
            /* BE_ROCE_TP3_MODE=auto:
             *   1) Full direct /24 triangle -> Closed 3-Ring (1-hop, zero relay)
             *   2) Switchless 3-node open chain (2 direct /24 links, no 3rd direct cable) -> Open-Chain Hardware RDMA Relay!
             *   3) Routed L3 Clos fabric (all 3 edges L3-routed) -> Closed 3-Ring (with live GID probe)
             *   4) Fallback L3 chain -> Open-Chain */
            if (d01 && d12 && d20) {
                c->tp3_topo = Tp3Topology::Ring;
                c->tp3_has_routed_edge = false;
            } else {
                uint32_t hub = pick_chain_hub(true);
                if (hub != 0xFFFFFFFFu) {
                    c->tp3_topo = Tp3Topology::Chain;
                    c->tp3_relay_rank = hub;
                } else if (a01 && a12 && a20) {
                    c->tp3_topo = Tp3Topology::Ring;
                    c->tp3_has_routed_edge = true;
                } else {
                    hub = pick_chain_hub(false);
                    if (hub == 0xFFFFFFFFu) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
                    c->tp3_topo = Tp3Topology::Chain;
                    c->tp3_relay_rank = hub;
                }
            }
        }

        if (c->tp3_topo == Tp3Topology::Ring) {
            cw_hcas  = pair_peer_rails(c->rank, r_cw,  vec_nics(c->rank), vec_nics(r_cw),  vec_probes(c->rank, r_cw),  vec_probes(r_cw, c->rank));
            ccw_hcas = pair_peer_rails(c->rank, r_ccw, vec_nics(c->rank), vec_nics(r_ccw), vec_probes(c->rank, r_ccw), vec_probes(r_ccw, c->rank));
            if (cw_hcas.empty() || ccw_hcas.empty()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
        } else {
            const uint32_t H = c->tp3_relay_rank;
            const uint32_t L = (H + 2u) % 3u;
            const uint32_t R = (H + 1u) % 3u;
            if (c->rank == L) {
                cw_hcas = pair_peer_rails(L, H, vec_nics(L), vec_nics(H), vec_probes(L, H), vec_probes(H, L));
                if (cw_hcas.empty()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
            } else if (c->rank == R) {
                ccw_hcas = pair_peer_rails(R, H, vec_nics(R), vec_nics(H), vec_probes(R, H), vec_probes(H, R));
                if (ccw_hcas.empty()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
            } else {
                cw_hcas  = pair_peer_rails(H, R, vec_nics(H), vec_nics(R), vec_probes(H, R), vec_probes(R, H));
                ccw_hcas = pair_peer_rails(H, L, vec_nics(H), vec_nics(L), vec_probes(H, L), vec_probes(L, H));
                if (cw_hcas.empty() || ccw_hcas.empty()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
            }
        }
    } else {
        cw_hcas = pair_peer_rails(
            c->rank, r_cw, vec_nics(c->rank), vec_nics(r_cw), vec_probes(c->rank, r_cw), vec_probes(r_cw, c->rank));
        if (cw_hcas.empty()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
        if (ws >= 4u) {
            ccw_hcas = pair_peer_rails(
                c->rank, r_ccw, vec_nics(c->rank), vec_nics(r_ccw), vec_probes(c->rank, r_ccw), vec_probes(r_ccw, c->rank));
            if (ccw_hcas.empty()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
        }
    }

    c->num_cw_rails  = static_cast<uint32_t>(cw_hcas.size());
    c->num_ccw_rails = static_cast<uint32_t>(ccw_hcas.size());
    c->h_ctx->num_cw_rails  = c->num_cw_rails;
    c->h_ctx->num_ccw_rails = c->num_ccw_rails;

    struct NodeQpBundle {
        uint32_t num_cw;
        uint32_t num_ccw;
        QpWire   cw[kMaxRails];
        QpWire   ccw[kMaxRails];
    };
    NodeQpBundle qps[kMaxWorld]{};
    qps[c->rank].num_cw  = c->num_cw_rails;
    qps[c->rank].num_ccw = c->num_ccw_rails;

    for (uint32_t i = 0; i < c->num_cw_rails; ++i) {
        if (!c->cw_rails[i].init_local(cw_hcas[i], c->h_send, c->h_recv, c->alloc_bytes, c->active_peers, c->rank, i + 1u)) {
            close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
        qps[c->rank].cw[i] = c->cw_rails[i].local;
    }
    for (uint32_t i = 0; i < c->num_ccw_rails; ++i) {
        if (!c->ccw_rails[i].init_local(ccw_hcas[i], c->h_send, c->h_recv, c->alloc_bytes, c->active_peers, c->rank, i + 9u)) {
            close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
        qps[c->rank].ccw[i] = c->ccw_rails[i].local;
    }

    if (c->rank == 0u) {
        for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_recv_all(fds[r], &qps[r], sizeof(NodeQpBundle));
        for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_send_all(fds[r], qps, ws * sizeof(NodeQpBundle));
    } else {
        tok = tcp_send_all(fds[0], &qps[c->rank], sizeof(NodeQpBundle)) &&
              tcp_recv_all(fds[0], qps, ws * sizeof(NodeQpBundle));
    }
    if (!tok) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }

    if (ws == 2u) {
        if (qps[r_cw].num_cw != c->num_cw_rails) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
        for (uint32_t i = 0; i < c->num_cw_rails; ++i) {
            if (!c->cw_rails[i].connect_remote(qps[r_cw].cw[i])) {
                close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
            }
        }
    } else {
        /* Works identically for TP=4 Ring, TP=3 Closed Ring, AND TP=3 Open-Chain (where endpoint has 0 rails on one side)! */
        if (c->num_cw_rails > 0u) {
            if (qps[r_cw].num_ccw != c->num_cw_rails) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
            for (uint32_t i = 0; i < c->num_cw_rails; ++i) {
                if (!c->cw_rails[i].connect_remote(qps[r_cw].ccw[i])) {
                    close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
                }
            }
        }
        if (c->num_ccw_rails > 0u) {
            if (qps[r_ccw].num_cw != c->num_ccw_rails) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
            for (uint32_t i = 0; i < c->num_ccw_rails; ++i) {
                if (!c->ccw_rails[i].connect_remote(qps[r_ccw].cw[i])) {
                    close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED;
                }
            }
        }
    }

    auto tcp_barrier_fds = [&]() -> bool {
        uint32_t ready = 0xBEEF2026u;
        bool ok_b = true;
        if (c->rank == 0u) {
            for (uint32_t r = 1; r < ws; ++r) {
                uint32_t pr = 0;
                ok_b = ok_b && tcp_recv_all(fds[r], &pr, 4) && (pr == ready);
            }
            for (uint32_t r = 1; r < ws; ++r) ok_b = ok_b && tcp_send_all(fds[r], &ready, 4);
        } else {
            uint32_t pr = 0;
            ok_b = tcp_send_all(fds[0], &ready, 4) && tcp_recv_all(fds[0], &pr, 4) && (pr == ready);
        }
        return ok_b;
    };

    if (!tcp_barrier_fds()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }

    /* Live RoCEv2 GID reachability check whenever TP=3 Closed Ring uses an L3-routed edge! */
    if (ws == 3u && c->tp3_topo == Tp3Topology::Ring && c->tp3_has_routed_edge) {
        uint32_t probe_ok[kMaxWorld]{};
        probe_ok[c->rank] = c->verify_ring_l3_reachability() ? 1u : 0u;
        if (c->rank == 0u) {
            for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_recv_all(fds[r], &probe_ok[r], sizeof(uint32_t));
            for (uint32_t r = 1; r < ws; ++r) tok = tok && tcp_send_all(fds[r], probe_ok, ws * sizeof(uint32_t));
        } else {
            tok = tcp_send_all(fds[0], &probe_ok[c->rank], sizeof(uint32_t)) &&
                  tcp_recv_all(fds[0], probe_ok, ws * sizeof(uint32_t));
        }
        const bool all_ok = tok && probe_ok[0] && probe_ok[1] && probe_ok[2];
        if (!all_ok) {
            std::fprintf(stderr,
                         "[spark_roce] rank=%u/3 TP3_RING L3-routed RoCEv2 GID reachability probe FAILED "
                         "(ok=[%u,%u,%u]); use BE_ROCE_TP3_MODE=chain or auto for switchless open-chain!\n",
                         c->rank, probe_ok[0], probe_ok[1], probe_ok[2]);
            close_fds();
            be_roce_close(c);
            return BE_ERR_COMM_FAILED;
        }
        if (!tcp_barrier_fds()) { close_fds(); be_roce_close(c); return BE_ERR_COMM_FAILED; }
    }

    /* Keep bootstrap TCP control sockets alive for 2-second peer-loss watchdog (TCP_USER_TIMEOUT + SO_KEEPALIVE + poll). */
    for (int i = 0; i < kMaxWorld; ++i) {
        c->ctrl_fds[i] = fds[i];
        fds[i] = -1;
        if (c->ctrl_fds[i] >= 0) configure_peer_watchdog_sock(c->ctrl_fds[i]);
    }
    if (::pipe(c->wake_pipe) != 0) {
        c->wake_pipe[0] = -1;
        c->wake_pipe[1] = -1;
    }
    for (uint32_t i = 0; i < c->num_cw_rails;  ++i) c->cw_rails[i].rail_stop_flag  = &c->stop_proxy;
    for (uint32_t i = 0; i < c->num_ccw_rails; ++i) c->ccw_rails[i].rail_stop_flag = &c->stop_proxy;

    const Rail* r0 = c->first_rail();
    const char* topo_str = (ws == 2u) ? "TP2_DIRECT"
                         : (ws == 4u) ? "TP4_2HOP_RING"
                         : ((c->tp3_topo == Tp3Topology::Chain)
                                ? "TP3_OPEN_CHAIN"
                                : (c->tp3_has_routed_edge ? "TP3_RING_L3" : "TP3_RING_DIRECT"));
    std::fprintf(stderr,
                 "[spark_roce] rank=%u/%u READY topo=%s relay=%d: cw_rails=%u ccw_rails=%u active_mtu=%u inline=%uB watchdog=2s pkt_seq_err0=%llu retrans0=%llu\n",
                 c->rank, c->world_size, topo_str,
                 (c->tp3_topo == Tp3Topology::Chain) ? static_cast<int>(c->tp3_relay_rank) : -1,
                 c->num_cw_rails, c->num_ccw_rails,
                 r0 ? r0->negotiated_mtu : 0u,
                 r0 ? r0->max_inline : 0u,
                 r0 ? static_cast<unsigned long long>(r0->init_pkt_seq_err) : 0ULL,
                 r0 ? static_cast<unsigned long long>(r0->init_roce_retrans) : 0ULL);

    c->stop_watcher.store(false, std::memory_order_relaxed);
    c->stop_proxy.store(false, std::memory_order_relaxed);
    c->watcher_thread = std::thread([c]() { c->watcher_loop(); });
    c->proxy_thread   = std::thread([c]() { c->proxy_loop(); });

    *out_comm = c;
    return BE_OK;
}

extern "C" int32_t be_roce_get_topology(
    const be_roce_comm_t *c,
    uint32_t             *out_mode,
    uint32_t             *out_relay_rank)
{
    if (!c) return BE_ERR_INVALID_ARG;
    uint32_t mode = 0u;
    if (c->world_size == 4u)      mode = 3u;
    else if (c->world_size == 3u) mode = (c->tp3_topo == Tp3Topology::Chain) ? 2u : 1u;
    if (out_mode)       *out_mode       = mode;
    if (out_relay_rank) *out_relay_rank = (c->tp3_topo == Tp3Topology::Chain) ? c->tp3_relay_rank : 0xFFFFFFFFu;
    return BE_OK;
}

extern "C" void be_roce_close(be_roce_comm_t *c) {
    if (!c) return;
    /* Stop peer-loss watcher immediately (before closing ctrl_fds so clean shutdown never logs a false peer loss),
     * then signal fault & stop proxy BEFORE cudaDeviceSynchronize() so any waiting GPU kernel exits immediately! */
    c->stop_watcher.store(true, std::memory_order_release);
    if (c->wake_pipe[1] >= 0) {
        const char wake_byte = 1;
        ssize_t wr = ::write(c->wake_pipe[1], &wake_byte, 1);
        (void)wr;
    }
    c->stop_proxy.store(true, std::memory_order_release);
    if (c->h_ctx) {
        __atomic_store_n(const_cast<uint32_t*>(&c->h_ctx->fault), 1u, __ATOMIC_RELEASE);
    }
    if (c->watcher_thread.joinable()) c->watcher_thread.join();
    if (c->proxy_thread.joinable())   c->proxy_thread.join();
    cudaDeviceSynchronize();
    if (c->d_agv_in)   { cudaFree(c->d_agv_in);   c->d_agv_in = nullptr;   c->d_agv_in_cap = 0; }
    if (c->d_agv_out)  { cudaFree(c->d_agv_out);  c->d_agv_out = nullptr;  c->d_agv_out_cap = 0; }
    if (c->d_rs4_pack) { cudaFree(c->d_rs4_pack); c->d_rs4_pack = nullptr; c->d_rs4_pack_cap = 0; }

    uint64_t tot_pse = 0ULL, tot_ret = 0ULL;
    for (uint32_t r = 0; r < c->num_cw_rails; ++r) {
        uint64_t dp = read_ib_hw_counter(c->cw_rails[r].dev_name, "packet_seq_err") - c->cw_rails[r].init_pkt_seq_err;
        uint64_t dr = read_ib_hw_counter(c->cw_rails[r].dev_name, "roce_adp_retrans") - c->cw_rails[r].init_roce_retrans;
        tot_pse += dp; tot_ret += dr;
        if (dp > 0ULL || dr > 0ULL) {
            std::fprintf(stderr, "[spark_roce] rank=%u cw_rail[%u]=%s packet_seq_err_delta=%llu roce_adp_retrans_delta=%llu\n",
                         c->rank, r, c->cw_rails[r].dev_name.c_str(),
                         static_cast<unsigned long long>(dp), static_cast<unsigned long long>(dr));
        }
    }
    for (uint32_t r = 0; r < c->num_ccw_rails; ++r) {
        uint64_t dp = read_ib_hw_counter(c->ccw_rails[r].dev_name, "packet_seq_err") - c->ccw_rails[r].init_pkt_seq_err;
        uint64_t dr = read_ib_hw_counter(c->ccw_rails[r].dev_name, "roce_adp_retrans") - c->ccw_rails[r].init_roce_retrans;
        tot_pse += dp; tot_ret += dr;
        if (dp > 0ULL || dr > 0ULL) {
            std::fprintf(stderr, "[spark_roce] rank=%u ccw_rail[%u]=%s packet_seq_err_delta=%llu roce_adp_retrans_delta=%llu\n",
                         c->rank, r, c->ccw_rails[r].dev_name.c_str(),
                         static_cast<unsigned long long>(dp), static_cast<unsigned long long>(dr));
        }
    }
    if (c->world_size > 1u && (c->num_cw_rails + c->num_ccw_rails) > 0u) {
        std::fprintf(stderr, "[spark_roce] rank=%u/%u CLOSE pkt_seq_err_delta=%llu roce_adp_retrans_delta=%llu\n",
                     c->rank, c->world_size,
                     static_cast<unsigned long long>(tot_pse),
                     static_cast<unsigned long long>(tot_ret));
    }

    for (int r = 0; r < kMaxRails; ++r) {
        c->cw_rails[r].destroy();
        c->ccw_rails[r].destroy();
    }
    if (c->ev) cudaEventDestroy(c->ev);
    for (int s = 0; s < kRingSlots; ++s) {
        if (c->h_send[s]) cudaFreeHost(c->h_send[s]);
        for (int p = 0; p < kMaxPeers; ++p) {
            if (c->h_recv[s][p]) cudaFreeHost(c->h_recv[s][p]);
        }
    }
    if (c->d_bar) cudaFree(c->d_bar);
    if (c->h_ctx) cudaFreeHost(c->h_ctx);
    const char bye_byte = 'Q';
    const int sflags = MSG_DONTWAIT
#ifdef MSG_NOSIGNAL
                     | MSG_NOSIGNAL
#endif
                     ;
    for (int i = 0; i < kMaxWorld; ++i) {
        if (c->ctrl_fds[i] >= 0) {
            ssize_t sw = ::send(c->ctrl_fds[i], &bye_byte, 1, sflags);
            (void)sw;
            ::close(c->ctrl_fds[i]);
            c->ctrl_fds[i] = -1;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (c->wake_pipe[i] >= 0) { ::close(c->wake_pipe[i]); c->wake_pipe[i] = -1; }
    }
    delete c;
}

extern "C" int32_t be_roce_check_fault(const be_roce_comm_t *c) {
    if (!c || c->world_size <= 1u || !c->h_ctx) return BE_OK;
    return (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u)
        ? BE_ERR_COMM_FAILED : BE_OK;
}

extern "C" int32_t be_roce_allreduce_bf16(be_roce_comm_t *c, void *d_buf, size_t elems, void *cuda_stream) {
    if (!c) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u || elems == 0) return BE_OK;
    if (!d_buf) return BE_ERR_INVALID_ARG;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t max_elems = (c->buf_bytes / sizeof(uint16_t)) & ~7ULL;
    if (max_elems == 0) return BE_ERR_INVALID_ARG;
    uint16_t *p = static_cast<uint16_t*>(d_buf);
    size_t off = 0;
    while (off < elems) {
        const size_t chunk = std::min(max_elems, elems - off);
        be_roce_launch_allreduce_bf16_zerosync(c->d_ctx, p + off, chunk, static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}


extern "C" int32_t be_roce_allreduce_f32(be_roce_comm_t *c, float *d_buf, size_t elems, void *cuda_stream) {
    if (!c) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u || elems == 0) return BE_OK;
    if (!d_buf) return BE_ERR_INVALID_ARG;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t max_elems = c->buf_bytes / sizeof(float);
    if (max_elems == 0) return BE_ERR_INVALID_ARG;
    size_t off = 0;
    while (off < elems) {
        const size_t chunk = std::min(max_elems, elems - off);
        be_roce_launch_allreduce_f32_zerosync(c->d_ctx, d_buf + off, chunk, static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}


extern "C" int32_t be_roce_allreduce_rmsnorm_bf16(
    be_roce_comm_t *c,
    const void     *d_local_bf16,
    const void     *d_extra_bf16,
    void           *d_residual_bf16,
    const void     *d_norm_w_bf16,
    void           *d_out_bf16,
    uint32_t        rows,
    uint32_t        cols,
    float           eps,
    void           *cuda_stream)
{
    if (!c || !d_local_bf16 || !d_norm_w_bf16 || !d_out_bf16) {
        return BE_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u) return BE_OK;
    if (c->world_size > 1u &&
        __atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(uint16_t);
    const uint32_t max_rows = (c->world_size > 1u) ? static_cast<uint32_t>(c->buf_bytes / row_bytes) : rows;
    if (max_rows == 0u) return BE_ERR_INVALID_ARG;
    const auto* lp = static_cast<const uint16_t*>(d_local_bf16);
    const auto* ep = static_cast<const uint16_t*>(d_extra_bf16);
    auto*       rp = static_cast<uint16_t*>(d_residual_bf16);
    auto*       op = static_cast<uint16_t*>(d_out_bf16);
    uint32_t off = 0u;
    while (off < rows) {
        const uint32_t chunk = std::min(max_rows, rows - off);
        const size_t elem_off = static_cast<size_t>(off) * cols;
        be_roce_launch_allreduce_rmsnorm_bf16(
            c->d_ctx, lp + elem_off, ep ? (ep + elem_off) : nullptr,
            rp ? (rp + elem_off) : nullptr, d_norm_w_bf16, op + elem_off,
            chunk, cols, eps, static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}


extern "C" int32_t be_roce_allreduce_rmsnorm_fp8(
    be_roce_comm_t *c,
    const void     *d_local_bf16,
    const void     *d_extra_bf16,
    void           *d_residual_bf16,
    const void     *d_norm_w_bf16,
    void           *d_out_fp8_e4m3,
    void           *d_out_ue8m0_scales,
    uint32_t        rows,
    uint32_t        cols,
    float           eps,
    void           *cuda_stream)
{
    if (!c || !d_local_bf16 || !d_norm_w_bf16 || !d_out_fp8_e4m3 || !d_out_ue8m0_scales || (cols & 31u) != 0u) {
        return BE_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u) return BE_OK;
    if (c->world_size > 1u &&
        __atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(uint16_t);
    const uint32_t max_rows = (c->world_size > 1u) ? static_cast<uint32_t>(c->buf_bytes / row_bytes) : rows;
    if (max_rows == 0u) return BE_ERR_INVALID_ARG;
    const auto* lp = static_cast<const uint16_t*>(d_local_bf16);
    const auto* ep = static_cast<const uint16_t*>(d_extra_bf16);
    auto*       rp = static_cast<uint16_t*>(d_residual_bf16);
    auto*       fp = static_cast<uint8_t*>(d_out_fp8_e4m3);
    auto*       sp = static_cast<uint8_t*>(d_out_ue8m0_scales);
    uint32_t off = 0u;
    while (off < rows) {
        const uint32_t chunk = std::min(max_rows, rows - off);
        const size_t elem_off = static_cast<size_t>(off) * cols;
        be_roce_launch_allreduce_rmsnorm_fp8(
            c->d_ctx, lp + elem_off, ep ? (ep + elem_off) : nullptr,
            rp ? (rp + elem_off) : nullptr, d_norm_w_bf16,
            fp + elem_off, sp + static_cast<size_t>(off) * (cols >> 5u),
            chunk, cols, eps, static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}


extern "C" int32_t be_roce_allreduce_f32_bf16wire_resnorm(
    be_roce_comm_t *c,
    const float    *d_local_f32,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream)
{
    if (!c || !d_local_f32 || rows == 0u || cols == 0u) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(uint16_t);
    uint32_t max_rows = static_cast<uint32_t>(c->buf_bytes / row_bytes);
    if (max_rows == 0u) return BE_ERR_INVALID_ARG;
    if (max_rows > 16u) max_rows &= ~15u;

    uint32_t off = 0u;
    while (off < rows) {
        const uint32_t chunk = std::min(max_rows, rows - off);
        const bool is_last = (off + chunk == rows);
        const uint32_t chunk_pad = (is_last && rows_pad > rows) ? (chunk + (rows_pad - rows)) : chunk;
        const size_t elem_off = static_cast<size_t>(off) * cols;
        uint8_t* fp8_ptr = d_out_fp8_e4m3 ? (reinterpret_cast<uint8_t*>(d_out_fp8_e4m3) + elem_off) : nullptr;
        be_roce_launch_allreduce_f32_bf16wire_resnorm(
            c->d_ctx,
            d_local_f32 + elem_off,
            d_x_res_f32 ? (d_x_res_f32 + elem_off) : nullptr,
            d_post_norm_w, d_next_norm_w,
            d_out_norm_f32 ? (d_out_norm_f32 + elem_off) : nullptr,
            fp8_ptr,
            d_out_sx_f32 ? (d_out_sx_f32 + off) : nullptr,
            chunk, chunk_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32,
            static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_allreduce_f32_bf16wire_resnorm_q8(
    be_roce_comm_t *c,
    const float    *d_local_f32,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    int8_t         *d_out_q8,
    float          *d_out_qsc,
    float          *d_out_qsum,
    uint32_t        rows,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream)
{
    if (!c || !d_local_f32 || rows == 0u || cols == 0u) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(uint16_t);
    uint32_t max_rows = static_cast<uint32_t>(c->buf_bytes / row_bytes);
    if (max_rows == 0u) return BE_ERR_INVALID_ARG;
    if (max_rows > 16u) max_rows &= ~15u;
    const uint32_t n_g64 = (cols + 63u) >> 6u;

    uint32_t off = 0u;
    while (off < rows) {
        const uint32_t chunk = std::min(max_rows, rows - off);
        const size_t elem_off = static_cast<size_t>(off) * cols;
        const size_t grp_off  = static_cast<size_t>(off) * n_g64;
        be_roce_launch_allreduce_f32_bf16wire_resnorm_q8(
            c->d_ctx,
            d_local_f32 + elem_off,
            d_x_res_f32 ? (d_x_res_f32 + elem_off) : nullptr,
            d_post_norm_w, d_next_norm_w,
            d_out_norm_f32 ? (d_out_norm_f32 + elem_off) : nullptr,
            d_out_q8 ? (d_out_q8 + grp_off * 64ULL) : nullptr,
            d_out_qsc ? (d_out_qsc + grp_off) : nullptr,
            d_out_qsum ? (d_out_qsum + grp_off) : nullptr,
            chunk, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32,
            static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}


extern "C" int32_t be_roce_allreduce_f32_bf16wire_resnorm_fp8_g128(
    be_roce_comm_t *c,
    const float    *d_local_f32,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_fp8_g128_sc,
    uint32_t        rows,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream)
{
    if (!c || !d_local_f32 || rows == 0u || cols == 0u) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(uint16_t);
    uint32_t max_rows = static_cast<uint32_t>(c->buf_bytes / row_bytes);
    if (max_rows == 0u) return BE_ERR_INVALID_ARG;
    if (max_rows > 16u) max_rows &= ~15u;
    const uint32_t n_g128 = (cols + 127u) >> 7u;

    uint32_t off = 0u;
    while (off < rows) {
        const uint32_t chunk = std::min(max_rows, rows - off);
        const size_t elem_off = static_cast<size_t>(off) * cols;
        const size_t grp_off  = static_cast<size_t>(off) * n_g128;
        uint8_t* fp8_ptr = d_out_fp8_e4m3 ? (reinterpret_cast<uint8_t*>(d_out_fp8_e4m3) + elem_off) : nullptr;
        be_roce_launch_allreduce_f32_bf16wire_resnorm_fp8_g128(
            c->d_ctx,
            d_local_f32 + elem_off,
            d_x_res_f32 ? (d_x_res_f32 + elem_off) : nullptr,
            d_post_norm_w, d_next_norm_w,
            d_out_norm_f32 ? (d_out_norm_f32 + elem_off) : nullptr,
            fp8_ptr,
            d_out_fp8_g128_sc ? (d_out_fp8_g128_sc + grp_off) : nullptr,
            chunk, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32,
            static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_argmax_allgather_u64(
    be_roce_comm_t *c,
    const uint64_t *d_local_pairs,
    int32_t        *d_out_argmax,
    uint32_t        rows,
    void           *cuda_stream)
{
    if (!c || !d_local_pairs || !d_out_argmax || rows == 0u || rows > 32u) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    be_roce_launch_argmax_allgather_u64(c->d_ctx, d_local_pairs, d_out_argmax, rows, static_cast<cudaStream_t>(cuda_stream));
    return BE_OK;
}

extern "C" int32_t be_roce_allgather_u64_ring(
    be_roce_comm_t *c,
    const uint64_t *d_local_u64,
    uint64_t       *d_out_all_u64,
    uint32_t        count_u64,
    void           *cuda_stream)
{
    if (!c || !d_local_u64 || !d_out_all_u64 || count_u64 == 0u || count_u64 > 256u) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u) {
        cudaMemcpyAsync(d_out_all_u64, d_local_u64, static_cast<size_t>(count_u64) * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cuda_stream));
        return BE_OK;
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    be_roce_launch_allgather_u64_ring(c->d_ctx, d_local_u64, d_out_all_u64, count_u64, static_cast<cudaStream_t>(cuda_stream));
    return BE_OK;
}

static int32_t roce_c0_mxfp8_impl(
    be_roce_comm_t *c,
    const void     *d_c0_bf16,
    const float    *d_sx_in,
    const float    *d_sw_in,
    const float    *d_bias,
    void           *d_x_res,
    uint32_t        x_is_bf16,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream)
{
    if (!c || !d_c0_bf16 || !d_sx_in || !d_sw_in || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return BE_ERR_INVALID_ARG;
    }
    if (c->world_size <= 1u) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t row_wire = (static_cast<size_t>(cols) + static_cast<size_t>(cols >> 5u) + 63ULL) & ~63ULL;
    const size_t usable_bytes = (c->buf_bytes > 256ULL) ? (c->buf_bytes - 256ULL) : 0ULL;
    const uint32_t max_rows_single = static_cast<uint32_t>(usable_bytes / row_wire);
    uint32_t max_rows = (c->world_size == 2u) ? (max_rows_single * 4u)
                      : ((c->world_size == 3u) ? (max_rows_single * 3u)
                      : ((c->world_size == 4u) ? ((max_rows_single * 8u) / 3u) : max_rows_single));
    if (max_rows == 0u) return BE_ERR_INVALID_ARG;
    if (max_rows > 16u) max_rows &= ~15u;

    const auto* c0_u16 = static_cast<const uint16_t*>(d_c0_bf16);
    const size_t x_esize = x_is_bf16 ? sizeof(uint16_t) : sizeof(float);
    uint32_t off = 0u;
    while (off < rows) {
        const uint32_t chunk = std::min(max_rows, rows - off);
        const bool is_last = (off + chunk == rows);
        const uint32_t chunk_pad = (is_last && rows_pad > rows) ? (chunk + (rows_pad - rows)) : chunk;
        const size_t elem_off = static_cast<size_t>(off) * cols;
        uint8_t* fp8_ptr = d_out_fp8_e4m3 ? (reinterpret_cast<uint8_t*>(d_out_fp8_e4m3) + elem_off) : nullptr;
        void* x_ptr = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + elem_off * x_esize) : nullptr;
        be_roce_launch_allreduce_c0_mxfp8wire_resnorm(
            c->h_ctx, c->d_ctx, &c->pipe_next_slot,
            c0_u16 + elem_off,
            d_sx_in + off,
            d_sw_in,
            d_bias,
            x_ptr, x_is_bf16,
            d_post_norm_w, d_next_norm_w,
            d_out_norm_f32 ? (d_out_norm_f32 + elem_off) : nullptr,
            fp8_ptr,
            d_out_sx_f32 ? (d_out_sx_f32 + off) : nullptr,
            chunk, chunk_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32,
            static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}


extern "C" int32_t be_roce_allreduce_c0_mxfp8wire_resnorm(
    be_roce_comm_t *c,
    const void     *d_c0_bf16,
    const float    *d_sx_in,
    const float    *d_sw_in,
    const float    *d_bias,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream)
{
    return roce_c0_mxfp8_impl(
        c, d_c0_bf16, d_sx_in, d_sw_in, d_bias, d_x_res_f32, 0u,
        d_post_norm_w, d_next_norm_w, d_out_norm_f32, d_out_fp8_e4m3, d_out_sx_f32,
        rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32, cuda_stream);
}

extern "C" int32_t be_roce_allreduce_c0_mxfp8wire_resnorm_bf16x(
    be_roce_comm_t *c,
    const void     *d_c0_bf16,
    const float    *d_sx_in,
    const float    *d_sw_in,
    const float    *d_bias,
    void           *d_x_res_bf16,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream)
{
    return roce_c0_mxfp8_impl(
        c, d_c0_bf16, d_sx_in, d_sw_in, d_bias, d_x_res_bf16, 1u,
        d_post_norm_w, d_next_norm_w, d_out_norm_f32, d_out_fp8_e4m3, d_out_sx_f32,
        rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32, cuda_stream);
}

extern "C" int32_t be_roce_reduce_scatter_mxfp8(
    be_roce_comm_t *c, const void *d_in_bf16, void *d_out_bf16, size_t total_elems, void *cuda_stream)
{
    if (!c || !d_in_bf16 || !d_out_bf16) return BE_ERR_INVALID_ARG;
    const uint32_t ws = c->world_size;
    if (ws <= 1u) {
        cudaMemcpyAsync(d_out_bf16, d_in_bf16, total_elems * 2, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cuda_stream));
        return BE_OK;
    }
    if ((total_elems % (32ULL * ws)) != 0ULL) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const size_t part_elems = total_elems / ws;
    const size_t peer_cnt   = ws - 1u; /* 1 for WS=2, 2 for WS=3, 3 for WS=4 */
    /* Auto-chunk along each rank's shard so arbitrary sizes work cleanly */
    const size_t max_part_wire = (c->buf_bytes / peer_cnt) & ~63ULL;
    size_t max_chunk_elems = ((max_part_wire * 32ULL) / 33ULL) & ~31ULL;
    if (max_chunk_elems == 0ULL) return BE_ERR_INVALID_ARG;

    /* Drain all in-flight GPU stream/device collectives before reading dev_seq or writing h_send! */
    cudaDeviceSynchronize();
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const uint16_t* in_u16  = static_cast<const uint16_t*>(d_in_bf16);
    uint16_t*       out_u16 = static_cast<uint16_t*>(d_out_bf16);

    for (size_t off = 0ULL; off < part_elems; off += max_chunk_elems) {
        const size_t n = std::min(max_chunk_elems, part_elems - off);
        const size_t g = n >> 5u;
        const size_t q_wire = (n + g + 63ULL) & ~63ULL;
        const int s = static_cast<int>(__atomic_load_n(const_cast<const uint64_t*>(&c->h_ctx->dev_seq), __ATOMIC_ACQUIRE) & 3ULL);
        uint8_t* send_base = static_cast<uint8_t*>(c->d_send[s]);

        if (ws == 2u) {
            const uint32_t rem_r = 1u - c->rank;
            be_roce_launch_pack_mxfp8(in_u16 + rem_r * part_elems + off, send_base, send_base + n, n, st);
            cudaEventRecord(c->ev, st);
            cudaEventSynchronize(c->ev);
            int done_slot = 0;
            if (!c->host_exchange_bytes(done_slot, q_wire)) return BE_ERR_COMM_FAILED;
            const uint8_t* recv_fp8 = static_cast<const uint8_t*>(c->d_recv[done_slot][0]);
            be_roce_launch_reduce_mxfp8_tp2(
                in_u16 + c->rank * part_elems + off, recv_fp8, recv_fp8 + n, out_u16 + off, n, c->rank, st);
        } else if (ws == 3u) {
            /* WS == 3: Balanced 3-Way RS3 (Closed 3-Ring & Switchless Open-Chain Relay-First!)
             * Pack [0..q): CW peer (r+1)%3, [q..2q): CCW peer (r+2)%3 */
            const uint32_t r_cw  = (c->rank + 1u) % 3u;
            const uint32_t r_ccw = (c->rank + 2u) % 3u;
            be_roce_launch_pack_mxfp8(in_u16 + r_cw  * part_elems + off, send_base,          send_base + n,          n, st);
            be_roce_launch_pack_mxfp8(in_u16 + r_ccw * part_elems + off, send_base + q_wire, send_base + q_wire + n, n, st);
            cudaEventRecord(c->ev, st);
            cudaEventSynchronize(c->ev);
            int done_slot = 0;
            if (!c->host_exchange_bytes_op(done_slot, q_wire, 1u)) return BE_ERR_COMM_FAILED;
            const uint8_t* cw_fp8  = static_cast<const uint8_t*>(c->d_recv[done_slot][0]);
            const uint8_t* ccw_fp8 = static_cast<const uint8_t*>(c->d_recv[done_slot][1]);
            be_roce_launch_reduce_mxfp8_ws3(
                in_u16 + c->rank * part_elems + off, cw_fp8, cw_fp8 + n, ccw_fp8, ccw_fp8 + n,
                out_u16 + off, n, c->rank, st);
        } else {
            /* WS == 4: 800 Gbps Balanced 4-Rail Switchless RS4!
             * Pack [0..q): CW peer (r+1)&3, [q..2q): CCW peer (r+3)&3, [2q..3q): OPP peer (r+2)&3 */
            const uint32_t r_cw  = (c->rank + 1u) & 3u;
            const uint32_t r_ccw = (c->rank + 3u) & 3u;
            const uint32_t r_opp = (c->rank + 2u) & 3u;
            be_roce_launch_pack_mxfp8(in_u16 + r_cw  * part_elems + off, send_base,                send_base + n,                n, st);
            be_roce_launch_pack_mxfp8(in_u16 + r_ccw * part_elems + off, send_base + q_wire,       send_base + q_wire + n,       n, st);
            be_roce_launch_pack_mxfp8(in_u16 + r_opp * part_elems + off, send_base + 2ULL * q_wire, send_base + 2ULL * q_wire + n, n, st);
            cudaEventRecord(c->ev, st);
            cudaEventSynchronize(c->ev);
            int done_slot = 0;
            if (!c->host_exchange_bytes_op(done_slot, q_wire, 1u)) return BE_ERR_COMM_FAILED;
            const uint8_t* cw_fp8  = static_cast<const uint8_t*>(c->d_recv[done_slot][0]);
            const uint8_t* ccw_fp8 = static_cast<const uint8_t*>(c->d_recv[done_slot][1]);
            const uint8_t* opp_fp8 = static_cast<const uint8_t*>(c->d_recv[done_slot][2]);
            be_roce_launch_reduce_mxfp8_ws4(
                in_u16 + c->rank * part_elems + off,
                cw_fp8, cw_fp8 + n, ccw_fp8, ccw_fp8 + n, opp_fp8, opp_fp8 + n,
                out_u16 + off, n, c->rank, st);
        }
        if (off + n < part_elems) {
            cudaEventRecord(c->ev, st);
            cudaEventSynchronize(c->ev);
        }
    }
    return BE_OK;
}

extern "C" int32_t be_roce_broadcast_bytes(
    be_roce_comm_t *c, void *d_buf, size_t nbytes, uint32_t root_rank, void *cuda_stream)
{
    if (!c || !d_buf || root_rank >= c->world_size) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u || nbytes == 0ULL) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t max_chunk = c->buf_bytes & ~15ULL;
    if (max_chunk == 0ULL) return BE_ERR_INVALID_ARG;
    uint8_t* p = static_cast<uint8_t*>(d_buf);
    size_t off = 0ULL;
    while (off < nbytes) {
        const size_t chunk = std::min(max_chunk, nbytes - off);
        be_roce_launch_bcast_bytes_zerosync(
            c->d_ctx, p + off, static_cast<uint32_t>(chunk), root_rank, static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_allgather_fp8(
    be_roce_comm_t *c, const void *d_in_local, void *d_out_full, size_t local_bytes, void *cuda_stream)
{
    if (!c || !d_in_local || !d_out_full) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (local_bytes == 0ULL) return BE_OK;
    if (c->world_size <= 1u) {
        if (d_out_full != d_in_local) {
            cudaMemcpyAsync(d_out_full, d_in_local, local_bytes, cudaMemcpyDeviceToDevice, st);
        }
        return BE_OK;
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t max_chunk = c->buf_bytes & ~15ULL;
    if (max_chunk == 0ULL) return BE_ERR_INVALID_ARG;
    const uint8_t* pin = static_cast<const uint8_t*>(d_in_local);
    size_t off = 0ULL;
    while (off < local_bytes) {
        const size_t chunk = std::min(max_chunk, local_bytes - off);
        be_roce_launch_allgather_bytes_zerosync(
            c->d_ctx, pin + off, d_out_full,
            static_cast<uint32_t>(chunk), static_cast<uint64_t>(off),
            static_cast<uint64_t>(local_bytes), st);
        off += chunk;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_allgather_bf16_relayfree_4(
    be_roce_comm_t *c,
    const void     *d_in_local_bf16,
    void           *d_out_full_bf16,
    size_t          shard_elems,
    void           *cuda_stream)
{
    if (!c || !d_in_local_bf16 || !d_out_full_bf16 || c->world_size != 4u) return BE_ERR_INVALID_ARG;
    if (shard_elems == 0ULL) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t shard_bytes = shard_elems * sizeof(uint16_t);
    if (shard_bytes > c->buf_bytes) {
        return be_roce_allgather_bytes_relayfree_4(c, d_in_local_bf16, d_out_full_bf16, shard_bytes, cuda_stream);
    }
    be_roce_launch_allgather_bf16_relayfree_4(
        c->d_ctx, d_in_local_bf16, d_out_full_bf16, shard_elems, static_cast<cudaStream_t>(cuda_stream));
    return BE_OK;
}

extern "C" int32_t be_roce_reducescatter_fp32_paired_4(
    be_roce_comm_t *c,
    const float    *d_in_full_f32,
    float          *d_out_shard_f32,
    size_t          shard_elems,
    void           *cuda_stream)
{
    if (!c || !d_in_full_f32 || !d_out_shard_f32 || c->world_size != 4u) return BE_ERR_INVALID_ARG;
    if (shard_elems == 0ULL) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (2ULL * shard_elems * sizeof(float) <= c->buf_bytes) {
        be_roce_launch_reducescatter_fp32_paired_4(
            c->d_ctx, d_in_full_f32, d_out_shard_f32, shard_elems, st);
        return BE_OK;
    }
    const size_t max_chunk = (c->buf_bytes / (2ULL * sizeof(float))) & ~3ULL;
    if (max_chunk == 0ULL) return BE_ERR_INVALID_ARG;
    const size_t need_pack = 4ULL * max_chunk;
    if (c->d_rs4_pack_cap < need_pack) {
        if (c->d_rs4_pack) { cudaFree(c->d_rs4_pack); c->d_rs4_pack = nullptr; c->d_rs4_pack_cap = 0; }
        if (cudaMalloc(&c->d_rs4_pack, need_pack * sizeof(float)) != cudaSuccess || !c->d_rs4_pack) {
            return BE_ERR_ALLOC_FAILED;
        }
        c->d_rs4_pack_cap = need_pack;
    }
    size_t off = 0ULL;
    while (off < shard_elems) {
        const size_t cur = std::min(max_chunk, shard_elems - off);
        for (uint32_t r = 0u; r < 4u; ++r) {
            cudaMemcpyAsync(c->d_rs4_pack + static_cast<size_t>(r) * cur,
                            d_in_full_f32 + static_cast<size_t>(r) * shard_elems + off,
                            cur * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        be_roce_launch_reducescatter_fp32_paired_4(
            c->d_ctx, c->d_rs4_pack, d_out_shard_f32 + off, cur, st);
        off += cur;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_allreduce_bf16_mxfp8_4(
    be_roce_comm_t *c,
    void           *d_buf_bf16,
    size_t          elems,
    void           *cuda_stream)
{
    if (!c || !d_buf_bf16) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u || elems == 0ULL) return BE_OK;
    if (c->world_size != 4u || elems < 1024ULL || (elems & 7ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(d_buf_bf16) & 15ULL) != 0ULL) {
        return be_roce_allreduce_bf16(c, d_buf_bf16, elems, cuda_stream);
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    /* Compute max q_elems (multiple of 256 so tot_tg is a multiple of 32 for full-warp shfl!) */
    const size_t max_q_wire = (c->buf_bytes / 3ULL) & ~127ULL;
    const size_t max_half_w = max_q_wire >> 1u;
    if (max_half_w < 256ULL) {
        return be_roce_allreduce_bf16(c, d_buf_bf16, elems, cuda_stream);
    }
    const size_t max_half_g = ((max_half_w - 64ULL) / 33ULL) & ~3ULL;
    const size_t max_q_el   = (max_half_g << 6u);
    const size_t max_chunk  = max_q_el << 2u;
    if (max_chunk < 1024ULL) {
        return be_roce_allreduce_bf16(c, d_buf_bf16, elems, cuda_stream);
    }
    uint16_t* p = static_cast<uint16_t*>(d_buf_bf16);
    size_t off = 0ULL;
    while (off < elems) {
        const size_t cur = std::min(max_chunk, elems - off);
        if (cur < 1024ULL) {
            be_roce_launch_allreduce_bf16_zerosync(c->d_ctx, p + off, cur, static_cast<cudaStream_t>(cuda_stream));
        } else {
            const size_t q_el   = (((cur + 3ULL) >> 2u) + 255ULL) & ~255ULL;
            const size_t h_el   = q_el >> 1u;
            const size_t h_grp  = h_el >> 5u;
            const size_t h_wire = (h_el + h_grp + 63ULL) & ~63ULL;
            be_roce_launch_allreduce_bf16_mxfp8_4(
                c->d_ctx, p + off, cur, q_el, h_wire, static_cast<cudaStream_t>(cuda_stream));
        }
        off += cur;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_reducescatter_bf16_mxfp8_4_add(
    be_roce_comm_t *c,
    const void     *d_in_full_bf16,
    void           *d_out_shard_bf16,
    const void     *d_add_opt_bf16,
    size_t          shard_elems,
    void           *cuda_stream)
{
    if (!c || !d_in_full_bf16 || !d_out_shard_bf16) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (shard_elems == 0ULL) return BE_OK;
    if (c->world_size <= 1u) {
        if (d_out_shard_bf16 != d_in_full_bf16) {
            cudaMemcpyAsync(d_out_shard_bf16, d_in_full_bf16, shard_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st);
        }
        return BE_OK;
    }
    if (c->world_size != 4u || (shard_elems & 7ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(d_in_full_bf16) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(d_out_shard_bf16) & 15ULL) != 0ULL ||
        (d_add_opt_bf16 != nullptr && (reinterpret_cast<uintptr_t>(d_add_opt_bf16) & 15ULL) != 0ULL)) {
        if (d_add_opt_bf16 != nullptr) return BE_ERR_INVALID_ARG;
        return be_roce_reduce_scatter_mxfp8(c, d_in_full_bf16, d_out_shard_bf16, shard_elems * c->world_size, cuda_stream);
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t max_q_wire = (c->buf_bytes / 3ULL) & ~127ULL;
    const size_t max_half_w = max_q_wire >> 1u;
    if (max_half_w < 256ULL) {
        if (d_add_opt_bf16 != nullptr) return BE_ERR_INVALID_ARG;
        return be_roce_reduce_scatter_mxfp8(c, d_in_full_bf16, d_out_shard_bf16, shard_elems * 4ULL, cuda_stream);
    }
    const size_t max_half_g = ((max_half_w - 64ULL) / 33ULL) & ~3ULL;
    const size_t max_q_el   = (max_half_g << 6u);
    if (max_q_el < 256ULL) {
        if (d_add_opt_bf16 != nullptr) return BE_ERR_INVALID_ARG;
        return be_roce_reduce_scatter_mxfp8(c, d_in_full_bf16, d_out_shard_bf16, shard_elems * 4ULL, cuda_stream);
    }
    const uint16_t* pin  = static_cast<const uint16_t*>(d_in_full_bf16);
    uint16_t*       pout = static_cast<uint16_t*>(d_out_shard_bf16);
    const uint16_t* padd = static_cast<const uint16_t*>(d_add_opt_bf16);
    size_t off = 0ULL;
    while (off < shard_elems) {
        const size_t cur    = std::min(max_q_el, shard_elems - off);
        const size_t q_el   = (cur + 255ULL) & ~255ULL;
        const size_t h_el   = q_el >> 1u;
        const size_t h_grp  = h_el >> 5u;
        const size_t h_wire = (h_el + h_grp + 63ULL) & ~63ULL;
        be_roce_launch_reducescatter_bf16_mxfp8_4(
            c->d_ctx, pin + off, pout + off, padd ? (padd + off) : nullptr,
            shard_elems, cur, q_el, h_wire, st);
        off += cur;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_reducescatter_bf16_mxfp8_4(
    be_roce_comm_t *c,
    const void     *d_in_full_bf16,
    void           *d_out_shard_bf16,
    size_t          shard_elems,
    void           *cuda_stream)
{
    return be_roce_reducescatter_bf16_mxfp8_4_add(
        c, d_in_full_bf16, d_out_shard_bf16, nullptr, shard_elems, cuda_stream);
}

extern "C" int32_t be_roce_rs4_mxfp8_try_combine_pack_half(
    be_roce_comm_t *c,
    const uint8_t  *down_fp8,
    const uint8_t  *down_sc,
    const int32_t  *inv_sorted,
    const int32_t  *top_ids,
    const float    *top_w,
    void           *d_own_shard_bf16,
    int32_t         M_loc,
    int32_t         M_h_loc,
    int32_t         half_idx,
    int32_t         D,
    int32_t         topk,
    int32_t         ep_start,
    int32_t         ep_end,
    void           *cuda_stream)
{
    if (!c || c->world_size != 4u || !down_fp8 || !down_sc || !top_ids || !top_w || !d_own_shard_bf16) return 0;
    if (M_h_loc <= 0 || D <= 0 || (D & 31) != 0 || (reinterpret_cast<uintptr_t>(d_own_shard_bf16) & 15ULL) != 0ULL) return 0;
    const size_t shard_elems = static_cast<size_t>(M_h_loc) * static_cast<size_t>(D);
    if ((shard_elems & 255ULL) != 0ULL) return 0;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) return 0;
    const size_t max_q_wire = (c->buf_bytes / 3ULL) & ~127ULL;
    const size_t max_half_w = max_q_wire >> 1u;
    if (max_half_w < 256ULL) return 0;
    const size_t max_half_g = ((max_half_w - 64ULL) / 33ULL) & ~3ULL;
    const size_t max_q_el   = (max_half_g << 6u);
    if (shard_elems > max_q_el) return 0;
    const size_t q_el   = shard_elems;
    const size_t h_el   = q_el >> 1u;
    const size_t h_grp  = h_el >> 5u;
    const size_t h_wire = (h_el + h_grp + 63ULL) & ~63ULL;
    be_roce_launch_moe_combine_mxfp8_half_rs4_pack(
        c->d_ctx, down_fp8, down_sc, inv_sorted, top_ids, top_w, d_own_shard_bf16,
        M_loc, M_h_loc, half_idx, D, topk, ep_start, ep_end, q_el, h_wire,
        static_cast<cudaStream_t>(cuda_stream));
    return 1;
}

extern "C" int32_t be_roce_rs4_mxfp8_finish_prepacked_add(
    be_roce_comm_t *c,
    const void     *d_own_shard_bf16,
    void           *d_out_shard_bf16,
    const void     *d_add_opt_bf16,
    size_t          shard_elems,
    void           *ev_after_xchg,
    void           *cuda_stream)
{
    if (!c || c->world_size != 4u || !d_own_shard_bf16 || !d_out_shard_bf16 || (shard_elems & 255ULL) != 0ULL) {
        return BE_ERR_INVALID_ARG;
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t q_el   = shard_elems;
    const size_t h_el   = q_el >> 1u;
    const size_t h_grp  = h_el >> 5u;
    const size_t h_wire = (h_el + h_grp + 63ULL) & ~63ULL;
    be_roce_launch_rs4_mxfp8_finish_prepacked(
        c->d_ctx, d_own_shard_bf16, d_out_shard_bf16, d_add_opt_bf16,
        shard_elems, q_el, h_wire, static_cast<cudaEvent_t>(ev_after_xchg),
        static_cast<cudaStream_t>(cuda_stream));
    return BE_OK;
}

extern "C" int32_t be_roce_allgather_bytes_relayfree_4(
    be_roce_comm_t *c,
    const void     *d_in_local,
    void           *d_out_full,
    size_t          local_bytes,
    void           *cuda_stream)
{
    if (!c || !d_in_local || !d_out_full) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (local_bytes == 0ULL) return BE_OK;
    if (c->world_size <= 1u) {
        if (d_out_full != d_in_local) {
            cudaMemcpyAsync(d_out_full, d_in_local, local_bytes, cudaMemcpyDeviceToDevice, st);
        }
        return BE_OK;
    }
    if (c->world_size != 4u || (local_bytes & 31ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(d_in_local) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(d_out_full) & 15ULL) != 0ULL) {
        return be_roce_allgather_fp8(c, d_in_local, d_out_full, local_bytes, cuda_stream);
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t max_chunk = c->buf_bytes & ~31ULL;
    if (max_chunk < 32ULL) return BE_ERR_INVALID_ARG;
    const uint8_t* pin = static_cast<const uint8_t*>(d_in_local);
    size_t off = 0ULL;
    while (off < local_bytes) {
        const size_t chunk = std::min(max_chunk, local_bytes - off);
        be_roce_launch_allgather_bytes_relayfree_4_chunk(
            c->d_ctx, pin + off, d_out_full, chunk, off, local_bytes, st);
        off += chunk;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_allreduce_bf16_triangle_3(
    be_roce_comm_t *c,
    void           *d_buf_bf16,
    size_t          elems,
    void           *cuda_stream)
{
    if (!c || !d_buf_bf16 || c->world_size != 3u) return BE_ERR_INVALID_ARG;
    if (elems == 0ULL) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    if (c->tp3_topo != Tp3Topology::Ring) {
        return be_roce_allreduce_bf16(c, d_buf_bf16, elems, cuda_stream);
    }
    const size_t max_elems = (c->buf_bytes / sizeof(uint16_t)) & ~7ULL;
    if (max_elems == 0ULL) return BE_ERR_INVALID_ARG;
    uint16_t* p = static_cast<uint16_t*>(d_buf_bf16);
    size_t off = 0ULL;
    while (off < elems) {
        const size_t chunk = std::min(max_elems, elems - off);
        be_roce_launch_allreduce_bf16_triangle_3(
            c->d_ctx, p + off, chunk, static_cast<cudaStream_t>(cuda_stream));
        off += chunk;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_allgather_bf16_triangle_3(
    be_roce_comm_t *c,
    const void     *d_in_local_bf16,
    void           *d_out_full_bf16,
    size_t          shard_elems,
    void           *cuda_stream)
{
    if (!c || !d_in_local_bf16 || !d_out_full_bf16 || c->world_size != 3u) return BE_ERR_INVALID_ARG;
    if (shard_elems == 0ULL) return BE_OK;
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    const size_t shard_bytes = shard_elems * sizeof(uint16_t);
    if (c->tp3_topo != Tp3Topology::Ring || shard_bytes > c->buf_bytes) {
        return be_roce_allgather_fp8(c, d_in_local_bf16, d_out_full_bf16, shard_bytes, cuda_stream);
    }
    be_roce_launch_allgather_bf16_triangle_3(
        c->d_ctx, d_in_local_bf16, d_out_full_bf16, shard_elems, static_cast<cudaStream_t>(cuda_stream));
    return BE_OK;
}

extern "C" int32_t be_roce_allgatherv_bytes(
    be_roce_comm_t *c,
    const void     *d_in_local,
    void           *d_out_full,
    const size_t   *rank_bytes,
    void           *cuda_stream)
{
    if (!c || !d_in_local || !d_out_full || !rank_bytes) return BE_ERR_INVALID_ARG;
    const uint32_t ws = c->world_size;
    if (ws == 0u || ws > kMaxWorld || c->rank >= ws) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (ws == 1u) {
        if (rank_bytes[0] > 0ULL && d_out_full != d_in_local) {
            cudaMemcpyAsync(d_out_full, d_in_local, rank_bytes[0], cudaMemcpyDeviceToDevice, st);
        }
        return BE_OK;
    }
    if (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u) {
        return BE_ERR_COMM_FAILED;
    }
    size_t max_b = 0ULL;
    size_t total_b = 0ULL;
    bool all_equal = true;
    for (uint32_t r = 0u; r < ws; ++r) {
        if (rank_bytes[r] > max_b) max_b = rank_bytes[r];
        if (rank_bytes[r] != rank_bytes[0]) all_equal = false;
        total_b += rank_bytes[r];
    }
    if (total_b == 0ULL) return BE_OK;
    if (all_equal) {
        if (ws == 4u && (max_b & 31ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(d_in_local) & 15ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(d_out_full) & 15ULL) == 0ULL) {
            return be_roce_allgather_bytes_relayfree_4(c, d_in_local, d_out_full, max_b, cuda_stream);
        }
        return be_roce_allgather_fp8(c, d_in_local, d_out_full, max_b, cuda_stream);
    }

    const size_t padded_b = (max_b + 31ULL) & ~31ULL;
    const size_t full_pad = padded_b * static_cast<size_t>(ws);
    if (c->d_agv_in_cap < padded_b) {
        if (c->d_agv_in) { cudaFree(c->d_agv_in); c->d_agv_in = nullptr; c->d_agv_in_cap = 0; }
        if (cudaMalloc(&c->d_agv_in, padded_b) != cudaSuccess || !c->d_agv_in) return BE_ERR_ALLOC_FAILED;
        c->d_agv_in_cap = padded_b;
    }
    if (c->d_agv_out_cap < full_pad) {
        if (c->d_agv_out) { cudaFree(c->d_agv_out); c->d_agv_out = nullptr; c->d_agv_out_cap = 0; }
        if (cudaMalloc(&c->d_agv_out, full_pad) != cudaSuccess || !c->d_agv_out) return BE_ERR_ALLOC_FAILED;
        c->d_agv_out_cap = full_pad;
    }

    const size_t my_b = rank_bytes[c->rank];
    if (my_b > 0ULL) {
        cudaMemcpyAsync(c->d_agv_in, d_in_local, my_b, cudaMemcpyDeviceToDevice, st);
    }
    if (padded_b > my_b) {
        cudaMemsetAsync(static_cast<uint8_t*>(c->d_agv_in) + my_b, 0, padded_b - my_b, st);
    }

    const int32_t rc = (ws == 4u)
        ? be_roce_allgather_bytes_relayfree_4(c, c->d_agv_in, c->d_agv_out, padded_b, cuda_stream)
        : be_roce_allgather_fp8(c, c->d_agv_in, c->d_agv_out, padded_b, cuda_stream);
    if (rc != BE_OK) return rc;

    uint8_t* dst = static_cast<uint8_t*>(d_out_full);
    const uint8_t* src = static_cast<const uint8_t*>(c->d_agv_out);
    size_t out_off = 0ULL;
    for (uint32_t r = 0u; r < ws; ++r) {
        if (rank_bytes[r] > 0ULL) {
            cudaMemcpyAsync(dst + out_off, src + static_cast<size_t>(r) * padded_b,
                            rank_bytes[r], cudaMemcpyDeviceToDevice, st);
            out_off += rank_bytes[r];
        }
    }
    return BE_OK;
}

static int32_t exchange_ctrl_64b(be_roce_comm_t *c, const void *msg_64b, int& done_slot) {
    /* Drain any asynchronous GPU collectives before accessing dev_seq or h_send[s]! */
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "[spark_roce] rank=%u exchange_ctrl_64b: cudaDeviceSynchronize failed: %s (%d)\n",
                     c->rank, cudaGetErrorString(ce), static_cast<int>(ce));
        return BE_ERR_COMM_FAILED;
    }
    const uint32_t flt = __atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE);
    if (flt != 0u) {
        std::fprintf(stderr, "[spark_roce] rank=%u exchange_ctrl_64b: preexisting fault=%u\n", c->rank, flt);
        return BE_ERR_COMM_FAILED;
    }
    const int s = static_cast<int>(__atomic_load_n(const_cast<const uint64_t*>(&c->h_ctx->dev_seq), __ATOMIC_ACQUIRE) & 3ULL);
    std::memcpy(c->h_send[s], msg_64b, 64);
    dma_fence();
    if (!c->host_exchange_bytes(done_slot, 64)) {
        std::fprintf(stderr, "[spark_roce] rank=%u exchange_ctrl_64b: host_exchange_bytes failed (fault=%u)\n",
                     c->rank, __atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE));
        return BE_ERR_COMM_FAILED;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_agree_ctrl_64b(be_roce_comm_t *c, const void *msg_64b, int *agree) {
    if (!c || !msg_64b || !agree) return BE_ERR_INVALID_ARG;
    *agree = 1;
    if (c->world_size <= 1u) return BE_OK;
    int slot = 0;
    int32_t rc = exchange_ctrl_64b(c, msg_64b, slot);
    if (rc != BE_OK) return rc;
    for (uint32_t peer = 0; peer < c->world_size - 1u; ++peer) {
        if (std::memcmp(msg_64b, c->h_recv[slot][peer], 64)) *agree = 0;
    }
    return BE_OK;
}

extern "C" int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *c, void *msg_64b) {
    if (!c || !msg_64b) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1u) return BE_OK;
    int done_slot = 0;
    int32_t rc = exchange_ctrl_64b(c, msg_64b, done_slot);
    if (rc != BE_OK) return rc;
    if (c->rank != 0u) {
        const uint32_t ws = c->world_size;
        int peer_idx = 0;
        if (((c->rank + 1u) % ws) == 0u)           peer_idx = 0;
        else if (((c->rank + ws - 1u) % ws) == 0u) peer_idx = 1;
        else                                       peer_idx = 2;
        std::memcpy(msg_64b, c->h_recv[done_slot][peer_idx], 64);
    }
    return BE_OK;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static __nv_bfloat16 selftest_bf16_val(size_t i, uint32_t rk, float freq_i, float freq_r, float scale) {
    return __float2bfloat16_rn(sinf(static_cast<float>(i) * freq_i + static_cast<float>(rk) * freq_r) * scale);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static float selftest_f32_val(size_t i, uint32_t rk, float freq_i, float freq_r, float scale) {
    return sinf(static_cast<float>(i) * freq_i + static_cast<float>(rk) * freq_r) * scale;
}

extern "C" int32_t be_roce_selftest_cluster(
    const be_roce_config_t *cfg,
    be_roce_stats_t        *out_stats,
    be_roce_bench_point_t  *out_points,
    uint32_t                max_points,
    uint32_t               *out_num_points)
{
    if (!cfg || !out_stats) return BE_ERR_INVALID_ARG;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_num_points) *out_num_points = 0u;

    be_roce_comm_t *c = nullptr;
    int32_t rc = be_roce_init(cfg, &c);
    if (rc != BE_OK) return rc;

    const Rail* r0 = c->first_rail();
    out_stats->active_rails     = c->num_cw_rails + c->num_ccw_rails;
    out_stats->negotiated_mtu   = r0 ? r0->negotiated_mtu : 0u;
    out_stats->max_inline_bytes = r0 ? r0->max_inline : 0u;

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    const size_t raw_sizes[5] = {
        4096ULL,
        14336ULL,
        65536ULL,
        1ULL << 20,
        16ULL << 20
    };
    std::vector<size_t> sizes;
    size_t max_sz = 0ULL;
    for (size_t sz : raw_sizes) {
        if (sz <= c->buf_bytes) {
            sizes.push_back(sz);
            if (sz > max_sz) max_sz = sz;
        }
    }
    if (sizes.empty()) {
        cudaStreamDestroy(st);
        be_roce_close(c);
        return BE_ERR_INVALID_ARG;
    }

    __nv_bfloat16 *d_buf = nullptr, *d_res = nullptr, *d_out = nullptr, *d_norm_w = nullptr;
    uint8_t *d_fp8 = nullptr, *d_sc = nullptr;
    constexpr uint32_t kMaxCols = 7168u;
    cudaMalloc(&d_buf, max_sz);
    const size_t fused_cap = std::min<size_t>(max_sz, 1ULL << 20);
    cudaMalloc(&d_res, fused_cap);
    cudaMalloc(&d_out, fused_cap);
    cudaMalloc(&d_fp8, fused_cap / 2);
    cudaMalloc(&d_sc,  (fused_cap / 64) + 256);
    cudaMalloc(&d_norm_w, kMaxCols * sizeof(uint16_t));

    std::vector<__nv_bfloat16> h_w(kMaxCols);
    for (uint32_t i = 0; i < kMaxCols; ++i) h_w[i] = __float2bfloat16_rn(1.0f + 0.05f * sinf(static_cast<float>(i)));
    cudaMemcpy(d_norm_w, h_w.data(), kMaxCols * sizeof(uint16_t), cudaMemcpyHostToDevice);

    double worst_ulp = 0.0;
    uint32_t n_pts = 0u;

    for (size_t sz : sizes) {
        const size_t elems = sz / sizeof(uint16_t);
        const size_t chk_n = std::min<size_t>(elems, 32768ULL);
        std::vector<__nv_bfloat16> h_loc(chk_n), h_ref(chk_n), h_got(chk_n);
        for (size_t i = 0; i < chk_n; ++i) {
            h_loc[i] = selftest_bf16_val(i, c->rank, 0.13f, 1.7f, 2.5f);
            float f0 = __bfloat162float(selftest_bf16_val(i, 0u, 0.13f, 1.7f, 2.5f));
            float f1 = (c->world_size >= 2u) ? __bfloat162float(selftest_bf16_val(i, 1u, 0.13f, 1.7f, 2.5f)) : 0.0f;
            float f2 = (c->world_size >= 3u) ? __bfloat162float(selftest_bf16_val(i, 2u, 0.13f, 1.7f, 2.5f)) : 0.0f;
            float f3 = (c->world_size >= 4u) ? __bfloat162float(selftest_bf16_val(i, 3u, 0.13f, 1.7f, 2.5f)) : 0.0f;
            float ref_sum = f0;
            if (c->world_size == 2u)      ref_sum = f0 + f1;
            else if (c->world_size == 3u) ref_sum = (f0 + f1) + f2;
            else if (c->world_size == 4u) ref_sum = (f0 + f1) + (f2 + f3);
            h_ref[i] = __float2bfloat16_rn(ref_sum);
        }
        cudaMemset(d_buf, 0, sz);
        cudaMemcpy(d_buf, h_loc.data(), chk_n * 2, cudaMemcpyHostToDevice);
        cudaStreamSynchronize(st);

        if (be_roce_allreduce_bf16(c, d_buf, elems, st) != BE_OK) {
            worst_ulp = 1.0e9;
            break;
        }
        cudaStreamSynchronize(st);
        cudaMemcpy(h_got.data(), d_buf, chk_n * 2, cudaMemcpyDeviceToHost);

        double pt_ulp = 0.0;
        for (size_t i = 0; i < chk_n; ++i) {
            uint16_t a, b;
            std::memcpy(&a, &h_got[i], 2);
            std::memcpy(&b, &h_ref[i], 2);
            if (a != b) {
                double diff = std::fabs(static_cast<double>(__bfloat162float(h_got[i])) -
                                        static_cast<double>(__bfloat162float(h_ref[i])));
                if (diff > pt_ulp) pt_ulp = diff;
                if (pt_ulp == 0.0) pt_ulp = 1.0;
            }
        }
        if (pt_ulp > worst_ulp) worst_ulp = pt_ulp;

        const int warmup  = (sz <= 65536ULL) ? 16 : 4;
        const int samples = (sz <= 65536ULL) ? 25 : 10;
        const int batch_k = (sz <= 65536ULL) ? 16 : 4;

        for (int w = 0; w < warmup; ++w) {
            be_roce_allreduce_bf16(c, d_buf, elems, st);
        }
        cudaStreamSynchronize(st);

        std::vector<double> ar_us;
        ar_us.reserve(samples);
        for (int it = 0; it < samples; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            for (int b = 0; b < batch_k; ++b) {
                be_roce_allreduce_bf16(c, d_buf, elems, st);
            }
            cudaStreamSynchronize(st);
            auto t1 = std::chrono::steady_clock::now();
            ar_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / batch_k);
        }
        std::sort(ar_us.begin(), ar_us.end());
        const double med_us = ar_us[ar_us.size() / 2];
        const double med_s  = med_us * 1.0e-6;

        double fused_bf16_us = 0.0, fused_fp8_us = 0.0;
        if (sz <= fused_cap) {
            uint32_t cols = (sz == 14336ULL) ? 7168u : 2048u;
            uint32_t rows = static_cast<uint32_t>(elems / cols);
            if (rows >= 1u) {
                cudaMemsetAsync(d_res, 0x3C, sz, st);
                for (int w = 0; w < 8; ++w) {
                    be_roce_allreduce_rmsnorm_bf16(c, d_buf, nullptr, d_res, d_norm_w, d_out, rows, cols, 1e-6f, st);
                }
                cudaStreamSynchronize(st);
                std::vector<double> f16_v, fp8_v;
                for (int it = 0; it < 15; ++it) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int b = 0; b < batch_k; ++b) {
                        be_roce_allreduce_rmsnorm_bf16(c, d_buf, nullptr, d_res, d_norm_w, d_out, rows, cols, 1e-6f, st);
                    }
                    cudaStreamSynchronize(st);
                    auto t1 = std::chrono::steady_clock::now();
                    f16_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / batch_k);
                }
                for (int w = 0; w < 8; ++w) {
                    be_roce_allreduce_rmsnorm_fp8(c, d_buf, nullptr, d_res, d_norm_w, d_fp8, d_sc, rows, cols, 1e-6f, st);
                }
                cudaStreamSynchronize(st);
                for (int it = 0; it < 15; ++it) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int b = 0; b < batch_k; ++b) {
                        be_roce_allreduce_rmsnorm_fp8(c, d_buf, nullptr, d_res, d_norm_w, d_fp8, d_sc, rows, cols, 1e-6f, st);
                    }
                    cudaStreamSynchronize(st);
                    auto t1 = std::chrono::steady_clock::now();
                    fp8_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / batch_k);
                }
                std::sort(f16_v.begin(), f16_v.end());
                std::sort(fp8_v.begin(), fp8_v.end());
                fused_bf16_us = f16_v[f16_v.size() / 2];
                fused_fp8_us  = fp8_v[fp8_v.size() / 2];
            }
        }

        const double alg_gbps = (static_cast<double>(sz) / 1.0e9) / med_s;
        const double bus_mult = (c->world_size == 2u)
                              ? 2.0
                              : (2.0 * static_cast<double>(c->world_size - 1u) / static_cast<double>(c->world_size));
        const bool used_rs_ag = (c->world_size == 3u || c->world_size == 4u) && (elems >= 262144ULL);
        const double wire_mult = (c->world_size == 2u)
                               ? 2.0
                               : (used_rs_ag
                                   ? ((c->world_size == 3u)
                                       ? ((c->tp3_topo == Tp3Topology::Chain) ? (10.0 / 3.0) : (8.0 / 3.0))
                                       : 3.5)
                                   : ((c->world_size == 3u) ? 4.0 : 6.0));

        if (sz == 14336ULL || (out_stats->small_ar_us == 0.0 && sz <= 16384ULL)) {
            out_stats->small_ar_us = med_us;
        }
        if (sz >= (1ULL << 20)) {
            out_stats->large_ar_gbps = alg_gbps * bus_mult;
        }

        if (out_points && n_pts < max_points) {
            be_roce_bench_point_t pt{};
            pt.payload_bytes     = sz;
            pt.ar_lat_us         = med_us;
            pt.ar_alg_gbps       = alg_gbps;
            pt.ar_bus_gbps       = alg_gbps * bus_mult;
            pt.ar_ring_wire_gbps = alg_gbps * wire_mult;
            pt.fused_rmsnorm_us  = fused_bf16_us;
            pt.fused_fp8_us      = fused_fp8_us;
            pt.max_ulp_err       = pt_ulp;
            out_points[n_pts++]  = pt;
        }
    }

    if (c->world_size >= 2u && max_sz >= (2ULL << 20)) {
        const size_t rs_bytes = ((std::min<size_t>(max_sz, 8ULL << 20)) / (64ULL * c->world_size)) * (64ULL * c->world_size);
        const size_t rs_elems = rs_bytes / 2ULL;
        const size_t shard_elems = rs_elems / c->world_size;
        __nv_bfloat16* d_rs_out = nullptr;
        cudaMalloc(&d_rs_out, shard_elems * 2ULL);
        /* Verify 0-ULP correctness across ALL ranks (WS=2, 3, 4) before timing! */
        std::vector<__nv_bfloat16> h_rs_in(rs_elems), h_rs_got(shard_elems);
        for (size_t i = 0; i < rs_elems; ++i) {
            float v = static_cast<float>((static_cast<int>((i + c->rank * 13u) % 15u)) - 7) * 0.25f;
            h_rs_in[i] = __float2bfloat16_rn(v);
        }
        cudaMemcpy(d_buf, h_rs_in.data(), rs_bytes, cudaMemcpyHostToDevice);
        if (be_roce_reduce_scatter_mxfp8(c, d_buf, d_rs_out, rs_elems, st) != BE_OK) {
            worst_ulp = 1.0e9;
        } else {
            cudaStreamSynchronize(st);
            cudaMemcpy(h_rs_got.data(), d_rs_out, shard_elems * 2ULL, cudaMemcpyDeviceToHost);
            const size_t base = static_cast<size_t>(c->rank) * shard_elems;
            for (size_t i = 0; i < std::min<size_t>(shard_elems, 8192ULL); ++i) {
                float ref = 0.0f;
                for (uint32_t rk = 0; rk < c->world_size; ++rk) {
                    ref += static_cast<float>((static_cast<int>((base + i + rk * 13u) % 15u)) - 7) * 0.25f;
                }
                float diff = std::fabs(__bfloat162float(h_rs_got[i]) - ref);
                if (diff > 1e-3f && diff > worst_ulp) worst_ulp = diff;
            }
            std::vector<double> mx_s;
            for (int it = 0; it < 8; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                be_roce_reduce_scatter_mxfp8(c, d_buf, d_rs_out, rs_elems, st);
                cudaStreamSynchronize(st);
                auto t1 = std::chrono::steady_clock::now();
                if (it >= 2) mx_s.push_back(std::chrono::duration<double>(t1 - t0).count());
            }
            std::sort(mx_s.begin(), mx_s.end());
            out_stats->mxfp8_rs_gbps = (static_cast<double>(rs_bytes) / 1.0e9) / mx_s[mx_s.size() / 2];
        }
        cudaFree(d_rs_out);
    }

    /* Verify switchless 1-hop/2-hop ring broadcast, argmax_allgather_u64, allgather_u64_ring & 64B control bcast! */
    if (c->world_size >= 2u) {
        /* 1) Broadcast from root=0 and root=W-1 (unaligned 4096B + 317B odd check!) */
        for (uint32_t root : { 0u, c->world_size - 1u }) {
            for (size_t bsz : { 4096ULL, 317ULL }) {
                std::vector<uint8_t> h_b(bsz);
                for (size_t i = 0; i < bsz; ++i) {
                    h_b[i] = static_cast<uint8_t>((c->rank == root) ? ((i * 73u + root * 19u + 7u) & 0xFFu) : 0xAAu);
                }
                cudaMemcpy(d_buf, h_b.data(), bsz, cudaMemcpyHostToDevice);
                if (be_roce_broadcast_bytes(c, d_buf, bsz, root, st) != BE_OK) {
                    worst_ulp = 1.0e9;
                } else {
                    cudaStreamSynchronize(st);
                    cudaMemcpy(h_b.data(), d_buf, bsz, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < bsz; ++i) {
                        uint8_t exp = static_cast<uint8_t>((i * 73u + root * 19u + 7u) & 0xFFu);
                        if (h_b[i] != exp) { worst_ulp = std::max(worst_ulp, 1.0); break; }
                    }
                }
            }
        }
        /* 2) Argmax AllGather u64 (W=16 rows) & AllGather u64 Ring (64 u64s/rank) */
        uint64_t* d_u64_in = nullptr;
        uint64_t* d_u64_all = nullptr;
        int32_t*  d_am_out = nullptr;
        cudaMalloc(&d_u64_in, 64 * sizeof(uint64_t));
        cudaMalloc(&d_u64_all, 64 * c->world_size * sizeof(uint64_t));
        cudaMalloc(&d_am_out, 16 * sizeof(int32_t));
        std::vector<uint64_t> h_pairs(16), h_u64(64), h_u64_got(64 * c->world_size);
        for (uint32_t r = 0; r < 16u; ++r) {
            float val = static_cast<float>((r + c->rank) % c->world_size) * 10.0f + static_cast<float>(r);
            uint32_t vb = 0;
            std::memcpy(&vb, &val, 4);
            uint32_t gid = c->rank * 1000u + r;
            h_pairs[r] = static_cast<uint64_t>(vb) | (static_cast<uint64_t>(gid) << 32u);
        }
        cudaMemcpy(d_u64_in, h_pairs.data(), 16 * sizeof(uint64_t), cudaMemcpyHostToDevice);
        if (be_roce_argmax_allgather_u64(c, d_u64_in, d_am_out, 16u, st) != BE_OK) {
            worst_ulp = 1.0e9;
        } else {
            int32_t h_am[16]{};
            cudaStreamSynchronize(st);
            cudaMemcpy(h_am, d_am_out, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost);
            for (uint32_t r = 0; r < 16u; ++r) {
                uint32_t win_rk = (c->world_size - 1u + c->world_size * 16u - r) % c->world_size;
                int32_t exp_id = static_cast<int32_t>(win_rk * 1000u + r);
                if (h_am[r] != exp_id) { worst_ulp = std::max(worst_ulp, 1.0); break; }
            }
        }
        for (uint32_t i = 0; i < 64u; ++i) h_u64[i] = (static_cast<uint64_t>(c->rank) << 48u) | (static_cast<uint64_t>(i) * 0x10001ULL + 0xBEEFULL);
        cudaMemcpy(d_u64_in, h_u64.data(), 64 * sizeof(uint64_t), cudaMemcpyHostToDevice);
        if (be_roce_allgather_u64_ring(c, d_u64_in, d_u64_all, 64u, st) != BE_OK) {
            worst_ulp = 1.0e9;
        } else {
            cudaStreamSynchronize(st);
            cudaMemcpy(h_u64_got.data(), d_u64_all, 64 * c->world_size * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            for (uint32_t rk = 0; rk < c->world_size; ++rk) {
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint64_t exp = (static_cast<uint64_t>(rk) << 48u) | (static_cast<uint64_t>(i) * 0x10001ULL + 0xBEEFULL);
                    if (h_u64_got[rk * 64u + i] != exp) { worst_ulp = std::max(worst_ulp, 1.0); break; }
                }
            }
        }
        cudaFree(d_u64_in);
        cudaFree(d_u64_all);
        cudaFree(d_am_out);

        /* 3) 64B control broadcast & agree */
        uint64_t ctrl[8]{};
        if (c->rank == 0u) for (int i = 0; i < 8; ++i) ctrl[i] = 0xCAFEBABE00000000ULL | static_cast<uint64_t>(i * 17 + 3);
        if (be_roce_bcast_ctrl_64b(c, ctrl) != BE_OK) {
            worst_ulp = 1.0e9;
        } else {
            for (int i = 0; i < 8; ++i) {
                if (ctrl[i] != (0xCAFEBABE00000000ULL | static_cast<uint64_t>(i * 17 + 3))) {
                    worst_ulp = std::max(worst_ulp, 1.0);
                    break;
                }
            }
        }
        int agree = 0;
        if (be_roce_agree_ctrl_64b(c, ctrl, &agree) != BE_OK || agree != 1) {
            worst_ulp = std::max(worst_ulp, 1.0);
        }

        /* 4) Odd/unaligned shapes (137, 317, 1025, 4097) + large non-divisible RS+AG BF16 (262152) (0-ULP bit-exact!) */
        for (size_t odd_n : { 137ULL, 317ULL, 1025ULL, 4097ULL }) {
            /* BF16 odd check */
            std::vector<__nv_bfloat16> hb_loc(odd_n), hb_ref(odd_n), hb_got(odd_n);
            for (size_t i = 0; i < odd_n; ++i) {
                hb_loc[i] = selftest_bf16_val(i, c->rank, 0.21f, 1.3f, 1.75f);
                float f0 = __bfloat162float(selftest_bf16_val(i, 0u, 0.21f, 1.3f, 1.75f));
                float f1 = __bfloat162float(selftest_bf16_val(i, 1u, 0.21f, 1.3f, 1.75f));
                float f2 = (c->world_size >= 3u) ? __bfloat162float(selftest_bf16_val(i, 2u, 0.21f, 1.3f, 1.75f)) : 0.0f;
                float f3 = (c->world_size >= 4u) ? __bfloat162float(selftest_bf16_val(i, 3u, 0.21f, 1.3f, 1.75f)) : 0.0f;
                float s = (c->world_size == 2u) ? (f0 + f1) : ((c->world_size == 3u) ? ((f0 + f1) + f2) : ((f0 + f1) + (f2 + f3)));
                hb_ref[i] = __float2bfloat16_rn(s);
            }
            cudaMemcpy(d_buf, hb_loc.data(), odd_n * 2ULL, cudaMemcpyHostToDevice);
            if (be_roce_allreduce_bf16(c, d_buf, odd_n, st) != BE_OK) { worst_ulp = 1.0e9; break; }
            cudaStreamSynchronize(st);
            cudaMemcpy(hb_got.data(), d_buf, odd_n * 2ULL, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < odd_n; ++i) {
                uint16_t a, b;
                std::memcpy(&a, &hb_got[i], 2); std::memcpy(&b, &hb_ref[i], 2);
                if (a != b) {
                    std::fprintf(stderr, "[spark_roce] rank=%u selftest odd_bf16(%zu) mismatch at %zu: got=0x%04x ref=0x%04x\n",
                                 c->rank, odd_n, i, a, b);
                    worst_ulp = std::max(worst_ulp, 1.0); break;
                }
            }

            /* FP32 odd check */
            std::vector<float> hf_loc(odd_n), hf_ref(odd_n), hf_got(odd_n);
            for (size_t i = 0; i < odd_n; ++i) {
                hf_loc[i] = selftest_f32_val(i, c->rank, 0.17f, 2.3f, 3.125f);
                float f0 = selftest_f32_val(i, 0u, 0.17f, 2.3f, 3.125f);
                float f1 = selftest_f32_val(i, 1u, 0.17f, 2.3f, 3.125f);
                float f2 = (c->world_size >= 3u) ? selftest_f32_val(i, 2u, 0.17f, 2.3f, 3.125f) : 0.0f;
                float f3 = (c->world_size >= 4u) ? selftest_f32_val(i, 3u, 0.17f, 2.3f, 3.125f) : 0.0f;
                hf_ref[i] = (c->world_size == 2u) ? (f0 + f1) : ((c->world_size == 3u) ? ((f0 + f1) + f2) : ((f0 + f1) + (f2 + f3)));
            }
            cudaMemcpy(d_buf, hf_loc.data(), odd_n * sizeof(float), cudaMemcpyHostToDevice);
            if (be_roce_allreduce_f32(c, reinterpret_cast<float*>(d_buf), odd_n, st) != BE_OK) { worst_ulp = 1.0e9; break; }
            cudaStreamSynchronize(st);
            cudaMemcpy(hf_got.data(), d_buf, odd_n * sizeof(float), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < odd_n; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &hf_got[i], 4); std::memcpy(&b, &hf_ref[i], 4);
                if (a != b) {
                    std::fprintf(stderr, "[spark_roce] rank=%u selftest odd_f32(%zu) mismatch at %zu: got=%g ref=%g\n",
                                 c->rank, odd_n, i, hf_got[i], hf_ref[i]);
                    worst_ulp = std::max(worst_ulp, 1.0); break;
                }
            }
        }
        /* 4b) Non-multiple-of-3/4 large BF16 (262168 elems = 524336 B -> exercises RS3+AG3 / RS4+AG4 tail shard!) */
        if (max_sz >= 262168ULL * 2ULL) {
            const size_t rs_n = 262168ULL; /* %8==0, %3==1, %4==0; and also test 262152 (%3==0, %4==0) -> 262168 tests partial last shard! */
            std::vector<__nv_bfloat16> hb_loc(rs_n), hb_ref(rs_n), hb_got(rs_n);
            for (size_t i = 0; i < rs_n; ++i) {
                hb_loc[i] = selftest_bf16_val(i, c->rank, 0.09f, 1.1f, 1.5f);
                float f0 = __bfloat162float(selftest_bf16_val(i, 0u, 0.09f, 1.1f, 1.5f));
                float f1 = __bfloat162float(selftest_bf16_val(i, 1u, 0.09f, 1.1f, 1.5f));
                float f2 = (c->world_size >= 3u) ? __bfloat162float(selftest_bf16_val(i, 2u, 0.09f, 1.1f, 1.5f)) : 0.0f;
                float f3 = (c->world_size >= 4u) ? __bfloat162float(selftest_bf16_val(i, 3u, 0.09f, 1.1f, 1.5f)) : 0.0f;
                float s = (c->world_size == 2u) ? (f0 + f1) : ((c->world_size == 3u) ? ((f0 + f1) + f2) : ((f0 + f1) + (f2 + f3)));
                hb_ref[i] = __float2bfloat16_rn(s);
            }
            cudaMemcpy(d_buf, hb_loc.data(), rs_n * 2ULL, cudaMemcpyHostToDevice);
            if (be_roce_allreduce_bf16(c, d_buf, rs_n, st) != BE_OK) {
                worst_ulp = 1.0e9;
            } else {
                cudaStreamSynchronize(st);
                cudaMemcpy(hb_got.data(), d_buf, rs_n * 2ULL, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < rs_n; ++i) {
                    uint16_t a, b;
                    std::memcpy(&a, &hb_got[i], 2); std::memcpy(&b, &hb_ref[i], 2);
                    if (a != b) {
                        std::fprintf(stderr, "[spark_roce] rank=%u selftest rs_ag_bf16(%zu) mismatch at %zu: got=0x%04x ref=0x%04x\n",
                                     c->rank, rs_n, i, a, b);
                        worst_ulp = std::max(worst_ulp, 1.0); break;
                    }
                }
            }
        }

        /* 5) Fused AllReduce + Residual + RMSNorm + Q8-g64 & FP8-g128 + Pipelined RS3/RS4 c0 MXFP8! */
        {
            const uint32_t f_rows = 4u, f_cols = 2048u;
            const uint32_t n_g64  = (f_cols + 63u) >> 6u;
            const uint32_t n_g128 = (f_cols + 127u) >> 7u;
            float *df_loc = nullptr, *df_res = nullptr, *df_nw = nullptr, *df_out = nullptr;
            float *df_qsc = nullptr, *df_qsum = nullptr, *df_fsc = nullptr;
            int8_t *df_q8 = nullptr;
            uint8_t *df_fp8 = nullptr;
            cudaMalloc(&df_loc,  f_rows * f_cols * sizeof(float));
            cudaMalloc(&df_res,  f_rows * f_cols * sizeof(float));
            cudaMalloc(&df_nw,   f_cols * sizeof(float));
            cudaMalloc(&df_out,  f_rows * f_cols * sizeof(float));
            cudaMalloc(&df_q8,   f_rows * n_g64 * 64ULL);
            cudaMalloc(&df_qsc,  f_rows * n_g64 * sizeof(float));
            cudaMalloc(&df_qsum, f_rows * n_g64 * sizeof(float));
            cudaMalloc(&df_fp8,  f_rows * f_cols);
            cudaMalloc(&df_fsc,  f_rows * n_g128 * sizeof(float));

            std::vector<float> h_fl(f_rows * f_cols), h_fr(f_rows * f_cols), h_fnw(f_cols), h_fout(f_rows * f_cols);
            std::vector<float> h_qsc(f_rows * n_g64), h_fsc(f_rows * n_g128);
            std::vector<int8_t> h_q8(f_rows * f_cols);
            for (uint32_t i = 0; i < f_cols; ++i) h_fnw[i] = 1.0f + 0.05f * cosf(static_cast<float>(i) * 0.07f);
            for (uint32_t r = 0; r < f_rows; ++r) {
                for (uint32_t j = 0; j < f_cols; ++j) {
                    const size_t idx = static_cast<size_t>(r) * f_cols + j;
                    h_fl[idx] = static_cast<float>(((static_cast<int>((idx + c->rank * 5u) % 9u)) - 4)) * 0.25f;
                    h_fr[idx] = 0.5f * sinf(static_cast<float>(idx) * 0.03f);
                }
            }
            cudaMemcpy(df_loc, h_fl.data(), h_fl.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(df_res, h_fr.data(), h_fr.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(df_nw,  h_fnw.data(), h_fnw.size() * sizeof(float), cudaMemcpyHostToDevice);

            /* 5a) Q8-g64 1-launch fused collective */
            if (be_roce_allreduce_f32_bf16wire_resnorm_q8(
                    c, df_loc, df_res, nullptr, df_nw, df_out, df_q8, df_qsc, df_qsum,
                    f_rows, f_cols, 1.0f, 1e-6f, 1e-6f, 0u, 0u, st) != BE_OK) {
                worst_ulp = 1.0e9;
            } else {
                cudaStreamSynchronize(st);
                cudaMemcpy(h_fout.data(), df_out, h_fout.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_q8.data(),   df_q8,  h_q8.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_qsc.data(),  df_qsc, h_qsc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (uint32_t r = 0; r < f_rows; ++r) {
                    for (uint32_t j = 0; j < f_cols; ++j) {
                        const size_t idx = static_cast<size_t>(r) * f_cols + j;
                        const float deq = static_cast<float>(h_q8[idx]) * h_qsc[r * n_g64 + (j >> 6u)];
                        if (std::fabs(deq - h_fout[idx]) > 0.05f) {
                            std::fprintf(stderr, "[spark_roce] rank=%u selftest q8_g64 mismatch r=%u j=%u deq=%g fout=%g\n",
                                         c->rank, r, j, deq, h_fout[idx]);
                            worst_ulp = std::max(worst_ulp, 1.0); break;
                        }
                    }
                }
            }

            /* 5b) FP8-g128 1-launch fused collective (aligned cols=2048 & odd cols=317!) */
            cudaMemcpy(df_res, h_fr.data(), h_fr.size() * sizeof(float), cudaMemcpyHostToDevice);
            if (be_roce_allreduce_f32_bf16wire_resnorm_fp8_g128(
                    c, df_loc, df_res, nullptr, df_nw, df_out, df_fp8, df_fsc,
                    f_rows, f_cols, 1.0f, 1e-6f, 1e-6f, 0u, 0u, st) != BE_OK) {
                worst_ulp = 1.0e9;
            } else {
                cudaStreamSynchronize(st);
                cudaMemcpy(h_fout.data(), df_out, h_fout.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_fsc.data(),  df_fsc, h_fsc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (uint32_t r = 0; r < f_rows; ++r) {
                    for (uint32_t g = 0; g < n_g128; ++g) {
                        float amax = 0.0f;
                        for (uint32_t k = 0; k < 128u; ++k) amax = std::max(amax, std::fabs(h_fout[r * f_cols + g * 128u + k]));
                        const float exp_sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
                        if (std::fabs(h_fsc[r * n_g128 + g] - exp_sc) > 1e-5f * (1.0f + exp_sc)) {
                            std::fprintf(stderr, "[spark_roce] rank=%u selftest fp8_g128 sc mismatch r=%u g=%u got=%g exp=%g\n",
                                         c->rank, r, g, h_fsc[r * n_g128 + g], exp_sc);
                            worst_ulp = std::max(worst_ulp, 1.0); break;
                        }
                    }
                }
            }
            /* Odd cols=317 FP8-g128 check */
            cudaMemcpy(df_res, h_fr.data(), 4 * 317 * sizeof(float), cudaMemcpyHostToDevice);
            if (be_roce_allreduce_f32_bf16wire_resnorm_fp8_g128(
                    c, df_loc, df_res, nullptr, df_nw, df_out, df_fp8, df_fsc,
                    4u, 317u, 1.0f, 1e-6f, 1e-6f, 0u, 0u, st) != BE_OK) {
                worst_ulp = 1.0e9;
            } else {
                cudaStreamSynchronize(st);
            }

            /* 5c) Pipelined c0 MXFP8 RS3+AG3 (TP=3) / RS4+AG4 (TP=4) / PIPE-2 (TP=2) on odd 317 rows x 512 cols! */
            const uint32_t p_rows = 317u, p_cols = 512u;
            __nv_bfloat16* dc0 = nullptr;
            float *dsxi = nullptr, *dswi = nullptr, *dxr = nullptr, *dno = nullptr;
            cudaMalloc(&dc0,  p_rows * p_cols * sizeof(uint16_t));
            cudaMalloc(&dsxi, p_rows * sizeof(float));
            cudaMalloc(&dswi, p_cols * sizeof(float));
            cudaMalloc(&dxr,  p_rows * p_cols * sizeof(float));
            cudaMalloc(&dno,  p_rows * p_cols * sizeof(float));
            std::vector<__nv_bfloat16> hc0(p_rows * p_cols);
            std::vector<float> hsxi(p_rows, 1.0f), hswi(p_cols, 1.0f), hxr(p_rows * p_cols, 0.0f), hno(p_rows * p_cols);
            for (size_t i = 0; i < hc0.size(); ++i) {
                hc0[i] = __float2bfloat16_rn(static_cast<float>((static_cast<int>((i + c->rank * 7u) % 9u)) - 4) * 0.25f);
            }
            cudaMemcpy(dc0,  hc0.data(),  hc0.size() * 2ULL, cudaMemcpyHostToDevice);
            cudaMemcpy(dsxi, hsxi.data(), hsxi.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dswi, hswi.data(), hswi.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dxr,  hxr.data(),  hxr.size() * sizeof(float), cudaMemcpyHostToDevice);
            if (be_roce_allreduce_c0_mxfp8wire_resnorm(
                    c, dc0, dsxi, dswi, nullptr, dxr, nullptr, nullptr, dno, nullptr, nullptr,
                    p_rows, p_rows, p_cols, 1.0f, 1e-6f, 1e-6f, 0u, 0u, st) != BE_OK) {
                worst_ulp = 1.0e9;
            } else {
                cudaStreamSynchronize(st);
                cudaMemcpy(hxr.data(), dxr, hxr.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < hxr.size(); ++i) {
                    float ref = 0.0f;
                    for (uint32_t rk = 0; rk < c->world_size; ++rk) {
                        ref += static_cast<float>((static_cast<int>((i + rk * 7u) % 9u)) - 4) * 0.25f;
                    }
                    if (std::fabs(hxr[i] - ref) > 1e-2f) {
                        std::fprintf(stderr, "[spark_roce] rank=%u selftest c0_mxfp8 mismatch at %zu (row=%zu col=%zu): got=%g ref=%g\n",
                                     c->rank, i, i / p_cols, i % p_cols, hxr[i], ref);
                        worst_ulp = std::max(worst_ulp, 1.0); break;
                    }
                }
            }
            cudaFree(dc0); cudaFree(dsxi); cudaFree(dswi); cudaFree(dxr); cudaFree(dno);
            cudaFree(df_loc); cudaFree(df_res); cudaFree(df_nw); cudaFree(df_out);
            cudaFree(df_q8); cudaFree(df_qsc); cudaFree(df_qsum); cudaFree(df_fp8); cudaFree(df_fsc);
        }

        /* 6) AllGather FP8 (4096B & odd 317B) */
        for (size_t ag_sz : { 4096ULL, 317ULL }) {
            uint8_t *d_ag_in = nullptr, *d_ag_out = nullptr;
            cudaMalloc(&d_ag_in, ag_sz);
            cudaMalloc(&d_ag_out, ag_sz * c->world_size);
            std::vector<uint8_t> h_in(ag_sz), h_out(ag_sz * c->world_size);
            for (size_t i = 0; i < ag_sz; ++i) h_in[i] = static_cast<uint8_t>((i * 31u + c->rank * 53u + 11u) & 0xFFu);
            cudaMemcpy(d_ag_in, h_in.data(), ag_sz, cudaMemcpyHostToDevice);
            if (be_roce_allgather_fp8(c, d_ag_in, d_ag_out, ag_sz, st) != BE_OK) {
                worst_ulp = 1.0e9;
            } else {
                cudaStreamSynchronize(st);
                cudaMemcpy(h_out.data(), d_ag_out, h_out.size(), cudaMemcpyDeviceToHost);
                for (uint32_t rk = 0; rk < c->world_size; ++rk) {
                    for (size_t i = 0; i < ag_sz; ++i) {
                        uint8_t exp = static_cast<uint8_t>((i * 31u + rk * 53u + 11u) & 0xFFu);
                        if (h_out[rk * ag_sz + i] != exp) {
                            std::fprintf(stderr, "[spark_roce] rank=%u selftest ag_fp8(%zu) mismatch rk=%u i=%zu got=%u exp=%u\n",
                                         c->rank, ag_sz, rk, i, h_out[rk * ag_sz + i], exp);
                            worst_ulp = std::max(worst_ulp, 1.0); break;
                        }
                    }
                }
            }
            cudaFree(d_ag_in);
            cudaFree(d_ag_out);
        }
    }

    const bool faulted = (__atomic_load_n(const_cast<const uint32_t*>(&c->h_ctx->fault), __ATOMIC_ACQUIRE) != 0u);
    out_stats->max_ulp_err = faulted ? 1.0e9 : worst_ulp;
    if (out_num_points) *out_num_points = n_pts;

    cudaFree(d_norm_w);
    cudaFree(d_sc);
    cudaFree(d_fp8);
    cudaFree(d_out);
    cudaFree(d_res);
    cudaFree(d_buf);
    cudaStreamDestroy(st);
    be_roce_close(c);
    return (!faulted && worst_ulp == 0.0) ? BE_OK : BE_ERR_INTERNAL;
}

extern "C" int32_t be_roce_selftest_tp2(const be_roce_config_t *cfg, be_roce_stats_t *out_stats) {
    return be_roce_selftest_cluster(cfg, out_stats, nullptr, 0u, nullptr);
}

#else

extern "C" int32_t be_roce_autodiscover(be_roce_nic_info_t *out_nics, uint32_t max_nics, uint32_t *out_count) {
    (void)out_nics; (void)max_nics; if (out_count) *out_count = 0u; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm) {
    (void)cfg; (void)out_comm; return BE_ERR_UNAVAILABLE;
}
extern "C" void be_roce_close(be_roce_comm_t *c) { (void)c; }
extern "C" int32_t be_roce_allreduce_bf16(be_roce_comm_t *c, void *d_buf, size_t elems, void *st) {
    (void)c; (void)d_buf; (void)elems; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_f32(be_roce_comm_t *c, float *d_buf, size_t elems, void *st) {
    (void)c; (void)d_buf; (void)elems; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_rmsnorm_bf16(
    be_roce_comm_t *c, const void *l, const void *e, void *r, const void *w, void *o,
    uint32_t rows, uint32_t cols, float eps, void *st) {
    (void)c; (void)l; (void)e; (void)r; (void)w; (void)o; (void)rows; (void)cols; (void)eps; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_rmsnorm_fp8(
    be_roce_comm_t *c, const void *l, const void *e, void *r, const void *w, void *o, void *s,
    uint32_t rows, uint32_t cols, float eps, void *st) {
    (void)c; (void)l; (void)e; (void)r; (void)w; (void)o; (void)s; (void)rows; (void)cols; (void)eps; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_f32_bf16wire_resnorm(
    be_roce_comm_t *c, const float *l, float *x, const float *pw, const float *nw,
    float *o, void *fp8, float *sx, uint32_t r, uint32_t rp, uint32_t cols,
    float rm, float pe, float ne, uint32_t uo, uint32_t h32, void *st)
{
    (void)c; (void)l; (void)x; (void)pw; (void)nw; (void)o; (void)fp8; (void)sx;
    (void)r; (void)rp; (void)cols; (void)rm; (void)pe; (void)ne; (void)uo; (void)h32; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_f32_bf16wire_resnorm_q8(
    be_roce_comm_t *c, const float *l, float *x, const float *pw, const float *nw,
    float *o, int8_t *q8, float *qsc, float *qsum, uint32_t r, uint32_t cols,
    float rm, float pe, float ne, uint32_t uo, uint32_t h32, void *st)
{
    (void)c; (void)l; (void)x; (void)pw; (void)nw; (void)o; (void)q8; (void)qsc; (void)qsum;
    (void)r; (void)cols; (void)rm; (void)pe; (void)ne; (void)uo; (void)h32; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_f32_bf16wire_resnorm_fp8_g128(
    be_roce_comm_t *c, const float *l, float *x, const float *pw, const float *nw,
    float *o, void *fp8, float *gsc, uint32_t r, uint32_t cols,
    float rm, float pe, float ne, uint32_t uo, uint32_t h32, void *st)
{
    (void)c; (void)l; (void)x; (void)pw; (void)nw; (void)o; (void)fp8; (void)gsc;
    (void)r; (void)cols; (void)rm; (void)pe; (void)ne; (void)uo; (void)h32; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_get_topology(const be_roce_comm_t *c, uint32_t *m, uint32_t *r) {
    (void)c; if (m) *m = 0u; if (r) *r = 0xFFFFFFFFu; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_c0_mxfp8wire_resnorm(
    be_roce_comm_t *c, const void *c0, const float *sxi, const float *swi, const float *b,
    float *x, const float *pw, const float *nw, float *o, void *fp8, float *sx,
    uint32_t r, uint32_t rp, uint32_t cols, float rm, float pe, float ne, uint32_t uo, uint32_t h32, void *st)
{
    (void)c; (void)c0; (void)sxi; (void)swi; (void)b; (void)x; (void)pw; (void)nw; (void)o; (void)fp8; (void)sx;
    (void)r; (void)rp; (void)cols; (void)rm; (void)pe; (void)ne; (void)uo; (void)h32; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_c0_mxfp8wire_resnorm_bf16x(
    be_roce_comm_t *c, const void *c0, const float *sxi, const float *swi, const float *b,
    void *x, const float *pw, const float *nw, float *o, void *fp8, float *sx,
    uint32_t r, uint32_t rp, uint32_t cols, float rm, float pe, float ne, uint32_t uo, uint32_t h32, void *st)
{
    (void)c; (void)c0; (void)sxi; (void)swi; (void)b; (void)x; (void)pw; (void)nw; (void)o; (void)fp8; (void)sx;
    (void)r; (void)rp; (void)cols; (void)rm; (void)pe; (void)ne; (void)uo; (void)h32; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_argmax_allgather_u64(
    be_roce_comm_t *c, const uint64_t *p, int32_t *o, uint32_t r, void *st)
{
    (void)c; (void)p; (void)o; (void)r; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgather_u64_ring(
    be_roce_comm_t *c, const uint64_t *in, uint64_t *out, uint32_t n, void *st)
{
    (void)c; (void)in; (void)out; (void)n; (void)st;
    return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_reduce_scatter_mxfp8(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgather_fp8(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgather_bf16_relayfree_4(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_reducescatter_fp32_paired_4(be_roce_comm_t *c, const float *in, float *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_bf16_mxfp8_4(be_roce_comm_t *c, void *buf, size_t n, void *st) {
    (void)c; (void)buf; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_reducescatter_bf16_mxfp8_4(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_reducescatter_bf16_mxfp8_4_add(be_roce_comm_t *c, const void *in, void *out, const void *add, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)add; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_rs4_mxfp8_try_combine_pack_half(
    be_roce_comm_t *c, const uint8_t *a, const uint8_t *b, const int32_t *d, const int32_t *e, const float *f,
    void *g, int32_t h, int32_t i, int32_t j, int32_t k, int32_t l, int32_t m, int32_t n, void *st) {
    (void)c; (void)a; (void)b; (void)d; (void)e; (void)f; (void)g;
    (void)h; (void)i; (void)j; (void)k; (void)l; (void)m; (void)n; (void)st; return 0;
}
extern "C" int32_t be_roce_rs4_mxfp8_finish_prepacked_add(
    be_roce_comm_t *c, const void *in, void *out, const void *add, size_t n, void *ev, void *st) {
    (void)c; (void)in; (void)out; (void)add; (void)n; (void)ev; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgather_bytes_relayfree_4(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_bf16_triangle_3(be_roce_comm_t *c, void *buf, size_t n, void *st) {
    (void)c; (void)buf; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgather_bf16_triangle_3(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgatherv_bytes(be_roce_comm_t *c, const void *in, void *out, const size_t *rb, void *st) {
    (void)c; (void)in; (void)out; (void)rb; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_broadcast_bytes(be_roce_comm_t *c, void *d_buf, size_t nbytes, uint32_t root_rank, void *st) {
    (void)c; (void)d_buf; (void)nbytes; (void)root_rank; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_check_fault(const be_roce_comm_t *c) {
    return c ? BE_ERR_UNAVAILABLE : BE_OK;
}
extern "C" int32_t be_roce_agree_ctrl_64b(be_roce_comm_t *c, const void *msg, int *agree) {
    (void)c; (void)msg; (void)agree; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *c, void *msg) {
    (void)c; (void)msg; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_selftest_tp2(const be_roce_config_t *cfg, be_roce_stats_t *out_stats) {
    (void)cfg; (void)out_stats; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_selftest_cluster(
    const be_roce_config_t *cfg, be_roce_stats_t *out_stats,
    be_roce_bench_point_t *out_pts, uint32_t max_pts, uint32_t *out_n) {
    (void)cfg; (void)out_stats; (void)out_pts; (void)max_pts; if (out_n) *out_n = 0u;
    return BE_ERR_UNAVAILABLE;
}

#endif
