/* Host-side regression for opt-in buffered expert shard reads.
 * BloodEngine: Jinho "Eric" Jang (@jjang-ai / @dealignai) and Blackwellboy (@Blackwellboy).
 * See LICENSE and NOTICE.md (MIT License with Mandatory Attribution & Provenance Terms).
 * Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -Inative/include -Inative/cuda/spark
 *        native/cuda/tests/test_buffered_expert_opt_in.cpp -o /tmp/test_buffered_expert_opt_in
 * On a Linux filesystem supporting O_DIRECT, verifies default direct and explicit buffered
 * paths without allocating a RAM tier. A small temporary shard is removed before exit.
 */
#include "spark_strata_pager.cuh"
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
using namespace bloodengine::spark::strata_gpu;
static constexpr SparkStrataGpuConfig defaults{};
static_assert(defaults.is_uma && !defaults.allow_ram_on_uma && defaults.opt_in_ram_bytes == 0u,
              "Preserve strict UMA RAM tier defaults");
static_assert(!defaults.enable_buffered_expert_reads, "Buffered expert reads must be opt-in");
int main() {
    char path[] = "./pager-shard-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 2;
    char page[4096]{};
    const bool wrote = write(fd,page,sizeof page)==sizeof page && fsync(fd)==0;
    close(fd);
    if (!wrote) { unlink(path); return 2; }
    bool pass=true;
    for (bool buffered: {false,true}) {
        SparkStrataGpuConfig cfg{};
        cfg.num_layers=1;cfg.experts_per_layer=1;cfg.top_k=1;
        cfg.max_expert_bytes=4096;cfg.total_expert_bytes=4096;cfg.vram_budget_bytes=8192;
        cfg.enable_buffered_expert_reads=buffered;
        cfg.enable_async_prefetch=false;
        SparkStrataGpuPool pool;
        if(pool.init(cfg)!=0 || pool.register_shard_file(path)<0) { pass=false;break; }
        const auto& t=pool.telemetry();
        printf("buffered=%d direct_io=%d ram_tier=%llu uring=%d\n", buffered,
              t.direct_io_enabled,static_cast<unsigned long long>(t.ram_tier_bytes),t.uring_enabled);
        pass &= (t.direct_io_enabled==!buffered && t.ram_tier_bytes==0u && (!buffered || !t.uring_enabled));
    }
    unlink(path);
    return pass?0:1;
}
