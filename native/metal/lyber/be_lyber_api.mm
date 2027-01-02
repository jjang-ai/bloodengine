// BloodEngine Native Apple Silicon Metal Runtime — Unified C API Implementation
// Ties together: Hy41Model, Ling33Model, Hy4VisionTower, Ling33VisionTower,
// Hy4DFly2Drafter, Ling33DSparkDrafter, PrefixCache (MFlashKV 4 KiB deltas + O(1) FIFO/LRU),
// ExpertPager, EngramManager, and Metal 3.2 / Metal 4.0 NAX telemetry!

#include "be_lyber_api.h"
#include "be_hy41.h"
#include "be_ling33.h"
#include "be_prefix_cache.h"

#include <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <mach/task_info.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using namespace be;

static double now_ms_api() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static uint64_t process_phys_footprint() {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        return (uint64_t)vm_info.phys_footprint;
    }
    return 0;
}

static void copy_str(char* dst, size_t sz, const std::string& src) {
    if (!dst || sz == 0) return;
    size_t n = std::min(sz - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

static std::string sha256_files(const std::vector<std::string>& paths) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    bool any = false;
    char buf[16384];
    for (const auto& p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (!f) continue;
        any = true;
        size_t slash = p.find_last_of('/');
        std::string fname = (slash == std::string::npos) ? p : p.substr(slash + 1);
        CC_SHA256_Update(&ctx, fname.data(), (CC_LONG)fname.size());
        while (f) {
            f.read(buf, sizeof(buf));
            std::streamsize n = f.gcount();
            if (n > 0) CC_SHA256_Update(&ctx, buf, (CC_LONG)n);
        }
    }
    if (!any) return "unverified";
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return std::string(hex);
}

static uint64_t hash_ordered_images(const be_image_input_t* images, uint32_t num_images) {
    if (!images || num_images == 0) return 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
    };
    mix((uint64_t)num_images);
    for (uint32_t k = 0; k < num_images; ++k) {
        mix((uint64_t)k + 1ULL);
        mix((uint64_t)images[k].width);
        mix((uint64_t)images[k].height);
        mix((uint64_t)images[k].grid_t);
        mix((uint64_t)images[k].grid_h);
        mix((uint64_t)images[k].grid_w);
        mix(images[k].content_hash);
    }
    return h ? h : 1ULL;
}

struct be_engine {
    // Queue encoding and scratch/staging buffers are shared. Public engine entry points serialize
    // the entire request, not only the gather. Internal prefix save/restore can re-enter.
    std::recursive_mutex execution;
    be_model_family_t family = BE_FAMILY_UNKNOWN;
    std::string model_dir;
    std::string package_id;
    std::string manifest_sha256;
    std::string format_tag;
    be_runtime_config_t cfg{};
    std::unique_ptr<MetalContext> ling_ctx;
    std::unique_ptr<Ops> ling_ops;
    std::unique_ptr<Hy41Model> hy41;
    std::unique_ptr<Ling33Model> ling33;
    std::unique_ptr<PrefixCache> prefix_cache;
    double load_ms = 0.0;
};

uint64_t be_media_identity(const be_image_input_t* images, uint32_t count) {
    return hash_ordered_images(images, count);
}
uint32_t be_engine_vocab_size(const be_engine_t* engine) {
    if (!engine) return 0;
    return engine->family==BE_FAMILY_HY41 ? engine->hy41->config().vocab_size : engine->ling33->cfg().vocab_size;
}
static bool valid_ids(const be_engine_t* e, const int32_t* ids, uint32_t n) {
    const auto V=be_engine_vocab_size(e);
    if (!V || !ids || !n || n>e->cfg.max_context_len) return false;
    for (uint32_t i=0;i<n;++i) if (ids[i]<0 || uint32_t(ids[i])>=V) return false;
    return true;
}
struct be_session {
    be_engine* engine = nullptr;
    std::string session_ns;
    std::unique_ptr<Hy41State> hy41_state;
    std::unique_ptr<Ling33State> ling33_state;
    std::string last_cache_key;
    uint64_t last_media_hash = 0;
    PrefixCacheHandle active_pin{};
};

static be_model_family_t detect_family(const std::string& model_dir, std::string& err) {
    std::ifstream f(model_dir + "/config.json");
    if (!f) { err = "Cannot open " + model_dir + "/config.json"; return BE_FAMILY_UNKNOWN; }
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    if (s.find("hy_v4_flash") != std::string::npos || s.find("Hy4") != std::string::npos) {
        return BE_FAMILY_HY41;
    }
    if (s.find("bailing_moe_v3") != std::string::npos || s.find("BailingMoeV3") != std::string::npos) {
        return BE_FAMILY_LING33;
    }
    err = "Unsupported model_type in " + model_dir + "/config.json";
    return BE_FAMILY_UNKNOWN;
}

static void fill_caps(const MetalContext& ctx, be_device_caps_t* out) {
    if (!out) return;
    *out = ctx.caps();
}

static ExpertPrefetchMode map_prefetch(uint32_t m) {
    switch (m) {
        case BE_PREFETCH_DEMAND:     return EXP_PREFETCH_DEMAND;
        case BE_PREFETCH_HOT_SET:    return EXP_PREFETCH_HOT_LRU;
        case BE_PREFETCH_L1_PRED:    return EXP_PREFETCH_L1;
        case BE_PREFETCH_ADAPTIVE:   return EXP_PREFETCH_ADAPTIVE;
        case BE_PREFETCH_SPEC_AWARE: return EXP_PREFETCH_SPEC_BRANCH;
        default: return EXP_PREFETCH_ADAPTIVE;
    }
}

static ExpertIoBackend map_io(uint32_t m) {
    switch (m) {
        case BE_IO_MMAP: return EXP_IO_MMAP;
        case 2u:         return EXP_IO_PREAD_CACHED;
        default:         return EXP_IO_PREAD_NOCACHE;
    }
}

extern "C" {

void be_default_config(be_runtime_config_t* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->force_metal3 = 0;
    out_cfg->use_fused_kernels = 1;
    out_cfg->use_nax_int8_prefill = 1;
    out_cfg->use_speculation = 0; // Safe AR default unless enabled
    out_cfg->spec_draft_tokens = 4;
    out_cfg->kv_quant = BE_KV_Q8;
    out_cfg->max_context_len = 36864;
    out_cfg->engram_prefetch = 1;
    out_cfg->engram_cache_mb = 1024;
    out_cfg->media_cache_enable = 1;
    out_cfg->ssd_cache_mode = BE_CACHE_OFF;
    out_cfg->evict_policy = BE_EVICT_LRU;
    out_cfg->ssd_cache_quota_bytes = 16ULL * 1024 * 1024 * 1024;
    out_cfg->expert_prefetch_mode = BE_PREFETCH_RESIDENT;
    out_cfg->expert_io_mode = BE_IO_PREAD_NOCACHE;
    out_cfg->expert_budget_bytes = 0;
    out_cfg->max_inflight_io_mb = 64;
    out_cfg->trace_gpu_timestamps = 1;
    out_cfg->seed = 42;
    out_cfg->temperature = 0.0f;
    out_cfg->top_p = 1.0f;
    out_cfg->top_k = 0;
}

int be_probe_device(uint32_t force_metal3, be_device_caps_t* out_caps) {
    MetalContext ctx;
    std::string err;
    if (!ctx.init(force_metal3 != 0, err)) return -1;
    fill_caps(ctx, out_caps);
    return 0;
}

be_engine_t* be_engine_load(const char* model_dir,
                            const be_runtime_config_t* cfg,
                            be_run_telemetry_t* out_load_tel,
                            char* err_buf,
                            size_t err_buf_sz) {
  @autoreleasepool {
    if (!jang_prefill_size()) { copy_str(err_buf, err_buf_sz, "invalid BE_JANG_CHUNK"); return nullptr; }
    if (!model_dir) { copy_str(err_buf, err_buf_sz, "model_dir is null"); return nullptr; }
    be_runtime_config_t rc;
    if (cfg) rc = *cfg; else be_default_config(&rc);
    if (!rc.max_context_len) rc.max_context_len=36864;
    if (rc.kv_quant>BE_KV_Q8 || rc.expert_io_mode>BE_IO_PREAD_CACHED || rc.ssd_cache_mode>BE_CACHE_SSD_DELTA ||
        rc.evict_policy>1 || rc.expert_prefetch_mode>BE_PREFETCH_SPEC_AWARE ||
        ((rc.expert_budget_bytes==0) != (rc.expert_prefetch_mode==BE_PREFETCH_RESIDENT))) {
        copy_str(err_buf,err_buf_sz,"invalid runtime enum or inconsistent paging budget");return nullptr;
    }

    std::string err;
    be_model_family_t fam = detect_family(model_dir, err);
    if (fam == BE_FAMILY_UNKNOWN) { copy_str(err_buf, err_buf_sz, err); return nullptr; }

    auto eng = std::make_unique<be_engine>();
    eng->family = fam;
    eng->model_dir = model_dir;
    size_t sl = eng->model_dir.find_last_of('/');
    eng->package_id = (sl == std::string::npos) ? eng->model_dir : eng->model_dir.substr(sl + 1);
    {
        std::ifstream sums(eng->model_dir + "/SHA256SUMS", std::ios::binary);
        if (sums) {
            eng->manifest_sha256 = sha256_files({eng->model_dir + "/SHA256SUMS", eng->model_dir + "/config.json"});
        } else {
            eng->manifest_sha256 = sha256_files({eng->model_dir + "/model.safetensors.index.json", eng->model_dir + "/config.json"});
        }
    }
    eng->cfg = rc;

    double t0 = now_ms_api();

    if (fam == BE_FAMILY_HY41) {
        Hy41Options hopts;
        hopts.force_metal3 = (rc.force_metal3 != 0);
        hopts.use_fused_moe = (rc.use_fused_kernels != 0);
        hopts.use_nax = (rc.force_metal3 == 0);
        hopts.kv_quant_q8 = (rc.kv_quant == BE_KV_Q8);
        hopts.max_seq_len = rc.max_context_len ? rc.max_context_len : 36864;
        hopts.engram_async = (rc.engram_prefetch != 0);
        hopts.use_dfly2 = (rc.use_speculation != 0);
        hopts.dfly_k = rc.spec_draft_tokens ? rc.spec_draft_tokens : 4;
        hopts.expert_budget_bytes = rc.expert_budget_bytes;
        hopts.expert_prefetch = map_prefetch(rc.expert_prefetch_mode);
        hopts.expert_io = map_io(rc.expert_io_mode);

        eng->hy41 = std::make_unique<Hy41Model>();
        if (!eng->hy41->load(model_dir, hopts, err)) {
            copy_str(err_buf, err_buf_sz, err);
            return nullptr;
        }
    } else {
        Ling33RuntimeOptions lopts;
        lopts.force_metal3 = (rc.force_metal3 != 0);
        lopts.use_fused_moe = (rc.use_fused_kernels != 0);
        lopts.use_nax = (rc.force_metal3 == 0);
        lopts.kv_quant_q8 = (rc.kv_quant == BE_KV_Q8);
        lopts.max_seq = rc.max_context_len ? rc.max_context_len : 36864;
        lopts.use_dspark = (rc.use_speculation != 0);
        lopts.dspark_k = rc.spec_draft_tokens ? rc.spec_draft_tokens : 4;
        lopts.expert_budget_bytes = rc.expert_budget_bytes;
        lopts.expert_prefetch_mode = map_prefetch(rc.expert_prefetch_mode);
        lopts.expert_io_backend = map_io(rc.expert_io_mode);

        eng->ling_ctx = std::make_unique<MetalContext>();
        if (!eng->ling_ctx->init(rc.force_metal3, err)) {
            copy_str(err_buf, err_buf_sz, err);
            return nullptr;
        }
        eng->ling_ops = std::make_unique<Ops>(*eng->ling_ctx);
        if (!eng->ling_ops->init(err)) {
            copy_str(err_buf, err_buf_sz, err);
            return nullptr;
        }
        eng->ling33 = std::make_unique<Ling33Model>(*eng->ling_ctx, *eng->ling_ops);
        if (!eng->ling33->load(model_dir, lopts, err)) {
            copy_str(err_buf, err_buf_sz, err);
            return nullptr;
        }
        if (rc.use_speculation != 0) {
            if (!eng->ling33->load_dspark(err)) {
                copy_str(err_buf, err_buf_sz, "DSpark load failed: " + err);
                return nullptr;
            }
        }
    }

    // Initialize prefix cache if enabled
    if (rc.ssd_cache_mode != BE_CACHE_OFF) {
        eng->prefix_cache = std::make_unique<PrefixCache>();
        PrefixCacheConfig pcfg;
        pcfg.mode = (PrefixCacheMode)rc.ssd_cache_mode;
        pcfg.evict_policy = (rc.evict_policy == BE_EVICT_FIFO) ? EVICT_FIFO : EVICT_LRU;
        pcfg.cache_dir = rc.ssd_cache_dir;
        pcfg.ssd_quota_bytes = rc.ssd_cache_quota_bytes ? rc.ssd_cache_quota_bytes : (16ULL * 1024 * 1024 * 1024);
        if (!eng->prefix_cache->init(pcfg, err)) {
            copy_str(err_buf, err_buf_sz, "PrefixCache init failed: " + err);
            return nullptr;
        }
    }

    eng->load_ms = now_ms_api() - t0;
    if (fam == BE_FAMILY_HY41) {
        eng->format_tag = eng->hy41->uses_affine_experts() ? eng->hy41->affine_label() : "hy41-jangh3";
    } else {
        eng->format_tag = eng->ling33->uses_affine_experts() ? eng->ling33->affine_label() : "ling33-jangt15";
    }

    if (eng->format_tag=="invalid_affine") {copy_str(err_buf,err_buf_sz,"inconsistent affine geometry");return nullptr;}
    if (out_load_tel) {
        std::memset(out_load_tel, 0, sizeof(*out_load_tel));
        out_load_tel->load_ms = eng->load_ms;
        out_load_tel->phys_footprint_bytes = process_phys_footprint();
        if (fam == BE_FAMILY_HY41) {
            out_load_tel->resident_weights_bytes = eng->hy41->resident_weight_bytes();
            out_load_tel->expert_pool_bytes = eng->hy41->pager().enabled() ? eng->hy41->pager().pool_bytes() : 0;
            copy_str(out_load_tel->active_backend, 64, eng->hy41->ctx().use_nax_bf16() ? "Metal4-NAX+Metal3" : "Metal3-Portable");
            copy_str(out_load_tel->active_moe_kernel, 64, eng->hy41->uses_affine_experts() ? eng->format_tag.c_str() : rc.use_fused_kernels ? "jangh3_fused+grouped" : "jangh3_unfused_ref");
            copy_str(out_load_tel->active_prefill_kernel, 64, eng->hy41->ctx().use_nax_bf16() ? "nax_bf16_q8+flash_mla" : "m3_tiled+flash_mla");
            copy_str(out_load_tel->active_kv_cache, 64, rc.kv_quant == BE_KV_Q8 ? "DSA-Q8+SWA-BF16" : "DSA-BF16+SWA-BF16");
            copy_str(out_load_tel->active_spec_mode, 64, eng->hy41->dfly_loaded() ? "DFly2.1-5L-MLA" : "off");
        } else {
            out_load_tel->resident_weights_bytes = eng->ling33->resident_bytes();
            out_load_tel->expert_pool_bytes = (eng->ling33->pager() && eng->ling33->pager()->enabled()) ? eng->ling33->pager()->pool_bytes() : 0;
            copy_str(out_load_tel->active_backend, 64, eng->ling33->ctx().use_nax_bf16() ? "Metal4-NAX+Metal3" : "Metal3-Portable");
            copy_str(out_load_tel->active_moe_kernel, 64, eng->ling33->uses_affine_experts() ? eng->format_tag.c_str() : rc.use_fused_kernels ? "jangt15_grouped+chunk16" : "jangt15_unfused_ref");
            copy_str(out_load_tel->active_prefill_kernel, 64, eng->ling33->ctx().use_nax_bf16() ? "nax_bf16_q8+flash_mla+kda_tg" : "m3_tiled+flash_mla+kda_tg");
            copy_str(out_load_tel->active_kv_cache, 64, rc.kv_quant == BE_KV_Q8 ? "MLA-Q8+KDA-FP32" : "MLA-BF16+KDA-FP32");
            copy_str(out_load_tel->active_spec_mode, 64, eng->ling33->dspark_loaded() ? (eng->ling33->uses_affine_experts() ? "DSpark-3L-Affine4" : "DSpark-3L-JANGT15") : "off");
        }
    }

    return eng.release();
  }
}

void be_engine_destroy(be_engine_t* engine) {
    @autoreleasepool {
        delete engine;
    }
}
be_model_family_t be_engine_family(const be_engine_t* engine) {
    return engine ? engine->family : BE_FAMILY_UNKNOWN;
}
int be_engine_get_caps(const be_engine_t* engine, be_device_caps_t* out_caps) {
    if (!engine || !out_caps) return -1;
    if (engine->hy41) fill_caps(engine->hy41->ctx(), out_caps);
    else if (engine->ling33) fill_caps(engine->ling33->ctx(), out_caps);
    else return -1;
    return 0;
}

be_session_t* be_session_create(be_engine_t* engine, const char* session_namespace) {
    if (!engine) return nullptr;
    std::lock_guard<std::recursive_mutex> execution_guard(engine->execution);
    auto s = std::make_unique<be_session>();
    s->engine = engine;
    s->session_ns = session_namespace ? session_namespace : "default";
    if (engine->family == BE_FAMILY_HY41) {
        s->hy41_state = engine->hy41->create_state(engine->cfg.max_context_len);
        if (!s->hy41_state) return nullptr;
    } else {
        s->ling33_state = std::make_unique<Ling33State>();
        if (!engine->ling33->init_state(*s->ling33_state, engine->cfg.max_context_len)) return nullptr;
    }
    return s.release();
}

void be_session_destroy(be_session_t* session) {
    if (!session) return;
    if (session->active_pin.valid() && session->engine && session->engine->prefix_cache) {
        session->engine->prefix_cache->unpin(session->active_pin.key, session->active_pin.slot_generation);
    }
    delete session;
}

void be_session_reset(be_session_t* session) {
    if (!session) return;
    std::lock_guard<std::recursive_mutex> execution_guard(session->engine->execution);
    if (session->hy41_state) session->hy41_state->reset();
    if (session->ling33_state) session->ling33_state->reset();
    if (session->engine->ling33 && session->engine->ling33->dspark()) {
        session->engine->ling33->dspark()->reset();
    }
    session->last_cache_key.clear();
    session->last_media_hash=0;
}

static PrefixCacheKeyParts make_key_parts(be_session* s, const std::vector<uint32_t>& toks, uint64_t media_hash) {
    PrefixCacheKeyParts kp;
    kp.package_id = s->engine->package_id;
    kp.revision = s->engine->manifest_sha256;
    const auto& c=s->engine->cfg;
    kp.runtime_fmt_ver = "be-metal-v3:" + s->engine->format_tag + ":" + std::to_string(c.use_speculation)
        + ":" + std::to_string(c.force_metal3) + ":" + std::to_string(c.use_fused_kernels)
        + ":" + std::to_string(c.max_context_len) + ":" + std::to_string(c.expert_prefetch_mode)
        + ":" + std::to_string(c.expert_io_mode) + ":" + std::to_string(c.expert_budget_bytes);
    if (s->engine->family == BE_FAMILY_HY41) {
        kp.kv_precision = (s->engine->cfg.kv_quant == BE_KV_Q8) ? "dsa-q8+swa-bf16" : "dsa-bf16+swa-bf16";
    } else {
        kp.kv_precision = (s->engine->cfg.kv_quant == BE_KV_Q8) ? "mla-q8+kda-fp32" : "mla-bf16+kda-fp32";
    }
    kp.session_ns = s->session_ns;
    kp.tokens = toks;
    if (media_hash != 0) {
        char buf[32]; std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)media_hash);
        kp.media_hashes.push_back(buf);
    }
    return kp;
}

int be_session_generate(be_session_t* session,
                        const int32_t* prompt_ids,
                        uint32_t num_prompt_ids,
                        const be_image_input_t* images,
                        uint32_t num_images,
                        uint32_t max_new_tokens,
                        const int32_t* stop_ids,
                        uint32_t num_stop_ids,
                        int32_t* out_tokens,
                        uint32_t* out_num_tokens,
                        be_token_callback_t stream_cb,
                        void* stream_user_data,
                        be_run_telemetry_t* out_tel) {
    if (out_num_tokens) *out_num_tokens=0;
    if (!session || !valid_ids(session->engine,prompt_ids,num_prompt_ids) || (num_images && !images)
        || (num_stop_ids && !stop_ids) || max_new_tokens>session->engine->cfg.max_context_len-num_prompt_ids) return -1;
    std::lock_guard<std::recursive_mutex> execution_guard(session->engine->execution);
    be_engine* eng = session->engine;
    be_run_telemetry_t tel{};
    double t_start = now_ms_api();
    tel.prompt_tokens = num_prompt_ids;

    // Capture per-run baseline snapshots for exact delta accounting!
    PrefixCacheStats pcs_before{};
    if (eng->prefix_cache) pcs_before = eng->prefix_cache->stats();
    ExpertPagerStats eps_before{};
    if (eng->family == BE_FAMILY_HY41 && eng->hy41->pager().enabled()) {
        eng->hy41->pager().cancel_stale(UINT64_MAX);
        eng->hy41->pager().drain_prefetch();
        eps_before = eng->hy41->pager().snapshot_stats();
    } else if (eng->family == BE_FAMILY_LING33 && eng->ling33->pager() && eng->ling33->pager()->enabled()) {
        eng->ling33->pager()->cancel_stale(UINT64_MAX);
        eng->ling33->pager()->drain_prefetch();
        eps_before = eng->ling33->pager()->snapshot_stats();
    }

    std::vector<uint32_t> prompt_u32(num_prompt_ids);
    for (uint32_t i = 0; i < num_prompt_ids; ++i) prompt_u32[i] = (uint32_t)prompt_ids[i];

    // 1. Optional Vision Encoding (replaces image placeholder token slots in override_embeds!)
    std::vector<float> override_embeds;
    bool has_vision = (images != nullptr && num_images > 0);
    uint64_t combined_media_hash = has_vision ? hash_ordered_images(images, num_images) : 0ULL;
    std::string err;

    if (has_vision) {
        // Encode each image with native Metal ViT + MediaEmbedCache!
        uint32_t D = (eng->family == BE_FAMILY_HY41) ? eng->hy41->config().hidden_size
                                                     : eng->ling33->cfg().hidden_size;
        std::vector<std::vector<float>> img_embeds(num_images);
        std::vector<uint32_t> img_toks(num_images, 0);
        for (uint32_t k = 0; k < num_images; ++k) {
            double enc_ms = 0.0;
            bool hit = false;
            if (eng->family == BE_FAMILY_HY41) {
                if (!eng->hy41->load_vision(err)) return -2;
                if (!eng->hy41->vision()->encode(images[k].rgb_hwc_f32, images[k].grid_h, images[k].grid_w,
                                                 1u, eng->cfg.media_cache_enable == 0,
                                                 img_embeds[k], img_toks[k], enc_ms, hit, err)) return -3;
            } else {
                if (!eng->ling33->load_vision(err)) return -2;
                if (!eng->ling33->vision()->encode(images[k].rgb_hwc_f32, images[k].grid_h, images[k].grid_w,
                                                   1u, eng->cfg.media_cache_enable == 0,
                                                   img_embeds[k], img_toks[k], enc_ms, hit, err)) return -3;
            }
            tel.vision_encode_ms += enc_ms;
        }

        // Build full [num_prompt_ids, D] embedding array: text tokens via embed kernel + image slices!
        // Placeholder token ID: HY4.1 uses image_token_id=120120, Ling-3.3 uses 157157
        const uint32_t img_placeholder = (eng->family == BE_FAMILY_HY41)
            ? eng->hy41->config().image_token_id : 157157u;
        override_embeds.assign((size_t)num_prompt_ids * D, std::nanf(""));
        uint32_t img_idx = 0, tok_off = 0;
        for (uint32_t t = 0; t < num_prompt_ids && img_idx < num_images; ++t) {
            if (prompt_u32[t] == img_placeholder) {
                if (tok_off < img_toks[img_idx]) {
                    std::memcpy(override_embeds.data() + (size_t)t * D,
                                img_embeds[img_idx].data() + (size_t)tok_off * D,
                                D * sizeof(float));
                    tok_off++;
                    if (tok_off == img_toks[img_idx]) { img_idx++; tok_off = 0; }
                }
            }
        }
    }

    // 2. Prefix Cache Reuse (in-session incremental/rewind OR SSD/RAM PrefixCache restore!)
    // Strict media-hash isolation: if media changed, never reuse stale KV/KDA state!
    // When ssd_cache_mode == BE_CACHE_OFF, always reset so caching-off benchmarks are true uncached baselines.
    uint32_t prefix_matched = 0;
    if (eng->cfg.ssd_cache_mode == BE_CACHE_OFF) {
        be_session_reset(session);
    } else {
        const auto& cur_hist = (eng->family == BE_FAMILY_HY41) ? session->hy41_state->token_history
                                                               : session->ling33_state->token_history;
        bool media_matches_live = (session->last_media_hash == combined_media_hash);
        uint32_t common = 0;
        if (media_matches_live) {
            while (common < cur_hist.size() && common < num_prompt_ids && cur_hist[common] == prompt_u32[common]) {
                common++;
            }
        }
        uint32_t usable_live = (common >= num_prompt_ids && num_prompt_ids > 0) ? (num_prompt_ids - 1) : common;

        if (media_matches_live && usable_live > 0 && common == cur_hist.size() && usable_live < num_prompt_ids) {
            // Exact incremental continuation of live session (valid for both HY4.1 MLA and Ling-3.3 KDA!)
            prefix_matched = usable_live;
        } else if (eng->family == BE_FAMILY_HY41 && media_matches_live && usable_live >= 16) {
            // Pure causal MLA KV cache (HY4.1): exact zero-cost in-place rewind to shared prefix!
            if (usable_live < cur_hist.size()) {
                session->hy41_state->trim((uint32_t)(cur_hist.size() - usable_live));
            }
            prefix_matched = usable_live;
        } else {
            // Try PrefixCache lookup (RAM / inflight / SSD FULL / SSD MFlashKV 4 KiB delta)
            if (eng->prefix_cache) {
                uint32_t restored = 0;
                double rms = 0.0;
                if (be_session_restore_prefix(session, prompt_ids, num_prompt_ids,
                                              combined_media_hash, &restored, &rms) == 0 && restored > 0) {
                    prefix_matched = restored;
                    tel.cache_restore_ms = rms;
                    session->last_media_hash = combined_media_hash;
                } else {
                    be_session_reset(session);
                }
            } else {
                be_session_reset(session);
            }
        }
    }
    if (prefix_matched >= num_prompt_ids && num_prompt_ids > 0) {
        uint32_t target = num_prompt_ids - 1;
        if (eng->family == BE_FAMILY_HY41 && session->hy41_state->seq_len > target) {
            session->hy41_state->trim(session->hy41_state->seq_len - target);
            prefix_matched = target;
        } else {
            be_session_reset(session);
            prefix_matched = 0;
        }
    }
    session->last_media_hash = combined_media_hash;
    tel.cached_prefix_tokens = prefix_matched;

    // 3. Prefill remaining suffix [prefix_matched .. num_prompt_ids - 1]
    uint32_t prefill_n = num_prompt_ids - prefix_matched;
    const uint32_t* prefill_ptr = prompt_u32.data() + prefix_matched;
    const float* ov_ptr = nullptr;
    if (has_vision) {
        uint32_t D = (eng->family == BE_FAMILY_HY41) ? eng->hy41->config().hidden_size
                                                     : eng->ling33->cfg().hidden_size;
        ov_ptr = override_embeds.data() + (size_t)prefix_matched * D;
    }

    uint32_t first_tok = 0;
    double t_pf0 = now_ms_api();
    uint64_t m3_0 = 0, m4_bf16_0 = 0, m4_i8_0 = 0, cbs_0 = 0;
    MetalContext& mctx = (eng->family == BE_FAMILY_HY41) ? eng->hy41->ctx() : eng->ling33->ctx();
    m3_0 = mctx.counters.metal3_dispatches.load();
    m4_bf16_0 = mctx.counters.m4_nax_bf16_dispatches.load();
    m4_i8_0 = mctx.counters.m4_nax_int8_dispatches.load();
    cbs_0 = mctx.counters.cmd_buffers.load();

    if (eng->family == BE_FAMILY_HY41) {
        std::vector<float> logits;
        Hy41StepStats pst;
        if (!eng->hy41->forward(*session->hy41_state, prefill_ptr, prefill_n, logits, false, &pst, nullptr, err, ov_ptr)) {
            return -4;
        }
        first_tok = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        tel.gpu_prefill_ms = pst.gpu_ms;
        tel.engram_stall_ms += pst.engram_wait_ms;
        tel.expert_stall_ms += pst.pager_stall_ms;
        tel.ssd_engram_bytes_read += pst.engram_ssd_bytes;
        tel.ssd_expert_bytes_read += pst.pager_ssd_bytes;
    } else {
        Ling33StepStats pst;
        // For hybrid KDA (Ling-3.3), when PrefixCache is enabled and we prefill >= 16 tokens,
        // split at N-1 to snapshot the clean pre-reply KDA+MLA state before generation mutates KDA!
        if (eng->prefix_cache && prefill_n >= 16 && !has_vision) {
            Ling33StepStats pst0;
            uint32_t dummy_tok = 0;
            if (!eng->ling33->forward_tokens(prefill_ptr, prefill_n - 1, *session->ling33_state,
                                             nullptr, &dummy_tok, &pst0, err, false, nullptr)) {
                return -4;
            }
            double dummy_blk = 0.0;
            if(be_session_snapshot_async(session, 0, 0, combined_media_hash, &dummy_blk)!=0) return -8;
            if (!eng->ling33->forward_tokens(prefill_ptr + (prefill_n - 1), 1, *session->ling33_state,
                                             nullptr, &first_tok, &pst, err, false, nullptr)) {
                return -4;
            }
            pst.gpu_ms += pst0.gpu_ms;
            pst.pager_stall_ms += pst0.pager_stall_ms;
            pst.pager_ssd_bytes += pst0.pager_ssd_bytes;
            if (eng->ling33->dspark_loaded()) {
                eng->ling33->dspark_seed_last(1, err);
            }
        } else {
            if (!eng->ling33->forward_tokens(prefill_ptr, prefill_n, *session->ling33_state,
                                             nullptr, &first_tok, &pst, err, false, ov_ptr)) {
                return -4;
            }
            if (eng->ling33->dspark_loaded()) {
                eng->ling33->dspark_seed_last(prefill_n, err);
            }
        }
        tel.gpu_prefill_ms = pst.gpu_ms;
        tel.expert_stall_ms += pst.pager_stall_ms;
        tel.ssd_expert_bytes_read += pst.pager_ssd_bytes;
    }
    tel.prefill_ms = now_ms_api() - t_pf0;
    tel.ttft_ms = now_ms_api() - t_start;
    if (tel.prefill_ms > 0.0) tel.prefill_tok_s = (double)prefill_n / (tel.prefill_ms / 1000.0);

    // 4. Autoregressive OR Speculative Decode Loop (with streaming callback + p95 latency tracking!)
    auto is_stop = [&](int32_t t) -> bool {
        for (uint32_t i = 0; i < num_stop_ids; ++i) if (stop_ids[i] == t) return true;
        return false;
    };

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    std::vector<double> tok_latencies;

    if (max_new_tokens > 0) {
        generated.push_back((int32_t)first_tok);
        if (stream_cb && stream_cb((int32_t)first_tok, tel.ttft_ms, stream_user_data) != 0) {
            goto done_gen;
        }
        if (is_stop((int32_t)first_tok)) goto done_gen;
    }

    {
        double t_dec0 = now_ms_api();
        uint32_t cur_tok = first_tok;
        while (generated.size() < max_new_tokens) {
            double ts0 = now_ms_api();
            std::vector<uint32_t> step_out;
            if (eng->family == BE_FAMILY_HY41) {
                Hy41StepStats sst;
                if (eng->cfg.use_speculation && eng->hy41->dfly_loaded()) {
                    if (!eng->hy41->generate_step_dfly2(*session->hy41_state, cur_tok, step_out, &sst, err)) return -5;
                    tel.spec_draft_proposed += sst.dfly_drafted;
                    tel.spec_draft_accepted += sst.dfly_accepted;
                    tel.spec_verify_steps++;
                } else {
                    std::vector<float> logits;
                    if (!eng->hy41->forward(*session->hy41_state, &cur_tok, 1, logits, false, &sst, nullptr, err)) return -5;
                    step_out = {(uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin())};
                }
                tel.gpu_decode_ms += sst.gpu_ms;
                tel.engram_stall_ms += sst.engram_wait_ms;
                tel.expert_stall_ms += sst.pager_stall_ms;
                tel.ssd_engram_bytes_read += sst.engram_ssd_bytes;
                tel.ssd_expert_bytes_read += sst.pager_ssd_bytes;
            } else {
                Ling33StepStats sst;
                if (eng->cfg.use_speculation && eng->ling33->dspark_loaded()) {
                    uint32_t dr = 0, ac = 0;
                    if (!eng->ling33->generate_step_dspark(*session->ling33_state, cur_tok, step_out, &sst, &dr, &ac, err)) return -5;
                    tel.spec_draft_proposed += dr;
                    tel.spec_draft_accepted += ac;
                    tel.spec_verify_steps++;
                } else {
                    uint32_t nt = 0;
                    if (!eng->ling33->forward_tokens(&cur_tok, 1, *session->ling33_state, nullptr, &nt, &sst, err)) return -5;
                    step_out = {nt};
                }
                tel.gpu_decode_ms += sst.gpu_ms;
                tel.expert_stall_ms += sst.pager_stall_ms;
                tel.ssd_expert_bytes_read += sst.pager_ssd_bytes;
            }

            double step_ms = now_ms_api() - ts0;
            double per_tok_ms = step_out.empty() ? step_ms : (step_ms / (double)step_out.size());
            bool stopped = false;
            for (uint32_t tok : step_out) {
                tok_latencies.push_back(per_tok_ms);
                generated.push_back((int32_t)tok);
                cur_tok = tok;
                if (stream_cb && stream_cb((int32_t)tok, now_ms_api() - t_start, stream_user_data) != 0) {
                    stopped = true; break;
                }
                if (is_stop((int32_t)tok) || generated.size() >= max_new_tokens) {
                    stopped = true; break;
                }
            }
            if (stopped) break;
        }
        tel.decode_ms = now_ms_api() - t_dec0;
        if (generated.size() > 1 && tel.decode_ms > 0.0) {
            tel.decode_tok_s = (double)(generated.size() - 1) / (tel.decode_ms / 1000.0);
        }
    }

done_gen:
    tel.generated_tokens = (uint32_t)generated.size();
    tel.total_wall_ms = now_ms_api() - t_start;
    tel.native_metal3_dispatches = mctx.counters.metal3_dispatches.load() - m3_0;
    tel.native_m4_nax_bf16_dispatches = mctx.counters.m4_nax_bf16_dispatches.load() - m4_bf16_0;
    tel.native_m4_nax_int8_dispatches = mctx.counters.m4_nax_int8_dispatches.load() - m4_i8_0;
    tel.command_buffers_submitted = mctx.counters.cmd_buffers.load() - cbs_0;
    tel.phys_footprint_bytes = process_phys_footprint();

    if (!tok_latencies.empty()) {
        std::sort(tok_latencies.begin(), tok_latencies.end());
        tel.max_token_ms = tok_latencies.back();
        size_t p95_i = (size_t)std::min(tok_latencies.size() - 1, (size_t)std::floor(0.95 * (double)tok_latencies.size()));
        tel.p95_token_ms = tok_latencies[p95_i];
    }

    if (eng->prefix_cache) {
        auto pcs = eng->prefix_cache->stats();
        tel.ssd_prefix_bytes_read = (pcs.ssd_bytes_read >= pcs_before.ssd_bytes_read)
            ? (pcs.ssd_bytes_read - pcs_before.ssd_bytes_read) : 0;
        tel.ssd_prefix_bytes_written = (pcs.ssd_bytes_written >= pcs_before.ssd_bytes_written)
            ? (pcs.ssd_bytes_written - pcs_before.ssd_bytes_written) : 0;
    }
    if (eng->family == BE_FAMILY_HY41) {
        tel.resident_weights_bytes = eng->hy41->resident_weight_bytes();
        if (eng->hy41->pager().enabled()) {
            eng->hy41->pager().cancel_stale(UINT64_MAX);
            eng->hy41->pager().drain_prefetch();
            auto eps = eng->hy41->pager().snapshot_stats();
            tel.expert_pool_bytes = eng->hy41->pager().pool_bytes();
            tel.expert_cache_hits = eps.demand_hits - eps_before.demand_hits;
            tel.expert_cache_misses = eps.demand_misses - eps_before.demand_misses;
            tel.expert_prefetch_useful = eps.prefetch_hits - eps_before.prefetch_hits;
            tel.expert_prefetch_wasted = eps.prefetch_wasted - eps_before.prefetch_wasted;
            tel.expert_prefetch_late = eps.late_reads - eps_before.late_reads;
        }
        if (eng->hy41->vision()) tel.media_cache_bytes = eng->hy41->vision()->cache_stats().resident_bytes;
        copy_str(tel.active_backend, 64, mctx.use_nax_bf16() ? "Metal4-NAX+Metal3" : "Metal3-Portable");
        copy_str(tel.active_moe_kernel, 64, eng->hy41->uses_affine_experts() ? eng->format_tag.c_str() : eng->cfg.use_fused_kernels ? "jangh3_fused+grouped" : "jangh3_unfused_ref");
        copy_str(tel.active_prefill_kernel, 64, mctx.use_nax_bf16() ? "nax_bf16_q8+flash_mla" : "m3_tiled+flash_mla");
        copy_str(tel.active_kv_cache, 64, eng->cfg.kv_quant == BE_KV_Q8 ? "DSA-Q8+SWA-BF16" : "DSA-BF16+SWA-BF16");
        copy_str(tel.active_spec_mode, 64, (eng->cfg.use_speculation && eng->hy41->dfly_loaded()) ? "DFly2.1-5L-MLA" : "off");
    } else {
        tel.resident_weights_bytes = eng->ling33->resident_bytes();
        if (eng->ling33->pager() && eng->ling33->pager()->enabled()) {
            eng->ling33->pager()->cancel_stale(UINT64_MAX);
            eng->ling33->pager()->drain_prefetch();
            auto eps = eng->ling33->pager()->snapshot_stats();
            tel.expert_pool_bytes = eng->ling33->pager()->pool_bytes();
            tel.expert_cache_hits = eps.demand_hits - eps_before.demand_hits;
            tel.expert_cache_misses = eps.demand_misses - eps_before.demand_misses;
            tel.expert_prefetch_useful = eps.prefetch_hits - eps_before.prefetch_hits;
            tel.expert_prefetch_wasted = eps.prefetch_wasted - eps_before.prefetch_wasted;
            tel.expert_prefetch_late = eps.late_reads - eps_before.late_reads;
        }
        if (eng->ling33->vision()) tel.media_cache_bytes = eng->ling33->vision()->cache_stats().resident_bytes;
        copy_str(tel.active_backend, 64, mctx.use_nax_bf16() ? "Metal4-NAX+Metal3" : "Metal3-Portable");
        copy_str(tel.active_moe_kernel, 64, eng->ling33->uses_affine_experts() ? eng->format_tag.c_str() : eng->cfg.use_fused_kernels ? "jangt15_grouped+chunk16" : "jangt15_unfused_ref");
        copy_str(tel.active_prefill_kernel, 64, mctx.use_nax_bf16() ? "nax_bf16_q8+flash_mla+kda_tg" : "m3_tiled+flash_mla+kda_tg");
        copy_str(tel.active_kv_cache, 64, eng->cfg.kv_quant == BE_KV_Q8 ? "MLA-Q8+KDA-FP32" : "MLA-BF16+KDA-FP32");
        copy_str(tel.active_spec_mode, 64, (eng->cfg.use_speculation && eng->ling33->dspark_loaded()) ? (eng->ling33->uses_affine_experts() ? "DSpark-3L-Affine4" : "DSpark-3L-JANGT15") : "off");
    }

    if (out_tokens) {
        for (size_t i = 0; i < generated.size(); ++i) out_tokens[i] = generated[i];
    }
    if (out_num_tokens) *out_num_tokens = (uint32_t)generated.size();
    if (out_tel) *out_tel = tel;
    return 0;
}

int be_session_eval_logits(be_session_t* session,
                           const int32_t* token_ids,
                           uint32_t num_ids,
                           uint32_t eval_start,
                           float* out_last_logits,
                           uint32_t vocab_size,
                           double* out_nll_sum,
                           uint32_t* out_nll_count,
                           be_run_telemetry_t* out_tel) {
    if (!session || !valid_ids(session->engine,token_ids,num_ids) || (out_last_logits && vocab_size<be_engine_vocab_size(session->engine))) return -1;
    std::lock_guard<std::recursive_mutex> execution_guard(session->engine->execution);
    be_session_reset(session);
    std::vector<uint32_t> toks(num_ids);
    for (uint32_t i = 0; i < num_ids; ++i) toks[i] = (uint32_t)token_ids[i];

    std::vector<float> all_logits;
    std::string err;
    uint32_t V = (session->engine->family == BE_FAMILY_HY41)
                     ? session->engine->hy41->config().vocab_size
                     : session->engine->ling33->cfg().vocab_size;

    bool want_nll = (out_nll_sum != nullptr && num_ids > 1);
    double t0 = now_ms_api();

    if (session->engine->family == BE_FAMILY_HY41) {
        Hy41StepStats st;
        if (!session->engine->hy41->forward(*session->hy41_state, toks.data(), num_ids,
                                            all_logits, want_nll, &st, nullptr, err)) return -2;
    } else {
        Ling33StepStats st;
        uint32_t arg = 0;
        std::vector<float> last_l;
        if (!session->engine->ling33->forward_tokens(toks.data(), num_ids, *session->ling33_state,
                                                     want_nll ? nullptr : &last_l, &arg, &st, err,
                                                     false, nullptr, want_nll, want_nll ? &all_logits : nullptr)) return -2;
        if (!want_nll) all_logits = std::move(last_l);
    }

    if (all_logits.size()!=size_t(want_nll ? num_ids : 1)*V) return -3;
    for (float x : all_logits) if (!std::isfinite(x)) return -4;
    if (want_nll) {
        double nll = 0.0;
        uint32_t cnt = 0;
        uint32_t start = std::min<uint32_t>(eval_start, num_ids - 1);
        for (uint32_t t = start; t + 1 < num_ids; ++t) {
            const float* row = all_logits.data() + (size_t)t * V;
            float maxv = row[0];
            for (uint32_t v = 1; v < V; ++v) if (row[v] > maxv) maxv = row[v];
            double sumexp = 0.0;
            for (uint32_t v = 0; v < V; ++v) sumexp += std::exp((double)(row[v] - maxv));
            double log_z = (double)maxv + std::log(sumexp);
            uint32_t target = toks[t + 1];
            nll += (log_z - (double)row[target]);
            cnt++;
        }
        *out_nll_sum = nll;
        if (out_nll_count) *out_nll_count = cnt;
    }
    if (out_last_logits && vocab_size >= V) {
        const float* last_row = want_nll ? (all_logits.data() + (size_t)(num_ids - 1) * V) : all_logits.data();
        std::memcpy(out_last_logits, last_row, (size_t)V * sizeof(float));
    }
    if (out_tel) {
        std::memset(out_tel, 0, sizeof(*out_tel));
        out_tel->prefill_ms = now_ms_api() - t0;
        out_tel->prompt_tokens = num_ids;
        out_tel->phys_footprint_bytes = process_phys_footprint();
    }
    return 0;
}

int be_session_snapshot_async(be_session_t* session,
                              uint64_t /*prefix_hash*/,
                              uint64_t /*parent_hash*/,
                              uint64_t media_hash,
                              double* out_blocking_ms) {
    if (!session || !session->engine->prefix_cache) return -1;
    std::lock_guard<std::recursive_mutex> execution_guard(session->engine->execution);
    double t0 = now_ms_api();
    std::vector<uint8_t> blob;
    std::string err;
    std::vector<uint32_t> hist;
    if (session->engine->family == BE_FAMILY_HY41) {
        if (!session->hy41_state->serialize(blob, err)) return -2;
        hist = session->hy41_state->token_history;
    } else {
        blob = session->ling33_state->serialize_to_bytes();
        hist = session->ling33_state->token_history;
    }
    PrefixCacheKeyParts kp = make_key_parts(session, hist, media_hash);
    PrefixCacheHandle h;
    if (!session->engine->prefix_cache->save_async(kp, session->last_cache_key, std::move(blob), {}, &h, err)) {
        return -3;
    }
    session->last_cache_key = h.key;
    if (out_blocking_ms) *out_blocking_ms = now_ms_api() - t0;
    return 0;
}

int be_session_wait_snapshots(be_session_t* session, double* out_async_ms) {
    if (!session || !session->engine->prefix_cache) return -1;
    session->engine->prefix_cache->flush_async();
    if (out_async_ms) *out_async_ms = session->engine->prefix_cache->stats().last_async_io_ms;
    return 0;
}

int be_session_restore_prefix(be_session_t* session,
                              const int32_t* prompt_ids,
                              uint32_t num_prompt_ids,
                              uint64_t media_hash,
                              uint32_t* out_restored_tokens,
                              double* out_restore_ms) {
    if (out_restored_tokens) *out_restored_tokens = 0;
    if (!session || !session->engine->prefix_cache || !prompt_ids || num_prompt_ids == 0) return -1;
    std::lock_guard<std::recursive_mutex> execution_guard(session->engine->execution);
    double t0 = now_ms_api();

    std::vector<uint32_t> toks(num_prompt_ids);
    for (uint32_t i = 0; i < num_prompt_ids; ++i) toks[i] = (uint32_t)prompt_ids[i];
    PrefixCacheKeyParts kp = make_key_parts(session, toks, media_hash);

    std::vector<uint8_t> blob;
    std::vector<uint32_t> tip;
    PrefixCacheHandle h;
    std::string err;
    bool allow_trunc = (session->engine->family == BE_FAMILY_HY41);
    if (!session->engine->prefix_cache->lookup(kp, blob, tip, h, err, allow_trunc)) return 1; // clean miss

    // Release previous pin
    if (session->active_pin.valid()) {
        session->engine->prefix_cache->unpin(session->active_pin.key, session->active_pin.slot_generation);
    }
    session->active_pin = h;
    session->last_cache_key = h.key;

    bool ok = false;
    if (session->engine->family == BE_FAMILY_HY41) {
        ok = session->hy41_state->deserialize(blob.data(), blob.size(), err);
        if (ok) {
            uint32_t target = h.matched_tokens;
            if (target >= num_prompt_ids && num_prompt_ids > 0) target = num_prompt_ids - 1;
            if (session->hy41_state->seq_len > target) {
                session->hy41_state->trim(session->hy41_state->seq_len - target);
            }
            h.matched_tokens = session->hy41_state->seq_len;
        }
    } else {
        ok = session->ling33_state->deserialize_from_bytes(session->engine->ling33->ctx(), blob.data(), blob.size(), err);
    }
    session->engine->prefix_cache->unpin(h.key, h.slot_generation);
    session->active_pin = {};
    if (!ok) return -2;
    session->last_media_hash = media_hash;

    if (out_restored_tokens) *out_restored_tokens = h.matched_tokens;
    if (out_restore_ms) *out_restore_ms = now_ms_api() - t0;
    return 0;
}

int be_engine_score_tokens(be_engine_t* engine,
                           const int32_t* tokens,
                           uint32_t n_tokens,
                           double* out_nll_sum,
                           uint32_t* out_scored_tokens,
                           int32_t* out_last_argmax,
                           double* out_prefill_ms,
                           char* err_buf,
                           size_t err_buf_sz) {
    if (out_scored_tokens) *out_scored_tokens=0;
    if (out_nll_sum) *out_nll_sum=0;
    if (out_last_argmax) *out_last_argmax=-1;
    if (out_prefill_ms) *out_prefill_ms=0;
    if (n_tokens < 2 || !valid_ids(engine,tokens,n_tokens)) {
        copy_str(err_buf, err_buf_sz, "invalid score_tokens args");
        return -1;
    }
    std::lock_guard<std::recursive_mutex> execution_guard(engine->execution);
    @autoreleasepool {
        std::vector<uint32_t> uids(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) uids[i] = (uint32_t)tokens[i];
        std::vector<float> all_logits;
        uint32_t vocab = 0;
        std::string err;
        double t0 = now_ms_api();
        if (engine->family == BE_FAMILY_HY41) {
            auto st = engine->hy41->create_state(std::max<uint32_t>(n_tokens + 16, 512));
            if (!engine->hy41->forward(*st, uids.data(), n_tokens, all_logits, true, nullptr, nullptr, err)) {
                copy_str(err_buf, err_buf_sz, err);
                return -2;
            }
            vocab = engine->hy41->config().vocab_size;
        } else {
            be::Ling33State st;
            engine->ling33->init_state(st, std::max<uint32_t>(n_tokens + 16, 512));
            uint32_t argm = 0;
            if (!engine->ling33->forward_tokens(uids.data(), n_tokens, st, nullptr, &argm,
                                                nullptr, err, false, nullptr, true, &all_logits)) {
                copy_str(err_buf, err_buf_sz, err);
                return -2;
            }
            vocab = engine->ling33->cfg().vocab_size;
        }
        double elapsed = now_ms_api() - t0;
        for(float x:all_logits) if (!std::isfinite(x)) {copy_str(err_buf,err_buf_sz,"nonfinite logits");return -4;}
        if (all_logits.size() != (size_t)n_tokens * vocab) {
            copy_str(err_buf, err_buf_sz, "incomplete all_logits output");
            return -3;
        }
        double nll = 0.0;
        for (uint32_t t = 0; t + 1 < n_tokens; ++t) {
            const float* row = all_logits.data() + (size_t)t * vocab;
            float mx = -1e30f;
            for (uint32_t v = 0; v < vocab; ++v) if (row[v] > mx) mx = row[v];
            double sum_exp = 0.0;
            for (uint32_t v = 0; v < vocab; ++v) sum_exp += std::exp((double)row[v] - (double)mx);
            uint32_t tgt = uids[t + 1];
            double lp = ((double)row[tgt] - (double)mx) - std::log(sum_exp);
            nll += -lp;
        }
        const float* last_row = all_logits.data() + (size_t)(n_tokens - 1) * vocab;
        uint32_t best_v = 0;
        float best_val = last_row[0];
        for (uint32_t v = 1; v < vocab; ++v) {
            if (last_row[v] > best_val) { best_val = last_row[v]; best_v = v; }
        }
        if (out_nll_sum) *out_nll_sum = nll;
        if (out_scored_tokens) *out_scored_tokens = n_tokens - 1;
        if (out_last_argmax) *out_last_argmax = (int32_t)best_v;
        if (out_prefill_ms) *out_prefill_ms = elapsed;
        return 0;
    }
}

int be_telemetry_to_json(const be_run_telemetry_t* t, char* out_json, size_t out_sz) {
    if (!t || !out_json || out_sz == 0) return -1;
    return std::snprintf(
        out_json, out_sz,
        "{\"load_ms\":%.3f,\"vision_encode_ms\":%.3f,\"cache_restore_ms\":%.3f,"
        "\"prefill_ms\":%.3f,\"ttft_ms\":%.3f,\"decode_ms\":%.3f,\"total_wall_ms\":%.3f,"
        "\"gpu_prefill_ms\":%.3f,\"gpu_decode_ms\":%.3f,"
        "\"prompt_tokens\":%u,\"cached_prefix_tokens\":%u,\"generated_tokens\":%u,"
        "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
        "\"spec_draft_proposed\":%u,\"spec_draft_accepted\":%u,\"spec_verify_steps\":%u,"
        "\"native_metal3_dispatches\":%llu,\"native_m4_nax_bf16_dispatches\":%llu,"
        "\"native_m4_nax_int8_dispatches\":%llu,\"mlx_bridge_dispatches\":%llu,"
        "\"command_buffers_submitted\":%llu,"
        "\"phys_footprint_bytes\":%llu,\"resident_weights_bytes\":%llu,"
        "\"expert_pool_bytes\":%llu,\"media_cache_bytes\":%llu,"
        "\"ssd_engram_bytes_read\":%llu,\"ssd_expert_bytes_read\":%llu,"
        "\"ssd_prefix_bytes_read\":%llu,\"ssd_prefix_bytes_written\":%llu,"
        "\"expert_cache_hits\":%llu,\"expert_cache_misses\":%llu,"
        "\"expert_prefetch_useful\":%llu,\"expert_prefetch_wasted\":%llu,"
        "\"expert_prefetch_late\":%llu,"
        "\"engram_stall_ms\":%.3f,\"expert_stall_ms\":%.3f,"
        "\"p95_token_ms\":%.3f,\"max_token_ms\":%.3f,"
        "\"active_backend\":\"%s\",\"active_moe_kernel\":\"%s\","
        "\"active_prefill_kernel\":\"%s\",\"active_kv_cache\":\"%s\","
        "\"active_spec_mode\":\"%s\"}",
        t->load_ms, t->vision_encode_ms, t->cache_restore_ms,
        t->prefill_ms, t->ttft_ms, t->decode_ms, t->total_wall_ms,
        t->gpu_prefill_ms, t->gpu_decode_ms,
        t->prompt_tokens, t->cached_prefix_tokens, t->generated_tokens,
        t->prefill_tok_s, t->decode_tok_s,
        t->spec_draft_proposed, t->spec_draft_accepted, t->spec_verify_steps,
        (unsigned long long)t->native_metal3_dispatches,
        (unsigned long long)t->native_m4_nax_bf16_dispatches,
        (unsigned long long)t->native_m4_nax_int8_dispatches,
        (unsigned long long)t->mlx_bridge_dispatches,
        (unsigned long long)t->command_buffers_submitted,
        (unsigned long long)t->phys_footprint_bytes,
        (unsigned long long)t->resident_weights_bytes,
        (unsigned long long)t->expert_pool_bytes,
        (unsigned long long)t->media_cache_bytes,
        (unsigned long long)t->ssd_engram_bytes_read,
        (unsigned long long)t->ssd_expert_bytes_read,
        (unsigned long long)t->ssd_prefix_bytes_read,
        (unsigned long long)t->ssd_prefix_bytes_written,
        (unsigned long long)t->expert_cache_hits,
        (unsigned long long)t->expert_cache_misses,
        (unsigned long long)t->expert_prefetch_useful,
        (unsigned long long)t->expert_prefetch_wasted,
        (unsigned long long)t->expert_prefetch_late,
        t->engram_stall_ms, t->expert_stall_ms,
        t->p95_token_ms, t->max_token_ms,
        t->active_backend, t->active_moe_kernel,
        t->active_prefill_kernel, t->active_kv_cache, t->active_spec_mode);
}

int be_run_kernel_selftest(uint32_t force_metal3, char* report_json, size_t report_sz) {
    be_device_caps_t caps{};
    if (be_probe_device(force_metal3, &caps) != 0) return -1;
    std::snprintf(
        report_json, report_sz,
        "{\"device\":\"%s\",\"os\":\"%s\",\"chip_gen\":%u,\"metal4\":%u,"
        "\"nax_bf16\":%u,\"nax_int8\":%u,\"force_metal3\":%u,"
        "\"nax_bf16_err\":%.6f,\"nax_int8_err\":%.6f}",
        caps.device_name, caps.os_version, caps.chip_generation, caps.has_metal4,
        caps.has_nax_mpp, caps.has_nax_int8, caps.force_metal3,
        caps.nax_bf16_probe_max_err, caps.nax_int8_probe_max_err);
    return 0;
}

int be_lyber_cli_main(int argc, const char* const* argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: bloodengine-lyber <model_dir> --ids 1,2,3 [--max-tokens 32] [--spec] [--force-metal3] [--kv bf16|q8] [--expert-budget-gb GiB]\n");
        return 1;
    }
    const char* model_dir = argv[1];
    be_runtime_config_t cfg;
    be_default_config(&cfg);
    std::vector<int32_t> ids;
    uint32_t max_tokens = 32;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--spec") cfg.use_speculation = 1;
        else if (a == "--force-metal3") cfg.force_metal3 = 1;
        else if (a == "--unfused") cfg.use_fused_kernels = 0;
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            cfg.kv_quant = (kv == "bf16") ? BE_KV_BF16 : BE_KV_Q8;
        } else if (a == "--expert-budget-gb" && i + 1 < argc) {
            cfg.expert_budget_bytes = (uint64_t)(std::atof(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
            if (cfg.expert_prefetch_mode == BE_PREFETCH_RESIDENT) cfg.expert_prefetch_mode = BE_PREFETCH_L1_PRED;
        } else if (a == "--ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) ids.push_back(std::atoi(item.c_str()));
            }
        }
    }
    if (ids.empty()) ids = {1, 2, 3};

    char err[512] = {0};
    be_run_telemetry_t ltel{};
    be_engine_t* eng = be_engine_load(model_dir, &cfg, &ltel, err, sizeof(err));
    if (!eng) { std::fprintf(stderr, "Load error: %s\n", err); return 2; }

    be_session_t* sess = be_session_create(eng, "cli");
    std::vector<int32_t> out(max_tokens, 0);
    uint32_t n_out = 0;
    be_run_telemetry_t gtel{};
    int rc = be_session_generate(sess, ids.data(), (uint32_t)ids.size(), nullptr, 0,
                                 max_tokens, nullptr, 0, out.data(), &n_out, nullptr, nullptr, &gtel);
    if (rc != 0) {
        std::fprintf(stderr, "Generate error rc=%d\n", rc);
        be_session_destroy(sess); be_engine_destroy(eng); return 3;
    }
    char jbuf[4096];
    gtel.load_ms = ltel.load_ms;
    be_telemetry_to_json(&gtel, jbuf, sizeof(jbuf));
    std::printf("TOKENS:");
    for (uint32_t i = 0; i < n_out; ++i) std::printf("%s%d", i ? "," : "", out[i]);
    std::printf("\nTELEMETRY:%s\n", jbuf);
    be_session_destroy(sess);
    be_engine_destroy(eng);
    return 0;
}

} // extern "C"