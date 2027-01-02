/*
 * Opt-in Mistral-5 MTP load suppression for explicitly disabled speculation.
 * Based on BloodEngine (jjang-ai); upstream LICENSE/NOTICE.md apply.
 */
#pragma once

#include <cstring>

namespace bloodengine::spark::m5_mtp_diag {

/* ABI v1 spark options do not transport spec_mode (draft_k=0 means auto).
 * Propagate a load-scoped request only from the v2 bridge after checking the
 * explicit spec-off mode. Thread-local scope avoids changing ABI or process
 * environment and restores state on every normal/exceptional exit. */
inline thread_local bool v2_spec_off_skip_requested = false;

class ScopedV2LoadRequest {
public:
    explicit ScopedV2LoadRequest(const char* value, bool spec_off) noexcept
        : previous_(v2_spec_off_skip_requested) {
        v2_spec_off_skip_requested =
            spec_off && value != nullptr && std::strcmp(value, "1") == 0;
    }
    ~ScopedV2LoadRequest() { v2_spec_off_skip_requested = previous_; }
    ScopedV2LoadRequest(const ScopedV2LoadRequest&) = delete;
    ScopedV2LoadRequest& operator=(const ScopedV2LoadRequest&) = delete;
private:
    bool previous_;
};

inline bool should_skip(bool strata_enabled, unsigned tp_world, bool discrete,
                        unsigned configured_depth) noexcept {
    return v2_spec_off_skip_requested && strata_enabled && tp_world == 1u &&
           discrete && configured_depth > 0u;
}

} // namespace bloodengine::spark::m5_mtp_diag
