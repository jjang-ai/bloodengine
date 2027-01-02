// BloodEngine HIP backend: Qwen4 PLE row selection and embedding reads.
// Licensed under the MIT License.
#ifndef BE_HIP_QWEN4_PLE_H
#define BE_HIP_QWEN4_PLE_H

#include "gguf_split_reader.h"

namespace bloodengine::hip {

struct Qwen4PleState {
    int32_t prev2 = 0;
    int32_t prev1 = 0;

    void reset(int32_t eos_id) {
        prev2 = eos_id;
        prev1 = eos_id;
    }
};

inline void qwen4_ple_next_rows(int32_t token_id, Qwen4PleState& state,
                               const Qwen4ModelConfig& cfg, std::vector<uint64_t>& out_rows) {
    const auto& sizes = cfg.ple_head_vocab_sizes;
    const auto& offsets = cfg.ple_head_offsets;
    if (cfg.ple_multipliers.size() < 3 || sizes.empty() || cfg.ple_heads_per_ngram == 0 ||
        (cfg.ple_ngram_size != 0 && cfg.ple_ngram_size != 3) ||
        sizes.size() > static_cast<std::size_t>(cfg.ple_heads_per_ngram) * 2u ||
        (!offsets.empty() && offsets.size() != sizes.size())) {
        throw std::invalid_argument("invalid Qwen4 PLE hash configuration");
    }
    if (std::find(sizes.begin(), sizes.end(), 0) != sizes.end()) {
        throw std::invalid_argument("Qwen4 PLE head vocabulary size must be positive");
    }

    const auto eos = static_cast<int32_t>(cfg.ple_eos_token_id);
    const int32_t s2 = state.prev1 == eos || state.prev2 == eos ? eos : state.prev2;
    const uint64_t u0 = static_cast<uint64_t>(static_cast<int64_t>(token_id)) * cfg.ple_multipliers[0];
    const uint64_t u1 = static_cast<uint64_t>(static_cast<int64_t>(state.prev1)) * cfg.ple_multipliers[1];
    const uint64_t u2 = static_cast<uint64_t>(static_cast<int64_t>(s2)) * cfg.ple_multipliers[2];
    const uint64_t mix2 = u0 ^ u1;
    const uint64_t mix3 = mix2 ^ u2;

    out_rows.resize(sizes.size());
    for (std::size_t h = 0; h < sizes.size(); ++h) {
        const uint64_t mixed = h < cfg.ple_heads_per_ngram ? mix2 : mix3;
        out_rows[h] = mixed % sizes[h] + (offsets.empty() ? 0 : offsets[h]);
    }
    state.prev2 = state.prev1;
    state.prev1 = token_id;
}

inline void qwen4_ple_gather_embedding(const GgufSplitFile& gguf, const SplitTensorInfo& ple_tensor,
                                      const std::vector<uint64_t>& global_rows,
                                      std::vector<float>& out_emb) {
    if (ple_tensor.n_dims != 2 || ple_tensor.dims[0] == 0) {
        throw std::runtime_error("expected a nonempty 2D Qwen4 PLE embedding row");
    }
    if (ple_tensor.type != 20) {
        throw std::runtime_error("expected an IQ4_NL Qwen4 PLE embedding tensor");
    }
    if (ple_tensor.dims[0] > out_emb.max_size() ||
        global_rows.size() > out_emb.max_size() / ple_tensor.dims[0]) {
        throw std::runtime_error("Qwen4 PLE embedding output exceeds host vector limits");
    }

    const auto dim = static_cast<std::size_t>(ple_tensor.dims[0]);
    out_emb.resize(global_rows.size() * dim);
    for (std::size_t h = 0; h < global_rows.size(); ++h) {
        gguf.read_iq4_nl_row_f32(ple_tensor, global_rows[h], out_emb.data() + h * dim);
    }
}

}  // namespace bloodengine::hip

#endif  // BE_HIP_QWEN4_PLE_H
