// Qwen4Exp split GGUF and HIP ABI v2 parity against an independent FP64 forward pass.
// Licensed under the MIT License.
//
// Usage: be_hip_qwen4_e2e_test [--keep]   (BE_HIP_DEVICE selects the device)
#include "../../include/bloodengine_engine_abi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;
using Row = std::vector<double>;
using Tokens = std::vector<int32_t>;
constexpr int layers = 4, H = 64, streams = 4, flat = streams * H, rank = 32;
constexpr int heads = 4, kv_heads = 2, head_dim = 32, rope_dims = 16;
constexpr int experts = 8, top_k = 2, ffn = 32;
constexpr int dk = 32, dv = 32, hk = 2, hv = 4, inner = hv * dv, channels = 2 * hk * dk + inner;
constexpr int conv_k = 4, ple_ngram = 3, ple_heads_per_ngram = 2;
constexpr int ple_heads = (ple_ngram - 1) * ple_heads_per_ngram, ple_embd = 32;
constexpr int ple_dim = ple_heads * ple_embd, ple_rows = 48;
constexpr int ple_layer = 1, dilation = ple_ngram, hist_len = (conv_k - 1) * dilation;
constexpr int vocab = 137, eos = 136, context = 32, train_context = 64;
constexpr float eps = 1e-6f, rope_base = 10000000.0f;
constexpr double logit_tol = 1e-3;
constexpr std::array<uint64_t, ple_ngram> multipliers{23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
constexpr std::array<uint64_t, ple_heads> sizes{11, 13, 11, 13}, offsets{0, 11, 24, 35};
constexpr std::array<uint64_t, layers> recurrent{1, 1, 1, 0};

enum class Type : uint32_t { f32 = 0, q8 = 8, iq4 = 20, bf16 = 30 };

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

class TempDir {
public:
    explicit TempDir(bool keep) : keep_(keep) {
        const char* created = ::mkdtemp(name_);
        require(created != nullptr, "could not create fixture directory");
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        if (keep_) {
            std::puts("Retained GGUF fixture (--keep)");
        } else {
            std::error_code error;
            std::filesystem::remove_all(name_, error);
            if (error) std::fputs("Could not remove GGUF fixture\n", stderr);
        }
    }
    const char* name() const { return name_; }

private:
    bool keep_;
    char name_[sizeof("/tmp/be_hip_qwen4_e2e_XXXXXX")] = "/tmp/be_hip_qwen4_e2e_XXXXXX";
};

void append_le(Bytes& bytes, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
}

void append_string(Bytes& bytes, const std::string& value) {
    append_le(bytes, value.size(), 8);
    bytes.insert(bytes.end(), value.begin(), value.end());
}

uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

float bits_float(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

struct Tensor {
    Type type;
    int shard;
    std::vector<int> dims;
    Bytes data;
    Row exact;
};

using Weights = std::map<std::string, Tensor>;

class Fixture {
public:
    explicit Fixture(uint32_t seed) : rng_(seed) {}

    void weight(const std::string& name, Type type, std::initializer_list<int> dims,
                double gain, int shard = 3, int active_cols = 0) {
        Tensor tensor{type, shard, dims, {}, {}};
        const int cols = *dims.begin();
        const int count = std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>{});
        tensor.exact.resize(count);
        if (!active_cols) active_cols = cols;
        if (type == Type::q8 || type == Type::iq4) {
            require(cols % 32 == 0, "unaligned quantized fixture weight");
            for (int first = 0; first < count; first += 32) {
                const double target = gain * (0.75 + 0.5 * unit()) / (74.0 * std::sqrt(active_cols));
                int exponent = 0;
                const double fraction = std::frexp(target, &exponent);
                require(exponent >= -13 && exponent <= 15, "fixture scale must be normal FP16");
                const int significand = static_cast<int>(std::lround(2048 * fraction));
                const uint16_t half = static_cast<uint16_t>((exponent + 13) * 1024 + significand);
                const float scale = std::ldexp(static_cast<float>(significand), exponent - 11);
                append_le(tensor.data, half, 2);
                if (type == Type::q8) {
                    for (int i = 0; i < 32; ++i) {
                        const int q = (first + i) % cols < active_cols
                            ? static_cast<int>(rng_() % 255) - 127 : 0;
                        append_le(tensor.data, static_cast<uint8_t>(q), 1);
                        tensor.exact[first + i] = scale * q;
                    }
                } else {
                    constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                               1, 13, 25, 38, 53, 69, 89, 113};
                    for (int i = 0; i < 16; ++i) {
                        const uint32_t codes = rng_() & 255;
                        append_le(tensor.data, codes, 1);
                        tensor.exact[first + i] = scale * levels[codes & 15];
                        tensor.exact[first + 16 + i] = scale * levels[codes >> 4];
                    }
                }
            }
        } else {
            const double amplitude = gain * std::sqrt(3.0 / cols);
            for (int i = 0; i < count; ++i) scalar(tensor, i, amplitude * (2 * unit() - 1));
        }
        weights_.emplace(name, std::move(tensor));
    }

    void vector(const std::string& name, int count, double center, double radius) {
        Tensor tensor{Type::f32, 3, {count}, {}, Row(count, 0.0)};
        for (int i = 0; i < count; ++i) scalar(tensor, i, center + radius * (2 * unit() - 1));
        weights_.emplace(name, std::move(tensor));
    }

    Weights finish() { return std::move(weights_); }

private:
    double unit() { return rng_() * 0x1p-32; }

    static void scalar(Tensor& tensor, int i, double value) {
        uint32_t bits = float_bits(static_cast<float>(value));
        if (tensor.type == Type::bf16) {
            bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
            append_le(tensor.data, bits >> 16, 2);
        } else {
            append_le(tensor.data, bits, 4);
        }
        tensor.exact[i] = bits_float(bits);
    }

    std::mt19937 rng_;
    Weights weights_;
};

std::string prefix(int layer) {
    return "blk." + std::to_string(layer) + ".";
}

Weights make_weights(uint32_t seed) {
    Fixture f(seed);
    constexpr Type q8 = Type::q8, bf16 = Type::bf16, f32 = Type::f32;
    f.weight("per_layer_token_embd.weight", Type::iq4, {ple_embd, ple_rows}, 4.0, 2);
    f.weight("token_embd.weight", q8, {H, vocab}, 5.0, 2);
    f.weight("output.weight", q8, {H, vocab}, 1.8, 2);
    f.vector("output_hc_norm.weight", flat, 1.0, 0.15);
    f.weight("output_hc_down.weight", bf16, {flat, rank}, 1.6);
    f.weight("output_hc_up.weight", bf16, {rank, flat}, 1.4);
    for (int l = 0; l < layers; ++l) {
        const std::string p = prefix(l);
        f.vector(p + "hc_attn_norm.weight", flat, 1.0, 0.15);
        f.weight(p + "hc_attn_down_inject.weight", q8, {flat, rank + streams}, 1.8);
        f.weight(p + "hc_attn_up.weight", q8, {rank, flat}, 1.5);
        f.vector(p + "hc_ffn_norm.weight", flat, 1.0, 0.15);
        f.weight(p + "hc_ffn_down_inject.weight", bf16, {flat, rank + streams}, 1.8);
        f.weight(p + "hc_ffn_up.weight", bf16, {rank, flat}, 1.5);

        if (recurrent[l]) {
            f.weight(p + "attn_qkv_gate.weight", q8, {H, channels + inner}, 1.7);
            f.weight(p + "ssm_beta_alpha.weight", bf16, {H, 2 * hv}, 1.2);
            f.weight(p + "ssm_conv1d.weight", f32, {conv_k, channels}, 1.1);
            f.vector(p + "ssm_a", hv, -0.75, 0.4);
            f.vector(p + "ssm_dt.bias", hv, -0.25, 0.4);
            f.vector(p + "ssm_norm.weight", dv, 1.0, 0.15);
            f.weight(p + "ssm_out.weight", q8, {inner, H}, 0.9);
        } else {
            f.weight(p + "attn_q.weight", q8, {H, heads * 2 * head_dim}, 1.2);
            f.weight(p + "attn_k.weight", q8, {H, kv_heads * head_dim}, 1.2);
            f.weight(p + "attn_v.weight", q8, {H, kv_heads * head_dim}, 1.2);
            f.vector(p + "attn_q_norm.weight", head_dim, 1.0, 0.15);
            f.vector(p + "attn_k_norm.weight", head_dim, 1.0, 0.15);
            f.weight(p + "attn_output.weight", q8, {heads * head_dim, H}, 0.9);
        }
        if (l == ple_layer) {
            f.weight(p + "ple_key.weight", q8, {ple_dim, flat}, 1.1);
            f.weight(p + "ple_value.weight", q8, {ple_dim, H}, 1.3);
            f.weight(p + "ple_conv1d.weight", bf16, {conv_k, flat}, 0.8);
            for (const char* name : {"key", "query", "conv"})
                f.vector(p + "ple_norm_" + name + ".weight", flat, 1.0, 0.15);
        }
        f.weight(p + "ffn_gate_inp.weight", f32, {H, experts}, 4.0);
        f.weight(p + "ffn_gate_inp_shexp.weight", f32, {H}, 1.0);
        for (const char* name : {"gate", "up", "down"}) {
            const bool down = std::strcmp(name, "down") == 0;
            const int cols = down ? ffn : H, rows = down ? H : ffn;
            f.weight(p + "ffn_" + name + "_exps.weight", q8, {cols, rows, experts}, 1.4, 2);
            f.weight(p + "ffn_" + name + "_shexp.weight", q8, {cols, rows}, 1.1);
        }
    }
    return f.finish();
}

struct Metadata {
    Bytes bytes;
    uint64_t count = 0;

    void key(const std::string& name, uint32_t type) {
        append_string(bytes, name);
        append_le(bytes, type, 4);
        ++count;
    }

    void integer(const std::string& name, uint32_t value, uint32_t type = 4, unsigned width = 4) {
        key(name, type);
        append_le(bytes, value, width);
    }

    void model_float(const char* name, float value) {
        key(std::string("qwen4exp.") + name, 6);
        append_le(bytes, float_bits(value), 4);
    }

    template<size_t N>
    void model_array(const char* name, const std::array<uint64_t, N>& array, bool wide = false) {
        key(std::string("qwen4exp.") + name, 9);
        append_le(bytes, wide ? 10 : 4, 4);
        append_le(bytes, N, 8);
        for (uint64_t item : array) append_le(bytes, item, wide ? 8 : 4);
    }
};

void put_config(Metadata& metadata) {
    metadata.key("general.architecture", 8);
    append_string(metadata.bytes, "qwen4exp");
    const std::pair<const char*, uint32_t> integers[] = {
        {"block_count", layers}, {"context_length", train_context}, {"embedding_length", H},
        {"vocab_size", vocab}, {"attention.head_count", heads}, {"attention.head_count_kv", kv_heads},
        {"attention.key_length", head_dim}, {"attention.value_length", head_dim},
        {"attention.indexer.head_count", 0}, {"rope.dimension_count", rope_dims},
        {"hyper_connection.count", streams}, {"hyper_connection.low_rank", rank},
        {"expert_count", experts}, {"expert_used_count", top_k}, {"expert_feed_forward_length", ffn},
        {"expert_shared_feed_forward_length", ffn}, {"ssm.conv_kernel", conv_k},
        {"ssm.state_size", dk}, {"ssm.group_count", hk}, {"ssm.time_step_rank", hv},
        {"ssm.inner_size", inner}, {"embedding_length_per_layer_input", ple_embd},
        {"ple.ngram_size", ple_ngram}, {"ple.heads_per_ngram", ple_heads_per_ngram},
        {"ple.conv_kernel", conv_k}, {"ple.eos_token_id", eos},
    };
    for (const auto& entry : integers) metadata.integer(std::string("qwen4exp.") + entry.first, entry.second);
    metadata.model_float("rope.freq_base", rope_base);
    metadata.model_float("attention.layer_norm_rms_epsilon", eps);
    metadata.model_array("attention.recurrent_layers", recurrent);
    metadata.model_array("ple.layers", std::array<uint64_t, 1>{ple_layer});
    metadata.model_array("ple.layer_multipliers", multipliers, true);
    metadata.model_array("ple.head_vocab_sizes", sizes);
    metadata.model_array("ple.head_offsets", offsets);
}

void align_gguf(Bytes& bytes) {
    constexpr size_t alignment = 32;
    bytes.resize((bytes.size() + alignment - 1) / alignment * alignment);
}

void write_shards(const Weights& weights, const TempDir& dir) {
    for (int shard = 1; shard <= 3; ++shard) {
        Metadata metadata;
        if (shard == 1) put_config(metadata);
        metadata.integer("split.no", shard - 1, 2, 2);  // GGUF UINT16
        metadata.integer("split.count", 3, 2, 2);
        metadata.integer("split.tensors.count", static_cast<uint32_t>(weights.size()), 5);  // INT32

        Bytes directory, payload;
        uint64_t count = 0;
        for (const auto& entry : weights) {
            const Tensor& t = entry.second;
            if (t.shard != shard) continue;
            ++count;
            align_gguf(payload);
            append_string(directory, entry.first);
            append_le(directory, t.dims.size(), 4);
            for (int dim : t.dims) append_le(directory, dim, 8);
            append_le(directory, static_cast<uint32_t>(t.type), 4);
            append_le(directory, payload.size(), 8);
            payload.insert(payload.end(), t.data.begin(), t.data.end());
        }
        Bytes file{'G', 'G', 'U', 'F'};
        append_le(file, 3, 4);
        append_le(file, count, 8);
        append_le(file, metadata.count, 8);
        file.insert(file.end(), metadata.bytes.begin(), metadata.bytes.end());
        file.insert(file.end(), directory.begin(), directory.end());
        align_gguf(file);
        file.insert(file.end(), payload.begin(), payload.end());

        char filename[32];
        std::snprintf(filename, sizeof filename, "model-%05u-of-00003.gguf", static_cast<unsigned>(shard));
        std::ofstream out(std::filesystem::path(dir.name()) / filename, std::ios::binary);
        out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
        out.close();
        require(static_cast<bool>(out), "failed to write GGUF shard " + std::to_string(shard));
    }
}

double dot(const double* x, const double* y, int count) {
    return std::inner_product(x, x + count, y, 0.0);
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

void rms(double* x, const double* weight, int count) {
    const double scale = 1.0 / std::sqrt(dot(x, x, count) / count + eps);
    for (int i = 0; i < count; ++i) x[i] *= scale * weight[i];
}

Row project(const Tensor& weight, const Row& x, int expert = 0) {
    const int stride = weight.dims[0], rows = weight.dims[1];
    // x can omit the trailing zero padding in the Q8_0 mHC up projection.
    const double* matrix = weight.exact.data() + expert * stride * rows;
    Row y(rows);
    for (int j = 0; j < rows; ++j)
        y[j] = dot(x.data(), matrix + j * stride, static_cast<int>(x.size()));
    return y;
}

void softmax(Row& x) {
    const double max = *std::max_element(x.begin(), x.end());
    double sum = 0.0;
    for (double& value : x) {
        value = std::exp(value - max);
        sum += value;
    }
    for (double& value : x) value /= sum;
}

class Reference {
public:
    explicit Reference(const Weights& weights) : weights_(weights) {}

    Row step(int32_t token) {
        Row residual(flat);
        const double* embedding = values("token_embd.weight").data() + token * H;
        for (int s = 0; s < streams; ++s) std::copy_n(embedding, H, residual.data() + s * H);

        for (int l = 0; l < layers; ++l) {
            const std::string p = prefix(l);
            if (l == ple_layer) ple(p, token, residual);
            const Collapse attention = collapse(p + "hc_attn", residual, true);
            const Row mixed = recurrent[l] ? gdn(l, p, attention.x) : attend(p, attention.x);
            inject(residual, mixed, attention.inject_gate);
            const Collapse ffn_input = collapse(p + "hc_ffn", residual, true);
            inject(residual, moe(p, ffn_input.x), ffn_input.inject_gate);
        }
        ++position_;
        return mv("output.weight", collapse("output_hc", residual, false).x);
    }

    double router_gap() const { return router_gap_; }

private:
    struct Collapse {
        Row x;
        std::array<double, streams> inject_gate{};
    };

    const Row& values(const std::string& name) const { return weights_.at(name).exact; }

    Row mv(const std::string& name, const Row& x, int expert = 0) const {
        return project(weights_.at(name), x, expert);
    }

    Collapse collapse(const std::string& name, Row normalized, bool inject_rows) const {
        const Row& norm = values(name + "_norm.weight");
        for (int s = 0; s < streams; ++s) rms(normalized.data() + s * H, norm.data() + s * H, H);

        Row down = mv(name + (inject_rows ? "_down_inject.weight" : "_down.weight"), normalized);
        Collapse result{Row(H)};
        if (inject_rows) {
            for (int s = 0; s < streams; ++s)
                result.inject_gate[s] = 2.0 * sigmoid(down[rank + s] / streams);
        }
        down.resize(rank);
        for (double& a : down) a = silu(a / streams);
        const Row mix = mv(name + "_up.weight", down);
        for (int i = 0; i < flat; ++i) result.x[i % H] += sigmoid(mix[i]) * normalized[i];
        for (double& x : result.x) x /= streams;
        return result;
    }

    static void inject(Row& residual, const Row& y, const std::array<double, streams>& gate) {
        for (int i = 0; i < flat; ++i) residual[i] += gate[i / H] * y[i % H];
    }

    void ple(const std::string& p, int32_t token, Row& residual) {
        const uint64_t previous2 = previous1_ == eos ? eos : previous2_;
        const uint64_t mix2 = (static_cast<uint64_t>(token) * multipliers[0]) ^
                              (static_cast<uint64_t>(previous1_) * multipliers[1]);
        const uint64_t mix3 = mix2 ^ (previous2 * multipliers[2]);
        previous2_ = previous1_;
        previous1_ = token;
        Row embedding(ple_dim);
        const Row& table = values("per_layer_token_embd.weight");
        for (int h = 0; h < ple_heads; ++h) {
            const uint64_t mixed = h < ple_heads_per_ngram ? mix2 : mix3;
            const size_t row = offsets[h] + mixed % sizes[h];
            std::copy_n(table.data() + row * ple_embd, ple_embd, embedding.data() + h * ple_embd);
        }

        Row key = mv(p + "ple_key.weight", embedding);
        const Row value = mv(p + "ple_value.weight", embedding);
        const Row& key_norm = values(p + "ple_norm_key.weight");
        const Row& query_norm = values(p + "ple_norm_query.weight");
        const Row& conv_norm = values(p + "ple_norm_conv.weight");
        const Row& conv = values(p + "ple_conv1d.weight");
        const double mean_v2 = dot(value.data(), value.data(), H) / H;
        Row current(flat);
        for (int s = 0; s < streams; ++s) {
            const int start = s * H;
            Row query(residual.begin() + start, residual.begin() + start + H);
            rms(key.data() + start, key_norm.data() + start, H);
            rms(query.data(), query_norm.data() + start, H);
            const double a = dot(query.data(), key.data() + start, H) / std::sqrt(H);
            const double gate = sigmoid(a == 0.0 ? 0.0 : std::copysign(std::sqrt(std::max(std::abs(a), 1e-6)), a));
            const double inv_vc = 1.0 / std::sqrt(gate * gate * mean_v2 + eps);
            for (int d = 0; d < H; ++d) {
                const int i = start + d;
                const double gated = gate * value[d];
                current[i] = gated * inv_vc * conv_norm[i];
                double sum = current[i] * conv[i * conv_k + conv_k - 1];
                for (int delay = dilation; delay <= hist_len && delay <= position_; delay += dilation) {
                    const int tap = (hist_len - delay) / dilation;
                    sum += ple_history_[(position_ - delay) % hist_len][i] * conv[i * conv_k + tap];
                }
                residual[i] += gated + silu(sum);
            }
        }
        ple_history_[position_ % hist_len] = std::move(current);
    }

    Row gdn(int layer, const std::string& p, const Row& x) {
        const Row projection = mv(p + "attn_qkv_gate.weight", x);
        const Row beta_alpha = mv(p + "ssm_beta_alpha.weight", x);
        const Row& conv = values(p + "ssm_conv1d.weight");
        const Row& neg_a = values(p + "ssm_a");
        const Row& dt_bias = values(p + "ssm_dt.bias");
        auto& history = gdn_history_[layer];
        Row qkv(channels);
        for (int c = 0; c < channels; ++c) {
            double sum = projection[c] * conv[c * conv_k + conv_k - 1];
            for (int delay = 1; delay < conv_k && delay <= position_; ++delay)
                sum += history[(position_ - delay) % (conv_k - 1)][c] * conv[c * conv_k + conv_k - 1 - delay];
            qkv[c] = silu(sum);
        }
        history[position_ % (conv_k - 1)].assign(projection.begin(), projection.begin() + channels);

        for (int h = 0; h < hk; ++h) {
            double* q = qkv.data() + h * dk;
            double* k = qkv.data() + (hk + h) * dk;
            const double q_scale = 1.0 / (std::sqrt(dk) * std::sqrt(dot(q, q, dk) + 1e-6));
            const double k_scale = 1.0 / std::sqrt(dot(k, k, dk) + 1e-6);
            for (int d = 0; d < dk; ++d) {
                q[d] *= q_scale;
                k[d] *= k_scale;
            }
        }
        Row y(inner, 0.0);
        const Row& norm = values(p + "ssm_norm.weight");
        for (int h = 0; h < hv; ++h) {
            const double* q = qkv.data() + (h % hk) * dk;
            const double* k = qkv.data() + (hk + h % hk) * dk;
            const double* v = qkv.data() + 2 * hk * dk + h * dv;
            const double alpha = beta_alpha[hv + h] + dt_bias[h];
            const double dt = std::max(alpha, 0.0) + std::log1p(std::exp(-std::abs(alpha)));
            const double a_log = std::log(-neg_a[h]);
            const double decay = std::exp(-std::exp(a_log) * dt);
            const double beta = sigmoid(beta_alpha[h]);
            double* state = gdn_state_[layer].data() + h * dk * dv;
            for (int j = 0; j < dv; ++j) {
                double predicted = 0.0;
                for (int i = 0; i < dk; ++i) {
                    state[i * dv + j] *= decay;
                    predicted += k[i] * state[i * dv + j];
                }
                const double correction = beta * (v[j] - predicted);
                for (int i = 0; i < dk; ++i) {
                    state[i * dv + j] += k[i] * correction;
                    y[h * dv + j] += q[i] * state[i * dv + j];
                }
            }
            rms(y.data() + h * dv, norm.data(), dv);
            for (int j = 0; j < dv; ++j) y[h * dv + j] *= sigmoid(projection[channels + h * dv + j]);
        }
        return mv(p + "ssm_out.weight", y);
    }

    void rope(double* x) const {
        for (int j = 0; j < rope_dims / 2; ++j) {
            const double theta = position_ * std::pow(static_cast<double>(rope_base), -2.0 * j / rope_dims);
            const double c = std::cos(theta), s = std::sin(theta);
            const int second = j + rope_dims / 2;
            const double first_value = x[j], second_value = x[second];
            x[j] = first_value * c - second_value * s;
            x[second] = first_value * s + second_value * c;
        }
    }

    Row attend(const std::string& p, const Row& x) {
        Row q_gate = mv(p + "attn_q.weight", x);
        Row key = mv(p + "attn_k.weight", x);
        for (int h = 0; h < kv_heads; ++h) {
            double* k = key.data() + h * head_dim;
            rms(k, values(p + "attn_k_norm.weight").data(), head_dim);
            rope(k);
        }
        keys_.push_back(std::move(key));
        vals_.push_back(mv(p + "attn_v.weight", x));

        Row y(heads * head_dim, 0.0);
        for (int h = 0; h < heads; ++h) {
            double* q = q_gate.data() + h * 2 * head_dim;
            const double* gate = q + head_dim;
            const int kv_start = (h / (heads / kv_heads)) * head_dim;
            rms(q, values(p + "attn_q_norm.weight").data(), head_dim);
            rope(q);
            Row scores(position_ + 1);
            for (int t = 0; t <= position_; ++t)
                scores[t] = dot(q, keys_[t].data() + kv_start, head_dim) / std::sqrt(head_dim);
            softmax(scores);
            for (int d = 0; d < head_dim; ++d) {
                double sum = 0.0;
                for (int t = 0; t <= position_; ++t) sum += scores[t] * vals_[t][kv_start + d];
                y[h * head_dim + d] = sum * sigmoid(gate[d]);
            }
        }
        return mv(p + "attn_output.weight", y);
    }

    Row swiglu(const std::string& p, const char* suffix, const Row& x, int expert = 0) const {
        Row gate = mv(p + "ffn_gate" + suffix, x, expert);
        const Row up = mv(p + "ffn_up" + suffix, x, expert);
        for (int i = 0; i < ffn; ++i) gate[i] = silu(gate[i]) * up[i];
        return mv(p + "ffn_down" + suffix, gate, expert);
    }

    Row moe(const std::string& p, const Row& x) {
        Row router = mv(p + "ffn_gate_inp.weight", x);
        std::array<int, experts> order{};
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return router[a] > router[b]; });
        for (int i = 0; i < top_k; ++i)
            router_gap_ = std::min(router_gap_, router[order[i]] - router[order[i + 1]]);
        softmax(router);
        double selected_mass = 0.0;
        for (int i = 0; i < top_k; ++i) selected_mass += router[order[i]];

        Row y = swiglu(p, "_shexp.weight", x);
        const double shared_gate = sigmoid(dot(values(p + "ffn_gate_inp_shexp.weight").data(), x.data(), H));
        for (double& v : y) v *= shared_gate;
        for (int i = 0; i < top_k; ++i) {
            const int expert = order[i];
            const Row routed = swiglu(p, "_exps.weight", x, expert);
            const double mass = router[expert] / selected_mass;
            for (int d = 0; d < H; ++d) y[d] += mass * routed[d];
        }
        return y;
    }

    const Weights& weights_;
    int position_ = 0;
    int32_t previous2_ = eos, previous1_ = eos;
    double router_gap_ = std::numeric_limits<double>::infinity();
    std::array<Row, hist_len> ple_history_;
    std::array<std::array<Row, conv_k - 1>, layers - 1> gdn_history_;
    std::array<std::array<double, hv * dk * dv>, layers - 1> gdn_state_{};
    std::vector<Row> keys_, vals_;
};

int32_t argmax(const Row& row) {
    return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
}

struct ExpectedStep {
    int32_t input;
    int32_t next;
    uint64_t tokens_in_ctx;
    Row logits;
};

constexpr double router_min_gap = 0.025;
constexpr uint32_t fixture_seed = 140;
const Tokens prompt1{5, eos, 17, 42, 9}, prompt2{11, 22, 33, 44};

std::vector<ExpectedStep> trace(const Weights& weights, const Tokens& prompt, int decode_steps) {
    Reference reference(weights);
    Row logits;
    for (int32_t token : prompt) logits = reference.step(token);

    std::vector<ExpectedStep> result;
    int32_t input = prompt.back();
    for (int i = 0; i <= decode_steps; ++i) {
        const int32_t next = argmax(logits);
        double runner_up = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < vocab; ++k) {
            require(std::isfinite(logits[k]), "non-finite FP64 logit");
            if (k != next) runner_up = std::max(runner_up, logits[k]);
        }
        require(logits[next] - runner_up > 2 * logit_tol, "fixture greedy margin is too small");
        result.push_back({input, next, prompt.size() + i, std::move(logits)});
        input = next;
        if (i < decode_steps) logits = reference.step(input);
    }
    require(reference.router_gap() > router_min_gap,
            "fixture router margin is too small: " + std::to_string(reference.router_gap()));
    return result;
}

using Engine = std::unique_ptr<be_engine_v2_t, decltype(&be_engine_v2_destroy)>;

Engine open_engine(const TempDir& dir) {
    be_engine_v2_t* raw = nullptr;
    const int32_t rc = be_engine_v2_create(BE_BACKEND_HIP, dir.name(), context, 2, &raw);
    Engine engine(raw, be_engine_v2_destroy);
    require(rc == BE_OK && engine, "ABI v2 create failed (status " + std::to_string(rc) + ")");
    require(be_engine_v2_batch_slots(raw) == 2, "expected two batch slots");
    require(be_engine_v2_context_tokens(raw) == context, "expected 32 context tokens");
    return engine;
}

class Parity {
public:
    explicit Parity(const TempDir& dir) : greedy_(open_engine(dir)), logits_(open_engine(dir)) {}

    void prefill(uint64_t session, const Tokens& prompt, const ExpectedStep& expected, const std::string& label) {
        for (auto* engine : {greedy_.get(), logits_.get()}) {
            int32_t first = -1;
            be_session_step_out_v2_t stats{};
            const int32_t rc = be_engine_v2_prefill_ids(engine, session, prompt.data(),
                static_cast<uint32_t>(prompt.size()), &first, &stats);
            status(rc, stats, expected, label + " prefill");
            require(stats.prefix_hit_tokens == 0,
                    label + " prefill returned a prefix hit of " + std::to_string(stats.prefix_hit_tokens));
            token(first, expected, label);
        }
        // Query the just-prefilled row on both engines, including the stream used for greedy decode.
        compare(greedy_.get(), session, expected, label + " greedy session");
        compare(logits_.get(), session, expected, label + " logits session");
    }

    void decode(uint64_t session, const ExpectedStep& expected, const std::string& label) {
        int32_t next = -1;
        be_session_step_out_v2_t stats{};
        const int32_t rc = be_engine_v2_decode_next(greedy_.get(), session, expected.input,
            0.0f, 1.0f, 0, 0, &next, 1, &stats);
        status(rc, stats, expected, label + " greedy decode");
        token(next, expected, label);
        // Both ABI calls consume a token. Mirror both sessions on the logits engine so that
        // evaluating this input gets the same context without advancing the greedy session twice.
        compare(logits_.get(), session, expected, label);
    }

    double worst_error() const { return worst_error_; }

private:
    static void status(int32_t rc, const be_session_step_out_v2_t& stats,
                       const ExpectedStep& expected, const std::string& label) {
        require(rc == BE_OK && stats.status_code == BE_OK,
                label + " failed (status " + std::to_string(rc) + ")");
        require(stats.total_tokens_in_ctx == expected.tokens_in_ctx, label + " context length mismatch");
    }

    static void token(int32_t actual, const ExpectedStep& expected, const std::string& label) {
        require(actual == expected.next, label + " greedy token " + std::to_string(actual) +
                                         ", expected " + std::to_string(expected.next));
    }

    void compare(be_engine_v2_t* engine, uint64_t session, const ExpectedStep& expected, const std::string& label) {
        std::array<float, vocab> logits;
        logits.fill(std::numeric_limits<float>::quiet_NaN());
        uint32_t count = 0;
        be_session_step_out_v2_t stats{};
        const int32_t rc = be_engine_v2_eval_logits(engine, session, expected.input, logits.data(),
            static_cast<uint32_t>(logits.size()), &count, &stats);
        status(rc, stats, expected, label + " eval_logits");
        require(count == vocab, label + " vocabulary size mismatch");
        double max_error = 0.0;
        int worst_token = 0;
        for (int i = 0; i < vocab; ++i) {
            require(std::isfinite(logits[i]), label + " non-finite logit at token " + std::to_string(i));
            const double error = std::abs(logits[i] - expected.logits[i]);
            if (error > max_error) {
                max_error = error;
                worst_token = i;
            }
        }
        require(max_error < logit_tol, label + " max logit error " + std::to_string(max_error) +
                                       " at token " + std::to_string(worst_token));
        worst_error_ = std::max(worst_error_, max_error);
    }

    Engine greedy_, logits_;
    double worst_error_ = 0.0;
};

void run(bool keep) {
    Weights weights;
    std::vector<ExpectedStep> a, c;
    bool found = false;
    for (uint32_t seed = fixture_seed; seed < fixture_seed + 512; ++seed) {
        try {
            weights = make_weights(seed);
            a = trace(weights, prompt1, 7);
            c = trace(weights, prompt2, 2);
            found = true;
            break;
        } catch (const std::exception&) {
        }
    }
    require(found, "could not find deterministic fixture seed with sufficient margins");
    const TempDir dir(keep);
    write_shards(weights, dir);
    require(be_engine_v2_abi_version() == BLOODENGINE_ABI_V2, "expected engine ABI v2");

    Parity test(dir);
    test.prefill(1, prompt1, a.front(), "A");
    for (size_t i = 1; i < a.size(); ++i)
        test.decode(1, a[i], "A position " + std::to_string(a[i].tokens_in_ctx - 1));

    // Re-prefill the same session directly to exercise the backend's recurrent-state reset.
    test.prefill(1, prompt1, a.front(), "B");
    test.prefill(2, prompt2, c.front(), "C session 2");
    test.decode(2, c[1], "C session 2 decode 1");
    test.decode(2, c[2], "C session 2 decode 2");
    test.decode(1, a[1], "C session 1 resume");

    std::printf("Qwen4Exp HIP parity passed, worst absolute logit error %.6g\n", test.worst_error());
}

}  // namespace

int main(int argc, char** argv) {
    const bool keep = argc == 2 && std::strcmp(argv[1], "--keep") == 0;
    if (argc != 1 && !keep) {
        std::fputs("usage: be_hip_qwen4_e2e_test [--keep]\n", stderr);
        return 2;
    }
    try {
        run(keep);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Qwen4Exp HIP parity failed: %s\n", error.what());
        return 1;
    }
    return 0;
}
