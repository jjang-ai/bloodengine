/* CPU-only bounds and exact GGUF repacking regression. MIT License. */
#include "gguf_dense_model.h"
#include <iostream>

using namespace bloodengine::vulkan;
using Bytes = std::vector<uint8_t>;

static void put(Bytes& out, uint64_t val, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) out.push_back(static_cast<uint8_t>(val >> (8 * i)));
}
static void str(Bytes& out, const std::string& v) {
    put(out, v.size(), 8);
    out.insert(out.end(), v.begin(), v.end());
}
static void kv_int(Bytes& out, const std::string& k, uint32_t v) {
    str(out, k); put(out, 4, 4); put(out, v, 4);
}
static void kv_real(Bytes& out, const std::string& k, float v) {
    str(out, k); put(out, 6, 4); uint32_t raw; std::memcpy(&raw, &v, 4); put(out, raw, 4);
}
static Bytes fixture(uint32_t alignment = 32, uint32_t file_type = 7, uint32_t width = 32, bool overlap = false, uint32_t ty = 8, int split_count=-1, int split_no=-1, int split_total=-1) {
    Bytes out;
    put(out, 0x46554747u, 4); put(out, 3, 4); put(out, overlap ? 2 : 1, 8); put(out, 12 + (split_count>=0) + (split_no>=0) + (split_total>=0), 8);
    str(out, "general.architecture"); put(out, 8, 4); str(out, "qwen3");
    kv_int(out, "general.file_type", file_type); kv_int(out, "general.alignment", alignment);
    if (split_count>=0) { str(out,"split.count"); put(out,2,4); put(out,split_count,2); }
    if (split_no>=0) { str(out,"split.no"); put(out,2,4); put(out,split_no,2); }
    if (split_total>=0) { str(out,"split.tensors.count"); put(out,5,4); put(out,split_total,4); }
    kv_int(out, "qwen3.embedding_length", 32); kv_int(out, "qwen3.block_count", 1);
    kv_int(out, "qwen3.attention.head_count", 1); kv_int(out, "qwen3.attention.head_count_kv", 1);
    kv_int(out, "qwen3.feed_forward_length", 64); kv_int(out, "qwen3.context_length", 128);
    kv_real(out, "qwen3.attention.layer_norm_rms_epsilon", 0.000001f); kv_real(out, "qwen3.rope.freq_base", 10000.0f);
    // Skip a real-shaped tokenizer string array without allocating its values.
    str(out, "tokenizer.ggml.tokens"); put(out, 9, 4); put(out, 8, 4); put(out, 2, 8); str(out, "a"); str(out, "b");
    str(out, "token_embd.weight"); put(out, 2, 4); put(out, width, 8); put(out, 1, 8);
    put(out, ty, 4); put(out, 0, 8);
    if (overlap) {
        str(out, "output.weight"); put(out, 2, 4); put(out, width, 8); put(out, 1, 8);
        put(out, ty, 4); put(out, 0, 8);
    }
    while (out.size() % 32) out.push_back(0);
    if (ty == 8) {
        put(out, 0x3800, 2);
        for (uint32_t i = 0; i < 32; ++i) out.push_back(static_cast<uint8_t>(i - 16));
    } else {
        out.resize(out.size() + (ty == 12 ? 144 : 210), 0);
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string path = argv[1];
    auto write = [&](const Bytes& data) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!f) throw std::runtime_error("cannot write temporary test fixture");
    };
    unsigned passed = 0;
    auto require = [&](bool ok, const char* name) {
        if (!ok) throw std::runtime_error(name);
        ++passed;
    };
    const Bytes good = fixture();
    write(good);
    {
        GgufDenseModel file(path);
        const Tensor* t = file.find("model.embed_tokens.weight");
        require(t && t->shape == std::vector<uint64_t>{1,32} && t->bytes == 34 && t->dtype == "Q8_0", "tensor shape/type");
        require(file.config().get("vocab_size")->as_u64("vocab") == 1 && file.config().get("head_dim")->as_u64("head") == 32, "metadata mapping");
        uint8_t q[32]; float s[1], b[1]; repack_q8_row(t->data,32,q,s,b);
        bool exact = true;
        for (int i = 0; i < 32; ++i) exact &= (s[0] * q[i] + b[0]) == 0.5f * (i - 16);
        require(exact, "Q8 signed affine conversion");
    }
    auto rejects = [&](const Bytes& data) {
        write(data);
        try { GgufDenseModel file(path); return false; }
        catch (const std::invalid_argument&) { return true; }
    };

    write(fixture(32,7,32,false,8,0,0,1));
    { GgufDenseModel file(path); require(file.find("model.embed_tokens.weight")!=nullptr,"complete merged GGUF refused"); }
    require(rejects(fixture(32,7,32,false,8,0,0,2)), "mismatched merged tensor count accepted");
    require(rejects(fixture(32,7,32,false,8,0,1,1)), "nonzero merged shard index accepted");
    require(rejects(fixture(32,7,32,false,8,0,-1,1)), "missing merged shard index accepted");
    require(rejects(fixture(32,7,32,false,8,0,0,-1)), "missing merged tensor count accepted");
    require(rejects(fixture(32,7,32,false,8,2,0,1)), "genuine multi-file shard accepted");
    require(rejects(fixture(32,7,32,false,8,1,1,1)), "nonzero single shard index accepted");
    require(rejects(fixture(32,7,32,false,8,1,0,2)), "partial single shard accepted");
    write(fixture(32,7,32,false,8,1,0,1));
    { GgufDenseModel file(path); require(file.find("model.embed_tokens.weight")!=nullptr,"explicit single GGUF refused"); }
    require(rejects(fixture(3)), "bad alignment accepted");
    require(rejects(fixture(32, 15)), "wrong file type accepted");
    require(rejects(fixture(32, 7, 31)), "bad block shape accepted");
    require(rejects(fixture(32, 7, 32, true)), "overlapping tensors accepted");
    Bytes cut = good; cut.pop_back(); require(rejects(cut), "truncated payload accepted");
    cut = good; cut.resize(24); require(rejects(cut), "truncated metadata accepted");
    Bytes blocks(8 * 34);
    for (uint32_t g = 0; g < 8; ++g) {
        blocks[g*34] = 0x00; blocks[g*34+1] = 0x38;
        for (uint32_t i = 0; i < 32; ++i) blocks[g*34+2+i] = static_cast<uint8_t>(g*32+i);
    }
    uint8_t codes[256]; float scales[8], biases[8];
    repack_q8_row(blocks.data(),256,codes,scales,biases);
    bool exact = true;
    for (int i = 0; i < 256; ++i) exact &= scales[i/32] * codes[i] + biases[i/32] == 0.5f * (i < 128 ? i : i - 256);
    require(exact, "all signed byte codes");
    blocks[0] = 1; blocks[1] = 0;
    repack_q8_row(blocks.data(),256,codes,scales,biases);
    require(scales[0] == std::ldexp(1.0f,-24) && biases[0] == -128.0f * scales[0], "half subnormal scale");
    blocks[0] = 0; blocks[1] = 0x7c;
    bool bad_scale = false;
    try { repack_q8_row(blocks.data(),256,codes,scales,biases); }
    catch (const std::invalid_argument&) { bad_scale = true; }
    require(bad_scale, "nonfinite scale accepted");
    for (const uint32_t ty : {12u,14u}) {
        const Bytes k = fixture(32, 15, 256, false, ty);
        write(k);
        {
            GgufDenseModel file(path);
            const Tensor* t = file.find("model.embed_tokens.weight");
            require(t && t->bytes == (ty == 12 ? 144u : 210u) &&
                    t->dtype == (ty == 12 ? "Q4_K" : "Q6_K"), "K tensor type and block length");
        }
        require(rejects(fixture(32, 15, 255, false, ty)), "partial superblock accepted");
        require(rejects(fixture(32, 7, 256, false, ty)), "K tensor accepted in Q8-only file");
        require(rejects(fixture(32, 15, 256, true, ty)), "overlapping K tensors accepted");
        Bytes truncated = k; truncated.pop_back();
        require(rejects(truncated), "truncated K block accepted");
    }
    uint8_t q4[144] = {}, q6[210] = {}, packed4[128], packed6[192];
    float ks[16], kb[16];
    q4[1] = 0x7c; q6[209] = 0x7c;
    bool bad4 = false, bad6 = false;
    try { repack_q4k_row(q4,256,packed4,ks,kb); } catch (const std::invalid_argument&) { bad4 = true; }
    try { repack_q6k_row(q6,256,packed6,ks,kb); } catch (const std::invalid_argument&) { bad6 = true; }
    require(bad4 && bad6, "nonfinite K coefficient accepted");
    q4[1] = 0x38; q4[3] = 0x34;
    q4[4] = 1; q4[8] = 2; q4[16] = 0x1f;
    repack_q4k_row(q4,256,packed4,ks,kb);
    require(ks[0] == 0.5f && kb[0] == -0.5f && (packed4[0]&15) == 15 && (packed4[16]&15) == 1, "Q4 nibble or minimum layout");
    q6[209] = 0x38; q6[192] = 0x80; q6[0] = 0x0f; q6[128] = 3;
    repack_q6k_row(q6,256,packed6,ks,kb);
    require(ks[0] == -64 && kb[0] == 2048 && (packed6[0]&63) == 63, "Q6 signed scale or high bits");
    std::cout << passed << " GGUF parser and repacking checks passed\n";
}
