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
static Bytes fixture(uint32_t alignment = 32, uint32_t file_type = 7, uint32_t width = 32, bool overlap = false, uint32_t ty = 8, const std::string& arch = "qwen3", int split_count=-1, int split_no=-1, int split_total=-1) {
    Bytes out;
    put(out, 0x46554747u, 4); put(out, 3, 4); put(out, overlap ? 2 : 1, 8); put(out, 12 + (split_count>=0) + (split_no>=0) + (split_total>=0), 8);
    str(out, "general.architecture"); put(out, 8, 4); str(out, arch);
    kv_int(out, "general.file_type", file_type); kv_int(out, "general.alignment", alignment);
    if (split_count>=0) { str(out,"split.count"); put(out,2,4); put(out,split_count,2); }
    if (split_no>=0) { str(out,"split.no"); put(out,2,4); put(out,split_no,2); }
    if (split_total>=0) { str(out,"split.tensors.count"); put(out,5,4); put(out,split_total,4); }
    kv_int(out, arch + ".embedding_length", 32); kv_int(out, arch + ".block_count", 1);
    kv_int(out, arch + ".attention.head_count", 1); kv_int(out, arch + ".attention.head_count_kv", 1);
    kv_int(out, arch + ".feed_forward_length", 64); kv_int(out, arch + ".context_length", 128);
    kv_real(out, arch + ".attention.layer_norm_rms_epsilon", 0.000001f); kv_real(out, arch + ".rope.freq_base", 10000.0f);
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
        for (uint32_t g = 0; g < width / 32; ++g) {
            put(out, 0x3800, 2);
            for (uint32_t i = 0; i < 32; ++i) out.push_back(static_cast<uint8_t>(i - 16));
        }
    } else {
        out.resize(out.size() + (ty == 6 ? width / 32 * 22 : width / 256 * (ty == 12 ? 144 : ty == 13 ? 176 : 210)), 0);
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

    write(fixture(32,7,32,false,8,"qwen3",0,0,1));
    { GgufDenseModel file(path); require(file.find("model.embed_tokens.weight")!=nullptr,"complete merged GGUF refused"); }
    require(rejects(fixture(32,7,32,false,8,"qwen3",0,0,2)), "mismatched merged tensor count accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen3",0,1,1)), "nonzero merged shard index accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen3",0,-1,1)), "missing merged shard index accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen3",0,0,-1)), "missing merged tensor count accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen3",2,0,1)), "genuine multi-file shard accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen3",1,1,1)), "nonzero single shard index accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen3",1,0,2)), "partial single shard accepted");
    write(fixture(32,7,32,false,8,"qwen3",1,0,1));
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
    const Bytes q6_only = fixture(32, 18, 256, false, 14);
    write(q6_only);
    {
        GgufDenseModel file(path);
        const Tensor* t = file.find("model.embed_tokens.weight");
        require(t && t->dtype == "Q6_K" && t->bytes == 210, "Q6_K-only file type");
        require(std::string(file.label()) == "GGUF Q6_K (affine repack)", "Q6_K label");
    }
    require(rejects(fixture(32, 18, 255, false, 14)), "partial Q6_K superblock accepted");
    require(rejects(fixture(32, 18, 256, false, 12)), "Q4_K tensor accepted in Q6_K-only file");
    require(rejects(fixture(32, 18, 256, false, 8)), "Q8_0 tensor accepted in Q6_K-only file");
    require(rejects(fixture(32, 18, 256, true, 14)), "overlapping Q6_K tensors accepted");
    Bytes q6_truncated = q6_only; q6_truncated.pop_back();
    require(rejects(q6_truncated), "truncated Q6_K-only payload accepted");
    for (const uint32_t ty : {13u,14u}) {
        const Bytes q5 = fixture(32, 17, 256, false, ty);
        write(q5);
        {
            GgufDenseModel file(path);
            const Tensor* t = file.find("model.embed_tokens.weight");
            require(t && t->dtype == (ty == 13 ? "Q5_K" : "Q6_K") &&
                    t->bytes == (ty == 13 ? 176u : 210u), "Q5_K_M tensor type/length");
            require(std::string(file.label()) == "GGUF Q5_K_M (affine repack)", "Q5_K_M label");
        }
        require(rejects(fixture(32, 17, 255, false, ty)), "partial Q5_K_M superblock accepted");
        require(rejects(fixture(32, 17, 256, true, ty)), "overlapping Q5_K_M tensor accepted");
        Bytes cut5 = q5; cut5.pop_back();
        require(rejects(cut5), "truncated Q5_K_M tensor accepted");
    }
    require(rejects(fixture(32, 15, 256, false, 13)), "Q5_K accepted in Q4_K_M file");
    require(rejects(fixture(32, 17, 256, false, 12)), "Q4_K accepted in Q5_K_M file");
    require(rejects(fixture(32, 17, 256, false, 8)), "Q8_0 accepted in Q5_K_M file");
    const Bytes q50 = fixture(32, 8, 32, false, 6);
    write(q50);
    {
        GgufDenseModel file(path);
        const Tensor* t = file.find("model.embed_tokens.weight");
        require(t && t->dtype == "Q5_0" && t->bytes == 22, "Q5_0 file type/length");
        require(std::string(file.label()) == "GGUF Q5_0 (affine repack)", "Q5_0 label");
    }
    require(rejects(fixture(32, 8, 31, false, 6)), "incomplete Q5_0 block accepted");
    require(rejects(fixture(32, 7, 32, false, 6)), "Q5_0 accepted in Q8-only file");
    require(rejects(fixture(32, 15, 256, false, 6)), "Q5_0 accepted in Q4_K_M file");
    require(rejects(fixture(32, 8, 32, true, 6)), "overlapping Q5_0 blocks accepted");
    Bytes q50cut=q50; q50cut.pop_back(); require(rejects(q50cut), "truncated Q5_0 block");
    write(fixture(32,7,32,false,8,"qwen2"));
    {
        GgufDenseModel file(path);
        const Tensor* t=file.find("model.embed_tokens.weight");
        require(t && t->dtype=="Q8_0","Qwen2 Q8_0 accepted");
        const Json* model=file.config().get("model_type");
        require(model && model->str=="qwen2","Qwen2 architecture mapping");
    }
    for (const uint32_t ty : {12u,14u,6u,8u}) {
        const uint32_t width = ty == 6 || ty == 8 ? 896 : 256;
        const Bytes mixed = fixture(32,15,width,false,ty,"qwen2");
        write(mixed);
        {
            GgufDenseModel file(path);
            const Tensor* t=file.find("model.embed_tokens.weight");
            const uint64_t bytes = ty == 6 ? width / 32 * 22 : ty == 8 ? width / 32 * 34 : ty == 12 ? 144 : 210;
            const char* dtype = ty == 6 ? "Q5_0" : ty == 8 ? "Q8_0" : ty == 12 ? "Q4_K" : "Q6_K";
            require(t && t->dtype == dtype && t->bytes == bytes, "Qwen2 Q4_K_M weight type");
            require(file.config().get("model_type")->str=="qwen2","Qwen2 mixed K model metadata");
        }
        require(rejects(fixture(32,15,width-1,false,ty,"qwen2")), "partial Qwen2 mixed block accepted");
        require(rejects(fixture(32,15,width,true,ty,"qwen2")), "overlapping Qwen2 mixed tensor accepted");
        Bytes truncated=mixed; truncated.pop_back();
        require(rejects(truncated), "truncated Qwen2 mixed tensor accepted");
    }
    require(rejects(fixture(32,15,256,false,6,"qwen2")), "Q5_0 permitted in Qwen2 aligned K row");
    require(rejects(fixture(32,15,256,false,8,"qwen2")), "Q8_0 permitted in Qwen2 aligned K row");
    require(rejects(fixture(32,15,896,false,6,"qwen3")), "Qwen2 fallback leaked to Qwen3");
    require(rejects(fixture(32,15,896,false,8,"qwen3")), "Qwen2 fallback leaked to Qwen3");
    require(rejects(fixture(32,17,256,false,13,"qwen2")), "unvalidated Qwen2 Q5_K_M accepted");
    require(rejects(fixture(32,7,32,false,8,"qwen2moe")), "unknown Qwen2 MoE accepted");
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
    // Two distinct superblocks exercise every code and scale/min bit field, including packed word boundaries.
    uint8_t q5[352] = {}, packed5[320]; float s5[16], b5[16];
    for (uint32_t block = 0; block < 2; ++block) {
        uint8_t* raw = q5 + block*176;
        raw[1] = 0x38; raw[3] = 0x34;  // exact 0.5, 0.25
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t sc=(g*9+block*17)&63u, mn=(g*13+block*23)&63u;
            if (g<4) { raw[4+g] |= sc; raw[8+g] |= mn; }
            else { raw[4+g-4] |= (sc>>4)<<6; raw[4+g] |= (mn>>4)<<6; raw[8+g] = (sc&15u)|((mn&15u)<<4); }
            for (uint32_t j=0; j<32; ++j) {
                const uint32_t q=(j*7+g*3+block*13)&31u;
                raw[48+(g/2)*32+j] |= (q&15u)<<((g&1u)*4);
                raw[16+j] |= (q>>4)<<g;
            }
        }
    }
    repack_q5k_row(q5,512,packed5,s5,b5);
    bool q5_exact = true;
    for (uint32_t i=0; i<512; ++i) {
        const uint32_t block=i/256,g=(i%256)/32,j=i%32,bit=i*5;
        const uint32_t byte=bit/8,shift=bit&7u;
        uint32_t code=packed5[byte]>>shift;
        if (shift>3) code|=uint32_t(packed5[byte+1])<<(8-shift);
        code&=31u;
        const uint32_t expected=(j*7+g*3+block*13)&31u, sc=(g*9+block*17)&63u, mn=(g*13+block*23)&63u;
        q5_exact &= code==expected && s5[i/32]*code+b5[i/32] == 0.5f*sc*expected-0.25f*mn;
    }
    require(q5_exact, "Q5_K all codes, scale/min, multi-block affine conversion");
    q5[1]=0x7c;
    bool nonfinite5=false;
    try { repack_q5k_row(q5,512,packed5,s5,b5); } catch (const std::invalid_argument&) { nonfinite5=true; }
    require(nonfinite5,"Q5_K nonfinite scale accepted");
    // The official Qwen Q5_0 file has a Q6_K token embedding.
    write(fixture(32,8,256,false,14));
    {
        GgufDenseModel file(path);
        require(file.find("model.embed_tokens.weight")->dtype=="Q6_K","Q5_0 mixed Q6_K embedding");
    }
    require(rejects(fixture(32,8,255,false,14)), "incomplete mixed Q6_K block");
    require(rejects(fixture(32,8,256,false,12)), "Q4_K accepted in Q5_0 file");
    require(rejects(fixture(32,8,32,false,8)), "Q8_0 accepted in Q5_0 file");
    uint8_t raw50[44]={}, packed50[40]; float s50[2], b50[2];
    for (uint32_t block=0; block<2; ++block) {
        uint8_t* r=raw50+block*22;
        r[1]=block==0?0x38:0xb8; // positive and negative exact half scales.
        for (uint32_t j=0;j<32;++j) {
            uint32_t q=(j*7+block*13)&31u;
            r[2+j/8] |= (q>>4)<<(j&7u);
            r[6+j%16] |= (q&15u)<<((j/16)*4);
        }
    }
    repack_q50_row(raw50,64,packed50,s50,b50);
    bool exact50=true;
    for(uint32_t i=0;i<64;++i) {
        uint32_t bit=i*5, shift=bit&7, code=packed50[bit/8]>>shift;
        if (shift>3) code|=uint32_t(packed50[bit/8+1])<<(8-shift);
        code&=31u;
        const uint32_t expected=((i%32)*7+(i/32)*13)&31u;
        const float d=i<32?0.5f:-0.5f;
        exact50 &= code==expected && s50[i/32]*code+b50[i/32] == d*(int(expected)-16);
    }
    require(exact50,"Q5_0 high bits, signed scales and cross-byte packed codes");
    raw50[1]=0x7c;
    bool bad50=false;
    try { repack_q50_row(raw50,64,packed50,s50,b50); } catch(const std::invalid_argument&) { bad50=true; }
    require(bad50,"Q5_0 nonfinite scale accepted");
    std::cout << passed << " GGUF parser and repacking checks passed\n";
}
