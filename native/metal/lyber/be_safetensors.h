#ifndef BLOODENGINE_SAFETENSORS_H
#define BLOODENGINE_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace be {

// Minimal zero-dependency JSON DOM for HuggingFace config.json, jang_config.json,
// model.safetensors.index.json, and safetensors binary headers.
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double n = 0.0;
    int64_t i = 0;
    bool is_int = false;
    std::string s;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    bool has(const std::string& k) const { return type == J_OBJ && obj.count(k) > 0; }
    const JsonVal& get(const std::string& k) const;
    int64_t as_i64(int64_t def = 0) const { return type == J_NUM ? (is_int ? i : (int64_t)n) : def; }
    double  as_f64(double def = 0.0) const { return type == J_NUM ? n : def; }
    bool    as_bool(bool def = false) const { return type == J_BOOL ? b : def; }
    std::string as_str(const std::string& def = "") const { return type == J_STR ? s : def; }
};

bool parse_json(const std::string& text, JsonVal& out, std::string& err);
bool load_json_file(const std::string& path, JsonVal& out, std::string& err);

enum class DType : uint8_t {
    UNKNOWN = 0,
    F32     = 1,
    F16     = 2,
    BF16    = 3,
    U8      = 4,
    I8      = 5,
    I16     = 6,
    U16     = 7,
    I32     = 8,
    U32     = 9,
    I64     = 10,
};

size_t dtype_size(DType dt);
DType  parse_dtype(const std::string& s);
const char* dtype_name(DType dt);

struct TensorInfo {
    std::string name;
    std::string shard_path;
    int         shard_idx = -1;
    DType       dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t    file_offset = 0;  // Absolute byte offset inside shard file
    uint64_t    nbytes = 0;
    mutable bool consumed = false;

    int64_t numel() const {
        int64_t r = 1;
        for (int64_t d : shape) r *= d;
        return r;
    }
};

struct ShardFile {
    std::string path;
    int         fd = -1;
    uint64_t    file_size = 0;
    void*       mmap_ptr = nullptr;
    uint64_t    data_base = 0; // 8 + header_len
};

class SafetensorsRepo {
public:
    SafetensorsRepo() = default;
    ~SafetensorsRepo();

    SafetensorsRepo(const SafetensorsRepo&) = delete;
    SafetensorsRepo& operator=(const SafetensorsRepo&) = delete;

    // Index all safetensors files in model_dir (via index.json if present, else direct scan).
    // Uses metadata-only header reads so weight payloads stay cold until accessed!
    bool open(const std::string& model_dir, std::string& err, bool include_subdir_dspark = false);
    // Open a single standalone safetensors file (e.g. dspark/dspark.safetensors or engram shard)
    bool open_single_file(const std::string& file_path, std::string& err);

    bool has(const std::string& name) const;
    const TensorInfo* find(const std::string& name) const;

    // Read raw tensor bytes via pread (with optional F_NOCACHE) — never warms unwanted caches!
    bool read_tensor_bytes(const TensorInfo& ti, void* dst, uint64_t offset, uint64_t len,
                           bool nocache, std::string& err) const;

    // Memory-map shard on demand (read-only MAP_SHARED) for zero-copy Metal newBufferWithBytesNoCopy
    const void* get_tensor_mmap_ptr(const TensorInfo& ti, std::string& err);

    // Get raw fd for direct aligned pread (Engram / SSD expert offload)
    int shard_fd(int shard_idx) const { return (shard_idx >= 0 && shard_idx < (int)shards_.size()) ? shards_[shard_idx].fd : -1; }
    const std::string& shard_path(int shard_idx) const { return shards_[shard_idx].path; }
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

    // Strict consumption audit: list any unconsumed tensors (excluding optional ignored prefixes)
    std::vector<std::string> unconsumed_tensors(const std::vector<std::string>& allowed_prefixes = {}) const;

private:
    bool index_shard(const std::string& path, std::string& err);

    std::vector<ShardFile> shards_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace be

#endif // BLOODENGINE_SAFETENSORS_H
