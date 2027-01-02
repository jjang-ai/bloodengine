#import "be_safetensors.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>

namespace be {

static const JsonVal kNullVal{};

const JsonVal& JsonVal::get(const std::string& k) const {
    if (type != J_OBJ) return kNullVal;
    auto it = obj.find(k);
    return it == obj.end() ? kNullVal : it->second;
}

namespace {

struct JsonParser {
    const char* p;
    const char* end;
    std::string err;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool parse_str(std::string& out) {
        if (p >= end || *p != '"') { err = "expected '\"'"; return false; }
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) { err = "unterminated escape"; return false; }
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 4) { err = "short \\u escape"; return false; }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = p[i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                            else { err = "bad hex"; return false; }
                        }
                        p += 4;
                        if (cp < 0x80) {
                            out.push_back((char)cp);
                        } else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) { err = "unexpected EOF"; return false; }
        char c = *p;
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_str(out.s);
        }
        if (c == '{') {
            ++p;
            out.type = JsonVal::J_OBJ;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') { err = "expected ':'"; return false; }
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                err = "expected ',' or '}'";
                return false;
            }
            err = "unterminated object";
            return false;
        }
        if (c == '[') {
            ++p;
            out.type = JsonVal::J_ARR;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                err = "expected ',' or ']'";
                return false;
            }
            err = "unterminated array";
            return false;
        }
        if (c == 't' && end - p >= 4 && memcmp(p, "true", 4) == 0) {
            p += 4; out.type = JsonVal::J_BOOL; out.b = true; return true;
        }
        if (c == 'f' && end - p >= 5 && memcmp(p, "false", 5) == 0) {
            p += 5; out.type = JsonVal::J_BOOL; out.b = false; return true;
        }
        if (c == 'n' && end - p >= 4 && memcmp(p, "null", 4) == 0) {
            p += 4; out.type = JsonVal::J_NULL; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p;
            bool has_dot_or_exp = false;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') { has_dot_or_exp = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
            if (p < end && (*p == 'e' || *p == 'E')) {
                has_dot_or_exp = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num_str(start, (size_t)(p - start));
            out.type = JsonVal::J_NUM;
            out.n = strtod(num_str.c_str(), nullptr);
            if (!has_dot_or_exp) {
                out.is_int = true;
                out.i = strtoll(num_str.c_str(), nullptr, 10);
            } else {
                out.is_int = false;
                out.i = (int64_t)out.n;
            }
            return true;
        }
        err = std::string("unexpected char '") + c + "'";
        return false;
    }
};

} // namespace

bool parse_json(const std::string& text, JsonVal& out, std::string& err) {
    JsonParser parser{text.data(), text.data() + text.size(), ""};
    if (!parser.parse_val(out)) {
        err = parser.err;
        return false;
    }
    return true;
}

bool load_json_file(const std::string& path, JsonVal& out, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path + ": " + strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        err = "fstat failed on " + path;
        ::close(fd);
        return false;
    }
    std::string buf((size_t)st.st_size, '\0');
    size_t got = 0;
    while (got < buf.size()) {
        ssize_t n = ::read(fd, &buf[got], buf.size() - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    ::close(fd);
    if (got != buf.size()) {
        err = "short read on " + path;
        return false;
    }
    return parse_json(buf, out, err);
}

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32: case DType::I32: case DType::U32: return 4;
        case DType::F16: case DType::BF16: case DType::I16: case DType::U16: return 2;
        case DType::U8:  case DType::I8: return 1;
        case DType::I64: return 8;
        default: return 0;
    }
}

DType parse_dtype(const std::string& s) {
    if (s == "F32")  return DType::F32;
    if (s == "F16")  return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "U8")   return DType::U8;
    if (s == "I8")   return DType::I8;
    if (s == "I16")  return DType::I16;
    if (s == "U16")  return DType::U16;
    if (s == "I32")  return DType::I32;
    if (s == "U32")  return DType::U32;
    if (s == "I64")  return DType::I64;
    return DType::UNKNOWN;
}

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:  return "F32";
        case DType::F16:  return "F16";
        case DType::BF16: return "BF16";
        case DType::U8:   return "U8";
        case DType::I8:   return "I8";
        case DType::I16:  return "I16";
        case DType::U16:  return "U16";
        case DType::I32:  return "I32";
        case DType::U32:  return "U32";
        case DType::I64:  return "I64";
        default:          return "UNKNOWN";
    }
}

SafetensorsRepo::~SafetensorsRepo() {
    for (auto& s : shards_) {
        if (s.mmap_ptr && s.mmap_ptr != MAP_FAILED) {
            ::munmap(s.mmap_ptr, (size_t)s.file_size);
        }
        if (s.fd >= 0) ::close(s.fd);
    }
}

bool SafetensorsRepo::index_shard(const std::string& path, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open shard " + path + ": " + strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        err = "fstat failed on " + path;
        ::close(fd);
        return false;
    }
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (128ULL << 20)) {
        err = "invalid safetensors header len in " + path;
        ::close(fd);
        return false;
    }
    std::string hdr_json((size_t)hdr_len, '\0');
    size_t got = 0;
    while (got < hdr_json.size()) {
        ssize_t n = ::pread(fd, &hdr_json[got], hdr_json.size() - got, (off_t)(8 + got));
        if (n <= 0) break;
        got += (size_t)n;
    }
    if (got != hdr_json.size()) {
        err = "short header read in " + path;
        ::close(fd);
        return false;
    }
    JsonVal root;
    if (!parse_json(hdr_json, root, err) || root.type != JsonVal::J_OBJ) {
        err = "invalid safetensors JSON in " + path + ": " + err;
        ::close(fd);
        return false;
    }
    int shard_idx = (int)shards_.size();
    ShardFile sf;
    sf.path = path;
    sf.fd = fd;
    sf.file_size = (uint64_t)st.st_size;
    sf.data_base = 8ULL + hdr_len;
    shards_.push_back(std::move(sf));

    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const JsonVal& meta = kv.second;
        if (meta.type != JsonVal::J_OBJ) continue;
        TensorInfo ti;
        ti.name = kv.first;
        ti.shard_path = path;
        ti.shard_idx = shard_idx;
        ti.dtype = parse_dtype(meta.get("dtype").as_str());
        const JsonVal& shp = meta.get("shape");
        if (shp.type == JsonVal::J_ARR) {
            for (const auto& d : shp.arr) ti.shape.push_back(d.as_i64());
        }
        const JsonVal& offs = meta.get("data_offsets");
        if (offs.type == JsonVal::J_ARR && offs.arr.size() == 2) {
            uint64_t b0 = (uint64_t)offs.arr[0].as_i64();
            uint64_t b1 = (uint64_t)offs.arr[1].as_i64();
            ti.file_offset = shards_[shard_idx].data_base + b0;
            ti.nbytes = b1 - b0;
        }
        tensors_.emplace(ti.name, std::move(ti));
    }
    return true;
}

bool SafetensorsRepo::open_single_file(const std::string& file_path, std::string& err) {
    return index_shard(file_path, err);
}

bool SafetensorsRepo::open(const std::string& model_dir, std::string& err, bool include_subdir_dspark) {
    std::vector<std::string> shard_paths;
    std::string idx_path = model_dir + "/model.safetensors.index.json";
    struct stat st{};
    if (stat(idx_path.c_str(), &st) == 0) {
        JsonVal idx_json;
        if (!load_json_file(idx_path, idx_json, err)) return false;
        const JsonVal& wm = idx_json.get("weight_map");
        if (wm.type != JsonVal::J_OBJ) {
            err = "model.safetensors.index.json missing weight_map";
            return false;
        }
        std::unordered_map<std::string, bool> seen;
        for (const auto& kv : wm.obj) {
            const std::string& rel = kv.second.as_str();
            if (!rel.empty() && !seen[rel]) {
                seen[rel] = true;
                shard_paths.push_back(model_dir + "/" + rel);
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
    } else {
        DIR* dir = ::opendir(model_dir.c_str());
        if (!dir) { err = "cannot open dir " + model_dir; return false; }
        struct dirent* ent;
        while ((ent = ::readdir(dir)) != nullptr) {
            std::string name(ent->d_name);
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                shard_paths.push_back(model_dir + "/" + name);
            }
        }
        ::closedir(dir);
        std::sort(shard_paths.begin(), shard_paths.end());
    }
    if (shard_paths.empty()) {
        err = "no safetensors shards found in " + model_dir;
        return false;
    }
    for (const auto& sp : shard_paths) {
        if (!index_shard(sp, err)) return false;
    }
    if (include_subdir_dspark) {
        std::string ds = model_dir + "/dspark/dspark.safetensors";
        if (stat(ds.c_str(), &st) == 0) {
            if (!index_shard(ds, err)) return false;
        }
    }
    return true;
}

bool SafetensorsRepo::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorInfo* SafetensorsRepo::find(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    it->second.consumed = true;
    return &it->second;
}

bool SafetensorsRepo::read_tensor_bytes(const TensorInfo& ti, void* dst, uint64_t offset, uint64_t len,
                                        bool nocache, std::string& err) const {
    if (ti.shard_idx < 0 || ti.shard_idx >= (int)shards_.size()) {
        err = "invalid shard_idx for " + ti.name;
        return false;
    }
    if (offset + len > ti.nbytes) {
        err = "out-of-bounds read on " + ti.name;
        return false;
    }
    int fd = shards_[ti.shard_idx].fd;
    int own_fd = -1;
    if (nocache) {
        // Open separate fd with F_NOCACHE so we don't mutate shared fd flags across threads
        own_fd = ::open(shards_[ti.shard_idx].path.c_str(), O_RDONLY);
        if (own_fd >= 0) {
            ::fcntl(own_fd, F_NOCACHE, 1);
            ::fcntl(own_fd, F_RDAHEAD, 0);
            fd = own_fd;
        }
    }
    uint8_t* out = (uint8_t*)dst;
    uint64_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, out + done, (size_t)(len - done), (off_t)(ti.file_offset + offset + done));
        if (n <= 0) {
            err = "pread failed on " + ti.name + ": " + strerror(errno);
            if (own_fd >= 0) ::close(own_fd);
            return false;
        }
        done += (uint64_t)n;
    }
    if (own_fd >= 0) ::close(own_fd);
    return true;
}

const void* SafetensorsRepo::get_tensor_mmap_ptr(const TensorInfo& ti, std::string& err) {
    if (ti.shard_idx < 0 || ti.shard_idx >= (int)shards_.size()) {
        err = "invalid shard_idx";
        return nullptr;
    }
    ShardFile& sf = shards_[ti.shard_idx];
    if (!sf.mmap_ptr) {
        void* p = ::mmap(nullptr, (size_t)sf.file_size, PROT_READ, MAP_SHARED, sf.fd, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed on " + sf.path + ": " + strerror(errno);
            return nullptr;
        }
        sf.mmap_ptr = p;
    }
    return (const uint8_t*)sf.mmap_ptr + ti.file_offset;
}

std::vector<std::string> SafetensorsRepo::unconsumed_tensors(const std::vector<std::string>& allowed_prefixes) const {
    std::vector<std::string> missing;
    for (const auto& kv : tensors_) {
        if (kv.second.consumed) continue;
        bool ignored = false;
        for (const auto& pref : allowed_prefixes) {
            if (kv.first.rfind(pref, 0) == 0) { ignored = true; break; }
        }
        if (!ignored) missing.push_back(kv.first);
    }
    std::sort(missing.begin(), missing.end());
    return missing;
}

} // namespace be
