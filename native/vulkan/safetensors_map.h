/* safetensors_map.h — read-only view of one or many Safetensors shards, memory-mapped. MIT License. */
#ifndef BLOODENGINE_VULKAN_SAFETENSORS_MAP_H
#define BLOODENGINE_VULKAN_SAFETENSORS_MAP_H

#include "json_min.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <filesystem>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bloodengine::vulkan {

#if defined(_WIN32)
/* The ABI carries UTF-8 paths; Windows opens files by UTF-16. */
inline std::wstring utf8_path(const std::string& path) {
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
    std::wstring w(n > 0 ? static_cast<size_t>(n) : 0, L'\0');
    if (n > 0) ::MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), &w[0], n);
    return w;
}
#endif

inline bool read_text_file(const std::string& path, std::string& out) {
#if defined(_WIN32)
    std::ifstream f(std::filesystem::path(utf8_path(path)), std::ios::binary);
#else
    std::ifstream f(path, std::ios::binary);
#endif
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !f.bad();
}

class FileView {
public:
    explicit FileView(const std::string& path) {
#if defined(_WIN32)
        /* Map the file: a shard can be over 4 GiB and must not be copied into RAM first. */
        const HANDLE f = ::CreateFileW(utf8_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
        LARGE_INTEGER sz{};
        if (!::GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) { ::CloseHandle(f); throw std::runtime_error("empty file " + path); }
        const HANDLE m = ::CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        ::CloseHandle(f);
        if (!m) throw std::runtime_error("cannot map " + path);
        void* p = ::MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!p) { ::CloseHandle(m); throw std::runtime_error("cannot map " + path); }
        map_ = m;
        size_ = static_cast<size_t>(sz.QuadPart);
        data_ = static_cast<const uint8_t*>(p);
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); throw std::runtime_error("empty file " + path); }
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        data_ = static_cast<const uint8_t*>(p);
#endif
    }
    ~FileView() {
#if defined(_WIN32)
        if (data_) ::UnmapViewOfFile(data_);
        if (map_) ::CloseHandle(map_);
#else
        if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
#endif
    }
    FileView(const FileView&) = delete;
    FileView& operator=(const FileView&) = delete;
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    HANDLE map_ = nullptr; /* the file mapping behind data_ */
#endif
};

struct Tensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;
    bool used = false;
};

inline uint64_t dtype_bytes(const std::string& d) {
    if (d == "F64" || d == "I64" || d == "U64") return 8;
    if (d == "F32" || d == "I32" || d == "U32") return 4;
    if (d == "F16" || d == "BF16" || d == "I16" || d == "U16") return 2;
    if (d == "I8" || d == "U8" || d == "BOOL" || d == "F8_E4M3" || d == "F8_E5M2" || d == "F8_E8M0") return 1;
    return 0; /* a type we don't know: only an error if the model needs the tensor */
}

/* Both mapped weight containers expose the same logical tensor names and shapes. */
class TensorModel {
public:
    virtual ~TensorModel() = default;
    Tensor* find(const std::string& name) {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const std::map<std::string, Tensor>& all() const { return tensors_; }

protected:
    std::vector<std::unique_ptr<FileView>> files_;
    std::map<std::string, Tensor> tensors_;
};

class SafetensorsModel : public TensorModel {
public:
    explicit SafetensorsModel(const std::string& dir) {
        std::string index;
        std::set<std::string> names;
        if (read_text_file(dir + "/model.safetensors.index.json", index)) {
            const Json j = JsonParser::parse(index.data(), index.size());
            const Json* map = j.get("weight_map");
            if (!map || map->kind != Json::Object || map->obj.empty()) throw std::runtime_error("model.safetensors.index.json has no weight_map");
            for (const auto& kv : map->obj) {
                if (kv.second.kind != Json::String || kv.second.str.find('/') != std::string::npos || kv.second.str.find('\\') != std::string::npos) {
                    throw std::runtime_error("bad shard name in model.safetensors.index.json");
                }
                names.insert(kv.second.str);
            }
            for (const auto& n : names) add_file(dir + "/" + n);
            for (const auto& kv : map->obj) {
                if (!tensors_.count(kv.first)) throw std::runtime_error("the index lists " + kv.first + " but no shard holds it");
            }
        } else {
            add_file(dir + "/model.safetensors");
        }
    }

private:
    void add_file(const std::string& path) {
        files_.push_back(std::make_unique<FileView>(path));
        const FileView& f = *files_.back();
        uint64_t hlen = 0;
        if (f.size() < 8) throw std::runtime_error("not a Safetensors file: " + path);
        std::memcpy(&hlen, f.data(), 8);
        if (hlen > f.size() - 8) throw std::runtime_error("damaged header in " + path);
        const uint64_t base = 8 + hlen;
        const uint64_t room = f.size() - base;
        const Json hdr = JsonParser::parse(reinterpret_cast<const char*>(f.data()) + 8, static_cast<size_t>(hlen));
        if (hdr.kind != Json::Object) throw std::runtime_error("damaged header in " + path);
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const Json* dt = kv.second.get("dtype");
            const Json* sh = kv.second.get("shape");
            const Json* off = kv.second.get("data_offsets");
            if (!dt || dt->kind != Json::String || !sh || sh->kind != Json::Array || !off || off->kind != Json::Array || off->arr.size() != 2) {
                throw std::runtime_error("damaged entry for " + kv.first);
            }
            const uint64_t a = off->arr[0].as_u64("data_offsets"), b = off->arr[1].as_u64("data_offsets");
            if (a > b || b > room) throw std::runtime_error(kv.first + " points outside its file");
            Tensor t;
            t.dtype = dt->str;
            const uint64_t item = dtype_bytes(t.dtype);
            uint64_t n = item;
            for (const auto& d : sh->arr) {
                const uint64_t v = d.as_u64("shape");
                if (v != 0 && n > UINT64_MAX / v) throw std::runtime_error(kv.first + " has an impossible shape");
                n *= v;
                t.shape.push_back(v);
            }
            if (item != 0 && n != b - a) throw std::runtime_error(kv.first + ": shape and size don't match");
            t.data = f.data() + base + a;
            t.bytes = b - a;
            if (!tensors_.emplace(kv.first, std::move(t)).second) throw std::runtime_error(kv.first + " appears in two files");
        }
    }
};

} // namespace bloodengine::vulkan

#endif
