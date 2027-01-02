// Starts the NPU program through the phone's own libcdsprpc.so and calls it. Numbers and names are from inc/remote.h in Qualcomm's
// public FastRPC repository, https://github.com/qualcomm/fastrpc.
#pragma once
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <initializer_list>
#include <string>
#include <vector>

class NpuSession {
public:
    struct Buffer {
        void *data;
        size_t bytes;
    };

    NpuSession() = default;
    NpuSession(const NpuSession &) = delete;
    NpuSession &operator=(const NpuSession &) = delete;
    ~NpuSession() {
        for (void *p : allocated_) free_(p);
        if (handle_) close_(handle_);
    }

    // `folder` holds libbe_hexagon_npu.so. Returns an empty string, or what went wrong.
    std::string open(const std::string &folder) {
        void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return "can't load libcdsprpc.so. In Termux, start with LD_LIBRARY_PATH=/vendor/lib64";
        int (*control)(uint32_t, void *, uint32_t) = nullptr;
        int (*open_handle)(const char *, uint64_t *) = nullptr;
        const bool found = load(lib, "remote_session_control", control) && load(lib, "remote_handle64_open", open_handle) &&
            load(lib, "remote_handle64_close", close_) && load(lib, "remote_handle64_invoke", invoke_) &&
            load(lib, "rpcmem_alloc", alloc_) && load(lib, "rpcmem_free", free_);
        if (!found) return "libcdsprpc.so lacks a function this needs";
        setenv("ADSP_LIBRARY_PATH", folder.c_str(), 1);
        struct { int domain, enable; } unsigned_programs = {3, 1}; // 3 is the compute NPU
        if (control(2, &unsigned_programs, sizeof unsigned_programs)) return "this phone doesn't run unsigned NPU programs";
        const int error = open_handle("file:///libbe_hexagon_npu.so?be_npu_invoke&_modver=1.0&_dom=cdsp", &handle_);
        if (!error) return "";
        handle_ = 0;
        char code[16];
        snprintf(code, sizeof code, "0x%x", (unsigned)error);
        return "the NPU didn't load libbe_hexagon_npu.so from " + folder + " (error " + code + ")";
    }

    // Memory that the NPU reads and writes without a copy.
    void *allocate(size_t bytes) {
        void *p = bytes && bytes <= INT32_MAX ? alloc_(25, 1, (int)bytes) : nullptr; // 25: system heap, 1: cached
        if (p) allocated_.push_back(p);
        return p;
    }

    int call(uint32_t number, std::initializer_list<Buffer> inputs, std::initializer_list<Buffer> outputs) {
        std::vector<Buffer> all(inputs);
        all.insert(all.end(), outputs);
        return invoke_(handle_, number << 24 | (uint32_t)inputs.size() << 16 | (uint32_t)outputs.size() << 8, all.data());
    }

private:
    template <class F> static bool load(void *lib, const char *name, F &f) { return (f = (F)dlsym(lib, name)) != nullptr; }

    uint64_t handle_ = 0;
    std::vector<void *> allocated_;
    int (*close_)(uint64_t) = nullptr;
    int (*invoke_)(uint64_t, uint32_t, Buffer *) = nullptr;
    void *(*alloc_)(int, uint32_t, int) = nullptr;
    void (*free_)(void *) = nullptr;
};
