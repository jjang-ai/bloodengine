/*
 * exe_dir.c — the folder the running program sits in, for finding the files that come with it.
 *
 * Licensed under the MIT License.
 */
#if defined(__linux__)
#define _GNU_SOURCE
#endif
#include "metal_bridge.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include "../../../native/include/win32/be_win32_dl.h"
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

/* Writes the folder in UTF-8, without a zero at the end. Returns its length, or 0 when it isn't known. */
uint32_t be_metal_exe_dir(uint8_t *out_buf, size_t out_cap) {
    char path[4096];
#if defined(_WIN32)
    if (be_win32_exe_path(path, sizeof(path)) <= 0) return 0u;
#elif defined(__APPLE__)
    char raw[PATH_MAX], real[PATH_MAX];
    uint32_t size = (uint32_t)sizeof(raw);
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, real) || strlen(real) >= sizeof(path)) return 0u;
    memcpy(path, real, strlen(real) + 1u);
#else
    const ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1u);
    if (n <= 0 || (size_t)n >= sizeof(path) - 1u) return 0u;
    path[n] = '\0';
#endif
    const char *slash = strrchr(path, '/');
    if (!slash || !out_buf) return 0u;
    const size_t len = slash == path ? 1u : (size_t)(slash - path);
    if (len > out_cap) return 0u;
    memcpy(out_buf, path, len);
    return (uint32_t)len;
}
