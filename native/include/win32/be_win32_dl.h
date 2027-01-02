/*
 * be_win32_dl.h — `dlopen` and friends for the package bridges on Windows.
 *
 * Kept apart from be_win32_posix.h because the bridges are built by Blood with Clang and need only
 * these few calls, without a second source file to link.
 *
 * Licensed under the MIT License.
 */
#ifndef BE_WIN32_DL_H
#define BE_WIN32_DL_H

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <errno.h>
#include <psapi.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <wchar.h>

#define RTLD_LAZY  1
#define RTLD_LOCAL 0

/* Loads `full`, and looks for its own DLLs in the CUDA Toolkit too. The Toolkit's installer sets CUDA_PATH. */
static inline HMODULE be_win32_load_with_cuda(const wchar_t *full) {
    static const wchar_t *const sub[2] = { L"\\bin\\x64", L"\\bin" }; /* CUDA 13, older ones */
    DLL_DIRECTORY_COOKIE added[2] = { NULL, NULL };
    wchar_t dir[4096];
    const DWORD n = GetEnvironmentVariableW(L"CUDA_PATH", dir, 4080);
    if (n == 0 || n >= 4080) return NULL;
    for (int i = 0; i < 2; i++) {
        wcscpy(dir + n, sub[i]);
        added[i] = AddDllDirectory(dir); /* refuses relative and missing folders */
    }
    HMODULE m = LoadLibraryExW(full, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    for (int i = 0; i < 2; i++) if (added[i]) RemoveDllDirectory(added[i]);
    return m;
}

/*
 * A name with a folder in it loads that file, and looks for its own DLLs beside it, then in the CUDA Toolkit. A bare
 * name is looked for beside the program and in System32. The current folder and PATH are never searched.
 */
static inline void *dlopen(const char *path, int flags) {
    (void)flags;
    wchar_t w[4096], full[4096];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, 4096) &&
        !MultiByteToWideChar(CP_ACP, 0, path, -1, w, 4096)) {
        return NULL;
    }
    if (!strpbrk(path, "/\\")) return (void *)LoadLibraryExW(w, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    const DWORD n = GetFullPathNameW(w, 4096, full, NULL);
    if (n == 0 || n >= 4096) return NULL;
    HMODULE m = LoadLibraryExW(full, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    /* The engine needs cublasLt64_*.dll, which usually is only in the CUDA Toolkit. */
    if (!m && GetLastError() == ERROR_MOD_NOT_FOUND) m = be_win32_load_with_cuda(full);
    return (void *)m;
}

static inline void *dlsym(void *lib, const char *name) {
    return (void *)GetProcAddress((HMODULE)lib, name);
}

static inline int dlclose(void *lib) { return FreeLibrary((HMODULE)lib) ? 0 : -1; }

/* New folders inherit their parent's access rules, so `mode` has no use here. */
static inline int be_win32_mkdir(const char *path, int mode) {
    (void)mode;
    wchar_t w[4096];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, 4096)) { errno = EINVAL; return -1; }
    if (CreateDirectoryW(w, NULL)) return 0;
    const DWORD a = GetFileAttributesW(w); /* a drive such as "C:" exists, but fails with "access denied" */
    errno = (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY)) ? EEXIST : EACCES;
    return -1;
}

/* The full path of the running program in UTF-8 with forward slashes. Returns its length, or 0. */
static inline int be_win32_exe_path(char *out, size_t cap) {
    wchar_t w[4096];
    const DWORD n = GetModuleFileNameW(NULL, w, 4096);
    if (n == 0 || n >= 4096) return 0;
    const int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL);
    for (char *p = out; len > 0 && *p; p++) if (*p == '\\') *p = '/';
    return len > 0 ? len - 1 : 0;
}

#define CLOCK_MONOTONIC 1
static inline int clock_gettime(int clock, struct timespec *ts) {
    (void)clock;
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    ts->tv_sec = (time_t)(now.QuadPart / freq.QuadPart);
    ts->tv_nsec = (long)((now.QuadPart % freq.QuadPart) * 1000000000 / freq.QuadPart);
    return 0;
}

/* The bridges need only plain mutexes. */
typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
static inline int pthread_mutex_init(pthread_mutex_t *m, const void *attr) { (void)attr; InitializeSRWLock(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t *m) { AcquireSRWLockExclusive(m); return 0; }
static inline int pthread_mutex_unlock(pthread_mutex_t *m) { ReleaseSRWLockExclusive(m); return 0; }

static inline uint64_t be_win32_process_rss_bytes(void) {
    PROCESS_MEMORY_COUNTERS c;
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c)) ? (uint64_t)c.WorkingSetSize : 0;
}

static inline uint64_t be_win32_host_ram_bytes(void) {
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (uint64_t)m.ullTotalPhys : 0;
}

#endif /* BE_WIN32_DL_H */
