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
#include <psapi.h>
#include <stdint.h>
#include <string.h>

#define RTLD_LAZY  1
#define RTLD_LOCAL 0

/*
 * A name with a folder in it loads that file, and looks for its own DLLs beside it first. A bare name is
 * looked for beside the program and in System32, never in the current folder.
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
    return (void *)LoadLibraryExW(full, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

static inline void *dlsym(void *lib, const char *name) {
    return (void *)GetProcAddress((HMODULE)lib, name);
}

static inline int dlclose(void *lib) { return FreeLibrary((HMODULE)lib) ? 0 : -1; }

/* The bridges only lock and unlock one static mutex each. */
typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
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
