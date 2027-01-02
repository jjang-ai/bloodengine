/*
 * be_win32_posix.c — Windows implementation of be_win32_posix.h. Link it once into each DLL or EXE.
 *
 * Licensed under the MIT License.
 */
#include "be_win32_posix.h"
/* This file needs the real ones. */
#undef free
#undef fopen
#undef rename

#include <stdarg.h>
#include <wchar.h>

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
/* The CRT's own low-level I/O, which the header keeps out of the engine's sight. */
#include <direct.h>
#include <io.h>
#include <process.h>

#define BE_PATH_CAP 4096
#define BE_IO_CHUNK ((size_t)1 << 30) /* ReadFile and WriteFile take a 32-bit length */

/* ---- Errors and paths --------------------------------------------------------------------------- */

static int fail_with(int e) {
    errno = e;
    return -1;
}

static int errno_from_win32(DWORD e) {
    switch (e) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_INVALID_NAME:
    case ERROR_BAD_NETPATH:
    case ERROR_INVALID_DRIVE: return ENOENT;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
    case ERROR_LOCK_VIOLATION: return EACCES;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS: return EEXIST;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL: return ENOSPC;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY: return ENOMEM;
    case ERROR_INVALID_HANDLE: return EBADF;
    case ERROR_DIR_NOT_EMPTY: return ENOTEMPTY;
    case ERROR_TOO_MANY_OPEN_FILES: return EMFILE;
    default: return EIO;
    }
}

static int fail_win32(void) { return fail_with(errno_from_win32(GetLastError())); }

/* UTF-8 (or, if it is not valid UTF-8, the ANSI code page) to UTF-16. `/tmp` becomes the user's temp folder. */
static int wide_path(const char *path, wchar_t *out) {
    if (!path || !path[0]) return fail_with(ENOENT);
    int at = 0;
    if (strncmp(path, "/tmp", 4) == 0 && (path[4] == '\0' || path[4] == '/')) {
        const DWORD n = GetTempPathW(BE_PATH_CAP, out);
        if (n == 0 || n >= BE_PATH_CAP) return fail_with(ENOENT);
        at = (int)n;
        path += 4;
        while (*path == '/') ++path;
    }
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, out + at, BE_PATH_CAP - at) &&
        !MultiByteToWideChar(CP_ACP, 0, path, -1, out + at, BE_PATH_CAP - at)) {
        return fail_with(ENAMETOOLONG);
    }
    return 0;
}

/* ---- Files --------------------------------------------------------------------------------------- */

int open(const char *path, int flags, ...) {
    /* As on a Linux file system without direct I/O: the caller then opens the file normally. */
    if (flags & O_DIRECT) return fail_with(EINVAL);
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return -1;
    const int mode = flags & (O_WRONLY | O_RDWR);
    const DWORD access = mode == O_RDWR ? GENERIC_READ | GENERIC_WRITE
                       : mode == O_WRONLY ? GENERIC_WRITE : GENERIC_READ;
    DWORD how = OPEN_EXISTING;
    if (flags & O_CREAT) {
        how = (flags & O_EXCL) ? CREATE_NEW : (flags & O_TRUNC) ? CREATE_ALWAYS : OPEN_ALWAYS;
    } else if (flags & O_TRUNC) {
        how = TRUNCATE_EXISTING;
    }
    /* Share everything, so an open file can still be renamed or unlinked as on POSIX. */
    HANDLE h = CreateFileW(w, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, how, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return fail_win32();
    const int fd = _open_osfhandle((intptr_t)h, _O_BINARY | _O_NOINHERIT |
        (mode == 0 ? _O_RDONLY : 0) | ((flags & O_APPEND) ? _O_APPEND : 0));
    if (fd < 0) {
        CloseHandle(h);
        return fail_with(EMFILE);
    }
    return fd;
}

int close(int fd) { return _close(fd); }

/* `off` NULL means the current file position. */
static ssize_t transfer(int fd, char *buf, size_t n, const off_t *off, int writing) {
    const HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return fail_with(EBADF);
    if (off && *off < 0) return fail_with(EINVAL);
    size_t done = 0;
    while (done < n) {
        const DWORD want = (DWORD)((n - done) < BE_IO_CHUNK ? (n - done) : BE_IO_CHUNK);
        DWORD got = 0;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        if (off) {
            const uint64_t at = (uint64_t)*off + done;
            ov.Offset = (DWORD)at;
            ov.OffsetHigh = (DWORD)(at >> 32);
        }
        const BOOL ok = writing ? WriteFile(h, buf + done, want, &got, off ? &ov : NULL)
                                : ReadFile(h, buf + done, want, &got, off ? &ov : NULL);
        if (!ok) {
            const DWORD e = GetLastError();
            if (!writing && (e == ERROR_HANDLE_EOF || e == ERROR_BROKEN_PIPE)) break;
            if (done > 0) break;
            return fail_with(errno_from_win32(e));
        }
        done += got;
        if (got < want) break;
    }
    return (ssize_t)done;
}

ssize_t read(int fd, void *buf, size_t n) { return transfer(fd, (char *)buf, n, NULL, 0); }
ssize_t write(int fd, const void *buf, size_t n) { return transfer(fd, (char *)buf, n, NULL, 1); }
ssize_t pread(int fd, void *buf, size_t n, off_t off) { return transfer(fd, (char *)buf, n, &off, 0); }
ssize_t pwrite(int fd, const void *buf, size_t n, off_t off) { return transfer(fd, (char *)buf, n, &off, 1); }

static ssize_t transfer_vec(int fd, const struct iovec *v, int count, off_t off, int writing) {
    ssize_t done = 0;
    for (int i = 0; i < count; ++i) {
        const off_t at = off + done;
        const ssize_t n = transfer(fd, (char *)v[i].iov_base, v[i].iov_len, &at, writing);
        if (n < 0) return done > 0 ? done : -1;
        done += n;
        if ((size_t)n < v[i].iov_len) break;
    }
    return done;
}
ssize_t preadv(int fd, const struct iovec *v, int count, off_t off) { return transfer_vec(fd, v, count, off, 0); }
ssize_t pwritev(int fd, const struct iovec *v, int count, off_t off) { return transfer_vec(fd, v, count, off, 1); }

int fsync(int fd) { return _commit(fd); }

int ftruncate(int fd, off_t len) {
    const errno_t e = _chsize_s(fd, len);
    return e == 0 ? 0 : fail_with(e);
}

int   fileno(FILE *f) { return _fileno(f); }
int   fseeko(FILE *f, off_t off, int whence) { return _fseeki64(f, off, whence); }
off_t ftello(FILE *f) { return _ftelli64(f); }

FILE *be_win32_fopen(const char *path, const char *mode) {
    wchar_t w[BE_PATH_CAP], m[16];
    if (wide_path(path, w) != 0) return NULL;
    if (!MultiByteToWideChar(CP_UTF8, 0, mode, -1, m, 16)) {
        errno = EINVAL;
        return NULL;
    }
    return _wfopen(w, m);
}

int unlink(const char *path) {
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return -1;
    return DeleteFileW(w) ? 0 : fail_win32();
}

int be_win32_rename(const char *from, const char *to) {
    wchar_t a[BE_PATH_CAP], b[BE_PATH_CAP];
    if (wide_path(from, a) != 0 || wide_path(to, b) != 0) return -1;
    return MoveFileExW(a, b, MOVEFILE_REPLACE_EXISTING) ? 0 : fail_win32();
}

int mkdir(const char *path, mode_t mode) {
    (void)mode; /* new folders inherit their parent's access rules */
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return -1;
    return CreateDirectoryW(w, NULL) ? 0 : fail_win32();
}

int rmdir(const char *path) {
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return -1;
    return RemoveDirectoryW(w) ? 0 : fail_win32();
}

static struct timespec from_filetime(FILETIME ft) {
    const uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime; /* 100 ns since 1601 */
    const int64_t unix100 = (int64_t)t - 116444736000000000LL;
    struct timespec ts;
    ts.tv_sec = unix100 / 10000000;
    ts.tv_nsec = (long)(unix100 % 10000000) * 100;
    return ts;
}

static int stat_handle(HANDLE h, struct stat *st) {
    BY_HANDLE_FILE_INFORMATION i;
    if (!GetFileInformationByHandle(h, &i)) return fail_win32();
    FILE_BASIC_INFO b;
    if (!GetFileInformationByHandleEx(h, FileBasicInfo, &b, sizeof(b))) return fail_win32();
    FILETIME changed;
    changed.dwLowDateTime = b.ChangeTime.LowPart;
    changed.dwHighDateTime = (DWORD)b.ChangeTime.HighPart;
    memset(st, 0, sizeof(*st));
    st->st_dev = i.dwVolumeSerialNumber;
    st->st_ino = ((uint64_t)i.nFileIndexHigh << 32) | i.nFileIndexLow;
    st->st_mode = (i.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? (S_IFDIR | 0755) : (S_IFREG | 0644);
    st->st_nlink = i.nNumberOfLinks;
    st->st_size = (int64_t)(((uint64_t)i.nFileSizeHigh << 32) | i.nFileSizeLow);
    st->st_mtim = from_filetime(i.ftLastWriteTime);
    st->st_ctim = from_filetime(changed);
    return 0;
}

static int stat_path(const char *path, struct stat *st, DWORD extra_flags) {
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return -1;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | extra_flags, NULL);
    if (h == INVALID_HANDLE_VALUE) return fail_win32();
    const int rc = stat_handle(h, st);
    CloseHandle(h);
    return rc;
}
int stat(const char *path, struct stat *st) { return stat_path(path, st, 0); }
int lstat(const char *path, struct stat *st) { return stat_path(path, st, FILE_FLAG_OPEN_REPARSE_POINT); }

int fstat(int fd, struct stat *st) {
    const HANDLE h = (HANDLE)_get_osfhandle(fd);
    return h == INVALID_HANDLE_VALUE ? fail_with(EBADF) : stat_handle(h, st);
}

int statvfs(const char *path, struct statvfs *v) {
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return -1;
    ULARGE_INTEGER avail, total, unused;
    if (!GetDiskFreeSpaceExW(w, &avail, &total, &unused)) return fail_win32();
    memset(v, 0, sizeof(*v));
    v->f_bsize = v->f_frsize = 4096;
    v->f_blocks = total.QuadPart / 4096;
    v->f_bfree = unused.QuadPart / 4096;
    v->f_bavail = avail.QuadPart / 4096;
    return 0;
}

struct be_win32_dir {
    HANDLE h;
    WIN32_FIND_DATAW found;
    int has_entry;
    struct dirent entry;
};

DIR *opendir(const char *path) {
    wchar_t w[BE_PATH_CAP];
    if (wide_path(path, w) != 0) return NULL;
    const size_t n = wcslen(w);
    if (n + 3 > BE_PATH_CAP) {
        errno = ENAMETOOLONG;
        return NULL;
    }
    wcscpy_s(w + n, BE_PATH_CAP - n, L"/*");
    DIR *d = (DIR *)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->h = FindFirstFileW(w, &d->found);
    if (d->h == INVALID_HANDLE_VALUE) {
        free(d);
        (void)fail_win32();
        return NULL;
    }
    d->has_entry = 1;
    return d;
}

struct dirent *readdir(DIR *d) {
    while (d && d->has_entry) {
        const int n = WideCharToMultiByte(CP_UTF8, 0, d->found.cFileName, -1,
                                          d->entry.d_name, (int)sizeof(d->entry.d_name), NULL, NULL);
        d->has_entry = FindNextFileW(d->h, &d->found) != 0;
        if (n > 0) return &d->entry;
    }
    return NULL;
}

int closedir(DIR *d) {
    if (!d) return fail_with(EBADF);
    FindClose(d->h);
    free(d);
    return 0;
}

/* ---- Memory --------------------------------------------------------------------------------------- */

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void)addr; (void)fd; (void)off;
    if (!(flags & MAP_ANONYMOUS) || !(flags & MAP_PRIVATE) || prot != (PROT_READ | PROT_WRITE)) {
        errno = ENODEV;
        return MAP_FAILED;
    }
    void *p = VirtualAlloc(NULL, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return p;
}

int munmap(void *addr, size_t len) {
    (void)len; /* the engine only ever unmaps whole mappings */
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : fail_with(EINVAL);
}

/*
 * POSIX lets `free` release `posix_memalign` memory; the Windows heap does not. Remember which blocks
 * are aligned ones in a small open hash table, and let be_win32_free look there first.
 */
typedef struct aligned_block {
    void *p;
    struct aligned_block *next;
} aligned_block;

static SRWLOCK g_aligned_lock = SRWLOCK_INIT;
static aligned_block *g_aligned[256];

static aligned_block **aligned_bucket(const void *p) {
    const uintptr_t v = (uintptr_t)p >> 4;
    return &g_aligned[(v ^ (v >> 8) ^ (v >> 16)) & 255u];
}

int posix_memalign(void **out, size_t align, size_t size) {
    if (align < sizeof(void *) || (align & (align - 1)) != 0) return EINVAL;
    aligned_block *b = (aligned_block *)malloc(sizeof(*b));
    void *p = b ? _aligned_malloc(size ? size : 1, align) : NULL;
    if (!p) {
        free(b);
        return ENOMEM;
    }
    b->p = p;
    AcquireSRWLockExclusive(&g_aligned_lock);
    aligned_block **head = aligned_bucket(p);
    b->next = *head;
    *head = b;
    ReleaseSRWLockExclusive(&g_aligned_lock);
    *out = p;
    return 0;
}

void be_win32_free(void *p) {
    if (!p) return;
    aligned_block *hit = NULL;
    AcquireSRWLockExclusive(&g_aligned_lock);
    for (aligned_block **at = aligned_bucket(p); *at; at = &(*at)->next) {
        if ((*at)->p == p) {
            hit = *at;
            *at = hit->next;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_aligned_lock);
    if (hit) {
        _aligned_free(p);
        free(hit);
    } else {
        free(p);
    }
}

uint64_t be_win32_rss_bytes(void) {
    PROCESS_MEMORY_COUNTERS c;
    return GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c)) ? (uint64_t)c.WorkingSetSize : 0;
}

/* ---- Libraries -------------------------------------------------------------------------------------- */

void *dlopen(const char *name, int flags) {
    (void)flags;
    wchar_t w[BE_PATH_CAP], full[BE_PATH_CAP];
    if (wide_path(name, w) != 0) return NULL;
    if (!strpbrk(name, "/\\")) {
        HMODULE m = LoadLibraryExW(w, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (m) return (void *)m;
        /* The CUDA Toolkit's DLLs are found through PATH. SearchPathW with an explicit path skips the current folder. */
        static wchar_t dirs[32768];
        static SRWLOCK lock = SRWLOCK_INIT;
        AcquireSRWLockExclusive(&lock);
        const DWORD n = GetEnvironmentVariableW(L"PATH", dirs, 32768);
        const DWORD got = (n > 0 && n < 32768) ? SearchPathW(dirs, w, NULL, BE_PATH_CAP, full, NULL) : 0;
        ReleaseSRWLockExclusive(&lock);
        if (got == 0 || got >= BE_PATH_CAP) return NULL;
    } else {
        const DWORD got = GetFullPathNameW(w, BE_PATH_CAP, full, NULL);
        if (got == 0 || got >= BE_PATH_CAP) return NULL;
    }
    return (void *)LoadLibraryExW(full, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
void *dlsym(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
int dlclose(void *lib) { return FreeLibrary((HMODULE)lib) ? 0 : -1; }

/* ---- Limits ----------------------------------------------------------------------------------------- */

int getrlimit(int what, struct rlimit *r) {
    if (what != RLIMIT_NOFILE) return fail_with(EINVAL);
    r->rlim_cur = (rlim_t)_getmaxstdio();
    r->rlim_max = 8192;
    return 0;
}
int setrlimit(int what, const struct rlimit *r) {
    if (what != RLIMIT_NOFILE || r->rlim_cur > 8192) return fail_with(EINVAL);
    return _setmaxstdio((int)r->rlim_cur) < 0 ? fail_with(EINVAL) : 0;
}

/* ---- Process and time ------------------------------------------------------------------------------ */

int setenv(const char *name, const char *value, int overwrite) {
    if (!name || !name[0] || strchr(name, '=')) return fail_with(EINVAL);
    if (!overwrite && getenv(name)) return 0;
    const errno_t e = _putenv_s(name, value);
    return e == 0 ? 0 : fail_with(e);
}

pid_t getpid(void) { return _getpid(); }

/* Only used to keep users apart in a shared /tmp. Here the temp folder is already the user's own. */
uid_t getuid(void) { return 0; }

long sysconf(int name) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (name == _SC_PAGESIZE) return (long)si.dwPageSize;
    MEMORYSTATUSEX mem;
    mem.dwLength = sizeof(mem);
    if (name == _SC_PHYS_PAGES && GlobalMemoryStatusEx(&mem)) return (long)(mem.ullTotalPhys / si.dwPageSize);
    if (name == _SC_AVPHYS_PAGES && GlobalMemoryStatusEx(&mem)) return (long)(mem.ullAvailPhys / si.dwPageSize);
    return fail_with(EINVAL);
}

int nanosleep(const struct timespec *req, struct timespec *rem) {
    if (rem) rem->tv_sec = 0, rem->tv_nsec = 0;
    /* Sleep() rounds up to a whole timer tick (up to 15.6 ms), far too long for the engine's 25 us waits. */
    HANDLE t = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    LARGE_INTEGER due;
    due.QuadPart = -((LONGLONG)req->tv_sec * 10000000 + (req->tv_nsec + 99) / 100);
    if (t && SetWaitableTimer(t, &due, 0, NULL, NULL, FALSE)) {
        WaitForSingleObject(t, INFINITE);
    } else {
        Sleep((DWORD)(req->tv_sec * 1000 + (req->tv_nsec + 999999) / 1000000));
    }
    if (t) CloseHandle(t);
    return 0;
}

int usleep(useconds_t us) {
    struct timespec ts;
    ts.tv_sec = us / 1000000u;
    ts.tv_nsec = (long)(us % 1000000u) * 1000;
    return nanosleep(&ts, NULL);
}

int clock_gettime(clockid_t clk, struct timespec *ts) {
    if (clk == CLOCK_REALTIME) {
        FILETIME ft;
        GetSystemTimePreciseAsFileTime(&ft);
        *ts = from_filetime(ft);
        return 0;
    }
    if (clk != CLOCK_MONOTONIC) return fail_with(EINVAL);
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    ts->tv_sec = c.QuadPart / f.QuadPart;
    ts->tv_nsec = (long)((c.QuadPart % f.QuadPart) * 1000000000 / f.QuadPart);
    return 0;
}

/* ---- Threads ---------------------------------------------------------------------------------------- */

int pthread_mutex_init(pthread_mutex_t *m, const void *attr) {
    (void)attr;
    InitializeSRWLock((SRWLOCK *)m);
    return 0;
}
int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
int pthread_mutex_lock(pthread_mutex_t *m) { AcquireSRWLockExclusive((SRWLOCK *)m); return 0; }
int pthread_mutex_unlock(pthread_mutex_t *m) { ReleaseSRWLockExclusive((SRWLOCK *)m); return 0; }

int pthread_cond_init(pthread_cond_t *c, const void *attr) {
    (void)attr;
    InitializeConditionVariable((CONDITION_VARIABLE *)c);
    return 0;
}
int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    return SleepConditionVariableSRW((CONDITION_VARIABLE *)c, (SRWLOCK *)m, INFINITE, 0) ? 0 : EINVAL;
}
int pthread_cond_signal(pthread_cond_t *c) { WakeConditionVariable((CONDITION_VARIABLE *)c); return 0; }
int pthread_cond_broadcast(pthread_cond_t *c) { WakeAllConditionVariable((CONDITION_VARIABLE *)c); return 0; }

typedef struct {
    void *(*fn)(void *);
    void *arg;
} thread_start;

static unsigned __stdcall thread_main(void *p) {
    const thread_start s = *(thread_start *)p;
    free(p);
    (void)s.fn(s.arg);
    return 0;
}

int pthread_create(pthread_t *t, const void *attr, void *(*fn)(void *), void *arg) {
    if (attr) return EINVAL;
    thread_start *s = (thread_start *)malloc(sizeof(*s));
    if (!s) return ENOMEM;
    s->fn = fn;
    s->arg = arg;
    const uintptr_t h = _beginthreadex(NULL, 0, thread_main, s, 0, NULL);
    if (!h) {
        free(s);
        return EAGAIN;
    }
    *t = (pthread_t)h;
    return 0;
}

int pthread_join(pthread_t t, void **ret) {
    if (ret) *ret = NULL; /* no caller reads a thread's result */
    if (WaitForSingleObject((HANDLE)t, INFINITE) != WAIT_OBJECT_0) return EINVAL;
    CloseHandle((HANDLE)t);
    return 0;
}
