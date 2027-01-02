/*
 * be_win32_posix.h — The POSIX calls and GCC builtins the native engine uses, for Windows + MSVC.
 *
 * Nothing here is seen by a Linux or macOS build: only `native/cuda/CMakeLists.txt` (WIN32 branch) and
 * the `_WIN32` branch of the package bridges put it in scope. The small headers beside it
 * (`unistd.h`, `dirent.h`, `pthread.h`, ...) only forward here, so the engine sources keep their
 * ordinary `#include <unistd.h>`.
 *
 * Rules this file keeps:
 *   - Every file is opened in binary mode, and every size and offset is 64-bit (`long` is 32-bit here).
 *   - Paths are UTF-8. A leading `/tmp` means the user's own temporary folder.
 *   - What Windows cannot do fails the way a Linux kernel without that feature fails, so the engine's
 *     own fallback runs. `open(O_DIRECT)` gives EINVAL; io_uring is not declared at all.
 *
 * Use:
 *   - CUDA engine: compile with `_CRT_DECLARE_NONSTDC_NAMES=0` (so the CRT does not declare its own
 *     text-mode, 32-bit `open`, `stat` and `off_t`), and link `be_win32_posix.c` once per module.
 *   - Bridges: include `be_win32_dl.h`, which needs none of this.
 *
 * Licensed under the MIT License.
 */
#ifndef BE_WIN32_POSIX_H
#define BE_WIN32_POSIX_H

#if !defined(_WIN32)
#error "be_win32_posix.h is only for Windows builds"
#endif

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

/* Pull in everything that declares `free`, `fopen` or `rename` before they are redirected below. */
#include <errno.h>
#include <fcntl.h>
#include <intrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#ifdef __cplusplus
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#endif

#if defined(O_RDONLY) || defined(S_IFREG)
#error "Compile with _CRT_DECLARE_NONSTDC_NAMES=0: the CRT's own open/stat are text-mode and 32-bit"
#endif

#undef _fmode /* a CRT macro; the engine has variables with this name */

/* ---- Types ------------------------------------------------------------------------------------ */
typedef int64_t  off_t;
typedef uint64_t dev_t;
typedef uint64_t ino_t;
typedef intptr_t ssize_t;
typedef int      pid_t;
typedef unsigned int uid_t;
typedef unsigned int mode_t;
typedef unsigned int useconds_t;
typedef int      clockid_t;

struct stat {
    dev_t st_dev;
    ino_t st_ino;
    unsigned st_mode;
    uint64_t st_nlink;
    int64_t  st_size;
    struct timespec st_mtim;
    struct timespec st_ctim;
};
#define st_mtime st_mtim.tv_sec
#define st_ctime st_ctim.tv_sec

struct statvfs {
    uint64_t f_bsize;
    uint64_t f_frsize;
    uint64_t f_blocks;
    uint64_t f_bfree;
    uint64_t f_bavail;
};

struct iovec {
    void  *iov_base;
    size_t iov_len;
};

struct dirent {
    char d_name[1024];
};
typedef struct be_win32_dir DIR;

/* An SRWLOCK, a CONDITION_VARIABLE and a thread HANDLE are each one pointer. */
typedef struct { void *p; } pthread_mutex_t;
typedef struct { void *p; } pthread_cond_t;
typedef void *pthread_t;
#define PTHREAD_MUTEX_INITIALIZER { 0 }

/* ---- Constants -------------------------------------------------------------------------------- */
#define O_RDONLY  0x0000
#define O_WRONLY  0x0001
#define O_RDWR    0x0002
#define O_APPEND  0x0008
#define O_CREAT   0x0100
#define O_TRUNC   0x0200
#define O_EXCL    0x0400
#define O_CLOEXEC 0
#define O_DIRECT  0x40000000

#define S_IFMT  _S_IFMT
#define S_IFREG _S_IFREG
#define S_IFDIR _S_IFDIR
#define S_ISREG(m) (((m) & S_IFMT) == S_IFREG)
#define S_ISDIR(m) (((m) & S_IFMT) == S_IFDIR)

#define PROT_READ     1
#define PROT_WRITE    2
#define MAP_PRIVATE   2
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_FAILED    ((void *)-1)

#define RTLD_LAZY  1
#define RTLD_LOCAL 0

#define CLOCK_REALTIME  0
#define CLOCK_MONOTONIC 1

#define _SC_PAGESIZE 30
#define _SC_PAGE_SIZE _SC_PAGESIZE
#define _SC_PHYS_PAGES 85
#define _SC_AVPHYS_PAGES 86

/* ---- Functions (be_win32_posix.c) -------------------------------------------------------------- */
#ifdef __cplusplus
extern "C" {
#endif

int     open(const char *path, int flags, ...);
int     close(int fd);
ssize_t read(int fd, void *buf, size_t n);
ssize_t write(int fd, const void *buf, size_t n);
ssize_t pread(int fd, void *buf, size_t n, off_t off);
ssize_t pwrite(int fd, const void *buf, size_t n, off_t off);
ssize_t preadv(int fd, const struct iovec *v, int count, off_t off);
ssize_t pwritev(int fd, const struct iovec *v, int count, off_t off);
int     fsync(int fd);
int     ftruncate(int fd, off_t len);
int     fileno(FILE *f);
int     fseeko(FILE *f, off_t off, int whence);
off_t   ftello(FILE *f);
int     unlink(const char *path);
int     mkdir(const char *path, mode_t mode);
int     rmdir(const char *path);
int     stat(const char *path, struct stat *st);
int     lstat(const char *path, struct stat *st); /* of the link itself, so a dangling link exists */
int     fstat(int fd, struct stat *st);
int     statvfs(const char *path, struct statvfs *v);
DIR    *opendir(const char *path);
struct dirent *readdir(DIR *d);
int     closedir(DIR *d);

/* Anonymous private memory only; anything else fails with ENODEV. */
void   *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off);
int     munmap(void *addr, size_t len);
int     posix_memalign(void **out, size_t align, size_t size);

/* A bare name is looked for beside the program and in System32, then on PATH; never in the current folder. */
void   *dlopen(const char *name, int flags);
void   *dlsym(void *lib, const char *name);
int     dlclose(void *lib);

/* RLIMIT_NOFILE only: how many stdio files may be open at once, at most 8192. */
#define RLIMIT_NOFILE 7
#define RLIM_INFINITY (~0ULL)
typedef unsigned long long rlim_t;
struct rlimit { rlim_t rlim_cur, rlim_max; };
int     getrlimit(int what, struct rlimit *r);
int     setrlimit(int what, const struct rlimit *r);

int     setenv(const char *name, const char *value, int overwrite);
pid_t   getpid(void);
uid_t   getuid(void);
long    sysconf(int name);
int     usleep(useconds_t us);
int     nanosleep(const struct timespec *req, struct timespec *rem);
int     clock_gettime(clockid_t clk, struct timespec *ts);

int     pthread_mutex_init(pthread_mutex_t *m, const void *attr);
int     pthread_mutex_destroy(pthread_mutex_t *m);
int     pthread_mutex_lock(pthread_mutex_t *m);
int     pthread_mutex_unlock(pthread_mutex_t *m);
int     pthread_cond_init(pthread_cond_t *c, const void *attr);
int     pthread_cond_destroy(pthread_cond_t *c);
int     pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m);
int     pthread_cond_signal(pthread_cond_t *c);
int     pthread_cond_broadcast(pthread_cond_t *c);
int     pthread_create(pthread_t *t, const void *attr, void *(*fn)(void *), void *arg);
int     pthread_join(pthread_t t, void **ret);

/* Resident memory of this process, for the engine's own statistics. */
uint64_t be_win32_rss_bytes(void);

FILE   *be_win32_fopen(const char *path, const char *mode);
int     be_win32_rename(const char *from, const char *to);
void    be_win32_free(void *p);

#ifdef __cplusplus
} /* extern "C" */
namespace std {
using ::be_win32_fopen;
using ::be_win32_rename;
using ::be_win32_free;
}
#endif

/*
 * Three standard C functions behave differently here and are redirected:
 *   free   — also releases `posix_memalign` memory, which the Windows heap cannot.
 *   fopen  — takes a UTF-8 path.
 *   rename — replaces an existing file, as POSIX requires.
 */
#define free           be_win32_free /* no parameter: the engine also has methods called free() */
#define fopen(p, m)    be_win32_fopen(p, m)
#define rename(a, b)   be_win32_rename(a, b)

/* ---- GCC builtins ------------------------------------------------------------------------------ */
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#define __builtin_expect(x, v) (x)

static __inline int __builtin_popcount(unsigned v) {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return (int)((((v + (v >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
}
static __inline int __builtin_ctz(unsigned v) {
    unsigned long i = 0;
    _BitScanForward(&i, v);
    return (int)i;
}
static __inline int __builtin_ctzll(unsigned long long v) {
    unsigned long i = 0;
    _BitScanForward64(&i, v);
    return (int)i;
}

#define __ATOMIC_RELAXED 0
#define __ATOMIC_ACQUIRE 2
#define __ATOMIC_RELEASE 3
#define __ATOMIC_ACQ_REL 4
#define __ATOMIC_SEQ_CST 5

#ifdef __cplusplus
/* Always a full barrier, which is at least as strong as any order the caller names. */
template <typename T, typename U>
static inline T __atomic_exchange_n(T *p, U v, int) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "only 32- and 64-bit atomics are provided");
    const T t = (T)v;
    if constexpr (sizeof(T) == 4) {
        return (T)_InterlockedExchange(reinterpret_cast<volatile long *>(p), (long)t);
    } else {
        return (T)_InterlockedExchange64(reinterpret_cast<volatile long long *>(p), (long long)t);
    }
}
template <typename T, typename U>
static inline void __atomic_store_n(T *p, U v, int order) { (void)__atomic_exchange_n(p, v, order); }
template <typename T, typename U>
static inline T __atomic_fetch_add(T *p, U v, int) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "only 32- and 64-bit atomics are provided");
    if constexpr (sizeof(T) == 4) {
        return (T)_InterlockedExchangeAdd(reinterpret_cast<volatile long *>(p), (long)v);
    } else {
        return (T)_InterlockedExchangeAdd64(reinterpret_cast<volatile long long *>(p), (long long)v);
    }
}
template <typename T, typename U>
static inline T __atomic_fetch_sub(T *p, U v, int order) { return __atomic_fetch_add(p, (T)0 - (T)v, order); }
template <typename T, typename U>
static inline T __atomic_add_fetch(T *p, U v, int order) { return (T)(__atomic_fetch_add(p, v, order) + (T)v); }
template <typename T>
static inline T __atomic_load_n(const T *p, int) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "only 32- and 64-bit atomics are provided");
    const T v = *const_cast<const volatile T *>(p);
    _ReadWriteBarrier(); /* x86-64 loads already have acquire order */
    return v;
}
template <typename T, typename U>
static inline bool __atomic_compare_exchange_n(T *p, T *expected, U desired, bool, int, int) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "only 32- and 64-bit atomics are provided");
    const T want = *expected;
    const T next = (T)desired;
    T seen;
    if constexpr (sizeof(T) == 4) {
        seen = (T)_InterlockedCompareExchange(reinterpret_cast<volatile long *>(p), (long)next, (long)want);
    } else {
        seen = (T)_InterlockedCompareExchange64(
            reinterpret_cast<volatile long long *>(p), (long long)next, (long long)want);
    }
    if (seen == want) return true;
    *expected = seen;
    return false;
}
#endif /* __cplusplus */
#endif /* _MSC_VER */

#endif /* BE_WIN32_POSIX_H */
