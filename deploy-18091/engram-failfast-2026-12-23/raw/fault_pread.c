#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>

static ssize_t (*real_pread)(int, void*, size_t, off_t) = NULL;
static ssize_t (*real_pread64)(int, void*, size_t, off_t) = NULL;

static int is_armed(int fd) {
    if (access("/tmp/engram_fault_inject", F_OK) != 0) return 0;
    char linkp[64], target[PATH_MAX];
    snprintf(linkp, sizeof(linkp), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(linkp, target, sizeof(target) - 1);
    if (n <= 0) return 0;
    target[n] = 0;
    return strstr(target, "engram") != NULL;
}

static ssize_t do_fault(const char* sym, size_t count) {
    // Read mode from flag file: first line = EIO or SHORT or ONCE_EIO
    char buf[64] = {0};
    int f = open("/tmp/engram_fault_inject", O_RDONLY);
    if (f >= 0) { (void)!read(f, buf, sizeof(buf)-1); close(f); }
    int keep = strstr(buf, "PERSIST") != NULL;
    if (!keep) {
        // One-shot per file: rename flag aside atomically so only the first caller consumes it
        char moved[128];
        snprintf(moved, sizeof(moved), "/tmp/engram_fault_consumed_%d_%d", (int)getpid(), ((int)syscall(186)));
        rename("/tmp/engram_fault_inject", moved);
    }
    int lf = open("/tmp/engram_fault_log", O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (lf >= 0) {
        char line[256];
        int n = snprintf(line, sizeof(line), "INJECT %s mode=%s count=%zu pid=%d\n", sym, keep ? "persist" : "once", count, (int)getpid());
        (void)!write(lf, line, n);
        close(lf);
    }
    if (strstr(buf, "SHORT")) {
        return (ssize_t)(count / 2); // short read (unfilled tail); preadAll loops and hits EIO? use count-1 -> next returns 0 only at EOF
    }
    errno = EIO;
    return -1;
}

ssize_t pread(int fd, void* buf, size_t count, off_t offset) {
    if (!real_pread) real_pread = dlsym(RTLD_NEXT, "pread");
    if (is_armed(fd) && count >= 32) return do_fault("pread", count);
    return real_pread(fd, buf, count, offset);
}
ssize_t pread64(int fd, void* buf, size_t count, off_t offset) {
    if (!real_pread64) real_pread64 = dlsym(RTLD_NEXT, "pread64");
    if (is_armed(fd) && count >= 32) return do_fault("pread64", count);
    return real_pread64(fd, buf, count, offset);
}
