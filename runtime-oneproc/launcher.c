#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <libgen.h>
#include <limits.h>

// Self-contained DS41 runtime launcher.
// Sets embedded HIP/ROCm library and RDMA verbs provider paths and execve()s
// the native engine ELF: the launcher is replaced, leaving one engine process.
int main(int argc, char **argv) {
    char self[PATH_MAX], self2[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) { perror("readlink"); return 127; }
    self[n] = '\0';
    snprintf(self2, sizeof(self2), "%s", self);
    int is_r1 = strstr(basename(self2), "ds41-rank1") != NULL;

    char root[PATH_MAX], libdir[PATH_MAX], ibvdrv[PATH_MAX], target[PATH_MAX], kitdir[PATH_MAX];
    char *bindir = dirname(self); // mutates self, returns pointer to .../bin
    snprintf(root, sizeof(root), "%s", bindir);
    char *rdir = dirname(root);   // root now .../bin -> dirname -> bundle root
    if (rdir != root) memmove(root, rdir, strlen(rdir) + 1);
    snprintf(libdir, sizeof(libdir), "%s/lib", root);
    snprintf(ibvdrv, sizeof(ibvdrv), "%s/lib/libmlx5", root);
    snprintf(kitdir, sizeof(kitdir), "%s/share/hip/dsv41", root);
    snprintf(target, sizeof(target), "%s/libexec/%s", root, is_r1 ? "tf-dsv41-lanes" : "tensorfold-native");

    setenv("LD_LIBRARY_PATH", libdir, 1);
    setenv("IBV_DRIVERS", ibvdrv, 1);
    setenv("ROCM_PATH", root, 1);
    if (is_r1) setenv("TF_DS_WEIGHT_CACHE", "buffered", 1);

    // Append --hip-kit only if caller did not pass it explicitly (rank 1 only).
    char **cargv = calloc((size_t)argc + 4, sizeof(char *));
    if (!cargv) { perror("calloc"); return 127; }
    int has_kit = 0;
    for (int i = 1; i < argc; i++) if (strcmp(argv[i], "--hip-kit") == 0) has_kit = 1;
    int j = 0;
    for (int i = 0; i < argc; i++) cargv[j++] = argv[i];
    if (is_r1 && !has_kit) { cargv[j++] = "--hip-kit"; cargv[j++] = kitdir; }
    cargv[j] = NULL;

    execv(target, cargv);
    fprintf(stderr, "execv(%s) failed\n", target); perror("execv");
    return 127;
}
