#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>

// Self-contained DS41 runtime launcher.
// Points the engine at the bundled HIP/ROCm libraries, RDMA verbs provider and
// kernel kit, then execve()s it: the launcher is replaced, leaving one process.
// Installed as ds41-rank0/ds41-rank1 and, for pair.sh's TF_DS_BIN_DIR, under
// the engine names tensorfold-native/tf-dsv41-lanes. Copies, not symlinks: the
// rank comes from this file's own name.
static void env_path(const char *name, const char *root, const char *sub, int replace) {
    char path[PATH_MAX + 64];
    snprintf(path, sizeof(path), "%s%s", root, sub);
    if (setenv(name, path, replace)) { perror("setenv"); exit(127); }
}

int main(int argc, char **argv) {
    char root[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", root, sizeof(root) - 1);
    if (n <= 0) { perror("readlink"); return 127; }
    root[n] = '\0';
    char *slash = strrchr(root, '/'); // <root>/bin/<name>
    int is_r1 = !strcmp(slash + 1, "ds41-rank1") || !strcmp(slash + 1, "tf-dsv41-lanes");
    *slash = '\0';
    slash = strrchr(root, '/');
    if (!slash) { fprintf(stderr, "launcher must stay in the bundle's bin/\n"); return 127; }
    *slash = '\0';

    env_path("LD_LIBRARY_PATH", root, "/lib", 1);
    env_path("IBV_DRIVERS", root, "/lib/libmlx5", 1);
    env_path("ROCM_PATH", root, "", 1);
    env_path("TENSORFOLD_HIP_KERNELS", root, "/share/hip/dsv41", 0);
    if (is_r1) setenv("TF_DS_WEIGHT_CACHE", "buffered", 1);

    // Rank 1 takes its kit as a flag; add it only when the caller did not.
    char **cargv = calloc((size_t)argc + 3, sizeof(char *));
    if (!cargv) { perror("calloc"); return 127; }
    int has_kit = 0;
    for (int i = 0; i < argc; i++) {
        cargv[i] = argv[i];
        if (!strcmp(argv[i], "--hip-kit")) has_kit = 1;
    }
    if (is_r1 && !has_kit && argc > 1) {
        cargv[argc] = "--hip-kit";
        cargv[argc + 1] = getenv("TENSORFOLD_HIP_KERNELS");
    }

    char target[PATH_MAX + 64];
    snprintf(target, sizeof(target), "%s/libexec/%s", root, is_r1 ? "tf-dsv41-lanes" : "tensorfold-native");
    execv(target, cargv);
    perror(target);
    return 127;
}
