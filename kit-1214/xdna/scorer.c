// Persistent, single-rank DSpark scorer. One seqpacket = one whole pass;
// the engine never lends a pointer, waits for startup or joins a HAL thread.
#define _GNU_SOURCE
#include "hal.h"
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint64_t generation, dispatch_ns;
    uint32_t words[16][8];
} Packet;
_Static_assert(sizeof(Packet) == 528, "wire ABI");

typedef struct {
    Handle device, group, queue, pool, buffer, executable, done;
    uint64_t function, value;
} Runtime;

static void check(Status status, const char *expr) {
    if (!status) return;
    fprintf(stderr, "xdna: %s: ", expr);
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    exit(EXIT_FAILURE);
}
#define HAL(expr) check((expr), #expr)
#define STR(literal) ((String){(literal), sizeof(literal) - 1})

static void fail(const char *what) {
    perror(what);
    exit(EXIT_FAILURE);
}

static void init(Runtime *r, const char *path) {
    FILE *f = fopen(path, "rb");
    struct stat st;
    if (!f || fstat(fileno(f), &st)) fail(path);
    void *image = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    if (image == MAP_FAILED) fail(path);
    fclose(f);

    const Allocator alloc = {NULL, iree_allocator_libc_ctl};
    DeviceParams params = {.events = iree_hal_device_event_sink_stderr(), .mode = 1};
    HAL(iree_async_proactor_pool_create(iree_numa_node_count(), NULL,
        iree_async_proactor_pool_options_default(), alloc, &params.proactors));
    HAL(iree_hal_create_device(iree_hal_available_driver_registry(), STR("xdna://0?columns=1"),
                               &params, alloc, &r->device));
    iree_async_proactor_pool_release(params.proactors);
    Handle tracker;
    HAL(iree_async_frontier_tracker_create(UINT64_C(0x100000100), alloc, &tracker));
    HAL(iree_hal_device_group_create_from_device(r->device, tracker, alloc, &r->group));
    iree_async_frontier_tracker_release(tracker);

    // XDNA exposes a single dispatch+transfer family. Bind the only executable
    // target of this device, not a CPU executor or a system default device.
    r->queue = iree_hal_device_queue(r->device, 0, 0);
    const Executables *execs = iree_hal_device_spec_executables(iree_hal_device_spec(r->device));
    if (!r->queue || !execs->count) {
        fputs("xdna: no dispatch queue or executable target\n", stderr);
        exit(EXIT_FAILURE);
    }
    Handle family = iree_hal_queue_family(r->queue);
    LoadParams load;
    iree_hal_executable_load_params_initialize(&load);
    load.data = image;
    load.length = st.st_size;
    HAL(iree_hal_executable_load(family, execs->targets, &load, &r->executable));
    munmap(image, st.st_size);
    HAL(iree_hal_executable_lookup_function_by_name(r->executable, STR("score"), &r->function));

    // One persistently allocated, host-mappable dispatch binding. Scoped maps
    // perform the required cache flush and invalidate on non-coherent storage.
    const FamilyAccess access = {.family = family, .usage = 0x3f03};
    const Scope scope = {.family_count = 1, .families = &access, .host_access = 3, .host_mapping = 3};
    SlabOptions slab;
    iree_hal_slab_pool_options_initialize(&slab);
    HAL(iree_hal_slab_pool_create(r->group, scope, &slab, alloc, &r->pool));
    HAL(iree_hal_pool_allocate_buffer(r->pool, sizeof(((Packet *)0)->words), 0,
                                      (Timeout){.ns = INT64_MAX}, &r->buffer));
    HAL(iree_hal_semaphore_create(r->device, UINT64_MAX, 0, 0xa, &r->done));
}

static void deinit(Runtime *r) {
    iree_hal_semaphore_release(r->done);
    iree_hal_buffer_release(r->buffer);
    iree_hal_pool_release(r->pool);
    iree_hal_executable_release(r->executable);
    iree_hal_device_group_release(r->group);
    iree_hal_device_release(r->device);
}

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void score(Runtime *r, Packet *p) {
    const Binding binding = {.buffer = r->buffer, .length = sizeof(p->words)};
    const Bindings bindings = {1, &binding};
    const Grid grid = {.size = {1, 1, 1}, .count = {1, 1, 1}};
    const Fences signal = {1, &r->done, &r->value};
    const Timeout timeout = {.relative = 1, .ns = 1000000000};
    ++r->value;
    const uint64_t start = now();
    HAL(iree_hal_buffer_map_write(r->buffer, 0, p->words, sizeof(p->words)));
    HAL(iree_hal_queue_dispatch(r->queue, (Fences){0}, signal, r->executable, r->function,
                                grid, NULL, 0, bindings, NULL, 0));
    HAL(iree_hal_semaphore_wait(r->done, r->value, timeout, 0));
    HAL(iree_hal_buffer_map_read(r->buffer, 0, p->words, sizeof(p->words)));
    p->dispatch_ns = now() - start;
}

static void self_test(Runtime *r) {
    // Distinct writes on successive calls catch a stale or unexecuted binding.
    Packet p = {0};
    for (int i = 0; i < 2; ++i) {
        p.words[0][0] = i ? 8192 : 16384;
        p.words[0][1] = (16u << 16) | 8192u;
        p.words[15][0] = (16u << 16) | (16u << 24);
        score(r, &p);
        if (p.words[0][1] != (i ? 2048u : 4096u) || p.words[15][0] != 8192u) {
            fprintf(stderr, "xdna: self-test %d failed (%u, %u)\n", i, p.words[0][1], p.words[15][0]);
            exit(EXIT_FAILURE);
        }
    }
    fprintf(stderr, "xdna: score self-test passed, dispatch_ns=%" PRIu64 "\n", p.dispatch_ns);
}

static volatile sig_atomic_t stopping;
static void stop(int sig) { (void)sig; stopping = 1; }
static const char *bound_path;
static void cleanup(void) { unlink(bound_path); }

static void serve(Runtime *r, const char *path) {
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    if (path[0] != '/' || strlen(path) >= sizeof(addr.sun_path)) {
        fputs("xdna: expected an absolute Unix socket path below 108 bytes\n", stderr);
        exit(EXIT_FAILURE);
    }
    strcpy(addr.sun_path, path);
    umask(0077);
    int listener = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (listener < 0 || bind(listener, (struct sockaddr *)&addr, sizeof(addr))) fail(path);
    bound_path = path;
    atexit(cleanup);
    if (chmod(path, 0600) || listen(listener, 1)) fail(path);
    fprintf(stderr, "xdna: ready %s\n", path);
    while (!stopping) {
        int fd = accept4(listener, NULL, NULL, SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno == EINTR) continue;
            fail("accept");
        }
        struct ucred peer;
        socklen_t len = sizeof(peer);
        Packet p;
        if (!getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) && peer.uid == geteuid()) {
            while (!stopping && recv(fd, &p, sizeof(p), MSG_TRUNC) == sizeof(p)) {
                score(r, &p);
                if (send(fd, &p, sizeof(p), MSG_NOSIGNAL | MSG_DONTWAIT) != sizeof(p)) break;
            }
        }
        close(fd);
    }
    close(listener);
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s score.xdna [/private/path/scorer.sock]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const struct sigaction action = {.sa_handler = stop};
    sigaction(SIGTERM, &action, NULL);
    sigaction(SIGINT, &action, NULL);
    Runtime r = {0};
    init(&r, argv[1]);
    self_test(&r);
    if (argc == 3) serve(&r, argv[2]);
    deinit(&r);
    return 0;
}
