// Minimal Linux x86-64 ABI for hrx-loom 0.3.0. Its wheel ships libiree.so
// without C headers. build.sh pins this ABI by digest. No HAL objects cross
// the process boundary. Unused SDK option fields stay at initialized defaults.
#pragma once
#include <stdint.h>
#include <stdio.h>

typedef void *Handle;
typedef uintptr_t Status;
typedef struct { const char *data; size_t length; } String;
typedef struct { void *self; Status (*ctl)(void *, int, void *, void **); } Allocator;
typedef struct { void *callback, *user; } Sink;
typedef struct { uint64_t opaque[13]; } ProactorOptions;
typedef struct {
    Handle allocator, proactors;
    Sink events;
    uint64_t runtime_features;
    uint32_t mode;
} DeviceParams;
typedef struct { size_t count; const void *targets; } Executables;
typedef struct { uint32_t mode; const void *data; size_t length; uint64_t reserved[2]; } LoadParams;
typedef struct { Handle family; uint32_t usage; uint32_t reserved[17]; } FamilyAccess;
typedef struct {
    size_t family_count;
    const FamilyAccess *families;
    uint16_t host_access;
    uint32_t host_mapping;
    uint32_t reserved[6];
} Scope;
typedef struct { uint64_t opaque[12]; } SlabOptions;
typedef struct { uint32_t relative; int64_t ns; } Timeout;
typedef struct { size_t count; Handle *semaphores; uint64_t *values; } Fences;
typedef struct { uint32_t size[3], count[3]; uint64_t reserved[6]; } Grid;
typedef struct { uint64_t slot; Handle buffer; uint64_t offset, length; } Binding;
typedef struct { size_t count; const Binding *bindings; } Bindings;
_Static_assert(sizeof(Grid) == 72 && sizeof(Scope) == 48 && sizeof(FamilyAccess) == 80, "HAL ABI");

extern void iree_status_fprint(FILE *, Status);
extern void iree_status_free(Status);
extern Status iree_allocator_libc_ctl(void *, int, void *, void **);
extern size_t iree_numa_node_count(void);
extern ProactorOptions iree_async_proactor_pool_options_default(void);
extern Status iree_async_proactor_pool_create(size_t, const void *, ProactorOptions, Allocator, Handle *);
extern void iree_async_proactor_pool_release(Handle);
extern Status iree_async_frontier_tracker_create(uint64_t, Allocator, Handle *);
extern void iree_async_frontier_tracker_release(Handle);
extern Handle iree_hal_available_driver_registry(void);
extern Sink iree_hal_device_event_sink_stderr(void);
extern Status iree_hal_create_device(Handle, String, const DeviceParams *, Allocator, Handle *);
extern void iree_hal_device_release(Handle);
extern Status iree_hal_device_group_create_from_device(Handle, Handle, Allocator, Handle *);
extern void iree_hal_device_group_release(Handle);
extern Handle iree_hal_device_queue(Handle, uint32_t, uint32_t);
extern Handle iree_hal_queue_family(Handle);
extern Handle iree_hal_device_spec(Handle);
extern const Executables *iree_hal_device_spec_executables(Handle);
extern void iree_hal_executable_load_params_initialize(LoadParams *);
extern Status iree_hal_executable_load(Handle, const void *, const LoadParams *, Handle *);
extern Status iree_hal_executable_lookup_function_by_name(Handle, String, uint64_t *);
extern void iree_hal_executable_release(Handle);
extern void iree_hal_slab_pool_options_initialize(SlabOptions *);
extern Status iree_hal_slab_pool_create(Handle, Scope, const SlabOptions *, Allocator, Handle *);
extern void iree_hal_pool_release(Handle);
extern Status iree_hal_pool_allocate_buffer(Handle, uint64_t, uint64_t, Timeout, Handle *);
extern void iree_hal_buffer_release(Handle);
extern Status iree_hal_buffer_map_write(Handle, uint64_t, const void *, size_t);
extern Status iree_hal_buffer_map_read(Handle, uint64_t, void *, size_t);
extern Status iree_hal_semaphore_create(Handle, uint64_t, uint64_t, uint64_t, Handle *);
extern void iree_hal_semaphore_release(Handle);
extern Status iree_hal_semaphore_wait(Handle, uint64_t, Timeout, uint64_t);
extern Status iree_hal_queue_dispatch(Handle, Fences, Fences, Handle, uint64_t, Grid,
                                      const void *, size_t, Bindings, const void *, uint64_t);
