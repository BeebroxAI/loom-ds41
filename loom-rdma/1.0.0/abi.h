/* Loom RDMA 1.0.0: collective subset of the TensorFold HIP ABI. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define TF_DS_ASSERT(c, m) static_assert(c, m)
#else
#define TF_DS_ASSERT(c, m) _Static_assert(c, m)
#endif

/* w-link: tcp_proxy's mapped coherent slab header (coll.hip; tcp_proxy.zig Shared/Slot). One slot per gather in flight:
 * ready/done/consumed are generations (the gather's sequence number), bytes and site describe the gather for the host
 * proxy thread. seq counts staged gathers (the stage kernel's last block advances it); staged/collected count the
 * blocks of the stage/collect in flight; abort non-zero ends every device wait. At most 16 slots. */
typedef struct {
    uint64_t ready, done, consumed, bytes, site, pad[3];
} tf_ds_coll_slot;
TF_DS_ASSERT(sizeof(tf_ds_coll_slot) == 64, "tf_ds_coll_slot size");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, ready) == 0, "ready");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, done) == 8, "done");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, consumed) == 16, "consumed");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, bytes) == 24, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, site) == 32, "site");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, pad) == 40, "pad");

#define TF_DS_COLL_MAX_SLOTS 16
typedef struct {
    uint32_t abort, pad0;
    uint64_t seq;
    uint32_t staged, collected;
    uint64_t pad1[5];
    tf_ds_coll_slot slot[TF_DS_COLL_MAX_SLOTS];
} tf_ds_coll_shared;
TF_DS_ASSERT(sizeof(tf_ds_coll_shared) == 64 + TF_DS_COLL_MAX_SLOTS * 64, "tf_ds_coll_shared size");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, abort) == 0, "abort");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad0) == 4, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, seq) == 8, "seq");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, staged) == 16, "staged");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, collected) == 20, "collected");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad1) == 24, "pad1");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, slot) == 64, "slot");

#undef TF_DS_ASSERT
