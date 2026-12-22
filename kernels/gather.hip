// Decode's in-place gather: one block owns the whole slot, so there is no
// grid rendezvous, no last-block counters and no separate collect launch.
// The CPU proxy still validates both completions and the trailer before done.
// Two aligned vectors per thread for 20 KiB; the helper also handles
// unaligned addresses. More waves start costing more in barriers.
extern "C" __global__ void __launch_bounds__(640) gather_inline(
        tf_ds_coll_shared* s, const uint8_t* send, uint8_t* tx, const uint8_t* rx, uint8_t* peer,
        uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint32_t site, uint64_t deadline_ticks) {
    __shared__ uint64_t generation;
    __shared__ int go;
    if (threadIdx.x == 0) {
        go = 0;
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
        generation = q;
        auto& slot = s->slot[q % nslot];
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t prev = __hip_atomic_load(&slot.consumed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (q <= nslot || prev >= q - nslot) { go = 1; break; }
            if (wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (!go) return;
    const uint64_t q = generation;
    const uint32_t index = q % nslot;
    auto& slot = s->slot[index];
    tf_ds_coll_copy(tx + index * slot_bytes, send, bytes);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        slot.bytes = bytes;
        slot.site = site;
        __hip_atomic_store(&s->seq, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot.ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        go = 0;
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t done = __hip_atomic_load(&slot.done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (done == q) { go = 1; break; }
            if (done > q || wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (!go) return;
    tf_ds_coll_copy(peer, rx + index * slot_bytes, bytes);
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_store(&slot.consumed, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One thread publishes an in-place projection after its producer on this stream.
// The high site word distinguishes registered rows from ordinary staged slots.
extern "C" __global__ void __launch_bounds__(32) direct_stage(tf_ds_coll_shared* s, uint64_t bytes,
        uint64_t offset, uint64_t stride, uint64_t deadline, uint32_t nslot, uint32_t site) {
    if (threadIdx.x != 0) return;
    const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
    auto& slot = s->slot[q % nslot];
    const uint64_t start = wall_clock64();
    while (!tf_ds_coll_aborted(s)) {
        if (q <= nslot || __hip_atomic_load(&slot.consumed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= q - nslot) {
            __threadfence_system();
            slot.bytes = bytes;
            slot.site = (1ULL << 32) | site;
            slot.pad[0] = offset;
            slot.pad[1] = stride;
            __hip_atomic_store(&s->seq, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&slot.ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
        if (wall_clock64() - start >= deadline) { tf_ds_coll_fail(s); return; }
        __builtin_amdgcn_s_sleep(1);
    }
}
