// TP2 decode. Keep all members of an expert in one block so even a shared
// expert reads each weight tile just once. Publish up to four rows per pass.

namespace {
template<int K, int N, int LO, int capacity>
__device__ __forceinline__ void expert_dot(const _Float16* x, const uint32_t* t, int k2, int col, int split,
                                          uint32_t* stage, float* red, int count, float (&v)[(capacity + 3) / 4][4]) {
    constexpr bool batch = capacity > 1;
    constexpr int per = K == 5120 ? 20 : 18;
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    f32x8 acc[8] = {};
    constexpr int pitch = batch ? 4 * 128 : 128;
    auto scratch = red + wave * pitch;
#define STRIP(B) case B: { \
    auto tiles = t + col * 32 * (B); \
    constexpr int step = (N / 16) * 4 * (B); \
    const int start = (split * 4 + wave) * per; \
    if (capacity > 4 && count > 4) \
        strip_rows_part<B, 12, 8, 0>(tiles, step, start, per, x, count, stage, reinterpret_cast<uint4*>(scratch), lane, acc); \
    else if (batch && count > 1) \
        strip_rows_part<B, 4, 8, 0>(tiles, step, start, per, x, count, stage, reinterpret_cast<uint4*>(scratch), lane, acc); \
    else strip_tiles_1row<B>(tiles, step, start, per, x, stage, lane, acc); \
    break; \
}
    if constexpr (LO == 5) {
        // 1214 alternates 2.5-bit routed and 5-bit shared weights in one
        // launch. The host checks both masks, not just their extrema.
        switch (k2) {
            STRIP(5); STRIP(10);
            default: __builtin_trap();
        }
    } else {
        switch (k2) {
            STRIP(LO); STRIP(LO+1); STRIP(LO+2); STRIP(LO+3); STRIP(LO+4);
            default: __builtin_trap();
        }
    }
#undef STRIP
    const int h = lane / 16;
    // Keep reduction LDS bounded at four rows. All four waves contribute to
    // every output; no publisher can exit until the final LDS handoff.
#pragma unroll
    for (int base = 0; base < capacity; base += 4) {
        if (base >= count) break;
        if (base) __syncthreads();
        if (base + h < count) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                scratch[128 * h + 16 * j + lane % 16] = acc[j][base / 2];
                if (batch && base + h + 2 < count)
                    scratch[128 * (h + 2) + 16 * j + lane % 16] = acc[j][base / 2 + 1];
            }
        }
        __syncthreads();
        if (base + wave < count) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = wave * 128 + 4 * lane + j;
                float sum = red[c];
#pragma unroll
                for (int w = 1; w < 4; ++w) sum += red[w * pitch + c];
                v[base / 4][j] = sum;
            }
        }
    }
}

__device__ __forceinline__ bool completes(int* count, int target) {
    __threadfence();
    int last = 0;
    if (threadIdx.x % 32 == 0) {
        last = atomicAdd(count, 1) == target - 1;
        if (last) *count = 0;
    }
    if (!__shfl(last, 0, 32)) return false;
    __threadfence();
    return true;
}

template<bool gate, bool batch, int slots>
__device__ __forceinline__ void publish(float (&v)[4], float* z, int rows, int e, int u, int p,
                                        int slice, int col, const int* count, const tf_ds_exl3_decode_epi& ep) {
    constexpr int N = gate ? 1152 : 5120, cols = N / 128;
    const int lane = threadIdx.x % 32, n = col * 128 + lane * 4;
    const int places = rows * slots;
    const int row = batch ? p / slots : 0;
    if constexpr (gate) {
        float* base = z + p * N + n;
#pragma unroll
        for (int j = 0; j < 4; ++j) base[slice * places * N + j] = v[j];
        if (!completes(reinterpret_cast<int*>(ep.cnt) + (batch ? p : u) * cols + col, 8)) return;
        float g[4] = {}, a[4] = {};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[j] += ld_cg(base + s * places * N + j);
                a[j] += ld_cg(base + (s + 4) * places * N + j);
            }
        }
        gateup_act(g, a, lane, reinterpret_cast<const __half*>(ep.svh_g), reinterpret_cast<const __half*>(ep.svh_u),
                   reinterpret_cast<const __half*>(ep.suh_d), e, N, n, ep.limit, 1,
                   reinterpret_cast<__half*>(ep.xd) + p * N + n);
    } else {
        fwht128(v, lane);
        float* y = reinterpret_cast<float*>(ep.y) + n;
        auto scale = reinterpret_cast<const __half*>(ep.svh_d) + e * N + n;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[p * N + j] = v[j] * HAD_SCALE * __half2float(scale[j]);
        if (!completes(reinterpret_cast<int*>(ep.cnt) + row * cols + col, batch ? slots : *count)) return;
        float sum[4] = {};
#pragma unroll
        for (int q = 0; q < slots; ++q) {
            const int slot = row * slots + q;
            float w = reinterpret_cast<const float*>(ep.wts)[slot];
#pragma unroll
            for (int j = 0; j < 4; ++j) sum[j] = fmaf(w, ld_cg(y + slot * N + j), sum[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) reinterpret_cast<float*>(ep.out)[row * N + n + j] = sum[j];
    }
}

template<bool gate, int LO, int capacity, int slots = 7>
__device__ __forceinline__ void expert(const __half* x0, const __half* x1, const int64_t* t0, const int64_t* t1,
               const int* bits0, const int* bits1, const int* ids, const int* count, const int* members,
               float* z, int rows, const tf_ds_exl3_decode_epi& ep) {
    constexpr bool batch = capacity > 1;
    constexpr int K = gate ? 5120 : 1152, N = gate ? 1152 : 5120;
    constexpr int cols = N / 128, units = gate ? 8 * cols : cols;
    // Each wave stages eight tiles of 4*K2 words; DSpark's shared expert is K2=12.
    constexpr int max_k2 = LO + 4 > 10 ? LO + 4 : 10;
    __shared__ uint32_t stage[4][32 * max_k2];
    __shared__ __attribute__((aligned(16))) float red[4 * (batch ? 4 : 1) * 128];
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int linear = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const int u = *count - 1 - linear / units;
    if (u < 0) return;
    // At most one pick of this expert per row. Read its member list once
    // per wave, then broadcast each row to its dot and publishing lanes.
    const int code = lane < rows ? members[u * rows + lane] : -1;
    const int member = batch ? member_p(code, slots) : members[u];
    const int size = batch ? __popc(__ballot(member >= 0)) : 1;
    const int src = batch ? __shfl(member, min(lane / 2, size - 1), 32) : member;
    const int e = ids[u];
    const int job = linear % units, col = job % cols, slice = job / cols;
    auto x = reinterpret_cast<const _Float16*>(slice < 4 ? x0 : x1) + src * K;
    auto t = reinterpret_cast<const uint32_t*>((slice < 4 ? t0 : t1)[e]);
    int k2 = (slice < 4 ? bits0 : bits1)[e];
    float v[(capacity + 3) / 4][4];
    expert_dot<K, N, LO, capacity>(x, t, k2, col, slice % 4, stage[wave], red, size, v);
#pragma unroll
    for (int i = 0; i < (capacity + 3) / 4; ++i) {
        const int index = i * 4 + wave;
        if (index >= size) break;
        const int p = batch ? __shfl(member, index, 32) : member;
        publish<gate, batch, slots>(v[i], z, rows, e, u, p, slice, col, count, ep);
    }
}
} // namespace

#define EXPERT(NAME, GATE, LO, CAP, ...) \
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(1, 5))) void __launch_bounds__(128) NAME( \
    const __half* x0, const __half* x1, const int64_t* t0, const int64_t* t1, const int* bits0, const int* bits1, \
    const int* ids, const int* count, const int* members, float* z, int K, int N, int P, int SK, int rows, int slots, tf_ds_exl3_decode_epi ep) { \
    expert<GATE, LO, CAP __VA_OPT__(,) __VA_ARGS__>(x0, x1, t0, t1, bits0, bits1, ids, count, members, z, CAP == 1 ? 1 : rows, ep); \
}
EXPERT(native_gate4, true, 4, 1)
EXPERT(native_down4, false, 4, 1)
EXPERT(native_gate5, true, 5, 1)
EXPERT(native_down5, false, 5, 1)
EXPERT(native_gate6, true, 6, 1)
EXPERT(native_down6, false, 6, 1)
EXPERT(batch_gate4, true, 4, 4)
EXPERT(batch_down4, false, 4, 4)
EXPERT(batch_gate5, true, 5, 4)
EXPERT(batch_down5, false, 5, 4)
EXPERT(batch_gate6, true, 6, 4)
EXPERT(batch_down6, false, 6, 4)
EXPERT(wide_gate4, true, 4, 12)
EXPERT(wide_down4, false, 4, 12)
EXPERT(wide_gate5, true, 5, 12)
EXPERT(wide_down5, false, 5, 12)
EXPERT(wide_gate6, true, 6, 12)
EXPERT(wide_down6, false, 6, 12)
// DSpark: three routed experts and one shared, five rows per stream.
EXPERT(draft_gate8, true, 8, 12, 4)
EXPERT(draft_down8, false, 8, 12, 4)
#undef EXPERT
