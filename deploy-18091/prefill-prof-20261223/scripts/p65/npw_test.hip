#define TF_DS_HELPERS_ONLY
#include "exl3.hip"
#include "exl3_pf.hip"
#undef TF_DS_HELPERS_ONLY

extern "C" __global__ __launch_bounds__(256)
void native_pf_place_w(tf_ds_exl3_pf_args x) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, e = blockIdx.x;
    const auto meta = gp<const int>(x.meta);
    const int start = meta[e], n = meta[e + 1] - start;
    if (!n) return;
    const int limit = x.r * x.slots, groups = (limit + 255) / 256;
    const auto ids = gp<const int>(x.ids);
    auto order = gp<int>(x.order);
    __shared__ int totals[8];
    uint64_t hits0 = 0, hits1 = 0;
#pragma unroll 4
    for (int j = 0; j < 64; ++j) {
        if (j < groups) {
            const int p = (wave * groups + j) * 32 + lane;
            if (p < limit && ids[p] == e) hits0 |= uint64_t(1) << j;
        }
        if (j + 64 < groups) {
            const int jj = j + 64;
            const int p = (wave * groups + jj) * 32 + lane;
            if (p < limit && ids[p] == e) hits1 |= uint64_t(1) << j;
        }
    }
    int count = __popcll(hits0) + __popcll(hits1);
    for (int d = 16; d; d >>= 1) count += __shfl_xor(count, d);
    if (!lane) totals[wave] = count;
    __syncthreads();
    int pos = start;
    for (int i = 0; i < wave; ++i) pos += totals[i];
#pragma unroll 1
    for (int j = 0; j < groups; ++j) {
        uint64_t h = j < 64 ? hits0 : hits1;
        int jb = j & 63;
        const bool hit = (h >> jb) & 1;
        const unsigned mask = __ballot(hit);
        if (hit) order[pos + __popc(mask & ((1u << lane) - 1))] = (wave * groups + j) * 32 + lane;
        pos += __popc(mask);
    }

    const int nj = (n + 63) / 64, first = meta[1025 + e];
    auto jobs = gp<int>(x.jobs);
    for (int j = threadIdx.x; j < nj; j += 256) {
        const int tiles = (n + 15) / 16, base = tiles / nj, rem = tiles % nj;
        const int off = 16 * (j * base + min(j, rem));
        const int t = (first + j) * 3;
        jobs[t] = e;
        jobs[t + 1] = start + off;
        jobs[t + 2] = min(n - off, 16 * (base + (j < rem)));
    }
}
