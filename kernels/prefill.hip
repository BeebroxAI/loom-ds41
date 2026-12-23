// TP2 prompt experts. Reuse the kit's sorted assignment and job layouts so
// rotation, down projection and the ordered fp32 combine stay unchanged.
#include "exl3_pf.hip"

// One block per expert. The eight waves scan consecutive ranges of the
// original picks, then concatenate their ballot results in wave order.
// Host dispatch limits the input to 32768 picks (128 ballots per wave in two 64-bit masks). Verified bit-exact
// against kit place on random routing at r = 100, 2048, 3000 and 4096 (microbench /tmp/p6p5/test_npw).
extern "C" __global__ __launch_bounds__(256)
void native_pf_place(tf_ds_exl3_pf_args x) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, e = blockIdx.x;
    const auto meta = gp<const int>(x.meta);
    const int start = meta[e], n = meta[e + 1] - start;
    if (!n) return;
    const int limit = x.r * x.slots, groups = (limit + 255) / 256;
    const auto ids = gp<const int>(x.ids);
    auto order = gp<int>(x.order);
    __shared__ int totals[8];
    // Two scalar 64-bit masks cover up to 128 groups without stack arrays; both hold zero for unused groups.
    uint64_t hits0 = 0, hits1 = 0;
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
        const uint64_t h = j < 64 ? hits0 : hits1;
        const bool hit = (h >> (j & 63)) & 1;
        const unsigned mask = __ballot(hit);
        if (hit)
            order[pos + __popc(mask & ((1u << lane) - 1))] = (wave * groups + j) * 32 + lane;
        pos += __popc(mask);
    }

    // Keep count_body's ceil(n/64) jobs but balance whole WMMA tiles:
    // only the last job can have a partially occupied 16-row tile.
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

// Single-buffer activation staging lets one launch cover all 1..64-row jobs.
#define PF_GATE(NAME, K2) \
extern "C" __global__ __launch_bounds__(256) void NAME(tf_ds_exl3_pf_args x) { \
    auto a = view_of(x); \
    a.H = a.xld = 5120; \
    a.I = 1152; \
    pfmoe::gu_body<K2, 64>(a); \
}
PF_GATE(native_pf_gate4, 4)
PF_GATE(native_pf_gate6, 6)
#undef PF_GATE

// Supply the missing K2=5 entries via the companion. Use the same job
// layout for regular, split and joint prefill; shared K2=10 stays in the kit.
#define PF_HALF(NM) \
extern "C" __global__ __launch_bounds__(256) void native_pf_gate5_##NM(tf_ds_exl3_pf_args x) { \
    pfmoe::gu_body<5, NM>(view_of(x)); \
} \
extern "C" __global__ __launch_bounds__(256) void native_pf_down5_##NM(tf_ds_exl3_pf_args x) { \
    pfmoe::down_body<5, NM>(view_of(x)); \
}
PF_HALF(64)
PF_HALF(128)
#undef PF_HALF
#undef AS1
