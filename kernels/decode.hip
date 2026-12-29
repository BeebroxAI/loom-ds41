// TP2 companions to the deployed kit. Reuse its trellis decoder,
// Hadamard, rounding, RoPE and chained rotation; only the schedule changes.
#define TF_DS_HELPERS_ONLY
#include "exl3.hip"
#include "coll.hip"
#include "prefill.hip"
#undef TF_DS_HELPERS_ONLY
#include "gather.hip"
#include "experts.hip"
#include "greedy.hip"
#include "index.hip"

// Single-row ratio-two KV update. The 64-row positional ring starts on a
// pair boundary. Forward this row directly to compress2; only read its mate.
extern "C" __global__ void __launch_bounds__(128)
kv_pair(const float4* kv, const float4* score, const int64_t* slot,
        float4* raw_kv, float4* raw_score, float4* pair_kv, float4* pair_score) {
    const int64_t row = *slot;
    const int col = threadIdx.x;
    const int dst = (row & 1) * 128 + col;
    const int64_t mate = (row ^ 1) * 128 + col;
    const float4 k = kv[col], s = score[col];
    pair_kv[dst ^ 128] = raw_kv[mate];
    pair_score[dst ^ 128] = raw_score[mate];
    raw_kv[row * 128 + col] = pair_kv[dst] = k;
    raw_score[row * 128 + col] = pair_score[dst] = s;
}

namespace {
__device__ __forceinline__ const tf_ds_exl3_glayer& block_layer(const tf_ds_exl3_gargs& args) {
    int li = 0;
#pragma unroll
    for (int i = 1; i < TF_DS_EXL3_GMAX; ++i)
        if (i < args.n && (int)blockIdx.x >= args.l[i].first) li = i;
    return args.l[li];
}

template<int WK, int SK>
__device__ __forceinline__ void project(const tf_ds_exl3_gargs& args) {
    constexpr int K2 = 10;
    __shared__ uint32_t stage[WK][32 * K2];
    __shared__ float red[WK][128];
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const auto& l = block_layer(args);
    // Neighboring blocks read consecutive K ranges of the same strip.
    const int b = blockIdx.x - l.first;
    const int nb = b / SK, split = b % SK;
    const int per = l.K / (16 * WK * SK);
    const int start = (split * WK + wave) * per;
    const auto tiles = reinterpret_cast<const uint32_t*>(l.T) + nb * l.stride_nb;
    f32x8 acc[8] = {};
    strip_tiles_1row<K2>(tiles, 32 * K2, start, per, reinterpret_cast<const _Float16*>(l.xh), stage[wave], lane, acc);
    if (lane < 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) red[wave][16 * j + lane] = acc[j][0];
    }
    __syncthreads();
    // One wave owns all 128 columns, including the split handoff. No other
    // wave touches Z, so the counter requires no cross-wave barrier.
    if (wave) return;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 4 * lane + j;
        v[j] = red[0][c];
#pragma unroll
        for (int w = 1; w < WK; ++w) v[j] += red[w][c];
    }
    if constexpr (SK > 1) {
        float* z = reinterpret_cast<float*>(l.Z) + nb * 128 + 4 * lane;
        int* count = reinterpret_cast<int*>(l.counters) + nb;
#pragma unroll
        for (int j = 0; j < 4; ++j) z[split * l.N + j] = v[j];
        __threadfence();
        int last = 0;
        if (!lane) last = atomicAdd(count, 1) == SK - 1;
        if (!__shfl(last, 0, 32)) return;
        __threadfence();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = ld_cg(z + j);
#pragma unroll
            for (int s = 1; s < SK; ++s) v[j] += ld_cg(z + s * l.N + j);
        }
        if (!lane) *count = 0;
    }
    finish_store(l, v, lane, 0, nb * 128);
}

// Two DSpark streams have ten rows, with up to twelve in the verifier.
// Decode all eight tiles together instead of traversing K twice for four
// tiles each. Only the LDS reduction is batched; retain the kit's sum order.
template<int K2, int WK, int SK, int rows>
__device__ __forceinline__ void project_wide(const tf_ds_exl3_gargs& args) {
    static_assert(rows <= WK && rows % 2 == 0);
    __shared__ __attribute__((aligned(16))) uint32_t stage[WK][32 * K2];
    __shared__ __attribute__((aligned(16))) float red[WK][rows][128];
    __shared__ int last;
    const auto& l = block_layer(args);
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, h = lane / 16;
    const int b = blockIdx.x - l.first, nb = b / SK, split = b % SK;
    const int per = l.K / (16 * WK * SK);
    const auto tiles = reinterpret_cast<const uint32_t*>(l.T) + nb * l.stride_nb;
    const auto x = reinterpret_cast<const _Float16*>(l.xh) + min(lane / 2, args.M - 1) * l.K;
    auto z = reinterpret_cast<float*>(l.Z);
    f32x8 acc[8] = {};
    strip_rows_part<K2, 12, 8, 0>(tiles, 32 * K2, (split * WK + wave) * per, per, x, args.M,
                                   stage[wave], reinterpret_cast<uint4*>(red[wave]), lane, acc);
#pragma unroll
    for (int base = 0; base < 12; base += rows) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < rows && base + j < 12; j += 2) {
            if (base + j + h >= args.M) continue;
#pragma unroll
            for (int a = 0; a < 8; ++a)
                red[wave][j + h][a * 16 + lane % 16] = acc[a][(base + j) / 2];
        }
        __syncthreads();
        const int row = base + wave;
        if (wave >= rows || row >= args.M) continue;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * lane + j;
            v[j] = red[0][wave][c];
#pragma unroll
            for (int w = 1; w < WK; ++w) v[j] += red[w][wave][c];
        }
        if constexpr (SK == 1) {
            finish_store(l, v, lane, row, nb * 128);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                z[(split * args.M + row) * l.N + nb * 128 + 4 * lane + j] = v[j];
        }
    }
    if constexpr (SK > 1) {
        // All waves publish before this block signals completion of its split.
        auto counter = reinterpret_cast<int*>(l.counters) + nb;
        __threadfence();
        __syncthreads();
        if (!threadIdx.x) last = atomicAdd(counter, 1) == SK - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        for (int row = wave; row < args.M; row += WK) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto at = z + row * l.N + nb * 128 + 4 * lane + j;
                v[j] = ld_cg(at);
#pragma unroll
                for (int s = 1; s < SK; ++s) v[j] += ld_cg(at + s * args.M * l.N);
            }
            finish_store(l, v, lane, row, nb * 128);
        }
        if (!threadIdx.x) *counter = 0;
    }
}
} // namespace

// Keep concurrent strips bounded: higher residency hurts the output projections.
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(1, 5))) void __launch_bounds__(128)
attn_w4_s8(tf_ds_exl3_gargs args) { project<4, 8>(args); }
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(1, 5))) void __launch_bounds__(256)
attn_w8_s1(tf_ds_exl3_gargs args) { project<8, 1>(args); }

extern "C" __global__ void __launch_bounds__(256)
wide_k12_w8_s1(tf_ds_exl3_gargs args) { project_wide<12, 8, 1, 8>(args); }
extern "C" __global__ void __launch_bounds__(256)
wide_k10_w8_s1(tf_ds_exl3_gargs args) { project_wide<10, 8, 1, 4>(args); }
extern "C" __global__ void __launch_bounds__(128)
wide_k10_w4_s8(tf_ds_exl3_gargs args) { project_wide<10, 4, 8, 4>(args); }

#include "dense_f16.hip"
#include "lora.hip"
#include "workspace.hip"
#include "vision_wmma.hip"
