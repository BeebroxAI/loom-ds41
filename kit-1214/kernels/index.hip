// Same bf16 fragments, K loop and even/odd head sums as the dense prompt
// indexer. Decode instead pairs heads 16 apart before a butterfly sum.
#define TF_DS_INDEX_HELPERS_ONLY
#include "aux_index.hip"
#undef TF_DS_INDEX_HELPERS_ONLY

namespace {
__device__ inline tf_bf16x16 unpack16(tf_u32x4 packed, unsigned exponent, bool upper) {
    uint32_t words[8];
    const uint32_t offset = ((exponent - 127u) << 7) & 0xffffu;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = upper ? packed[i] >> 4 : packed[i];
        if (exponent >= 2 && exponent <= 252) {
            fp4x4_e8(c, offset | (offset << 16), words[2*i], words[2*i+1]);
        } else {
            const float scale = __uint_as_float(exponent << 23);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t pair = c >> (16 * j);
                words[2*i+j] = bf16_exact(e2m1(pair & 15u) * scale) |
                    (bf16_exact(e2m1((pair >> 8) & 15u) * scale) << 16);
            }
        }
    }
    tf_bf16x16 v;
    __builtin_memcpy(&v, words, sizeof(v));
    return v;
}
} // namespace

// Decode uses the transposed wave layout of _index_score. Keep its exact
// multiply/FMA order: changing which product rounds first can flip top-512.
// Four waves process a whole 64-key tile; null maxima requests plain scores.
extern "C" __global__ __launch_bounds__(128) void decode_index(
    const TF_GLOBAL __bf16* q, const TF_GLOBAL tf_u32x4* codes, const TF_GLOBAL uint8_t* scales,
    const TF_GLOBAL uint16_t* weights, const int64_t* vis, const int64_t* base, int n,
    void* out, int64_t* maxima) {
    const int row = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32, h = lane % 16;
    const int first = blockIdx.x * 64, start = first + wave * 16;
    const int visible = vis[row], tile = row * (n / 64) + blockIdx.x;
    if (first >= visible) {
        if (maxima) {
            if (!threadIdx.x) maxima[tile] = INT64_MIN;
        } else if (threadIdx.x < 64) {
            static_cast<float*>(out)[row * n + first + threadIdx.x] = -__builtin_inff();
        }
        return;
    }
    const int key = base[row] + min(start + h, visible - 1);
    tf_f32x8 a = {}, b = {};
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const auto k = unpack16(codes[key * 4 + step % 4], scales[key * 4 + step / 2], step >= 4);
        const auto* p = q + (row * 32 + h) * 128 + step * 16;
        a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k, frag_g(p), a);
        b = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k, frag_g(p + 16 * 128), b);
    }
    const auto* w = weights + row * 32 + h;
    const float lo = __uint_as_float(uint32_t(w[0]) << 16);
    const float hi = __uint_as_float(uint32_t(w[16]) << 16);
    float result = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // The kit's DEAD_PAD specialization contracts the high head on
        // even accumulator elements; its scores-only version never does.
        const float x = fmaxf(a[i], 0.f), y = fmaxf(b[i], 0.f);
        float s = maxima && !(i & 1) ? fmaf(y, hi, x * lo) : fmaf(x, lo, y * hi);
#pragma unroll
        for (int d = 8; d; d >>= 1) s += __shfl_xor(s, d, 32);
        if (h == i) result = s;
    }
    // One contiguous store per wave, rather than eight two-lane stores.
    int64_t best = INT64_MIN;
    if (h < 8) {
        const int t = start + 2*h + lane / 16;
        if (t >= visible) result = -__builtin_inff();
        if (maxima) {
            best = score_key(result, t);
            static_cast<int64_t*>(out)[row * n + t] = best;
        } else static_cast<float*>(out)[row * n + t] = result;
    }
    if (maxima) {
        __shared__ int64_t partial[4];
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const int64_t x = __shfl_xor(best, d, 32);
            best = best > x ? best : x;
        }
        if (!lane) partial[wave] = best;
        __syncthreads();
        if (!threadIdx.x) {
            for (int i = 1; i < 4; ++i) best = best > partial[i] ? best : partial[i];
            maxima[tile] = best;
        }
    }
}

// A wave scores two selected eight-key blocks. Keep the original absolute
// column in the key: equal scores must favor the earlier context position.
extern "C" __global__ __launch_bounds__(128) void sparse_index(
    const TF_GLOBAL __bf16* q, const TF_GLOBAL tf_u32x4* codes, const TF_GLOBAL uint8_t* scales,
    const TF_GLOBAL uint16_t* weights, const int64_t* vis, int n, const int32_t* blocks, int64_t* keys) {
    const int row = blockIdx.y, lane = threadIdx.x & 31, col = lane & 15;
    const int pos = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + col;
    const int block = blocks[row * 2048 + pos / 8];
    const int t = block * 8 + (pos & 7);
    const bool live = block >= 0 && t < n && t < vis[row];
    const int key = live ? t : 0;
    tf_f32x8 a = {}, b = {};
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const auto k = unpack16(codes[key * 4 + step % 4], scales[key * 4 + step / 2], step >= 4);
        const auto* p = q + (row * 32 + col) * 128 + step * 16;
        a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_g(p), k, a);
        b = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_g(p + 16 * 128), k, b);
    }
    float score = 0.f;
    const auto* w = weights + row * 32 + lane / 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) score += fmaxf(a[i], 0.f) * __uint_as_float(uint32_t(w[2*i]) << 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) score += fmaxf(b[i], 0.f) * __uint_as_float(uint32_t(w[16+2*i]) << 16);
    score += __shfl_xor(score, 16, 32);
    if (lane < 16) keys[row * 16384 + pos] = live ? score_key(score, t) : INT64_MIN;
}

// One row per group. Stripe hot exponent bins over eight LDS banks, then
// find the cutoff with a wave scan. Stop once the boundary bin is wholly
// selected; only exact score ties need the inverted column digits.
extern "C" __global__ __launch_bounds__(1024) void index_topk(
    const float* scores, int64_t stride, int n, int k, const int64_t* vis, int64_t* out) {
    __shared__ unsigned hist[256][8];
    __shared__ int cols[2048], count, want, done;
    __shared__ uint64_t cutoff, mask;
    const int tid = threadIdx.x;
    const float* row = scores + blockIdx.x * stride;
    if (!tid) {
        cutoff = mask = 0;
        want = k;
        count = done = 0;
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid / 8][tid % 8] = hist[128 + tid / 8][tid % 8] = 0;
        __syncthreads();
        const uint64_t prefix = cutoff, used = mask;
        for (int i = tid; i < n; i += 1024) {
            const uint64_t key = uint64_t(score_key(row[i], i)) ^ (1ull << 63);
            if ((key & used) == prefix) atomicAdd(&hist[(key >> shift) & 255][tid % 8], 1u);
        }
        __syncthreads();
        if (tid < 256) {
            unsigned total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) total += hist[tid][j];
            hist[tid][0] = total;
        }
        __syncthreads();
        if (tid < 32) {
            unsigned bins[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bins[j] = hist[255 - 8 * tid - j][0];
                sum += bins[j];
            }
            unsigned inclusive = sum;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const unsigned prev = __shfl_up(inclusive, d, 32);
                if (tid >= d) inclusive += prev;
            }
            int left = want - int(inclusive - sum);
            if (left > 0 && left <= int(sum)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (left <= int(bins[j])) {
                        cutoff = prefix | (uint64_t(255 - 8 * tid - j) << shift);
                        mask = used | (255ull << shift);
                        want = left;
                        done = left == int(bins[j]);
                        break;
                    }
                    left -= int(bins[j]);
                }
            }
        }
        __syncthreads();
        if (done) break;
    }
    for (int i = tid; i < n; i += 1024) {
        const uint64_t key = uint64_t(score_key(row[i], i)) ^ (1ull << 63);
        if (key >= cutoff) cols[atomicAdd(&count, 1)] = i;
    }
    // k is 512 or 2048. Each thread owns both sides of one comparator.
    for (int width = 2; width <= k; width *= 2) {
        for (int d = width / 2; d; d /= 2) {
            __syncthreads();
            if (tid < k / 2) {
                const int i = 2 * tid - (tid & (d - 1));
                const int x = cols[i], y = cols[i + d];
                if ((x > y) == ((i & width) == 0)) {
                    cols[i] = y;
                    cols[i + d] = x;
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < k; i += 1024)
        out[blockIdx.x * k + i] = cols[i] < vis[blockIdx.x] ? cols[i] : -1;
}

// The source has already selected the 2048 blocks with the largest maxima.
// A global top-512 key can have at most 511 better block maxima (including
// earlier blocks tied on score), plus at most one block pinned for recency.
// Reuse that selection instead of pruning another set of 64-key tiles.
extern "C" __global__ __launch_bounds__(256) void pool_keys(
    const float* score, int n, const int32_t* blocks, int64_t* keys) {
    const int row = blockIdx.y, pos = blockIdx.x * 256 + threadIdx.x;
    const int block = blocks[row * 2048 + pos / 8];
    const int t = block * 8 + (pos & 7);
    keys[row * 16384 + pos] = block >= 0 && t < n ? score_key(score[row * n + t], t) : INT64_MIN;
}
