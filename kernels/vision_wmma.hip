// The vision tower's linear and attention on the matrix units (v_wmma_f32_16x16x16_f16): fp16 operands, fp32 sums.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

namespace vitw {
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
#define VW_AS1 __attribute__((address_space(1)))
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ld4(const VW_AS1 u32x4* p, int64_t i) { const u32x4 v = p[i]; return make_uint4(v.x, v.y, v.z, v.w); }

__device__ __forceinline__ f32x8 wmma(const f16x16& a, const f16x16& b, const f32x8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t to_bf(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint32_t pack(float lo, float hi) {  // two fp16, saturated (a picture's activations stay far inside)
    const _Float16 a = (_Float16)fminf(fmaxf(lo, -65504.f), 65504.f), b = (_Float16)fminf(fmaxf(hi, -65504.f), 65504.f);
    return (uint32_t)__builtin_bit_cast(uint16_t, a) | ((uint32_t)__builtin_bit_cast(uint16_t, b) << 16);
}
__device__ __forceinline__ uint32_t bf2_to_f16(uint32_t w) { return pack(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u)); }
__device__ __forceinline__ uint32_t bf2_to_f16_w(uint32_t w) {  // a weight: |w| < 7
    return (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)__uint_as_float(w << 16)) | ((uint32_t)__builtin_bit_cast(uint16_t, (_Float16)__uint_as_float(w & 0xFFFF0000u)) << 16);
}
__device__ __forceinline__ uint32_t swap_half(uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false); }
__device__ __forceinline__ float swap_half(float v) { return __uint_as_float(swap_half(__float_as_uint(v))); }
__device__ __forceinline__ f16x16 frag(const uint32_t* p) {  // 16 halves of LDS
    const uint4 lo = reinterpret_cast<const uint4*>(p)[0], hi = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    f16x16 a;
    __builtin_memcpy(&a, w, 32);
    return a;
}

// y [M, O] = bf16(x [M, K] . w [O, K]^T + bias): a block of 8 waves on 256 rows x 128 outputs, a wave on 4 x 4 tiles.
constexpr int BM = 256, BO = 128, BK = 32, RB = 4, CB = 4;

extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_linear_wmma(const uint16_t* x_, const uint16_t* w_, const uint16_t* bias, uint16_t* y, int32_t M, int32_t O, int32_t K) {
    __shared__ __attribute__((aligned(16))) uint32_t As[2][BM][BK / 2];
    __shared__ __attribute__((aligned(16))) uint32_t Bs[2][BO][BK / 2];
    const VW_AS1 u32x4* x = (const VW_AS1 u32x4*)x_;
    const VW_AS1 u32x4* w = (const VW_AS1 u32x4*)w_;
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, col = lane & 15, wr = wave >> 1, wc = wave & 1;
    // waves: 4 row groups of 64 rows x 2 output groups of 64
    const int o0 = blockIdx.x * BO, m0 = blockIdx.y * BM;
    f32x8 acc[RB][CB];
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
        for (int j = 0; j < CB; ++j) acc[i][j] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    // a k chunk: 32 halves a row = 4 uint4; rows 256 + 128 = 384 x 4 = 1536 loads = 6 a thread
    constexpr int LA = BM * 4 / 256, LB = BO * 4 / 256;
    const int NC = (K + BK - 1) / BK, K8 = K / 8;
    uint4 ra[LA], rb[LB];
    auto load = [&](int c) {
#pragma unroll
        for (int u = 0; u < LA; ++u) {
            const int e = t + u * 256, r = e >> 2, q = c * 4 + (e & 3);
            ra[u] = (m0 + r < M && q < K8) ? ld4(x, (int64_t)(m0 + r) * K8 + q) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < LB; ++u) {
            const int e = t + u * 256, r = e >> 2, q = c * 4 + (e & 3);
            rb[u] = (o0 + r < O && q < K8) ? ld4(w, (int64_t)(o0 + r) * K8 + q) : make_uint4(0, 0, 0, 0);
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int u = 0; u < LA; ++u) {
            const int e = t + u * 256;
            reinterpret_cast<uint4*>(&As[b][e >> 2][0])[e & 3] = make_uint4(bf2_to_f16(ra[u].x), bf2_to_f16(ra[u].y), bf2_to_f16(ra[u].z), bf2_to_f16(ra[u].w));
        }
#pragma unroll
        for (int u = 0; u < LB; ++u) {
            const int e = t + u * 256;
            reinterpret_cast<uint4*>(&Bs[b][e >> 2][0])[e & 3] = make_uint4(bf2_to_f16_w(rb[u].x), bf2_to_f16_w(rb[u].y), bf2_to_f16_w(rb[u].z), bf2_to_f16_w(rb[u].w));
        }
    };
    load(0);
    store(0);
    if (NC > 1) load(1);
    __syncthreads();
    for (int c = 0; c < NC; ++c) {
        const int b = c & 1;
        if (c + 1 < NC) {
            store(b ^ 1);
            if (c + 2 < NC) load(c + 2);
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            f16x16 B[CB];
#pragma unroll
            for (int j = 0; j < CB; ++j) B[j] = frag(&Bs[b][wc * 64 + j * 16 + col][kk * 8]);
#pragma unroll
            for (int i = 0; i < RB; ++i) {
                const f16x16 A = frag(&As[b][wr * 64 + i * 16 + col][kk * 8]);
#pragma unroll
                for (int j = 0; j < CB; ++j) acc[i][j] = wmma(A, B[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < CB; ++j) {
        const int o = o0 + wc * 64 + j * 16 + col;
        if (o >= O) continue;
        const float bv = bias ? bf(bias[o]) : 0.f;
#pragma unroll
        for (int i = 0; i < RB; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + wr * 64 + i * 16 + 2 * r + (lane >> 4);
                if (m < M) y[(int64_t)m * O + o] = to_bf(acc[i][j][r] + bv);
            }
    }
}

// qkv bf16 [N, 3072] -> fp16 by head: q, k [head][row][64] rotated, vt [head][row / 16][64][16] (v transposed in tiles
// of 16 rows); rows N .. np are zero. One thread a pair of values.
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_qkv_wmma(const uint16_t* qkv, const float* cosv, const float* sinv, uint16_t* out, int32_t N, int32_t np) {
    const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;  // [row][part 3][head 16][j 32]
    if (idx >= (int64_t)np * 3 * 512) return;
    const int j = idx & 31, h = (idx >> 5) & 15, part = (idx >> 9) % 3, n = (int)((idx >> 9) / 3);
    float a = 0.f, b = 0.f;
    if (n < N) {
        const uint16_t* v = qkv + (int64_t)n * 3072 + part * 1024 + h * 64;
        a = bf(v[j]);
        b = bf(v[j + 32]);
        if (part < 2) {
            const float c = cosv[(int64_t)n * 32 + j], s = sinv[(int64_t)n * 32 + j], x1 = a, x2 = b;
            a = x1 * c - x2 * s;
            b = x2 * c + x1 * s;
        }
    }
    const uint32_t p = pack(a, b);
    uint16_t* o = out + ((int64_t)part * 16 + h) * np * 64;
    if (part < 2) {
        o[(int64_t)n * 64 + j] = (uint16_t)p;
        o[(int64_t)n * 64 + j + 32] = (uint16_t)(p >> 16);
    } else {
        o += (int64_t)(n >> 4) * 1024;
        o[j * 16 + (n & 15)] = (uint16_t)p;
        o[(j + 32) * 16 + (n & 15)] = (uint16_t)(p >> 16);
    }
}

// attn [N, 1024] = softmax(q k^T / 8) v: a block a head and 256 rows, a wave on 32 of them, 64 keys at a time.
// Scores are k q^T: lane l then holds row l & 15's keys of one parity, so its partner's half makes P's fragment.
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_attention_wmma(const uint16_t* qkvh, uint16_t* attn, int32_t N, int32_t np) {
    constexpr int KB = 64, RW = 2;
    __shared__ __attribute__((aligned(16))) uint32_t Ks[2][KB][32];     // [key][d]
    __shared__ __attribute__((aligned(16))) uint32_t Vs[2][4][64][8];   // [16 keys][d][key]
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, col = lane & 15, half = lane >> 4;
    const int h = blockIdx.y, r0 = blockIdx.x * 256 + wave * 32;
    const int64_t hs = (int64_t)np * 64;
    const VW_AS1 u32x4* q = (const VW_AS1 u32x4*)(qkvh + h * hs);
    const VW_AS1 u32x4* k = (const VW_AS1 u32x4*)(qkvh + (16 + h) * hs);
    const VW_AS1 u32x4* v = (const VW_AS1 u32x4*)(qkvh + (32 + h) * hs);
    f16x16 Q[RW][4];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int r = r0 + i * 16 + col;
            const uint4 lo = r < np ? ld4(q, (int64_t)r * 8 + d * 2) : make_uint4(0, 0, 0, 0), hi = r < np ? ld4(q, (int64_t)r * 8 + d * 2 + 1) : make_uint4(0, 0, 0, 0);
            const uint32_t ww[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            __builtin_memcpy(&Q[i][d], ww, 32);
        }
    f32x8 out[RW][4];
    float mx[RW], sum[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        mx[i] = -1e30f;
        sum[i] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[i][j] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    }
    constexpr int L = KB * 8 / 256;  // uint4 a thread, of K and of V
    uint4 nk[L], nv[L];
    auto load = [&](int j0) {
#pragma unroll
        for (int u = 0; u < L; ++u) {
            nk[u] = ld4(k, (int64_t)j0 * 8 + t + u * 256);
            nv[u] = ld4(v, (int64_t)j0 * 8 + t + u * 256);
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int u = 0; u < L; ++u) {
            reinterpret_cast<uint4*>(&Ks[b][0][0])[t + u * 256] = nk[u];
            reinterpret_cast<uint4*>(&Vs[b][0][0][0])[t + u * 256] = nv[u];
        }
    };
    const int NT = np / KB;
    load(0);
    store(0);
    if (NT > 1) load(KB);
    __syncthreads();
    for (int c = 0; c < NT; ++c) {
        const int b = c & 1;
        if (c + 1 < NT) {
            store(b ^ 1);
            if (c + 2 < NT) load((c + 2) * KB);
        }
        const int left = N - c * KB;  // keys of this tile that exist
        constexpr float kL = 0.125f * 1.44269504088896f;  // the scale and log2(e)
        // 16 keys at a time: their K and V fragments are read once for both row tiles, and s and P stay small
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            f32x8 s[RW];
            f16x16 P[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) s[i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const f16x16 A = frag(&Ks[b][kb * 16 + col][d * 8]);
#pragma unroll
                for (int i = 0; i < RW; ++i) s[i] = wmma(A, Q[i][d], s[i]);
            }
            if (left < KB)
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    if (kb * 16 + 2 * r + half >= left)
#pragma unroll
                        for (int i = 0; i < RW; ++i) s[i][r] = -1e30f;
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                float m = s[i][0];
#pragma unroll
                for (int r = 1; r < 8; ++r) m = __builtin_fmaxf(m, s[i][r]);
                m = __builtin_fmaxf(m, swap_half(m));
                m = __builtin_fmaxf(m, mx[i]);
                if (__builtin_amdgcn_ballot_w32(m != mx[i])) {  // a row's max moved: its sums so far are rescaled
                    const float al = __builtin_amdgcn_exp2f((mx[i] - m) * kL);
                    mx[i] = m;
                    sum[i] *= al;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float ar = __shfl(al, 2 * r + half, 32);
#pragma unroll
                        for (int j = 0; j < 4; ++j) out[i][j][r] *= ar;
                    }
                }
                const float off = -m * kL;
                float g = 0.f;
                uint32_t own[4], w8[8];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[i][2 * r], kL, off)), p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[i][2 * r + 1], kL, off));
                    g += p0 + p1;
                    own[r] = (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)p0) | ((uint32_t)__builtin_bit_cast(uint16_t, (_Float16)p1) << 16);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t o = swap_half(own[r]), e = half ? o : own[r], d = half ? own[r] : o;
                    w8[2 * r] = (e & 0xFFFFu) | (d << 16);
                    w8[2 * r + 1] = (e >> 16) | (d & 0xFFFF0000u);
                }
                __builtin_memcpy(&P[i], w8, 32);
                sum[i] += g + swap_half(g);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const f16x16 B = frag(&Vs[b][kb][j * 16 + col][0]);
#pragma unroll
                for (int i = 0; i < RW; ++i) out[i][j] = wmma(P[i], B, out[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float inv = 1.f / __shfl(sum[i], 2 * r + half, 32);
            const int row = r0 + i * 16 + 2 * r + half;
            if (row < N)
#pragma unroll
                for (int j = 0; j < 4; ++j) attn[(int64_t)row * 1024 + h * 64 + j * 16 + col] = to_bf(out[i][j][r] * inv);
        }
}
}  // namespace vitw
