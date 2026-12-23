/* Non-L1 lower-precision prompt weights (W8A16): folded EXL3 output Hadamard + svh into weights, group-128 INT8
 * quantization per output column, and fast vectorized dequantization to FP16/BF16 before a plain tensor-core GEMM.
 * Used only when TF_DS_NONL1_QW=1 and profile != 0 (never on profile 0 / L1). Compiled with -ffp-contract=off. */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace {
constexpr float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128), identical to exl3.hip

__device__ __forceinline__ float f32_opaque(float x) {
    asm volatile("" : "+v"(x));
    return x;
}

// Unscaled Walsh-Hadamard of 128 values, 4 per lane (elements 4*lane + j): exact copy of exl3.hip fwht128.
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}
} // namespace

// In place on W_q [K, N] fp16 (row-major, N a multiple of 128): w[k, col] <- fwht128(W_q row block)[col] * HAD_SCALE * svh[col].
// Identity: (xh @ W_q) H * HAD_SCALE * svh == xh @ (W_q H * HAD_SCALE * svh). One warp per (k, 128-col strip).
extern "C" __global__ __launch_bounds__(256) void tf_ds_nonl1_fold_svh(__half* w, const __half* svh, int K, int N) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.y * 8 + wid;
    if (k >= K) return;
    const int col = blockIdx.x * 128 + lane * 4;
    __half* row = w + (size_t)k * N + col;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(row[j]);
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = f32_opaque(v[j] * HAD_SCALE);
        row[j] = __float2half_rn(t * __half2float(svh[col + j]));
    }
}

// Group-128 (128 rows of K per scale) per-output-column symmetric INT8 quantization of W_fold [K, N].
// q8 [K, N] int8, sc [(K/128), N] fp16 (dequant: q8[k,n] * float(sc[k/128, n])).
extern "C" __global__ __launch_bounds__(128) void tf_ds_nonl1_quant8(const __half* w, int8_t* q8, __half* sc, int K, int N) {
    (void)K;
    const int col = blockIdx.x * 128 + threadIdx.x;
    const int k0 = blockIdx.y * 128;
    const __half* base = w + (size_t)k0 * N + col;
    float amax = 0.0f;
#pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        const float x = __half2float(base[(size_t)r * N]);
        amax = fmaxf(amax, fabsf(x));
    }
    const float s = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    sc[(size_t)blockIdx.y * N + col] = __float2half_rn(s);
    int8_t* qrow = q8 + (size_t)k0 * N + col;
#pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        const float q = rintf(__half2float(base[(size_t)r * N]) * inv);
        qrow[(size_t)r * N] = (int8_t)fmaxf(-127.0f, fminf(127.0f, q));
    }
}

// Each thread converts 16 columns x 4 rows. N multiple of 16; grid = ((K/4)*(N/16))/128, block 128.
extern "C" __global__ __launch_bounds__(128) void tf_ds_nonl1_deq8_f16(const int8_t* __restrict__ q, const __half* __restrict__ sc, __half* __restrict__ w, int K, int N) {
    const int ncol = N / 16;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n0 = (idx % ncol) * 16;
    const int k0 = (idx / ncol) * 4;
    if (k0 >= K) return;
    __half out[16];
    for (int r = 0; r < 4; ++r) {
        const int k = k0 + r;
        if (k >= K) break;
        const int g = k >> 7;
        const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)k * N + n0);
        const int8_t* qb8 = reinterpret_cast<const int8_t*>(&qb);
        __half scv[16];
        *reinterpret_cast<uint4*>(scv) = *reinterpret_cast<const uint4*>(sc + (size_t)g * N + n0);
        *reinterpret_cast<uint4*>(scv + 8) = *reinterpret_cast<const uint4*>(sc + (size_t)g * N + n0 + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = __float2half_rn((float)qb8[i] * __half2float(scv[i]));
        *reinterpret_cast<uint4*>(w + (size_t)k * N + n0) = *reinterpret_cast<uint4*>(out);
        *reinterpret_cast<uint4*>(w + (size_t)k * N + n0 + 8) = *reinterpret_cast<uint4*>(out + 8);
    }
}

extern "C" __global__ __launch_bounds__(128) void tf_ds_nonl1_deq8_bf16(const int8_t* __restrict__ q, const __half* __restrict__ sc, __hip_bfloat16* __restrict__ w, int K, int N) {
    const int ncol = N / 16;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n0 = (idx % ncol) * 16;
    const int k0 = (idx / ncol) * 4;
    if (k0 >= K) return;
    __hip_bfloat16 out[16];
    for (int r = 0; r < 4; ++r) {
        const int k = k0 + r;
        if (k >= K) break;
        const int g = k >> 7;
        const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)k * N + n0);
        const int8_t* qb8 = reinterpret_cast<const int8_t*>(&qb);
        __half scv[16];
        *reinterpret_cast<uint4*>(scv) = *reinterpret_cast<const uint4*>(sc + (size_t)g * N + n0);
        *reinterpret_cast<uint4*>(scv + 8) = *reinterpret_cast<const uint4*>(sc + (size_t)g * N + n0 + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = __float2bfloat16((float)qb8[i] * __half2float(scv[i]));
        *reinterpret_cast<uint4*>(w + (size_t)k * N + n0) = *reinterpret_cast<uint4*>(out);
        *reinterpret_cast<uint4*>(w + (size_t)k * N + n0 + 8) = *reinterpret_cast<uint4*>(out + 8);
    }
}

// FP16 xh [count] -> BF16 out [count] (one thread per 2 elements). Used only on the BF16 Lt path of non-L1 profiles.
extern "C" __global__ __launch_bounds__(256) void tf_ds_nonl1_to_bf16(const __half* __restrict__ in, __hip_bfloat16* __restrict__ out, int count) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= count) return;
    if (i + 1 < count) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(in + i);
        __half h0 = __ushort_as_half((uint16_t)(u & 0xffffu));
        __half h1 = __ushort_as_half((uint16_t)(u >> 16));
        uint32_t r = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(__half2float(h0))) |
                     ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(__half2float(h1))) << 16);
        *reinterpret_cast<uint32_t*>(out + i) = r;
    } else {
        out[i] = __float2bfloat16(__half2float(in[i]));
    }
}
