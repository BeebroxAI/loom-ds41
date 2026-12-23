#include <hip/hip_runtime.h>
#include <cstdint>
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i32x8 wmma_i8(i32x4 a, i32x4 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// Quantize xh [M, K] (half) into qx [M, K] int8 and sx [M, K/128] float (group 128 absmax).
__global__ void quant_x(const __fp16* __restrict__ xh, int8_t* __restrict__ qx, float* __restrict__ sx, int M, int K) {
    int row = blockIdx.x;
    int grp = blockIdx.y; // K/128 groups
    int tid = threadIdx.x; // 128 threads
    const __fp16* xr = xh + (size_t)row * K + grp * 128 + tid;
    float v = (float)(*reinterpret_cast<const __fp16*>(xr));
    float av = fabsf(v);
    // wave reduce max: 128 threads = 4 waves
    for (int off = 16; off > 0; off >>= 1) av = fmaxf(av, __shfl_xor(av, off));
    __shared__ float wmax[4];
    if ((tid & 31) == 0) wmax[tid >> 5] = av;
    __syncthreads();
    float m = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    float s = m > 1e-20f ? m / 127.0f : 1.0f;
    int q = (int)lrintf(v / s);
    q = max(-127, min(127, q));
    qx[(size_t)row * K + grp * 128 + tid] = (int8_t)q;
    if (tid == 0) sx[(size_t)row * (K / 128) + grp] = s;
}

// INT8 group-128 GEMM: C[M, N] (fp32 or bf16) = sum_g sx[m,g] * sw[n,g] * (qx[m, 128g..] dot qw[n, 128g..])
// qw layout [N, K] (row = output column n, contiguous K bytes).
template <int BM, int BN, int WM, int WN> // wave grid WM x WN covering (BM x BN) via (BM/WM x BN/WN) per wave
__global__ __launch_bounds__(WM * WN * 32, 2) void gemm_i8(
    const int8_t* __restrict__ qx, const float* __restrict__ sx,
    const int8_t* __restrict__ qw, const float* __restrict__ sw,
    float* __restrict__ out, int M, int N, int K, int os)
{
    constexpr int THREADS = WM * WN * 32;
    constexpr int WROWS = BM / WM, WCOLS = BN / WN;
    constexpr int MR = WROWS / 16, NC = WCOLS / 16; // 16x16 tiles per wave
    static_assert(MR * NC <= 16, "acc regs");
    // LDS: A [BM][K-chunk 128] and B [BN][128] = 2*128*128 = 32 KB for 128x128
    __shared__ __attribute__((aligned(16))) int8_t As[BM][136];
    __shared__ __attribute__((aligned(16))) int8_t Bs[BN][136];

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave / WN, wn = wave % WN;
    const int KT = K / 128; // scale groups

    float accf[MR][NC][8];
    #pragma unroll
    for (int i = 0; i < MR; ++i)
        #pragma unroll
        for (int j = 0; j < NC; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) accf[i][j][r] = 0.0f;

    const int lrow = lane & 15; // A row within 16, B col within 16
    for (int g = 0; g < KT; ++g) {
        // Stage A [BM, 128] and B [BN, 128] (N-major rows) into LDS: each thread loads 16B vectors
        constexpr int AVECS = (BM * 128) / 16; // 1024 for BM=128
        #pragma unroll
        for (int i = tid; i < AVECS; i += THREADS) {
            int r = i / 8, c16 = i % 8; // 8 uint4 vectors per 128-byte row
            *(uint4*)(&As[r][c16 * 16]) = *(const uint4*)(qx + (size_t)(m0 + r) * K + g * 128 + c16 * 16);
        }
        constexpr int BVECS = (BN * 128) / 16;
        #pragma unroll
        for (int i = tid; i < BVECS; i += THREADS) {
            int r = i / 8, c16 = i % 8;
            *(uint4*)(&Bs[r][c16 * 16]) = *(const uint4*)(qw + (size_t)(n0 + r) * K + g * 128 + c16 * 16);
        }
        __syncthreads();

        // Load group scales for this lane's columns/rows
        float sxb[MR][16];
        #pragma unroll
        for (int i = 0; i < MR; ++i)
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int m = m0 + wm * WROWS + i * 16 + r;
                sxb[i][r] = (m < M) ? sx[(size_t)m * KT + g] : 0.0f;
            }
        float swb[NC];
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            int n = n0 + wn * WCOLS + j * 16 + lrow;
            swb[j] = (n < N) ? sw[(size_t)n * KT + g] : 0.0f;
        }

        i32x8 acc[MR][NC];
        #pragma unroll
        for (int i = 0; i < MR; ++i)
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                i32x8 z = {0,0,0,0,0,0,0,0};
                acc[i][j] = z;
            }

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) { // 8 WMMA K=16 steps per 128 group
            i32x4 afrag[MR], bfrag[NC];
            #pragma unroll
            for (int i = 0; i < MR; ++i)
                afrag[i] = *(const i32x4*)(&As[wm * WROWS + i * 16 + lrow][kk * 16]);
            #pragma unroll
            for (int j = 0; j < NC; ++j)
                bfrag[j] = *(const i32x4*)(&Bs[wn * WCOLS + j * 16 + lrow][kk * 16]);
            #pragma unroll
            for (int i = 0; i < MR; ++i)
                #pragma unroll
                for (int j = 0; j < NC; ++j)
                    acc[i][j] = wmma_i8(afrag[i], bfrag[j], acc[i][j]);
        }
        // Dequant into fp32 accumulators
        #pragma unroll
        for (int i = 0; i < MR; ++i)
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                float sc = swb[j];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int mr = 2 * r + (lane >> 4);
                    accf[i][j][r] += (float)acc[i][j][r] * (sxb[i][mr] * sc);
                }
            }
        __syncthreads();
    }

    // Write fp32 out [M, N] (for microbench accuracy & timing without Hadamard)
    #pragma unroll
    for (int i = 0; i < MR; ++i)
        #pragma unroll
        for (int j = 0; j < NC; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int m = m0 + wm * WROWS + i * 16 + 2 * r + (lane >> 4);
                int n = n0 + wn * WCOLS + j * 16 + lrow;
                if (m < M && n < N) out[(size_t)m * os + n] = accf[i][j][r];
            }
}

template __global__ void gemm_i8<128, 128, 4, 2>(const int8_t*, const float*, const int8_t*, const float*, float*, int, int, int, int);
template __global__ void gemm_i8<128, 64, 4, 1>(const int8_t*, const float*, const int8_t*, const float*, float*, int, int, int, int);
template __global__ void gemm_i8<64, 64, 2, 2>(const int8_t*, const float*, const int8_t*, const float*, float*, int, int, int, int);
