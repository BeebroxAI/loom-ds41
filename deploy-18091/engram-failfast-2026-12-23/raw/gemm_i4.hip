#include <hip/hip_runtime.h>
#include <cstdint>
typedef int i2x2 __attribute__((vector_size(8)));
typedef int i32x8 __attribute__((vector_size(32)));

__device__ __forceinline__ i32x8 wmma_i4(i2x2 a, i2x2 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

// Pack signed 4-bit from half xh [M, K] into qx packed nibbles [M, K/2], scales sx [M, K/GS] (GS=64).
template <int GS>
__global__ __launch_bounds__(GS) void quant4_x(const __fp16* __restrict__ xh, uint8_t* __restrict__ qx, float* __restrict__ sx, int M, int K) {
    int row = blockIdx.x, grp = blockIdx.y;
    int tid = threadIdx.x;
    float v = (float)xh[(size_t)row * K + grp * GS + tid];
    float av = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) av = fmaxf(av, __shfl_xor(av, off));
    __shared__ float wm[GS / 32];
    if ((tid & 31) == 0) wm[tid >> 5] = av;
    __syncthreads();
    float m = wm[0];
    #pragma unroll
    for (int i = 1; i < GS / 32; ++i) m = fmaxf(m, wm[i]);
    float s = m > 1e-20f ? m / 7.0f : 1.0f;
    if (tid < GS / 2) {
        int k0 = grp * GS + tid * 2;
        float v0 = (float)xh[(size_t)row * K + k0], v1 = (float)xh[(size_t)row * K + k0 + 1];
        int q0 = max(-7, min(7, (int)lrintf(v0 / s))), q1 = max(-7, min(7, (int)lrintf(v1 / s)));
        qx[(size_t)row * (K / 2) + grp * (GS / 2) + tid] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
        if (tid == 0) sx[(size_t)row * (K / GS) + grp] = s;
    }
}
// Packed iu4 GEMM: group size GS (multiple of 16) along K for both qx and qw scales.
// qw packed [N][K/2], sw [N][K/GS]. out fp32 [M, N].
template <int BM, int BN, int WM, int WN, int GS>
__global__ __launch_bounds__(WM * WN * 32, 3) void gemm_i4(
    const uint8_t* __restrict__ qx, const float* __restrict__ sx,
    const uint8_t* __restrict__ qw, const float* __restrict__ sw,
    float* __restrict__ out, int M, int N, int K, int os)
{
    constexpr int THREADS = WM * WN * 32;
    constexpr int WROWS = BM / WM, WCOLS = BN / WN;
    constexpr int MR = WROWS / 16, NC = WCOLS / 16;
    constexpr int KB = GS / 2;          // bytes per row per scale group (32 for GS=64)
    constexpr int KS = GS / 16;         // WMMA k-steps per group (4 for GS=64)
    constexpr int AROW = KB + 4;        // padded LDS row bytes (multiple of 4)
    __shared__ __attribute__((aligned(16))) uint8_t As[BM][AROW];
    __shared__ __attribute__((aligned(16))) uint8_t Bs[BN][AROW];

    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / WN, wn = wave % WN;
    const int KG = K / GS, lrow = lane & 15;

    float accf[MR][NC][8];
    #pragma unroll
    for (int i = 0; i < MR; ++i)
        #pragma unroll
        for (int j = 0; j < NC; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) accf[i][j][r] = 0.0f;

    constexpr int ROW_BYTES = GS / 2; // 32 for GS=64
    constexpr int SEGS = ROW_BYTES / 16; // 2 uint4 loads per row for GS=64
    for (int g = 0; g < KG; ++g) {
        #pragma unroll
        for (int idx = tid; idx < BM * SEGS; idx += THREADS) {
            int r = idx / SEGS, s = idx % SEGS;
            *(uint4*)(&As[r][s * 16]) = *(const uint4*)(qx + (size_t)(m0 + r) * (K / 2) + g * ROW_BYTES + s * 16);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * SEGS; idx += THREADS) {
            int r = idx / SEGS, s = idx % SEGS;
            *(uint4*)(&Bs[r][s * 16]) = *(const uint4*)(qw + (size_t)(n0 + r) * (K / 2) + g * ROW_BYTES + s * 16);
        }
        __syncthreads();

        i32x8 acc[MR][NC];
        #pragma unroll
        for (int i = 0; i < MR; ++i)
            #pragma unroll
            for (int j = 0; j < NC; ++j) { i32x8 z = {0,0,0,0,0,0,0,0}; acc[i][j] = z; }

        #pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            // each 16-K WMMA step consumes 8 bytes of packed nibbles
            i2x2 afrag[MR], bfrag[NC];
            #pragma unroll
            for (int i = 0; i < MR; ++i)
                afrag[i] = *(const i2x2*)(&As[wm * WROWS + i * 16 + lrow][kk * 8]);
            #pragma unroll
            for (int j = 0; j < NC; ++j)
                bfrag[j] = *(const i2x2*)(&Bs[wn * WCOLS + j * 16 + lrow][kk * 8]);
            #pragma unroll
            for (int i = 0; i < MR; ++i)
                #pragma unroll
                for (int j = 0; j < NC; ++j)
                    acc[i][j] = wmma_i4(afrag[i], bfrag[j], acc[i][j]);
        }
        // Scale group dequant (sw indexed [n * KG + g])
        float swb[NC];
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            int n = n0 + wn * WCOLS + j * 16 + lrow;
            swb[j] = (n < N) ? sw[(size_t)n * KG + g] : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < MR; ++i) {
            int mbase = m0 + wm * WROWS + i * 16;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                float sc = swb[j];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int mr = 2 * r + (lane >> 4);
                    int m = mbase + mr;
                    float s_x = (m < M) ? sx[(size_t)m * KG + g] : 0.0f;
                    accf[i][j][r] += (float)acc[i][j][r] * (s_x * sc);
                }
            }
        }
        __syncthreads();
    }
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
template __global__ void gemm_i4<128, 128, 4, 2, 64>(const uint8_t*, const float*, const uint8_t*, const float*, float*, int, int, int, int);
template __global__ void gemm_i4<128, 128, 4, 2, 128>(const uint8_t*, const float*, const uint8_t*, const float*, float*, int, int, int, int);
template __global__ void gemm_i4<128, 64, 4, 1, 64>(const uint8_t*, const float*, const uint8_t*, const float*, float*, int, int, int, int);

template __global__ void quant4_x<64>(const __fp16*, uint8_t*, float*, int, int);
template __global__ void quant4_x<128>(const __fp16*, uint8_t*, float*, int, int);
