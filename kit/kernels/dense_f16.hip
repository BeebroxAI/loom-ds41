// 1214: W is contiguous FP16 [N,K], X stays BF16 [M,K]. Widen both
// operands exactly; neither an FP16 conversion of X nor a BF16 conversion
// of W is lossless. The only output rounding is at the requested BF16 store.
// Included by decode.hip for exl3.hip's BF16 conversions and store4.
namespace {
using DenseHalf8 = _Float16 __attribute__((ext_vector_type(8)));
using DenseBits8 = uint16_t __attribute__((ext_vector_type(8)));

// Four waves per block, two output columns per wave. Each 256-wide K
// tile contributes eight consecutive FMAs per lane in the same order
// regardless of row count, including the last partial verification window.
template<int Rows>
__device__ __forceinline__ void dense_window(const _Float16* w, const uint16_t* x, void* y,
                                             int k, int rows, int64_t ldx, int64_t ldy, int out_f32) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * 8 + (threadIdx.x / 32) * 2;
    const int start = blockIdx.y * Rows;
    float acc[Rows][2] = {};
    for (int t = lane * 8; t < k; t += 256) {
        const auto a = *reinterpret_cast<const DenseHalf8*>(w + col * k + t);
        const auto b = *reinterpret_cast<const DenseHalf8*>(w + (col + 1) * k + t);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (start + r >= rows) break;
            const auto v = *reinterpret_cast<const DenseBits8*>(x + (start + r) * ldx + t);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float f = bf16_bits_to_f(v[j]);
                acc[r][0] = fmaf(float(a[j]), f, acc[r][0]);
                acc[r][1] = fmaf(float(b[j]), f, acc[r][1]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (start + r >= rows) break;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float v = acc[r][c];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_xor(v, d, 32);
            if (lane == 0) {
                const int64_t at = (start + r) * ldy + col + c;
                if (out_f32) static_cast<float*>(y)[at] = v;
                else static_cast<uint16_t*>(y)[at] = f_to_bf16_bits(v);
            }
        }
    }
}
} // namespace

extern "C" __global__ void __launch_bounds__(128)
dense_f16_mv(const _Float16* w, const uint16_t* x, void* y, int32_t k, int32_t n, int32_t rows,
             int64_t ldx, int64_t ldy, int32_t out_f32) {
    if (rows == 1) dense_window<1>(w, x, y, k, rows, ldx, ldy, out_f32);
    else dense_window<12>(w, x, y, k, rows, ldx, ldy, out_f32);
}

// Prompt GEMM: one 128x128 output tile per block. Stage 16 K values
// transposed in LDS so each widened input is reused across the tile. Each
// thread owns eight rows by two groups of four contiguous output columns.
extern "C" __global__ void __launch_bounds__(256)
dense_f16_mm(const _Float16* w, const uint16_t* x, void* y, int32_t k, int32_t n, int32_t rows,
             int64_t ldx, int64_t ldy, int32_t out_f32) {
    __shared__ float wt[16][128], xt[16][128];
    const int c0 = blockIdx.x * 128;
    const int r0 = blockIdx.y * 128;
    const int i = threadIdx.x / 2, j = (threadIdx.x % 2) * 8;
    const int col = (threadIdx.x % 16) * 4, row = threadIdx.x / 16;
    float acc[8][2][4] = {};
    for (int t = 0; t < k; t += 16) {
        const auto a = *reinterpret_cast<const DenseHalf8*>(w + (c0 + i) * k + t + j);
        DenseBits8 v = {};
        if (r0 + i < rows) v = *reinterpret_cast<const DenseBits8*>(x + (r0 + i) * ldx + t + j);
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            wt[j + d][i] = float(a[d]);
            xt[j + d][i] = bf16_bits_to_f(v[d]);
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float f = xt[d][row + 16 * r];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[r][h][c] = fmaf(wt[d][col + 64 * h + c], f, acc[r][h][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int rr = r0 + row + 16 * r;
        if (rr >= rows) break;
#pragma unroll
        for (int h = 0; h < 2; ++h)
            store4(y, out_f32 ? F32 : BF16, rr * ldy + c0 + col + 64 * h, acc[r][h]);
    }
}
