// 1214: W is contiguous FP16 [N,K], X stays BF16 [M,K]. Widen both
// operands exactly; neither an FP16 conversion of X nor a BF16 conversion
// of W is lossless. The only output rounding is at the requested BF16 store.
// Included by decode.hip for exl3.hip's BF16 conversions and store4.
namespace {
using DenseHalf8 = _Float16 __attribute__((ext_vector_type(8)));
using DenseBits8 = uint16_t __attribute__((ext_vector_type(8)));

// The checkpoint's own FP8 (E4M3) storage of the Engram projections: one byte a
// weight and one FP16 multiplier (2^8 x the block's E8M0 scale, exact) a 32 x 32
// block. Shifting E4M3 into FP16's fields divides by 2^8, subnormals included, and
// the FP16 product rounds once: the FP16 slice's bits.
struct WeightF16 {
    const _Float16* w;
    __device__ __forceinline__ DenseHalf8 load8(int row, int t, int k) const {
        return *reinterpret_cast<const DenseHalf8*>(w + int64_t(row) * k + t);
    }
};
struct WeightFp8 {
    const uint8_t* w;
    const _Float16* m;
    static __device__ __forceinline__ uint32_t widen(uint32_t v, uint32_t sel) {
        const uint32_t h = __builtin_amdgcn_perm(0u, v, sel); // two bytes, each in the high half of a halfword
        return (h & 0x80008000u) | ((h & 0x7f007f00u) >> 1);
    }
    __device__ __forceinline__ _Float16 scale(int row, int t, int k) const { return m[(row / 32) * (k / 32) + t / 32]; }
    __device__ __forceinline__ DenseHalf8 load8(int row, int t, int k) const {
        const uint2 v = *reinterpret_cast<const uint2*>(w + int64_t(row) * k + t);
        const uint32_t h[4] = {widen(v.x, 0x010c000cu), widen(v.x, 0x030c020cu), widen(v.y, 0x010c000cu), widen(v.y, 0x030c020cu)};
        DenseHalf8 out;
        __builtin_memcpy(&out, h, sizeof(out));
        return out * scale(row, t, k);
    }
};

// Four waves per block, two output columns per wave. Each 256-wide K
// tile contributes eight consecutive FMAs per lane in the same order
// regardless of row count, including the last partial verification window.
template<int Rows, class Weight>
__device__ __forceinline__ void dense_window(const Weight w, const uint16_t* x, void* y,
                                             int k, int rows, int64_t ldx, int64_t ldy, int out_f32) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * 8 + (threadIdx.x / 32) * 2;
    const int start = blockIdx.y * Rows;
    float acc[Rows][2] = {};
    for (int t = lane * 8; t < k; t += 256) {
        const auto a = w.load8(col, t, k);
        const auto b = w.load8(col + 1, t, k);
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
    if (rows == 1) dense_window<1>(WeightF16{w}, x, y, k, rows, ldx, ldy, out_f32);
    else dense_window<12>(WeightF16{w}, x, y, k, rows, ldx, ldy, out_f32);
}

extern "C" __global__ void __launch_bounds__(128)
dense_fp8_mv(const uint8_t* w, const _Float16* m, const uint16_t* x, void* y, int32_t k, int32_t n, int32_t rows,
             int64_t ldx, int64_t ldy, int32_t out_f32) {
    if (rows == 1) dense_window<1>(WeightFp8{w, m}, x, y, k, rows, ldx, ldy, out_f32);
    else dense_window<12>(WeightFp8{w, m}, x, y, k, rows, ldx, ldy, out_f32);
}

// Prompt GEMM (M2): 128x128 output tile per block via gfx1151 FP16 WMMA
// (v_wmma_f32_16x16x16_f16, FP32 accumulate) instead of scalar FMA. W stays FP16
// (exact); BF16 activations are widened/cast to FP16 (exact for FP16-normal BF16
// values; sum-order differences vs scalar FMA only). 256 threads = 8 waves;
// each wave owns 32x64 outputs (8 WMMA tiles). Double-buffered LDS K=32 chunks
// with global prefetch into registers issued before compute, LDS-only barriers
// so prefetch loads overlap WMMA, and a linear block swizzle that visits row
// tiles first so adjacent blocks reuse W column strips in cache. Same launch
// geometry and ABI as before (grid n/128 x ceil(rows/128), block 256).
namespace wmm_dense {
using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));
struct uint4x2_t { uint4 lo, hi; };
constexpr int lds_ld = 40; // 32 + 8 padding halves; 80 B row stride (16 B aligned)

__device__ __forceinline__ f32x8 mma(const f16x16& a, const f16x16& b, const f32x8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ f16x16 load_frag16(const _Float16* p) {
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    f16x16 out;
    __builtin_memcpy(&out, w, sizeof(out));
    return out;
}
__device__ __forceinline__ void lds_barrier_only() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
// A thread's 16 weights of a stage: loaded with the stage, widened to FP16 when stored to LDS.
struct StageF16 {
    using Raw = uint4x2_t;
    const _Float16* w;
    __device__ __forceinline__ void load(Raw& r, int row, int t, int k) const {
        const _Float16* p = w + int64_t(row) * k + t;
        r.lo = *reinterpret_cast<const uint4*>(p);
        r.hi = *reinterpret_cast<const uint4*>(p + 8);
    }
    __device__ __forceinline__ void store(const Raw& r, int, int, int, _Float16* d) const {
        reinterpret_cast<uint4*>(d)[0] = r.lo;
        reinterpret_cast<uint4*>(d)[1] = r.hi;
    }
};
struct StageFp8 {
    using Raw = uint4;
    WeightFp8 w;
    __device__ __forceinline__ void load(Raw& r, int row, int t, int k) const {
        r = *reinterpret_cast<const uint4*>(w.w + int64_t(row) * k + t);
    }
    __device__ __forceinline__ void store(const Raw& r, int row, int t, int k, _Float16* d) const {
        const uint32_t v[4] = {r.x, r.y, r.z, r.w};
        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = WeightFp8::widen(v[i], 0x010c000cu);
            h[2 * i + 1] = WeightFp8::widen(v[i], 0x030c020cu);
        }
        f16x16 f;
        __builtin_memcpy(&f, h, sizeof(f));
        f *= w.scale(row, t, k);
        uint4 o[2];
        __builtin_memcpy(o, &f, sizeof(o));
        reinterpret_cast<uint4*>(d)[0] = o[0];
        reinterpret_cast<uint4*>(d)[1] = o[1];
    }
};
template<class W> struct stage_regs { uint4 a0, a1; typename W::Raw b; };

template<class W>
__device__ __forceinline__ void issue_loads(const W& w, const uint16_t* x, int r0, int c0, int t0, int k, int rows, int64_t ldx, stage_regs<W>& sr) {
    const int tid = threadIdx.x;
    const int row = tid >> 1;
    const int off = (tid & 1) * 16;
    const int64_t lt = t0 + off;
    const int ar = r0 + row;
    if (ar < rows) {
        const uint16_t* xp = x + (int64_t)ar * ldx + lt;
        sr.a0 = *reinterpret_cast<const uint4*>(xp);
        sr.a1 = *reinterpret_cast<const uint4*>(xp + 8);
    } else {
        sr.a0 = make_uint4(0, 0, 0, 0);
        sr.a1 = make_uint4(0, 0, 0, 0);
    }
    w.load(sr.b, c0 + row, lt, k);
}

template<class W>
__device__ __forceinline__ void store_lds(const W& w, const stage_regs<W>& sr, int c0, int t0, int k, _Float16* as, _Float16* bs) {
    const int tid = threadIdx.x;
    const int row = tid >> 1;
    const int off = (tid & 1) * 16;
    const uint32_t wa[8] = {sr.a0.x, sr.a0.y, sr.a0.z, sr.a0.w, sr.a1.x, sr.a1.y, sr.a1.z, sr.a1.w};
    uint16_t pa[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t wv = wa[j];
        pa[2 * j] = __half_as_ushort(__float2half_rn(bf16_bits_to_f(wv & 0xffffu)));
        pa[2 * j + 1] = __half_as_ushort(__float2half_rn(bf16_bits_to_f(wv >> 16)));
    }
    _Float16* ad = as + row * lds_ld + off;
    *reinterpret_cast<uint4*>(ad) = *reinterpret_cast<const uint4*>(pa);
    *reinterpret_cast<uint4*>(ad + 8) = *(reinterpret_cast<const uint4*>(pa) + 1);
    w.store(sr.b, c0 + row, t0 + off, k, bs + row * lds_ld + off);
}
} // namespace wmm_dense

namespace {
template<class W>
__device__ __forceinline__ void dense_mm(const W w, const uint16_t* x, void* y, int32_t k, int32_t rows,
                                         int64_t ldx, int64_t ldy, int32_t out_f32,
                                         _Float16 (*as)[128 * wmm_dense::lds_ld], _Float16 (*bs)[128 * wmm_dense::lds_ld]) {
    const int tid_lin = blockIdx.y * gridDim.x + blockIdx.x;
    const int nrt = gridDim.y;
    const int r_tile = tid_lin % nrt;
    const int c_tile = tid_lin / nrt;
    const int r0 = r_tile * 128;
    const int c0 = c_tile * 128;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wr = wid & 3;
    const int wc = wid >> 2;
    const int lrow = lane & 15;
    wmm_dense::f32x8 acc[2][4] = {};

    wmm_dense::stage_regs<W> sr;
    wmm_dense::issue_loads(w, x, r0, c0, 0, k, rows, ldx, sr);
    wmm_dense::store_lds(w, sr, c0, 0, k, as[0], bs[0]);
    wmm_dense::lds_barrier_only();

    for (int t = 0, buf = 0; t < k; t += 32, buf ^= 1) {
        if (t + 32 < k) wmm_dense::issue_loads(w, x, r0, c0, t + 32, k, rows, ldx, sr);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmm_dense::f16x16 fa[2], fb[4];
#pragma unroll
            for (int ar = 0; ar < 2; ++ar)
                fa[ar] = wmm_dense::load_frag16(as[buf] + (wr * 32 + ar * 16 + lrow) * wmm_dense::lds_ld + ks * 16);
#pragma unroll
            for (int bc = 0; bc < 4; ++bc)
                fb[bc] = wmm_dense::load_frag16(bs[buf] + (wc * 64 + bc * 16 + lrow) * wmm_dense::lds_ld + ks * 16);
#pragma unroll
            for (int ar = 0; ar < 2; ++ar)
#pragma unroll
                for (int bc = 0; bc < 4; ++bc)
                    acc[ar][bc] = wmm_dense::mma(fa[ar], fb[bc], acc[ar][bc]);
        }
        wmm_dense::lds_barrier_only();
        if (t + 32 < k) wmm_dense::store_lds(w, sr, c0, t + 32, k, as[buf ^ 1], bs[buf ^ 1]);
        wmm_dense::lds_barrier_only();
    }

#pragma unroll
    for (int ar = 0; ar < 2; ++ar) {
#pragma unroll
        for (int bc = 0; bc < 4; ++bc) {
            const int cbase = c0 + wc * 64 + bc * 16 + (lane & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = r0 + wr * 32 + ar * 16 + 2 * i + (lane >> 4);
                if (rr >= rows) continue;
                const int64_t at = (int64_t)rr * ldy + cbase;
                const float v = acc[ar][bc][i];
                if (out_f32) static_cast<float*>(y)[at] = v;
                else static_cast<uint16_t*>(y)[at] = static_cast<uint16_t>(f_to_bf16_bits(v));
            }
        }
    }
}
} // namespace

extern "C" __global__ void __launch_bounds__(256)
dense_f16_mm(const _Float16* w, const uint16_t* x, void* y, int32_t k, int32_t n, int32_t rows,
             int64_t ldx, int64_t ldy, int32_t out_f32) {
    __shared__ _Float16 as[2][128 * wmm_dense::lds_ld];
    __shared__ _Float16 bs[2][128 * wmm_dense::lds_ld];
    dense_mm(wmm_dense::StageF16{w}, x, y, k, rows, ldx, ldy, out_f32, as, bs);
}

extern "C" __global__ void __launch_bounds__(256)
dense_fp8_mm(const uint8_t* w, const _Float16* m, const uint16_t* x, void* y, int32_t k, int32_t n, int32_t rows,
             int64_t ldx, int64_t ldy, int32_t out_f32) {
    __shared__ _Float16 as[2][128 * wmm_dense::lds_ld];
    __shared__ _Float16 bs[2][128 * wmm_dense::lds_ld];
    dense_mm(wmm_dense::StageFp8{{w, m}}, x, y, k, rows, ldx, ldy, out_f32, as, bs);
}
