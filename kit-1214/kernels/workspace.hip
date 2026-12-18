// Mixture88 1214 Loop, first learned entry. Reference: jasontitus/mlx-stq-trainer
// 96dfadf0a7ef28f210e78208d16bdef84bf63462 src/exl3_mlx/loop.py:entry_apply.
// Hidden rows are BF16 [tokens,4,D]; pre_lag is F32 [tokens,4].
extern "C" __global__ void __launch_bounds__(256)
workspace_save(uint32_t d, const uint16_t* h, const float* pre, uint16_t* anchor, float* lag) {
    const size_t row = blockIdx.y * 4 + blockIdx.x;
    const auto* src = reinterpret_cast<const ushort4*>(h + row * d);
    auto* dst = reinterpret_cast<ushort4*>(anchor + row * d);
    for (uint32_t i = threadIdx.x; i < d / 4; i += 256) dst[i] = src[i];
    if (!threadIdx.x) lag[row] = pre[row];
}

namespace {
__device__ __forceinline__ float workspace_wave_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor(x, i, 32);
    return x;
}

__device__ __forceinline__ float workspace_rms(float ss, uint32_t d, float* partial) {
    const int lane = threadIdx.x % 32;
    ss = workspace_wave_sum(ss);
    if (!lane) partial[threadIdx.x / 32] = ss;
    __syncthreads();
    const float total = workspace_wave_sum(lane < 8 ? partial[lane] : 0.0f);
    __syncthreads(); // all waves done reading before the next reduction
    return sqrtf(total / d + 1e-6f);
}
} // namespace

extern "C" __global__ void __launch_bounds__(256)
workspace_norm(uint32_t d, const uint16_t* anchor, const uint16_t* state, const float* lag,
               float* pre, float* pair, float* ratio) {
    const size_t row = blockIdx.y * 4 + blockIdx.x;
    const size_t off = row * d;
    __shared__ float partial[8];
    float aa = 0, ss = 0;
    for (uint32_t i = threadIdx.x; i < d; i += 256) {
        const float a = bf16_bits_to_f(anchor[off + i]);
        const float s = bf16_bits_to_f(state[off + i]);
        aa += a * a;
        ss += s * s;
    }
    const float ra = workspace_rms(aa, d, partial);
    const float rs = workspace_rms(ss, d, partial);
    float nn = 0;
    for (uint32_t i = threadIdx.x; i < d; i += 256) {
        const float ns = bf16_bits_to_f(state[off + i]) / rs;
        pair[2 * off + i] = ns;
        pair[2 * off + d + i] = bf16_bits_to_f(anchor[off + i]) / ra;
        nn += ns * ns;
    }
    // rms_match normalizes ns a second time, with epsilon, even for tiny states.
    const float rn = workspace_rms(nn, d, partial);
    if (!threadIdx.x) {
        ratio[row] = ra / rn;
        pre[row] = lag[row];
    }
}

// One token and one rank component per block. Share A^T reads across all
// four streams, keeping the FP32 reduction order independent of batch size.
extern "C" __global__ void __launch_bounds__(256)
workspace_down(uint32_t d, const float* pair, const float* at, float* mid) {
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const auto* w = reinterpret_cast<const float4*>(at + blockIdx.x * (2 * d));
    const auto* x = reinterpret_cast<const float4*>(pair + blockIdx.y * 4 * (2 * d));
    float sums[4] = {};
    for (uint32_t i = tid; i < d / 2; i += 256) {
        const float4 b = w[i];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float4 a = x[c * (d / 2) + i];
            sums[c] = fmaf(a.x, b.x, sums[c]);
            sums[c] = fmaf(a.y, b.y, sums[c]);
            sums[c] = fmaf(a.z, b.z, sums[c]);
            sums[c] = fmaf(a.w, b.w, sums[c]);
        }
    }
    __shared__ float partial[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float sum = workspace_wave_sum(sums[c]);
        if (!lane) partial[c][wave] = sum;
    }
    __syncthreads();
    if (tid < 4) {
        float dot = partial[tid][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) dot += partial[tid][i];
        mid[(blockIdx.y * 4 + tid) * 128 + blockIdx.x] = dot;
    }
}

// Four waves split rank 128; each then finishes one HC stream. No LoRA
// scale, tanh on gm, delta RMS match, or intermediate BF16 rounding.
extern "C" __global__ void __launch_bounds__(128)
workspace_up(uint32_t d, const float* mid, const float* b, const float* gs, const float* gm,
             const uint16_t* anchor, const float* pair, const float* ratio, uint16_t* state) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const uint32_t col = blockIdx.x * 32 + lane;
    float sums[4] = {};
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
        const int r = wave * 32 + j;
        const float w = b[r * d + col];
#pragma unroll
        for (int c = 0; c < 4; ++c) sums[c] = fmaf(mid[(blockIdx.y * 4 + c) * 128 + r], w, sums[c]);
    }
    __shared__ float partial[4][4][32];
#pragma unroll
    for (int c = 0; c < 4; ++c) partial[c][wave][lane] = sums[c];
    __syncthreads();
    const float delta = (partial[wave][0][lane] + partial[wave][1][lane])
                      + (partial[wave][2][lane] + partial[wave][3][lane]);
    const size_t row = blockIdx.y * 4 + wave, dst = row * d + col;
    const uint32_t gate = wave * d + col;
    const float a = bf16_bits_to_f(anchor[dst]);
    const float matched = pair[row * 2 * d + col] * ratio[row];
    state[dst] = f_to_bf16_bits(a + tanhf(gs[gate]) * (matched - a) + gm[gate] * delta);
}
