// One fixed reduction order per rank for every row, from decode to prefill.
// Flatten [row, group] in grid.y; wo_a has four local groups, all others one.
extern "C" __global__ void __launch_bounds__(256)
lora_down(uint32_t k, const uint16_t* x, const float* at, float* mid, uint32_t group_mask) {
    // One block per (row, rank component). The loader transposes the local
    // A once so each wave streams both operands in consecutive vector reads.
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const auto* v = reinterpret_cast<const ushort4*>(x + size_t(blockIdx.y) * k);
    const uint32_t group = blockIdx.y & group_mask;
    const auto* w = reinterpret_cast<const float4*>(at + (group * gridDim.x + blockIdx.x) * k);
    float sum = 0;
    for (uint32_t j = tid; j < k / 4; j += 256) {
        const ushort4 a = v[j];
        const float4 b = w[j];
        sum = fmaf(bf16_bits_to_f(a.x), b.x, sum);
        sum = fmaf(bf16_bits_to_f(a.y), b.y, sum);
        sum = fmaf(bf16_bits_to_f(a.z), b.z, sum);
        sum = fmaf(bf16_bits_to_f(a.w), b.w, sum);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d, 32);
    __shared__ float partial[8];
    if (!lane) partial[wave] = sum;
    __syncthreads();
    if (!tid) {
        float dot = partial[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) dot += partial[i];
        mid[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = dot;
    }
}

template<int Rank>
__device__ __forceinline__ float lora_dot(uint32_t n, const float* mid, const float* b,
                                         uint32_t group, uint32_t col, int wave) {
    // Each wave accumulates one quarter of B's rows for the same 32 outputs.
    const auto* v = mid + size_t(blockIdx.y) * Rank;
    const auto* w = b + group * Rank * n + col;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Rank / 4; ++i) {
        const int r = (Rank / 4) * wave + i;
        sum = fmaf(v[r], w[r * n], sum);
    }
    return sum;
}

extern "C" __global__ void __launch_bounds__(128)
lora_up(uint32_t n, const float* mid, const float* b, void* y, uint32_t out_f32,
        uint32_t rank, uint32_t group_mask, const float* shared_base) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const uint32_t col = blockIdx.x * 32 + lane, group = blockIdx.y & group_mask;
    const float sum = rank == 16 ? lora_dot<16>(n, mid, b, group, col, wave)
                                 : lora_dot<32>(n, mid, b, group, col, wave);
    __shared__ float partial[4][32];
    partial[wave][lane] = sum;
    __syncthreads();
    if (wave) return;
    const float z = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
    // Trainer scale is 2 (not 2/rank). Never round the delta separately.
    // Row-parallel partials stay F32 until the existing TP reduction.
    const size_t dst = size_t(blockIdx.y) * n + col;
    if (out_f32) {
        // The recurrent path computes shared W2 separately from routed experts.
        const float delta = 2.0f * z;
        static_cast<float*>(y)[dst] += shared_base ? shared_base[dst] + delta : delta;
    } else {
        auto* out = static_cast<uint16_t*>(y);
        out[dst] = f_to_bf16_bits(bf16_bits_to_f(out[dst]) + 2.0f * z);
    }
}
