// TP2 greedy verify. Send one winner per block, not the vocabulary. IDs are
// global: a tie within a wave, across blocks or across ranks always goes left.
namespace {
struct Winner {
    float score;
    unsigned id;

    __device__ void take(Winner other) {
        if (other.score > score || (other.score == score && other.id < id)) *this = other;
    }

    __device__ void reduce() {
#pragma unroll
        for (int d = 16; d; d >>= 1) take({__shfl_down(score, d, 32), __shfl_down(id, d, 32)});
    }
};
static_assert(sizeof(Winner) == 8);
} // namespace

extern "C" __global__ void __launch_bounds__(256)
greedy_local(const float* logits, Winner* out, unsigned n, unsigned base) {
    logits += blockIdx.y * n;
    out += blockIdx.y * gridDim.x;
    const Winner empty = {-__int_as_float(0x7f800000), ~0u};
    Winner best = empty;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float x = logits[i];
        // sampling.argmax starts at row[0]. A NaN there wins unconditionally;
        // every other NaN loses, including the first column of the second rank.
        if (base + i == 0 && x != x) x = __int_as_float(0x7f800000);
        best.take({x, base + i});
    }
    best.reduce();
    __shared__ Winner partial[8];
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    if (!lane) partial[wave] = best;
    __syncthreads();
    if (!wave) {
        best = lane < 8 ? partial[lane] : empty;
        best.reduce();
        if (!lane) out[blockIdx.x] = best;
    }
}

extern "C" __global__ void __launch_bounds__(32)
greedy_merge(const Winner* gathered, unsigned* token) {
    gathered += blockIdx.x * 32;
    Winner best = gathered[threadIdx.x];
    best.take(gathered[32 * gridDim.x + threadIdx.x]);
    best.reduce();
    if (!threadIdx.x) token[blockIdx.x] = best.id;
}
