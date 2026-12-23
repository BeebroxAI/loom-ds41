// Slider Looped 1214 (<think> phase-gated T=2) support kernels. Included at the end of
// kernels/decode.hip (after exl3.hip, lora.hip and workspace.hip) so the embedded decode module
// exports them to the host kit table as loom.<name>. Zero scratch, wave32, fixed reduction order.

// Save pass-0 core exit (s_0, pre_0) before workspace_enter overwrites (h, pre) with pass-2 input.
extern "C" __global__ void __launch_bounds__(256)
loop_save_first(uint32_t d, const uint16_t* h, const float* pre, uint16_t* s_first, float* pre_first) {
    const size_t row = blockIdx.y * 4 + blockIdx.x;
    const auto* src = reinterpret_cast<const ushort4*>(h + row * d);
    auto* dst = reinterpret_cast<ushort4*>(s_first + row * d);
    for (uint32_t i = threadIdx.x; i < d / 4; i += 256) dst[i] = src[i];
    if (!threadIdx.x) pre_first[row] = pre[row];
}

// After core pass 2 (h = s_2, pre = pre_2) and before coda L36..39:
// - took_loop[t] == 1: h <- bf16(LoopCD(s_2, s_first=s_0, omega)), pre unchanged (= pre_2).
// - took_loop[t] == 0: h <- s_0 bitwise, pre <- pre_0 (= pre_first).
// omega = 0.0 returns h unchanged (reference loop_cd early exit).
extern "C" __global__ void __launch_bounds__(256)
loop_exit(uint32_t d, uint16_t* h, float* pre, const uint16_t* s_first, const float* pre_first,
          const uint32_t* took_loop, float omega, uint32_t pad) {
    (void)pad;
    const size_t t = blockIdx.y, stream = blockIdx.x;
    const size_t row = t * 4 + stream;
    const size_t off = row * d;
    const uint32_t looped = took_loop[t];
    if (looped == 0) {
        const auto* src = reinterpret_cast<const ushort4*>(s_first + off);
        auto* dst = reinterpret_cast<ushort4*>(h + off);
        for (uint32_t i = threadIdx.x; i < d / 4; i += 256) dst[i] = src[i];
        if (!threadIdx.x) pre[row] = pre_first[row];
        return;
    }
    if (omega == 0.0f) return;

    __shared__ float part_f[8];
    __shared__ float part_p[8];
    __shared__ float scale_sh;
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    float sf = 0.0f, sp = 0.0f;
    for (uint32_t i = tid; i < d; i += 256) {
        const float mf = bf16_bits_to_f(h[off + i]);
        const float rf = bf16_bits_to_f(s_first[off + i]);
        const float pushed = mf + omega * (mf - rf);
        sf += mf * mf;
        sp += pushed * pushed;
    }
#pragma unroll
    for (int shift = 16; shift; shift >>= 1) {
        sf += __shfl_xor(sf, shift, 32);
        sp += __shfl_xor(sp, shift, 32);
    }
    if (!lane) {
        part_f[wave] = sf;
        part_p[wave] = sp;
    }
    __syncthreads();
    if (tid == 0) {
        float f = 0.0f, p = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            f += part_f[w];
            p += part_p[w];
        }
        const float rms_f = sqrtf(f / static_cast<float>(d) + 1e-6f);
        const float rms_p = sqrtf(p / static_cast<float>(d) + 1e-6f);
        scale_sh = rms_f / rms_p;
    }
    __syncthreads();
    const float sc = scale_sh;
    for (uint32_t i = tid; i < d; i += 256) {
        const float mf = bf16_bits_to_f(h[off + i]);
        const float rf = bf16_bits_to_f(s_first[off + i]);
        const float pushed = mf + omega * (mf - rf);
        h[off + i] = f_to_bf16_bits(pushed * sc);
    }
}

// Zero lora mid rows whose row_mask == 0 so lora_up adds exact 0.0 delta for masked-out rows
// (including the shared-expert W2 path where lora_up also adds base — base must still be added once).
extern "C" __global__ void __launch_bounds__(256)
lora_row_mask(const uint32_t* mask, float* mid, uint32_t r, uint32_t count) {
    const uint32_t idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= count * r) return;
    if (mask[idx / r] == 0) mid[idx] = 0.0f;
}

// Mirror pass-0 SWA window-ring slots into loop_rings for rows that did not loop (took_loop == 0),
// for the current round's written ring slots. wslot[i] = slot * ring_rows + (pos[i] % ring_rows).
// One block per row; skips looped rows whose pass-2 KV in loop_rings is valid.
extern "C" __global__ void __launch_bounds__(256)
loop_swa_mirror(const int64_t* wslot, const uint32_t* took_loop, const uint8_t* src_base,
                uint8_t* dst_base, uint32_t row_bytes, uint32_t pad) {
    (void)pad;
    const size_t r = blockIdx.x;
    if (took_loop[r] != 0) return;
    const size_t off = static_cast<size_t>(wslot[r]) * row_bytes;
    const auto* src = reinterpret_cast<const uint4*>(src_base + off);
    auto* dst = reinterpret_cast<uint4*>(dst_base + off);
    const uint32_t vec = row_bytes / 16;
    for (uint32_t i = threadIdx.x; i < vec; i += 256) dst[i] = src[i];
}

// Prefill t1 policy: mirror pass-0 ring slots for contiguous positions [start_pos, start_pos + n) on one slot.
// One block per position; grid.x = n.
extern "C" __global__ void __launch_bounds__(256)
loop_swa_mirror_pos(const uint8_t* src_base, uint8_t* dst_base, uint32_t slot, uint32_t start_pos,
                    uint32_t rs, uint32_t row_bytes) {
    const size_t wslot = static_cast<size_t>(slot) * rs + (start_pos + blockIdx.x) % rs;
    const size_t off = wslot * row_bytes;
    const auto* src = reinterpret_cast<const uint4*>(src_base + off);
    auto* dst = reinterpret_cast<uint4*>(dst_base + off);
    const uint32_t vec = row_bytes / 16;
    for (uint32_t i = threadIdx.x; i < vec; i += 256) dst[i] = src[i];
}
