// Compare the compiled companions with the deployment's own HIP/Triton kit.
#include "abi.h"
#include "hip_launch.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {
using ling::check;
using ling::Stream;
using ling::MappedBuffer;
using Dim = std::array<unsigned, 2>;

struct Kernel {
    hipFunction_t f{};
    Kernel(hipModule_t module, const char* symbol) {
        check(hipModuleGetFunction(&f, module, symbol), symbol);
    }
    template<class... T>
    void run(const Stream& stream, Dim grid, unsigned threads, unsigned shared, T... args) const {
        void* params[] = {&args...};
        check(hipModuleLaunchKernel(f, grid[0], grid[1], 1, threads, 1, 1, shared,
                                    stream.get(), params, nullptr), "index launch");
    }
};

template<class T> struct Array : MappedBuffer {
    explicit Array(size_t n) : MappedBuffer(n * sizeof(T)) {}
    T* hostPtr() const { return static_cast<T*>(host()); }
    T& operator[](size_t i) const { return hostPtr()[i]; }
    uint64_t ptr() const { return reinterpret_cast<uint64_t>(data()); }
};

// Interleaved GPU event times, never wall time of host input generation.
template<class A, class B>
void compare(const Stream& s, const char* label, unsigned rows, int n, int k,
             const Array<int64_t>& ref, const Array<int64_t>& got, A old, B next, bool time) {
    hipEvent_t start{}, stop{};
    check(hipEventCreate(&start), "event");
    check(hipEventCreate(&stop), "event");
    auto sample = [&](auto fn) {
        check(hipEventRecord(start, s.get()), "start");
        fn();
        check(hipEventRecord(stop, s.get()), "stop");
        s.finish();
        float ms;
        check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        return ms * 1000;
    };
    auto verify = [&] {
        for (size_t i = 0; i < size_t(rows) * k; ++i)
            if (ref[i] != got[i]) throw std::runtime_error(std::string(label) + " n=" + std::to_string(n) +
                " selection " + std::to_string(i) + ": " + std::to_string(ref[i]) + " != " + std::to_string(got[i]));
    };
    sample(old);
    sample(next);
    verify();
    if (time) {
        std::array<float, 8> a, b;
        for (unsigned i = 0; i < a.size(); ++i) {
            if (i & 1) b[i] = sample(next);
            a[i] = sample(old);
            if (!(i & 1)) b[i] = sample(next);
            verify();
        }
        auto median = [](auto x) { std::sort(x.begin(), x.end()); return (x[3] + x[4]) / 2; };
        std::cout << label << " rows=" << rows << " n=" << n << " k=" << k << " kit_us=" << median(a)
                  << " loom_us=" << median(b) << std::endl;
    }
    check(hipEventDestroy(start), "destroy");
    check(hipEventDestroy(stop), "destroy");
}
} // namespace

int main(int argc, char** argv) {
    hipModule_t modules[10]{};
    if (argc != int(std::size(modules)) + 1) return 2;
    for (int i = 1; i < argc; ++i) check(hipModuleLoad(&modules[i-1], argv[i]), argv[i]);
    Kernel decode(modules[0], "decode_index"), source(modules[6], "_index_score"),
           early(modules[7], "_index_score"), fused(modules[8], "_topk_sel");
    Kernel later(modules[9], "_index_score_cand");
    Kernel radix(modules[0], "index_topk"), sparse(modules[0], "sparse_index");
    Kernel indices(modules[1], "tf_ds_aux_topk_indices"), top(modules[1], "tf_ds_aux_topk_i64"),
           mask(modules[1], "tf_ds_aux_apply_pool"), dense(modules[2], "tf_ds_aux_index_rows_h32_d128"),
           finish(modules[3], "_topk_finish");
    Kernel pool_keys(modules[0], "pool_keys"), maxima(modules[1], "tf_ds_aux_block_max"),
           pick(modules[1], "tf_ds_aux_pool_pick"), score_keys(modules[4], "_score_keys"),
           gather(modules[5], "_gather_tiles");
    Stream s;
    std::mt19937 rng(41);
    constexpr int max_n = 524288, width = 16384, max_rows = 64;
    Array<float> scores(1 << 24);
    Array<int64_t> vis(max_rows), ref(max_rows*2048), got(max_rows*2048), tmp(max_rows*512);
    Array<int64_t> early_vis(max_rows);
    for (unsigned rows : {1u, 5u, 16u, 32u}) {
        for (int n : {2048, 4099, 65536, 524288}) {
            const int k = n == 524288 ? 512 : 2048;
            const int64_t stride = n + (n & 1);
            for (int pattern : {0, 1, 2}) {
                for (unsigned r = 0; r < rows; ++r) {
                    vis[r] = pattern == 0 ? n : n - r - 1;
                    for (int j = 0; j < n; ++j) {
                        scores[r*stride+j] = pattern == 0 ? float(int(rng()%1000000)-200000) :
                            pattern == 1 ? (j%2 ? -0.f : 0.f) : (j%5 ? -__builtin_inff() : float(j%17));
                    }
                }
                auto run = [&](const Kernel& f, uint64_t dst) {
                    f.run(s, {rows,1}, 1024, 0, scores.ptr(), stride, n, k, vis.ptr(), dst);
                };
                compare(s, "topk", rows, n, k, ref, got, [&]{ run(indices, ref.ptr()); },
                        [&]{ run(radix, got.ptr()); }, pattern == 0);
            }
        }
    }
    Array<uint8_t> codes(max_n*64), scales(max_n*4), masks(max_rows*(max_n/8));
    Array<uint16_t> q(max_rows*4096), weights(max_rows*32);
    Array<int32_t> blocks(max_rows*2048);
    Array<int64_t> keys(max_rows*width);
    Array<float> bmax(32*(max_n/8));
    Array<int64_t> all(1 << 24), tile_max(32*(max_n/64)), tile_pos(32*512), every(32);
    Array<int64_t> bases(32), check_max(16*4096), check_keys(16*262144);
    Array<float> check_scores(16*max_n);
    for (int i = 0; i < max_n*64; ++i) codes[i] = uint8_t(rng());
    for (int i = 0; i < max_n*4; ++i) scales[i] = 120 + rng()%10;
    for (int i = 0; i < 4; ++i) scales[i] = i;
    for (int i = 0; i < max_rows*4096; ++i) q[i] = (rng() & 0x807f) | 0x3f00;
    for (int i = 0; i < max_rows*32; ++i) weights[i] = (rng() & 0x807f) | 0x3e00;
    for (unsigned rows : {1u, 5u, 16u, 32u}) {
        const int n = max_n, nb = n/8, nt = n/64;
        auto select = [&](uint64_t src, int count, uint64_t visible, uint64_t dst) {
            top.run(s, {rows,1}, 1024, 0, src, int64_t(count), count, 512, tmp.ptr());
            finish.run(s, {rows,1}, 128, 2048, tmp.ptr(), visible, dst, uint64_t(0), uint64_t(0));
        };
        auto pool = [&](const Kernel& f) {
            maxima.run(s, {nb/256,rows}, 256, 0, scores.ptr(), int64_t(n), n, 8, vis.ptr(), bmax.ptr(), int64_t(nb), nb);
            f.run(s, {rows,1}, 1024, 0, bmax.ptr(), int64_t(nb), nb, 2048, every.ptr(), all.ptr());
            pick.run(s, {rows,1}, 1024, 0, bmax.ptr(), int64_t(nb), nb, all.ptr(), 2048, uint64_t(0), int64_t(0), blocks.ptr());
        };
        auto baseline = [&] {
            pool(indices);
            if (rows == 32) {
                indices.run(s, {rows,1}, 1024, 0, scores.ptr(), int64_t(n), n, 512, vis.ptr(), ref.ptr());
            } else {
                score_keys.run(s, {rows,n/1024}, 128, 4096, scores.ptr(), all.ptr(), n, tile_max.ptr(), nt, uint64_t(0), uint64_t(0));
                select(tile_max.ptr(), nt, every.ptr(), tile_pos.ptr());
                gather.run(s, {rows,512}, 32, 0, all.ptr(), tile_pos.ptr(), keys.ptr(), n, n, uint64_t(0), uint64_t(0));
                select(keys.ptr(), 512*64, vis.ptr(), ref.ptr());
            }
        };
        auto candidate = [&] {
            pool(radix);
            pool_keys.run(s, {64,rows}, 256, 0, scores.ptr(), n, blocks.ptr(), all.ptr());
            select(all.ptr(), width, vis.ptr(), got.ptr());
        };
        for (int pattern : {0, 1}) {
            for (unsigned r = 0; r < rows; ++r) {
                every[r] = 1ll << 40;
                vis[r] = n - r - 3;
                for (int j = 0; j < n; ++j)
                    scores[r*n+j] = j >= vis[r] ? -__builtin_inff() :
                        pattern == 0 ? float(rng()%1000000) : float(j%17);
            }
            compare(s, rows == 32 ? "prompt_source" : "decode_source", rows, n, 512,
                    ref, got, baseline, candidate, pattern == 0);
        }
        constexpr int half = max_n/2;
        auto score = [&](bool fast, bool keyed, uint64_t out, uint64_t tm) {
            const unsigned size = keyed ? half : max_n;
            const auto visible = keyed ? early_vis.ptr() : vis.ptr();
            if (fast)
                decode.run(s, {size/64,rows}, 128, 0, q.ptr(), codes.ptr(), scales.ptr(), weights.ptr(),
                           visible, bases.ptr(), size, out, tm);
            else
                (keyed ? early : source).run(s, {rows,size/64}, 128, 4096, q.ptr(), codes.ptr(), scales.ptr(),
                    weights.ptr(), visible, out, size, bases.ptr(), visible, 0, keyed ? tm : out, size/64,
                    uint64_t(0), uint64_t(0));
        };
        for (bool keyed : {false,true}) {
            const int size = keyed ? half : n;
            for (unsigned r = 0; r < rows; ++r) {
                bases[r] = r % 4;
                vis[r] = n - 3 - r*19;
                early_vis[r] = vis[r]/2;
            }
            if (rows == 32) {
                if (keyed) continue;
                const tf_ds_aux_index_args args{q.ptr(),codes.ptr(),scales.ptr(),weights.ptr(),vis.ptr(),
                                               scores.ptr(),0,int(rows),n,nt,0};
                auto prompt = [&] { dense.run(s, {4,60}, 256, 0, args); };
                compare(s, "prompt_source_full", rows, n, 512, ref, got,
                        [&]{ prompt(); baseline(); }, [&]{ prompt(); candidate(); }, true);
                continue;
            }
            const auto dst = keyed ? all.ptr() : scores.ptr();
            score(false, keyed, dst, keyed ? tile_max.ptr() : 0);
            score(true, keyed, keyed ? check_keys.ptr() : check_scores.ptr(), keyed ? check_max.ptr() : 0);
            s.finish();
            for (unsigned r = 0; r < rows; ++r) {
                const int live = keyed ? (early_vis[r]+63)/64*64 : size;
                for (int j = 0; j < live; ++j) {
                    const auto i = r*size+j;
                    if (keyed ? all[i] != check_keys[i] : scores[i] != check_scores[i])
                        throw std::runtime_error("decode score mismatch at " + std::to_string(i) + ": " +
                            (keyed ? std::to_string(all[i]) + "/" + std::to_string(check_keys[i]) :
                                     std::to_string(scores[i]) + "/" + std::to_string(check_scores[i])));
                }
            }
            if (keyed && std::memcmp(tile_max.host(), check_max.host(), rows*(half/64)*8))
                throw std::runtime_error("decode tile maxima differ");
            auto run = [&](bool fast, uint64_t result) {
                score(fast, keyed, dst, keyed ? tile_max.ptr() : 0);
                if (keyed) {
                    fused.run(s, {rows,1}, 256, 4096, tile_max.ptr(), every.ptr(), tile_pos.ptr(), uint64_t(0), uint64_t(0));
                    gather.run(s, {rows,512}, 32, 0, all.ptr(), tile_pos.ptr(), keys.ptr(), half, half, uint64_t(0), uint64_t(0));
                    select(keys.ptr(), 512*64, early_vis.ptr(), result);
                } else if (fast) candidate();
                else baseline();
            };
            compare(s, keyed ? "decode_early_full" : "decode_source_full", rows, size, 512, ref, got,
                    [&]{ run(false, ref.ptr()); }, [&]{ run(true, got.ptr()); }, true);
            if (!keyed) continue;
            // Layers 2/8/14 at half rate, 20 builds the pool, 24/28/32/36
            // consume its blocks. Keep all eight top-512 results for comparison.
            auto chain = [&](bool fast) {
                const auto out = fast ? got.ptr() : ref.ptr();
                for (int layer = 1; layer <= 3; ++layer) run(fast, out + layer*rows*512*8);
                score(fast, false, scores.ptr(), 0);
                if (fast) candidate(); else baseline();
                for (int layer = 4; layer < 8; ++layer) {
                    later.run(s, {rows,width/64}, 128, 4096, q.ptr() + (layer-4)*rows*4096*2, codes.ptr(),
                              scales.ptr(), weights.ptr(), vis.ptr(), keys.ptr(), n, width, bases.ptr(),
                              blocks.ptr(), 2048, uint64_t(0), uint64_t(0));
                    select(keys.ptr(), width, vis.ptr(), out + layer*rows*512*8);
                }
            };
            compare(s, "decode_index_chain", rows, n, 8*512, ref, got,
                    [&]{ chain(false); }, [&]{ chain(true); }, true);
        }
    }
    for (int n : {16385, 16392, 16400, 16401, 32769, 65536, 131072, 262144, 524287, 524288}) {
        const unsigned rows = n == 16385 ? 1 : n == 16392 ? 8 : n == 16400 ? 16 : n == 16401 ? 17 :
            std::min(64, (1 << 24)/n);
        const int nb = (n+7)/8, tiles = (n+63)/64;
        std::vector<int> choices(nb);
        std::iota(choices.begin(), choices.end(), 0);
        std::memset(masks.host(), 0, rows*nb);
        for (unsigned r = 0; r < rows; ++r) {
            vis[r] = n - r;
            std::shuffle(choices.begin(), choices.end(), rng);
            std::iter_swap(choices.begin(), std::find(choices.begin(), choices.end(), nb-1));
            std::sort(choices.begin(), choices.begin()+2048);
            for (int j = 0; j < 2048; ++j) {
                const int b = choices[j];
                const bool valid = b*8 < vis[r] && !(r == 1 && j == 0);
                blocks[r*2048+j] = valid ? b : -1;
                masks[r*nb+b] = valid;
            }
        }
        const unsigned groups = (rows+7)/8;
        const tf_ds_aux_index_args args{q.ptr(),codes.ptr(),scales.ptr(),weights.ptr(),vis.ptr(),scores.ptr(),0,
                                        int(rows),n,tiles,0};
        auto old = [&] {
            dense.run(s, {groups, std::min(unsigned(tiles),240/groups)}, 256, 0, args);
            mask.run(s, {unsigned((n+255)/256),rows}, 256, 0, scores.ptr(), int64_t(n), n, 8, masks.ptr(), int64_t(nb));
            indices.run(s, {rows,1}, 1024, 0, scores.ptr(), int64_t(n), n, 512, vis.ptr(), ref.ptr());
        };
        auto next = [&] {
            sparse.run(s, {256,rows}, 128, 0, q.ptr(), codes.ptr(), scales.ptr(), weights.ptr(), vis.ptr(), n,
                       blocks.ptr(), keys.ptr());
            top.run(s, {rows,1}, 1024, 0, keys.ptr(), int64_t(width), width, 512, tmp.ptr());
            finish.run(s, {rows,1}, 128, 2048, tmp.ptr(), vis.ptr(), got.ptr(), uint64_t(0), uint64_t(0));
        };
        compare(s, "prompt", rows, n, 512, ref, got, old, next, true);
        for (unsigned r = 0; r < rows; ++r) for (int j = 0; j < width; ++j) {
            const int block = blocks[r*2048+j/8], t = 8*block+j%8;
            if (block < 0 || t >= vis[r]) continue;
            const float score = scores[r*n+t];
            int32_t bits = 0;
            if (score != 0) std::memcpy(&bits, &score, 4);
            const uint32_t ordered = bits < 0 ? bits ^ 0x7fffffff : bits;
            if (uint64_t(keys[r*width+j]) != ((uint64_t(ordered)<<32) | (0xffffffffu-t)))
                throw std::runtime_error("sparse key differs at position " + std::to_string(t));
        }
    }
    for (auto m : modules) check(hipModuleUnload(m), "unload");
    std::cout << "Exact sparse keys and top-k selections passed\n";
}
