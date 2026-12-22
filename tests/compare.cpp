// One HIP context for both TP shards. tests.compare supplies validated cache
// offsets and consumes the four raw output vectors for each projection.
#include "abi.h"
#include "hip_launch.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>

namespace {
using ling::check;
using ling::MappedBuffer;
using ling::Stream;
constexpr int BF16 = 1, F32 = 2;

uint64_t addr(const MappedBuffer& buf) { return reinterpret_cast<uint64_t>(buf.data()); }

template<class Args>
void native(hipModule_t kit, const Stream& stream, const std::string& symbol,
            int blocks, int threads, int shared, Args& args) {
    hipFunction_t fn{};
    check(hipModuleGetFunction(&fn, kit, symbol.c_str()), symbol.c_str());
    void* params[] = {&args};
    check(hipModuleLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, shared,
                                stream.get(), params, nullptr), symbol.c_str());
}

// Match serving's HIP graph replay. Small matrices fit in MALL; compare
// the same resident weights, not the implied bandwidth, for those shapes.
template<class F>
float time_graph(const Stream& stream, F launch) {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hipEvent_t start{}, stop{};
    check(hipEventCreate(&start), "start");
    check(hipEventCreate(&stop), "stop");
    check(hipStreamBeginCapture(stream.get(), hipStreamCaptureModeThreadLocal), "capture");
    launch();
    check(hipStreamEndCapture(stream.get(), &graph), "end capture");
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    for (int i = 0; i < 8; ++i) check(hipGraphLaunch(exec, stream.get()), "warm");
    check(hipEventRecord(start, stream.get()), "record start");
    for (int i = 0; i < 32; ++i) check(hipGraphLaunch(exec, stream.get()), "launch");
    check(hipEventRecord(stop, stream.get()), "record stop");
    stream.finish();
    float ms;
    check(hipEventElapsedTime(&ms, start, stop), "elapsed");
    check(hipEventDestroy(start), "free start");
    check(hipEventDestroy(stop), "free stop");
    check(hipGraphExecDestroy(exec), "free exec");
    check(hipGraphDestroy(graph), "free graph");
    return ms * 1000 / 32;
}

void compare(std::ifstream& cache, hipModule_t kit, const ling::Module& loom, const Stream& stream) {
    int k, bits, width, start, strips, splits, waves;
    std::streamoff tr_at, suh_at, svh_at;
    std::cin >> k >> bits >> width >> start >> strips >> splits >> waves >> tr_at >> suh_at >> svh_at;
    const int n = 128 * strips;
    const int step = 8 * 8 * bits; // words per k tile of a 128-column strip
    const int stride = step * (k / 16);
    MappedBuffer tr(strips * stride * 4), suh(k * 2), svh(n * 2), x(k * 4);
    cache.seekg(suh_at).read(static_cast<char*>(suh.host()), k * 2);
    cache.seekg(svh_at + start * 256).read(static_cast<char*>(svh.host()), n * 2);
    // weights.zig strips(): [kt, nt, tile] -> [strip, kt, 8, tile].
    // Read only the requested columns, even for the vocabulary projection.
    for (int j = 0; j < strips; ++j) {
        for (int i = 0; i < k / 16; ++i) {
            auto* dst = static_cast<char*>(tr.host()) + 4 * (j * stride + i * step);
            cache.seekg(tr_at + 4 * step * (i * (width / 128) + start + j)).read(dst, step * 4);
        }
    }
    std::mt19937 rng(0xc178a012u + k + start);
    for (int i = 0; i < k; ++i) {
        float value = (int(rng() >> 16) - 32768) / 32768.f;
        static_cast<float*>(x.host())[i] = i % 1021 == 0 ? 40.f * value : value;
    }

    const int parts = splits * waves;
    ling::Buffer xh(k * 2), dot(parts * n * 4);
    ling::Buffer partial(splits * n * 4), counters(strips * 4);
    MappedBuffer ref(n * 4), ref_b(n * 2), out(n * 4), out_b(n * 2);
    for (auto* p : {&ref, &out}) std::memset(p->host(), 0xff, n * 4);
    for (auto* p : {&ref_b, &out_b}) std::memset(p->host(), 0xff, n * 2);
    ling::Pending pending{stream};
    tf_ds_exl3_rargs rotation{};
    rotation.n = rotation.M = 1;
    auto& r = rotation.l[0];
    r.x = addr(x);
    r.suh = addr(suh);
    r.xh = reinterpret_cast<uint64_t>(xh.data());
    r.ldx = r.K = k;
    r.x_dtype = F32;
    native(kit, stream, "tf_ds_exl3_rot_many", (k + 511) / 512, 128, 0, rotation);

    // Keep the original layer's reduction order, not the plan for a tiny N.
    check(hipMemsetAsync(counters.data(), 0, strips * 4, stream.get()), "split counters");
    tf_ds_exl3_gargs group{};
    group.n = group.M = 1;
    auto& l = group.l[0];
    l.xh = r.xh;
    l.T = addr(tr);
    l.svh = addr(svh);
    l.stride_k = step;
    l.stride_nb = stride;
    l.ldx = l.K = k;
    l.ldy = l.N = n;
    l.SK = splits;
    l.Z = reinterpret_cast<uint64_t>(partial.data());
    l.counters = reinterpret_cast<uint64_t>(counters.data());
    const auto symbol = "tf_ds_exl3_glinear_k" + std::to_string(bits * 2) + "_w" + std::to_string(waves);
    for (int dtype : {F32, BF16}) {
        l.y_dtype = dtype;
        l.y = addr(dtype == F32 ? ref : ref_b);
        native(kit, stream, symbol, strips * splits, waves * 32, waves * 128 * 4, group);
    }

    const auto mul = "mul1_" + std::to_string(k) + "_k" + std::to_string(bits) + "_p" + std::to_string(parts);
    const auto end = "finish_s" + std::to_string(splits) + "_w" + std::to_string(waves);
    const auto product = loom.kernel(mul, 32);
    const auto finish = loom.kernel(end + "_f32", 32);
    auto project = [&] {
        product.launch(stream, n / 32 * parts, 1, strips, xh.data(), tr.data(), dot.data());
        finish.launch(stream, strips, 1, strips, dot.data(), svh.data(), out.data());
    };
    project();
    loom.kernel(end + "_bf16", 32).launch(stream, strips, 1, strips, dot.data(), svh.data(), out_b.data());
    pending.finish();
    if (std::getenv("PROFILE_EXL3")) {
        l.y_dtype = F32;
        l.y = addr(ref);
        auto base = [&] { native(kit, stream, symbol, strips * splits, waves * 32, waves * 128 * 4, group); };
        const auto a = time_graph(stream, base);
        const auto b = time_graph(stream, project);
        const auto c = time_graph(stream, base);
        std::cerr << mul << " N=" << n << " HIP/Loom/HIP us: " << a << " " << b << " " << c << "\n";
    }
    for (auto* p : {&ref, &out}) std::cout.write(static_cast<char*>(p->host()), n * 4);
    for (auto* p : {&ref_b, &out_b}) std::cout.write(static_cast<char*>(p->host()), n * 2);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("invoke via python -m tests.compare");
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    Stream stream;
    ling::Module loom("build/ds41.hsaco");
    hipModule_t kit{};
    check(hipModuleLoad(&kit, argv[1]), argv[1]);
    for (int rank = 0; rank < 2; ++rank) {
        std::ifstream cache(argv[rank + 2], std::ios::binary);
        cache.exceptions(std::ios::failbit | std::ios::badbit);
        int count;
        std::cin >> count;
        for (int i = 0; i < count; ++i) compare(cache, kit, loom, stream);
    }
    check(hipModuleUnload(kit), "unload oracle");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "compare: " << e.what() << '\n';
    return 1;
}
