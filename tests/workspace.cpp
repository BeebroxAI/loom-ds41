// Exercise the four production kernels in decode.hsaco, reusing the hidden
// and lag buffers across both visits just as the engine does.
#include "hip_launch.hpp"
#include <cstring>
#include <iostream>
#include <vector>

namespace {
using ling::MappedBuffer;
constexpr int rows = 17, hc = 4, d = 5120, rank = 128;
constexpr size_t h_bytes = hc * d * sizeof(uint16_t), pre_bytes = hc * sizeof(float);
constexpr size_t pair_bytes = hc * 2 * d * sizeof(float), mid_bytes = hc * rank * sizeof(float);

void read_bytes(void* dst, size_t bytes) {
    if (!std::cin.read(static_cast<char*>(dst), bytes)) throw std::runtime_error("short workspace input");
}

void write_bytes(const MappedBuffer& buf, size_t bytes) {
    std::cout.write(static_cast<const char*>(buf.host()), bytes);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("expected decode.hsaco");
    ling::Module module(argv[1]);
    const auto save = module.kernel("workspace_save", 256), norm = module.kernel("workspace_norm", 256);
    const auto down = module.kernel("workspace_down", 256), up = module.kernel("workspace_up", 128);
    ling::Stream stream;
    MappedBuffer at(2 * d * rank * 4), b(rank * d * 4), gs(hc * d * 4), gm(hc * d * 4);
    read_bytes(at.host(), 2 * d * rank * 4);
    read_bytes(b.host(), rank * d * 4);
    read_bytes(gs.host(), hc * d * 4);
    read_bytes(gm.host(), hc * d * 4);
    std::vector<char> initial(rows * h_bytes), initial_pre(rows * pre_bytes), state(rows * h_bytes);
    read_bytes(initial.data(), initial.size());
    read_bytes(initial_pre.data(), initial_pre.size());
    read_bytes(state.data(), state.size());
    MappedBuffer h(rows * h_bytes), pre(rows * pre_bytes), anchor(rows * h_bytes), lag(rows * pre_bytes);
    MappedBuffer pair(rows * pair_bytes), mid(rows * mid_bytes), ratio(rows * pre_bytes);
    for (int n : {1, 5, rows}) {
        std::memcpy(h.host(), initial.data(), n * h_bytes);
        std::memcpy(pre.host(), initial_pre.data(), n * pre_bytes);
        ling::Pending pending{stream};
        save.launch(stream, hc, n, d, h.data(), pre.data(), anchor.data(), lag.data());
        stream.finish();
        if (std::memcmp(anchor.host(), initial.data(), n * h_bytes) ||
            std::memcmp(lag.host(), initial_pre.data(), n * pre_bytes))
            throw std::runtime_error("anchor capture mismatch");
        std::memcpy(h.host(), state.data(), n * h_bytes);
        std::memset(pre.host(), 0xff, n * pre_bytes);
        norm.launch(stream, hc, n, d, anchor.data(), h.data(), lag.data(), pre.data(), pair.data(), ratio.data());
        down.launch(stream, rank, n, d, pair.data(), at.data(), mid.data());
        up.launch(stream, d / 32, n, d, mid.data(), b.data(), gs.data(), gm.data(), anchor.data(),
                  pair.data(), ratio.data(), h.data());
        pending.finish();
        write_bytes(pre, n * pre_bytes);
        write_bytes(pair, n * pair_bytes);
        write_bytes(ratio, n * pre_bytes);
        write_bytes(mid, n * mid_bytes);
        write_bytes(h, n * h_bytes);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
