// tests.lora supplies one local projection at a time. Exercise the symbols in
// the server's actual decode image; return the FP32 intermediate as well as Y.
#include "hip_launch.hpp"
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>

namespace {
using ling::MappedBuffer;

void read_bytes(void* dst, size_t bytes) {
    if (!std::cin.read(static_cast<char*>(dst), bytes)) throw std::runtime_error("short LoRA input");
}

void run(const ling::Kernel& down, const ling::Kernel& up, const ling::Stream& stream) {
    uint32_t dims[6];
    read_bytes(dims, sizeof(dims));
    const auto [k, n, rank, groups, fp32, shared] = dims;
    if (!k || k > 5120 || k % 4 || !n || n > 16384 || n % 32 || fp32 > 1 ||
        (rank != 16 && rank != 32) || (groups != 1 && groups != 4) || shared > fp32)
        throw std::runtime_error("invalid LoRA shape");
    constexpr int rows = 17;
    const size_t stride = groups * n * (fp32 ? 4 : 2);
    const size_t at_bytes = groups * rank * k * 4, b_bytes = groups * rank * n * 4;
    const size_t x_bytes = rows * groups * k * 2, mid_stride = groups * rank * 4;
    MappedBuffer at(at_bytes), b(b_bytes), x(x_bytes), mid(rows * mid_stride), y(rows * stride);
    std::vector<char> base(rows * stride);
    read_bytes(at.host(), at_bytes);
    read_bytes(b.host(), b_bytes);
    read_bytes(x.host(), x_bytes);
    read_bytes(base.data(), base.size());
    std::optional<MappedBuffer> shared_base;
    if (shared) {
        shared_base.emplace(rows * stride);
        read_bytes(shared_base->host(), rows * stride);
    }
    for (int m : {1, 5, rows}) {
        std::memset(mid.host(), 0xff, m * mid_stride);
        std::memcpy(y.host(), base.data(), m * stride);
        ling::Pending pending{stream};
        down.launch(stream, rank, m * groups, k, x.data(), at.data(), mid.data(), groups - 1);
        up.launch(stream, n / 32, m * groups, n, mid.data(), b.data(), y.data(), fp32,
                  rank, groups - 1, shared ? shared_base->data() : nullptr);
        pending.finish();
        std::cout.write(static_cast<char*>(mid.host()), m * mid_stride);
        std::cout.write(static_cast<char*>(y.host()), m * stride);
    }
    std::cout.flush();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("expected decode.hsaco");
    ling::Module module(argv[1]);
    const auto down = module.kernel("lora_down", 256), up = module.kernel("lora_up", 128);
    ling::Stream stream;
    while (std::cin.peek() != EOF) run(down, up, stream);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
