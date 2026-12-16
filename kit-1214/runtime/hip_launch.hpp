#pragma once
#include <hip/hip_runtime_api.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ling {
inline void check(hipError_t result, const char* operation) {
    if (result != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(result));
}

inline void cleanup(hipError_t result) noexcept {
    if (result != hipSuccess)
        std::fprintf(stderr, "HIP release failed: %s\n", hipGetErrorString(result));
}

class Stream {
    hipStream_t stream_{};
public:
    Stream() { check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream create"); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { cleanup(hipStreamDestroy(stream_)); }
    hipStream_t get() const { return stream_; }
    void finish() const { check(hipStreamSynchronize(stream_), "stream completion"); }
};

class Buffer {
    void* ptr_{};
public:
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr_, bytes), "allocate"); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cleanup(hipFree(ptr_)); }
    void* data() const { return ptr_; }
};

// Drain queued consumers even if a later launch fails. Neither mapped
// activations nor registered expert pages may be reused before completion.
struct Pending {
    const Stream& stream;
    bool finished = false;
    ~Pending() {
        if (!finished) cleanup(hipStreamSynchronize(stream.get()));
    }
    void finish() {
        stream.finish();
        finished = true;
    }
};

// Coherent host memory for synchronous APU calls. The CPU may reuse an
// input or read a result only after the owning stream has completed.
class MappedBuffer {
    struct Allocation {
        void* ptr{};
        explicit Allocation(size_t bytes) {
            check(hipHostMalloc(&ptr, bytes, hipHostMallocMapped), "allocate mapped buffer");
        }
        ~Allocation() { cleanup(hipHostFree(ptr)); }
    } storage_;
    void* device_{};
public:
    explicit MappedBuffer(size_t bytes) : storage_(bytes) {
        check(hipHostGetDevicePointer(&device_, storage_.ptr, 0), "map buffer");
    }
    MappedBuffer(const MappedBuffer&) = delete;
    MappedBuffer& operator=(const MappedBuffer&) = delete;
    void* host() const { return storage_.ptr; }
    void* data() const { return device_; }
};

// Loom 0.3.0 gfx1151: one 32-bit index followed by aligned global pointers.
// Let HIP pack by declared metadata rather than assuming a packed C struct.
class Kernel {
    hipFunction_t fn_{};
    unsigned threads_;
public:
    Kernel(hipModule_t module, const char* name, unsigned threads) : threads_(threads) {
        check(hipModuleGetFunction(&fn_, module, name), name);
    }
    template<class... Buffers>
    void launch(const Stream& stream, unsigned groups, unsigned rows,
                uint32_t scalar, Buffers... buffers) const {
        std::array<void*, 1 + sizeof...(Buffers)> args{&scalar, &buffers...};
        check(hipModuleLaunchKernel(fn_, groups, rows, 1, threads_, 1, 1, 0,
                                    stream.get(), args.data(), nullptr), "kernel launch");
    }
};

class Module {
    hipModule_t module_{};
public:
    explicit Module(const char* path) { check(hipModuleLoad(&module_, path), path); }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() { cleanup(hipModuleUnload(module_)); }
    Kernel kernel(const std::string& name, unsigned threads) const {
        return Kernel(module_, name.c_str(), threads);
    }
};
} // namespace ling
