#include <cstring>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#define CK(x) do { auto e=(x); if(e!=hipSuccess){printf("ERR %d %s\n", __LINE__, hipGetErrorString(e)); exit(1);} } while(0)
int main() {
    CK(hipSetDevice(0));
    hipModule_t mod; CK(hipModuleLoad(&mod, "/tmp/int8-pf/gemm_i8.o"));
    hipFunction_t f_q, f_128, f_n64, f_64;
    CK(hipModuleGetFunction(&f_q, mod, "_Z7quant_xPKDhPaPfii"));
    CK(hipModuleGetFunction(&f_128, mod, "_Z7gemm_i8ILi128ELi128ELi4ELi2EEvPKaPKfS1_S3_Pfiiii"));
    CK(hipModuleGetFunction(&f_n64, mod, "_Z7gemm_i8ILi128ELi64ELi4ELi1EEvPKaPKfS1_S3_Pfiiii"));
    CK(hipModuleGetFunction(&f_64, mod, "_Z7gemm_i8ILi64ELi64ELi2ELi2EEvPKaPKfS1_S3_Pfiiii"));

    int shapes[][3] = {{1024,5120,1280},{2048,5120,1280},{1024,5120,512},{1024,1280,16384},{2048,1280,16384},{1024,4096,4096},{1024,4096,5120}};
    for (auto& sh : shapes) {
        int M=sh[0], K=sh[1], N=sh[2], KT=K/128;
        size_t szX=(size_t)M*K, szW=(size_t)N*K, szY=(size_t)M*N;
        __fp16* dxh; float* dsx; int8_t* dqx; int8_t* dqw; float* dsw; float* dout;
        CK(hipMalloc(&dxh, szX*2)); CK(hipMalloc(&dqx, szX)); CK(hipMalloc(&dsx, (size_t)M*KT*4));
        CK(hipMalloc(&dqw, szW)); CK(hipMalloc(&dsw, (size_t)N*KT*4)); CK(hipMalloc(&dout, szY*4));
        std::vector<uint16_t> xh(szX); std::vector<int8_t> qw(szW); std::vector<float> sw(N*KT);
        std::vector<float> wref(szW);
        std::mt19937 rng(123); std::normal_distribution<float> nd(0.f, 1.f);
        for (size_t i=0;i<szX;++i) {
            float v = nd(rng);
            uint16_t bits; memcpy(&bits, &v, 4); // convert via __fp16 host helper below
        }
        // host float->half
        auto f2h = [](float f)->uint16_t { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; };
        std::vector<uint16_t> xhb(szX);
        for (size_t i=0;i<szX;++i) xhb[i] = f2h(nd(rng) * 0.02f);
        CK(hipMemcpy(dxh, xhb.data(), szX*2, hipMemcpyHostToDevice));
        for (size_t g=0; g<N/1 && g<(size_t)KT; ++g) {} // quantize W group-128 on host
        // W is [N, K], group along K of 128:
        for (int n=0;n<N;++n) for (int g=0;g<KT;++g) {
            float mx=0; for(int k=0;k<128;++k){ float v=nd(rng)*0.01f; wref[(size_t)(n/1)*K + g*128+k] = v; }
        }
        // compute exact reference on a subsample of rows/cols (first 32 rows, first 512 cols) to save CPU time
        for (int n=0;n<N;++n) {
            for (int g=0;g<KT;++g) {
                float mx=0;
                for (int k=0;k<128;++k) { float v = wref[(size_t)n*K + g*128 + k]; mx = fmaxf(mx, fabsf(v)); }
                float s = mx/127.f; if (s<=0) s=1.f; sw[n*KT+g]=s;
                for (int k=0;k<128;++k) {
                    int q = std::min(127, std::max(-127, (int)lrintf(wref[(size_t)n*K + g*128 + k]/s)));
                    qw[(size_t)n*K + g*128 + k] = (int8_t)q;
                }
            }
        }
        CK(hipMemcpy(dqw, qw.data(), szW, hipMemcpyHostToDevice));
        CK(hipMemcpy(dsw, sw.data(), (size_t)N*KT*4, hipMemcpyHostToDevice));

        // accuracy vs exact W @ x on rows 0..15, cols 0..255 using dequantized qw/sw and exact xh
        std::vector<float> out(szY), xhost(szX);
        for (size_t i=0;i<szX;++i) { __fp16 h; memcpy(&h, &xhb[i], 2); xhost[i] = (float)h; }

        auto run_q = [&](){ void* a[] = {&dxh, &dqx, &dsx, &M, &K}; CK(hipLaunchKernel(f_q, dim3(M, KT), dim3(128), a, 0, nullptr)); };
        auto run_128 = [&](){ int os=N; void* a[] = {&dqx, &dsx, &dqw, &dsw, &dout, &M, &N, &K, &os}; CK(hipLaunchKernel(f_128, dim3(N/128, M/128), dim3(256), a, 0, nullptr)); };
        auto run_n64 = [&](){ int os=N; void* a[] = {&dqx, &dsx, &dqw, &dsw, &dout, &M, &N, &K, &os}; CK(hipLaunchKernel(f_n64, dim3(N/64, M/128), dim3(128), a, 0, nullptr)); };
        auto run_64  = [&](){ int os=N; void* a[] = {&dqx, &dsx, &dqw, &dsw, &dout, &M, &N, &K, &os}; CK(hipLaunchKernel(f_64, dim3(N/64, M/64), dim3(128), a, 0, nullptr)); };

        hipEvent_t e0, e1, e2; hipEventCreate(&e0); hipEventCreate(&e1); hipEventCreate(&e2);
        auto bench = [&](const char* nm, auto fn) {
            for (int i=0;i<10;++i) fn();
            CK(hipDeviceSynchronize());
            float best=1e9;
            for (int rep=0;rep<5;++rep) {
                hipEventRecord(e0);
                for (int i=0;i<50;++i) fn();
                hipEventRecord(e1); hipEventSynchronize(e1);
                float ms; hipEventElapsedTime(&ms, e0, e1); best = fminf(best, ms/50.f);
            }
            double tfl = 2.0*M*N*K / (best*1e-3) / 1e12;
            printf("  %-12s %8.4f ms (%6.1f TF/s)\n", nm, best, tfl);
        };
        printf("m=%d k=%d n=%d:\n", M, K, N);
        bench("quant_x", run_q);
        bench("i8 128x128", run_128);
        bench("i8 128x64", run_n64);
        bench("i8 64x64", run_64);
        run_128(); CK(hipDeviceSynchronize());
        CK(hipMemcpy(out.data(), dout, szY*4, hipMemcpyDeviceToHost));
        double se=0, sy=0, dot=0, ny=0;
        for (int m=0;m<16;++m) for (int n=0;n<256;++n) {
            double ref=0; for (int k=0;k<K;++k) {
                float wq = qw[(size_t)n*K+k] * sw[n*KT + k/128]; // quant weight effect
                ref += (double)xhost[(size_t)m*K+k] * wq;
            }
            double got = out[(size_t)m*N+n];
            se += (got-ref)*(got-ref); sy += ref*ref; dot += got*ref; ny += got*got;
        }
        printf("  rel_L2_vs_dequantW = %.5f%%, cos = %.6f\n", 100.0*sqrt(se/sy), dot/sqrt(ny*sy+1e-30));

        hipFree(dxh); hipFree(dqx); hipFree(dsx); hipFree(dqw); hipFree(dsw); hipFree(dout);
    }
}
