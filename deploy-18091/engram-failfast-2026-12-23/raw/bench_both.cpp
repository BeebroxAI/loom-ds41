#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#define CK(x) do { auto e=(x); if(e!=hipSuccess){printf("ERR %d %s\n", __LINE__, hipGetErrorString(e)); exit(1);} } while(0)
int main() {
    CK(hipSetDevice(0));
    hipModule_t md, me;
    CK(hipModuleLoad(&md, "/tmp/moe-bench/hsaco/decode.hsaco"));
    CK(hipModuleLoad(&me, "/tmp/int8-pf/exl3_gemm.hsaco"));
    hipFunction_t f_df, f_g128, f_g256;
    CK(hipModuleGetFunction(&f_df, md, "dense_f16_mm"));
    CK(hipModuleGetFunction(&f_g128, me, "tf_ds_exl3_gemm_k10_m128"));
    CK(hipModuleGetFunction(&f_g256, me, "tf_ds_exl3_gemm_k10_m256"));
    // dense_f16_mm args: (w, x, y, k, n, rows, ldx(i64), ldy(i64), out_f32(i32))
    // exl3.gemm args: (xh, words, s_k(i64), s_nb(i64), svh, out, os(i64), m(i32), k(i32), n(i32), out_f32(i32))
    int shapes[][2] = {{5120,1280},{5120,512},{1280,16384},{4096,4096},{4096,5120}};
    for (auto& sh : shapes) {
        int K=sh[0], N=sh[1];
        void *dw, *dx, *dy, *dwords, *dsvh;
        CK(hipMalloc(&dw, (size_t)K*N*2)); CK(hipMalloc(&dsvh, N*2));
        CK(hipMemset(dsvh, 0x3c, N*2));
        for (int M : {1024, 2048}) {
            CK(hipMalloc(&dx, (size_t)M*K*2)); CK(hipMalloc(&dy, (size_t)M*N*4));
            int64_t ldx=K, ldy=N, os=N; int otf=1, k=K, n=N, m=M;
            int64_t sk = 4*8*(int64_t)(K/(10/2)); // exl3_linear.strides: TW=4*K2, stride_k = 8*TW = 32*K2? K2=10 -> TW=20 -> 8*TW=160
            // exact from exl3_linear.zig: tw=4*k2=40, s[0]=8*tw=320, s[1]=(k/16)*8*tw
            int64_t tw = 4*10; int64_t s0 = 8*tw, s1 = (K/16)*8*tw;
            size_t words_sz = (size_t)N/128 * (size_t)s1 * 4 + (size_t)s0 * 16;
            CK(hipMalloc(&dwords, words_sz)); CK(hipMemset(dwords, 0x11, words_sz));
            void* args_df[] = {&dw, &dx, &dy, &k, &n, &m, &ldx, &ldy, &otf};
            void* args_g[] = {&dx, &dwords, &s0, &s1, &dsvh, &dy, &os, &m, &k, &n, &otf};
            hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
            auto bench = [&](const char* nm, hipFunction_t f, int gx, int gy, int th, void** a) {
                for (int i=0;i<10;++i) hipLaunchKernel(f, dim3(gx,gy), dim3(th), a, 0, nullptr);
                hipDeviceSynchronize();
                float best=1e9;
                for (int r=0;r<5;++r) {
                    hipEventRecord(e0);
                    for (int i=0;i<50;++i) hipLaunchKernel(f, dim3(gx,gy), dim3(th), a, 0, nullptr);
                    hipEventRecord(e1); hipEventSynchronize(e1);
                    float ms; hipEventElapsedTime(&ms, e0, e1); if (ms/50<best) best=ms/50;
                }
                printf("  %-16s %.3f ms (%.1f TF/s)\n", nm, best, 2.0*M*N*K/(best*1e-3)/1e12);
            };
            printf("k=%d n=%d m=%d:\n", K, N, M);
            bench("dense_f16_mm", f_df, N/128, (M+127)/128, 256, args_df);
            // exl3 grid: strips = n/128, programs per strip = ceil(m/bm): grid.x = strips * ceil(m/bm)
            bench("exl3 m128", f_g128, (N/128)*((M+127)/128), 1, 256, args_g);
            bench("exl3 m256", f_g256, (N/128)*((M+255)/256), 1, 256, args_g);
            hipFree(dx); hipFree(dy); hipFree(dwords);
        }
        hipFree(dw); hipFree(dsvh);
    }
}
