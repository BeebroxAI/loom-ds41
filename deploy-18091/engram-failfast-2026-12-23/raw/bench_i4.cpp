#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#define CK(x) do { auto e=(x); if(e!=hipSuccess){printf("ERR line %d %s\n", __LINE__, hipGetErrorString(e)); exit(1);} } while(0)
int main() {
    CK(hipSetDevice(0));
    hipModule_t mod; CK(hipModuleLoad(&mod, "/tmp/int8-pf/gemm_i4.o"));
    hipFunction_t f64, f128, fn64;
    CK(hipModuleGetFunction(&f64, mod, "_Z7gemm_i4ILi128ELi128ELi4ELi2ELi64EEvPKhPKfS1_S3_Pfiiii"));
    CK(hipModuleGetFunction(&f128, mod, "_Z7gemm_i4ILi128ELi128ELi4ELi2ELi128EEvPKhPKfS1_S3_Pfiiii"));
    CK(hipModuleGetFunction(&fn64, mod, "_Z7gemm_i4ILi128ELi64ELi4ELi1ELi64EEvPKhPKfS1_S3_Pfiiii"));

    int shapes[][2] = {{5120,1280},{5120,512},{1280,16384},{4096,4096},{4096,5120}};
    auto f2h = [](float f)->uint16_t { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; };
    auto h2f = [](uint16_t u)->float { __fp16 h; memcpy(&h, &u, 2); return (float)h; };

    for (auto& sh : shapes) {
        int K=sh[0], N=sh[1];
        size_t szW=(size_t)N*K;
        std::vector<float> w(szW); std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 0.01f);
        for (size_t i=0;i<szW;++i) w[i]=nd(rng);
        // quantize W per 128 and per 64 groups on host -> packed bytes
        auto quantW = [&](int GS, std::vector<uint8_t>& qw, std::vector<float>& sw){
            qw.resize(szW/2); sw.resize((size_t)N*(K/GS));
            for (int n=0;n<N;++n) for (int g=0;g<K/GS;++g) {
                float mx=0; for(int t=0;t<GS;++t) mx=fmaxf(mx, fabsf(w[(size_t)n*K+g*GS+t]));
                float s = mx>1e-20f? mx/7.f : 1.f; sw[(size_t)n*(K/GS)+g]=s;
                for (int t=0;t<GS;t+=2) {
                    float v0=w[(size_t)n*K+g*GS+t]/s, v1=w[(size_t)n*K+g*GS+t+1]/s;
                    int q0=std::min(7,std::max(-7,(int)lrintf(v0))), q1=std::min(7,std::max(-7,(int)lrintf(v1)));
                    qw[(size_t)n*(K/2) + g*(GS/2) + t/2] = (uint8_t)((q0&15)|((q1&15)<<4));
                }
            }
        };
        for (int M : {1024, 2048}) {
            size_t szX=(size_t)M*K;
            std::vector<uint16_t> xh(szX);
            for (size_t i=0;i<szX;++i) xh[i]=f2h(nd(rng)*2.f); // rotated activations scale
            __fp16 *dxh; CK(hipMalloc(&dxh, szX*2)); CK(hipMemcpy(dxh,xh.data(),szX*2,hipMemcpyHostToDevice));
            void *dqw, *dsw, *dqx, *dsx, *dout; float *dsxq; uint8_t *dqxq;
            CK(hipMalloc(&dqx, szX/2)); CK(hipMalloc(&dsx, (size_t)M*(K/64)*4));
            CK(hipMalloc(&dqw, szW/2)); CK(hipMalloc(&dsw, (size_t)N*(K/64)*4)); CK(hipMalloc(&dout, (size_t)M*N*4));
            hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
            printf("k=%d n=%d m=%d:\n", K, N, M);

            for (int variant=0; variant<3; ++variant) {
                int gs = variant==1 ? 128 : 64;
                std::vector<uint8_t> qw; std::vector<float> sw;
                quantW(gs, qw, sw);
                CK(hipMemcpy(dqw, qw.data(), szW/2, hipMemcpyHostToDevice));
                CK(hipMemcpy(dsw, sw.data(), (size_t)N*(K/gs)*4, hipMemcpyHostToDevice));
                hipFunction_t f = variant==2 ? fn64 : (gs==64 ? f64 : f128);
                int BN = variant==2 ? 64 : 128;
                void* args[] = {&dqx, &dsx, &dqw, &dsw, &dout, nullptr, nullptr, nullptr, nullptr};
                int mm=M, nn=N, kk=K, os=N; args[5]=&mm; args[6]=&nn; args[7]=&kk; args[8]=&os;
                // quant_x kernel not compiled in gemm_i4.o? check: quant4_x IS in same .hip! load it:
                static hipFunction_t fq64=nullptr, fq128=nullptr;
                if (!fq64) {
                    hipModuleGetFunction(&fq64, mod, "_Z8quant4_xILi64EEvPKDhPhPfii");
                    hipModuleGetFunction(&fq128, mod, "_Z8quant4_xILi128EEvPKDhPhPfii");
                }
                hipFunction_t fq = gs==64 ? fq64 : fq128;
                auto run_all = [&](){
                    void* aq[] = {&dxh, &dqx, &dsx, &mm, &kk};
                    CK(hipLaunchKernel(fq, dim3(M, K/gs), dim3(gs), aq, 0, nullptr));
                    CK(hipLaunchKernel(f, dim3(N/BN, (M+127)/128), dim3(variant==2?128:256), args, 0, nullptr));
                };
                for(int i=0;i<10;++i) run_all(); CK(hipDeviceSynchronize());
                float best=1e9;
                for(int r=0;r<5;++r){
                    hipEventRecord(e0); for(int i=0;i<50;++i) run_all(); hipEventRecord(e1); hipEventSynchronize(e1);
                    float ms; hipEventElapsedTime(&ms,e0,e1); if(ms/50<best) best=ms/50;
                }
                std::vector<float> out(szX/(K)*0 + (size_t)M*N);
                CK(hipMemcpy(out.data(), dout, (size_t)M*N*4, hipMemcpyDeviceToHost));
                // accuracy on first 16 rows, 256 cols vs fp32 exact and vs dequant W
                std::vector<float> xhf(szX);
                for(size_t i=0;i<szX;++i) xhf[i]=h2f(xh[i]);
                double se=0, sy=0, dot=0, ng=0, sew=0;
                for(int m=0;m<16;++m) for(int n=0;n<256;++n){
                    double yref=0, ydq=0;
                    for(int k=0;k<K;++k){
                        int byte = qw[(size_t)n*(K/2) + k/2];
                        int nib = (k%2==0)? (byte&15) : ((byte>>4)&15);
                        int qi = nib<8?nib:nib-16;
                        double wdq = qi * sw[(size_t)n*(K/gs) + k/gs];
                        yref += (double)xhf[(size_t)m*K+k] * w[(size_t)n*K+k];
                        ydq  += (double)xhf[(size_t)m*K+k] * wdq;
                    }
                    double g = out[(size_t)m*N+n];
                    se += (g-yref)*(g-yref); sew += (g-ydq)*(g-ydq); sy += yref*yref; dot += g*yref; ng += g*g;
                }
                printf("  %-14s tot %.4f ms (%5.1f TOPS) | relL2_vs_FP32=%.2f%% cos=%.5f (act+wt quant L2=%.2f%%)\n",
                       variant==2?"i4 128x64 G64":(gs==64?"i4 128x128 G64":"i4 128x128 G128"),
                       best, 2.0*M*N*K/(best*1e-3)/1e12, 100*sqrt(se/sy), dot/sqrt(ng*sy+1e-30), 100*sqrt(sew/sy));
            }
            hipFree(dxh); hipFree(dqx); hipFree(dsx); hipFree(dqw); hipFree(dsw); hipFree(dout);
        }
    }
}
