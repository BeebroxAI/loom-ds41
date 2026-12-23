#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <dirent.h>
#include "abi.h"
#define C(x) do{auto e=(x);if(e!=hipSuccess){printf("HIP err %d %s\n",__LINE__,hipGetErrorString(e));exit(1);}}while(0)
static std::vector<hipModule_t> ms;
static void ld(const char* d){DIR*dp=opendir(d);struct dirent*e;while(dp&&(e=readdir(dp))){if(!strstr(e->d_name,".hsaco"))continue;char p[512];snprintf(p,512,"%s/%s",d,e->d_name);hipModule_t m;if(hipModuleLoad(&m,p)==hipSuccess)ms.push_back(m);}if(dp)closedir(dp);}
static hipFunction_t F(const char*n){for(auto m:ms){hipFunction_t f;if(hipModuleGetFunction(&f,m,n)==hipSuccess)return f;}printf("missing %s\n",n);exit(1);}
static void* da(size_t n){void*p;C(hipMalloc(&p,n));C(hipMemset(p,0,n));return p;}
static void ls(hipFunction_t f,int g,int b,hipStream_t s,tf_ds_exl3_pf_args&a){void*pp[]={&a};C(hipModuleLaunchKernel(f,g,1,1,b,1,1,0,s,pp,nullptr));}
static double bench(int it, hipFunction_t f, int g, int b, hipStream_t s, tf_ds_exl3_pf_args&a){
    for(int i=0;i<5;++i)ls(f,g,b,s,a); C(hipStreamSynchronize(s));
    hipEvent_t e0,e1;hipEventCreate(&e0);hipEventCreate(&e1);std::vector<double> ts;
    for(int i=0;i<it;++i){hipEventRecord(e0,s);ls(f,g,b,s,a);hipEventRecord(e1,s);hipEventSynchronize(e1);float ms;hipEventElapsedTime(&ms,e0,e1);ts.push_back(ms);}
    std::sort(ts.begin(),ts.end());return ts[ts.size()/2];
}
int main(){
    C(hipSetDevice(0)); ld("/tmp/moe-bench/need"); ld("/tmp/moe-bench/hsaco");
    hipModule_t mw; C(hipModuleLoad(&mw,"/tmp/p6p5/npw_test.hsaco")); hipFunction_t fplc_w; C(hipModuleGetFunction(&fplc_w,mw,"native_pf_place_w"));
    const int slots=7, E=385, H=5120, I=1152, nm=64;
    size_t wb=(size_t)(I/16)*(H/16)*40*4;
    std::vector<uint64_t> hgt(E),hut(E),hdt(E);
    std::mt19937 rng(99);
    for(int e=0;e<E;++e){auto mk=[&](){void*d=da(wb);std::vector<uint8_t> h(wb);for(auto&v:h)v=rng()&0xff;C(hipMemcpy(d,h.data(),wb,hipMemcpyHostToDevice));return (uint64_t)d;};hgt[e]=mk();hut[e]=mk();hdt[e]=mk();}
    void*dgt=da(E*8),*dut=da(E*8),*ddt=da(E*8),*dk2=da(E*4);
    C(hipMemcpy(dgt,hgt.data(),E*8,hipMemcpyHostToDevice));C(hipMemcpy(dut,hut.data(),E*8,hipMemcpyHostToDevice));C(hipMemcpy(ddt,hdt.data(),E*8,hipMemcpyHostToDevice));
    std::vector<int> allk2(E,6); // test k6 and k5 below via separate arrays? run k6 first
    C(hipMemcpy(dk2,allk2.data(),E*4,hipMemcpyHostToDevice));

    hipFunction_t fc=F("tf_ds_exl3_pf_experts_count"), fplc=F("tf_ds_exl3_pf_experts_place"), fr=F("tf_ds_exl3_pf_experts_rot"),
        fgu_k=F("tf_ds_exl3_pf_experts_gu64_k6"), fgu_n=F("native_pf_gate6"), fdn=F("tf_ds_exl3_pf_experts_down64_k6"), fcb=F("tf_ds_exl3_pf_experts_combine");
    hipStream_t s; C(hipStreamCreate(&s));
    auto hs16=[](){std::vector<uint16_t> h(E*H);std::mt19937 r2(5);for(auto&v:h){float f=0.5f+(r2()%100)/100.0f;uint32_t u;memcpy(&u,&f,4);v=uint16_t((u+0x7fff+((u>>16)&1))>>16);}return h;};
    auto scarr=[&](){auto h=hs16();void*d=da(h.size()*2);C(hipMemcpy(d,h.data(),h.size()*2,hipMemcpyHostToDevice));return (uint64_t)d;};
    uint64_t suh=scarr(), svh=scarr(), xb=(uint64_t)da(4096*H*2), wtsb=(uint64_t)da(4096*slots*4), ob1=(uint64_t)da(4096*H*4), ob2=(uint64_t)da(4096*H*4);
    {std::vector<float> w(4096*slots,0.6f);C(hipMemcpy((void*)wtsb,w.data(),w.size()*4,hipMemcpyHostToDevice));}
    {std::vector<uint16_t> x(4096*H);for(auto&v:x){float f=(int(rng()%2000)-1000)/1000.0f;uint32_t u;memcpy(&u,&f,4);v=uint16_t((u+0x7fff+((u>>16)&1))>>16);}C(hipMemcpy((void*)xb,x.data(),x.size()*2,hipMemcpyHostToDevice));}

    for(int r : {100, 2048, 3000, 4096}) {
        int p=r*slots, maxjobs=p/nm+E;
        std::vector<int> hp(p);for(int i=0;i<r;++i){int u[6],n=0;while(n<6){int c=rand()%384,b=1;for(int j=0;j<n;++j)if(u[j]==c)b=0;if(b)u[n++]=c;}for(int j=0;j<6;++j)hp[i*7+j]=u[j];hp[i*7+6]=384;}
        void* ids=da(p*4);C(hipMemcpy(ids,hp.data(),p*4,hipMemcpyHostToDevice));
        tf_ds_exl3_pf_args a{};
        a.gate_ptr=(uint64_t)dgt;a.up_ptr=(uint64_t)dut;a.down_ptr=(uint64_t)ddt;a.gate_k2=(uint64_t)dk2;a.up_k2=(uint64_t)dk2;a.down_k2=(uint64_t)dk2;
        a.suh_g=suh;a.suh_u=suh;a.svh_g=svh;a.svh_u=svh;a.suh_d=svh;a.svh_d=suh;
        a.x=xb;a.ids=(uint64_t)ids;a.wts=wtsb;a.xg=(uint64_t)da((size_t)p*H*2);a.xu=(uint64_t)da((size_t)p*H*2);a.xd=(uint64_t)da((size_t)p*I*2);a.z=(uint64_t)da((size_t)p*H*4);
        a.order=(uint64_t)da(p*4);a.jobs=(uint64_t)da(3*maxjobs*4);a.meta=(uint64_t)da(2*1025*4);a.out=ob1;
        a.r=r;a.slots=slots;a.e=E;a.d=H;a.i=I;a.ldx=H;a.ldo=H;a.maxjobs=maxjobs;a.nmax=nm;a.limit=10.0f;a.x_fmt=1;
        // 1 kit place + kit gu
        ls(fc,1,1024,s,a);ls(fplc,(E+7)/8,256,s,a);ls(fr,p,256,s,a);ls(fgu_k,maxjobs*(I/128),256,s,a);ls(fdn,maxjobs*(H/256),256,s,a);ls(fcb,std::min((r*(H/4)+255)/256,8192),256,s,a);
        C(hipStreamSynchronize(s));
        // 2 place_w + native gate (note gu reads a.xg/a.xu from rot — recompute rot to be safe with separate xg? order may permute picks order identically or differently!)
        a.out=ob2;
        ls(fc,1,1024,s,a);ls(fplc_w,E,256,s,a);ls(fr,p,256,s,a);ls(fgu_n,maxjobs*(I/128),256,s,a);ls(fdn,maxjobs*(H/256),256,s,a);ls(fcb,std::min((r*(H/4)+255)/256,8192),256,s,a);
        C(hipStreamSynchronize(s));
        std::vector<float> o1((size_t)r*H),o2((size_t)r*H);
        C(hipMemcpy(o1.data(),(void*)ob1,o1.size()*4,hipMemcpyDeviceToHost));C(hipMemcpy(o2.data(),(void*)ob2,o2.size()*4,hipMemcpyDeviceToHost));
        double l2a=0,l2d=0,mx=0;int nz=0;for(size_t i=0;i<o1.size();++i){if(o1[i]!=0)nz++;double d=fabs(o1[i]-o2[i]);l2d+=d*d;l2a+=o1[i]*o1[i];if(d>mx)mx=d;}
        double pl_k=bench(30,fplc,(E+7)/8,256,s,a), pl_w=bench(30,fplc_w,E,256,s,a);
        double gu_n=bench(20,fgu_n,maxjobs*(I/128),256,s,a), gu_k=bench(20,fgu_k,maxjobs*(I/128),256,s,a);
        printf("r=%4d nz=%d relL2=%.3e maxdiff=%.4g maxval~%.2f | place kit=%.4fms place_w=%.4fms | gu_kit=%.2fms gu_nat=%.2fms\n", r, nz, sqrt(l2d/(l2a+1e-30)), mx, sqrt(l2a/o1.size()), pl_k, pl_w, gu_k, gu_n);
    }
}
