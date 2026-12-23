#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <functional>
#include "abi.h"
#define HIP_CHECK(x) do { hipError_t _e=(x); if(_e!=hipSuccess){fprintf(stderr,"HIP %s %d\n",__LINE__,hipGetErrorString(_e));exit(1);} } while(0)
static std::vector<hipModule_t> mods;
static std::unordered_map<std::string, hipFunction_t> cache;
static void load_dir(const char* dir){
    DIR*d=opendir(dir); if(!d)return; struct dirent*e;
    while((e=readdir(d))){ if(!strstr(e->d_name,".hsaco"))continue; char p[512]; snprintf(p,512,"%s/%s",dir,e->d_name); hipModule_t m; if(hipModuleLoad(&m,p)==hipSuccess) mods.push_back(m); }
    closedir(d);
}
static hipFunction_t F(const char* n){
    if(cache.count(n)) return cache[n];
    for(auto m:mods){ hipFunction_t f; if(hipModuleGetFunction(&f,m,n)==hipSuccess){cache[n]=f;return f;} }
    fprintf(stderr,"missing %s\n",n); exit(1);
}
static double bench_ms(int iters, std::function<void(hipStream_t)> fn){
    hipStream_t s; HIP_CHECK(hipStreamCreate(&s));
    for(int i=0;i<5;++i) fn(s);
    HIP_CHECK(hipStreamSynchronize(s));
    std::vector<double> ts; hipEvent_t e0,e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    for(int i=0;i<iters;++i){ HIP_CHECK(hipEventRecord(e0,s)); fn(s); HIP_CHECK(hipEventRecord(e1,s)); HIP_CHECK(hipEventSynchronize(e1)); float ms; HIP_CHECK(hipEventElapsedTime(&ms,e0,e1)); ts.push_back(ms); }
    std::sort(ts.begin(),ts.end()); HIP_CHECK(hipStreamDestroy(s)); return ts[ts.size()/2];
}
static void* da(size_t n){void*p;HIP_CHECK(hipMalloc(&p,n));HIP_CHECK(hipMemset(p,0,n));return p;}
static void ls(hipFunction_t f, int gx, int b, hipStream_t s, tf_ds_exl3_pf_args& a){void*pp[]={&a};HIP_CHECK(hipModuleLaunchKernel(f,gx,1,1,b,1,1,0,s,pp,nullptr));}

// mode: 0=k6 pure, 1=k5 pure, 2=mixed k5+k6 experts half/half
static void run_case(const char* label, int r, int nm, int nat_mode, int mode, int calls) {
    const int slots=7, E=385, H=5120, I=1152;
    const int p = r*slots, maxjobs = p/nm + E;
    std::vector<uint64_t> hgt(E),hut(E),hdt(E); std::vector<int> hk2g(E), hk2d(E);
    for(int e=0;e<E;++e){
        size_t wb=(size_t)(I/16)*(H/16)*40*4;
        hgt[e]=(uint64_t)da(wb); hut[e]=(uint64_t)da(wb); hdt[e]=(uint64_t)da(wb);
        hk2g[e] = (mode==0)?6:((mode==1)?5:(e%2?5:6));
        hk2d[e] = hk2g[e];
    }
    void* dgt=da(E*8),*dut=da(E*8),*ddt=da(E*8),*dk2g=da(E*4),*dk2d=da(E*4);
    HIP_CHECK(hipMemcpy(dgt,hgt.data(),E*8,hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dut,hut.data(),E*8,hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ddt,hdt.data(),E*8,hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk2g,hk2g.data(),E*4,hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk2d,hk2d.data(),E*4,hipMemcpyHostToDevice));
    std::vector<int> hpick(p); srand(42);
    for(int i=0;i<r;++i){int used[6],nu=0;while(nu<6){int c=rand()%384;bool dup=false;for(int j=0;j<nu;++j)if(used[j]==c)dup=true;if(!dup)used[nu++]=c;}for(int j=0;j<6;++j)hpick[i*slots+j]=used[j];hpick[i*slots+6]=384;}
    tf_ds_exl3_pf_args a{};
    a.gate_ptr=(uint64_t)dgt;a.up_ptr=(uint64_t)dut;a.down_ptr=(uint64_t)ddt;
    a.gate_k2=(uint64_t)dk2g;a.up_k2=(uint64_t)dk2g;a.down_k2=(uint64_t)dk2d;
    a.suh_g=(uint64_t)da(E*H*2);a.suh_u=(uint64_t)da(E*H*2);a.svh_g=(uint64_t)da(E*I*2);a.svh_u=(uint64_t)da(E*I*2);a.suh_d=(uint64_t)da(E*I*2);a.svh_d=(uint64_t)da(E*H*2);
    a.x=(uint64_t)da((size_t)r*H*2); a.ids=(uint64_t)da(p*4); HIP_CHECK(hipMemcpy((void*)a.ids,hpick.data(),p*4,hipMemcpyHostToDevice));
    a.wts=(uint64_t)da(p*4); a.xg=(uint64_t)da((size_t)p*H*2); a.xu=(uint64_t)da((size_t)p*H*2); a.xd=(uint64_t)da((size_t)p*I*2); a.z=(uint64_t)da((size_t)p*H*4);
    a.order=(uint64_t)da(p*4); a.jobs=(uint64_t)da(3*maxjobs*4); a.meta=(uint64_t)da(2*1025*4); a.out=(uint64_t)da((size_t)r*H*4);
    a.r=r;a.slots=slots;a.e=E;a.d=H;a.i=I;a.ldx=H;a.ldo=H;a.maxjobs=maxjobs;a.nmax=nm;a.limit=10.0f;a.x_fmt=1;

    hipFunction_t fc=F("tf_ds_exl3_pf_experts_count"), fr=F("tf_ds_exl3_pf_experts_rot"), fcomb=F("tf_ds_exl3_pf_experts_combine");
    bool use_nat_place = (nat_mode == 1 && nm == 64);
    bool use_nat_gate = (nat_mode == 1 || nat_mode == 2) && nm == 64;
    hipFunction_t fplc = use_nat_place ? F("native_pf_place") : F("tf_ds_exl3_pf_experts_place");
    int g_plc = use_nat_place ? E : (E+7)/8;

    hipFunction_t fg4 = use_nat_gate ? F("native_pf_gate4") : F("tf_ds_exl3_pf_experts_gu64_k4");
    hipFunction_t fg6 = use_nat_gate ? F("native_pf_gate6") : (nm==128 ? F("tf_ds_exl3_pf_experts_gu128_k6") : F("tf_ds_exl3_pf_experts_gu64_k6"));
    hipFunction_t fg5 = nm==64 ? F("native_pf_gate5_64") : F("native_pf_gate5_128");
    hipFunction_t fd5 = nm==64 ? F("native_pf_down5_64") : F("tf_ds_exl3_pf_experts_down128_k6");
    hipFunction_t fd6 = nm==64 ? F("tf_ds_exl3_pf_experts_down64_k6") : F("tf_ds_exl3_pf_experts_down128_k6");

    double t_c=bench_ms(25,[&](hipStream_t s){ls(fc,1,1024,s,a);});
    double t_pl=bench_ms(25,[&](hipStream_t s){ls(fplc,g_plc,256,s,a);});
    double t_r=bench_ms(25,[&](hipStream_t s){ls(fr,p,256,s,a);});
    double t_gu=0;
    if(mode==0) t_gu=bench_ms(25,[&](hipStream_t s){ls(fg6,maxjobs*(I/128),256,s,a);});
    else if(mode==1) t_gu=bench_ms(25,[&](hipStream_t s){ls(fg5,maxjobs*(I/128),256,s,a);});
    else t_gu=bench_ms(25,[&](hipStream_t s){a.gate_k2=(uint64_t)dk2g; ls(fg5,maxjobs*(I/128),256,s,a); ls(fg6,maxjobs*(I/128),256,s,a);});
    double t_dn=0;
    if(mode==0) t_dn=bench_ms(25,[&](hipStream_t s){ls(fd6,maxjobs*(H/256),256,s,a);});
    else if(mode==1) t_dn=bench_ms(25,[&](hipStream_t s){ls(fd5,maxjobs*(H/256),256,s,a);});
    else t_dn=bench_ms(25,[&](hipStream_t s){ls(fd5,maxjobs*(H/256),256,s,a); ls(fd6,maxjobs*(H/256),256,s,a);});
    double t_cb=bench_ms(25,[&](hipStream_t s){ls(fcomb,std::min((r*(H/4)+255)/256,8192),256,s,a);});
    double prod = t_c+t_pl+t_r+t_gu+t_dn;
    printf("%-52s r=%d nm=%3d | gu=%5.2f dn=%5.2f rot=%4.2f c+pl=%4.2f prod=%5.2f (+comb=%5.2f) perCall | %d calls -> %.2f ms per 4096 tok (prod) %.2f (incl comb)\n",
           label, r, nm, t_gu, t_dn, t_r, t_c+t_pl, prod, t_cb, calls, calls*prod, calls*(prod+t_cb));
    fflush(stdout);
    for(int e=0;e<E;++e){hipFree((void*)hgt[e]);hipFree((void*)hut[e]);hipFree((void*)hdt[e]);}
    for(void* q : {dgt,dut,ddt,dk2g,dk2d,(void*)a.suh_g,(void*)a.suh_u,(void*)a.svh_g,(void*)a.svh_u,(void*)a.suh_d,(void*)a.svh_d,(void*)a.x,(void*)a.ids,(void*)a.wts,(void*)a.xg,(void*)a.xu,(void*)a.xd,(void*)a.z,(void*)a.order,(void*)a.jobs,(void*)a.meta,(void*)a.out}) hipFree(q);
}

int main(){
    HIP_CHECK(hipSetDevice(0));
    load_dir("/tmp/moe-bench/kit/objects"); load_dir("/tmp/moe-bench/hsaco");
    for(int mode=0;mode<3;++mode){
        const char* mn = mode==0?"K6 pure":(mode==1?"K5 pure":"mixed K5+K6 (2 launches)");
        printf("===== %s =====\n", mn);
        run_case("A current prod (2x r2048 nm64 native)", 2048, 64, 1, mode, 2);
        run_case("B P6 stock guard (r4096 nm64 kit place/gu64)", 4096, 64, false, mode, 1);
        run_case("C1 r4096 nm64 kit place + native gate", 4096, 64, 2, mode, 1);
        run_case("C2 r4096 nm64 native place + native gate (UNSAFE place)", 4096, 64, 1, mode, 1);
        run_case("D default nm128 (r4096 nm128 kit)", 4096, 128, false, mode, 1);
    }
}
