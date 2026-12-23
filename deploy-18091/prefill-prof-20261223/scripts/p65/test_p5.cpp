#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define HIP_CHECK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { fprintf(stderr, "HIP err %s at line %d: %s\n", #x, __LINE__, hipGetErrorString(_e)); exit(1); } } while (0)

#include "abi.h"

static float bf2f(uint16_t u) { uint32_t v = (uint32_t)u << 16; float f; memcpy(&f, &v, 4); return f; }

static void* dalloc(size_t b) { void* p = nullptr; HIP_CHECK(hipMalloc(&p, b ? b : 4)); HIP_CHECK(hipMemset(p, 0, b ? b : 4)); return p; }

struct BufSet {
    void *q, *wsrc, *wlo, *comp, *csc, *idx, *pos, *pm, *pl, *po, *sink, *out, *rbase, *cbase;
    int rows, n_idx, splits, flags, ring_size;
    size_t out_bytes, part_bytes;

    void alloc(int r, int ni, int sp, int fl) {
        rows = r; n_idx = ni; splits = sp; flags = fl; ring_size = 65536;
        HIP_CHECK(hipMalloc(&q, (size_t)r*32*512*2));
        HIP_CHECK(hipMalloc(&wsrc, (size_t)ring_size*512*2));
        HIP_CHECK(hipMalloc(&wlo, 64));
        HIP_CHECK(hipMalloc(&comp, (size_t)ring_size*256));
        HIP_CHECK(hipMalloc(&csc, (size_t)ring_size*32));
        HIP_CHECK(hipMalloc(&idx, (size_t)r*(ni > 0 ? ni : 1)*8));
        HIP_CHECK(hipMalloc(&pos, (size_t)r*8));
        HIP_CHECK(hipMalloc(&sink, 32*4));
        out_bytes = (size_t)r*32*512*2;
        part_bytes = (size_t)r*32*sp*512*4;
        size_t pm_bytes = (size_t)r*2*sp*16*4;
        HIP_CHECK(hipMalloc(&pm, pm_bytes)); HIP_CHECK(hipMalloc(&pl, pm_bytes)); HIP_CHECK(hipMalloc(&po, part_bytes));
        HIP_CHECK(hipMalloc(&out, out_bytes));
        HIP_CHECK(hipMalloc(&rbase, (size_t)r*8)); HIP_CHECK(hipMalloc(&cbase, (size_t)r*8));
        fill();
    }
    void fill() {
        std::mt19937 rng(12345 + rows*7 + n_idx + flags*13);
        std::normal_distribution<float> nd(0.f, 0.5f);
        std::vector<uint16_t> hq(rows*32*512), hw(ring_size*512);
        auto f2bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); };
        for (auto& v : hq) v = f2bf(nd(rng));
        for (auto& v : hw) v = f2bf(nd(rng));
        HIP_CHECK(hipMemcpy(q, hq.data(), hq.size()*2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(wsrc, hw.data(), hw.size()*2, hipMemcpyHostToDevice));
        std::vector<uint8_t> hc((size_t)ring_size*256), hs((size_t)ring_size*32);
        for (auto& b : hc) b = rng() & 0xFF;
        for (auto& b : hs) { b = (uint8_t)(0x30 + (rng() % 32)); if (rng() & 1) b |= 0x80; } // moderate E4M3 scales ~0.5..2, avoid NaN
        HIP_CHECK(hipMemcpy(comp, hc.data(), hc.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(csc, hs.data(), hs.size(), hipMemcpyHostToDevice));
        std::vector<int64_t> hp(rows), hb(rows), hidx((size_t)rows*(n_idx > 0 ? n_idx : 1));
        for (int i = 0; i < rows; ++i) {
            hp[i] = 5000 + (i % 1024);
            hb[i] = 1000 + (i % 500);
            for (int j = 0; j < n_idx; ++j) {
                uint32_t r = rng() % 100;
                int mode = getenv("IDX_MODE") ? atoi(getenv("IDX_MODE")) : 0;
                hidx[(size_t)i*n_idx + j] = (mode==0 && r<8) ? -1 : (int64_t)(mode==1 ? (i*512+j)%16000 : (mode==2 ? (j*7)%16000 : (i*512+j)%16000));
            }
        }
        HIP_CHECK(hipMemcpy(pos, hp.data(), rows*8, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(rbase, hb.data(), rows*8, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(cbase, hb.data(), rows*8, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(idx, hidx.data(), hidx.size()*8, hipMemcpyHostToDevice));
        std::vector<float> sk(32); for (auto& s : sk) s = -1.0f + 0.05f * (int)(rng()%40);
        HIP_CHECK(hipMemcpy(sink, sk.data(), 32*4, hipMemcpyHostToDevice));
        int64_t wlo_v = 5000 - 400;
        HIP_CHECK(hipMemcpy(wlo, &wlo_v, 8, hipMemcpyHostToDevice));
    }
    void freeAll() {
        for (void* p : {q, wsrc, wlo, comp, csc, idx, pos, pm, pl, po, sink, out, rbase, cbase}) hipFree(p);
    }
};

static tf_ds_aux_attn_args mkargs(const BufSet& b) {
    tf_ds_aux_attn_args a{};
    a.q=(uint64_t)b.q; a.wsrc=(uint64_t)b.wsrc; a.wlo=(uint64_t)b.wlo; a.comp=(uint64_t)b.comp; a.csc=(uint64_t)b.csc;
    a.idx=(uint64_t)b.idx; a.pos=(uint64_t)b.pos;
    a.pm=(uint64_t)b.pm; a.pl=(uint64_t)b.pl; a.po=(uint64_t)b.po;
    a.sink=(uint64_t)b.sink; a.out=(uint64_t)b.out; a.rbase=(uint64_t)b.rbase; a.cbase=(uint64_t)b.cbase;
    a.ring_size=b.ring_size; a.n_idx=b.n_idx; a.rows=b.rows; a.heads=32; a.win=128; a.splits=b.splits; a.flags=b.flags; a.scale=0.04419417382415922f;
    return a;
}

static void attrs(hipFunction_t f, const char* label, int* nb_out) {
    int regs=0, ssz=0, lsz=0, nb=0;
    HIP_CHECK(hipFuncGetAttribute(&regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, f));
    HIP_CHECK(hipFuncGetAttribute(&ssz, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f));
    HIP_CHECK(hipFuncGetAttribute(&lsz, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f));
    HIP_CHECK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0));
    printf("[%s] regs=%d shared=%d local=%d -> blocks/WGP=%d (waves/WGP=%d)\n", label, regs, ssz, lsz, nb, nb*8);
    *nb_out = nb;
}

static double timeKernel(hipFunction_t f, const BufSet& b) {
    auto a = mkargs(b);
    hipStream_t s; HIP_CHECK(hipStreamCreate(&s));
    for (int i = 0; i < 10; ++i) {
        void* pp[] = { &a };
        HIP_CHECK(hipModuleLaunchKernel(f, b.rows, 1, b.splits, 256, 1, 1, 0, s, pp, nullptr));
    }
    HIP_CHECK(hipStreamSynchronize(s));
    std::vector<double> ts;
    hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    for (int rep = 0; rep < 7; ++rep) {
        HIP_CHECK(hipEventRecord(e0, s));
        for (int i = 0; i < 20; ++i) {
            void* pp[] = { &a };
            HIP_CHECK(hipModuleLaunchKernel(f, b.rows, 1, b.splits, 256, 1, 1, 0, s, pp, nullptr));
        }
        HIP_CHECK(hipEventRecord(e1, s));
        HIP_CHECK(hipStreamSynchronize(s));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        ts.push_back(ms / 20.0);
    }
    std::sort(ts.begin(), ts.end());
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1)); HIP_CHECK(hipStreamDestroy(s));
    return ts[3];
}


static double timeIsolated(hipFunction_t f, const BufSet& b) {
    auto a = mkargs(b);
    hipStream_t s; HIP_CHECK(hipStreamCreate(&s));
    hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    std::vector<double> ts;
    for (int i = 0; i < 30; ++i) {
        void* pp[] = { &a };
        HIP_CHECK(hipEventRecord(e0, s));
        HIP_CHECK(hipModuleLaunchKernel(f, b.rows, 1, b.splits, 256, 1, 1, 0, s, pp, nullptr));
        HIP_CHECK(hipEventRecord(e1, s));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 5) ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1)); HIP_CHECK(hipStreamDestroy(s));
    return ts[ts.size()/2];
}

int main() {
    HIP_CHECK(hipSetDevice(0)); { hipDeviceProp_t pr; hipGetDeviceProperties(&pr,0); printf("L2 cache size = %.1f MB\n", pr.l2CacheSize/1048576.0); }
    hipModule_t ms, mu;
    HIP_CHECK(hipModuleLoad(&ms, "/tmp/p6p5/stock_kit_aux_obj.hsaco"));
    HIP_CHECK(hipModuleLoad(&mu, "/tmp/p6p5/built_aux_obj.hsaco"));
    hipFunction_t fs, fu;
    HIP_CHECK(hipModuleGetFunction(&fs, ms, "tf_ds_aux_sparse_attn_h32_d512"));
    HIP_CHECK(hipModuleGetFunction(&fu, mu, "tf_ds_aux_sparse_attn_h32_d512"));
    int nbs=0, nbu=0;
    attrs(fs, "stock", &nbs);
    attrs(fu, "union", &nbu);

    struct Case { const char* name; int r, ni, sp, fl; };
    std::vector<Case> cases = {
        {"prompt fp4 rows=1024", 1024, 512, 1, 14},
        {"prompt fp4 rows=2048", 2048, 512, 1, 14},
        {"prompt fp4 ring rows=1024", 1024, 512, 1, 15},
        {"prompt fp4 ring+base rows=1024", 1024, 512, 1, 31},
        {"prompt bf16 comp rows=1024", 1024, 512, 1, 10},
        {"prompt window-only rows=1024", 1024, 0, 1, 8},
        {"prompt tail rows=333 n_idx=400", 333, 400, 1, 14},
        {"decode fp4 rows=16 sp=8", 16, 512, 8, 6},
        {"decode fp4 ring rows=4 sp=8", 4, 512, 8, 7},
        {"decode ring window-only rows=1 sp=8", 1, 0, 8, 1},
    };
    bool all_exact = true;
    for (auto& c : cases) {
        BufSet bs, bu; bs.alloc(c.r, c.ni, c.sp, c.fl); bu.alloc(c.r, c.ni, c.sp, c.fl);
        auto as = mkargs(bs), au = mkargs(bu);
        hipStream_t s; HIP_CHECK(hipStreamCreate(&s));
        void* ps[] = { &as }; HIP_CHECK(hipModuleLaunchKernel(fs, c.r, 1, c.sp, 256, 1, 1, 0, s, ps, nullptr));
        void* pu[] = { &au }; HIP_CHECK(hipModuleLaunchKernel(fu, c.r, 1, c.sp, 256, 1, 1, 0, s, pu, nullptr));
        HIP_CHECK(hipStreamSynchronize(s));
        int bad = 0; double maxdiff = 0;
        if (c.fl & 8) {
            std::vector<uint16_t> o1(c.r*32*512), o2(c.r*32*512);
            HIP_CHECK(hipMemcpy(o1.data(), bs.out, o1.size()*2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o2.data(), bu.out, o2.size()*2, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < o1.size(); ++i) if (o1[i] != o2[i]) { bad++; maxdiff = std::max(maxdiff, (double)fabs(bf2f(o1[i]) - bf2f(o2[i]))); }
        } else {
            size_t nb = (size_t)c.r*2*c.sp*16*4;
            std::vector<uint8_t> m1(nb), m2(nb), l1(nb), l2(nb);
            HIP_CHECK(hipMemcpy(m1.data(), bs.pm, nb, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(m2.data(), bu.pm, nb, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(l1.data(), bs.pl, nb, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(l2.data(), bu.pl, nb, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < nb; ++i) if (m1[i] != m2[i] || l1[i] != l2[i]) bad++;
            std::vector<uint8_t> p1(bs.part_bytes), p2(bu.part_bytes);
            HIP_CHECK(hipMemcpy(p1.data(), bs.po, bs.part_bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(p2.data(), bu.po, bu.part_bytes, hipMemcpyDeviceToHost));
            int pbad = 0;
            for (size_t i = 0; i < bs.part_bytes; ++i) if (p1[i] != p2[i]) pbad++;
            printf("  partial m/l byte-diff=%d po byte-diff=%d\n", bad, pbad);
            bad += pbad;
        }
        printf("CASE %-34s byte/word mismatches=%d maxdiff=%.6g %s\n", c.name, bad, maxdiff, bad == 0 ? "EXACT" : "MISMATCH");
        if (bad) all_exact = false;
        double ts = timeKernel(fs, bs), tu = timeKernel(fu, bu);
        double is = timeIsolated(fs, bs), iu = timeIsolated(fu, bu);
        printf("   timing(batch20): stock=%.4f union=%.4f (%.3fx) | isolated: stock=%.4f union=%.4f (%.3fx)\n", ts, tu, ts/tu, is, iu, is/iu);
        bs.freeAll(); bu.freeAll();
        hipStreamDestroy(s);
    }
    printf("ALL_EXACT=%d\n", (int)all_exact);
    return all_exact ? 0 : 2;
}
