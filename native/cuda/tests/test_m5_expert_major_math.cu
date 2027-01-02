/*
 * Independent synthetic CUDA MXFP4 expert-major parity fixture.
 * Portions incorporate or derive from BloodEngine (https://github.com/jjang-ai/bloodengine,
 * https://bloodengine.ai), originally engineered by Jinho "Eric" Jang
 * (@jjang-ai / @dealignai) and Blackwellboy (@Blackwellboy).
 * Copyright (c) 2026 Jinho Jang and Blackwellboy.
 * MIT License with Mandatory Attribution & Provenance Terms; upstream LICENSE/NOTICE retained.
 */
#include "spark_m5_expert_major.h"
#include "spark_mistral5.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

using namespace bloodengine::spark::mistral5;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);std::exit(1); }} while(0)
#define CUDA(x) do { const auto e_=(x); if(e_!=cudaSuccess){std::fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(e_));std::exit(1);}}while(0)
template<typename T> struct Device {
    T* p=nullptr;
    size_t n=0;
    explicit Device(size_t count):n(count) { CUDA(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(T))); }
    ~Device(){if(p) (void)cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void set(const std::vector<T>& a) { CHECK(a.size()<=n); CUDA(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t count) const { CHECK(count<=n); std::vector<T> a(count);CUDA(cudaMemcpy(a.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost));return a; }
    void poison(){CUDA(cudaMemset(p,0xff,n*sizeof(T)));}
};
static uint32_t rng(uint32_t& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static void exact(float x,float y,const char* stage,uint32_t M,uint32_t row) {
    if (!std::isfinite(x)||!std::isfinite(y)||bits(x)!=bits(y)) {
        std::fprintf(stderr,"FAIL %s M=%u offset=%u old=%08x new=%08x\n",stage,M,row,bits(x),bits(y));std::exit(1);
    }
}
static void fill_proj(std::vector<uint8_t>& h,size_t base,size_t w,size_t s,uint32_t N,uint32_t K,uint32_t& state) {
    for(size_t i=0;i<static_cast<size_t>(N)*K/2;++i) h[base+w+i]=static_cast<uint8_t>(rng(state));
    // Small, finite powers of two with varying scale; never emit UE8M0 NaN/overflow.
    for(size_t i=0;i<static_cast<size_t>(N)*K/32;++i) h[base+s+i]=static_cast<uint8_t>(123u+rng(state)%5u);
}
struct Fixture {
    uint32_t L,I,E,top;
    bool relu;
    M5StrataMxfp4Layout lay;
    Device<uint8_t> bank;
    Fixture(uint32_t l,uint32_t i,uint32_t e,uint32_t k,bool r):
        L(l),I(i),E(e),top(k),relu(r),lay(M5StrataMxfp4Layout::make(l,i,r)),
        bank(static_cast<size_t>(e)*lay.expert_bytes) {
        uint32_t state=0x1bc38ad1u;
        std::vector<uint8_t> h(bank.n,0u);
        for(uint32_t expert=0;expert<E;++expert){
            const size_t base=expert*lay.expert_bytes;
            fill_proj(h,base,lay.w1_w_off,lay.w1_s_off,I,L,state);
            if(!relu)fill_proj(h,base,lay.up_w_off,lay.up_s_off,I,L,state);
            fill_proj(h,base,lay.down_w_off,lay.down_s_off,L,I,state);
        }
        bank.set(h);
    }
    template<uint32_t R=4u>
    uint32_t run(uint32_t M,uint32_t cap,uint32_t slot_capacity,uint32_t pattern) {
        uint32_t state=0x9a71348du+M*37u+pattern;
        std::vector<float>x(static_cast<size_t>(M)*L);
        for(auto& v:x)v=static_cast<float>(static_cast<int32_t>(rng(state)%65u)-32)*0.015625f;
        std::vector<int32_t> ids(M*top);
        std::vector<float>w(M*top);
        for(uint32_t m=0;m<M;++m)for(uint32_t k=0;k<top;++k){
            const uint32_t sl=m*top+k;
            // Distinguishable hot/cold experts, duplicates across and within rows,
            // nonuniform router weights including exact zero and signed zero.
            uint32_t expert=0;
            if(pattern==0)expert=1u;
            else if(pattern==1)expert=(k%3u==0u)?(m*3u+k)%E:(m+k)%4u;
            else expert=(m*top+k)%E;
            ids[sl]=static_cast<int32_t>(expert);
            w[sl]=(k%4u==0)?0.f:((k%7u==0)?-0.f:(static_cast<float>((rng(state)%17u)+1u)/64.f));
        }
        // One token baseline is also full old path. Each subsequent candidate wave
        // reuses scratch with guards; compare intermediate outputs, not just final answer.
        uint32_t total_waves=0;
        bool any_nonzero=false;
        for(uint32_t m0=0;m0<M;){
            const uint32_t mc=std::min(cap,M-m0);CHECK(mc>0);
            const uint32_t routes=mc*top;
            const auto begin=ids.begin()+m0*top;
            std::vector<int32_t> sub_ids(begin,begin+routes);
            std::vector<float> sub_w(w.begin()+m0*top,w.begin()+m0*top+routes);
            std::vector<float> sub_x(x.begin()+static_cast<size_t>(m0)*L,x.begin()+static_cast<size_t>(m0+mc)*L);
            std::vector<const uint8_t*> h_ptrs;
            for(int32_t id:sub_ids)h_ptrs.push_back(bank.p+static_cast<size_t>(id)*lay.expert_bytes);
            M5ExpertMajorPlanT<R> plan;
            CHECK(m5_build_expert_major_plan(sub_ids.data(),mc,top,E,slot_capacity,plan));
            std::vector<uint32_t> coverage(routes,0);
            for(const auto& wave:plan.waves){
                CHECK(wave.expert_count>0&&wave.expert_count<=slot_capacity);
                for(uint32_t i=0;i<wave.tile_count;++i){
                    const auto& t=plan.tiles[wave.first_tile+i];
                    CHECK(t.count>=1&&t.count<=R&&t.ptr_idx<wave.expert_count);
                    const auto eid=plan.experts[wave.first_expert+t.ptr_idx];
                    for(uint32_t j=0;j<t.count;++j){
                        CHECK(t.slots[j]<routes&&sub_ids[t.slots[j]]==static_cast<int32_t>(eid));++coverage[t.slots[j]];
                    }
                }
            }
            for(uint32_t c:coverage)CHECK(c==1);
            Device<const uint8_t*> ptrs(routes);ptrs.set(h_ptrs);
            Device<int32_t> di(routes);di.set(sub_ids);
            Device<float> dx(static_cast<size_t>(mc)*L);dx.set(sub_x);
            Device<float> dw(routes);dw.set(sub_w);
            Device<float> old_a(static_cast<size_t>(routes)*I);
            Device<float> old_d(static_cast<size_t>(routes)*L),new_d(static_cast<size_t>(routes)*L);
            Device<float> old_y(static_cast<size_t>(mc)*L),new_y(static_cast<size_t>(mc)*L);
            old_a.poison();old_d.poison();new_d.poison();old_y.poison();new_y.poison();
            constexpr float clamp=7.0f,inv=1.0f/clamp;
            if(relu) {
                k_m5_strata_mxfp4_w1_relu2_pdl<<<dim3((I+15)/16,routes),128>>>(ptrs.p,lay,dx.p,old_a.p,mc,top,clamp,inv);
            }else{
                k_m5_strata_mxfp4_gu_swiglu_pdl<<<dim3((I+3)/4,routes),128>>>(ptrs.p,lay,dx.p,old_a.p,mc,top);
            }
            CUDA(cudaGetLastError());
            k_m5_strata_mxfp4_down_pdl<<<dim3((L+3)/4,routes),128>>>(ptrs.p,lay,old_a.p,old_d.p,mc,top);
            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());
            auto a0=old_a.get(old_a.n);
            for(const auto& wave:plan.waves){
                std::vector<const uint8_t*> wave_ptrs;
                for(uint32_t i=0;i<wave.expert_count;++i)
                    wave_ptrs.push_back(bank.p+static_cast<size_t>(plan.experts[wave.first_expert+i])*lay.expert_bytes);
                std::vector<M5ExpertMajorTileT<R>> tiles(plan.tiles.begin()+wave.first_tile,plan.tiles.begin()+wave.first_tile+wave.tile_count);
                Device<const uint8_t*> unique_ptrs(wave_ptrs.size());unique_ptrs.set(wave_ptrs);
                Device<M5ExpertMajorTileT<R>> d_tiles(tiles.size());d_tiles.set(tiles);
                Device<float> new_a(tiles.size()*R*I);new_a.poison();
                if constexpr (R == 4u) {
                    if(relu) {
                        k_m5_strata_expertmajor_w1_relu2_pdl<<<dim3((I+15)/16,wave.tile_count),128>>>(unique_ptrs.p,lay,d_tiles.p,dx.p,new_a.p,wave.tile_count,top,clamp,inv);
                    }else{
                        k_m5_strata_expertmajor_gu_swiglu_pdl<<<dim3((I+3)/4,wave.tile_count),128>>>(unique_ptrs.p,lay,d_tiles.p,dx.p,new_a.p,wave.tile_count,top);
                    }
                } else {
                    CHECK(relu);
                    k_m5_strata_expertmajor_w1_relu2_tile_pdl<R><<<dim3((I+15)/16,wave.tile_count),128>>>(unique_ptrs.p,lay,d_tiles.p,dx.p,new_a.p,wave.tile_count,top,clamp,inv);
                }
                CUDA(cudaGetLastError());
                if constexpr (R == 4u)
                    k_m5_strata_expertmajor_down_pdl<<<dim3((L+3)/4,wave.tile_count),128>>>(unique_ptrs.p,lay,d_tiles.p,new_a.p,new_d.p,wave.tile_count);
                else
                    k_m5_strata_expertmajor_down_tile_pdl<R><<<dim3((L+3)/4,wave.tile_count),128>>>(unique_ptrs.p,lay,d_tiles.p,new_a.p,new_d.p,wave.tile_count);
                CUDA(cudaGetLastError());
                CUDA(cudaDeviceSynchronize()); // safe retirement before pointer/activation reuse
                auto a1=new_a.get(new_a.n);
                for(size_t j=0;j<tiles.size();++j)for(uint32_t lane=0;lane<tiles[j].count;++lane)
                    for(uint32_t i=0;i<I;++i){
                        const size_t sl=static_cast<size_t>(tiles[j].slots[lane])*I+i;
                        exact(a0[sl],a1[(j*R+lane)*I+i],"activation",M,static_cast<uint32_t>(sl));
                    }
                ++total_waves;
            }
            k_m5_moe_weighted_reduce_pdl<<<dim3((L+255)/256,mc),256>>>(old_d.p,di.p,dw.p,old_y.p,mc,top,L,0,E);
            CUDA(cudaGetLastError());
            k_m5_moe_weighted_reduce_pdl<<<dim3((L+255)/256,mc),256>>>(new_d.p,di.p,dw.p,new_y.p,mc,top,L,0,E);
            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());
            auto d0=old_d.get(old_d.n),d1=new_d.get(new_d.n);
            for(uint32_t i=0;i<d0.size();++i)exact(d0[i],d1[i],"down route-slot",M,i);
            auto y0=old_y.get(old_y.n),y1=new_y.get(new_y.n);
            for(uint32_t i=0;i<y0.size();++i){exact(y0[i],y1[i],"ordered weighted reduce",M,i);any_nonzero|=(y0[i]!=0);}
            m0+=mc;
        }
        CHECK(any_nonzero); // avoid trivial zero-output parity
        return total_waves;
    }
};
template<typename Kernel>
static void inspect_kernel(const char* name, uint32_t width, Kernel kernel, bool require_zero_local) {
    cudaFuncAttributes a{};
    int blocks=0, max_threads=0;
    CUDA(cudaFuncGetAttributes(&a,kernel));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,128,0));
    CUDA(cudaDeviceGetAttribute(&max_threads,cudaDevAttrMaxThreadsPerMultiProcessor,0));
    std::printf("width=%u kernel=%s regs=%d local_bytes=%zu smem_bytes=%zu blocks_per_sm=%d resident_threads_fraction=%.3f\n",
                width,name,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,blocks,
                static_cast<double>(blocks*128)/max_threads);
    if(require_zero_local) CHECK(a.localSizeBytes==0u);
}
template<uint32_t R> static void inspect_alternative() {
    inspect_kernel("w1_relu2",R,k_m5_strata_expertmajor_w1_relu2_tile_pdl<R>,true);
    inspect_kernel("down",R,k_m5_strata_expertmajor_down_tile_pdl<R>,true);
}
int main(){
    CUDA(cudaSetDevice(0));
    inspect_kernel("w1_relu2",4u,k_m5_strata_expertmajor_w1_relu2_pdl,false);
    inspect_kernel("down",4u,k_m5_strata_expertmajor_down_pdl,false);
    inspect_alternative<1u>();inspect_alternative<2u>();inspect_alternative<8u>();
    uint32_t waves=0,cases=0;
    for(bool relu:{true,false}){
        Fixture f(64,256,16,10,relu);
        for(uint32_t M:{1u,15u,16u,17u,31u,32u,33u,63u,64u,65u,129u})
            for(uint32_t mode=0;mode<3;++mode){
                waves+=f.run(M,(mode==0)?16u:((mode==1)?32u:64u),(mode==0)?8u:((mode==1)?4u:1u),mode);++cases;}
    }
    // Real Nano dimensions: small number of routes, same exact weights in both arms.
    Fixture nano(768,4096,16,10,true);
    waves+=nano.run(1,16,16,1);++cases;
    waves+=nano.run(17,32,4,1);++cases;
    auto alternatives = [&](auto width) {
        constexpr uint32_t R = decltype(width)::value;
        Fixture f(64,256,16,10,true);
        for(uint32_t M:{1u,15u,16u,17u,31u,32u,33u,63u,64u,65u,129u})
            for(uint32_t mode=0;mode<3;++mode) {
                waves+=f.run<R>(M,(mode==0)?16u:((mode==1)?32u:64u),(mode==0)?8u:((mode==1)?4u:1u),mode);++cases;
            }
        waves+=nano.run<R>(1,16,16,1);++cases;
        waves+=nano.run<R>(17,32,4,1);++cases;
        std::printf("PASS width %u\n",R);
    };
    alternatives(std::integral_constant<uint32_t, 1u>{});
    alternatives(std::integral_constant<uint32_t, 2u>{});
    alternatives(std::integral_constant<uint32_t, 8u>{});
    std::printf("PASS: %u CUDA MoE cases, %u waves; finite bitwise activation, down slot, ordered reduce\n",cases,waves);
}
