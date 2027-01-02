/*
 * Independent synthetic expert-major routing planner oracle.
 * Portions incorporate or derive from BloodEngine (https://github.com/jjang-ai/bloodengine,
 * https://bloodengine.ai), originally engineered by Jinho "Eric" Jang
 * (@jjang-ai / @dealignai) and Blackwellboy (@Blackwellboy).
 * Copyright (c) 2026 Jinho Jang and Blackwellboy.
 * MIT License with Mandatory Attribution & Provenance Terms; upstream LICENSE/NOTICE retained.
 */
#include "spark_m5_expert_major.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

using namespace bloodengine::spark::mistral5;
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);std::exit(1);}}while(0)
static uint32_t rng(uint32_t& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}

template<uint32_t R> static void run(){
    static_assert(sizeof(M5ExpertMajorTileT<R>) == (2u+R)*sizeof(uint32_t));
    static_assert(std::is_standard_layout_v<M5ExpertMajorTileT<R>> && std::is_trivially_copyable_v<M5ExpertMajorTileT<R>>);
    uint32_t state=0x8acd7241u,cases=0,waves=0,tiles=0;
    M5ExpertMajorPlanT<R> p;
    for(uint32_t M:{1u,15u,16u,17u,31u,32u,33u,63u,64u,65u,129u})
      for(uint32_t top:{1u,4u,10u})
        for(uint32_t E:{1u,16u,37u})
          for(uint32_t cap:{1u,4u,8u,16u,64u})
            for(uint32_t mode=0;mode<3;++mode) {
                std::vector<int32_t> ids(M*top);
                for(uint32_t i=0;i<ids.size();++i)
                    ids[i]=static_cast<int32_t>((mode==0?0u:(mode==1?(i%top)%3u:rng(state)))%E);
                const auto original=ids;
                std::map<uint32_t,std::vector<uint32_t>> oracle;
                for(uint32_t i=0;i<ids.size();++i)oracle[static_cast<uint32_t>(ids[i])].push_back(i);
                CHECK(m5_build_expert_major_plan(ids.data(),M,top,E,cap,p));
                CHECK(ids==original);
                CHECK(p.experts.size()==oracle.size());
                uint32_t idx=0;
                for(const auto& kv:oracle)CHECK(p.experts[idx++]==kv.first);
                uint32_t first_e=0,first_t=0;
                std::map<uint32_t,std::vector<uint32_t>> reconstructed;
                std::vector<uint32_t> coverage(ids.size(),0u);
                for(const auto& w:p.waves){
                    CHECK(w.first_expert==first_e&&w.first_tile==first_t);
                    CHECK(w.expert_count>0&&w.expert_count<=cap&&w.tile_count>0);
                    CHECK(w.first_expert+w.expert_count<=p.experts.size());
                    CHECK(w.first_tile+w.tile_count<=p.tiles.size());
                    for(uint32_t i=0;i<w.tile_count;++i){
                        const auto& t=p.tiles[w.first_tile+i];
                        CHECK(t.ptr_idx<w.expert_count&&t.count>=1&&t.count<=R);
                        const uint32_t eid=p.experts[w.first_expert+t.ptr_idx];
                        for(uint32_t lane=0;lane<t.count;++lane){
                            CHECK(t.slots[lane]<ids.size()&&ids[t.slots[lane]]==static_cast<int32_t>(eid));
                            ++coverage[t.slots[lane]];
                            reconstructed[eid].push_back(t.slots[lane]);
                        }
                        for(uint32_t lane=t.count;lane<R;++lane)CHECK(t.slots[lane]==t.slots[0]);
                    }
                    first_e+=w.expert_count;first_t+=w.tile_count;++waves;
                }
                CHECK(first_e==p.experts.size()&&first_t==p.tiles.size());
                CHECK(reconstructed==oracle);
                for(uint32_t c:coverage)CHECK(c==1u);
                ++cases;tiles+=static_cast<uint32_t>(p.tiles.size());
            }
    const int32_t negative[]={0,-1},too_large[]={0,16};
    CHECK(!m5_build_expert_major_plan(negative,1,2,16,8,p));
    CHECK(!m5_build_expert_major_plan(too_large,1,2,16,8,p));
    CHECK(!m5_build_expert_major_plan(nullptr,1,2,16,8,p));
    CHECK(!m5_build_expert_major_plan(too_large,0,2,16,8,p));
    CHECK(!m5_build_expert_major_plan(too_large,1,2,16,0,p));
    std::printf("PASS: tile width %u: %u independent planner cases, %u capacity waves, %u tiles; exact complete stable route-slot coverage\n",R,cases,waves,tiles);
}


int main() { run<1u>(); run<2u>(); run<4u>(); run<8u>(); }
