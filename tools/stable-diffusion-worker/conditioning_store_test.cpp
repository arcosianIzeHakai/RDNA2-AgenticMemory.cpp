#include "rdna2_conditioning_store.h"
#include "conditioning/conditioner.h"
#include <iostream>
#include <stdexcept>
#include <string>

static void expect(bool value,const char* message){if(!value)throw std::runtime_error(message);}
static SDCondition fixture() {
    SDCondition c;
    c.c_crossattn=sd::Tensor<float>({2,2},{1,2,3,4});
    c.c_vector=sd::Tensor<float>({2},{0.25f,-0.5f});
    c.c_concat=sd::Tensor<float>({1,1},{9});
    c.c_t5_ids=sd::Tensor<int32_t>({2},{-1,12});
    c.c_t5_weights=sd::Tensor<float>({2},{1,0.5f});
    c.c_input_ids=sd::Tensor<int32_t>({1},{42});
    c.c_position_ids=sd::Tensor<int32_t>({1},{8});
    c.c_token_types=sd::Tensor<int32_t>({1},{3});
    c.c_vinput_mask=sd::Tensor<int32_t>({1},{1});
    c.c_image_embeds.emplace_back(7,sd::Tensor<float>({1},{2}));
    c.c_ref_images.emplace_back(std::vector<int64_t>{1},std::vector<float>{3});
    c.c_ref_audios.emplace_back(std::vector<int64_t>{1},std::vector<float>{4});
    c.c_reference_blocks.push_back({MiniMaxH3ReferenceKind::VIDEO_AUDIO,1,2,3});
    c.extra_c_crossattns.emplace_back(std::vector<int64_t>{1},std::vector<float>{5});
    return c;
}
int main(int argc,char** argv) {
    try {
        expect(argc==3,"Expected mode and absolute cache directory");
        std::string mode=argv[1];
        rdna2_store::configure(argv[2],mode=="identity-miss"?"other-model":"model-build-backend",mode=="budget-miss"?1:64ull<<20);
        ConditionerParams p;p.text=mode=="prompt-miss"?"other":mode.find("large")==0?"large":"hello";
        p.width=512;p.height=768;p.clip_skip=2;p.system_prompt="system";
        std::vector<sd::Tensor<float>> refs;
        refs.emplace_back(std::vector<int64_t>{2},std::vector<float>{1,mode=="reference-miss"?3.f:2.f});
        p.ref_images=&refs;
        if(mode=="large-write"){
            SDCondition c;c.c_crossattn=sd::Tensor<float>(std::vector<int64_t>{3*1024*1024},std::vector<float>(3*1024*1024,0.75f));
            rdna2_store::save(p,c);expect(rdna2_store::counters().writes==1,"large write failed");
        } else if(mode=="write"){
            auto c=fixture();rdna2_store::save(p,c);
            expect(rdna2_store::counters().writes==1,"write failed");
        } else {
            SDCondition c;bool found=rdna2_store::lookup(p,c);
            if(mode=="large-read"){
                expect(found && c.c_crossattn.numel()==3*1024*1024,"large read shape failed");
                expect(c.c_crossattn.values().front()==0.75f && c.c_crossattn.values().back()==0.75f,"large data mismatch");
            } else if(mode=="read"){
                expect(found,"restart lookup failed");
                expect(c.c_crossattn.shape()==std::vector<int64_t>({2,2}),"shape mismatch");
                expect(c.c_crossattn.values()==std::vector<float>({1,2,3,4}),"float mismatch");
                expect(c.c_t5_ids.values()==std::vector<int32_t>({-1,12}),"int mismatch");
                expect(c.c_image_embeds.at(0).first==7 && c.c_ref_images.at(0).values().at(0)==3,"reference mismatch");
                expect(c.c_ref_audios.at(0).values().at(0)==4 && c.extra_c_crossattns.at(0).values().at(0)==5,"tensor list mismatch");
                expect(c.c_reference_blocks.at(0).kind==MiniMaxH3ReferenceKind::VIDEO_AUDIO &&
                       c.c_reference_blocks.at(0).frame_index==3,"block mismatch");
            } else expect(!found,"unexpected cache hit");
        }
        return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
