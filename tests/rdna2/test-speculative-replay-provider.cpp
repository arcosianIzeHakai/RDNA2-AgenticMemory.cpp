#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common.h"
#include "speculative.h"
#include "speculative-replay.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

struct replay_fixture final : common_speculative_replay_provider {
    std::string key; uint32_t vocab=64; llama_tokens source; bool busy=false,throws=false;
    mutable size_t calls=0,cap_seen=0;
    replay_fixture(std::string k,llama_tokens s):key(std::move(k)),source(std::move(s)){}
    const std::string & scope_key() const noexcept override{return key;}
    uint32_t n_vocab() const noexcept override{return vocab;}
    common_speculative_replay_status draft_after(size_t i,llama_token cur,size_t cap,llama_tokens&out,std::string&)const override{
        ++calls;cap_seen=cap;if(throws)throw std::runtime_error("provider threw");if(busy)return common_speculative_replay_status::temporarily_unavailable;
        if(i>=source.size()||source[i]!=cur)return common_speculative_replay_status::no_match;
        const size_t first=i+1;if(first>=source.size())return common_speculative_replay_status::exhausted;
        const size_t last=first+std::min(cap,source.size()-first);out.assign(source.begin()+first,source.begin()+last);return common_speculative_replay_status::match;
    }
};
static common_speculative_ptr make_spec(){common_params_speculative p;p.types={COMMON_SPECULATIVE_TYPE_REPLAY_MEMO};p.replay_memo.n_max=4;return common_speculative_ptr(common_speculative_init(p,1));}
static llama_tokens draft(common_speculative*s,llama_token id,int32_t cap=4){llama_tokens prompt={1,2},out;auto&d=common_speculative_get_draft_params(s,0);d.drafting=true;d.n_max=cap;d.pos0=0;d.id_last=id;d.prompt=&prompt;d.result=&out;common_speculative_draft(s);assert(!d.drafting);return out;}

static void test_cursor_accept_and_divergence(){
 auto s=make_spec();auto p=std::make_shared<replay_fixture>("current",llama_tokens{5,10,11,12,13,14});assert(common_speculative_replay_set_provider(s.get(),0,"current",64,p));
 assert(draft(s.get(),5,2)==llama_tokens({10,11})&&p->cap_seen==2);common_speculative_accept(s.get(),0,2);
 assert(draft(s.get(),12,2)==llama_tokens({13,14})); // full acceptance samples the next target bonus as the new anchor
 auto q=std::make_shared<replay_fixture>("partial",llama_tokens{5,10,11,12});assert(common_speculative_replay_set_provider(s.get(),0,"partial",64,q));
 assert(draft(s.get(),5,2)==llama_tokens({10,11}));common_speculative_accept(s.get(),0,1);assert(draft(s.get(),10).empty()&&q->calls==1);
}

static void test_failed_replacements_and_provider_results(){
 auto s=make_spec();auto old=std::make_shared<replay_fixture>("scope",llama_tokens{5,6});assert(common_speculative_replay_set_provider(s.get(),0,"scope",64,old));
 auto wrong=std::make_shared<replay_fixture>("wrong",llama_tokens{5,9});assert(!common_speculative_replay_set_provider(s.get(),0,"scope",64,wrong));assert(draft(s.get(),5).empty()&&old->calls==0);
 auto badv=std::make_shared<replay_fixture>("badv",llama_tokens{5,6});badv->vocab=65;assert(!common_speculative_replay_set_provider(s.get(),0,"badv",64,badv));
 auto miss=std::make_shared<replay_fixture>("miss",llama_tokens{4,9});assert(common_speculative_replay_set_provider(s.get(),0,"miss",64,miss));assert(draft(s.get(),5).empty()&&miss->calls==1&&draft(s.get(),5).empty());
 auto badtoken=std::make_shared<replay_fixture>("token",llama_tokens{5,99});assert(common_speculative_replay_set_provider(s.get(),0,"token",64,badtoken));assert(draft(s.get(),5).empty()&&badtoken->calls==1&&draft(s.get(),5).empty());
 auto throwing=std::make_shared<replay_fixture>("throw",llama_tokens{5,6});throwing->throws=true;assert(common_speculative_replay_set_provider(s.get(),0,"throw",64,throwing));assert(draft(s.get(),5).empty()&&throwing->calls==1&&draft(s.get(),5).empty());
 auto busy=std::make_shared<replay_fixture>("busy",llama_tokens{5,6});busy->busy=true;assert(common_speculative_replay_set_provider(s.get(),0,"busy",64,busy));assert(draft(s.get(),5).empty());busy->busy=false;assert(draft(s.get(),5)==llama_tokens({6})&&busy->calls==2);
}

static void fnv(uint64_t &h,const void*p,size_t n){const auto*b=static_cast<const uint8_t*>(p);for(size_t i=0;i<n;++i)h=(h^b[i])*1099511628211ULL;}
static void rechecksum(std::vector<uint8_t>&b){uint32_t magic,ver,type;llama_seq_id seq;uint64_t size;std::memcpy(&magic,b.data(),4);std::memcpy(&ver,b.data()+4,4);std::memcpy(&type,b.data()+8,4);std::memcpy(&seq,b.data()+12,sizeof(seq));std::memcpy(&size,b.data()+16,8);uint64_t h=1469598103934665603ULL;fnv(h,&magic,4);fnv(h,&ver,4);fnv(h,&type,4);fnv(h,&seq,sizeof(seq));fnv(h,&size,8);fnv(h,b.data()+32,size_t(size));std::memcpy(b.data()+24,&h,8);}
static void test_state_restore_and_ssd_rebuild(){
 auto s=make_spec();auto p=std::make_shared<replay_fixture>("scope",llama_tokens{5,10,11,12,13,14});assert(common_speculative_replay_set_provider(s.get(),0,"scope",64,p));
 assert(draft(s.get(),5,2)==llama_tokens({10,11}));common_speculative_accept(s.get(),0,2);std::vector<uint8_t> state;assert(common_speculative_get_state(s.get(),0,state));assert(common_speculative_validate_state(s.get(),0,state));
 common_speculative_state_workspace w;assert(common_speculative_state_workspace_query(s.get(),0,w)&&w.serialized_bytes==state.size()&&w.ngram_rebuild_bytes>0);
 auto *plan=common_speculative_prepare_state(s.get(),0,state.data(),state.size());assert(plan);assert(draft(s.get(),12,1)==llama_tokens({13}));common_speculative_accept(s.get(),0,1);common_speculative_state_restore_plan_commit(plan);common_speculative_state_restore_plan_free(plan);assert(draft(s.get(),12,1)==llama_tokens({13}));
 for(size_t offset:{size_t(40),size_t(17),size_t(24)}){
  assert(common_speculative_replay_set_provider(s.get(),0,"scope",64,p));std::vector<uint8_t> live;assert(common_speculative_get_state(s.get(),0,live));
  auto tampered=live;tampered[32+offset]^=1;rechecksum(tampered);auto *bad=common_speculative_prepare_state(s.get(),0,tampered.data(),tampered.size());assert(bad);common_speculative_state_restore_plan_commit(bad);common_speculative_state_restore_plan_free(bad);assert(draft(s.get(),5).empty());
 }
 assert(common_speculative_replay_set_provider(s.get(),0,"scope",64,p));auto*reset=common_speculative_prepare_state(s.get(),0,nullptr,0);assert(reset);common_speculative_state_restore_plan_commit(reset);common_speculative_state_restore_plan_free(reset);assert(draft(s.get(),5)==llama_tokens({10,11,12,13}));
 common_speculative *rebuilt=common_speculative_ngram_rebuild_init(s.get());assert(rebuilt);assert(draft(rebuilt,5).empty());common_speculative_free(rebuilt);
 // A native SSD appendix can carry this structurally valid request-local
 // provider envelope into a fresh optimizer epoch. Validate that it is
 // accepted as a portable snapshot, but that restore does not reattach the
 // old provider or its cursor.
 assert(state.size()>=41&&state[40]==1); // replay payload provider-present flag
 auto fresh=make_spec();assert(common_speculative_validate_state(fresh.get(),0,state));
 assert(common_speculative_validate_replay_memo_state(fresh.get(),0,state));
 assert(!common_speculative_validate_replay_memo_state(fresh.get(),0,{}));
 auto malformed_replay=state;malformed_replay[40]=2;rechecksum(malformed_replay);
 assert(!common_speculative_validate_replay_memo_state(fresh.get(),0,malformed_replay));
 auto*portable=common_speculative_prepare_state(fresh.get(),0,state.data(),state.size());assert(portable);common_speculative_state_restore_plan_commit(portable);common_speculative_state_restore_plan_free(portable);
 std::vector<uint8_t> fresh_state;assert(common_speculative_get_state(fresh.get(),0,fresh_state));assert(fresh_state.size()>=41&&fresh_state[40]==0);assert(common_speculative_validate_state(fresh.get(),0,fresh_state));assert(draft(fresh.get(),12).empty());
 common_speculative_begin(s.get(),0,{1,2,3});assert(draft(s.get(),5).empty());
}
static void test_partial_reject_restore_then_clear_stays_cleared(){
 auto s=make_spec();auto p=std::make_shared<replay_fixture>("request",llama_tokens{5,10,11,12,13});
 assert(common_speculative_replay_set_provider(s.get(),0,"request",64,p));
 std::vector<uint8_t> pre_draft;assert(common_speculative_get_state(s.get(),0,pre_draft));
 auto * restore=common_speculative_prepare_state(s.get(),0,pre_draft.data(),pre_draft.size());assert(restore);
 assert(draft(s.get(),5,2)==llama_tokens({10,11}));
 // Model the hybrid checkpoint rollback used when partial rejection requires
 // restoring the pre-draft optimizer state. The restored payload has no
 // pending proposal length, so the request path must explicitly clear it.
 common_speculative_state_restore_plan_commit(restore);common_speculative_state_restore_plan_free(restore);
 common_speculative_replay_clear_provider(s.get(),0);
 common_speculative_accept(s.get(),0,1);
 assert(draft(s.get(),5).empty()&&p->calls==1);
}
static void test_restore_workspace_charges_provider_scope(){
 auto s=make_spec();std::vector<uint8_t> state;size_t empty_short=0,empty_long=0,state_short=0,state_long=0;
 auto short_provider=std::make_shared<replay_fixture>("short",llama_tokens{5,6});
 assert(common_speculative_replay_set_provider(s.get(),0,"short",64,short_provider));
 assert(common_speculative_get_state(s.get(),0,state));
 assert(common_speculative_state_prepare_workspace_query(s.get(),0,nullptr,0,empty_short));
 assert(common_speculative_state_prepare_workspace_query(s.get(),0,state.data(),state.size(),state_short));
 auto long_key=std::string(120,'s');auto long_provider=std::make_shared<replay_fixture>(long_key,llama_tokens{5,6});
 assert(common_speculative_replay_set_provider(s.get(),0,long_key,64,long_provider));
 assert(common_speculative_state_prepare_workspace_query(s.get(),0,nullptr,0,empty_long));
 assert(common_speculative_state_prepare_workspace_query(s.get(),0,state.data(),state.size(),state_long));
 assert(empty_long>=empty_short+(long_key.size()-std::string("short").size()));
 assert(state_long>=state_short+(long_key.size()-std::string("short").size()));
}

static common_speculative_replay_scope replay_scope(std::string request,uint64_t epoch,std::string branch){
 common_speculative_replay_scope s;s.request_id=std::move(request);s.request_epoch=epoch;
 s.model_sha256=std::string(64,'1');s.tokenizer_sha256=std::string(64,'2');s.n_vocab=64;
 s.profile_id="profile";s.conversation_id="conversation";s.branch_id=std::move(branch);s.transcript_revision=epoch;
 s.source_revision_sha256=std::string(64,'3');s.prefix_position=7;s.prefix_sha256=std::string(64,'4');
 s.sampler_sha256=std::string(64,'5');s.sampler_state_sha256=std::string(64,'6');
 s.grammar_sha256=std::string(64,'7');s.grammar_state_sha256=std::string(64,'8');
 s.relevant_state_sha256=std::string(64,'9');return s;
}

static void test_shared_cache_provider_lease_and_accounting(){
 auto source=replay_scope("request-source",1,"origin");auto current=replay_scope("request-current",2,"main");
 common_speculative_replay_cache cache(1,6);const llama_tokens sequence{5,10,11,12,13,14};
 assert(cache.remember(common_speculative_replay_kind::completion_replay,source,"origin-source",std::string(64,'a'),sequence));
 assert(cache.offer(common_speculative_replay_kind::completion_replay,current));
 std::shared_ptr<const llama_tokens> shared;common_speculative_replay_origin origin;
 assert(cache.take_shared(current,sequence.size(),shared,origin));
 assert(shared&&*shared==sequence&&origin.source_id=="origin-source");
 assert(cache.entry_count()==1&&cache.cached_token_count()==sequence.size());
 const std::string scope_key=common_speculative_replay_scope_key(current);assert(scope_key.size()==64);
 auto provider=common_speculative_replay_make_provider(shared,current);assert(provider);
 assert(provider->scope_key()==scope_key&&provider->n_vocab()==current.n_vocab);
 auto spec=make_spec();assert(common_speculative_replay_set_provider(spec.get(),0,scope_key,current.n_vocab,provider));
 assert(draft(spec.get(),5,2)==llama_tokens({10,11}));common_speculative_accept(spec.get(),0,2);
 assert(draft(spec.get(),12,2)==llama_tokens({13,14}));

 // A second lease points at the same immutable vector allocation.
 assert(cache.offer(common_speculative_replay_kind::completion_replay,current));
 std::shared_ptr<const llama_tokens> shared_again;common_speculative_replay_origin origin_again;
 assert(cache.take_shared(current,sequence.size(),shared_again,origin_again));
 assert(shared_again.get()==shared.get());

 // Provider-held vectors remain charged and block eviction after revocation.
 auto other=source;other.relevant_state_sha256=std::string(64,'b');
 assert(!cache.remember(common_speculative_replay_kind::completion_replay,other,
        "other-source",std::string(64,'b'),{20}));
 assert(cache.cached_token_count()==sequence.size()&&cache.entry_count()==1);
 cache.invalidate_source_branch(source.profile_id,source.conversation_id,source.branch_id,
        std::string(64,'c'));
 assert(cache.cached_token_count()==sequence.size()&&cache.entry_count()==1);
 assert(!cache.remember(common_speculative_replay_kind::completion_replay,other,
        "other-source",std::string(64,'b'),{20}));
 assert(cache.cached_token_count()==sequence.size());

 common_speculative_replay_clear_provider(spec.get(),0);provider.reset();shared.reset();shared_again.reset();
 assert(cache.cached_token_count()==0&&cache.entry_count()==0);

 common_speculative_replay_cache small(1,6);
 assert(small.remember(common_speculative_replay_kind::completion_replay,source,"source",std::string(64,'a'),sequence));
 assert(small.offer(common_speculative_replay_kind::completion_replay,current));
 std::shared_ptr<const llama_tokens> short_shared=std::make_shared<const llama_tokens>(llama_tokens{1});
 common_speculative_replay_origin empty_origin;empty_origin.source_id="stale";
 assert(!small.take_shared(current,sequence.size()-1,short_shared,empty_origin));
 assert(!short_shared&&empty_origin.source_id.empty()&&small.cached_token_count()==sequence.size());
 auto invalid_tokens=std::make_shared<const llama_tokens>(llama_tokens{5,64});
 assert(!common_speculative_replay_make_provider(invalid_tokens,current));
}

int main(){test_cursor_accept_and_divergence();test_failed_replacements_and_provider_results();test_state_restore_and_ssd_rebuild();test_partial_reject_restore_then_clear_stays_cleared();test_restore_workspace_charges_provider_scope();test_shared_cache_provider_lease_and_accounting();std::fprintf(stderr,"speculative replay provider checks passed\n");}
