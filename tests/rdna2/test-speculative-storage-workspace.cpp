// CPU-only optimizer preparation: no contexts, model files, inference or GPU.
#include "speculative.h"
#include "llama-storage-workspace.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>

static unsigned checks=0;
#define CHECK(x) do {++checks;if(!(x)){std::fprintf(stderr,"line %d, check %u: %s\n",__LINE__,checks,#x);throw std::runtime_error("speculative storage workspace check failed");}} while(0)
static llama_tokens draft(common_speculative *spec,const llama_tokens &prefix) {
    llama_tokens result;
    auto &params=common_speculative_get_draft_params(spec,0);
    // id_last is the newly sampled token AFTER the evaluated prefix. Repeating
    // prefix.back() would ask for a nonexistent doubled-token ngram and make
    // this periodic fixture return an empty draft.
    params.drafting=true;params.prompt=&prefix;params.result=&result;params.id_last=10+llama_token(prefix.size()%7);
    common_speculative_draft(spec);return result;
}
static llama_tokens draft_with_last(common_speculative *spec,const llama_tokens &prefix,llama_token last) {
    llama_tokens result;
    auto &params=common_speculative_get_draft_params(spec,0);
    params.drafting=true;params.prompt=&prefix;params.result=&result;params.id_last=last;
    common_speculative_draft(spec);return result;
}
int main() {
    try {
        common_params_speculative params;
        params.types={COMMON_SPECULATIVE_TYPE_NGRAM_MOD};
        params.ngram_mod.n_match=24;params.ngram_mod.n_max=8;params.ngram_mod.n_min=1;
        CHECK(common_speculative_ngram_rebuild_supported(params));
        common_speculative_ptr source(common_speculative_init(params,1));CHECK(bool(source));
        common_speculative_state_workspace info;
        CHECK(common_speculative_state_workspace_query(source.get(),0,info));
        CHECK(info.serialized_bytes==0 && info.export_output_bytes==0 && info.export_scratch_bytes==0);
        CHECK(info.ngram_rebuild_bytes>16ull*1024*1024 && info.ngram_rebuild_bytes<17ull*1024*1024);
        common_speculative_state_workspace invalid;
        CHECK(!common_speculative_state_workspace_query(source.get(),1,invalid));
        auto &pool=llama_storage::shared_workspace();const auto baseline=pool.snapshot().reserved_bytes;
        {
            auto ticket=pool.try_acquire(info.ngram_rebuild_bytes);CHECK(bool(ticket));
            common_speculative_ptr rebuilt(common_speculative_ngram_rebuild_init(source.get()));CHECK(bool(rebuilt));
            CHECK(common_speculative_n_max(source.get())==common_speculative_n_max(rebuilt.get()));
            common_speculative_state_workspace copied;
            CHECK(common_speculative_state_workspace_query(rebuilt.get(),0,copied));
            CHECK(copied.ngram_rebuild_bytes==info.ngram_rebuild_bytes);
            llama_tokens prefix;prefix.reserve(512);for(int i=0;i<512;++i)prefix.push_back(10+i%7);
            common_speculative_begin(source.get(),0,prefix);common_speculative_begin(rebuilt.get(),0,prefix);
            const auto expected=draft(source.get(),prefix);
            CHECK(!expected.empty() && expected.size()<=size_t(params.ngram_mod.n_max));
            CHECK(expected==draft(rebuilt.get(),prefix));
            // Query and prepare a zero-state reset without allocating an input
            // vector; corrupt nonempty ngRAM envelopes are rejected by query.
            size_t bytes=0;CHECK(common_speculative_state_prepare_workspace_query(source.get(),0,nullptr,0,bytes));
            auto plan_ticket=pool.try_acquire(bytes);CHECK(bool(plan_ticket));
            using plan_ptr=std::unique_ptr<common_speculative_state_restore_plan,decltype(&common_speculative_state_restore_plan_free)>;
            plan_ptr plan(common_speculative_prepare_state(source.get(),0,nullptr,0),common_speculative_state_restore_plan_free);
            CHECK(bool(plan));common_speculative_state_restore_plan_commit(plan.get());
            const uint8_t bad=1;CHECK(!common_speculative_state_prepare_workspace_query(source.get(),0,&bad,1,bytes));
            CHECK(bytes==0);
        }
        CHECK(pool.snapshot().reserved_bytes==baseline);
        params.types={COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,COMMON_SPECULATIVE_TYPE_NGRAM_MOD};
        common_speculative_ptr mixed(common_speculative_init(params,1));CHECK(bool(mixed));
        CHECK(!common_speculative_state_workspace_query(mixed.get(),0,invalid));
        CHECK(common_speculative_ngram_rebuild_init(mixed.get())==nullptr);

        common_params_speculative cache_params;
        CHECK(!common_speculative_ngram_rebuild_supported(cache_params)); // default NONE only
        cache_params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE); // CLI appends
        cache_params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE); // repeated CLI flag
        CHECK(common_speculative_ngram_rebuild_supported(cache_params));
        common_speculative_ptr cache(common_speculative_init(cache_params,1));CHECK(bool(cache));
        common_speculative_state_workspace cache_info;
        CHECK(common_speculative_state_workspace_query(cache.get(),0,cache_info));
        CHECK(cache_info.serialized_bytes==0 && cache_info.export_output_bytes==0 && cache_info.export_scratch_bytes==0);
        CHECK(cache_info.ngram_rebuild_bytes>0);
        const llama_tokens archive_prefix={11,12};
        common_speculative_begin(cache.get(),0,archive_prefix);
        CHECK(common_speculative_ngram_cache_set_archive_source(cache.get(),0,"scope",{11,12,13,14}));
        CHECK(draft_with_last(cache.get(),archive_prefix,13)==llama_tokens({14}));
        // Archive sequences are proposal-only inputs: the workspace query may
        // observe an older pool, but a fresh rebuild must not inherit it.
        CHECK(common_speculative_state_workspace_query(cache.get(),0,cache_info));
        common_speculative_ptr rebuilt_cache(common_speculative_ngram_rebuild_init(cache.get()));
        CHECK(bool(rebuilt_cache));
        common_speculative_state_workspace rebuilt_info;
        CHECK(common_speculative_state_workspace_query(rebuilt_cache.get(),0,rebuilt_info));
        CHECK(rebuilt_info.ngram_rebuild_bytes==cache_info.ngram_rebuild_bytes);
        common_speculative_begin(rebuilt_cache.get(),0,archive_prefix);
        CHECK(draft_with_last(rebuilt_cache.get(),archive_prefix,13).empty());

        size_t reset_bytes=0;
        CHECK(common_speculative_state_prepare_workspace_query(cache.get(),0,nullptr,0,reset_bytes));
        CHECK(reset_bytes>0);
        const uint8_t cache_state_byte=0;
        CHECK(!common_speculative_state_prepare_workspace_query(cache.get(),0,&cache_state_byte,1,reset_bytes));
        CHECK(reset_bytes==0);
        using plan_ptr=std::unique_ptr<common_speculative_state_restore_plan,decltype(&common_speculative_state_restore_plan_free)>;
        plan_ptr reset(common_speculative_prepare_state(cache.get(),0,nullptr,0),common_speculative_state_restore_plan_free);
        CHECK(bool(reset));
        common_speculative_state_restore_plan_commit(reset.get());
        CHECK(draft_with_last(cache.get(),archive_prefix,13).empty());

        auto unsafe_cache=cache_params;
        unsafe_cache.ngram_cache.lookup_cache_static="static-cache.gguf";
        CHECK(!common_speculative_ngram_rebuild_supported(unsafe_cache));
        unsafe_cache=cache_params;
        unsafe_cache.ngram_cache.lookup_cache_dynamic="dynamic-cache.gguf";
        CHECK(!common_speculative_ngram_rebuild_supported(unsafe_cache));
        unsafe_cache=cache_params;
        unsafe_cache.synth_len=1.5;
        CHECK(!common_speculative_ngram_rebuild_supported(unsafe_cache));
        common_speculative_ptr synth_cache(common_speculative_init(unsafe_cache,1));CHECK(bool(synth_cache));
        CHECK(!common_speculative_state_workspace_query(synth_cache.get(),0,invalid));
        CHECK(common_speculative_ngram_rebuild_init(synth_cache.get())==nullptr);
        unsafe_cache=cache_params;
        unsafe_cache.types={COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,COMMON_SPECULATIVE_TYPE_NGRAM_MOD};
        CHECK(!common_speculative_ngram_rebuild_supported(unsafe_cache));
        unsafe_cache=cache_params;
        unsafe_cache.draft.mparams.path="external-draft.gguf";
        CHECK(!common_speculative_ngram_rebuild_supported(unsafe_cache));
        auto synthetic_mod=params;
        synthetic_mod.synth_len=1.5;
        CHECK(!common_speculative_ngram_rebuild_supported(synthetic_mod));

        // SSSD transactional state envelope & telemetry validation
        common_params_speculative sssd_params;
        sssd_params.types = {COMMON_SPECULATIVE_TYPE_SSSD};
        sssd_params.sssd.n_max = 6;
        sssd_params.sssd.min_match = 3;
        CHECK(common_speculative_ngram_rebuild_supported(sssd_params));
        common_speculative_ptr sssd_src(common_speculative_init(sssd_params, 1));
        CHECK(bool(sssd_src));
        common_speculative_state_workspace sssd_ws;
        CHECK(common_speculative_state_workspace_query(sssd_src.get(), 0, sssd_ws));
        CHECK(sssd_ws.serialized_bytes > 0 && sssd_ws.ngram_rebuild_bytes > 0);
        llama_tokens sssd_prefix;
        sssd_prefix.reserve(64);
        for (int i = 0; i < 64; ++i) sssd_prefix.push_back(100 + (i % 6));
        common_speculative_begin(sssd_src.get(), 0, sssd_prefix);
        auto d_sssd = draft_with_last(sssd_src.get(), sssd_prefix, 104);
        CHECK(!d_sssd.empty());
        common_speculative_accept(sssd_src.get(), 0, uint16_t(d_sssd.size()));
        std::vector<uint8_t> sssd_state;
        CHECK(common_speculative_get_state(sssd_src.get(), 0, sssd_state));
        CHECK(sssd_state.size() == sssd_ws.serialized_bytes);
        CHECK(common_speculative_validate_state(sssd_src.get(), 0, sssd_state));
        auto bad_sssd = sssd_state;
        bad_sssd.back() ^= 0x55;
        CHECK(!common_speculative_validate_state(sssd_src.get(), 0, bad_sssd));
        size_t sssd_prep_bytes = 0;
        CHECK(common_speculative_state_prepare_workspace_query(sssd_src.get(), 0, sssd_state.data(), sssd_state.size(), sssd_prep_bytes));
        CHECK(sssd_prep_bytes > 0);
        common_speculative_ptr sssd_rebuilt(common_speculative_ngram_rebuild_init(sssd_src.get()));
        CHECK(bool(sssd_rebuilt));
        common_speculative_begin(sssd_rebuilt.get(), 0, sssd_prefix);
        CHECK(common_speculative_set_state(sssd_rebuilt.get(), 0, sssd_state));
        // Preserves restored EMA across a subsequent begin() on prompt evaluation
        common_speculative_begin(sssd_rebuilt.get(), 0, sssd_prefix);
        common_speculative_telemetry tel_src, tel_rebuilt;
        CHECK(common_speculative_get_telemetry(sssd_src.get(), tel_src));
        CHECK(common_speculative_get_telemetry(sssd_rebuilt.get(), tel_rebuilt));
        CHECK(tel_src.impls.size() == 1 && tel_src.impls[0].type == "sssd");
        CHECK(tel_src.impls[0].n_call_draft >= 1 && tel_src.impls[0].n_acc_tokens == d_sssd.size());
        CHECK(tel_src.impls[0].ema_accept > 0.5);
        CHECK(std::abs(tel_rebuilt.impls[0].ema_accept - tel_src.impls[0].ema_accept) < 1e-9);
        CHECK(common_speculative_set_state(sssd_rebuilt.get(), 0, {}));
        CHECK(common_speculative_get_telemetry(sssd_rebuilt.get(), tel_rebuilt));
        CHECK(std::abs(tel_rebuilt.impls[0].ema_accept - 0.5) < 1e-9 && tel_rebuilt.impls[0].corpus_tokens == 0);

        std::printf("speculative storage workspace: %u checks PASS\n",checks);return 0;
    }catch(const std::exception &error){std::fprintf(stderr,"%s\n",error.what());return 1;}
}
