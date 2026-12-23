#ifdef NDEBUG
#undef NDEBUG
#endif

#include "common.h"
#include "speculative.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static common_params_speculative params() {
    common_params_speculative p;
    p.types = { COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX };
    p.archive_suffix.n_max = 8;
    p.archive_suffix.min_match = 1;
    p.archive_suffix.max_resident_bytes = 1024 * 1024;
    return p;
}

struct fake_provider final : common_archive_suffix_provider {
    std::string scope;
    llama_tokens returned = {7,8};
    size_t matched = 2;
    bool found = true, throw_error = false, malformed_miss = false, temporarily_busy = false;
    std::string error_text;
    mutable size_t calls = 0, last_max_tokens = 0;
    mutable llama_tokens last_query;

    explicit fake_provider(std::string key) : scope(std::move(key)) {}
    const std::string & scope_key() const noexcept override { return scope; }
    common_archive_suffix_draft_status draft_status(const llama_tokens & query, size_t max_tokens,
            llama_tokens & tokens, size_t & matched_tokens, std::string & error) const override {
        if (!temporarily_busy) return common_archive_suffix_provider::draft_status(query,max_tokens,tokens,matched_tokens,error);
        ++calls;
        if (malformed_miss) { tokens=returned; matched_tokens=matched; }
        return common_archive_suffix_draft_status::temporarily_unavailable;
    }
    bool draft(const llama_tokens & query, size_t max_tokens, llama_tokens & tokens,
            size_t & matched_tokens, std::string & error) const override {
        ++calls;
        last_query = query;
        last_max_tokens = max_tokens;
        auto * self = const_cast<fake_provider *>(this);
        if (self->throw_error) throw std::runtime_error(self->error_text);
        if (!self->error_text.empty()) { error = self->error_text; return false; }
        if (!self->found) {
            if (self->malformed_miss) { tokens = self->returned; matched_tokens = self->matched; }
            return false;
        }
        tokens = self->returned;
        matched_tokens = self->matched;
        return true;
    }
};

static llama_tokens run_draft(common_speculative * spec, const llama_tokens & prompt,
        llama_token id_last, int32_t cap = 8) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec,0);
    dp.drafting = true;
    dp.n_max = cap;
    dp.pos0 = 0;
    dp.id_last = id_last;
    dp.prompt = &prompt;
    dp.result = &result;
    common_speculative_draft(spec);
    assert(!dp.drafting);
    assert(result.size() <= size_t(cap));
    return result;
}

static void test_provider_draft_bound_and_validation() {
    auto p = params();
    common_speculative_ptr spec(common_speculative_init(p,1));
    assert(spec);
    size_t empty_scope_plan_bytes=0;
    assert(common_speculative_state_prepare_workspace_query(spec.get(),0,nullptr,0,empty_scope_plan_bytes));
    const std::string long_scope(128,'s');
    auto long_scope_provider = std::make_shared<fake_provider>(long_scope);
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,long_scope,64,long_scope_provider));
    size_t long_scope_plan_bytes=0;
    assert(common_speculative_state_prepare_workspace_query(spec.get(),0,nullptr,0,long_scope_plan_bytes));
    assert(long_scope_plan_bytes==empty_scope_plan_bytes); // restore plan has no scope-sized heap copy

    auto provider = std::make_shared<fake_provider>("scope-A");
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,provider));

    const llama_tokens prompt(10000,1);
    assert(run_draft(spec.get(),prompt,2,4) == llama_tokens({7,8}));
    assert(provider->calls==1 && provider->last_query.size()==8192);
    assert(provider->last_query.back()==2 && provider->last_max_tokens==4);

    auto no_match = std::make_shared<fake_provider>("scope-A");
    no_match->found=false;
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,no_match));
    assert(run_draft(spec.get(),{1,2},3).empty() && no_match->calls==1);
    no_match->found=true;
    assert(run_draft(spec.get(),{1,2},3)==llama_tokens({7,8}) && no_match->calls==2);

    auto busy = std::make_shared<fake_provider>("scope-A");
    busy->temporarily_busy=true;
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,busy));
    assert(run_draft(spec.get(),{1,2},3).empty() && busy->calls==1);
    busy->temporarily_busy=false;
    assert(run_draft(spec.get(),{1,2},3)==llama_tokens({7,8}) && busy->calls==2);
    busy->temporarily_busy=true; busy->malformed_miss=true;
    assert(run_draft(spec.get(),{1,2},3).empty() && busy->calls==3);
    busy->temporarily_busy=false;
    assert(run_draft(spec.get(),{1,2},3).empty() && busy->calls==3);

    // A malformed provider output is revoked; subsequent requests cannot reuse it.
    auto invalid_vocab = std::make_shared<fake_provider>("scope-A");
    invalid_vocab->returned = {64};
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,invalid_vocab));
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(invalid_vocab->calls==1);
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(invalid_vocab->calls==1);

    auto invalid_match = std::make_shared<fake_provider>("scope-A");
    invalid_match->matched = 4;
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,invalid_match));
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(invalid_match->calls==1);
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(invalid_match->calls==1);

    auto errored = std::make_shared<fake_provider>("scope-A");
    errored->error_text="provider read failed";
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,errored));
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(errored->calls==1 && run_draft(spec.get(),{1,2},3).empty() && errored->calls==1);

    auto throws = std::make_shared<fake_provider>("scope-A");
    throws->throw_error=true; // even an empty what() must revoke
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,throws));
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(throws->calls==1 && run_draft(spec.get(),{1,2},3).empty() && throws->calls==1);

    auto false_with_tokens = std::make_shared<fake_provider>("scope-A");
    false_with_tokens->found=false;
    false_with_tokens->malformed_miss=true;
    false_with_tokens->returned={9};
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,false_with_tokens));
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(false_with_tokens->calls==1 && run_draft(spec.get(),{1,2},3).empty() && false_with_tokens->calls==1);
}

static void test_replacement_begin_clear_and_restore_epochs() {
    auto p = params();
    common_speculative_ptr spec(common_speculative_init(p,1));
    auto original = std::make_shared<fake_provider>("scope-A");
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,original));

    auto wrong_scope = std::make_shared<fake_provider>("scope-B");
    assert(!common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,wrong_scope));
    assert(run_draft(spec.get(),{1,2},3).empty() && original->calls==0);
    assert(run_draft(spec.get(),{1,2},3).empty() && wrong_scope->calls==0);

    auto restored = std::make_shared<fake_provider>("scope-A");
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-A",64,restored));
    auto * plan = common_speculative_prepare_state(spec.get(),0,nullptr,0);
    assert(plan);
    common_speculative_state_restore_plan_commit(plan);
    common_speculative_state_restore_plan_free(plan);
    assert(run_draft(spec.get(),{1,2},3)==llama_tokens({7,8}));
    assert(restored->calls==1); // internal same-flight rewind keeps the transient provider

    // A restore plan from an old request cannot overwrite a later provider.
    auto * stale_plan = common_speculative_prepare_state(spec.get(),0,nullptr,0);
    assert(stale_plan);
    common_speculative_begin(spec.get(),0,{1,2,3});
    assert(run_draft(spec.get(),{1,2},3).empty()); // begin revoked the old request
    auto current = std::make_shared<fake_provider>("scope-B");
    assert(common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-B",64,current));
    common_speculative_state_restore_plan_commit(stale_plan);
    common_speculative_state_restore_plan_free(stale_plan);
    assert(run_draft(spec.get(),{1,2},3)==llama_tokens({7,8}));
    assert(current->calls==1 && restored->calls==1);

    common_speculative_archive_suffix_clear_provider(spec.get(),0);
    assert(run_draft(spec.get(),{1,2},3).empty());
    assert(current->calls==1);

    auto failed_replacement = std::make_shared<fake_provider>("scope-C");
    assert(!common_speculative_archive_suffix_set_provider(spec.get(),0,"scope-B",64,failed_replacement));
    assert(run_draft(spec.get(),{1,2},3).empty() && failed_replacement->calls==0);
}

int main() {
    test_provider_draft_bound_and_validation();
    test_replacement_begin_clear_and_restore_epochs();
    std::fprintf(stderr,"speculative archive provider checks passed\n");
}
