#ifdef NDEBUG
#undef NDEBUG
#endif

#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static common_params_speculative params(int32_t n_max = 8, int32_t min_match = 3,
        size_t max_resident_bytes = 16u * 1024u * 1024u) {
    common_params_speculative p;
    p.types = { COMMON_SPECULATIVE_TYPE_ARCHIVE_SUFFIX };
    p.archive_suffix.n_max = n_max;
    p.archive_suffix.min_match = min_match;
    p.archive_suffix.max_resident_bytes = max_resident_bytes;
    return p;
}

static llama_tokens draft(common_speculative * spec, llama_seq_id seq_id,
        const llama_tokens & prompt, llama_token id_last, int32_t n_max) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, seq_id);
    dp.drafting = true;
    dp.n_max = n_max;
    dp.pos0 = 0;
    dp.id_last = id_last;
    dp.prompt = &prompt;
    dp.result = &result;
    common_speculative_draft(spec);
    assert(!dp.drafting);
    assert(result.size() <= size_t(std::max(0, n_max)));
    return result;
}

static void test_native_draft_and_caps() {
    auto p = params();
    common_speculative_ptr spec(common_speculative_init(p, 1));
    assert(spec && common_speculative_n_max(spec.get()) == 8);

    const std::vector<llama_tokens> sources = {{10, 11, 12, 13, 14, 15, 16, 17, 18, 19}};
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "scope-A", sources));
    const llama_tokens prompt = {10, 11};
    assert(draft(spec.get(), 0, prompt, 12, 0).empty());
    assert(draft(spec.get(), 0, prompt, 12, -1).empty());
    assert(draft(spec.get(), 0, prompt, 12, 1) == llama_tokens{13});
    assert(draft(spec.get(), 0, prompt, 12, 8) == llama_tokens({13, 14, 15, 16, 17, 18, 19}));

    // id_last is part of the lookup suffix; only the continuation is drafted.
    const llama_tokens anchor_prompt = {10, 11, 12};
    assert(draft(spec.get(), 0, anchor_prompt, 13, 2) == llama_tokens({14, 15}));
}

static void test_slots_and_clear_lifecycle() {
    auto p = params();
    common_speculative_ptr spec(common_speculative_init(p, 2));
    const std::vector<llama_tokens> a = {{30, 31, 32, 33, 34}};
    const std::vector<llama_tokens> b = {{40, 41, 42, 43, 44}};
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "slot-0", a));
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 1, "slot-1", b));
    assert(draft(spec.get(), 0, {30, 31}, 32, 8) == llama_tokens({33, 34}));
    assert(draft(spec.get(), 1, {40, 41}, 42, 8) == llama_tokens({43, 44}));

    common_speculative_begin(spec.get(), 0, {30, 31, 32});
    assert(draft(spec.get(), 0, {30, 31}, 32, 8).empty());
    assert(draft(spec.get(), 1, {40, 41}, 42, 8) == llama_tokens({43, 44}));

    // Empty SPEC restore clears the active slot. Fresh rebuilds contain no
    // transient archive source and require the caller to reauthenticate it.
    assert(common_speculative_set_state(spec.get(), 1, {}));
    assert(draft(spec.get(), 1, {40, 41}, 42, 8).empty());
    common_speculative_ptr fresh(common_speculative_ngram_rebuild_init(spec.get()));
    assert(fresh && common_speculative_n_max(fresh.get()) == 8);
    assert(draft(fresh.get(), 0, {30, 31}, 32, 8).empty());

    // Failed replacement revokes the previous slot pool, including malformed
    // token data, a missing scope key, and a resident-budget failure.
    assert(common_speculative_archive_suffix_set_sources(fresh.get(), 0, "fresh", a));
    assert(!common_speculative_archive_suffix_set_sources(fresh.get(), 0, "fresh", {{50, -1, 52}}));
    assert(draft(fresh.get(), 0, {30, 31}, 32, 8).empty());
    assert(common_speculative_archive_suffix_set_sources(fresh.get(), 0, "fresh", a));
    assert(!common_speculative_archive_suffix_set_sources(fresh.get(), 0, "", a));
    assert(draft(fresh.get(), 0, {30, 31}, 32, 8).empty());

    auto tiny_p = params(8, 3, 1);
    common_speculative_ptr tiny(common_speculative_init(tiny_p, 1));
    assert(!common_speculative_archive_suffix_set_sources(tiny.get(), 0, "tiny", a));
    assert(draft(tiny.get(), 0, {30, 31}, 32, 8).empty());
    assert(!common_speculative_archive_suffix_set_sources(fresh.get(), 9, "bad-slot", a));
}

static void test_boundaries_ties_and_min_match() {
    auto p = params(8, 3);
    common_speculative_ptr spec(common_speculative_init(p, 1));
    const std::vector<llama_tokens> tied = {
        {1, 2, 3, 4, 1, 2, 3, 5, 6}, // same-length latest hit wins in earliest source
        {1, 2, 3, 7, 8},
    };
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "ties", tied));
    assert(draft(spec.get(), 0, {1, 2}, 3, 8) == llama_tokens({5, 6}));

    // A match cannot join the end of one source to the start of another.
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "boundary",
            {{1, 2}, {3, 4, 5}}));
    assert(draft(spec.get(), 0, {2}, 3, 8).empty());

    // The exact source end has no continuation and is not an eligible match.
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "end", {{1, 2, 3}}));
    assert(draft(spec.get(), 0, {1, 2}, 3, 8).empty());

    // Shorter-than-minimum suffixes produce no draft; lowering the threshold
    // admits the same exact two-token match.
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "minimum", {{1, 2, 9}}));
    assert(draft(spec.get(), 0, {1}, 2, 8).empty());
    auto low_p = params(8, 2);
    common_speculative_ptr low(common_speculative_init(low_p, 1));
    assert(common_speculative_archive_suffix_set_sources(low.get(), 0, "minimum", {{1, 2, 9}}));
    assert(draft(low.get(), 0, {1}, 2, 8) == llama_tokens{9});
}

static void test_invalid_modes_state_and_workspace() {
    for (auto bad : {params(0), params(1025), params(8, 0), params(8, 3, 0)}) {
        bool rejected = false;
        try { common_speculative_ptr ignored(common_speculative_init(bad, 1)); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
    auto synth = params();
    synth.synth_len = 1.0;
    bool synth_rejected = false;
    try { common_speculative_ptr ignored(common_speculative_init(synth, 1)); }
    catch (const std::invalid_argument &) { synth_rejected = true; }
    assert(synth_rejected);

    auto mixed = params();
    mixed.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    common_speculative_ptr mixed_spec(common_speculative_init(mixed, 1));
    common_speculative_state_workspace workspace;
    assert(!common_speculative_state_workspace_query(mixed_spec.get(), 0, workspace));
    assert(common_speculative_ngram_rebuild_init(mixed_spec.get()) == nullptr);

    auto p = params();
    common_speculative_ptr spec(common_speculative_init(p, 1));
    assert(common_speculative_archive_suffix_set_sources(spec.get(), 0, "state", {{70, 71, 72, 73}}));
    size_t plan_bytes = 0;
    assert(common_speculative_state_prepare_workspace_query(spec.get(), 0, nullptr, 0, plan_bytes));
    assert(plan_bytes > 0);
    assert(!common_speculative_validate_state(spec.get(), 0, {0}));
    assert(!common_speculative_set_state(spec.get(), 0, {0}));
    assert(common_speculative_set_state(spec.get(), 0, {}));
    assert(draft(spec.get(), 0, {70, 71}, 72, 8).empty());
}

int main() {
    test_native_draft_and_caps();
    test_slots_and_clear_lifecycle();
    test_boundaries_ties_and_min_match();
    test_invalid_modes_state_and_workspace();
    std::fprintf(stderr, "speculative archive suffix tests passed\n");
}
