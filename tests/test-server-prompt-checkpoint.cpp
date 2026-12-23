#include "../tools/server/server-task.h"
#include "../tools/server/server-slot-sched.h"

#undef NDEBUG
#include <cassert>

static constexpr size_t KIB = 1024;

static void speculative_rollback_checkpoint_boundary() {
    constexpr uint32_t reserve = 8;

    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_NO, reserve, reserve + 1));
    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_PART, reserve, reserve + 1));
    assert( server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_FULL, reserve, 1));
    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, reserve, 1));
    assert(!server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, reserve, reserve));
    assert( server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, reserve, reserve + 1));
    assert( server_speculative_rollback_requires_checkpoint(COMMON_CONTEXT_SEQ_RM_TYPE_RS, 0, 1));

    assert(!server_prompt_reuse_requires_checkpoint_search(false, 0, 528));
    assert( server_prompt_reuse_requires_checkpoint_search(false, 512, 512));
    assert( server_prompt_reuse_requires_checkpoint_search(true, 0, 528));

    // A checkpoint may still match the request but extend beyond the restored
    // MTP continuation state. Ordinary checkpoints only need the shared prefix.
    assert(!server_prompt_checkpoint_must_prune(false, 100, 101, 100, 120, 100));
    assert( server_prompt_checkpoint_must_prune(true,  100, 101, 100, 120, 100));
    assert(!server_prompt_checkpoint_must_prune(true,   99, 100, 100, 120, 100));
    assert( server_prompt_checkpoint_must_prune(false,  99, 100, 100,  99, 100));
    assert( server_prompt_checkpoint_must_prune(false, 101, 102, 100, 120, 100));

    assert(server_prompt_reuse_alignment(0) == 1);
    assert(server_prompt_reuse_alignment(128) == 128);
    assert(server_prompt_reuse_alignment(192) == 192);

    assert(server_prompt_checkpoint_boundary(795, 132,   1) == 663);
    assert(server_prompt_checkpoint_boundary(795, 132, 128) == 640);
    assert(server_prompt_checkpoint_boundary(795,   4, 128) == 768);
    assert(server_prompt_checkpoint_boundary(3,     4, 128) == 0);

    // The restore probe may decode only when the nominal boundary is the
    // stored KV extent + 1, and the same predicate verifies the rollback.
    assert( server_restore_probe_extent_ok(1,   0));
    assert( server_restore_probe_extent_ok(100, 99));
    assert(!server_restore_probe_extent_ok(0,  -1)); // no room at position 0
    assert(!server_restore_probe_extent_ok(100, 98)); // a hole: the probe would not be adjacent
    assert(!server_restore_probe_extent_ok(100, 100)); // the probe row was left behind
    assert(!server_restore_probe_extent_ok(100, -1));

    // The probe row can be dropped exactly only with arbitrary-range removal.
    // A bounded suffix rollback passes the empty-suffix pre-check but may
    // refuse the removal after the probe has advanced the state (the live
    // hybrid run left the row at the batch position and the batch was
    // rejected), so it gets no probe.
    assert( server_restore_probe_rollback_exact(true));
    assert(!server_restore_probe_rollback_exact(false));

    assert(server_prompt_checkpoint_interval(131072, 32,    0, 128) == 4096);
    assert(server_prompt_checkpoint_interval(131072, 32, 8192, 128) == 8192);
    assert(server_prompt_checkpoint_interval(120000, 32,    0, 128) == 3840);
    assert(server_prompt_checkpoint_interval(0,      32, 8192, 128) == 0);
    assert(server_prompt_checkpoint_interval(131072,  0, 8192, 128) == 0);

    // Counterfactual restores need the exact cached prefix: a changed suffix
    // is allowed, a changed token before the checkpoint is not.
    {
        const std::vector<int> cached{1, 2, 3, 4, 5};
        const std::vector<int> same{1, 2, 3, 9, 9, 9};
        const std::vector<int> changed{1, 2, 8, 4, 5};
        size_t mismatch = 0;
        assert(server_checkpoint_prefix_matches(cached, same, 3, mismatch));
        assert(!server_checkpoint_prefix_matches(cached, changed, 5, mismatch));
        assert(mismatch == 2);
        assert(!server_checkpoint_prefix_matches(cached, same, 6, mismatch)); // beyond the cached prefix
        assert(mismatch == 5);
        assert(!server_checkpoint_prefix_matches(same, cached, 6, mismatch)); // beyond the incoming prompt
        assert(mismatch == 5);
        assert(server_checkpoint_prefix_matches(cached, cached, 5, mismatch));
    }

    // Counterfactual settings override: bounded subset, clamped, unknown keys
    // ignored rather than reinterpreted.
    {
        common_params_sampling sampling;
        const auto applied = server_apply_sampling_override(sampling,
                nlohmann::json{{"temperature", 5.0}, {"top_k", 7}, {"top_p", -1.0},
                        {"min_p", 0.25}, {"repeat_penalty", 1.1}, {"seed", 42}, {"unknown", 1}});
        assert(sampling.temp == 2.0f);
        assert(sampling.top_k == 7);
        assert(sampling.top_p == 0.0f);
        assert(sampling.min_p == 0.25f);
        assert(sampling.penalty_repeat > 1.09f && sampling.penalty_repeat < 1.11f);
        assert(sampling.seed == 42);
        assert(applied.size() == 6);
        assert(server_apply_sampling_override(sampling, nlohmann::json{{"bogus", true}}).empty());
    }

    assert(!server_draft_context_owns_state(false, false));
    assert( server_draft_context_owns_state(true,  false));
    assert(!server_draft_context_owns_state(true,  true));
}

static server_prompt make_prompt(const llama_tokens & tokens) {
    server_prompt prompt;
    prompt.tokens = server_tokens(tokens, false);
    return prompt;
}

static common_memory_seq_rm_result test_seq_rm_suffix(
        llama_seq_id seq_id,
        llama_pos requested_p0,
        const server_tokens & prompt_tokens,
        const common_memory_seq_rm_io & io,
        llama_pos & planned_p0) {
    const auto normalize_p0 = [&](llama_pos value) {
        return value > 0 ? prompt_tokens.pos_next(prompt_tokens.size_up_to_pos(value)) : value;
    };
    return common_memory_seq_rm_suffix(seq_id, requested_p0, io, normalize_p0, planned_p0);
}

static void prompt_cache_load_target_success_draft_failure_is_atomic() {
    server_prompt_cache cache(1, 0);
    server_prompt_cache_state saved;
    saved.prompt = make_prompt({1, 2, 3});
    saved.data.main.resize(16);
    saved.data.drft.resize(8);
    cache.states.push_back(std::move(saved));

    server_prompt current = make_prompt({9});
    auto initial_checkpoint = std::make_shared<common_prompt_checkpoint>();
    initial_checkpoint->data_tgt.resize(4);
    current.checkpoints.push_back(std::move(initial_checkpoint));
    server_tokens requested(llama_tokens {1, 2, 4}, false);

    bool restored_main = false;
    bool restored_draft = false;
    bool cleared_main = false;
    bool cleared_draft = false;
    int main_state = 90;
    int draft_state = 80;
    server_prompt_cache_state_io io {
        /*.has_draft =*/ true,
        /*.has_speculative =*/ false,
        /*.restore_transaction =*/ [&](const uint8_t * main, size_t main_size,
                                       const uint8_t * drft, size_t drft_size,
                                       const uint8_t *, size_t) {
            server_prompt_restore_transaction_io tx {
                /*.restore_target =*/ true,
                /*.restore_draft =*/ true,
                /*.restore_speculative =*/ false,
                /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view state) {
                    if (kind == SERVER_PROMPT_STATE_MAIN) {
                        return state.data == main && state.size == main_size;
                    }
                    return state.data != drft || state.size != drft_size;
                },
                /*.commit =*/ [&](server_prompt_state_kind kind) {
                    if (kind == SERVER_PROMPT_STATE_MAIN) {
                        restored_main = true;
                        main_state = int(main_size);
                    } else {
                        restored_draft = true;
                        draft_state = int(drft_size);
                    }
                },
            };
            return server_prompt_restore_transaction(
                    { main, main_size }, { drft, drft_size }, {}, tx);
        },
    };

    assert(!cache.load(current, requested, 0, 1, io));
    assert(!restored_main && !restored_draft);
    assert(!cleared_main && !cleared_draft);
    assert(main_state == 90 && draft_state == 80);
    assert(cache.states.size() == 1);
    assert(current.tokens.size() == 1);
    assert(current.tokens[0] == 9);
    assert(current.checkpoints.size() == 1);
}

static void restore_transaction_validation_failures_are_atomic() {
    const server_prompt_state_view states[] = {
        { reinterpret_cast<const uint8_t *>("target"), 6 },
        { reinterpret_cast<const uint8_t *>("draft"), 5 },
        { reinterpret_cast<const uint8_t *>("spec"), 4 },
    };
    const server_prompt_state_kind kinds[] = {
        SERVER_PROMPT_STATE_MAIN,
        SERVER_PROMPT_STATE_DRAFT,
        SERVER_PROMPT_STATE_SPECULATIVE,
    };

    for (const auto failed_kind : kinds) {
        int prepared = 0;
        int committed = 0;
        server_prompt_restore_transaction_io io {
            /*.restore_target =*/ true,
            /*.restore_draft =*/ true,
            /*.restore_speculative =*/ true,
            /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view) {
                ++prepared;
                return kind != failed_kind;
            },
            /*.commit =*/ [&](server_prompt_state_kind) { ++committed; },
        };
        assert(!server_prompt_restore_transaction(states[0], states[1], states[2], io));
        assert(prepared >= 1 && prepared <= 3);
        assert(committed == 0);
    }
}

static void restore_transaction_validation_failure_identifies_prepare_leg() {
    const server_prompt_state_view states[] = {
        { reinterpret_cast<const uint8_t *>("target"), 6 },
        { reinterpret_cast<const uint8_t *>("draft"), 5 },
        { reinterpret_cast<const uint8_t *>("spec"), 4 },
    };
    const server_prompt_state_kind kinds[] = {
        SERVER_PROMPT_STATE_MAIN,
        SERVER_PROMPT_STATE_DRAFT,
        SERVER_PROMPT_STATE_SPECULATIVE,
    };

    for (const auto failed_kind : kinds) {
        int committed = 0;
        server_prompt_restore_transaction_io io {
            /*.restore_target =*/ true,
            /*.restore_draft =*/ true,
            /*.restore_speculative =*/ true,
            /*.prepare =*/ [&](server_prompt_state_kind kind, server_prompt_state_view) {
                return kind != failed_kind;
            },
            /*.commit =*/ [&](server_prompt_state_kind) { ++committed; },
        };
        const auto result = server_prompt_restore_transaction_diagnostic(
                states[0], states[1], states[2], io);
        assert(!result.success);
        assert(result.component == failed_kind);
        assert(result.reason == SERVER_PROMPT_RESTORE_PREPARE_REJECTED);
        assert(committed == 0);
    }
}

static void prompt_cache_ranks_safe_restorable_prefix_before_lexical_lcp() {
    server_prompt_cache cache(1, 0);
    server_prompt_cache_state saved;
    saved.prompt = make_prompt({1, 2});
    saved.data.main = {0x2a};
    cache.states.push_back(std::move(saved));

    // The live slot has the larger lexical prefix, but no durable checkpoint
    // at the divergent boundary.  The self-contained RAM prompt is fully
    // restorable and must therefore win despite its shorter lexical LCP.
    server_prompt current = make_prompt({1, 2, 3, 4});
    server_tokens requested(llama_tokens {1, 2, 3, 9}, false);
    bool restored = false;
    server_prompt_cache_state_io io {
        /*.has_draft =*/ false,
        /*.has_speculative =*/ false,
        /*.restore_transaction =*/ [&](const uint8_t * main, size_t main_size,
                                       const uint8_t *, size_t,
                                       const uint8_t *, size_t) {
            restored = main_size == 1 && main[0] == 0x2a;
            return restored;
        },
    };

    assert(cache.load(current, requested, 0, 128, io));
    assert(restored);
    assert(current.tokens.size() == 2);
}

static void prompt_cache_respects_native_rollback_limit() {
    for (const uint32_t limit : {0u, 1u, UINT32_MAX}) {
        for (const bool checkpoint : {false, true}) {
            server_prompt_cache cache(1, 0);
            server_prompt_cache_state saved;
            saved.prompt = make_prompt({1, 2, 3, 4, 5});
            saved.data.main = {0x2a};
            if (checkpoint) {
                auto anchor = std::make_shared<common_prompt_checkpoint>();
                anchor->n_tokens = 1;
                anchor->pos_min = 0;
                anchor->pos_max = 0;
                saved.prompt.checkpoints.push_back(std::move(anchor));
            }
            cache.states.push_back(std::move(saved));
            server_prompt current;
            server_tokens requested(llama_tokens {1, 2, 9}, false);
            int target_state = 0;
            server_prompt_cache_state_io io {
                false, false,
                [&](const uint8_t *, size_t, const uint8_t *, size_t, const uint8_t *, size_t) {
                    target_state = 42;
                    return true;
                },
            };
            assert(cache.load(current, requested, 0, 1, io, nullptr, limit));
            const bool useful = checkpoint || limit == UINT32_MAX;
            assert(target_state == (useful ? 42 : 0));
            assert(cache.restore_attempts == (useful ? 1u : 0u));
            assert(current.tokens.size() == (useful ? 5u : 0u));
        }
    }
}

static void prompt_cache_does_not_restore_just_admitted_live_state() {
    server_prompt_cache cache(1, 0);
    server_prompt current = make_prompt({1, 2, 3, 4});
    server_prompt_data data;
    data.main = {0x2a};
    const auto * admitted = cache.insert(current, std::move(data));
    assert(admitted != nullptr);

    bool restored = false;
    server_prompt_cache_state_io io {
        /*.has_draft =*/ false,
        /*.has_speculative =*/ false,
        /*.restore_transaction =*/ [&](const uint8_t *, size_t,
                                       const uint8_t *, size_t,
                                       const uint8_t *, size_t) {
            restored = true;
            return true;
        },
    };
    server_tokens requested(llama_tokens {1, 2, 9}, false);
    assert(cache.load(current, requested, 0, 1, io, admitted));
    assert(!restored);
    assert(cache.restore_attempts == 0);
    assert(current.tokens.size() == 4);
}

static void checkpoint_failed_target_save_cannot_reuse_stale_bytes() {
    common_prompt_checkpoint checkpoint;
    checkpoint.data_tgt.resize(32, 0x5a);

    checkpoint.update_tgt(nullptr, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    assert(checkpoint.data_tgt.empty());
    assert(checkpoint.empty());
}

static void speculative_draft_rollback_uses_draft_axis_and_recovers() {
    assert(server_speculative_draft_rollback_p0(4096, 63) == 4096);
    assert(server_speculative_draft_rollback_p0(0, 63) == 64);

    std::vector<std::pair<llama_pos, llama_pos>> removals;
    server_speculative_draft_rollback_io exact_io {
        /*.plan =*/ {},
        /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
            removals.emplace_back(p0, p1);
            return true;
        },
    };
    llama_pos applied_p0 = -1;
    assert(server_speculative_draft_rollback(4096, exact_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_EXACT);
    const std::vector<std::pair<llama_pos, llama_pos>> exact_expected = {{4096, -1}};
    assert(applied_p0 == 4096 && removals == exact_expected);

    removals.clear();
    server_speculative_draft_rollback_io widened_io {
        /*.plan =*/ [](llama_pos p0, llama_pos p1, llama_pos & planned_p0, llama_pos & planned_p1) {
            assert(p0 == 4096 && p1 == -1);
            planned_p0 = 3968;
            planned_p1 = -1;
            return true;
        },
        /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
            removals.emplace_back(p0, p1);
            return p0 == 3968 && p1 == -1;
        },
    };
    assert(server_speculative_draft_rollback(4096, widened_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_WIDENED);
    assert(applied_p0 == 3968);
    const std::vector<std::pair<llama_pos, llama_pos>> widened_expected = {{4096, -1}, {3968, -1}};
    assert(removals == widened_expected);

    removals.clear();
    server_speculative_draft_rollback_io clear_io {
        /*.plan =*/ [](llama_pos, llama_pos, llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = -1;
            planned_p1 = -1;
            return true;
        },
        /*.remove =*/ [&](llama_pos p0, llama_pos p1) {
            removals.emplace_back(p0, p1);
            return p0 == -1 && p1 == -1;
        },
    };
    assert(server_speculative_draft_rollback(4096, clear_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_CLEARED);
    assert(applied_p0 == -1);
    const std::vector<std::pair<llama_pos, llama_pos>> clear_expected = {{4096, -1}, {-1, -1}};
    assert(removals == clear_expected);

    server_speculative_draft_rollback_io failed_io {
        /*.plan =*/ [](llama_pos, llama_pos, llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = 3968;
            planned_p1 = -1;
            return true;
        },
        /*.remove =*/ [](llama_pos, llama_pos) { return false; },
    };
    assert(server_speculative_draft_rollback(4096, failed_io, applied_p0) ==
            SERVER_SPECULATIVE_DRAFT_ROLLBACK_FAILED);
}

static void server_unsupported_removal_falls_back_to_full_reprocess() {
    server_tokens prompt_tokens(llama_tokens(5626, 1), false);
    int partial_removals = 0;
    int full_clears = 0;
    common_memory_seq_rm_io io {
        /*.has_draft =*/ true,
        /*.plan =*/ [](common_memory_context_kind kind, llama_seq_id, llama_pos, llama_pos,
                       llama_pos & planned_p0, llama_pos & planned_p1) {
            if (kind == COMMON_MEMORY_CONTEXT_DRAFT) {
                return false;
            }
            planned_p0 = 5504;
            planned_p1 = -1;
            return true;
        },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return true; },
        /*.remove =*/ [&](common_memory_context_kind, llama_seq_id, llama_pos p0, llama_pos p1) {
            if (p0 == -1 && p1 == -1) {
                ++full_clears;
            } else {
                ++partial_removals;
            }
            return true;
        },
    };
    llama_pos planned_p0 = -1;
    const auto result = test_seq_rm_suffix(0, 5626, prompt_tokens, io, planned_p0);
    assert(result == COMMON_MEMORY_SEQ_RM_FULL_REPROCESS);
    assert(planned_p0 == 0);
    assert(partial_removals == 0);
    assert(full_clears == 2);
}

static void server_post_preflight_mutation_failure_clears_both_contexts() {
    server_tokens prompt_tokens(llama_tokens(5626, 1), false);
    bool main_partial = false;
    bool draft_partial = false;
    bool main_cleared = false;
    bool draft_cleared = false;
    common_memory_seq_rm_io io {
        /*.has_draft =*/ true,
        /*.plan =*/ [](common_memory_context_kind, llama_seq_id, llama_pos p0, llama_pos p1,
                       llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = p0;
            planned_p1 = p1;
            return true;
        },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return true; },
        /*.remove =*/ [&](common_memory_context_kind kind, llama_seq_id, llama_pos p0, llama_pos p1) {
            if (p0 == -1 && p1 == -1) {
                (kind == COMMON_MEMORY_CONTEXT_TARGET ? main_cleared : draft_cleared) = true;
                return true;
            }
            if (kind == COMMON_MEMORY_CONTEXT_TARGET) {
                main_partial = true;
                return true;
            }
            draft_partial = true;
            return false;
        },
    };
    llama_pos planned_p0 = -1;
    const auto result = test_seq_rm_suffix(0, 5626, prompt_tokens, io, planned_p0);
    assert(result == COMMON_MEMORY_SEQ_RM_MUTATION_FAILED);
    assert(main_partial && draft_partial);
    assert(main_cleared && draft_cleared);
}

static void server_planned_removal_preserves_atomic_media_chunks() {
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    server_tokens prompt_tokens(chunks, true);

    const llama_pos requested_p0 = prompt_tokens.pos_next();
    const llama_pos inside_media = 6;
    const llama_pos media_end = prompt_tokens.pos_next(prompt_tokens.size_up_to_pos(inside_media));
    assert(media_end > inside_media);

    llama_pos removed_p0 = -1;
    common_memory_seq_rm_io io {
        /*.has_draft =*/ false,
        /*.plan =*/ [&](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos,
                       llama_pos & planned_p0, llama_pos & planned_p1) {
            planned_p0 = inside_media;
            planned_p1 = -1;
            return true;
        },
        /*.can_remove =*/ [](common_memory_context_kind, llama_seq_id, llama_pos, llama_pos) { return true; },
        /*.remove =*/ [&](common_memory_context_kind, llama_seq_id, llama_pos p0, llama_pos) {
            removed_p0 = p0;
            return true;
        },
    };

    llama_pos planned_p0 = -1;
    const auto result = test_seq_rm_suffix(0, requested_p0, prompt_tokens, io, planned_p0);
    assert(result == COMMON_MEMORY_SEQ_RM_APPLIED);
    assert(planned_p0 == media_end);
    assert(removed_p0 == media_end);
}

static void cache_phase_timings_are_public() {
    server_slot_stats stats;
    stats.cache_slot_ms = 12.5;
    stats.cache_ram_save_ms = 3.0;
    stats.cache_ram_load_ms = 7.0;
    stats.cache_ram_restore_prepare_ms = 5.0;
    stats.cache_ram_restore_commit_ms = 2.0;
    stats.cache_ram_update_ms = 0.5;
    stats.cache_checkpoint_restore_ms = 2.0;
    stats.cache_checkpoint_prepare_ms = 1.5;
    stats.cache_checkpoint_commit_ms = 0.5;

    const auto value = stats.to_json();
    assert(value.at("cache_slot_ms") == 12.5);
    assert(value.at("cache_ram_save_ms") == 3.0);
    assert(value.at("cache_ram_load_ms") == 7.0);
    assert(value.at("cache_ram_restore_prepare_ms") == 5.0);
    assert(value.at("cache_ram_restore_commit_ms") == 2.0);
    assert(value.at("cache_ram_update_ms") == 0.5);
    assert(value.at("cache_checkpoint_restore_ms") == 2.0);
    assert(value.at("cache_checkpoint_prepare_ms") == 1.5);
    assert(value.at("cache_checkpoint_commit_ms") == 0.5);
}

static void prompt_cache_snapshot_restore_evict_stress() {
    server_prompt_cache cache(0, 0);

    int logical_state = 0;
    server_prompt_cache_state_io io {
        /*.has_draft =*/ false,
        /*.has_speculative =*/ false,
        /*.restore_transaction =*/ [&](const uint8_t * main, size_t main_size,
                                       const uint8_t *, size_t,
                                       const uint8_t *, size_t) {
            assert(main_size > 0);
            logical_state = main[0];
            return true;
        },
    };

    for (int i = 0; i < 10000; ++i) {
        server_prompt source = make_prompt({i + 1, i + 20001});
        auto checkpoint = std::make_shared<common_prompt_checkpoint>();
        checkpoint->n_tokens = 2;
        checkpoint->data_tgt.resize(4*KIB);
        source.checkpoints.push_back(std::move(checkpoint));

        auto * admitted = cache.alloc(source, 32*KIB, 0);
        assert(admitted != nullptr);
        admitted->data.main.front() = uint8_t(i);

        server_prompt destination;
        server_tokens requested(llama_tokens {i + 1, i + 20001, i + 40001}, false);
        assert(cache.load(destination, requested, 0, 1, io));
        assert(destination.tokens.size() == source.tokens.size());
        assert(logical_state == uint8_t(i));
        assert(cache.states.size() == 1);
        assert(cache.erase(admitted));
        assert(cache.states.empty());
        assert(cache.accounted_size() == 0);
    }

    assert(cache.admission_successes == 10000);
    assert(cache.restore_successes == 10000);
    assert(cache.admission_failures == 0);
    assert(cache.restore_failures == 0);
}

static void prompt_cache_residency_keeps_valuable_entries() {
    // 1124 - value-aware retention: a frequently restored prompt survives the
    // byte limit even when it is the oldest entry, while FIFO would drop it.
    {
        server_prompt_cache cache(1, 0); // 1 MiB
        server_prompt_cache_state valuable;
        valuable.prompt = make_prompt({1});
        valuable.data.main.resize(400*KIB);
        valuable.uses = 9;
        cache.states.push_back(std::move(valuable));
        server_prompt_cache_state plain;
        plain.prompt = make_prompt({2});
        plain.data.main.resize(400*KIB);
        cache.states.push_back(std::move(plain));
        server_prompt current = make_prompt({3});
        auto * admitted = cache.alloc(current, 400*KIB, 0);
        assert(admitted != nullptr);
        assert(cache.accounted_size() <= cache.limit_size);
        assert(cache.states.size() == 2);
        bool kept_valuable = false;
        for (const auto & state : cache.states) if (state.uses == 9) kept_valuable = true;
        assert(kept_valuable);
        assert(cache.states.back().data.main.size() == 400*KIB); // the admitted entry is never a victim
    }
    {
        server_prompt_cache cache(1, 0);
        for (int i = 0; i < 3; ++i) {
            server_prompt_cache_state state;
            state.prompt = make_prompt({10 + i});
            state.data.main.resize(400*KIB);
            state.uses = i == 0 ? 5 : 0;
            cache.states.push_back(std::move(state));
        }
        cache.update();
        assert(cache.states.size() == 2);
        assert(cache.states.front().uses == 5); // oldest but most used: kept
    }
}

static void prompt_cache_registry_restore_value_decides_retention() {
    // 1124 - a checkpoint that was restored through the registry outranks an
    // equally sized one that was never used when the residency plan must evict.
    server_prompt_cache cache(1, 0); // 1 MiB
    server_prompt_cache_state restored;
    restored.prompt = make_prompt({1});
    restored.data.main.resize(600*KIB);
    restored.registry_restores = 7;
    cache.states.push_back(std::move(restored));
    server_prompt_cache_state unused;
    unused.prompt = make_prompt({2});
    unused.data.main.resize(600*KIB);
    cache.states.push_back(std::move(unused));
    cache.update();
    assert(cache.states.size() == 1);
    assert(cache.states.front().registry_restores == 7);
}

static void prompt_cache_load_refreshes_registry_value() {
    // 1124 - a cache hit re-values the entry from the registry on every load.
    server_prompt_cache cache(0, 0);
    server_prompt_cache_state saved;
    saved.prompt = make_prompt({1, 2, 3});
    saved.conversation_id = "conv";
    saved.branch_id = "main";
    saved.data.main.resize(64);
    saved.data.main[0] = 7;
    cache.states.push_back(std::move(saved));

    server_prompt_cache_state_io io {
        /*.has_draft =*/ false,
        /*.has_speculative =*/ false,
        /*.restore_transaction =*/ [](const uint8_t *, size_t, const uint8_t *, size_t, const uint8_t *, size_t) {
            return true;
        },
    };
    server_prompt destination;
    server_tokens requested(llama_tokens {1, 2, 3}, false);
    bool called = false;
    assert(cache.load(destination, requested, 0, 1, io, nullptr, UINT32_MAX, nullptr,
            [&](const server_prompt_cache_state & state) {
                called = true;
                assert(state.conversation_id == "conv" && state.branch_id == "main");
                return uint64_t(5);
            }));
    assert(called);
    assert(cache.states.front().registry_restores == 5);
    assert(cache.states.front().uses == 1);
}

static void prompt_cache_fifo_arm_keeps_insertion_order() {
    // 1124 - control arm: FIFO evicts the oldest entry even when it is the
    // most-used one, which is exactly the behaviour the residency policy
    // replaces.
    server_prompt_cache cache(1, 0); // 1 MiB
    cache.fifo_eviction = true;
    server_prompt_cache_state valuable;
    valuable.prompt = make_prompt({1});
    valuable.data.main.resize(600*KIB);
    valuable.uses = 9;
    cache.states.push_back(std::move(valuable));
    server_prompt_cache_state plain;
    plain.prompt = make_prompt({2});
    plain.data.main.resize(600*KIB);
    cache.states.push_back(std::move(plain));
    cache.update();
    assert(cache.states.size() == 1);
    assert(cache.states.front().uses == 0); // oldest (high value) was dropped
}

static void prompt_cache_partial_exact_prefix_restores_without_checkpoint() {
    // 1124 - a saved state longer than the request is still usable for its
    // exact shared prefix: dense models have no prompt checkpoint, and the
    // restore is followed by the normal suffix truncation.
    server_prompt_cache cache(0, 0);
    server_prompt_cache_state saved;
    saved.prompt = make_prompt({1, 2, 3, 4, 5, 6});
    saved.data.main.resize(64);
    saved.data.main[0] = 9;
    cache.states.push_back(std::move(saved));

    server_prompt live = make_prompt({1, 2, 999});
    server_tokens requested(llama_tokens {1, 2, 3, 4, 5}, false);
    bool transaction = false;
    server_prompt_cache_state_io io {
        /*.has_draft =*/ false,
        /*.has_speculative =*/ false,
        /*.restore_transaction =*/ [&](const uint8_t *, size_t, const uint8_t *, size_t, const uint8_t *, size_t) {
            transaction = true;
            return true;
        },
    };
    assert(cache.load(live, requested, 2, 1, io));
    assert(transaction);
    assert(cache.restore_successes == 1);
    assert(live.tokens.size() == 6); // the caller truncates to the shared prefix
}

static void prompt_cache_residency_prefers_longer_snapshot() {
    // 1124 - the residency value is the restorable length weighted by use, so
    // a longer, equally-used snapshot outranks shorter ones. Under the old
    // unit-value density ranking the shorter states won instead.
    server_prompt_cache cache(1, 0); // 1 MiB
    server_prompt_cache_state longer;
    longer.prompt = make_prompt(llama_tokens(600, 7));
    longer.data.main.resize(500*KIB);
    cache.states.push_back(std::move(longer));
    server_prompt_cache_state shorter;
    shorter.prompt = make_prompt(llama_tokens(300, 8));
    shorter.data.main.resize(300*KIB);
    cache.states.push_back(std::move(shorter));
    server_prompt_cache_state newer_shorter;
    newer_shorter.prompt = make_prompt(llama_tokens(300, 9));
    newer_shorter.data.main.resize(300*KIB);
    cache.states.push_back(std::move(newer_shorter));
    cache.update(); // 1100 KiB > 1024 KiB: one state must go
    bool kept_longer = false;
    for (const auto & state : cache.states) if (state.prompt.tokens.size() == 600) kept_longer = true;
    assert(kept_longer);
    assert(cache.states.size() == 2);
}

static void prompt_cache_residency_discounts_superseded_state() {
    // 1124 - a short old state with many hits must not outrank the newer,
    // longer state of the same lineage that contains it.
    server_prompt_cache cache(1, 0); // 1 MiB
    server_prompt_cache_state short_old;
    short_old.prompt = make_prompt(llama_tokens(300, 7));
    short_old.data.main.resize(300*KIB);
    short_old.uses = 9;
    short_old.conversation_id = "conv";
    cache.states.push_back(std::move(short_old));
    server_prompt_cache_state filler;
    filler.prompt = make_prompt(llama_tokens(300, 8));
    filler.data.main.resize(300*KIB);
    cache.states.push_back(std::move(filler));
    server_prompt_cache_state long_new;
    // Same lineage, shares 290 tokens (a generation boundary keeps it short of
    // strict containment), and is much longer.
    llama_tokens long_tokens(290, 7);
    long_tokens.resize(900, 8);
    long_new.prompt = make_prompt(long_tokens);
    long_new.data.main.resize(900*KIB);
    long_new.conversation_id = "conv";
    cache.states.push_back(std::move(long_new));
    cache.update(); // 1500 KiB > 1024 KiB
    assert(cache.states.size() == 1);
    assert(cache.states.front().prompt.tokens.size() == 900);
}

static void prompt_cache_residency_decays_old_uses() {
    // 1124 - accumulated hits fade with age: a stale 9-use state loses to a
    // fresh 1-use state of the same size.
    server_prompt_cache cache(1, 0); // 1 MiB
    cache.restore_successes = 48;
    server_prompt_cache_state old_hot;
    old_hot.prompt = make_prompt(llama_tokens(400, 7));
    old_hot.data.main.resize(600*KIB);
    old_hot.uses = 9;
    old_hot.last_used_ms = 1;
    cache.states.push_back(std::move(old_hot));
    server_prompt_cache_state fresh;
    fresh.prompt = make_prompt(llama_tokens(400, 8));
    fresh.data.main.resize(600*KIB);
    fresh.uses = 1;
    fresh.last_used_ms = 48;
    cache.states.push_back(std::move(fresh));
    cache.update(); // 1200 KiB > 1024 KiB
    assert(cache.states.size() == 1);
    assert(cache.states.front().prompt.tokens[0] == 8);
}

static void prompt_cache_admission_dedups_lineage() {
    // 1124 - a longer admission replaces a shorter same-lineage state.
    {
        server_prompt_cache cache(2, 0);
        assert(cache.alloc(make_prompt(llama_tokens(300, 7)), 300*KIB, 0, "conv", "main") != nullptr);
        llama_tokens long_tokens(290, 7);
        long_tokens.resize(900, 8);
        assert(cache.alloc(make_prompt(long_tokens), 900*KIB, 0, "conv", "main") != nullptr);
        assert(cache.states.size() == 1);
        assert(cache.states.front().prompt.tokens.size() == 900);
    }
    // and admitting the covered shorter state is refused while the longer lives
    {
        server_prompt_cache cache(2, 0);
        llama_tokens long_tokens(290, 7);
        long_tokens.resize(900, 8);
        assert(cache.alloc(make_prompt(long_tokens), 900*KIB, 0, "conv", "main") != nullptr);
        assert(cache.alloc(make_prompt(llama_tokens(300, 7)), 300*KIB, 0, "conv", "main") == nullptr);
        assert(cache.states.size() == 1);
    }
}

int main() {
    assert(server_speculative_has_only_type({COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_NGRAM_MOD}, COMMON_SPECULATIVE_TYPE_NGRAM_MOD));
    assert(server_speculative_has_only_type({COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP}, COMMON_SPECULATIVE_TYPE_DRAFT_MTP));
    assert(server_speculative_has_only_type({COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_NGRAM_MOD}, COMMON_SPECULATIVE_TYPE_NGRAM_MOD));
    assert(!server_speculative_has_only_type({COMMON_SPECULATIVE_TYPE_NONE}, COMMON_SPECULATIVE_TYPE_NGRAM_MOD));
    assert(!server_speculative_has_only_type({COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_MTP}, COMMON_SPECULATIVE_TYPE_NGRAM_MOD));
    prompt_cache_ranks_safe_restorable_prefix_before_lexical_lcp();
    prompt_cache_respects_native_rollback_limit();
    prompt_cache_load_target_success_draft_failure_is_atomic();
    prompt_cache_does_not_restore_just_admitted_live_state();
    restore_transaction_validation_failures_are_atomic();
    restore_transaction_validation_failure_identifies_prepare_leg();
    speculative_rollback_checkpoint_boundary();
    checkpoint_failed_target_save_cannot_reuse_stale_bytes();
    speculative_draft_rollback_uses_draft_axis_and_recovers();
    server_unsupported_removal_falls_back_to_full_reprocess();
    server_post_preflight_mutation_failure_clears_both_contexts();
    server_planned_removal_preserves_atomic_media_chunks();
    cache_phase_timings_are_public();
    prompt_cache_snapshot_restore_evict_stress();
    prompt_cache_residency_keeps_valuable_entries();
    prompt_cache_registry_restore_value_decides_retention();
    prompt_cache_load_refreshes_registry_value();
    prompt_cache_fifo_arm_keeps_insertion_order();
    prompt_cache_partial_exact_prefix_restores_without_checkpoint();
    prompt_cache_residency_prefers_longer_snapshot();
    prompt_cache_residency_discounts_superseded_state();
    prompt_cache_residency_decays_old_uses();
    prompt_cache_admission_dedups_lineage();
    {
        common_prompt_checkpoint ckpt;
        ckpt.n_tokens = 3;
        ckpt.pos_min = 1;
        ckpt.pos_max = 2;
        ckpt.data_tgt.resize(128);
        ckpt.data_dft.resize(64);
        ckpt.data_spec.resize(32);
        assert(ckpt.size() == 224);

        ckpt.clear();
        assert(ckpt.n_tokens == 0);
        assert(ckpt.pos_min == 0);
        assert(ckpt.pos_max == 0);
        assert(ckpt.empty());
        assert(ckpt.size() == 0);
    }

    {
        server_prompt prompt = make_prompt({1, 2, 3});
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = 3;
        ckpt->data_tgt.resize(16);
        ckpt->data_dft.resize(8);
        prompt.checkpoints.push_back(std::move(ckpt));

        const server_prompt clone = prompt.clone();
        assert(clone.n_tokens() == 3);
        assert(clone.checkpoints.size() == 1);
        assert(clone.checkpoints.front()->data_tgt.storage_id() ==
                prompt.checkpoints.front()->data_tgt.storage_id());

        const void * shared_storage = clone.checkpoints.front()->data_tgt.storage_id();
        auto detached_checkpoint = std::make_shared<common_prompt_checkpoint>(*prompt.checkpoints.front());
        detached_checkpoint->data_tgt.resize(24);
        prompt.checkpoints.front() = std::move(detached_checkpoint);
        assert(prompt.checkpoints.front()->data_tgt.storage_id() != shared_storage);
        assert(clone.checkpoints.front()->data_tgt.size() == 16);

        server_prompt_cache_state state {
            /*.prompt =*/ std::move(prompt),
            /*.data =*/ {
                /*.main =*/ common_state_data(64),
                /*.drft =*/ common_state_data(32),
                /*.spec =*/ { },
            },
        };
        assert(state.accounted_size() == 128);
    }

    {
        server_prompt_cache cache(1, 0);
        server_prompt_cache_state existing;
        existing.prompt = make_prompt({1, 2});
        existing.data.main.resize(700*KIB);
        cache.states.push_back(std::move(existing));

        server_prompt current = make_prompt({3, 4});
        auto * saved = cache.alloc(current, 600*KIB, 0);

        assert(saved != nullptr);
        assert(cache.accounted_size() <= cache.limit_size);
        assert(cache.states.size() == 1);
        assert(cache.states.back().data.main.size() == 600*KIB);
    }

    {
        server_prompt_cache cache(1, 0);
        server_prompt current = make_prompt({3, 4});
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = 4;
        ckpt->data_tgt.resize(200*KIB);
        current.checkpoints.push_back(std::move(ckpt));

        auto * saved = cache.alloc(current, 800*KIB, 0);
        assert(saved != nullptr);
        assert(saved->prompt.checkpoints.size() == 1);
        assert(saved->accounted_size() == 1000*KIB);
        assert(cache.accounted_size() == saved->accounted_size());
    }

    {
        server_prompt_cache cache(1, 0);
        server_prompt_cache_state existing;
        existing.prompt = make_prompt({1, 2});
        existing.data.main.resize(100*KIB);
        cache.states.push_back(std::move(existing));

        server_prompt current = make_prompt({3, 4});
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = 4;
        ckpt->data_tgt.resize(200*KIB);
        current.checkpoints.push_back(std::move(ckpt));

        assert(cache.alloc(current, 900*KIB, 0) == nullptr);
        assert(cache.states.size() == 1);
        assert(cache.accounted_size() == 100*KIB);
    }

    {
        server_prompt_cache cache(1, 0);
        server_prompt current = make_prompt({3, 4});
        assert(cache.alloc(current, 100*KIB, 0) != nullptr);
        assert(cache.alloc(current, 100*KIB, 0) == nullptr);
        assert(cache.states.size() == 1);
    }

    {
        server_prompt source = make_prompt({7, 8, 9});
        auto checkpoint = std::make_shared<common_prompt_checkpoint>();
        checkpoint->data_tgt.resize(200*KIB);
        source.checkpoints.push_back(std::move(checkpoint));
        server_prompt_cache cache(0, 0);
        server_prompt_cache_state first;
        first.prompt = source.clone();
        first.data.main.resize(10*KIB);
        server_prompt_cache_state second;
        second.prompt = source.clone();
        second.data.main.resize(20*KIB);
        cache.states.push_back(std::move(first));
        cache.states.push_back(std::move(second));
        assert(cache.accounted_size() == 230*KIB);
    }

    return 0;
}

