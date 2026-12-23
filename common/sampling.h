#pragma once

#include "llama.h"

#include "common.h"
#include "reasoning-budget.h"
#include "tool-name-mask.h"

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <vector>

// common_sampler extends llama_sampler with additional functionality:
//
//  - grammar support
//  - custom sampler logic based on the parameters
//  - history of the last accepted tokens
//  - performance metrics
//
// This goal is to have a common implementation of the sampling logic shared across the examples.
// For example, depending on the temperature, the sampling chain can be very simple (greedy) or more
// complex (top-k, top-p, etc).
//
// Another example is related to the grammar. In general, the grammar constraints applied on the full
// vocabulary can be very taxing. To improve performance, the grammar can be applied only to the sampled
// token in order to verify if it fits the grammar. And only if the token doesn't fit the grammar, the
// grammar constraints are applied to the full vocabulary and the token is resampled.
//
// The common_sampler also maintains a container with the last accepted tokens. In the future, this can
// be moved into the core llama library.
//
// For convenience, the common_sampler also maintains a container with the current candidate tokens.
// This can be used to access the probabilities of the rest of the non-sampled tokens.
//
// TODO: measure grammar performance
//

struct common_sampler;

namespace fly_accept { class gate; }

// Installs an optional FLy loose-acceptance gate. Null restores exact
// verification. The gate is consulted only for draft/target mismatches.
void common_sampler_set_fly_gate(struct common_sampler * gsmpl, fly_accept::gate * gate);

struct common_sampler_accept_info {
    llama_token token = LLAMA_TOKEN_NULL;
    bool is_generated = false;
    common_reasoning_budget_state reasoning_state_before = REASONING_BUDGET_IDLE;
    common_reasoning_budget_state reasoning_state_after  = REASONING_BUDGET_IDLE;
};

using common_sampler_accept_callback = std::function<bool(const common_sampler_accept_info &)>;

// llama_sampler API overloads

// note: can mutate params in some cases
struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params);

void common_sampler_free(struct common_sampler * gsmpl);

// Configure finite additive preferences for exact named tool-name grammar rules.
// Does not remove tools or alter argument/prose token logits.
void common_sampler_set_tool_name_bias(
        struct common_sampler * gsmpl,
        const std::vector<common_tool_name_bias> & biases);

struct common_sampler_tool_name_bias_stats {
    size_t applications = 0;
    size_t candidate_tokens_scanned = 0;
    size_t candidate_tokens_biased = 0;
};

common_sampler_tool_name_bias_stats common_sampler_get_tool_name_bias_stats(
        const struct common_sampler * gsmpl);
bool common_sampler_has_tool_name_bias(const struct common_sampler * gsmpl);

// Probe the current grammar state for a bounded prefix of tokens that are
// forced by a singleton grammar mask. The live sampler is never advanced;
// returned tokens are proposals and must still pass normal target verification.
// max_tokens is the caller's real target-batch capacity. This enumerates the
// vocabulary for each token, so its cost is O(vocab * depth).
enum common_sampler_forced_prefix_stop {
    COMMON_SAMPLER_FORCED_PREFIX_LIMIT,
    COMMON_SAMPLER_FORCED_PREFIX_NO_GRAMMAR,
    COMMON_SAMPLER_FORCED_PREFIX_GRAMMAR_INACTIVE,
    COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON,
    COMMON_SAMPLER_FORCED_PREFIX_NO_ALLOWED_TOKENS,
    COMMON_SAMPLER_FORCED_PREFIX_EOG,
    COMMON_SAMPLER_FORCED_PREFIX_UNSUPPORTED,
    COMMON_SAMPLER_FORCED_PREFIX_INVALID_LIMIT,
    COMMON_SAMPLER_FORCED_PREFIX_ALLOCATION_FAILED,
};

struct common_sampler_forced_prefix_result {
    size_t n_tokens = 0;
    common_sampler_forced_prefix_stop stop = COMMON_SAMPLER_FORCED_PREFIX_NO_GRAMMAR;
};

common_sampler_forced_prefix_result common_sampler_grammar_forced_prefix(
        struct common_sampler * gsmpl, size_t max_tokens, llama_tokens & tokens);

// if is_generated is true, the token is accepted by the sampling chain, the reasoning budget sampler, and the grammar sampler
void                    common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated);
common_sampler_accept_info common_sampler_accept_with_info(struct common_sampler * gsmpl, llama_token token, bool is_generated);
void                    common_sampler_reset (struct common_sampler * gsmpl);
struct common_sampler * common_sampler_clone (struct common_sampler * gsmpl);
void                    common_sampler_copy  (const struct common_sampler * src, struct common_sampler * dst);

// Effective top-k of the sampling chain: 1 when the chain is greedy (top_k 1,
// or temperature 0 as the last sampler), otherwise the configured top_k
// (<= 0 means no top-k limit). Consumers use it to skip work that cannot pay
// off under greedy sampling.
int                     common_sampler_effective_top_k(const struct common_sampler * gsmpl);

// arguments can be nullptr to skip printing
void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl);

// get the underlying llama_sampler_chain
struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl);

// extended sampling implementation:
//
// - set logits
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
//
// if grammar_first is true, the grammar is applied before the samplers (slower)
// useful in cases where all the resulting candidates (not just the sampled one) must fit the grammar
//
llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first = false);

// generalized version of common_sampler_sample
//
// will cross-reference the sampled tokens with a batch of draft tokens and accept those that match
// if the sampler disagrees at some point, we stop and return the accepted tokens up to now
//
//      common_sampler_sample_n(gsmpl, ctx, { idx }, {});
//
// is equivalent to
//
//      common_sampler_sample(gsmpl, ctx, idx);
//      common_sampler_accept(gsmpl, token, true);
//
// requires: idxs.size() == draft.size() + 1
//
// returns at least 1 token, up to idxs.size()
//
bool common_sampler_can_verify_greedily(const struct common_sampler & sampler);

std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const std::vector<int> & idxs,
        const llama_tokens    & draft,
        bool                    grammar_first = false,
        const common_sampler_accept_callback & on_accept = {},
        bool                    allow_greedy_verification = false);

// as above, but verifies by rejection sampling; draft_q holds the draft's candidates per token
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false, const common_sampler_accept_callback & on_accept = {});

// assume idxs == [ 0, 1, 2, ..., draft.size() ]
std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const llama_tokens    & draft,
        bool                    grammar_first = false,
        const common_sampler_accept_callback & on_accept = {});

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl);

// force the reasoning budget sampler (if any) to begin forcing its end sequence now.
bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl);

// helpers

// 1131 - sampler programs: switch sampler profiles by generation phase.
//
// The default phase is the request's configured chain. TOOL_ARGUMENTS applies
// while the tool-call grammar constrains the output (the server sets it when
// the grammar type is COMMON_GRAMMAR_TYPE_TOOL_CALLS), so exact JSON is sampled
// at a lower temperature. REPETITION applies after a repetition trigger: the
// program detects a repeated suffix in the accepted tokens itself, or the
// server can switch it after the loop guard trips, and it raises the DRY
// penalty for the rest of the request.
//
// Phase chains are built from the same sampling params with the phase's
// overrides applied. Every accepted token is fed to every phase chain, so a
// phase activated later still has the full repetition history.
enum common_sampler_phase {
    COMMON_SAMPLER_PHASE_DEFAULT = 0,
    COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS,
    COMMON_SAMPLER_PHASE_REPETITION,
};

struct common_sampler_phase_overrides {
    float   temperature       = -1.0f; // < 0 keeps the configured value
    float   dry_multiplier    = -1.0f; // < 0 keeps the configured value
    int32_t dry_allowed_length = -1;
    int32_t top_k             = -1;
};

// Install or update the phase program. Safe to call repeatedly; the existing
// program is updated, not nested. auto_repetition lets the program switch to
// the REPETITION phase by itself when it detects a repeated suffix.
void common_sampler_set_phase_program(struct common_sampler * gsmpl,
        const std::map<common_sampler_phase, common_sampler_phase_overrides> & program,
        bool auto_repetition = true);
// Follow the actual tool grammar and reasoning state during generation.
// Prompt replay must not trigger a generated-output repetition phase.
void common_sampler_set_phase_program(struct common_sampler * gsmpl,
        const std::map<common_sampler_phase, common_sampler_phase_overrides> & program,
        bool auto_repetition, bool follow_tool_grammar);
void common_sampler_set_phase(struct common_sampler * gsmpl, common_sampler_phase phase);
common_sampler_phase common_sampler_get_phase(const struct common_sampler * gsmpl);

// access the internal list of current candidate tokens
// if do_sort == true, the candidates are guaranteed to be sorted afterwards (in descending order of probability)
// the .sorted flag of the result indicates whether the returned candidates are sorted
llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort);
// The bounded top candidates as they were before the sampler chain truncated
// them. Truncating samplers (top-p/top-k/min-p) can leave a single candidate,
// whose measured entropy is exactly zero; entropy probes must read this view.
llama_token_data_array * common_sampler_get_raw_candidates(struct common_sampler * gsmpl);

// get the last accepted token
llama_token common_sampler_last(const struct common_sampler * gsmpl);

// print the sampler chain into a string
std::string common_sampler_print(const struct common_sampler * gsmpl);

// get a string representation of the last accepted tokens
std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx, int n);

bool common_sampler_force_reasoning_end(struct common_sampler * gsmpl, bool include_message = true);

char        common_sampler_type_to_chr(enum common_sampler_type cnstr);
std::string common_sampler_type_to_str(enum common_sampler_type cnstr);

std::vector<enum common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum common_sampler_type> common_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers);

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab,
                const char * grammar_kind, const char * grammar_data);

struct common_sampler_deleter {
    void operator()(common_sampler * s) { common_sampler_free(s); }
};

typedef std::unique_ptr<common_sampler, common_sampler_deleter> common_sampler_ptr;
