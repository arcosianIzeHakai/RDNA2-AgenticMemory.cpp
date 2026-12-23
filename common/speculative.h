#pragma once

#include "llama.h"
#include "common.h"
#include "knapspec.h"

#include <memory>
#include <string>

struct common_speculative;
struct common_speculative_replay_scope;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// 1138 - WhiFlash per-token routing. Places the requested draft
// implementation first for subsequent draft() calls, so a controller can
// choose between an autoregressive (EAGLE-3) and a diffusion (DFlash) drafter
// per token. The order only decides which drafter runs first; verification
// always uses the full vocabulary and every implementation keeps its own
// state. Unknown or absent types leave the order unchanged.
void common_speculative_prefer_draft_type(common_speculative * spec, enum common_speculative_type type);

// 1138 - true when this speculative context has an implementation of `type`.
bool common_speculative_has_type(const common_speculative * spec, enum common_speculative_type type);

// Resolve the model-declared DFlash block-attention policy. DFlash defaults to
// non-causal when the optional metadata key is absent.
bool common_speculative_dflash_causal_attn(const llama_model * model);

// Bee's variable-depth adaptive draft-max is limited to the original DFlash path.
bool common_speculative_dflash_adaptive_dm_supported(int32_t selector_top_k);
bool common_speculative_dflash_backend_sampling_allowed(
        bool requested, int32_t target_device_count, bool is_dflash2);
bool common_speculative_adaptive_dm_supported(const common_speculative * spec);

// True when a model-backed draft context is a non-owning view of target KV state.
bool common_speculative_draft_memory_is_shared(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

void common_validate_draft_kvarn_mode(const common_params_speculative & params);
common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

// Attach the target llama_context so draftless in-context drafters (such as Jacobi)
// can execute lookahead passes cleanly without owning a separate draft model.
void common_speculative_set_target_context(common_speculative * spec, llama_context * ctx_tgt);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // Physical DFlash1 draft depth selected by the adaptive controller.
    int32_t dflash1_n_max = -1;

    // Non-owning live sampler used only by grammar-forced proposals. The
    // implementation probes a cloned grammar state and does not mutate it.
    common_sampler * sampler = nullptr;

    // 1136 - NanoSpec active vocabulary for THIS draft call (non-owning).
    // A drafter that supports it restricts its proposals to these tokens;
    // verification always runs over the full vocabulary. Null means no
    // restriction (the pre-existing behavior).
    const std::vector<int32_t> * active_vocab = nullptr;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// Single-slot DFlash1 device-feature optimization. All row indices refer to
// the target's layer input buffer and positions must belong to the same sequence.
bool common_speculative_dflash_can_defer(common_speculative * spec);
bool common_speculative_dflash_inject_rows(common_speculative * spec, llama_seq_id seq_id,
        int32_t first_row, llama_pos first_pos, int32_t count);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// Attach an isolated, archive-derived source to an explicitly configured
// ngram-cache implementation. It is per sequence and never saved into the
// user-owned dynamic cache. Drafts still pass through normal target verification.
bool common_speculative_ngram_cache_set_archive_source(
        common_speculative * spec, llama_seq_id seq_id, const std::string & scope_key,
        const std::vector<llama_token> & seed_tokens);
bool common_speculative_ngram_cache_set_archive_sources(
        common_speculative * spec, llama_seq_id seq_id, const std::string & scope_key,
        const std::vector<llama_tokens> & source_sequences);
void common_speculative_ngram_cache_clear_archive_source(common_speculative * spec, llama_seq_id seq_id);

// A transient per-request suffix index. Callers must first authenticate each
// separate source and the complete model/tokenizer/conversation/branch scope.
// Installation failure revokes the previous pool. Never execute a proposal:
// normal target verification remains authoritative.
bool common_speculative_archive_suffix_set_sources(common_speculative * spec,
        llama_seq_id seq_id, const std::string & scope_key,
        const std::vector<llama_tokens> & source_sequences);
void common_speculative_archive_suffix_clear_sources(common_speculative * spec, llama_seq_id seq_id);

// A request-scoped source of authenticated archive suffix proposals. Implementations
// live outside common/ and must keep their own immutable storage/provider state.
// Returning false with an empty error means no eligible match; any error or
// exception revokes the provider before another proposal can be used.
enum class common_archive_suffix_draft_status { match, no_match, temporarily_unavailable, error };
class common_archive_suffix_provider {
public:
    virtual ~common_archive_suffix_provider() = default;
    virtual const std::string & scope_key() const noexcept = 0;
    virtual bool draft(const llama_tokens & query, size_t max_tokens,
            llama_tokens & tokens, size_t & matched_tokens, std::string & error) const = 0;
    // Only a typed, empty temporary result preserves the provider. Ordinary
    // I/O/integrity errors continue to revoke it; error-string matching is forbidden.
    virtual common_archive_suffix_draft_status draft_status(const llama_tokens & query, size_t max_tokens,
            llama_tokens & tokens, size_t & matched_tokens, std::string & error) const {
        const bool found = draft(query, max_tokens, tokens, matched_tokens, error);
        return !error.empty() ? common_archive_suffix_draft_status::error :
            found ? common_archive_suffix_draft_status::match : common_archive_suffix_draft_status::no_match;
    }
};

bool common_speculative_archive_suffix_set_provider(common_speculative * spec, llama_seq_id seq_id,
        const std::string & expected_scope_key, uint32_t n_vocab,
        std::shared_ptr<const common_archive_suffix_provider> provider);
void common_speculative_archive_suffix_clear_provider(common_speculative * spec, llama_seq_id seq_id);

// A request-bound replay proposal provider. `draft_after` must verify that
// `current_token` is the token at current_token_index in its stored proposal,
// then return only the continuation after that already-target-sampled token.
// No matched-suffix count is fabricated. Every returned token remains
// untrusted; the ordinary speculative verifier is the only acceptance path.
enum class common_speculative_replay_status { match, exhausted, no_match, temporarily_unavailable, error };
class common_speculative_replay_provider {
public:
    virtual ~common_speculative_replay_provider() = default;
    virtual const std::string & scope_key() const noexcept = 0;
    virtual uint32_t n_vocab() const noexcept = 0;
    virtual common_speculative_replay_status draft_after(size_t current_token_index,
            llama_token current_token, size_t max_tokens, llama_tokens & tokens,
            std::string & error) const = 0;
};

// Create an immutable proposal provider sharing the cached token allocation.
// Invalid scopes, keys, vocabulary, or token IDs return null.
std::shared_ptr<const common_speculative_replay_provider> common_speculative_replay_make_provider(
        std::shared_ptr<const llama_tokens> tokens,
        const common_speculative_replay_scope & bound_scope);

bool common_speculative_replay_set_provider(common_speculative * spec, llama_seq_id seq_id,
        const std::string & expected_scope_key, uint32_t n_vocab,
        std::shared_ptr<const common_speculative_replay_provider> provider);
void common_speculative_replay_clear_provider(common_speculative * spec, llama_seq_id seq_id);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
bool common_speculative_validate_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);
// True only for a structurally valid REPLAY_MEMO state envelope that this
// optimizer instance can validate. This does not restore request-local state.
bool common_speculative_validate_replay_memo_state(
        common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);
bool common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// Prepare validates and owns the decoded implementation payload. Commit has no
// remaining parsing or allocation and cannot fail.
struct common_speculative_state_restore_plan;

// Native SSD accounting for its supported single-implementation epochs only.
// Unknown/mixed implementations return false. Sizes cover NEW requested heap
// bytes plus per-allocation padding; caller reserves before allocation, keeps
// the spec/input quiescent, and holds tickets until scratch/plan destruction or
// successful logical publication. Fresh output vectors are required.
struct common_speculative_state_workspace {
    size_t serialized_bytes = 0;       // exact SPEC envelope output size
    size_t export_output_bytes = 0;    // retained output vector + allocation pad
    size_t export_scratch_bytes = 0;   // simultaneous implementation payload
    size_t ngram_rebuild_bytes = 0;    // ONE fresh clone-init, excludes prefix copy
};
// Whether the configured mode can use a fresh, transactional optimizer rebuild.
// Sole ngram-mod retains its existing support; ngram-cache is supported only
// when file-backed caches are absent. Grammar-forced is stateless; archive-suffix
// rebuilds an empty index and requires source reauthentication. These modes
// require no synthetic acceptance or external draft model/context.
bool common_speculative_ngram_rebuild_supported(const common_params_speculative & params);
bool common_speculative_state_workspace_query(const common_speculative * spec,
        llama_seq_id seq_id, common_speculative_state_workspace & out);
// Input-aware bound for prepare_state (zero-size reset included). A successful
// query is not semantic approval; normal prepare still validates the payload.
bool common_speculative_state_prepare_workspace_query(const common_speculative * spec,
        llama_seq_id seq_id, const uint8_t * data, size_t size, size_t & bytes);
// Fresh optimizer for sole ngram-mod, ngram-cache, grammar-forced or archive-suffix
// mode. Ngram-mod retains its settings/effective n_max; file-free ngram-cache
// retains its fixed draft horizon; the other modes retain their configured bounds.
// Per-sequence learned/archive caches are fresh. Caller uses begin() on the desired prefix and holds
// ngram_rebuild_bytes until publication.
common_speculative * common_speculative_ngram_rebuild_init(const common_speculative * source);

common_speculative_state_restore_plan * common_speculative_prepare_state(
        common_speculative * spec,
        llama_seq_id seq_id,
        const uint8_t * data,
        size_t size);
void common_speculative_state_restore_plan_commit(common_speculative_state_restore_plan * plan);
void common_speculative_state_restore_plan_free(common_speculative_state_restore_plan * plan);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_impl_telemetry {
    std::string type;
    size_t n_call_begin  = 0;
    size_t n_call_draft  = 0;
    size_t n_call_accept = 0;
    size_t n_gen_drafts  = 0;
    size_t n_acc_drafts  = 0;
    size_t n_gen_tokens  = 0;
    size_t n_acc_tokens  = 0;
    double t_begin_ms    = 0.0;
    double t_draft_ms    = 0.0;
    double t_accept_ms   = 0.0;
    double t_sa_rebuild_ms = 0.0;
    size_t n_sa_rebuilds = 0;
    double ema_accept    = 0.0;
    size_t corpus_tokens = 0;
    std::vector<size_t> n_acc_tokens_per_pos;
};

struct common_speculative_telemetry {
    std::vector<common_speculative_impl_telemetry> impls;
};

bool common_speculative_get_telemetry(const common_speculative * spec, common_speculative_telemetry & out);

struct common_speculative_knapspec_telemetry {
    bool   enabled                 = false;
    size_t draft_calls             = 0;
    size_t draft_tokens_proposed   = 0;
    double total_draft_ms          = 0.0;
    knapspec::knapspec_plan active_plan;
    std::vector<knapspec::depth_sample> calibration_history;
};

bool common_speculative_get_knapspec_telemetry(
        const common_speculative * spec,
        llama_seq_id seq_id,
        common_speculative_knapspec_telemetry & out);

bool common_speculative_knapspec_calibrate(
        common_speculative * spec,
        llama_seq_id seq_id,
        llama_pos start_pos,
        llama_token anchor_token);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

// Acceptance-adaptive drafting gate (SSSD): pure helpers shared by the
// speculative implementation and its unit test.
//
// The gate is EMA-based, not a hard window: a single accepted token no longer
// resets it (the window stays open across accepts), drafting is suspended while
// the smoothed acceptance stays below `suspend_below` after `min_drafted`
// tokens, and it resumes only after `resume_probes` consecutive probes at or
// above `resume_above`. While suspended, `gate_before_draft` skips every draft
// round except the scheduled probes (backoff 32..512), so the draft cost is not
// paid in between - that is how the suspension recovers the cost.
namespace common_speculative_gate {

// Before a draft round: false means skip this round (suspended, waiting for
// the next scheduled probe). A scheduled probe is counted here.
inline bool gate_before_draft(bool & suspended, uint32_t & probe_rounds, uint32_t & probe_backoff, uint64_t & n_probe) {
    if (!suspended) return true;
    if (probe_rounds > 0) { --probe_rounds; return false; }
    probe_rounds  = probe_backoff;
    probe_backoff = probe_backoff >= 256 ? 512 : probe_backoff * 2;
    ++n_probe;
    return true;
}

// After a verify round: updates the EMA and the window, suspends when the EMA
// stays below `suspend_below` with at least `min_drafted` tokens in the window,
// and resumes only after sustained acceptance.
inline void gate_after_accept(bool & suspended, uint32_t & probe_rounds, uint32_t & probe_backoff,
        double & ema_accept, uint32_t & resume_streak, uint32_t & rounds,
        uint64_t & win_drafted, uint64_t & win_accepted, uint64_t & n_suspend,
        uint16_t n_accepted, uint32_t last_drafted,
        double suspend_below = 0.3, double resume_above = 0.5, uint32_t resume_probes = 2) {
    // An unproductive round (nothing drafted) still paid the draft search, so
    // it counts as one minimal round with zero acceptance - n_accepted there is
    // the target's own token, not a draft hit.
    const uint32_t effective = std::max<uint32_t>(last_drafted, 1);
    const double ratio = last_drafted == 0 ? 0.0 : std::min(1.0, double(n_accepted) / double(last_drafted));
    // A longer round is a stronger signal, so it moves the EMA more.
    const double alpha = std::min(0.5, std::max(0.2, double(effective) / 48.0));
    ema_accept = (1.0 - alpha) * ema_accept + alpha * ratio;
    win_drafted += effective;
    win_accepted += n_accepted;
    ++rounds;
    if (suspended) {
        // Resume only on sustained acceptance, not one lucky probe.
        resume_streak = ratio >= resume_above ? resume_streak + 1 : 0;
        if (resume_streak >= resume_probes) {
            suspended = false; probe_backoff = 64; probe_rounds = 0; resume_streak = 0; rounds = 0;
            win_drafted = 0; win_accepted = 0;
        }
        return;
    }
    // Suspend on a low EMA either after enough drafted tokens or after enough
    // unproductive rounds (the case where the drafter finds almost nothing but
    // its search keeps costing).
    if (ema_accept < suspend_below && (win_drafted >= 16 || rounds >= 4)) {
        suspended = true; probe_backoff = 64; probe_rounds = 64; resume_streak = 0; rounds = 0; ++n_suspend;
        return;
    }
    if (ema_accept >= resume_above) {
        // Healthy again: let the old window decay so an old bad stretch does
        // not force a later suspension.
        win_drafted = 0; win_accepted = 0; rounds = 0;
    }
}

// Read path for the server's speculative stats: the per-sequence gate counters.
struct gate_stats {
    uint64_t n_suspend = 0, n_probe = 0, win_drafted = 0, win_accepted = 0;
    uint32_t probe_backoff = 64, probe_rounds = 0, resume_streak = 0, rounds = 0;
    double   ema_accept = 0.5;
    bool     suspended = false;
};

} // namespace common_speculative_gate

// Read the gate counters of one sequence through the speculative interface.
// Implementations without an acceptance-adaptive gate are skipped; returns
// false when none of them provides the counters.
bool common_speculative_get_gate_stats(const common_speculative * spec, llama_seq_id seq_id,
        common_speculative_gate::gate_stats & out);
