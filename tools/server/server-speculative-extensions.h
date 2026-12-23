#pragma once

#include "server-file-clone.h"

#include "nlohmann/json.hpp"
#include "goose-adjacency.h"
#include "fly-accept.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace server_speculative_ext {

// FLy lives in common/ because the sampler consumes it. These aliases keep the
// server-side names stable.
using fly_gate     = fly_accept::gate;
using FlyConfig    = fly_accept::config;
using FlyPosition  = fly_accept::position;
using FlyVerdict   = fly_accept::verdict;
using FlyDecision  = fly_accept::decision;

inline constexpr size_t kMaxNanoSpecVocab = 3000;

// ---------------------------------------------------------------------------
// DSI Exact Token-Presence Bitset Prefilter
// ---------------------------------------------------------------------------
class token_bitset_prefilter {
public:
    token_bitset_prefilter() = default;
    explicit token_bitset_prefilter(uint32_t n_vocab);

    void reset(uint32_t n_vocab);
    void insert(int32_t token);
    void build(const std::vector<int32_t> & tokens, uint32_t n_vocab);

    bool is_valid_token(int32_t token) const noexcept;
    bool may_contain(int32_t token) const noexcept;

    uint32_t n_vocab() const noexcept { return n_vocab_; }
    size_t   word_count() const noexcept { return words_.size(); }
    size_t   set_bit_count() const noexcept { return set_bits_; }

private:
    uint32_t              n_vocab_  = 0;
    size_t                set_bits_ = 0;
    std::vector<uint64_t> words_;
};

// ---------------------------------------------------------------------------
// SSSD (Simply-Scalable Speculative Decoding) Suffix-Array + LCP Engine
// Distinct SA-based structure (never reuses SAM file format).
// ---------------------------------------------------------------------------
enum class CorpusSegmentKind : uint8_t {
    Prompt         = 0,
    SelfOutput     = 1,
    ArchivedCorpus = 2,
};

struct SssdConfig {
    uint32_t min_draft_len           = 1;
    uint32_t max_draft_len           = 16;
    uint32_t min_match_len           = 2;
    uint32_t max_query_len           = 32;
    double   viability_accept_rate   = 0.15;
    double   cost_penalty_scale_ms   = 20.0;
    uint32_t ctx_depth_penalty_start = 4096;
    uint32_t ctx_depth_penalty_span  = 16384;
};

struct SssdDraftResult {
    std::vector<int32_t> tokens;
    uint32_t             matched_len            = 0;
    uint32_t             match_count            = 0;
    uint32_t             best_continuation_freq = 0;
    CorpusSegmentKind    source_kind            = CorpusSegmentKind::Prompt;
    bool                 prefilter_skipped      = false;
};

class sssd_speculator {
public:
    explicit sssd_speculator(SssdConfig cfg = {});

    void build(const std::vector<int32_t> & prompt_tokens,
               const std::vector<int32_t> & self_output_tokens,
               const std::vector<int32_t> & archived_corpus_tokens,
               uint32_t n_vocab = 0);

    uint32_t compute_draft_len(
            double recent_accept_rate,
            double pending_cost_ms,
            uint32_t ctx_depth) const noexcept;

    std::vector<int32_t> draft(const std::vector<int32_t> & query, size_t max_draft) const;

    SssdDraftResult draft_detailed(
            const std::vector<int32_t> & query,
            size_t max_draft,
            bool use_prefilter = true) const;

    nlohmann::json serialize_sa_header_json() const;

    size_t                         corpus_size() const noexcept { return corpus_.size(); }
    size_t                         sa_size() const noexcept { return sa_.size(); }
    uint32_t                       sa_at(size_t i) const noexcept { return sa_[i]; }
    uint32_t                       lcp_at(size_t i) const noexcept { return lcp_[i]; }
    const token_bitset_prefilter & prefilter() const noexcept { return prefilter_; }

private:
    int compare_suffix_to_query(uint32_t sa_pos, const int32_t * q, size_t qlen) const noexcept;

    SssdConfig                     config_;
    uint32_t                       n_vocab_ = 0;
    std::vector<int32_t>           corpus_;
    std::vector<uint32_t>          segment_id_;
    std::vector<CorpusSegmentKind> segment_kind_;
    std::vector<uint32_t>          sa_;
    std::vector<uint32_t>          rank_;
    std::vector<uint32_t>          lcp_;
    token_bitset_prefilter         prefilter_;
};

// ---------------------------------------------------------------------------
// Anisotropic Speculation Tree (Goose) + Crossover Pruning
// ---------------------------------------------------------------------------
enum class DraftSource : uint8_t {
    ExactRetrieval = 0,
    ReplayMemo     = 1,
    SssdSuffix     = 2,
    NeuralNgram    = 3,
};

struct DraftCandidate {
    DraftSource          source = DraftSource::NeuralNgram;
    std::vector<int32_t> tokens;
    std::vector<double>  token_probs;
    double               expected_accept_rate = 0.0;
};

struct SpecTreeNode {
    uint32_t    node_id          = 0;
    int32_t     parent_id        = -1;
    int32_t     token            = 0;
    uint32_t    depth            = 0;
    DraftSource source           = DraftSource::NeuralNgram;
    double      confidence       = 0.0;
    double      cumulative_score = 0.0;
};

struct TreePlannerConfig {
    size_t   max_tree_nodes           = 32;
    uint32_t max_depth                = 12;
    uint32_t max_branch_width         = 4;
    double   verify_cost_per_token_ms = 0.8;
    double   base_step_ms             = 12.0;
    double   min_accept_crossover     = 0.20;
};

struct SpecTreePlan {
    bool                      speculation_enabled       = false;
    std::string               disable_reason;
    double                    best_expected_accept_rate = 0.0;
    double                    crossover_threshold       = 0.0;
    std::vector<SpecTreeNode> nodes;

    nlohmann::json to_json() const;
};

class anisotropic_tree_planner {
public:
    static double source_confidence(DraftSource src) noexcept;

    SpecTreePlan build_tree(
            const std::vector<DraftCandidate> & candidates,
            const TreePlannerConfig & cfg = {}) const;
};

// ---------------------------------------------------------------------------
// WhiFlash Token-Level Cross-Paradigm Routing (arXiv 2606.07710)
//
// WhiFlash routes every drafted token between an autoregressive drafter
// (EAGLE-3 in this fork) and a diffusion parallel drafter (DFlash). The
// controller below is that router: it decides per token from each paradigm's
// confidence, keeps hysteresis so it does not oscillate at near-ties, and
// records the decision counts. The two drafters themselves are the in-tree
// upstream EAGLE-3 and DFlash modes; the controller is what was missing.
// ---------------------------------------------------------------------------
enum class DraftParadigm : uint8_t {
    Autoregressive = 0,
    Diffusion      = 1,
};

struct WhiFlashRouteDecision {
    DraftParadigm chosen = DraftParadigm::Autoregressive;
    double        ar_score = 0.0;
    double        diffusion_score = 0.0;
    bool          switched = false;
    std::string   reason;
};

class whiflash_controller {
public:
    struct Config {
        double switch_margin = 0.05; // hysteresis: only switch on a clear margin
        double ar_bias       = 0.0;  // optional per-paradigm calibration
        double diffusion_bias = 0.0;
    };

    whiflash_controller();
    explicit whiflash_controller(Config cfg);

    // Per-token routing. `ar_confidence` and `diffusion_confidence` are the
    // drafters' own confidence for this token in [0, 1]. A paradigm that is
    // not available is never chosen.
    WhiFlashRouteDecision route(
            double ar_confidence,
            double diffusion_confidence,
            bool   ar_available = true,
            bool   diffusion_available = true);

    void reset() noexcept;

    DraftParadigm last_choice() const noexcept { return last_; }
    size_t ar_tokens() const noexcept { return ar_tokens_; }
    size_t diffusion_tokens() const noexcept { return diffusion_tokens_; }
    size_t switches() const noexcept { return switches_; }

private:
    Config        cfg_;
    DraftParadigm last_ = DraftParadigm::Autoregressive;
    bool          started_ = false;
    size_t        ar_tokens_ = 0;
    size_t        diffusion_tokens_ = 0;
    size_t        switches_ = 0;
};

// ---------------------------------------------------------------------------
// Nexus: Intra-GPU Prefill/Decode Disaggregation (arXiv 2507.06608)
//
// The cost model estimates the prefill and decode latency of an SM allocation
// *without executing anything*, and the scheduler runs the two phases with
// their own policies: shortest-prompt-first for prefill, FCFS for decode.
// The per-SM coefficients are a hardware model supplied by the caller; they
// are not measured by this component.
// ---------------------------------------------------------------------------
struct nexus_request {
    uint64_t id = 0;
    uint32_t prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    int64_t  arrival_seq = 0;
};

struct nexus_cost_model {
    uint32_t total_sms = 96;
    double   prefill_ms_per_token_per_sm = 0.0;
    double   decode_ms_per_token_per_sm  = 0.0;
    double   decode_base_ms             = 0.0;

    double estimate_prefill_ms(uint32_t tokens, uint32_t sm_share) const;
    double estimate_decode_ms(uint32_t tokens, uint32_t sm_share) const;

    // Chooses the prefill SM share that minimizes the maximum of the two phase
    // latencies while keeping decode under `decode_deadline_ms`.
    // Returns {prefill_sms, prefill_ms, decode_ms}.
    struct split {
        uint32_t prefill_sms = 0;
        double   prefill_ms  = 0.0;
        double   decode_ms   = 0.0;
        bool     deadline_met = false;
    };
    split solve_split(uint32_t prefill_tokens, uint32_t decode_tokens, double decode_deadline_ms) const;
};

class nexus_scheduler {
public:
    explicit nexus_scheduler(nexus_cost_model model);

    void enqueue(const nexus_request & request);

    // Prefill policy: shortest prompt first (ties keep arrival order).
    std::vector<uint64_t> next_prefill(size_t max_batch) const;
    // Decode policy: first come, first served.
    std::vector<uint64_t> next_decode(size_t max_batch) const;

    bool mark_prefilled(uint64_t id);
    bool mark_decoded(uint64_t id);

    size_t prefill_queue_size() const noexcept { return prefill_queue_.size(); }
    size_t decode_queue_size() const noexcept { return decode_queue_.size(); }
    const nexus_cost_model & cost_model() const noexcept { return model_; }

private:
    nexus_cost_model model_;
    std::vector<nexus_request> prefill_queue_;
    std::vector<nexus_request> decode_queue_;
    int64_t next_seq_ = 0;
    uint64_t next_id_ = 1;
};


// ---------------------------------------------------------------------------
// KnapSpec: layer-selection knapsack
// ---------------------------------------------------------------------------
struct LayerSpecProfile {
    uint32_t layer_index      = 0;
    double   attn_ms          = 0.0;
    double   mlp_ms           = 0.0;
    double   importance_score = 1.0;
    bool     must_keep        = false;
};

struct KnapSpecResult {
    bool                  within_budget    = true;
    uint32_t              kept_count       = 0;
    double                total_latency_ms = 0.0;
    double                total_importance = 0.0;
    std::vector<bool>     keep_mask;
    std::vector<uint32_t> kept_layers;
};

class knapspec_layer_selector {
public:
    KnapSpecResult select(
            const std::vector<LayerSpecProfile> & layers,
            double latency_budget_ms,
            uint32_t max_kept_layers = UINT32_MAX,
            uint32_t cost_scale_units = 1000) const;
};

// ---------------------------------------------------------------------------
// NanoSpec: bounded active vocabulary
// ---------------------------------------------------------------------------
struct NanoSpecConfig {
    size_t   max_vocab         = kMaxNanoSpecVocab;
    uint32_t n_vocab           = 0;
    size_t   recent_window_cap = 512;
    size_t   top_logit_cap     = 2048;
};

class nanospec_vocab_builder {
public:
    static std::vector<int32_t> build_active_vocab(
            const std::vector<int32_t> & recent_tokens,
            const std::vector<std::pair<int32_t, float>> & top_logits,
            const std::vector<int32_t> & pinned_tokens = {},
            const NanoSpecConfig & cfg = {});

    static std::vector<int32_t> build_active_vocab_from_dense(
            const std::vector<int32_t> & recent_tokens,
            const std::vector<float> & dense_logits,
            const std::vector<int32_t> & pinned_tokens = {},
            const NanoSpecConfig & cfg = {});
};

// ---------------------------------------------------------------------------
// SPORK: speculative tool prefill tracker
// ---------------------------------------------------------------------------
struct SporkCommitResult {
    bool                 committed = false;
    std::vector<int32_t> prefilled_tokens;
    uint64_t             kv_state_id = 0;
    std::string          reason;
};

class spork_tool_prefill_tracker {
public:
    explicit spork_tool_prefill_tracker(size_t max_entries = 64);

    void register_speculation(
            const std::string & call_id,
            const std::string & tool_name,
            const std::string & envelope_bytes,
            const std::string & expected_ack_bytes,
            std::vector<int32_t> prefilled_tokens,
            uint64_t kv_state_id = 0);

    SporkCommitResult try_commit(
            const std::string & call_id,
            const std::string & actual_envelope_bytes,
            const std::string & actual_ack_bytes);

    bool   contains(const std::string & call_id) const;
    size_t size() const noexcept { return entries_.size(); }
    void   clear() noexcept;

private:
    struct Entry {
        std::string          call_id;
        std::string          tool_name;
        std::string          envelope_sha256;
        std::string          expected_ack_sha256;
        std::vector<int32_t> prefilled_tokens;
        uint64_t             kv_state_id = 0;
    };
    std::unordered_map<std::string, Entry> entries_;
    std::vector<std::string> insertion_order_;
    size_t max_entries_ = 64;
};

// ---------------------------------------------------------------------------
// WhiFlash: bounded overlap window
// ---------------------------------------------------------------------------
struct WhiFlashConfig {
    uint32_t min_overlap_tokens    = 2;
    uint32_t max_overlap_tokens    = 16;
    double   cpu_draft_ms_per_token = 0.8;
};

struct WhiFlashWindow {
    uint32_t draft_tokens    = 0;
    uint32_t async_lookahead = 0;
    bool     overlap_enabled = false;
};

WhiFlashWindow compute_whiflash_window(
        double recent_accept_rate,
        double host_queue_slack_ms,
        const WhiFlashConfig & cfg);

// ---------------------------------------------------------------------------
// Loose acceptance (FLy-style single-tier gate)
// ---------------------------------------------------------------------------
struct LooseAcceptConfig {
    bool   enabled         = false;
    double min_prob_ratio  = 0.85;
    double min_target_prob = 0.05;
    double max_prob_gap    = 0.10;
};

struct LooseAcceptDecision {
    bool        accepted        = false;
    bool        loose_gate_used = false;
    double      ratio           = 0.0;
    std::string reason;
};

class loose_accept_filter {
public:
    explicit loose_accept_filter(LooseAcceptConfig cfg = {});

    bool is_enabled() const noexcept { return cfg_.enabled; }

    LooseAcceptDecision evaluate(
            int32_t draft_token,
            int32_t target_best_token,
            double target_prob_for_draft,
            double target_best_prob,
            double draft_prob) const;

private:
    LooseAcceptConfig cfg_;
};

// ---------------------------------------------------------------------------
// Entropy uncertainty probe
// ---------------------------------------------------------------------------
enum class ProbeTokenCategory : uint8_t {
    General    = 0,
    Numeric    = 1,
    FilePath   = 2,
    Identifier = 3,
};

struct EntropyProbeConfig {
    size_t top_k                    = 16;
    double general_threshold_nats   = 3.0;
    double sensitive_threshold_nats = 1.25;
};

struct EntropyProbeResult {
    double      entropy_nats           = 0.0;
    double      entropy_bits           = 0.0;
    double      top1_prob              = 0.0;
    bool        sensitive_token        = false;
    bool        trigger_rollback       = false;
    bool        trigger_archive_search = false;
    std::string reason;
};

class entropy_uncertainty_probe {
public:
    static EntropyProbeResult evaluate(
            const std::vector<float> & logits,
            ProbeTokenCategory category,
            const EntropyProbeConfig & cfg = {});
};

// ---------------------------------------------------------------------------
// Nexus speculation coordinator (draft planner)
// ---------------------------------------------------------------------------
struct NexusPlanSummary {
    uint32_t       recommended_draft_len = 0;
    WhiFlashWindow whiflash;
    SpecTreePlan   tree;
    bool           loose_accept_enabled = false;
    nlohmann::json to_json() const;
};

class nexus_spec_coordinator {
public:
    explicit nexus_spec_coordinator(
            SssdConfig sssd_cfg = {},
            TreePlannerConfig tree_cfg = {},
            WhiFlashConfig whiflash_cfg = {},
            LooseAcceptConfig loose_cfg = {});

    void index_corpus(
            const std::vector<int32_t> & prompt_tokens,
            const std::vector<int32_t> & self_output_tokens,
            const std::vector<int32_t> & archived_tokens,
            uint32_t n_vocab = 0);

    NexusPlanSummary plan_step(
            const std::vector<int32_t> & query,
            double recent_accept_rate,
            double pending_cost_ms,
            uint32_t ctx_depth,
            double host_queue_slack_ms,
            const std::vector<DraftCandidate> & extra_candidates = {}) const;

private:
    SssdConfig               sssd_cfg_;
    TreePlannerConfig        tree_cfg_;
    WhiFlashConfig           whiflash_cfg_;
    sssd_speculator          sssd_;
    anisotropic_tree_planner tree_planner_;
    loose_accept_filter      loose_filter_;
};

// ---------------------------------------------------------------------------
// Radix prefix index
// ---------------------------------------------------------------------------
struct PrefixLookupResult {
    size_t               matched_tokens    = 0;
    size_t               matched_chunks    = 0;
    uint64_t             node_id           = 0;
    std::string          matched_chat_id;
    std::string          matched_branch_id;
    std::vector<int32_t> delta_suffix;
};

// Identity-only view of a registered branch, for the runtime status op.
struct PrefixBranchSummary {
    std::string chat_id;
    std::string branch_id;
    std::string scope;
    size_t      tokens    = 0;
    int64_t     last_used = 0;
};

// Chunked token-prefix radix tree. Every KV/prompt snapshot registers its
// full token sequence under its chat/branch identity and scope (model plus
// steering generation), so a lookup can find the longest shared prefix across
// any chat or branch, not just the linear prior branch. Nodes are reference
// counted by the branch paths that pass through them and evicted least
// recently used, so the index is bounded. Only branch records are persisted;
// the tree is rebuilt on load.
class RadixPrefixIndex {
public:
    RadixPrefixIndex();

    static constexpr size_t default_chunk_size    = 16;
    static constexpr size_t default_max_branches  = 32;
    static constexpr size_t default_max_nodes     = 131072;
    static constexpr size_t max_branch_tokens     = 262144;

    static std::string hash_token_chunk(const int32_t * data, size_t count);
    static std::string make_branch_key(const std::string & chat_id, const std::string & branch_id);

    uint64_t register_branch(
            const std::string & chat_id,
            const std::string & branch_id,
            const std::vector<int32_t> & tokens,
            size_t chunk_size = default_chunk_size,
            const std::string & scope = std::string());

    PrefixLookupResult longest_shared_prefix(
            const std::vector<int32_t> & tokens,
            size_t chunk_size = default_chunk_size,
            const std::string & scope = std::string());

    bool evict_branch(const std::string & chat_id, const std::string & branch_id);
    size_t evict_lru(size_t max_branches = default_max_branches,
            size_t max_nodes = default_max_nodes);

    // Branch records only; the tree is rebuilt on load. The payload carries a
    // schema version and a SHA-256 over the records, and load rejects a
    // mismatch instead of silently dropping data.
    std::string serialize(std::string * error = nullptr) const;
    bool deserialize(const std::string & payload, std::string * error = nullptr);
    bool save(const std::string & path, std::string * error = nullptr) const;
    bool load(const std::string & path, std::string * error = nullptr);

    size_t node_count() const;
    size_t branch_count() const;
    std::vector<PrefixBranchSummary> branch_snapshot() const;

private:
    struct Node {
        uint64_t node_id       = 0;
        uint64_t parent_id     = 0;
        std::string chunk_sha256;
        std::string scope;
        std::vector<int32_t> chunk_tokens;
        std::string owner_chat_id;
        std::string owner_branch_id;
        size_t refs            = 0;
        std::map<std::string, uint64_t> children;
    };
    struct BranchRecord {
        std::string chat_id;
        std::string branch_id;
        std::string scope;
        uint64_t head_node = 0;
        int64_t last_used  = 0;
        size_t chunk_size  = default_chunk_size;
        std::vector<int32_t> tokens;
    };

    static std::string child_key(const std::string & scope, const std::string & chunk_sha256);
    void decay_path(const BranchRecord & record);
    void erase_subtree(uint64_t node_id);

    mutable std::recursive_mutex mu_;
    std::map<uint64_t, Node> nodes_;
    std::map<std::string, BranchRecord> branches_;
    uint64_t next_node_id_ = 1;
    int64_t clock_ = 0;
};

// ---------------------------------------------------------------------------
// Cold-tier compression
// ---------------------------------------------------------------------------
struct ColdTierStats {
    uint64_t    uncompressed_bytes = 0;
    uint64_t    compressed_bytes   = 0;
    std::string sha256_hex;
};

class ColdTierCompressor {
public:
    static bool compress(
            const std::vector<uint8_t> & input,
            std::vector<uint8_t> & out_blob,
            ColdTierStats * stats = nullptr,
            int level = 6);

    static bool decompress(
            const std::vector<uint8_t> & blob,
            std::vector<uint8_t> & out_data,
            std::string & error);
};

// ---------------------------------------------------------------------------
// Logit fingerprint parity
// ---------------------------------------------------------------------------
struct QuantizedLogitEntry {
    int32_t token_id = 0;
    float   logit    = 0.0f;
    int32_t bin      = 0;
};

struct LogitFingerprint {
    uint64_t probe_position = 0;
    uint32_t top_k          = 0;
    float    bin_width      = 1e-3f;
    std::vector<QuantizedLogitEntry> top_entries;
    std::string sha256_hex;
};

struct ParityResult {
    bool        passed           = false;
    bool        exact_hash_match = false;
    float       max_abs_diff     = 0.0f;
    std::string reason;
};

class LogitFingerprintVerifier {
public:
    static LogitFingerprint compute_fingerprint(
            uint64_t probe_position,
            const std::vector<float> & logits,
            uint32_t top_k = 16,
            float bin_width = 1e-3f);

    static LogitFingerprint compute_fingerprint_topk(
            uint64_t probe_position,
            std::vector<std::pair<int32_t, float>> top_k_logits,
            uint32_t top_k = 16,
            float bin_width = 1e-3f);

    static ParityResult verify_parity(
            const LogitFingerprint & expected,
            const LogitFingerprint & actual,
            float max_abs_diff_tol = 1e-3f);
};

// ---------------------------------------------------------------------------
// Bit-rot scrubbing
// ---------------------------------------------------------------------------
struct ChunkExpectation {
    uint64_t    chunk_index  = 0;
    uint64_t    offset_bytes = 0;
    uint64_t    length_bytes = 0;
    std::string expected_sha256_hex;
};

struct ScrubResult {
    bool        passed      = false;
    uint64_t    bytes_verified = 0;
    std::string actual_sha256_hex;
    std::vector<uint64_t> corrupted_chunk_indices;
    std::string reason;
};

class BitRotScrubber {
public:
    // Reads a chunk at (offset, length) into `out`; returns false on failure
    // and sets `error`.
    using ChunkReadFn = std::function<bool(uint64_t offset, uint64_t length,
            std::vector<uint8_t> & out, std::string & error)>;

    static ScrubResult scrub_memory_slice(
            const void * data,
            size_t len,
            const std::string & expected_sha256_hex);

    static ScrubResult verify_manifest_chunks(
            const std::vector<ChunkExpectation> & chunks,
            const ChunkReadFn & reader);
};

// ---------------------------------------------------------------------------
// Advisory planning
// ---------------------------------------------------------------------------
struct AdvisoryInput {
    std::string hardware_fingerprint;
    uint64_t    total_ram_bytes   = 0;
    uint64_t    avail_ram_bytes   = 0;
    uint64_t    vram_budget_bytes = 0;
    uint64_t    model_size_bytes  = 0;
    uint32_t    target_ctx_tokens = 0;
    uint32_t    cpu_threads       = 8;
    double      ssd_seq_read_mbps = 0.0;
    bool        game_mode_risk    = false;
};

struct AdvisoryRecommendation {
    std::string hardware_fingerprint;
    std::string recommended_preset;
    uint32_t    recommended_concurrency = 1;
    uint32_t    recommended_draft_len   = 0;
    std::string kv_quant_hint;
    bool        ssd_offload_recommended = false;
    bool        non_mutating            = true;
    std::string rationale;
    nlohmann::json to_json() const;
};

class AdvisoryPlanner {
public:
    static AdvisoryRecommendation recommend(const AdvisoryInput & input);
};

// ---------------------------------------------------------------------------
// Grammar fast-forward
// ---------------------------------------------------------------------------
struct FastForwardResult {
    bool        can_advance = false;
    std::string literal_suffix;
    std::string reason;
};

class GrammarFastForward {
public:
    static FastForwardResult compute(
            const std::string & current_output,
            const std::string & tool_name = "",
            const std::string & required_prefix = "");
};

// ---------------------------------------------------------------------------
// Jacobi n-gram lookahead buffer
// ---------------------------------------------------------------------------
class JacobiLookaheadBuffer {
public:
    explicit JacobiLookaheadBuffer(size_t max_ngrams = 4096, size_t ngram_len = 5);

    void observe_trajectory(const std::vector<int32_t> & tokens);
    std::vector<int32_t> match_draft(const std::vector<int32_t> & context_suffix, size_t max_draft = 8) const;
    size_t size() const noexcept { return ngrams_.size(); }
    void clear() noexcept;

private:
    size_t max_ngrams_ = 4096;
    size_t ngram_len_  = 5;
    std::map<std::vector<int32_t>, std::vector<int32_t>> ngrams_;
};

// ---------------------------------------------------------------------------
// Top-H entropy selection
// ---------------------------------------------------------------------------
struct EsampTopHResult {
    float                effective_temp = 1.0f;
    double               entropy_nats   = 0.0;
    std::vector<int32_t> kept_token_ids;
    std::vector<double>  kept_probs;
};

class EsampTopHSelector {
public:
    static EsampTopHResult select(
            const std::vector<float> & logits,
            float base_temp = 0.7f,
            double entropy_target = 1.6,
            size_t max_k = 64);
};

// ---------------------------------------------------------------------------
// Thinking budget
// ---------------------------------------------------------------------------
struct ThinkingBudgetPlan {
    std::string effort = "medium";
    int32_t     budget_tokens = 2048;
    float       recommended_temp = 0.6f;
    bool        allow_thinking = true;
    nlohmann::json to_json() const;
};

class ThinkingBudgetDial {
public:
    static ThinkingBudgetPlan resolve(
            const std::string & effort,
            int32_t explicit_budget_tokens = -1,
            int32_t max_predict = 8192);
};

// ---------------------------------------------------------------------------
// Decision memo cache
// ---------------------------------------------------------------------------
struct DecisionMemoEntry {
    std::string          state_sha256;
    std::string          decision_label;
    std::vector<int32_t> verified_tokens;
    double               confidence = 0.0;
};

class DecisionMemoCache {
public:
    explicit DecisionMemoCache(size_t max_entries = 256);

    void store(DecisionMemoEntry entry);
    bool lookup(const std::string & state_sha256, DecisionMemoEntry & out) const;
    size_t size() const noexcept { return entries_.size(); }

private:
    size_t max_entries_ = 256;
    std::vector<std::string> order_;
    std::unordered_map<std::string, DecisionMemoEntry> entries_;
};

// ---------------------------------------------------------------------------
// Best-of-N candidate selection
// ---------------------------------------------------------------------------
struct SubAgentCandidate {
    uint32_t    slot_index = 0;
    std::string text;
    double      mean_logprob = -1e9;
    bool        verifier_passed = false;
    uint32_t    formal_violations = 0;
};

struct BestOfNOutcome {
    uint32_t selected_slot = 0;
    double   selected_score = -1e9;
    std::string reason;
    nlohmann::json to_json() const;
};

class BestOfNSelector {
public:
    static BestOfNOutcome select(const std::vector<SubAgentCandidate> & candidates);
};

} // namespace server_speculative_ext
