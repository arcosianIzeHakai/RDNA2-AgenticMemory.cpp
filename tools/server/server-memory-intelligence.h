#pragma once

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace server_memory_intel {

// Scope tuple isolating memory rows per profile, conversation, and branch.
struct memory_scope {
    std::string profile_id;
    std::string conversation_id;
    std::string branch_id;

    bool operator==(const memory_scope & other) const noexcept {
        return profile_id == other.profile_id &&
               conversation_id == other.conversation_id &&
               branch_id == other.branch_id;
    }
};

// Three-tier mutable core memory block (strictly tail-only when rendered).
struct core_memory_block {
    memory_scope scope;
    std::map<std::string, std::string> sections;
    size_t max_tokens = 4096;
    size_t max_bytes  = 16384;
    size_t used_tokens = 0;
    size_t used_bytes  = 0;
    int64_t updated_at = 0;
    std::string sha256;
};

// Immutable before/after snapshots for successful core_memory_replace calls.
struct core_memory_revision {
    int64_t revision_id = 0;
    memory_scope scope;
    int64_t updated_at = 0;
    std::map<std::string, std::string> before_sections;
    std::map<std::string, std::string> after_sections;
    std::string before_sha256;
    std::string after_sha256;
    std::string sha256;
};

enum class fact_kind : uint8_t {
    fact       = 0,
    decision   = 1,
    constraint = 2,
    open_item  = 3,
    trauma     = 4
};

std::string to_string(fact_kind kind);
bool parse_fact_kind(const std::string & text, fact_kind & out);

// Authority of a fact's origin. Lower rank is more authoritative: a derived
// summary can never close a tool observation, and assistant prose can never
// close a statement the user or a tool actually made.
enum class fact_provenance : uint8_t {
    tool_observed      = 0,
    user_asserted      = 1,
    assistant_inferred = 2,
    derived_summary    = 3
};

std::string to_string(fact_provenance provenance);
bool parse_fact_provenance(const std::string & text, fact_provenance & out);
int provenance_rank(fact_provenance provenance);

// One archived source message made available to grounded extraction. byte_base
// is the offset of text within the archived source payload, so a candidate's
// byte range can be resolved exactly against the archive record.
struct source_record {
    std::string source_id;
    std::string role;      // user, tool, assistant, system
    std::string text;
    size_t byte_base = 0;
};

// Exact provenance link from a stored fact to the source bytes it came from.
struct fact_source {
    int64_t fact_id = 0;
    memory_scope scope;
    std::string source_id;
    std::string source_kind;
    size_t byte_start = 0;
    size_t byte_end = 0;
    std::string quote_sha256;
    std::string sha256;
};

// Two-phase Mem0 / Graphiti temporal fact record.
struct memory_fact {
    int64_t id = 0;
    memory_scope scope;
    fact_kind kind = fact_kind::fact;
    std::string subject;
    std::string predicate;
    std::string object_value;
    double confidence = 1.0;
    std::string source_id;
    int64_t learned_at = 0;     // transaction time: when this runtime recorded the fact
    int64_t valid_from = 0;
    int64_t valid_to = 0;       // 0 means currently open/valid
    int64_t superseded_by = 0;  // 0 if not superseded
    bool is_trauma = false;
    double salience = 1.0;
    int64_t access_count = 0;
    int64_t last_accessed_at = 0;
    bool active_projection = true;
    fact_provenance provenance = fact_provenance::assistant_inferred;
    std::string caveat;        // conditions attached to the assertion, never dropped
    double quality = 0.0;      // promotion/quiz quality estimate
    std::string conflict_reason; // non-empty when held inactive against a stronger fact
    std::string sha256;
};

struct extracted_fact_candidate {
    fact_kind kind = fact_kind::fact;
    std::string subject;
    std::string predicate;
    std::string object_value;
    double confidence = 0.8;
    bool is_trauma = false;
    // Grounding. source_id is empty for the legacy ungrounded helper.
    std::string source_id;
    std::string source_kind;
    size_t byte_start = 0;
    size_t byte_end = 0;
    std::string quote;
    std::string caveat;
    fact_provenance provenance = fact_provenance::assistant_inferred;
};

// Renders retrieved facts for the volatile prompt tail. Caveats are always
// included with the assertion they qualify.
std::string render_fact_block(const std::vector<memory_fact> & facts);

enum class zoom_level : int {
    raw             = 0,
    turn_gist       = 1,
    segment_summary = 2,
    working_state   = 3
};

struct zoom_node {
    int64_t id = 0;
    memory_scope scope;
    zoom_level level = zoom_level::raw;
    int64_t parent_node_id = 0;
    std::string source_id;
    std::string title;
    std::string content;
    int64_t created_at = 0;
    double salience = 1.0;
    int64_t access_count = 0;
    bool active_projection = true;
    std::string sha256;
};

struct context_candidate {
    std::string id;
    std::string role; // e.g., "constraint", "system_plan", "trauma", "fact", "episodic"
    std::string content;
    size_t tokens = 0;
    double value = 0.0;
    int priority = 0;
    bool pinned = false;
};

struct knapsack_result {
    std::vector<context_candidate> selected;
    // Required blocks which could not fit remain in durable storage. A caller
    // can report the incomplete projection instead of treating it as complete.
    std::vector<std::string> omitted_pinned;
    size_t total_tokens = 0;
    double total_value  = 0.0;
};

struct meta_plan_task {
    std::string task_id;
    memory_scope scope;
    std::string title;
    std::string status = "pending"; // pending, in_progress, completed, blocked
    std::vector<std::string> dependencies;
    int priority = 0;
    int64_t updated_at = 0;
    std::string sha256;
};

struct dream_consolidation_report {
    int64_t consolidated_hits = 0;
    int64_t promoted_patterns = 0;
    int64_t promoted_traumas  = 0;
    std::string core_snapshot_digest;
    std::vector<std::string> extracted_patterns;
};

// 1185 - consolidation handoff plan. Produced from the recorded promotion
// decisions (policy outcome) plus the still-open episodic buffer. When the
// plan is warranted the grounded dataset and a handoff manifest are written;
// training itself is external and never runs here.
struct consolidation_plan {
    bool        warranted = false;
    size_t      promoted_patterns = 0;
    size_t      episodic_open = 0;
    double      mean_quality = 0.0;
    std::string reason;
    std::string dataset_path;
    std::string manifest_path;
    std::string handoff_state; // awaiting_trainer | not_warranted
    std::vector<std::string> patterns;
};

// 1186 - D-Mem query features. Every dimension is 0..1 and comes from the
// caller's observation (never invented by the gate).
struct dm_query_features {
    double novelty = 0.0;          // 1 = nothing similar is stored
    double ambiguity = 0.0;        // competing candidates disagree
    double stakes = 0.0;           // caller-declared risk of a wrong answer
    double conflict = 0.0;         // active assertions contradict each other
    double context_pressure = 0.0; // budget is tight for a long answer
};

struct dm_gate_decision {
    bool        deliberate = false;
    double      score = 0.0;
    std::string reason;
    nlohmann::json dimensions = nlohmann::json::object();
};

// The multi-dimensional quality gate. `fast_candidates` and
// `fast_confidence` describe what the cheap path actually produced: an empty
// or low-confidence fast answer escalates even when the features are calm.
dm_gate_decision dmem_gate(const dm_query_features & features,
        size_t fast_candidates, double fast_confidence);

// 1186 - the dual-process consumer. The fast path is a lightweight vector
// recall; deliberation is the high-fidelity fallback. The gate decides which
// runs, and a failed deliberation is reported as degraded instead of being
// disguised as a confident fast answer.
class dual_process_memory {
public:
    using fast_fn = std::function<std::vector<std::string>(const std::string & query)>;
    using deliberate_fn = std::function<std::string(
            const std::string & query, const std::vector<std::string> & fast_hits)>;

    void set_fast(fast_fn fn);
    void set_deliberate(deliberate_fn fn);

    struct answer {
        std::string path;            // "fast" | "deliberate"
        std::string text;
        bool        degraded = false;
        std::string error;
        std::vector<std::string> fast_hits;
        dm_gate_decision gate;
    };
    answer query(const std::string & q, const dm_query_features & features = {});

    nlohmann::json status() const;

private:
    fast_fn fast_;
    deliberate_fn deliberate_;
    mutable std::mutex mu_;
    uint64_t fast_calls_ = 0;
    uint64_t deliberate_calls_ = 0;
    uint64_t degraded_calls_ = 0;
};

struct self_quiz_request {
    memory_fact fact;
    std::string question;
};

struct self_quiz_answer {
    bool available = false;
    std::string failure_reason;
    std::string answer;
    std::string caveat;
    std::string source_id;
    std::string evidence;
    std::string evidence_sha256;
    std::string source_sha256;
    // Trusted host archive verification, never attested by hashes alone.
    bool evidence_verified = false;
    bool allow_semantic = false;
};

struct self_quiz_outcome {
    int64_t fact_id = 0;
    std::string fact_sha256, source_id, evidence_sha256, source_sha256;
    std::string state, reason;
    double score = 0.0;
    bool verified_evidence = false;
    bool quality_updated = false;
};

struct self_quiz_report {
    size_t items = 0;
    size_t asked = 0;
    size_t correct = 0;
    size_t failed = 0;
    double pass_rate = 0.0;
    size_t attempted = 0, unavailable = 0, stale = 0, corrupt = 0;
    size_t unverified = 0, quality_updates = 0;
    std::vector<self_quiz_outcome> outcomes;
};

struct experience_record {
    std::string pattern_key;
    std::string detail;
    bool is_trauma = false;
    double score = 0.0;
    int64_t created_at = 0;
};

struct standing_order {
    int64_t id = 0;
    memory_scope scope;
    std::string raw_text;
    std::string rule_type;   // "forbid_tool", "forbid_regex", "forbid_substring", "require_confirmation"
    std::string target_tool; // "*" or specific tool name
    std::string pattern;
    bool case_sensitive = false;
    std::string sha256;
};

// Deterministic ~4-chars-per-token estimator (matches 4096 tokens / ~16 KiB).
size_t estimate_tokens(const std::string & text) noexcept;

// Phase-1 heuristic fact extraction helper (Mem0 two-phase pipeline).
std::vector<extracted_fact_candidate> extract_fact_candidates(const std::string & text);

// Grounded extraction. Every candidate carries the exact archived source id
// and the byte range of the text it was read from, plus the provenance class
// implied by the source role. Assistant prose is never promoted to verified
// truth: its candidates are assistant_inferred.
std::vector<extracted_fact_candidate> extract_fact_candidates_grounded(
        const std::vector<source_record> & records);

// Optional model-assisted second phase. A candidate proposed by the model is
// accepted only when its quote occurs verbatim in the source record; the byte
// range is then resolved by exact match, so the model cannot invent
// provenance. generate may be empty (returns the deterministic result).
std::vector<extracted_fact_candidate> extract_fact_candidates_model_assisted(
        const std::vector<source_record> & records,
        const std::function<std::string(const std::string & prompt, size_t max_tokens)> & generate,
        size_t max_candidates_per_record = 8);

// Exact 0/1 Knapsack value/token selector under hard token budget.
knapsack_result pack_context_knapsack(
        const std::vector<context_candidate> & candidates,
        size_t token_budget);

// RAMPART attention-cliff scheduler: places critical plans/constraints at primacy/recency edges.
std::vector<context_candidate> order_rampart_blocks(
        const std::vector<context_candidate> & selected);

// Verifies an exported markdown mirror directory against its merkle_chain.json.
bool verify_markdown_mirror(const std::string & out_dir, std::string * error = nullptr);

// Canonical OpenAI-compatible JSON schemas for client-agnostic extended memory tools.
nlohmann::json get_required_memory_tool_schemas();
nlohmann::json get_extended_tool_schemas();

// Thread-safe SQLite-backed Phase 7A memory intelligence store.
class memory_intelligence_store {
public:
    memory_intelligence_store();
    ~memory_intelligence_store();

    memory_intelligence_store(const memory_intelligence_store &) = delete;
    memory_intelligence_store & operator=(const memory_intelligence_store &) = delete;

    bool open(const std::string & db_path, std::string * error = nullptr);
    void close();
    bool is_open() const noexcept;

    // Verifies tamper SHA-256 hashes for all records in scope.
    bool verify_integrity(const memory_scope & scope, std::string * error = nullptr) const;

    // Three-Tier Core Memory (tail-only rendering).
    bool set_core_memory_limits(
            const memory_scope & scope,
            size_t max_tokens,
            size_t max_bytes,
            std::string * error = nullptr);

    bool core_memory_append(
            const memory_scope & scope,
            const std::string & section,
            const std::string & text,
            std::string & error);

    bool core_memory_replace(
            const memory_scope & scope,
            const std::string & old_text,
            const std::string & new_text,
            std::string & error);

    core_memory_block get_core_memory(
            const memory_scope & scope,
            std::string * error = nullptr) const;

    std::vector<core_memory_revision> get_core_memory_revisions(
            const memory_scope & scope,
            std::string * error = nullptr) const;

    bool core_memory_get_as_of(
            const memory_scope & scope,
            int64_t as_of_revision,
            core_memory_revision & out,
            std::string * error = nullptr) const;

    // Strictly tail-only rendering; never inspects or alters frozen prefix.
    std::string render_tail_block(const memory_scope & scope) const;

    // Two-Phase Fact Extraction & Consolidation (Mem0) + Temporal Graphiti queries.
    int64_t upsert_fact(
            const memory_scope & scope,
            fact_kind kind,
            const std::string & subject,
            const std::string & predicate,
            const std::string & object_value,
            double confidence,
            const std::string & source_id,
            int64_t now_unix,
            bool is_trauma = false,
            std::string * error = nullptr);

    // Bitemporal variant for imported or retrospectively learned facts. The
    // archive_get_as_of query uses valid_from/valid_to; learned_at records the
    // independent system-time at which the runtime accepted the assertion.
    int64_t upsert_fact_bitemporal(
            const memory_scope & scope,
            fact_kind kind,
            const std::string & subject,
            const std::string & predicate,
            const std::string & object_value,
            double confidence,
            const std::string & source_id,
            int64_t valid_from_unix,
            int64_t learned_at_unix,
            bool is_trauma = false,
            std::string * error = nullptr);

    // Grounded two-phase consolidation. Stores the candidate with its exact
    // source link (source_id + byte range), resolves semantic duplicates and
    // conflicts under the provenance priority order, and preserves the
    // bitemporal history of every superseded row. embed may be empty, in which
    // case normalized-token similarity is used instead of embeddings.
    int64_t record_grounded_fact(
            const memory_scope & scope,
            const extracted_fact_candidate & candidate,
            int64_t now_unix,
            const std::function<std::vector<float>(const std::string &)> & embed = {},
            std::string * error = nullptr);

    // Metadata-aware temporal write used by grounded consolidation and
    // dreaming. hold_inactive records a conflicting lower-authority fact
    // without closing the authoritative row.
    int64_t upsert_fact_with_metadata(
            const memory_scope & scope,
            fact_kind kind,
            const std::string & subject,
            const std::string & predicate,
            const std::string & object_value,
            double confidence,
            const std::string & source_id,
            int64_t valid_from_unix,
            int64_t learned_at_unix,
            bool is_trauma,
            fact_provenance provenance,
            const std::string & caveat,
            double quality,
            const std::string & conflict_reason,
            bool hold_inactive,
            std::string * error = nullptr);

    std::vector<fact_source> get_fact_sources(
            const memory_scope & scope,
            int64_t fact_id,
            std::string * error = nullptr) const;

    // Automatic retrieval for the volatile prompt tail. Ranks by provenance
    // authority, confidence, salience/recency and query relevance; keeps
    // caveats attached and never returns a derived note when its original is
    // also selected. Updates access salience for returned rows.
    std::vector<memory_fact> retrieve_facts(
            const memory_scope & scope,
            const std::string & query,
            size_t token_budget,
            int64_t now_unix,
            const std::function<std::vector<float>(const std::string &)> & embed = {},
            std::string * error = nullptr);

    std::vector<memory_fact> archive_get_as_of(
            const memory_scope & scope,
            int64_t as_of_unix,
            const std::string & subject_filter = "",
            size_t limit = 100,
            std::string * error = nullptr) const;

    std::vector<memory_fact> get_fact_history(
            const memory_scope & scope,
            const std::string & subject,
            const std::string & predicate,
            std::string * error = nullptr) const;

    // Collapses normalized duplicate active facts in scope and returns rows closed.
    size_t deduplicate_facts(
            const memory_scope & scope,
            std::string * error = nullptr);

    // Zoomable Memory Tree (levels 0=raw, 1=turn_gist, 2=segment_summary, 3=working_state).
    int64_t add_zoom_node(
            const memory_scope & scope,
            zoom_level level,
            int64_t parent_node_id,
            const std::string & source_id,
            const std::string & title,
            const std::string & content,
            int64_t created_at,
            std::string * error = nullptr);

    std::vector<zoom_node> zoom_in(
            const memory_scope & scope,
            int64_t node_id,
            std::string * error = nullptr) const;

    std::vector<zoom_node> zoom_out(
            const memory_scope & scope,
            int64_t node_id,
            std::string * error = nullptr) const;

    // 1161 - one archived record the automatic hierarchy is built from.
    struct zoom_source_record {
        std::string source_id;
        std::string text;
        int64_t created_at = 0;
        double salience = 1.0;
        bool is_trauma = false;
    };

    // 1161 - automatic semantic hierarchy: turns records into raw nodes,
    // record gists, token-bounded segment summaries and one working-state
    // root. Existing access counts are carried across a rebuild by
    // (level, source_id), so navigation history survives re-materialization.
    // Returns the working-state root id (0 on error or no records).
    int64_t build_zoom_hierarchy(
            const memory_scope & scope,
            const std::vector<zoom_source_record> & records,
            size_t segment_tokens,
            int64_t now_unix,
            std::string * error = nullptr);

    // 1161 - rebuilds the hierarchy from the store itself: active facts and
    // recent episodic hits. This is the automatic maintenance entry point
    // (idle dreaming) and the lazy materialization used by retrieval.
    int64_t refresh_zoom_hierarchy(
            const memory_scope & scope,
            size_t segment_tokens,
            int64_t now_unix,
            std::string * error = nullptr);

    // 1161 - active query navigation: scores every level against the query,
    // then admits nodes coarse-to-fine while the token budget allows, so a
    // small budget yields a segment summary and a large one the raw record.
    // A node is only admitted after its parent, and returned nodes gain
    // access salience.
    std::vector<zoom_node> zoom_query(
            const memory_scope & scope,
            const std::string & query,
            size_t token_budget,
            int64_t now_unix,
            std::string * error = nullptr);

    // Promotes retrieved fact salience and demotes stale non-trauma items out of active projection.
    bool record_usage_salience(
            const memory_scope & scope,
            int64_t fact_id,
            bool retrieved,
            int64_t now_unix,
            int64_t stale_cutoff_seconds = 604800,
            double demote_threshold = 0.25,
            std::string * error = nullptr);

    // Forks active state (core memory, facts valid at as_of_unix, zoom nodes, orders, plans) to new branch.
    bool fork_timeline(
            const memory_scope & src_scope,
            const std::string & new_branch_id,
            int64_t as_of_unix,
            std::string * error = nullptr);

    // Dreaming Consolidator & UniMem Pattern Tracker & MetaPlan (TodoWrite) CRUD.
    bool record_episodic_hit(
            const memory_scope & scope,
            const std::string & pattern_key,
            const std::string & detail,
            int64_t now_unix,
            bool is_trauma = false,
            std::string * error = nullptr);

    dream_consolidation_report run_idle_dreaming(
            const memory_scope & scope,
            int64_t now_unix,
            int min_pattern_hits = 3,
            std::string * error = nullptr,
            const std::function<std::vector<float>(const std::string &)> & embed = {},
            const std::function<std::string(const std::string &, size_t)> & generate = {});

    // Legacy exact-match diagnostics only. Unverified answers never change
    // quality; caveated facts require the verified route below.
    self_quiz_report run_self_quiz(
            const memory_scope & scope,
            int64_t now_unix,
            size_t max_items,
            const std::function<std::string(const std::string & question)> & answer = {},
            const std::function<std::vector<float>(const std::string &)> & embed = {},
            std::string * error = nullptr);

    // Evidence-aware quiz callbacks run without the store mutex held.
    self_quiz_report run_self_quiz_verified(
            const memory_scope & scope, int64_t now_unix, size_t max_items,
            const std::function<self_quiz_answer(const self_quiz_request &)> & answer = {},
            const std::function<std::vector<float>(const std::string &)> & embed = {},
            std::string * error = nullptr);

    // Experience retrieval for a new task: semantically nearest episodic hits
    // and promoted patterns, with trauma boosted.
    std::vector<experience_record> retrieve_experience(
            const memory_scope & scope,
            const std::string & task,
            size_t max_items,
            const std::function<std::vector<float>(const std::string &)> & embed = {},
            std::string * error = nullptr) const;

    // Episodic-to-adapter consolidation: exports promoted, source-grounded
    // facts as chat-format training examples plus a hash manifest. Training
    // itself runs in the external Unsloth environment.
    size_t export_adapter_dataset(
            const memory_scope & scope,
            const std::string & out_path,
            int64_t now_unix,
            std::string * error = nullptr) const;

    // 1185 - the consolidation handoff. Reads the recorded promotion policy
    // decisions and the open episodic buffer; when the promoted patterns are
    // reliable enough it exports the dataset and writes a handoff manifest
    // with state "awaiting_trainer". It never trains weights.
    consolidation_plan plan_consolidation(
            const memory_scope & scope,
            const std::string & out_dir,
            int64_t now_unix,
            size_t min_promoted = 1,
            double min_mean_quality = 0.60,
            std::string * error = nullptr) const;

    // Records an adapter produced by the external trainer: the file must
    // exist, its SHA-256 is stored, and it becomes the active parametric
    // memory for the scope (older adapters stay listed but inactive).
    int64_t register_trained_adapter(
            const memory_scope & scope,
            const std::string & adapter_name,
            const std::string & adapter_path,
            const std::string & dataset_sha256,
            int64_t now_unix,
            std::string * error = nullptr);

    std::vector<nlohmann::json> list_parametric_adapters(
            const memory_scope & scope,
            std::string * error = nullptr) const;

    bool upsert_meta_plan_task(
            const meta_plan_task & task,
            std::string * error = nullptr);

    std::vector<meta_plan_task> get_meta_plan_tasks(
            const memory_scope & scope,
            std::string * error = nullptr) const;

    bool delete_meta_plan_task(
            const memory_scope & scope,
            const std::string & task_id,
            std::string * error = nullptr);

    // Markdown Merkle Mirror export.
    bool export_markdown_mirror(
            const memory_scope & scope,
            const std::string & out_dir,
            std::string * error = nullptr,
            const std::function<bool()> & cancelled = {}) const;

    // Secret Vault (DPAPI protected on Windows) & Taint Tracker.
    std::string vault_redact_secrets(
            const memory_scope & scope,
            const std::string & text,
            std::vector<std::string> & handles_out,
            std::string * error = nullptr);

    bool vault_resolve_secret(
            const memory_scope & scope,
            const std::string & handle,
            std::string & secret_out,
            std::string * error = nullptr) const;

    bool mark_taint(
            const memory_scope & scope,
            const std::string & source_id,
            const std::string & taint_label,
            const std::string & origin,
            std::string * error = nullptr);

    bool confirm_tainted_source(
            const memory_scope & scope,
            const std::string & source_id,
            std::string * error = nullptr);

    bool is_tainted_flow(
            const memory_scope & scope,
            const std::vector<std::string> & input_source_ids,
            const std::string & action_name,
            bool action_is_sensitive,
            std::string * reason_out = nullptr) const;

    struct taint_record {
        std::string source_id;
        std::string taint_label;
        std::string origin;
        bool        confirmed = false;
    };

    // Every taint record of the scope, newest first, bounded.
    std::vector<taint_record> list_tainted_sources(
            const memory_scope & scope,
            size_t limit = 512,
            std::string * error = nullptr) const;

    // Vault primitives for archive-at-rest: DPAPI-protected bytes (with the
    // documented obfuscation fallback when DPAPI is unavailable). The method
    // string is stored beside the payload and must be supplied to unprotect.
    bool vault_protect_bytes(
            const std::string & plaintext,
            std::string & protected_hex,
            std::string & method,
            std::string * error = nullptr) const;

    bool vault_unprotect_bytes(
            const std::string & protected_hex,
            const std::string & method,
            std::string & plaintext,
            std::string * error = nullptr) const;

    // Standing-Orders Compiler & Pre-Tool Verifier.
    int64_t compile_standing_order(
            const memory_scope & scope,
            const std::string & user_constraint_text,
            std::string * error = nullptr);

    std::vector<standing_order> get_standing_orders(
            const memory_scope & scope,
            std::string * error = nullptr) const;

    // Returns true if allowed, false if blocked by a standing order.
    bool check_standing_orders(
            const memory_scope & scope,
            const std::string & tool_name,
            const nlohmann::json & args_json,
            std::string * violation_reason = nullptr) const;

private:
    struct impl;
    self_quiz_report run_self_quiz_impl(
            const memory_scope & scope, int64_t now_unix, size_t max_items,
            const std::function<self_quiz_answer(const self_quiz_request &)> & answer,
            const std::function<std::vector<float>(const std::string &)> & embed,
            bool legacy_diagnostics, std::string * error);
    std::unique_ptr<impl> pimpl_;
    mutable std::mutex mutex_;
};

} // namespace server_memory_intel
