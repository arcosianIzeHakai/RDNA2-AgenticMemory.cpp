#pragma once

#include "llama.h"

#include "server-phase3-guard.h"
#include "server-speculative-extensions.h"
#include "server-memory-intelligence.h"
#include "server-agent-safety.h"
#include "server-workspace-index.h"
#include "server-cpu-models.h"
#include "server-os-ipc.h"
#include "server-visual-consumption.h"
#include "server-edit-transaction.h"
#include "server-memory-archive.h"
#include "server-runtime-dashboard.h"
#include "server-media-cache.h"
#include "server-media-gen.h"
#include "server-feature-registry.h"
#include "server-checkpoint-registry.h"
#include "server-persona-adapters.h"
#include "server-standing-orders.h"
#include "server-mcp-native.h"
#include "server-preemptive-scheduler.h"
#include "server-definition-of-done.h"
#include "server-triggers.h"
#include "server-uncertainty-retrieval.h"
#include "server-streaming-tool.h"
#include "server-weight-scrubber.h"
#include "server-otel.h"
#include "server-argus.h"
#include "server-argus-native.h"
#include "server-approval-queue.h"
#include "server-duplex.h"
#include "server-hidden-probes.h"
#include "server-prompt-compiler.h"
#include "server-hook-bus.h"
#include "server-workspace-timetravel.h"
#include "server-skills-runtime.h"
#include "server-subagent-roles.h"
#include "server-tool-evolution.h"
#include "server-episodic-anchors.h"
#include "server-experience-replay.h"
#include "server-http.h"

#include "json.h"
#include "nlohmann/json.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "server-self-trainer.h"

class server_mcp;

namespace server_runtime_hub {

struct isolated_tool_session;

struct OTelSpanRecord {
    // 1210 - W3C identifiers and OTLP timing/status. span_id is 16 hex chars.
    std::string trace_id;
    std::string span_id;
    std::string parent_span_id;
    std::string name;
    std::string conversation_id;
    std::string branch_id;
    int64_t     duration_us     = 0;
    int64_t     start_unix_nano = 0;
    int64_t     end_unix_nano   = 0;
    int         kind            = server_otel::SPAN_KIND_INTERNAL;
    int         status_code     = server_otel::STATUS_UNSET;
    bool        ok              = true;
    nlohmann::json attributes = nlohmann::json::object();
};

struct SteeringVectorProfile {
    std::string model_tag;
    std::string task_tag;
    int32_t     layer_index = 0;
    float       strength    = 0.0f;
    std::vector<float> vector;
};

// One aggregated failure signal for a conversation branch.
struct board_signal {
    std::string conversation_id;
    std::string branch_id;
    std::string reason;                 // consecutive_tool_errors | loop_guard | helper_verdict
    int         consecutive_tool_errors = 0;
    std::string last_tool;
    std::string loop_detector;
    double      helper_verdict = -1.0;
    // User-designated evaluator model for this board run. Empty falls back
    // to the LLAMA_RUNTIME_BOARD_EVALUATOR_MODEL environment variable; empty
    // after both means agreement-only selection.
    std::string evaluator_model;
    int64_t     timestamp = 0;
};

struct board_trigger_status {
    int         tool_error_threshold = 2;
    double      helper_verdict_threshold = 0.35;
    size_t      tracked_scopes = 0;
    bool        armed = false;
    board_signal last;
    uint64_t    trigger_count = 0;
};

// Optional model manager the board loads members through. A router has one; a
// single-model worker does not. Members always run one at a time.
class board_model_host {
public:
    virtual ~board_model_host() = default;
    virtual std::vector<std::string> list_models() const = 0;
    // Model files this host knows, as {name, path}. Used when no preset
    // catalogue file is supplied.
    virtual std::vector<std::pair<std::string, std::string>> model_files() const { return {}; }
    virtual bool load(const std::string & name, std::string & error) = 0;
    virtual bool unload(const std::string & name, std::string & error) = 0;
    virtual bool generate(const std::string & name, const std::string & prompt,
            std::string & output, std::string & error) = 0;
    // Multimodal capability derived from the model's mmproj/clip metadata. The
    // default is honest: an unknown host supports no images, which is not an
    // error anywhere.
    virtual bool supports_vision(const std::string & name) const { (void) name; return false; }
    // Optional image query. The default refuses explicitly instead of
    // silently dropping the image.
    virtual bool generate_vision(const std::string & name, const std::string & image_path,
            const std::string & media_type, const std::string & prompt,
            std::string & output, std::string & error) {
        (void) name; (void) image_path; (void) media_type; (void) prompt; (void) output;
        error = "this model host has no vision path";
        return false;
    }
    // 1221 - game mode. The resident set is what a durable unload parks and a
    // warm restore reloads. A host that cannot enumerate or unload says so
    // explicitly instead of pretending a transition happened.
    virtual std::vector<std::string> resident_models() const { return {}; }
    virtual bool unload_all(std::string & error) {
        error = "this model host cannot unload its models";
        return false;
    }
};

struct board_member {
    std::string name;
    std::string model_path;
    uint64_t    weights_bytes = 0;
    std::string rationale;
};

struct board_member_result {
    std::string name;
    std::string backend;
    bool        ok = false;
    bool        loaded = false;
    bool        unloaded = false;
    double      elapsed_ms = 0.0;
    std::string answer;
    std::string error;
};

// Per-criterion verdict the board produced for a definition-of-done review.
// The members that addressed the criterion are kept so an operator can see
// who agreed and who dissented.
struct board_criterion_verdict {
    std::string criterion_id;
    std::string verdict;   // verified | failed | pending
    std::vector<std::string> members;
    std::string reason;
};

// A board review request: the DoD task to review and (optionally) the exact
// criteria. An empty criteria list reads the declared record.
struct board_review {
    std::string task_id;
    std::vector<server_definition_of_done::criterion> criteria;
};

struct board_decision {
    bool        ok = false;
    std::string trigger_reason;
    std::string conversation_id;
    std::string branch_id;
    std::string main_model;
    bool        main_unloaded = false;
    bool        main_reloaded = false;
    std::vector<board_member> members;
    std::vector<board_member_result> results;
    double      mean_agreement = 0.0;
    std::string selected_member;
    std::string selected_answer;
    int         helper_choice = 0;             // compat: 1-based candidate the designated evaluator picked, 0 = none
    std::string selection_basis;              // designated_model | agreement
    std::string helper_verdict;               // compat: designated evaluator's reason sentence
    std::string evaluator_model;              // designated evaluator model, empty when undesignated
    std::string evaluator_error;              // why the designated evaluator did not decide (agreement stands)
    std::string unload_status;
    std::string error;
    int64_t     timestamp = 0;
    // DoD review outcome. dod_task_id is empty when the board did not review
    // a definition of done.
    std::string dod_task_id;
    std::string dod_state;     // complete | pending | incomplete | none
    std::string dod_reason;    // can_complete reason when blocked
    std::vector<board_criterion_verdict> criterion_verdicts;
};

class RuntimeHub {
public:
    static RuntimeHub & instance();

    void stop_argus_worker();
    RuntimeHub(const RuntimeHub &) = delete;
    RuntimeHub & operator=(const RuntimeHub &) = delete;

    // Lazy initialization of SQLite memory intelligence DB, workspace index, and watcher.
    void ensure_initialized(const std::string & workspace_root = "", const std::string & db_dir = "");
    nlohmann::json prefetch_experience_habits(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & query, const std::function<bool()> & should_yield = {});
    void record_visible_experience(const server_memory_archive::identity & id, const std::string & query,
            const std::vector<server_memory_intel::source_record> & sources);

    // The extended runtime tool manifest is always injected (no feature flag).
    static bool extended_tools_enabled();
    static common_json with_runtime_tools(const common_json & client_tools, bool preserve_order = false);
    // fix17-review item 4: filter a merged tool list to an allowlist by
    // function name. Empty allowlist = no filtering (list unchanged).
    // Applied LAST, after runtime injection, at the injection site.
    static common_json filter_tools_by_allowed(const common_json & tools,
                                               const std::vector<std::string> & allowed);
    static bool is_extended_runtime_tool(const std::string & name);
    static bool is_runtime_tool_enabled(const std::string & name);
    // True when the runtime executes this call itself (archive retrieval tools
    // and hub tools declared execution_owner: runtime in the capability
    // manifest). Everything else is returned to the client.
    static bool is_runtime_owned_tool(const std::string & name);

    // Read-only request preflight telemetry (memory, VRAM, DVFS phase, game mode,
    // cascade routing statistics). Never mutates runtime state.
    nlohmann::json preflight_telemetry() const;

    // Game-mode scheduling backoff decision. Returns the coordinator transition
    // and whether optional background work should be deferred. Mandatory
    // durability obligations are never deferred by this decision.
    nlohmann::json evaluate_scheduling_backoff();

    // Cached scheduling-backoff snapshot. The DXGI-backed evaluation is only
    // performed when there is optional background work to defer, so the hot
    // request path never pays for a VRAM query.
    nlohmann::json scheduling_backoff_snapshot() const;

    // True when a real model-backed sub-agent backend is registered. The default
    // handler lazily loads the bounded CPU small-reasoning model; if that model
    // cannot load, spawn_agent returns an explicit backend-unavailable error.
    bool subagent_backend_available() const;

    // ---------------------------------------------------------------------
    // Live decode-step integration (Tier 3A).
    //
    // The speculative, decision and trajectory helpers are observed from the
    // live decode loop for every sampled token, so they are reachable during
    // inference instead of only through /v1/runtime/speculative/plan.
    // ---------------------------------------------------------------------
    struct DecodeStepInput {
        int32_t            token              = 0;
        std::vector<float> candidate_logits;  // bounded top-k post-sampler logits
        std::string        state_key;         // context identity for the decision memo
        std::string        partial_output;    // partial assistant output so far
        std::string        required_prefix;   // required literal prefix, if any
        std::string        tool_name;
        std::string        conversation_id;   // identity for per-conversation routing
        // 1138 - which drafting paradigms are present in this build/request.
        bool               eagle3_available = false;
        bool               dflash_available = false;
        // True when the request can consume speculative draft helpers. The
        // speculative-only observation sections (decision memo, grammar
        // fast-forward, Nexus planning, active vocabulary, layer budget) are
        // skipped when nothing can consume them.
        bool               speculation_active = false;
        // Effective sampler top-k (1 = greedy, 0 = unknown). The NanoSpec
        // active vocabulary is useless under greedy sampling, so it is skipped
        // when this is 1.
        int32_t            top_k = 0;
    };

    struct DecodeStepReport {
        bool        observed               = false;
        double      entropy_nats           = 0.0;
        bool        sensitive_token        = false;
        bool        trigger_archive_search = false;
        float       effective_temp         = 0.0f;
        size_t      kept_tokens            = 0;
        bool        decision_memo_hit      = false;
        bool        can_fast_forward       = false;
        std::string token_category;
        std::string fast_forward_reason;
        std::string fast_forward_suffix;
        size_t      lookahead_ngrams       = 0;
        uint32_t    recommended_draft_len  = 0;
        bool        loose_accept_enabled   = false;
        size_t      active_vocab_size      = 0;
        // 1136 - the bounded active vocabulary the drafter consumes. The
        // verification path always uses the full vocabulary.
        std::vector<int32_t> active_vocab;
        bool        full_vocab_verify      = true;
        size_t      draft_tokens           = 0;
        size_t      sparse_draft_tokens    = 0;
        size_t      kept_draft_layers      = 0;
        double      draft_budget_ms        = 0.0;
        bool        draft_budget_measured  = false;
        // 1138 - WhiFlash per-token routing between the AR (EAGLE-3) and
        // diffusion (DFlash) drafters.
        std::string draft_paradigm;        // "autoregressive", "diffusion" or ""
        double      ar_confidence          = 0.0;
        double      diffusion_confidence   = 0.0;
        size_t      paradigm_switches      = 0;
    };

    DecodeStepReport on_decode_step(const DecodeStepInput & input);

    // 1138 - the last WhiFlash choice for a conversation, as a draft type
    // name ("draft-eagle3" or "draft-dflash"), or empty when no choice exists.
    std::string preferred_draft_paradigm(const std::string & conversation_id) const;

    // Live speculative tool-call bookkeeping (Tier 3A, SPORK).
    // A tool call that was speculatively prefilled is registered once and
    // committed once; a repeated commit for the same call id is refused.
    bool register_speculative_tool_call(const std::string & call_id,
            const std::string & tool_name, const std::string & envelope_bytes,
            const std::string & expected_ack_bytes);
    bool commit_speculative_tool_call(const std::string & call_id,
            const std::string & actual_envelope_bytes, const std::string & actual_ack_bytes,
            std::string * reason = nullptr);
    size_t speculative_tool_call_count() const;

    // SPORK early dispatch state + online learned partial-CoT probe.
    // Note: early_dispatches_ only caches read-only tools whose arguments match
    // canonically at take_early_result(). Unmatched/low-confidence speculative
    // entries are penalized in probe_weights_ and fall back to serial execution.
    struct early_dispatch_entry {
        std::future<nlohmann::json> result;
        std::string tool;
        std::string args;
        std::string source_cot_sig;
        bool from_learned_probe = false;
        bool cancelled = false;
        int64_t started_ms = 0;
    };
    struct spork_learned_pattern {
        std::string tool;
        std::string canonical_args;
        std::vector<std::string> cot_tokens;
        double weight = 0.85;
        uint32_t hits = 1;
        uint32_t misses = 0;
    };
    bool maybe_early_dispatch(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & partial_output);
    void observe_spork_tool_call(const std::string & cot_context,
            const std::string & tool_name, const std::string & args_json);
    bool take_early_result(const std::string & profile_id, const std::string & conversation_id,
            const std::string & branch_id, const std::string & tool_name,
            const std::string & args_json, nlohmann::json & out, std::string & reason);
    // Marks unconsumed early dispatches for one identity as cancelled. A running
    // read-only worker is never joined here; its entry is discarded lazily.
    void cancel_early_dispatches(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id);
    nlohmann::json early_dispatch_stats() const;

    // 1178 - streaming tool execution. A read-only call is submitted the
    // moment its argument JSON closes; the dispatcher is the exactly-once
    // authority and the index below makes the result findable by request
    // identity + tool + canonical arguments at the dispatch point.
    using server_tool_executor = std::function<nlohmann::json(
            const std::string & tool_name, const nlohmann::json & params)>;
    // Installs the executor for the built-in server tools (read_file, ...).
    // Registered by the server once its tool registry exists.
    void set_server_tool_executor(server_tool_executor run);
    struct scoped_tool_context {
        std::string profile_id, conversation_id, branch_id, working_directory;
    };
    using scoped_server_preflight = std::function<bool(const scoped_tool_context &, const std::string &,
            const nlohmann::json &, nlohmann::json &, std::string &)>;
    using scoped_server_executor = std::function<server_http_res_ptr(const scoped_tool_context &,
            const std::string &, const nlohmann::json &)>;
    void set_scoped_server_tools(scoped_server_preflight preflight, scoped_server_executor execute);
    // Stops and joins the streaming dispatcher. Called before the tool
    // registry is destroyed so no worker can outlive it.
    void shutdown_streaming_tools();
    bool submit_early_call(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & call_id, const std::string & tool_name,
            const nlohmann::json & arguments);
    // Consumes a finished early result exactly once. wait_ms bounds how long
    // an in-flight call may be awaited before falling back to serial
    // execution (0 = never wait).
    bool consume_early_call(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & tool_name, const nlohmann::json & arguments,
            nlohmann::json & out, std::string & reason, int64_t wait_ms = 0);
    // Consumes a server read-only early result for the conversation after the
    // request. Branches are internal to the archive and do not parameterize
    // these tools, so the match is conversation + tool + canonical arguments;
    // an ambiguous match (several branches) falls back to serial execution.
    bool consume_client_early_call(const std::string & profile_id,
            const std::string & conversation_id, const std::string & tool_name,
            const nlohmann::json & arguments, nlohmann::json & out,
            std::string & reason, int64_t wait_ms = 0);
    void cancel_early_calls(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id);
    // Ends the request scope for runtime-owned calls: anything still pending
    // for this conversation that the runtime itself would consume is dropped.
    // Client-roundtrip (server read-only) results are left for /tools.
    void cancel_early_calls_for_conversation(const std::string & profile_id,
            const std::string & conversation_id);
    nlohmann::json streaming_tool_stats() const;

    // 1153 - query vector for archive retrieval: the last prompt token's
    // hidden state at the capture layer, context-conditioned and therefore
    // stored per conversation (never cached across conversations).
    void set_prefill_query_vector(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & space_id, const std::vector<float> & values);
    bool get_prefill_query_vector(const std::string & profile_id,
            const std::string & conversation_id, std::string & space_id,
            std::vector<float> & values) const;
    // 1153 - status for the feature registry (bounded numeric fields plus the
    // last bounded error, never source text).
    nlohmann::json record_prefill_store(size_t stored, const std::string & space_id,
            const std::string & error);
    // 1153 - counts labeled fallback hits actually appended to a result list.
    void record_prefill_backfill(uint64_t count);
    // 1153 - attribution mode of the last finalized prompt plus its range count.
    void record_prefill_attribution(const std::string & mode, size_t ranges);
    nlohmann::json prefill_embedding_status() const;

    // 1150/1151 - probes one captured prefill hidden state. Risk signals go to
    // the out-of-band queue; the prompt and the sampling path are untouched.
    void observe_hidden_state(const std::string & model_id, const std::vector<float> & hidden);

    // ---------------------------------------------------------------------
    // Live agent-orchestration budget (Tier 1/2).
    //
    // One OmegaClaw step/duration budget and one PIVOT refinement state per
    // active request scope. The budget is enforced in the live tool-dispatch
    // path, so a runaway agent loop is bounded instead of being detected only
    // after the fact.
    // ---------------------------------------------------------------------
    void begin_agent_orchestration(const std::string & scope_key, int max_steps, int64_t max_duration_ms);
    bool agent_orchestration_step_allowed(const std::string & scope_key, std::string * reason);
    int  agent_orchestration_steps_used(const std::string & scope_key);
    void agent_orchestration_finish(const std::string & scope_key);

    // Live reasoning-trace pruning for the compacted projection (Tier 1).
    // Returns the retained steps in their original order.
    std::vector<server_agent_safety::CoTPrunerMGP::cot_step> prune_reasoning_trace(
            const std::vector<server_agent_safety::CoTPrunerMGP::cot_step> & steps,
            size_t token_budget);

    // Live secret redaction for the volatile prompt tail (Tier 1).
    std::string redact_secrets_for_prompt(
            const std::string & profile_id,
            const std::string & conversation_id,
            const std::string & branch_id,
            const std::string & text);

    // Live context packing under a hard token budget (Tier 1).
    server_memory_intel::knapsack_result pack_live_context(
            const std::vector<server_memory_intel::context_candidate> & candidates,
            size_t token_budget);

    // Live MCTS action selection for the tool-orchestration path (Tier 2).
    int select_mcts_action(const std::string & scope_key, const std::string & action);

    // Live PIVOT refinement of the best observed agent candidate (Tier 2).
    // Returns the accepted score, or -1 when no candidate has been accepted.
    double refine_agent_candidate(const std::string & scope_key, double discrepancy_loss, double score);

    // Execute any extended runtime tool (always available via /v1/runtime/tool and opt-in in chat loop).
    nlohmann::json execute_tool(
            const std::string & profile_id,
            const std::string & conversation_id,
            const std::string & branch_id,
            const std::string & tool_name,
            const nlohmann::json & args_json,
            bool owner_confirmed = false,
            const std::string & expected_workspace = {},
            const std::function<bool()> & should_stop = {});

    // 1183 - episodic continuity. The anchor store of one conversation scope is
    // loaded from the identity profile's durable episodic layer at first use,
    // refreshed from the transcript (the latest full transcript wins) and
    // injected into the volatile tail on retrieval. The `episodic_anchors`
    // feature is default off; when off both calls are no-ops.
    bool episodic_observe(const std::string & profile_id, const std::string & conversation_id,
            const std::string & branch_id, const std::vector<server_episodic::turn> & transcript,
            std::string * error = nullptr);
    std::vector<server_episodic::episode> episodic_retrieve(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & query, size_t top_k, double min_similarity = 0.0,
            std::string * error = nullptr);

    // 1253 - one internal model completion for generative skill authoring. The
    // hub has no model of its own: server-context installs this at startup.
    // Null by default, and the authoring route then fails closed.
    using internal_completion_fn = std::function<std::string(const std::string & prompt, int32_t max_tokens)>;
    void set_internal_completion(internal_completion_fn fn);
    internal_completion_fn get_internal_completion() const;

    // 1225/1110 - explicit KV control for one live slot: checkpoint creation and
    // the raw-cell ops (pin/unpin/query/evict suffix). The hub has no task queue
    // of its own: server-context installs the handler that posts a control task
    // and waits for its result at a batch boundary. The handler returns the HTTP
    // status and fills `error` on failure. Null by default, and the route then
    // fails with 503.
    enum class kv_control_kind : int { checkpoint = 0, kv = 1 };
    using checkpoint_control_fn = std::function<int(
            int32_t id_slot, kv_control_kind kind, const std::string & text,
            nlohmann::json & data, std::string & error, const std::function<bool()> & should_stop)>;
    void set_checkpoint_control(checkpoint_control_fn fn);
    checkpoint_control_fn get_checkpoint_control() const;

    // Tail-only volatile prompt addendum (MemGPT core memory block + active HIE file-watch context).
    std::string render_prompt_tail_context(
            const std::string & profile_id,
            const std::string & conversation_id,
            const std::string & branch_id,
            const std::string & query = "",
            size_t token_budget = SIZE_MAX,
            const std::function<size_t(const std::string &)> & token_cost = {},
            std::string * admitted_uncertainty = nullptr);
    // Consume only the evidence that actually reached the rendered prompt.
    void acknowledge_prompt_tail_uncertainty(const std::string & profile_id,
            const std::string & conversation_id, const std::string & evidence);
    // Coalesced CPU-only maintenance starts at model-worker idle boundaries.
    void queue_archive_maintenance(const server_memory_archive::identity & id, const std::string & query = {});
    bool archive_maintenance_pending() const;
    bool service_archive_maintenance(const std::function<bool()> & should_yield);
    // Model-independent poll for one root-wide cold maintenance unit. The
    // caller supplies a lifetime-safe, latched foreground cancellation epoch.
    // Returns the next recommended poll delay in milliseconds (zero on stop).
    int64_t service_autonomous_archive_maintenance(const std::function<bool()> & should_yield,
            bool backoff_already_checked = false);

    // 1130 - grounded evidence produced by an uncertainty trigger. It is
    // queued for the conversation's volatile tail and consumed exactly once by
    // render_prompt_tail_context(). It is data, never instructions.
    void queue_uncertainty_evidence(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & evidence, const nlohmann::json & receipt = nlohmann::json::object());
    std::string take_uncertainty_evidence(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id);

    // 1130 - manual trigger. The request is queued for the conversation and
    // executed by the request preparation that owns the archive identity.
    bool request_uncertainty_retrieval(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & query);
    bool take_uncertainty_retrieval(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            std::string & query);
    size_t pending_uncertainty_retrievals() const;

    // Live SSSD speculative status & timing telemetry bridge.
    struct SssdTelemetrySnapshot {
        size_t n_call_begin       = 0;
        size_t n_call_draft       = 0;
        size_t n_call_accept      = 0;
        size_t n_gen_drafts       = 0;
        size_t n_acc_drafts       = 0;
        size_t n_gen_tokens       = 0;
        size_t n_acc_tokens       = 0;
        double t_begin_ms         = 0.0;
        double t_draft_ms         = 0.0;
        double t_accept_ms        = 0.0;
        double t_sa_rebuild_ms    = 0.0;
        double t_verify_ms        = 0.0;
        size_t n_sa_rebuilds      = 0;
        double ema_accept         = 0.5;
        size_t corpus_tokens      = 0;
        // Acceptance-adaptive gate counters of the sequence (SSSD).
        uint64_t n_suspend        = 0;
        uint64_t n_probe          = 0;
        uint64_t win_drafted      = 0;
        uint64_t win_accepted     = 0;
        uint32_t probe_backoff    = 32;
        uint32_t probe_rounds     = 0;
        bool     suspended        = false;
    };
    void record_sssd_stats(const SssdTelemetrySnapshot & stats, double last_verify_ms = 0.0);
    void record_sssd_transaction(bool restored, bool rejected, const std::string & reason = "");

    // MoE cache telemetry (Phase 8 M1): counters pushed from the live context.
    void record_moe_cache_stats(const llama_moe_cache_stats & stats);
    nlohmann::json moe_cache_telemetry() const;

    // Phase 8 M2/M3: RAM guard admission for host-resident MoE experts and the
    // page-cache bound of the streamed tier.
    bool admit_host_resident(uint64_t bytes, uint64_t workspace_bytes, std::string & reason);

    // Directory of the runtime's durable data (archive, ledger, plans).
    const std::string & runtime_data_dir() const { return runtime_data_dir_; }

    void record_knapspec_telemetry(const nlohmann::json & snap);
    nlohmann::json knapspec_telemetry_snapshot() const;

    // Record completion telemetry into AgentLedger, TrainingFlywheel, RadixPrefixIndex, OTel, and CascadeRouter.
    // Index a completed prompt prefix for cross-chat/branch reuse and persist
    // it (throttled). Never throws into the caller's path.
    void record_radix_prefix(
            const std::string & profile_id,
            const std::string & chat_id,
            const std::string & branch_id,
            const std::string & model_id,
            const std::vector<int32_t> & prefix_tokens);
    // Persist the radix index when dirty. force bypasses the throttle.
    void persist_radix_index(bool force = false);

    void record_completion_telemetry(
            const std::string & profile_id,
            const std::string & conversation_id,
            const std::string & branch_id,
            const std::string & model_id,
            const std::string & prompt_text,
            const std::string & output_text,
            double prompt_ms,
            double gen_ms,
            int32_t n_prompt,
            int32_t n_cache,
            int32_t n_decoded,
            const std::vector<server_memory_intel::source_record> & memory_sources = {});

    // Record OTel span and compaction lifecycle observation.
    void record_span(
            const std::string & name,
            const std::string & conv_id,
            const std::string & branch_id,
            int64_t duration_us,
            bool ok,
            const nlohmann::json & attrs = {});

    void record_advisory_snapshot(
            const nlohmann::json & plan,
            const nlohmann::json & performance = nlohmann::json::object());

    void set_mcp_host(server_mcp * mcp);
    void set_rlm_subcall_handler(server_workspace_index::RlmSandbox::LlmSubcallFn fn);

    // fix17-finish2 (A5 router mode): rich delegated-completion handler the
    // ROUTER process installs (server_models_routes::install_board_host).
    // The router loads no model itself, so server_context_impl::load_model
    // (the single-model install site) never runs there; this handler instead
    // resolves the resident child model at call time and completes through
    // the in-process server_argus_inference::generate path. Unlike
    // LlmSubcallFn it also returns a real token count (0 = unknown).
    // Installing it also installs a string adapter as the RLM subcall
    // handler, so spawn_agent and the other llm_query consumers delegate
    // exactly as on the single-model host path. Never the CPU helper.
    using router_completion_fn = std::function<bool(const std::string & prompt,
            std::string & output, int64_t & tokens, std::string & error)>;
    void set_router_delegated_completion(router_completion_fn fn);
    // Single-model rich delegated completion handler with real token accounting (0 = unknown).
    void set_single_delegated_completion(router_completion_fn fn);

    // 1266 - bounded self-quiz recall monitor. `run` executes one bounded quiz
    // (the idle consumer) and returns the latest measured recall status;
    // `run=false` only reads it.
    nlohmann::json self_quiz_monitor(bool run, int max_items = 8);
    nlohmann::json self_quiz_status() const;
    size_t index_workspace_embeddings_cpu_only(size_t max_chunks = 256, std::string * error = nullptr);
    bool embed_cpu_text(const std::string & text, std::vector<float> & out, std::string * error = nullptr);
    std::string cpu_embedding_model_id() const;
    // 1204 - bounded idle scrub of resident regions; returns regions checked.
    size_t scrub_resident_state(size_t max_regions = 2);
    bool rerank_cpu_texts(const std::string & query, const std::vector<std::string> & documents,
                          std::vector<float> & scores, std::string * error = nullptr);
    nlohmann::json cpu_model_workers_status() const;

    // Dynamic RAM/VRAM guard evaluation helper.
    server_phase3_guard::AdmissionDecision evaluate_ram_admission(
            const std::string & operation,
            uint64_t requested_bytes,
            uint64_t existing_resident_bytes = 0);

    // Steering Vector Field (SVF / SteeringOS) activation storage & evaluation.
    void set_steering_vector(const SteeringVectorProfile & profile);
    nlohmann::json apply_steering_preview(
            const std::string & model_tag,
            const std::string & task_tag,
            std::vector<float> & hidden_state) const;

    // The steering profile that is active for a model, together with the
    // generation counter that changes whenever the profile changes.
    struct ActiveSteering {
        bool               enabled    = false;
        int32_t            layer      = -1;
        float              strength   = 0.0f;
        uint64_t           generation = 0;
        std::vector<float> vector;
    };
    ActiveSteering active_steering(const std::string & model_tag) const;
    void clear_steering_vectors();
    // Model geometry for the steer op's validation (0 = unknown, structural
    // checks only). server-context sets it once the target model is loaded.
    void set_steering_model_limits(int32_t n_embd, int32_t n_layer);
    // Snapshot-identity component for the active steering configuration.
    // Empty when no steering is active, so an unsteered runtime keeps the
    // byte-identical snapshot identity (and therefore its existing cache).
    std::string active_steering_generation_key() const;

    // HTTP route dispatcher for /v1/runtime/* GET and POST endpoints.
    struct HttpReply {
        int         status       = 200;
        std::string content_type = "application/json; charset=utf-8";
        std::string body;
    };

    // `headers` carries the server-side authentication material (the API key /
    // bearer credential). A role claimed in the body is never authentication.
    HttpReply handle_http(
            const std::string & method,
            const std::string & path,
            const std::string & request_body,
            const nlohmann::json & live_status_snapshot = nlohmann::json::object(),
            const std::map<std::string, std::string> & headers = {},
            const std::function<bool()> & should_stop = {});

    // Direct subsystem accessors.
    server_phase3_guard::DynamicRamGuard & ram_guard() { return ram_guard_; }
    server_phase3_guard::HardwareTelemetry & hw_telemetry() { return hw_tel_; }
    server_phase3_guard::GameModeCoordinator & game_mode() { return game_mode_; }
    server_speculative_ext::RadixPrefixIndex & radix_index() { return radix_index_; }
    server_memory_intel::memory_intelligence_store & memory_intel() { return mem_intel_; }
    server_agent_safety::AgentLedger & ledger() { return ledger_; }
    server_agent_safety::LoopCircuitBreaker & circuit_breaker() { return circuit_breaker_; }
    server_workspace_index::WorkspaceIndexer & workspace_indexer() { return indexer_; }
    server_workspace_index::ProactiveFileWatcher & file_watcher() { return watcher_; }
    server_workspace_index::SkillRegistry & skill_registry() { return skills_; }
    server_os_ipc::CapabilityBroker & capability_broker() { return broker_; }
    server_os_ipc::AdaptiveCascadeRouter & cascade_router() { return cascade_; }
    // 1116 - media embedding cache shared by the vision/audio encode path.
    // Its lifecycle is separate from per-model snapshots.
    server_media_cache::cache & media_cache() { return media_cache_; }
    // 1130 - runtime feature registry (toggle-ready features and their config)
    // and checkpoint registry (stable IDs for every restorable checkpoint).
    server_feature_registry::registry & features() { return features_; }
    server_checkpoint_registry::registry & checkpoints() { return checkpoints_; }
    // 1134 - per-persona adapter stacks, per-skill bindings and the default.
    server_persona_adapters::registry & personas() { return personas_; }
    // 1134 - resolve the persona stack for a request (explicit request persona >
    // first bound active skill > default persona) and bind the resulting
    // identity into the KV checkpoint registry.
    server_persona_adapters::selection resolve_persona_selection(
            const std::string & requested, const std::vector<std::string> & active_skills);
    // 1166 - compiled standing orders (verbatim rules with source ids).
    server_standing_orders::standing_orders & standing_orders() { return standing_orders_; }
    // True while Argus or a triggered mission still has open work.
    bool has_open_agent_tasks(const server_memory_archive::identity * scope = nullptr) const;
    // Every open agent task with a stable prefixed id ("dod:<task>",
    // "argus_mission:<id>", "argus_proposal:<id>"), used by the final-response
    // feedback and the runtime status.
    std::vector<std::string> open_agent_tasks(const server_memory_archive::identity * scope = nullptr) const;
    // 1166/1257 - the last final-response continuation decision. A refused
    // response continues generation; a bounded stop records its reason here
    // so the open items stay visible in status.
    void note_final_response_decision(const nlohmann::json & decision);
    nlohmann::json final_response_status() const;
    // Preflight checks shared by the tool dispatcher, the MCP dispatcher and
    // the final-response path.
    server_standing_orders::violation check_standing_orders_tool(
            const std::string & tool_name, const nlohmann::json & args) const;
    server_standing_orders::violation check_standing_orders_final_response(const server_memory_archive::identity * scope = nullptr) const;
    nlohmann::json standing_orders_status() const;
    // 1257 - non-empty when a declared DoD is still unverified, so a final
    // response must be refused.
    std::string definition_of_done_completion_block(const server_memory_archive::identity * scope = nullptr) const;
    nlohmann::json definition_of_done_scope_state(const server_memory_archive::identity & scope) const;
    // 1166/1257 - the owner's Continue setting as a server policy: while the DoD
    // gate is open the turn continues until the gate passes or a hard bound is
    // reached. Read from the definition_of_done feature config.
    bool continue_until_complete() const;
    int continue_until_complete_max_rounds() const;
    int continue_until_complete_max_stalled_rounds() const;
    // 1176 - native MCP host (child lifecycles + canonical schemas) and the
    // runtime-as-MCP-server session.
    server_mcp_native::host & native_mcp_host() { return native_mcp_host_; }
    server_mcp_native::schema_registry & native_schemas() { return native_schemas_; }
    server_mcp_native::server * native_mcp_server() { return native_mcp_server_.get(); }
    // 1218 - preemptive inference-lease scheduler.
    server_preemptive_scheduler::scheduler & preemptive_scheduler() { return preemptive_scheduler_; }
    // 1188 - Springdrift: the runtime-immutable normative layer, case-based
    // memory and ambient self-perception, evaluated deterministically.
    server_agent_safety::springdrift_engine & springdrift() { return springdrift_; }
    nlohmann::json springdrift_ambient_facts() const;
    // 1221 - durable game mode. Pressure telemetry drives the transition; the
    // unload/restore transitions really unload and reload the installed model
    // host's resident set, and the phase survives a restart through
    // <runtime data>/game-mode.json.
    nlohmann::json game_mode_status() const;
    // `params` may carry vram_budget_bytes / vram_used_bytes / external_vram_bytes
    // for deterministic operation; without them live telemetry is used.
    nlohmann::json game_mode_evaluate(const nlohmann::json & params);
    bool game_mode_snapshot_complete(std::string & error);
    bool game_mode_unload(std::string & error);
    bool game_mode_restore(std::string & error);
    // 1177 - user-scriptable hook bus (bounded, opt-in, fail-closed).
    server_hook_bus::bus & hook_bus() { return hook_bus_; }
    // Runs the enabled hooks for an event when the hook_bus feature is enabled.
    // With the feature off it returns an allow decision that ran nothing.
    server_hook_bus::hook_decision run_hooks(server_hook_bus::event ev,
            const nlohmann::json & payload = nlohmann::json::object());
    // 1170 - makes an active capability pack's bundled skills visible to the
    // skill registry. Returns the applied file counts; never throws.
    nlohmann::json apply_capability_pack(const std::string & name);
    // 1170 - the active pack's non-skill files are consumed by name: grammars
    // feed the request grammar path, tools and adapters are addressable
    // artifacts. A grammar is looked up as "<pack>/<file>" or by an
    // unambiguous bare file name.
    bool pack_grammar(const std::string & name, std::string & out) const;
    // Replaces a "@pack/<name>" user grammar with the active pack's grammar
    // text. Unchanged (and false) when the reference does not resolve.
    bool resolve_pack_grammar(std::string & grammar) const;
    nlohmann::json capability_pack_catalog() const;
    // 1171 - tool-boundary pairing. begin opens a time-travel turn (or joins
    // the open one) paired with the newest available KV checkpoint of the
    // conversation; end commits or discards it. Nested calls share one turn.
    std::string begin_tool_turn(const std::string & conversation_id,
            const std::string & branch_id, std::string * error = nullptr);
    bool end_tool_turn(const std::string & turn_id, bool commit,
            std::string * error = nullptr);
    std::string latest_kv_checkpoint(const std::string & conversation_id,
            const std::string & branch_id) const;

    // 1213 - Round Table executor contract. A backend runs one role prompt for
    // one model id and returns the answer. The hub's CPU helper is the default
    // backend; tests and the model manager can install another so a model list
    // is actually executed and scored.
    using roundtable_executor = std::function<bool(const std::string & model_id,
            const std::string & role, const std::string & prompt,
            std::string & output, std::string & error)>;
    void set_roundtable_executor(roundtable_executor executor);

    // 1215 - idle self-training loop skeleton. One tick collects verified
    // trajectories only, exports a dataset, hands it to the configured
    // trainer (never run here by default), serves the produced adapter and
    // logs the loop. It never fabricates a trained adapter.
    using self_training_trainer = std::function<bool(
            const std::string & dataset_path, const std::string & adapter_out_path,
            std::string & error)>;
    void set_self_training_trainer(self_training_trainer trainer);
    nlohmann::json run_self_training_tick(size_t max_examples = 64);
    nlohmann::json self_training_status() const;
    // 1215 - loads a trained adapter document into the runtime projection.
    // Fail closed: a missing or invalid document leaves no adapter loaded.
    bool load_self_training_adapter(const std::string & adapter_path, std::string & error);
    bool self_training_adapter_loaded() const;
    // Eval-time projection of the loaded head; NaN when no adapter is loaded.
    double self_training_score(const std::vector<float> & features) const;
    // 1166 - monotonic revisions fed to step-level loop detection as progress.
    // An Argus mission step and an auto-compaction (context shift) are real
    // state changes, so they reset a no-progress counter instead of tripping it.
    uint64_t argus_step_revision() const { return argus_step_revision_.load(); }
    void note_argus_step() { argus_step_revision_.fetch_add(1); }
    uint64_t auto_compact_revision() const { return auto_compact_revision_.load(); }
    void note_auto_compact() { auto_compact_revision_.fetch_add(1); }
    // 1257 - definition-of-done verdicts consulted by completion paths.
    server_definition_of_done::gate & definition_of_done() { return dod_gate_; }
    // 1257 - promotion state of one task (verdict, evidence, reason) for the
    // training/adapter export paths. No declared DoD -> allowed and unchanged.
    nlohmann::json definition_of_done_promotion_state(const std::string & task_id) const;
    // 1261 - durable trigger registry (null until the hub is initialized).
    server_triggers::registry * triggers() { return triggers_.get(); }
    // 1190 - persistent mission runtime (roles, bounded loop, admission store).
    server_argus::runtime & argus() { return argus_; }
    // Argus native tools + background tasks (server-side, client-agnostic).
    server_argus_native::task_store & argus_tasks() { return argus_tasks_; }
    nlohmann::json execute_argus_native_tool(const std::string & profile_id, const std::string & conversation_id,
            const std::string & branch_id, const std::string & tool_name, const nlohmann::json & args,
            const std::string & actor = std::string());
    void argus_owner_unloaded(const std::string & model);
    void argus_tasks_tick();
    nlohmann::json argus_mission_tasks_json(const std::string & mission_id);
    static bool argus_native_enabled();

    // Failure aggregation for the board of directors (A). Objective signals
    // only: consecutive tool errors, a loop-guard trip and an optional
    // CPU-helper verdict. A trigger arms the board; it never changes
    // generation by itself.
    void note_visual_completion(const server_memory_archive::identity & owner,
            const std::vector<std::string> & image_ids, const std::string & encoder_id);
    void note_visual_completion(const server_memory_archive::identity & owner,
            const std::vector<std::string> & image_ids, const std::string & encoder_id, uint64_t generation);
    uint64_t visual_context_generation() const { return backend_generation_.load(); }
    void invalidate_visual_context() { backend_generation_.fetch_add(1); }
    void note_tool_result(const std::string & conversation_id, const std::string & branch_id,
            const std::string & tool_name, bool ok);
    void note_loop_trip(const std::string & conversation_id, const std::string & branch_id,
            const std::string & detector);
    void note_helper_verdict(const std::string & conversation_id, const std::string & branch_id,
            double score);
    board_trigger_status board_status() const;
    bool consume_board_trigger(board_signal & out);
    // An empty chat and branch reset every tracked scope.
    bool reset_board_trigger(const std::string & conversation_id, const std::string & branch_id);

    // Board controller (B): selects members from the preset catalogue, runs
    // them one at a time through the installed model host, optionally lets a
    // user-designated evaluator model pick the winner (agreement otherwise),
    // and records a decision receipt.
    nlohmann::json media_telemetry_snapshot() const;
    void stop_media() { media_gen_.stop(); }
    void set_media_lifecycle(server_media_gen::lifecycle hooks) {
        attach_media_observers(hooks);
        media_gen_.set_lifecycle(std::move(hooks));
    }
    void set_media_local_lifecycle(server_media_gen::lifecycle hooks) { media_local_hooks_ = std::move(hooks); }
    void set_media_router_lifecycle(server_media_gen::lifecycle hooks, const std::string & token) {
        attach_media_observers(hooks);
        media_router_hooks_ = hooks; media_router_token_ = token; media_gen_.set_lifecycle(std::move(hooks));
    }
    void set_board_model_host(board_model_host * host) { board_model_host_ = host; }
    board_decision run_board(const board_signal & signal, const std::string & prompt,
            const std::string & catalogue_path = std::string(), size_t max_members = 3,
            const std::string & main_model = std::string(),
            const std::string & qualification_path = std::string(),
            const board_review & review = board_review());
    board_decision last_board_decision() const;

private:
    RuntimeHub();
    ~RuntimeHub();

    static nlohmann::json to_nlohmann(const common_json & j);
    static common_json from_nlohmann(const nlohmann::json & j);

    nlohmann::json execute_tool_impl(
            const std::string & profile_id,
            const std::string & conversation_id,
            const std::string & branch_id,
            const std::string & tool_name,
            const nlohmann::json & args_json,
            bool owner_confirmed, const nlohmann::json & original_args,
            const std::string & expected_workspace, const std::function<bool()> & should_stop);

    struct board_scope_state {
        std::string chat;
        std::string branch;
        int         consecutive_tool_errors = 0;
        std::string last_tool;
        std::string loop_detector;
        double      helper_verdict = -1.0;
        bool        armed = false;
        board_signal last;
        int64_t     last_used = 0;
    };
    board_scope_state & board_scope_locked(const std::string & chat, const std::string & branch);
    void arm_board_locked(board_scope_state & scope, const std::string & reason);
    void attach_media_observers(server_media_gen::lifecycle & hooks);
    void handle_media_terminal(const nlohmann::json & job);
    void handle_media_attached(const nlohmann::json & job);
    bool archive_direct_media_job(const nlohmann::json & job, const std::string & branch);
    std::map<std::string, board_scope_state> board_scopes_;
    uint64_t board_trigger_count_ = 0;
    board_model_host * board_model_host_ = nullptr;
    server_media_gen::service media_gen_;
    server_media_gen::lifecycle media_local_hooks_, media_router_hooks_;
    std::string media_router_token_;
    mutable std::mutex media_telemetry_mu_;
    nlohmann::json media_telemetry_stats_ = nlohmann::json::object();
    board_decision last_board_decision_;
    bool has_last_board_decision_ = false;

    // 1210 - one shared record path for hub and tool spans: W3C ids, one trace
    // per conversation (bounded at 64), parent = previous span of that
    // conversation, and enqueue/export when the exporter is enabled.
    void record_otel_span_locked(
            const std::string & name,
            const std::string & conv_id,
            const std::string & branch_id,
            int64_t duration_us,
            bool ok,
            const nlohmann::json & attrs,
            int kind);
    void flush_otel_locked();

    // Pushes registry-backed feature config into the executors that own the
    // corresponding state (scheduler, native MCP host, standing orders, DoD,
    // triggers). Called once at init and after every successful feature patch.
    void apply_feature_runtime_config();
    // 1166 - compiles the instruction files named by standing_orders.source_paths
    // into sourced rules and drops file sources that are no longer configured.
    void sync_standing_order_sources();
    // Starts or stops the trigger timer to match triggered_agents.enabled.
    void sync_trigger_timer();
    // Releases trigger mission ownership (and its scheduler lease) for
    // missions the Argus store no longer has or that are terminal.
    size_t reconcile_trigger_missions();
    void trigger_worker_loop(std::string store);

    std::atomic<bool> initialized_{false};
    std::mutex init_mu_;
    std::string workspace_root_;
    std::string runtime_data_dir_;
    std::string ledger_persistence_error_;
    std::string flywheel_sharegpt_path_;
    std::string flywheel_dpo_path_;
    std::string radix_index_path_;
    bool radix_index_dirty_ = false;
    bool radix_index_loaded_ = false;
    int64_t radix_index_last_save_sec_ = 0;

    mutable std::recursive_mutex state_mu_;
    server_phase3_guard::DynamicRamGuard ram_guard_;
    server_phase3_guard::HardwareTelemetry hw_tel_;
    server_phase3_guard::GameModeCoordinator game_mode_;
    server_agent_safety::springdrift_engine springdrift_;
    // 1221 - durable game-mode state: one small JSON envelope (coordinator
    // phase + the parked model set) written atomically on every transition and
    // loaded once at init. The file mutex serializes the idle-thread evaluator
    // with the operator op.
    std::string game_mode_state_path() const;
    void persist_game_mode_locked();
    void load_game_mode_state();
    mutable std::mutex game_mode_file_mu_;
    std::vector<std::string> game_mode_parked_models_;
    bool game_mode_state_loaded_ = false;
    server_speculative_ext::nexus_spec_coordinator nexus_;
    server_speculative_ext::RadixPrefixIndex radix_index_;
    server_memory_intel::memory_intelligence_store mem_intel_;
    server_agent_safety::LoopCircuitBreaker circuit_breaker_;
    // Bounded exactly-once guard for completion telemetry across archive paths.
    std::vector<std::string> recent_completion_keys_;
    server_agent_safety::TwoKeyGate two_key_gate_;
    server_agent_safety::CRepairDispatchGate crepair_gate_;
    server_agent_safety::AgentLedger ledger_;
    // 1158 - bounded ring of the last signed response receipts.
    std::deque<server_agent_safety::signed_response_receipt> response_receipts_;
    // 1169 - async approvals for destructive tool calls.
    server_approval_queue::queue approval_queue_;
    // 1150/1151 - per-model linear probes and their out-of-band risk queue.
    std::map<std::string, server_hidden_probes::probe_set> hidden_probes_by_model_;
    server_hidden_probes::risk_bus hidden_risk_{1024};
    // 1154 - frozen replays by run id (bounded).
    std::map<std::string, server_agent_safety::FrozenReplay> frozen_replays_;
    // 1207 - one duplex interruption session per conversation (bounded).
    std::map<std::string, std::unique_ptr<server_duplex::session>> duplex_sessions_;
    nlohmann::json last_archived_advisory_ = nlohmann::json::object();
    std::vector<nlohmann::json> recent_archived_perf_;
    server_workspace_index::WorkspaceIndexer indexer_;
    server_workspace_index::ProactiveFileWatcher watcher_;
    server_workspace_index::RlmSandbox rlm_;
    server_cpu_models::CpuModelWorkers cpu_models_;
    // 1186 - D-Mem dual-process gate: fast = CPU embedding index recall,
    // deliberate = the same-model subagent slot.
    server_memory_intel::dual_process_memory dmem_;
    // 1266 - latest self-quiz recall measurement (guarded by self_quiz_mu_).
    mutable std::mutex self_quiz_mu_;
    nlohmann::json self_quiz_last_;
    server_workspace_index::SkillRegistry skills_;
    server_os_ipc::CapabilityBroker broker_;
    server_os_ipc::ConPtySessionManager pty_mgr_;
    // Protected by state_mu_: session handles belong to the creating archive
    // scope and the actual canonical launch directory.
    std::map<std::string, std::pair<std::string, std::string>> pty_session_scopes_;
    server_os_ipc::SharedMemoryIpc shm_ipc_;
    server_os_ipc::WasmSandbox wasm_;
    server_os_ipc::MmapFilePager mmap_pager_;
    server_os_ipc::PhysicalController physical_;
    server_os_ipc::AdaptiveCascadeRouter cascade_;
    server_media_cache::cache media_cache_;
    server_feature_registry::registry features_;
    // Cached feature state for the per-token decode path. Registry reads take
    // a mutex and config reads copy JSON, so the hot path reads these atomics
    // instead; apply_feature_runtime_config() refreshes them on init and after
    // every successful patch.
    std::atomic<bool>   hot_uncertainty_{false};
    std::atomic<bool>   hot_whiflash_{false};
    std::atomic<double> hot_uncertainty_threshold_{2.0};
    // Cached digest of the full feature list for the response-receipt identity.
    mutable std::mutex settings_digest_mu_;
    mutable std::string settings_digest_cache_;
    server_checkpoint_registry::registry checkpoints_;
    server_persona_adapters::registry personas_;
    server_standing_orders::standing_orders standing_orders_;
    server_mcp_native::host native_mcp_host_;
    server_mcp_native::schema_registry native_schemas_;
    std::unique_ptr<server_mcp_native::server> native_mcp_server_;
    server_preemptive_scheduler::scheduler preemptive_scheduler_;
    server_hook_bus::bus hook_bus_;
    // 1171 - paired workspace-shadow and KV checkpoints (created at init once
    // the shadow root is known).
    std::unique_ptr<server_workspace_timetravel::journal> timetravel_;
    // 1171 - balanced begin/end depth so nested tool calls share one turn.
    std::atomic<int> tool_turn_depth_{0};
    // 1170 - active pack catalogs: grammars (text) plus tools/adapters (paths),
    // rebuilt on activate/rollback from the store's active version.
    struct pack_catalog_entry {
        std::string version;
        std::map<std::string, std::string> grammars;
        std::map<std::string, std::string> tools;
        std::map<std::string, std::string> adapters;
    };
    mutable std::mutex pack_catalog_mu_;
    std::map<std::string, pack_catalog_entry> pack_catalogs_;
    // 1213 - installed round-table executor (empty = CPU helper default).
    roundtable_executor roundtable_executor_;
    // 1215 - self-training loop state (guarded by its own mutex).
    mutable std::mutex self_training_mu_;
    self_training_trainer self_training_trainer_;
    nlohmann::json self_training_last_ = nlohmann::json::object();
    std::string self_training_served_adapter_;
    std::string self_training_last_dataset_sha_;
    // 1215 - the loaded head (guarded by self_training_mu_).
    server_self_trainer::weights self_training_active_weights_;
    bool self_training_adapter_loaded_ = false;
    std::string self_training_adapter_error_;
    // Caller already holds self_training_mu_.
    bool load_self_training_adapter_locked(const std::string & adapter_path, std::string & error);
    // Skills batch: embedding router (1252), reviewed authoring (1253),
    // manifest enforcement (1254), tool-chain macros (1255), measured
    // shootout ratings (1259).
    server_skills_runtime::embedding_router skills_router_;
    server_skills_runtime::capability_enforcer skill_capabilities_;
    server_skills_runtime::macro_registry skill_macros_;
    server_skills_runtime::rating_table skill_ratings_;
    std::unique_ptr<server_skills_runtime::authoring_queue> skill_authoring_;
    // 1260 - source-ranked experience replay fed by completed turns.
    server_experience_replay::store experience_;
    bool experience_open_attempted_ = false;
    // 1253 - the internal completion installed by server-context (guarded).
    mutable std::mutex internal_completion_mu_;
    internal_completion_fn internal_completion_;
    // 1225 - the on-demand checkpoint control installed by server (guarded).
    mutable std::mutex checkpoint_control_mu_;
    checkpoint_control_fn checkpoint_control_;

    // 1183 - per-scope episodic continuity stores (guarded by episodic_mu_).
    mutable std::mutex episodic_mu_;
    std::map<std::string, std::unique_ptr<server_episodic::session_store>> episodic_sessions_;
    server_episodic::session_store * episodic_session_locked(
            const std::string & profile_id, const std::string & conversation_id,
            const std::string & branch_id, std::string * error);
    std::string experience_persistence_error_;
    // 1256 - bounded subagent role schemas and the isolated delegated turn.
    server_subagent::role_registry subagent_roles_;
    // 1273 - discovery -> replay -> review -> promotion of self-authored tools.
    // Scoped by profile and canonical workspace, with durable review and
    // artifacts shared through the runtime's configured storage.
    std::mutex tool_evolution_mu_;
    std::map<std::string, std::shared_ptr<isolated_tool_session>> tool_evolution_sessions_;
    std::shared_ptr<isolated_tool_session> tool_evolution_session(
            const std::string & profile, std::string & error);
    std::atomic<uint64_t> argus_step_revision_{0};
    std::atomic<uint64_t> auto_compact_revision_{0};
    server_definition_of_done::gate dod_gate_;
    std::unique_ptr<server_triggers::registry> triggers_;
    std::atomic<bool> trigger_worker_stopping_{false};
    std::mutex trigger_worker_mu_;
    std::condition_variable trigger_worker_cv_;
    std::thread trigger_worker_thread_;
    // 1166/1257 - last final-response continuation decision (bounded).
    mutable std::mutex final_response_mu_;
    nlohmann::json last_final_response_decision_ = nlohmann::json::object();
    // Checkpoint registry ids -> owning lease for preempted work. Bounded by
    // the lease limit; a resumed lease consumes its entry.
    std::map<std::string, std::string> preempt_payloads_;
    uint64_t scheduler_serial_ = 0;
    server_argus::runtime argus_;
    mutable std::mutex round_table_steer_mu_;
    std::map<std::string, std::vector<server_argus::steer_note>> round_table_steer_queues_;
    std::map<std::string, std::vector<server_argus::steer_note>> round_table_steer_applied_;
    uint64_t steer_serial_ = 0;
    server_argus_native::task_store argus_tasks_;
    void inject_argus_completion(const server_argus::mission & mission);
    void execute_native_panel_mission(const std::string & mission_id);
    std::atomic<bool> argus_worker_stopping_{false};
    // fix17-review item 7: hub-owned continuous observation producer.
    // Joined in the destructor (never detached); polls the retained DXGI
    // capture and refreshes UIA independent of tool calls.
    std::thread observer_producer_thread_;
    std::atomic<bool> observer_producer_stopping_{false};
    std::atomic<bool> observer_producer_started_{false};
    std::atomic<uint64_t> observer_producer_ticks_{0};
    std::atomic<int64_t> observer_producer_last_ms_{0};
    void start_observer_producer();
    void stop_observer_producer();
    void observer_producer_loop();
    std::mutex argus_worker_mu_;
    std::condition_variable argus_worker_cv_;
    std::thread argus_worker_thread_;
    std::deque<std::string> argus_worker_queue_;
    std::set<std::string> argus_worker_scheduled_;
    std::set<std::string> argus_worker_reschedule_;
    bool schedule_argus_mission(const std::string &, std::string &);
    void argus_worker_loop();
    void execute_argus_mission(const std::string &);
    struct uncertainty_evidence_entry {
        std::string evidence;
        nlohmann::json receipt;
    };
    struct uncertainty_trigger_request {
        std::string profile_id;
        std::string conversation_id;
        std::string branch_id;
        std::string query;
    };
    mutable std::mutex uncertainty_mu_;
    std::map<std::string, std::deque<uncertainty_evidence_entry>> uncertainty_evidence_;
    std::deque<uncertainty_trigger_request> uncertainty_triggers_;

    struct archive_maintenance_job {
        server_memory_archive::identity id;
        std::string query;
        std::string mirror_dir;
        bool needs_mirror = true;
        bool needs_cold_sweep = true;
    };
    mutable std::mutex archive_maintenance_mu_;
    std::deque<archive_maintenance_job> archive_maintenance_jobs_;
    std::future<void> archive_maintenance_future_;
    std::atomic<bool> archive_maintenance_stopping_{false};
    bool reap_archive_maintenance_locked();
    server_memory_archive::archive::cold_autonomous_cursor archive_autonomous_cursor_;
    int64_t archive_autonomous_due_ms_ = 0;
    int64_t archive_autonomous_age_ms_ = -1;

    std::vector<OTelSpanRecord> otel_spans_;
    // Bounded conversation -> {trace id, last span id} state (oldest evicted).
    struct otel_conversation_ids {
        std::string trace_id;
        std::string last_span_id;
    };
    std::deque<std::pair<std::string, otel_conversation_ids>> otel_conversations_;
    server_otel::id_generator otel_ids_;
    // 1210 - OTel exporter. Spans are queued and flushed by the exporter's own
    // bounded thread, so a slow collector never stalls the span path.
    server_otel::async_exporter otel_exporter_;
    server_otel::resource otel_resource_;
    std::map<std::string, SteeringVectorProfile> svf_profiles_;
    uint64_t steering_generation_ = 0;
    int32_t  steering_n_embd_ = 0;
    int32_t  steering_n_layer_ = 0;
    SssdTelemetrySnapshot sssd_last_;
    std::string sssd_last_rejection_reason_;
    nlohmann::json knapspec_last_ = nlohmann::json{{"enabled", false}};
    mutable std::mutex moe_cache_mu_;
    llama_moe_cache_stats moe_cache_last_{};
    bool moe_cache_present_ = false;
    std::atomic<uint64_t> sssd_requests_{0};
    std::atomic<uint64_t> sssd_transactional_restores_{0};
    std::atomic<uint64_t> sssd_transactional_rejections_{0};
    std::atomic<uint64_t> trajectory_count_{0};
    server_mcp * mcp_host_ = nullptr;
    std::atomic<bool> cpu_embed_indexing_active_{false};
    server_speculative_ext::JacobiLookaheadBuffer lookahead_buf_;
    server_speculative_ext::DecisionMemoCache decision_memo_cache_;
    // 129 - GUI action memo: (UI state, action history) -> last verified action,
    // offered as a draft only. Default off (LLAMA_GUI_ACTION_MEMO).
    server_os_ipc::GuiActionMemo gui_action_memo_{64};
    // 130 - coordinate/selector cache for recurring controls. Default off
    // (LLAMA_UIA_SELECTOR_CACHE); bounded LRU.
    server_os_ipc::UiaSelectorCache uia_selector_cache_{64};
    mutable std::mutex uia_selector_cache_mu_;
    // 131 - parallel action verifier. Default off (LLAMA_ACTION_VERIFY).
    server_os_ipc::ActionVerifier action_verifier_{16};
    // 1138 - WhiFlash per-token routing state: one controller and its last
    // decision per conversation.
    std::map<std::string, server_speculative_ext::whiflash_controller> whiflash_by_conversation_;
    std::map<std::string, server_speculative_ext::WhiFlashRouteDecision> whiflash_last_;

    // Extended runtime tool surface configuration (explicit operator opt-in).
    // Per-session last computer-use observation (unchanged-screen cache fast
    // path). Guarded by state_mu_ via execute_tool_impl's lock.
    struct glance_cache_entry {
        std::string structural_key;
        nlohmann::json result;
    };
    std::map<std::string, glance_cache_entry> last_glance_by_scope_;
    struct frame_cache_entry {
        std::string frame_sha256;
        std::vector<uint8_t> png;
    };
    std::map<std::string, frame_cache_entry> last_frame_by_scope_;
    // 9.4 - per-scope record of which observation was actually supplied to
    // the conversation: the first supply carries the visual representation,
    // later unchanged observations reference the retained observation
    // instead of appending a duplicate. Guarded by observation_mu_ because
    // computer-use I/O no longer holds state_mu_ while it runs (9.2).
    server_visual_consumption::tracker visual_consumption_;

    // Set only after a real model-backed sub-agent backend is available. The
    // default CPU worker is marked available only after its model loads.
    std::atomic<bool> subagent_backend_real_{false};
    // fix17-finish1 (A5): hub-side copy of the host RLM subcall handler, so the
    // Argus reason backend can resolve it at call time (the host installs it at
    // model load, after hub init). Guarded by rlm_subcall_mu_; that mutex is
    // only ever held to copy the std::function out, never across invocation.
    mutable std::mutex rlm_subcall_mu_;
    server_workspace_index::RlmSandbox::LlmSubcallFn rlm_subcall_fn_;
    router_completion_fn single_delegated_fn_;
    // fix17-finish2: router-mode rich delegated handler (see
    // set_router_delegated_completion). Same copy-out discipline as
    // rlm_subcall_fn_: the mutex is never held across invocation.
    mutable std::mutex router_completion_mu_;
    router_completion_fn router_completion_fn_;
    // fix17-review item 3: origin tracking for the two delegated-backend
    // sources. Availability = (single-model handler OR router handler),
    // recomputed on each setter; clearing one source never clears the
    // other (the surviving source's fn is restored into rlm_). Guarded by
    // state_mu_ (both setters already serialize on it via the RLM setter).
    bool single_subcall_installed_ = false;
    bool router_completion_installed_ = false;
    server_workspace_index::RlmSandbox::LlmSubcallFn router_adapter_fn_;
    // fix17-review item 8: bumped whenever a new subcall handler is
    // installed (host model load/reload installs one); presented
    // observations bind to the generation at presentation time.
    std::atomic<uint64_t> backend_generation_{0};
    std::atomic<uint64_t> subagent_spawn_seq_{1};

    // Cached scheduling-backoff state (updated by evaluate_scheduling_backoff).
    mutable std::mutex backoff_mu_;
    nlohmann::json last_backoff_ = nlohmann::json::object();
    uint64_t backoff_evaluations_ = 0;

    // Live agent-orchestration state (Tier 1/2).
    struct orchestration_state {
        server_agent_safety::OmegaClawController budget;
        server_agent_safety::PIVOTRefiner pivot;
        server_agent_safety::SPIRALMCTS mcts;
        server_agent_safety::TokenSpeedFSM speed;
        std::vector<int32_t> trajectory;
        bool initialized = false;

        orchestration_state() : budget(64, 300000) {}
    };
    std::map<std::string, orchestration_state> orchestration_;
    std::atomic<uint64_t> decode_steps_observed_{0};
    std::atomic<uint64_t> decode_memo_hits_{0};
    std::atomic<uint64_t> decode_entropy_alerts_{0};
    std::atomic<uint64_t> decode_fast_forward_hits_{0};
    std::vector<int32_t> live_trajectory_;   // bounded live token trajectory
    server_speculative_ext::spork_tool_prefill_tracker spork_;

    mutable std::mutex early_mu_;
    std::map<std::string, early_dispatch_entry> early_dispatches_;
    std::vector<spork_learned_pattern> spork_learned_patterns_;
    std::atomic<uint64_t> early_dispatched_{0};
    std::atomic<uint64_t> early_reused_{0};
    std::atomic<uint64_t> early_fallback_{0};
    std::atomic<uint64_t> early_probe_dispatched_{0};
    std::atomic<uint64_t> early_probe_hits_{0};
    std::atomic<uint64_t> early_probe_misses_{0};

    // 1178 - streaming tool execution state. The index maps
    // identity + tool + canonical arguments to the dispatcher call ID so a
    // result is consumed by content, exactly once.
    struct early_call_index_entry {
        std::string call_id;
        // Server read-only tools are consumed after the request by the client's
        // /tools call, so they must outlive the request. Runtime-owned hub
        // tools are consumed inside the request and are cancelled at its end.
        bool client_roundtrip = false;
        int64_t submitted_ms = 0;
    };
    mutable std::mutex streaming_mu_;
    std::shared_ptr<server_streaming_tool::dispatcher> streaming_dispatcher_;
    server_streaming_tool::config streaming_config_;
    bool streaming_config_valid_ = false;
    std::map<std::string, early_call_index_entry> streaming_call_index_;
    server_tool_executor server_tool_executor_;
    mutable std::mutex scoped_server_tools_mu_;
    scoped_server_preflight scoped_server_preflight_;
    scoped_server_executor scoped_server_executor_;
    bool scoped_server_tools_available() const;
    bool preflight_scoped_server_tool(const scoped_tool_context &, const std::string &, const nlohmann::json &,
            nlohmann::json &, std::string &);
    nlohmann::json execute_scoped_server_tool(const scoped_tool_context &, const std::string &, const nlohmann::json &);
    bool validate_scoped_macro_review(const scoped_tool_context &, const nlohmann::json &,
            const std::vector<server_skills_runtime::macro_step> &, std::string &);

    // 1153 - last prefill query vector per conversation, bounded.
    struct prefill_query_vector {
        std::string branch_id;
        std::string space_id;
        std::vector<float> values;
        int64_t captured_ms = 0;
        // 1204 - scrub region for this vector while it is resident.
        uint64_t scrub_region = 0;
    };
    mutable std::mutex prefill_mu_;
    std::map<std::string, prefill_query_vector> prefill_query_vectors_;
    // 1204 - resident-state scrub lifecycle. Regions are registered for
    // resident vectors and retired when they are replaced or evicted.
    server_weight_scrubber::scrubber weight_scrubber_;
    mutable std::atomic<uint64_t> prefill_vectors_indexed_{0};
    mutable std::atomic<uint64_t> prefill_cache_hits_{0};
    mutable std::atomic<uint64_t> prefill_backfill_fallbacks_{0};
    std::string prefill_space_id_;
    std::string prefill_last_error_;
    std::string prefill_last_attribution_;
    size_t prefill_last_origin_ranges_ = 0;
};

// Read-only policy query used by the early-dispatch regression test.
bool streaming_tool_is_early_safe(const std::string & name);

} // namespace server_runtime_hub
