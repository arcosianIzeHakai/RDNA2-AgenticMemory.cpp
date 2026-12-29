#pragma once

// 1190 - Argus: persistent self-evolving agentic runtime, v1.
//
// A mission is a durable, bounded unit of multi-role work:
//   manager  - owns mission lifecycle and budgets,
//   planner  - proposes steps / admission candidates,
//   engineer - executes steps,
//   reviewer - alone approves admissions.
//
// Admission evolves state and policy only (memory, skills, procedures), never
// model weights. Every transition is an append-only journal record mirrored
// into an AgentLedger receipt; a snapshot per mission is a replay cache, never
// the source of truth.

#include "server-agent-safety.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace server_argus {

// ---------------------------------------------------------------------------
// Roles and capability ownership
// ---------------------------------------------------------------------------

enum class role : uint8_t {
    manager  = 0,
    planner  = 1,
    engineer = 2,
    reviewer = 3,
};

const char * role_name(role value);
bool parse_role(const std::string & text, role & out);

struct capability {
    bool allowed = false;
    std::string reason;
};

// Capability table for every action. A role outside its capability is refused
// with a reason and the refusal is recorded, never silently ignored.
capability check_capability(role actor, const std::string & action);

// ---------------------------------------------------------------------------
// Mission, proposal and artifact records
// ---------------------------------------------------------------------------

enum class mission_state : uint8_t {
    planned   = 0,
    running   = 1,
    reviewing = 2,
    completed = 3,
    rejected  = 4,
    aborted   = 5,
    bounded   = 6,
};

const char * mission_state_name(mission_state value);
bool mission_state_terminal(mission_state value);

enum class proposal_kind : uint8_t {
    memory    = 0,
    skill     = 1,
    procedure = 2,
};

const char * proposal_kind_name(proposal_kind value);
bool parse_proposal_kind(const std::string & text, proposal_kind & out);

enum class proposal_state : uint8_t {
    staged    = 0,
    reviewing = 1,
    approved  = 2,
    admitted  = 3,
    rejected  = 4,
};

const char * proposal_state_name(proposal_state value);

struct budgets {
    // All caps are opt-in only: 0 means unlimited (no arbitrary cap).
    int     max_steps   = 0;
    int64_t max_wall_ms = 0;
    int64_t max_tokens  = 0;
    std::vector<std::string> allowed_tools;

    bool tool_allowed(const std::string & tool) const;
};

nlohmann::json budgets_to_json(const budgets & value);
bool budgets_from_json(const nlohmann::json & value, budgets & out, std::string & error);

// Single server-side member prompt builder (frozen contract): role/objective,
// constraints (preset identity, budget opt-ins), full seeded source, archive
// excerpts by scope, prior member outputs, tool-access statement and the
// output contract. The exact returned string is recorded per member.
struct member_prompt_parts {
    std::string role;
    std::string objective;
    std::string constraints;
    std::string source;             // full seeded source; never clipped server-side
    std::string archive_excerpts;
    std::string prior_outputs;
    std::string tool_access;
    std::string output_contract;
    std::string model;
    std::string preset;
    std::string actor;              // user | main_model | hud | trigger
    budgets     bounds;
};
std::string build_member_prompt(const member_prompt_parts & parts);

// ---------------------------------------------------------------------------
// Sub-missions (1190 - bounded mission trees)
//
// A mission may spawn sub-missions, but a tree can never run away: the root
// mission owns one tree budget, depth is bounded, and a mission can never
// spawn itself or an ancestor (checked by id and by normalized goal). Every
// spawn, return and promotion is an append-only journal record, so a crash is
// replayed instead of guessed. Hitting any bound returns a clean refusal to
// the parent - it never aborts the process and never recurses unbounded.
// ---------------------------------------------------------------------------

struct tree_budgets {
    // Depth of the root is 0; a child has parent depth + 1. max_depth is the
    // deepest allowed mission, so 3 means root plus three nested levels.
    int     max_depth         = 3;
    // Total missions in the tree, the root included.
    int     max_missions      = 16;
    // Total steps and tokens across every mission of the tree, finished
    // missions included: a spawn/complete/spawn loop still terminates.
    // Opt-in only: 0 means unlimited (no arbitrary cap).
    int64_t max_total_steps   = 0;
    int64_t max_total_tokens  = 0;
    // Wall clock of the whole tree, measured from the root's start.
    int64_t max_total_wall_ms = 0;
};

// Absolute ceiling: even a configured depth cannot exceed this, so a replay
// of hostile state can never walk an unbounded chain.
inline constexpr int max_supported_mission_depth = 32;

nlohmann::json tree_budgets_to_json(const tree_budgets & value);
bool tree_budgets_from_json(const nlohmann::json & value, tree_budgets & out, std::string & error);

// Goal identity for cycle detection: trimmed, lowercased, whitespace runs
// collapsed to one space.
std::string normalize_goal(const std::string & goal);

struct step_record {
    int         index       = 0;
    role        actor       = role::engineer;
    std::string action;
    std::string tool;
    std::string output;
    int64_t     tokens      = 0;
    int64_t     at_unix_ms  = 0;
    // 1190 - sweep role records: the exact prompt the role agent received, the
    // model reference that ran it and the government it belongs to. Plain
    // mission steps leave these empty and keep their old shape.
    std::string input;
    std::string model;
    std::string government_id;
    std::string government_name;
    bool        ok          = true;
    std::string error;
    bool        vision_capable = false;
};

struct review_record {
    bool        deterministic_ok = false;
    bool        verification_ok  = false;
    bool        approved         = false;
    std::string model_verdict;     // approve | reject | abstain | unavailable | disabled
    std::vector<std::string> checks;
    std::string reason;
};

struct proposal {
    std::string    id;
    std::string    mission_id;
    proposal_kind  kind       = proposal_kind::memory;
    role           author     = role::planner;
    std::string    name;
    nlohmann::json content    = nlohmann::json::object();
    nlohmann::json evidence   = nlohmann::json::object();
    std::string    content_sha256;
    proposal_state state      = proposal_state::staged;
    review_record  review;
    bool           verified   = false;
    std::string    verification_detail;
    std::string    decision_reason;
    int64_t        created_unix_ms = 0;
    int64_t        decided_unix_ms = 0;
};

struct artifact {
    std::string    id;
    std::string    proposal_id;
    std::string    mission_id;
    proposal_kind  kind    = proposal_kind::memory;
    std::string    name;
    nlohmann::json content = nlohmann::json::object();
    nlohmann::json evidence = nlohmann::json::object();
    std::string    content_sha256;
    int64_t        admitted_unix_ms = 0;
};

struct steer_note {
    std::string note_id;
    std::string mission_id;
    std::string target;
    std::string text;
    std::string source; // "voice" | "text"
    int64_t     queued_unix_ms = 0;
    int64_t     applied_unix_ms = 0;
    int         applied_at_step = -1;
    bool        applied = false;
};

struct mission {
    std::string  id;
    std::string  goal;
    mission_state state = mission_state::planned;
    budgets      bounds;
    std::vector<step_record> steps;
    std::vector<std::string> proposal_ids;
    int64_t      tokens_used      = 0;
    int64_t      created_unix_ms  = 0;
    int64_t      started_unix_ms  = 0;
    int64_t      finished_unix_ms = 0;
    std::string  stop_reason;
    // 1190 - campaign link: the sweep run that opened this mission.
    std::string  run_id;
    // The mission and its Round Table are one durable workflow. Contains the
    // explicitly selected members and their actual execution/review records.
    nlohmann::json round_table = nlohmann::json::object();
    // 1190 - submission tree. Empty parent_id is a root mission; root_id is
    // empty only for a root (a child always names its root).
    std::string  parent_id;
    std::string  root_id;
    int          depth           = 0;
    tree_budgets tree;           // the root's budget, mirrored on every mission
    bool         returned        = false;
    bool         promoted        = false;
    std::string  return_reason;
    std::string  promotion_summary;
    int64_t      returned_unix_ms = 0;
    int64_t      promoted_unix_ms = 0;
    std::vector<steer_note> steering_queue;
    std::vector<steer_note> steering_applied;
};

struct action_result {
    bool          ok = false;
    bool          refused = false;
    std::string   reason;
    std::string   mission_id;
    std::string   proposal_id;
    std::string   artifact_id;
    std::string   government_id;
    std::string   run_id;
    std::string   run_state;
    mission_state state = mission_state::planned;
    // Submission context: filled for a spawned mission and for a refusal
    // returned to its parent.
    std::string   parent_id;
    std::string   root_id;
    int           depth = 0;
};

nlohmann::json mission_to_json(const mission & value);
nlohmann::json proposal_to_json(const proposal & value, bool include_content = true);
nlohmann::json artifact_to_json(const artifact & value, bool include_content = true);

// ---------------------------------------------------------------------------
// Governments (1190)
//
// A government is a durable, user-defined cabinet: bounded slots (each with a
// governance kind and the role that owns it), an agenda per role and a roster
// mapping every slotted role to the model reference that runs it. Governments
// are persisted in the same append-only Argus journal as missions and are
// replayed on open.
// ---------------------------------------------------------------------------

enum class slot_kind : uint8_t {
    military   = 0,
    economic   = 1,
    diplomatic = 2,
    wildcard   = 3,
};

const char * slot_kind_name(slot_kind value);
bool parse_slot_kind(const std::string & text, slot_kind & out);

struct slot {
    slot_kind kind  = slot_kind::wildcard;
    role      owner = role::manager;
};

// One roster seat: the model reference plus whether that model can accept
// images. The flag is configured explicitly or derived by the hub from the
// model's mmproj/clip metadata; it defaults to false and its absence is never
// an error.
struct roster_entry {
    std::string model;
    bool        vision_capable = false;
};

struct government {
    std::string                id;
    std::string                name;
    std::vector<slot>          slots;
    nlohmann::json             agendas = nlohmann::json::object(); // role -> instruction text
    std::map<role, roster_entry> roster;                            // role -> model seat
    // Optional designated vision reviewer. Empty means "the first
    // vision-capable model in the selected governments"; it is never required.
    std::string                vision_model;
    int64_t                    created_unix_ms = 0;
    int64_t                    updated_unix_ms = 0;
};

nlohmann::json government_to_json(const government & value);
bool government_from_json(const nlohmann::json & value, government & out, std::string & error);

// Validation shared by the runtime, the HTTP surface and the durable replay:
// one manager in the roster and at most one manager-owned slot, 1..4 slots,
// unique slot kinds, non-empty model references and a roster entry for every
// slotted role.
bool validate_government(const government & value, std::string & error);

// Built-in presets seeded once into a fresh durable store:
//   council     - all four roles, one per slot kind
//   triumvirate - planner, engineer and reviewer slots; the manager leads
//   autocracy   - the manager holds the single wildcard slot
std::vector<government> preset_governments();

// Roles a government executes, in plan order (the manager's slot first, then
// the remaining slots in declaration order, each role once).
struct government_role_plan {
    role        actor;
    std::string model;
    bool        vision_capable = false;
};
std::vector<government_role_plan> government_plan(const government & value);

// Reserved roster reference for the CPU small-reasoning helper. The helper
// is never an Argus/board/sweep member: the production hub sweep backend
// refuses this reference explicitly at load/available/query. The scripted
// test backend may still resolve it as a fixture seat.
inline constexpr const char * cpu_helper_model_reference = "cpu_small_reasoning";

// Unique model references a selected government set needs, in first-use order.
// A model shared by governments or roles counts once.
std::vector<std::string> distinct_models(const std::vector<government> & selected);

// ---------------------------------------------------------------------------
// Durable journal record
// ---------------------------------------------------------------------------

struct journal_record {
    uint64_t       seq        = 0;
    int64_t        at_unix_ms = 0;
    std::string    type;
    std::string    mission_id;
    std::string    role;
    nlohmann::json payload    = nlohmann::json::object();
    std::string    prev_hash;
    std::string    hash;
};

// ---------------------------------------------------------------------------
// Role reasoning backend
// ---------------------------------------------------------------------------

// Returns false with `error` when the backend cannot answer. `tokens` is the
// number of tokens the answer consumed (exact for scripted backends, estimated
// for the CPU model worker, which does not report usage).
using reason_fn = std::function<bool(role actor, const std::string & prompt,
        std::string & output, int64_t & tokens, std::string & error)>;

// Deterministic, model-free backend for tests: one canned answer per role.
class scripted_backend {
public:
    void set_response(role actor, const std::string & response, int64_t tokens = 1);
    void clear();
    reason_fn function();
    size_t calls(role actor) const;

private:
    struct answer {
        std::string text;
        int64_t     tokens = 1;
        size_t      calls  = 0;
    };
    std::map<role, answer> answers_;
};

// Verification of an admission candidate. Returns true when the probe passed
// and fills `detail` either way.
using verification_fn = std::function<bool(const proposal & candidate, std::string & detail)>;
using clock_fn = std::function<int64_t()>;

// ---------------------------------------------------------------------------
// Sweep execution (1190)
//
// A sweep runs one government at a time: the main model is unloaded once, then
// for each government and each role of its plan the role's model is loaded,
// queried, the answer is saved durably, and the model is unloaded; finally the
// main model is restored - also after a failure.
//
// The hardware rule (one GPU model resident at a time) is enforced by this
// base class, not by good faith: load() fails while another model is resident
// (including the main model before unload_main succeeds), unload() must name
// the resident model, and the CPU helper is invisible here, so a sweep can
// never unload it.
// ---------------------------------------------------------------------------

// A bounded image input for one sweep. The runtime never reads the file; it
// validates the declared bounds and records the hash in the journal.
struct sweep_image {
    std::string path;
    std::string media_type;
    uint64_t    bytes = 0;
    std::string sha256;
    bool empty() const { return path.empty(); }
};
inline constexpr uint64_t max_sweep_image_bytes = 8ull * 1024 * 1024;

class sweep_backend {
public:
    virtual ~sweep_backend() = default;

    bool load(const std::string & model, std::string & error);
    bool query(const std::string & prompt, role actor, std::string & answer, std::string & error);
    bool query_image(const sweep_image & image, const std::string & prompt, role actor,
            std::string & answer, std::string & error);
    bool unload(const std::string & model, std::string & error);
    bool unload_main(std::string & error);
    bool restore_main(std::string & error);

    // True when the model reference can actually be resolved. Sharing a model
    // between governments or roles never makes it unavailable.
    virtual bool available(const std::string & model, std::string & error) const;
    // Whether the model can accept images. The hub derives this from the
    // model's mmproj/clip metadata when it knows it; unknown is false, never
    // an error.
    virtual bool vision_capable(const std::string & model, std::string & error) const;

    const std::string & resident_model() const { return resident_model_; }
    bool main_resident() const { return main_resident_; }

protected:
    virtual bool load_impl(const std::string & model, std::string & error) = 0;
    virtual bool query_impl(const std::string & prompt, role actor, std::string & answer,
            std::string & error) = 0;
    virtual bool query_image_impl(const sweep_image & image, const std::string & prompt, role actor,
            std::string & answer, std::string & error) {
        (void) image; (void) prompt; (void) actor; (void) answer;
        error = "the sweep backend has no image query path";
        return false;
    }
    virtual bool unload_impl(const std::string & model, std::string & error) = 0;
    virtual bool unload_main_impl(std::string & error) = 0;
    virtual bool restore_main_impl(std::string & error) = 0;

private:
    std::string resident_model_;
    bool        main_resident_ = true;
};

// Deterministic backend for tests: records every event in order and answers
// per role. A failure can be scripted per role, per model or for the main
// model transitions.
class scripted_sweep_backend : public sweep_backend {
public:
    struct answer {
        std::string text;
        int64_t     tokens = 1;
        bool        fail   = false;
        std::string error  = "scripted query failure";
    };

    void set_answer(role actor, const std::string & text, int64_t tokens = 1);
    void set_failure(role actor, const std::string & error = "scripted query failure");
    // Vision scripting: models that can accept images and the answer an image
    // query returns. Without a scripted image answer the image query fails.
    void set_vision_capable(const std::vector<std::string> & models);
    void set_image_answer(const std::string & text, int64_t tokens = 1);
    void set_image_failure(const std::string & error = "scripted image query failure");
    void fail_load(const std::string & model, const std::string & error = "scripted load failure");
    void fail_unload(const std::string & model, const std::string & error = "scripted unload failure");
    void fail_main(const std::string & error = "scripted main failure");
    void set_unavailable(const std::vector<std::string> & models);
    void set_cpu_helper_model(const std::string & model);
    void set_main_model(const std::string & model);
    void on_query(std::function<void(const std::string & model, role actor)> fn);

    const std::vector<std::string> & events() const { return events_; }
    size_t count(const std::string & event) const;
    size_t count_prefix(const std::string & prefix) const;
    size_t unavailable_checks() const { return unavailable_checks_; }
    const std::vector<std::string> & answers_log() const { return answers_log_; }

protected:
    bool load_impl(const std::string & model, std::string & error) override;
    bool query_impl(const std::string & prompt, role actor, std::string & answer,
            std::string & error) override;
    bool query_image_impl(const sweep_image & image, const std::string & prompt, role actor,
            std::string & answer, std::string & error) override;
    bool unload_impl(const std::string & model, std::string & error) override;
    bool unload_main_impl(std::string & error) override;
    bool restore_main_impl(std::string & error) override;
    bool available(const std::string & model, std::string & error) const override;
    bool vision_capable(const std::string & model, std::string & error) const override;

private:
    std::map<role, answer> answers_;
    std::set<std::string>  unavailable_;
    std::set<std::string>  vision_models_;
    answer                 image_answer_;
    bool                   has_image_answer_ = false;
    std::map<std::string, std::string> load_failures_;
    std::map<std::string, std::string> unload_failures_;
    std::string main_failure_;
    std::string cpu_helper_model_;
    std::string main_model_;
    std::function<void(const std::string &, role)> on_query_;
    std::vector<std::string> events_;
    std::vector<std::string> answers_log_;
    mutable size_t unavailable_checks_ = 0;
};

// ---------------------------------------------------------------------------
// Sweep run records
// ---------------------------------------------------------------------------

enum class run_state : uint8_t {
    running   = 0,
    completed = 1,
    failed    = 2,
    aborted   = 3,
};

const char * run_state_name(run_state value);
bool run_state_terminal(run_state value);

struct sweep_role_record {
    int         index = 0;
    role        actor = role::manager;
    std::string model;
    std::string prompt;
    std::string answer;
    bool        ok = false;
    std::string error;
    int64_t     tokens = 0;
    bool        vision_capable = false;
    bool        handoff = false;
};

struct sweep_government_record {
    std::string  government_id;
    std::string  government_name;
    std::string  mission_id;
    bool         ok = false;
    std::string  error;
    std::vector<sweep_role_record> roles;
};

struct sweep_options {
    bool continue_on_error = false;
    int  max_governments  = 4;
};

struct sweep_run {
    std::string  id;
    std::string  prompt;
    std::vector<std::string> government_ids;
    sweep_options options;
    run_state    state = run_state::running;
    std::vector<sweep_government_record> governments;
    std::vector<std::string> models; // distinct model references needed
    sweep_image  image;             // optional bounded image input
    int64_t      created_unix_ms  = 0;
    int64_t      started_unix_ms  = 0;
    int64_t      finished_unix_ms = 0;
    std::string  stop_reason;
    bool         main_unloaded = false;
    bool         main_restored = false;
    std::string  main_error;
};

nlohmann::json sweep_run_to_json(const sweep_run & value);

// ---------------------------------------------------------------------------
// Durable Argus runtime
// ---------------------------------------------------------------------------

class runtime {
public:
    runtime();
    ~runtime();
    runtime(const runtime &) = delete;
    runtime & operator=(const runtime &) = delete;

    // Opens (or creates) the store under `dir`: journal.jsonl, snapshots/,
    // artifacts.jsonl and receipts.jsonl (AgentLedger). Replays the journal on
    // top of the snapshots and fails closed on a malformed or tampered chain.
    bool open(const std::string & dir, std::string * error = nullptr);
    // Refresh a stale process view before taking ownership of triggered work.
    // No live local sweep is interrupted to perform the refresh.
    bool refresh_if_stale(std::string * error = nullptr);
    bool is_open() const;
    void close();

    // Installed by the hub to reach the CPU small-reasoning worker; tests use
    // scripted_backend::function().
    void set_reason_backend(reason_fn fn);
    void clear_reason_backend();
    // Admission verification callbacks (procedure dry-run, skill probe).
    void set_procedure_dry_run(verification_fn fn);
    void set_skill_probe(verification_fn fn);
    // Optional reviewer model verdict on top of the deterministic checks.
    void set_model_verdict(bool enabled);
    // 1257 - definition-of-done completion gate. Consulted before an artifact
    // is promoted and before a mission is marked completed; returns false with
    // a reason when a declared DoD is unverified. Empty = no gate.
    using completion_gate_fn = std::function<bool(const std::string & task_id, std::string & reason)>;
    void set_completion_gate(completion_gate_fn fn);
    // Re-runs the completion decision for every open mission whose proposals
    // are all decided. Called when the DoD revision changes so a mission that
    // was blocked at admission does not stay `running` forever. Returns the
    // number of missions that became terminal.
    size_t recheck_decided_missions();
    // Deterministic time seam for the wall-clock bound.
    void set_clock(clock_fn fn);
    void set_max_artifact_bytes(size_t bytes);
    // 1190 - sweep seam and bounds. The backend must outlive the run; the hub
    // installs its model-loader backend around one synchronous run.
    void set_sweep_backend(sweep_backend * backend);
    void set_sweep_budgets(const budgets & bounds);
    void set_sweep_limits(int max_governments_per_run);

    // Mission lifecycle (manager).
    action_result start_mission(role actor, const std::string & goal, const budgets & bounds,
            const std::string & run_id = std::string(),
            const nlohmann::json & round_table = nlohmann::json::object());
    bool pause_round_table(role actor, const std::string & mission_id, bool paused, std::string & error);
    action_result abort_mission(role actor, const std::string & mission_id, const std::string & reason);
    // Spawn one bounded sub-mission under `parent_id`. `requested_id` is
    // optional (the runtime generates one when empty); `narrow` may only
    // shrink the root's tree budget for the new mission and its descendants.
    // A refusal is clean: the parent keeps its state and the reason says
    // which bound was hit.
    action_result spawn_mission(role actor, const std::string & parent_id, const std::string & goal,
            const budgets & bounds, const std::string & requested_id = std::string(),
            const std::optional<tree_budgets> & narrow = std::nullopt);
    // JSON form for the HTTP surface: validates its own input and never
    // throws on malformed mission JSON.
    action_result spawn_mission_json(role actor, const std::string & parent_id,
            const nlohmann::json & value);
    // Accept a returned sub-mission's outcome into its parent's record.
    action_result promote_mission(role actor, const std::string & mission_id,
            const std::string & summary);
    // One tree's budget is the root's; the hub seeds it from the argus config.
    void set_tree_budgets(const tree_budgets & bounds);
    tree_budgets get_tree_budgets() const;
    // Internal trigger worker publication. The host verifies the scoped archive
    // receipt before calling this; it is not exposed as a client operation.
    action_result finish_trigger_mission(const std::string & mission_id, const std::string & dispatch_id,
            const std::string & receipt_source, const std::string & worker_state,
            const std::string & reason, int64_t tokens);
    // Engineer executes one bounded step.
    action_result step(role actor, const std::string & mission_id, const std::string & tool,
            const nlohmann::json & args = nlohmann::json::object());
    // Non-destructive mid-run steering queue (injected at next step boundary).
    nlohmann::json steer_mission(const std::string & mission_id, const std::string & text,
            const std::string & source = "voice");
    nlohmann::json steer_status(const std::string & mission_id) const;
    // Planner stages an admission candidate; it is not usable yet.
    action_result propose(role actor, const std::string & mission_id, proposal_kind kind,
            const std::string & name, const nlohmann::json & content,
            const nlohmann::json & evidence);
    // Reviewer runs deterministic checks + verification (+ optional model verdict).
    action_result review(role actor, const std::string & proposal_id);
    // Manager admits an approved proposal into the durable artifact store or
    // rejects it with a reason.
    action_result admit(role actor, const std::string & proposal_id);
    action_result reject(role actor, const std::string & proposal_id, const std::string & reason);

    // Government registry (1190). CRUD is manager-owned; reads are open to
    // every role. Every mutation is journaled and replayed on open.
    action_result government_create(role actor, const government & value);    action_result government_update(role actor, const government & value);
    action_result government_delete(role actor, const std::string & id);
    action_result government_clone(role actor, const std::string & source_id,
            const std::string & new_id, const std::string & new_name);
    bool get_government(const std::string & id, government & out) const;
    std::vector<government> governments() const;
    nlohmann::json government_json(const std::string & id) const;
    nlohmann::json governments_json() const;

    // Multi-government round-table sweep (1190). run_start is synchronous on
    // the calling thread; run_abort may be called from another thread (or a
    // backend callback) and is observed between roles.
    action_result run_start(role actor, const std::string & prompt,
            const std::vector<std::string> & government_ids, const sweep_options & options,
            const sweep_image & image = sweep_image());
    action_result run_abort(role actor, const std::string & run_id, const std::string & reason);
    bool get_run(const std::string & id, sweep_run & out) const;
    std::vector<sweep_run> runs() const;
    nlohmann::json run_json(const std::string & id) const;
    nlohmann::json runs_json() const;
    // Bounded per-government/per-role visibility for the dashboard: only roles
    // that actually executed appear, never a staged roster reference.
    nlohmann::json visibility_json(size_t max_governments = 6, size_t max_roles = 8,
            size_t max_chars = 2048) const;

    // Read-only views.
    bool get_mission(const std::string & id, mission & out) const;
    bool commit_round_table(const std::string & mission_id, const nlohmann::json & state,
            const std::optional<step_record> & step, bool complete, std::string & error);
    // Native consult/review records are evidence transcripts, not DoD-gated
    // Round Table executions: journal the completed state without the
    // Round Table criteria/verdict gate (which remains for real missions).
    bool commit_native_completed(const std::string & mission_id, const nlohmann::json & state, std::string & error);
    bool get_proposal(const std::string & id, proposal & out) const;
    // Only admitted artifacts are reachable here; a staged proposal is invisible.
    bool find_artifact(proposal_kind kind, const std::string & name, artifact & out) const;
    bool get_artifact(const std::string & id, artifact & out) const;
    std::vector<mission> missions() const;
    std::vector<proposal> proposals() const;
    std::vector<artifact> artifacts() const;
    nlohmann::json status_json() const;
    nlohmann::json mission_json(const std::string & id) const;
    nlohmann::json proposal_json(const std::string & id) const;

    uint64_t journal_records() const;
    size_t receipt_count() const;
    std::string receipts_path() const;
    std::string journal_path() const;
    std::string artifacts_path() const;
    std::string last_error() const;

private:
    bool open_locked(const std::string & dir, bool reconcile_runs, std::string * error);
    bool journal_tip_matches_locked(std::string & error) const;
    // Appends one journal record, applies it, writes the mission snapshot and
    // mirrors it into the AgentLedger receipt.
    bool append_and_apply(const std::string & type, const std::string & mission_id,
            role actor, const nlohmann::json & payload, std::string & error);
    void apply_record(const journal_record & record);
    bool write_snapshot(const std::string & mission_id, std::string & error);
    void append_receipt(const journal_record & record);
    void record_refusal(role actor, const std::string & action, const std::string & reason);
    action_result refused_result(role actor, const std::string & action,
            const capability & cap) const;

    bool check_schema_locked(const proposal & candidate, std::string & error) const;
    bool check_provenance_locked(const proposal & candidate, std::string & error) const;
    bool check_duplicate_locked(const proposal & candidate, std::string & error) const;
    bool check_bounds_locked(const proposal & candidate, std::string & error) const;
    bool run_verification_locked(const proposal & candidate, std::string & detail) const;
    std::string model_verdict_locked(const proposal & candidate, int64_t & tokens);

    void finish_mission_if_decided_locked(const std::string & mission_id);
    // Shared body of the spawn entry points; the caller already holds mutex_.
    action_result spawn_mission_locked(role actor, const std::string & parent_id,
            const std::string & goal, const budgets & bounds, const std::string & requested_id,
            const std::optional<tree_budgets> & narrow);
    // A terminal sub-mission returns to its parent exactly once. Called after
    // every terminal transition; a crash between the two records is repaired
    // by reconcile_submissions_locked on the next open.
    void finish_submission_locked(const std::string & mission_id);
    // Walks the parent chain with a visited set and a hard cap. Returns false
    // on a broken or cyclic chain (never loops).
    bool ancestor_chain_locked(const std::string & mission_id,
            std::vector<std::string> & ancestors) const;
    // Aggregate of one tree, derived from the durable mission map (no extra
    // counter can drift): missions, steps and tokens.
    struct tree_usage {
        int     missions = 0;
        int64_t steps    = 0;
        int64_t tokens   = 0;
    };
    tree_usage tree_usage_locked(const std::string & root_id) const;
    // The tree bound that already blocks work on `target`, or empty. When
    // `at_limit_is_hit` is false, reaching the limit exactly is still allowed
    // (used after a step was recorded, so the last permitted step completes).
    std::string tree_bound_locked(const mission & target, bool at_limit_is_hit = true) const;
    // Crash repair: returns terminal children, bounds orphans and cycles, and
    // is bounded by the number of missions, never recursing.
    void reconcile_submissions_locked();
    // Presets are seeded once per store (a marker record makes a user deletion
    // stay deleted across reloads).
    bool seed_presets_locked(std::string & error);
    void reconcile_runs_locked();
    nlohmann::json visibility_locked(size_t max_governments, size_t max_roles,
            size_t max_chars) const;
    bool append_unlocked(const std::string & type, const std::string & mission_id, role actor,
            const nlohmann::json & payload, std::string & error);
    bool abort_requested_unlocked(const std::string & run_id);

    mutable std::mutex mutex_;
    bool open_ = false;
    bool journal_lock_held_ = false;
    std::string dir_;
    std::string journal_path_;
    std::string snapshot_dir_;
    std::string artifacts_path_;
    std::string receipts_path_;
    uint64_t journal_seq_ = 0;
    std::string last_hash_;
    std::map<std::string, mission> missions_;
    std::map<std::string, proposal> proposals_;
    std::map<std::string, artifact> artifacts_;
    std::map<std::string, government> governments_;
    std::map<std::string, sweep_run> runs_;
    std::set<std::string> abort_requests_;
    uint64_t run_serial_ = 0;
    bool presets_seeded_ = false;
    std::map<std::string, uint64_t> snapshot_seq_;
    server_agent_safety::AgentLedger receipts_;
    reason_fn reason_;
    completion_gate_fn completion_gate_;
    verification_fn skill_probe_;
    verification_fn procedure_dry_run_;
    clock_fn clock_;
    sweep_backend * sweep_backend_ = nullptr;
    budgets sweep_budgets_;
    tree_budgets tree_budgets_;
    int max_governments_per_run_ = 4;
    bool model_verdict_ = false;
    size_t max_artifact_bytes_ = 64 * 1024;
    std::string last_error_;
};

} // namespace server_argus
