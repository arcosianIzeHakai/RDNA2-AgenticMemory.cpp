#pragma once

#include "nlohmann/json.hpp"

#include <cstdint>
#include <cstddef>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace server_argument_domain { class resolver; }

namespace server_agent_safety {

// ---------------------------------------------------------------------------
// 1. Transparent Two-Pass Execution (TTPE) + Sound Byte-Level GBNF Generators
// ---------------------------------------------------------------------------

enum class ttpe_pass : uint8_t {
    pass1_envelope  = 1,
    pass2_arguments = 2,
    completed       = 3
};

struct ttpe_state {
    ttpe_pass pass = ttpe_pass::pass1_envelope;
    std::vector<std::string> allowed_tools;
    std::string selected_tool;
    std::string active_gbnf;
    nlohmann::json tool_schemas;

    bool begin_pass1(const std::vector<std::string> & tools, const nlohmann::json & schemas = nlohmann::json());
    bool on_tool_name_selected(const std::string & tool_name, std::string * error = nullptr);
    bool complete(std::string * error = nullptr);
};

// Generates exact GBNF constraining Pass 1 envelope {"name":"<enum>", "arguments":
// or full Pass 2 schema-constrained GBNF when include_pass2_full_schema == true.
// A domain resolver (1133) narrows path/enum arguments to real filesystem and
// live-state domains; null keeps the generic schema rules.
std::string generate_tool_envelope_gbnf(
        const std::vector<std::string> & tool_names,
        bool include_pass2_full_schema = false,
        const nlohmann::json & tool_schemas = nlohmann::json(),
        server_argument_domain::resolver * domain_resolver = nullptr);

// Generates a prefix-trie compressed GBNF grammar over allowed filesystem paths.
std::string build_filesystem_trie_gbnf(const std::vector<std::string> & paths);
std::string build_filesystem_trie_gbnf(const std::vector<std::string> & paths,
        const std::string & root_rule, const std::string & node_prefix);

// Argument-domain grammar for one JSON string property (1133): exact paths,
// open directory prefixes with a free-form filename, or live enum literals.
// Paths and enum values must already be JSON-escaped.
std::string build_argument_domain_gbnf(const std::string & rule_name,
        const std::vector<std::string> & exact_paths,
        const std::vector<std::string> & open_dirs,
        const std::vector<std::string> & enum_values);

// ---------------------------------------------------------------------------
// 2. AST & JSON-Schema Pre-Execution Validator + VIGIL Auto-Repair
// ---------------------------------------------------------------------------

struct vigil_diagnostic {
    std::string field_path;
    std::string code;
    std::string message;
    std::string repair_hint;
    bool auto_repaired = false;
    nlohmann::json repaired_value;
};

struct validation_result {
    bool valid = false;
    bool repaired = false;
    nlohmann::json repaired_args;
    std::vector<vigil_diagnostic> diagnostics;
};

validation_result validate_and_repair_tool_args(
        const nlohmann::json & schema,
        const nlohmann::json & args,
        const std::string & sandbox_root = "",
        bool allow_outside_sandbox = false);

// Strict pre-dispatch validation. Unlike the repair path above, this never
// coerces arguments and rejects schemas with unsupported validation keywords.
validation_result validate_tool_args_strict(
        const nlohmann::json & schema,
        const nlohmann::json & args,
        const std::string & sandbox_root = "");

validation_result validate_code_ast(
        const std::string & language,
        const std::string & code);

// ---------------------------------------------------------------------------
// 3. CRepair + TwoKeyGate + LoopCircuitBreaker (PRUNETIR) + CoTPrunerMGP
// ---------------------------------------------------------------------------

enum class crepair_phase : uint8_t {
    detect    = 0,
    repair    = 1,
    verify    = 2,
    completed = 3
};

class CRepairSession {
public:
    crepair_phase phase() const noexcept { return phase_; }
    const std::string & defect_summary() const noexcept { return defect_; }
    const std::string & repair_summary() const noexcept { return repair_; }
    bool verification_passed() const noexcept { return verified_; }

    bool report_defect(const std::string & defect, std::string * error = nullptr);
    bool apply_repair(const std::string & repair_note, std::string * error = nullptr);
    bool run_verification(bool passed, const std::string & evidence, std::string * error = nullptr);
    bool finalize(std::string * error = nullptr);

private:
    crepair_phase phase_ = crepair_phase::detect;
    std::string defect_;
    std::string repair_;
    std::string verification_evidence_;
    bool verified_ = false;
};

// Live-dispatch gate for explicit, model/user supplied repair candidates.
// An AST rejection may mint a short-lived opaque ticket. A follow-up call must
// present that ticket and may change only the `code` field; the original MCP
// schema and AST are revalidated before the ticket is consumed.
class CRepairDispatchGate {
public:
    using clock = std::chrono::steady_clock;
    // Optional bounded model-assisted rewrite: language, rejected code,
    // defect code -> corrected code. Empty result means "no proposal".
    using repair_generator = std::function<std::string(
            const std::string & language, const std::string & code, const std::string & defect)>;

    // `scope` must uniquely identify the registered tool (for example
    // server_name + "/" + tool_name). `dispatch_args` contains the original,
    // ticket-free arguments on success. `receipt` is safe to return to client.
    bool preflight(const std::string & scope, const nlohmann::json & schema,
            const nlohmann::json & args, nlohmann::json & dispatch_args,
            nlohmann::json & receipt, clock::time_point now = clock::now());

    // Execution feedback: a dispatched code call that failed at runtime opens
    // the same bounded repair chain with a sanitized, bounded diagnostic.
    // `execution` carries {ok, exit_code, timed_out, output|stderr}. Returns
    // true when the execution is accepted; false when a repair ticket is
    // issued (receipt) or the execution-repair budget is exhausted.
    bool postflight(const std::string & scope, const nlohmann::json & schema,
            const nlohmann::json & args, const nlohmann::json & execution,
            nlohmann::json & receipt, clock::time_point now = clock::now());

    static bool supports_code_repair(const nlohmann::json & schema);
    static nlohmann::json client_schema(const nlohmann::json & schema);
    void set_repair_generator(repair_generator fn);
    void clear();

private:
    // Detect -> Repair -> Verify on one bounded candidate set. Deterministic
    // transforms run first, then at most one model proposal. Every candidate is
    // revalidated by the same strict schema and AST checks as a caller-supplied
    // repair; a candidate that does not pass is never dispatched.
    bool attempt_autonomous_repair(const nlohmann::json & schema, const nlohmann::json & args,
            nlohmann::json & repaired_args, nlohmann::json & receipt) const;
    struct pending_repair {
        std::string scope;
        std::string schema_hash;
        std::string stable_args_hash;
        std::string original_code;
        std::string language;
        std::string defect;
        CRepairSession session;
        clock::time_point created_at{};
        int attempts = 0;
        bool in_progress = false;
    };
    mutable std::mutex mutex_;
    std::map<std::string, pending_repair> pending_;
    // Execution-failure rounds per stable call (scope + non-code arguments),
    // so a repair that keeps failing at runtime is bounded too.
    std::map<std::string, std::pair<int, clock::time_point>> execution_rounds_;
    repair_generator repair_generator_;
};

struct two_key_status {
    bool destructive = false;
    bool authorized  = false;
    int confirmations = 0;
    // 1268 - a grant (human key or owner token) is distinguished from a
    // model-derived second proposal: the proposal is never a grant itself.
    bool granted = false;
    bool model_proposed = false;
    bool proposal_matches = false;
    std::string origin; // "owner", "human_keys", "model_second_key" or "none"
    std::string reason;
};

// An independently model-derived second proposal for one scoped action. The
// digest is the model's own proposed action+arguments, hashed by the caller;
// it is compared byte-exactly with the digest of the call about to run, so a
// proposal for a different action can never authorize this one.
struct model_second_key {
    std::string model_id;
    std::string principal_id;
    std::string proposal_sha256;
};

class TwoKeyGate {
public:
    static constexpr size_t max_records = 4096;
    static bool is_destructive_action(const std::string & action, const std::string & target = "");

    // The exact scoped identity a proposal must match at consume time.
    static std::string scope_digest(const std::string & action, const std::string & target);

    bool authorize_key(
            const std::string & action,
            const std::string & target,
            const std::string & actor_token,
            std::string * error = nullptr);

    // Records the independent second proposal. It is not a grant: it only
    // completes the rule together with an existing grant, for the exact digest
    // the caller verifies when the action runs.
    bool propose_second_key(
            const std::string & action,
            const std::string & target,
            const model_second_key & proposal,
            std::string * error = nullptr);

    bool authorize_owner(
            const std::string & action,
            const std::string & target,
            const std::string & owner_token,
            const std::string & expected_owner_token);

    two_key_status check(const std::string & action, const std::string & target,
            const std::string & expected_proposal_sha256 = {}) const;
    // Atomically consume a successful authorization immediately before the
    // protected operation, preventing concurrent/replayed use of one grant.
    two_key_status consume(const std::string & action, const std::string & target,
            const std::string & expected_proposal_sha256 = {});
    void reset(const std::string & action, const std::string & target);
    size_t size() const;

private:
    struct gate_record {
        std::set<std::string> actors;
        bool owner_confirmed = false;
        bool has_model_proposal = false;
        std::string model_id;
        std::string principal_id;
        std::string proposal_sha256;
        std::chrono::steady_clock::time_point expires_at{};
    };
    mutable std::mutex mutex_;
    mutable std::map<std::string, gate_record> records_;
    void prune_expired_locked(std::chrono::steady_clock::time_point now) const;
    static std::string key_for(const std::string & action, const std::string & target);
};

struct circuit_breaker_decision {
    bool blocked = false;
    bool prunetir_resample = false;
    int failure_count = 0;
    std::string tuple_hash;
    std::string message;
    std::string prunetir_hint;
};

class LoopCircuitBreaker {
public:
    static constexpr size_t max_tracked_tuples = 4096;
    static constexpr auto failure_ttl = std::chrono::minutes(10);
    explicit LoopCircuitBreaker(int threshold = 3) : threshold_(threshold > 0 ? threshold : 3) {}

    // Check the exact tool+canonical-arguments tuple before dispatch. Repeated
    // failures block even if the error text changes between attempts.
    circuit_breaker_decision check_attempt(
            const std::string & tool_name,
            const nlohmann::json & args_json) const;

    circuit_breaker_decision record_attempt(
            const std::string & tool_name,
            const nlohmann::json & args_json,
            bool succeeded,
            const std::string & error_status);

    void reset();
    void reset(const std::string & tool_name, const nlohmann::json & args_json);
    size_t tracked_tuple_count() const;
    int threshold() const noexcept { return threshold_; }

private:
    int threshold_ = 3;
    struct failure_state {
        int count = 0;
        std::chrono::steady_clock::time_point last_failure{};
    };
    mutable std::mutex mutex_;
    mutable std::map<std::string, failure_state> failure_counts_;
    void prune_expired_locked(std::chrono::steady_clock::time_point now) const;
    static std::string attempt_key(const std::string & tool_name, const nlohmann::json & args_json);
};

class CoTPrunerMGP {
public:
    struct cot_step {
        std::string kind; // "thought", "tool", "verify", "conclusion", "filler"
        std::string text;
        double salience = 0.5;
        size_t tokens = 0;
    };

    static std::vector<cot_step> prune(const std::vector<cot_step> & steps, size_t token_budget);
};

// ---------------------------------------------------------------------------
// 4. Embedded Symbolic Logic & Formal Verification (Datalog + DPLL + Springdrift)
// ---------------------------------------------------------------------------

class DatalogEngine {
public:
    struct term {
        bool is_var = false;
        std::string name;
    };

    struct literal {
        bool negated = false;
        std::string predicate;
        std::vector<term> terms;
    };

    struct rule {
        literal head;
        std::vector<literal> body;
    };

    void clear();
    bool add_fact(const std::string & predicate, const std::vector<std::string> & constants, std::string * error = nullptr);
    bool add_rule(const rule & r, std::string * error = nullptr);
    bool load_program(const std::string & program_text, std::string * error = nullptr);

    // Evaluates stratified bottom-up fixed-point closure. Returns false on unstratifiable negation.
    bool evaluate(std::string * error = nullptr);

    std::vector<std::vector<std::string>> query(const std::string & predicate) const;
    std::vector<std::vector<std::string>> contradictions() const;

private:
    std::map<std::string, std::set<std::vector<std::string>>> facts_;
    std::vector<rule> rules_;
};

class DPLLVerifier {
public:
    using lit = int; // positive: var true, negative: var false (1-indexed)
    using clause = std::vector<lit>;
    using cnf_formula = std::vector<clause>;

    struct sat_result {
        bool satisfiable = false;
        std::map<int, bool> assignment;
        int decisions = 0;
        int unit_propagations = 0;
    };

    static sat_result solve(const cnf_formula & formula);
};

struct tool_verification_request {
    std::string tool_name;
    std::string path;
    std::string command;
    std::string mode; // "read", "write", "delete", "overwrite", "exec", "push"
    std::string sandbox_root;
    bool tainted_input = false;
    bool owner_confirmed = false;
    // Set only from the server-owned TwoKeyGate after checking the exact
    // action/target pair; never populate this from request JSON.
    bool two_key_confirmed = false;
};

struct formal_proof_result {
    bool safe = false;
    std::string verdict; // "SAFE" or "VIOLATION"
    std::vector<std::string> axiom_trail;
    std::vector<std::string> contradictions;
    DPLLVerifier::sat_result sat_check;
};

class FormalToolVerifier {
public:
    static formal_proof_result verify(const tool_verification_request & req);
};

// ---------------------------------------------------------------------------
// 1188 - Springdrift: runtime-immutable normative layer, case-based memory and
// ambient self-perception, evaluated by deterministic axioms (never a model
// call). A decision is reproducible from the normative root, the request and
// the recorded ambient facts.
// ---------------------------------------------------------------------------

struct normative_axiom {
    std::string id;
    std::string rule;     // Datalog clause text
    std::string severity; // "invariant" | "policy"
};

class normative_layer {
public:
    // Constructed once from the compiled-in axiom set. There is no mutator:
    // at runtime the layer is immutable, and root_sha256() identifies the
    // exact axiom set so a decision made under another root is not comparable.
    normative_layer();

    const std::vector<normative_axiom> & axioms() const { return axioms_; }
    const std::string & root_sha256() const { return root_sha256_; }
    bool contains(const std::string & id) const;
    std::string program_text() const;

private:
    std::vector<normative_axiom> axioms_;
    std::string root_sha256_;
};

// One remembered case: a verified decision with the situation that caused it
// and the ambient self-perception at that time.
struct springdrift_case {
    std::string id;
    std::string situation;  // normalized description the similarity uses
    std::string action;     // tool + mode
    std::string verdict;    // SAFE | VIOLATION
    std::vector<std::string> violated_axioms;
    std::string ambient_sha256;
    int64_t     at_unix_ms = 0;
};

class case_memory {
public:
    static constexpr size_t max_cases = 256;

    // Verified cases only: a case needs an id, a situation and a verdict
    // consistent with its axiom trail (VIOLATION names its axioms, SAFE names
    // none), and a duplicate id is refused. The oldest case is dropped at the
    // bound.
    bool admit(const springdrift_case & c, std::string & error);
    // Most similar cases first (token overlap over the situation); ties keep
    // the newer case. Precedents are context, never a verdict override.
    std::vector<springdrift_case> retrieve(const std::string & situation, size_t k = 3) const;
    size_t size() const;
    void clear();

private:
    mutable std::mutex mutex_;
    std::deque<springdrift_case> cases_;
};

class springdrift_engine {
public:
    struct decision {
        bool safe = false;
        std::string verdict;
        std::string normative_root_sha256;
        std::vector<std::string> axiom_trail;
        std::vector<std::string> precedent_ids;
        std::string case_id;
        nlohmann::json ambient = nlohmann::json::object();

        nlohmann::json to_json() const;
    };

    springdrift_engine();

    const normative_layer & norms() const { return norms_; }

    // Deterministic: runs the normative axioms over the request, records the
    // ambient facts and consults precedent cases for context. The verdict is
    // never changed by a precedent.
    decision evaluate(const tool_verification_request & req,
            const nlohmann::json & ambient = nlohmann::json::object());
    nlohmann::json status() const;

private:
    normative_layer norms_;
    case_memory cases_;
    mutable std::mutex mutex_;
    uint64_t evaluations_ = 0;
    uint64_t next_case_ = 1;
};

// ---------------------------------------------------------------------------
// 5. Structured Reasoning & Agent OS Primitives
// ---------------------------------------------------------------------------

enum class agot_node_type : uint8_t {
    thought    = 0,
    tool       = 1,
    critic     = 2,
    backtrack  = 3,
    tool_craft = 4
};

struct agot_node {
    std::string id;
    agot_node_type type = agot_node_type::thought;
    std::string content;
    double score = 0.0;
    bool resolved = false;
};

class AGoTGraph {
public:
    bool add_node(const agot_node & node, std::string * error = nullptr);
    bool add_edge(const std::string & from_id, const std::string & to_id, std::string * error = nullptr);
    std::vector<std::string> topological_order(std::string * error = nullptr) const;
    std::vector<agot_node> leaf_nodes() const;
    bool has_node(const std::string & id) const;
    const agot_node * get_node(const std::string & id) const;

private:
    std::map<std::string, agot_node> nodes_;
    std::map<std::string, std::vector<std::string>> adj_;
    bool reaches(const std::string & start, const std::string & target) const;
};

class SPIRALMCTS {
public:
    struct mcts_node {
        int id = 0;
        int parent_id = -1;
        std::string action;
        int visits = 0;
        double planner_score = 0.0;
        double simulator_score = 0.0;
        double critic_score = 0.0;
        double total_value = 0.0;
        std::vector<int> children;
    };

    SPIRALMCTS();
    int add_child(int parent_id, const std::string & action);
    int select_best_child(int parent_id, double exploration_c = 1.41421356) const;
    bool backpropagate(int node_id, double planner_score, double simulator_score, double critic_score);
    const mcts_node * get_node(int node_id) const;

private:
    std::vector<mcts_node> nodes_;
};

struct nal_truth {
    double frequency = 0.5;
    double confidence = 0.0;
};

class OmegaClawController {
public:
    OmegaClawController(int max_steps, int64_t max_duration_ms);

    bool consume_step(int64_t now_ms, std::string * error = nullptr);
    bool budget_exhausted(int64_t now_ms) const noexcept;
    int steps_used() const noexcept { return steps_used_; }

    // NARS / NAL confidence-frequency revision rule.
    static nal_truth nal_revise(const nal_truth & a, const nal_truth & b);

private:
    int max_steps_ = 0;
    int64_t max_duration_ms_ = 0;
    int steps_used_ = 0;
    int64_t start_ms_ = -1;
};

class PIVOTRefiner {
public:
    struct iteration_result {
        bool accepted = false;
        double best_loss = 0.0;
        double best_score = 0.0;
        int iteration = 0;
    };

    iteration_result evaluate_candidate(double discrepancy_loss, double score);
    bool has_best() const noexcept { return initialized_; }
    double best_loss() const noexcept { return best_loss_; }
    double best_score() const noexcept { return best_score_; }

private:
    bool initialized_ = false;
    double best_loss_ = 0.0;
    double best_score_ = 0.0;
    int iteration_ = 0;
};

// 1189 - PIVOT: trajectory refinement as optimization.
//
// A trajectory is an ordered plan of steps. The optimizer generates
// candidate plans from the best one and its structured losses, executes each
// candidate to obtain new structured losses, verifies it against constraints,
// and accepts only a strictly better (monotonically non-increasing loss)
// candidate. Quality therefore never decreases, and every rejected
// candidate is kept for inspection.
struct pivot_step {
    std::string action;
    std::string expected;
    std::string observed;
    std::string payload; // the candidate object the step operates on (e.g. code)
};

struct pivot_loss {
    double scalar = 0.0;
    std::string code;
    std::string detail;
    size_t step_index = 0;
};

struct pivot_trajectory {
    std::string id;
    std::vector<pivot_step> steps;
    double total_loss = 0.0;
    bool verified = false;
    bool accepted = false;
    int generation = 0;

    nlohmann::json to_json() const;
};

class PIVOTOptimizer {
public:
    struct config {
        size_t max_candidates = 8;
        size_t max_iterations = 4;
        double min_improvement = 1e-6;
    };

    // Proposes candidate trajectories from the current best and its losses.
    using candidate_generator = std::function<std::vector<pivot_trajectory>(
            const pivot_trajectory & best, const std::vector<pivot_loss> & losses)>;
    // Executes a candidate (a dry run or a real probe) and computes its
    // structured losses. `success` means the candidate satisfied its goal.
    using executor = std::function<bool(const pivot_trajectory & candidate,
            pivot_trajectory & executed, std::vector<pivot_loss> & losses,
            std::string & error)>;
    // Hard constraints: a candidate that violates one is never accepted,
    // whatever its loss.
    using constraint_fn = std::function<bool(const pivot_trajectory & candidate,
            std::string & violation)>;

    struct result {
        bool accepted = false;
        bool verified = false;
        pivot_trajectory best;
        std::vector<pivot_trajectory> rejected;
        size_t candidates = 0;
        size_t iterations = 0;
        std::string reason;

        nlohmann::json to_json() const;
    };

    result optimize(pivot_trajectory seed, candidate_generator generate,
            executor execute, constraint_fn constraints, config cfg) const;

    // Convenience overload: the default config is constructed in a member
    // body, where the enclosing class is already complete.
    result optimize(pivot_trajectory seed, candidate_generator generate,
            executor execute, constraint_fn constraints) const {
        return optimize(std::move(seed), std::move(generate), std::move(execute),
                std::move(constraints), config{});
    }
};

enum class slot_fsm_state : uint8_t {
    INIT    = 0,
    PREFILL = 1,
    IDLE    = 2,
    SAVE    = 3,
    RESTORE = 4,
    EVICTED = 5
};

// Inline so the FSM is usable from any consumer translation unit without
// linking the whole agent-safety object (the preemptive scheduler enforces it
// on its lease lifecycle).
inline std::string to_string(slot_fsm_state s) {
    switch (s) {
        case slot_fsm_state::INIT:    return "INIT";
        case slot_fsm_state::PREFILL: return "PREFILL";
        case slot_fsm_state::IDLE:    return "IDLE";
        case slot_fsm_state::SAVE:    return "SAVE";
        case slot_fsm_state::RESTORE: return "RESTORE";
        case slot_fsm_state::EVICTED: return "EVICTED";
    }
    return "UNKNOWN";
}

class TokenSpeedFSM {
public:
    slot_fsm_state state() const noexcept { return state_; }

    static bool is_valid_transition(slot_fsm_state from, slot_fsm_state to) noexcept {
        switch (from) {
            case slot_fsm_state::INIT:
                return to == slot_fsm_state::PREFILL;
            case slot_fsm_state::PREFILL:
                return to == slot_fsm_state::IDLE || to == slot_fsm_state::EVICTED;
            case slot_fsm_state::IDLE:
                return to == slot_fsm_state::PREFILL || to == slot_fsm_state::SAVE ||
                       to == slot_fsm_state::RESTORE || to == slot_fsm_state::EVICTED;
            case slot_fsm_state::SAVE:
                return to == slot_fsm_state::IDLE || to == slot_fsm_state::EVICTED;
            case slot_fsm_state::RESTORE:
                return to == slot_fsm_state::IDLE || to == slot_fsm_state::PREFILL ||
                       to == slot_fsm_state::EVICTED;
            case slot_fsm_state::EVICTED:
                return to == slot_fsm_state::INIT; // Explicit re-init only; prevents invalid reuse.
        }
        return false;
    }

    bool transition(slot_fsm_state next, std::string * error = nullptr) {
        if (!is_valid_transition(state_, next)) {
            if (error) {
                *error = "invalid TokenSpeedFSM transition: " + to_string(state_) +
                        " -> " + to_string(next);
            }
            return false;
        }
        state_ = next;
        return true;
    }

private:
    slot_fsm_state state_ = slot_fsm_state::INIT;
};

// ---------------------------------------------------------------------------
// 6. Event-Sourced AgentLedger + ReplayEngine + Signed Receipts + PrefixDiagnostics
// ---------------------------------------------------------------------------

struct ledger_event {
    uint64_t seq_no = 0;
    std::string run_id;
    std::string event_type; // run_start, step, tool_call, tool_result, compaction, snapshot, run_end
    int64_t timestamp_unix = 0;
    nlohmann::json payload;
    std::string prev_hash;
    std::string event_hash;
};

// 1158 - response receipt identity. Every field is a digest or a bounded
// label; the receipt never carries the response or the prompt itself.
struct response_receipt_identity {
    std::string binary_sha256;   // the running server binary
    std::string model_sha256;     // model identity
    std::string settings_sha256;  // runtime settings snapshot
    std::string prefix_sha256;    // exact evaluated prompt prefix
    std::string cache_source;     // "resident", "partial", "ssd" or "none"
    std::string checkpoint_id;    // archive/checkpoint identity
    std::string otel_trace_id;    // W3C trace id of the response span
    std::string otel_span_id;
};

struct signed_response_receipt {
    std::string run_id;
    uint64_t seq_no = 0;
    std::string response_sha256;
    std::string ledger_head_hash;
    std::string signature_sha256;
    // 1158 identity fields, covered by the signature.
    std::string binary_sha256;
    std::string model_sha256;
    std::string settings_sha256;
    std::string prefix_sha256;
    std::string cache_source;
    std::string checkpoint_id;
    std::string otel_trace_id;
    std::string otel_span_id;

    nlohmann::json to_json() const;
    static bool from_json(const nlohmann::json & value, signed_response_receipt & out,
            std::string & error);
};

class AgentLedger {
public:
    // Load a JSONL event chain from disk. The file is append-only and bounded by
    // both limits; malformed, truncated, or tampered records fail closed.
    bool open_persistent(
            const std::string & path,
            size_t max_events = 100000,
            size_t max_bytes = 64 * 1024 * 1024,
            std::string * error = nullptr);
    bool is_persistent() const noexcept { return !persistence_path_.empty(); }
    const std::string & persistence_path() const noexcept { return persistence_path_; }

    ledger_event append_event(
            const std::string & run_id,
            const std::string & event_type,
            int64_t timestamp_unix,
            const nlohmann::json & payload);

    bool verify_chain(std::string * error = nullptr) const;
    const std::vector<ledger_event> & events() const noexcept { return events_; }
    std::vector<ledger_event> & mutable_events_for_testing() noexcept { return events_; }
    std::string head_hash() const;

    signed_response_receipt sign_response_receipt(
            const std::string & run_id,
            const std::string & response_text,
            const std::string & signing_secret) const;

    // 1158 - full receipt: the identity fields are part of the signed record.
    signed_response_receipt sign_response_receipt(
            const std::string & run_id,
            const std::string & response_text,
            const std::string & signing_secret,
            const response_receipt_identity & identity) const;

    static bool verify_response_receipt(
            const signed_response_receipt & receipt,
            const std::string & response_text,
            const std::string & signing_secret);

private:
    std::vector<ledger_event> events_;
    std::string persistence_path_;
    size_t max_persistent_events_ = 0;
    size_t max_persistent_bytes_ = 0;
    size_t persistent_bytes_ = 0;
    static std::string compute_event_hash(const ledger_event & ev);
};

struct replay_state {
    bool valid = true;
    std::string error;
    uint64_t last_seq_no = 0;
    std::string active_run_id;
    std::vector<std::string> tool_calls;
    int64_t compaction_count = 0;
    int64_t step_count = 0;
    std::string head_hash;
};

struct run_diff {
    bool identical = true;
    size_t first_diverging_index = 0;
    std::string summary;
    std::vector<std::string> run_a_only;
    std::vector<std::string> run_b_only;
};

// 1156 - counterfactual fork planning. The original run's recorded events up
// to `to_seq` are the prefix; one synthetic override event (changed prompt or
// setting) is projected onto a copy of that prefix. The plan reports the
// event-level diff so a caller can see exactly what the fork changes before
// any live re-run consumes it.
struct counterfactual_plan {
    bool                          valid        = false;
    std::string                   error;
    std::string                   run_id;
    uint64_t                      to_seq       = 0;
    size_t                        prefix_events = 0;
    nlohmann::json                override_event = nlohmann::json::object();
    bool                          identical    = true;
    size_t                        first_diverging_index = 0;
    std::string                   summary;
    std::vector<std::string>       original_only;
    std::vector<std::string>       projected_only;

    nlohmann::json to_json() const;
};
counterfactual_plan plan_counterfactual(
        const AgentLedger & ledger,
        const std::string & run_id,
        uint64_t to_seq,
        const nlohmann::json & override_payload);

class ReplayEngine {
public:
    static replay_state replay_until(const AgentLedger & ledger, uint64_t seq_no);
    static run_diff diff_runs(
            const AgentLedger & ledger_a, const std::string & run_a,
            const AgentLedger & ledger_b, const std::string & run_b);
};

// 1181 - Edge over CDP action ledger. Every browser action driven through the
// CDP port is recorded in the hash-chained AgentLedger before its result is
// returned, so the tool loop is auditable and replayable.
struct cdp_action_record {
    std::string method;      // CDP method, e.g. "Page.navigate"
    std::string target_path;  // CDP target websocket path
    nlohmann::json params_summary = nlohmann::json::object();
    bool ok = false;
    size_t response_bytes = 0;
    std::string error;
};

class CdpActionLedger {
public:
    explicit CdpActionLedger(AgentLedger & ledger, std::string run_id = "browser-cdp");

    // timestamp_unix == 0 uses the current wall clock.
    ledger_event record(const cdp_action_record & action, int64_t timestamp_unix = 0);

    // Accepts a CDP Runtime.evaluate response envelope and extracts the string
    // value (the DOM HTML) plus any protocol or JS exception state.
    static bool dom_html_from_evaluate_result(
            const nlohmann::json & cdp_response, std::string & html, std::string & error);

private:
    AgentLedger & ledger_;
    std::string run_id_;
};

// 1154 - frozen replay consumer. The AgentLedger already owns the hash chain;
// FrozenReplay takes an immutable copy of it at open() and serves recorded
// frames afterwards. It has no model handle and no callback that could reach
// one: serving a frame is a memory read, so the model-call count is
// structurally zero. Later appends to the source ledger never appear here.
class FrozenReplay {
public:
    // Copies the source events, verifies the chain, and (when run_id is not
    // empty) keeps only that run's frames for serving. The chain check runs on
    // the complete copy before filtering, so a partial run can never hide a
    // tampered predecessor.
    bool open(const AgentLedger & source, const std::string & run_id, std::string * error = nullptr);

    bool verify(std::string * error = nullptr) const;
    size_t frame_count() const noexcept { return frames_.size(); }
    const std::string & run_id() const noexcept { return run_id_; }
    const std::string & head_hash() const noexcept { return head_hash_; }

    // Recorded frames in order, bounded by [from, from + limit).
    std::vector<ledger_event> frames(size_t from = 0, size_t limit = SIZE_MAX) const;
    bool frame_at_seq(uint64_t seq_no, ledger_event & out) const;
    replay_state state_at(uint64_t seq_no) const;
    run_diff diff(const FrozenReplay & other, const std::string & run_a,
            const std::string & run_b) const;

    // Frozen replay never calls a model. Kept as an observable counter so a
    // caller can assert it instead of trusting the doc comment.
    uint64_t model_calls() const noexcept { return 0; }

    nlohmann::json to_json() const;

private:
    AgentLedger              frozen_; // owns the verified immutable copy
    std::vector<ledger_event> frames_;
    std::string              run_id_;
    std::string              head_hash_;
};

struct prefix_lint_issue {
    std::string zone; // "prefix", "layer[i]", "tail"
    std::string code;
    std::string detail;
};

struct prefix_component_range {
    size_t begin = 0;
    size_t end   = 0; // half-open [begin, end)
    std::string component_name;
};

struct prefix_diff_result {
    std::string relationship; // "equal", "mismatch", "extension", "truncation", "empty"
    bool has_diff = false;
    size_t first_diff_index = 0;
    std::string component_name = "unknown";
    bool attribution_complete = false;
};

class PrefixDiagnostics {
public:
    static std::vector<prefix_lint_issue> lint_prompt_zones(
            const std::string & prefix,
            const std::vector<std::string> & layers,
            const std::string & tail);

    static prefix_diff_result diff_token_prefixes(
            const std::vector<int32_t> & expected,
            const std::vector<int32_t> & actual,
            const std::vector<prefix_component_range> & components = {});
};

struct tool_mask_plan {
    bool restrict_tools = false;
    bool forbid_all_tools = false;
    bool force_tool_call = false;
    std::vector<std::string> allowed_tools;
    std::vector<std::string> forbidden_tools;
    std::string routed_gbnf;
};

tool_mask_plan build_tool_mask_plan(
        const std::vector<std::string> & all_tools,
        const nlohmann::json & tool_choice,
        const nlohmann::json & tool_schemas = nlohmann::json(),
        server_argument_domain::resolver * domain_resolver = nullptr);

// Incremental UTF-8 safe byte-level argument accumulator for streaming
// tool-call dispatch at the exact balanced closing brace.
class StreamingToolArgAccumulator {
public:
    static constexpr size_t MAX_BUFFERED_BYTES = 1024u * 1024u;

    bool push_bytes(const std::string & chunk, std::string & error);
    bool is_utf8_clean() const noexcept;
    bool has_complete_object() const noexcept { return complete_object_end_ > 0; }
    bool extract_complete_object(nlohmann::json & out, std::string & raw_json, std::string & error);
    void reset();

    size_t buffered_bytes() const noexcept { return buffer_.size(); }

private:
    std::string buffer_;
    size_t scan_pos_ = 0;
    size_t depth_ = 0;
    size_t object_start_ = std::string::npos;
    size_t complete_object_end_ = 0;
    bool in_string_ = false;
    bool escaped_ = false;
    int utf8_expected_cont_ = 0;
};

} // namespace server_agent_safety
