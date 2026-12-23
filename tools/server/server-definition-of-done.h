#pragma once
// 1257 - Definition-of-done gate.
//
// A task verdict record {task_id, criteria, evidence, verdict, verifier} is
// consulted by every completion path: a final response, an Argus mission
// completion, and artifact/training promotion are blocked while a declared DoD
// is unverified. Verification is role-owned: only the reviewer role may flip a
// verdict, and the executor can never attest its own work. A task with no
// declared DoD is unchanged (allowed).

#include "nlohmann/json.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace server_definition_of_done {

enum class verdict : uint8_t {
    pending    = 0,
    incomplete = 1,
    complete   = 2,
};

const char * verdict_name(verdict value);

// Per-criterion state. The task-level verdict above is the reviewer's overall
// summary; this is the granular state each criterion actually carries, so a
// Round Table review, a reviewer verdict and an owner override can speak about
// one criterion without rewriting the others.
enum class criterion_state : uint8_t {
    pending  = 0, // not reviewed yet: evidence, if any, decides
    verified = 1, // the criterion is met
    failed   = 2, // the criterion is not met
    waived   = 3, // the owner accepted the criterion as not applicable
};

const char * criterion_state_name(criterion_state value);
// Accepts verified|complete|pass, failed|incomplete|fail, waived, pending|reset.
bool parse_criterion_state(const std::string & text, criterion_state & out);

struct criterion {
    std::string id;       // bounded, unique inside a task
    std::string text;
    bool required = true;
};

// One criterion's verdict with its durable audit fields: who said it, from
// which source, why, and when. Persisted with the task record.
struct criterion_verdict {
    criterion_state state = criterion_state::pending;
    std::string source;    // round_table | reviewer | owner_override
    std::string who;
    std::string reason;
    int64_t updated_ms = 0;
};

// Bounded per-criterion progress summary used by the gate reasons, the HTTP
// replies and the final-response feedback.
struct criterion_summary {
    size_t required = 0;
    size_t satisfied = 0;
    size_t verified = 0;
    size_t failed = 0;
    size_t waived = 0;
    size_t pending = 0;
    std::vector<std::string> unsatisfied; // required ids still blocking
};

struct evidence {
    std::string criterion_id;
    std::string kind;     // test | artifact | review | measurement
    std::string digest;   // stable identity of the evidence payload
    std::string detail;
};

struct verdict_record {
    std::string task_id;
    std::string profile_id, conversation_id, branch_id; // empty triplet = legacy global
    std::vector<criterion> criteria;
    std::vector<evidence> evidence;
    verdict state = verdict::pending;
    std::string verifier;          // authenticated role that produced the state
    std::string verifier_identity; // server-side identity of that principal
    std::string reason;
    int64_t updated_ms = 0;
    // Explicit per-criterion verdicts, keyed by criterion id. A criterion
    // without an entry is decided by its evidence (present = covered).
    std::map<std::string, criterion_verdict> criterion_verdicts;
};

// An authenticated caller identity. Only gate::authenticate() can mint one
// from a server-side credential: a role string from model output, an HTTP body
// or any other untrusted text is never a principal.
class principal {
public:
    principal() = default;
    const std::string & role() const { return role_; }
    const std::string & identity() const { return identity_; }
    const std::string & source() const { return source_; }
    explicit operator bool() const { return !role_.empty(); }

private:
    friend class gate;
    principal(std::string role, std::string identity, std::string source)
        : role_(std::move(role)), identity_(std::move(identity)), source_(std::move(source)) {}
    std::string role_;
    std::string identity_;
    std::string source_;
    std::shared_ptr<const int> owner_;
    uint64_t generation_ = 0;
};

class gate {
public:
    static constexpr size_t max_tasks    = 256;
    static constexpr size_t max_criteria = 32;
    static constexpr size_t max_evidence = 128;
    static constexpr size_t max_events   = 64;

    // Runtime policy from the definition_of_done feature registry. The
    // defaults are the documented behavior: a reviewer is required, a task
    // carries at most max_criteria criteria, and progress events are kept.
    struct policy {
        bool   require_reviewer     = true;
        size_t max_criteria         = gate::max_criteria;
        bool   emit_progress_events = true;
    };
    // Optional durable task store; credentials are never persisted. Valid
    // external commits refresh automatically; corrupt stores fail closed until
    // an explicit verified reopen. Mutations hold a cross-process writer lock.
    bool open(const std::string & file_path, std::string * error = nullptr);
    nlohmann::json storage_status() const;
    void set_policy(const policy & value);
    policy get_policy() const;

    // Declares the DoD for a task. Re-declaring identical criteria is a no-op;
    // a different declaration resets an unverified record. A completed record
    // can only be replaced by the reviewer clearing it explicitly.
    bool declare(const std::string & task_id, const std::vector<criterion> & criteria,
            std::string * error = nullptr);
    bool declare(const std::string & task_id, const std::vector<criterion> & criteria,
            const std::string & profile, const std::string & conversation, const std::string & branch,
            std::string * error = nullptr);
    bool declared(const std::string & task_id) const;

    // Server-side credential registry. Credentials come from runtime
    // configuration (environment or an operator call), never from model output
    // or the request body. Empty credentials are refused.
    bool set_credential(const std::string & credential, const std::string & role,
            const std::string & identity, std::string * error = nullptr);
    void clear_credentials();
    size_t credential_count() const;
    // The principal for a bearer credential, or an empty principal.
    principal authenticate(const std::string & credential) const;

    // Role-owned verification. The principal must be authenticated, and its
    // server-side role must name the reviewer; any other role (including the
    // executor) is refused and recorded. Model-supplied text claiming a role
    // cannot mint a principal and is always refused.
    bool verify(const std::string & task_id, const principal & verifier,
            const std::vector<evidence> & evidence, verdict outcome,
            const std::string & reason, std::string * error = nullptr);

    // The executor trying to verify its own work. Always refused.
    bool self_attest(const std::string & task_id, const std::string & executor_role,
            const std::vector<evidence> & evidence, const std::string & reason,
            std::string * error = nullptr);

    // Per-criterion verdicts from a server-side review (the Round Table board).
    // The caller is in-process trusted code, so no principal is minted, but
    // every entry names its source, who reviewed it and a reason, and is
    // validated atomically: one unknown, duplicate or malformed criterion id
    // refuses the whole batch and changes nothing.
    bool record_criterion_verdicts(const std::string & task_id,
            const std::vector<std::pair<std::string, criterion_state>> & verdicts,
            const std::string & source, const std::string & who,
            const std::string & reason, std::string * error = nullptr);

    // The owner overriding one criterion verdict. This is the documented
    // escape hatch above the reviewer: it is recorded with who/reason in the
    // durable record and the event audit trail. `who` and `reason` are
    // required, bounded and never empty.
    bool override_criterion(const std::string & task_id, const std::string & criterion_id,
            criterion_state state, const std::string & who, const std::string & reason,
            std::string * error = nullptr);

    // Effective per-criterion progress of one task. An undeclared task has an
    // empty summary with required == 0.
    criterion_summary criterion_progress(const std::string & task_id) const;

    // Completion path. No declared DoD -> allowed (unchanged behavior).
    bool can_complete(const std::string & task_id, std::string & reason) const;
    // Promotion (artifact / training) uses the same rule.
    bool can_promote(const std::string & task_id, std::string & reason) const;

    // Open (pending or incomplete) DoD records; used by the standing-orders
    // final-response check.
    size_t open_task_count() const;
    std::vector<std::string> open_task_ids() const;
    // Legacy unscoped declarations apply globally. An unavailable store
    // returns a blocking sentinel, never an empty set mistaken for completion.
    std::vector<std::string> open_task_ids_for_scope(const std::string & profile,
            const std::string & conversation, const std::string & branch) const;

    bool get(const std::string & task_id, verdict_record & out) const;
    size_t size() const;
    // Monotonic revision: any declaration, verification or refusal event
    // advances it. Step-level loop detection treats a new revision as progress.
    uint64_t revision() const;
    nlohmann::json to_json() const;
    std::vector<nlohmann::json> take_events();

private:
    bool declare_locked(const std::string &, const std::vector<criterion> &,
            const std::string &, const std::string &, const std::string &, std::string *);
    bool persist_locked(std::string * error);
    bool storage_current_locked(std::string * error = nullptr, bool writer_held = false) const;
    bool verify_locked(const std::string & task_id, const principal & verifier,
            const std::vector<evidence> & evidence, verdict outcome,
            const std::string & reason, std::string & error);
    // Shared criterion accounting: explicit verdict first, evidence second.
    criterion_summary summarize_locked(const verdict_record & record) const;
    bool task_open_locked(const verdict_record & record) const;
    bool apply_criterion_verdicts_locked(const std::string & task_id,
            const std::vector<std::pair<std::string, criterion_state>> & verdicts,
            const std::string & source, const std::string & who,
            const std::string & reason, std::string & error);
    void record_event_locked(const std::string & kind, const std::string & task_id,
            const nlohmann::json & detail);

    mutable std::mutex mutex_;
    mutable std::map<std::string, verdict_record> records_;
    std::vector<nlohmann::json> events_;
    std::map<std::string, std::pair<std::string, std::string>> credentials_; // credential -> role, identity
    mutable uint64_t revision_ = 0;
    policy policy_;
    std::shared_ptr<const int> principal_owner_ = std::make_shared<const int>(0);
    uint64_t credential_generation_ = 0;
    std::string store_path_;
    mutable std::string store_hash_;
    mutable bool store_healthy_ = true;
    mutable std::string store_error_;
};

} // namespace server_definition_of_done
