#pragma once

// Skills runtime batch (1252, 1253, 1254, 1255, 1259).
//
// 1252 embedding_router - routes a query against the actual skill catalog with
//      the runtime's real embedding model (cosine over cached summary vectors).
//      A failing embedder is an error, never a silent keyword fallback.
// 1253 authoring_queue - reviewed self-authoring: a proposal is staged but is
//      invisible to the catalog until a named reviewer approves it with a note.
// 1254 capability_enforcer - per-skill manifest enforcement for tool use (the
//      registry already enforces network/exec/path on scripts and resources).
// 1255 macro_registry - tool-chain macros declared by a skill, validated against
//      its manifest and executed step by step through the runtime dispatcher.
// 1259 rating_table - skill ratings derived only from measured A/B shootout
//      arms; an unmeasured skill has no rating at all.

#include "server-workspace-index.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_skills_runtime {

// ---------------------------------------------------------------------------
// 1252 - embedding router on the real model against the actual catalog.
// ---------------------------------------------------------------------------
class embedding_router {
public:
    // The runtime's embedding function (CPU embedding model, CPU-sidecar or
    // server). Returning false is an error surfaced to the caller.
    using embedder = std::function<bool(const std::string & text, std::vector<float> & out)>;

    void set_embedder(embedder fn);
    bool has_embedder() const;

    // {"router":"embedding"|"keyword", "matched":[...], "candidates":[{name,cosine}]}.
    // With an embedder the ranking is cosine over the catalog summaries; the
    // keyword list is the catalog's own matcher only when no embedder exists.
    nlohmann::json route(const server_workspace_index::SkillRegistry & catalog,
            const std::string & query, size_t max_k, double min_cosine = 0.0);

private:
    embedder embedder_;
    uint64_t embedder_generation_ = 0;
    mutable std::mutex mu_;
    // name -> {summary text, vector}; re-embedded when the summary changes.
    mutable std::map<std::string, std::pair<std::string, std::vector<float>>> summary_vectors_;
};

// ---------------------------------------------------------------------------
// 1253 - reviewed self-authoring.
// ---------------------------------------------------------------------------
struct proposal {
    std::string id;              // assigned on propose: "prop-<seq>"
    std::string name;            // skill directory name
    std::string summary;
    std::string instructions;    // SKILL.md body
    server_workspace_index::SkillCapabilityManifest manifest;
    std::string state;           // staged | approved | rejected
    std::string reviewer;
    std::string note;
    int64_t     created_at_ms = 0;
    int64_t     reviewed_at_ms = 0;
    uint64_t    version = 1;
    bool        automatic = false;
    std::string content_sha256;
    std::string reviewed_sha256;
    nlohmann::json test_receipt = nlohmann::json::object();

    nlohmann::json to_json() const;
};

class authoring_queue {
public:
    // staging_root holds the staged skill directories and the proposal index;
    // skills_root is the live catalog directory an approval publishes into.
    authoring_queue(std::string staging_root, std::string skills_root);

    bool propose(const std::string & name, const std::string & summary,
            const std::string & instructions,
            const server_workspace_index::SkillCapabilityManifest & manifest,
            std::string * id, std::string * error);
    // Approve (publish into skills_root) or reject. Both need a reviewer and a
    // note: an unreviewed proposal is never made visible.
    bool review(const std::string & id, bool approve, const std::string & reviewer,
            const std::string & note, std::string * error);
    bool review(const std::string & id, bool approve, const std::string & reviewer,
            const std::string & note, const std::string & expected_sha256, std::string * error);
    // Automatic proposals require a passing, version/content-bound test and
    // evidence receipt. Manual proposals keep the original owner-review API.
    static std::string content_hash(const std::string & name, const std::string & summary,
            const std::string & instructions,
            const server_workspace_index::SkillCapabilityManifest & manifest, uint64_t version = 1);
    bool propose_automatic(const std::string & name, const std::string & summary,
            const std::string & instructions,
            const server_workspace_index::SkillCapabilityManifest & manifest, uint64_t version,
            const nlohmann::json & test_receipt, std::string * id, std::string * error);
    using validation_verifier = std::function<bool(const proposal &, std::string &)>;
    // Trusted host verifies the exact bound test/evidence receipt. It must not
    // re-enter the queue; missing verification refuses automatic publication.
    void set_validation_verifier(validation_verifier fn);
    // Deterministic component fault boundaries; never used by normal callers.
    void set_failure_injector_for_tests(std::function<void(const std::string &)> fn);
    nlohmann::json list() const;
    const std::string & skills_root() const { return skills_root_; }
    size_t max_proposals() const { return max_proposals_; }
    void set_max_proposals(size_t value);

private:
    bool save_locked(std::string * error) const;
    bool load_locked(std::string * error);
    bool recover_locked(std::string * error);
    bool publish_locked(const proposal & value, std::string * error) const;
    bool propose_impl(const std::string & name, const std::string & summary,
            const std::string & instructions,
            const server_workspace_index::SkillCapabilityManifest & manifest, uint64_t version,
            bool automatic, const nlohmann::json & receipt, std::string * id, std::string * error);

    mutable std::mutex mu_;
    std::string staging_root_;
    std::string skills_root_;
    std::map<std::string, proposal> proposals_;
    std::vector<std::string> order_;
    size_t max_proposals_ = 32;
    uint64_t seq_ = 0;
    std::string load_error_;
    std::function<void(const std::string &)> failure_injector_;
    validation_verifier validation_verifier_;
};

// ---------------------------------------------------------------------------
// 1254 - per-skill capability manifest enforced at tool use.
// ---------------------------------------------------------------------------
class capability_enforcer {
public:
    // A tool is allowed for a skill only when it is declared in the skill's
    // manifest.required_tools. An empty list allows no tool, never every tool.
    static bool check_tool(const server_workspace_index::SkillEntry & skill,
            const std::string & tool_name, std::string * error);

    nlohmann::json status() const;
    void record_denial(const std::string & skill, const std::string & tool,
            const std::string & reason) const;

private:
    mutable std::mutex mu_;
    mutable std::map<std::string, uint64_t> denials_by_skill_;
    mutable std::map<std::string, std::string> last_denial_;
};

// ---------------------------------------------------------------------------
// 1255 - tool-chain macros.
// ---------------------------------------------------------------------------
struct macro_step {
    std::string    tool;
    nlohmann::json args = nlohmann::json::object();
};

struct macro_definition {
    std::string skill;
    std::string name;
    std::string description;
    std::vector<macro_step> steps;
    nlohmann::json review;
};

class macro_registry {
public:
    using executor = std::function<nlohmann::json(
            const std::string & tool, const nlohmann::json & args)>;
    using step_validator = std::function<bool(
            const std::string & tool, const nlohmann::json & args, std::string & error)>;
    using review_validator = std::function<bool(const nlohmann::json & review,
            const std::vector<macro_step> & steps, std::string & error)>;

    // Loads <skill root>/macros.json ("macros": {name: {description, steps:[{tool,args}]}}).
    // Invalid macros are refused with a reason and never stored.
    bool load(const server_workspace_index::SkillRegistry & catalog,
            const std::string & skill, std::string * error);
    // Runs one macro. Every step's tool must pass the skill's manifest check,
    // "$arg" strings are substituted from `args` only, and the step results
    // are returned in order. A failing step stops the chain.
    nlohmann::json run(const server_workspace_index::SkillRegistry & catalog,
            capability_enforcer & enforcer, const std::string & skill,
            const std::string & macro, const nlohmann::json & args,
            const executor & run_tool, std::string * error);
    nlohmann::json run(const server_workspace_index::SkillRegistry & catalog,
            capability_enforcer & enforcer, const std::string & skill,
            const std::string & macro, const nlohmann::json & args,
            const executor & run_tool, std::string * error, const step_validator & validate);
    nlohmann::json run(const server_workspace_index::SkillRegistry & catalog,
            capability_enforcer & enforcer, const std::string & skill,
            const std::string & macro, const nlohmann::json & args,
            const executor & run_tool, std::string * error, const step_validator & validate,
            const review_validator & validate_review);
    nlohmann::json list() const;
    // Reload operator-installed macro definitions from the current catalog.
    void refresh(const server_workspace_index::SkillRegistry & catalog);
    void set_limits(size_t max_steps, size_t max_macro_bytes);

private:
    mutable std::mutex mu_;
    std::map<std::string, std::map<std::string, macro_definition>> macros_; // skill -> name -> macro
    size_t max_steps_ = 16;
    size_t max_macro_bytes_ = 64 * 1024;
};

// ---------------------------------------------------------------------------
// 1259 - ratings from measured shootouts.
// ---------------------------------------------------------------------------
struct model_identity {
    std::string model_id;
    std::string model_sha256;
    std::string build_sha256;
    std::string settings_sha256;
    nlohmann::json to_json() const;
};

struct shootout_arm {
    std::string label;
    bool        success = false;
    double      latency_ms = 0.0;
    size_t      tokens = 0;
    model_identity model;       // empty for the original caller API
    std::string receipt_sha256; // identity only; not proof of measurement
};

struct shootout {
    std::string skill;
    std::string task;
    shootout_arm a;
    shootout_arm b;
    int64_t     at_ms = 0;
    std::string trial_id;
    std::string task_sha256;
};

class rating_table {
public:
    // The winner is derived from the measured arms (success first, then
    // latency), never declared by the caller.
    bool record(shootout s, std::string * error);
    // Per-skill: {samples, wins, losses, ties, win_rate, win_rate_lb,
    // mean_latency_ms, rated}. `rated` is false with zero samples - no
    // fabricated default.
    nlohmann::json for_skill(const std::string & skill) const;
    nlohmann::json ratings() const;
    // Wilson lower bound of the measured win rate, 0 when unmeasured.
    double score(const std::string & skill) const;
    void set_max_rows(size_t value);

    // Optional durable store. Corrupt data and stale writers fail closed;
    // failed opens never replace/reset the committed file.
    bool open(const std::string & path, std::string * error);
    nlohmann::json storage_status() const;

    // Host must verify exact outcome/latency/token/identity inputs against
    // trusted receipts. Hash strings alone are never an attestation. The
    // Identity-bearing records require this verifier before admission. Ranking
    // and restored task bindings reverify receipts, including after reopen.
    // The callback must not re-enter this table; it is called under its mutex.
    using measurement_verifier = std::function<bool(const shootout &, std::string &)>;
    void set_measurement_verifier(measurement_verifier verifier);
    nlohmann::json for_model(const std::string & skill, const model_identity & model) const;

    // Returns a recommendation only: never loads a model or edits presets.
    // One exact eligible identity is held for the entire explicit task scope.
    nlohmann::json select_for_task(const std::string & scope, const std::string & task_id,
            const std::string & task_sha256, const std::string & skill,
            const std::vector<model_identity> & candidates, std::string * error);
    bool finish_task(const std::string & scope, const std::string & task_id, std::string * error);

    // Wilson lower bound for a measured proportion (exposed for the test).
    static double wilson_lower_bound(size_t wins, size_t samples, double z = 1.96);

private:
    nlohmann::json rating_locked(const std::string & skill) const;
    nlohmann::json model_rating_locked(const std::string & skill, const model_identity & model) const;
    bool persist_locked(const std::vector<shootout> & rows,
            const std::map<std::string, nlohmann::json> & routes,
            const std::map<std::string, std::string> & seen, std::string * error);

    mutable std::mutex mu_;
    std::vector<shootout> rows_;
    size_t max_rows_ = 512;
    std::map<std::string, nlohmann::json> task_routes_;
    std::map<std::string, std::string> seen_trials_;
    measurement_verifier verifier_;
    std::string store_path_;
    std::string store_file_hash_;
    std::string store_error_;
    bool store_healthy_ = true;
};

} // namespace server_skills_runtime
