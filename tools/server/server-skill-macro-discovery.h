#pragma once
#include "server-working-state-v2.h"
#include "server-tool-replay.h"
#include <functional>
#include <set>

namespace server_workspace_index { class SkillRegistry; }

// Internal host API only. No public JSON endpoint may assert task/turn IDs,
// successful execution, scope revisions or the argument validator.
namespace server_skill_macro_discovery {
using json = server_memory_archive::json;
struct scope {
    std::string skill;
    std::string skill_revision_sha256;
    std::string tool_schema_sha256;
    std::set<std::string> allowed_tools;
};
using argument_validator = std::function<bool(const std::string &, const json &, std::string &)>;

// Journal the original wire arguments of an actual successful native miss.
// This is separate from the normalized replay key, so equivalent requests
// retain existing replay behavior.
bool observe_native_execution(server_memory_archive::archive &, const server_memory_archive::identity &,
        const std::string & tool, const json & wire_args, const server_tool_replay::replay_receipt &,
        std::string & observation_source_id, std::string & error);

// Binds host task/turn IDs to one exact durable source set after independently
// verifying every completed call/result and its native, nonreplayed receipt.
// Fresh receipts must be the actual typed results returned by the trusted
// live dispatcher in call order; archived wrappers alone cannot prove that
// this turn was not a replay hit. Never deserialize these from public JSON.
// Whole-turn chains only: missing/failed/unverified calls refuse the turn.
// This writes evidence, never a macro definition or execution permission.
bool record_verified_turn(server_memory_archive::archive &, const server_memory_archive::identity &,
        const std::string & branch, const scope &, const std::string & host_task_id,
        const std::string & host_turn_id, const std::vector<std::string> & ordered_original_source_ids,
        const std::vector<server_tool_replay::replay_receipt> & fresh_dispatch_receipts,
        const argument_validator &, std::string & trajectory_source_id, std::string & error);

// Reconstruct fresh host receipts from durable native execution observations.
// A claimed transcript result alone is insufficient.
bool record_native_turn(server_memory_archive::archive &, const server_memory_archive::identity &,
        const scope &, const std::string & host_task_id, const std::string & host_turn_id,
        const std::vector<std::string> & ordered_original_source_ids, const argument_validator &,
        std::string & trajectory_source_id, std::string & error);

// Reloads and revalidates immutable trajectory evidence. A candidate requires
// identical ordered literal tool/argument chains in at least two distinct
// tasks AND turns, with disjoint original execution receipt identities.
// Candidates are review data only. Any later execution must revalidate current
// skill manifest, schema and capability dispatcher for every step.
bool discover(server_memory_archive::archive &, const server_memory_archive::identity &,
        const std::string & branch, const scope &, const std::vector<std::string> & trajectory_source_ids,
        const argument_validator &, std::vector<json> & candidates, std::string & error);

// The host can compare independent tasks in different conversations of one
// authorized profile, without forcing redundant same-chat tool execution.
struct trajectory_reference {
    server_memory_archive::identity identity;
    std::string source_id;
};
bool discover_across_conversations(server_memory_archive::archive &, const std::string & profile_id,
        const scope &, const std::vector<trajectory_reference> &, const argument_validator &,
        std::vector<json> & candidates, std::string & error);

// Persist a verified trajectory reference in an internal profile catalog and
// stage matching candidates as immutable review records. Original evidence
// remains in its source conversation and branch.
bool stage_catalog_candidates(server_memory_archive::archive &, const scope &, const trajectory_reference &,
        const argument_validator &, std::vector<json> & candidates, std::string & error);
bool list_catalog_candidates(server_memory_archive::archive &, const std::string & profile_id,
        std::vector<json> & candidates, std::string & error);
bool read_catalog_candidate(server_memory_archive::archive &, const std::string & profile_id,
        const std::string & source_id, const std::string & expected_sha256, json & candidate, std::string & error);
// The host supplies an authenticated reviewer, current tool schema digest,
// strict validator and trusted workspace. Publication is atomic and bound
// to the reviewed candidate, original receipts and current skill revision.
bool approve_catalog_candidate(server_memory_archive::archive &, const std::string & profile_id,
        const std::string & source_id, const std::string & expected_sha256,
        const server_workspace_index::SkillRegistry &, const std::string & name,
        const std::string & reviewer, const std::string & note, const std::string & current_schema_sha256,
        const std::string & workspace, const argument_validator &, size_t max_bytes,
        json & result, std::string & error);

// Called at chat ingress after the preceding whole user turn is archived.
// It queues only bounded immutable source IDs and relevant tool schemas; the
// archive verification and staging run on a CPU worker, outside inference.
bool enqueue_completed_turn(const server_memory_archive::archive &, const server_memory_archive::identity &,
        const std::vector<std::string> & source_ids, const json & messages, const json & tool_definitions,
        const server_workspace_index::SkillRegistry & catalog);

// Trusted host observes only already durable candidates. Replacing/clearing
// drains an in-flight callback; never call the setter while holding host or
// tool locks needed by the callback. A refused derived draft leaves the
// original candidate and chat completion unaffected.
using candidate_observer = std::function<void(server_memory_archive::archive &, const std::string & profile,
        const std::string & candidate_source, const std::string & candidate_sha256)>;
void set_candidate_observer(candidate_observer);

// Covers scope, ordered arguments and the complete ordered evidence refs.
// The digest field itself is excluded so an approval can bind exact bytes.
std::string candidate_digest(const json & candidate);
}
