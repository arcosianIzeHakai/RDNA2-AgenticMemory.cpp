// 1190 - Argus mission runtime: role ownership, bounded loop, admission
// pipeline, durable reload and mirrored AgentLedger receipts. Model-free:
// the role backend is scripted and the clock is a deterministic seam.
#include "server-argus.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace server_argus;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

budgets default_budgets() {
    budgets b;
    b.max_steps = 8;
    b.max_wall_ms = 60000;
    b.max_tokens = 1000;
    b.allowed_tools = {"repo_search"};
    return b;
}

// All receipts of the mirrored AgentLedger, reloaded from the durable chain.
std::vector<server_agent_safety::ledger_event> read_receipts(const std::string & path) {
    server_agent_safety::AgentLedger ledger;
    std::string error;
    if (!ledger.open_persistent(path, 100000, 64 * 1024 * 1024, &error)) {
        throw std::runtime_error("cannot reopen argus receipts: " + error);
    }
    return ledger.events();
}

size_t count_receipts(const std::vector<server_agent_safety::ledger_event> & events,
        const std::string & type, const std::string & proposal_id) {
    size_t count = 0;
    for (const auto & event : events) {
        if (event.event_type != type) continue;
        if (!proposal_id.empty() && event.payload.value("proposal_id", std::string()) != proposal_id) continue;
        ++count;
    }
    return count;
}

void test_lifecycle_and_role_ownership(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    scripted_backend backend;
    backend.set_response(role::engineer, "searched the workspace", 3);
    rt.set_reason_backend(backend.function());

    // The planner cannot open a mission; the refusal is returned and recorded.
    const uint64_t before_refusal = rt.journal_records();
    auto refused = rt.start_mission(role::planner, "Ship it", default_budgets());
    CHECK(!refused.ok && refused.refused);
    CHECK(contains(refused.reason, "planner"));
    CHECK(rt.journal_records() == before_refusal + 1);
    CHECK(rt.missions().empty());

    auto started = rt.start_mission(role::manager, "Ship the Argus runtime", default_budgets());
    CHECK(started.ok && started.mission_id.rfind("mission-", 0) == 0);
    CHECK(started.state == mission_state::running);

    // Only the engineer executes a step; a reviewer step is refused.
    auto reviewer_step = rt.step(role::reviewer, started.mission_id, "repo_search");
    CHECK(!reviewer_step.ok && reviewer_step.refused && contains(reviewer_step.reason, "reviewer"));
    auto step = rt.step(role::engineer, started.mission_id, "repo_search", {{"query", "argus"}});
    CHECK(step.ok);
    mission mission_view;
    CHECK(rt.get_mission(started.mission_id, mission_view));
    CHECK(mission_view.steps.size() == 1 && mission_view.steps[0].tokens == 3);
    CHECK(mission_view.tokens_used == 3);

    // A tool outside the allow-list never reaches the backend.
    const size_t calls_before = backend.calls(role::engineer);
    auto blocked_tool = rt.step(role::engineer, started.mission_id, "shell_exec");
    CHECK(!blocked_tool.ok && contains(blocked_tool.reason, "allow-list"));
    CHECK(backend.calls(role::engineer) == calls_before);

    // Only the planner stages a proposal.
    auto engineer_proposal = rt.propose(role::engineer, started.mission_id, proposal_kind::memory,
            "engineer-fact", {{"key", "k"}, {"value", "v"}}, {{"source", "unit"}});
    CHECK(!engineer_proposal.ok && engineer_proposal.refused && contains(engineer_proposal.reason, "engineer"));

    auto staged = rt.propose(role::planner, started.mission_id, proposal_kind::memory,
            "preferred-gpu", {{"key", "preferred_gpu"}, {"value", "RX 6800 XT"}},
            {{"source", "unit-test:preferred-gpu"}});
    CHECK(staged.ok && staged.proposal_id.rfind("proposal-", 0) == 0);

    // A staged artifact is invisible until admitted.
    artifact stored;
    CHECK(!rt.find_artifact(proposal_kind::memory, "preferred-gpu", stored));

    // The engineer cannot admit; the manager cannot admit before review.
    auto engineer_admit = rt.admit(role::engineer, staged.proposal_id);
    CHECK(!engineer_admit.ok && engineer_admit.refused && contains(engineer_admit.reason, "engineer"));
    auto early_admit = rt.admit(role::manager, staged.proposal_id);
    CHECK(!early_admit.ok && contains(early_admit.reason, "not reviewer-approved"));

    // Only the reviewer approves.
    auto reviewed = rt.review(role::reviewer, staged.proposal_id);
    CHECK(reviewed.ok);
    CHECK(!rt.find_artifact(proposal_kind::memory, "preferred-gpu", stored));

    auto admitted = rt.admit(role::manager, staged.proposal_id);
    CHECK(admitted.ok && admitted.artifact_id.rfind("artifact-", 0) == 0);
    CHECK(rt.find_artifact(proposal_kind::memory, "preferred-gpu", stored));
    CHECK(stored.content.at("value") == "RX 6800 XT");
    CHECK(rt.get_mission(started.mission_id, mission_view) && mission_view.state == mission_state::completed);

    // The manager owns the lifecycle: abort is refused by other roles.
    auto second = rt.start_mission(role::manager, "Abort me", default_budgets());
    CHECK(second.ok);
    auto planner_abort = rt.abort_mission(role::planner, second.mission_id, "stop");
    CHECK(!planner_abort.ok && planner_abort.refused && contains(planner_abort.reason, "planner"));
    auto aborted = rt.abort_mission(role::manager, second.mission_id, "operator stop");
    CHECK(aborted.ok && aborted.state == mission_state::aborted);
    CHECK(rt.get_mission(second.mission_id, mission_view) && mission_view.stop_reason == "operator stop");

    std::cout << "[ok] lifecycle and role ownership\n";
}

void test_bounds_stop_the_mission(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    scripted_backend backend;
    backend.set_response(role::engineer, "step output", 1);
    rt.set_reason_backend(backend.function());

    // Step bound.
    budgets step_bounds = default_budgets();
    step_bounds.max_steps = 2;
    auto mission_result = rt.start_mission(role::manager, "Step bound", step_bounds);
    CHECK(mission_result.ok);
    CHECK(rt.step(role::engineer, mission_result.mission_id, "repo_search").ok);
    CHECK(rt.step(role::engineer, mission_result.mission_id, "repo_search").ok);
    const size_t calls_before = backend.calls(role::engineer);
    auto bounded_step = rt.step(role::engineer, mission_result.mission_id, "repo_search");
    CHECK(!bounded_step.ok && bounded_step.state == mission_state::bounded);
    CHECK(contains(bounded_step.reason, "max_steps"));
    CHECK(backend.calls(role::engineer) == calls_before); // no work after the bound
    mission view;
    CHECK(rt.get_mission(mission_result.mission_id, view));
    CHECK(view.state == mission_state::bounded && contains(view.stop_reason, "max_steps"));
    // A bounded mission cannot loop forever.
    auto after_bound = rt.step(role::engineer, mission_result.mission_id, "repo_search");
    CHECK(!after_bound.ok && contains(after_bound.reason, "not running"));

    // Token bound.
    budgets token_bounds = default_budgets();
    token_bounds.max_tokens = 5;
    backend.set_response(role::engineer, "expensive answer", 10);
    auto token_mission = rt.start_mission(role::manager, "Token bound", token_bounds);
    CHECK(token_mission.ok);
    auto token_step = rt.step(role::engineer, token_mission.mission_id, "repo_search");
    CHECK(!token_step.ok && token_step.state == mission_state::bounded);
    CHECK(contains(token_step.reason, "max_tokens"));
    CHECK(rt.get_mission(token_mission.mission_id, view) && view.state == mission_state::bounded);

    // Wall-clock bound through the deterministic clock seam.
    int64_t fake_now = 1000;
    rt.set_clock([&fake_now]() { return fake_now; });
    budgets time_bounds = default_budgets();
    time_bounds.max_wall_ms = 100;
    backend.set_response(role::engineer, "slow answer", 1);
    auto time_mission = rt.start_mission(role::manager, "Time bound", time_bounds);
    CHECK(time_mission.ok);
    fake_now += 200;
    auto time_step = rt.step(role::engineer, time_mission.mission_id, "repo_search");
    CHECK(!time_step.ok && time_step.state == mission_state::bounded);
    CHECK(contains(time_step.reason, "max_wall_ms"));
    CHECK(rt.get_mission(time_mission.mission_id, view) && contains(view.stop_reason, "max_wall_ms"));

    std::cout << "[ok] step, token and wall-clock bounds\n";
}

void test_rejection_and_receipts(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));

    auto started = rt.start_mission(role::manager, "Admissions", default_budgets());
    CHECK(started.ok);

    // Schema rejection: a memory proposal without a key.
    auto bad = rt.propose(role::planner, started.mission_id, proposal_kind::memory,
            "broken-memory", {{"value", "no key"}}, {{"source", "unit-test:broken"}});
    CHECK(bad.ok);
    auto rejected = rt.review(role::reviewer, bad.proposal_id);
    CHECK(!rejected.ok && !rejected.refused);
    CHECK(contains(rejected.reason, "deterministic"));
    proposal rejected_view;
    CHECK(rt.get_proposal(bad.proposal_id, rejected_view));
    CHECK(rejected_view.state == proposal_state::rejected);
    CHECK(!rejected_view.decision_reason.empty());
    CHECK(!rejected_view.review.reason.empty());

    // Manager rejection of a valid staged proposal records its reason.
    auto good = rt.propose(role::planner, started.mission_id, proposal_kind::memory,
            "unwanted-memory", {{"key", "unwanted"}, {"value", 1}}, {{"source", "unit-test:unwanted"}});
    CHECK(good.ok);

    // One admission candidate is staged before the manager rejects `good`, so
    // the mission stays active after that rejection.
    auto admitted_candidate = rt.propose(role::planner, started.mission_id, proposal_kind::memory,
            "kept-memory", {{"key", "kept"}, {"value", true}}, {{"source", "unit-test:kept"}});
    CHECK(admitted_candidate.ok);

    auto manager_reject = rt.reject(role::manager, good.proposal_id, "not needed for this mission");
    CHECK(manager_reject.ok);
    CHECK(rt.get_proposal(good.proposal_id, rejected_view));
    CHECK(rejected_view.state == proposal_state::rejected);
    CHECK(rejected_view.decision_reason == "not needed for this mission");

    CHECK(rt.review(role::reviewer, admitted_candidate.proposal_id).ok);
    auto admitted = rt.admit(role::manager, admitted_candidate.proposal_id);
    CHECK(admitted.ok);

    // Every admission and rejection is in the mirrored ledger.
    const auto events = read_receipts(rt.receipts_path());
    CHECK(count_receipts(events, "argus.proposal_admitted", admitted_candidate.proposal_id) == 1);
    CHECK(count_receipts(events, "argus.proposal_rejected", bad.proposal_id) == 1);
    CHECK(count_receipts(events, "argus.proposal_rejected", good.proposal_id) == 1);
    CHECK(rt.receipt_count() == events.size());
    bool saw_start = false;
    for (const auto & event : events) {
        if (event.event_type == "argus.mission_started" && event.run_id == started.mission_id) saw_start = true;
    }
    CHECK(saw_start);

    std::cout << "[ok] reviewer/manager rejections and ledger receipts\n";
}

void test_verification_blocks_admission(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    auto started = rt.start_mission(role::manager, "Verification", default_budgets());
    CHECK(started.ok);

    const nlohmann::json procedure = {{"steps", {"open the file", "rewrite the value"}}};
    auto no_dry_run = rt.propose(role::planner, started.mission_id, proposal_kind::procedure,
            "proc-a", procedure, {{"source", "unit-test:proc-a"}});
    CHECK(no_dry_run.ok);
    auto reviewed = rt.review(role::reviewer, no_dry_run.proposal_id);
    CHECK(!reviewed.ok && contains(reviewed.reason, "verification"));
    auto admit_after_failure = rt.admit(role::manager, no_dry_run.proposal_id);
    CHECK(!admit_after_failure.ok && contains(admit_after_failure.reason, "not reviewer-approved"));

    // A failing dry run blocks a fresh candidate.
    rt.set_procedure_dry_run([](const proposal &, std::string & detail) {
        detail = "dry run touched the sandbox and failed";
        return false;
    });
    auto failing = rt.propose(role::planner, started.mission_id, proposal_kind::procedure,
            "proc-b", {{"steps", {"delete everything"}}}, {{"source", "unit-test:proc-b"}});
    CHECK(failing.ok);
    auto failed_review = rt.review(role::reviewer, failing.proposal_id);
    CHECK(!failed_review.ok && contains(failed_review.reason, "verification"));
    CHECK(!rt.admit(role::manager, failing.proposal_id).ok);

    // A passing dry run admits.
    rt.set_procedure_dry_run([](const proposal & candidate, std::string & detail) {
        detail = "dry run ok for " + candidate.name;
        return true;
    });
    auto passing = rt.propose(role::planner, started.mission_id, proposal_kind::procedure,
            "proc-c", {{"steps", {"safe step"}}}, {{"source", "unit-test:proc-c"}});
    CHECK(passing.ok);
    CHECK(rt.review(role::reviewer, passing.proposal_id).ok);
    CHECK(rt.admit(role::manager, passing.proposal_id).ok);
    artifact stored;
    CHECK(rt.find_artifact(proposal_kind::procedure, "proc-c", stored));
    CHECK(!rt.find_artifact(proposal_kind::procedure, "proc-b", stored));

    // Skill probe: absent probe refuses, a failing probe refuses, a pass admits.
    // A fresh mission: the procedure mission completed with proc-c admitted.
    auto skill_mission = rt.start_mission(role::manager, "Verification skills", default_budgets());
    CHECK(skill_mission.ok);
    auto skill = rt.propose(role::planner, skill_mission.mission_id, proposal_kind::skill,
            "skill-a", {{"steps", {"echo"}}, {"description", "probe me"}}, {{"source", "unit-test:skill-a"}});
    CHECK(skill.ok);
    CHECK(!rt.review(role::reviewer, skill.proposal_id).ok);
    rt.set_skill_probe([](const proposal &, std::string & detail) { detail = "probe failed"; return false; });
    auto skill2 = rt.propose(role::planner, skill_mission.mission_id, proposal_kind::skill,
            "skill-b", {{"steps", {"echo b"}}, {"description", "probe me too"}}, {{"source", "unit-test:skill-b"}});
    CHECK(skill2.ok);
    CHECK(!rt.review(role::reviewer, skill2.proposal_id).ok);
    rt.set_skill_probe([](const proposal & candidate, std::string & detail) {
        detail = "probe ok for " + candidate.name;
        return true;
    });
    auto skill3 = rt.propose(role::planner, skill_mission.mission_id, proposal_kind::skill,
            "skill-c", {{"steps", {"echo c"}}}, {{"source", "unit-test:skill-c"}});
    CHECK(skill3.ok);
    CHECK(rt.review(role::reviewer, skill3.proposal_id).ok);
    CHECK(rt.admit(role::manager, skill3.proposal_id).ok);

    std::cout << "[ok] verification gates procedure and skill admission\n";
}

void test_durable_reload(const std::string & dir) {
    uint64_t journal_records = 0;
    size_t receipts = 0;
    std::string mission_id;
    std::string artifact_id;
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir, &error));
        scripted_backend backend;
        backend.set_response(role::engineer, "durable step", 2);
        rt.set_reason_backend(backend.function());
        auto started = rt.start_mission(role::manager, "Durable mission", default_budgets());
        CHECK(started.ok);
        mission_id = started.mission_id;
        CHECK(rt.step(role::engineer, mission_id, "repo_search").ok);
        auto staged = rt.propose(role::planner, mission_id, proposal_kind::memory,
                "durable-memory", {{"key", "durable"}, {"value", "survives"}},
                {{"source", "unit-test:durable"}});
        CHECK(staged.ok);
        CHECK(rt.review(role::reviewer, staged.proposal_id).ok);
        auto admitted = rt.admit(role::manager, staged.proposal_id);
        CHECK(admitted.ok);
        artifact_id = admitted.artifact_id;
        journal_records = rt.journal_records();
        receipts = rt.receipt_count();
    }

    // Fresh runtime instance: missions, proposals and admitted artifacts are
    // restored from the journal/snapshots/artifact store.
    runtime reopened;
    std::string error;
    CHECK(reopened.open(dir, &error));
    CHECK(reopened.journal_records() == journal_records);
    CHECK(reopened.receipt_count() == receipts);
    mission view;
    CHECK(reopened.get_mission(mission_id, view));
    CHECK(view.state == mission_state::completed);
    CHECK(view.steps.size() == 1 && view.steps[0].output == "durable step");
    artifact stored;
    CHECK(reopened.get_artifact(artifact_id, stored));
    CHECK(stored.content.at("value") == "survives");
    CHECK(reopened.find_artifact(proposal_kind::memory, "durable-memory", stored));
    CHECK(reopened.artifacts().size() == 1);
    const auto events = read_receipts(reopened.receipts_path());
    CHECK(events.size() == receipts);

    // A tampered journal is refused instead of silently rebuilt.
    const fs::path journal = reopened.journal_path();
    reopened.close();
    std::string raw;
    {
        std::ifstream in(journal, std::ios::binary);
        raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const size_t at = raw.find("durable-memory");
    CHECK(at != std::string::npos);
    raw.replace(at, std::string("durable-memory").size(), "durable-memorX");
    {
        std::ofstream out(journal, std::ios::binary | std::ios::trunc);
        out << raw;
    }
    runtime tampered;
    CHECK(!tampered.open(dir, &error));
    CHECK(!error.empty());

    std::cout << "[ok] durable reload of missions and admitted artifacts\n";
}

void test_trigger_launch_identity(const std::string & dir) {
    const std::string dispatch = "trigger-dispatch:" + std::string(64, 'a');
    std::string id, error;
    {
        runtime rt;
        CHECK(rt.open(dir, &error));
        const auto initial = rt.start_mission(role::manager, "Inspect event", default_budgets(), dispatch);
        CHECK(initial.ok);
        id = initial.mission_id;
        const auto prior_records = rt.journal_records();
        const auto retry = rt.start_mission(role::manager, "Inspect event", default_budgets(), dispatch);
        CHECK(retry.ok && retry.mission_id == id && rt.journal_records() == prior_records);
        const auto conflict = rt.start_mission(role::manager, "Changed event", default_budgets(), dispatch);
        CHECK(!conflict.ok && rt.journal_records() == prior_records);
        CHECK(!rt.step(role::engineer, id, "repo_search").ok);
        CHECK(!rt.finish_trigger_mission(id, "wrong", "aux-worker-receipt", "completed", "model final", 5).ok);
        const auto finished = rt.finish_trigger_mission(id, dispatch.substr(17), "aux-worker-receipt", "completed",
                "model final, goal not independently verified", 5);
        CHECK(finished.ok && finished.state == mission_state::completed);
        mission completed;
        CHECK(rt.get_mission(id, completed) && completed.steps.size() == 1 && completed.tokens_used == 5);
        CHECK(completed.steps[0].output == "aux-worker-receipt");
        const auto terminal_records = rt.journal_records();
        CHECK(rt.finish_trigger_mission(id, dispatch.substr(17), "aux-worker-receipt", "completed", "model final", 5).ok);
        CHECK(rt.journal_records() == terminal_records);
        // Sweep IDs remain one-to-many.
        const auto a = rt.start_mission(role::manager, "First role", default_budgets(), "run-fixture");
        const auto b = rt.start_mission(role::manager, "Second role", default_budgets(), "run-fixture");
        CHECK(a.ok && b.ok && a.mission_id != b.mission_id);
    }
    {
        runtime rt;
        CHECK(rt.open(dir, &error));
        const auto before = rt.journal_records();
        CHECK(rt.start_mission(role::manager, "Inspect event", default_budgets(), dispatch).mission_id == id);
        CHECK(rt.journal_records() == before);
        mission completed;
        CHECK(rt.get_mission(id, completed) && completed.state == mission_state::completed && completed.tokens_used == 5);
        CHECK(rt.finish_trigger_mission(id, dispatch.substr(17), "aux-worker-receipt", "completed", "model final", 5).ok);
        CHECK(rt.journal_records() == before);
        auto changed_bounds = default_budgets(); ++changed_bounds.max_tokens;
        CHECK(!rt.start_mission(role::manager, "Inspect event", changed_bounds, dispatch).ok);
        CHECK(rt.journal_records() == before);
    }
    std::cout << "[ok] durable trigger mission identity and restart\n";
}

void test_trigger_shared_journal(const std::string & dir) {
    runtime first, second;
    std::string error;
    CHECK(first.open(dir, &error));
    CHECK(second.open(dir, &error));
    const std::string dispatch = std::string(64, 'b');
    const auto launched = first.start_mission(role::manager, "shared trigger", default_budgets(), "trigger-dispatch:" + dispatch);
    CHECK(launched.ok);
    // A stale process cannot append a competing record using the same seq/hash.
    CHECK(!second.start_mission(role::manager, "duplicate", default_budgets()).ok);
    CHECK(second.refresh_if_stale(&error));
    mission view;
    CHECK(second.get_mission(launched.mission_id, view));
    const auto completed = second.finish_trigger_mission(launched.mission_id, dispatch, "aux-shared-receipt", "completed", "model final", 4);
    CHECK(completed.ok);
    CHECK(first.refresh_if_stale(&error));
    CHECK(first.get_mission(launched.mission_id, view) && view.state == mission_state::completed);
    CHECK(first.start_mission(role::manager, "shared trigger", default_budgets(), "trigger-dispatch:" + dispatch).mission_id == launched.mission_id);
    CHECK(first.journal_records() == second.journal_records());
    std::cout << "[ok] stale Argus journal refusal and shared trigger handoff\n";
}

// 1190 - sub-missions: a deep chain stops at max_depth with a clean error on
// the parent, a narrowed tree budget applies below the spawn, and a finished
// parent can never be spawned under.
void test_deep_chain(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    CHECK(rt.get_tree_budgets().max_depth == 3); // documented default
    tree_budgets bounds;
    bounds.max_depth = 2;
    rt.set_tree_budgets(bounds);

    auto root = rt.start_mission(role::manager, "Deep chain root", default_budgets());
    CHECK(root.ok);
    auto child = rt.spawn_mission(role::manager, root.mission_id, "Deep chain child", default_budgets());
    CHECK(child.ok && child.depth == 1 && child.parent_id == root.mission_id);
    CHECK(child.root_id == root.mission_id);
    auto grand = rt.spawn_mission(role::manager, child.mission_id, "Deep chain grandchild", default_budgets());
    CHECK(grand.ok && grand.depth == 2 && grand.root_id == root.mission_id);

    const auto before = rt.journal_records();
    auto too_deep = rt.spawn_mission(role::manager, grand.mission_id, "Deep chain too deep", default_budgets());
    CHECK(!too_deep.ok && too_deep.refused);
    CHECK(contains(too_deep.reason, "max_depth"));
    // The error goes back to the parent: it names the parent, keeps its state
    // and is journaled durably.
    CHECK(too_deep.mission_id == grand.mission_id && too_deep.depth == 2);
    CHECK(too_deep.state == mission_state::running);
    CHECK(rt.journal_records() == before + 1);
    mission view;
    CHECK(rt.get_mission(grand.mission_id, view));
    CHECK(view.state == mission_state::running);

    // A narrowed spawn budget governs the new mission and everything below.
    tree_budgets narrow;
    narrow.max_depth = 1;
    auto narrow_refused = rt.spawn_mission(role::manager, child.mission_id, "Narrow too deep",
            default_budgets(), std::string(), narrow);
    CHECK(!narrow_refused.ok && contains(narrow_refused.reason, "max_depth"));

    // A finished parent refuses a spawn cleanly.
    CHECK(rt.abort_mission(role::manager, root.mission_id, "root finished").ok);
    auto under_finished = rt.spawn_mission(role::manager, root.mission_id, "Orphan attempt", default_budgets());
    CHECK(!under_finished.ok && under_finished.refused);
    CHECK(contains(under_finished.reason, "finished"));

    // Only the manager owns spawning.
    auto planner_spawn = rt.spawn_mission(role::planner, child.mission_id, "Planner attempt", default_budgets());
    CHECK(!planner_spawn.ok && planner_spawn.refused && contains(planner_spawn.reason, "planner"));

    std::cout << "[ok] deep chain, depth bound and clean parent error\n";
}

// 1190 - a mission can never spawn itself or an ancestor, by id or by
// normalized goal.
void test_cycle_attempt(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    auto root = rt.start_mission(role::manager, "Cycle root", default_budgets());
    CHECK(root.ok);
    auto child = rt.spawn_mission(role::manager, root.mission_id, "Cycle child", default_budgets());
    CHECK(child.ok);

    // Same normalized goal as an ancestor: case and whitespace do not hide it.
    auto goal_cycle = rt.spawn_mission(role::manager, child.mission_id, "  CYCLE   root ", default_budgets());
    CHECK(!goal_cycle.ok && goal_cycle.refused && contains(goal_cycle.reason, "cycle"));
    CHECK(goal_cycle.mission_id == child.mission_id);
    // Repeating the parent's own goal is a cycle too.
    auto parent_goal = rt.spawn_mission(role::manager, child.mission_id, "Cycle child", default_budgets());
    CHECK(!parent_goal.ok && contains(parent_goal.reason, "cycle"));
    // By id: requesting an ancestor's id.
    auto id_cycle = rt.spawn_mission(role::manager, child.mission_id, "Unique goal one",
            default_budgets(), root.mission_id);
    CHECK(!id_cycle.ok && contains(id_cycle.reason, "ancestor"));
    // Requesting the parent's own id.
    auto self_parent = rt.spawn_mission(role::manager, child.mission_id, "Unique goal two",
            default_budgets(), child.mission_id);
    CHECK(!self_parent.ok && contains(self_parent.reason, "cycle"));
    // A unique goal still spawns.
    auto unique = rt.spawn_mission(role::manager, child.mission_id, "Unique goal three", default_budgets());
    CHECK(unique.ok);
    CHECK(rt.missions().size() == 3);

    std::cout << "[ok] cycle attempts by id and normalized goal are refused\n";
}

// 1190 - one total budget per root mission: mission count, steps, tokens and
// wall clock are each enforced across the whole tree.
void test_budget_exhaustion(const std::string & dir) {
    // Mission count.
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir, &error));
        tree_budgets bounds;
        bounds.max_missions = 3;
        rt.set_tree_budgets(bounds);
        auto root = rt.start_mission(role::manager, "Budget root", default_budgets());
        CHECK(root.ok);
        CHECK(rt.spawn_mission(role::manager, root.mission_id, "Budget child 1", default_budgets()).ok);
        CHECK(rt.spawn_mission(role::manager, root.mission_id, "Budget child 2", default_budgets()).ok);
        auto refused = rt.spawn_mission(role::manager, root.mission_id, "Budget child 3", default_budgets());
        CHECK(!refused.ok && refused.refused && contains(refused.reason, "max_missions"));
        CHECK(rt.missions().size() == 3);
    }
    // Steps shared by the tree.
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir + "-steps", &error));
        scripted_backend backend;
        backend.set_response(role::engineer, "tree step", 1);
        rt.set_reason_backend(backend.function());
        tree_budgets bounds;
        bounds.max_total_steps = 2;
        rt.set_tree_budgets(bounds);
        auto root = rt.start_mission(role::manager, "Step budget root", default_budgets());
        auto child = rt.spawn_mission(role::manager, root.mission_id, "Step budget child", default_budgets());
        CHECK(root.ok && child.ok);
        CHECK(rt.step(role::engineer, root.mission_id, "repo_search").ok);
        CHECK(rt.step(role::engineer, child.mission_id, "repo_search").ok);
        auto bounded = rt.step(role::engineer, child.mission_id, "repo_search");
        CHECK(!bounded.ok && bounded.state == mission_state::bounded);
        CHECK(contains(bounded.reason, "tree max_total_steps"));
        mission view;
        CHECK(rt.get_mission(child.mission_id, view));
        CHECK(view.state == mission_state::bounded && view.returned);
        auto spawn_after = rt.spawn_mission(role::manager, root.mission_id, "After step budget", default_budgets());
        CHECK(!spawn_after.ok && contains(spawn_after.reason, "max_total_steps"));
    }
    // Tokens shared by the tree.
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir + "-tokens", &error));
        scripted_backend backend;
        backend.set_response(role::engineer, "token answer", 3);
        rt.set_reason_backend(backend.function());
        tree_budgets bounds;
        bounds.max_total_tokens = 5;
        rt.set_tree_budgets(bounds);
        auto root = rt.start_mission(role::manager, "Token budget root", default_budgets());
        auto child = rt.spawn_mission(role::manager, root.mission_id, "Token budget child", default_budgets());
        CHECK(root.ok && child.ok);
        CHECK(rt.step(role::engineer, root.mission_id, "repo_search").ok);
        auto token_step = rt.step(role::engineer, child.mission_id, "repo_search");
        CHECK(!token_step.ok && token_step.state == mission_state::bounded);
        CHECK(contains(token_step.reason, "tree max_total_tokens"));
    }
    // Wall clock shared by the tree, through the deterministic clock seam.
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir + "-wall", &error));
        int64_t fake_now = 1000;
        rt.set_clock([&fake_now]() { return fake_now; });
        tree_budgets bounds;
        bounds.max_total_wall_ms = 100;
        rt.set_tree_budgets(bounds);
        auto root = rt.start_mission(role::manager, "Wall budget root", default_budgets());
        CHECK(root.ok);
        fake_now += 200;
        auto refused = rt.spawn_mission(role::manager, root.mission_id, "Wall budget child", default_budgets());
        CHECK(!refused.ok && contains(refused.reason, "max_total_wall_ms"));
        scripted_backend backend;
        backend.set_response(role::engineer, "late", 1);
        rt.set_reason_backend(backend.function());
        auto bounded = rt.step(role::engineer, root.mission_id, "repo_search");
        CHECK(!bounded.ok && bounded.state == mission_state::bounded);
        CHECK(contains(bounded.reason, "tree max_total_wall_ms"));
    }

    std::cout << "[ok] tree mission, step, token and wall budgets stop the tree\n";
}

// A0/A1 - every cap defaults to 0 = unlimited; explicit values still bound;
// narrowing treats 0 as infinity for all five caps; negatives are rejected.
void test_unlimited_defaults(const std::string & dir) {
    budgets defaults;
    CHECK(defaults.max_steps == 0 && defaults.max_wall_ms == 0 && defaults.max_tokens == 0);
    tree_budgets tree_defaults;
    CHECK(tree_defaults.max_total_steps == 0 && tree_defaults.max_total_tokens == 0 &&
          tree_defaults.max_total_wall_ms == 0);

    std::string error;
    budgets parsed;
    CHECK(budgets_from_json({{"max_steps", 0}, {"max_wall_ms", 0}, {"max_tokens", 0}}, parsed, error));
    CHECK(parsed.max_steps == 0 && parsed.max_wall_ms == 0 && parsed.max_tokens == 0);
    CHECK(!budgets_from_json({{"max_steps", -1}}, parsed, error));
    CHECK(!budgets_from_json({{"max_wall_ms", -1}}, parsed, error));
    CHECK(!budgets_from_json({{"max_tokens", -1}}, parsed, error));
    tree_budgets parsed_tree;
    CHECK(tree_budgets_from_json({{"max_total_steps", 0}, {"max_total_tokens", 0}, {"max_total_wall_ms", 0}}, parsed_tree, error));
    CHECK(!tree_budgets_from_json({{"max_total_steps", -1}}, parsed_tree, error));
    CHECK(!tree_budgets_from_json({{"max_total_tokens", -1}}, parsed_tree, error));
    CHECK(!tree_budgets_from_json({{"max_total_wall_ms", -1}}, parsed_tree, error));

    runtime rt;
    CHECK(rt.open(dir, &error));
    scripted_backend backend;
    backend.set_response(role::engineer, "unbounded answer", 1000);
    rt.set_reason_backend(backend.function());
    int64_t fake_now = 1000000;
    rt.set_clock([&fake_now]() { return fake_now; });

    budgets open_bounds;
    open_bounds.allowed_tools = {"repo_search"};
    auto started = rt.start_mission(role::manager, "Unbounded mission", open_bounds);
    CHECK(started.ok);
    // 12 steps (> old max_steps 8), 12000 tokens (> old 4096), far future clock:
    // no default cap may bind.
    for (int i = 0; i < 12; ++i) {
        fake_now += 3600000;
        CHECK(rt.step(role::engineer, started.mission_id, "repo_search").ok);
    }
    mission view;
    CHECK(rt.get_mission(started.mission_id, view));
    CHECK(view.state == mission_state::running && view.steps.size() == 12 && view.tokens_used == 12000);

    // Narrowing: 0 (unlimited) never widens, and a finite narrow over an
    // unlimited parent imposes the finite cap.
    tree_budgets finite_tree;
    finite_tree.max_total_steps = 3;
    finite_tree.max_total_tokens = 7000;
    finite_tree.max_total_wall_ms = 9000;
    runtime rt2;
    CHECK(rt2.open(dir + "-narrow", &error));
    rt2.set_tree_budgets(finite_tree);
    auto root2 = rt2.start_mission(role::manager, "Finite root", open_bounds);
    CHECK(root2.ok);
    tree_budgets unlimited_narrow; // all zeros
    auto child2 = rt2.spawn_mission(role::manager, root2.mission_id, "Child under unlimited narrow",
            open_bounds, std::string(), unlimited_narrow);
    CHECK(child2.ok);
    mission child_view;
    CHECK(rt2.get_mission(child2.mission_id, child_view));
    CHECK(child_view.tree.max_total_steps == 3 && child_view.tree.max_total_tokens == 7000 &&
          child_view.tree.max_total_wall_ms == 9000);

    runtime rt3;
    CHECK(rt3.open(dir + "-narrow2", &error));
    auto root3 = rt3.start_mission(role::manager, "Unlimited root", open_bounds);
    CHECK(root3.ok);
    auto child3 = rt3.spawn_mission(role::manager, root3.mission_id, "Child under finite narrow",
            open_bounds, std::string(), finite_tree);
    CHECK(child3.ok);
    CHECK(rt3.get_mission(child3.mission_id, child_view));
    CHECK(child_view.tree.max_total_steps == 3 && child_view.tree.max_total_tokens == 7000 &&
          child_view.tree.max_total_wall_ms == 9000);

    std::cout << "[ok] unlimited defaults, negative rejection, 0-narrowing (all five caps)\n";
}

// 1190 - malformed mission JSON is a refusal, never an exception, and nothing
// is created by a refused spawn.
void test_malformed_mission_input(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    auto root = rt.start_mission(role::manager, "Malformed root", default_budgets());
    CHECK(root.ok);
    auto refused_json = [&](const nlohmann::json & value) {
        try {
            const auto result = rt.spawn_mission_json(role::manager, root.mission_id, value);
            return result.refused && !result.ok;
        } catch (const std::exception &) {
            return false; // malformed input must never throw
        }
    };
    CHECK(refused_json(nlohmann::json::array()));
    CHECK(refused_json(nlohmann::json::object()));
    CHECK(refused_json({{"goal", 5}}));
    CHECK(refused_json({{"goal", "   "}}));
    // A goal longer than the old 4096 arbitrary clip is accepted in full.
    CHECK(rt.spawn_mission_json(role::manager, root.mission_id,
            {{"goal", std::string(5000, 'x')}}).ok);
    CHECK(refused_json({{"goal", "bad budgets"}, {"budgets", {{"max_steps", -1}}}}));
    CHECK(refused_json({{"goal", "bad tree"}, {"tree", {{"max_depth", 0}}}}));
    CHECK(refused_json({{"goal", "unknown tree"}, {"tree", {{"depth", 2}}}}));
    CHECK(refused_json({{"goal", "bad id"}, {"mission_id", 42}}));
    CHECK(refused_json({{"goal", "unknown field"}, {"extra", true}}));
    CHECK(refused_json({{"goal", "bad parent"}, {"parent_id", 7}}));

    auto missing = rt.spawn_mission(role::manager, "mission-missing", "Missing parent", default_budgets());
    CHECK(!missing.ok && missing.refused && contains(missing.reason, "unknown parent"));
    auto duplicate = rt.spawn_mission(role::manager, root.mission_id, "Duplicate id",
            default_budgets(), root.mission_id);
    CHECK(!duplicate.ok && contains(duplicate.reason, "cycle"));
    // A non-ancestor live id is reported as a duplicate.
    auto cousin = rt.spawn_mission(role::manager, root.mission_id, "Cousin", default_budgets());
    CHECK(cousin.ok);
    auto duplicate_cousin = rt.spawn_mission(role::manager, root.mission_id, "Duplicate cousin",
            default_budgets(), cousin.mission_id);
    CHECK(!duplicate_cousin.ok && contains(duplicate_cousin.reason, "duplicate"));
    CHECK(rt.missions().size() == 3); // no refusal created a mission (root + long-goal + cousin)

    // A child inherits the parent's budgets when the request omits them.
    auto inherited = rt.spawn_mission_json(role::manager, root.mission_id, {{"goal", "Inherited budgets"}});
    CHECK(inherited.ok);
    mission inherited_view;
    CHECK(rt.get_mission(inherited.mission_id, inherited_view));
    CHECK(inherited_view.bounds.allowed_tools == default_budgets().allowed_tools);

    std::cout << "[ok] malformed mission input is refused, never thrown\n";
}

// 1190 - concurrent spawns are serialized: the tree budget holds exactly and
// one requested id has exactly one winner.
void test_concurrent_spawn(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    tree_budgets bounds;
    bounds.max_missions = 4;
    rt.set_tree_budgets(bounds);
    auto root = rt.start_mission(role::manager, "Concurrent root", default_budgets());
    CHECK(root.ok);

    std::mutex guard;
    std::set<std::string> ids;
    int successes = 0;
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i) {
        workers.emplace_back([&, i]() {
            auto spawned = rt.spawn_mission(role::manager, root.mission_id,
                    "Concurrent worker " + std::to_string(i), default_budgets());
            if (!spawned.ok) return;
            std::lock_guard<std::mutex> lock(guard);
            ++successes;
            ids.insert(spawned.mission_id);
        });
    }
    for (auto & worker : workers) worker.join();
    CHECK(successes == 3); // root + 3 == max_missions
    CHECK(ids.size() == 3);
    CHECK(rt.missions().size() == 4);

    // The same requested id raced twice: exactly one mission exists.
    auto second_root = rt.start_mission(role::manager, "Concurrent id root", default_budgets());
    CHECK(second_root.ok);
    int winners = 0;
    std::vector<std::thread> duplicates;
    for (int i = 0; i < 2; ++i) {
        duplicates.emplace_back([&]() {
            auto spawned = rt.spawn_mission(role::manager, second_root.mission_id,
                    "Duplicate id goal", default_budgets(), "requested-unique-id");
            if (!spawned.ok) return;
            std::lock_guard<std::mutex> lock(guard);
            ++winners;
        });
    }
    for (auto & worker : duplicates) worker.join();
    CHECK(winners == 1);

    std::cout << "[ok] concurrent spawns respect the budget and id uniqueness\n";
}

// 1190 - restart/replay from the journal: the forest, returns and promotions
// are reconstructed, a child left running under a finished parent is closed,
// and the repair is idempotent.
void test_restart_and_replay(const std::string & dir) {
    std::string root_id, child_id, grand_id;
    uint64_t journal_records = 0;
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir, &error));
        tree_budgets bounds;
        bounds.max_depth = 2;
        bounds.max_missions = 6;
        bounds.max_total_steps = 32;
        bounds.max_total_tokens = 4096;
        rt.set_tree_budgets(bounds);
        scripted_backend backend;
        backend.set_response(role::engineer, "replayed step", 2);
        rt.set_reason_backend(backend.function());

        auto root = rt.start_mission(role::manager, "Replay root", default_budgets());
        auto child = rt.spawn_mission(role::manager, root.mission_id, "Replay child", default_budgets());
        auto grand = rt.spawn_mission(role::manager, child.mission_id, "Replay grandchild", default_budgets());
        CHECK(root.ok && child.ok && grand.ok);
        root_id = root.mission_id;
        child_id = child.mission_id;
        grand_id = grand.mission_id;
        CHECK(rt.step(role::engineer, grand_id, "repo_search").ok);
        CHECK(rt.abort_mission(role::manager, grand_id, "replay abort").ok);
        CHECK(rt.promote_mission(role::manager, grand_id, "promoted summary").ok);
        auto twice = rt.promote_mission(role::manager, grand_id, "twice");
        CHECK(!twice.ok && contains(twice.reason, "already"));
        // The crash shape: the root finishes while the child still runs.
        CHECK(rt.abort_mission(role::manager, root_id, "root done while child runs").ok);
        journal_records = rt.journal_records();
    }
    {
        // Force a pure journal replay: drop the snapshot cache.
        for (const auto & entry : fs::directory_iterator(fs::path(dir) / "snapshots")) {
            fs::remove(entry.path());
        }
        runtime rt;
        std::string error;
        CHECK(rt.open(dir, &error));
        CHECK(rt.journal_records() >= journal_records); // repair appended the missing records
        mission root, child, grand;
        CHECK(rt.get_mission(root_id, root));
        CHECK(root.parent_id.empty() && root.depth == 0 && root.root_id == root_id);
        CHECK(rt.get_mission(child_id, child));
        CHECK(child.parent_id == root_id && child.depth == 1 && child.root_id == root_id);
        CHECK(rt.get_mission(grand_id, grand));
        CHECK(grand.depth == 2 && grand.returned && grand.promoted);
        CHECK(grand.promotion_summary == "promoted summary");
        // The child was still running under a finished parent: it is closed
        // and returned by the replay repair, never left running forever.
        CHECK(mission_state_terminal(child.state));
        CHECK(child.returned);
        CHECK(contains(child.stop_reason, "parent"));
        const auto root_view = nlohmann::json::parse(rt.mission_json(root_id).dump());
        CHECK(root_view.at("children").size() == 1);
        CHECK(root_view.at("tree_usage").at("missions").get<int>() == 3);
        const auto events = read_receipts(rt.receipts_path());
        CHECK(count_receipts(events, "argus.mission_spawned", "") == 2);
        // The aborted grandchild and the child closed by the replay repair.
        CHECK(count_receipts(events, "argus.mission_returned", "") == 2);
        CHECK(count_receipts(events, "argus.mission_promoted", "") == 1);
        // A second replay appends nothing: the repair is idempotent.
        const uint64_t after_first = rt.journal_records();
        rt.close();
        runtime again;
        CHECK(again.open(dir, &error));
        CHECK(again.journal_records() == after_first);
    }

    std::cout << "[ok] restart replays the mission forest and repairs a crash\n";
}

} // namespace

static void test_reason_callback_reentry(const std::string & dir) {
    runtime rt;
    std::string error, id;
    CHECK(rt.open(dir, &error));
    rt.set_reason_backend([&](role, const std::string &, std::string & output, int64_t & tokens, std::string &) {
        mission current;
        CHECK(rt.get_mission(id, current)); // callback may use normal runtime tools
        output = "completed"; tokens = 1; return true;
    });
    const auto started = rt.start_mission(role::manager, "reentrant reasoning", default_budgets());
    CHECK(started.ok); id = started.mission_id;
    CHECK(rt.step(role::engineer, id, "repo_search").ok);
    rt.close();
}

int main(int argc, char ** argv) {
    try {
        fs::path root;
        if (argc > 1) {
            root = fs::path(argv[1]);
        } else {
            root = fs::temp_directory_path() / "argus-test-data";
        }
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        root /= "run-" + std::to_string(nonce);
        fs::create_directories(root);

        test_reason_callback_reentry((root / "reason-reentry").u8string());
        test_lifecycle_and_role_ownership((root / "lifecycle").u8string());
        test_bounds_stop_the_mission((root / "bounds").u8string());
        test_rejection_and_receipts((root / "receipts").u8string());
        test_verification_blocks_admission((root / "verification").u8string());
        test_durable_reload((root / "durable").u8string());
        test_trigger_launch_identity((root / "trigger-launch").u8string());
        test_trigger_shared_journal((root / "trigger-shared").u8string());
        test_deep_chain((root / "deep-chain").u8string());
        test_cycle_attempt((root / "cycle").u8string());
        test_budget_exhaustion((root / "tree-budget").u8string());
        test_unlimited_defaults((root / "unlimited").u8string());
        test_malformed_mission_input((root / "malformed").u8string());
        test_concurrent_spawn((root / "concurrent").u8string());
        test_restart_and_replay((root / "restart").u8string());

        std::error_code ec;
        fs::remove_all(root, ec);
        std::cout << "PASS test-argus-mission checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "FAIL test-argus-mission checks=" << checks << ": " << ex.what() << "\n";
        return 1;
    }
}
