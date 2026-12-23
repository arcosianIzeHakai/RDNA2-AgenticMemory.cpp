// 1257 - definition-of-done gate: incomplete work cannot finalize or promote,
// a verdict flips only on reviewer-verified evidence, self-attestation is
// refused, and tasks without a declared DoD are unchanged. The Argus
// integration is exercised against the real mission runtime.
#include "server-definition-of-done.h"
#include "server-argus.h"
#include "server-skill-storage.h"
#include <fstream>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_definition_of_done;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

std::vector<criterion> two_criteria() {
    return {{{"c1", "the unit test passes", true}, {"c2", "the artifact is reviewed", true}}};
}

void test_gate_rules() {
    gate g;
    std::string reason;
    std::string cred_error;
    CHECK(g.set_credential("reviewer-secret", "reviewer", "unit-test-reviewer", &cred_error));
    CHECK(g.set_credential("engineer-secret", "engineer", "unit-test-engineer", &cred_error));
    CHECK(g.credential_count() == 2);
    const principal reviewer = g.authenticate("reviewer-secret");
    const principal engineer = g.authenticate("engineer-secret");
    CHECK(bool(reviewer) && reviewer.role() == "reviewer");
    CHECK(bool(engineer) && engineer.role() == "engineer");
    // A role string is not a credential: model output claiming "reviewer"
    // never authenticates.
    CHECK(!g.authenticate("reviewer"));
    CHECK(!g.authenticate(""));
    CHECK(!g.set_credential("", "reviewer", "x", &cred_error));
    CHECK(g.can_complete("no-dod-task", reason)); // unchanged path
    CHECK(reason.empty());
    CHECK(g.can_promote("no-dod-task", reason)); // promotion path unchanged too

    std::string error;
    CHECK(!g.declare("task-1", {}, &error));
    CHECK(!g.declare("", two_criteria(), &error));
    CHECK(g.declare("task-1", two_criteria(), &error));
    CHECK(g.declared("task-1"));
    CHECK(!g.can_complete("task-1", reason));
    CHECK(reason.find("pending") != std::string::npos);
    CHECK(reason.find("0/2") != std::string::npos);
    CHECK(!g.can_promote("task-1", reason)); // promotion blocked while pending

    // The executor cannot attest its own work.
    CHECK(!g.self_attest("task-1", "engineer",
            {{"c1", "test", "sha-1", "passed"}}, "trust me", &error));
    CHECK(!error.empty());
    verdict_record record;
    CHECK(g.get("task-1", record));
    CHECK(record.state == verdict::pending);

    // Only an authenticated reviewer may verify. An unauthenticated
    // principal and a non-reviewer principal are both refused.
    CHECK(!g.verify("task-1", principal{}, {{"c1", "test", "sha-1", "passed"}},
            verdict::complete, "no identity", &error));
    CHECK(!g.verify("task-1", engineer, {{"c1", "test", "sha-1", "passed"}},
            verdict::complete, "looks done", &error));
    CHECK(g.get("task-1", record));
    CHECK(record.state == verdict::pending);

    // A complete verdict without evidence for every required criterion is
    // refused and does not flip the state.
    CHECK(!g.verify("task-1", reviewer, {{"c1", "test", "sha-1", "passed"}},
            verdict::complete, "half done", &error));
    CHECK(error.find("c2") != std::string::npos);
    CHECK(g.get("task-1", record));
    CHECK(record.state == verdict::pending);

    // With verified evidence the reviewer flips it.
    CHECK(g.verify("task-1", reviewer,
            {{"c1", "test", "sha-1", "passed"}, {"c2", "review", "sha-2", "approved"}},
            verdict::complete, "all criteria verified", &error));
    CHECK(g.get("task-1", record));
    CHECK(record.state == verdict::complete);
    CHECK(record.verifier == "reviewer");
    CHECK(record.verifier_identity == "unit-test-reviewer");
    CHECK(g.can_complete("task-1", reason));
    CHECK(g.can_promote("task-1", reason));

    // An incomplete verdict is a real state that keeps blocking.
    CHECK(g.declare("task-2", two_criteria(), &error));
    CHECK(g.verify("task-2", reviewer, {{"c1", "test", "sha-3", "failed"}},
            verdict::incomplete, "c2 not reviewed", &error));
    CHECK(!g.can_complete("task-2", reason));
    CHECK(reason.find("incomplete") != std::string::npos);
    CHECK(!g.can_promote("task-2", reason)); // promotion blocked while incomplete
    CHECK(reason.find("incomplete") != std::string::npos);

    // Re-declaring different criteria resets an unverified record.
    CHECK(g.declare("task-2", {{{"c9", "new criterion", true}}}, &error));
    CHECK(g.get("task-2", record));
    CHECK(record.state == verdict::pending);
    CHECK(record.evidence.empty());
    // A completed record cannot be silently re-declared with new criteria
    // (an identical declaration is an idempotent no-op).
    CHECK(g.declare("task-1", two_criteria(), &error));
    CHECK(!g.declare("task-1", {{{"c9", "different", true}}}, &error));

    CHECK(g.open_task_count() == 1);
    CHECK(g.open_task_ids() == std::vector<std::string>({"task-2"}));

    // Every transition is in the event stream.
    const auto events = g.take_events();
    bool saw_refusal = false;
    bool saw_self = false;
    bool saw_verified = false;
    for (const auto & event : events) {
        if (event.at("kind") == "verification_refused") saw_refusal = true;
        if (event.at("kind") == "self_attestation_refused") saw_self = true;
        if (event.at("kind") == "verified") saw_verified = true;
    }
    CHECK(saw_refusal && saw_self && saw_verified);
    const auto status = g.to_json();
    CHECK(status.at("count") == 2);
    CHECK(status.at("open") == 1);
    std::cout << "[ok] gate rules: evidence, role ownership, no-DoD path\n";
}

void test_transactional_auth_and_store(const fs::path & root) {
    fs::create_directories(root);
    std::string error, reason; verdict_record record;
    const auto path = root / "tasks.json";
    gate g;
    CHECK(g.open(path.u8string(), &error));
    CHECK(g.set_credential("private-never-persist", "reviewer", "store-reviewer", &error));
    auto reviewer = g.authenticate("private-never-persist");
    CHECK(g.declare("durable-task", two_criteria(), &error));
    CHECK(!g.verify("durable-task", reviewer,
            {{"c1", "test", "first", "ok"}, {"unknown", "test", "bad", "unbound"}}, verdict::incomplete, "invalid", &error));
    CHECK(g.get("durable-task", record) && record.evidence.empty());
    CHECK(!g.verify("durable-task", reviewer, {{"c1", "test", "first", "ok"}}, verdict::complete, "missing c2", &error));
    CHECK(g.get("durable-task", record) && record.evidence.empty());
    CHECK(!g.verify("durable-task", reviewer, {{"c1", "invented", "first", "ok"}}, verdict::incomplete, "invalid kind", &error));
    CHECK(!g.verify("durable-task", reviewer, {}, static_cast<verdict>(255), "invalid state", &error));
    CHECK(g.verify("durable-task", reviewer, {{"c1", "test", "first", "ok"}}, verdict::incomplete, "partial", &error));
    CHECK(!g.verify("durable-task", reviewer, {{"c1", "review", "first", "changed"}}, verdict::incomplete, "conflict", &error));
    CHECK(g.get("durable-task", record) && record.evidence.size() == 1 && record.evidence[0].kind == "test");
    gate other;
    CHECK(other.declare("durable-task", two_criteria(), &error));
    CHECK(!other.verify("durable-task", reviewer, {}, verdict::incomplete, "cross-gate", &error));
    g.clear_credentials();
    CHECK(!g.verify("durable-task", reviewer, {}, verdict::incomplete, "revoked", &error));
    CHECK(g.set_credential("private-never-persist", "reviewer", "store-reviewer", &error));
    CHECK(!g.verify("durable-task", reviewer, {}, verdict::incomplete, "reused token", &error));
    reviewer = g.authenticate("private-never-persist");
    gate stale;
    CHECK(stale.open(path.u8string(), &error));
    CHECK(g.verify("durable-task", reviewer,
            {{"c1", "test", "one", "passes"}, {"c2", "review", "two", "reviewed"}}, verdict::complete, "verified", &error));
    CHECK(g.can_promote("durable-task", reason));
    CHECK(stale.declare("other-task", two_criteria(), &error));
    CHECK(stale.can_complete("unknown", reason));
    CHECK(stale.open(path.u8string(), &error));
    CHECK(stale.can_complete("durable-task", reason));
    CHECK(stale.credential_count() == 0);
    CHECK(stale.get("durable-task", record) && record.verifier_identity == "store-reviewer");
    CHECK(record.evidence.size() == 3);
    const auto bytes = server_skill_storage::read(path, 4 * 1024 * 1024);
    CHECK(bytes.find("private-never-persist") == std::string::npos);
    {
        server_skill_storage::writer_lock busy(root);
        CHECK(!stale.declare("busy-task", two_criteria(), &error));
    }
    CHECK(stale.open(path.u8string(), &error));
    CHECK(!stale.declared("busy-task"));
    CHECK(stale.declare("scoped", two_criteria(), "profile", "chat", "main", &error));
    CHECK(stale.open_task_ids_for_scope("profile", "chat", "main") == std::vector<std::string>({"other-task", "scoped"}));
    CHECK(stale.open_task_ids_for_scope("profile", "chat", "other") == std::vector<std::string>({"other-task"}));
    CHECK(!stale.declare("scoped", two_criteria(), "profile", "foreign", "main", &error));
    CHECK(stale.set_credential("refresh-secret", "reviewer", "refresh-reviewer", &error));
    const auto refresh_reviewer = stale.authenticate("refresh-secret");
    CHECK(g.declare("external", two_criteria(), "other-profile", "other-chat", "main", &error));
    CHECK(stale.verify("scoped", refresh_reviewer, {}, verdict::incomplete, "credentials survived refresh", &error));
    CHECK(stale.open_task_ids_for_scope("profile", "chat", "main") == std::vector<std::string>({"other-task", "scoped"}));
    // Schema-1 records without scope fields (and without per-criterion
    // verdicts, added later) migrate as legacy global tasks.
    auto legacy = nlohmann::json::parse(server_skill_storage::read(path, 4 * 1024 * 1024));
    for (auto & row : legacy["payload"]["records"]) {
        row.erase("profile_id"); row.erase("conversation_id"); row.erase("branch_id");
        row.erase("criterion_verdicts");
    }
    legacy["sha256"] = server_skill_storage::sha256(legacy["payload"].dump());
    server_skill_storage::write_atomic(root / "legacy.json", legacy.dump());
    gate migrated;
    CHECK(migrated.open((root / "legacy.json").u8string(), &error));
    CHECK(migrated.open_task_ids_for_scope("unrelated", "unrelated", "main").size() == 3);
    // Reopen also revokes previously minted principals, including unchanged credentials.
    CHECK(g.open(path.u8string(), &error));
    CHECK(g.declare("new-task", two_criteria(), &error));
    CHECK(!g.verify("new-task", reviewer, {}, verdict::incomplete, "pre-reopen", &error));
    std::ofstream corrupt(path, std::ios::binary | std::ios::trunc); corrupt << "{bad"; corrupt.close();
    CHECK(!g.open(path.u8string(), &error));
    CHECK(!g.can_complete("unknown-task", reason));
    CHECK(g.open_task_count() > 0);
    CHECK(!g.storage_status().at("healthy").get<bool>());
    std::cout << "[ok] transactional evidence, principal ownership/revocation, durable reopen and stale writer\n";
}

void test_argus_promotion_and_completion(const fs::path & root) {
    fs::create_directories(root);
    server_argus::runtime rt;
    std::string error;
    CHECK(rt.open((root / "first").u8string(), &error));
    gate g;
    CHECK(g.set_credential("reviewer-secret", "reviewer", "argus-test-reviewer", &error));
    const principal reviewer = g.authenticate("reviewer-secret");
    CHECK(bool(reviewer));
    rt.set_completion_gate([&g](const std::string & task_id, std::string & reason) {
        return g.can_complete(task_id, reason);
    });

    server_argus::budgets bounds;
    bounds.max_steps = 4;
    bounds.max_tokens = 100;
    const auto mission = rt.start_mission(server_argus::role::manager, "DoD mission", bounds);
    CHECK(mission.ok);
    const auto mission_id = mission.mission_id;

    auto staged = rt.propose(server_argus::role::planner, mission_id,
            server_argus::proposal_kind::memory, "dod-memory",
            {{"key", "dod"}, {"value", 1}}, {{"source", "unit-test:dod"}});
    CHECK(staged.ok);
    CHECK(rt.review(server_argus::role::reviewer, staged.proposal_id).ok);

    // Unverified DoD blocks promotion.
    CHECK(g.declare(mission_id, two_criteria(), &error));
    const auto blocked = rt.admit(server_argus::role::manager, staged.proposal_id);
    CHECK(!blocked.ok);
    CHECK(blocked.reason.find("definition-of-done") != std::string::npos);
    server_argus::artifact stored;
    CHECK(!rt.find_artifact(server_argus::proposal_kind::memory, "dod-memory", stored));

    // Verified evidence flips it and the promotion goes through.
    CHECK(g.verify(mission_id, reviewer,
            {{"c1", "test", "sha-1", "passed"}, {"c2", "review", "sha-2", "approved"}},
            verdict::complete, "verified", &error));
    const auto admitted = rt.admit(server_argus::role::manager, staged.proposal_id);
    CHECK(admitted.ok);
    CHECK(rt.find_artifact(server_argus::proposal_kind::memory, "dod-memory", stored));

    // Mission completion is gated too: the second gate consultation (inside
    // finish_mission_if_decided_locked) is refused even though the artifact was
    // already promoted, so the mission stays running until the DoD is verified.
    server_argus::runtime rt2;
    CHECK(rt2.open((root / "second").u8string(), &error));
    gate g2;
    int calls = 0;
    rt2.set_completion_gate([&](const std::string & task_id, std::string & reason) {
        (void) task_id;
        (void) reason;
        return ++calls != 2;
    });
    const auto mission2 = rt2.start_mission(server_argus::role::manager, "Completion gate", bounds);
    CHECK(mission2.ok);
    auto p1 = rt2.propose(server_argus::role::planner, mission2.mission_id,
            server_argus::proposal_kind::memory, "first", {{"key", "a"}, {"value", 1}},
            {{"source", "unit-test:first"}});
    auto p2 = rt2.propose(server_argus::role::planner, mission2.mission_id,
            server_argus::proposal_kind::memory, "second", {{"key", "b"}, {"value", 2}},
            {{"source", "unit-test:second"}});
    CHECK(p1.ok && p2.ok);
    CHECK(rt2.review(server_argus::role::reviewer, p1.proposal_id).ok);
    // Decide p2 first so the admission below is the last open proposal.
    CHECK(rt2.reject(server_argus::role::manager, p2.proposal_id, "not needed").ok);
    const auto promoted = rt2.admit(server_argus::role::manager, p1.proposal_id);
    CHECK(promoted.ok); // gate call 1 allowed the promotion
    server_argus::mission view;
    CHECK(rt2.get_mission(mission2.mission_id, view));
    CHECK(view.state == server_argus::mission_state::running); // gate call 2 blocked completion
    // A new decided proposal triggers the completion path again; the third
    // consultation passes and the mission completes.
    auto p3 = rt2.propose(server_argus::role::planner, mission2.mission_id,
            server_argus::proposal_kind::memory, "third", {{"key", "c"}, {"value", 3}},
            {{"source", "unit-test:third"}});
    CHECK(p3.ok);
    CHECK(rt2.reject(server_argus::role::manager, p3.proposal_id, "not needed either").ok);
    CHECK(rt2.get_mission(mission2.mission_id, view));
    CHECK(view.state == server_argus::mission_state::completed);
    (void) g2;
    std::cout << "[ok] Argus promotion and mission completion are gated\n";
}

void test_criterion_verdicts_and_owner_override(const fs::path & root) {
    fs::create_directories(root);
    gate g;
    std::string error, reason;
    const auto path = root / "verdicts.json";
    CHECK(g.open(path.u8string(), &error));
    CHECK(g.declare("round-table-task", two_criteria(), &error));
    verdict_record record;

    // Malformed criterion ids are refused atomically: one bad entry leaves
    // the record untouched.
    CHECK(!g.record_criterion_verdicts("round-table-task", {{"unknown", criterion_state::verified}},
            "round_table", "board:member-a", "reviewed", &error));
    CHECK(error.find("unknown criterion") != std::string::npos);
    CHECK(!g.record_criterion_verdicts("round-table-task",
            {{"c1", criterion_state::verified}, {"c1", criterion_state::failed}},
            "round_table", "board:member-a", "reviewed", &error));
    CHECK(error.find("duplicate criterion") != std::string::npos);
    CHECK(!g.record_criterion_verdicts("no-such-task", {{"c1", criterion_state::verified}},
            "round_table", "board:member-a", "reviewed", &error));
    CHECK(!g.record_criterion_verdicts("round-table-task", {{"c1", criterion_state::verified}},
            "", "board:member-a", "reviewed", &error));
    CHECK(!g.record_criterion_verdicts("round-table-task", {{"c1", criterion_state::verified}},
            "round_table", "", "reviewed", &error));
    CHECK(!g.record_criterion_verdicts("round-table-task", {},
            "round_table", "board:member-a", "reviewed", &error));
    CHECK(g.get("round-table-task", record) && record.criterion_verdicts.empty());

    // Round Table verdicts are per criterion: c1 passes, c2 fails, so the task
    // still blocks both completion and promotion.
    CHECK(g.record_criterion_verdicts("round-table-task",
            {{"c1", criterion_state::verified}, {"c2", criterion_state::failed}},
            "round_table", "board:member-a", "c2 has no passing test", &error));
    CHECK(g.get("round-table-task", record));
    CHECK(record.criterion_verdicts.size() == 2);
    CHECK(record.criterion_verdicts.at("c1").state == criterion_state::verified);
    CHECK(record.criterion_verdicts.at("c2").state == criterion_state::failed);
    CHECK(record.criterion_verdicts.at("c2").who == "board:member-a");
    CHECK(!g.can_complete("round-table-task", reason));
    CHECK(reason.find("c2") != std::string::npos);
    CHECK(!g.can_promote("round-table-task", reason));
    CHECK(g.open_task_count() == 1);
    auto summary = g.criterion_progress("round-table-task");
    CHECK(summary.required == 2 && summary.satisfied == 1 && summary.failed == 1);

    // The owner overrides the failed criterion and the task unblocks.
    CHECK(!g.override_criterion("round-table-task", "unknown", criterion_state::verified,
            "owner-local", "manual check", &error));
    CHECK(!g.override_criterion("round-table-task", "c2", criterion_state::verified,
            "", "manual check", &error));
    CHECK(!g.override_criterion("round-table-task", "c2", criterion_state::verified,
            "owner-local", "", &error));
    CHECK(g.override_criterion("round-table-task", "c2", criterion_state::verified,
            "owner-local", "manual check passed", &error));
    CHECK(g.can_complete("round-table-task", reason));
    CHECK(g.can_promote("round-table-task", reason));
    CHECK(g.open_task_count() == 0);

    // The override is in the audit trail with criterion, verdict, reason, who.
    bool saw_override = false;
    for (const auto & event : g.take_events()) {
        if (event.at("kind") != "criterion_overridden") continue;
        const auto & detail = event.at("detail");
        saw_override = detail.at("criterion_id") == "c2" &&
                detail.at("verdict") == "verified" &&
                detail.at("who") == "owner-local" &&
                detail.at("reason") == "manual check passed";
    }
    CHECK(saw_override);

    // The owner can also re-block or waive a criterion.
    CHECK(g.override_criterion("round-table-task", "c1", criterion_state::failed,
            "owner-local", "regression found", &error));
    CHECK(!g.can_complete("round-table-task", reason));
    CHECK(g.override_criterion("round-table-task", "c1", criterion_state::waived,
            "owner-local", "not applicable to this deployment", &error));
    CHECK(g.can_complete("round-table-task", reason));

    // Explicit verdicts survive a durable reopen with their audit fields.
    gate reopened;
    CHECK(reopened.open(path.u8string(), &error));
    CHECK(reopened.get("round-table-task", record));
    CHECK(record.criterion_verdicts.at("c2").source == "owner_override");
    CHECK(record.criterion_verdicts.at("c1").state == criterion_state::waived);
    CHECK(reopened.can_complete("round-table-task", reason));

    // A reviewer's complete verdict still overwrites a failed board verdict,
    // and a later board failure re-blocks the same task.
    CHECK(reopened.set_credential("reviewer-secret", "reviewer", "criterion-reviewer", &error));
    const principal reviewer = reopened.authenticate("reviewer-secret");
    CHECK(reopened.declare("second-task", two_criteria(), &error));
    CHECK(reopened.record_criterion_verdicts("second-task", {{"c1", criterion_state::failed}},
            "round_table", "board:member-b", "c1 failed", &error));
    CHECK(!reopened.can_complete("second-task", reason));
    CHECK(reopened.verify("second-task", reviewer, {}, verdict::incomplete,
            "reviewer agrees", &error));
    CHECK(!reopened.can_complete("second-task", reason));
    CHECK(reopened.verify("second-task", reviewer,
            {{"c1", "test", "sha-a", "passed"}, {"c2", "review", "sha-b", "approved"}},
            verdict::complete, "all verified", &error));
    CHECK(reopened.can_complete("second-task", reason));
    CHECK(reopened.record_criterion_verdicts("second-task", {{"c2", criterion_state::failed}},
            "round_table", "board:member-c", "c2 regressed", &error));
    CHECK(!reopened.can_complete("second-task", reason));
    CHECK(reopened.override_criterion("second-task", "c2", criterion_state::verified,
            "owner-local", "accepted", &error));
    CHECK(reopened.can_complete("second-task", reason));
    std::cout << "[ok] Round Table criterion verdicts gate, owner override unblocks\n";
}

void test_gate_policy() {
    gate g;
    gate::policy p;
    p.require_reviewer = false;
    p.max_criteria = 1;
    p.emit_progress_events = false;
    g.set_policy(p);
    CHECK(g.get_policy().max_criteria == 1);

    std::string error;
    CHECK(g.set_credential("engineer-secret", "engineer", "policy-engineer", &error));
    const principal engineer = g.authenticate("engineer-secret");
    CHECK(!g.declare("policy-task", two_criteria(), &error)); // 2 > max_criteria 1
    CHECK(g.declare("policy-task", {{{"c1", "only criterion", true}}}, &error));
    // The reviewer requirement is off, but the principal still has to be
    // authenticated: a bare role string is not accepted.
    CHECK(!g.verify("policy-task", principal{}, {{"c1", "test", "sha-1", "passed"}},
            verdict::complete, "done", &error));
    CHECK(g.verify("policy-task", engineer, {{"c1", "test", "sha-1", "passed"}},
            verdict::complete, "done", &error));
    // ...but the event ring stayed off while the revision still advanced.
    CHECK(g.take_events().empty());
    CHECK(g.revision() > 0);
    // Values are clamped to the compile-time maximum.
    p.max_criteria = 1000;
    g.set_policy(p);
    CHECK(g.get_policy().max_criteria == gate::max_criteria);
    std::cout << "[ok] gate policy: reviewer requirement, criteria cap and event ring\n";
}

void test_recheck_after_dod_change(const fs::path & root) {
    fs::create_directories(root);
    server_argus::runtime rt;
    std::string error;
    CHECK(rt.open((root / "recheck").u8string(), &error));
    gate g;
    CHECK(g.set_credential("reviewer-secret", "reviewer", "recheck-reviewer", &error));
    const principal reviewer = g.authenticate("reviewer-secret");
    // Admission passes; the completion consultation reads the DoD.
    int calls = 0;
    rt.set_completion_gate([&](const std::string & task_id, std::string & reason) {
        if (++calls == 1) return true;
        return g.can_complete(task_id, reason);
    });
    server_argus::budgets bounds;
    bounds.max_steps = 4;
    bounds.max_tokens = 100;
    const auto mission = rt.start_mission(server_argus::role::manager, "recheck mission", bounds);
    CHECK(mission.ok);
    auto staged = rt.propose(server_argus::role::planner, mission.mission_id,
            server_argus::proposal_kind::memory, "recheck-memory",
            {{"key", "recheck"}, {"value", 1}}, {{"source", "unit-test:recheck"}});
    CHECK(staged.ok);
    CHECK(rt.review(server_argus::role::reviewer, staged.proposal_id).ok);
    CHECK(g.declare(mission.mission_id, two_criteria(), &error));
    CHECK(rt.admit(server_argus::role::manager, staged.proposal_id).ok); // admission allowed
    server_argus::mission view;
    CHECK(rt.get_mission(mission.mission_id, view));
    CHECK(view.state == server_argus::mission_state::running); // completion blocked
    // Nobody touches the proposal again; the DoD revision changes and a
    // recheck completes the mission.
    CHECK(g.verify(mission.mission_id, reviewer,
            {{"c1", "test", "sha-1", "passed"}, {"c2", "review", "sha-2", "approved"}},
            verdict::complete, "verified", &error));
    CHECK(rt.recheck_decided_missions() == 1);
    CHECK(rt.get_mission(mission.mission_id, view));
    CHECK(view.state == server_argus::mission_state::completed);
    CHECK(rt.recheck_decided_missions() == 0); // terminal missions are not revisited
    std::cout << "[ok] a DoD change rechecks an admission-blocked mission\n";
}

void test_sweep_consults_completion_gate(const fs::path & root) {
    fs::create_directories(root);
    server_argus::runtime rt;
    std::string error;
    CHECK(rt.open((root / "sweep-gate").u8string(), &error));
    rt.set_completion_gate([](const std::string &, std::string & reason) {
        reason = "reviewer has not verified the definition of done";
        return false;
    });
    server_argus::scripted_sweep_backend backend;
    backend.set_answer(server_argus::role::manager, "sweep answer", 1);
    rt.set_sweep_backend(&backend);
    const auto run = rt.run_start(server_argus::role::manager, "gated sweep",
            {"autocracy"}, server_argus::sweep_options{});
    CHECK(run.ok); // the run itself finishes
    bool saw_mission = false;
    for (const auto & m : rt.missions()) {
        if (m.run_id != run.run_id) continue;
        saw_mission = true;
        // The gate refused completion: the mission is closed honestly as
        // bounded, never reported completed.
        CHECK(m.state == server_argus::mission_state::bounded);
    }
    CHECK(saw_mission);
    // The run is terminal, so the next sweep is not refused as active.
    const auto second = rt.run_start(server_argus::role::manager, "second sweep",
            {"autocracy"}, server_argus::sweep_options{});
    CHECK(!second.refused);
    std::cout << "[ok] sweep missions consult the completion gate\n";
}

namespace {

class throwing_query_backend : public server_argus::scripted_sweep_backend {
protected:
    bool query_impl(const std::string &, server_argus::role, std::string &,
            std::string &) override {
        throw std::runtime_error("scripted sweep exception");
    }
};

} // namespace

void test_sweep_exception_leaves_run_terminal(const fs::path & root) {
    fs::create_directories(root);
    server_argus::runtime rt;
    std::string error;
    CHECK(rt.open((root / "sweep-throw").u8string(), &error));
    throwing_query_backend throwing;
    rt.set_sweep_backend(&throwing);
    bool threw = false;
    try {
        rt.run_start(server_argus::role::manager, "throwing sweep",
                {"autocracy"}, server_argus::sweep_options{});
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
    // Every run is terminal after the exception, so a later sweep is accepted
    // instead of being refused as "another sweep is active".
    for (const auto & r : rt.runs()) CHECK(server_argus::run_state_terminal(r.state));
    server_argus::scripted_sweep_backend ok_backend;
    ok_backend.set_answer(server_argus::role::manager, "fine", 1);
    rt.set_sweep_backend(&ok_backend);
    const auto second = rt.run_start(server_argus::role::manager, "second sweep",
            {"autocracy"}, server_argus::sweep_options{});
    CHECK(!second.refused);
    std::cout << "[ok] a throwing sweep leaves its run terminal\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        fs::path root;
        if (argc > 1) root = fs::path(argv[1]);
        else root = fs::temp_directory_path() / "dod-test-data";
        root /= "run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        fs::create_directories(root);
        test_gate_rules();
        test_gate_policy();
        test_criterion_verdicts_and_owner_override(root / "criterion-verdicts");
        test_transactional_auth_and_store(root / "durable");
        test_argus_promotion_and_completion(root / "argus");
        test_recheck_after_dod_change(root / "recheck");
        test_sweep_consults_completion_gate(root / "sweep-gate");
        test_sweep_exception_leaves_run_terminal(root / "sweep-throw");
        std::cout << "PASS test-definition-of-done checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-definition-of-done checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
