// 1218 - preemptive scheduler: priority order at ubatch boundaries, exact
// checkpoint save/restore, correct resumed output, leak-free lease accounting
// and no corruption on failed checkpoint operations. Model-free.
#include "server-preemptive-scheduler.h"

#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

using namespace server_preemptive_scheduler;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

// A tiny inference simulation: each task emits the next character of its
// script per ubatch. A checkpoint is the exact emitted prefix; a restore puts
// that prefix back, so the resumed output can be compared to the full script.
struct sim {
    scheduler sched;
    std::map<std::string, std::string> progress;
    std::map<std::string, std::string> saved;
    int saves = 0;
    int restores = 0;
    int seq = 0;
    bool fail_save = false;
    bool fail_restore = false;

    sim() {
        sched.set_checkpoint_backends(
            [this](const std::string & task, std::string & ref, std::string & error) {
                if (fail_save) { error = "scripted save failure"; return false; }
                ++saves;
                ref = "ckpt-" + std::to_string(++seq);
                saved[ref] = progress[task];
                return true;
            },
            [this](const std::string & task, const std::string & ref, std::string & error) {
                if (fail_restore) { error = "scripted restore failure"; return false; }
                const auto it = saved.find(ref);
                if (it == saved.end()) { error = "unknown checkpoint " + ref; return false; }
                ++restores;
                progress[task] = it->second;
                return true;
            });
    }

    // One ubatch of real work for `task`, which must own it.
    void ubatch(const std::string & task, const std::string & script) {
        const auto decision = sched.begin_ubatch();
        CHECK(decision.has_task);
        CHECK(decision.task_id == task);
        const std::string & seen = progress[task];
        CHECK(seen.size() < script.size());
        progress[task] += script[seen.size()];
        CHECK(sched.end_ubatch(task));
    }
};

void test_priority_order_and_resume() {
    sim s;
    std::string error;
    CHECK(s.sched.submit("low", 1, &error));
    CHECK(!s.sched.submit("low", 1, &error)); // duplicate
    CHECK(s.progress.empty());

    s.ubatch("low", "ABCD");
    CHECK(s.progress["low"] == "A");
    CHECK(s.sched.running_task() == "low");

    CHECK(s.sched.submit("high", 5, &error));
    {
        const auto decision = s.sched.begin_ubatch();
        CHECK(decision.has_task && decision.task_id == "high");
        CHECK(decision.switched);
        CHECK(decision.checkpoint_required);
        CHECK(decision.preempted_task_id == "low");
        CHECK(!decision.checkpoint_ref.empty());
        CHECK(s.progress["high"].empty());
        s.progress["high"] += "XY"[s.progress["high"].size()];
        CHECK(s.sched.end_ubatch("high"));
    }
    lease low;
    CHECK(s.sched.get("low", low));
    CHECK(low.state == lease_state::paused);
    CHECK(!low.checkpoint_ref.empty());
    CHECK(s.saved[low.checkpoint_ref] == "A"); // exact saved prefix

    CHECK(s.sched.complete("high", &error));
    s.ubatch("low", "ABCD");
    CHECK(s.progress["low"] == "AB"); // resumed exactly where it stopped
    CHECK(s.restores == 1);
    s.ubatch("low", "ABCD");
    CHECK(s.progress["low"] == "ABC");
    CHECK(s.sched.complete("low", &error));
    CHECK(s.sched.active_leases() == 0);
    CHECK(s.sched.running_task().empty());
    std::cout << "[ok] priority order, preemption at the boundary and resume\n";
}

void test_mid_ubatch_never_preempts() {
    sim s;
    std::string error;
    CHECK(s.sched.submit("low", 1, &error));
    const auto first = s.sched.begin_ubatch();
    CHECK(first.has_task && first.task_id == "low");
    CHECK(s.sched.submit("high", 9, &error));
    // The in-flight ubatch is never switched, even for a much higher priority.
    const auto second = s.sched.begin_ubatch();
    CHECK(second.has_task && second.task_id == "low");
    CHECK(!second.switched);
    CHECK(!second.error.empty());
    // Boundary-only operations are refused mid-ubatch.
    CHECK(!s.sched.pause("low", &error));
    CHECK(!s.sched.resume("low", &error));
    CHECK(!s.sched.complete("low", &error));
    CHECK(!s.sched.end_ubatch("high", 1, &error)); // wrong owner
    CHECK(s.sched.end_ubatch("low", 3, &error));
    CHECK(s.sched.in_ubatch() == false);
    lease low;
    CHECK(s.sched.get("low", low));
    CHECK(low.tokens_processed == 3);
    CHECK(low.ubatches_run == 1);
    // Now the boundary may switch.
    const auto third = s.sched.begin_ubatch();
    CHECK(third.task_id == "high" && third.switched);
    CHECK(s.sched.end_ubatch("high"));
    std::cout << "[ok] no mid-ubatch preemption\n";
}

void test_failed_checkpoint_keeps_state() {
    sim s;
    std::string error;
    CHECK(s.sched.submit("low", 1, &error));
    s.ubatch("low", "ABCD");

    s.fail_save = true;
    CHECK(s.sched.submit("high", 5, &error));
    {
        const auto decision = s.sched.begin_ubatch();
        // A preemption without a durable checkpoint is refused: the current
        // lease keeps running and nothing is lost.
        CHECK(decision.has_task && decision.task_id == "low");
        CHECK(!decision.switched);
        CHECK(!decision.error.empty());
        CHECK(s.sched.end_ubatch("low"));
    }
    lease low;
    CHECK(s.sched.get("low", low));
    CHECK(low.state == lease_state::running);
    CHECK(low.checkpoint_ref.empty());
    CHECK(s.progress["low"] == "A");

    s.fail_save = false;
    {
        const auto decision = s.sched.begin_ubatch();
        CHECK(decision.task_id == "high" && decision.switched);
        CHECK(s.sched.end_ubatch("high"));
    }
    CHECK(s.sched.complete("high", &error));

    s.fail_restore = true;
    {
        const auto decision = s.sched.begin_ubatch();
        // Restore failed: the paused lease is not half-started, no ubatch runs.
        CHECK(!decision.has_task);
        CHECK(!decision.error.empty());
        CHECK(!s.sched.in_ubatch());
    }
    CHECK(s.progress["low"] == "A"); // untouched by the failed restore
    lease still;
    CHECK(s.sched.get("low", still));
    CHECK(still.state == lease_state::paused);
    CHECK(!still.checkpoint_ref.empty()); // the checkpoint is kept for a retry

    s.fail_restore = false;
    s.ubatch("low", "ABCD");
    CHECK(s.progress["low"] == "AB");
    CHECK(s.sched.complete("low", &error));
    CHECK(s.sched.active_leases() == 0);
    std::cout << "[ok] failed save/restore never corrupts a lease\n";
}

void test_explicit_pause_resume() {
    sim s;
    std::string error;
    CHECK(s.sched.submit("task", 2, &error));
    s.ubatch("task", "WXYZ");
    CHECK(s.sched.pause("task", &error));
    lease view;
    CHECK(s.sched.get("task", view));
    CHECK(view.state == lease_state::paused);
    CHECK(!view.checkpoint_ref.empty());
    CHECK(s.sched.running_task().empty());
    CHECK(s.sched.resume("task", &error));
    CHECK(s.sched.get("task", view));
    CHECK(view.checkpoint_ref.empty()); // restored exactly once
    s.ubatch("task", "WXYZ");
    CHECK(s.progress["task"] == "WX");
    CHECK(s.sched.complete("task", &error));
    std::cout << "[ok] explicit pause and resume\n";
}

void test_tokenspeed_cache_ownership() {
    // 1191 - the TokenSpeed cache-ownership FSM is enforced by the lease
    // operations: one prefilled owner, a saved checkpoint that is restored
    // exactly once and never into a busy slot, and no fabricated checkpoint
    // for a lease that never ran.
    using fsm = server_agent_safety::slot_fsm_state;
    sim s;
    std::string error;
    CHECK(s.sched.submit("a", 2, &error));
    lease view;
    CHECK(s.sched.get("a", view));
    CHECK(view.cache.state() == fsm::PREFILL); // fresh ownership
    s.ubatch("a", "ABCD");
    CHECK(s.sched.get("a", view));
    CHECK(view.cache.state() == fsm::IDLE);    // resident, quiescent
    CHECK(view.checkpoint_ref.empty());

    // Pause goes IDLE -> SAVE -> IDLE and owns exactly one checkpoint.
    CHECK(s.sched.pause("a", &error));
    CHECK(s.sched.get("a", view));
    CHECK(view.cache.state() == fsm::IDLE);
    CHECK(!view.checkpoint_ref.empty());

    // Another lease takes the slot. Restoring the parked one now would write
    // into a busy KV, so it is refused and stays owned.
    CHECK(s.sched.submit("b", 9, &error));
    const auto busy = s.sched.begin_ubatch();
    CHECK(busy.task_id == "b");
    CHECK(!s.sched.resume("a", &error)); // refused: a ubatch is in flight
    CHECK(s.sched.get("a", view));
    CHECK(!view.checkpoint_ref.empty());
    CHECK(s.sched.end_ubatch("b"));
    // b is still the running lease even between ubatches: restoring a now
    // would overwrite b's live KV.
    CHECK(!s.sched.resume("a", &error));
    CHECK(s.sched.get("a", view));
    CHECK(!view.checkpoint_ref.empty());
    CHECK(s.sched.complete("b", &error));

    // The slot is free: restore once (RESTORE -> PREFILL) and consume the ref.
    CHECK(s.sched.resume("a", &error));
    CHECK(s.sched.get("a", view));
    CHECK(view.cache.state() == fsm::PREFILL);
    CHECK(view.checkpoint_ref.empty());
    const int restores_before = s.restores;
    CHECK(s.sched.resume("a", &error)); // no-op, never a second restore
    CHECK(s.restores == restores_before);
    s.ubatch("a", "ABCD");
    CHECK(s.sched.complete("a", &error));
    CHECK(s.sched.active_leases() == 0);
    CHECK(s.sched.status().at("cache_ownership_refusals").get<size_t>() == 1);

    // A lease that never ran owns no KV: pausing it must not fabricate a
    // checkpoint, and the FSM stays in its initial ownership state.
    scheduler fresh;
    int fabricated = 0;
    fresh.set_checkpoint_backends(
        [&](const std::string &, std::string & ref, std::string &) { ++fabricated; ref = "fake"; return true; },
        [&](const std::string &, const std::string &, std::string &) { return true; });
    CHECK(fresh.submit("never-ran", 0, &error));
    CHECK(fresh.pause("never-ran", &error));
    lease fresh_view;
    CHECK(fresh.get("never-ran", fresh_view));
    CHECK(fresh_view.checkpoint_ref.empty());
    CHECK(fresh_view.cache.state() == fsm::PREFILL);
    CHECK(fabricated == 0);
    CHECK(fresh.complete("never-ran", &error));

    // Completing a parked lease releases its checkpoint instead of leaking it.
    scheduler rel;
    std::string owned;
    int releases = 0;
    rel.set_checkpoint_backends(
        [&](const std::string &, std::string & ref, std::string &) { ref = "own-1"; owned = ref; return true; },
        [&](const std::string &, const std::string &, std::string &) { return true; });
    rel.set_checkpoint_release([&](const std::string &, const std::string & ref, std::string &) {
        CHECK(ref == owned);
        ++releases;
        return true;
    });
    CHECK(rel.submit("parked", 1, &error));
    const auto d = rel.begin_ubatch();
    CHECK(d.task_id == "parked");
    CHECK(rel.end_ubatch("parked"));
    CHECK(rel.pause("parked", &error));
    CHECK(rel.complete("parked", &error));
    CHECK(releases == 1);
    CHECK(rel.status().at("released_checkpoints") == 1);
    std::cout << "[ok] TokenSpeed cache ownership is enforced by lease transitions\n";
}

void test_argus_and_roundtable_coexist() {
    // Argus missions and round-table requests are leases in the same table:
    // the higher-priority one runs first at a boundary and both finish with
    // their full output.
    sim s;
    std::string error;
    CHECK(s.sched.submit("roundtable:req-1", 3, &error));
    s.ubatch("roundtable:req-1", "RT"); // "R"
    CHECK(s.sched.submit("argus:mission-1", 7, &error));
    {
        const auto decision = s.sched.begin_ubatch();
        CHECK(decision.task_id == "argus:mission-1");
        CHECK(decision.switched);
        CHECK(decision.preempted_task_id == "roundtable:req-1");
        s.progress["argus:mission-1"] += "A";
        CHECK(s.sched.end_ubatch("argus:mission-1"));
    }
    CHECK(s.sched.complete("argus:mission-1", &error));
    s.ubatch("roundtable:req-1", "RT"); // restored "R" then "T"
    CHECK(s.progress["roundtable:req-1"] == "RT");
    CHECK(s.sched.complete("roundtable:req-1", &error));
    CHECK(s.progress["argus:mission-1"] == "A");
    CHECK(s.sched.active_leases() == 0);
    const auto status = s.sched.status();
    CHECK(status.at("lease_count") == 0);
    CHECK(status.at("running") == "");
    std::cout << "[ok] Argus and round table share the scheduler without leaks\n";
}

void test_generation_boundary_hook() {
    // The generation loop uses boundary_begin/boundary_end: a high-priority
    // lease parks a running generation at the ubatch boundary, the high lease
    // takes the boundary, and the parked generation resumes from its exact
    // checkpoint and continues its output.
    int64_t now = 0;
    scheduler sched([&now]() { return now; });
    std::map<std::string, std::string> progress;
    std::map<std::string, std::string> saved;
    int seq = 0;
    sched.set_checkpoint_backends(
        [&](const std::string & task, std::string & ref, std::string &) {
            ref = "ckpt-" + std::to_string(++seq);
            saved[ref] = progress[task];
            return true;
        },
        [&](const std::string & task, const std::string & ref, std::string &) {
            const auto it = saved.find(ref);
            if (it == saved.end()) return false;
            progress[task] = it->second;
            return true;
        });

    std::string error;
    CHECK(sched.submit("gen", 2, &error));
    auto decision = sched.boundary_begin("gen");
    CHECK(decision.state == boundary_state::run);
    progress["gen"] += "A";
    CHECK(sched.boundary_end("gen"));
    CHECK(progress["gen"] == "A");

    // A higher-priority lease arrives; the next boundary parks the generation.
    CHECK(!sched.can_take_boundary(6)); // gen still owns the running slot
    CHECK(sched.submit("trigger", 6, &error));
    decision = sched.boundary_begin("gen");
    CHECK(decision.state == boundary_state::parked);
    CHECK(decision.preempted_by == "trigger");
    CHECK(!decision.checkpoint_ref.empty());
    CHECK(saved[decision.checkpoint_ref] == "A"); // exact KV checkpoint

    // The high-priority lease owns the next boundary and runs its bounded
    // ubatch, then finishes.
    const auto high = sched.begin_ubatch();
    CHECK(high.has_task && high.task_id == "trigger");
    CHECK(sched.end_ubatch("trigger"));
    CHECK(sched.complete("trigger", &error));

    // The generation resumes from the checkpoint and continues correctly.
    decision = sched.boundary_begin("gen");
    CHECK(decision.state == boundary_state::run);
    CHECK(progress["gen"] == "A"); // restored exactly, nothing lost or repeated
    progress["gen"] += "B";
    CHECK(sched.boundary_end("gen"));
    CHECK(progress["gen"] == "AB");
    CHECK(sched.complete("gen", &error));
    CHECK(sched.active_leases() == 0);

    // Mid-ubatch boundaries are refused, never a half switch.
    CHECK(sched.submit("x", 1, &error));
    CHECK(sched.begin_ubatch().task_id == "x");
    CHECK(sched.boundary_begin("x").state == boundary_state::refused);
    CHECK(sched.end_ubatch("x"));
    CHECK(sched.complete("x", &error));
    std::cout << "[ok] generation boundary parks, restores and resumes\n";
}

void test_configurable_limits_and_lease_expiry() {
    int64_t now = 1000;
    scheduler sched([&now]() { return now; });
    std::string error;

    // The lease cap is runtime-configurable.
    sched.set_max_leases(1);
    CHECK(sched.max_leases_limit() == 1);
    CHECK(sched.submit("one", 0, &error));
    CHECK(!sched.submit("two", 0, &error));
    CHECK(sched.complete("one", &error));
    sched.set_max_leases(scheduler::max_leases);

    // A never-run high-priority lease (e.g. a leaked trigger lease) parks
    // generation only until its timeout; after that the generation resumes.
    CHECK(sched.submit("generation", 1, &error));
    auto decision = sched.begin_ubatch();
    CHECK(decision.task_id == "generation");
    CHECK(sched.end_ubatch("generation"));
    CHECK(sched.submit("leaked", 9, &error));
    CHECK(sched.outranked("generation"));
    now += sched.lease_timeout_ms() + 1;
    CHECK(!sched.outranked("generation"));
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "generation");
    CHECK(sched.end_ubatch("generation"));
    lease expired_view;
    CHECK(!sched.get("leaked", expired_view));
    CHECK(sched.complete("generation", &error));

    // Priority preemption can be disabled: a running lease keeps the ubatch.
    scheduler plain;
    plain.set_priority_preemption(false);
    CHECK(!plain.priority_preemption());
    CHECK(plain.submit("low", 1, &error));
    auto plain_decision = plain.begin_ubatch();
    CHECK(plain_decision.task_id == "low");
    CHECK(plain.end_ubatch("low"));
    CHECK(plain.submit("high", 9, &error));
    plain_decision = plain.begin_ubatch();
    CHECK(plain_decision.task_id == "low"); // never switched
    CHECK(plain.end_ubatch("low"));
    std::cout << "[ok] configurable lease cap, expiry and preemption switch\n";
}

void test_checkpointed_lease_heartbeat_ttl() {
    // A checkpointed lease whose owner dies must not keep its KV payload
    // forever: it expires after the heartbeat TTL and its checkpoint is
    // released. A live owner that keeps heartbeating is never reclaimed.
    int64_t now = 1000;
    scheduler sched([&now]() { return now; });
    sched.set_lease_timeout_ms(1000);
    std::map<std::string, std::string> saved;
    std::vector<std::pair<std::string, std::string>> released;
    int seq = 0;
    sched.set_checkpoint_backends(
        [&](const std::string & task, std::string & ref, std::string &) {
            ref = "ckpt-" + std::to_string(++seq);
            saved[ref] = task;
            return true;
        },
        [&](const std::string &, const std::string & ref, std::string &) {
            return saved.count(ref) != 0;
        });
    sched.set_checkpoint_release(
        [&](const std::string & task, const std::string & ref, std::string &) {
            released.push_back({task, ref});
            saved.erase(ref);
            return true;
        });

    std::string error;
    // Park "abandoned" with a checkpoint: it runs one ubatch, then a higher
    // priority lease takes the boundary.
    CHECK(sched.submit("abandoned", 1, &error));
    auto decision = sched.begin_ubatch();
    CHECK(decision.task_id == "abandoned");
    CHECK(sched.end_ubatch("abandoned"));
    CHECK(sched.submit("high", 9, &error));
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "high");
    CHECK(decision.preempted_task_id == "abandoned");
    CHECK(sched.end_ubatch("high"));
    CHECK(sched.complete("high", &error));
    lease view;
    CHECK(sched.get("abandoned", view));
    CHECK(!view.checkpoint_ref.empty());
    // While fresh it still blocks a lower-priority arrival.
    CHECK(!sched.can_take_boundary(0));
    now += 500;
    CHECK(!sched.can_take_boundary(0)); // still within the TTL
    now += 501;                        // 1001 > 1000
    CHECK(sched.can_take_boundary(0));  // stale leases do not block
    decision = sched.begin_ubatch();
    CHECK(!decision.has_task);         // reclaimed at the boundary
    CHECK(!sched.get("abandoned", view));
    CHECK(released.size() == 1);
    CHECK(released[0].first == "abandoned");
    CHECK(saved.empty());              // the KV payload was released
    CHECK(sched.status().at("expired_leases") == 1);
    CHECK(sched.status().at("released_checkpoints") == 1);

    // A live checkpointed lease survives past the TTL when it heartbeats.
    CHECK(sched.submit("live", 2, &error));
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "live");
    CHECK(sched.end_ubatch("live"));
    CHECK(sched.submit("higher", 9, &error));
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "higher");
    CHECK(decision.preempted_task_id == "live");
    CHECK(sched.end_ubatch("higher"));
    CHECK(sched.complete("higher", &error));
    for (int i = 0; i < 5; ++i) {
        now += 400;
        CHECK(sched.heartbeat("live", &error));
    }
    CHECK(sched.get("live", view));     // 2000 ms elapsed, TTL is 1000
    CHECK(!view.checkpoint_ref.empty());
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "live"); // restored and resumed
    CHECK(sched.end_ubatch("live"));
    CHECK(sched.complete("live", &error));
    CHECK(released.size() == 1);        // only the abandoned one
    CHECK(sched.active_leases() == 0);
    std::cout << "[ok] checkpointed lease TTL reclaims abandoned state only\n";
}

void test_multi_lease_preempt_resume() {
    // Several slots generate at once: each lease owns its own checkpoint, a
    // restore is only ever offered the checkpoint of its own task, and a dead
    // parked lease expires without touching the live one.
    int64_t now = 0;
    scheduler sched([&now]() { return now; });
    sched.set_lease_timeout_ms(1000);
    std::map<std::string, std::string> saved;
    std::vector<std::string> released;
    int seq = 0;
    sched.set_checkpoint_backends(
        [&](const std::string & task, std::string & ref, std::string &) {
            ref = "ckpt-" + task + "-" + std::to_string(++seq);
            saved[ref] = task;
            return true;
        },
        [&](const std::string & task, const std::string & ref, std::string & error) {
            const auto it = saved.find(ref);
            // Ownership fence: a checkpoint is only restored into its task.
            if (it == saved.end() || it->second != task) { error = "foreign checkpoint"; return false; }
            saved.erase(it);
            return true;
        });
    sched.set_checkpoint_release(
        [&](const std::string & task, const std::string & ref, std::string &) {
            released.push_back(task + ":" + ref);
            saved.erase(ref);
            return true;
        });

    std::string error;
    CHECK(sched.submit("slot-b", 9, &error));
    auto decision = sched.begin_ubatch();
    CHECK(decision.task_id == "slot-b");
    CHECK(sched.end_ubatch("slot-b"));
    CHECK(sched.pause("slot-b", &error));
    CHECK(sched.submit("slot-a", 10, &error));
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "slot-a");
    CHECK(sched.end_ubatch("slot-a"));
    CHECK(sched.pause("slot-a", &error));

    lease a, b;
    CHECK(sched.get("slot-a", a));
    CHECK(sched.get("slot-b", b));
    CHECK(!a.checkpoint_ref.empty() && !b.checkpoint_ref.empty());
    CHECK(a.checkpoint_ref != b.checkpoint_ref);

    // slot-b's owner dies: its heartbeat stops, slot-a keeps heartbeating.
    now += 600;
    CHECK(sched.heartbeat("slot-a", &error));
    now += 600; // 1200 > TTL for b, a is fresh
    decision = sched.begin_ubatch();
    CHECK(decision.task_id == "slot-a"); // resumed, not reclaimed
    CHECK(sched.end_ubatch("slot-a"));
    CHECK(!sched.get("slot-b", b));
    CHECK(released.size() == 1);
    CHECK(released[0].rfind("slot-b:", 0) == 0);
    CHECK(sched.get("slot-a", a));
    CHECK(sched.complete("slot-a", &error));
    CHECK(sched.active_leases() == 0);
    CHECK(saved.empty());
    std::cout << "[ok] multi-lease checkpoints are owned and stale ones reclaimed\n";
}

} // namespace

int main() {
    try {
        test_priority_order_and_resume();
        test_mid_ubatch_never_preempts();
        test_failed_checkpoint_keeps_state();
        test_explicit_pause_resume();
        test_argus_and_roundtable_coexist();
        test_configurable_limits_and_lease_expiry();
        test_checkpointed_lease_heartbeat_ttl();
        test_multi_lease_preempt_resume();
        test_generation_boundary_hook();
        test_tokenspeed_cache_ownership();
        std::cout << "PASS test-preemptive-scheduler checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-preemptive-scheduler checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
