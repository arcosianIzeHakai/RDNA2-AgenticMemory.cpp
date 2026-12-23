#include "../../tools/server/server-idle-work.h"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

static server_idle_work_request make_request(
        std::string chat, uint64_t revision,
        std::function<server_idle_step_result(
            const server_idle_work_key &, const server_idle_archive_snapshot &,
            const std::function<bool()> &)> step,
        std::function<bool(const server_idle_work_key &, const server_idle_archive_snapshot &)> current,
        std::function<void(const server_idle_work_key &, const server_idle_archive_snapshot &)> commit) {
    server_idle_work_request request;
    request.key = {"profile-A", std::move(chat), "branch-A", revision};
    request.archive.prefix_revision = revision;
    request.archive.source_ids = {"archive-source-1", "archive-source-2"};
    request.archive.source_hash = "sha256:fixture";
    request.step = std::move(step);
    request.is_current = std::move(current);
    request.commit = std::move(commit);
    return request;
}

static void test_preemption_and_resume() {
    server_idle_work scheduler;
    int steps = 0;
    int commits = 0;
    bool pending = true;
    auto request = make_request("chat-1", 7,
        [&](const auto &, const auto & archive, const auto & should_yield) {
            assert(!should_yield());
            assert(archive.source_ids.size() == 2 && archive.source_hash == "sha256:fixture");
            ++steps;
            return steps == 1 ? server_idle_step_result::progress : server_idle_step_result::complete;
        },
        [](const auto &, const auto & archive) {
            return archive.source_ids.size() == 2 && archive.source_hash == "sha256:fixture";
        },
        [&](const auto & key, const auto & archive) {
            assert(key.prefix_revision == archive.prefix_revision);
            ++commits;
        });
    assert(scheduler.enqueue(std::move(request)) == server_idle_enqueue_result::queued);
    assert(!scheduler.run_one_step([&] { return pending; })); // real request preempts before work
    assert(steps == 0 && commits == 0 && scheduler.size() == 1);
    pending = false;
    assert(scheduler.run_one_step([&] { return pending; }));
    assert(steps == 1 && commits == 0 && scheduler.size() == 1);
    assert(scheduler.run_one_step([&] { return pending; }));
    assert(steps == 2 && commits == 1 && scheduler.size() == 0);
}

static void test_different_work_kinds_coexist_until_explicit_chat_cancel() {
    server_idle_work scheduler;
    int precompaction_steps = 0;
    int advisory_steps = 0;
    int commits = 0;
    auto precompaction = make_request("chat-kinds", 21,
        [&](const auto &, const auto &, const auto &) {
            ++precompaction_steps;
            return server_idle_step_result::complete;
        },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    auto advisory = make_request("chat-kinds", 22,
        [&](const auto &, const auto &, const auto &) {
            ++advisory_steps;
            return server_idle_step_result::complete;
        },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    advisory.kind = server_idle_work_kind::advisory_plan;

    assert(scheduler.enqueue(std::move(precompaction)) == server_idle_enqueue_result::queued);
    assert(scheduler.enqueue(std::move(advisory)) == server_idle_enqueue_result::queued);
    assert(scheduler.size() == 2); // advisory enqueue must not supersede precompaction
    assert(scheduler.run_one_step([] { return false; }));
    assert(scheduler.run_one_step([] { return false; }));
    assert(precompaction_steps == 1 && advisory_steps == 1 && commits == 2);
    assert(scheduler.size() == 0);

    auto precompaction_again = make_request("chat-cancel-kinds", 31,
        [](const auto &, const auto &, const auto &) { return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; }, [](const auto &, const auto &) {});
    auto advisory_again = make_request("chat-cancel-kinds", 32,
        [](const auto &, const auto &, const auto &) { return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; }, [](const auto &, const auto &) {});
    advisory_again.kind = server_idle_work_kind::advisory_plan;
    assert(scheduler.enqueue(std::move(precompaction_again)) == server_idle_enqueue_result::queued);
    assert(scheduler.enqueue(std::move(advisory_again)) == server_idle_enqueue_result::queued);
    assert(scheduler.cancel_chat("profile-A", "chat-cancel-kinds") == 2);
    assert(scheduler.size() == 0); // explicit stop/request invalidation remains cross-kind
}

static void test_tool_wait_idle_priority_preserves_snapshot_and_summary_order() {
    server_idle_work scheduler;
    std::vector<server_idle_work_kind> ran;
    auto add = [&](const std::string & chat, server_idle_work_kind kind) {
        auto request = make_request(chat, 1,
            [&, kind](const auto &, const auto &, const auto &) {
                ran.push_back(kind);
                return server_idle_step_result::complete;
            },
            [](const auto &, const auto &) { return true; },
            [](const auto &, const auto &) {});
        request.kind = kind;
        assert(scheduler.enqueue(std::move(request)) == server_idle_enqueue_result::queued);
    };

    // A long MCP/tool wait can leave the model worker quiescent while three
    // staged jobs wait. Native state durability wins, then frozen summary
    // preparation, then the advisory, without another inference or thread.
    add("advisory", server_idle_work_kind::advisory_plan);
    add("summary", server_idle_work_kind::speculative_precompaction);
    add("snapshot", server_idle_work_kind::model_state_export);
    assert(scheduler.run_one_step([] { return false; }));
    assert(scheduler.run_one_step([] { return false; }));
    assert(scheduler.run_one_step([] { return false; }));
    assert(ran.size() == 3);
    assert(ran[0] == server_idle_work_kind::model_state_export);
    assert(ran[1] == server_idle_work_kind::speculative_precompaction);
    assert(ran[2] == server_idle_work_kind::advisory_plan);
}

static void test_cancel_kind_preserves_other_work_and_preempts_running_job() {
    server_idle_work scheduler;
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false;
    bool release = false;
    int export_steps = 0;
    int precompaction_steps = 0;
    int advisory_steps = 0;
    int commits = 0;

    auto export_request = make_request("chat-kind-stop", 41,
        [&](const auto &, const auto &, const auto & should_yield) {
            std::unique_lock<std::mutex> lock(mutex);
            entered = true;
            cv.notify_all();
            cv.wait(lock, [&] { return release; });
            assert(should_yield());
            ++export_steps;
            return server_idle_step_result::complete;
        },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    export_request.kind = server_idle_work_kind::model_state_export;
    auto precompaction = make_request("chat-kind-stop", 42,
        [&](const auto &, const auto &, const auto &) { ++precompaction_steps; return server_idle_step_result::complete; },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    auto advisory = make_request("chat-kind-stop", 43,
        [&](const auto &, const auto &, const auto &) { ++advisory_steps; return server_idle_step_result::complete; },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    advisory.kind = server_idle_work_kind::advisory_plan;

    assert(scheduler.enqueue(std::move(export_request)) == server_idle_enqueue_result::queued);
    assert(scheduler.enqueue(std::move(precompaction)) == server_idle_enqueue_result::queued);
    assert(scheduler.enqueue(std::move(advisory)) == server_idle_enqueue_result::queued);

    std::atomic<bool> stopping{false};
    std::thread runner([&] { assert(scheduler.run_one_step([&] { return stopping.load(); })); });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    assert(scheduler.cancel_kind(server_idle_work_kind::model_state_export) == 1);
    assert(scheduler.size() == 2); // pending precompaction/advisory jobs remain
    stopping.store(true);
    {
        std::unique_lock<std::mutex> lock(mutex);
        release = true;
    }
    cv.notify_all();
    runner.join();

    assert(export_steps == 1 && commits == 0 && scheduler.size() == 2);
    assert(scheduler.run_one_step([] { return false; }));
    assert(scheduler.run_one_step([] { return false; }));
    assert(precompaction_steps == 1 && advisory_steps == 1 && commits == 2);
    assert(scheduler.size() == 0);
}

static void test_completed_work_waits_for_idle_to_commit() {
    server_idle_work scheduler;
    int commits = 0;
    bool pending = false;
    auto request = make_request("chat-2", 11,
        [&](const auto &, const auto &, const auto & should_yield) {
            assert(!should_yield());
            pending = true; // a task arrived during speculative preparation
            return server_idle_step_result::complete;
        },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(request)) == server_idle_enqueue_result::queued);
    assert(scheduler.run_one_step([&] { return pending; }));
    assert(commits == 0 && scheduler.size() == 1);
    pending = false;
    assert(scheduler.run_one_step([&] { return pending; }));
    assert(commits == 1 && scheduler.size() == 0);
}

static void test_stale_revision_branch_and_generation_are_discarded() {
    server_idle_work scheduler;
    int steps = 0;
    int commits = 0;
    auto request = make_request("chat-3", 3,
        [&](const auto &, const auto &, const auto &) { ++steps; return server_idle_step_result::complete; },
        [](const auto &, const auto &) { return false; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(request)) == server_idle_enqueue_result::queued);
    assert(scheduler.run_one_step([] { return false; }));
    assert(steps == 0 && commits == 0 && scheduler.size() == 0);

    auto stale = make_request("chat-4", 1,
        [&](const auto &, const auto &, const auto &) { ++steps; return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(stale)) == server_idle_enqueue_result::queued);
    assert(scheduler.invalidate_chat("profile-A", "chat-4", "branch-B", 2) == 1);
    assert(scheduler.size() == 0);
    assert(!scheduler.run_one_step([] { return false; }));
    assert(steps == 0 && commits == 0);

    auto edited_archive = make_request("chat-10", 5,
        [&](const auto &, const auto &, const auto &) { ++steps; return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(edited_archive)) == server_idle_enqueue_result::queued);
    assert(scheduler.invalidate_chat("profile-A", "chat-10", "branch-A", 5, "sha256:edited") == 1);
    assert(scheduler.size() == 0); // same prefix revision but changed archived sources

    bool generation_current = true;
    auto stale_generation = make_request("chat-9", 4,
        [&](const auto &, const auto &, const auto &) {
            generation_current = false;
            ++steps;
            return server_idle_step_result::complete;
        },
        [&](const auto &, const auto &) { return generation_current; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(stale_generation)) == server_idle_enqueue_result::queued);
    assert(scheduler.run_one_step([] { return false; }));
    assert(steps == 1 && commits == 0 && scheduler.size() == 0);

    // Reset counters so the next case measures only the superseded revision.
    steps = 0;
    commits = 0;
    auto old_revision = make_request("chat-5", 1,
        [&](const auto &, const auto &, const auto &) { ++steps; return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(old_revision)) == server_idle_enqueue_result::queued);
    auto new_revision = make_request("chat-5", 2,
        [] (const auto &, const auto &, const auto &) { return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; },
        [](const auto &, const auto &) {});
    assert(scheduler.enqueue(std::move(new_revision)) == server_idle_enqueue_result::queued);
    assert(scheduler.size() == 1);
    assert(scheduler.run_one_step([] { return false; })); // only revision 2 remains
    assert(steps == 0 && commits == 0 && scheduler.size() == 1);
}

static void test_failures_are_reported_and_not_committed() {
    server_idle_work scheduler;
    int errors = 0;
    int commits = 0;
    auto request = make_request("chat-6", 1,
        [](const auto &, const auto &, const auto &) { return server_idle_step_result::failed; },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    request.on_error = [&](std::exception_ptr error) {
        assert(error != nullptr);
        ++errors;
    };
    assert(scheduler.enqueue(std::move(request)) == server_idle_enqueue_result::queued);
    assert(scheduler.run_one_step([] { return false; }));
    assert(errors == 1 && commits == 0 && scheduler.size() == 0);
}

static void test_stop_cancels_without_waiting_for_running_step() {
    server_idle_work scheduler;
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false;
    bool release = false;
    int commits = 0;
    auto request = make_request("chat-7", 1,
        [&](const auto &, const auto &, const auto & should_yield) {
            std::unique_lock<std::mutex> lock(mutex);
            entered = true;
            cv.notify_all();
            cv.wait(lock, [&] { return release; });
            assert(should_yield());
            return server_idle_step_result::complete;
        },
        [](const auto &, const auto &) { return true; },
        [&](const auto &, const auto &) { ++commits; });
    assert(scheduler.enqueue(std::move(request)) == server_idle_enqueue_result::queued);

    std::atomic<bool> stopping{false};
    std::thread runner([&] { scheduler.run_one_step([&] { return stopping.load(); }); });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    scheduler.cancel_all(); // does not wait for the model-thread callback
    assert(scheduler.size() == 0);
    stopping.store(true);
    {
        std::unique_lock<std::mutex> lock(mutex);
        release = true;
    }
    cv.notify_all();
    runner.join();
    assert(commits == 0);
}

static void test_bounds_and_deduplication() {
    server_idle_work scheduler;
    auto make_empty = [](uint64_t revision) {
        return make_request("chat-8", revision,
            [](const auto &, const auto &, const auto &) { return server_idle_step_result::progress; },
            [](const auto &, const auto &) { return true; },
            [](const auto &, const auto &) {});
    };
    auto first = make_empty(1);
    auto duplicate = first;
    assert(scheduler.enqueue(std::move(first)) == server_idle_enqueue_result::queued);
    assert(scheduler.enqueue(std::move(duplicate)) == server_idle_enqueue_result::duplicate);
    assert(scheduler.size() == 1);
    scheduler.cancel_all();

    auto oversized = make_empty(2);
    oversized.archive.source_ids.assign(server_idle_work::MAX_SOURCE_IDS + 1, "id");
    assert(scheduler.enqueue(std::move(oversized)) == server_idle_enqueue_result::rejected);
    assert(scheduler.size() == 0);

    for (size_t i = 0; i < server_idle_work::MAX_JOBS; ++i) {
        auto bounded = make_request("bounded-chat-" + std::to_string(i), 1,
            [](const auto &, const auto &, const auto &) { return server_idle_step_result::progress; },
            [](const auto &, const auto &) { return true; },
            [](const auto &, const auto &) {});
        assert(scheduler.enqueue(std::move(bounded)) == server_idle_enqueue_result::queued);
    }
    auto overflow = make_request("bounded-chat-overflow", 1,
        [](const auto &, const auto &, const auto &) { return server_idle_step_result::progress; },
        [](const auto &, const auto &) { return true; },
        [](const auto &, const auto &) {});
    assert(scheduler.enqueue(std::move(overflow)) == server_idle_enqueue_result::rejected);
    assert(scheduler.size() == server_idle_work::MAX_JOBS);
}

int main() {
    {
        std::vector<std::string> ids = {"source-1"};
        assert(server_idle_work::append_source_id_if_bounded(ids, "source-2"));
        assert((ids == std::vector<std::string>{"source-1", "source-2"}));
        assert(!server_idle_work::append_source_id_if_bounded(ids, ""));
        assert((ids == std::vector<std::string>{"source-1", "source-2"}));
        assert(!server_idle_work::append_source_id_if_bounded(ids,
                std::string(server_idle_work::MAX_ID_BYTES + 1, 'x')));
        assert((ids == std::vector<std::string>{"source-1", "source-2"}));

        std::vector<std::string> full_ids(server_idle_work::MAX_SOURCE_IDS, "x");
        assert(!server_idle_work::append_source_id_if_bounded(full_ids, "overflow"));
        assert(full_ids.size() == server_idle_work::MAX_SOURCE_IDS);

        std::vector<std::string> full_bytes(server_idle_work::MAX_SOURCE_IDS - 1,
                std::string(server_idle_work::MAX_ID_BYTES, 'b'));
        assert(server_idle_work::append_source_id_if_bounded(full_bytes,
                std::string(server_idle_work::MAX_ID_BYTES, 'c')));
        assert(full_bytes.size() == server_idle_work::MAX_SOURCE_IDS);
        assert(!server_idle_work::append_source_id_if_bounded(full_bytes, "x"));

        std::vector<std::string> ordered_ids = {"before"};
        std::vector<std::string> order;
        const auto saved = server_idle_work::persist_visible_then_stage(
                ordered_ids, "visible-tool-call",
                [&]() {
                    order.push_back("persist");
                    return true;
                },
                [&](const std::vector<std::string> & staged_ids) {
                    assert(staged_ids.size() == 2 && staged_ids.back() == "visible-tool-call");
                    order.push_back("stage");
                });
        assert(saved.projection_persisted && saved.staging_attempted && !saved.staging_failed);
        assert((order == std::vector<std::string>{"persist", "stage"}));

        order.clear();
        std::vector<std::string> rejected_ids(server_idle_work::MAX_SOURCE_IDS, "source");
        const auto rejected_stage = server_idle_work::persist_visible_then_stage(
                rejected_ids, "new-source",
                [&]() { order.push_back("persist"); return true; },
                [&](const std::vector<std::string> &) { order.push_back("stage"); });
        assert(rejected_stage.projection_persisted && !rejected_stage.staging_attempted &&
                !rejected_stage.staging_failed);
        assert((order == std::vector<std::string>{"persist"}));

        order.clear();
        std::vector<std::string> stage_error_ids = {"before"};
        const auto stage_error = server_idle_work::persist_visible_then_stage(
                stage_error_ids, "visible-tool-call",
                [&]() { order.push_back("persist"); return true; },
                [&](const std::vector<std::string> &) {
                    order.push_back("stage");
                    throw std::runtime_error("optional staging failed");
                });
        assert(stage_error.projection_persisted && stage_error.staging_attempted && stage_error.staging_failed);
        assert((order == std::vector<std::string>{"persist", "stage"}));

        order.clear();
        std::vector<std::string> persist_error_ids = {"before"};
        const auto persist_error = server_idle_work::persist_visible_then_stage(
                persist_error_ids, "visible-tool-call",
                [&]() { order.push_back("persist"); return false; },
                [&](const std::vector<std::string> &) { order.push_back("stage"); });
        assert(!persist_error.projection_persisted && !persist_error.staging_attempted);
        assert((order == std::vector<std::string>{"persist"}));
    }
    test_preemption_and_resume();
    test_different_work_kinds_coexist_until_explicit_chat_cancel();
    test_tool_wait_idle_priority_preserves_snapshot_and_summary_order();
    test_cancel_kind_preserves_other_work_and_preempts_running_job();
    test_completed_work_waits_for_idle_to_commit();
    test_stale_revision_branch_and_generation_are_discarded();
    test_failures_are_reported_and_not_committed();
    test_stop_cancels_without_waiting_for_running_step();
    test_bounds_and_deduplication();
    return 0;
}
