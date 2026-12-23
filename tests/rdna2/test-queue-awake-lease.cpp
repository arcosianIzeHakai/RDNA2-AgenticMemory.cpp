#include "server-queue.h"
#include "server-memory-archive.h"
#include "server-precompaction.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

static unsigned checks = 0;
#define CHECK(value) do { ++checks; if (!(value)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #value); \
    throw std::runtime_error("queue awake lease check failed"); \
} } while (0)

struct sleep_observer {
    std::mutex mutex;
    std::condition_variable changed;
    bool sleeping = false;

    void set(bool value) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            sleeping = value;
        }
        changed.notify_all();
    }

    bool wait_for(bool value, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, timeout, [&] { return sleeping == value; });
    }
};

static void test_archive_summary_stages_during_tool_wait() {
    namespace fs = std::filesystem;
    const fs::path cwd = fs::absolute(fs::current_path());
    CHECK(cwd.root_name() == L"D:");
    const fs::path root = cwd / ("async-summary-tool-wait-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(!fs::exists(root));
    CHECK(fs::create_directory(root));
    struct cleanup {
        fs::path path;
        ~cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
    } remove_root{root};

    using server_memory_archive::json;
    server_memory_archive::archive archive(root / "archive", 8 * 1024 * 1024, 0);
    const server_memory_archive::identity id{"tool-wait-profile", "tool-wait-chat", "main"};
    const auto captured = archive.capture_messages(id, json::array({
            {{"role", "user"}, {"content", "Retain the verified source value 73."}},
            {{"role", "assistant"}, {"content", "I will look up the exact source."}},
    }));
    CHECK(captured.error.empty() && captured.source_ids.size() == 2);

    server_precompaction precompaction;
    server_idle_work jobs;
    auto request = precompaction.make_request(archive, id, captured.branch_id,
            "prefix-hash-tool-wait", captured.source_ids,
            [](const server_idle_work_key & key, const server_idle_archive_snapshot & snapshot) {
                return key.branch_id == "main" && key.prefix_revision == snapshot.prefix_revision &&
                        !snapshot.source_ids.empty();
            }, 17);
    CHECK(jobs.enqueue(std::move(request)) == server_idle_enqueue_result::queued);

    server_queue queue;
    queue.on_idle_work([&](const std::function<bool()> & should_yield) {
        jobs.run_one_step(should_yield);
        return jobs.size() != 0;
    });

    // The archive stream holds an awake lease across host tool I/O, but drops
    // the native turn's in-flight lease before dispatching those tools.
    CHECK(queue.acquire_awake_lease());
    queue.wait_until_no_sleep();
    CHECK(!queue.run_idle_work_if_quiescent());
    queue.release_inflight();
    while (jobs.size() != 0) CHECK(queue.run_idle_work_if_quiescent());
    CHECK(!queue.is_sleeping());

    json staged;
    std::string error;
    size_t reused_sources = 0;
    CHECK(precompaction.build_state(archive, id, captured.branch_id, "prefix-hash-tool-wait",
            captured.source_ids, staged, error, {}, &reused_sources));
    CHECK(error.empty());
    CHECK(reused_sources == captured.source_ids.size());
    CHECK(staged.at("goal").at("source_id") == captured.source_ids.front());

    // A new transcript snapshot for the same chat supersedes the staged
    // snapshot before it can publish. The replacement must stage the extended
    // immutable ID list and be reusable by the next request preparation.
    std::string appended_id;
    CHECK(archive.append_event(id, captured.branch_id, "user", "message", "success",
            json{{"role", "user"}, {"content", "New tool-wait turn: check source value 91."}},
            appended_id, error));
    CHECK(!appended_id.empty() && error.empty());
    auto extended_ids = captured.source_ids;
    extended_ids.push_back(appended_id);
    uint64_t current_revision = 18;
    int stale_steps = 0;
    auto stale_request = precompaction.make_request(archive, id, captured.branch_id,
            "prefix-hash-tool-wait", captured.source_ids,
            [&](const server_idle_work_key & key, const server_idle_archive_snapshot &) {
                return key.prefix_revision == current_revision;
            }, current_revision);
    auto stale_step = std::move(stale_request.step);
    stale_request.step = [&](const server_idle_work_key & key, const server_idle_archive_snapshot & snapshot,
            const std::function<bool()> & should_yield) {
        ++stale_steps;
        return stale_step(key, snapshot, should_yield);
    };
    CHECK(jobs.enqueue(std::move(stale_request)) == server_idle_enqueue_result::queued);
    current_revision = 19;
    int current_steps = 0;
    auto current_request = precompaction.make_request(archive, id, captured.branch_id,
            "prefix-hash-tool-wait", extended_ids,
            [&, extended_ids](const server_idle_work_key & key, const server_idle_archive_snapshot & snapshot) {
                return key.prefix_revision == current_revision && snapshot.source_ids == extended_ids;
            }, current_revision);
    auto current_step = std::move(current_request.step);
    current_request.step = [&](const server_idle_work_key & key, const server_idle_archive_snapshot & snapshot,
            const std::function<bool()> & should_yield) {
        ++current_steps;
        return current_step(key, snapshot, should_yield);
    };
    CHECK(jobs.enqueue(std::move(current_request)) == server_idle_enqueue_result::queued);
    CHECK(jobs.size() == 1);
    while (jobs.size() != 0) CHECK(queue.run_idle_work_if_quiescent());
    CHECK(stale_steps == 0);
    CHECK(current_steps > 0);
    CHECK(!queue.is_sleeping());
    json extended_staged;
    reused_sources = 0;
    CHECK(precompaction.build_state(archive, id, captured.branch_id, "prefix-hash-tool-wait",
            extended_ids, extended_staged, error, {}, &reused_sources));
    CHECK(error.empty());
    CHECK(reused_sources == extended_ids.size());
    CHECK(extended_staged.at("goal").at("source_id") == appended_id);
    CHECK(extended_staged.at("current_step").at("source_id") == captured.source_ids[1]);
    queue.release_awake_lease();
}

int main() {
    try {
        test_archive_summary_stages_during_tool_wait();

        {
            server_queue queue;
            int idle_calls = 0;
            bool callback_saw_sleeping = true;
            bool callback_saw_yield = true;
            queue.on_idle_work([&](const std::function<bool()> & should_yield) {
                ++idle_calls;
                callback_saw_sleeping = queue.is_sleeping();
                callback_saw_yield = should_yield();
                // Both calls above acquire mutex_tasks. Reaching here proves
                // the idle callback does not retain that queue mutex.
                return false;
            });

            CHECK(queue.acquire_awake_lease());
            CHECK(queue.run_idle_work_if_quiescent());
            CHECK(idle_calls == 1);
            CHECK(!callback_saw_sleeping && !callback_saw_yield);

            queue.wait_until_no_sleep();
            CHECK(!queue.run_idle_work_if_quiescent());
            queue.release_inflight();
            queue.release_awake_lease();
            CHECK(queue.run_idle_work_if_quiescent());
            CHECK(idle_calls == 2);
        }

        {
            server_queue queue;
            queue.on_idle_work([](const std::function<bool()> &) { return false; });
            server_task queued(SERVER_TASK_TYPE_METRICS);
            queued.id = queue.get_new_id();
            queue.post(std::move(queued));
            CHECK(!queue.run_idle_work_if_quiescent());
        }

        {
            // Exercise real sleep transitions on a synthetic queue only.
            server_queue queue;
            sleep_observer sleeping;
            queue.on_new_task([](server_task &&, bool) { return true; });
            queue.on_update_slots([] {});
            queue.on_idle_work([](const std::function<bool()> &) { return false; });
            queue.on_sleeping_state([&](bool value) { sleeping.set(value); });

            std::thread model_thread([&] { queue.start_loop(0); });
            const bool entered_sleep = sleeping.wait_for(true, std::chrono::seconds(2));
            const bool acquired = queue.acquire_awake_lease();
            const bool woke = sleeping.wait_for(false, std::chrono::seconds(2));
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            const bool stayed_awake = !queue.is_sleeping();
            if (acquired) queue.release_awake_lease();
            const bool slept_after_release = sleeping.wait_for(true, std::chrono::seconds(2));
            queue.terminate();
            model_thread.join();
            CHECK(entered_sleep && acquired && woke && stayed_awake && slept_after_release);
        }

        {
            // A waiter racing shutdown must return even if the loop exits
            // directly from its sleeping wait without clearing sleeping first.
            server_queue queue;
            sleep_observer sleeping;
            queue.on_new_task([](server_task &&, bool) { return true; });
            queue.on_update_slots([] {});
            queue.on_sleeping_state([&](bool value) { sleeping.set(value); });
            std::thread model_thread([&] { queue.start_loop(0); });
            const bool entered_sleep = sleeping.wait_for(true, std::chrono::seconds(2));
            std::atomic<bool> acquired{false};
            std::thread waiter([&] { acquired = queue.acquire_awake_lease(); });
            queue.terminate();
            waiter.join();
            model_thread.join();
            if (acquired) queue.release_awake_lease();
            CHECK(entered_sleep);

            CHECK(!queue.acquire_awake_lease());
        }

        std::printf("queue awake lease: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
