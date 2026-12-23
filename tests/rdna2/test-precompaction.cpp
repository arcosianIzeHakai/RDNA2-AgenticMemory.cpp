// Model-free CPU checks for archived-original precompaction and cache identity.
#include "server-idle-work.h"
#include "server-memory-archive.h"
#include "server-precompaction.h"
#include "hash/hash.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using json = server_memory_archive::json;

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("precompaction assertion failed"); } } while (0)

static std::string digest(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

static json incremental_expected(const json & messages, const std::vector<std::string> & source_ids) {
    json state = json::object();
    for (size_t i = 0; i < source_ids.size(); ++i) {
        const std::vector<std::string> prefix_ids(source_ids.begin(), source_ids.begin() + i + 1);
        state = server_memory_archive::build_working_state(json::array({messages.at(i)}),
                std::vector<std::string>{source_ids[i]}, state,
                digest(json(prefix_ids).dump()), i + 1);
    }
    return state;
}

int main() {
#if !defined(_WIN32)
    std::puts("Precompaction archive fixture is Windows-only");
    return 77;
#else
    const auto cwd = fs::absolute(fs::current_path());
    if (cwd.root_name() != L"D:") {
        std::fputs("Test fixture must run from D:\n", stderr);
        return 1;
    }
    const auto root = cwd / ("precompaction-fixture-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    bool owned = false;
    try {
        CHECK(root.parent_path() == cwd);
        CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));
        owned = true;

        server_memory_archive::archive archive(root, 32 * 1024 * 1024, 0);
        const server_memory_archive::identity id{"prep-profile", "prep-chat", "main"};
        const json messages = json::array({
            json{{"role", "user"}, {"content", "Goal: preserve source A and its numeric value 19."}},
            json{{"role", "assistant"}, {"content", "Decision: source A remains authoritative."}},
        });
        const auto captured = archive.capture_messages(id, messages);
        CHECK(captured.error.empty());
        CHECK(captured.source_ids.size() == 2);

        server_precompaction helper;
        const std::string prefix_hash = digest("stable chat prefix");
        bool current = true;
        std::string idle_error;
        server_idle_work scheduler;
        auto job = helper.make_request(archive, id, "main", prefix_hash, captured.source_ids,
                [&](const server_idle_work_key &, const server_idle_archive_snapshot &) { return current; }, 7);
        job.on_error = [&](std::exception_ptr failure) {
            try { if (failure) std::rethrow_exception(failure); }
            catch (const std::exception & e) { idle_error = e.what(); }
        };
        CHECK(job.key.prefix_revision == 7);
        CHECK(job.archive.prefix_revision == 7);
        CHECK(scheduler.enqueue(std::move(job)) == server_idle_enqueue_result::queued);
        const bool second_step = scheduler.run_one_step([] { return false; });
        if (!second_step && !idle_error.empty()) std::fprintf(stderr, "idle precompaction error: %s\n", idle_error.c_str());
        CHECK(second_step);
        CHECK(scheduler.run_one_step([] { return false; }));
        CHECK(scheduler.size() == 0);
        CHECK(helper.retained_state_count() == 2);
        CHECK(helper.retained_state_bytes() <= server_precompaction::MAX_RETAINED_STATE_BYTES);

        json expected = incremental_expected(messages, captured.source_ids);
        json prepared = {{"sentinel", "unchanged"}};
        std::string error;
        server_memory_archive::frozen_summary_prepare_status prepare_status =
                server_memory_archive::frozen_summary_prepare_status::archive_failure;
        CHECK(helper.build_state(archive, id, "main", prefix_hash, captured.source_ids, prepared, error,
                {}, nullptr, &prepare_status));
        CHECK(prepare_status == server_memory_archive::frozen_summary_prepare_status::ready);
        CHECK(error.empty());
        CHECK(prepared == expected);
        json repeated;
        CHECK(helper.build_state(archive, id, "main", prefix_hash, captured.source_ids, repeated, error));
        CHECK(repeated == prepared);
        CHECK(prepared.at("goal").at("source_id") == captured.source_ids[0]);
        CHECK(prepared.at("current_step").at("source_id") == captured.source_ids[1]);
        CHECK(prepared.at("decisions").back().at("source_id") == captured.source_ids[1]);

        // The runtime forks a frozen child before preparing its next turn.
        // Explicit trusted ancestry permits that child's exact raw prefix to
        // reuse idle work prepared under the parent branch.
        server_memory_archive::branch_view parent_view;
        CHECK(archive.snapshot_current_branch(id, "main", captured.source_ids, parent_view, error));
        CHECK(parent_view.parent_branch_id == "main");
        server_memory_archive::capture_result child;
        CHECK(archive.fork_branch_view(id, parent_view, "precompaction-child", "choice-0", child, error));
        CHECK(error.empty() && child.branch_id != "main" && child.source_ids == captured.source_ids);
        auto child_id = id;
        child_id.branch_id = child.branch_id;
        size_t reused_sources = 0;
        json child_prepared;
        const auto hit_started = std::chrono::steady_clock::now();
        CHECK(helper.build_state(archive, child_id, child.branch_id, prefix_hash,
                child.source_ids, child_prepared, error, "main", &reused_sources));
        const auto hit_elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - hit_started).count();
        CHECK(error.empty());
        CHECK(child_prepared == prepared);
        CHECK(reused_sources == captured.source_ids.size());

        // Extending the child reuses the inherited prefix and applies only
        // the new source. Other prefix identities and untrusted branches miss.
        std::string suffix_id;
        CHECK(archive.append_event(child_id, child.branch_id, "user", "message", "success",
                json{{"role", "user"}, {"content", "Open item: verify suffix source 23?"}}, suffix_id, error));
        CHECK(!suffix_id.empty());
        auto extended_ids = captured.source_ids;
        extended_ids.push_back(suffix_id);
        const auto full_messages = json::array({messages[0], messages[1],
                json{{"role", "user"}, {"content", "Open item: verify suffix source 23?"}}});
        json extended_expected = incremental_expected(full_messages, extended_ids);
        json extended;
        reused_sources = 0;
        CHECK(helper.build_state(archive, child_id, child.branch_id, prefix_hash,
                extended_ids, extended, error, "main", &reused_sources));
        CHECK(extended == extended_expected);
        CHECK(reused_sources == captured.source_ids.size());

        server_precompaction no_trusted_parent;
        json no_parent_state;
        reused_sources = 99;
        const auto miss_started = std::chrono::steady_clock::now();
        CHECK(no_trusted_parent.build_state(archive, child_id, child.branch_id, prefix_hash,
                child.source_ids, no_parent_state, error, {}, &reused_sources));
        const auto miss_elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - miss_started).count();
        CHECK(no_parent_state == prepared);
        CHECK(reused_sources == 0);

        const size_t before_isolation = helper.retained_state_count();
        json isolated;
        reused_sources = 99;
        CHECK(helper.build_state(archive, child_id, child.branch_id, digest("different prefix"),
                child.source_ids, isolated, error, "main", &reused_sources));
        CHECK(isolated == expected);
        CHECK(reused_sources == 0);
        CHECK(helper.retained_state_count() >= before_isolation);
        const server_memory_archive::identity other_id{"prep-profile", "other-chat", "main"};
        const auto other_capture = archive.capture_messages(other_id, messages);
        CHECK(other_capture.error.empty());
        CHECK(other_capture.source_ids.size() == captured.source_ids.size());
        CHECK(other_capture.source_ids != captured.source_ids);
        CHECK(helper.build_state(archive, other_id, "main", prefix_hash, other_capture.source_ids, isolated, error));
        CHECK(isolated == incremental_expected(messages, other_capture.source_ids));
        CHECK(helper.retained_state_count() <= server_precompaction::MAX_CACHE_ENTRIES);
        CHECK(helper.retained_state_bytes() <= server_precompaction::MAX_RETAINED_STATE_BYTES);

        // A request already stale before its first step performs no archive
        // read and publishes no state. A queued real request also preempts
        // before any unit is attempted.
        helper.clear();
        auto stale = helper.make_request(archive, id, "main", prefix_hash, captured.source_ids,
                [](const server_idle_work_key &, const server_idle_archive_snapshot &) { return false; }, 8);
        CHECK(scheduler.enqueue(std::move(stale)) == server_idle_enqueue_result::queued);
        CHECK(!scheduler.run_one_step([] { return true; }));
        CHECK(scheduler.size() == 1);
        CHECK(helper.retained_state_count() == 0);
        CHECK(scheduler.run_one_step([] { return false; }));
        CHECK(scheduler.size() == 0);
        CHECK(helper.retained_state_count() == 0);

        // A bounded read failure leaves the caller output and prior cache
        // contents intact. The idle path reports a failed unit, not a partial
        // summary that could be mistaken for a completed prefix.
        json unchanged = {{"sentinel", "preserve"}};
        const auto before = unchanged;
        auto too_many_ids = captured.source_ids;
        too_many_ids.resize(server_precompaction::MAX_SOURCE_IDS + 1, "x");
        CHECK(!helper.build_state(archive, id, "main", prefix_hash, too_many_ids, unchanged, error,
                {}, nullptr, &prepare_status));
        CHECK(prepare_status == server_memory_archive::frozen_summary_prepare_status::unavailable);
        CHECK(unchanged == before);

        const server_memory_archive::identity oversized_id{"prep-profile", "oversized-chat", "main"};
        const json oversized_message = {{"role", "user"}, {"content", std::string(2 * 1024 * 1024 + 128, 'z')}};
        const auto oversized_capture = archive.capture_messages(oversized_id, json::array({oversized_message}));
        CHECK(oversized_capture.error.empty());
        const auto cache_before_oversized = helper.retained_state_count();
        auto oversized_job = helper.make_request(archive, oversized_id, "main", prefix_hash,
                oversized_capture.source_ids,
                [](const server_idle_work_key &, const server_idle_archive_snapshot &) { return true; }, 9);
        CHECK(scheduler.enqueue(std::move(oversized_job)) == server_idle_enqueue_result::queued);
        CHECK(scheduler.run_one_step([] { return false; }));
        CHECK(scheduler.size() == 0);
        CHECK(helper.retained_state_count() == cache_before_oversized);
        unchanged = before;
        CHECK(!helper.build_state(archive, oversized_id, "main", prefix_hash,
                oversized_capture.source_ids, unchanged, error, {}, nullptr, &prepare_status));
        CHECK(prepare_status == server_memory_archive::frozen_summary_prepare_status::unavailable);
        CHECK(!error.empty());
        CHECK(unchanged == before);

        unchanged = before;
        CHECK(!helper.build_state(archive, id, "not-a-branch", prefix_hash,
                captured.source_ids, unchanged, error, {}, nullptr, &prepare_status));
        CHECK(prepare_status == server_memory_archive::frozen_summary_prepare_status::archive_failure);
        CHECK(unchanged == before);

        auto missing_source_ids = captured.source_ids;
        missing_source_ids.back() = "evt-" + std::string(64, '0');
        server_precompaction missing_source_helper;
        unchanged = before;
        CHECK(!missing_source_helper.build_state(archive, id, "main", digest("missing source prefix"),
                missing_source_ids, unchanged, error, {}, nullptr, &prepare_status));
        CHECK(prepare_status == server_memory_archive::frozen_summary_prepare_status::archive_failure);
        CHECK(unchanged == before);

        std::printf("precompaction checks passed: %u; inherited idle hit reused %zu/%zu sources in %lld us; matched cold build %lld us\n",
                checks, captured.source_ids.size(), captured.source_ids.size(),
                static_cast<long long>(hit_elapsed_us), static_cast<long long>(miss_elapsed_us));
        fs::remove_all(root);
        owned = false;
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "precompaction test error: %s\n", error.what());
        if (owned) {
            std::error_code ignored;
            fs::remove_all(root, ignored);
        }
        return 1;
    }
#endif
}
