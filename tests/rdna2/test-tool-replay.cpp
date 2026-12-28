#include "server-tool-replay.h"
#include "hash/hash.h"

#include <chrono>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
using server_memory_archive::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

struct owned_tree {
    fs::path path;
    ~owned_tree() { std::error_code ec; fs::remove_all(path, ec); }
};

static void write_file(const fs::path & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    CHECK(bool(out));
}

int main() {
    try {
        const fs::path cwd = fs::absolute(fs::current_path());
        if (cwd.root_name() != L"D:") {
            std::fputs("Replay fixture must run from D:\n", stderr);
            return 77;
        }
        owned_tree tree{cwd / ("tool-replay-fixture-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};
        CHECK(!fs::exists(tree.path));
        CHECK(fs::create_directories(tree.path / "workspace"));
        const auto file = tree.path / "workspace" / "note.txt";
        write_file(file, "first version\n");

        server_memory_archive::archive archive(tree.path / "archive", 16 * 1024 * 1024, 0);
        server_tool_replay::adapter replay(archive);
        std::string error;
        CHECK(replay.register_read_only_file_tool("reviewed_read", "path", (tree.path / "workspace").u8string(), error, {"line"}));
        CHECK(error.empty());

        const server_memory_archive::identity id{"profile-a", "conversation-a", "branch-a"};
        const std::string exact_args = "{\"path\":\"note.txt\", \"line\":1}";
        unsigned executions = 0;
        auto live = [&]() {
            ++executions;
            return std::string("{ \"text\" : \"first\\n\" }");
        };
        auto first = replay.run(id, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(first.ok && !first.replayed && first.bytes == "{ \"text\" : \"first\\n\" }");
        CHECK(!first.source_id.empty() && executions == 1);
        CHECK(first.receipt.replayable && !first.receipt.replayed &&
                first.receipt.source_id == first.source_id && first.receipt.request_sha256.size() == 64 &&
                first.receipt.file_sha256.size() == 64 && first.receipt.result_sha256.size() == 64 &&
                first.receipt.receipt_sha256.size() == 64);

        auto second = replay.run(id, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(second.ok && second.replayed && second.bytes == first.bytes);
        CHECK(second.source_id == first.source_id && executions == 1);
        CHECK(second.receipt.replayable && second.receipt.replayed &&
                second.receipt.receipt_sha256 == first.receipt.receipt_sha256);

        // Semantically identical JSON arguments canonicalize to the same
        // idempotent request identity, independent of whitespace/key order.
        auto byte_variant = replay.run(id, "reviewed_read", "{\"path\":\"note.txt\",\"line\":1}", file.u8string(), live);
        CHECK(byte_variant.ok && byte_variant.replayed && byte_variant.bytes == first.bytes && executions == 1);

        // Content changes invalidate the prior record even when the call bytes
        // and branch are identical.
        write_file(file, "second version\n");
        auto changed = replay.run(id, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(changed.ok && !changed.replayed && executions == 2);
        auto changed_hit = replay.run(id, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(changed_hit.ok && changed_hit.replayed && changed_hit.bytes == changed.bytes && executions == 2);

        // A cancelled HTTP waiter should stop polling promptly while another
        // identical read-only dispatch still owns the single-flight turn.
        const std::string cancellation_key(64, 'c');
        server_tool_replay::dispatch_turn turn_owner;
        server_tool_replay::dispatch_turn turn_waiter;
        std::string turn_error;
        CHECK(turn_owner.acquire(cancellation_key, std::chrono::seconds(2), turn_error));
        std::atomic<bool> waiting{false};
        std::atomic<bool> cancel_wait{false};
        std::atomic<bool> acquired_after_cancel{true};
        std::string cancel_error;
        std::thread cancel_thread([&]() {
            waiting.store(true, std::memory_order_release);
            acquired_after_cancel.store(turn_waiter.acquire(cancellation_key, std::chrono::seconds(2), cancel_error,
                    [&]() { return cancel_wait.load(std::memory_order_acquire); }), std::memory_order_release);
        });
        while (!waiting.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto cancel_started = std::chrono::steady_clock::now();
        cancel_wait.store(true, std::memory_order_release);
        cancel_thread.join();
        const auto cancel_elapsed = std::chrono::steady_clock::now() - cancel_started;
        CHECK(!acquired_after_cancel.load(std::memory_order_acquire));
        CHECK(cancel_error.find("cancelled") != std::string::npos);
        CHECK(cancel_elapsed < std::chrono::seconds(1));
        turn_owner.release();

        // Client-driven flow: observe the file before exposing a call, then
        // record only the result returned while that same hash is still live.
        const std::string client_args = "{\"path\":\"note.txt\",\"line\":3}";
        const auto observed = replay.capture_observation(id, "reviewed_read", client_args, file.u8string());
        CHECK(observed.valid && observed.error.empty() && observed.file_sha256.size() == 64);
        std::string source_id, archive_error;
        const std::string exact_result_bytes = "  {\"text\":\"client bytes\\n\"}  ";
        CHECK(replay.record_result(observed, exact_result_bytes, true, source_id, archive_error));
        CHECK(!source_id.empty() && archive_error.empty());
        auto client_hit = replay.lookup(id, "reviewed_read", client_args, file.u8string());
        CHECK(client_hit.ok && client_hit.hit && client_hit.bytes == exact_result_bytes);
        CHECK(client_hit.receipt.replayable && client_hit.receipt.replayed &&
                client_hit.receipt.source_id == client_hit.source_id &&
                client_hit.receipt.result_sha256 == hash_sha256_hex(exact_result_bytes.data(), exact_result_bytes.size()));

        // 9.11 - an explicit failure result is never recorded as a successful
        // replayable receipt, whichever failure shape it uses; a following
        // valid result for the same observation still records and replays.
        {
            const std::string fail_args = "{\"path\":\"note.txt\",\"line\":9}";
            const auto fail_observed = replay.capture_observation(id, "reviewed_read", fail_args, file.u8string());
            CHECK(fail_observed.valid && fail_observed.error.empty());
            std::string fail_source, fail_archive_error;
            CHECK(!replay.record_result(fail_observed, "{\"ok\":false,\"error\":\"broken\"}", true,
                                        fail_source, fail_archive_error));
            CHECK(!replay.record_result(fail_observed, "{\"isError\":true,\"error\":\"broken\"}", true,
                                        fail_source, fail_archive_error));
            CHECK(!replay.record_result(fail_observed, "{\"ok\":true,\"isError\":true}", true,
                                        fail_source, fail_archive_error));
            CHECK(!replay.record_result(fail_observed, "not json at all", true,
                                        fail_source, fail_archive_error));
            CHECK(replay.record_result(fail_observed, "{\"ok\":true,\"error\":null,\"text\":\"fine\"}", true,
                                       fail_source, fail_archive_error));
            auto fail_hit = replay.lookup(id, "reviewed_read", fail_args, file.u8string());
            CHECK(fail_hit.ok && fail_hit.hit &&
                  fail_hit.bytes == "{\"ok\":true,\"error\":null,\"text\":\"fine\"}");
        }

        const auto transcript_envelope = server_tool_replay::make_transcript_result_envelope(
                exact_result_bytes, client_hit.receipt);
        server_tool_replay::transcript_result_envelope parsed_envelope;
        CHECK(server_tool_replay::parse_transcript_result_envelope(transcript_envelope,
                parsed_envelope, error));
        CHECK(parsed_envelope.present && parsed_envelope.result_bytes == exact_result_bytes &&
                parsed_envelope.receipt_source_id == client_hit.source_id &&
                parsed_envelope.receipt_sha256 == client_hit.receipt.receipt_sha256);
        CHECK(server_tool_replay::parse_transcript_result_envelope(json(transcript_envelope.dump()),
                parsed_envelope, error));
        CHECK(parsed_envelope.present && parsed_envelope.result_bytes == exact_result_bytes);
        CHECK(server_tool_replay::parse_transcript_result_envelope(json("ordinary tool output"),
                parsed_envelope, error) && !parsed_envelope.present);
        CHECK(server_tool_replay::parse_transcript_result_envelope(
                json("{not-json _llama_tool_result_v1"), parsed_envelope, error) == false &&
                !error.empty() && !parsed_envelope.present);
        CHECK(server_tool_replay::parse_transcript_result_envelope(
                json{{"_llama_tool_result_v1", {{"result_bytes", "x"}}}},
                parsed_envelope, error) == false && !parsed_envelope.present);

        // Dispatch preflight gives a host exact cached bytes on a hit and a
        // file-bound observation on a miss. Returned successes and failures
        // receive durable receipts; only the unchanged successful JSON call
        // becomes replayable.
        const auto prepared_hit = replay.prepare_dispatch(id, "reviewed_read", client_args, file.u8string());
        CHECK(prepared_hit.ok && prepared_hit.cached.hit && prepared_hit.cached.bytes == exact_result_bytes &&
                prepared_hit.observed.valid == false && prepared_hit.cached.receipt.replayed);
        const std::string dispatch_args = "{\"path\":\"note.txt\",\"line\":5}";
        auto prepared_miss = replay.prepare_dispatch(id, "reviewed_read", dispatch_args, file.u8string(), "read-context");
        CHECK(prepared_miss.ok && !prepared_miss.cached.hit && prepared_miss.observed.valid &&
                prepared_miss.observed.request_sha256.size() == 64);
        server_tool_replay::replay_receipt dispatch_receipt;
        const std::string dispatch_bytes = "{\"text\":\"prepared result\"}";
        CHECK(replay.record_dispatch_result(prepared_miss.observed, dispatch_bytes, true,
                dispatch_receipt, archive_error));
        CHECK(archive_error.empty() && dispatch_receipt.replayable && !dispatch_receipt.replayed &&
                !dispatch_receipt.source_id.empty() && dispatch_receipt.result_sha256.size() == 64);
        auto prepared_replay = replay.prepare_dispatch(id, "reviewed_read", dispatch_args, file.u8string(), "read-context");
        CHECK(prepared_replay.ok && prepared_replay.cached.hit && prepared_replay.cached.bytes == dispatch_bytes &&
                prepared_replay.cached.source_id == dispatch_receipt.source_id);

        const std::string dispatch_error_args = "{\"path\":\"note.txt\",\"line\":6}";
        const auto prepared_error = replay.prepare_dispatch(id, "reviewed_read", dispatch_error_args, file.u8string());
        CHECK(prepared_error.ok && !prepared_error.cached.hit && prepared_error.observed.valid);
        CHECK(replay.record_dispatch_result(prepared_error.observed, "{\"error\":\"denied\"}", true,
                dispatch_receipt, archive_error));
        CHECK(archive_error.empty() && !dispatch_receipt.replayable && !dispatch_receipt.source_id.empty());
        const auto error_not_replayed = replay.prepare_dispatch(id, "reviewed_read", dispatch_error_args, file.u8string());
        CHECK(error_not_replayed.ok && !error_not_replayed.cached.hit);

        // The client-driven record API uses the same success definition as
        // the live dispatcher: malformed JSON and protocol error objects must
        // never become durable replay hits, even when the caller says success.
        const auto invalid_result_observation = replay.capture_observation(
                id, "reviewed_read", "{\"path\":\"note.txt\",\"line\":4}", file.u8string());
        CHECK(invalid_result_observation.valid);
        CHECK(!replay.record_result(invalid_result_observation, "{not-json", true, source_id, archive_error));
        CHECK(source_id.empty() && archive_error.find("invalid JSON") != std::string::npos);
        CHECK(!replay.record_result(invalid_result_observation, "{\"error\":\"read failed\"}", true, source_id, archive_error));
        CHECK(source_id.empty() && archive_error.find("invalid JSON") != std::string::npos);
        const std::string invalid_args = "{\"path\":\"note.txt\",\"line\":4}";
        auto append_key_part = [](std::string & material, const std::string & part) {
            material += std::to_string(part.size());
            material.push_back(':');
            material += part;
        };
        std::string key_material = "tool_replay_v1";
        append_key_part(key_material, id.profile_id);
        append_key_part(key_material, id.conversation_id);
        append_key_part(key_material, id.branch_id);
        append_key_part(key_material, "reviewed_read");
        append_key_part(key_material, invalid_args);
        append_key_part(key_material, invalid_result_observation.canonical_file_path);
        append_key_part(key_material, invalid_result_observation.file_sha256);
        append_key_part(key_material, invalid_result_observation.workspace_root);
        append_key_part(key_material, "");
        const std::string invalid_key = hash_sha256_hex(key_material.data(), key_material.size());
        const json invalid_record = {
            {"schema", "read_only_tool_replay_v1"}, {"profile_id", id.profile_id},
            {"conversation_id", id.conversation_id}, {"branch_id", id.branch_id},
            {"tool_name", "reviewed_read"}, {"arguments_bytes", invalid_args},
            {"canonical_path", invalid_result_observation.canonical_file_path},
            {"workspace_root", invalid_result_observation.workspace_root},
            {"file_sha256", invalid_result_observation.file_sha256}, {"context_bytes", ""},
            {"result_success", true}, {"result_bytes", "{not-json"},
        };
        source_id.clear();
        archive_error.clear();
        CHECK(archive.append_auxiliary_event(id, id.branch_id, "tool", "read_only_tool_replay_v1",
                "success", invalid_key, invalid_record, source_id, archive_error));
        const auto invalid_result_lookup = replay.lookup(id, "reviewed_read", invalid_args, file.u8string());
        CHECK(!invalid_result_lookup.ok && invalid_result_lookup.error.find("invalid, failed") != std::string::npos);

        const auto stale_observation = replay.capture_observation(id, "reviewed_read", client_args, file.u8string());
        CHECK(stale_observation.valid);
        write_file(file, "third version\n");
        CHECK(!replay.record_result(stale_observation, exact_result_bytes, true, source_id, archive_error));
        CHECK(archive_error.find("changed") != std::string::npos && source_id.empty());
        auto stale_miss = replay.lookup(id, "reviewed_read", client_args, file.u8string());
        CHECK(stale_miss.ok && !stale_miss.hit);

        // The archive scope is exact: profiles and branches do not share hits.
        auto other_profile = id;
        other_profile.profile_id = "profile-b";
        auto profile_miss = replay.run(other_profile, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(profile_miss.ok && !profile_miss.replayed && executions == 3);
        auto other_branch = id;
        other_branch.branch_id = "branch-b";
        auto branch_miss = replay.run(other_branch, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(branch_miss.ok && !branch_miss.replayed && executions == 4);

        // Unregistered commands/writes, escaping paths, and mismatched resolved
        // paths fail closed before executing the dispatcher callback.
        auto refused = replay.run(id, "exec_shell_command", exact_args, file.u8string(), live);
        CHECK(!refused.ok && !refused.error.empty() && executions == 4);
        refused = replay.run(id, "reviewed_read", "{\"path\":\"note.txt\",\"command\":\"delete\"}", file.u8string(), live);
        CHECK(!refused.ok && executions == 4);
        refused = replay.run(id, "reviewed_read", "{\"path\":\"note.txt\",\"path\":\"other.txt\"}", file.u8string(), live);
        CHECK(!refused.ok && executions == 4);
        auto escape_args = std::string("{\"path\":\"../outside.txt\"}");
        refused = replay.run(id, "reviewed_read", escape_args, (tree.path / "outside.txt").u8string(), live);
        CHECK(!refused.ok && executions == 4);
        refused = replay.run(id, "reviewed_read", exact_args, (tree.path / "workspace" / "other.txt").u8string(), live);
        CHECK(!refused.ok && executions == 4);

        // Error results are returned to the live caller but never archived.
        const std::string error_args = "{\"path\":\"note.txt\",\"line\":2}";
        auto failed = replay.run(id, "reviewed_read", error_args, file.u8string(), [&]() {
            ++executions;
            return std::string("{\"error\":\"read failed\"}");
        });
        CHECK(failed.ok && !failed.replayed && !failed.hit && !failed.source_id.empty() && executions == 5);
        json failed_attempt;
        std::string failed_attempt_source, archive_lookup_error;
        CHECK(archive.get_latest_auxiliary_event(id, id.branch_id, "read_only_tool_attempt_v1",
                failed_attempt, failed_attempt_source, archive_lookup_error));
        CHECK(archive_lookup_error.empty() && failed_attempt_source == failed.source_id);
        CHECK(failed_attempt.value("schema", std::string()) == "read_only_tool_attempt_v1" &&
                !failed_attempt.value("result_success", true) && !failed_attempt.value("replayable", true) &&
                failed_attempt.value("result_bytes", std::string()) == "{\"error\":\"read failed\"}");
        auto failed_again = replay.run(id, "reviewed_read", error_args, file.u8string(), [&]() {
            ++executions;
            return std::string("{\"error\":\"read failed\"}");
        });
        CHECK(failed_again.ok && !failed_again.replayed && !failed_again.hit &&
                failed_again.source_id == failed.source_id && executions == 6);
        json repeated_failed_attempt;
        std::string repeated_attempt_source;
        CHECK(archive.get_latest_auxiliary_event(id, id.branch_id, "read_only_tool_attempt_v1",
                repeated_failed_attempt, repeated_attempt_source, archive_lookup_error));
        CHECK(archive_lookup_error.empty() && repeated_attempt_source == failed_again.source_id &&
                !repeated_failed_attempt.value("result_success", true) &&
                !repeated_failed_attempt.value("replayable", true));

        // A broken archive is an error, never a silent cache miss that permits
        // unjournaled dispatch.
        const auto broken_root = tree.path / "broken-archive";
        const auto broken_profile = broken_root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
        CHECK(fs::create_directories(broken_profile));
        write_file(broken_profile / "archive.sqlite", "not a sqlite database");
        server_memory_archive::archive broken_archive(broken_root, 16 * 1024 * 1024, 0);
        server_tool_replay::adapter broken_replay(broken_archive);
        CHECK(broken_replay.register_read_only_file_tool("reviewed_read", "path",
                (tree.path / "workspace").u8string(), error, {"line"}));
        const auto broken_lookup = broken_replay.lookup(id, "reviewed_read", exact_args, file.u8string());
        CHECK(!broken_lookup.ok && !broken_lookup.error.empty());
        refused = broken_replay.run(id, "reviewed_read", exact_args, file.u8string(), live);
        CHECK(!refused.ok && !refused.error.empty() && executions == 6);

        // Concurrent identical misses serialize. The second request rechecks
        // the durable record after acquiring its turn rather than duplicating
        // the same read-only dispatch.
        const std::string concurrent_args = "{\"path\":\"note.txt\",\"line\":909}";
        std::atomic<unsigned> concurrent_executions{0};
        std::atomic<bool> start_concurrent{false};
        server_tool_replay::result concurrent_a, concurrent_b;
        auto concurrent_dispatch = [&](server_tool_replay::result & target) {
            while (!start_concurrent.load(std::memory_order_acquire)) std::this_thread::yield();
            target = replay.run(id, "reviewed_read", concurrent_args, file.u8string(), [&]() {
                concurrent_executions.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                return std::string("{\"text\":\"single-flight\"}");
            });
        };
        std::thread worker_a(concurrent_dispatch, std::ref(concurrent_a));
        std::thread worker_b(concurrent_dispatch, std::ref(concurrent_b));
        start_concurrent.store(true, std::memory_order_release);
        worker_a.join();
        worker_b.join();
        CHECK(concurrent_executions.load() == 1);
        CHECK(concurrent_a.ok && concurrent_b.ok && concurrent_a.bytes == concurrent_b.bytes);
        CHECK(concurrent_a.replayed != concurrent_b.replayed);

        std::printf("PASS: %u replay checks\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
