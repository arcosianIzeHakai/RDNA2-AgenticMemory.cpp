#include "../../tools/server/server-memory-archive.h"
#include "hash/hash.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sqlite3.h>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using server_memory_archive::archive;
using server_memory_archive::branch_view;
using server_memory_archive::identity;
using server_memory_archive::json;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("stream branch check failed"); } } while (0)

struct temp_root {
    fs::path path;
    ~temp_root() { std::error_code ec; fs::remove_all(path, ec); }
};

static fs::path make_root(const char * label) {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-stream-branches") /
            (std::string(label) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

static void append_aux(archive & store, const identity & id, const std::string & branch,
        const std::string & kind, const std::string & key, const std::string & value) {
    std::string source, error;
    CHECK(store.append_auxiliary_event(id, branch, "runtime", kind, "completed", key,
            json{{"value", value}}, source, error));
    CHECK(!source.empty() && error.empty());
}

static void test_branch_views_and_strict_capture() {
    const fs::path root = make_root("choice-isolation");
    temp_root cleanup{root};
    const identity id{"stream-branch-profile", "stream-branch-chat", "main", true};
    const json raw = json::array({{{"role", "user"}, {"content", "Please search the archive."}}});
    std::string branch_a, branch_b;
    std::vector<std::string> source_ids;
    branch_view original_view;
    {
        archive store(root, 32 * 1024 * 1024, 0);
        const auto captured = store.capture_messages(id, raw);
        CHECK(captured.enabled && captured.error.empty() && captured.source_ids.size() == 1);
        source_ids = captured.source_ids;
        branch_a = captured.branch_id;
        append_aux(store, id, branch_a, "baseline_manifest", "baseline", "visible-before-snapshot");

        std::string error;
        CHECK(store.snapshot_current_branch(id, branch_a, source_ids, original_view, error));
        CHECK(error.empty());
        CHECK(original_view.parent_branch_id == branch_a);
        CHECK(original_view.exact_raw_source_ids == source_ids);

        // This write is after the branch-view watermark and must not flow into
        // either child even though it has the same transcript visibility count.
        append_aux(store, id, branch_a, "late_parent_event", "late", "must-not-inherit");

        server_memory_archive::capture_result fork_a, fork_b, retry_a;
        CHECK(store.fork_branch_view(id, original_view, "operation-42", "choice-0", fork_a, error));
        CHECK(error.empty() && fork_a.enabled && fork_a.source_ids == source_ids);
        CHECK(store.fork_branch_view(id, original_view, "operation-42", "choice-1", fork_b, error));
        CHECK(error.empty() && fork_b.enabled && fork_b.source_ids == source_ids);
        CHECK(fork_a.branch_id != fork_b.branch_id && fork_a.branch_id != branch_a && fork_b.branch_id != branch_a);
        CHECK(store.fork_branch_view(id, original_view, "operation-42", "choice-0", retry_a, error));
        CHECK(retry_a.branch_id == fork_a.branch_id && retry_a.source_ids == fork_a.source_ids);

        branch_a = fork_a.branch_id;
        branch_b = fork_b.branch_id;
        append_aux(store, id, branch_a, "runtime_archive_tools_v1", "dispatch-a", "only-choice-a");
        append_aux(store, id, branch_a, "prompt_projection_v1", "projection-a", "projection-a");
        append_aux(store, id, branch_b, "runtime_archive_tools_v1", "dispatch-b", "only-choice-b");
        append_aux(store, id, branch_b, "prompt_projection_v1", "projection-b", "projection-b");

        json value;
        std::string source, lookup_error;
        CHECK(store.get_auxiliary_event(id, branch_a, "baseline_manifest", "baseline", value, source, lookup_error));
        CHECK(value.at("value") == "visible-before-snapshot");
        lookup_error.clear();
        CHECK(!store.get_auxiliary_event(id, branch_a, "late_parent_event", "late", value, source, lookup_error));
        CHECK(lookup_error.empty());
        lookup_error.clear();
        CHECK(!store.get_auxiliary_event(id, branch_b, "runtime_archive_tools_v1", "dispatch-a", value, source, lookup_error));
        CHECK(lookup_error.empty());
        CHECK(store.get_auxiliary_event(id, branch_b, "runtime_archive_tools_v1", "dispatch-b", value, source, lookup_error));
        CHECK(value.at("value") == "only-choice-b");

        const auto conflicted_snapshot = [&]() {
            branch_view refreshed;
            CHECK(store.snapshot_current_branch(id, original_view.parent_branch_id, source_ids, refreshed, error));
            return refreshed;
        }();
        server_memory_archive::capture_result conflict;
        CHECK(!store.fork_branch_view(id, conflicted_snapshot, "operation-42", "choice-0", conflict, error));
        CHECK(error.find("reused with a different source snapshot") != std::string::npos);

        // The explicit branch selector must beat the globally most active branch.
        append_aux(store, id, branch_b, "activity_bump", "bump", "active-b");
    }

    {
        archive reopened(root, 32 * 1024 * 1024, 0);
        std::string error;
        CHECK(reopened.active_branch(id, error) == branch_b);
        CHECK(error.empty());
        const auto selected_a = reopened.capture_messages_on_branch(id, branch_a, raw);
        const auto selected_b = reopened.capture_messages_on_branch(id, branch_b, raw);
        CHECK(selected_a.enabled && selected_a.error.empty() && selected_a.branch_id == branch_a);
        CHECK(selected_b.enabled && selected_b.error.empty() && selected_b.branch_id == branch_b);
        CHECK(selected_a.source_ids == source_ids && selected_b.source_ids == source_ids);

        const json wrong_prefix = json::array({{{"role", "user"}, {"content", "different request"}}});
        const auto rejected_prefix = reopened.capture_messages_on_branch(id, branch_a, wrong_prefix);
        CHECK(!rejected_prefix.enabled && !rejected_prefix.error.empty());
        const auto rejected_shorter = reopened.capture_messages_on_branch(
                identity{"anonymous-profile", "stream-branch-chat", "main", true}, branch_a, raw);
        CHECK(!rejected_shorter.enabled && !rejected_shorter.error.empty());
        branch_view foreign_view;
        CHECK(!reopened.snapshot_current_branch(id, branch_a, {"evt-foreign-prefix"}, foreign_view, error));
        CHECK(!reopened.snapshot_current_branch(
                identity{"different-profile", "stream-branch-chat", "main", true}, branch_a, source_ids, foreign_view, error));
        server_memory_archive::capture_result foreign_fork;
        CHECK(!reopened.fork_branch_view(
                identity{"different-profile", "stream-branch-chat", "main", true}, original_view,
                "operation-42", "choice-0", foreign_fork, error));

        json value;
        std::string source, lookup_error;
        CHECK(reopened.get_auxiliary_event(id, branch_a, "runtime_archive_tools_v1", "dispatch-a", value, source, lookup_error));
        CHECK(value.at("value") == "only-choice-a");
        lookup_error.clear();
        CHECK(!reopened.get_auxiliary_event(id, branch_a, "runtime_archive_tools_v1", "dispatch-b", value, source, lookup_error));
        CHECK(lookup_error.empty());
        CHECK(reopened.get_auxiliary_event(id, branch_a, "prompt_projection_v1", "projection-a", value, source, lookup_error));
        CHECK(value.at("value") == "projection-a");
    }
}

static uint64_t tree_file_bytes(const fs::path & root) {
    uint64_t total = 0;
    for (const auto & entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_regular_file()) total += entry.file_size();
    }
    return total;
}

static void test_branch_fork_quota_refusal_is_closed() {
    const fs::path root = make_root("quota");
    temp_root cleanup{root};
    const identity id{"stream-branch-quota-profile", "stream-branch-quota-chat", "main", false};
    const json raw = json::array({{{"role", "user"}, {"content", "Quota baseline."}}});
    branch_view view;
    {
        archive baseline(root, 8 * 1024 * 1024, 0);
        const auto captured = baseline.capture_messages(id, raw);
        CHECK(captured.enabled && captured.error.empty());
        std::string error;
        CHECK(baseline.snapshot_current_branch(id, captured.branch_id, captured.source_ids, view, error));
    }
    const auto profile = root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
    const uint64_t baseline_bytes = tree_file_bytes(profile);
    archive bounded(root, baseline_bytes + 32 * 1024, 0);
    server_memory_archive::capture_result result;
    std::string error;
    CHECK(!bounded.fork_branch_view(id, view, "quota-operation", "choice-0", result, error));
    CHECK(error.find("profile quota reached") != std::string::npos);
    CHECK(result.branch_id.empty() && result.source_ids.empty());
}

// 1206 - the branch metadata of one branch, read straight from an archive
// database: the branches row (parent link, fork sequence) and the linked
// source ids with their visible-after (compaction) references.
struct branch_metadata {
    std::string parent;
    long long fork_seq = 0;
    long long created_ms = 0;
    std::vector<std::string> source_ids;
    std::vector<long long> visible_after;
    long long branches = 0;
};

static branch_metadata read_branch_metadata(const fs::path & db_path, const std::string & branch_id) {
    branch_metadata out;
    sqlite3 * db = nullptr;
    CHECK(sqlite3_open_v2(db_path.u8string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK);
    sqlite3_stmt * stmt = nullptr;
    CHECK(sqlite3_prepare_v2(db,
            "SELECT b.parent_branch_id,b.fork_seq,b.created_ms,m.source_id,m.visible_after_seq "
            "FROM branches b LEFT JOIN branch_archive_events m "
            "ON m.branch_id=b.branch_id AND m.conversation_id=b.conversation_id "
            "WHERE b.branch_id=?1 ORDER BY m.source_id", -1, &stmt, nullptr) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, branch_id.c_str(), -1, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        if (out.branches == 0) {
            const unsigned char * parent = sqlite3_column_text(stmt, 0);
            out.parent = parent ? reinterpret_cast<const char *>(parent) : "";
            out.fork_seq = sqlite3_column_int64(stmt, 1);
            out.created_ms = sqlite3_column_int64(stmt, 2);
        }
        ++out.branches;
        if (sqlite3_column_type(stmt, 3) != SQLITE_NULL) {
            out.source_ids.push_back(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 3)));
            out.visible_after.push_back(sqlite3_column_int64(stmt, 4));
        }
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return out;
}

// 1206 - the branch store fork clones payload files on a block-ref-counting
// volume (ReFS) and falls back to a byte-verified copy anywhere else. This host
// is NTFS, so the fallback path is the one that must be proven here: the ReFS
// branch is exercised only by the capability flag, never pretended.
static void test_branch_store_fork_fallback() {
    const fs::path root = make_root("zero-copy");
    temp_root cleanup{root};
    const identity id{"branch-fork-profile", "branch-fork-chat", "main", true};
    const json raw = json::array({{{"role", "user"}, {"content", "Fork this branch store."}}});
    {
        archive store(root, 32 * 1024 * 1024, 0);
        const auto captured = store.capture_messages(id, raw);
        CHECK(captured.enabled && captured.error.empty() && !captured.branch_id.empty());

        // A child branch carries a parent link and its own source list, so the
        // metadata fork is measured on real branch metadata.
        branch_view view;
        std::string branch_error;
        CHECK(store.snapshot_current_branch(id, captured.branch_id, captured.source_ids, view, branch_error));
        server_memory_archive::capture_result choice;
        CHECK(store.fork_branch_view(id, view, "operation-1206", "choice-0", choice, branch_error));
        CHECK(branch_error.empty() && choice.enabled && choice.branch_id != captured.branch_id);
        const std::string forked_branch = choice.branch_id;

        const fs::path dest = root / "forked-store";
        server_memory_archive::archive::branch_store_fork fork;
        std::string error;
        CHECK(store.fork_branch_store(id, forked_branch, dest.u8string(), fork, error));
        CHECK(error.empty());
        CHECK(fork.files >= 1);
        CHECK(fork.bytes >= 1);
        CHECK(!fork.filesystem_name.empty());
        if (!fork.block_cloning) {
            // NTFS: no block reference counting, so every file is a real copy.
            CHECK(fork.cloned_files == 0);
            CHECK(fork.copied_files == fork.files);
        } else {
            // ReFS: nothing is copied, everything is block-cloned.
            CHECK(fork.cloned_files == fork.files);
            CHECK(fork.copied_files == 0);
        }

        // Every forked file is byte-identical to its content-addressed source.
        const fs::path profile = root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
        std::map<std::string, fs::path> sources;
        for (const auto & entry : fs::recursive_directory_iterator(profile / "blobs")) {
            if (!entry.is_regular_file()) continue;
            sources[entry.path().filename().string().substr(0, 64)] = entry.path();
        }
        CHECK(sources.size() == fork.files);
        for (const auto & item : sources) {
            const fs::path target = dest / (item.first + ".blob");
            CHECK(fs::is_regular_file(target));
            CHECK(fs::file_size(target) == fs::file_size(item.second));
            std::ifstream a(item.second, std::ios::binary);
            std::ifstream b(target, std::ios::binary);
            const std::string ba((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
            const std::string bb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
            CHECK(ba == bb);
        }

        // 1206 - the branch metadata database is forked too: branch ids,
        // parent links, source ids and compaction references equal the
        // original at fork time.
        CHECK(fork.metadata_forked);
        CHECK(fork.metadata_bytes > 0);
        const fs::path source_db = profile / "archive.sqlite";
        const fs::path forked_db = dest / "archive.sqlite";
        CHECK(fs::is_regular_file(forked_db));
        const branch_metadata source_meta = read_branch_metadata(source_db, forked_branch);
        const branch_metadata forked_meta = read_branch_metadata(forked_db, forked_branch);
        CHECK(source_meta.branches == 1 && forked_meta.branches == 1);
        CHECK(!source_meta.parent.empty()); // the choice branch descends from main
        CHECK(forked_meta.parent == source_meta.parent);
        CHECK(forked_meta.fork_seq == source_meta.fork_seq);
        CHECK(forked_meta.created_ms == source_meta.created_ms);
        CHECK(!source_meta.source_ids.empty());
        CHECK(forked_meta.source_ids == source_meta.source_ids);
        CHECK(forked_meta.visible_after == source_meta.visible_after);
        // Copy, not alias: a later write to the source store leaves the fork
        // metadata untouched.
        const auto read_all = [](const fs::path & path) {
            std::ifstream stream(path, std::ios::binary);
            return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
        };
        const std::string before = read_all(forked_db);
        const auto mutation = store.capture_messages(id, json::array({{{"role", "user"}, {"content", "Mutation after the fork."}}}));
        CHECK(mutation.enabled);
        const std::string after = read_all(forked_db);
        CHECK(before == after);
        const branch_metadata reread = read_branch_metadata(forked_db, forked_branch);
        CHECK(reread.source_ids == source_meta.source_ids);
        CHECK(reread.parent == source_meta.parent);

        // 1206 - the fork is restorable as a live archive profile: the metadata
        // snapshot is checkpointed and the payloads land where the archive
        // expects them, so a fresh archive root reads and writes the branch.
        const fs::path restored_root = root / "restored-root";
        server_memory_archive::archive::branch_store_restore restore;
        CHECK(store.restore_branch_store_fork(id, forked_branch, dest.u8string(), restored_root.u8string(),
                restore, error));
        CHECK(error.empty());
        CHECK(restore.files == fork.files && restore.bytes == fork.bytes);
        CHECK(!restore.profile_dir.empty());
        std::string restored_new_source;
        {
            server_memory_archive::archive restored(restored_root, 32 * 1024 * 1024, 0);
            branch_view restored_view;
            CHECK(restored.snapshot_current_branch(id, forked_branch, choice.source_ids, restored_view, branch_error));
            CHECK(restored_view.exact_raw_source_ids == choice.source_ids);
            CHECK(restored.append_event(id, forked_branch, "user", "message", "completed",
                    json{{"content", "Written through the restored live profile."}}, restored_new_source, branch_error));
            CHECK(branch_error.empty() && !restored_new_source.empty());
        }
        {
            // Close and reopen: the restored write and the branch identity are durable.
            server_memory_archive::archive reopened(restored_root, 32 * 1024 * 1024, 0);
            std::vector<std::string> expected = choice.source_ids;
            expected.push_back(restored_new_source);
            branch_view reopened_view;
            CHECK(reopened.snapshot_current_branch(id, forked_branch, expected, reopened_view, branch_error));
            CHECK(reopened_view.exact_raw_source_ids == expected);
            // Copy, not alias: the original store never saw the restored write.
            const branch_metadata after_restore = read_branch_metadata(source_db, forked_branch);
            CHECK(after_restore.source_ids == source_meta.source_ids);
            CHECK(after_restore.parent == source_meta.parent);
        }
        {
            // A partially copied fork is refused and publishes nothing.
            const fs::path partial = root / "partial-fork";
            fs::create_directories(partial);
            fs::copy_file(dest / "archive.sqlite", partial / "archive.sqlite");
            size_t left_out = 0;
            for (const auto & entry : fs::directory_iterator(dest)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".blob") continue;
                if (left_out == 0) { ++left_out; continue; } // one payload missing
                fs::copy_file(entry.path(), partial / entry.path().filename());
            }
            CHECK(left_out == 1);
            server_memory_archive::archive::branch_store_restore refused;
            CHECK(!store.restore_branch_store_fork(id, forked_branch, partial.u8string(),
                    (root / "refused-root").u8string(), refused, error));
            CHECK(!error.empty());
            CHECK(!fs::exists(root / "refused-root" / hash_sha256_hex(id.profile_id.data(), id.profile_id.size())));
        }

        // 9.7 - sentinels: an unrelated file in the fork destination survives
        // a re-fork (only the fork's own files are replaced), and a
        // pre-existing profile directory without a database (holding an
        // unrelated sentinel) refuses the restore with the sentinel intact.
        {
            {
                std::ofstream out(dest / "keep-sentinel.txt", std::ios::binary);
                out << "do not delete";
            }
            const fs::path sentinel_root = root / "sentinel-root";
            const fs::path sentinel_profile =
                    sentinel_root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
            fs::create_directories(sentinel_profile);
            {
                std::ofstream out(sentinel_profile / "sentinel.txt", std::ios::binary);
                out << "pre-existing profile content";
            }
            server_memory_archive::archive::branch_store_restore refused_sentinel;
            CHECK(!store.restore_branch_store_fork(id, forked_branch, dest.u8string(),
                    sentinel_root.u8string(), refused_sentinel, error));
            CHECK(!error.empty());
            CHECK(fs::is_regular_file(sentinel_profile / "sentinel.txt"));
            std::ifstream sentinel(sentinel_profile / "sentinel.txt");
            const std::string sentinel_bytes((std::istreambuf_iterator<char>(sentinel)),
                                             std::istreambuf_iterator<char>());
            CHECK(sentinel_bytes == "pre-existing profile content");
        }

        // Idempotent: re-forking overwrites cleanly with the same accounting.
        server_memory_archive::archive::branch_store_fork again;
        const bool reforked = store.fork_branch_store(id, forked_branch, dest.u8string(), again, error);
        if (!reforked) {
            std::fprintf(stderr, "re-fork failed: %s\n", error.c_str());
        }
        CHECK(reforked);
        CHECK(again.files == fork.files && again.bytes == fork.bytes);
        CHECK(fs::is_regular_file(dest / "keep-sentinel.txt"));

        // An unknown branch has nothing to fork.
        server_memory_archive::archive::branch_store_fork missing;
        CHECK(store.fork_branch_store(id, "branch-that-does-not-exist", dest.u8string(), missing, error));
        CHECK(missing.files == 0);

        // Invalid identity / destination is refused, never half-written.
        server_memory_archive::archive::branch_store_fork invalid;
        CHECK(!store.fork_branch_store(identity{"", "", "", false}, captured.branch_id, dest.u8string(),
                invalid, error));
        CHECK(!error.empty());
    }
}

int main() {
    try {
        test_branch_views_and_strict_capture();
        test_branch_fork_quota_refusal_is_closed();
        test_branch_store_fork_fallback();
        std::printf("archive stream branch checks passed: %u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive stream branch fixture failed after %u checks: %s\n", checks, e.what());
        return 1;
    }
}

