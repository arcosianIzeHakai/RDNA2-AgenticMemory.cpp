#include "../../tools/server/server-memory-archive.h"
#include "hash/hash.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using server_memory_archive::archive;
using server_memory_archive::identity;
using server_memory_archive::json;
using server_memory_archive::source_metadata;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("archive source scan check failed"); } } while (0)

struct temp_root {
    fs::path path;
    ~temp_root() { std::fprintf(stderr, "archive source-scan fixture retained at %s\n", path.string().c_str()); }
};

static fs::path make_root(const char * label) {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-source-scan") /
            (std::string(label) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

struct sql_db {
    sqlite3 * db = nullptr;
    explicit sql_db(const fs::path & path) {
        const auto u8 = path.u8string();
        if (sqlite3_open_v2(u8.c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK)
            throw std::runtime_error("could not open archive fixture database");
        sqlite3_busy_timeout(db, 5000);
    }
    ~sql_db() { if (db) sqlite3_close(db); }
    void exec(const char * sql) {
        char * message = nullptr;
        const int rc = sqlite3_exec(db, sql, nullptr, nullptr, &message);
        if (rc != SQLITE_OK) {
            const std::string detail = message ? message : sqlite3_errmsg(db);
            sqlite3_free(message);
            throw std::runtime_error("archive fixture SQL failed: " + detail);
        }
    }
};

static fs::path database_path(const fs::path & root, const identity & id) {
    return root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size()) / "archive.sqlite";
}

static std::vector<source_metadata> drain(server_memory_archive::source_scan & scan, size_t page_size) {
    std::vector<source_metadata> all;
    bool done = false;
    std::string error;
    while (!done) {
        std::vector<source_metadata> page;
        CHECK(scan.next(page_size, page, done, error));
        CHECK(error.empty());
        CHECK(page.size() <= page_size);
        all.insert(all.end(), page.begin(), page.end());
    }
    return all;
}

static void test_metadata_compaction_fork_reopen_and_scope() {
    const fs::path root = make_root("lineage");
    temp_root cleanup{root};
    const identity id{"source-scan-profile", "source-scan-chat", "main", false};
    std::vector<std::string> originals;
    std::string compact_branch;
    {
        archive store(root, 64 * 1024 * 1024, 0);
        const json initial = json::array({
            {{"role", "system"}, {"content", "Pinned setup."}},
            {{"role", "user"}, {"content", "Archived marker SOURCE-SCAN-ORIGINAL-71."}},
            {{"role", "assistant"}, {"content", "I will retain that marker."}},
        });
        const auto before = store.capture_messages(id, initial);
        CHECK(before.enabled && before.error.empty() && before.source_ids.size() == 3);
        originals = before.source_ids;
        std::string source, error;
        CHECK(store.append_event(id, before.branch_id, "assistant", "assistant_output", "completed",
                json{{"role", "assistant"}, {"content", "structured output"}}, source, error));
        CHECK(error.empty() && !source.empty());

        const json compacted = json::array({
            initial[0],
            {{"role", "user"}, {"content", "This conversation was compacted. Summary retains the working goal."}},
            {{"role", "user"}, {"content", "What marker did I provide?"}},
        });
        const auto after = store.capture_messages(id, compacted);
        CHECK(after.enabled && after.error.empty() && after.branch_id != before.branch_id);
        compact_branch = after.branch_id;
        CHECK(after.source_ids.size() == 3);

        auto scan = store.open_source_scan(id, compact_branch, error);
        CHECK(scan && error.empty());
        const auto rows = drain(*scan, 2);
        std::set<std::string> ids;
        for (const auto & row : rows) ids.insert(row.source_id);
        for (const auto & old : originals) CHECK(ids.count(old) == 1);
        for (const auto & current : after.source_ids) CHECK(ids.count(current) == 1);
        CHECK(ids.size() == rows.size());

        // Transcript-visible and auxiliary events retain their metadata. The
        // source scan does not return or load event payload text.
        std::string aux;
        CHECK(store.append_auxiliary_event(id, compact_branch, "runtime", "document_chunk", "ready",
                "scan-document-1", json{{"text", "private fixture content"}}, aux, error));
        CHECK(error.empty() && !aux.empty());
        auto refreshed = store.open_source_scan(id, compact_branch, error);
        CHECK(refreshed && error.empty());
        const auto metadata = drain(*refreshed, 128);
        const auto found_aux = std::find_if(metadata.begin(), metadata.end(), [&](const source_metadata & item) {
            return item.source_id == aux;
        });
        CHECK(found_aux != metadata.end());
        CHECK(found_aux->role == "runtime" && found_aux->kind == "document_chunk" && found_aux->status == "ready");
        CHECK(found_aux->payload_sha256.size() == 64 && found_aux->raw_bytes > 0);
        const auto found_output = std::find_if(metadata.begin(), metadata.end(), [&](const source_metadata & item) {
            return item.source_id == source;
        });
        CHECK(found_output != metadata.end());
        CHECK(found_output->role == "assistant" && found_output->kind == "assistant_output" && found_output->status == "completed");

        server_memory_archive::branch_view view;
        CHECK(store.snapshot_current_branch(id, compact_branch, after.source_ids, view, error));
        CHECK(error.empty());
        std::string late;
        CHECK(store.append_auxiliary_event(id, compact_branch, "runtime", "late_note", "ready",
                "scan-late-1", json{{"text", "must not be inherited"}}, late, error));
        server_memory_archive::capture_result fork;
        CHECK(store.fork_branch_view(id, view, "source-scan-op", "fork-a", fork, error));
        CHECK(error.empty() && fork.enabled && fork.branch_id != compact_branch);
        auto fork_scan = store.open_source_scan(id, fork.branch_id, error);
        CHECK(fork_scan && error.empty());
        const auto fork_rows = drain(*fork_scan, 64);
        const auto fork_ids = [&]() { std::set<std::string> out; for (const auto & r : fork_rows) out.insert(r.source_id); return out; }();
        for (const auto & old : originals) CHECK(fork_ids.count(old) == 1);
        CHECK(fork_ids.count(aux) == 1);
        CHECK(fork_ids.count(late) == 0);

        const identity other_chat{id.profile_id, "different-chat", "main", false};
        const auto other = store.capture_messages(other_chat, json::array({{{"role", "user"}, {"content", "other"}}}));
        CHECK(other.enabled && other.error.empty());
        auto foreign = store.open_source_scan(other_chat, compact_branch, error);
        CHECK(!foreign && !error.empty());
        error.clear();
        auto missing = store.open_source_scan(id, "missing-branch", error);
        CHECK(!missing && !error.empty());
    }
    {
        archive reopened(root, 64 * 1024 * 1024, 0);
        std::string error;
        auto scan = reopened.open_source_scan(id, compact_branch, error);
        CHECK(scan && error.empty());
        const auto rows = drain(*scan, 7);
        std::set<std::string> ids;
        for (const auto & item : rows) ids.insert(item.source_id);
        for (const auto & source : originals) CHECK(ids.count(source) == 1);
    }
}

static void test_empty_append_cutoff_and_page_bounds() {
    const fs::path root = make_root("cutoff");
    temp_root cleanup{root};
    const identity id{"source-scan-cutoff-profile", "source-scan-cutoff-chat", "main", false};
    archive store(root, 16 * 1024 * 1024, 0);
    std::string first, error;
    CHECK(store.append_auxiliary_event(id, "main", "runtime", "note", "ready", "first",
            json{{"text", "first"}}, first, error));
    auto scan = store.open_source_scan(id, "main", error);
    CHECK(scan && error.empty());
    std::string late;
    CHECK(store.append_auxiliary_event(id, "main", "runtime", "note", "ready", "late",
            json{{"text", "late"}}, late, error));
    const auto pinned = drain(*scan, 1);
    CHECK(pinned.size() == 1 && pinned.front().source_id == first);
    auto fresh = store.open_source_scan(id, "main", error);
    CHECK(fresh && error.empty());
    const auto current = drain(*fresh, 1);
    CHECK(current.size() == 2);

    auto completed = store.open_source_scan(id, "main", error);
    CHECK(completed && error.empty());
    std::vector<source_metadata> final_page;
    bool done = false;
    CHECK(completed->next(16, final_page, done, error));
    CHECK(done && final_page.size() == 2);
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='main' AND source_id=?2", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, first.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    }
    error.clear();
    CHECK(!completed->next(16, final_page, done, error));
    CHECK(final_page.empty() && !error.empty() && !done);

    // Existing but empty branches are valid scan targets.
    const identity empty_id{"source-scan-empty-profile", "source-scan-empty-chat", "main", false};
    std::string empty_source;
    CHECK(store.append_auxiliary_event(empty_id, "empty", "runtime", "note", "ready", "seed",
            json{{"text", "seed"}}, empty_source, error));
    // Make a real empty branch and remove its only link before opening.
    {
        sql_db db(database_path(root, empty_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='empty'", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, empty_id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    }
    auto empty = store.open_source_scan(empty_id, "empty", error);
    CHECK(empty && error.empty());
    const auto no_rows = drain(*empty, 16);
    CHECK(no_rows.empty());

    auto bounds = store.open_source_scan(id, "main", error);
    CHECK(bounds && error.empty());
    std::vector<source_metadata> output(1);
    output.front().source_id = "sentinel";
    bool bounds_done = false;
    CHECK(!bounds->next(0, output, bounds_done, error));
    CHECK(output.empty() && !error.empty() && !bounds_done);
    error.clear();
    CHECK(!bounds->next(1, output, bounds_done, error)); // failure invalidates this scan
}

static void test_revocation_and_malformed_metadata_fail_closed() {
    const fs::path root = make_root("revocation");
    temp_root cleanup{root};
    const identity id{"source-scan-revoke-profile", "source-scan-revoke-chat", "main", false};
    archive store(root, 16 * 1024 * 1024, 0);
    const auto captured = store.capture_messages(id, json::array({{{"role", "user"}, {"content", "revocation target"}}}));
    CHECK(captured.enabled && captured.error.empty() && captured.source_ids.size() == 1);
    std::string error;
    auto deletion = store.open_source_scan(id, captured.branch_id, error);
    CHECK(deletion && error.empty());
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, captured.branch_id.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    }
    std::vector<source_metadata> output(1);
    bool done = false;
    CHECK(!deletion->next(8, output, done, error));
    CHECK(output.empty() && !done && error.find("invalidated") != std::string::npos);

    // An in-place lineage update also revokes a cursor, even when the event
    // itself remains present. Use a separate branch so the delete case above
    // cannot affect the fixture's starting links.
    const identity update_id{"source-scan-update-profile", "source-scan-update-chat", "main", false};
    const auto again = store.capture_messages(update_id, json::array({{{"role", "user"}, {"content", "revocation target"}}}));
    CHECK(again.enabled && again.error.empty());
    auto update = store.open_source_scan(update_id, again.branch_id, error);
    CHECK(update && error.empty());
    {
        sql_db db(database_path(root, update_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "UPDATE branch_archive_events SET visible_after_seq=visible_after_seq+1 WHERE conversation_id=?1 AND branch_id=?2", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, update_id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, again.branch_id.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    }
    error.clear();
    CHECK(!update->next(8, output, done, error));
    CHECK(output.empty() && !error.empty());

    // SQLite's dynamic typing lets the fixture inject malformed metadata that
    // normal archive writers never emit; the metadata scan must reject it.
    const identity malformed_id{"source-scan-malformed-profile", "source-scan-malformed-chat", "main", false};
    const auto malformed = store.capture_messages(malformed_id, json::array({{{"role", "user"}, {"content", "malformed target"}}}));
    CHECK(malformed.enabled && malformed.error.empty());
    {
        sql_db db(database_path(root, malformed_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "UPDATE events SET role=?1 WHERE source_id=?2", -1, &stmt, nullptr) == SQLITE_OK);
        const unsigned char invalid_role[] = {0x80, 0x81};
        sqlite3_bind_blob(stmt, 1, invalid_role, sizeof(invalid_role), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, malformed.source_ids.front().c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    }
    auto scan = store.open_source_scan(malformed_id, malformed.branch_id, error);
    CHECK(scan && error.empty());
    output.assign(1, source_metadata{});
    output.front().source_id = "sentinel";
    error.clear();
    CHECK(!scan->next(8, output, done, error));
    CHECK(output.empty() && !error.empty() && !done);
}

static void test_rowid_replacement_and_global_frontier_revocation() {
    const fs::path root = make_root("rowid-frontier");
    temp_root cleanup{root};
    const identity id{"source-scan-rowid-profile", "source-scan-rowid-chat", "main", false};
    archive store(root, 32 * 1024 * 1024, 0);
    std::string a_source, b_source, c_source, error;
    CHECK(store.append_auxiliary_event(id, "branch-a", "runtime", "note", "ready", "rowid-a",
            json{{"text", "branch a"}}, a_source, error));
    CHECK(store.append_auxiliary_event(id, "branch-b", "runtime", "note", "ready", "rowid-b",
            json{{"text", "branch b"}}, b_source, error));
    CHECK(store.append_auxiliary_event(id, "branch-c", "runtime", "note", "ready", "rowid-c",
            json{{"text", "branch c"}}, c_source, error));

    int64_t original_rowid = -1;
    int64_t original_visibility = -1;
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "SELECT rowid,visible_after_seq FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='branch-a' AND source_id=?2", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 2, a_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_ROW);
        original_rowid = sqlite3_column_int64(q, 0);
        original_visibility = sqlite3_column_int64(q, 1);
        sqlite3_finalize(q);
    }
    auto same_key_scan = store.open_source_scan(id, "branch-a", error);
    CHECK(same_key_scan && error.empty());
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "INSERT OR REPLACE INTO branch_archive_events(conversation_id,branch_id,source_id,visible_after_seq) VALUES(?1,'branch-a',?2,?3)", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 2, a_source.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(q, 3, original_visibility);
        CHECK(sqlite3_step(q) == SQLITE_DONE);
        sqlite3_finalize(q);
        CHECK(sqlite3_prepare_v2(db.db, "SELECT rowid FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='branch-a' AND source_id=?2", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 2, a_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == original_rowid);
        sqlite3_finalize(q);
    }
    std::vector<source_metadata> rows;
    bool done = false;
    CHECK(same_key_scan->next(8, rows, done, error));
    CHECK(error.empty() && done && rows.size() == 1 && rows.front().source_id == a_source);
    CHECK(same_key_scan->next(8, rows, done, error)); // identical REPLACE did not revoke it
    CHECK(error.empty() && done && rows.empty());

    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "INSERT OR REPLACE INTO branch_archive_events(conversation_id,branch_id,source_id,visible_after_seq) VALUES(?1,'branch-a',?2,?3)", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 2, a_source.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(q, 3, original_visibility + 1);
        const int rc = sqlite3_step(q);
        CHECK((rc & 0xff) == SQLITE_CONSTRAINT);
        sqlite3_finalize(q);
    }
    CHECK(same_key_scan->next(8, rows, done, error)); // rejected conflicting key left links unchanged
    CHECK(error.empty() && done && rows.empty());

    // Delete a link on branch B to create a known free rowid, then open a
    // cursor on branch C. Reinserting that old rowid on B must revoke C too.
    int64_t reusable_rowid = -1;
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "SELECT rowid,visible_after_seq FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='branch-b' AND source_id=?2", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 2, b_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_ROW);
        reusable_rowid = sqlite3_column_int64(q, 0);
        const int64_t visibility = sqlite3_column_int64(q, 1);
        sqlite3_finalize(q);
        CHECK(reusable_rowid > 0);
        CHECK(sqlite3_prepare_v2(db.db, "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='branch-b' AND source_id=?2", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 2, b_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_DONE && sqlite3_changes(db.db) == 1);
        sqlite3_finalize(q);
        (void) visibility;
    }
    auto cross_branch_scan = store.open_source_scan(id, "branch-c", error);
    CHECK(cross_branch_scan && error.empty());
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "INSERT INTO branch_archive_events(rowid,conversation_id,branch_id,source_id,visible_after_seq) VALUES(?1,?2,'branch-b',?3,0)", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_int64(q, 1, reusable_rowid);
        sqlite3_bind_text(q, 2, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q, 3, b_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_DONE);
        sqlite3_finalize(q);
    }
    error.clear();
    CHECK(!cross_branch_scan->next(8, rows, done, error));
    CHECK(rows.empty() && !error.empty());
    CHECK(!a_source.empty() && !c_source.empty());

    const identity malformed_frontier_id{"source-scan-frontier-profile", "source-scan-frontier-chat", "main", false};
    std::string frontier_source;
    CHECK(store.append_auxiliary_event(malformed_frontier_id, "main", "runtime", "note", "ready", "frontier-seed",
            json{{"text", "frontier seed"}}, frontier_source, error));
    {
        sql_db db(database_path(root, malformed_frontier_id));
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "UPDATE branch_archive_rowid_frontier SET max_rowid=?1 WHERE singleton=1", -1, &q, nullptr) == SQLITE_OK);
        const unsigned char invalid_frontier[] = {0x01, 0x02};
        sqlite3_bind_blob(q, 1, invalid_frontier, sizeof(invalid_frontier), SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_DONE);
        sqlite3_finalize(q);
    }
    error.clear();
    auto malformed_frontier = store.open_source_scan(malformed_frontier_id, "main", error);
    CHECK(!malformed_frontier && !error.empty());

    const identity missing_frontier_id{"source-scan-frontier-missing-profile", "source-scan-frontier-missing-chat", "main", false};
    CHECK(store.append_auxiliary_event(missing_frontier_id, "main", "runtime", "note", "ready", "frontier-seed",
            json{{"text", "frontier seed"}}, frontier_source, error));
    {
        sql_db db(database_path(root, missing_frontier_id));
        db.exec("DELETE FROM branch_archive_rowid_frontier WHERE singleton=1");
    }
    error.clear();
    auto missing_frontier = store.open_source_scan(missing_frontier_id, "main", error);
    CHECK(!missing_frontier && !error.empty());
}

static std::string synthetic_source_id(uint64_t i) {
    char value[80];
    std::snprintf(value, sizeof(value), "evt-%064llx", static_cast<unsigned long long>(i));
    return value;
}

static void insert_synthetic_links(const fs::path & path, const identity & id,
        const std::string & blob_hash, const std::string & payload_hash,
        uint64_t first, uint64_t count) {
    if (!count) return;
    sql_db db(path);
    db.exec("BEGIN IMMEDIATE");
    sqlite3_stmt * event = nullptr;
    sqlite3_stmt * link = nullptr;
    CHECK(sqlite3_prepare_v2(db.db, "INSERT INTO events(source_id,payload_sha256,blob_sha256,role,kind,status,text,created_ms,payload_schema_version) VALUES(?1,?2,?3,'tool','document_chunk','ready','',0,1)", -1, &event, nullptr) == SQLITE_OK);
    CHECK(sqlite3_prepare_v2(db.db, "INSERT INTO branch_archive_events(conversation_id,branch_id,source_id,visible_after_seq) VALUES(?1,'main',?2,0)", -1, &link, nullptr) == SQLITE_OK);
    for (uint64_t i = first; i < first + count; ++i) {
        const std::string source = synthetic_source_id(i);
        sqlite3_reset(event); sqlite3_clear_bindings(event);
        sqlite3_bind_text(event, 1, source.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(event, 2, payload_hash.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(event, 3, blob_hash.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(event) == SQLITE_DONE);
        sqlite3_reset(link); sqlite3_clear_bindings(link);
        sqlite3_bind_text(link, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(link, 2, source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(link) == SQLITE_DONE);
    }
    sqlite3_finalize(event);
    sqlite3_finalize(link);
    db.exec("COMMIT");
}

static void benchmark_full_scan(archive & store, const identity & id, size_t expected,
        std::vector<uint64_t> & samples_us) {
    samples_us.clear();
    samples_us.reserve(7);
    for (int rep = 0; rep < 7; ++rep) {
        std::string error;
        auto scan = store.open_source_scan(id, "main", error);
        CHECK(scan && error.empty());
        const auto start = std::chrono::steady_clock::now();
        bool done = false;
        size_t visited = 0;
        bool found_synthetic_tool = false;
        std::string previous;
        while (!done) {
            std::vector<source_metadata> page;
            CHECK(scan->next(2048, page, done, error));
            CHECK(error.empty() && page.size() <= 2048);
            for (const auto & row : page) {
                CHECK(previous.empty() || previous < row.source_id);
                CHECK(row.payload_sha256.size() == 64 && row.raw_bytes > 0);
                found_synthetic_tool |= row.role == "tool" && row.kind == "document_chunk" && row.status == "ready";
                previous = row.source_id;
                ++visited;
            }
        }
        const auto stop = std::chrono::steady_clock::now();
        CHECK(visited == expected && found_synthetic_tool);
        samples_us.push_back(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count()));
    }
}

static void print_samples(const char * label, size_t count, const std::vector<uint64_t> & samples_us) {
    std::fprintf(stderr, "source_scan_page_visit corpus=%s rows=%zu page=2048 samples_us=", label, count);
    for (size_t i = 0; i < samples_us.size(); ++i) std::fprintf(stderr, "%s%llu", i ? "," : "", static_cast<unsigned long long>(samples_us[i]));
    std::fputc('\n', stderr);
}

static void test_large_keyset_scan_and_seven_samples() {
    const fs::path root = make_root("large");
    temp_root cleanup{root};
    const identity id{"source-scan-large-profile", "source-scan-large-chat", "main", false};
    archive store(root, 256 * 1024 * 1024, 0);
    const auto base = store.capture_messages(id, json::array({{{"role", "user"}, {"content", "large scan seed"}}}));
    CHECK(base.enabled && base.error.empty() && base.source_ids.size() == 1);
    const fs::path db_path = database_path(root, id);
    std::string blob_hash, payload_hash;
    {
        sql_db db(db_path);
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "SELECT blob_sha256,payload_sha256 FROM events WHERE source_id=?1", -1, &q, nullptr) == SQLITE_OK);
        sqlite3_bind_text(q, 1, base.source_ids.front().c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q) == SQLITE_ROW);
        blob_hash = reinterpret_cast<const char *>(sqlite3_column_text(q, 0));
        payload_hash = reinterpret_cast<const char *>(sqlite3_column_text(q, 1));
        sqlite3_finalize(q);
    }

    std::vector<uint64_t> samples_us;
    insert_synthetic_links(db_path, id, blob_hash, payload_hash, 1, 128);
    benchmark_full_scan(store, id, 129, samples_us);
    print_samples("small", 129, samples_us);
    insert_synthetic_links(db_path, id, blob_hash, payload_hash, 129, 3968);
    benchmark_full_scan(store, id, 4097, samples_us);
    print_samples("medium", 4097, samples_us);
    insert_synthetic_links(db_path, id, blob_hash, payload_hash, 4097, 61444);
    benchmark_full_scan(store, id, 65541, samples_us);
    print_samples("large", 65541, samples_us);

    // The public API caps pages at 4096 and does not accept an ID array.
    std::string error;
    auto max_page = store.open_source_scan(id, "main", error);
    CHECK(max_page && error.empty());
    std::vector<source_metadata> page;
    bool done = false;
    CHECK(max_page->next(4096, page, done, error));
    CHECK(error.empty() && page.size() == 4096 && !done);
    auto too_large = store.open_source_scan(id, "main", error);
    CHECK(too_large && error.empty());
    CHECK(!too_large->next(4097, page, done, error));
    CHECK(page.empty() && !error.empty());
}

int main() {
    if (fs::absolute(fs::current_path()).root_name() != L"D:") return 77;
    try {
        test_metadata_compaction_fork_reopen_and_scope();
        test_empty_append_cutoff_and_page_bounds();
        test_revocation_and_malformed_metadata_fail_closed();
        test_rowid_replacement_and_global_frontier_revocation();
        test_large_keyset_scan_and_seven_samples();
        std::printf("archive source scan checks passed: %u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive source scan fixture failed after %u checks: %s\n", checks, e.what());
        return 1;
    }
}
