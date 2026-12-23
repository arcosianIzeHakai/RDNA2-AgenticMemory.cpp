#include "../../tools/server/server-memory-archive.h"
#include "hash/hash.h"
#include "miniz.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace server_memory_archive;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("archive source stream check failed"); } } while (0)

struct temp_root {
    fs::path path;
    ~temp_root() { std::fprintf(stderr, "archive source-stream fixture retained at %s\n", path.string().c_str()); }
};

static fs::path make_root(const char * label) {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-source-stream") /
            (std::string(label) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

struct sql_db {
    sqlite3 * db = nullptr;
    explicit sql_db(const fs::path & path) {
        const auto u8 = path.u8string();
        if (sqlite3_open_v2(u8.c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK)
            throw std::runtime_error("could not open archive source-stream fixture database");
        sqlite3_busy_timeout(db, 5000);
    }
    ~sql_db() { if (db) sqlite3_close(db); }
    void exec(const char * sql) {
        char * message = nullptr;
        const int rc = sqlite3_exec(db, sql, nullptr, nullptr, &message);
        if (rc != SQLITE_OK) {
            const std::string detail = message ? message : sqlite3_errmsg(db);
            sqlite3_free(message);
            throw std::runtime_error("archive source-stream fixture SQL failed: " + detail);
        }
    }
};

static fs::path database_path(const fs::path & root, const identity & id) {
    return root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size()) / "archive.sqlite";
}

static std::vector<source_metadata> scan_rows(archive & store, const identity & id, const char * branch = nullptr) {
    std::string error;
    auto scan = store.open_source_scan(id, branch ? branch : id.branch_id, error);
    CHECK(scan && error.empty());
    std::vector<source_metadata> all;
    bool done = false;
    while (!done) {
        std::vector<source_metadata> page;
        CHECK(scan->next(3, page, done, error));
        CHECK(error.empty());
        all.insert(all.end(), page.begin(), page.end());
    }
    return all;
}

static source_metadata find_source(const std::vector<source_metadata> & rows, const std::string & id) {
    const auto it = std::find_if(rows.begin(), rows.end(), [&](const source_metadata & row) { return row.source_id == id; });
    CHECK(it != rows.end());
    return *it;
}

struct private_sink {
    std::string all;
    std::string content;
    size_t calls = 0;
    size_t max_chunk = 0;
    int commits = 0;
    int aborts = 0;
    bool reject_stage = false;
    bool throw_stage = false;
    bool reject_commit = false;
    bool throw_commit = false;
    std::function<void()> on_stage;
    std::function<void()> on_commit;
    source_metadata committed;
    bool has_content = false;

    source_text_sink api() {
        return {
            [&](std::string_view bytes, bool in_content) {
                ++calls;
                max_chunk = std::max(max_chunk, bytes.size());
                if (on_stage) on_stage();
                if (throw_stage) throw std::runtime_error("fixture stage exception");
                if (reject_stage) return false;
                all.append(bytes.data(), bytes.size());
                if (in_content) content.append(bytes.data(), bytes.size());
                return true;
            },
            [&](const source_metadata & metadata, bool has_root_content) {
                if (on_commit) on_commit();
                if (throw_commit) throw std::runtime_error("fixture commit exception");
                if (reject_commit) return false;
                ++commits;
                committed = metadata;
                has_content = has_root_content;
                return true;
            },
            [&] { ++aborts; all.clear(); content.clear(); }
        };
    }
};

static bool visit(archive & store, source_scan & scan, const source_metadata & row,
        private_sink & sink, std::string & error, archive_cancel_fn cancelled = {}) {
    return store.visit_source_text_staged(scan, row, sink.api(), cancelled, error);
}

static void test_verified_stream_and_bounded_chunks() {
    const fs::path root = make_root("verified");
    temp_root keep{root};
    archive store(root, 64 * 1024 * 1024, 0);
    const identity id{"source-stream-profile", "source-stream-chat", "main", false};
    std::string source, error;
    std::string long_text;
    long_text.reserve(180000);
    for (size_t i = 0; i < 180000; ++i) long_text.push_back(static_cast<char>('a' + (i * 17 + i / 11) % 26));
    const json payload = {{"role", "user"}, {"content", json::array({
        json{{"type", "text"}, {"text", "prefix " + long_text}},
        json{{"type", "image_url"}, {"image_url", "data:image/png;base64,SECRET"}},
        json{{"type", "text"}, {"text", " suffix"}},
    })}, {"metadata", json{{"note", "outside content"}}}};
    CHECK(store.append_auxiliary_event(id, "main", "user", "message", "success", "large-source", payload, source, error));
    CHECK(error.empty());
    auto scan = store.open_source_scan(id, "main", error);
    CHECK(scan && error.empty());
    const std::string snapshot = scan->snapshot_identity();
    CHECK(!snapshot.empty());
    std::vector<source_metadata> page;
    bool done = false;
    CHECK(scan->next(8, page, done, error) && done && page.size() == 1);
    const source_metadata row = page.front();
    private_sink sink;
    CHECK(visit(store, *scan, row, sink, error));
    CHECK(error.empty() && sink.commits == 1 && sink.aborts == 0);
    CHECK(sink.committed.source_id == row.source_id && sink.committed.payload_sha256 == row.payload_sha256);
    CHECK(sink.has_content);
    CHECK(sink.all == extract_text(payload, 256u * 1024u * 1024u));
    CHECK(sink.content == extract_text(payload.at("content"), 256u * 1024u * 1024u));
    CHECK(sink.calls > 20 && sink.max_chunk <= 4096);
}

static void test_expected_metadata_scope_and_cutoff() {
    const fs::path root = make_root("metadata");
    temp_root keep{root};
    archive store(root, 32 * 1024 * 1024, 0);
    const identity id{"source-stream-meta", "source-stream-meta-chat", "main", false};
    std::string first, second, late, error;
    CHECK(store.append_auxiliary_event(id, "main", "assistant", "assistant_output", "completed", "first",
            json{{"content", "first archived answer"}}, first, error));
    CHECK(store.append_auxiliary_event(id, "main", "tool", "message", "success", "second",
            json{{"content", "second archived source"}}, second, error));
    auto scan = store.open_source_scan(id, "main", error);
    CHECK(scan && error.empty());
    const auto snapshot = scan->snapshot_identity();
    CHECK(store.append_auxiliary_event(id, "main", "tool", "message", "success", "late",
            json{{"content", "after cutoff"}}, late, error));
    CHECK(scan->snapshot_identity() == snapshot);
    std::vector<source_metadata> rows;
    bool done = false;
    CHECK(scan->next(1, rows, done, error) && !done && rows.size() == 1);
    CHECK(scan->snapshot_identity() == snapshot);
    std::vector<source_metadata> next_page;
    CHECK(scan->next(1, next_page, done, error) && done && next_page.size() == 1);
    rows.insert(rows.end(), next_page.begin(), next_page.end());
    CHECK(scan->snapshot_identity() == snapshot);
    CHECK(rows.size() == 2);
    auto fresh = store.open_source_scan(id, "main", error);
    CHECK(fresh && fresh->snapshot_identity() != snapshot);
    const auto fresh_rows = scan_rows(store, id);
    CHECK(fresh_rows.size() == 3);

    const source_metadata original = find_source(rows, first);
    for (int field = 0; field < 5; ++field) {
        auto invalid_scan = store.open_source_scan(id, "main", error);
        CHECK(invalid_scan);
        source_metadata forged = original;
        switch (field) {
            case 0: forged.payload_sha256[0] = forged.payload_sha256[0] == '0' ? '1' : '0'; break;
            case 1: forged.role = "tool"; break;
            case 2: forged.kind = "different_kind"; break;
            case 3: forged.status = "failure"; break;
            case 4: ++forged.raw_bytes; break;
        }
        private_sink rejected;
        error.clear();
        CHECK(!visit(store, *invalid_scan, forged, rejected, error));
        CHECK(!error.empty() && rejected.commits == 0 && rejected.aborts == 1 && rejected.all.empty());
        CHECK(invalid_scan->snapshot_identity().empty());
    }

    const identity other_chat{id.profile_id, "different-chat", "main", false};
    std::string foreign;
    CHECK(store.append_auxiliary_event(other_chat, "main", "user", "message", "success", "foreign",
            json{{"content", "foreign source"}}, foreign, error));
    auto scope_scan = store.open_source_scan(id, "main", error);
    CHECK(scope_scan);
    const auto foreign_row = find_source(scan_rows(store, other_chat), foreign);
    private_sink cross_scope;
    error.clear();
    CHECK(!visit(store, *scope_scan, foreign_row, cross_scope, error));
    CHECK(!error.empty() && cross_scope.aborts == 1 && cross_scope.commits == 0);

    auto branch_scan = store.open_source_scan(id, "main", error);
    CHECK(branch_scan);
    CHECK(store.append_auxiliary_event(id, "other-branch", "runtime", "note", "ready", "branch-source",
            json{{"content", "wrong branch"}}, foreign, error));
    const auto other_branch = find_source(scan_rows(store, id, "other-branch"), foreign);
    private_sink wrong_branch;
    error.clear();
    CHECK(!visit(store, *branch_scan, other_branch, wrong_branch, error));
    CHECK(!error.empty() && wrong_branch.aborts == 1);

    auto branch_identity = store.open_source_scan(id, "other-branch", error);
    CHECK(branch_identity && branch_identity->snapshot_identity() != fresh->snapshot_identity());
}

static void test_callback_failures_and_cancellation() {
    const fs::path root = make_root("callbacks");
    temp_root keep{root};
    archive store(root, 32 * 1024 * 1024, 0);
    const identity id{"source-stream-callback", "source-stream-callback-chat", "main", false};
    std::string source, error;
    const std::string big(90000, 'z');
    CHECK(store.append_auxiliary_event(id, "main", "user", "message", "success", "callback-source",
            json{{"content", big}}, source, error));
    const auto row = find_source(scan_rows(store, id), source);

    for (int mode = 0; mode < 4; ++mode) {
        auto scan = store.open_source_scan(id, "main", error);
        CHECK(scan);
        private_sink sink;
        sink.reject_stage = mode == 0;
        sink.throw_stage = mode == 1;
        sink.reject_commit = mode == 2;
        sink.throw_commit = mode == 3;
        error.clear();
        CHECK(!visit(store, *scan, row, sink, error));
        CHECK(!error.empty() && sink.aborts == 1 && sink.commits == 0);
        CHECK(sink.all.empty() && sink.content.empty());
    }

    {
        auto scan = store.open_source_scan(id, "main", error);
        CHECK(scan);
        private_sink sink;
        error.clear();
        CHECK(!visit(store, *scan, row, sink, error, [] { return true; }));
        CHECK(error.find("cancelled") != std::string::npos && sink.calls == 0 && sink.aborts == 1);
    }
    {
        auto scan = store.open_source_scan(id, "main", error);
        CHECK(scan);
        private_sink sink;
        // A cancellation signal is sampled between input chunks. Let a few
        // chunks stage, then request cancellation without throwing.
        size_t checks_seen = 0;
        error.clear();
        CHECK(!visit(store, *scan, row, sink, error, [&] { return ++checks_seen > 4; }));
        CHECK(error.find("cancelled") != std::string::npos && sink.aborts == 1 && sink.commits == 0);
        CHECK(sink.all.empty());
    }
    {
        auto scan = store.open_source_scan(id, "main", error);
        CHECK(scan);
        private_sink sink;
        bool cancel = false;
        sink.on_commit = [&] { cancel = true; };
        error.clear();
        CHECK(!visit(store, *scan, row, sink, error, [&] { return cancel; }));
        CHECK(error.find("cancelled") != std::string::npos && sink.commits == 1 && sink.aborts == 1);
        CHECK(sink.all.empty());
    }
}

static void test_revocation_and_mutation_abort() {
    const fs::path root = make_root("revocation");
    temp_root keep{root};
    archive store(root, 32 * 1024 * 1024, 0);
    const identity id{"source-stream-revoke", "source-stream-revoke-chat", "main", false};
    std::string source, error;
    CHECK(store.append_auxiliary_event(id, "main", "assistant", "assistant_output", "completed", "revoke-source",
            json{{"content", std::string(50000, 'r')}}, source, error));
    const auto row = find_source(scan_rows(store, id), source);
    const auto db_path = database_path(root, id);

    auto revoke_during_stage = [&] {
        sql_db db(db_path);
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db,
                "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='main' AND source_id=?2",
                -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    };
    {
        auto scan = store.open_source_scan(id, "main", error);
        CHECK(scan);
        private_sink sink;
        bool revoked = false;
        sink.on_stage = [&] { if (!revoked) { revoked = true; revoke_during_stage(); } };
        error.clear();
        CHECK(!visit(store, *scan, row, sink, error));
        CHECK(!error.empty() && sink.aborts == 1 && sink.commits == 0 && sink.all.empty());
        CHECK(scan->snapshot_identity().empty());
    }

    // Metadata-only mutation is detected even without relying on the branch
    // revocation trigger and is rolled back from private staging.
    const identity meta_id{id.profile_id, "metadata-mutation-chat", "main", false};
    std::string meta_source;
    CHECK(store.append_auxiliary_event(meta_id, "main", "assistant", "assistant_output", "completed", "meta-source",
            json{{"content", std::string(30000, 'm')}}, meta_source, error));
    const auto meta_row = find_source(scan_rows(store, meta_id), meta_source);
    auto meta_scan = store.open_source_scan(meta_id, "main", error);
    CHECK(meta_scan);
    private_sink mutated;
    mutated.on_stage = [&] {
        if (mutated.calls != 1) return;
        sql_db db(database_path(root, meta_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "UPDATE events SET role='changed' WHERE source_id=?1", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, meta_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    };
    error.clear();
    CHECK(!visit(store, *meta_scan, meta_row, mutated, error));
    CHECK(!error.empty() && mutated.aborts == 1 && mutated.commits == 0 && mutated.all.empty());

    const identity commit_id{id.profile_id, "commit-revocation-chat", "main", false};
    std::string commit_source;
    CHECK(store.append_auxiliary_event(commit_id, "main", "assistant", "assistant_output", "completed", "commit-source",
            json{{"content", std::string(24000, 'c')}}, commit_source, error));
    const auto commit_row = find_source(scan_rows(store, commit_id), commit_source);
    auto commit_scan = store.open_source_scan(commit_id, "main", error);
    CHECK(commit_scan);
    private_sink commit_revoked;
    commit_revoked.on_commit = [&] {
        sql_db db(database_path(root, commit_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db,
                "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='main' AND source_id=?2",
                -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, commit_id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, commit_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    };
    error.clear();
    CHECK(!visit(store, *commit_scan, commit_row, commit_revoked, error));
    CHECK(!error.empty() && commit_revoked.commits == 1 && commit_revoked.aborts == 1 && commit_revoked.all.empty());

    const identity commit_meta_id{id.profile_id, "commit-metadata-chat", "main", false};
    std::string commit_meta_source;
    CHECK(store.append_auxiliary_event(commit_meta_id, "main", "assistant", "assistant_output", "completed", "commit-meta-source",
            json{{"content", std::string(24000, 'd')}}, commit_meta_source, error));
    const auto commit_meta_row = find_source(scan_rows(store, commit_meta_id), commit_meta_source);
    auto commit_meta_scan = store.open_source_scan(commit_meta_id, "main", error);
    CHECK(commit_meta_scan);
    private_sink commit_meta;
    commit_meta.on_commit = [&] {
        sql_db db(database_path(root, commit_meta_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "UPDATE events SET status='partial' WHERE source_id=?1", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, commit_meta_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    };
    error.clear();
    CHECK(!visit(store, *commit_meta_scan, commit_meta_row, commit_meta, error));
    CHECK(!error.empty() && commit_meta.commits == 1 && commit_meta.aborts == 1 && commit_meta.all.empty());
}

static void test_blob_corruption_and_invalid_json() {
    const fs::path root = make_root("integrity");
    temp_root keep{root};
    archive store(root, 32 * 1024 * 1024, 0);
    const identity id{"source-stream-integrity", "source-stream-integrity-chat", "main", false};
    std::string source, error;
    CHECK(store.append_auxiliary_event(id, "main", "user", "message", "success", "corrupt-source",
            json{{"content", "payload to corrupt"}}, source, error));
    const auto row = find_source(scan_rows(store, id), source);
    fs::path blob_path;
    {
        sql_db db(database_path(root, id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db,
                "SELECT relative_path FROM blobs WHERE sha256=?1", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, row.payload_sha256.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_ROW);
        const auto * path = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));
        CHECK(path != nullptr);
        blob_path = root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size()) / fs::u8path(path);
        sqlite3_finalize(stmt);
    }
    {
        std::fstream file(blob_path, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(file.good());
        char byte = 0;
        file.read(&byte, 1);
        CHECK(file.gcount() == 1);
        byte ^= 0x5a;
        file.seekp(0);
        file.write(&byte, 1);
        CHECK(file.good());
    }
    auto corrupt_scan = store.open_source_scan(id, "main", error);
    CHECK(corrupt_scan);
    private_sink corrupt;
    error.clear();
    CHECK(!visit(store, *corrupt_scan, row, corrupt, error));
    CHECK(!error.empty() && corrupt.aborts == 1 && corrupt.commits == 0 && corrupt.all.empty());

    // Install a syntactically invalid JSON payload as a correctly compressed,
    // correctly hashed format-0 fixture. This isolates the complete-JSON gate
    // from the outer blob-integrity gate.
    const identity bad_json_id{id.profile_id, "invalid-json-chat", "main", false};
    std::string bad_json_source;
    CHECK(store.append_auxiliary_event(bad_json_id, "main", "user", "message", "success", "seed",
            json{{"content", "replace me"}}, bad_json_source, error));
    const auto original = find_source(scan_rows(store, bad_json_id), bad_json_source);
    const std::string invalid_raw = "{\"content\":\"unterminated\"";
    const std::string invalid_hash = hash_sha256_hex(invalid_raw.data(), invalid_raw.size());
    std::vector<unsigned char> compressed(static_cast<size_t>(mz_compressBound(static_cast<mz_ulong>(invalid_raw.size()))));
    mz_ulong compressed_size = static_cast<mz_ulong>(compressed.size());
    CHECK(mz_compress2(compressed.data(), &compressed_size,
            reinterpret_cast<const unsigned char *>(invalid_raw.data()), static_cast<mz_ulong>(invalid_raw.size()), MZ_BEST_SPEED) == MZ_OK);
    compressed.resize(static_cast<size_t>(compressed_size));
    const fs::path profile = root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
    const fs::path invalid_path = profile / "blobs" / invalid_hash.substr(0, 2) / (invalid_hash + ".deflate");
    fs::create_directories(invalid_path.parent_path());
    { std::ofstream file(invalid_path, std::ios::binary); file.write(reinterpret_cast<const char *>(compressed.data()), static_cast<std::streamsize>(compressed.size())); }
    {
        sql_db db(database_path(root, bad_json_id));
        sqlite3_stmt * stmt = nullptr;
        CHECK(sqlite3_prepare_v2(db.db, "INSERT INTO blobs(sha256,relative_path,raw_bytes,compressed_bytes,storage_format,storage_metadata) VALUES(?1,?2,?3,?4,0,'')", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, invalid_hash.c_str(), -1, SQLITE_TRANSIENT);
        const std::string relative = (fs::path("blobs") / invalid_hash.substr(0, 2) / (invalid_hash + ".deflate")).generic_string();
        sqlite3_bind_text(stmt, 2, relative.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(invalid_raw.size()));
        sqlite3_bind_int64(stmt, 4, static_cast<sqlite3_int64>(compressed.size()));
        CHECK(sqlite3_step(stmt) == SQLITE_DONE && sqlite3_changes(db.db) == 1);
        sqlite3_finalize(stmt);
        CHECK(sqlite3_prepare_v2(db.db, "UPDATE events SET payload_sha256=?1,blob_sha256=?1 WHERE source_id=?2", -1, &stmt, nullptr) == SQLITE_OK);
        sqlite3_bind_text(stmt, 1, invalid_hash.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, bad_json_source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE && sqlite3_changes(db.db) == 1);
        sqlite3_finalize(stmt);
    }
    const auto invalid_row = find_source(scan_rows(store, bad_json_id), bad_json_source);
    auto invalid_scan = store.open_source_scan(bad_json_id, "main", error);
    CHECK(invalid_scan);
    private_sink invalid_json;
    error.clear();
    CHECK(!visit(store, *invalid_scan, invalid_row, invalid_json, error));
    CHECK(!error.empty() && invalid_json.aborts == 1 && invalid_json.commits == 0 && invalid_json.all.empty());
}

int main() {
    try {
        test_verified_stream_and_bounded_chunks();
        test_expected_metadata_scope_and_cutoff();
        test_callback_failures_and_cancellation();
        test_revocation_and_mutation_abort();
        test_blob_corruption_and_invalid_json();
        std::fprintf(stderr, "archive source stream checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive source stream failed: %s\n", e.what());
        return 1;
    }
}
