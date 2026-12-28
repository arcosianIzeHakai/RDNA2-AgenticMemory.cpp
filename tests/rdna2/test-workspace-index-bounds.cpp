// Model-free regression tests for WorkspaceIndexer bounded open() and maintenance().
#include "server-workspace-index.h"
#include "sqlite3.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

int main() {
    const fs::path root = fs::temp_directory_path() /
            ("ws-index-bounds-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{root};

    fs::create_directories(root);
    const fs::path db_path = root / "index.sqlite";

    // 1. Open, verify maintenance("stats"), create legacy duplicate index, prune, checkpoint, vacuum.
    {
        server_workspace_index::WorkspaceIndexer idx;
        std::string err;
        check(idx.open(root.string(), db_path.string(), &err, 5000), "initial open");

        // Inject a legacy duplicate index and rows to test prune/checkpoint/vacuum.
        sqlite3 * raw = nullptr;
        check(sqlite3_open(db_path.string().c_str(), &raw) == SQLITE_OK, "raw sqlite open");
        check(sqlite3_exec(raw, "CREATE INDEX IF NOT EXISTS idx_chunk_trigrams_tri ON chunk_trigrams(trigram);",
                nullptr, nullptr, nullptr) == SQLITE_OK, "create dup index");
        for (int i = 0; i < 20; ++i) {
            std::string sql = "INSERT OR REPLACE INTO coverage_log(file_path,status,reason,updated_at) VALUES('f"
                    + std::to_string(i) + "','indexed','ok'," + std::to_string(1000 + i) + ");";
            check(sqlite3_exec(raw, sql.c_str(), nullptr, nullptr, nullptr) == SQLITE_OK, "insert coverage");
        }
        sqlite3_close(raw);

        const auto st = idx.maintenance("stats");
        check(st.value("ok", false), "stats ok");
        check(st["stats"]["duplicate_trigram_index"].get<bool>(), "detects duplicate trigram index");
        check(st["stats"]["tables"]["coverage_log"].get<int64_t>() == 20, "coverage count 20");
        check(st["stats"].contains("page_size") && st["stats"].contains("page_count") &&
              st["stats"].contains("freelist_count"), "page stats present");

        // 9.15 - an injected mid-transaction failure (trigger abort on the
        // prune DELETE) must roll back: ok=false, the duplicate index and
        // all 20 coverage rows survive, and no durable prune is claimed.
        {
            sqlite3 * raw2 = nullptr;
            check(sqlite3_open(db_path.string().c_str(), &raw2) == SQLITE_OK, "raw sqlite reopen for trigger");
            check(sqlite3_exec(raw2,
                    "CREATE TRIGGER fail_prune BEFORE DELETE ON coverage_log "
                    "BEGIN SELECT RAISE(ABORT, 'injected prune failure'); END;",
                    nullptr, nullptr, nullptr) == SQLITE_OK, "create failing trigger");
            sqlite3_close(raw2);
            const auto failed_pr = idx.maintenance("prune", {{"max_coverage_log", 5}});
            check(!failed_pr.value("ok", true), "failed prune does not claim ok");
            check(failed_pr.value("rolled_back", false), "failed prune reports rollback");
            const auto after = idx.maintenance("stats");
            check(after["stats"]["tables"]["coverage_log"].get<int64_t>() == 20,
                    "rollback preserves all coverage rows");
            check(after["stats"]["duplicate_trigram_index"].get<bool>(),
                    "rollback preserves the duplicate index too");
            check(sqlite3_open(db_path.string().c_str(), &raw2) == SQLITE_OK, "raw sqlite reopen to drop trigger");
            check(sqlite3_exec(raw2, "DROP TRIGGER fail_prune;", nullptr, nullptr, nullptr) == SQLITE_OK,
                    "drop failing trigger");
            sqlite3_close(raw2);
        }

        const auto pr = idx.maintenance("prune", {{"max_coverage_log", 5}});
        check(pr.value("ok", false), "prune ok");
        check(pr["deleted"]["dropped_duplicate_trigram_index"].get<bool>(), "dropped dup index");
        check(pr["deleted"]["coverage_log"].get<int64_t>() == 15, "pruned 15 oldest coverage rows");
        check(pr["stats"]["tables"]["coverage_log"].get<int64_t>() == 5, "retained 5 newest coverage rows");

        const auto ck = idx.maintenance("checkpoint");
        check(ck.value("ok", false), "checkpoint ok");
        check(ck.contains("checkpoint"), "checkpoint info present");

        // 9.15 - embedding-space switching is transactional: a committed
        // switch is idempotent, an empty identity is refused.
        check(idx.set_embedding_space_id("space-a"), "embedding space switch commits");
        check(idx.set_embedding_space_id("space-a"), "same embedding space is a no-op success");
        check(!idx.set_embedding_space_id(""), "empty embedding space is refused");

        const auto vac = idx.maintenance("vacuum");
        check(vac.value("ok", false), "vacuum ok");
        check(vac.contains("before") && vac.contains("stats"), "vacuum before/after present");
        idx.close();
    }

    // 2. Bounded open(): hold an EXCLUSIVE lock (including locking_mode=EXCLUSIVE
    //    so even schema/WAL checks block) and confirm open() returns false within
    //    the budget without hanging or deleting the DB.
    {
        sqlite3 * locker = nullptr;
        check(sqlite3_open(db_path.string().c_str(), &locker) == SQLITE_OK, "locker open");
        check(sqlite3_exec(locker, "PRAGMA journal_mode=DELETE;", nullptr, nullptr, nullptr) == SQLITE_OK, "journal delete");
        check(sqlite3_exec(locker, "PRAGMA locking_mode=EXCLUSIVE;", nullptr, nullptr, nullptr) == SQLITE_OK, "locking exclusive");
        check(sqlite3_exec(locker, "BEGIN EXCLUSIVE;", nullptr, nullptr, nullptr) == SQLITE_OK, "begin exclusive");

        server_workspace_index::WorkspaceIndexer idx;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const bool opened = idx.open(root.string(), db_path.string(), &err, 250);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
        std::printf("locked open returned=%d in %lld ms err=%s\n", opened ? 1 : 0, (long long) ms, err.c_str());
        std::fflush(stdout);

        check(!opened, "locked open must fail within budget");
        check(ms < 2000, "locked open must not hang past budget");
        check(fs::exists(db_path) && fs::file_size(db_path) > 0, "DB must remain intact after timeout");
        check(!idx.is_open(), "indexer must remain closed after timeout");

        const auto st = idx.maintenance("stats");
        check(!st.value("ok", true), "maintenance reports closed after timeout");

        sqlite3_exec(locker, "ROLLBACK;", nullptr, nullptr, nullptr);
        sqlite3_close(locker);
    }

    std::puts("PASS: test-workspace-index-bounds");
    return 0;
}
