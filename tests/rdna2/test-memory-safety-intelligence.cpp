#include "../../tools/server/server-memory-intelligence.h"
#include "../../tools/server/server-agent-safety.h"
#include "../../common/subproc.h"

#include "sqlite3.h"
#include "hash/hash.h"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

using namespace server_memory_intel;
using namespace server_agent_safety;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILURE: " + msg);
    }
}

// Synthetic trusted evidence adapter for quiz mechanics, not model recall.
self_quiz_answer quiz_fixture_answer(const self_quiz_request & request, const std::string & answer) {
    self_quiz_answer result;
    result.available = true;
    result.answer = answer;
    result.caveat = request.fact.caveat;
    result.source_id = request.fact.source_id;
    result.evidence = request.fact.object_value + "\n" + request.fact.caveat;
    result.evidence_sha256 = hash_sha256_hex(result.evidence.data(), result.evidence.size());
    result.source_sha256 = result.evidence_sha256;
    result.evidence_verified = true;
    return result;
}

struct temp_dir_guard {
    fs::path dir;
    bool owned = false;
    explicit temp_dir_guard(const std::string & name) {
        const fs::path base = fs::temp_directory_path();
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 16 && !owned; ++attempt) {
            dir = base / (name + "-" + std::to_string(tick) + "-" + std::to_string(attempt));
            std::error_code ec;
            owned = fs::create_directory(dir, ec);
            if (ec && ec != std::errc::file_exists) throw std::runtime_error("failed creating test temp directory: " + ec.message());
        }
        if (!owned) throw std::runtime_error("could not allocate a unique test temp directory");
    }
    ~temp_dir_guard() {
        if (!owned) return;
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void append_hash_field(std::string & out, const std::string & value) {
    out += std::to_string(value.size());
    out += ':';
    out += value;
    out += '|';
}

std::string legacy_fact_hash_v1() {
    std::string data = "fact_v1|";
    append_hash_field(data, "legacy-profile");
    append_hash_field(data, "legacy-conversation");
    append_hash_field(data, "main");
    append_hash_field(data, "fact");
    append_hash_field(data, "user");
    append_hash_field(data, "preferred_gpu");
    append_hash_field(data, "RX 6800 XT");
    char confidence[64];
    std::snprintf(confidence, sizeof(confidence), "%.6f", 0.9);
    append_hash_field(data, confidence);
    append_hash_field(data, "legacy-turn");
    append_hash_field(data, "100"); // valid_from
    append_hash_field(data, "0");   // valid_to
    append_hash_field(data, "0");   // superseded_by
    append_hash_field(data, "0");   // is_trauma
    return hash_sha256_hex(data.data(), data.size());
}

void create_legacy_fact_db(const fs::path & path, bool tamper) {
    sqlite3 * db = nullptr;
    require(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK, "legacy db open failed");
    const char * schema =
        "CREATE TABLE facts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT NOT NULL, conversation_id TEXT NOT NULL, "
        "branch_id TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT NOT NULL, predicate TEXT NOT NULL, "
        "object_value TEXT NOT NULL, confidence REAL NOT NULL, source_id TEXT NOT NULL, valid_from INTEGER NOT NULL, "
        "valid_to INTEGER NOT NULL DEFAULT 0, superseded_by INTEGER NOT NULL DEFAULT 0, is_trauma INTEGER NOT NULL DEFAULT 0, "
        "salience REAL NOT NULL DEFAULT 1.0, access_count INTEGER NOT NULL DEFAULT 0, "
        "last_accessed_at INTEGER NOT NULL DEFAULT 0, active_projection INTEGER NOT NULL DEFAULT 1, sha256 TEXT NOT NULL);";
    char * error = nullptr;
    require(sqlite3_exec(db, schema, nullptr, nullptr, &error) == SQLITE_OK,
            std::string("legacy schema create failed: ") + (error ? error : "unknown"));
    sqlite3_free(error);
    sqlite3_stmt * insert = nullptr;
    const char * sql =
        "INSERT INTO facts(profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
        "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
        "last_accessed_at, active_projection, sha256) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, 0, 1.0, 0, 100, 1, ?11);";
    require(sqlite3_prepare_v2(db, sql, -1, &insert, nullptr) == SQLITE_OK, "legacy fact insert prepare failed");
    const std::vector<std::string> fields = {"legacy-profile", "legacy-conversation", "main", "fact", "user",
            "preferred_gpu", "RX 6800 XT", "legacy-turn"};
    sqlite3_bind_text(insert, 1, fields[0].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(insert, 2, fields[1].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(insert, 3, fields[2].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(insert, 4, fields[3].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(insert, 5, fields[4].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(insert, 6, fields[5].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(insert, 7, fields[6].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_double(insert, 8, 0.9);
    sqlite3_bind_text(insert, 9, fields[7].c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(insert, 10, 100);
    const std::string hash = legacy_fact_hash_v1();
    sqlite3_bind_text(insert, 11, hash.c_str(), -1, SQLITE_TRANSIENT);
    require(sqlite3_step(insert) == SQLITE_DONE, "legacy fact insert failed");
    sqlite3_finalize(insert);
    if (tamper) {
        require(sqlite3_exec(db, "UPDATE facts SET object_value='tampered' WHERE id=1;", nullptr, nullptr, &error) == SQLITE_OK,
                "legacy fact tamper setup failed");
        sqlite3_free(error);
    }
    sqlite3_close(db);
}

void test_legacy_fact_learned_at_migration(const fs::path & tmp) {
    const fs::path valid_db = tmp / "legacy-valid.sqlite";
    create_legacy_fact_db(valid_db, false);
    memory_intelligence_store store;
    std::string error;
    require(store.open(valid_db.string(), &error), "legacy learned_at migration failed: " + error);
    const memory_scope scope{"legacy-profile", "legacy-conversation", "main"};
    const auto at_valid_time = store.archive_get_as_of(scope, 100, "user", 10, &error);
    require(error.empty() && at_valid_time.size() == 1 && at_valid_time[0].learned_at == 100 &&
            at_valid_time[0].valid_from == 100,
            "legacy fact migration did not preserve valid time and backfill learned time");
    require(store.verify_integrity(scope, &error), "migrated legacy fact failed integrity: " + error);
    store.close();
    require(store.open(valid_db.string(), &error), "second open after migration failed: " + error);
    require(store.verify_integrity(scope, &error), "reopened migrated fact failed integrity: " + error);
    store.close();

    const fs::path tampered_db = tmp / "legacy-tampered.sqlite";
    create_legacy_fact_db(tampered_db, true);
    require(!store.open(tampered_db.string(), &error) && error.find("tamper detected") != std::string::npos,
            "learned_at migration accepted tampered legacy fact data");
}

void test_core_memory_and_tail_isolation(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    const std::string db_path = (tmp / "mem1.sqlite").string();
    require(store.open(db_path, &err), "open failed: " + err);

    const memory_scope scope{"profA", "conv1", "main"};
    const memory_scope other_branch{"profA", "conv1", "alt"};

    // Set small cap to test boundary enforcement
    require(store.set_core_memory_limits(scope, 16, 64, &err), "set limits failed: " + err);
    require(store.core_memory_append(scope, "persona", "Senior C++ engineer.", err), "append failed: " + err);
    require(store.core_memory_append(scope, "rules", "Keep prefix frozen.", err), "append2 failed: " + err);
    const auto append_revisions = store.get_core_memory_revisions(scope, &err);
    require(err.empty() && append_revisions.size() == 2,
            "core_memory_append did not record durable revisions: " + err);

    // Exceeding cap must fail cleanly
    std::string cap_err;
    require(!store.core_memory_append(scope, "rules", std::string(100, 'Z'), cap_err),
            "expected core_memory_append to reject over-cap text");
    require(cap_err.find("exceeds") != std::string::npos, "unexpected cap error: " + cap_err);
    require(store.get_core_memory_revisions(scope, &err).size() == 2 && err.empty(),
            "cap-rejected append must not emit a revision");

    // Replace happy path and ambiguous/missing error paths
    require(store.core_memory_replace(scope, "Senior C++ engineer.", "Principal Systems Engineer.", err),
            "replace failed: " + err);
    const auto first_revisions = store.get_core_memory_revisions(scope, &err);
    require(err.empty() && first_revisions.size() == 3,
            "successful replacement did not append durable revision #3: " + err);
    require(first_revisions[2].before_sections.at("persona") == "Senior C++ engineer." &&
            first_revisions[2].after_sections.at("persona") == "Principal Systems Engineer." &&
            first_revisions[2].updated_at > 0,
            "revision did not preserve the exact before/after core-memory text");
    core_memory_revision historical_rev;
    require(store.core_memory_get_as_of(scope, first_revisions[1].revision_id, historical_rev, &err),
            "core_memory_get_as_of failed for historical revision: " + err);
    require(historical_rev.after_sections.at("persona") == "Senior C++ engineer.",
            "core_memory_get_as_of did not preserve prior state before replace");
    core_memory_revision latest_rev;
    require(store.core_memory_get_as_of(scope, 0, latest_rev, &err) &&
            latest_rev.after_sections.at("persona") == "Principal Systems Engineer.",
            "core_memory_get_as_of(0) did not return latest revision");
    const std::string after_replace = store.render_tail_block(scope);
    require(!store.core_memory_replace(scope, "Principal Systems Engineer.", std::string(100, 'X'), err),
            "replace exceeding the byte/token cap should fail");
    require(!err.empty() && store.render_tail_block(scope) == after_replace,
            "failed replacement must leave the prior core-memory state intact");
    err.clear();
    require(store.get_core_memory_revisions(scope, &err).size() == 3 && err.empty(),
            "cap-rejected replacement must not append a revision");
    // Force the second half of the replacement transaction to fail after the
    // current row has been written. SQLite must roll both writes back.
    sqlite3 * fault_db = nullptr;
    require(sqlite3_open(db_path.c_str(), &fault_db) == SQLITE_OK, "could not open revision fault-injection connection");
    char * sql_error = nullptr;
    const int trigger_rc = sqlite3_exec(fault_db,
            "CREATE TRIGGER reject_core_revision BEFORE INSERT ON core_memory_revisions "
            "BEGIN SELECT RAISE(ABORT, 'injected revision failure'); END;",
            nullptr, nullptr, &sql_error);
    const std::string trigger_error = sql_error ? sql_error : "";
    sqlite3_free(sql_error);
    require(trigger_rc == SQLITE_OK, "could not create revision failure trigger: " + trigger_error);
    require(!store.core_memory_replace(scope, "Principal Systems Engineer.", "Staff Systems Engineer.", err),
            "replacement unexpectedly succeeded when revision persistence failed");
    require(store.get_core_memory(scope, &err).sections.at("persona") == "Principal Systems Engineer.",
            "failed revision write did not roll back the core-memory row");
    err.clear();
    require(store.get_core_memory_revisions(scope, &err).size() == 3 && err.empty(),
            "failed revision write left a partial event");
    sql_error = nullptr;
    const int drop_trigger_rc = sqlite3_exec(fault_db, "DROP TRIGGER reject_core_revision;", nullptr, nullptr, &sql_error);
    const std::string drop_error = sql_error ? sql_error : "";
    sqlite3_free(sql_error);
    sqlite3_close(fault_db);
    require(drop_trigger_rc == SQLITE_OK, "could not remove revision failure trigger: " + drop_error);
    require(!store.core_memory_replace(scope, "nonexistent", "x", err), "expected replace not found");
    require(!store.core_memory_replace(scope, "", "x", err), "expected empty old_text rejection");

    // Ambiguous replacement must be rejected without changing either section.
    require(store.set_core_memory_limits(scope, 128, 512, &err), "raising test core-memory cap failed: " + err);
    require(store.core_memory_append(scope, "rules", "DUPLICATE_MARKER", err), "append duplicate marker failed");
    require(store.core_memory_append(scope, "notes", "DUPLICATE_MARKER", err), "append second duplicate marker failed");
    const std::string before_ambiguous = store.render_tail_block(scope);
    require(!store.core_memory_replace(scope, "DUPLICATE_MARKER", "REPLACED_MARKER", err),
            "ambiguous replacement should fail");
    require(err.find("ambiguous") != std::string::npos &&
            store.render_tail_block(scope) == before_ambiguous,
            "ambiguous replacement must be rejected atomically");
    err.clear();
    require(store.get_core_memory_revisions(scope, &err).size() == 5 && err.empty(),
            "ambiguous replacement must not append a revision");

    // Tail-only rendering never contains or mutates frozen prefix
    const std::string frozen_prefix = "FROZEN_SYSTEM_PREFIX_DO_NOT_MUTATE";
    const std::string tail = store.render_tail_block(scope);
    require(tail.find("<core_memory_tail") == 0, "tail block missing opening tag");
    require(tail.find("Principal Systems Engineer.") != std::string::npos, "tail missing replaced text");
    require(tail.find(frozen_prefix) == std::string::npos, "tail leaked frozen prefix");

    // Scope isolation: other_branch must be empty
    require(store.render_tail_block(other_branch).empty(), "branch isolation failed for core memory");
    err.clear();
    require(store.get_core_memory_revisions(other_branch, &err).empty() && err.empty(),
            "core-memory revision history leaked across branch scope");
    require(store.verify_integrity(scope, &err), "integrity check failed: " + err);
    store.close();

    memory_intelligence_store reopened;
    require(reopened.open(db_path, &err), "reopen failed: " + err);
    err.clear();
    const auto persisted_revisions = reopened.get_core_memory_revisions(scope, &err);
    require(err.empty() && persisted_revisions.size() == 5 &&
            persisted_revisions[2].before_sections.at("persona") == "Senior C++ engineer." &&
            persisted_revisions[2].after_sections.at("persona") == "Principal Systems Engineer.",
            "core-memory replacement history did not survive restart: " + err);
    core_memory_revision reopened_historical;
    require(reopened.core_memory_get_as_of(scope, persisted_revisions[0].revision_id, reopened_historical, &err) &&
            reopened_historical.after_sections.at("persona") == "Senior C++ engineer.",
            "reopened core_memory_get_as_of did not preserve initial revision");
    require(reopened.verify_integrity(scope, &err), "reopened revision integrity check failed: " + err);
    reopened.close();
}

void test_mem0_graphiti_and_fork(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem2.sqlite").string(), &err), "open failed: " + err);

    const memory_scope scope{"prof1", "conv2", "main"};

    // Phase-1 extraction helper
    const auto extracted = extract_fact_candidates(
        "Decision: Use SQLite WAL mode.\n"
        "Constraint: Never delete weights.\n"
        "Trauma: OOM on 20GB allocation.\n"
        "GPU is RX 6800 XT\n");
    require(extracted.size() == 4, "expected 4 extracted fact candidates");
    require(extracted[2].is_trauma && extracted[2].kind == fact_kind::trauma, "expected trauma extraction");

    // Upsert facts at t=100, then supersede at t=200
    const int64_t f1 = store.upsert_fact(scope, fact_kind::fact, "user", "preferred_gpu", "RX 6700 XT", 0.9, "turn1", 100, false, &err);
    require(f1 > 0, "upsert f1 failed: " + err);

    const int64_t f1_duplicate = store.upsert_fact(
            scope, fact_kind::fact, "user", "preferred_gpu", "RX 6700 XT", 0.95, "turn1-repeat", 110, false, &err);
    require(f1_duplicate == f1, "duplicate fact should resolve to the existing active row: " + err);
    const auto duplicate_history = store.get_fact_history(scope, "user", "preferred_gpu", &err);
    require(duplicate_history.size() == 1 && duplicate_history[0].valid_from == 100 &&
            duplicate_history[0].learned_at == 100 && duplicate_history[0].valid_to == 0 &&
            duplicate_history[0].confidence == 0.95,
            "duplicate fact changed temporal history or failed to merge confidence");

    const int64_t f2 = store.upsert_fact(scope, fact_kind::decision, "build", "compiler", "clang++", 0.95, "turn2", 150, false, &err);
    require(f2 > 0, "upsert f2 failed: " + err);

    const int64_t f3 = store.upsert_fact(scope, fact_kind::fact, "user", "preferred_gpu", "RX 6800 XT", 0.99, "turn3", 200, false, &err);
    require(f3 > f1, "upsert f3 failed: " + err);

    // Check full history shows f1 closed at valid_to=200 and superseded_by=f3
    const auto hist = store.get_fact_history(scope, "user", "preferred_gpu", &err);
    require(hist.size() == 2, "expected 2 historical versions");
    require(hist[0].id == f1 && hist[0].valid_to == 200 && hist[0].superseded_by == f3,
            "old fact was not properly superseded");
    require(hist[1].id == f3 && hist[1].valid_to == 0 && hist[1].superseded_by == 0,
            "new fact should be active");

    // Different facts must advance time; equal or retroactive timestamps cannot
    // produce zero-length or inverted validity intervals.
    require(store.upsert_fact(scope, fact_kind::fact, "user", "preferred_gpu", "RX 7900 XT", 0.9, "turn4", 200, false, &err) == 0,
            "same-time conflicting fact should be rejected");
    require(store.upsert_fact(scope, fact_kind::fact, "user", "preferred_gpu", "RX 7900 XT", 0.9, "turn4", 199, false, &err) == 0,
            "retroactive conflicting fact should be rejected");

    // Graphiti temporal queries
    const auto at_120 = store.archive_get_as_of(scope, 120, "", 50, &err);
    require(at_120.size() == 1 && at_120[0].object_value == "RX 6700 XT", "as_of 120 query wrong");

    const auto at_175 = store.archive_get_as_of(scope, 175, "", 50, &err);
    require(at_175.size() == 2, "as_of 175 should return 2 facts");
    require(err.empty(), "successful temporal query retained a stale error string");

    const auto at_200 = store.archive_get_as_of(scope, 200, "user", 50, &err);
    require(at_200.size() == 1 && at_200[0].object_value == "RX 6800 XT", "as_of 200 should return new fact");

    const auto at_199 = store.archive_get_as_of(scope, 199, "user", 50, &err);
    require(at_199.size() == 1 && at_199[0].object_value == "RX 6700 XT" &&
            at_199[0].valid_to == 200 && at_199[0].superseded_by == f3,
            "half-open valid_to boundary did not return the prior fact immediately before replacement");
    require(store.archive_get_as_of(scope, -1, "", 50, &err).empty() &&
            err.find("non-negative") != std::string::npos, "negative as-of timestamp should be rejected");
    require(store.archive_get_as_of(scope, 200, "", 1001, &err).empty() &&
            err.find("limit") != std::string::npos, "oversized temporal query limit should be rejected");

    // Valid time and system-learned time are independent for retrospective facts.
    const memory_scope retrospective_scope{"prof1", "conv2", "retrospective"};
    const int64_t retro_old = store.upsert_fact_bitemporal(retrospective_scope, fact_kind::fact,
            "user", "workstation_gpu", "RX 6700 XT", 0.9, "learned-later-old", 100, 250, false, &err);
    require(retro_old > 0, "retrospective fact insert failed: " + err);
    const auto retro_at_150 = store.archive_get_as_of(retrospective_scope, 150, "user", 10, &err);
    require(err.empty() && retro_at_150.size() == 1 && retro_at_150[0].valid_from == 100 &&
            retro_at_150[0].learned_at == 250,
            "valid-time query did not preserve distinct learned_at provenance");
    const int64_t retro_new = store.upsert_fact_bitemporal(retrospective_scope, fact_kind::fact,
            "user", "workstation_gpu", "RX 6800 XT", 0.95, "learned-later-new", 200, 300, false, &err);
    require(retro_new > retro_old, "retrospective replacement failed: " + err);
    const auto retro_before = store.archive_get_as_of(retrospective_scope, 199, "user", 10, &err);
    const auto retro_after = store.archive_get_as_of(retrospective_scope, 200, "user", 10, &err);
    require(retro_before.size() == 1 && retro_before[0].learned_at == 250 &&
            retro_before[0].valid_to == 200 && retro_after.size() == 1 &&
            retro_after[0].learned_at == 300 && retro_after[0].valid_from == 200,
            "bitemporal supersession did not keep learned and valid timelines independent");

    // Boundary: invalid confidence must fail
    require(store.upsert_fact(scope, fact_kind::fact, "a", "b", "c", 1.5, "s", 210, false, &err) == 0,
            "expected invalid confidence rejection");

    // Fork timeline as of t=175 -> branch "exp" should still see RX 6700 XT!
    require(store.core_memory_append(scope, "branch_note", "source state at fork", err),
            "source core-memory setup for branch test failed: " + err);
    require(store.fork_timeline(scope, "exp", 175, &err), "fork_timeline failed: " + err);
    const memory_scope exp_scope{"prof1", "conv2", "exp"};
    const auto exp_facts = store.archive_get_as_of(exp_scope, 300, "user", 50, &err);
    require(exp_facts.size() == 1 && exp_facts[0].object_value == "RX 6700 XT",
            "forked timeline did not snapshot as_of 175 state");

    // A populated target is never overwritten or merged with a second fork.
    require(!store.fork_timeline(scope, "exp", 120, &err) &&
            err.find("already contains") != std::string::npos,
            "fork_timeline must reject an existing target branch");
    const auto exp_after_rejected_fork = store.archive_get_as_of(exp_scope, 300, "user", 50, &err);
    require(exp_after_rejected_fork.size() == 1 &&
            exp_after_rejected_fork[0].object_value == "RX 6700 XT",
            "rejected fork modified target branch facts");

    require(store.core_memory_append(scope, "branch_note", "source-only later change", err),
            "source core-memory update after fork failed: " + err);
    require(store.render_tail_block(exp_scope).find("source state at fork") != std::string::npos &&
            store.render_tail_block(exp_scope).find("source-only later change") == std::string::npos,
            "forked core memory was not isolated from later source-branch mutations");

    const memory_scope dedup_scope{"prof1", "conv2", "dedup_test"};
    require(store.upsert_fact(dedup_scope, fact_kind::fact, "Host", "target_gpu", "gfx1030", 0.7, "s1", 400, false, &err) > 0,
            "dedup seed 1 failed: " + err);
    require(store.upsert_fact(dedup_scope, fact_kind::fact, " host ", "target_gpu ", "GFX1030 ", 0.95, "s2", 410, false, &err) > 0,
            "dedup seed 2 failed: " + err);
    const size_t dedup_closed = store.deduplicate_facts(dedup_scope, &err);
    require(err.empty() && dedup_closed == 1, "deduplicate_facts did not close semantic duplicate: " + err);
    const auto dedup_active = store.archive_get_as_of(dedup_scope, 500, "", 50, &err);
    require(err.empty() && dedup_active.size() == 1 && dedup_active[0].confidence >= 0.94,
            "deduplicate_facts did not retain highest-confidence winner");
    require(store.verify_integrity(dedup_scope, &err), "dedup integrity failed: " + err);

    const int64_t fork_fact = store.upsert_fact(
            exp_scope, fact_kind::fact, "user", "preferred_gpu", "RX 7900 XT", 0.9, "exp-turn", 300, false, &err);
    require(fork_fact > 0, "fact update on forked branch failed: " + err);
    const auto fork_updated = store.archive_get_as_of(exp_scope, 300, "user", 50, &err);
    const auto source_unchanged = store.archive_get_as_of(scope, 300, "user", 50, &err);
    require(fork_updated.size() == 1 && fork_updated[0].object_value == "RX 7900 XT" &&
            source_unchanged.size() == 1 && source_unchanged[0].object_value == "RX 6800 XT",
            "temporal fact updates leaked between source and fork branches");

    const memory_scope unrelated_scope{"prof1", "conv2", "unrelated"};
    require(store.archive_get_as_of(unrelated_scope, 300, "build", 50, &err).empty() && err.empty(),
            "as-of query leaked facts across branches or retained an error");

    const fs::path mirror_dir = tmp / "temporal-mirror";
    require(store.export_markdown_mirror(scope, mirror_dir.string(), &err),
            "temporal archive mirror export failed: " + err);
    require(err.empty(), "temporal archive mirror export returned success with an error");
    // The mirror publishes immutable generations behind a current.json commit
    // pointer; the artifacts live in the generation directory, not the root.
    std::ifstream mirror_pointer(mirror_dir / "current.json", std::ios::binary);
    const auto mirror_generation = nlohmann::json::parse(mirror_pointer).at("generation").get<std::string>();
    std::ifstream timeline(mirror_dir / mirror_generation / "timeline.md", std::ios::binary);
    const std::string timeline_text((std::istreambuf_iterator<char>(timeline)), std::istreambuf_iterator<char>());
    require(timeline_text.find("RX 6800 XT") != std::string::npos,
            "temporal archive mirror omitted the current fact");
    require(store.verify_integrity(scope, &err), "temporal fact integrity failed: " + err);

    store.close();
}

void test_zoom_salience_knapsack_rampart(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem3.sqlite").string(), &err), "open failed");
    const memory_scope scope{"p", "c", "b"};

    const int64_t ws = store.add_zoom_node(scope, zoom_level::working_state, 0, "ws1", "WorkingState", "Project goal", 100, &err);
    const int64_t seg = store.add_zoom_node(scope, zoom_level::segment_summary, ws, "seg1", "Segment", "Memory module", 110, &err);
    const int64_t gist = store.add_zoom_node(scope, zoom_level::turn_gist, seg, "g1", "Gist", "Added SQLite WAL", 120, &err);
    const int64_t raw = store.add_zoom_node(scope, zoom_level::raw, gist, "r1", "Raw", "CREATE TABLE facts...", 130, &err);
    require(ws > 0 && seg > 0 && gist > 0 && raw > 0, "zoom node creation failed: " + err);

    // Invalid hierarchy (parent coarser check) must reject
    require(store.add_zoom_node(scope, zoom_level::segment_summary, raw, "bad", "Bad", "bad", 140, &err) == 0,
            "expected zoom level hierarchy violation rejection");

    const auto children = store.zoom_in(scope, seg, &err);
    require(children.size() == 1 && children[0].id == gist, "zoom_in failed");
    const auto ancestors = store.zoom_out(scope, raw, &err);
    require(ancestors.size() == 3 && ancestors[0].id == gist && ancestors[1].id == seg && ancestors[2].id == ws,
            "zoom_out ancestor chain wrong");

    // Salience promotion & stale demotion
    const int64_t hot = store.upsert_fact(scope, fact_kind::fact, "hot", "k", "v1", 0.9, "s1", 100, false, &err);
    const int64_t stale = store.upsert_fact(scope, fact_kind::fact, "stale", "k", "v2", 0.9, "s2", 100, false, &err);
    const int64_t trauma = store.upsert_fact(scope, fact_kind::trauma, "trauma", "k", "v3", 1.0, "s3", 100, true, &err);

    require(store.record_usage_salience(scope, hot, true, 1000000, 86400, 0.5, &err), "salience update failed");
    const auto after = store.archive_get_as_of(scope, 2000000, "", 50, &err);
    require(after.size() == 3, "archived facts must remain in archive after demotion");
    for (const auto & f : after) {
        if (f.id == hot) require(f.active_projection && f.access_count == 1 && f.salience > 1.0, "hot fact not promoted");
        if (f.id == stale) require(!f.active_projection, "stale non-trauma fact not demoted");
        if (f.id == trauma) require(f.active_projection, "trauma fact must never be demoted");
    }

    // Knapsack optimal selection under hard token cap (budget=10)
    // Items: A(w=6,v=60), B(w=5,v=50), C(w=5,v=50), D(w=4,v=30) -> optimal is B+C (w=10,v=100), NOT greedy A+D (w=10,v=90)!
    std::vector<context_candidate> cands = {
        {"A", "episodic", "alpha", 6, 60.0, 1, false},
        {"B", "constraint", "never delete", 5, 50.0, 10, true},
        {"C", "system_plan", "verify build", 5, 50.0, 9, true},
        {"D", "episodic", "delta", 4, 30.0, 1, false},
        {"E", "episodic", "bg1", 0, 1.0, 0, false},
        {"F", "episodic", "bg2", 0, 1.0, 0, false}
    };
    const auto packed = pack_context_knapsack(cands, 10);
    require(packed.total_tokens == 10, "knapsack token budget mismatch");
    require(packed.total_value == 102.0, "knapsack did not find optimal 102.0 value");

    // RAMPART ordering places critical constraints/plans at edges (index 0 and last), background in middle
    const auto ordered = order_rampart_blocks(packed.selected);
    require(ordered.size() == 4, "expected 4 ordered blocks");
    require((ordered.front().id == "B" || ordered.front().id == "C") &&
            (ordered.back().id == "B" || ordered.back().id == "C"),
            "RAMPART failed to place critical plans/constraints out of middle cliff");
    store.close();
}

void test_dreaming_metaplan_merkle_vault_taint_orders(const fs::path & tmp) {
    const fs::path db_file = tmp / "mem4.sqlite";
    const memory_scope scope{"p1", "c1", "b1"};
    {
        memory_intelligence_store store;
        std::string err;
        require(store.open(db_file.string(), &err), "open failed");

        for (int i = 0; i < 3; ++i) {
            require(store.record_episodic_hit(scope, "kv_prefix_miss", "timestamp in prefix", 100 + i, false, &err),
                    "episodic hit failed");
        }
        require(store.record_episodic_hit(scope, "oom_crash", "exceeded 16GB VRAM", 105, true, &err),
                "trauma hit failed");

        const auto rep = store.run_idle_dreaming(scope, 200, 3, &err);
        require(rep.consolidated_hits == 4, "expected 4 consolidated hits");
        require(rep.promoted_patterns == 1, "expected 1 promoted pattern");
        require(rep.promoted_traumas == 1, "expected 1 promoted trauma");
        require(rep.core_snapshot_digest.size() == 64, "missing snapshot digest");

        meta_plan_task t1{"T1", scope, "Implement memory store", "completed", {}, 10, 200, ""};
        meta_plan_task t2{"T2", scope, "Run tests", "in_progress", {"T1"}, 9, 205, ""};
        require(store.upsert_meta_plan_task(t1, &err), "upsert t1 failed");
        require(store.upsert_meta_plan_task(t2, &err), "upsert t2 failed");
        store.close();
    }

    // Reopen and verify persistence across restarts + markdown merkle mirror + tamper checks
    {
        memory_intelligence_store store;
        std::string err;
        require(store.open(db_file.string(), &err), "reopen failed");
        const auto tasks = store.get_meta_plan_tasks(scope, &err);
        require(tasks.size() == 2 && tasks[0].task_id == "T1" && tasks[1].task_id == "T2",
                "MetaPlan persistence across restart failed");

        const fs::path mirror_dir = tmp / "mirror";
        require(store.export_markdown_mirror(scope, mirror_dir.string(), &err), "export mirror failed: " + err);
        require(verify_markdown_mirror(mirror_dir.string(), &err), "verify_markdown_mirror failed: " + err);

        // Tamper with timeline.md and ensure verification catches it!
        {
            std::ifstream pointer_file(mirror_dir / "current.json");
            const auto pointer = nlohmann::json::parse(pointer_file);
            std::ofstream ofs(mirror_dir / pointer.at("generation").get<std::string>() / "timeline.md", std::ios::app);
            ofs << "\n<!-- tampered -->\n";
        }
        std::string tamper_err;
        require(!verify_markdown_mirror(mirror_dir.string(), &tamper_err),
                "expected verify_markdown_mirror to detect tampering");
        require(tamper_err.find("tamper") != std::string::npos, "unexpected tamper message: " + tamper_err);

        // Secret vault redaction + resolution
        std::vector<std::string> handles;
        const std::string raw_text =
            "openai=sk-proj-AbCdEf1234567890XyZ "
            "gh=ghp_1234567890abcdefABCDEF123456 "
            "google=AIzaSyA1234567890bcdefghijklmnop "
            "aws=AKIAIOSFODNN7EXAMPLE "
            "auth=Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.signatureToken12345";
        const std::string redacted = store.vault_redact_secrets(scope, raw_text, handles, &err);
        require(handles.size() == 5, "expected 5 redacted secret handles, got " + std::to_string(handles.size()));
        require(redacted.find("sk-proj-") == std::string::npos, "OpenAI key leaked");
        require(redacted.find("ghp_") == std::string::npos, "GitHub PAT leaked");
        require(redacted.find("AIza") == std::string::npos, "Google key leaked");
        require(redacted.find("AKIA") == std::string::npos, "AWS key leaked");
        require(redacted.find("eyJhbGci") == std::string::npos, "JWT leaked");

        std::string resolved;
        require(store.vault_resolve_secret(scope, handles[0], resolved, &err), "vault resolve failed: " + err);
        require(resolved == "sk-proj-AbCdEf1234567890XyZ", "resolved secret mismatch");

        // Taint tracking
        require(store.mark_taint(scope, "web_doc_9", "untrusted_html", "https://example.com", &err), "mark_taint failed");
        std::string taint_reason;
        require(store.is_tainted_flow(scope, {"web_doc_9"}, "shell_exec", true, &taint_reason),
                "expected tainted sensitive flow to be blocked");
        require(!store.is_tainted_flow(scope, {"web_doc_9"}, "read_only_search", false, &taint_reason),
                "non-sensitive read should not be blocked by taint");
        require(store.confirm_tainted_source(scope, "web_doc_9", &err), "confirm taint failed");
        require(!store.is_tainted_flow(scope, {"web_doc_9"}, "shell_exec", true, &taint_reason),
                "confirmed taint should allow action");

        // Standing-Orders Compiler
        require(store.compile_standing_order(scope, "do not push", &err) > 0, "compile order 1 failed");
        require(store.compile_standing_order(scope, "never delete weights", &err) > 0, "compile order 2 failed");

        std::string vio;
        require(!store.check_standing_orders(scope, "shell_exec", json{{"command", "git push origin main"}}, &vio),
                "standing order should block git push");
        require(!store.check_standing_orders(scope, "delete_file", json{{"path", "models/qwen.gguf"}}, &vio),
                "standing order should block deleting weights");
        require(store.check_standing_orders(scope, "read_file", json{{"path", "src/main.cpp"}}, &vio),
                "safe read_file should be allowed");

        // Required memory schemas are client-agnostic and cannot select their own scope.
        const json required_schemas = get_required_memory_tool_schemas();
        require(required_schemas.is_array() && required_schemas.size() == 4,
                "expected required append, replace, core_memory_get_as_of, and temporal archive query schemas");
        const std::vector<std::string> required_names = {
            "core_memory_append", "core_memory_replace", "core_memory_get_as_of", "archive_get_as_of"
        };
        for (size_t i = 0; i < required_schemas.size(); ++i) {
            const auto & schema = required_schemas[i];
            require(schema.at("function").at("name").get<std::string>() == required_names[i],
                    "required memory tool order/name mismatch");
            const auto & props = schema.at("function").at("parameters").at("properties");
            require(!props.contains("scope") && !props.contains("profile_id") &&
                    !props.contains("conversation_id") && !props.contains("branch_id"),
                    "required memory tools must take scope from the server request identity");
        }

        // Extended tool schemas
        const json schemas = get_extended_tool_schemas();
        require(schemas.is_array() && schemas.size() == 7, "expected 7 extended tool schemas");
        store.close();
    }

    // Tamper directly with SQLite DB and verify integrity check catches it
    {
        sqlite3 * raw_db = nullptr;
        require(sqlite3_open(db_file.string().c_str(), &raw_db) == SQLITE_OK, "raw sqlite open failed");
        char * errmsg = nullptr;
        require(sqlite3_exec(raw_db, "UPDATE facts SET object_value='TAMPERED' WHERE subject='trauma_guard';",
                             nullptr, nullptr, &errmsg) == SQLITE_OK, "raw sqlite update failed");
        sqlite3_close(raw_db);

        memory_intelligence_store store;
        std::string err;
        require(store.open(db_file.string(), &err), "reopen after tamper failed");
        std::string integrity_err;
        require(!store.verify_integrity(scope, &integrity_err), "expected SQLite tamper detection");
        require(integrity_err.find("tamper") != std::string::npos, "unexpected integrity error: " + integrity_err);
        store.close();
    }
}

// 1185/1186 - consolidation handoff and the dual-process quality gate.
void test_unimem_handoff_and_dmem(const fs::path & tmp) {
    const fs::path db_file = tmp / "mem5.sqlite";
    const memory_scope scope{"p1", "c1", "b1"};
    std::string err;
    memory_intelligence_store store;
    require(store.open(db_file.string(), &err), "open failed");

    // The episodic buffer holds sparse observations ...
    for (int i = 0; i < 4; ++i) {
        require(store.record_episodic_hit(scope, "recurring_tool_error", "timeout on restore", 300 + i, false, &err),
                "episodic hit failed");
    }
    // ... the promotion policy consolidates the recurring reliable ones ...
    const auto dream = store.run_idle_dreaming(scope, 400, 3, &err);
    require(!dream.extracted_patterns.empty(), "no pattern was promoted");

    // ... and the handoff turns them into a dataset plus a manifest for the
    // external trainer (weights are never trained here).
    const fs::path out_dir = tmp / "consolidation";
    auto plan = store.plan_consolidation(scope, out_dir.string(), 500, 1, 0.0, &err);
    require(plan.warranted, "a promoted pattern did not warrant consolidation: " + err);
    require(plan.handoff_state == "awaiting_trainer", "handoff state wrong");
    require(fs::exists(plan.dataset_path) && fs::exists(plan.manifest_path), "handoff artifacts missing");
    require(plan.episodic_open == 0, "the buffer was not consolidated");
    // A threshold above the recorded quality refuses the handoff.
    auto refused = store.plan_consolidation(scope, out_dir.string(), 501, 1, 1.01, &err);
    require(!refused.warranted && refused.handoff_state == "not_warranted",
            "the quality threshold was ignored");

    // The adapter produced by the trainer is registered back into memory.
    const fs::path adapter = tmp / "adapter.gguf";
    {
        std::ofstream out(adapter, std::ios::binary);
        out << "adapter-bytes";
    }
    const int64_t id1 = store.register_trained_adapter(scope, "unimem-a", adapter.string(),
            "dataset-sha-1", 600, &err);
    require(id1 > 0, "adapter registration failed: " + err);
    require(store.register_trained_adapter(scope, "missing", (tmp / "nope.gguf").string(), "", 601, &err) == 0,
            "a missing adapter file was registered");
    const int64_t id2 = store.register_trained_adapter(scope, "unimem-b", adapter.string(),
            "dataset-sha-2", 602, &err);
    require(id2 > 0 && id2 != id1, "second adapter registration failed");
    const auto adapters = store.list_parametric_adapters(scope, &err);
    require(adapters.size() == 2, "adapter history lost");
    require(adapters.at(0).value("active", false) &&
            adapters.at(0).value("adapter_name", std::string()) == "unimem-b",
            "the newest adapter is not the active one");
    require(!adapters.at(1).value("active", true), "an older adapter stayed active");

    // 1186 - the dual-process gate ...
    dm_query_features routine;
    const auto gate = dmem_gate(routine, 1, 0.72);
    require(!gate.deliberate, "a routine query escalated");
    require(dmem_gate(routine, 0, 0.0).deliberate, "an empty fast path did not escalate");
    dm_query_features risky;
    risky.stakes = 0.9;
    require(dmem_gate(risky, 2, 0.4).deliberate, "a high-stakes query did not escalate");
    dm_query_features conflicted;
    conflicted.conflict = 0.7;
    require(dmem_gate(conflicted, 2, 0.8).deliberate, "a conflicting query did not escalate");
    require(dmem_gate(routine, 1, 0.1).deliberate, "a low-confidence fast answer did not escalate");

    // ... and its consumer: fast by default, deliberate on escalation, and an
    // honest degradation when the high-fidelity path is missing or fails.
    dual_process_memory dmem;
    dmem.set_fast([](const std::string &) { return std::vector<std::string>{"fast-hit"}; });
    dm_query_features hard;
    hard.conflict = 1.0;
    auto a = dmem.query("q", hard);
    require(a.path == "fast" && a.degraded && !a.error.empty(),
            "a missing deliberation path was not reported as degraded");
    dmem.set_deliberate([](const std::string &, const std::vector<std::string> & hits) {
        return "deliberate:" + (hits.empty() ? std::string() : hits.front());
    });
    auto b = dmem.query("q", hard);
    require(b.path == "deliberate" && b.text == "deliberate:fast-hit" && !b.degraded,
            "deliberation did not run on the escalated query");
    dmem.set_deliberate([](const std::string &, const std::vector<std::string> &) -> std::string {
        throw std::runtime_error("boom");
    });
    auto c = dmem.query("q", hard);
    require(c.degraded && !c.error.empty() && c.text == "fast-hit",
            "a failed deliberation was disguised as a confident answer");
    require(dmem.status().at("degraded_calls").get<uint64_t>() == 2, "degraded calls not counted");
    store.close();
}

void test_ttpe_gbnf_ast_vigil_crepair_breaker() {
    // TTPE + GBNF + Trie
    ttpe_state ttpe;
    const json schemas = {
        {"read_file", {
            {"type", "object"},
            {"properties", {{"path", {{"type", "string"}, {"format", "path"}}}, {"max_lines", {{"type", "integer"}, {"minimum", 1}, {"maximum", 500}}}}},
            {"required", json::array({"path"})}
        }}
    };
    require(ttpe.begin_pass1({"read_file", "list_dir"}, schemas), "TTPE begin_pass1 failed");
    require(ttpe.active_gbnf.find("\"\\\"name\\\"\"") != std::string::npos, "Pass 1 GBNF missing envelope");
    std::string err;
    require(!ttpe.on_tool_name_selected("unknown_tool", &err), "TTPE should reject unknown tool");
    require(ttpe.on_tool_name_selected("read_file", &err), "TTPE pass2 transition failed");
    require(ttpe.active_gbnf.find("json-integer") != std::string::npos, "Pass 2 GBNF missing schema rules");
    require(ttpe.complete(&err), "TTPE complete failed");

    const std::string trie_gbnf = build_filesystem_trie_gbnf({"src/main.cpp", "src/memory.cpp", "README.md"});
    require(trie_gbnf.find("fs-node-0") != std::string::npos && trie_gbnf.find("src/m") != std::string::npos,
            "filesystem trie GBNF did not compress shared prefix 'src/m'");

    // 1133 - argument-domain grammar: exact paths, open directory prefix with a
    // free-form filename, and live enum literals.
    const auto domain_gbnf = build_argument_domain_gbnf("dom",
            {"src\\\\main.cpp"}, {"src\\\\nested\\\\"}, {});
    require(domain_gbnf.find("dom-fs-0") != std::string::npos &&
            domain_gbnf.find("dom-dir-0 dom-filename") != std::string::npos &&
            domain_gbnf.find("dom-filename ::= [^") != std::string::npos,
            "argument-domain GBNF missing trie or filename rule");
    const auto enum_gbnf = build_argument_domain_gbnf("dom-e", {}, {}, {"alpha", "beta"});
    require(enum_gbnf.find("\"alpha\"") != std::string::npos && enum_gbnf.find("\"beta\"") != std::string::npos,
            "argument-domain GBNF missing live enum literals");
    require(build_argument_domain_gbnf("dom-empty", {}, {}, {}).empty(),
            "empty argument domain should emit no rule");

    // VIGIL auto-repair & path traversal rejection
    const auto coerced = validate_and_repair_tool_args(
        schemas["read_file"],
        json{{"path", "src/main.cpp"}, {"max_lines", "50"}},
        "/workspace/repo",
        false);
    require(coerced.valid && coerced.repaired, "VIGIL should auto-repair '50' -> 50");
    require(coerced.repaired_args["max_lines"].is_number_integer() &&
            coerced.repaired_args["max_lines"].get<int>() == 50,
            "VIGIL repaired value mismatch");

    const auto traversal = validate_and_repair_tool_args(
        schemas["read_file"],
        json{{"path", "../../etc/passwd"}, {"max_lines", 10}},
        "/workspace/repo",
        false);
    require(!traversal.valid && !traversal.diagnostics.empty() &&
            traversal.diagnostics[0].code == "path_traversal",
            "expected path_traversal rejection");

    // AST syntax checks
    require(validate_code_ast("python", "def f(x):\n    return (x + 1)\n").valid, "valid python rejected");
    require(!validate_code_ast("cpp", "int main() { return (1 + 2; }").valid, "unmatched paren in cpp accepted");
    const auto malformed_python = validate_code_ast("python", "def f(:\n    return 1\n");
    require(!malformed_python.valid && !malformed_python.diagnostics.empty() &&
            malformed_python.diagnostics.front().code == "ast_syntax_error",
            "balanced but syntactically invalid Python was accepted");
    require(validate_code_ast("python", "raise RuntimeError('parser must not execute submitted code')\n").valid,
            "Python parser preflight executed or rejected valid non-executed source");
    require(validate_code_ast("javascript", "const answer = 42;\n").valid,
            "valid JavaScript rejected");
    const auto malformed_javascript = validate_code_ast("javascript", "const answer = ;\n");
    require(!malformed_javascript.valid && !malformed_javascript.diagnostics.empty() &&
            malformed_javascript.diagnostics.front().code == "ast_syntax_error",
            "balanced but syntactically invalid JavaScript was accepted");
    require(validate_code_ast("cpp", "int answer() { return 42; }\n").valid,
            "valid C++ rejected");
    const auto malformed_cpp = validate_code_ast("cpp", "int answer() { return ; + 1; }\n");
    require(!malformed_cpp.valid && !malformed_cpp.diagnostics.empty() &&
            malformed_cpp.diagnostics.front().code == "ast_syntax_error",
            "balanced but syntactically invalid C++ was accepted");
#if defined(_WIN32) && defined(LLAMA_SUBPROCESS)
    require(validate_code_ast("powershell", "$x = 1\nWrite-Output $x\n").valid,
            "valid PowerShell syntax rejected by the parser API");
    const auto malformed_powershell = validate_code_ast("powershell", "if ($true) { Write-Output 'x'\n");
    require(!malformed_powershell.valid && !malformed_powershell.diagnostics.empty() &&
            malformed_powershell.diagnostics.front().code == "powershell_syntax_error",
            "PowerShell Parser.ParseInput syntax error was accepted");
#else
    const auto unverified_powershell = validate_code_ast("powershell", "$x = 1\nWrite-Output $x\n");
    require(!unverified_powershell.valid && !unverified_powershell.diagnostics.empty() &&
            unverified_powershell.diagnostics.front().code == "powershell_syntax_unverified",
            "PowerShell syntax was accepted without an available parser provider");
#endif
    require(!validate_code_ast("powershell", "Remove-Item -Recurse -Force C:\\").valid, "forbidden ps command accepted");

    // CRepair state transitions
    CRepairSession crepair;
    require(!crepair.apply_repair("fix", &err), "CRepair allowed Repair before Detect");
    require(crepair.report_defect("null pointer", &err), "CRepair detect failed");
    require(!crepair.finalize(&err), "CRepair allowed finalize before Verify");
    require(crepair.apply_repair("added null check", &err), "CRepair repair failed");
    require(crepair.run_verification(true, "unit test passed", &err), "CRepair verify failed");
    require(crepair.finalize(&err), "CRepair finalize failed");

    // TwoKeyGate
    TwoKeyGate gate;
    require(!gate.check("delete_file", "models/test.bin").authorized, "destructive action should start locked");
    require(gate.authorize_key("delete_file", "models/test.bin", "pass_1", &err), "key 1 failed");
    require(!gate.authorize_key("delete_file", "models/test.bin", "pass_1", &err), "duplicate actor should fail");
    require(!gate.check("delete_file", "models/test.bin").authorized, "one key should not unlock");
    require(gate.authorize_key("delete_file", "models/test.bin", "pass_2", &err), "key 2 failed");
    require(gate.check("delete_file", "models/test.bin").authorized, "two matching keys should unlock");
    require(gate.consume("delete_file", "models/test.bin").authorized, "two-key authorization could not be consumed");
    require(!gate.consume("delete_file", "models/test.bin").authorized, "two-key authorization was reusable");
    require(gate.authorize_owner("overwrite_file", "workspace/a.txt", "owner-secret", "owner-secret"),
            "owner authorization failed");
    require(gate.consume("overwrite_file", "workspace/a.txt").authorized &&
            !gate.consume("overwrite_file", "workspace/a.txt").authorized,
            "owner authorization was not one-use");

    // LoopCircuitBreaker 3-strike trigger + PRUNETIR signal
    LoopCircuitBreaker breaker(3);
    const json bad_args{{"path", "missing.txt"}};
    auto d1 = breaker.record_attempt("read_file", bad_args, false, "ENOENT");
    auto d2 = breaker.record_attempt("read_file", bad_args, false, "ENOENT");
    auto d3 = breaker.record_attempt("read_file", bad_args, false, "ENOENT");
    require(!d1.blocked && !d2.blocked, "circuit breaker tripped early");
    require(d3.blocked && d3.prunetir_resample && d3.message == "Loop detected. Tool action blocked.",
            "circuit breaker did not trigger on 3rd identical failure");
    for (size_t i = 0; i < LoopCircuitBreaker::max_tracked_tuples + 64; ++i) {
        breaker.record_attempt("tool", json{{"unique", i}}, false, "fault");
    }
    require(breaker.tracked_tuple_count() <= LoopCircuitBreaker::max_tracked_tuples,
            "circuit breaker exceeded its bounded tuple table");

    const auto mask_none = build_tool_mask_plan({"read_file", "write_file"}, json("none"), schemas);
    require(mask_none.forbid_all_tools && mask_none.forbidden_tools.size() == 2,
            "build_tool_mask_plan('none') did not forbid all tools");
    const auto mask_fn = build_tool_mask_plan(
            {"read_file", "write_file"},
            json{{"type", "function"}, {"function", {{"name", "read_file"}}}},
            schemas);
    require(mask_fn.force_tool_call && mask_fn.allowed_tools == std::vector<std::string>{"read_file"} &&
            mask_fn.forbidden_tools == std::vector<std::string>{"write_file"} &&
            mask_fn.routed_gbnf.find("read_file") != std::string::npos,
            "build_tool_mask_plan(function) did not isolate allowed tool and routed GBNF");

    StreamingToolArgAccumulator arg_acc;
    const std::string split_json = R"({"msg":"hello )" + std::string("\xF0\x9F\x99\x82") + R"("})";
    const size_t split_at = split_json.find('\xF0') + 2; // split inside 4-byte UTF-8 sequence
    std::string acc_err;
    require(arg_acc.push_bytes(split_json.substr(0, split_at), acc_err) && !arg_acc.is_utf8_clean(),
            "StreamingToolArgAccumulator did not track mid-codepoint UTF-8 split");
    require(arg_acc.push_bytes(split_json.substr(split_at), acc_err) &&
            arg_acc.is_utf8_clean() && arg_acc.has_complete_object(),
            "StreamingToolArgAccumulator did not complete UTF-8 JSON object across chunk boundary");
    StreamingToolArgAccumulator bad_acc;
    require(!bad_acc.push_bytes(std::string("\xF0\x41"), acc_err),
            "StreamingToolArgAccumulator accepted invalid UTF-8 continuation byte");

    // CoTPrunerMGP
    std::vector<CoTPrunerMGP::cot_step> steps = {
        {"filler", std::string(120, 'a'), 0.1, 30},
        {"tool", "read_file(a.cpp)", 0.9, 5},
        {"verify", "build green", 1.0, 5}
    };
    const auto pruned = CoTPrunerMGP::prune(steps, 12);
    require(pruned.size() == 2 && pruned[0].kind == "tool" && pruned[1].kind == "verify",
            "CoTPrunerMGP failed to keep high-value tool/verify steps");
}

void test_datalog_dpll_formal_verifier() {
    // Datalog stratified negation & contradiction
    DatalogEngine dl;
    std::string err;
    require(dl.load_program(R"(
        file("a.cpp").
        sandboxed("a.cpp").
        file("secret.key").
        write_req("secret.key").
        contradiction(F) :- write_req(F), !sandboxed(F).
    )", &err), "datalog load failed: " + err);
    require(dl.evaluate(&err), "datalog eval failed: " + err);
    const auto contras = dl.contradictions();
    require(contras.size() == 1 && contras[0][0] == "secret.key", "datalog contradiction rule failed");

    // Unstratifiable negative cycle must be rejected
    DatalogEngine bad_dl;
    require(bad_dl.load_program("p(a) :- !q(a).\nq(a) :- !p(a).\n", &err), "bad_dl load failed");
    require(!bad_dl.evaluate(&err), "expected unstratifiable negative cycle rejection");

    // DPLL SAT & UNSAT
    // SAT: (x1 OR x2) AND (-x1 OR x3) AND (-x2 OR -x3)
    const DPLLVerifier::cnf_formula sat_cnf = {{1, 2}, {-1, 3}, {-2, -3}};
    const auto sat_res = DPLLVerifier::solve(sat_cnf);
    require(sat_res.satisfiable, "expected SAT");
    for (const auto & cl : sat_cnf) {
        bool cl_true = false;
        for (int lit : cl) {
            const bool v = sat_res.assignment.at(std::abs(lit));
            if ((lit > 0 && v) || (lit < 0 && !v)) cl_true = true;
        }
        require(cl_true, "DPLL assignment failed to satisfy clause");
    }

    // UNSAT pigeonhole / contradiction: (x1) AND (-x1 OR x2) AND (-x2)
    const DPLLVerifier::cnf_formula unsat_cnf = {{1}, {-1, 2}, {-2}};
    const auto unsat_res = DPLLVerifier::solve(unsat_cnf);
    require(!unsat_res.satisfiable, "expected UNSAT");

    // FormalToolVerifier SAFE vs VIOLATION
    const auto safe_proof = FormalToolVerifier::verify({
        "file_write", "D:/repo/src/new.cpp", "", "write", "D:/repo", false, false
    });
    require(safe_proof.safe && safe_proof.verdict == "SAFE", "expected SAFE verdict");

    const auto bad_proof = FormalToolVerifier::verify({
        "delete_file", "D:/repo/.git/config", "", "delete", "D:/repo", true, false
    });
    require(!bad_proof.safe && bad_proof.verdict == "VIOLATION" && !bad_proof.contradictions.empty(),
            "expected VIOLATION verdict with Springdrift axioms");

    const auto dual_key_proof = FormalToolVerifier::verify({
        "delete_file", "D:/repo/generated/test.txt", "", "delete", "D:/repo", false, false, true
    });
    require(dual_key_proof.safe && dual_key_proof.verdict == "SAFE",
            "server-authorized dual-key confirmation should satisfy destructive-action verification");
}

void test_agent_os_primitives_ledger_prefix() {
    // AGoTGraph
    AGoTGraph agot;
    std::string err;
    require(agot.add_node({"n1", agot_node_type::thought, "analyze", 0.8, true}, &err), "add n1 failed");
    require(agot.add_node({"n2", agot_node_type::tool, "grep", 0.9, true}, &err), "add n2 failed");
    require(agot.add_node({"n3", agot_node_type::critic, "check", 0.95, true}, &err), "add n3 failed");
    require(agot.add_edge("n1", "n2", &err) && agot.add_edge("n2", "n3", &err), "add edges failed");
    require(!agot.add_edge("n3", "n1", &err), "DAG should reject cycle");
    const auto topo = agot.topological_order(&err);
    require(topo.size() == 3 && topo[0] == "n1" && topo[2] == "n3", "topological order wrong");

    // SPIRALMCTS
    SPIRALMCTS mcts;
    const int c1 = mcts.add_child(0, "plan_a");
    const int c2 = mcts.add_child(0, "plan_b");
    require(mcts.select_best_child(0) == c1, "unvisited child priority wrong");
    mcts.backpropagate(c1, 0.9, 0.8, 0.9);
    require(mcts.select_best_child(0) == c2, "second unvisited child should be explored");
    mcts.backpropagate(c2, 0.2, 0.3, 0.2);
    require(mcts.select_best_child(0) == c1, "UCB1 should prefer higher-value c1");

    // OmegaClawController + NAL revision
    OmegaClawController claw(2, 1000);
    require(claw.consume_step(100, &err) && claw.consume_step(200, &err), "claw steps failed");
    require(!claw.consume_step(300, &err), "claw should enforce step budget");
    const auto rev = OmegaClawController::nal_revise({0.8, 0.6}, {0.9, 0.6});
    require(rev.confidence > 0.6 && rev.frequency > 0.8 && rev.frequency < 0.9, "NAL revision math wrong");

    // PIVOTRefiner monotonic acceptance
    PIVOTRefiner pivot;
    require(pivot.evaluate_candidate(0.5, 0.6).accepted, "first candidate should accept");
    require(!pivot.evaluate_candidate(0.6, 0.5).accepted, "worse candidate should reject");
    require(pivot.evaluate_candidate(0.2, 0.9).accepted, "strictly better candidate should accept");

    // TokenSpeedFSM
    TokenSpeedFSM fsm;
    require(fsm.transition(slot_fsm_state::PREFILL, &err), "INIT->PREFILL failed");
    require(fsm.transition(slot_fsm_state::IDLE, &err), "PREFILL->IDLE failed");
    require(fsm.transition(slot_fsm_state::SAVE, &err), "IDLE->SAVE failed");
    require(fsm.transition(slot_fsm_state::IDLE, &err), "SAVE->IDLE failed");
    require(fsm.transition(slot_fsm_state::EVICTED, &err), "IDLE->EVICTED failed");
    require(!fsm.transition(slot_fsm_state::IDLE, &err), "EVICTED->IDLE must be rejected");
    require(!fsm.transition(slot_fsm_state::RESTORE, &err), "EVICTED->RESTORE must be rejected");
    require(fsm.transition(slot_fsm_state::INIT, &err), "EVICTED->INIT reset failed");

    // AgentLedger + ReplayEngine + Signed Receipt + Tamper detection
    AgentLedger ledger_a;
    ledger_a.append_event("run1", "run_start", 100, {{"model", "qwen"}});
    ledger_a.append_event("run1", "step", 101, {{"idx", 1}});
    ledger_a.append_event("run1", "tool_call", 102, {{"tool_name", "read_file"}});
    ledger_a.append_event("run1", "compaction", 103, {{"kept", 10}});
    require(ledger_a.verify_chain(&err), "ledger verify_chain failed: " + err);

    const auto receipt = ledger_a.sign_response_receipt("run1", "Final answer", "secret_key");
    require(AgentLedger::verify_response_receipt(receipt, "Final answer", "secret_key"), "valid receipt rejected");
    require(!AgentLedger::verify_response_receipt(receipt, "Tampered answer", "secret_key"), "tampered receipt accepted");

    const auto replayed = ReplayEngine::replay_until(ledger_a, 3);
    require(replayed.last_seq_no == 3 && replayed.tool_calls.size() == 1 && replayed.compaction_count == 0,
            "ReplayEngine::replay_until state mismatch");

    AgentLedger ledger_b;
    ledger_b.append_event("run2", "run_start", 100, {{"model", "qwen"}});
    ledger_b.append_event("run2", "step", 101, {{"idx", 1}});
    ledger_b.append_event("run2", "tool_call", 102, {{"tool_name", "write_file"}});
    const auto diff = ReplayEngine::diff_runs(ledger_a, "run1", ledger_b, "run2");
    require(!diff.identical && diff.first_diverging_index == 2, "ReplayEngine::diff_runs failed");

    // Tamper ledger_a payload and confirm verify_chain fails
    ledger_a.mutable_events_for_testing()[1].payload["idx"] = 999;
    require(!ledger_a.verify_chain(&err), "AgentLedger did not detect payload tamper");

    // PrefixDiagnostics
    const auto lint = PrefixDiagnostics::lint_prompt_zones(
        "System prompt at 2026-12-13T18:40Z",
        {"Static layer session_id=abc"},
        "Tail now_unix=12345");
    require(lint.size() == 2 && lint[0].zone == "prefix" && lint[1].zone == "layer[0]",
            "PrefixDiagnostics failed to flag volatile prefix/layer markers while ignoring tail");

    const auto pdiff = PrefixDiagnostics::diff_token_prefixes(
        {1, 2, 3, 4, 5},
        {1, 2, 99, 4, 5},
        {{0, 2, "system_prefix"}, {2, 4, "tool_schema"}, {4, 5, "history"}});
    require(pdiff.has_diff && pdiff.relationship == "mismatch" &&
            pdiff.first_diff_index == 2 && pdiff.component_name == "tool_schema" &&
            pdiff.attribution_complete,
            "PrefixDiagnostics::diff_token_prefixes attribution failed");
}

void test_grounded_extraction() {
    const std::string user_text =
            "My GPU is RX 6700 XT.\n"
            "Constraint: keep 16GB VRAM free unless the batch is tiny.\n";
    const std::string tool_text = "device is gfx1030\n";
    std::vector<source_record> records = {
        {"evt-user-1", "user", user_text, 0},
        {"evt-tool-1", "tool", tool_text, 100},
        {"evt-asst-1", "assistant", "GPU is RX 6800 XT\n", 0},
    };

    const auto cands = extract_fact_candidates_grounded(records);
    auto find = [&](const std::string & source, const std::string & subject) -> const extracted_fact_candidate * {
        for (const auto & c : cands) {
            if (c.source_id == source && c.subject == subject) return &c;
        }
        return nullptr;
    };

    const auto * user_gpu = find("evt-user-1", "My GPU");
    require(user_gpu != nullptr && user_gpu->provenance == fact_provenance::user_asserted,
            "user assertion did not keep user provenance");
    require(user_gpu != nullptr &&
            user_text.substr(user_gpu->byte_start, user_gpu->byte_end - user_gpu->byte_start) == user_gpu->quote,
            "grounded byte range does not resolve to the exact quote");

    const auto * tool_fact = find("evt-tool-1", "device");
    require(tool_fact != nullptr && tool_fact->provenance == fact_provenance::tool_observed &&
            tool_fact->byte_start >= 100,
            "tool observation did not keep tool provenance or source base offset");

    const auto * asst_fact = find("evt-asst-1", "GPU");
    require(asst_fact != nullptr && asst_fact->provenance == fact_provenance::assistant_inferred,
            "assistant prose was not classified as inferred");

    const auto * constraint = find("evt-user-1", "policy");
    require(constraint != nullptr && constraint->caveat.find("unless") != std::string::npos &&
            constraint->object_value.find("unless") == std::string::npos,
            "caveat was not separated from the assertion and retained");

    // Phase 2: a model proposal is accepted only when its quote is verbatim in
    // the source; the invented one is discarded.
    auto fake_generate = [](const std::string &, size_t) {
        return std::string("{\"kind\":\"fact\",\"subject\":\"invented\",\"predicate\":\"is\",")
               + "\"object\":\"false\",\"quote\":\"the moon is cheese\"}\n"
               + "{\"kind\":\"fact\",\"subject\":\"My GPU\",\"predicate\":\"model\","
                 "\"object\":\"RX 6700 XT\",\"quote\":\"RX 6700 XT\"}\n";
    };
    const auto assisted = extract_fact_candidates_model_assisted(records, fake_generate);
    bool has_invented = false;
    bool has_grounded = false;
    for (const auto & c : assisted) {
        if (c.subject == "invented") has_invented = true;
        if (c.subject == "My GPU" && c.predicate == "model") {
            has_grounded = true;
            require(user_text.substr(c.byte_start, c.byte_end - c.byte_start) == c.quote,
                    "model-assisted byte range does not resolve to the quote");
        }
    }
    require(!has_invented, "model-assisted extraction accepted a quote absent from the source");
    require(has_grounded, "model-assisted extraction dropped a verbatim-grounded candidate");
}

void test_grounded_consolidation(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem3.sqlite").string(), &err), "open failed: " + err);

    const memory_scope scope{"prof1", "conv3", "main"};
    auto embed = [](const std::string & text) {
        std::vector<float> v(16, 0.0f);
        for (size_t i = 0; i + 2 < text.size(); ++i) {
            uint32_t h = 2166136261u;
            for (size_t j = 0; j < 3; ++j) {
                h ^= static_cast<unsigned char>(text[i + j]);
                h *= 16777619u;
            }
            v[h % 16] += 1.0f;
        }
        return v;
    };

    extracted_fact_candidate user_fact;
    user_fact.kind = fact_kind::fact;
    user_fact.subject = "user";
    user_fact.predicate = "preferred_gpu";
    user_fact.object_value = "RX 6700 XT";
    user_fact.confidence = 0.95;
    user_fact.source_id = "evt-user-1";
    user_fact.source_kind = "user";
    user_fact.byte_start = 10;
    user_fact.byte_end = 23;
    user_fact.quote = "RX 6700 XT";
    user_fact.caveat = "unless the batch is tiny";
    user_fact.provenance = fact_provenance::user_asserted;
    const int64_t id1 = store.record_grounded_fact(scope, user_fact, 100, embed, &err);
    require(id1 > 0, "grounded user fact failed: " + err);

    const auto links = store.get_fact_sources(scope, id1, &err);
    require(err.empty() && links.size() == 1 && links[0].source_id == "evt-user-1" &&
            links[0].source_kind == "user" && links[0].byte_start == 10 && links[0].byte_end == 23 &&
            !links[0].quote_sha256.empty(),
            "fact source link was not stored exactly");

    // A lower-authority conflicting observation is preserved but must not
    // close the user-asserted fact.
    extracted_fact_candidate asst = user_fact;
    asst.object_value = "RX 6800 XT";
    asst.source_id = "evt-asst-1";
    asst.source_kind = "assistant";
    asst.byte_start = 0;
    asst.byte_end = 13;
    asst.quote = "RX 6800 XT";
    asst.caveat.clear();
    asst.provenance = fact_provenance::assistant_inferred;
    const int64_t id2 = store.record_grounded_fact(scope, asst, 200, embed, &err);
    require(id2 > 0 && id2 != id1, "held assistant observation was not stored separately: " + err);

    auto history = store.get_fact_history(scope, "user", "preferred_gpu", &err);
    const memory_fact * held = nullptr;
    const memory_fact * authoritative = nullptr;
    for (const auto & f : history) {
        if (f.id == id2) held = &f;
        if (f.id == id1) authoritative = &f;
    }
    require(held != nullptr && !held->active_projection && held->valid_to == 0 &&
            held->conflict_reason.find("conflicts with fact") != std::string::npos,
            "lower-authority conflict was not held inactive with a reason");
    require(authoritative != nullptr && authoritative->valid_to == 0 &&
            authoritative->provenance == fact_provenance::user_asserted,
            "assistant prose closed or downgraded the user-asserted fact");

    // A higher-authority tool observation may replace it, preserving history.
    extracted_fact_candidate tool = user_fact;
    tool.object_value = "gfx1030";
    tool.source_id = "evt-tool-1";
    tool.source_kind = "tool";
    tool.byte_start = 4;
    tool.byte_end = 11;
    tool.quote = "gfx1030";
    tool.confidence = 0.95;
    tool.caveat.clear();
    tool.provenance = fact_provenance::tool_observed;
    const int64_t id3 = store.record_grounded_fact(scope, tool, 300, embed, &err);
    require(id3 > 0 && id3 != id1, "tool observation did not replace the user fact: " + err);

    history = store.get_fact_history(scope, "user", "preferred_gpu", &err);
    bool closed_original = false;
    for (const auto & f : history) {
        if (f.id == id1) {
            closed_original = f.valid_to == 300 && f.superseded_by == id3 &&
                    f.learned_at == 100 && f.valid_from == 100;
        }
    }
    require(closed_original, "temporal supersession did not preserve the closed row's history");

    // Exact normalized duplicate merges instead of creating a new version.
    extracted_fact_candidate dup = tool;
    dup.object_value = "  GFX1030 ";
    dup.source_id = "evt-tool-2";
    dup.byte_start = 20;
    dup.byte_end = 27;
    dup.quote = "GFX1030";
    const int64_t id4 = store.record_grounded_fact(scope, dup, 400, embed, &err);
    require(id4 == id3, "normalized duplicate created a new fact instead of merging");
    const auto merged_links = store.get_fact_sources(scope, id3, &err);
    require(merged_links.size() == 2, "merged duplicate did not retain both source links");
}

void test_fact_retrieval_priority(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem4.sqlite").string(), &err), "open failed: " + err);
    const memory_scope scope{"prof1", "conv4", "main"};

    auto make = [](const std::string & subject, const std::string & predicate,
                   const std::string & object, fact_provenance provenance,
                   const std::string & source, const std::string & caveat) {
        extracted_fact_candidate c;
        c.kind = fact_kind::fact;
        c.subject = subject;
        c.predicate = predicate;
        c.object_value = object;
        c.confidence = 0.9;
        c.source_id = source;
        c.source_kind = provenance == fact_provenance::tool_observed ? "tool"
                : provenance == fact_provenance::user_asserted ? "user" : "assistant";
        c.byte_start = 0;
        c.byte_end = object.size();
        c.quote = object;
        c.caveat = caveat;
        c.provenance = provenance;
        return c;
    };

    const int64_t user_id = store.record_grounded_fact(scope,
            make("build", "compiler", "clang", fact_provenance::user_asserted, "evt-u", "only on windows"),
            100, {}, &err);
    const int64_t asst_id = store.record_grounded_fact(scope,
            make("build", "linker", "lld", fact_provenance::assistant_inferred, "evt-a", ""),
            100, {}, &err);
    const int64_t tool_id = store.record_grounded_fact(scope,
            make("build", "flags", "-O2", fact_provenance::tool_observed, "evt-t", ""),
            100, {}, &err);
    const int64_t derived_id = store.record_grounded_fact(scope,
            make("build summary", "note", "clang", fact_provenance::derived_summary, "dream_1", ""),
            100, {}, &err);
    require(user_id > 0 && asst_id > 0 && tool_id > 0 && derived_id > 0, "retrieval fixture insert failed: " + err);

    const auto facts = store.retrieve_facts(scope, "build compiler", 4096, 200, {}, &err);
    require(err.empty() && !facts.empty(), "retrieval returned nothing: " + err);
    require(facts.front().id == user_id, "user assertion did not outrank lower-authority facts");

    bool saw_caveat = false;
    bool saw_derived = false;
    for (const auto & f : facts) {
        if (f.id == user_id) {
            require(f.caveat == "only on windows", "retrieval dropped the fact caveat");
            saw_caveat = true;
        }
        if (f.id == derived_id) saw_derived = true;
    }
    require(saw_caveat, "user fact missing from retrieval");
    require(!saw_derived, "derived note was not shadowed by its original");

    const std::string block = render_fact_block(facts);
    require(block.find("<memory_facts>") != std::string::npos &&
            block.find("caveat: only on windows") != std::string::npos,
            "rendered fact block lost the caveat");

    // Retrieval updates access salience.
    const auto again = store.retrieve_facts(scope, "build compiler", 4096, 300, {}, &err);
    require(!again.empty() && again.front().access_count == facts.front().access_count + 1,
            "retrieval did not update access salience");

    // A tight budget admits a bounded subset, never the whole table.
    const auto bounded = store.retrieve_facts(scope, "build compiler", 12, 400, {}, &err);
    require(bounded.size() < facts.size(), "token budget did not bound retrieval");
}

void test_quality_gated_dreaming_and_quiz(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem5.sqlite").string(), &err), "open failed: " + err);
    const memory_scope scope{"prof1", "conv5", "main"};

    // Consistent repeated hits pass the quality gate.
    for (int i = 0; i < 3; ++i) {
        require(store.record_episodic_hit(scope, "kv_prefix_miss", "timestamp in prefix", 100 + i, false, &err),
                "episodic hit failed");
    }
    const auto promoted = store.run_idle_dreaming(scope, 200, 3, &err);
    require(promoted.promoted_patterns == 1, "consistent pattern was not promoted: " + err);

    // A pattern that contradicts an active assertion is rejected, and the
    // authoritative row stays open.
    require(store.upsert_fact(scope, fact_kind::fact, "unimem_pattern", "port", "8080",
                    0.9, "seed", 300, false, &err) > 0, "seed fact failed");
    for (int i = 0; i < 3; ++i) {
        require(store.record_episodic_hit(scope, "port", "9090", 300 + i, false, &err),
                "contradicting hit failed");
    }
    const auto rejected = store.run_idle_dreaming(scope, 400, 3, &err);
    require(rejected.promoted_patterns == 0, "contradicted pattern was promoted");
    const auto port_history = store.get_fact_history(scope, "unimem_pattern", "port", &err);
    bool seed_open = false;
    for (const auto & f : port_history) {
        if (f.object_value == "8080" && f.valid_to == 0) seed_open = true;
        require(f.object_value != "9090", "contradicted pattern was written despite the gate");
    }
    require(seed_open, "quality gate closed the authoritative fact");

    // Self-quiz: a correct model answer raises the fact quality; a wrong one
    // is recorded as failed.
    extracted_fact_candidate editor;
    editor.kind = fact_kind::fact;
    editor.subject = "user";
    editor.predicate = "editor";
    editor.object_value = "vim";
    editor.confidence = 0.95;
    editor.source_id = "evt-user-editor";
    editor.source_kind = "user";
    editor.byte_end = 3;
    editor.quote = "vim";
    editor.caveat = "only on windows";
    editor.provenance = fact_provenance::user_asserted;
    const int64_t editor_id = store.record_grounded_fact(scope, editor, 500, {}, &err);
    require(editor_id > 0, "editor fact failed: " + err);

    const auto quiz = store.run_self_quiz_verified(scope, 600, 8,
            [](const self_quiz_request & request) {
                return quiz_fixture_answer(request, request.question.find("user editor") != std::string::npos
                        ? std::string("vim") : std::string("unknown"));
            }, {}, &err);
    require(err.empty() && quiz.asked > 0 && quiz.correct >= 1 && quiz.pass_rate > 0.0,
            "self-quiz did not score the correct answer");
    const auto editor_history = store.get_fact_history(scope, "user", "editor", &err);
    require(!editor_history.empty() && editor_history.front().quality > 0.0,
            "self-quiz did not update fact quality");

    // Experience retrieval ranks the semantically nearest trauma first.
    require(store.record_episodic_hit(scope, "oom_crash", "exceeded 16GB VRAM on kv cache", 700, true, &err),
            "trauma hit failed");
    const auto experience = store.retrieve_experience(scope, "VRAM out of memory during kv cache", 3, {}, &err);
    require(!experience.empty() && experience.front().pattern_key == "oom_crash" &&
            experience.front().is_trauma, "experience retrieval did not rank the trauma first");

    // Adapter dataset export: includes grounded facts and keeps the caveat.
    const std::string dataset_path = (tmp / "memory-adapter.jsonl").string();
    const size_t exported = store.export_adapter_dataset(scope, dataset_path, 800, &err);
    require(err.empty() && exported > 0, "adapter export failed: " + err);
    require(fs::exists(dataset_path) && fs::exists(dataset_path + ".manifest.json"),
            "adapter export did not write dataset and manifest");
    std::ifstream dataset_in(dataset_path);
    const std::string dataset((std::istreambuf_iterator<char>(dataset_in)), std::istreambuf_iterator<char>());
    require(dataset.find("caveat: only on windows") != std::string::npos,
            "adapter export dropped the fact caveat");
}

// 1161 - the automatic hierarchy is navigable and query-driven: a small
// budget stops at a summary, a large one reaches the raw record, and access
// history survives a rebuild.
void test_zoom_hierarchy_navigation(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem6.sqlite").string(), &err), "open failed: " + err);
    const memory_scope scope{"p6", "c6", "main"};

    require(store.upsert_fact(scope, fact_kind::fact, "sqlite", "journal",
            "WAL mode for durability", 0.9, "s1", 100, false, &err) > 0, "seed fact 1: " + err);
    require(store.upsert_fact(scope, fact_kind::fact, "vram", "limit",
            "16 GB on the RX 6800 XT", 0.9, "s2", 110, false, &err) > 0, "seed fact 2: " + err);
    require(store.upsert_fact(scope, fact_kind::fact, "build", "compiler",
            "MSVC 2022 with the ROCm HIP toolchain", 0.9, "s3", 120, false, &err) > 0, "seed fact 3: " + err);
    require(store.upsert_fact(scope, fact_kind::trauma, "restore", "failed",
            "SSD restore crashed with out-of-memory", 1.0, "s4", 130, true, &err) > 0, "seed trauma: " + err);

    const int64_t root = store.refresh_zoom_hierarchy(scope, 64, 200, &err);
    require(root > 0, "hierarchy refresh failed: " + err);
    const auto segments = store.zoom_in(scope, root, &err);
    require(!segments.empty(), "working state has no segments");
    size_t raws = 0;
    for (const auto & seg : segments) {
        require(seg.level == zoom_level::segment_summary, "root child is not a segment summary");
        for (const auto & gist : store.zoom_in(scope, seg.id, &err)) {
            require(gist.level == zoom_level::turn_gist, "segment child is not a turn gist");
            const auto raw = store.zoom_in(scope, gist.id, &err);
            require(raw.size() == 1 && raw.front().level == zoom_level::raw,
                    "gist did not expand to exactly one raw record");
            ++raws;
        }
    }
    require(raws == 4, "hierarchy lost a record: " + std::to_string(raws));
    require(store.verify_integrity(scope, &err), "zoom hierarchy failed integrity: " + err);

    // A small budget returns the coarse level only; a large one reaches raw.
    const auto small = store.zoom_query(scope, "SSD restore out-of-memory", 64, 300, &err);
    require(!small.empty(), "zoom query returned nothing");
    require(small.front().level == zoom_level::working_state, "a small budget skipped the working state");
    for (const auto & n : small) {
        require(n.level != zoom_level::raw, "a small budget already reached raw detail");
    }

    const auto large = store.zoom_query(scope, "SSD restore out-of-memory", 4096, 301, &err);
    bool saw_raw = false;
    std::set<int64_t> seen;
    for (const auto & n : large) {
        if (n.level == zoom_level::raw) saw_raw = true;
        if (n.parent_node_id != 0) {
            require(seen.count(n.parent_node_id) == 1, "zoom query returned a child before its parent");
        }
        seen.insert(n.id);
    }
    require(saw_raw, "a large budget never reached the raw record");
    std::printf("zoom query trace: budget=64 nodes=%zu ; budget=4096 nodes=%zu (raw records=%zu)\n",
            small.size(), large.size(), raws);

    // Repeated navigation raises access salience, and a rebuild carries it.
    store.zoom_query(scope, "SSD restore out-of-memory", 4096, 302, &err);
    const auto third = store.zoom_query(scope, "SSD restore out-of-memory", 4096, 303, &err);
    bool raised = false;
    for (const auto & n : third) {
        if (n.level == zoom_level::raw && n.content.find("SSD restore") != std::string::npos &&
                n.access_count >= 2) {
            raised = true;
        }
    }
    require(raised, "navigation did not raise access salience");
    require(store.refresh_zoom_hierarchy(scope, 64, 400, &err) > 0, "rebuild failed: " + err);
    const auto rebuilt = store.zoom_query(scope, "SSD restore out-of-memory", 4096, 401, &err);
    bool carried = false;
    for (const auto & n : rebuilt) {
        if (n.level == zoom_level::raw && n.content.find("SSD restore") != std::string::npos &&
                n.access_count >= 3) {
            carried = true; // 2 carried + 1 from this query
        }
    }
    require(carried, "access history was not carried across a hierarchy rebuild");

    // Scope isolation: another conversation sees none of these nodes.
    const auto foreign = store.zoom_query(memory_scope{"p6", "other-conversation", "main"}, "", 4096, 402, &err);
    require(foreign.empty(), "zoom nodes leaked across conversations");
}

// 1162/1184 - usage-weighted promotion into the working state and automatic
// trauma-stream injection.
void test_usage_promotion_and_trauma_stream(const fs::path & tmp) {
    memory_intelligence_store store;
    std::string err;
    require(store.open((tmp / "mem7.sqlite").string(), &err), "open failed: " + err);

    // 1184 - three incidents with different provenance and one ordinary fact.
    const memory_scope trauma_scope{"p7", "c7", "main"};
    const int64_t inferred = store.upsert_fact_with_metadata(trauma_scope, fact_kind::trauma,
            "gpu", "reset", "device lost during decode", 0.9, "a1", 100, 100, true,
            fact_provenance::assistant_inferred, "", 0.0, "", false, &err);
    const int64_t observed = store.upsert_fact_with_metadata(trauma_scope, fact_kind::trauma,
            "restore", "failed", "SSD restore crashed with out-of-memory", 0.9, "a2", 100, 100, true,
            fact_provenance::tool_observed, "", 0.0, "", false, &err);
    const int64_t asserted = store.upsert_fact_with_metadata(trauma_scope, fact_kind::trauma,
            "config", "invalid", "context size exceeds the model", 0.9, "a3", 100, 100, true,
            fact_provenance::user_asserted, "", 0.0, "", false, &err);
    const int64_t plain = store.upsert_fact(trauma_scope, fact_kind::fact,
            "build", "compiler", "MSVC 2022", 0.9, "s4", 100, false, &err);
    require(inferred > 0 && observed > 0 && asserted > 0 && plain > 0, "trauma fixture insert failed: " + err);

    // A query that matches nothing still carries the incidents: they are
    // injected into later prompt construction, not retrieved by relevance.
    const auto injected = store.retrieve_facts(trauma_scope, "completely unrelated zebra", 4096, 200, {}, &err);
    require(!injected.empty(), "trauma stream injected nothing");
    require(injected.front().id == observed, "trauma stream did not lead with the tool-observed incident");
    std::vector<int64_t> order;
    for (const auto & f : injected) {
        if (f.is_trauma) order.push_back(f.id);
    }
    require((order == std::vector<int64_t>{observed, asserted, inferred}),
            "trauma stream source priority is wrong");

    // The stream is capped: a budget that fits two incidents admits exactly
    // the two highest-priority ones, never all three and never none.
    const auto capped = store.retrieve_facts(trauma_scope, "completely unrelated zebra", 100, 201, {}, &err);
    std::vector<int64_t> capped_order;
    for (const auto & f : capped) {
        if (f.is_trauma) capped_order.push_back(f.id);
    }
    require((capped_order == std::vector<int64_t>{observed, asserted}),
            "trauma stream ignored its budget cap");

    // 1162 - usage-weighted salience: a control scope with no usage orders by
    // id, while a fact the runtime actually retrieved repeatedly outranks the
    // lower-id fact in a tight budget.
    const memory_scope control_scope{"p8", "c8", "main"};
    const int64_t control_low = store.upsert_fact(control_scope, fact_kind::fact,
            "scratch", "path", "temporary experiment directory", 0.9, "u1", 100, false, &err);
    store.upsert_fact(control_scope, fact_kind::fact,
            "cache", "path", "rolling KV snapshot directory", 0.9, "u2", 100, false, &err);
    const auto control = store.retrieve_facts(control_scope, "", 24, 150, {}, &err);
    require(!control.empty() && control.front().id == control_low,
            "control scope did not order by id before any usage");

    const memory_scope usage_scope{"p9", "c9", "main"};
    const int64_t unused = store.upsert_fact(usage_scope, fact_kind::fact,
            "scratch", "path", "temporary experiment directory", 0.9, "u1", 100, false, &err);
    const int64_t used = store.upsert_fact(usage_scope, fact_kind::fact,
            "cache", "path", "rolling KV snapshot directory", 0.9, "u2", 100, false, &err);
    require(unused > 0 && used > 0, "usage fixture insert failed: " + err);
    for (int i = 0; i < 3; ++i) {
        require(store.record_usage_salience(usage_scope, used, true, 200 + i, 0, 0.25, &err),
                "salience record failed: " + err);
    }
    const auto ranked = store.retrieve_facts(usage_scope, "", 24, 300, {}, &err);
    require(!ranked.empty() && ranked.front().id == used,
            "usage-weighted salience did not outrank the lower-id fact");

    // The unused fact falls out of the projection but stays archived.
    require(store.record_usage_salience(usage_scope, unused, false, 300, 86400, 0.75, &err),
            "demotion failed: " + err);
    require(store.refresh_zoom_hierarchy(usage_scope, 64, 400, &err) > 0, "hierarchy refresh failed: " + err);
    const auto projection = store.zoom_query(usage_scope, "", 4096, 401, &err);
    require(!projection.empty() && projection.front().level == zoom_level::working_state,
            "working-state projection missing");
    require(projection.front().content.find("rolling kv") != std::string::npos,
            "frequently used fact was not promoted into the working state");
    require(projection.front().content.find("temporary experiment") == std::string::npos,
            "unused fact stayed in the working-state projection");
    const auto archive = store.archive_get_as_of(usage_scope, 2000000, "", 50, &err);
    bool archived = false;
    for (const auto & f : archive) {
        if (f.id == unused) archived = true;
    }
    require(archived, "demoted fact left the archive");

    // 1162 - measured quality participates in selection too: a fact that
    // passed a self-quiz outranks an equally used one that failed, even
    // against its lower id in a tight budget.
    const memory_scope quality_scope{"p10", "c10", "main"};
    const int64_t weak = store.upsert_fact(quality_scope, fact_kind::fact,
            "alpha", "setting", "weak value", 0.9, "q1", 100, false, &err);
    const int64_t strong = store.upsert_fact(quality_scope, fact_kind::fact,
            "beta", "setting", "strong value", 0.9, "q2", 100, false, &err);
    require(weak > 0 && strong > 0, "quality fixture insert failed: " + err);
    const auto quiz = store.run_self_quiz_verified(quality_scope, 500, 8, [](const self_quiz_request & request) {
        return quiz_fixture_answer(request, request.question.find(" beta ") != std::string::npos ? std::string("strong value")
                                                           : std::string("wrong"));
    }, {}, &err);
    require(quiz.asked == 2 && quiz.correct == 1, "self-quiz did not score exactly one fact");
    const auto quality_ranked = store.retrieve_facts(quality_scope, "", 16, 600, {}, &err);
    require(quality_ranked.size() == 1 && quality_ranked.front().id == strong,
            "quality-gated selection did not prefer the quiz-passed fact");
}

} // namespace

int main() {
    try {
        const temp_dir_guard tmp("llama_rdna2_mem_safety_test");
        test_legacy_fact_learned_at_migration(tmp.dir);
        std::cout << "[PASS] Bitemporal legacy fact migration and tamper refusal\n";

        test_core_memory_and_tail_isolation(tmp.dir);
        std::cout << "[PASS] CoreMemory & tail-only isolation\n";

        test_mem0_graphiti_and_fork(tmp.dir);
        std::cout << "[PASS] Mem0 superseding, Graphiti as_of, fork_timeline\n";

        test_grounded_extraction();
        std::cout << "[PASS] Grounded two-phase extraction (source IDs, byte ranges, provenance, caveats)\n";

        test_grounded_consolidation(tmp.dir);
        std::cout << "[PASS] Grounded consolidation (priority supersession, held conflicts, exact links)\n";

        test_fact_retrieval_priority(tmp.dir);
        std::cout << "[PASS] Priority/caveat retrieval, derived-note shadowing, bounded budget\n";

        test_quality_gated_dreaming_and_quiz(tmp.dir);
        std::cout << "[PASS] Quality-gated dreaming, self-quiz, experience retrieval, adapter export\n";

        test_zoom_salience_knapsack_rampart(tmp.dir);
        std::cout << "[PASS] Zoom tree, salience promotion/demotion, Knapsack, RAMPART\n";

        test_zoom_hierarchy_navigation(tmp.dir);
        std::cout << "[PASS] Automatic zoom hierarchy, budgeted query navigation, carried access history\n";

        test_usage_promotion_and_trauma_stream(tmp.dir);
        std::cout << "[PASS] Usage-weighted working-state promotion, archive retention, trauma stream\n";

        test_dreaming_metaplan_merkle_vault_taint_orders(tmp.dir);
        std::cout << "[PASS] Dreaming, MetaPlan persistence, Merkle tamper, Vault, Taint, Standing Orders\n";

        test_unimem_handoff_and_dmem(tmp.dir);
        std::cout << "[PASS] UniMem consolidation handoff, parametric adapter registry, D-Mem gate\n";

        test_ttpe_gbnf_ast_vigil_crepair_breaker();
        std::cout << "[PASS] TTPE, GBNF trie, AST/Schema/VIGIL, CRepair, TwoKeyGate, LoopCircuitBreaker\n";

        test_datalog_dpll_formal_verifier();
        std::cout << "[PASS] Stratified Datalog, DPLL SAT/UNSAT, FormalToolVerifier (Springdrift)\n";

        test_agent_os_primitives_ledger_prefix();
        std::cout << "[PASS] AGoT, SPIRAL MCTS, OmegaClaw/NAL, PIVOT, TokenSpeedFSM, AgentLedger, PrefixDiagnostics\n";

        std::cout << "ALL MEMORY & AGENT SAFETY INTELLIGENCE TESTS PASSED\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "FAILED: " << ex.what() << "\n";
        return 1;
    }
}
