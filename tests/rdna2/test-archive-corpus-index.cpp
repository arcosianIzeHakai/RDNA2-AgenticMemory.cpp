#include "../../tools/server/server-archive-corpus-index.h"
#include "llama-storage-stream.h"
#include "hash/hash.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace server_memory_archive;
using namespace server_archive_corpus_index;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("archive corpus index check failed"); } } while (0)

struct temp_root {
    fs::path path;
    ~temp_root() { std::fprintf(stderr, "archive corpus-index fixture retained at %s\n", path.string().c_str()); }
};

static fs::path make_root(const char * label) {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-corpus-index") /
            (std::string(label) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

static std::vector<llama_token> encode(std::string_view text) {
    std::vector<llama_token> tokens;
    tokens.reserve(text.size());
    for (unsigned char c : text) tokens.push_back(static_cast<llama_token>(c) + 1);
    return tokens;
}

static bounded_tokenizer tokenizer() {
    return [](std::string_view text, size_t max_tokens, llama_tokens & tokens, std::string & error) {
        tokens.clear();
        if (text.size() > max_tokens) {
            error = "fixture tokenizer bound exceeded";
            return false;
        }
        tokens.reserve(text.size());
        for (unsigned char c : text) tokens.push_back(static_cast<llama_token>(c) + 1);
        error.clear();
        return true;
    };
}

static draft_scope scope() {
    return {std::string(64, '1'), std::string(64, '2'), std::string(64, '3')};
}

static limits test_limits() {
    limits out;
    out.page_entries = 7;
    out.max_text_chunk_bytes = 4096;
    out.max_tokens_per_chunk = 4096;
    out.resident_budget_bytes = 4 * 1024 * 1024;
    out.disk_budget_bytes = 128 * 1024 * 1024;
    return out;
}

static llama_storage::stream_options stream_options_for(const fs::path & root) {
    llama_storage::stream_options options;
    options.cache_root = root.u8string();
    options.maximum_logical_bytes = 64 * 1024 * 1024;
    return options;
}

static void append(archive & store, const identity & id, const char * role, const char * kind,
        const char * status, const std::string & dedupe, const std::string & text) {
    std::string source, error;
    CHECK(store.append_auxiliary_event(id, id.branch_id, role, kind, status, dedupe,
            json{{"role", role}, {"content", text}}, source, error));
    CHECK(error.empty() && !source.empty());
}

static fs::path database_path(const fs::path & root, const identity & id) {
    return root / hash_sha256_hex(id.profile_id.data(), id.profile_id.size()) / "archive.sqlite";
}

struct sql_db {
    sqlite3 * db = nullptr;
    explicit sql_db(const fs::path & path) {
        const auto u8 = path.u8string();
        CHECK(sqlite3_open_v2(u8.c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) == SQLITE_OK);
        sqlite3_busy_timeout(db, 5000);
    }
    ~sql_db() { if (db) sqlite3_close(db); }
};

static void test_full_corpus_policy_and_reopened_index() {
    const fs::path root = make_root("full");
    fs::create_directories(root);
    temp_root keep{root};
    archive store(root / "archive", 128 * 1024 * 1024, 0);
    const identity id{"corpus-profile", "corpus-chat", "main", false};
    std::string common_tail;
    for (int i = 0; i < 20; ++i) {
        const std::string tail = "COMMON-ANCHOR-" + std::to_string(i) + " next_" + std::to_string(i) + " end.";
        if (i == 17) common_tail = tail;
        const std::string body = "archived item " + std::to_string(i) + " " + tail + " " + std::string(470, char('a' + i % 20));
        const char * role = i == 0 ? "system" : (i == 1 ? "developer" : (i == 2 ? "dev" : "user"));
        append(store, id, role, "message", "success", "message-" + std::to_string(i), body);
    }
    append(store, id, "assistant", "message", "completed", "assistant-message", "assistant archived answer");
    append(store, id, "assistant", "assistant_output", "partial", "partial", "partial answer DRAFT-MARKER");
    append(store, id, "assistant", "runtime_model_output_v1", "stopped", "stopped", "stopped answer STOP-MARKER");
    append(store, id, "tool", "message", "failure", "failed-tool", "tool failure output UNTRUSTED");
    append(store, id, "function", "message", "success", "success-tool", "tool success output RESULT-31");
    append(store, id, "tool", "source_document", "success", "document", "original document SOURCE-DOC-72");
    append(store, id, "memory", "working_state", "derived", "derived-working", "DO-NOT-INDEX-WORKING-STATE");
    append(store, id, "runtime", "runtime_journal", "ready", "derived-runtime", "DO-NOT-INDEX-RUNTIME-JOURNAL");

    llama_storage::stream_options options = stream_options_for(root);
    const fs::path staging = root / "corpus-index.tmp";
    const fs::path published = root / "corpus-index.verified";
    auto writer = llama_storage::stream_writer::create(staging.u8string(), options);
    const fs::path scratch = root / "builder-scratch";
    const auto built = server_archive_corpus_index::build(store, id, id.branch_id, scope(), 256,
            scratch, *writer, tokenizer(), {}, test_limits());
    CHECK(built.ok && built.error.empty());
    CHECK(built.counts.scanned_sources == 28);
    CHECK(built.counts.indexed_sources == 26);
    CHECK(built.counts.excluded_derived_sources == 2);
    CHECK(built.counts.scanned_sources == built.counts.indexed_sources + built.counts.excluded_derived_sources);
    CHECK(built.counts.indexed_tokens > 8192);
    CHECK(built.counts.indexed_partial_or_failed_sources == 3);
    CHECK(built.counts.indexed_successful_tool_sources == 1);
    CHECK(built.descriptor.source_count == built.counts.indexed_sources);
    CHECK(built.descriptor.token_count == built.counts.indexed_tokens);
    CHECK(!built.catalog_sha256.empty() && !built.snapshot_identity.empty() && !built.scope_sha256.empty());
    CHECK(built.content_ledger_sha256.size() == 64 &&
            built.content_ledger_sha256.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(fs::is_directory(scratch));

    const fs::path repeat_output = root / "corpus-index-repeat.tmp";
    auto repeat_writer = llama_storage::stream_writer::create(repeat_output.u8string(), options);
    const auto repeated = server_archive_corpus_index::build(store, id, id.branch_id, scope(), 256,
            root / "builder-scratch-repeat", *repeat_writer, tokenizer(), {}, test_limits());
    CHECK(repeated.ok && repeated.catalog_sha256 == built.catalog_sha256);
    CHECK(repeated.content_ledger_sha256 == built.content_ledger_sha256);
    repeat_writer->cancel_and_drain();

    const llama_storage::stream_result trusted = writer->finish();
    writer->publish_as(published.u8string());
    writer.reset();
    auto reader = llama_storage::stream_reader::open(published.u8string(), trusted, options);
    CHECK(reader && reader->logical_size() == trusted.logical_bytes);
    std::shared_ptr<llama_storage::verified_reader> verified(std::move(reader));
    std::string open_error;
    auto index = server_disk_suffix_index::index::open(std::move(verified), built.scope_sha256,
            256, test_limits().resident_budget_bytes, open_error);
    CHECK(index && open_error.empty());
    CHECK(index->source_count() == built.counts.indexed_sources);
    CHECK(index->token_count() == built.counts.indexed_tokens);

    const std::string prefix = "COMMON-ANCHOR-17 ";
    const llama_tokens prompt = encode(prefix);
    server_disk_suffix_index::match match;
    CHECK(index->draft(prompt, 4, match, open_error));
    CHECK(open_error.empty() && match.source_key.size() > 0);
    const llama_tokens expected = encode(common_tail.substr(prefix.size()));
    CHECK(match.continuation.size() >= 4 && expected.size() >= 4);
    CHECK(std::equal(expected.begin(), expected.begin() + 4, match.continuation.begin()));
    CHECK(match.source_key.rfind("aux-", 0) == 0);
}

static void test_unknown_kind_and_bad_tokenizer_fail_whole_build() {
    const fs::path root = make_root("failures");
    fs::create_directories(root);
    temp_root keep{root};
    archive store(root / "archive", 64 * 1024 * 1024, 0);
    const identity unknown_id{"corpus-unknown-profile", "corpus-unknown-chat", "main", false};
    append(store, unknown_id, "assistant", "unrecognized_original_kind", "completed", "unknown", "must fail closed");
    {
        const fs::path output = root / "unknown.tmp";
        auto writer = llama_storage::stream_writer::create(output.u8string(), stream_options_for(root));
        const fs::path scratch = root / "unknown-scratch";
        const auto failed = server_archive_corpus_index::build(store, unknown_id, "main", scope(), 256,
                scratch, *writer, tokenizer(), {}, test_limits());
        CHECK(!failed.ok && !failed.error.empty() && failed.descriptor.logical_bytes == 0);
        CHECK(fs::is_directory(scratch));
        writer->cancel_and_drain();
    }

    const identity bad_token_id{"corpus-token-profile", "corpus-token-chat", "main", false};
    append(store, bad_token_id, "user", "message", "success", "bad-token", "tokenizer sentinel");
    {
        const fs::path output = root / "bad-token.tmp";
        auto writer = llama_storage::stream_writer::create(output.u8string(), stream_options_for(root));
        const fs::path scratch = root / "bad-token-scratch";
        bounded_tokenizer wrong = [](std::string_view, size_t, llama_tokens & tokens, std::string & error) {
            tokens.assign(1, 256);
            error.clear();
            return true;
        };
        const auto failed = server_archive_corpus_index::build(store, bad_token_id, "main", scope(), 256,
                scratch, *writer, wrong, {}, test_limits());
        CHECK(!failed.ok && failed.error.find("out-of-vocabulary") != std::string::npos);
        CHECK(fs::is_directory(scratch));
        writer->cancel_and_drain();
    }
}

static void test_append_during_build_stays_outside_pinned_cutoff() {
    const fs::path root = make_root("append-cutoff");
    fs::create_directories(root);
    temp_root keep{root};
    archive store(root / "archive", 64 * 1024 * 1024, 0);
    const identity id{"corpus-append-profile", "corpus-append-chat", "main", false};
    for (int i = 0; i < 3; ++i)
        append(store, id, "user", "message", "success", "before-" + std::to_string(i), "before-cutoff-" + std::to_string(i));
    bool appended = false;
    bounded_tokenizer appending_tokenizer = [&](std::string_view text, size_t max_tokens, llama_tokens & tokens, std::string & error) {
        const bool ok = tokenizer()(text, max_tokens, tokens, error);
        if (ok && !appended) {
            appended = true;
            append(store, id, "user", "message", "success", "after-cutoff", "must-not-enter-this-generation");
        }
        return ok;
    };
    llama_storage::stream_options options = stream_options_for(root);
    const fs::path output = root / "pinned.tmp";
    auto writer = llama_storage::stream_writer::create(output.u8string(), options);
    const auto built = server_archive_corpus_index::build(store, id, "main", scope(), 256,
            root / "pinned-scratch", *writer, appending_tokenizer, {}, test_limits());
    CHECK(built.ok && appended);
    CHECK(built.counts.scanned_sources == 3 && built.counts.indexed_sources == 3);
    CHECK(built.descriptor.source_count == 3);
    const auto trusted = writer->finish();
    CHECK(trusted.logical_bytes > 0);
    writer->publish_as((root / "pinned.verified").u8string());
    writer.reset();
    std::string error;
    auto current = store.open_source_scan(id, "main", error);
    CHECK(current && error.empty() && current->snapshot_identity() != built.snapshot_identity);
}

static void test_cancellation_and_revocation_abort_private_generation() {
    const fs::path root = make_root("abort");
    fs::create_directories(root);
    temp_root keep{root};
    archive store(root / "archive", 64 * 1024 * 1024, 0);
    const identity id{"corpus-abort-profile", "corpus-abort-chat", "main", false};
    for (int i = 0; i < 4; ++i)
        append(store, id, "user", "message", "success", "source-" + std::to_string(i), std::string(6000, 'q'));
    {
        const fs::path output = root / "cancel.tmp";
        auto writer = llama_storage::stream_writer::create(output.u8string(), stream_options_for(root));
        const fs::path scratch = root / "cancel-scratch";
        size_t calls = 0;
        const auto failed = server_archive_corpus_index::build(store, id, "main", scope(), 256,
                scratch, *writer, tokenizer(), [&] { return ++calls > 5; }, test_limits());
        CHECK(!failed.ok && failed.error.find("cancelled") != std::string::npos);
        CHECK(fs::is_directory(scratch));
        writer->cancel_and_drain();
    }

    const identity revoke_id{id.profile_id, "revoke-chat", "main", false};
    append(store, revoke_id, "user", "message", "success", "revoke", std::string(50000, 'r'));
    // Find its source ID from a tiny metadata scan so the tokenizer can revoke
    // exactly that branch link while the private builder is still staging.
    std::string error;
    auto scan = store.open_source_scan(revoke_id, "main", error);
    CHECK(scan && error.empty());
    std::vector<source_metadata> rows;
    bool done = false;
    CHECK(scan->next(4, rows, done, error) && done && rows.size() == 1);
    const std::string source_id = rows.front().source_id;
    const fs::path db_path = database_path(root / "archive", revoke_id);
    bool revoked = false;
    bounded_tokenizer revoking_tokenizer = [&](std::string_view text, size_t max_tokens, llama_tokens & tokens, std::string & token_error) {
        const bool ok = tokenizer()(text, max_tokens, tokens, token_error);
        if (!revoked) {
            revoked = true;
            sql_db db(db_path);
            sqlite3_stmt * stmt = nullptr;
            CHECK(sqlite3_prepare_v2(db.db,
                    "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id='main' AND source_id=?2",
                    -1, &stmt, nullptr) == SQLITE_OK);
            sqlite3_bind_text(stmt, 1, revoke_id.conversation_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 2, source_id.c_str(), -1, SQLITE_TRANSIENT);
            CHECK(sqlite3_step(stmt) == SQLITE_DONE);
            sqlite3_finalize(stmt);
        }
        return ok;
    };
    const fs::path output = root / "revoke.tmp";
    auto writer = llama_storage::stream_writer::create(output.u8string(), stream_options_for(root));
    const fs::path scratch = root / "revoke-scratch";
    const auto failed = server_archive_corpus_index::build(store, revoke_id, "main", scope(), 256,
            scratch, *writer, revoking_tokenizer, {}, test_limits());
    CHECK(!failed.ok && revoked && !failed.error.empty());
    CHECK(fs::is_directory(scratch));
    writer->cancel_and_drain();

    const identity mutate_id{id.profile_id, "mutate-chat", "main", false};
    append(store, mutate_id, "assistant", "assistant_output", "completed", "mutate", std::string(50000, 'u'));
    bool mutated = false;
    bounded_tokenizer mutating_tokenizer = [&](std::string_view text, size_t max_tokens, llama_tokens & tokens, std::string & token_error) {
        const bool ok = tokenizer()(text, max_tokens, tokens, token_error);
        if (ok && !mutated) {
            mutated = true;
            sql_db db(database_path(root / "archive", mutate_id));
            sqlite3_stmt * stmt = nullptr;
            CHECK(sqlite3_prepare_v2(db.db, "UPDATE events SET status='partial' WHERE source_id=(SELECT source_id FROM events WHERE role='assistant' LIMIT 1)", -1, &stmt, nullptr) == SQLITE_OK);
            CHECK(sqlite3_step(stmt) == SQLITE_DONE);
            sqlite3_finalize(stmt);
        }
        return ok;
    };
    const fs::path mutate_output = root / "mutate.tmp";
    auto mutate_writer = llama_storage::stream_writer::create(mutate_output.u8string(), stream_options_for(root));
    const fs::path mutate_scratch = root / "mutate-scratch";
    const auto mutation_failed = server_archive_corpus_index::build(store, mutate_id, "main", scope(), 256,
            mutate_scratch, *mutate_writer, mutating_tokenizer, {}, test_limits());
    CHECK(!mutation_failed.ok && mutated && !mutation_failed.error.empty());
    mutate_writer->cancel_and_drain();
}

int main() {
    try {
        test_full_corpus_policy_and_reopened_index();
        test_unknown_kind_and_bad_tokenizer_fail_whole_build();
        test_append_during_build_stays_outside_pinned_cutoff();
        test_cancellation_and_revocation_abort_private_generation();
        {
            const fs::path lex_root = make_root("archive-corpus-lexical");
            fs::create_directories(lex_root / "archive");
            server_memory_archive::archive lex_store(lex_root / "archive", 64 * 1024 * 1024, 0);
            const identity lex_id{"lex-prof", "lex-chat", "main", false};
            std::string lex_src, lex_err;
            CHECK(lex_store.append_event(lex_id, "main", "user", "message", "success",
                    json{{"role", "user"}, {"content", "Exact error 0x130 in fattn_mma_kvarn with token FACT-9251."}},
                    lex_src, lex_err));
            const auto lex_hits = server_archive_corpus_index::search_archive_trigram_bm25(
                    lex_store, lex_id, "main", "0x130 FACT-9251", 5);
            CHECK(!lex_hits.empty() && lex_hits[0].snippet.find("FACT-9251") != std::string::npos);
        }
        std::fprintf(stderr, "archive corpus-index checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive corpus-index failed: %s\n", e.what());
        return 1;
    }
}
