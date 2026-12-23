#include "../../tools/server/server-memory-archive.h"
#include "hash/hash.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <sqlite3.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using server_memory_archive::archive;
using server_memory_archive::identity;
using server_memory_archive::json;
using server_memory_archive::source_metadata;

static uint64_t checks = 0;
#define CHECK(x)                                                             \
    do {                                                                     \
        ++checks;                                                            \
        if (!(x)) {                                                          \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);             \
            throw std::runtime_error("archive index manifest check failed"); \
        }                                                                    \
    } while (0)

struct temp_root {
    fs::path path;

    ~temp_root() { std::fprintf(stderr, "archive index manifest fixture retained at %s\n", path.string().c_str()); }
};

static fs::path make_root(const char * label) {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-index-manifest") /
           (std::string(label) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

struct sha256_builder {
    sha256_t state{};

    sha256_builder() { sha256_init(&state); }

    void bytes(const void * data, size_t size) {
        if (size) {
            sha256_update(&state, static_cast<const unsigned char *>(data), size);
        }
    }

    void integer(uint64_t value) {
        std::array<unsigned char, 8> little{};
        for (unsigned i = 0; i < little.size(); ++i) {
            little[i] = static_cast<unsigned char>(value >> (8 * i));
        }
        bytes(little.data(), little.size());
    }

    void field(const std::string & value) {
        integer(value.size());
        bytes(value.data(), value.size());
    }

    std::string finish() {
        std::array<unsigned char, 32> digest{};
        sha256_final(&state, digest.data());
        static constexpr char hex[] = "0123456789abcdef";
        std::string           result(64, '0');
        for (size_t i = 0; i < digest.size(); ++i) {
            result[2 * i]     = hex[digest[i] >> 4];
            result[2 * i + 1] = hex[digest[i] & 15];
        }
        return result;
    }
};

static std::vector<source_metadata> drain(server_memory_archive::source_scan & scan) {
    std::vector<source_metadata> all;
    bool                         done = false;
    std::string                  error;
    while (!done) {
        std::vector<source_metadata> page;
        CHECK(scan.next(2, page, done, error));
        CHECK(error.empty());
        CHECK(page.size() <= 2);
        all.insert(all.end(), page.begin(), page.end());
    }
    return all;
}

static std::string catalog_hash(const std::vector<source_metadata> & rows) {
    sha256_builder hash;
    hash.field("archive-source-catalog-v1");
    for (const auto & row : rows) {
        hash.field(row.source_id);
        hash.field(row.role);
        hash.field(row.kind);
        hash.field(row.status);
        hash.field(row.payload_sha256);
        hash.integer(row.raw_bytes);
    }
    hash.integer(rows.size());
    return hash.finish();
}

static std::string test_hash(const std::string & text) {
    return hash_sha256_hex(text.data(), text.size());
}

struct pinned_catalog {
    std::unique_ptr<server_memory_archive::source_scan> scan;
    std::string                                         snapshot;
    std::string                                         catalog;
    std::vector<source_metadata>                        rows;
};

static pinned_catalog open_catalog(archive & store, const identity & id, const std::string & branch) {
    std::string error;
    auto        scan = store.open_source_scan(id, branch, error);
    CHECK(scan && error.empty());
    pinned_catalog result;
    result.snapshot = scan->snapshot_identity();
    result.rows     = drain(*scan);
    result.catalog  = catalog_hash(result.rows);
    result.scan     = std::move(scan);
    return result;
}

static std::string manifest_payload(const std::string & snapshot,
                                    const std::string & catalog,
                                    const std::string & marker) {
    return json{
        { "format",            "test-index-v1" },
        { "file_id",           test_hash(marker).substr(0, 32) },
        { "snapshot_identity", snapshot        },
        { "catalog_sha256",    catalog         },
        { "marker",            marker          }
    }.dump();
}

static std::string manifest_generation(const std::string & owner, const std::string & catalog,
                                       const std::string & snapshot, const std::string & payload) {
    sha256_builder hash;
    hash.field("memory-archive-source-index-manifest-v1");
    hash.field(owner); hash.field(catalog); hash.field(snapshot); hash.field(payload);
    return hash.finish();
}

static void register_test_file(archive & store, const identity & id, const std::string & owner,
                              const std::string & payload) {
    const auto doc = json::parse(payload);
    const auto file_id = doc.at("file_id").get<std::string>();
    const auto generation = manifest_generation(owner, doc.at("catalog_sha256").get<std::string>(),
        doc.at("snapshot_identity").get<std::string>(), payload);
    std::string error;
    CHECK(store.begin_source_index_build(id, id.branch_id, owner, file_id, error));
    CHECK(error.empty());
    CHECK(store.record_source_index_file_ready(id, id.branch_id, owner, file_id, generation,
        { "fixture-volume", "fixture-file-" + file_id }, 1234, error));
    CHECK(error.empty());
}

static void test_publish_get_and_frontier() {
    const fs::path root = make_root("publish");
    temp_root      cleanup{ root };
    archive        store(root, 64 * 1024 * 1024, 0);
    identity       id{ "manifest-profile", "manifest-chat", "main", false };
    const auto     captured =
        store.capture_messages(id, json::array({
                                       { { "role", "system" },    { "content", "manifest setup" }           },
                                       { { "role", "user" },      { "content", "manifest original source" } },
                                       { { "role", "assistant" }, { "content", "manifest answer" }          },
    }));
    CHECK(captured.enabled && captured.error.empty());
    id.branch_id = captured.branch_id;

    uint64_t    admission_remaining = 0;
    std::string error;
    CHECK(store.source_index_admission_remaining(id, admission_remaining, error));
    CHECK(error.empty() && admission_remaining > 0);

    auto first = open_catalog(store, id, id.branch_id);
    CHECK(first.rows.size() == 3);
    auto finder = store.open_source_scan(id, id.branch_id, error);
    CHECK(finder && error.empty());
    source_metadata found_row;
    bool            found = false;
    CHECK(finder->find(first.rows[1].source_id, found_row, found, error));
    CHECK(error.empty() && found && found_row.source_id == first.rows[1].source_id &&
          found_row.payload_sha256 == first.rows[1].payload_sha256);
    const std::string absent_source = "evt-" + test_hash("definitely-absent-source");
    CHECK(finder->find(absent_source, found_row, found, error));
    CHECK(error.empty() && !found && found_row.source_id.empty());
    std::vector<source_metadata> first_page;
    bool                         page_done = false;
    CHECK(finder->next(1, first_page, page_done, error));
    CHECK(error.empty() && first_page.size() == 1 && first_page.front().source_id == first.rows.front().source_id);
    const auto  owner   = test_hash("stable-index-owner");
    const auto  payload = manifest_payload(first.snapshot, first.catalog, "generation-one");
    std::string generation;
    register_test_file(store, id, owner, payload);
    CHECK(store.publish_source_index_manifest(*first.scan, owner, first.catalog, payload, generation, error));
    CHECK(error.empty() && generation.size() == 64);

    std::string loaded, loaded_generation;
    CHECK(store.get_source_index_manifest(id, id.branch_id, owner, loaded, loaded_generation, error));
    CHECK(error.empty() && loaded == payload && loaded_generation == generation);
    std::string idempotent;
    CHECK(store.publish_source_index_manifest(*first.scan, owner, first.catalog, payload, idempotent, error));
    CHECK(error.empty() && idempotent == generation);

    auto after_manifest = open_catalog(store, id, id.branch_id);
    CHECK(after_manifest.snapshot == first.snapshot);
    CHECK(after_manifest.rows.size() == first.rows.size());

    const auto conflicting_payload = manifest_payload(first.snapshot, first.catalog, "different-bytes");
    CHECK(!store.publish_source_index_manifest(*first.scan, owner, first.catalog, conflicting_payload, idempotent,
                                               error));
    CHECK(!error.empty() && idempotent.empty());
    CHECK(!store.get_source_index_manifest(id, id.branch_id, test_hash("another-owner"), loaded, loaded_generation,
                                           error));
    CHECK(!error.empty() && loaded.empty() && loaded_generation.empty());

    std::string appended, append_error;
    CHECK(store.append_event(id, id.branch_id, "assistant", "assistant_output", "completed",
                             json{
                                 { "role",    "assistant"                   },
                                 { "content", "append after pinned catalog" }
    },
                             appended, append_error));
    CHECK(append_error.empty() && !appended.empty());
    CHECK(store.get_source_index_manifest(id, id.branch_id, owner, loaded, loaded_generation, error));
    CHECK(error.empty() && loaded == payload && loaded_generation == generation);

    auto newer = open_catalog(store, id, id.branch_id);
    CHECK(newer.rows.size() == first.rows.size() + 1);
    const auto  newer_payload = manifest_payload(newer.snapshot, newer.catalog, "generation-two");
    std::string newer_generation;
    register_test_file(store, id, owner, newer_payload);
    CHECK(
        store.publish_source_index_manifest(*newer.scan, owner, newer.catalog, newer_payload, newer_generation, error));
    CHECK(error.empty() && newer_generation != generation);
    CHECK(!store.publish_source_index_manifest(*first.scan, owner, first.catalog, payload, idempotent, error));
    CHECK(!error.empty());
    CHECK(store.get_source_index_manifest(id, id.branch_id, owner, loaded, loaded_generation, error));
    CHECK(error.empty() && loaded == newer_payload && loaded_generation == newer_generation);

    std::fprintf(stderr, "archive index manifest frontier checks=%llu\n", static_cast<unsigned long long>(checks));
}

static void test_fail_closed_and_revocation() {
    const fs::path root = make_root("revoke");
    temp_root      cleanup{ root };
    archive        store(root, 64 * 1024 * 1024, 0);
    identity       id{ "manifest-revoke-profile", "manifest-revoke-chat", "main", false };
    const auto     captured =
        store.capture_messages(id, json::array({
                                       { { "role", "user" }, { "content", "manifest revocation source" } },
    }));
    CHECK(captured.enabled && captured.error.empty() && !captured.source_ids.empty());
    id.branch_id     = captured.branch_id;
    const auto owner = test_hash("revocation-owner");

    auto        catalog = open_catalog(store, id, id.branch_id);
    std::string generation, error;
    auto        bad_hash = catalog.catalog;
    bad_hash[0]          = bad_hash[0] == '0' ? '1' : '0';
    CHECK(!store.publish_source_index_manifest(*catalog.scan, owner, bad_hash,
                                               manifest_payload(catalog.snapshot, bad_hash, "bad-catalog"), generation,
                                               error));
    CHECK(error.find("catalog") != std::string::npos && generation.empty());
    CHECK(catalog.scan->snapshot_identity().empty());

    auto valid_catalog = open_catalog(store, id, id.branch_id);
    CHECK(valid_catalog.snapshot == catalog.snapshot && valid_catalog.catalog == catalog.catalog);
    const auto valid_payload = manifest_payload(valid_catalog.snapshot, valid_catalog.catalog, "valid");
    CHECK(!store.publish_source_index_manifest(*valid_catalog.scan, owner, valid_catalog.catalog, "{bad json",
                                               generation, error));
    CHECK(error.find("JSON") != std::string::npos && generation.empty());
    CHECK(valid_catalog.scan->snapshot_identity() == valid_catalog.snapshot);
    CHECK(!store.publish_source_index_manifest(*valid_catalog.scan, owner, valid_catalog.catalog,
                                               std::string(32 * 1024 + 1, ' '), generation, error));
    CHECK(error.find("oversized") != std::string::npos && generation.empty());
    CHECK(valid_catalog.scan->snapshot_identity() == valid_catalog.snapshot);
    std::string too_deep = manifest_payload(valid_catalog.snapshot, valid_catalog.catalog, "depth");
    const auto  marker   = too_deep.find("\"marker\":\"depth\"");
    CHECK(marker != std::string::npos);
    too_deep.replace(marker, std::string("\"marker\":\"depth\"").size(),
                     "\"marker\":" + std::string(65, '[') + "0" + std::string(65, ']'));
    CHECK(!store.publish_source_index_manifest(*valid_catalog.scan, owner, valid_catalog.catalog, too_deep, generation,
                                               error));
    CHECK(error.find("nesting bound") != std::string::npos && generation.empty());
    CHECK(valid_catalog.scan->snapshot_identity() == valid_catalog.snapshot);
    register_test_file(store, id, owner, valid_payload);
    CHECK(store.publish_source_index_manifest(*valid_catalog.scan, owner, valid_catalog.catalog, valid_payload,
                                              generation, error));
    CHECK(error.empty());
    std::string loaded, loaded_generation;

    auto stale      = open_catalog(store, id, id.branch_id);
    auto stale_find = store.open_source_scan(id, id.branch_id, error);
    CHECK(stale_find && error.empty());
    const auto database = root / test_hash(id.profile_id) / "archive.sqlite";
    sqlite3 *  raw      = nullptr;
    CHECK(sqlite3_open_v2(database.u8string().c_str(), &raw, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) ==
          SQLITE_OK);
    sqlite3_stmt * remove = nullptr;
    CHECK(sqlite3_prepare_v2(
              raw, "DELETE FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2 AND source_id=?3", -1,
              &remove, nullptr) == SQLITE_OK);
    CHECK(sqlite3_bind_text(remove, 1, id.conversation_id.data(), static_cast<int>(id.conversation_id.size()),
                            SQLITE_TRANSIENT) == SQLITE_OK);
    CHECK(sqlite3_bind_text(remove, 2, id.branch_id.data(), static_cast<int>(id.branch_id.size()), SQLITE_TRANSIENT) ==
          SQLITE_OK);
    CHECK(sqlite3_bind_text(remove, 3, captured.source_ids.front().data(),
                            static_cast<int>(captured.source_ids.front().size()), SQLITE_TRANSIENT) == SQLITE_OK);
    CHECK(sqlite3_step(remove) == SQLITE_DONE && sqlite3_changes(raw) == 1);
    sqlite3_finalize(remove);
    sqlite3_close(raw);

    source_metadata revoked_row;
    bool            revoked_found = false;
    CHECK(!stale_find->find(captured.source_ids.front(), revoked_row, revoked_found, error));
    CHECK(!error.empty() && !revoked_found && revoked_row.source_id.empty());

    CHECK(!store.publish_source_index_manifest(*stale.scan, owner, stale.catalog,
                                               manifest_payload(stale.snapshot, stale.catalog, "stale"), generation,
                                               error));
    CHECK(!error.empty() && generation.empty());
    CHECK(!store.get_source_index_manifest(id, id.branch_id, owner, loaded, loaded_generation, error));
    CHECK(!error.empty());
    std::fprintf(stderr, "archive index manifest validation checks=%llu\n", static_cast<unsigned long long>(checks));
}

int main() {
    try {
        test_publish_get_and_frontier();
        test_fail_closed_and_revocation();
        std::fprintf(stderr, "archive index manifest checks passed: %llu\n", static_cast<unsigned long long>(checks));
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive index manifest failed after %llu checks: %s\n",
                     static_cast<unsigned long long>(checks), e.what());
        return 1;
    }
}
