#include "server-memory-intelligence.h"
#include "server-memory-mirror-publication.h"
#include "sqlite3.h"
#include <cstdio>
#include <stdexcept>
#include <set>
namespace fs = std::filesystem;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::string(#x) + " at " + std::to_string(__LINE__)); } while (0)
int main(int argc, char ** argv) {
    try {
        CHECK(argc == 2);
        const auto root = fs::u8path(argv[1]) / ("snapshot-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        CHECK(root.is_absolute()); fs::create_directories(root);
        using namespace server_memory_intel;
        memory_scope scope{"profile", "chat", "main"};
        memory_intelligence_store store;
        std::string error;
        const auto path = root / "memory.sqlite";
        CHECK(store.open(path.u8string(), &error));
        CHECK(store.core_memory_append(scope, "notes", "Committed original exact note", error));
        sqlite3 * writer = nullptr;
        CHECK(sqlite3_open_v2(path.u8string().c_str(), &writer, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) == SQLITE_OK);
        struct closer { sqlite3 * db; ~closer() { sqlite3_close_v2(db); } } owner{writer};
        CHECK(sqlite3_exec(writer, "BEGIN IMMEDIATE; UPDATE core_memory SET sections_json='{}';", nullptr, nullptr, nullptr) == SQLITE_OK);
        const auto mirror = root / "mirror";
        // A pending writer owns the reserved slot and has uncommitted invalid
        // data. Read-only export must still see the committed valid snapshot.
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        const auto first = server_memory_mirror::resolve(mirror);
        CHECK(server_memory_mirror::read(first / "core_memory.md").find("Committed original exact note") != std::string::npos);
        CHECK(sqlite3_exec(writer, "ROLLBACK", nullptr, nullptr, nullptr) == SQLITE_OK);
        CHECK(store.core_memory_append(scope, "notes", "Later committed note", error));
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        const auto second = server_memory_mirror::resolve(mirror);
        CHECK(second != first);
        CHECK(server_memory_mirror::read(second / "core_memory.md").find("Later committed note") != std::string::npos);
        CHECK(server_memory_mirror::read(first / "core_memory.md").find("Later committed note") == std::string::npos);
        CHECK(verify_markdown_mirror(first.u8string(), &error));
        memory_intelligence_store memory;
        CHECK(memory.open(":memory:", &error));
        CHECK(memory.core_memory_append(scope, "notes", "In-memory fallback", error));
        CHECK(memory.export_markdown_mirror(scope, (root / "memory-mirror").u8string(), &error));
        CHECK(verify_markdown_mirror((root / "memory-mirror").u8string(), &error));
        // Exceed the removed whole-snapshot ceiling using many bounded rows.
        const std::string payload(512 * 1024, 'q');
        for (int i = 0; i < 48; ++i) {
            CHECK(store.upsert_fact_with_metadata(scope, fact_kind::fact, "large-" + std::to_string(i),
                    "value", payload + "-" + std::to_string(i), 1.0, "source-" + std::to_string(i), 10, 10, false,
                    fact_provenance::user_asserted, "exact caveat-" + std::to_string(i), 1.0, "", false, &error) > 0);
        }
        CHECK(store.upsert_fact_with_metadata(scope, fact_kind::fact, "large-0", "value", "replacement", 1.0,
                "later-source", 20, 20, false, fact_provenance::user_asserted, "replacement caveat", 1.0, "", false, &error) > 0);
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        const auto large = server_memory_mirror::resolve(mirror);
        CHECK(fs::file_size(large / "timeline.md") > 24ull * 1024 * 1024);
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        // Inspect one line at a time; the test must not hide a full-file reader.
        std::ifstream timeline(large / "timeline.md", std::ios::binary);
        std::string line;
        unsigned large_count = 0, caveat_count = 0, replacement_count = 0;
        while (std::getline(timeline, line)) {
            if (line.find(payload) != std::string::npos) {
                ++large_count;
                if (line.find("**large-0**") != std::string::npos) CHECK(line.find("valid_to=20") != std::string::npos);
            }
            if (line.find("  - Caveat: exact caveat-") == 0) ++caveat_count;
            if (line.find("`value` -> replacement ") != std::string::npos) ++replacement_count;
        }
        CHECK(timeline.eof()); timeline.close();
        CHECK(large_count == 48); CHECK(caveat_count == 48); CHECK(replacement_count == 1);
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(server_memory_mirror::resolve(mirror) == large);
        // Cancel after streaming beyond the old ceiling. Partial staged files
        // cannot become the committed view, and no whole file is read to poll.
        std::set<fs::path> prior_staging;
        for (const auto & entry : fs::directory_iterator(mirror)) prior_staging.insert(entry.path());
        fs::path cancelled_staging;
        uintmax_t cancelled_at = 0;
        CHECK(!store.export_markdown_mirror(scope, mirror.u8string(), &error, [&] {
            if (cancelled_staging.empty()) {
                for (const auto & entry : fs::directory_iterator(mirror))
                    if (entry.is_directory() && !prior_staging.count(entry.path())) cancelled_staging = entry.path();
            }
            std::error_code ec;
            if (!cancelled_staging.empty()) {
                const auto bytes = fs::file_size(cancelled_staging / "timeline.md", ec);
                if (!ec && bytes > 17ull * 1024 * 1024) { cancelled_at = bytes; return true; }
            }
            return false;
        }));
        CHECK(error.find("cancelled") != std::string::npos);
        CHECK(cancelled_at > 17ull * 1024 * 1024);
        CHECK(!fs::exists(cancelled_staging));
        CHECK(server_memory_mirror::resolve(mirror) == large);
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        // Cancel at the final pointer boundary after a complete verified generation.
        prior_staging.clear();
        for (const auto & entry : fs::directory_iterator(mirror)) prior_staging.insert(entry.path());
        fs::path pointer_stage;
        bool reached_pointer = false;
        CHECK(store.core_memory_append(scope, "notes", "New generation withheld by cancellation", error));
        CHECK(!store.export_markdown_mirror(scope, mirror.u8string(), &error, [&] {
            if (pointer_stage.empty()) {
                for (const auto & entry : fs::directory_iterator(mirror))
                    if (entry.is_directory() && entry.path().filename().u8string().find("pending-") == 0 && !prior_staging.count(entry.path())) pointer_stage = entry.path();
            }
            if (!pointer_stage.empty() && fs::exists(fs::path(pointer_stage.u8string() + ".tmp"))) { reached_pointer = true; return true; }
            return false;
        }));
        CHECK(reached_pointer); CHECK(error.find("cancelled") != std::string::npos);
        CHECK(!fs::exists(fs::path(pointer_stage.u8string() + ".tmp")));
        CHECK(server_memory_mirror::resolve(mirror) == large);
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        // Legacy direct-generation exports remain verifiable with the same v1 manifest.
        const auto legacy = root / "legacy"; fs::create_directory(legacy);
        for (const auto * name : {"core_memory.md", "timeline.md", "merkle_chain.json"}) fs::copy_file(large / name, legacy / name);
        CHECK(verify_markdown_mirror(legacy.u8string(), &error));
        // A late row integrity failure preserves the committed generation.
        CHECK(sqlite3_exec(writer, "UPDATE facts SET caveat='damaged' WHERE subject='large-1';", nullptr, nullptr, nullptr) == SQLITE_OK);
        CHECK(!store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(error.find("tamper") != std::string::npos);
        CHECK(server_memory_mirror::resolve(mirror) == large);
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        CHECK(sqlite3_exec(writer, "UPDATE facts SET caveat='exact caveat-1' WHERE subject='large-1';", nullptr, nullptr, nullptr) == SQLITE_OK);
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        const auto changed_generation = server_memory_mirror::resolve(mirror);
        CHECK(changed_generation != large);
        // A changed byte near the end must be caught by streamed verification and reuse.
        { std::fstream changed(changed_generation / "timeline.md", std::ios::binary | std::ios::in | std::ios::out);
          changed.seekp(-8, std::ios::end); changed.put('X'); CHECK(changed.good()); }
        CHECK(!verify_markdown_mirror(mirror.u8string(), &error));
        CHECK(!store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(server_memory_mirror::resolve(mirror) == changed_generation);
        CHECK(verify_markdown_mirror(legacy.u8string(), &error));
        store.close();
        std::printf("mirror read snapshot checks=%u PASS\n", checks);
        return 0;
    } catch (const std::exception & ex) { std::fprintf(stderr, "%s\n", ex.what()); return 1; }
}
