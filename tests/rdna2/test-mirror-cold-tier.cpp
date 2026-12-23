#include "server-memory-archive.h"
#include "server-memory-intelligence.h"
#include "server-memory-mirror-publication.h"
#include "hash/hash.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>
namespace fs = std::filesystem;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::string(#x) + " line " + std::to_string(__LINE__)); } while (0)
int main(int argc, char ** argv) {
    try {
        CHECK(argc == 2);
        const fs::path root = fs::u8path(argv[1]) /
                ("mirror-cold-tier-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        CHECK(root.is_absolute()); CHECK(!fs::exists(root)); fs::create_directories(root);
        server_memory_archive::identity id{"fixture-profile", "fixture-chat", "main"};
        server_memory_archive::archive archive(root / "archive", 128ull * 1024 * 1024, 0);
        std::string text;
        for (int i = 0; i < 20000; ++i) text += "record-" + std::to_string(i % 200) + ": original value and caveat remain byte exact.\n";
        const server_memory_archive::json message = {{"role", "user"}, {"content", text}};
        const auto capture = archive.capture_messages(id, server_memory_archive::json::array({message}));
        CHECK(capture.error.empty()); CHECK(capture.source_ids.size() == 1);
        std::string error;
        server_memory_archive::archive::cold_recompression_result result;
        CHECK(archive.find_cold_sources(id, 0, 10, error).empty()); CHECK(error.empty());
        CHECK(archive.find_cold_sources(id, INT64_MAX, 10, error) == capture.source_ids);
        unsigned polls = 0;
        CHECK(!archive.recompress_cold_source(id, capture.source_ids[0], result, error,
                                              [&] { return ++polls >= 3; }));
        CHECK(polls >= 3); CHECK(error.find("cancelled") != std::string::npos);
        CHECK(!result.replaced);
        CHECK(archive.find_cold_sources(id, INT64_MAX, 10, error) == capture.source_ids);
        CHECK(archive.recompress_cold_source(id, capture.source_ids[0], result, error));
        CHECK(result.verified); CHECK(result.replaced); CHECK(result.replacement_bytes < result.original_bytes);
        CHECK(result.maintenance_state == "replacement_verified_original_retained_requires_reader_quiescence");
        CHECK(archive.find_cold_sources(id, INT64_MAX, 10, error).empty()); CHECK(error.empty());
        std::printf("current-generation physical bytes: %llu -> %llu; original retained\n",
                    static_cast<unsigned long long>(result.original_bytes), static_cast<unsigned long long>(result.replacement_bytes));
        const auto profile = root / "archive" / server_memory_mirror::digest(id.profile_id);
        CHECK(fs::file_size(profile / result.original_path) == result.original_bytes);
        const auto original_digest = server_memory_mirror::digest(server_memory_mirror::read(profile / result.original_path));
        server_memory_archive::json restored;
        CHECK(archive.get_json(id, "main", capture.source_ids[0], restored, error)); CHECK(restored == message);
        server_memory_archive::archive reopened(root / "archive", 128ull * 1024 * 1024, 0);
        CHECK(reopened.get_json(id, "main", capture.source_ids[0], restored, error)); CHECK(restored == message);
        auto foreign = id; foreign.branch_id = "foreign";
        CHECK(!archive.recompress_cold_source(foreign, capture.source_ids[0], result, error));
        server_memory_archive::archive tight(root / "archive", 1, 0);
        CHECK(!tight.recompress_cold_source(id, capture.source_ids[0], result, error));
        CHECK(archive.get_json(id, "main", capture.source_ids[0], restored, error)); CHECK(restored == message);
        // A damaged replacement cannot be recompressed into a new authority.
        server_memory_archive::archive::cold_recompression_result second;
        CHECK(archive.recompress_cold_source(id, capture.source_ids[0], second, error)); CHECK(second.verified);
        CHECK(!second.replaced);
        CHECK(server_memory_mirror::digest(server_memory_mirror::read(profile / second.original_path)) != original_digest);
        { std::ofstream out(profile / second.original_path, std::ios::binary | std::ios::app); out << 'x'; }
        CHECK(!archive.recompress_cold_source(id, capture.source_ids[0], result, error));

        using namespace server_memory_intel;
        memory_intelligence_store store;
        memory_scope scope{"fixture-profile", "fixture-chat", "main"};
        CHECK(store.open((root / "memory.sqlite").u8string(), &error));
        CHECK(store.core_memory_append(scope, "notes", "Exact persistent note", error));
        for (int i = 0; i < 1005; ++i) {
            CHECK(store.upsert_fact_with_metadata(scope, fact_kind::fact, "subject-" + std::to_string(i),
                      "value", "exact-" + std::to_string(i), 1.0, "source-" + std::to_string(i), 10, 10, false,
                      fact_provenance::user_asserted, "only while fixture is open", 1.0, "", false, &error) > 0);
        }
        const auto mirror = root / "mirror";
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        const auto old_generation = server_memory_mirror::resolve(mirror);
        const auto timeline = server_memory_mirror::read(old_generation / "timeline.md");
        for (int i = 0; i < 1005; ++i) CHECK(timeline.find("**subject-" + std::to_string(i) + "**") != std::string::npos);
        CHECK(timeline.find("only while fixture is open") != std::string::npos);
        const auto old_bytes = server_memory_mirror::read(old_generation / "core_memory.md");
        CHECK(store.core_memory_append(scope, "notes", "Second note", error));
        CHECK(store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(server_memory_mirror::resolve(mirror) != old_generation);
        CHECK(server_memory_mirror::read(old_generation / "core_memory.md") == old_bytes);
        CHECK(verify_markdown_mirror(old_generation.u8string(), &error));
        const auto current = server_memory_mirror::resolve(mirror);
        // Simulated interrupted generation cannot change the committed view.
        fs::create_directory(mirror / "pending-interrupted");
        CHECK(verify_markdown_mirror(mirror.u8string(), &error));
        { std::ofstream out(current / "timeline.md", std::ios::app); out << "tamper"; }
        CHECK(!verify_markdown_mirror(mirror.u8string(), &error));
        CHECK(!store.export_markdown_mirror(scope, mirror.u8string(), &error));
        CHECK(verify_markdown_mirror(old_generation.u8string(), &error));
        CHECK(error.empty());
        const auto malformed = root / "malformed-mirror";
        fs::create_directory(malformed);
        server_memory_mirror::durable_write(malformed / "merkle_chain.json",
                "{\"entries\":[{\"artifact\":3,\"content_sha256\":\"x\",\"prev_hash\":\"x\",\"chain_hash\":\"x\"}],\"merkle_root\":\"x\"}");
        CHECK(!verify_markdown_mirror(malformed.u8string(), &error));
        server_memory_mirror::durable_write(malformed / "current.json", "{\"generation\":\"../escape\"}");
        CHECK(!verify_markdown_mirror(malformed.u8string(), &error));
        std::printf("%u checks passed\n", checks);
        return 0;
    } catch (const std::exception & ex) { std::fprintf(stderr, "%s\n", ex.what()); return 1; }
}
