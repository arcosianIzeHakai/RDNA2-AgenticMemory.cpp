#include "server-runtime-hub.h"
#include "server-archive-blob-lease.h"
#include "hash/hash.h"
#include "sqlite3.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
static unsigned checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error(std::to_string(__LINE__) + ": " #expr); } while (false)

static void env(const char * key, const std::string & value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value.c_str()) == 0);
#else
    CHECK(setenv(key, value.c_str(), 1) == 0);
#endif
}

static fs::path profile_path(const fs::path & root, const std::string & profile) {
    return root / hash_sha256_hex(profile.data(), profile.size());
}

static fs::path blob_path(const fs::path & profile, const std::string & source) {
    sqlite3 * db = nullptr;
    CHECK(sqlite3_open_v2((profile / "archive.sqlite").u8string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK);
    sqlite3_stmt * row = nullptr;
    CHECK(sqlite3_prepare_v2(db, "SELECT b.relative_path FROM blobs b JOIN events e ON b.sha256=e.blob_sha256 WHERE e.source_id=?1",
                -1, &row, nullptr) == SQLITE_OK);
    sqlite3_bind_text(row, 1, source.c_str(), -1, SQLITE_TRANSIENT);
    CHECK(sqlite3_step(row) == SQLITE_ROW);
    const auto path = profile / reinterpret_cast<const char *>(sqlite3_column_text(row, 0));
    sqlite3_finalize(row);
    sqlite3_close(db);
    return path;
}

int main(int argc, char ** argv) {
    try {
        using nlohmann::json;
        using server_memory_archive::archive;
        using server_memory_archive::identity;
        CHECK(argc == 2);
        const auto root = fs::absolute(fs::u8path(argv[1])) /
            ("archive-maintenance-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "workspace");
        fs::create_directories(root / "temp");
        env("LOCALAPPDATA", (root / "local").u8string());
        env("APPDATA", (root / "appdata").u8string());
        env("TEMP", (root / "temp").u8string());
        env("TMP", (root / "temp").u8string());
        env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string());
        env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        env("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        env("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
        env("BELLAMA_DOD_REVIEWER_TOKEN", "private-cold-fixture-reviewer");
        auto & hub = server_runtime_hub::RuntimeHub::instance();
        archive store;
        const identity active{"current-profile", "active-conversation", "main"};
        const identity inactive{"current-profile", "inactive-conversation", "main"};
        const identity legacy{"legacy-profile", "legacy-conversation", "main"};
        const auto current_path = profile_path(root / "archive", active.profile_id);
        const auto legacy_path = profile_path(root / "archive", legacy.profile_id);
        // A preexisting empty SQLite file represents the old reader protocol;
        // current creation must never silently declare it adopted.
        fs::create_directories(legacy_path);
        { std::ofstream out(legacy_path / "archive.sqlite", std::ios::binary); CHECK(bool(out)); }
        auto capture = [&](const identity & scope, const std::string & label) {
            std::string text;
            for (int i = 0; i < 20000; ++i) text += label + " record-" + std::to_string(i % 200) + ": original value and caveat remain byte exact.\n";
            const common_json message = {{"role", "user"}, {"content", text}};
            const auto result = store.capture_messages(scope, common_json::array({message}));
            CHECK(result.error.empty()); CHECK(result.source_ids.size() == 1);
            return std::make_pair(result.source_ids.front(), message);
        };
        const auto first = capture(active, "active");
        const auto second = capture(inactive, "inactive");
        const auto old = capture(legacy, "legacy");
        const auto first_path = blob_path(current_path, first.first);
        const auto second_path = blob_path(current_path, second.first);
        const auto old_path = blob_path(legacy_path, old.first);
        const auto first_bytes = fs::file_size(first_path), second_bytes = fs::file_size(second_path);
        std::string error;
        CHECK(store.cooperative_blob_readers_declared(active, error));
        CHECK(!store.cooperative_blob_readers_declared(legacy, error)); CHECK(error.empty());
        const auto http = [&](const std::string & op, const json & body, int status = 200,
                const std::map<std::string, std::string> & headers = std::map<std::string, std::string>{}) {
            const json envelope = {{"op", op}, {"params", body}};
            const auto response = hub.handle_http("POST", "/v1/runtime", envelope.dump(), json::object(), headers);
            if (response.status != status) throw std::runtime_error("HTTP " + std::to_string(response.status) + " expected " + std::to_string(status) + ": " + response.body);
            ++checks;
            return json::parse(response.body);
        };
        const auto maintenance = [&](const identity & scope, const char * action, bool declared = false) {
            return json{{"profile_id", scope.profile_id}, {"conversation_id", scope.conversation_id}, {"branch_id", scope.branch_id},
                    {"action", action}, {"legacy_readers_excluded", declared}};
        };
        http("features", {{"name", "cold_archive_recompression"}, {"config", {{"cold_age_ms", 0}}}});
        CHECK(!http("archive.maintenance", maintenance(legacy, "schedule")).at("scheduled").get<bool>());
        http("archive.maintenance", maintenance(legacy, "adopt_current_readers", true), 403);
        CHECK(http("archive.maintenance", maintenance(active, "schedule")).at("scheduled").get<bool>());
        CHECK(hub.archive_maintenance_pending());
        CHECK(!hub.service_archive_maintenance([] { return true; }));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
        auto step = [&] {
            hub.service_archive_maintenance([] { return false; });
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            CHECK(std::chrono::steady_clock::now() < deadline);
        };
        // The profile-wide worker must make progress on recompression while
        // a cooperating reader holds a lease, and defer only its retirement.
        {
            server_memory_archive::archive_blob_lease reader(current_path);
            bool saw_reader_busy = false;
            while (!saw_reader_busy) {
                step();
                const auto status = http("features.status", {{"name", "cold_archive_recompression"}});
                for (const auto & entry : status.at("feature").at("events")) {
                    if (entry.value("kind", std::string()) == "cold_generation_maintenance" &&
                        entry.at("detail").value("retirement_state", std::string()) == "reader_busy") saw_reader_busy = true;
                }
            }
            CHECK(fs::exists(first_path) && fs::exists(second_path));
        }
        while (hub.archive_maintenance_pending()) step();
        CHECK(!fs::exists(first_path)); CHECK(!fs::exists(second_path));
        const auto new_first = blob_path(current_path, first.first), new_second = blob_path(current_path, second.first);
        CHECK(fs::file_size(new_first) < first_bytes); CHECK(fs::file_size(new_second) < second_bytes);
        common_json restored;
        archive reopened;
        CHECK(reopened.get_json(active, "main", first.first, restored, error)); CHECK(restored == first.second);
        CHECK(reopened.get_json(inactive, "main", second.first, restored, error)); CHECK(restored == second.second);
        CHECK(fs::exists(old_path)); CHECK(blob_path(legacy_path, old.first) == old_path);
        const std::map<std::string, std::string> reviewer{{"Authorization", "Bearer private-cold-fixture-reviewer"}};
        http("archive.maintenance", maintenance(legacy, "adopt_current_readers", false), 400, reviewer);
        CHECK(http("archive.maintenance", maintenance(legacy, "adopt_current_readers", true), 200, reviewer).at("scheduled").get<bool>());
        while (hub.archive_maintenance_pending()) step();
        CHECK(!fs::exists(old_path));
        CHECK(reopened.get_json(legacy, "main", old.first, restored, error)); CHECK(restored == old.second);
        std::cout << checks << " archive maintenance host checks passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
