#include "server-runtime-hub.h"
#include "server-archive-service.h"
#include "hash/hash.h"
#include "sqlite3.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;
using server_memory_archive::archive;
using server_memory_archive::identity;
using fixture_json = nlohmann::json;
static unsigned checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error(std::to_string(__LINE__) + ": " #expr); } while (false)

static std::string text(const std::string & label) {
    std::string result;
    for (int i = 0; i < 20000; ++i) result += label + " record-" + std::to_string(i % 200) + ": original evidence and caveat.\n";
    return result;
}

static fs::path profile_path(const fs::path & root, const std::string & profile) {
    return root / "archive" / hash_sha256_hex(profile.data(), profile.size());
}

static fixture_json row(const fs::path & root, const identity & scope, const std::string & source, bool with_retirement = false) {
    sqlite3 * db = nullptr;
    CHECK(sqlite3_open_v2((profile_path(root, scope.profile_id) / "archive.sqlite").u8string().c_str(),
                &db, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK);
    sqlite3_stmt * stmt = nullptr;
    const char * sql = with_retirement
        ? "SELECT b.relative_path,b.compressed_bytes,j.state FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 JOIN cold_generation_retirements j ON j.sha256=b.sha256 WHERE e.source_id=?1"
        : "SELECT b.relative_path,b.compressed_bytes,'' FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 WHERE e.source_id=?1";
    CHECK(sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, source.c_str(), -1, SQLITE_TRANSIENT);
    CHECK(sqlite3_step(stmt) == SQLITE_ROW);
    const auto result = fixture_json{{"path", reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0))},
        {"bytes", sqlite3_column_int64(stmt, 1)}, {"state", reinterpret_cast<const char *>(sqlite3_column_text(stmt, 2))}};
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return result;
}

static void age_fixture_source(const fs::path & root, const identity & scope, const std::string & source) {
    sqlite3 * db = nullptr;
    CHECK(sqlite3_open((profile_path(root, scope.profile_id) / "archive.sqlite").u8string().c_str(), &db) == SQLITE_OK);
    sqlite3_stmt * stmt = nullptr;
    CHECK(sqlite3_prepare_v2(db, "UPDATE events SET created_ms=1 WHERE source_id=?1", -1, &stmt, nullptr) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, source.c_str(), -1, SQLITE_TRANSIENT);
    CHECK(sqlite3_step(stmt) == SQLITE_DONE && sqlite3_changes(db) == 1);
    sqlite3_finalize(stmt);
    sqlite3_close(db);
}

static void seed(const fs::path & root) {
    CHECK(!fs::exists(root));
    fs::create_directories(root / "workspace");
    fs::create_directories(root / "models-empty");
    fs::create_directories(root / "temp");
    archive store(root / "archive", 128ull * 1024 * 1024, 0);
    const identity legacy{"legacy-profile", "legacy-chat", "main"};
    const auto legacy_path = profile_path(root, legacy.profile_id);
    fs::create_directories(legacy_path);
    { std::ofstream file(legacy_path / "archive.sqlite", std::ios::binary); CHECK(bool(file)); }
    fixture_json records = fixture_json::array();
    auto add = [&](const identity & scope, const std::string & label, bool old, bool eligible) {
        const common_json message = {{"role", "user"}, {"content", text(label)}};
        const auto capture = store.capture_messages(scope, common_json::array({message}));
        CHECK(capture.error.empty()); CHECK(capture.source_ids.size() == 1);
        const auto source = capture.source_ids.front();
        if (old) age_fixture_source(root, scope, source);
        const auto original = row(root, scope, source);
        records.push_back({{"profile", scope.profile_id}, {"chat", scope.conversation_id}, {"label", label},
                {"source", source}, {"eligible", eligible}, {"original", original}});
    };
    add({"unobserved-red", "old-chat", "main"}, "red", true, true);
    add({"unobserved-blue", "old-chat", "main"}, "blue", true, true);
    add({"unobserved-blue", "recent-chat", "main"}, "recent", false, false);
    add(legacy, "legacy", true, false);
    std::ofstream manifest(root / "seed.json", std::ios::binary);
    manifest << records.dump(2);
    CHECK(bool(manifest));
}

static fixture_json records(const fs::path & root) {
    std::ifstream in(root / "seed.json", std::ios::binary);
    CHECK(bool(in));
    return fixture_json::parse(in);
}

static identity scope_for(const fixture_json & item) {
    return {item.at("profile").get<std::string>(), item.at("chat").get<std::string>(), "main"};
}

static bool original_absent(const fs::path & root, const fixture_json & item) {
    return !fs::exists(profile_path(root, scope_for(item).profile_id) / item.at("original").at("path").get<std::string>());
}

static void verify(const fs::path & root) {
    archive store(root / "archive", 128ull * 1024 * 1024, 0);
    uint64_t original_bytes = 0, replacement_bytes = 0;
    for (const auto & item : records(root)) {
        const auto scope = scope_for(item);
        const auto source = item.at("source").get<std::string>();
        const auto label = item.at("label").get<std::string>();
        const bool eligible = item.at("eligible");
        const auto latest = row(root, scope, source, eligible);
        CHECK(original_absent(root, item) == eligible);
        CHECK(fs::file_size(profile_path(root, scope.profile_id) / latest.at("path").get<std::string>()) == latest.at("bytes").get<uint64_t>());
        if (eligible) {
            CHECK(latest.at("state") == "retired");
            CHECK(latest.at("bytes").get<uint64_t>() < item.at("original").at("bytes").get<uint64_t>());
            original_bytes += item.at("original").at("bytes").get<uint64_t>();
            replacement_bytes += latest.at("bytes").get<uint64_t>();
        } else CHECK(latest == item.at("original"));
        common_json restored;
        std::string error;
        CHECK(store.get_json(scope, "main", source, restored, error));
        CHECK(restored == common_json({{"role", "user"}, {"content", text(label)}}));
    }
    std::cout << "autonomous original bytes " << original_bytes << " -> " << replacement_bytes << '\n';
}

static void env(const char * key, const std::string & value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value.c_str()) == 0);
#else
    CHECK(setenv(key, value.c_str(), 1) == 0);
#endif
}

static void qualify(const fs::path & base) {
    const auto root = base / ("autonomous-host-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
#ifdef _WIN32
    // Start the service in a different process from the archive writer.
    wchar_t exe[32768]{};
    CHECK(GetModuleFileNameW(nullptr, exe, 32768) > 0);
    std::wstring command = L"\"" + std::wstring(exe) + L"\" --seed \"" + root.wstring() + L"\"";
    STARTUPINFOW startup{}; startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    CHECK(CreateProcessW(exe, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process));
    CloseHandle(process.hThread);
    CHECK(WaitForSingleObject(process.hProcess, 30000) == WAIT_OBJECT_0);
    DWORD code = 99;
    CHECK(GetExitCodeProcess(process.hProcess, &code)); CloseHandle(process.hProcess); CHECK(code == 0);
#else
    seed(root);
#endif
    env("LOCALAPPDATA", (root / "local").u8string());
    env("APPDATA", (root / "appdata").u8string());
    env("TEMP", (root / "temp").u8string());
    env("TMP", (root / "temp").u8string());
    env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string());
    env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
    env("LLAMA_RUNTIME_MODELS_DIR", (root / "models-empty").u8string());
    env("LLAMA_RUNTIME_EMBED_MODEL", (root / "models-empty" / "absent.gguf").u8string());
    env("LLAMA_RUNTIME_RERANK_MODEL", (root / "models-empty" / "absent.gguf").u8string());
    env("LLAMA_RUNTIME_SMALL_MODEL", (root / "models-empty" / "absent.gguf").u8string());
    env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
    env("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
    auto & hub = server_runtime_hub::RuntimeHub::instance();
    server_archive_service scheduler;
    // This fixture has no model thread, and simulates the caller's successful
    // optional-work backoff check. It never supplies a profile to the service.
    scheduler.start([&](const auto & stop) { return hub.service_autonomous_archive_maintenance(stop, true); });
    const auto seeded = records(root);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
    while (true) {
        bool done = true;
        for (const auto & item : seeded) if (item.at("eligible") && !original_absent(root, item)) done = false;
        if (done && !hub.archive_maintenance_pending()) break;
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("unattended archive maintenance timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    scheduler.stop();
    verify(root);
}

int main(int argc, char ** argv) {
    try {
        if (argc == 2) qualify(fs::absolute(fs::u8path(argv[1])));
        else if (argc == 3 && std::string(argv[1]) == "--seed") seed(fs::absolute(fs::u8path(argv[2])));
        else if (argc == 3 && std::string(argv[1]) == "--verify") verify(fs::absolute(fs::u8path(argv[2])));
        else throw std::runtime_error("provide fixture base, --seed root, or --verify root");
        std::cout << checks << " autonomous archive checks passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
