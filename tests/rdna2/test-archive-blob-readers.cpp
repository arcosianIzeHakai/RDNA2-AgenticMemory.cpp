#include "server-archive-blob-lease.h"
#if defined(ARCHIVE_READER_PROOF)
#include "server-memory-archive.h"
#include "hash/hash.h"
#include "sqlite3.h"
#endif
#include <cstdio>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>

namespace fs = std::filesystem;
using server_memory_archive::archive_blob_lease;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::string(#x) + " line " + std::to_string(__LINE__)); } while (0)

static int probe(const fs::path & profile, bool exclusive) {
    try {
        archive_blob_lease lease(profile, exclusive ? archive_blob_lease::mode::exclusive : archive_blob_lease::mode::shared);
        return 0;
    } catch (const std::exception &) { return 2; }
}

#if defined(_WIN32) && defined(ARCHIVE_READER_PROOF)
static int child_probe(const fs::path & profile) {
    wchar_t exe[32768];
    CHECK(GetModuleFileNameW(nullptr, exe, 32768) != 0);
    std::wstring command = L"\"" + std::wstring(exe) + L"\" --probe \"" + profile.wstring() + L"\" exclusive";
    STARTUPINFOW startup{}; startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    CHECK(CreateProcessW(exe, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &child));
    CloseHandle(child.hThread);
    const DWORD wait = WaitForSingleObject(child.hProcess, 10000);
    if (wait != WAIT_OBJECT_0) { TerminateProcess(child.hProcess, 99); CloseHandle(child.hProcess); throw std::runtime_error("probe did not finish"); }
    DWORD result = 99; CHECK(GetExitCodeProcess(child.hProcess, &result)); CloseHandle(child.hProcess);
    return static_cast<int>(result);
}

static void archive_proof(const fs::path & root) {
    using namespace server_memory_archive;
    CHECK(!fs::exists(root));
    fs::create_directories(root);
    archive store(root / "archive", 128ull * 1024 * 1024, 0);
    identity id{"reader-fixture", "chat", "main"};
    json message = {{"role", "user"}, {"content", std::string(150000, 'q')}};
    const auto captured = store.capture_messages(id, json::array({message}));
    CHECK(captured.error.empty()); CHECK(captured.source_ids.size() == 1);
    const fs::path profile = root / "archive" / hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
    std::string error;
    auto scan = store.open_source_scan(id, "main", error); CHECK(scan != nullptr);
    source_metadata source; bool found = false;
    CHECK(scan->find(captured.source_ids[0], source, found, error)); CHECK(found);
    unsigned polls = 0, stages = 0, commits = 0, aborts = 0;
    source_text_sink sink;
    sink.stage = [&](std::string_view, bool) { ++stages; return true; };
    sink.commit = [&](const source_metadata &, bool) {
        ++commits;
        CHECK(child_probe(profile) == 2);
        json nested;
        CHECK(store.get_json(id, "main", captured.source_ids[0], nested, error)); CHECK(nested == message);
        CHECK(probe(profile, true) == 2); // Nonblocking upgrade from callback.
        return true;
    };
    sink.abort = [&] { ++aborts; };
    CHECK(store.visit_source_text_staged(*scan, source, sink, [&] {
        ++polls;
        if (polls == 2) {
            // This poll is exactly after the first metadata connection closes,
            // before resolving/opening the immutable generation.
            CHECK(child_probe(profile) == 2);
            json nested;
            CHECK(store.get_json(id, "main", captured.source_ids[0], nested, error)); CHECK(nested == message);
            CHECK(probe(profile, true) == 2);
        }
        return false;
    }, error));
    CHECK(polls > 2); CHECK(stages > 0); CHECK(commits == 1); CHECK(aborts == 0);
    CHECK(child_probe(profile) == 0);
    polls = 0;
    CHECK(!store.visit_source_text_staged(*scan, source, sink, [&] { return ++polls == 2; }, error));
    CHECK(error.find("cancelled") != std::string::npos); CHECK(aborts == 1); CHECK(commits == 1);
    CHECK(child_probe(profile) == 0); // Cancelled pre-open path releases lease.
    // Even a byte-compatible descriptor edit without the exact publication
    // journal must not masquerade as an authorized generation transition.
    scan = store.open_source_scan(id, "main", error); CHECK(scan != nullptr);
    auto edit_descriptor = [&](bool restore) {
        sqlite3 * db = nullptr;
        CHECK(sqlite3_open((profile / "archive.sqlite").u8string().c_str(), &db) == SQLITE_OK);
        const char * sql = restore
            ? "UPDATE blobs SET storage_metadata=substr(storage_metadata,1,length(storage_metadata)-1)"
            : "UPDATE blobs SET storage_metadata=storage_metadata||' '";
        const int result = sqlite3_exec(db, sql, nullptr, nullptr, nullptr);
        sqlite3_close(db); CHECK(result == SQLITE_OK);
    };
    polls = 0;
    CHECK(!store.visit_source_text_staged(*scan, source, sink, [&] {
        if (++polls == 2) edit_descriptor(false);
        return false;
    }, error));
    CHECK(!error.empty()); CHECK(aborts == 2); CHECK(commits == 1);
    edit_descriptor(true);
    CHECK(child_probe(profile) == 0);
    json unchanged; CHECK(store.get_json(id, "main", captured.source_ids[0], unchanged, error)); CHECK(unchanged == message);
    std::printf("production staged reader proof passed %u checks\n", checks);
}
#endif

int main(int argc, char ** argv) {
    try {
        CHECK(argc >= 3);
        const std::string action = argv[1]; const auto profile = fs::u8path(argv[2]);
        if (action == "--probe") { CHECK(argc == 4); return probe(profile, std::string(argv[3]) == "exclusive"); }
        if (action == "--hold" || action == "--hold-exclusive" || action == "--wait-shared") {
            if (action == "--wait-shared") std::cout << "ATTEMPT\n" << std::flush;
            archive_blob_lease lease(profile, action == "--hold-exclusive" ? archive_blob_lease::mode::exclusive : archive_blob_lease::mode::shared);
            std::cout << "READY\n" << std::flush;
            std::string release; std::getline(std::cin, release);
            return 0;
        }
        if (action == "--nested") {
            auto first = std::make_unique<archive_blob_lease>(profile);
            { archive_blob_lease nested(profile); CHECK(probe(profile, true) == 2); }
            CHECK(probe(profile, true) == 2);
            first.reset(); CHECK(probe(profile, true) == 0);
            { archive_blob_lease exclusive(profile, archive_blob_lease::mode::exclusive);
              CHECK(exclusive.owns_exclusive(profile)); CHECK(probe(profile, false) == 2); }
            std::printf("nested lease proof passed %u checks\n", checks); return 0;
        }
#if defined(_WIN32) && defined(ARCHIVE_READER_PROOF)
        if (action == "--archive") { archive_proof(profile); return 0; }
        if (action == "--ctest") {
            archive_proof(profile / ("archive-reader-" + std::to_string(GetCurrentProcessId()) + "-" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())));
            return 0;
        }
        if (action == "--archive-read") {
            CHECK(argc == 4);
            server_memory_archive::archive store(profile, 128ull * 1024 * 1024, 0);
            server_memory_archive::identity id{"reader-fixture", "chat", "main"};
            std::cout << "ATTEMPT\n" << std::flush;
            server_memory_archive::json payload; std::string error;
            CHECK(store.get_json(id, "main", argv[3], payload, error));
            CHECK(payload.at("content") == std::string(150000, 'q'));
            std::cout << "SUCCESS\n" << std::flush;
            return 0;
        }
#endif
        throw std::runtime_error("unknown proof action");
    } catch (const std::exception & error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}
