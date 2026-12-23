#include "server-memory-intelligence.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace server_memory_intel;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    const fs::path dir = fs::temp_directory_path() /
            ("taint-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    try {
        memory_intelligence_store store;
        std::string error;
        CHECK(store.open((dir / "taint.sqlite").string(), &error));
        const memory_scope scope{"p1", "c1", "b1"};

        // Untrusted tool output is marked with its class and origin.
        CHECK(store.mark_taint(scope, "tool:web_search:1", "web_output", "web_search", &error));
        CHECK(store.mark_taint(scope, "tool:read_file:2", "untrusted_file", "read_file", &error));
        auto records = store.list_tainted_sources(scope, 16, &error);
        CHECK(records.size() == 2);
        CHECK(records[0].source_id == "tool:read_file:2"); // newest first
        CHECK(records[0].taint_label == "untrusted_file");
        CHECK(records[0].origin == "read_file");
        CHECK(!records[0].confirmed);

        // A sensitive action fed by unconfirmed tainted input is blocked with
        // the source named; a read-only action is not.
        std::string reason;
        CHECK(store.is_tainted_flow(scope, {"tool:web_search:1"}, "delete_file", true, &reason));
        CHECK(reason.find("tool:web_search:1") != std::string::npos);
        CHECK(reason.find("web_output") != std::string::npos);
        CHECK(!store.is_tainted_flow(scope, {"tool:web_search:1"}, "archive_search", false, &reason));
        // An untainted source is not blocked.
        CHECK(!store.is_tainted_flow(scope, {"tool:trusted:3"}, "delete_file", true, &reason));

        // Explicit confirmation clears the block for that source only.
        CHECK(store.confirm_tainted_source(scope, "tool:web_search:1", &error));
        CHECK(!store.is_tainted_flow(scope, {"tool:web_search:1"}, "delete_file", true, &reason));
        CHECK(store.is_tainted_flow(scope, {"tool:read_file:2"}, "delete_file", true, &reason));
        records = store.list_tainted_sources(scope, 16, &error);
        CHECK(records.size() == 2);
        CHECK(records[1].source_id == "tool:web_search:1" && records[1].confirmed);

        // Re-marking a confirmed source makes it unconfirmed again.
        CHECK(store.mark_taint(scope, "tool:web_search:1", "web_output", "web_search", &error));
        CHECK(store.is_tainted_flow(scope, {"tool:web_search:1"}, "delete_file", true, &reason));

        // Scope separation: another branch sees none of it.
        const memory_scope other{"p1", "c1", "b2"};
        CHECK(store.list_tainted_sources(other, 16, &error).empty());
        CHECK(!store.is_tainted_flow(other, {"tool:web_search:1"}, "delete_file", true, &reason));

        // The list is bounded and the store survives reopen.
        for (int i = 0; i < 20; ++i) {
            CHECK(store.mark_taint(scope, "tool:bulk:" + std::to_string(i), "web_output", "bulk", &error));
        }
        CHECK(store.list_tainted_sources(scope, 8, &error).size() == 8);
        store.close();
        {
            memory_intelligence_store reopened;
            CHECK(reopened.open((dir / "taint.sqlite").string(), &error));
            CHECK(reopened.list_tainted_sources(scope, 4, &error).size() == 4);
            reopened.close();
        }

        fs::remove_all(dir);
        std::cout << "PASS test-taint-tracking checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        std::cerr << "FAIL test-taint-tracking checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
