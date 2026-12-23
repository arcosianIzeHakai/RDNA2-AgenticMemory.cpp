#include "server-habit-prefetch.h"
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <chrono>

static size_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main(int argc, char ** argv) {
    try {
        using namespace server_experience_replay;
        store history;
        scope owner{"profile", "conversation", "branch"};
        std::string error;
        std::string snapshot;
        if (argc > 1) {
            const auto fixture = std::filesystem::u8path(argv[1]) / std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            std::filesystem::create_directories(fixture);
            snapshot = (fixture / "habit-history.json").u8string();
            CHECK(history.open(snapshot, &error));
        }
        size_t seq = 0;
        auto append = [&](const std::string & query, bool verified = true, bool success = true) {
            experience e;
            e.owner = owner;
            e.query = query;
            e.examples = {{"archive-source", "document", "original evidence"}};
            std::string id;
            CHECK(history.record(e, &error, &id));
            if (verified) CHECK(history.verify(owner, id, "receipt-" + std::to_string(++seq), success, success ? 1 : 0, &error));
        };
        auto predictions = [&] { return server_habit_prefetch::predict(history.history(owner), owner, "  READ manifest "); };
        CHECK(predictions().empty());
        append("read manifest"); append("find archive evidence");
        CHECK(predictions().empty()); // a single coincidence is insufficient
        append("read manifest"); append("find archive evidence");
        auto rows = predictions();
        CHECK(rows.size() == 1);
        CHECK(rows[0].observations == 2);
        CHECK(rows[0].context_observations == 2);
        CHECK(rows[0].confidence() == 1.0);
        CHECK(rows[0].outcome_receipts.size() == 4);
        if (!snapshot.empty()) {
            store restarted;
            CHECK(restarted.open(snapshot, &error));
            const auto restored = server_habit_prefetch::predict(restarted.history(owner), owner, "read manifest");
            CHECK(restored.size() == 1);
            CHECK(restored[0].outcome_receipts == rows[0].outcome_receipts);
            CHECK(restored[0].observations == 2);
            CHECK(restored[0].confidence() == 1.0);
        }
        CHECK(server_habit_prefetch::predict(history.history(owner), {"other", "conversation", "branch"}, "read manifest").empty());
        CHECK(server_habit_prefetch::predict(history.history(owner), owner, "unobserved task").empty());
        size_t reads = 0;
        const auto receipt = server_habit_prefetch::prefetch(rows, [&](const std::string & query, const std::vector<std::string> & sources) {
            CHECK(query == "find archive evidence");
            CHECK(sources == std::vector<std::string>{"archive-source"});
            ++reads;
            return true;
        });
        CHECK(reads == 1);
        CHECK(receipt[0].at("warmed") == true);
        CHECK(receipt[0].at("operation") == "evidence_index_read");
        const auto failed = server_habit_prefetch::prefetch(rows, [](const std::string &, const std::vector<std::string> &) -> bool {
            throw std::runtime_error("reader unavailable");
        });
        CHECK(failed[0].at("warmed") == false);
        CHECK(!failed[0].at("error").get<std::string>().empty());
        // Unverified/failed successors reduce measured confidence; they never
        // disappear to manufacture a perfect success rate.
        append("read manifest"); append("find archive evidence", false);
        rows = predictions();
        CHECK(rows.size() == 1);
        CHECK(rows[0].context_observations == 3);
        CHECK(rows[0].observations == 2);
        append("read manifest"); append("find archive evidence", true, false);
        CHECK(predictions().empty());
        server_habit_prefetch::limits limits;
        limits.max_predictions = 0;
        CHECK(server_habit_prefetch::predict(history.history(owner), owner, "read manifest", limits).empty());
        CHECK(history.status(owner).at("entries") == 8); // reads never append history
        std::cout << "habit-prefetch OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
