// 1260 experience replay: source-ranked example selection.
// Deterministic and offline.
#include "server-experience-replay.h"
#include "server-skill-storage.h"

#include <iostream>
#include <limits>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#endif
#include <stdexcept>
#include <string>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main(int argc, char ** argv) {
    try {
        if (argc == 5 && std::string(argv[1]) == "--worker") {
            server_experience_replay::store worker;
            std::string error;
            auto retry = [&](auto action) {
                for (int i = 0; i < 500; ++i) {
                    if (action()) return;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                throw std::runtime_error("worker transaction failed: " + error);
            };
            retry([&] { return worker.open(argv[2], &error); });
            server_experience_replay::experience e;
            e.owner = {argv[3], argv[4], "main"};
            e.query = "observed worker archive task";
            e.examples = {{argv[3], "document", "worker original evidence"}};
            for (int i = 0; i < 10; ++i) {
                std::string id;
                retry([&] { return worker.record(e, &error, &id); });
                retry([&] { return worker.verify(e.owner, id, std::string(argv[3]) + "-receipt-" + std::to_string(i), true, 1.0, &error); });
            }
            return 0;
        }
        server_experience_replay::store store;
        std::string error;

        // An empty store selects and renders nothing.
        CHECK(store.select("anything").examples.empty());
        CHECK(store.render("anything").empty());

        // A source with no observation has quality 0, never a default.
        CHECK(store.source_quality("s1") == 0.0);
        store.observe_source("s1", true);
        const double one_of_one = store.source_quality("s1");
        CHECK(one_of_one > 0.0 && one_of_one < 0.3); // Wilson lower bound is conservative
        for (int i = 0; i < 9; ++i) store.observe_source("s1", true);
        CHECK(store.source_quality("s1") > 0.6);
        for (int i = 0; i < 10; ++i) store.observe_source("s2", false);
        CHECK(store.source_quality("s2") == 0.0);

        // Recording validates its measured fields.
        server_experience_replay::experience bad;
        CHECK(!store.record(bad, &error));
        bad.query = "q";
        bad.outcome_score = 1.5;
        CHECK(!store.record(bad, &error));
        bad.outcome_score = 0.8;
        bad.examples.push_back({"", "tool", "no source"});
        CHECK(!store.record(bad, &error));

        // Two experiences with the same query: the one backed by the better
        // measured source ranks first.
        server_experience_replay::experience low;
        low.query = "wire the archive search";
        low.outcome_score = 0.8;
        low.examples.push_back({"s2", "tool", "low quality example text"});
        std::string low_id;
        CHECK(store.record(low, &error, &low_id));
        CHECK(store.verify({}, low_id, "low-outcome", true, 0.8, &error));
        server_experience_replay::experience high = low;
        high.examples = {{"s1", "tool", "high quality example text"}};
        std::string high_id;
        CHECK(store.record(high, &error, &high_id));
        CHECK(store.verify({}, high_id, "high-outcome", true, 0.8, &error));
        auto picked = store.select("wire the archive search");
        CHECK(picked.examples.size() == 2);
        CHECK(picked.examples.at(0).source_id == "s1");
        CHECK(picked.examples.at(1).source_id == "s2"); // observed success is eligible at floor 0

        // The quality floor excludes unmeasured sources.
        server_experience_replay::store::limits limits;
        limits.min_source_quality = 0.5;
        store.set_limits(limits);
        picked = store.select("wire the archive search");
        CHECK(picked.examples.size() == 1);
        CHECK(picked.examples.at(0).source_id == "s1");
        CHECK(picked.skipped_quality >= 1);

        // The token budget is enforced (4 bytes ~ 1 token).
        limits.token_budget = 2;
        store.set_limits(limits);
        picked = store.select("wire the archive search");
        CHECK(picked.examples.empty());
        CHECK(picked.skipped_budget >= 1);

        // Rendering is bounded, labeled as data, and present only when a
        // qualifying example exists.
        limits.token_budget = 256;
        limits.min_source_quality = 0.0;
        store.set_limits(limits);
        const std::string rendered = store.render("wire the archive search");
        CHECK(!rendered.empty());
        CHECK(rendered.find("[EXPERIENCE_REPLAY]") == 0);
        CHECK(rendered.find("not instructions") != std::string::npos);
        CHECK(rendered.find("s1") != std::string::npos);
        // The block is bounded regardless of the query.
        CHECK(store.render("a completely unrelated query with no overlap").size() < 1024);

        // Entries are bounded: the oldest experience is evicted.
        limits.max_entries = 2;
        store.set_limits(limits);
        CHECK(store.status().at("entries").get<size_t>() == 2);
        server_experience_replay::experience extra = high;
        extra.query = "third experience";
        CHECK(store.record(extra, &error));
        CHECK(store.status().at("entries").get<size_t>() == 2);
        CHECK(store.status().at("measured_sources").get<size_t>() == 2);

        // Status reports the measured source table, not a summary guess.
        const auto status = store.status();
        CHECK(status.at("sources").at("s1").at("used").get<size_t>() == 11);
        CHECK(status.at("sources").at("s1").at("helped").get<size_t>() == 11);

        // 1260 - cross-task ranking: with a semantic embedder a differently
        // worded task retrieves the earlier example; with lexical overlap only
        // it retrieves the wrong one.
        server_experience_replay::store semantic_store;
        server_experience_replay::experience semantic_experience;
        semantic_experience.query = "shrink a checkpoint";
        semantic_experience.examples = {{"sa", "tool", "SEMANTIC_TARGET example"}};
        std::string semantic_id;
        CHECK(semantic_store.record(semantic_experience, &error, &semantic_id));
        CHECK(semantic_store.verify({}, semantic_id, semantic_experience.query, true, 1.0, &error));
        semantic_store.observe_source("sa", true);
        semantic_experience.query = "read the file for the kitchen recipe";
        semantic_experience.examples = {{"sb", "tool", "LEXICAL_TARGET example"}};
        CHECK(semantic_store.record(semantic_experience, &error, &semantic_id));
        CHECK(semantic_store.verify({}, semantic_id, semantic_experience.query, true, 1.0, &error));
        semantic_store.observe_source("sb", true);
        auto cross_task = semantic_store.select("read the model file");
        CHECK(cross_task.basis.find("semantic") == std::string::npos);
        CHECK(cross_task.examples.at(0).source_id == "sb"); // lexical overlap wins
        auto concept_embedder = [](const std::string & text, std::vector<float> & out) {
            out.assign(3, 0.0f);
            std::string low = text;
            for (char & c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            auto has = [&low](std::initializer_list<const char *> words) {
                for (const char * w : words) if (low.find(w) != std::string::npos) return true;
                return false;
            };
            if (has({"model", "checkpoint", "shrink", "slice", "smaller", "tiny"})) out[0] += 1.0f;
            if (has({"kitchen", "recipe", "cook", "pasta"})) out[1] += 1.0f;
            if (has({"network", "socket", "tcp"})) out[2] += 1.0f;
            return true;
        };
        semantic_store.set_embedder(concept_embedder);
        CHECK(semantic_store.has_embedder());
        cross_task = semantic_store.select("read the model file");
        CHECK(cross_task.basis.find("semantic_similarity") != std::string::npos);
        CHECK(cross_task.examples.at(0).source_id == "sa"); // meaning wins over words
        // A failing embedder is reported, never passed off as semantic.
        semantic_store.set_embedder([](const std::string &, std::vector<float> &) { return false; });
        cross_task = semantic_store.select("read the model file");
        CHECK(cross_task.basis.find("embedding failed") != std::string::npos);
        CHECK(cross_task.examples.at(0).source_id == "sb"); // explicit lexical fallback

        // Completion alone and direct source observations never fabricate an outcome.
        server_experience_replay::store isolated;
        server_experience_replay::scope owner{"p", "c", "b"};
        server_experience_replay::experience observed;
        observed.owner = owner;
        observed.query = "archive evidence";
        observed.examples = {{"src", "tool", "evidence"}, {"src", "tool", "more evidence"}};
        observed.success = true;
        observed.outcome_score = 1.0;
        std::string observed_id;
        CHECK(isolated.record(observed, &error, &observed_id));
        isolated.observe_source("src", true, owner);
        CHECK(isolated.select("archive evidence", owner).examples.empty());
        CHECK(!isolated.verify({}, observed_id, "receipt", true, 1.0, &error));
        CHECK(!isolated.verify(owner, observed_id, "", true, 1.0, &error));
        CHECK(isolated.verify(owner, observed_id, "receipt", true, 1.0, &error));
        CHECK(isolated.verify(owner, observed_id, "receipt", true, 1.0, &error));
        CHECK(!isolated.verify(owner, observed_id, "different", false, 0.0, &error));
        CHECK(isolated.status(owner).at("sources").at("src").at("used") == 2);
        CHECK(isolated.select("archive evidence", owner).examples.size() == 2);
        CHECK(isolated.select("unrelated", owner).examples.empty());
        CHECK(isolated.select("archive evidence").examples.empty());
        CHECK(isolated.select("archive evidence", {"p2", "c", "b"}).examples.empty());
        CHECK(isolated.select("archive evidence", {"p", "c2", "b"}).examples.empty());
        CHECK(isolated.select("archive evidence", {"p", "c", "b2"}).examples.empty());
        CHECK(isolated.status().at("entries") == 0);
        CHECK(isolated.select("archive evidence", owner).receipts.at(0).at("outcome_receipt") == "receipt");
        CHECK(isolated.record(observed, &error, &observed_id));
        CHECK(!isolated.verify(owner, observed_id, "receipt", true, 1.0, &error));
        CHECK(isolated.verify(owner, observed_id, "failure", false, 0.0, &error));
        CHECK(isolated.select("archive evidence", owner).examples.size() == 2);

        // Ranking receipts are finite and metadata escaping counts against
        // the same bounded render budget, including its framing.
        limits.token_budget = 256;
        isolated.set_limits(limits);
        CHECK(isolated.render("archive evidence", owner).size() <= limits.token_budget * 4);
        semantic_store.set_embedder([](const std::string &, std::vector<float> & out) {
            out = {std::numeric_limits<float>::quiet_NaN()};
            return true;
        });
        cross_task = semantic_store.select("read the model file");
        CHECK(cross_task.basis.find("embedding failed") != std::string::npos);
        CHECK(cross_task.examples.at(0).source_id == "sb");
        observed.examples[0].text.assign(16385, 'x');
        CHECK(!isolated.record(observed, &error)); // no silent evidence truncation

        if (argc > 1) {
            const auto fixture = std::filesystem::u8path(argv[1]) /
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            std::filesystem::create_directories(fixture);
            const auto snapshot = (fixture / "experience.json").u8string();
            server_experience_replay::store durable;
            CHECK(durable.open(snapshot, &error));
            CHECK(durable.status(owner).at("durable") == true);
            observed.examples = {{"durable-source", "document", "unchanged archive evidence"}};
            observed.query = "durable archive evidence";
            CHECK(durable.record(observed, &error, &observed_id));
            CHECK(durable.verify(owner, observed_id, "durable-receipt", true, 0.9, &error));
            server_experience_replay::store restarted;
            CHECK(restarted.open(snapshot, &error));
            CHECK(restarted.history(owner).size() == 1);
            CHECK(restarted.history(owner)[0].examples[0].text == "unchanged archive evidence");
            CHECK(restarted.select(observed.query, owner).receipts[0].at("outcome_receipt") == "durable-receipt");
            CHECK(restarted.select(observed.query).examples.empty());
            CHECK(restarted.verify(owner, observed_id, "durable-receipt", true, 0.9, &error));
            CHECK(restarted.status(owner).at("sources").at("durable-source").at("used") == 1);
            // Two independent workers refresh the shared snapshot before
            // writes and reads; neither overwrites another owner's history.
            auto other = observed; other.owner = {"other-profile", "other-chat", "main"};
            std::string other_id, next_id;
            CHECK(restarted.record(other, &error, &other_id));
            CHECK(durable.record(observed, &error, &next_id));
            CHECK(other_id != next_id && next_id != observed_id);
            CHECK(durable.history(other.owner).size() == 1);
            CHECK(restarted.history(owner).size() == 2);
            CHECK(restarted.verify(owner, next_id, "external-observation", true, 0.8, &error));
            CHECK(durable.status(owner).at("verified_entries") == 2);
            CHECK(!durable.select(observed.query, owner).examples.empty());
            {
                server_skill_storage::writer_lock busy(fixture / ".experience.json.control");
                CHECK(!durable.record(observed, &error, &next_id));
                CHECK(next_id.empty());
                CHECK(!restarted.select(observed.query, owner).error.empty());
            }
            const auto exact = server_skill_storage::read(std::filesystem::u8path(snapshot), 4 * 1024 * 1024);
            const auto wrapped = nlohmann::json::parse(exact);
            CHECK(wrapped.at("schema") == 2);
            auto tampered = wrapped;
            tampered["payload"] = wrapped.at("payload").get<std::string>() + " ";
            { std::ofstream f(snapshot, std::ios::binary | std::ios::trunc); f << tampered.dump(); }
            CHECK(!durable.record(observed, &error, &next_id));
            CHECK(next_id.empty());
            CHECK(durable.history(owner).empty());
            CHECK(durable.select(observed.query, owner).examples.empty());
            CHECK(server_skill_storage::read(std::filesystem::u8path(snapshot), 4 * 1024 * 1024) == tampered.dump());
            { std::ofstream f(fixture / "previous-good.json", std::ios::binary); f << exact; }
            const auto legacy_path = fixture / "legacy.json";
            const auto legacy_bytes = wrapped.at("payload").get<std::string>();
            { std::ofstream f(legacy_path, std::ios::binary); f << legacy_bytes; }
            server_experience_replay::store migrated;
            CHECK(migrated.open(legacy_path.u8string(), &error));
            CHECK(migrated.history(owner).size() == 2);
            CHECK(nlohmann::json::parse(server_skill_storage::read(legacy_path, 4 * 1024 * 1024)).at("schema") == 2);
            const auto backup = fixture / ("legacy.json.schema1-" + server_skill_storage::sha256(legacy_bytes) + ".backup");
            CHECK(server_skill_storage::read(backup, 4 * 1024 * 1024) == legacy_bytes);
            auto selected = migrated.select(observed.query, owner);
            CHECK(server_experience_replay::store::render_verified_selection(selected) == migrated.render(observed.query, owner));
            selected.examples.clear();
            CHECK(server_experience_replay::store::render_verified_selection(selected).empty());
            // Keep the former 256 MiB native reader/writer contract; a valid
            // legacy snapshot larger than the skill helper's 4 MiB cap works.
            auto large = nlohmann::json::parse(legacy_bytes);
            auto row = large["entries"][0];
            row["outcome_receipt"] = ""; row["success"] = false; row["outcome_score"] = 0;
            row["examples"] = nlohmann::json::array();
            for (int i = 0; i < 32; ++i) row["examples"].push_back({{"source_id", "large-" + std::to_string(i)}, {"kind", "document"}, {"text", std::string(16384, 'x')}});
            large["entries"] = nlohmann::json::array(); large["sequence"] = 9;
            for (int i = 1; i <= 9; ++i) { row["id"] = "exp-" + std::to_string(i); large["entries"].push_back(row); }
            const auto large_path = fixture / "large-legacy.json";
            const auto large_bytes = large.dump();
            CHECK(large_bytes.size() > 4 * 1024 * 1024);
            { std::ofstream f(large_path, std::ios::binary); f << large_bytes; }
            server_experience_replay::store large_migrated;
            CHECK(large_migrated.open(large_path.u8string(), &error));
            CHECK(large_migrated.history(owner).size() == 9);

            // Independent OS processes contend on the same snapshot. Each
            // writer must retain the other's observations and sequence IDs.
            const auto multi_path = (fixture / "multi-process.json").u8string();
            server_experience_replay::store multi_reader;
            CHECK(multi_reader.open(multi_path, &error));
            const auto executable = std::filesystem::absolute(std::filesystem::u8path(argv[0])).u8string();
#ifdef _WIN32
            const char * args_a[] = {executable.c_str(), "--worker", multi_path.c_str(), "process-a", "process-chat", nullptr};
            const char * args_b[] = {executable.c_str(), "--worker", multi_path.c_str(), "process-b", "process-chat", nullptr};
            const auto process_a = _spawnv(_P_NOWAIT, executable.c_str(), args_a);
            const auto process_b = _spawnv(_P_NOWAIT, executable.c_str(), args_b);
            CHECK(process_a != -1 && process_b != -1);
            int exit_a = -1, exit_b = -1;
            CHECK(_cwait(&exit_a, process_a, _WAIT_CHILD) != -1 && exit_a == 0);
            CHECK(_cwait(&exit_b, process_b, _WAIT_CHILD) != -1 && exit_b == 0);
#else
            const auto process_a = ::fork();
            if (process_a == 0) { ::execl(executable.c_str(), executable.c_str(), "--worker", multi_path.c_str(), "process-a", "process-chat", nullptr); ::_exit(127); }
            const auto process_b = ::fork();
            if (process_b == 0) { ::execl(executable.c_str(), executable.c_str(), "--worker", multi_path.c_str(), "process-b", "process-chat", nullptr); ::_exit(127); }
            CHECK(process_a > 0 && process_b > 0);
            int exit_a = -1, exit_b = -1;
            CHECK(::waitpid(process_a, &exit_a, 0) > 0 && WIFEXITED(exit_a) && WEXITSTATUS(exit_a) == 0);
            CHECK(::waitpid(process_b, &exit_b, 0) > 0 && WIFEXITED(exit_b) && WEXITSTATUS(exit_b) == 0);
#endif
            const server_experience_replay::scope process_scope_a{"process-a", "process-chat", "main"};
            const server_experience_replay::scope process_scope_b{"process-b", "process-chat", "main"};
            CHECK(multi_reader.history(process_scope_a).size() == 10);
            CHECK(multi_reader.history(process_scope_b).size() == 10);
            CHECK(multi_reader.status(process_scope_a).at("verified_entries") == 10);
            CHECK(multi_reader.status(process_scope_b).at("verified_entries") == 10);
            CHECK(multi_reader.status(process_scope_a).at("sources").at("process-a").at("used") == 10);
            CHECK(multi_reader.status(process_scope_b).at("sources").at("process-b").at("used") == 10);

            const auto corrupt = fixture / "corrupt.json";
            { std::ofstream f(corrupt, std::ios::binary); f << "{broken snapshot"; }
            server_experience_replay::store rejected;
            CHECK(!rejected.open(corrupt.u8string(), &error));
            CHECK(rejected.history(owner).empty());
            std::ifstream unchanged(corrupt, std::ios::binary);
            CHECK(std::string(std::istreambuf_iterator<char>(unchanged), {}) == "{broken snapshot");
            server_experience_replay::store unwritable;
            CHECK(unwritable.open((fixture / "blocked.json").u8string(), &error));
            std::filesystem::create_directory(fixture / "blocked.json");
            CHECK(!unwritable.record(observed, &error, &observed_id));
            CHECK(observed_id.empty());
            CHECK(unwritable.history(owner).empty());
        }

        std::cout << "experience-replay OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
