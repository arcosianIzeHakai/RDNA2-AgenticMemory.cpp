#include "server-runtime-hub.h"
#include "hash/hash.h"
#include "sqlite3.h"
#include <fstream>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

static size_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)
static void env(const char * name, const std::string & value) {
#ifdef _WIN32
    if (_putenv_s(name, value.c_str())) throw std::runtime_error("fixture environment failed");
#else
    if (setenv(name, value.c_str(), 1)) throw std::runtime_error("fixture environment failed");
#endif
}

int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("provide private D: fixture base");
        namespace fs = std::filesystem;
        const auto base = fs::absolute(fs::u8path(argv[1]));
#ifdef _WIN32
        CHECK(base.root_name() == L"D:");
#endif
        const auto root = base / ("experience-habit-host-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "workspace");
        fs::create_directories(root / "temp");
        env("LOCALAPPDATA", root.u8string()); env("TEMP", (root / "temp").u8string()); env("TMP", (root / "temp").u8string());
        env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string()); env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string()); env("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
        env("BELLAMA_DOD_REVIEWER_TOKEN", "private-experience-fixture-reviewer");
        auto & hub = server_runtime_hub::RuntimeHub::instance();
        server_memory_archive::archive archive;
        const server_memory_archive::identity owner{"habit-profile", "habit-conversation", "main"};
        std::string error;
        auto append = [&](const server_memory_archive::identity & id, const std::string & content) {
            std::string source;
            CHECK(archive.append_event(id, id.branch_id, "tool", "message", "completed", {{"role", "tool"}, {"content", content}}, source, error));
            return source;
        };
        const auto source = append(owner, "Manifest names the archive evidence source and preserves original evidence.");
        const auto evidence = append(owner, "Independent fixture verification: archive read and manifest validation PASS.");
        const auto foreign = append({owner.profile_id, "foreign-conversation", "main"}, "foreign private evidence");
        using json = nlohmann::json;
        const std::map<std::string, std::string> reviewer{{"Authorization", "Bearer private-experience-fixture-reviewer"}};
        auto post = [&](json body, int expected = 200, const std::map<std::string, std::string> & headers = std::map<std::string, std::string>{}) {
            if (!body.contains("profile_id")) body["profile_id"] = owner.profile_id;
            if (!body.contains("conversation_id")) body["conversation_id"] = owner.conversation_id;
            if (!body.contains("branch_id")) body["branch_id"] = owner.branch_id;
            const auto reply = hub.handle_http("POST", "/v1/runtime",
                    json{{"op", "experience"}, {"params", body}}.dump(), json::object(), headers);
            if (reply.status != expected) throw std::runtime_error("HTTP " + std::to_string(reply.status) + " expected " + std::to_string(expected) + ": " + reply.body);
            ++checks;
            return json::parse(reply.body);
        };
        auto record = [&](const std::string & query) {
            return post({{"action", "record"}, {"query", query}, {"source_ids", {source}}}).at("experience_id").get<std::string>();
        };
        auto verify = [&](const std::string & id) {
            return post({{"action", "verify"}, {"experience_id", id}, {"verification_source_id", evidence},
                    {"success", true}, {"note", "Reviewer observed the independent archive validation receipt."}}, 200, reviewer);
        };
        const auto id = record("read manifest");
        CHECK(post({{"action", "select"}, {"query", "read manifest"}}).at("examples").empty());
        post({{"action", "observe"}, {"source_id", source}, {"helped", true}}, 403);
        const json outcome{{"action", "verify"}, {"experience_id", id}, {"verification_source_id", evidence}, {"success", true}, {"note", "observed result"}};
        post(outcome, 403);
        auto claimed = outcome; claimed["outcome_score"] = 1.0; post(claimed, 400, reviewer);
        auto invalid = outcome; invalid["verification_source_id"] = foreign; post(invalid, 400, reviewer);
        const auto observed = verify(id);
        const auto outcome_id = observed.at("outcome_receipt").get<std::string>();
        CHECK(archive.verify_citations(owner, owner.branch_id, {outcome_id}).value("verified_count", 0) == 1);
        post(outcome, 409, reviewer);
        CHECK(!post({{"action", "select"}, {"query", "read manifest"}}).at("receipts").empty());
        post({{"action", "record"}, {"query", "q"}, {"source_ids", {foreign}}}, 400);
        post({{"action", "record"}, {"query", "q"}, {"source_ids", {source}}, {"examples", json::array()}}, 400);
        CHECK(post({{"action", "status"}, {"conversation_id", "foreign-conversation"}}).at("entries") == 0);
        post({{"action", "status"}}, 400, {{"X-Llama-Conversation-Id", "foreign-conversation"}});
        verify(record("find archive evidence")); verify(record("read manifest")); verify(record("find archive evidence"));
        const auto cancelled = hub.prefetch_experience_habits(owner.profile_id, owner.conversation_id, owner.branch_id,
                "read manifest", [] { return true; });
        CHECK(cancelled.at("cancelled") == true && cancelled.at("receipts").empty());
        const auto warmed = hub.prefetch_experience_habits(owner.profile_id, owner.conversation_id, owner.branch_id, "read manifest");
        CHECK(warmed.at("receipts").size() == 1);
        const auto & receipt = warmed.at("receipts").at(0);
        CHECK(receipt.at("warmed") == true && receipt.at("durable") == true);
        CHECK(receipt.at("observations") == 2 && receipt.at("context_observations") == 2);
        CHECK(!receipt.at("reads").empty());
        CHECK(archive.verify_citations(owner, owner.branch_id, {receipt.at("receipt_source_id").get<std::string>()}).value("verified_count", 0) == 1);
        CHECK(hub.prefetch_experience_habits(owner.profile_id, "foreign-conversation", owner.branch_id, "read manifest").at("receipts").empty());
        hub.record_visible_experience(owner, "final visible task", {{source, "user", "forged local snippet must be ignored", 0}});
        const auto status = post({{"action", "status"}});
        CHECK(status.at("entries") == 5 && status.at("verified_entries") == 4 && status.at("durable") == true);
        server_experience_replay::store restarted;
        const auto snapshot = root / "llama.cpp" / "rdna2-runtime" / "experience-replay.json";
        CHECK(restarted.open(snapshot.u8string(), &error));
        const server_experience_replay::scope scope{owner.profile_id, owner.conversation_id, owner.branch_id};
        CHECK(restarted.history(scope).size() == 5);
        CHECK(restarted.history(scope).back().outcome_receipt.empty());
        CHECK(restarted.history(scope).back().examples[0].text.find("forged local") == std::string::npos);
        // Exactly one post-record integrity case: damage this fixture's known
        // source generation, then refuse both explicit and prompt-tail replay.
        const auto count = [](const std::string & value) { return value.size(); };
        const auto before_damage = hub.render_prompt_tail_context(owner.profile_id, owner.conversation_id,
                owner.branch_id, "read manifest", 16384, count);
        CHECK(before_damage.find("Manifest names the archive evidence source") != std::string::npos);
        const auto profile = archive.root() / hash_sha256_hex(owner.profile_id.data(), owner.profile_id.size());
        sqlite3 * db = nullptr;
        CHECK(sqlite3_open_v2((profile / "archive.sqlite").u8string().c_str(), &db,
                SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr) == SQLITE_OK);
        sqlite3_stmt * row = nullptr;
        CHECK(sqlite3_prepare_v2(db, "SELECT b.relative_path FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 WHERE e.source_id=?1",
                -1, &row, nullptr) == SQLITE_OK);
        sqlite3_bind_text(row, 1, source.c_str(), -1, SQLITE_TRANSIENT);
        CHECK(sqlite3_step(row) == SQLITE_ROW);
        const auto relative = fs::u8path(reinterpret_cast<const char *>(sqlite3_column_text(row, 0)));
        sqlite3_finalize(row); sqlite3_close_v2(db);
        { std::ofstream damage(profile / relative, std::ios::binary | std::ios::app); damage << '!'; damage.flush(); CHECK(bool(damage)); }
        post({{"action", "select"}, {"query", "read manifest"}}, 409);
        const auto after_damage = hub.render_prompt_tail_context(owner.profile_id, owner.conversation_id,
                owner.branch_id, "read manifest", 16384, count);
        CHECK(after_damage.find("Manifest names the archive evidence source") == std::string::npos);
        std::cout << "experience-habit-host OK checks=" << checks << " fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << "FAIL: " << e.what() << "\n"; return 1; }
}
