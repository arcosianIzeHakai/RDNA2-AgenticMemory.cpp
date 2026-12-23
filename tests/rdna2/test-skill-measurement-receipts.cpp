// Synthetic receipt-adapter fixtures only. The dedicated_loopback_capture
// label below is deliberately fabricated to exercise validation; no timing,
// model output or performance claim in this test is a real measurement.
#include "server-skill-measurement-receipts.h"
#include "skill-measurement-fixture.h"

#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>

namespace fs = std::filesystem;
namespace storage = server_skill_storage;
namespace receipts = server_skill_measurement_receipts;
using namespace server_skills_runtime;
using json = nlohmann::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static void overwrite(const fs::path & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
    CHECK(bool(out));
}

struct synthetic_fixture {
    fs::path owner, store, captured, observations, skill;
    bool dio;
    shootout row;
    json a, b;
    synthetic_fixture(const fs::path & root, bool use_dio = false) : owner(root / "operator"), store(owner / "receipts"),
            captured(owner / "artifacts/captured.json"), observations(owner / "artifacts/observations.json"), skill(owner / "skill"), dio(use_dio) {
        fs::create_directories(store);
        fs::create_directories(captured.parent_path());
        fs::create_directories(skill);
        overwrite(skill / "SKILL.md", "# Synthetic skill\r\nFixture only.\r\n");
        overwrite(skill / "manifest.json", "{\"synthetic\":true}\r\n");
        overwrite(captured, R"({"synthetic":true,"turns":[{"output":"fixture-only"}]})");
        overwrite(observations, R"({"synthetic":true,"samples":[{"elapsed_ns":10000000}]})");
        row.skill = "synthetic-analysis";
        row.task = "SYNTHETIC component task; no inference";
        row.task_sha256 = storage::sha256(row.task);
        row.trial_id = "synthetic-trial";
        row.a = {"a", true, 10.0, 3, {"synthetic-model-a", std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c')}, ""};
        row.b = {"b", false, 20.0, 0, {"synthetic-model-b", std::string(64, 'd'), std::string(64, 'b'), std::string(64, 'e')}, ""};
        row.a.model = synthetic_skill_measurement::identity("a", dio);
        row.b.model = synthetic_skill_measurement::identity("b", dio);
        a = arm(row.a);
        b = arm(row.b);
        seal();
    }
    json arm(const shootout_arm & value) const {
        const auto capture_hash = receipts::artifact_digest(captured), observations_hash = receipts::artifact_digest(observations);
        json result = {{"schema", "skill_golden_measurement_v1"}, {"synthetic_test_only", true},
            {"measurement_scope", "dedicated_loopback_capture"}, {"clock", "host_perf_counter_ns"},
            {"trial_id", row.trial_id}, {"task", row.task}, {"task_sha256", row.task_sha256},
            {"skill", row.skill}, {"arm", value.label}, {"label", value.label}, {"model", value.model.to_json()},
            {"success", value.success}, {"latency_ms", value.latency_ms}, {"tokens", value.tokens},
            {"issued_at_ms", uint64_t(1)}, {"skill_revision_sha256", receipts::skill_revision(skill)},
            {"plan_sha256", std::string(64, '2')}, {"reference_sha256", std::string(64, '3')},
            {"golden_manifest_sha256", std::string(64, value.label == "a" ? '4' : '5')},
            {"golden_reference_sha256", std::string(64, value.label == "a" ? '6' : '7')},
            {"capture_sha256", capture_hash}, {"observations_sha256", observations_hash},
            {"captured", {{"path", captured.u8string()}, {"sha256", capture_hash}}},
            {"observations", {{"path", observations.u8string()}, {"sha256", observations_hash}}},
            {"capture_receipts", json::array({{{"synthetic", true}, {"request_sha256", std::string(64, '8')}}})}};
        result["worker"] = synthetic_skill_measurement::worker(owner, value.label, value.model.to_json(), std::string(64, '2'), dio);
        result["settings_identity"] = synthetic_skill_measurement::settings_identity(dio);
        result["request_settings_sha256"] = storage::sha256(synthetic_skill_measurement::request_settings().dump());
        result["effective_settings_sha256"] = storage::sha256(synthetic_skill_measurement::settings(dio).dump());
        return result;
    }
    void seal_one(shootout_arm & value, const std::string & bytes) {
        value.receipt_sha256 = storage::sha256(bytes);
        storage::write_atomic(store / (value.receipt_sha256 + ".json"), bytes);
    }
    void seal() { seal_one(row.a, a.dump()+"\n"); seal_one(row.b, b.dump()+"\n"); }
    bool verify(const shootout & value, std::string & error) const {
        return receipts::verify(store, value, receipts::skill_revision(skill), error);
    }
};

int main(int argc, char ** argv) {
    try {
        const auto base = argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path();
        const auto root = base / ("rdna2-synthetic-skill-receipts-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        synthetic_fixture fixture(root);
        std::string error;
        // Independent explicit byte material cross-checks framing and CRLF.
        const auto frame = [](const std::string & bytes) { return std::to_string(bytes.size()) + ":" + bytes; };
        const auto skill_bytes = storage::read(fixture.skill / "SKILL.md", 4 * 1024 * 1024);
        const auto manifest_bytes = storage::read(fixture.skill / "manifest.json", 4 * 1024 * 1024);
        const auto material = std::string("skill_revision_v1") + frame("SKILL.md") + frame("present") + frame(skill_bytes) +
                frame("manifest.json") + frame("present") + frame(manifest_bytes) + frame("macros.json") + frame("absent");
        CHECK(receipts::skill_revision(fixture.skill) == storage::sha256(material));
        const auto missing = root / "missing-skill";
        fs::create_directories(missing);
        bool missing_refused = false;
        try { receipts::skill_revision(missing); } catch (const std::exception &) { missing_refused = true; }
        CHECK(missing_refused);
        CHECK(fixture.verify(fixture.row, error));
        CHECK(error.empty());
        rating_table table;
        const auto ratings_path = fixture.owner / "ratings.json";
        CHECK(table.open(ratings_path.u8string(), &error));
        table.set_measurement_verifier([&](const shootout & row, std::string & why) { return fixture.verify(row, why); });
        CHECK(table.record(fixture.row, &error));
        CHECK(table.for_model(fixture.row.skill, fixture.row.a.model).at("samples") == 1);
        const auto committed = storage::read(ratings_path, 4 * 1024 * 1024);
        const auto original_a = fixture.a, original_b = fixture.b;
        const auto original_row = fixture.row;
        const auto reject = [&](const shootout & row) {
            CHECK(!fixture.verify(row, error));
            CHECK(!error.empty());
            CHECK(!table.record(row, &error));
            CHECK(table.ratings().at("rows") == 1);
            CHECK(storage::read(ratings_path, 4 * 1024 * 1024) == committed);
        };
        const auto bad_receipt = [&](const std::function<void(json &)> & mutate) {
            fixture.a = original_a; fixture.b = original_b; fixture.row = original_row;
            mutate(fixture.a);
            fixture.seal();
            reject(fixture.row);
        };
        bad_receipt([](json & j) { j["measurement_scope"] = "component_fixture"; });
        bad_receipt([](json & j) { j["schema"] = "other"; });
        bad_receipt([](json & j) { j["clock"] = "model_reported"; });
        bad_receipt([](json & j) { j["trial_id"] = "other-trial"; });
        bad_receipt([](json & j) { j["task"] = "other task"; });
        bad_receipt([](json & j) { j["task_sha256"] = std::string(64, '9'); });
        bad_receipt([](json & j) { j["skill"] = "other-skill"; });
        bad_receipt([](json & j) { j["arm"] = "b"; });
        bad_receipt([](json & j) { j["label"] = "b"; });
        bad_receipt([](json & j) { j["model"]["model_id"] = "other-model"; });
        for (const char * field : {"model_sha256", "build_sha256", "settings_sha256"})
            bad_receipt([&](json & j) { j["model"][field] = std::string(64, 'f'); });
        bad_receipt([](json & j) { j["success"] = false; });
        bad_receipt([](json & j) { j["success"] = 1; });
        bad_receipt([](json & j) { j["latency_ms"] = 11.0; });
        bad_receipt([](json & j) { j["tokens"] = 4; });
        bad_receipt([](json & j) { j["issued_at_ms"] = -1; });
        for (const char * field : {"skill_revision_sha256", "plan_sha256", "reference_sha256"})
            bad_receipt([&](json & j) { j[field] = std::string(64, '9'); });
        for (const char * field : {"golden_manifest_sha256", "golden_reference_sha256", "capture_sha256", "observations_sha256"})
            bad_receipt([&](json & j) { j[field] = "invalid hash"; });
        bad_receipt([](json & j) { j["capture_receipts"] = json::array(); });
        bad_receipt([](json & j) { j["capture_receipts"] = "not an array"; });
        bad_receipt([](json & j) { j.erase("worker"); });
        bad_receipt([](json & j) { j["worker"]["sha256"] = std::string(64, '0'); });
        bad_receipt([](json & j) { j["settings_identity"]["request_settings"]["temperature"] = 1; });
        bad_receipt([](json & j) { j["settings_identity"]["effective_worker_settings"]["n_threads"] = 3; });
        bad_receipt([](json & j) { j["settings_identity"]["unexpected"] = true; });
        bad_receipt([](json & j) { j["request_settings_sha256"] = std::string(64, '0'); });
        bad_receipt([](json & j) { j["effective_settings_sha256"] = std::string(64, '0'); });
        bad_receipt([](json & j) { j["captured"]["sha256"] = std::string(64, 'f'); });
        bad_receipt([](json & j) { j["observations"]["sha256"] = std::string(64, 'f'); });
        bad_receipt([](json & j) { j["captured"]["path"] = "relative.json"; });
        bad_receipt([&](json & j) { j["captured"]["path"] = (fixture.owner / "missing.json").u8string(); });
        const auto outside = root / "outside.json";
        overwrite(outside, storage::read(fixture.captured, 4 * 1024 * 1024));
        bad_receipt([&](json & j) { j["captured"]["path"] = outside.u8string(); });
        bad_receipt([&](json & j) { j["captured"]["path"] = (fixture.owner / "../outside.json").u8string(); });
        // A lexical owner prefix cannot make a sibling directory eligible.
        const auto sibling = root / "operator-other/captured.json";
        fs::create_directories(sibling.parent_path());
        overwrite(sibling, storage::read(fixture.captured, 4 * 1024 * 1024));
        bad_receipt([&](json & j) { j["captured"]["path"] = sibling.u8string(); });
        fixture.a = original_a; fixture.b = original_b; fixture.row = original_row; fixture.seal();
        auto changed_row = fixture.row;
        changed_row.a.label = "not-a";
        reject(changed_row);
        changed_row = fixture.row; changed_row.a.receipt_sha256 = "../outside";
        reject(changed_row);
        changed_row = fixture.row; changed_row.a.receipt_sha256 = std::string(64, '0');
        reject(changed_row);
        // Exact receipt bytes, not a normalized JSON representation, are bound.
        overwrite(fixture.store / (fixture.row.a.receipt_sha256 + ".json"), original_a.dump()+" \n");
        reject(fixture.row);
        fixture.seal();
        fixture.seal_one(fixture.row.a, "{\"schema\":\"skill_golden_measurement_v1\",\"schema\":\"other\"}");
        reject(fixture.row);
        fixture.row = original_row; fixture.seal();
        const auto worker_path = fs::u8path(original_a.at("worker").at("path").get<std::string>());
        const auto worker_bytes = storage::read(worker_path, 4 * 1024 * 1024);
        const auto worker_original = json::parse(worker_bytes);
        const auto bad_worker = [&](const std::function<void(json &)> & mutate) {
            auto proof = worker_original;
            mutate(proof);
            const auto bytes = proof.dump()+"\n";
            overwrite(worker_path, bytes);
            fixture.a = original_a; fixture.b = original_b; fixture.row = original_row;
            fixture.a["worker"]["sha256"] = storage::sha256(bytes);
            fixture.seal();
            reject(fixture.row);
            overwrite(worker_path, worker_bytes);
        };
        bad_worker([](json & j) { j["schema"] = "component_fixture"; });
        bad_worker([](json & j) { j.erase("worker_kind"); });
        bad_worker([](json & j) { j["worker_kind"] = "component_fixture"; });
        bad_worker([](json & j) { for (auto & snapshot : j["snapshots"]) snapshot["model_file_pin"] = json::object(); });
        bad_worker([](json & j) { j["association"] = "component_fixture"; });
        bad_worker([](json & j) { j["arm"] = "b"; });
        bad_worker([](json & j) { j["plan_sha256"] = std::string(64, '9'); });
        bad_worker([](json & j) { j["endpoint"]["host"] = "example.com"; });
        bad_worker([](json & j) { j["endpoint"]["port"] = uint64_t(0); });
        bad_worker([](json & j) { j["endpoint"]["port"] = uint64_t(65536); });
        bad_worker([](json & j) { j["effective_settings_sha256"] = "invalid"; });
        bad_worker([](json & j) { j["effective_settings"]["n_threads"] = 3;
            j["effective_settings_sha256"] = storage::sha256(j["effective_settings"].dump()); });
        bad_worker([](json & j) { j["snapshots"] = json::array(); });
        bad_worker([](json & j) { j["snapshots"][0]["pid"] = uint64_t(0); });
        bad_worker([](json & j) { j["snapshots"][0]["process_start_time_us"] = uint64_t(0); });
        bad_worker([](json & j) { j["snapshots"][1]["pid"] = uint64_t(99); });
        bad_worker([](json & j) { j["snapshots"][1]["listener_pid"] = uint64_t(99); });
        bad_worker([](json & j) { j["snapshots"][1]["process_start_time_us"] = uint64_t(99); });
        bad_worker([](json & j) { j["snapshots"][1]["executable"]["sha256"] = std::string(64, '9'); });
        bad_worker([](json & j) { j["snapshots"][1]["loaded_model"]["sha256"] = std::string(64, '9'); });
        bad_worker([](json & j) { j["snapshots"][1]["template"]["sha256"] = std::string(64, '9'); });
        bad_worker([](json & j) { j["snapshots"][1]["runtime_files"] = json::array(); });
        bad_worker([](json & j) { j["snapshots"][1]["command"] = json::array(); });
        for (const char * artifact : {"startup_log", "worker_settings_receipt"}) {
            const auto path = fs::u8path(worker_original.at(artifact).at("path").get<std::string>());
            const auto original = storage::read(path, 4 * 1024 * 1024);
            fixture.a = original_a; fixture.b = original_b; fixture.row = original_row; fixture.seal();
            overwrite(path, original+" ");
            reject(fixture.row);
            overwrite(path, original);
        }
        fixture.a = original_a; fixture.b = original_b; fixture.row = original_row; fixture.seal();
        overwrite(worker_path, worker_bytes+" ");
        reject(fixture.row);
        overwrite(worker_path, worker_bytes);
        const auto capture_bytes = storage::read(fixture.captured, 4 * 1024 * 1024);
        overwrite(fixture.captured, capture_bytes+" ");
        reject(fixture.row);
        CHECK(!table.for_model(fixture.row.skill, fixture.row.a.model).at("rated").get<bool>());
        overwrite(fixture.captured, capture_bytes);
        const auto observations_bytes = storage::read(fixture.observations, 4 * 1024 * 1024);
        overwrite(fixture.observations, observations_bytes+" ");
        reject(fixture.row);
        overwrite(fixture.observations, observations_bytes);
        overwrite(fixture.skill / "SKILL.md", skill_bytes+" ");
        reject(fixture.row);
        overwrite(fixture.skill / "SKILL.md", skill_bytes);
        overwrite(fixture.skill / "manifest.json", manifest_bytes+" ");
        reject(fixture.row);
        overwrite(fixture.skill / "manifest.json", manifest_bytes);
        overwrite(fixture.skill / "macros.json", ""); // absent differs from present-empty
        reject(fixture.row);
        CHECK(receipts::skill_revision(fixture.skill) != storage::sha256(material));
        // Restore the absent state by moving the fixture file, preserving it.
        fs::rename(fixture.skill / "macros.json", root / "synthetic-empty-macros.saved");
        CHECK(receipts::skill_revision(fixture.skill) == storage::sha256(material));
        CHECK(fixture.verify(fixture.row, error));
        CHECK(table.record(fixture.row, &error)); // restored evidence permits idempotent retry
        CHECK(table.ratings().at("rows") == 1);
        // Pure byte fixtures for the DIO proof branch: no GPU, pin helper,
        // live process or actual model mapping is involved.
        synthetic_fixture dio_fixture(root / "synthetic-dio", true);
        CHECK(dio_fixture.verify(dio_fixture.row, error));
        rating_table dio_table;
        const auto dio_store = dio_fixture.owner / "ratings.json";
        CHECK(dio_table.open(dio_store.u8string(), &error));
        dio_table.set_measurement_verifier([&](const shootout & row, std::string & why) { return dio_fixture.verify(row, why); });
        CHECK(dio_table.record(dio_fixture.row, &error));
        const auto dio_committed = storage::read(dio_store, 4 * 1024 * 1024);
        const auto dio_a = dio_fixture.a, dio_b = dio_fixture.b;
        const auto dio_row = dio_fixture.row;
        const auto dio_proof_path = fs::u8path(dio_a.at("worker").at("path").get<std::string>());
        const auto dio_proof_bytes = storage::read(dio_proof_path, 4 * 1024 * 1024);
        const auto bad_dio = [&](const std::function<void(json &)> & mutate) {
            auto proof = json::parse(dio_proof_bytes);
            mutate(proof);
            const auto bytes = proof.dump()+"\n";
            overwrite(dio_proof_path, bytes);
            dio_fixture.a = dio_a; dio_fixture.b = dio_b; dio_fixture.row = dio_row;
            dio_fixture.a["worker"]["sha256"] = storage::sha256(bytes);
            dio_fixture.seal();
            CHECK(!dio_fixture.verify(dio_fixture.row, error));
            CHECK(!dio_table.record(dio_fixture.row, &error));
            CHECK(storage::read(dio_store, 4 * 1024 * 1024) == dio_committed);
            overwrite(dio_proof_path, dio_proof_bytes);
        };
        bad_dio([](json & j) { for (auto & s : j["snapshots"]) s.erase("model_file_pin"); });
        for (const char * key : {"volume_serial", "file_id", "share_mode", "path", "sha256"})
            bad_dio([&](json & j) { for (auto & s : j["snapshots"]) s["model_file_pin"][key] = "invalid"; });
        bad_dio([](json & j) { for (auto & s : j["snapshots"]) s["model_file_pin"]["size_bytes"] = uint64_t(0); });
        bad_dio([](json & j) { for (auto & s : j["snapshots"]) s["model_file_pin"]["owner_pid"] = uint64_t(0); });
        bad_dio([](json & j) { for (auto & s : j["snapshots"]) s["model_file_pin"]["ready_at_us"] = uint64_t(123457); });
        bad_dio([](json & j) { for (auto & s : j["snapshots"]) s["model_file_pin"]["last_write_ticks"] = "invalid"; });
        bad_dio([](json & j) { j["snapshots"][1]["model_file_pin"]["file_id"] = std::string(32, 'c'); });
        std::cout << "synthetic-skill-measurement-receipts checks=" << checks << " PASS; fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "synthetic-skill-measurement-receipts FAIL: " << ex.what() << "\n";
        return 1;
    }
}
