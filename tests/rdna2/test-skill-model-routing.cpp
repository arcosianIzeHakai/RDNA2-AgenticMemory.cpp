// 1259: real durable control-file IO, deterministic measured-receipt fixtures.
// No model, server, GPU or external process is started.
#include "server-skills-runtime.h"
#include "server-skill-storage.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

namespace fs = std::filesystem;
namespace storage = server_skill_storage;
using namespace server_skills_runtime;
using json = nlohmann::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static void overwrite(const fs::path & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
    CHECK(bool(out));
}

static model_identity model(const std::string & name, char version) {
    return {name, std::string(64, version), std::string(64, 'b'), std::string(64, 'c')};
}

static json measurement(const shootout & row, const shootout_arm & arm) {
    return {{"trial_id", row.trial_id}, {"task_sha256", row.task_sha256}, {"skill", row.skill},
            {"model", arm.model.to_json()}, {"success", arm.success},
            {"latency_ms", arm.latency_ms}, {"tokens", arm.tokens}};
}

struct measured_fixture {
    std::map<std::string, json> trusted;
    shootout row(const std::string & id, const model_identity & a, const model_identity & b,
            bool a_ok, bool b_ok, double a_ms = 100, double b_ms = 1) {
        shootout out{"analysis", "deterministic fixture task", {"a", a_ok, a_ms, a_ok ? size_t(32) : 0},
                     {"b", b_ok, b_ms, b_ok ? size_t(32) : 0}, 0};
        out.trial_id = id;
        out.task_sha256 = storage::sha256("fixture task:" + id);
        out.a.model = a;
        out.b.model = b;
        for (auto * arm : {&out.a, &out.b}) {
            const auto source = measurement(out, *arm);
            arm->receipt_sha256 = storage::sha256(source.dump());
            trusted[arm->receipt_sha256] = source;
        }
        return out;
    }
    rating_table::measurement_verifier verifier() {
        return [this](const shootout & row, std::string & error) {
            for (const auto * arm : {&row.a, &row.b}) {
                const auto it = trusted.find(arm->receipt_sha256);
                if (it == trusted.end() || it->second != measurement(row, *arm)) {
                    error = "fixture receipt does not attest measured inputs";
                    return false;
                }
            }
            return true;
        };
    }
};

int main(int argc, char ** argv) {
    try {
        const fs::path base = argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path();
        const auto root = base / ("rdna2-skill-model-routing-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        const auto a = model("model-a", 'a'), b = model("model-b", 'd'), unknown = model("unmeasured", 'e');
        const std::string task_hash = storage::sha256("whole task"), changed_task = storage::sha256("different task");
        std::string error;
        measured_fixture fixture;

        rating_table legacy;
        CHECK(legacy.record({"analysis", "old API", {"a", true, 5, 3}, {"b", false, 0, 0}, 0}, &error));
        CHECK(legacy.for_skill("analysis").at("wins") == 1);
        CHECK(!legacy.for_model("analysis", a).at("rated").get<bool>());
        CHECK(!legacy.select_for_task("scope", "task", task_hash, "analysis", {a, b}, &error).at("ok").get<bool>());

        const auto path = root / "ratings.json";
        rating_table table;
        CHECK(table.open(path.u8string(), &error));
        const auto authentic = fixture.row("initial-0", a, b, true, true);
        CHECK(!table.record(authentic, &error)); // no verifier: no reservation or file
        CHECK(!fs::exists(path));
        table.set_measurement_verifier(fixture.verifier());
        auto fabricated = authentic;
        fabricated.a.tokens += 1;
        CHECK(!table.record(fabricated, &error)); // cannot poison the real trial ID
        CHECK(!fs::exists(path));
        std::vector<shootout> initial;
        for (int i = 0; i < 4; ++i) {
            initial.push_back(fixture.row("initial-" + std::to_string(i), a, b, true, i < 2));
            CHECK(table.record(initial.back(), &error));
        }
        const auto a_score = table.for_model("analysis", a), b_score = table.for_model("analysis", b);
        CHECK(a_score.at("samples") == 4 && a_score.at("successes") == 4);
        CHECK(b_score.at("samples") == 4 && b_score.at("successes") == 2);
        CHECK(a_score.at("success_rate_lb").get<double>() > b_score.at("success_rate_lb").get<double>());
        CHECK(a_score.at("inputs").size() == 4);
        CHECK(!table.for_model("analysis", unknown).at("eligible").get<bool>());

        const auto bytes = storage::read(path, 4 * 1024 * 1024);
        CHECK(table.record(initial.front(), &error));
        CHECK(storage::read(path, 4 * 1024 * 1024) == bytes); // duplicate retry has no write or sample
        auto changed = initial.front();
        changed.a.tokens += 1;
        CHECK(!table.record(changed, &error));
        CHECK(table.ratings().at("rows") == 4);
        for (double latency : {-1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
            auto invalid = fixture.row("bad-latency", a, b, true, true);
            invalid.a.latency_ms = latency;
            CHECK(!table.record(invalid, &error));
        }
        auto partial = fixture.row("partial", a, b, true, true);
        partial.a.model.settings_sha256.clear();
        CHECK(!table.record(partial, &error));
        CHECK(storage::read(path, 4 * 1024 * 1024) == bytes);

        auto first = table.select_for_task("scope", "whole-task", task_hash, "analysis", {b, a, unknown}, &error);
        CHECK(first.at("ok").get<bool>() && !first.at("reused").get<bool>());
        CHECK(first.at("model") == a.to_json()); // verified success dominates lower latency
        for (int i = 0; i < 12; ++i) CHECK(table.record(fixture.row("later-" + std::to_string(i), a, b, false, true), &error));
        CHECK(table.for_model("analysis", b).at("success_rate_lb").get<double>() >
              table.for_model("analysis", a).at("success_rate_lb").get<double>());
        auto sticky = table.select_for_task("scope", "whole-task", task_hash, "analysis", {a, b}, &error);
        CHECK(sticky.at("model") == a.to_json() && sticky.at("reused").get<bool>());
        CHECK(sticky.at("basis_sha256") == first.at("basis_sha256"));
        CHECK(table.select_for_task("scope", "new-task", task_hash, "analysis", {a, b}, &error).at("model") == b.to_json());
        CHECK(table.select_for_task("other-scope", "whole-task", task_hash, "analysis", {a, b}, &error).at("model") == b.to_json());
        CHECK(!table.select_for_task("scope", "whole-task", changed_task, "analysis", {a, b}, &error).at("ok").get<bool>());
        CHECK(!table.select_for_task("scope", "whole-task", task_hash, "other-skill", {a, b}, &error).at("ok").get<bool>());
        CHECK(!table.select_for_task("scope", "whole-task", task_hash, "analysis", {b}, &error).at("ok").get<bool>());
        auto altered_a = a;
        altered_a.settings_sha256 = std::string(64, 'f');
        CHECK(!table.select_for_task("scope", "whole-task", task_hash, "analysis", {altered_a, b}, &error).at("ok").get<bool>());

        table.set_max_rows(1);
        CHECK(table.ratings().at("rows") == 1);
        CHECK(table.record(initial.front(), &error)); // seen IDs survive row pruning
        CHECK(table.ratings().at("rows") == 1);
        CHECK(table.select_for_task("scope", "whole-task", task_hash, "analysis", {a, b}, &error).at("model") == a.to_json());
        rating_table reopened;
        CHECK(reopened.open(path.u8string(), &error));
        CHECK(!reopened.for_skill("analysis").at("rated").get<bool>());
        CHECK(reopened.score("analysis") == 0.0);
        CHECK(!reopened.select_for_task("scope", "whole-task", task_hash, "analysis", {a, b}, &error).at("ok").get<bool>());
        reopened.set_measurement_verifier(fixture.verifier());
        CHECK(reopened.for_skill("analysis").at("rated").get<bool>());
        CHECK(reopened.select_for_task("scope", "whole-task", task_hash, "analysis", {a, b}, &error).at("model") == a.to_json());
        const auto receipt = initial.front().a.receipt_sha256;
        const auto saved_receipt = fixture.trusted.at(receipt);
        fixture.trusted[receipt]["tokens"] = 999;
        CHECK(!reopened.select_for_task("scope", "whole-task", task_hash, "analysis", {a, b}, &error).at("ok").get<bool>());
        fixture.trusted[receipt] = saved_receipt;
        CHECK(reopened.finish_task("scope", "whole-task", &error));
        CHECK(reopened.select_for_task("scope", "whole-task", changed_task, "analysis", {a, b}, &error).at("model") == b.to_json());

        rating_table ties;
        ties.set_measurement_verifier(fixture.verifier());
        CHECK(ties.record(fixture.row("speed", a, b, true, true, 100, 10), &error));
        CHECK(ties.select_for_task("s", "t", task_hash, "analysis", {a, b}, &error).at("model") == b.to_json());
        rating_table stable_tie;
        stable_tie.set_measurement_verifier(fixture.verifier());
        CHECK(stable_tie.record(fixture.row("stable-tie", a, b, true, true, 10, 10), &error));
        CHECK(stable_tie.select_for_task("s", "t", task_hash, "analysis", {b, a}, &error).at("model") == a.to_json());
        stable_tie.set_measurement_verifier([](const shootout &, std::string &) -> bool { throw std::runtime_error("unavailable receipt"); });
        CHECK(!stable_tie.for_model("analysis", a).at("rated").get<bool>());
        CHECK(!stable_tie.for_skill("analysis").at("rated").get<bool>());
        CHECK(!stable_tie.record(fixture.row("throwing-verifier", a, b, true, true), &error));

        // Two independent writers cannot silently overwrite each other.
        const auto concurrent_path = root / "concurrent.json";
        rating_table writer_a, writer_b;
        CHECK(writer_a.open(concurrent_path.u8string(), &error));
        CHECK(writer_b.open(concurrent_path.u8string(), &error));
        writer_a.set_measurement_verifier(fixture.verifier());
        writer_b.set_measurement_verifier(fixture.verifier());
        CHECK(writer_a.record(initial.front(), &error));
        const auto committed = storage::read(concurrent_path, 4 * 1024 * 1024);
        CHECK(!writer_b.record(initial.back(), &error));
        CHECK(storage::read(concurrent_path, 4 * 1024 * 1024) == committed);
        CHECK(!writer_b.storage_status().at("healthy").get<bool>());
        CHECK(writer_b.open(concurrent_path.u8string(), &error));
        CHECK(writer_b.record(initial.back(), &error));

        // Corrupt/truncated/ambiguous stores are never reset or overwritten.
        const auto good = storage::read(path, 4 * 1024 * 1024);
        const auto doc = json::parse(good);
        auto semantic = doc;
        semantic["payload"]["rows"][0]["a"]["tokens"] = 77;
        semantic["sha256"] = storage::sha256(semantic["payload"].dump());
        for (const std::string & bad : {good.substr(0, good.size() / 2), semantic.dump(),
                std::string("{\"payload\":") + doc.at("payload").dump() + ",\"sha256\":\"" +
                    doc.at("sha256").get<std::string>() + "\",\"sha256\":\"" + doc.at("sha256").get<std::string>() + "\"}",
                std::string("{\"payload\":") + doc.at("payload").dump() + ",\"sha256\":\"" + std::string(64, '0') + "\"}"}) {
            const auto bad_path = root / "invalid.json";
            overwrite(bad_path, bad);
            rating_table refused;
            CHECK(!refused.open(bad_path.u8string(), &error));
            CHECK(!refused.record(initial.front(), &error));
            CHECK(storage::read(bad_path, 4 * 1024 * 1024) == bad);
        }
        std::cout << "skill-model-routing checks=" << checks << " PASS; fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "skill-model-routing FAIL: " << ex.what() << "\n";
        return 1;
    }
}
