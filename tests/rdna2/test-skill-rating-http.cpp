// Isolated RuntimeHub HTTP-handler integration. All capture/worker/timing
// receipts are deliberately synthetic test bytes; no inference is performed.
#include "server-runtime-hub.h"
#include "server-skill-measurement-receipts.h"
#include "skill-measurement-fixture.h"

#include <chrono>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
namespace receipts = server_skill_measurement_receipts;
namespace storage = server_skill_storage;
using test_json = nlohmann::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)
static void put(const fs::path & file, const std::string & bytes) {
    fs::create_directories(file.parent_path());
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), std::streamsize(bytes.size()));
    CHECK(bool(output));
}
static void environment(const char * name, const std::string & value) {
#if defined(_WIN32)
    CHECK(_putenv_s(name, value.c_str()) == 0);
#else
    CHECK(setenv(name, value.c_str(), 1) == 0);
#endif
}

struct synthetic_receipts {
    fs::path store, artifacts, skill;
    test_json model_a, model_b;
    synthetic_receipts(const fs::path & control, const fs::path & installed)
        : store(control / "skill-ratings/receipts"), artifacts(control / "skill-ratings/artifacts"), skill(installed),
          model_a({{"model_id", "synthetic-model-a"}, {"model_sha256", std::string(64, 'a')},
                   {"build_sha256", std::string(64, 'b')}, {"settings_sha256", std::string(64, 'c')}}),
          model_b({{"model_id", "synthetic-model-b"}, {"model_sha256", std::string(64, 'd')},
                   {"build_sha256", std::string(64, 'b')}, {"settings_sha256", std::string(64, 'e')}}) {
        model_a = synthetic_skill_measurement::identity("a").to_json();
        model_b = synthetic_skill_measurement::identity("b").to_json();
        fs::create_directories(store);
        put(artifacts / "captured.json", "{\"synthetic\":true,\"output\":\"fixture-only\"}\n");
        put(artifacts / "observations.json", "{\"synthetic\":true,\"elapsed_ns\":10000000}\n");
    }
    test_json row(const std::string & trial, bool a_success, bool b_success,
            const std::string & scope = "dedicated_loopback_capture") {
        test_json result = {{"action", "record"}, {"skill", "synthetic-analysis"},
            {"task", "SYNTHETIC HTTP fixture task"}, {"task_sha256", storage::sha256("synthetic measured task")},
            {"trial_id", trial}};
        for (const std::string role : {"a", "b"}) {
            const bool first = role == "a";
            test_json arm = {{"label", role}, {"success", first ? a_success : b_success},
                {"latency_ms", first ? 10.0 : 5.0}, {"tokens", size_t(3)}, {"model", first ? model_a : model_b}};
            const auto capture = receipts::artifact_digest(artifacts / "captured.json");
            const auto observations = receipts::artifact_digest(artifacts / "observations.json");
            test_json receipt = {{"schema", "skill_golden_measurement_v1"}, {"synthetic_test_only", true},
                {"measurement_scope", scope}, {"clock", "host_perf_counter_ns"}, {"trial_id", trial},
                {"task", result.at("task")}, {"task_sha256", result.at("task_sha256")}, {"skill", result.at("skill")},
                {"arm", role}, {"label", role}, {"model", arm.at("model")}, {"success", arm.at("success")},
                {"latency_ms", arm.at("latency_ms")}, {"tokens", arm.at("tokens")}, {"issued_at_ms", uint64_t(1)},
                {"skill_revision_sha256", receipts::skill_revision(skill)}, {"plan_sha256", std::string(64, '1')},
                {"reference_sha256", std::string(64, '2')}, {"golden_manifest_sha256", std::string(64, first ? '3' : '4')},
                {"golden_reference_sha256", std::string(64, first ? '5' : '6')},
                {"capture_sha256", capture}, {"observations_sha256", observations},
                {"captured", {{"path", (artifacts / "captured.json").u8string()}, {"sha256", capture}}},
                {"observations", {{"path", (artifacts / "observations.json").u8string()}, {"sha256", observations}}},
                {"capture_receipts", test_json::array({{{"synthetic", true}}})}};
            receipt["worker"] = synthetic_skill_measurement::worker(artifacts, role, arm.at("model"), std::string(64, '1'));
            receipt["settings_identity"] = synthetic_skill_measurement::settings_identity();
            receipt["request_settings_sha256"] = storage::sha256(synthetic_skill_measurement::request_settings().dump());
            receipt["effective_settings_sha256"] = storage::sha256(synthetic_skill_measurement::settings().dump());
            const auto bytes = receipt.dump()+"\n";
            arm["receipt_sha256"] = storage::sha256(bytes);
            storage::write_atomic(store / (arm.at("receipt_sha256").get<std::string>()+".json"), bytes);
            result[role] = arm;
        }
        return result;
    }
};

int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("provide private D: fixture base");
        const auto base = fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name() == L"D:");
#endif
        const auto root = base / ("rdna2-synthetic-skill-rating-http-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto workspace = root / "workspace";
#if defined(_WIN32)
        const auto control = root / "local-app-data/llama.cpp/rdna2-runtime";
#else
        const auto control = root / "temp/rdna2-runtime";
#endif
        const auto skill = workspace / ".agents/skills/synthetic-analysis";
        const std::string skill_bytes = "---\nname: synthetic-analysis\ndescription: Synthetic rating fixture only\n---\nNo inference.\r\n";
        put(skill / "SKILL.md", skill_bytes);
        put(skill / "manifest.json", "{\"required_tools\":[\"load_skill\"]}\r\n");
        environment("LOCALAPPDATA", (root / "local-app-data").u8string());
        environment("APPDATA", (root / "app-data").u8string());
        fs::create_directories(root / "temp");
        environment("TMPDIR", (root / "temp").u8string());
        environment("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        environment("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        environment("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        for (const char * field : {"LLAMA_RUNTIME_EMBED_MODEL", "LLAMA_RUNTIME_RERANK_MODEL", "LLAMA_RUNTIME_SMALL_MODEL"})
            environment(field, (root / "no-models/absent.gguf").u8string());
        auto & hub = server_runtime_hub::RuntimeHub::instance();
        hub.ensure_initialized(workspace.u8string(), control.u8string());
        const auto post = [&](test_json body, int status = 200) {
            const auto reply = hub.handle_http("POST", "/v1/runtime",
                    test_json{{"op", "skills.shootout"}, {"params", body}}.dump());
            if (reply.status != status) throw std::runtime_error("expected status " + std::to_string(status) +
                    ", got " + std::to_string(reply.status) + ": " + reply.body);
            ++checks;
            return test_json::parse(reply.body);
        };
        auto state = post({{"action", "status"}});
        CHECK(state.at("enabled") == true && state.at("healthy") == true && state.at("rows") == 0);
        CHECK(state.at("requires_host_receipt_verifier") == false);
        synthetic_receipts fixture(control, skill);
        const auto untrusted = fixture.row("synthetic-missing-receipts", true, false);
        auto missing = untrusted;
        missing["a"]["receipt_sha256"] = std::string(64, '0');
        const auto ratings_path = control / "skill-ratings/ratings.json";
        const auto empty_bytes = storage::read(ratings_path, 4 * 1024 * 1024);
        CHECK(post(missing, 400).at("ok") == false);
        auto wrong_identity = untrusted;
        wrong_identity["a"]["model"]["settings_sha256"] = std::string(64, '0');
        CHECK(post(wrong_identity, 400).at("ok") == false);
        CHECK(post(fixture.row("synthetic-component-only", true, false, "component_fixture"), 400).at("ok") == false);
        CHECK(storage::read(ratings_path, 4 * 1024 * 1024) == empty_bytes);
        const auto measured = fixture.row("synthetic-first", true, false);
        CHECK(post(measured).at("ok") == true);
        auto score = post({{"action", "model_rating"}, {"skill", "synthetic-analysis"}, {"model", fixture.model_a}});
        CHECK(score.at("rated") == true && score.at("samples") == 1 && score.at("successes") == 1);
        CHECK(score.at("model") == fixture.model_a && score.at("inputs")[0].at("tokens") == 3);
        test_json recommend = {{"action", "recommend"}, {"profile_id", "synthetic-profile"}, {"conversation_id", "synthetic-conversation"},
            {"branch_id", "synthetic-branch"}, {"task_id", "synthetic-task"}, {"task_sha256", storage::sha256("whole synthetic task")},
            {"skill", "synthetic-analysis"}, {"candidates", test_json::array({fixture.model_b, fixture.model_a})}};
        auto no_conversation = recommend;
        no_conversation.erase("conversation_id");
        CHECK(post(no_conversation, 400).at("ok") == false);
        auto bad_candidates = recommend;
        bad_candidates["candidates"] = "invalid";
        CHECK(post(bad_candidates, 400).at("ok") == false);
        const auto first = post(recommend);
        CHECK(first.at("ok") == true && first.at("recommendation_only") == true && first.at("reused") == false);
        CHECK(first.at("model") == fixture.model_a && storage::is_sha256(first.at("basis_sha256").get<std::string>()));
        CHECK(post(fixture.row("synthetic-later-1", false, true)).at("ok") == true);
        CHECK(post(fixture.row("synthetic-later-2", false, true)).at("ok") == true);
        const auto sticky = post(recommend);
        CHECK(sticky.at("model") == fixture.model_a && sticky.at("reused") == true && sticky.at("basis_sha256") == first.at("basis_sha256"));
        auto other_branch = recommend;
        other_branch["branch_id"] = "independent-branch";
        CHECK(post(other_branch).at("model") == fixture.model_b);
        auto changed_task = recommend;
        changed_task["task_sha256"] = storage::sha256("changed task");
        CHECK(post(changed_task, 400).at("ok") == false);
        const auto captured = fixture.artifacts / "captured.json";
        const auto captured_bytes = storage::read(captured, 4 * 1024 * 1024);
        const auto committed = storage::read(ratings_path, 4 * 1024 * 1024);
        const auto receipt_path = fixture.store / (measured.at("a").at("receipt_sha256").get<std::string>()+".json");
        const auto receipt_bytes = storage::read(receipt_path, 4 * 1024 * 1024);
        put(receipt_path, receipt_bytes+" ");
        CHECK(post(measured, 400).at("ok") == false);
        CHECK(post(recommend, 400).at("ok") == false);
        CHECK(storage::read(ratings_path, 4 * 1024 * 1024) == committed);
        put(receipt_path, receipt_bytes);
        put(captured, captured_bytes+" ");
        CHECK(post(measured, 400).at("ok") == false);
        CHECK(post(recommend, 400).at("ok") == false);
        CHECK(post({{"action", "model_rating"}, {"skill", "synthetic-analysis"}, {"model", fixture.model_a}}).at("rated") == false);
        CHECK(storage::read(ratings_path, 4 * 1024 * 1024) == committed);
        put(captured, captured_bytes);
        put(skill / "SKILL.md", skill_bytes+" ");
        CHECK(post(recommend, 400).at("ok") == false);
        put(skill / "SKILL.md", skill_bytes);
        CHECK(post(recommend).at("model") == fixture.model_a);
        auto finish = recommend; finish["action"] = "finish";
        CHECK(post(finish).at("ok") == true);
        const auto after_finish = post(changed_task);
        CHECK(after_finish.at("model") == fixture.model_b && after_finish.at("reused") == false);
        CHECK(post({{"action", "status"}}).at("rows") == 3);
        CHECK(post({{"action", "unknown"}}, 400).at("ok") == false);
        std::cout << "synthetic-skill-rating-http checks=" << checks << " PASS; fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "synthetic-skill-rating-http FAIL: " << ex.what() << "\n";
        return 1;
    }
}
