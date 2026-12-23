#include "server-advisory-plan.h"
#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
using server_memory_archive::json;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

int main() {
    const fs::path cwd = fs::absolute(fs::current_path());
    if (cwd.root_name() != L"D:") {
        std::fputs("Advisory fixture must run on D:\n", stderr);
        return 1;
    }
    const fs::path root = cwd / ("advisory-plan-fixture-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    bool owned = false;
    try {
        CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));
        owned = true;

        server_advisory_plan::input measured;
        measured.hardware_fingerprint = "gpu-fingerprint-fixture";
        measured.model_identity = "qwen-kimi-q8";
        measured.quantization = "Q8_0";
        measured.context_tokens = 262144;
        measured.effective_config_sha256 = hash_sha256_hex("effective-config", 16);
        measured.measured_profiles.push_back({
            "evt-0000000000000000000000000000000000000000000000000000000000000000",
            "D-volume-cache-recorded", 125.5, 2.0, std::nullopt, 0, 8.25});

        const auto plan = server_advisory_plan::build(measured);
        CHECK(plan.payload.at("schema") == "runtime_advisory_plan_v1");
        CHECK(plan.payload.at("status") == "advisory");
        CHECK(plan.payload.at("preset_changes") == false);
        CHECK(plan.scope_key.size() == 64 && plan.source_key.size() == 64);
        CHECK(plan.payload.at("recommendations").size() == 2);
        CHECK(plan.payload.at("measurements")[0].at("kv_bytes") == "not_recorded");
        CHECK(plan.payload.at("measurements")[0].at("offload_bytes").at("value") == 0);
        CHECK(plan.payload.at("not_recorded").size() == 1);
        CHECK(plan.payload.at("not_recorded")[0] == "kv_bytes");
        for (const auto & item : plan.payload.at("recommendations")) {
            CHECK(item.at("scope") == "advisory measurement only; settings remain fixed");
            CHECK(item.at("action").get<std::string>().find("lower") == std::string::npos);
            CHECK(item.at("action").get<std::string>().find("change") == std::string::npos);
        }

        auto changed_hardware = measured;
        changed_hardware.hardware_fingerprint = "different-gpu";
        CHECK(server_advisory_plan::build(changed_hardware).scope_key != plan.scope_key);
        auto changed_model = measured;
        changed_model.model_identity = "different-model";
        CHECK(server_advisory_plan::build(changed_model).scope_key != plan.scope_key);
        auto changed_config = measured;
        changed_config.context_tokens++;
        CHECK(server_advisory_plan::build(changed_config).scope_key != plan.scope_key);

        server_advisory_plan::input missing;
        missing.hardware_fingerprint = "gpu-fingerprint-fixture";
        missing.model_identity = "qwen-kimi-q8";
        missing.quantization = "Q8_0";
        missing.context_tokens = 262144;
        missing.effective_config_sha256 = measured.effective_config_sha256;
        missing.measured_profiles.push_back({});
        const auto no_data = server_advisory_plan::build(missing);
        CHECK(no_data.payload.at("status") == "advisory");
        CHECK(no_data.payload.at("recommendations").empty());
        CHECK(no_data.payload.at("measurements")[0].at("prefill_ms") == "not_recorded");
        CHECK(no_data.payload.at("dense_preset_rankings").empty());

        server_memory_archive::archive archive(root / "archive", 8 * 1024 * 1024, 0);
        const server_memory_archive::identity id{"advisory-profile", "advisory-chat", "main"};
        const auto capture = archive.capture_messages(id, json::array({
                {{"role", "user"}, {"content", "Measured phase timing record"}}}));
        CHECK(capture.error.empty() && capture.source_ids.size() == 1);
        const json current_telemetry = {
            {"schema", "runtime_performance_v1"},
            {"scope", {{"hardware_fingerprint", measured.hardware_fingerprint},
                       {"model_identity", measured.model_identity}, {"quantization", measured.quantization},
                       {"context_tokens", measured.context_tokens},
                       {"effective_config_sha256", measured.effective_config_sha256},
                       {"effective_config", {{"n_gpu_layers", 20}}}}},
            {"metrics", {{"volume_profile", "D-volume-cache-recorded"},
                         {"prefill_ms", 125.5}, {"decode_ms", 2.0},
                         {"prefill_tokens_per_second", 400.0}, {"decode_tokens_per_second", 20.0},
                         {"prompt_tokens_processed", 4096}, {"generated_tokens", 128},
                         {"cached_tokens", 2048}, {"offload_bytes", 0}, {"volume_read_ms", 8.25}}},
        };
        std::string current_performance_source, telemetry_error;
        CHECK(archive.append_auxiliary_event(id, "main", "runtime", "runtime_performance_v1",
                "completed", "profile-current", current_telemetry, current_performance_source, telemetry_error));
        CHECK(!current_performance_source.empty() && telemetry_error.empty());
        measured.measured_profiles[0].source_id = current_performance_source;
        const auto verified_plan = server_advisory_plan::build(measured);
        std::string source_id, error;
        CHECK(server_advisory_plan::persist(archive, id, "main", verified_plan, source_id, error));
        CHECK(!source_id.empty() && error.empty());
        json stored;
        CHECK(archive.get_auxiliary_event(id, "main", "runtime_advisory_plan_v1",
                "advisory-v1:" + verified_plan.source_key, stored, source_id, error));
        CHECK(stored == verified_plan.payload);

        auto raw_message_citation = measured;
        raw_message_citation.measured_profiles[0].source_id = capture.source_ids[0];
        const auto unrelated_source_plan = server_advisory_plan::build(raw_message_citation);
        error.clear();
        CHECK(!server_advisory_plan::persist(archive, id, "main", unrelated_source_plan, source_id, error));
        CHECK(source_id.empty() && !error.empty());

        auto forged_measurement = verified_plan;
        forged_measurement.payload["measurements"][0]["prefill_ms"]["value"] = 999.0;
        const std::string forged_payload = forged_measurement.payload.dump();
        forged_measurement.source_key = hash_sha256_hex(forged_payload.data(), forged_payload.size());
        error.clear();
        CHECK(!server_advisory_plan::persist(archive, id, "main", forged_measurement, source_id, error));
        CHECK(source_id.empty() && !error.empty());

        auto append_profile = [&](const std::string & key, const std::string & config_sha,
                                  double prefill_tps, double decode_tps, uint32_t gpu_layers) {
            const json telemetry = {
                {"schema", "runtime_performance_v1"},
                {"scope", {{"hardware_fingerprint", measured.hardware_fingerprint},
                            {"model_identity", measured.model_identity}, {"quantization", measured.quantization},
                            {"context_tokens", measured.context_tokens}, {"effective_config_sha256", config_sha},
                            {"effective_config", {{"n_gpu_layers", gpu_layers}}}}},
                {"metrics", {{"prefill_tokens_per_second", prefill_tps},
                             {"decode_tokens_per_second", decode_tps},
                             {"prompt_tokens_processed", 4096}, {"generated_tokens", 128},
                             {"cached_tokens", 2048}}},
            };
            std::string event_source, append_error;
            CHECK(archive.append_auxiliary_event(id, "main", "runtime", "runtime_performance_v1",
                    "completed", key, telemetry, event_source, append_error));
            CHECK(!event_source.empty() && append_error.empty());
            server_advisory_plan::preset_observation observation;
            observation.source_id = event_source;
            observation.hardware_fingerprint = measured.hardware_fingerprint;
            observation.model_identity = measured.model_identity;
            observation.quantization = measured.quantization;
            observation.context_tokens = measured.context_tokens;
            observation.effective_config_sha256 = config_sha;
            observation.gpu_layers = gpu_layers;
            observation.prefill_tokens_per_second = prefill_tps;
            observation.decode_tokens_per_second = decode_tps;
            observation.prompt_tokens_processed = 4096;
            observation.generated_tokens = 128;
            observation.cached_tokens = 2048;
            return observation;
        };
        const auto slower = append_profile("profile-slower", hash_sha256_hex("preset-slower", 13), 500.0, 28.0, 16);
        const auto faster = append_profile("profile-faster", hash_sha256_hex("preset-faster", 13), 460.0, 42.0, 22);
        const auto faster_repeat = append_profile("profile-faster-repeat", faster.effective_config_sha256, 470.0, 44.0, 22);
        auto mismatched = faster;
        mismatched.context_tokens *= 2;
        mismatched.decode_tokens_per_second = 900.0;
        auto ranked_input = measured;
        ranked_input.preset_observations = {slower, faster, faster_repeat, mismatched};
        const auto ranked_plan = server_advisory_plan::build(ranked_input);
        CHECK(ranked_plan.payload.at("dense_preset_rankings").size() == 2);
        CHECK(ranked_plan.payload.at("dense_preset_rankings")[0].at("effective_config_sha256") == faster.effective_config_sha256);
        CHECK(ranked_plan.payload.at("dense_preset_rankings")[0].at("median_decode_tokens_per_second") == 43.0);
        CHECK(ranked_plan.payload.at("dense_preset_rankings")[0].at("median_prefill_tokens_per_second") == 465.0);
        CHECK(ranked_plan.payload.at("dense_preset_rankings")[0].at("observations") == 2);
        CHECK(ranked_plan.payload.at("dense_preset_rankings")[0].at("complex_workload_qualification") == "not_recorded");
        CHECK(ranked_plan.payload.at("preset_changes") == false);
        CHECK(ranked_plan.payload.at("evidence_sources").size() == 4);

        // Conflicting telemetry under one effective-config hash must not
        // report whichever GPU-layer value happened to be visited last.
        auto conflicting_layers = faster_repeat;
        conflicting_layers.gpu_layers = 23;
        auto conflict_input = ranked_input;
        conflict_input.preset_observations.push_back(conflicting_layers);
        const auto conflict_plan = server_advisory_plan::build(conflict_input);
        CHECK(conflict_plan.payload.at("dense_preset_rankings")[0].at("gpu_layers") == "not_recorded");
        std::reverse(conflict_input.preset_observations.begin(), conflict_input.preset_observations.end());
        const auto reversed_conflict_plan = server_advisory_plan::build(conflict_input);
        CHECK(reversed_conflict_plan.payload.at("dense_preset_rankings") ==
                conflict_plan.payload.at("dense_preset_rankings"));
        error.clear();
        const bool ranked_persisted = server_advisory_plan::persist(archive, id, "main", ranked_plan, source_id, error);
        if (!ranked_persisted) std::fprintf(stderr, "ranked advisory persist: %s\n", error.c_str());
        CHECK(ranked_persisted);

        std::vector<server_memory_archive::auxiliary_event_record> recent;
        error.clear();
        CHECK(archive.get_recent_auxiliary_events_bounded(id, "main", "runtime_performance_v1",
                8, 64 * 1024, 256 * 1024, recent, error));
        CHECK(recent.size() == 4 && recent[0].source_id == faster_repeat.source_id);

        auto unverified_plan = verified_plan;
        unverified_plan.payload["evidence_sources"] = json::array({"evt-ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"});
        const std::string unverified_encoded = unverified_plan.payload.dump();
        unverified_plan.source_key = hash_sha256_hex(unverified_encoded.data(), unverified_encoded.size());
        const std::string before = unverified_plan.payload.dump();
        error.clear();
        CHECK(!server_advisory_plan::persist(archive, id, "main", unverified_plan, source_id, error));
        CHECK(source_id.empty() && !error.empty());
        CHECK(unverified_plan.payload.dump() == before);

        std::printf("advisory planner checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "advisory planner test: %s\n", e.what());
        if (owned) { std::error_code ignored; fs::remove_all(root, ignored); }
        return 1;
    }
}
