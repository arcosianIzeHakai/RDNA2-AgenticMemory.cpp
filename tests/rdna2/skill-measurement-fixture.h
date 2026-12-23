#pragma once
// Deliberately synthetic proof material for component tests. Nothing written
// here is executable, a model, a live worker observation or a real timing.
#include "server-skill-measurement-receipts.h"

namespace synthetic_skill_measurement {
namespace fs = std::filesystem;
namespace storage = server_skill_storage;
namespace receipts = server_skill_measurement_receipts;
using json = nlohmann::json;
inline json artifact(const fs::path & file, const std::string & bytes) {
    fs::create_directories(file.parent_path());
    storage::write_atomic(file, bytes);
    return {{"path", file.u8string()}, {"sha256", storage::sha256(bytes)}};
}
inline json settings(bool dio = false) {
    json result = {{"synthetic_test_only", true}, {"n_threads", 2}};
    if (dio) { result["load_mode"] = "dio"; result["gfx_arch"] = "gfx1030"; }
    return result;
}
inline json request_settings() { return {{"synthetic_test_only", true}, {"temperature", 0}}; }
inline json settings_identity(bool dio = false) { return {{"request_settings", request_settings()}, {"effective_worker_settings", settings(dio)}}; }
inline server_skills_runtime::model_identity identity(const std::string & role, bool dio = false) {
    return {"synthetic-model-"+role, storage::sha256("SYNTHETIC non-model fixture "+role+"\n"),
        storage::sha256("SYNTHETIC non-executable fixture\n"), storage::sha256(settings_identity(dio).dump())};
}
inline json worker(const fs::path & owner, const std::string & role, const json & model, const std::string & plan, bool dio = false) {
    const auto root = owner / ("synthetic-worker-"+role);
    const auto startup = artifact(root / "startup.log", "SYNTHETIC startup; no real worker\n");
    const auto settings_file = artifact(root / "settings.json", settings(dio).dump()+"\n");
    const auto executable = artifact(root / "worker.exe", "SYNTHETIC non-executable fixture\n");
    const auto loaded_model = artifact(root / "model.gguf", "SYNTHETIC non-model fixture "+role+"\n");
    auto exe_claim = executable, model_claim = loaded_model;
    exe_claim["sha256"] = model.at("build_sha256");
    model_claim["sha256"] = model.at("model_sha256");
    const auto template_file = artifact(root / "template.jinja", "SYNTHETIC template\n");
    const auto runtime = artifact(root / "fixture.dll", "SYNTHETIC non-library fixture\n");
    json snapshot = {{"pid", uint64_t(1234)}, {"listener_pid", uint64_t(1234)},
        {"process_start_time_us", uint64_t(123456)}, {"executable", exe_claim}, {"loaded_model", model_claim},
        {"template", template_file}, {"runtime_files", json::array({runtime})},
        {"command", json::array({"SYNTHETIC-WORKER-NOT-EXECUTED", "--fixture-only"})}};
    if (dio) snapshot["model_file_pin"] = {{"path", model_claim.at("path")},
        {"volume_serial", std::string(16, 'a')}, {"file_id", std::string(32, 'b')},
        {"size_bytes", uint64_t(fs::file_size(root / "model.gguf"))}, {"last_write_ticks", int64_t(123)},
        {"sha256", model.at("model_sha256")}, {"ready_at_us", uint64_t(123455)},
        {"owner_pid", uint64_t(4321)}, {"share_mode", "read_only_no_write_no_delete"}};
    const json proof = {{"schema", "skill_qualified_worker_v1"}, {"synthetic_test_only", true},
        {"worker_kind", dio ? "rocm_dio" : "cpu_mmap"},
        {"association", "owned_qualification_worker"}, {"arm", role}, {"plan_sha256", plan},
        {"endpoint", {{"host", "127.0.0.1"}, {"port", uint64_t(12345)}}},
        {"startup_log", startup}, {"worker_settings_receipt", settings_file},
        {"effective_settings", settings(dio)}, {"effective_settings_sha256", storage::sha256(settings(dio).dump())},
        {"snapshots", json::array({snapshot, snapshot})}};
    return artifact(root / "worker.json", proof.dump()+"\n");
}
} // namespace synthetic_skill_measurement
