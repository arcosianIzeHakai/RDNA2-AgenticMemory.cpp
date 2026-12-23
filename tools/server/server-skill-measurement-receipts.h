#pragma once

#include "server-skills-runtime.h"
#include "server-skill-storage.h"

#include <array>
#include <cmath>
#include <set>

// The local operator issues these receipt files from the pinned golden
// capture runner. HTTP/model inputs cannot create receipts through this API.
namespace server_skill_measurement_receipts {
using nlohmann::json;
namespace fs = std::filesystem;
namespace durable = server_skill_storage;

inline void update_frame(sha256_t & hash, const std::string & bytes) {
    const auto size = std::to_string(bytes.size()) + ":";
    sha256_update(&hash, reinterpret_cast<const unsigned char *>(size.data()), size.size());
    sha256_update(&hash, reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
}

inline void update_artifact_hash(sha256_t & hash, const fs::path & path, bool frame_size = false) {
    durable::require(path.is_absolute(), "measurement evidence must have an absolute path");
    std::vector<unsigned char> buffer(1024 * 1024);
#if defined(_WIN32)
    durable::require(path.native().rfind(L"\\\\", 0) != 0, "measurement evidence must be local");
    durable::handle file{CreateFileW(durable::io_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr)};
    BY_HANDLE_FILE_INFORMATION info{};
    LARGE_INTEGER file_size{};
    durable::require(file.value != INVALID_HANDLE_VALUE && GetFileInformationByHandle(file.value, &info) &&
            !(info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) &&
            GetFileSizeEx(file.value, &file_size) && file_size.QuadPart >= 0,
            "measurement evidence is unreadable or redirected");
    if (frame_size) {
        const auto size = std::to_string(file_size.QuadPart) + ":";
        sha256_update(&hash, reinterpret_cast<const unsigned char *>(size.data()), size.size());
    }
    DWORD got = 0;
    do {
        durable::require(ReadFile(file.value, buffer.data(), DWORD(buffer.size()), &got, nullptr) != 0,
                "cannot read measurement evidence");
        sha256_update(&hash, buffer.data(), got);
    } while (got != 0);
#else
    durable::handle file{::open(path.c_str(), O_RDONLY | O_NOFOLLOW)};
    struct stat before{}, after{};
    durable::require(file.value >= 0 && ::fstat(file.value, &before) == 0 && S_ISREG(before.st_mode),
            "measurement evidence is unreadable or redirected");
    if (frame_size) {
        const auto size = std::to_string(before.st_size) + ":";
        sha256_update(&hash, reinterpret_cast<const unsigned char *>(size.data()), size.size());
    }
    ssize_t got = 0;
    while ((got = ::read(file.value, buffer.data(), buffer.size())) > 0) {
        sha256_update(&hash, buffer.data(), size_t(got));
    }
    durable::require(got == 0 && ::fstat(file.value, &after) == 0 && before.st_size == after.st_size &&
            before.st_mtime == after.st_mtime && before.st_ctime == after.st_ctime,
            "measurement evidence changed while reading");
#endif
}

inline std::string finalize(sha256_t & hash) {
    unsigned char bytes[32];
    sha256_final(&hash, bytes);
    std::string result;
    result.reserve(64);
    for (const auto byte : bytes) {
        result.push_back("0123456789abcdef"[byte >> 4]);
        result.push_back("0123456789abcdef"[byte & 15]);
    }
    return result;
}

inline std::string artifact_digest(const fs::path & path) {
    sha256_t hash;
    sha256_init(&hash);
    update_artifact_hash(hash, path);
    return finalize(hash);
}

inline std::string skill_revision(const fs::path & directory, bool include_macros = true) {
    sha256_t hash;
    sha256_init(&hash);
    const std::string prefix = include_macros ? "skill_revision_v1" : "skill_body_revision_v1";
    sha256_update(&hash, reinterpret_cast<const unsigned char *>(prefix.data()), prefix.size());
    for (const char * name : {"SKILL.md", "manifest.json", "macros.json"}) {
        if (!include_macros && std::string(name) == "macros.json") continue;
        const auto path = fs::absolute(directory / name);
        std::error_code ec;
        const auto status = fs::symlink_status(path, ec);
        const bool missing = status.type() == fs::file_type::not_found;
        durable::require((!ec || missing) && (!missing || std::string(name) != "SKILL.md"),
                "installed skill revision cannot be read");
        update_frame(hash, name);
        update_frame(hash, missing ? "absent" : "present");
        if (!missing) update_artifact_hash(hash, path, true);
    }
    return finalize(hash);
}

inline json parse_receipt(const std::string & bytes) {
    std::vector<std::set<std::string>> keys;
    return json::parse(bytes, [&keys](int, json::parse_event_t event, json & value) {
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::key) {
            durable::require(keys.back().insert(value.get<std::string>()).second, "duplicate measurement receipt key");
        }
        if (event == json::parse_event_t::object_end) keys.pop_back();
        return true;
    });
}

inline json read_arm(const fs::path & root, const server_skills_runtime::shootout & row,
        const server_skills_runtime::shootout_arm & arm, const char * role) {
    durable::require(durable::is_sha256(arm.receipt_sha256), "invalid measurement receipt identity");
    const auto bytes = durable::read(root / (arm.receipt_sha256 + ".json"), 4 * 1024 * 1024);
    durable::require(durable::sha256(bytes) == arm.receipt_sha256, "measurement receipt file hash differs");
    const auto receipt = parse_receipt(bytes);
    durable::require(receipt.at("schema") == "skill_golden_measurement_v1" &&
            receipt.at("measurement_scope") == "dedicated_loopback_capture" &&
            receipt.at("clock") == "host_perf_counter_ns", "receipt does not record a qualified live capture");
    durable::require(receipt.at("trial_id") == row.trial_id && receipt.at("task") == row.task &&
            receipt.at("task_sha256") == row.task_sha256 && receipt.at("skill") == row.skill &&
            receipt.at("arm") == role && arm.label == role && receipt.at("label") == arm.label &&
            receipt.at("model") == arm.model.to_json(), "measurement receipt scope or model differs");
    durable::require(receipt.at("success").is_boolean() && receipt.at("success") == arm.success &&
            receipt.at("latency_ms").is_number() && std::isfinite(arm.latency_ms) && arm.latency_ms > 0 &&
            receipt.at("latency_ms").get<double>() == arm.latency_ms && receipt.at("tokens").is_number_unsigned() &&
            receipt.at("tokens").get<uint64_t>() == arm.tokens && receipt.at("issued_at_ms").is_number_unsigned(),
            "measurement receipt outcome or timing differs");
    const auto & settings = receipt.at("settings_identity");
    durable::require(settings.is_object() && settings.size() == 2 &&
            settings.at("request_settings").is_object() && settings.at("effective_worker_settings").is_object() &&
            receipt.at("request_settings_sha256") == durable::sha256(settings.at("request_settings").dump()) &&
            receipt.at("effective_settings_sha256") == durable::sha256(settings.at("effective_worker_settings").dump()) &&
            durable::sha256(settings.dump()) == arm.model.settings_sha256,
            "measurement settings identity differs");
    for (const char * field : {"skill_revision_sha256", "plan_sha256", "reference_sha256", "golden_manifest_sha256", "golden_reference_sha256",
            "capture_sha256", "observations_sha256"}) {
        durable::require(durable::is_sha256(receipt.at(field).get<std::string>()), "incomplete measurement provenance");
    }
    const auto check_owned_artifact = [&](const json & artifact) {
        const auto expected = artifact.at("sha256").get<std::string>();
        durable::require(durable::is_sha256(expected), "invalid evidence file identity");
        const auto claimed = fs::u8path(artifact.at("path").get<std::string>());
        durable::require(claimed.is_absolute(), "measurement evidence must have an absolute path");
        const auto owner_root = fs::canonical(root.parent_path());
        const auto path = fs::canonical(claimed);
        auto owner_part = owner_root.begin();
        auto evidence_part = path.begin();
        while (owner_part != owner_root.end() && evidence_part != path.end() && *owner_part == *evidence_part) {
            ++owner_part;
            ++evidence_part;
        }
        durable::require(owner_part == owner_root.end() && evidence_part != path.end(),
                "measurement evidence is outside the operator receipt store");
        durable::require(artifact_digest(path) == expected,
                "measurement evidence file hash differs");
        return path;
    };
    const auto check_artifact = [&](const char * name, const char * digest_field) {
        const auto & artifact = receipt.at(name);
        durable::require(artifact.at("sha256") == receipt.at(digest_field), "measurement evidence digest differs");
        check_owned_artifact(artifact);
    };
    check_artifact("captured", "capture_sha256");
    check_artifact("observations", "observations_sha256");
    durable::require(receipt.at("capture_receipts").is_array() && !receipt.at("capture_receipts").empty(),
            "measurement has no captured turn receipts");
    const auto worker_path = check_owned_artifact(receipt.at("worker"));
    const auto worker_bytes = durable::read(worker_path, 4 * 1024 * 1024);
    durable::require(durable::sha256(worker_bytes) == receipt.at("worker").at("sha256"),
            "worker proof changed while reading");
    const auto worker = parse_receipt(worker_bytes);
    const auto worker_kind = worker.at("worker_kind").get<std::string>();
    durable::require(worker.at("schema") == "skill_qualified_worker_v1" &&
            worker.at("association") == "owned_qualification_worker" && worker.at("arm") == role &&
            (worker_kind == "cpu_mmap" || worker_kind == "rocm_dio") &&
            worker.at("plan_sha256") == receipt.at("plan_sha256") &&
            worker.at("endpoint").at("host") == "127.0.0.1" &&
            worker.at("endpoint").at("port").is_number_unsigned() &&
            worker.at("endpoint").at("port").get<uint64_t>() > 0 && worker.at("endpoint").at("port").get<uint64_t>() <= 65535 &&
            worker.at("effective_settings").is_object() &&
            worker.at("effective_settings") == settings.at("effective_worker_settings") &&
            worker.at("effective_settings_sha256") == receipt.at("effective_settings_sha256") &&
            worker.at("effective_settings_sha256") == durable::sha256(worker.at("effective_settings").dump()),
            "measurement worker provenance differs");
    check_owned_artifact(worker.at("startup_log"));
    check_owned_artifact(worker.at("worker_settings_receipt"));
    const auto & snapshots = worker.at("snapshots");
    durable::require(snapshots.is_array() && snapshots.size() >= 2, "measurement worker has no association checks");
    const auto & first = snapshots.at(0);
    durable::require(first.at("pid").is_number_unsigned() && first.at("pid") != 0 &&
            first.at("process_start_time_us").is_number_unsigned() && first.at("process_start_time_us") != 0,
            "invalid worker process identity");
    const auto valid_file = [](const json & file) {
        return fs::u8path(file.at("path").get<std::string>()).is_absolute() &&
                durable::is_sha256(file.at("sha256").get<std::string>());
    };
    durable::require(valid_file(first.at("executable")) && valid_file(first.at("loaded_model")) &&
            valid_file(first.at("template")) && first.at("runtime_files").is_array(),
            "invalid worker file identity");
    for (const auto & file : first.at("runtime_files")) {
        durable::require(valid_file(file), "invalid worker runtime module identity");
    }
    if (worker_kind == "rocm_dio") {
        const auto & pin = first.at("model_file_pin");
        const auto volume = pin.at("volume_serial").get<std::string>();
        const auto file_id = pin.at("file_id").get<std::string>();
        const auto lower_hex = [](const std::string & value, size_t size) {
            return value.size() == size && value.find_first_not_of("0123456789abcdef") == std::string::npos;
        };
        durable::require(lower_hex(volume,16) && lower_hex(file_id,32) && pin.at("size_bytes").is_number_unsigned() &&
                pin.at("size_bytes") != 0 && pin.at("last_write_ticks").is_number_integer() &&
                pin.at("owner_pid").is_number_unsigned() && pin.at("owner_pid") != 0 &&
                pin.at("ready_at_us").is_number_unsigned() && pin.at("ready_at_us").get<uint64_t>() <= first.at("process_start_time_us").get<uint64_t>() &&
                pin.at("share_mode") == "read_only_no_write_no_delete" &&
                pin.at("path") == first.at("loaded_model").at("path") && pin.at("sha256") == arm.model.model_sha256 &&
                worker.at("effective_settings").at("load_mode") == "dio" && worker.at("effective_settings").at("gfx_arch") == "gfx1030",
                "ROCm DIO file pin or effective settings differ");
    }
    for (const auto & snapshot : snapshots) {
        durable::require(snapshot.at("pid") == first.at("pid") && snapshot.at("listener_pid") == first.at("pid") &&
                snapshot.at("process_start_time_us") == first.at("process_start_time_us") &&
                snapshot.at("executable").at("sha256") == arm.model.build_sha256 &&
                snapshot.at("loaded_model").at("sha256") == arm.model.model_sha256 &&
                snapshot.at("template") == first.at("template") &&
                durable::is_sha256(snapshot.at("template").at("sha256").get<std::string>()) &&
                snapshot.at("runtime_files") == first.at("runtime_files") && snapshot.at("runtime_files").is_array() &&
                snapshot.at("command") == first.at("command") && snapshot.at("command").is_array() &&
                !snapshot.at("command").empty(), "measurement worker identity changed");
        if (worker_kind == "rocm_dio") {
            durable::require(snapshot.at("model_file_pin") == first.at("model_file_pin"), "ROCm DIO file identity changed");
        } else {
            durable::require(!snapshot.contains("model_file_pin"), "CPU worker contains an unexpected DIO pin");
        }
    }
    return receipt;
}

inline bool verify(const fs::path & root, const server_skills_runtime::shootout & row,
        const std::string & current_skill_revision_sha256, std::string & error) {
    try {
        const auto a = read_arm(root, row, row.a, "a");
        const auto b = read_arm(root, row, row.b, "b");
        durable::require(durable::is_sha256(current_skill_revision_sha256) &&
                a.at("skill_revision_sha256") == current_skill_revision_sha256,
                "measurement skill revision differs from the installed skill");
        for (const char * field : {"skill_revision_sha256", "plan_sha256", "reference_sha256"}) {
            durable::require(a.at(field) == b.at(field), "shootout arms do not share the same pinned task and reference");
        }
        error.clear();
        return true;
    } catch (const std::exception & ex) {
        error = ex.what();
        return false;
    }
}
} // namespace server_skill_measurement_receipts
