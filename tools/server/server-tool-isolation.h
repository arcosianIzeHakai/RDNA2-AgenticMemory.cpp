#pragma once

#include "nlohmann/json.hpp"
#include <cstdint>
#include <string>
#include <vector>

// Windows-only CPU tool confinement. No unsandboxed fallback exists.
namespace server_tool_isolation {
struct Limits {
    uint32_t timeout_ms = 30000;
    uint32_t max_processes = 1;
    uint64_t max_output_bytes = 1024 * 1024;
    uint64_t max_memory_bytes = 512ULL * 1024 * 1024;
};
struct Request {
    std::string exe;
    std::vector<std::string> argv; // excludes argv[0]; passed directly, never via shell
    std::string cwd;
    // Dedicated staged directory owned by this invocation; ACLs of its entire
    // tree are replaced. Never pass a shared installation or user directory.
    std::string private_root;
    std::vector<std::string> read_only_paths;
    std::vector<std::string> writable_paths;
    std::string input;
    Limits limits;
    // Trusted caller override for tool drivers that inspect argv[0]. The image
    // passed to CreateProcess remains the validated absolute `exe` path.
    std::string argv0;
};
struct Result {
    bool ok = false;
    int exit_code = -1;
    std::string stdout_text, stderr_text, error;
    nlohmann::json receipt = nlohmann::json::object();
};
// All paths must be absolute UTF-8 local paths, without reparse points or hard
// links. Grants apply to the exact file, or directory and its descendants.
// Successful execution requires parent verification of the suspended child's
// LPAC token, exact package SID, zero capability SIDs, and mandatory job limits.
Result run(const Request & request);
// Persist this name and admission policy "creation-time-job-list-v1" BEFORE
// launch. An absent named job is meaningful only for such versioned records;
// it does not attest legacy/unrecorded launches or PID guesses.
std::string named_job_for_root(const std::string & private_root);
std::string named_profile_for_root(const std::string & private_root);
struct RecoveryResult {
    bool ok = false;
    bool job_found = false;
    uint32_t active_processes = 0;
    std::string error;
    nlohmann::json receipt = nlohmann::json::object();
};
RecoveryResult recover(const std::string & private_root, uint32_t timeout_ms = 5000);
}
