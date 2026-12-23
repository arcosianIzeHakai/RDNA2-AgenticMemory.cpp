#include "server-phase3-guard.h"

#include <cstdlib>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <dxgi1_4.h>
#    include <psapi.h>
#    include <tlhelp32.h>
#    include <winioctl.h>
#    include <ntdddisk.h>
#    include <ntddstor.h>
#    include <wbemidl.h>
#endif

namespace server_phase3_guard {

namespace {

uint64_t current_unix_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(
            duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
    if (a > (std::numeric_limits<uint64_t>::max)() - b) {
        return (std::numeric_limits<uint64_t>::max)();
    }
    return a + b;
}

uint64_t saturating_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) {
        return 0;
    }
    if (a > (std::numeric_limits<uint64_t>::max)() / b) {
        return (std::numeric_limits<uint64_t>::max)();
    }
    return a * b;
}

uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1) {
        return value;
    }
    const uint64_t rem = value % alignment;
    if (rem == 0) {
        return value;
    }
    return saturating_add(value, alignment - rem);
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string basename_lower(const std::string & path_or_name) {
    const size_t pos = path_or_name.find_last_of("\\/");
    std::string base = (pos == std::string::npos) ? path_or_name : path_or_name.substr(pos + 1);
    return to_lower_ascii(std::move(base));
}

#if defined(_WIN32)
std::string wide_to_utf8(const wchar_t * wstr) {
    if (!wstr || wstr[0] == L'\0') {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return {};
    }
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}
#endif

const char * game_mode_state_name(GameModeState s) noexcept {
    switch (s) {
        case GameModeState::Normal:            return "normal";
        case GameModeState::ContendedWatch:    return "contended_watch";
        case GameModeState::SnapshotAndUnload: return "snapshot_and_unload";
        case GameModeState::UnloadedIdle:      return "unloaded_idle";
        case GameModeState::WarmRestoring:     return "warm_restoring";
    }
    return "unknown";
}

} // namespace

MemorySnapshot query_system_memory_snapshot() {
    MemorySnapshot snap;
    snap.timestamp_unix_ms = current_unix_ms();

#if defined(_WIN32)
    bool available_ok = false;
    bool commit_ok = false;
    bool process_ok = false;

    MEMORYSTATUSEX mem_status{};
    mem_status.dwLength = sizeof(mem_status);
    if (GlobalMemoryStatusEx(&mem_status)) {
        snap.total_phys_bytes     = static_cast<uint64_t>(mem_status.ullTotalPhys);
        snap.available_phys_bytes = static_cast<uint64_t>(mem_status.ullAvailPhys);
        available_ok = true;
        snap.available_phys_valid = true;
    }

    PERFORMANCE_INFORMATION perf_info{};
    perf_info.cb = sizeof(perf_info);
    if (GetPerformanceInfo(&perf_info, sizeof(perf_info))) {
        const uint64_t page_sz = static_cast<uint64_t>(perf_info.PageSize);
        snap.page_size_bytes    = page_sz > 0 ? page_sz : 4096ULL;
        snap.commit_total_bytes = saturating_mul(static_cast<uint64_t>(perf_info.CommitTotal), snap.page_size_bytes);
        snap.commit_limit_bytes = saturating_mul(static_cast<uint64_t>(perf_info.CommitLimit), snap.page_size_bytes);
        snap.commit_peak_bytes  = saturating_mul(static_cast<uint64_t>(perf_info.CommitPeak),  snap.page_size_bytes);
        commit_ok = true;
        snap.commit_metrics_valid = true;
    }

    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
        snap.process_working_set_bytes   = static_cast<uint64_t>(pmc.WorkingSetSize);
        snap.process_private_usage_bytes = static_cast<uint64_t>(pmc.PrivateUsage);
        process_ok = true;
        snap.process_metrics_valid = true;
    }

    const DWORD self_pid = GetCurrentProcessId();
    HANDLE snap_handle = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap_handle != INVALID_HANDLE_VALUE) {
        PROCESSENTRY32W entry{};
        entry.dwSize = sizeof(entry);
        uint64_t non_runtime_ws = 0;
        bool enumerated = Process32FirstW(snap_handle, &entry) != FALSE;
        bool all_readable = true;
        DWORD enumeration_error = ERROR_NO_MORE_FILES;
        if (enumerated) {
            do {
                if (entry.th32ProcessID == 0 || entry.th32ProcessID == self_pid) {
                    continue;
                }
                HANDLE h_proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, FALSE, entry.th32ProcessID);
                if (!h_proc) {
                    h_proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ProcessID);
                }
                if (h_proc) {
                    PROCESS_MEMORY_COUNTERS other_pmc{};
                    other_pmc.cb = sizeof(other_pmc);
                    if (GetProcessMemoryInfo(h_proc, &other_pmc, sizeof(other_pmc))) {
                        non_runtime_ws = saturating_add(non_runtime_ws, static_cast<uint64_t>(other_pmc.WorkingSetSize));
                    } else {
                        all_readable = false;
                        ++snap.non_runtime_unreadable_processes;
                    }
                    CloseHandle(h_proc);
                } else {
                    all_readable = false;
                    ++snap.non_runtime_unreadable_processes;
                }
            } while (Process32NextW(snap_handle, &entry));
            enumeration_error = GetLastError();
        }
        CloseHandle(snap_handle);
        snap.non_runtime_total_ws_bytes = non_runtime_ws;
        snap.non_runtime_enumeration_complete = enumerated && all_readable &&
                enumeration_error == ERROR_NO_MORE_FILES;
    }

    // Admission needs every critical metric. Partial OS telemetry must not
    // substitute a zero commit charge or resident size into the budget math.
    snap.valid = available_ok && commit_ok && process_ok;
#else
    snap.valid = false;
#endif

    return snap;
}

nlohmann::json AdmissionDecision::to_json() const {
    return nlohmann::json{
        {"timestamp_unix_ms", timestamp_unix_ms},
        {"operation", operation},
        {"memory_snapshot_valid", memory_snapshot_valid},
        {"non_runtime_accounting_complete", non_runtime_accounting_complete},
        {"requested_bytes", requested_bytes},
        {"existing_resident_bytes", existing_resident_bytes},
        {"net_requested_bytes", net_requested_bytes},
        {"available_bytes", available_bytes},
        {"commit_total_bytes", commit_total_bytes},
        {"commit_limit_bytes", commit_limit_bytes},
        {"commit_headroom_bytes", commit_headroom_bytes},
        {"resident_bytes", resident_bytes},
        {"effective_floor_bytes", effective_floor_bytes},
        {"runtime_budget_bytes", runtime_budget_bytes},
        {"non_runtime_total_ws_bytes", non_runtime_total_ws_bytes},
        {"non_runtime_advisory_exceeded", non_runtime_advisory_exceeded},
        {"hysteresis_active", hysteresis_active},
        {"admitted", admitted},
        {"reason", reason},
    };
}

uint64_t compute_ssd_io_workspace_bytes(const SsdIoWorkspaceParams & params) {
    const uint64_t block_bytes   = std::max<uint64_t>(params.io_block_bytes, 4096ULL);
    const uint64_t qd            = std::max<uint64_t>(params.queue_depth, 1ULL);
    const uint64_t hash_chunks   = std::max<uint64_t>(params.parallel_hash_chunks, 1ULL);
    const uint64_t hash_scratch  = std::max<uint64_t>(params.per_chunk_hash_scratch_bytes, 512ULL);

    const uint64_t io_staging    = saturating_mul(block_bytes, qd);
    const uint64_t hash_buffers  = saturating_mul(block_bytes, hash_chunks);
    const uint64_t hash_meta     = saturating_mul(hash_chunks, hash_scratch);
    const uint64_t raw_total     = saturating_add(io_staging, saturating_add(hash_buffers,
            saturating_add(hash_meta, params.page_cache_bytes)));
    return align_up_u64(raw_total, std::max<uint64_t>(params.alignment_bytes, 1ULL));
}

namespace {
uint64_t read_u64_env(const char * name, uint64_t fallback) noexcept {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    uint64_t val = 0;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        const uint64_t digit = uint64_t(*p - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) return fallback;
        val = val * 10ULL + digit;
    }
    return val;
}
} // namespace

GuardConfig guard_config_from_env() {
    GuardConfig cfg;
    cfg.configured_ceiling_bytes = read_u64_env("LLAMA_RAM_CEILING_BYTES", kDefaultConfiguredCeilingBytes);
    cfg.windows_floor_bytes      = read_u64_env("LLAMA_RAM_FLOOR_BYTES", kDefaultWindowsFloorBytes);
    cfg.commit_floor_bytes       = read_u64_env("LLAMA_COMMIT_FLOOR_BYTES", kDefaultCommitFloorBytes);
    cfg.hysteresis_bytes         = read_u64_env("LLAMA_RAM_HYSTERESIS_BYTES", kDefaultHysteresisBytes);
    return cfg;
}

DynamicRamGuard::DynamicRamGuard()
    : DynamicRamGuard(guard_config_from_env()) {}

DynamicRamGuard::DynamicRamGuard(GuardConfig cfg)
    : config_(cfg) {
    if (config_.decision_ring_capacity == 0) {
        config_.decision_ring_capacity = kDefaultDecisionRingCapacity;
    }
}

void DynamicRamGuard::reconfigure(const GuardConfig & cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = cfg;
    if (config_.decision_ring_capacity == 0) {
        config_.decision_ring_capacity = kDefaultDecisionRingCapacity;
    }
    hysteresis_active_ = false;
    ring_.clear();
}

uint64_t DynamicRamGuard::compute_runtime_budget(uint64_t available_now_bytes) const noexcept {
    const uint64_t headroom = (available_now_bytes > config_.windows_floor_bytes)
            ? (available_now_bytes - config_.windows_floor_bytes)
            : 0ULL;
    return config_.configured_ceiling_bytes > 0
            ? std::min(config_.configured_ceiling_bytes, headroom)
            : headroom;
}

void DynamicRamGuard::push_decision_locked(const AdmissionDecision & decision) {
    if (ring_.size() >= config_.decision_ring_capacity) {
        ring_.pop_front();
    }
    ring_.push_back(decision);
}

AdmissionDecision DynamicRamGuard::evaluate(const AdmissionRequest & req, const MemorySnapshot & snap) {
    std::lock_guard<std::mutex> lock(mutex_);

    // A failed OS query is not evidence that Available memory is actually zero.
    // Refuse this operation explicitly, but do not mutate hysteresis from an
    // invalid sample; the next valid sample must be able to recover normally.
    if (!snap.valid) {
        AdmissionDecision d;
        d.timestamp_unix_ms             = snap.timestamp_unix_ms > 0 ? snap.timestamp_unix_ms : current_unix_ms();
        d.operation                     = req.operation.empty() ? "unnamed" : req.operation;
        d.memory_snapshot_valid         = false;
        d.non_runtime_accounting_complete = snap.non_runtime_enumeration_complete;
        d.requested_bytes               = req.requested_bytes;
        d.existing_resident_bytes       = std::min(req.requested_bytes, req.existing_resident_bytes);
        d.net_requested_bytes           = req.requested_bytes - d.existing_resident_bytes;
        d.available_bytes               = snap.available_phys_bytes;
        d.commit_total_bytes            = snap.commit_total_bytes;
        d.commit_limit_bytes            = snap.commit_limit_bytes;
        d.commit_headroom_bytes         = snap.commit_limit_bytes > snap.commit_total_bytes
                ? snap.commit_limit_bytes - snap.commit_total_bytes : 0ULL;
        d.resident_bytes                = snap.process_working_set_bytes;
        d.effective_floor_bytes         = config_.windows_floor_bytes;
        d.runtime_budget_bytes          = 0;
        d.non_runtime_total_ws_bytes    = snap.non_runtime_total_ws_bytes;
        d.non_runtime_advisory_exceeded = config_.non_runtime_advisory_quota_bytes > 0 &&
                snap.non_runtime_total_ws_bytes > config_.non_runtime_advisory_quota_bytes;
        d.hysteresis_active             = hysteresis_active_;
        d.admitted                      = false;
        d.reason                        = "memory_telemetry_unavailable";
        push_decision_locked(d);
        return d;
    }

    const uint64_t effective_floor = config_.windows_floor_bytes;
    const uint64_t recovery_threshold = saturating_add(effective_floor, config_.hysteresis_bytes);

    if (effective_floor > 0) {
        if (!hysteresis_active_) {
            if (snap.available_phys_bytes <= effective_floor) {
                hysteresis_active_ = true;
            }
        } else {
            if (snap.available_phys_bytes >= recovery_threshold) {
                hysteresis_active_ = false;
            }
        }
    } else {
        hysteresis_active_ = false;
    }

    // Resident-memory deduplication: bytes already in WorkingSetSize for this
    // continuation are not double-charged against Available_now.
    uint64_t dedup_resident = std::min(req.requested_bytes, req.existing_resident_bytes);
    if (snap.process_working_set_bytes > 0) {
        dedup_resident = std::min(dedup_resident, snap.process_working_set_bytes);
    }
    const uint64_t net_requested = req.requested_bytes - dedup_resident;

    const uint64_t runtime_budget = compute_runtime_budget(snap.available_phys_bytes);
    const uint64_t commit_headroom = (snap.commit_limit_bytes > snap.commit_total_bytes)
            ? (snap.commit_limit_bytes - snap.commit_total_bytes)
            : 0ULL;
    const uint64_t workspace_commit_req =
            (req.requested_workspace_bytes > 0) ? req.requested_workspace_bytes : net_requested;
    const uint64_t required_commit = saturating_add(config_.commit_floor_bytes, workspace_commit_req);

    AdmissionDecision d;
    d.timestamp_unix_ms             = snap.timestamp_unix_ms > 0 ? snap.timestamp_unix_ms : current_unix_ms();
    d.operation                     = req.operation.empty() ? "unnamed" : req.operation;
    d.memory_snapshot_valid         = true;
    d.non_runtime_accounting_complete = snap.non_runtime_enumeration_complete;
    d.requested_bytes               = req.requested_bytes;
    d.existing_resident_bytes       = dedup_resident;
    d.net_requested_bytes           = net_requested;
    d.available_bytes               = snap.available_phys_bytes;
    d.commit_total_bytes            = snap.commit_total_bytes;
    d.commit_limit_bytes            = snap.commit_limit_bytes;
    d.commit_headroom_bytes         = commit_headroom;
    d.resident_bytes                = snap.process_working_set_bytes;
    d.effective_floor_bytes         = effective_floor;
    d.runtime_budget_bytes          = runtime_budget;
    d.non_runtime_total_ws_bytes    = snap.non_runtime_total_ws_bytes;
    d.non_runtime_advisory_exceeded = config_.non_runtime_advisory_quota_bytes > 0 &&
            (snap.non_runtime_total_ws_bytes > config_.non_runtime_advisory_quota_bytes);
    d.hysteresis_active             = hysteresis_active_;

    if (hysteresis_active_) {
        d.admitted = false;
        d.reason   = "hysteresis_paused";
    } else if ((config_.windows_floor_bytes > 0 || config_.configured_ceiling_bytes > 0) &&
               net_requested > runtime_budget) {
        d.admitted = false;
        d.reason   = "exceeds_runtime_budget";
    } else if (config_.configured_ceiling_bytes > 0 &&
               saturating_add(snap.process_working_set_bytes, net_requested) > config_.configured_ceiling_bytes) {
        d.admitted = false;
        d.reason   = "exceeds_configured_ceiling";
    } else if (commit_headroom < required_commit) {
        d.admitted = false;
        d.reason   = "insufficient_commit_headroom";
    } else {
        d.admitted = true;
        d.reason   = req.is_continuation && dedup_resident > 0
                ? "admitted_continuation_dedup"
                : "admitted";
    }

    push_decision_locked(d);
    return d;
}

AdmissionDecision DynamicRamGuard::evaluate_live(const AdmissionRequest & req) {
    return evaluate(req, query_system_memory_snapshot());
}

SsdIoWorkspacePlan DynamicRamGuard::plan_ssd_io_workspace(
        const SsdIoWorkspaceParams & params,
        const MemorySnapshot & snap,
        const std::string & operation,
        uint64_t existing_resident_bytes) {
    const uint64_t block_bytes  = std::max<uint64_t>(params.io_block_bytes, 4096ULL);
    const uint64_t qd           = std::max<uint64_t>(params.queue_depth, 1ULL);
    const uint64_t hash_chunks  = std::max<uint64_t>(params.parallel_hash_chunks, 1ULL);
    const uint64_t hash_scratch = std::max<uint64_t>(params.per_chunk_hash_scratch_bytes, 512ULL);

    SsdIoWorkspacePlan plan;
    plan.io_staging_bytes     = saturating_mul(block_bytes, qd);
    plan.hash_workspace_bytes = saturating_add(
            saturating_mul(block_bytes, hash_chunks),
            saturating_mul(hash_chunks, hash_scratch));
    plan.page_cache_bytes     = params.page_cache_bytes;
    plan.total_workspace_bytes = compute_ssd_io_workspace_bytes(params);

    AdmissionRequest req;
    req.operation                 = operation;
    req.requested_bytes           = plan.total_workspace_bytes;
    req.existing_resident_bytes   = existing_resident_bytes;
    req.requested_workspace_bytes = plan.total_workspace_bytes > std::min(plan.total_workspace_bytes, existing_resident_bytes)
            ? (plan.total_workspace_bytes - std::min(plan.total_workspace_bytes, existing_resident_bytes))
            : 0ULL;
    req.is_continuation           = existing_resident_bytes > 0;

    plan.admission = evaluate(req, snap);
    return plan;
}

bool DynamicRamGuard::is_hysteresis_active() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return hysteresis_active_;
}

std::vector<AdmissionDecision> DynamicRamGuard::recent_decisions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::vector<AdmissionDecision>(ring_.begin(), ring_.end());
}

nlohmann::json DynamicRamGuard::decisions_to_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto & item : ring_) {
        arr.push_back(item.to_json());
    }
    return arr;
}

nlohmann::json DynamicRamGuard::status_to_json(const MemorySnapshot & snap) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t budget = snap.valid ? compute_runtime_budget(snap.available_phys_bytes) : 0ULL;
    const uint64_t commit_headroom = snap.commit_metrics_valid &&
            snap.commit_limit_bytes > snap.commit_total_bytes
            ? (snap.commit_limit_bytes - snap.commit_total_bytes)
            : 0ULL;

    nlohmann::json arr = nlohmann::json::array();
    for (const auto & item : ring_) {
        arr.push_back(item.to_json());
    }

    return nlohmann::json{
        {"memory_snapshot_valid", snap.valid},
        {"available_phys_valid", snap.available_phys_valid},
        {"commit_metrics_valid", snap.commit_metrics_valid},
        {"process_metrics_valid", snap.process_metrics_valid},
        {"non_runtime_enumeration_complete", snap.non_runtime_enumeration_complete},
        {"non_runtime_unreadable_processes", snap.non_runtime_unreadable_processes},
        {"non_runtime_total_ws_is_lower_bound", !snap.non_runtime_enumeration_complete},
        {"configured_ceiling_bytes", config_.configured_ceiling_bytes},
        {"windows_floor_bytes", config_.windows_floor_bytes},
        {"hysteresis_bytes", config_.hysteresis_bytes},
        {"commit_floor_bytes", config_.commit_floor_bytes},
        {"non_runtime_advisory_quota_bytes", config_.non_runtime_advisory_quota_bytes},
        {"hysteresis_active", hysteresis_active_},
        {"runtime_budget_bytes", budget},
        {"available_phys_bytes", snap.available_phys_bytes},
        {"commit_total_bytes", snap.commit_total_bytes},
        {"commit_limit_bytes", snap.commit_limit_bytes},
        {"commit_headroom_bytes", commit_headroom},
        {"process_working_set_bytes", snap.process_working_set_bytes},
        {"non_runtime_total_ws_bytes", snap.non_runtime_total_ws_bytes},
        {"non_runtime_advisory_exceeded", snap.non_runtime_total_ws_bytes > config_.non_runtime_advisory_quota_bytes},
        {"decision_count", ring_.size()},
        {"decisions", std::move(arr)},
    };
}

nlohmann::json MemoryPriorityReport::to_json() const {
    return nlohmann::json{
        {"runtime_high_requested", runtime_high_requested},
        {"runtime_priority_applied", runtime_priority_applied},
        {"runtime_memory_priority_value", runtime_memory_priority_value},
        {"job_commit_cap_enforced", job_commit_cap_enforced},
        {"demoted_pids", demoted_pids},
        {"demoted_names", demoted_names},
        {"protected_tool_pids_skipped", protected_tool_pids_skipped},
        {"protected_tool_names_skipped", protected_tool_names_skipped},
        {"notes", notes},
    };
}

bool is_protected_tool_executable(const std::string & exe_name) {
    const std::string lower = basename_lower(exe_name);
    if (lower.empty()) {
        return false;
    }
    static const char * const kProtected[] = {
        "node",
        "node.exe",
        "python",
        "python.exe",
        "python3",
        "python3.exe",
        "pythonw.exe",
        "uv.exe",
        "deno.exe",
        "bun.exe",
        "llama-server.exe",
        "llama-server",
    };
    for (const char * p : kProtected) {
        if (lower == p) {
            return true;
        }
    }
    // Also protect versioned python3.x / python3xx executables.
    if (lower.rfind("python3", 0) == 0) {
        return true;
    }
    return false;
}

MemoryPriorityReport apply_memory_priority(
        bool runtime_high,
        const std::vector<std::string> & demote_exe_names) {
    MemoryPriorityReport report;
    report.runtime_high_requested  = runtime_high;
    // Explicitly never place runtime or node/python tool servers under a 2 GB Job Object commit limit.
    report.job_commit_cap_enforced = false;

#if defined(_WIN32)
    if (runtime_high) {
        MEMORY_PRIORITY_INFORMATION mem_prio{};
        mem_prio.MemoryPriority = MEMORY_PRIORITY_NORMAL;
        if (SetProcessInformation(GetCurrentProcess(), ProcessMemoryPriority, &mem_prio, sizeof(mem_prio))) {
            report.runtime_priority_applied      = true;
            report.runtime_memory_priority_value = mem_prio.MemoryPriority;
        } else {
            report.notes.push_back("SetProcessInformation(current) failed with error " + std::to_string(GetLastError()));
        }
    }

    std::vector<std::string> normalized_targets;
    normalized_targets.reserve(demote_exe_names.size());
    for (const auto & name : demote_exe_names) {
        const std::string lower = basename_lower(name);
        if (lower.empty()) {
            continue;
        }
        if (is_protected_tool_executable(lower)) {
            report.protected_tool_names_skipped.push_back(lower);
            report.notes.push_back("Protected tool server skipped from demotion and never job-capped: " + lower);
            continue;
        }
        normalized_targets.push_back(lower);
    }

    if (!normalized_targets.empty()) {
        const DWORD self_pid = GetCurrentProcessId();
        HANDLE snap_handle = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap_handle != INVALID_HANDLE_VALUE) {
            PROCESSENTRY32W entry{};
            entry.dwSize = sizeof(entry);
            if (Process32FirstW(snap_handle, &entry)) {
                do {
                    if (entry.th32ProcessID == 0 || entry.th32ProcessID == self_pid) {
                        continue;
                    }
                    const std::string exe_lower = basename_lower(wide_to_utf8(entry.szExeFile));
                    if (exe_lower.empty()) {
                        continue;
                    }
                    if (is_protected_tool_executable(exe_lower)) {
                        // Record only if caller explicitly passed a protected name or matches prefix.
                        for (const auto & req_name : demote_exe_names) {
                            if (basename_lower(req_name) == exe_lower) {
                                report.protected_tool_pids_skipped.push_back(static_cast<uint32_t>(entry.th32ProcessID));
                                break;
                            }
                        }
                        continue;
                    }
                    const bool matched = std::find(normalized_targets.begin(), normalized_targets.end(), exe_lower) !=
                            normalized_targets.end();
                    if (!matched) {
                        continue;
                    }
                    HANDLE h_proc = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION,
                                                FALSE,
                                                entry.th32ProcessID);
                    if (!h_proc) {
                        continue; // Non-crashing skip on access denied or exited process.
                    }
                    MEMORY_PRIORITY_INFORMATION demote_prio{};
                    demote_prio.MemoryPriority = MEMORY_PRIORITY_BELOW_NORMAL;
                    if (SetProcessInformation(h_proc, ProcessMemoryPriority, &demote_prio, sizeof(demote_prio))) {
                        report.demoted_pids.push_back(static_cast<uint32_t>(entry.th32ProcessID));
                        report.demoted_names.push_back(exe_lower);
                    }
                    CloseHandle(h_proc);
                } while (Process32NextW(snap_handle, &entry));
            }
            CloseHandle(snap_handle);
        }
    }
#else
    (void) demote_exe_names;
    report.notes.push_back("Non-Windows platform: SetProcessInformation not applicable.");
#endif

    return report;
}

nlohmann::json VramTelemetry::to_json() const {
    return nlohmann::json{
        {"dxgi_available", dxgi_available},
        {"adapter_luid", adapter_luid},
        {"adapter_description", adapter_description},
        {"local_budget_bytes", local_budget_bytes},
        {"local_current_usage_bytes", local_current_usage_bytes},
        {"local_available_for_reservation_bytes", local_available_for_reservation_bytes},
        {"nonlocal_budget_bytes", nonlocal_budget_bytes},
        {"nonlocal_current_usage_bytes", nonlocal_current_usage_bytes},
        {"local_utilization_ratio", local_utilization_ratio},
        {"external_gpu_pressure", external_gpu_pressure},
        {"probe_note", probe_note},
    };
}

VramTelemetry HardwareTelemetry::query_vram_telemetry() const {
    VramTelemetry out;

#if defined(_WIN32)
    IDXGIFactory4 * factory = nullptr;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        out.probe_note = "CreateDXGIFactory1 failed";
        return out;
    }

    uint64_t best_dedicated_vram = 0;
    bool found_adapter = false;

    for (UINT idx = 0;; ++idx) {
        IDXGIAdapter1 * adapter1 = nullptr;
        if (factory->EnumAdapters1(idx, &adapter1) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        if (!adapter1) {
            continue;
        }
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter1->GetDesc1(&desc))) {
            const bool is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            if (!is_software) {
                IDXGIAdapter3 * adapter3 = nullptr;
                if (SUCCEEDED(adapter1->QueryInterface(IID_PPV_ARGS(&adapter3))) && adapter3) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
                    DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_info{};
                    const HRESULT hr_local = adapter3->QueryVideoMemoryInfo(
                            0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info);
                    const HRESULT hr_nonlocal = adapter3->QueryVideoMemoryInfo(
                            0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal_info);
                    if (SUCCEEDED(hr_local) && (!found_adapter || desc.DedicatedVideoMemory >= best_dedicated_vram)) {
                        found_adapter       = true;
                        best_dedicated_vram = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                        out.dxgi_available  = true;
                        out.adapter_luid    = (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart)) << 32) |
                                              static_cast<uint64_t>(desc.AdapterLuid.LowPart);
                        out.adapter_description = wide_to_utf8(desc.Description);
                        out.local_budget_bytes                    = static_cast<uint64_t>(local_info.Budget);
                        out.local_current_usage_bytes             = static_cast<uint64_t>(local_info.CurrentUsage);
                        out.local_available_for_reservation_bytes = static_cast<uint64_t>(local_info.AvailableForReservation);
                        if (SUCCEEDED(hr_nonlocal)) {
                            out.nonlocal_budget_bytes        = static_cast<uint64_t>(nonlocal_info.Budget);
                            out.nonlocal_current_usage_bytes = static_cast<uint64_t>(nonlocal_info.CurrentUsage);
                        }
                        if (out.local_budget_bytes > 0) {
                            out.local_utilization_ratio = static_cast<double>(out.local_current_usage_bytes) /
                                                          static_cast<double>(out.local_budget_bytes);
                        }
                        out.external_gpu_pressure =
                                (out.local_budget_bytes > 0 && out.local_current_usage_bytes > out.local_budget_bytes);
                        out.probe_note = "dxgi_ok";
                    }
                    adapter3->Release();
                }
            }
        }
        adapter1->Release();
    }

    factory->Release();
    if (!found_adapter) {
        out.probe_note = "no_hardware_dxgi_adapter_found";
    }
#else
    out.probe_note = "dxgi_unavailable_non_win32";
#endif

    return out;
}

namespace {
// 1222 - ACPI thermal zones through WMI (MSAcpi_ThermalZoneTemperature). The
// class is a firmware interface: many boards do not expose it, so failure is
// the normal unavailable path and is reported, never replaced with a guess.
bool read_acpi_thermal_zones(std::vector<int64_t> & out, std::string & reason) {
    out.clear();
    reason.clear();
#if defined(_WIN32)
    const HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED | COINIT_DISABLE_OLE1DDE);
    if (FAILED(init) && init != RPC_E_CHANGED_MODE) {
        reason = "COM could not be initialized";
        return false;
    }
    const bool should_uninitialize = SUCCEEDED(init);
    bool ok = false;
    IWbemLocator * locator = nullptr;
    IWbemServices * service = nullptr;
    IEnumWbemClassObject * enumerator = nullptr;
    do {
        if (FAILED(CoCreateInstance(CLSID_WbemLocator, nullptr, CLSCTX_INPROC_SERVER,
                    IID_IWbemLocator, reinterpret_cast<void **>(&locator))) || !locator) {
            reason = "the WMI locator is unavailable";
            break;
        }
        BSTR wmi_namespace = SysAllocString(L"ROOT\\WMI");
        const HRESULT connected = locator->ConnectServer(wmi_namespace, nullptr, nullptr, nullptr,
                0, nullptr, nullptr, &service);
        SysFreeString(wmi_namespace);
        if (FAILED(connected) || !service) {
            reason = "the ROOT\\WMI namespace is unavailable";
            break;
        }
        CoSetProxyBlanket(service, RPC_C_AUTHN_WINNT, RPC_C_AUTHZ_NONE, nullptr,
                RPC_C_AUTHN_LEVEL_CALL, RPC_C_IMP_LEVEL_IMPERSONATE, nullptr, EOAC_NONE);
        BSTR language = SysAllocString(L"WQL");
        BSTR query = SysAllocString(L"SELECT CurrentTemperature FROM MSAcpi_ThermalZoneTemperature");
        const HRESULT queried = service->ExecQuery(language, query,
                WBEM_FLAG_FORWARD_ONLY | WBEM_FLAG_RETURN_IMMEDIATELY, nullptr, &enumerator);
        SysFreeString(language);
        SysFreeString(query);
        if (FAILED(queried) || !enumerator) {
            reason = "MSAcpi_ThermalZoneTemperature is not exposed";
            break;
        }
        for (;;) {
            IWbemClassObject * object = nullptr;
            ULONG returned = 0;
            if (FAILED(enumerator->Next(500, 1, &object, &returned)) || returned == 0 || !object) {
                break;
            }
            VARIANT value;
            VariantInit(&value);
            if (SUCCEEDED(object->Get(L"CurrentTemperature", 0, &value, nullptr, nullptr)) &&
                    (value.vt == VT_I4 || value.vt == VT_UI4)) {
                out.push_back(value.vt == VT_I4 ? static_cast<int64_t>(value.lVal)
                                               : static_cast<int64_t>(value.ulVal));
            }
            VariantClear(&value);
            object->Release();
            if (out.size() >= 16) break; // bounded read
        }
        ok = true;
    } while (false);
    if (enumerator) enumerator->Release();
    if (service) service->Release();
    if (locator) locator->Release();
    if (should_uninitialize) CoUninitialize();
    if (!ok && reason.empty()) reason = "the ACPI thermal zone query failed";
    return ok;
#else
    reason = "ACPI thermal zones are a Windows interface";
    return false;
#endif
}
} // namespace

bool summarize_thermal_zones(const std::vector<int64_t> & raw_tenths_kelvin,
        double & celsius, uint32_t & zones, std::string & reason) {
    celsius = 0.0;
    zones = 0;
    reason.clear();
    bool have = false;
    double hottest = 0.0;
    for (const int64_t raw : raw_tenths_kelvin) {
        // MSAcpi_ThermalZoneTemperature reports tenths of Kelvin.
        const double value = static_cast<double>(raw) / 10.0 - 273.15;
        // Drop 0 K, negative and sentinel readings, and anything outside a
        // plausible firmware range.
        if (raw <= 0 || value < -40.0 || value > 150.0) continue;
        ++zones;
        if (!have || value > hottest) {
            hottest = value;
            have = true;
        }
    }
    if (!have) {
        reason = "no ACPI thermal zone reported a plausible temperature";
        return false;
    }
    celsius = hottest;
    return true;
}

double core_busy_ratio(uint64_t idle_delta, uint64_t kernel_delta, uint64_t user_delta) {
    const uint64_t total = kernel_delta + user_delta; // kernel time includes idle time
    if (total == 0) return 0.0;
    const uint64_t busy = total > idle_delta ? total - idle_delta : 0;
    return static_cast<double>(busy) / static_cast<double>(total);
}

nlohmann::json CpuTelemetry::to_json() const {
    return nlohmann::json{
        {"clock_valid", clock_valid},
        {"current_mhz", current_mhz},
        {"max_mhz", max_mhz},
        {"utilization_ratio", utilization_ratio},
        {"per_core_utilization", per_core_utilization},
        {"temperature_valid", temperature_valid},
        {"temperature_celsius", temperature_celsius},
        {"thermal_zones", thermal_zones},
        {"temperature_source", temperature_source},
    };
}

nlohmann::json PowerTelemetry::to_json() const {
    return nlohmann::json{
        {"ac_online", ac_online},
        {"battery_present", battery_present},
        {"battery_percent", battery_percent},
        {"guidance", guidance},
    };
}

nlohmann::json NvmeTelemetry::to_json() const {
    return nlohmann::json{
        {"drive_index", drive_index},
        {"model", model},
        {"temperature_valid", temperature_valid},
        {"temperature_celsius", temperature_celsius},
        {"throughput_valid", throughput_valid},
        {"bytes_read", bytes_read},
        {"bytes_written", bytes_written},
        {"queue_depth", queue_depth},
        {"read_latency_ms", read_latency_ms},
        {"write_latency_ms", write_latency_ms},
    };
}

CpuTelemetry HardwareTelemetry::query_cpu_telemetry() const {
    CpuTelemetry out;
#if defined(_WIN32)
    // Utilization is measured over the window since the previous sample, not
    // as a lifetime average.
    FILETIME idle_ft{}, kernel_ft{}, user_ft{};
    if (GetSystemTimes(&idle_ft, &kernel_ft, &user_ft)) {
        const auto to_u64 = [](const FILETIME & ft) {
            return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
        };
        const uint64_t idle   = to_u64(idle_ft);
        const uint64_t kernel = to_u64(kernel_ft); // kernel includes idle time
        const uint64_t user   = to_u64(user_ft);
        std::lock_guard<std::mutex> lock(mutex_);
        if (cpu_sample_valid_) {
            const uint64_t idle_delta   = idle - cpu_prev_idle_100ns_;
            const uint64_t kernel_delta = kernel - cpu_prev_kernel_100ns_;
            const uint64_t user_delta   = user - cpu_prev_user_100ns_;
            const uint64_t total = kernel_delta + user_delta;
            if (total > 0) {
                const uint64_t busy = total > idle_delta ? total - idle_delta : 0;
                out.utilization_ratio = static_cast<double>(busy) / static_cast<double>(total);
            }
        }
        cpu_prev_idle_100ns_   = idle;
        cpu_prev_kernel_100ns_ = kernel;
        cpu_prev_user_100ns_   = user;
        cpu_sample_valid_     = true;
    }
    // Current and maximum CPU clock through CallNtPowerInformation. The
    // function is resolved at runtime so no extra import library is needed.
    if (HMODULE powrprof = LoadLibraryW(L"powrprof.dll")) {
        using call_fn = LONG (WINAPI *)(ULONG, PVOID, ULONG, PVOID, ULONG);
        const auto call = reinterpret_cast<call_fn>(GetProcAddress(powrprof, "CallNtPowerInformation"));
        if (call != nullptr) {
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            const ULONG count = si.dwNumberOfProcessors == 0 ? 1 : si.dwNumberOfProcessors;
            struct processor_power {
                ULONG number;
                ULONG max_mhz;
                ULONG current_mhz;
                ULONG mhz_limit;
                ULONG max_idle_state;
                ULONG current_idle_state;
            };
            std::vector<processor_power> infos(count);
            constexpr ULONG processor_information_level = 11;
            if (call(processor_information_level, nullptr, 0, infos.data(),
                        static_cast<ULONG>(infos.size() * sizeof(processor_power))) == 0) {
                uint32_t current = 0;
                uint32_t max = 0;
                for (const auto & info : infos) {
                    current = std::max(current, static_cast<uint32_t>(info.current_mhz));
                    max     = std::max(max, static_cast<uint32_t>(info.max_mhz));
                }
                if (max > 0) {
                    out.clock_valid = true;
                    out.current_mhz = current;
                    out.max_mhz     = max;
                }
            }
        }
        FreeLibrary(powrprof);
    }

    // Per-processor utilization through NtQuerySystemInformation, resolved at
    // runtime like powrprof above (no extra import library).
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        using nt_query_fn = LONG (WINAPI *)(ULONG, PVOID, ULONG, PULONG);
        const auto nt_query = reinterpret_cast<nt_query_fn>(GetProcAddress(ntdll, "NtQuerySystemInformation"));
        if (nt_query != nullptr) {
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            const ULONG count = si.dwNumberOfProcessors == 0 ? 1 : si.dwNumberOfProcessors;
            struct processor_time_info {
                LARGE_INTEGER idle;
                LARGE_INTEGER kernel; // includes idle
                LARGE_INTEGER user;
                LARGE_INTEGER dpc;
                LARGE_INTEGER interrupt;
            };
            constexpr ULONG system_processor_performance_information = 8;
            std::vector<processor_time_info> rows(count);
            ULONG returned = 0;
            const ULONG bytes = static_cast<ULONG>(rows.size() * sizeof(processor_time_info));
            if (nt_query(system_processor_performance_information, rows.data(), bytes, &returned) == 0) {
                std::lock_guard<std::mutex> lock(mutex_);
                const size_t n = rows.size();
                if (core_sample_valid_ && core_prev_idle_.size() == n) {
                    out.per_core_utilization.reserve(n);
                    for (size_t i = 0; i < n; ++i) {
                        const uint64_t idle   = static_cast<uint64_t>(rows[i].idle.QuadPart);
                        const uint64_t kernel = static_cast<uint64_t>(rows[i].kernel.QuadPart);
                        const uint64_t user   = static_cast<uint64_t>(rows[i].user.QuadPart);
                        out.per_core_utilization.push_back(core_busy_ratio(
                                idle - core_prev_idle_[i],
                                kernel - core_prev_kernel_[i],
                                user - core_prev_user_[i]));
                    }
                }
                core_prev_idle_.resize(n);
                core_prev_kernel_.resize(n);
                core_prev_user_.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    core_prev_idle_[i]   = static_cast<uint64_t>(rows[i].idle.QuadPart);
                    core_prev_kernel_[i] = static_cast<uint64_t>(rows[i].kernel.QuadPart);
                    core_prev_user_[i]   = static_cast<uint64_t>(rows[i].user.QuadPart);
                }
                core_sample_valid_ = true;
            }
        }
    }

    // ACPI thermal zone: a firmware read, reported unavailable when absent.
    {
        std::vector<int64_t> raw;
        std::string reason;
        if (read_acpi_thermal_zones(raw, reason)) {
            double celsius = 0.0;
            uint32_t zones = 0;
            if (summarize_thermal_zones(raw, celsius, zones, reason)) {
                out.temperature_valid   = true;
                out.temperature_celsius = celsius;
                out.thermal_zones       = zones;
                out.temperature_source  = "acpi_msacpi_thermal_zone";
            } else {
                out.temperature_source = reason;
            }
        } else {
            out.temperature_source = reason;
        }
    }
#endif
    return out;
}

PowerTelemetry HardwareTelemetry::query_power_telemetry() const {
    PowerTelemetry out;
#if defined(_WIN32)
    SYSTEM_POWER_STATUS status{};
    if (GetSystemPowerStatus(&status)) {
        out.ac_online       = status.ACLineStatus != 0; // 255 (unknown) reads as not AC
        out.battery_present = status.BatteryFlag != 128 && status.BatteryFlag != 255;
        if (status.BatteryLifePercent != 255) {
            out.battery_percent = status.BatteryLifePercent;
        }
    }
#endif
    out.guidance = out.battery_present
            ? (out.ac_online ? "ac_power_charging_allowed" : "battery_power_defer_optional_work")
            : "ac_power_desktop";
    return out;
}

std::vector<NvmeTelemetry> HardwareTelemetry::query_nvme_telemetry(size_t max_drives) const {
    std::vector<NvmeTelemetry> out;
#if defined(_WIN32)
    for (DWORD index = 0; index < 16 && out.size() < max_drives; ++index) {
        const std::wstring path = L"\\\\.\\PhysicalDrive" + std::to_wstring(index);
        HANDLE handle = CreateFileW(path.c_str(), 0,
                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (handle == INVALID_HANDLE_VALUE) continue;

        // Identify the bus; only NVMe drives are reported.
        STORAGE_PROPERTY_QUERY property_query{};
        property_query.PropertyId = StorageDeviceProperty;
        property_query.QueryType  = PropertyStandardQuery;
        std::vector<BYTE> descriptor_buffer(sizeof(STORAGE_DEVICE_DESCRIPTOR) + 4096);
        DWORD returned = 0;
        bool is_nvme = false;
        std::string model;
        if (DeviceIoControl(handle, IOCTL_STORAGE_QUERY_PROPERTY, &property_query,
                    sizeof(property_query), descriptor_buffer.data(),
                    static_cast<DWORD>(descriptor_buffer.size()), &returned, nullptr)) {
            const auto * desc = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(descriptor_buffer.data());
            is_nvme = desc->BusType == BusTypeNvme;
            if (desc->ProductIdOffset != 0 && desc->ProductIdOffset < descriptor_buffer.size()) {
                const char * product = reinterpret_cast<const char *>(descriptor_buffer.data()) + desc->ProductIdOffset;
                model = std::string(product);
                while (!model.empty() && (model.back() == ' ' || model.back() == '\0')) model.pop_back();
            }
        }
        if (!is_nvme) {
            CloseHandle(handle);
            continue;
        }
        NvmeTelemetry drive;
        drive.drive_index = index;
        drive.model       = model;

        // Thermal feedback.
        STORAGE_PROPERTY_QUERY temperature_query{};
        temperature_query.PropertyId = StorageDeviceTemperatureProperty;
        temperature_query.QueryType  = PropertyStandardQuery;
        std::vector<BYTE> temperature_buffer(sizeof(STORAGE_TEMPERATURE_DATA_DESCRIPTOR) +
                sizeof(STORAGE_TEMPERATURE_INFO) * 8);
        if (DeviceIoControl(handle, IOCTL_STORAGE_QUERY_PROPERTY, &temperature_query,
                    sizeof(temperature_query), temperature_buffer.data(),
                    static_cast<DWORD>(temperature_buffer.size()), &returned, nullptr) &&
                returned >= sizeof(STORAGE_TEMPERATURE_DATA_DESCRIPTOR) + sizeof(STORAGE_TEMPERATURE_INFO)) {
            STORAGE_TEMPERATURE_INFO info{};
            std::memcpy(&info,
                    temperature_buffer.data() + sizeof(STORAGE_TEMPERATURE_DATA_DESCRIPTOR),
                    sizeof(info));
            double celsius = static_cast<double>(info.Temperature);
            if (celsius > 200.0) celsius -= 273.15; // some stacks report Kelvin
            if (celsius > -20.0 && celsius < 120.0) {
                drive.temperature_valid   = true;
                drive.temperature_celsius = celsius;
            }
        }

        // Cumulative throughput, queue depth and average latency.
        DISK_PERFORMANCE perf{};
        if (DeviceIoControl(handle, IOCTL_DISK_PERFORMANCE, nullptr, 0, &perf,
                    sizeof(perf), &returned, nullptr)) {
            drive.throughput_valid = true;
            drive.bytes_read       = static_cast<uint64_t>(perf.BytesRead.QuadPart);
            drive.bytes_written    = static_cast<uint64_t>(perf.BytesWritten.QuadPart);
            drive.queue_depth      = perf.QueueDepth;
            if (perf.ReadCount > 0) {
                drive.read_latency_ms = static_cast<double>(perf.ReadTime.QuadPart) /
                        static_cast<double>(perf.ReadCount) / 10000.0;
            }
            if (perf.WriteCount > 0) {
                drive.write_latency_ms = static_cast<double>(perf.WriteTime.QuadPart) /
                        static_cast<double>(perf.WriteCount) / 10000.0;
            }
        }
        CloseHandle(handle);
        out.push_back(std::move(drive));
    }
#endif
    return out;
}

void HardwareTelemetry::set_dvfs_phase(PowerDvfsPhase phase) {
    std::lock_guard<std::mutex> lock(mutex_);
    phase_ = phase;
}

PowerDvfsPhase HardwareTelemetry::dvfs_phase() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return phase_;
}

DvfsPowerHint HardwareTelemetry::current_power_hint() const {
    std::lock_guard<std::mutex> lock(mutex_);
    DvfsPowerHint hint;
    hint.phase = phase_;
    switch (phase_) {
        case PowerDvfsPhase::Idle:
            hint.phase_name          = "idle";
            hint.prefer_high_clock   = false;
            hint.avoid_background_io = false;
            hint.target_power_pct    = 25;
            hint.guidance            = "low_power_background_maintenance_allowed";
            break;
        case PowerDvfsPhase::Prefill:
            hint.phase_name          = "prefill";
            hint.prefer_high_clock   = true;
            hint.avoid_background_io = false;
            hint.target_power_pct    = 95;
            hint.guidance            = "compute_bound_sustained_clocks";
            break;
        case PowerDvfsPhase::Decode:
            hint.phase_name          = "decode";
            hint.prefer_high_clock   = false;
            hint.avoid_background_io = true;
            hint.target_power_pct    = 65;
            hint.guidance            = "memory_bandwidth_latency_sensitive_pause_heavy_ssd_io";
            break;
        case PowerDvfsPhase::OffloadSnapshot:
            hint.phase_name          = "offload_snapshot";
            hint.prefer_high_clock   = false;
            hint.avoid_background_io = false;
            hint.target_power_pct    = 40;
            hint.guidance            = "yield_gpu_write_snapshot_to_ssd";
            break;
        case PowerDvfsPhase::WarmRestore:
            hint.phase_name          = "warm_restore";
            hint.prefer_high_clock   = true;
            hint.avoid_background_io = false;
            hint.target_power_pct    = 75;
            hint.guidance            = "sequential_ssd_restore_and_rebind_vram";
            break;
    }
    return hint;
}

nlohmann::json GameModeTransition::to_json() const {
    return nlohmann::json{
        {"previous_state", game_mode_state_name(previous_state)},
        {"new_state", game_mode_state_name(new_state)},
        {"external_pressure_detected", external_pressure_detected},
        {"should_snapshot", should_snapshot},
        {"should_unload", should_unload},
        {"should_warm_restore", should_warm_restore},
        {"reason", reason},
    };
}

GameModeCoordinator::GameModeCoordinator(GameModeConfig cfg)
    : config_(cfg) {
    if (config_.consecutive_pressure_samples == 0) {
        config_.consecutive_pressure_samples = 1;
    }
    if (config_.consecutive_recovery_samples == 0) {
        config_.consecutive_recovery_samples = 1;
    }
}

GameModeTransition GameModeCoordinator::evaluate_game_mode(
        const VramTelemetry & telemetry,
        uint64_t runtime_vram_bytes,
        uint64_t external_vram_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);

    GameModeTransition tr;
    tr.previous_state = state_;

    const uint64_t total_observed = (external_vram_bytes > 0)
            ? saturating_add(runtime_vram_bytes, external_vram_bytes)
            : telemetry.local_current_usage_bytes;
    const double ratio = (telemetry.local_budget_bytes > 0)
            ? (static_cast<double>(total_observed) / static_cast<double>(telemetry.local_budget_bytes))
            : telemetry.local_utilization_ratio;

    const bool budget_below_min =
            (telemetry.local_budget_bytes > 0 && telemetry.local_budget_bytes < config_.min_required_vram_bytes);
    const bool external_spike =
            (external_vram_bytes >= config_.external_pressure_bytes) || telemetry.external_gpu_pressure;
    const bool high_ratio = (ratio >= config_.enter_pressure_ratio);
    const bool pressure_now = budget_below_min || external_spike || high_ratio;
    const bool recovered_now = (!budget_below_min && !external_spike && ratio <= config_.exit_pressure_ratio);

    tr.external_pressure_detected = pressure_now;

    if (pressure_now) {
        ++pressure_streak_;
        recovery_streak_ = 0;
    } else {
        pressure_streak_ = 0;
        if (recovered_now) {
            ++recovery_streak_;
        } else {
            recovery_streak_ = 0;
        }
    }

    switch (state_) {
        case GameModeState::Normal:
            if (pressure_now) {
                if (pressure_streak_ >= config_.consecutive_pressure_samples) {
                    state_             = GameModeState::SnapshotAndUnload;
                    snapshot_done_     = false;
                    tr.should_snapshot = true;
                    tr.should_unload   = true;
                    tr.reason          = "external_gpu_pressure_confirmed_snapshot_unload";
                } else {
                    state_    = GameModeState::ContendedWatch;
                    tr.reason = "external_gpu_pressure_watch";
                }
            } else {
                tr.reason = "normal_headroom";
            }
            break;

        case GameModeState::ContendedWatch:
            if (pressure_now && pressure_streak_ >= config_.consecutive_pressure_samples) {
                state_             = GameModeState::SnapshotAndUnload;
                snapshot_done_     = false;
                tr.should_snapshot = true;
                tr.should_unload   = true;
                tr.reason          = "sustained_gpu_pressure_trigger_snapshot_unload";
            } else if (!pressure_now && recovered_now) {
                state_    = GameModeState::Normal;
                tr.reason = "contention_cleared";
            } else {
                tr.reason = "monitoring_contention";
            }
            break;

        case GameModeState::SnapshotAndUnload:
            tr.should_snapshot = !snapshot_done_;
            tr.should_unload   = true;
            tr.reason          = "awaiting_snapshot_unload_completion";
            break;

        case GameModeState::UnloadedIdle:
            if (!pressure_now && recovered_now && recovery_streak_ >= config_.consecutive_recovery_samples) {
                state_                 = GameModeState::WarmRestoring;
                tr.should_warm_restore = true;
                tr.reason              = "gpu_headroom_recovered_warm_restore";
            } else {
                tr.reason = "remaining_unloaded_while_contended";
            }
            break;

        case GameModeState::WarmRestoring:
            if (pressure_now && pressure_streak_ >= config_.consecutive_pressure_samples) {
                state_             = GameModeState::SnapshotAndUnload;
                snapshot_done_     = false;
                tr.should_snapshot = true;
                tr.should_unload   = true;
                tr.reason          = "pressure_resumed_during_warm_restore";
            } else {
                tr.should_warm_restore = true;
                tr.reason              = "warm_restore_in_progress";
            }
            break;
    }

    tr.new_state = state_;
    return tr;
}

void GameModeCoordinator::mark_snapshot_complete() {
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_done_ = true;
}

void GameModeCoordinator::mark_unload_complete() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ == GameModeState::SnapshotAndUnload || state_ == GameModeState::ContendedWatch) {
        state_           = GameModeState::UnloadedIdle;
        recovery_streak_ = 0;
    }
}

void GameModeCoordinator::mark_warm_restore_complete() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ == GameModeState::WarmRestoring) {
        state_           = GameModeState::Normal;
        pressure_streak_ = 0;
        recovery_streak_ = 0;
        snapshot_done_   = false;
    }
}

GameModeState GameModeCoordinator::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

nlohmann::json GameModeCoordinator::to_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nlohmann::json{
        {"state", game_mode_state_name(state_)},
        {"pressure_streak", pressure_streak_},
        {"recovery_streak", recovery_streak_},
        {"snapshot_done", snapshot_done_},
        {"enter_pressure_ratio", config_.enter_pressure_ratio},
        {"exit_pressure_ratio", config_.exit_pressure_ratio},
    };
}

nlohmann::json GameModeCoordinator::state_to_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nlohmann::json{
        {"schema", "game_mode_state_v1"},
        {"state", game_mode_state_name(state_)},
        {"pressure_streak", pressure_streak_},
        {"recovery_streak", recovery_streak_},
        {"snapshot_done", snapshot_done_},
    };
}

bool GameModeCoordinator::state_from_json(const nlohmann::json & value, std::string & error) {
    if (!value.is_object()) {
        error = "game-mode state must be a JSON object";
        return false;
    }
    if (value.value("schema", std::string()) != "game_mode_state_v1") {
        error = "game-mode state has an unknown schema";
        return false;
    }
    // The contract is the name the status endpoint already emits
    // (game_mode_state_name: snake_case). The enum identifiers are not a
    // serialized format, so only the canonical names are accepted.
    const std::string name = value.value("state", std::string());
    GameModeState parsed = GameModeState::Normal;
    if (name == "normal")                    parsed = GameModeState::Normal;
    else if (name == "contended_watch")      parsed = GameModeState::ContendedWatch;
    else if (name == "snapshot_and_unload")  parsed = GameModeState::SnapshotAndUnload;
    else if (name == "unloaded_idle")        parsed = GameModeState::UnloadedIdle;
    else if (name == "warm_restoring")       parsed = GameModeState::WarmRestoring;
    else {
        error = "unknown game-mode state: '" + name + "'";
        return false;
    }
    const auto read_streak = [&value, &error](const char * key, uint32_t & out) {
        if (!value.contains(key) || !value.at(key).is_number_integer() ||
                value.at(key).get<int64_t>() < 0) {
            error = std::string("game-mode state field '") + key + "' must be a non-negative integer";
            return false;
        }
        out = static_cast<uint32_t>(value.at(key).get<int64_t>());
        return true;
    };
    uint32_t pressure = 0, recovery = 0;
    if (!read_streak("pressure_streak", pressure) ||
            !read_streak("recovery_streak", recovery)) {
        return false;
    }
    if (!value.contains("snapshot_done") || !value.at("snapshot_done").is_boolean()) {
        error = "game-mode state field 'snapshot_done' must be a boolean";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    state_           = parsed;
    pressure_streak_ = pressure;
    recovery_streak_ = recovery;
    snapshot_done_   = value.at("snapshot_done").get<bool>();
    return true;
}

} // namespace server_phase3_guard
