#pragma once

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace server_phase3_guard {

inline constexpr uint64_t kDefaultConfiguredCeilingBytes       = 0ULL; // 0 = uncapped (opt-in via LLAMA_RAM_CEILING_BYTES)
inline constexpr uint64_t kDefaultWindowsFloorBytes            = 0ULL; // 0 = disabled (opt-in via LLAMA_RAM_FLOOR_BYTES)
inline constexpr uint64_t kDefaultHysteresisBytes              = 256ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultCommitFloorBytes             = 0ULL; // 0 = disabled (opt-in via LLAMA_COMMIT_FLOOR_BYTES)
inline constexpr uint64_t kDefaultNonRuntimeAdvisoryQuotaBytes = 0ULL; // 0 = disabled (telemetry target only)
inline constexpr size_t   kDefaultDecisionRingCapacity        = 64;

struct MemorySnapshot {
    uint64_t timestamp_unix_ms           = 0;
    uint64_t total_phys_bytes            = 0;
    uint64_t available_phys_bytes        = 0;
    uint64_t commit_total_bytes          = 0;
    uint64_t commit_limit_bytes          = 0;
    uint64_t commit_peak_bytes           = 0;
    uint64_t page_size_bytes             = 4096;
    uint64_t process_working_set_bytes   = 0;
    uint64_t process_private_usage_bytes = 0;
    uint64_t non_runtime_total_ws_bytes  = 0;
    uint32_t non_runtime_unreadable_processes = 0;
    bool     available_phys_valid        = false;
    bool     commit_metrics_valid        = false;
    bool     process_metrics_valid       = false;
    bool     non_runtime_enumeration_complete = false;
    bool     valid                       = false;
};

// Queries live system and current-process memory telemetry (Win32 implementation
// uses GlobalMemoryStatusEx, GetPerformanceInfo, GetProcessMemoryInfo, and
// Toolhelp process working-set summation).
MemorySnapshot query_system_memory_snapshot();

// Reads optional LLAMA_RAM_CEILING_BYTES / LLAMA_RAM_FLOOR_BYTES /
// LLAMA_COMMIT_FLOOR_BYTES / LLAMA_RAM_HYSTERESIS_BYTES env overrides.
// Unset or 0 keeps limits unlocked for non-16GB hosts.
struct GuardConfig {
    uint64_t configured_ceiling_bytes       = kDefaultConfiguredCeilingBytes;
    uint64_t windows_floor_bytes            = kDefaultWindowsFloorBytes;
    uint64_t hysteresis_bytes               = kDefaultHysteresisBytes;
    uint64_t commit_floor_bytes             = kDefaultCommitFloorBytes;
    uint64_t non_runtime_advisory_quota_bytes = kDefaultNonRuntimeAdvisoryQuotaBytes;
    size_t   decision_ring_capacity         = kDefaultDecisionRingCapacity;
};

struct AdmissionRequest {
    std::string operation;
    uint64_t    requested_bytes           = 0;
    // Bytes already resident in the process WorkingSetSize for this continuation;
    // deduplicated so they are not double-charged against Available memory.
    uint64_t    existing_resident_bytes   = 0;
    // Explicit commit workspace required; if 0, net_requested_bytes is used.
    uint64_t    requested_workspace_bytes = 0;
    bool        is_continuation           = false;
};

struct AdmissionDecision {
    uint64_t    timestamp_unix_ms             = 0;
    std::string operation;
    bool        memory_snapshot_valid          = false;
    bool        non_runtime_accounting_complete = false;
    uint64_t    requested_bytes               = 0;
    uint64_t    existing_resident_bytes       = 0;
    uint64_t    net_requested_bytes           = 0;
    uint64_t    available_bytes               = 0;
    uint64_t    commit_total_bytes            = 0;
    uint64_t    commit_limit_bytes            = 0;
    uint64_t    commit_headroom_bytes         = 0;
    uint64_t    resident_bytes                = 0;
    uint64_t    effective_floor_bytes         = 0;
    uint64_t    runtime_budget_bytes          = 0;
    uint64_t    non_runtime_total_ws_bytes    = 0;
    bool        non_runtime_advisory_exceeded = false;
    bool        hysteresis_active             = false;
    bool        admitted                      = false;
    std::string reason;

    nlohmann::json to_json() const;
};

struct SsdIoWorkspaceParams {
    uint64_t io_block_bytes               = 1024ULL * 1024ULL;
    uint32_t queue_depth                  = 4;
    uint32_t parallel_hash_chunks         = 4;
    uint64_t alignment_bytes              = 4096;
    uint64_t per_chunk_hash_scratch_bytes = 4096;
    uint64_t page_cache_bytes            = 0; // Phase 8 M3: bound on page-cache growth of streamed expert reads
};

struct SsdIoWorkspacePlan {
    uint64_t          io_staging_bytes     = 0;
    uint64_t          hash_workspace_bytes = 0;
    uint64_t          page_cache_bytes    = 0;
    uint64_t          total_workspace_bytes = 0;
    AdmissionDecision admission;
};

// Dynamically scales Part-2 SSD I/O workspace from (io_block_bytes, queue_depth,
// parallel_hash_chunks) without a tiny hardcoded cap.
uint64_t compute_ssd_io_workspace_bytes(const SsdIoWorkspaceParams & params);

GuardConfig guard_config_from_env();

class DynamicRamGuard {
public:
    DynamicRamGuard();
    explicit DynamicRamGuard(GuardConfig cfg);

    uint64_t compute_runtime_budget(uint64_t available_now_bytes) const noexcept;

    AdmissionDecision evaluate(const AdmissionRequest & req, const MemorySnapshot & snap);
    AdmissionDecision evaluate_live(const AdmissionRequest & req);

    SsdIoWorkspacePlan plan_ssd_io_workspace(
            const SsdIoWorkspaceParams & params,
            const MemorySnapshot & snap,
            const std::string & operation = "ssd_io_workspace",
            uint64_t existing_resident_bytes = 0);

    bool is_hysteresis_active() const;
    std::vector<AdmissionDecision> recent_decisions() const;
    nlohmann::json decisions_to_json() const;
    nlohmann::json status_to_json(const MemorySnapshot & snap) const;
    const GuardConfig & config() const noexcept { return config_; }
    // Replaces the admission policy and clears the latched hysteresis and the
    // decision ring. Used by runtime configuration and by tests that need a
    // deterministic admission independent of the host's current memory
    // pressure; the defaults are unchanged.
    void reconfigure(const GuardConfig & cfg);

private:
    void push_decision_locked(const AdmissionDecision & decision);

    GuardConfig                   config_;
    mutable std::mutex            mutex_;
    bool                          hysteresis_active_ = false;
    std::deque<AdmissionDecision> ring_;
};

struct MemoryPriorityReport {
    bool                     runtime_high_requested       = false;
    bool                     runtime_priority_applied     = false;
    uint32_t                 runtime_memory_priority_value = 0;
    // Explicitly guarantees zero destructive 2 GB Job Object commit limits.
    bool                     job_commit_cap_enforced      = false;
    std::vector<uint32_t>    demoted_pids;
    std::vector<std::string> demoted_names;
    std::vector<uint32_t>    protected_tool_pids_skipped;
    std::vector<std::string> protected_tool_names_skipped;
    std::vector<std::string> notes;

    nlohmann::json to_json() const;
};

bool is_protected_tool_executable(const std::string & exe_name);

// Non-crashing Windows process memory priority adjuster via SetProcessInformation.
// Protected tool runtimes (node/python/etc.) and llama-server are never demoted and
// never placed under any Job Object commit cap.
MemoryPriorityReport apply_memory_priority(
        bool runtime_high,
        const std::vector<std::string> & demote_exe_names);

enum class PowerDvfsPhase {
    Idle = 0,
    Prefill,
    Decode,
    OffloadSnapshot,
    WarmRestore,
};

struct DvfsPowerHint {
    PowerDvfsPhase phase             = PowerDvfsPhase::Idle;
    std::string    phase_name;
    bool           prefer_high_clock = false;
    bool           avoid_background_io = false;
    uint32_t       target_power_pct  = 50;
    std::string    guidance;
};

// 1222 - one hardware telemetry sample. Fields the host cannot observe are
// reported as unavailable (a *_valid flag false), never fabricated.
struct CpuTelemetry {
    bool     clock_valid      = false;
    uint32_t current_mhz      = 0;
    uint32_t max_mhz          = 0;
    double   utilization_ratio = 0.0; // busy time over the window since the last sample
    // 1222 - per-core busy ratio over the same window; empty when unavailable.
    std::vector<double> per_core_utilization;
    // 1222 - ACPI thermal zone reading (WMI MSAcpi_ThermalZoneTemperature).
    // Firmware that does not expose it leaves this invalid, with the reason in
    // temperature_source. This is a firmware zone, not necessarily the CPU
    // package; the value is the hottest plausible zone in Celsius.
    bool        temperature_valid   = false;
    double      temperature_celsius = 0.0;
    uint32_t    thermal_zones       = 0;
    std::string temperature_source;

    nlohmann::json to_json() const;
};

// 1222 - pure conversions shared by the live probe and the unit test.
// summarize_thermal_zones converts raw ACPI readings (tenths of Kelvin) to
// one Celsius sample: implausible readings (0, negative, sentinels, outside
// [-40, 150] C) are dropped, the hottest plausible zone wins, and an empty
// result returns false with a reason instead of a made-up value.
bool summarize_thermal_zones(const std::vector<int64_t> & raw_tenths_kelvin,
        double & celsius, uint32_t & zones, std::string & reason);

// Busy ratio of one processor window: kernel time includes idle time.
double core_busy_ratio(uint64_t idle_delta, uint64_t kernel_delta, uint64_t user_delta);

struct PowerTelemetry {
    bool ac_online       = true;
    bool battery_present = false;
    int  battery_percent = -1; // -1 when unknown
    std::string guidance;

    nlohmann::json to_json() const;
};

struct NvmeTelemetry {
    uint32_t    drive_index = 0;
    std::string model;
    bool        temperature_valid = false;
    double      temperature_celsius = 0.0;
    bool        throughput_valid = false;
    uint64_t    bytes_read = 0;
    uint64_t    bytes_written = 0;
    uint32_t    queue_depth = 0;
    double      read_latency_ms = 0.0;
    double      write_latency_ms = 0.0;

    nlohmann::json to_json() const;
};

// DXGI QueryVideoMemoryInfo accounting is per process: every field below
// describes THIS server process's view of the adapter (budget/usage of this
// process), not the whole GPU. A sampler running in another process cannot
// see this process's VRAM through DXGI or hipMemGetInfo; it must read this
// telemetry from the process that owns the allocations (measured 2026-12-20:
// hipMemGetInfo in a separate process reported 147,980,288 bytes while this
// server held ~8.4 GiB).
struct VramTelemetry {
    bool        dxgi_available                       = false;
    uint64_t    adapter_luid                         = 0;
    std::string adapter_description;
    uint64_t    local_budget_bytes                   = 0;
    uint64_t    local_current_usage_bytes            = 0;
    uint64_t    local_available_for_reservation_bytes = 0;
    uint64_t    nonlocal_budget_bytes                = 0;
    uint64_t    nonlocal_current_usage_bytes         = 0;
    double      local_utilization_ratio              = 0.0;
    bool        external_gpu_pressure                = false;
    std::string probe_note;

    nlohmann::json to_json() const;
};

class HardwareTelemetry {
public:
    VramTelemetry query_vram_telemetry() const;
    // 1222 - real clock/load, power source and NVMe feedback. A host that
    // cannot observe a value reports it invalid instead of inventing one.
    CpuTelemetry query_cpu_telemetry() const;
    PowerTelemetry query_power_telemetry() const;
    std::vector<NvmeTelemetry> query_nvme_telemetry(size_t max_drives = 4) const;
    void set_dvfs_phase(PowerDvfsPhase phase);
    PowerDvfsPhase dvfs_phase() const;
    DvfsPowerHint current_power_hint() const;

private:
    mutable std::mutex mutex_;
    PowerDvfsPhase     phase_ = PowerDvfsPhase::Idle;
    // Previous CPU time sample, so utilization is measured over a window
    // instead of being a lifetime average.
    mutable bool     cpu_sample_valid_ = false;
    mutable uint64_t cpu_prev_idle_100ns_ = 0;
    mutable uint64_t cpu_prev_kernel_100ns_ = 0;
    mutable uint64_t cpu_prev_user_100ns_ = 0;
    // Per-processor previous sample for the per-core utilization.
    mutable bool                        core_sample_valid_ = false;
    mutable std::vector<uint64_t>        core_prev_idle_;
    mutable std::vector<uint64_t>        core_prev_kernel_;
    mutable std::vector<uint64_t>        core_prev_user_;
};

enum class GameModeState {
    Normal = 0,
    ContendedWatch,
    SnapshotAndUnload,
    UnloadedIdle,
    WarmRestoring,
};

struct GameModeConfig {
    double   enter_pressure_ratio         = 0.88;
    double   exit_pressure_ratio          = 0.72;
    uint64_t min_required_vram_bytes      = 1024ULL * 1024ULL * 1024ULL;
    uint64_t external_pressure_bytes      = 1536ULL * 1024ULL * 1024ULL;
    uint32_t consecutive_pressure_samples = 2;
    uint32_t consecutive_recovery_samples = 3;
};

struct GameModeTransition {
    GameModeState previous_state             = GameModeState::Normal;
    GameModeState new_state                  = GameModeState::Normal;
    bool          external_pressure_detected = false;
    bool          should_snapshot            = false;
    bool          should_unload              = false;
    bool          should_warm_restore        = false;
    std::string   reason;

    nlohmann::json to_json() const;
};

class GameModeCoordinator {
public:
    explicit GameModeCoordinator(GameModeConfig cfg = {});

    GameModeTransition evaluate_game_mode(
            const VramTelemetry & telemetry,
            uint64_t runtime_vram_bytes,
            uint64_t external_vram_bytes = 0);

    void mark_snapshot_complete();
    void mark_unload_complete();
    void mark_warm_restore_complete();

    GameModeState state() const;
    nlohmann::json to_json() const;

    // 1221 - durable runtime state (never the policy): the phase, the
    // pressure/recovery streaks and the snapshot flag round-trip so a restart
    // resumes the same game-mode phase instead of starting from Normal. A
    // malformed or unknown state is rejected and leaves the coordinator
    // unchanged.
    nlohmann::json state_to_json() const;
    bool state_from_json(const nlohmann::json & value, std::string & error);

private:
    GameModeConfig     config_;
    mutable std::mutex mutex_;
    GameModeState      state_            = GameModeState::Normal;
    uint32_t           pressure_streak_  = 0;
    uint32_t           recovery_streak_  = 0;
    bool               snapshot_done_    = false;
};

} // namespace server_phase3_guard
