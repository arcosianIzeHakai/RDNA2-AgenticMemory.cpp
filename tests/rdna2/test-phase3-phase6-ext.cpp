#ifdef NDEBUG
#    undef NDEBUG
#endif

#include "server-phase3-guard.h"
#include "server-speculative-extensions.h"

#include "hash/hash.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace server_phase3_guard;
using namespace server_speculative_ext;

constexpr uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t MiB = 1024ULL * 1024ULL;

void test_phase3_guard_budget_and_dedup() {
    GuardConfig unlocked;
    // v0.2.5 defaults: unlocked (0 = disabled/uncapped; opt-in via env or GuardConfig).
    assert(unlocked.configured_ceiling_bytes == 0ULL);
    assert(unlocked.windows_floor_bytes == 0ULL);
    assert(unlocked.commit_floor_bytes == 0ULL);
    assert(unlocked.non_runtime_advisory_quota_bytes == 0ULL);
    assert(unlocked.hysteresis_bytes == 256ULL * MiB);
    DynamicRamGuard unlocked_guard(unlocked);
    assert(unlocked_guard.compute_runtime_budget(20ULL * GiB) == 20ULL * GiB);

    // Opt-in 16 GB profile limits still work identically.
    GuardConfig cfg;
    cfg.configured_ceiling_bytes = 14000000000ULL;
    cfg.windows_floor_bytes = 2ULL * GiB;
    cfg.commit_floor_bytes = 512ULL * MiB;
    cfg.non_runtime_advisory_quota_bytes = 2ULL * GiB;

    DynamicRamGuard guard(cfg);

    // Available = 3.5 GiB -> budget = 3.5 GiB - 2 GiB = 1.5 GiB.
    assert(guard.compute_runtime_budget(3584ULL * MiB) == 1536ULL * MiB);
    // Available = 20 GiB -> clamped to 14 GB ceiling.
    assert(guard.compute_runtime_budget(20ULL * GiB) == 14000000000ULL);
    // Available <= floor -> budget = 0.
    assert(guard.compute_runtime_budget(2ULL * GiB) == 0ULL);
    assert(guard.compute_runtime_budget(1ULL * GiB) == 0ULL);

    MemorySnapshot snap;
    snap.available_phys_bytes        = 3584ULL * MiB; // 1.5 GiB above floor
    snap.total_phys_bytes            = 16ULL * GiB;
    snap.commit_limit_bytes          = 24ULL * GiB;
    snap.commit_total_bytes          = 12ULL * GiB;   // 12 GiB commit headroom
    snap.process_working_set_bytes   = 4ULL * GiB;
    snap.non_runtime_total_ws_bytes  = 2500ULL * MiB; // > 2 GiB advisory quota
    snap.valid                       = true;

    // Without deduplication, requesting 3 GiB exceeds 1.5 GiB budget -> denied.
    AdmissionRequest raw_req;
    raw_req.operation               = "new_allocation_3gib";
    raw_req.requested_bytes         = 3ULL * GiB;
    raw_req.existing_resident_bytes = 0;
    auto d_raw = guard.evaluate(raw_req, snap);
    assert(!d_raw.admitted);
    assert(d_raw.reason == "exceeds_runtime_budget");
    assert(d_raw.non_runtime_advisory_exceeded);

    // With resident-memory deduplication: 2 GiB is already in WorkingSetSize, so
    // only 1 GiB net new memory is charged against Available - floor (1.5 GiB) -> admitted!
    AdmissionRequest cont_req;
    cont_req.operation               = "continuation_3gib_total_2gib_resident";
    cont_req.requested_bytes         = 3ULL * GiB;
    cont_req.existing_resident_bytes = 2ULL * GiB;
    cont_req.is_continuation         = true;
    auto d_cont = guard.evaluate(cont_req, snap);
    assert(d_cont.admitted);
    assert(d_cont.existing_resident_bytes == 2ULL * GiB);
    assert(d_cont.net_requested_bytes == 1ULL * GiB);
    assert(d_cont.reason == "admitted_continuation_dedup");
}

void test_phase3_guard_commit_and_hysteresis() {
    GuardConfig cfg;
    cfg.windows_floor_bytes = 2ULL * GiB;
    cfg.hysteresis_bytes    = 256ULL * MiB;
    cfg.commit_floor_bytes  = 512ULL * MiB;
    DynamicRamGuard guard(cfg);

    // 1) Commit headroom denial even when physical Available looks plenty.
    MemorySnapshot low_commit;
    low_commit.available_phys_bytes      = 6ULL * GiB; // 4 GiB budget
    low_commit.commit_limit_bytes        = 16ULL * GiB;
    low_commit.commit_total_bytes        = 15ULL * GiB + 512ULL * MiB; // 512 MiB headroom
    low_commit.process_working_set_bytes = 2ULL * GiB;
    low_commit.valid                     = true;

    AdmissionRequest ws_req;
    ws_req.operation                 = "workspace_commit_test";
    ws_req.requested_bytes           = 256ULL * MiB;
    ws_req.requested_workspace_bytes = 256ULL * MiB; // needs 512 + 256 = 768 MiB > 512 MiB headroom
    auto d_commit = guard.evaluate(ws_req, low_commit);
    assert(!d_commit.admitted);
    assert(d_commit.reason == "insufficient_commit_headroom");

    // 2) Hysteresis recovery: enter at floor (2 GiB), stay paused at floor + 128 MiB,
    //    exit only at >= floor + 256 MiB.
    MemorySnapshot snap;
    snap.commit_limit_bytes        = 32ULL * GiB;
    snap.commit_total_bytes        = 8ULL * GiB;
    snap.process_working_set_bytes = 2ULL * GiB;
    snap.valid                     = true;

    AdmissionRequest small_req;
    small_req.operation       = "hysteresis_probe";
    small_req.requested_bytes = 32ULL * MiB;

    // Enter refusal at exact floor.
    snap.available_phys_bytes = 2ULL * GiB;
    auto d1 = guard.evaluate(small_req, snap);
    assert(!d1.admitted);
    assert(d1.hysteresis_active);
    assert(guard.is_hysteresis_active());
    assert(d1.reason == "hysteresis_paused");

    // Partial recovery (floor + 128 MiB < floor + 256 MiB) -> must remain paused!
    snap.available_phys_bytes = 2ULL * GiB + 128ULL * MiB;
    auto d2 = guard.evaluate(small_req, snap);
    assert(!d2.admitted);
    assert(d2.hysteresis_active);
    assert(guard.is_hysteresis_active());

    // Just below recovery threshold (floor + 256 MiB - 1) -> still paused.
    snap.available_phys_bytes = 2ULL * GiB + 256ULL * MiB - 1ULL;
    auto d3 = guard.evaluate(small_req, snap);
    assert(!d3.admitted);
    assert(d3.hysteresis_active);

    // Full recovery at floor + hysteresis -> admitted!
    snap.available_phys_bytes = 2ULL * GiB + 256ULL * MiB;
    auto d4 = guard.evaluate(small_req, snap);
    assert(d4.admitted);
    assert(!d4.hysteresis_active);
    assert(!guard.is_hysteresis_active());
}

void test_phase3_guard_rejects_invalid_telemetry_without_poisoning_hysteresis() {
    DynamicRamGuard guard;
    AdmissionRequest request;
    request.operation = "invalid_telemetry_probe";
    request.requested_bytes = 1ULL * MiB;

    MemorySnapshot invalid;
    invalid.valid = false;
    const auto refused = guard.evaluate(request, invalid);
    assert(!refused.admitted);
    assert(!refused.memory_snapshot_valid);
    assert(refused.reason == "memory_telemetry_unavailable");
    assert(!refused.hysteresis_active);
    assert(!guard.is_hysteresis_active());

    MemorySnapshot recovered;
    recovered.available_phys_bytes = 8ULL * GiB;
    recovered.commit_limit_bytes = 32ULL * GiB;
    recovered.commit_total_bytes = 8ULL * GiB;
    recovered.valid = true;
    const auto admitted = guard.evaluate(request, recovered);
    assert(admitted.admitted);
    assert(admitted.memory_snapshot_valid);
    assert(admitted.reason == "admitted");

    const auto history = guard.recent_decisions();
    assert(history.size() == 2);
    assert(history.front().reason == "memory_telemetry_unavailable");
    assert(history.back().memory_snapshot_valid);
    const auto invalid_status = guard.status_to_json(invalid);
    assert(invalid_status.at("memory_snapshot_valid") == false);
    assert(invalid_status.at("runtime_budget_bytes") == 0);
    assert(invalid_status.at("non_runtime_enumeration_complete") == false);
    assert(invalid_status.at("non_runtime_total_ws_is_lower_bound") == true);
    assert(invalid_status.at("available_phys_valid") == false);
    assert(invalid_status.at("commit_metrics_valid") == false);
    assert(invalid_status.at("process_metrics_valid") == false);
    assert(refused.to_json().at("memory_snapshot_valid") == false);
    assert(refused.to_json().at("non_runtime_accounting_complete") == false);
}

// The VRAM sampler selection: query_vram_telemetry() must report a labelled,
// self-consistent DXGI reading on a machine with the adapter, and degrade to
// zeroed fields with a probe note (never invented numbers) without one. The
// DXGI query needs no GPU compute context.
void test_vram_telemetry_sampler_selection() {
    HardwareTelemetry telemetry;
    const VramTelemetry vram = telemetry.query_vram_telemetry();
    const auto j = vram.to_json();
    for (const char * key : {"dxgi_available", "adapter_description", "local_budget_bytes",
            "local_current_usage_bytes", "local_available_for_reservation_bytes",
            "nonlocal_budget_bytes", "nonlocal_current_usage_bytes", "probe_note"}) {
        assert(j.contains(key));
    }
    if (vram.dxgi_available) {
        assert(vram.probe_note == "dxgi_ok");
        assert(!vram.adapter_description.empty());
        assert(vram.local_budget_bytes > 0);
        // A process can never use more than its budget plus what the OS lets
        // it over-commit; the reservation figure is the budget remainder.
        assert(vram.local_current_usage_bytes <= vram.local_budget_bytes);
        assert(vram.local_available_for_reservation_bytes <= vram.local_budget_bytes);
        assert(vram.local_utilization_ratio >= 0.0 && vram.local_utilization_ratio <= 1.0);
    } else {
        // No adapter: the reading is explicitly unavailable, not fabricated.
        assert(!vram.probe_note.empty());
        assert(vram.local_budget_bytes == 0);
        assert(vram.local_current_usage_bytes == 0);
    }
}

void test_phase3_guard_ring_json_ssd_and_priority() {
    GuardConfig cfg;
    cfg.decision_ring_capacity = 64;
    DynamicRamGuard guard(cfg);

    MemorySnapshot snap;
    snap.available_phys_bytes        = 8ULL * GiB;
    snap.commit_limit_bytes          = 32ULL * GiB;
    snap.commit_total_bytes          = 8ULL * GiB;
    snap.process_working_set_bytes   = 3ULL * GiB;
    snap.non_runtime_total_ws_bytes  = 1500ULL * MiB;
    snap.valid                       = true;

    // Dynamic SSD I/O workspace calculation scales cleanly past any tiny fixed cap.
    SsdIoWorkspaceParams p_small{1ULL * MiB, 2, 2, 4096, 4096};
    SsdIoWorkspaceParams p_large{16ULL * MiB, 8, 8, 4096, 4096};
    const uint64_t ws_small = compute_ssd_io_workspace_bytes(p_small);
    const uint64_t ws_large = compute_ssd_io_workspace_bytes(p_large);
    assert(ws_large > ws_small);
    assert(ws_large > 128ULL * MiB); // Scales dynamically beyond tiny fixed caps.

    auto plan = guard.plan_ssd_io_workspace(p_large, snap, "ssd_part2_stream");
    assert(plan.total_workspace_bytes == ws_large);
    assert(plan.admission.admitted);

    // Phase 8 M3: the streamed tier's page-cache bound shares the same workspace.
    SsdIoWorkspaceParams p_paged = p_large;
    p_paged.page_cache_bytes = 64ULL * MiB;
    const uint64_t ws_paged = compute_ssd_io_workspace_bytes(p_paged);
    assert(ws_paged >= ws_large + 64ULL * MiB);
    const auto plan_paged = guard.plan_ssd_io_workspace(p_paged, snap, "moe_stream_page_cache");
    assert(plan_paged.page_cache_bytes == 64ULL * MiB);
    assert(plan_paged.total_workspace_bytes == ws_paged);

    // Push 80 decisions to test bounded ring buffer wrap-around at 64.
    for (int i = 0; i < 80; ++i) {
        AdmissionRequest r;
        r.operation       = "op_" + std::to_string(i);
        r.requested_bytes = 1ULL * MiB;
        guard.evaluate(r, snap);
    }
    auto ring = guard.recent_decisions();
    assert(ring.size() == 64);
    assert(ring.front().operation == "op_16");
    assert(ring.back().operation == "op_79");

    const nlohmann::json j_arr = guard.decisions_to_json();
    assert(j_arr.is_array());
    assert(j_arr.size() == 64);
    const auto & last = j_arr.back();
    assert(last.contains("timestamp_unix_ms"));
    assert(last.contains("operation"));
    assert(last.contains("requested_bytes"));
    assert(last.contains("available_bytes"));
    assert(last.contains("commit_total_bytes"));
    assert(last.contains("commit_limit_bytes"));
    assert(last.contains("resident_bytes"));
    assert(last.contains("effective_floor_bytes"));
    assert(last.contains("hysteresis_active"));
    assert(last.contains("admitted"));
    assert(last.contains("reason"));
    assert(last.contains("non_runtime_total_ws_bytes"));

    // Memory priority safety check: node/python protected, zero Job Object commit caps.
    assert(is_protected_tool_executable("node.exe"));
    assert(is_protected_tool_executable("python.exe"));
    assert(is_protected_tool_executable("C:\\Python312\\python3.exe"));
    assert(!is_protected_tool_executable("some_background_updater.exe"));

    auto prio = apply_memory_priority(true, {"node.exe", "python.exe", "nonexistent_bg_app_xyz.exe"});
    assert(!prio.job_commit_cap_enforced);
    assert(prio.protected_tool_names_skipped.size() == 2);
#if defined(_WIN32)
    assert(prio.runtime_priority_applied);
    const MemorySnapshot live_snap = query_system_memory_snapshot();
    assert(live_snap.valid);
    assert(live_snap.total_phys_bytes > 0);
#endif

    // HardwareTelemetry & GameModeCoordinator transitions.
    HardwareTelemetry hw;
    hw.set_dvfs_phase(PowerDvfsPhase::Prefill);
    assert(hw.current_power_hint().prefer_high_clock);
    hw.set_dvfs_phase(PowerDvfsPhase::Decode);
    assert(hw.current_power_hint().avoid_background_io);
    const VramTelemetry live_vram = hw.query_vram_telemetry();
    (void) live_vram.to_json();

    // 1222 - clock/load, power source and NVMe feedback: observed values must
    // be plausible and unobserved ones must be reported invalid, never made up.
    const CpuTelemetry cpu = hw.query_cpu_telemetry();
    assert(cpu.utilization_ratio >= 0.0 && cpu.utilization_ratio <= 1.0);
    assert(!cpu.clock_valid || (cpu.max_mhz > 0 && cpu.current_mhz < 20000));
    // 1222 - CPU thermal is firmware-reported: a plausible value or a reasoned
    // unavailable, never a made-up one. GPU clocks/power/thermal stay unmeasured.
    assert(!cpu.temperature_valid || (cpu.temperature_celsius > -40.0 && cpu.temperature_celsius < 150.0));
    assert(cpu.temperature_valid || !cpu.temperature_source.empty());
    for (const double core : cpu.per_core_utilization) assert(core >= 0.0 && core <= 1.0);
    // A second sample fills the per-core window (the first has no delta).
    const CpuTelemetry cpu_again = hw.query_cpu_telemetry();
    for (const double core : cpu_again.per_core_utilization) assert(core >= 0.0 && core <= 1.0);
    (void) cpu.to_json();

    // 1222 - the ACPI thermal-zone conversion is pure: tenths of Kelvin to
    // Celsius with implausible readings dropped, and a reasoned unavailable
    // path. Synthetic values only, no live hardware dependency.
    {
        double celsius = 0.0;
        uint32_t zones = 0;
        std::string reason;
        assert(summarize_thermal_zones({3000}, celsius, zones, reason));
        assert(std::fabs(celsius - 26.85) < 0.001 && zones == 1);
        assert(summarize_thermal_zones({2732, 3000, 2900}, celsius, zones, reason));
        assert(std::fabs(celsius - 26.85) < 0.001 && zones == 3); // the hottest zone wins
        assert(!summarize_thermal_zones({}, celsius, zones, reason));
        assert(!reason.empty());
        assert(!summarize_thermal_zones({0, -5, 0x7fffffff}, celsius, zones, reason));
        assert(!reason.empty());
        assert(std::fabs(core_busy_ratio(25, 75, 25) - 0.75) < 1e-9);
        assert(core_busy_ratio(0, 0, 0) == 0.0);
        assert(core_busy_ratio(50, 50, 0) == 0.0); // all idle
    }
    const PowerTelemetry power = hw.query_power_telemetry();
    assert(power.battery_percent >= -1 && power.battery_percent <= 100);
    assert(!power.guidance.empty());
    (void) power.to_json();
    for (const auto & drive : hw.query_nvme_telemetry()) {
        if (drive.temperature_valid) {
            assert(drive.temperature_celsius > -20.0 && drive.temperature_celsius < 120.0);
        }
        if (drive.throughput_valid) {
            assert(drive.queue_depth < 4096);
            assert(drive.read_latency_ms >= 0.0 && drive.write_latency_ms >= 0.0);
        }
        (void) drive.to_json();
    }

    GameModeConfig gm_cfg;
    gm_cfg.consecutive_pressure_samples = 2;
    gm_cfg.consecutive_recovery_samples = 2;
    GameModeCoordinator gm(gm_cfg);

    VramTelemetry sim_vram;
    sim_vram.local_budget_bytes        = 12ULL * GiB;
    sim_vram.local_current_usage_bytes = 11ULL * GiB; // 91.6% > 88%

    auto tr1 = gm.evaluate_game_mode(sim_vram, 6ULL * GiB, 5ULL * GiB);
    assert(tr1.new_state == GameModeState::ContendedWatch);
    auto tr2 = gm.evaluate_game_mode(sim_vram, 6ULL * GiB, 5ULL * GiB);
    assert(tr2.new_state == GameModeState::SnapshotAndUnload);
    assert(tr2.should_snapshot && tr2.should_unload);
    gm.mark_snapshot_complete();
    gm.mark_unload_complete();
    assert(gm.state() == GameModeState::UnloadedIdle);

    // Recovery below exit ratio (72%) and external pressure released for 2 consecutive samples -> WarmRestoring -> Normal.
    sim_vram.local_current_usage_bytes = 512ULL * MiB;
    auto tr3 = gm.evaluate_game_mode(sim_vram, 0, 512ULL * MiB);
    assert(tr3.new_state == GameModeState::UnloadedIdle);
    auto tr4 = gm.evaluate_game_mode(sim_vram, 0, 512ULL * MiB);
    assert(tr4.new_state == GameModeState::WarmRestoring);
    assert(tr4.should_warm_restore);
    gm.mark_warm_restore_complete();
    assert(gm.state() == GameModeState::Normal);

    // 1221 - the runtime phase round-trips durably and a tampered phase is
    // rejected without changing the coordinator.
    const auto gm_state = gm.state_to_json();
    GameModeCoordinator resumed_gm(gm_cfg);
    std::string gm_error;
    assert(resumed_gm.state_from_json(gm_state, gm_error));
    assert(resumed_gm.state() == GameModeState::Normal);
    auto bad_gm_state = gm_state;
    bad_gm_state["state"] = "NotAPhase";
    assert(!resumed_gm.state_from_json(bad_gm_state, gm_error));
    assert(resumed_gm.state() == GameModeState::Normal);
}

void test_sssd_and_bitset_differential() {
    SssdConfig cfg;
    cfg.min_match_len = 2;
    cfg.min_draft_len = 1;
    cfg.max_draft_len = 12;

    sssd_speculator sssd(cfg);
    // Repeated patterns across segments to exercise multi-match consensus & segment isolation.
    const std::vector<int32_t> prompt  = {10, 20, 30, 40, 50, 99, 10, 20, 30, 40, 50};
    const std::vector<int32_t> self    = {10, 20, 30, 40, 50, 60, 70};
    const std::vector<int32_t> archive = {5, 6, 7, 10, 20, 30, 88, 89};
    const uint32_t n_vocab = 256;
    sssd.build(prompt, self, archive, n_vocab);

    const auto hdr = sssd.serialize_sa_header_json();
    assert(hdr["format"] == "SSSD_SA1");
    assert(hdr["distinct_from_sam"] == true);
    assert(sssd.sa_size() == sssd.corpus_size());

    // Multi-match test: {10, 20, 30} appears 4 times; 3 of them continue with {40, 50},
    // while 1 archive occurrence continues with {88, 89}. Consensus must pick {40, 50...}.
    const std::vector<int32_t> q_multi = {10, 20, 30};
    auto det = sssd.draft_detailed(q_multi, 4, true);
    assert(det.matched_len == 3);
    assert(det.match_count == 4);
    assert(det.best_continuation_freq == 3);
    assert(!det.tokens.empty() && det.tokens[0] == 40 && det.tokens[1] == 50);

    // Hardware-scaled draft length checks.
    assert(sssd.compute_draft_len(0.05, 1.0, 512) == 0); // Below viability
    const uint32_t len_fast = sssd.compute_draft_len(0.95, 1.0, 1024);
    const uint32_t len_slow = sssd.compute_draft_len(0.95, 40.0, 32768);
    assert(len_fast > len_slow);
    assert(len_fast <= cfg.max_draft_len);

    // Differential test: prefiltered vs unfiltered full SA walk must be bit-identical
    // across matching, non-matching, boundary, and out-of-vocab queries.
    const std::vector<std::vector<int32_t>> queries = {
        {10, 20, 30},
        {20, 30, 40, 50},
        {5, 6, 7},
        {99, 10, 20},
        {200, 201, 202},       // Valid vocab IDs absent from corpus -> prefilter skips
        {-1, 10, 20, 30},      // Leading invalid negative token, valid suffix -> must still match {10,20,30}!
        {10, 20, 999999},      // Trailing OOV token -> prefilter skips, unfiltered also empty
        {50, 10, 20},          // Cross-segment boundary {50 | 10, 20} must NOT match across sentinel
        {30},                  // Below min_match_len=2
        {},
    };

    for (const auto & q : queries) {
        const auto with_pf = sssd.draft_detailed(q, 6, true);
        const auto no_pf   = sssd.draft_detailed(q, 6, false);
        assert(with_pf.tokens == no_pf.tokens);
        assert(with_pf.matched_len == no_pf.matched_len);
        assert(with_pf.match_count == no_pf.match_count);
        assert(with_pf.best_continuation_freq == no_pf.best_continuation_freq);
        assert(with_pf.source_kind == no_pf.source_kind);
    }

    // Direct token_bitset_prefilter boundary checks.
    token_bitset_prefilter bf;
    bf.build({0, 63, 64, 255, -5, 256}, 256);
    assert(bf.is_valid_token(0) && bf.is_valid_token(255));
    assert(!bf.is_valid_token(-5) && !bf.is_valid_token(256));
    assert(bf.may_contain(0) && bf.may_contain(63) && bf.may_contain(64) && bf.may_contain(255));
    assert(!bf.may_contain(1) && !bf.may_contain(-5) && !bf.may_contain(256));
}

void test_goose_knapspec_nanospec_spork_fly_entropy() {
    // 1) Anisotropic Speculation Tree (Goose)
    anisotropic_tree_planner goose;
    TreePlannerConfig tcfg;
    tcfg.max_tree_nodes           = 24;
    tcfg.max_depth                = 10;
    tcfg.verify_cost_per_token_ms = 2.0;
    tcfg.base_step_ms             = 10.0; // cost_ratio = 0.20
    tcfg.min_accept_crossover     = 0.25;

    std::vector<DraftCandidate> cands = {
        {DraftSource::ExactRetrieval, {1, 2, 3, 4, 5, 6}, {0.99, 0.99, 0.99, 0.99, 0.99, 0.99}, 0.95},
        {DraftSource::NeuralNgram,    {1, 2, 9, 10, 11},   {0.50, 0.50, 0.40, 0.40, 0.40},       0.40},
    };
    auto tree = goose.build_tree(cands, tcfg);
    assert(tree.speculation_enabled);
    assert(!tree.nodes.empty());
    // Shared prefix (1, 2) must be deduplicated, and ExactRetrieval gets deeper branch.
    uint32_t max_exact_depth = 0;
    for (const auto & n : tree.nodes) {
        if (n.source == DraftSource::ExactRetrieval && n.depth > max_exact_depth) {
            max_exact_depth = n.depth;
        }
    }
    assert(max_exact_depth >= 5);

    // Disable speculation when acceptance < cost crossover.
    std::vector<DraftCandidate> poor_cands = {
        {DraftSource::NeuralNgram, {11, 12, 13}, {0.15, 0.15, 0.15}, 0.10},
    };
    auto disabled_tree = goose.build_tree(poor_cands, tcfg);
    assert(!disabled_tree.speculation_enabled);
    assert(disabled_tree.nodes.empty());
    assert(disabled_tree.disable_reason == "acceptance_below_cost_crossover");

    // 2) KnapSpec DP layer selector
    knapspec_layer_selector knap;
    std::vector<LayerSpecProfile> layers = {
        {0, 0.5, 0.5, 10.0, true},   // 1.0 ms must_keep
        {1, 1.0, 1.0, 2.0,  false},  // 2.0 ms, imp 2
        {2, 0.5, 0.5, 5.0,  false},  // 1.0 ms, imp 5
        {3, 1.5, 1.5, 6.0,  false},  // 3.0 ms, imp 6
        {4, 1.0, 1.0, 8.0,  false},  // 2.0 ms, imp 8
    };
    // Budget 4.0 ms total -> 1.0 ms used by layer 0, 3.0 ms left -> optimal is layers 2 (1ms, 5) + 4 (2ms, 8) = 13 imp!
    auto ks = knap.select(layers, 4.0);
    assert(ks.within_budget);
    assert(ks.keep_mask[0] && ks.keep_mask[2] && ks.keep_mask[4]);
    assert(!ks.keep_mask[1] && !ks.keep_mask[3]);
    assert(std::fabs(ks.total_importance - 23.0) < 1e-6);

    // 3) NanoSpec bounded vocab <= 3000
    std::vector<int32_t> recent = {42, 43, 44, -1, 99999};
    std::vector<float> dense_logits(10000, 0.0f);
    for (size_t i = 0; i < dense_logits.size(); ++i) {
        dense_logits[i] = static_cast<float>(i) * 0.001f;
    }
    NanoSpecConfig ncfg;
    ncfg.max_vocab     = 5000; // Caller asks >3000; builder must hard-cap at 3000.
    ncfg.n_vocab       = 10000;
    ncfg.top_logit_cap = 5000;
    auto active = nanospec_vocab_builder::build_active_vocab_from_dense(recent, dense_logits, {0, 1}, ncfg);
    assert(active.size() <= kMaxNanoSpecVocab);
    assert(active.size() == 3000);
    for (int32_t id : active) {
        assert(id >= 0 && id < 10000);
    }

    // 4) SPORK tool prefill tracker
    spork_tool_prefill_tracker spork;
    spork.register_speculation("call_1", "read_file", "{\"path\":\"a.txt\"}", "{\"ok\":true}", {101, 102, 103}, 77ULL);
    spork.register_speculation("call_2", "read_file", "{\"path\":\"b.txt\"}", "{\"ok\":true}", {201, 202}, 88ULL);

    auto c1 = spork.try_commit("call_1", "{\"path\":\"a.txt\"}", "{\"ok\":true}");
    assert(c1.committed);
    assert(c1.kv_state_id == 77ULL);
    assert((c1.prefilled_tokens == std::vector<int32_t>{101, 102, 103}));
    assert(!spork.contains("call_1"));

    // Mismatch on ack discards entry.
    auto c2 = spork.try_commit("call_2", "{\"path\":\"b.txt\"}", "{\"ok\":false}");
    assert(!c2.committed);
    assert(c2.reason == "ack_mismatch_discarded");
    assert(!spork.contains("call_2"));

    // 5) FLy loose_accept_filter strictly OFF by default
    loose_accept_filter default_fly;
    assert(!default_fly.is_enabled());
    assert(!default_fly.evaluate(10, 20, 0.40, 0.45, 0.42).accepted);
    assert(default_fly.evaluate(20, 20, 0.45, 0.45, 0.42).accepted);

    LooseAcceptConfig fly_on{true, 0.85, 0.05, 0.10};
    loose_accept_filter optin_fly(fly_on);
    assert(optin_fly.evaluate(10, 20, 0.40, 0.45, 0.42).accepted);

    // 6) Entropy uncertainty probe
    std::vector<float> flat_logits(16, 1.0f); // High entropy (~2.77 nats)
    auto ep_num = entropy_uncertainty_probe::evaluate(flat_logits, ProbeTokenCategory::Numeric);
    assert(ep_num.trigger_rollback && ep_num.trigger_archive_search);

    std::vector<float> sharp_logits = {12.0f, 0.0f, 0.0f, 0.0f};
    auto ep_sharp = entropy_uncertainty_probe::evaluate(sharp_logits, ProbeTokenCategory::FilePath);
    assert(!ep_sharp.trigger_rollback && !ep_sharp.trigger_archive_search);
}

void test_storage_and_reliability_components() {
    // 1) RadixPrefixIndex: cross-chat lookup, scoping, refcounted eviction,
    //    branch-record persistence and the LRU bound.
    RadixPrefixIndex radix;
    std::vector<int32_t> b1;
    std::vector<int32_t> b2;
    for (int32_t i = 0; i < 40; ++i) {
        b1.push_back(i + 100);
        b2.push_back(i < 35 ? (i + 100) : (i + 500));
    }
    radix.register_branch("chatA", "main", b1, 16);
    radix.register_branch("chatB", "alt", b2, 16);
    assert(radix.branch_count() == 2);

    std::vector<int32_t> probe = b2;
    probe.push_back(999);
    auto lcp_res = radix.longest_shared_prefix(probe, 16);
    assert(lcp_res.matched_tokens == 40);
    assert(lcp_res.matched_chunks == 2);
    assert(lcp_res.delta_suffix == std::vector<int32_t>{999});
    // The deepest matched chunk belongs to chatB, so a lookup issued from a
    // fresh chat resolves to it - the cross-chat/branch hit.
    assert(lcp_res.matched_chat_id == "chatB");
    assert(lcp_res.matched_branch_id == "alt");

    // Scope separates snapshots: another scope never matches.
    radix.register_branch("chatC", "main", b2, 16, "scope-A");
    assert(radix.longest_shared_prefix(probe, 16, "scope-B").matched_tokens == 0);
    assert(radix.longest_shared_prefix(probe, 16, "scope-A").matched_tokens == 40);
    assert(radix.evict_branch("chatC", "main"));

    // Eviction is refcounted: shared nodes survive, chatA-only nodes are pruned.
    const size_t nodes_before = radix.node_count();
    assert(radix.evict_branch("chatA", "main"));
    assert(radix.branch_count() == 1);
    assert(radix.node_count() < nodes_before);
    assert(radix.longest_shared_prefix(probe, 16).matched_tokens == 40);

    // Persistence round trip keeps branch records and rebuilds the tree.
    std::string persist_error;
    const std::string radix_payload = radix.serialize(&persist_error);
    assert(persist_error.empty());
    RadixPrefixIndex radix_restored;
    assert(radix_restored.deserialize(radix_payload, &persist_error));
    assert(radix_restored.branch_count() == radix.branch_count());
    const auto restored_lcp = radix_restored.longest_shared_prefix(probe, 16);
    assert(restored_lcp.matched_tokens == 40);
    assert(restored_lcp.matched_chat_id == "chatB");
    // A tampered record set is rejected by the checksum, never truncated.
    auto radix_tampered = nlohmann::json::parse(radix_payload);
    radix_tampered.at("branches").at(0).at("tokens").at(0) = 123456;
    RadixPrefixIndex rejected;
    assert(!rejected.deserialize(radix_tampered.dump(), &persist_error));
    assert(!persist_error.empty());

    // LRU cap bounds branches and nodes.
    RadixPrefixIndex bounded;
    for (int i = 0; i < 5; ++i) {
        bounded.register_branch("chat" + std::to_string(i), "main", probe, 16);
    }
    assert(bounded.branch_count() == 5);
    bounded.evict_lru(2, RadixPrefixIndex::default_max_nodes);
    assert(bounded.branch_count() == 2);
    bounded.evict_lru(100, 1);
    assert(bounded.branch_count() == 0);
    assert(bounded.node_count() == 1);

    // 2) ColdTierCompressor round-trip & tamper detection
    std::vector<uint8_t> payload(4096);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFFU);
    }
    std::vector<uint8_t> blob;
    ColdTierStats stats;
    assert(ColdTierCompressor::compress(payload, blob, &stats));
    assert(stats.uncompressed_bytes == payload.size());
    assert(blob.size() < payload.size());

    std::vector<uint8_t> restored;
    std::string err;
    assert(ColdTierCompressor::decompress(blob, restored, err));
    assert(restored == payload);

    // Tamper payload byte -> must fail SHA-256 verification.
    auto tampered = blob;
    tampered.back() ^= 0x55U;
    assert(!ColdTierCompressor::decompress(tampered, restored, err));
    assert(!err.empty());

    // 3) ReFSBlockCloneHelper capability probe (non-crashing on NTFS/ReFS)
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto caps    = ReFSBlockCloneHelper::probe_path(tmp_dir.string());
#if defined(_WIN32)
    assert(caps.probed);
    assert(!caps.filesystem_name.empty());
#endif

    // 4) LogitFingerprintVerifier
    std::vector<float> logits_a = {0.1f, 4.5f, 2.2f, -1.0f, 3.8f};
    std::vector<float> logits_b = {0.1f, 4.501f, 2.199f, -1.0f, 3.802f};
    std::vector<float> logits_bad = {0.1f, 4.0f, 2.2f, -1.0f, 3.8f};
    auto fp_a   = LogitFingerprintVerifier::compute_fingerprint(128, logits_a, 4, 1e-3f);
    auto fp_a2  = LogitFingerprintVerifier::compute_fingerprint(128, logits_a, 4, 1e-3f);
    auto fp_b   = LogitFingerprintVerifier::compute_fingerprint(128, logits_b, 4, 1e-3f);
    auto fp_bad = LogitFingerprintVerifier::compute_fingerprint(128, logits_bad, 4, 1e-3f);

    auto p_exact = LogitFingerprintVerifier::verify_parity(fp_a, fp_a2, 1e-2f);
    assert(p_exact.passed && p_exact.exact_hash_match);
    auto p_tol = LogitFingerprintVerifier::verify_parity(fp_a, fp_b, 1e-2f);
    assert(p_tol.passed && p_tol.max_abs_diff <= 0.003f);
    auto p_fail = LogitFingerprintVerifier::verify_parity(fp_a, fp_bad, 1e-2f);
    assert(!p_fail.passed);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    assert(LogitFingerprintVerifier::compute_fingerprint(128, {1.0f, nan}, 1).sha256_hex.empty());
    assert(LogitFingerprintVerifier::compute_fingerprint(128, {1e30f}, 1).sha256_hex.empty());
    assert(LogitFingerprintVerifier::compute_fingerprint_topk(128, {{0, 1.0f}, {0, 2.0f}}, 2).sha256_hex.empty());
    assert(!LogitFingerprintVerifier::verify_parity(fp_a, fp_a2, nan).passed);
    auto invalid_fp = fp_a2;
    invalid_fp.top_entries[0].logit = nan;
    assert(!LogitFingerprintVerifier::verify_parity(fp_a, invalid_fp).passed);
    invalid_fp = fp_a2;
    invalid_fp.top_entries[0] = invalid_fp.top_entries[1];
    assert(!LogitFingerprintVerifier::verify_parity(invalid_fp, fp_a).passed);
    assert(!LogitFingerprintVerifier::verify_parity(fp_a, invalid_fp).passed);

    // 5) BitRotScrubber
    std::vector<uint8_t> slice = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::string slice_sha = hash_sha256_hex(slice.data(), slice.size());
    assert(BitRotScrubber::scrub_memory_slice(slice.data(), slice.size(), slice_sha).passed);
    slice[3] ^= 0x01U;
    assert(!BitRotScrubber::scrub_memory_slice(slice.data(), slice.size(), slice_sha).passed);

    std::vector<uint8_t> disk_img(1024);
    for (size_t i = 0; i < disk_img.size(); ++i) {
        disk_img[i] = static_cast<uint8_t>(i & 0xFFU);
    }
    std::vector<ChunkExpectation> manifest = {
        {0, 0,   512, hash_sha256_hex(disk_img.data(), 512)},
        {1, 512, 512, hash_sha256_hex(disk_img.data() + 512, 512)},
    };
    auto reader = [&](uint64_t off, uint64_t len, std::vector<uint8_t> & out, std::string &) -> bool {
        if (off + len > disk_img.size()) {
            return false;
        }
        out.assign(disk_img.begin() + static_cast<ptrdiff_t>(off),
                   disk_img.begin() + static_cast<ptrdiff_t>(off + len));
        return true;
    };
    assert(BitRotScrubber::verify_manifest_chunks(manifest, reader).passed);
    disk_img[700] ^= 0xFFU;
    auto scrub_bad = BitRotScrubber::verify_manifest_chunks(manifest, reader);
    assert(!scrub_bad.passed);
    assert(scrub_bad.corrupted_chunk_indices == std::vector<uint64_t>{1});

    // 6) AdvisoryPlanner (non-mutating hardware-fingerprint-keyed recommendation)
    AdvisoryInput adv_in;
    adv_in.hardware_fingerprint = "rdna2-rx6700xt-16gb-nvme";
    adv_in.total_ram_bytes      = 16ULL * GiB;
    adv_in.avail_ram_bytes      = 10ULL * GiB;
    adv_in.vram_budget_bytes    = 10ULL * GiB;
    adv_in.cpu_threads          = 12;
    adv_in.ssd_seq_read_mbps    = 3500.0;
    adv_in.model_size_bytes     = 5ULL * GiB;
    adv_in.target_ctx_tokens    = 32768;
    const auto rec = AdvisoryPlanner::recommend(adv_in);
    const auto rec_json = rec.to_json();
    assert(rec_json["hardware_fingerprint"] == "rdna2-rx6700xt-16gb-nvme");
    assert(rec_json["non_mutating"] == true);
    assert(rec_json["recommended_draft_len"].get<uint32_t>() > 0);
}

void test_tier3_speculative_extensions() {
    const auto ff = GrammarFastForward::compute("{\"name\":\"read_f", "read_file", "");
    assert(ff.can_advance && ff.literal_suffix == "ile\",\"arguments\":{");

    JacobiLookaheadBuffer jbuf(64, 4);
    jbuf.observe_trajectory({10, 20, 30, 40, 50, 60});
    const auto matched = jbuf.match_draft({10, 20, 30}, 4);
    assert((matched == std::vector<int32_t>{40, 50, 60}));

    const auto es = EsampTopHSelector::select({0.1f, 5.0f, 4.9f, -2.0f}, 0.7f, 1.6, 4);
    assert(!es.kept_token_ids.empty() && es.kept_token_ids[0] == 1);

    const auto tb_low = ThinkingBudgetDial::resolve("low", -1, 4096);
    assert(tb_low.budget_tokens == 512 && tb_low.allow_thinking);
    const auto tb_none = ThinkingBudgetDial::resolve("none", -1, 4096);
    assert(tb_none.budget_tokens == 0 && !tb_none.allow_thinking);

    DecisionMemoCache memo(16);
    memo.store({"sha-abc", "call_tool", {7, 8, 9}, 0.94});
    DecisionMemoEntry out;
    assert(memo.lookup("sha-abc", out) && out.verified_tokens.size() == 3 && out.decision_label == "call_tool");

    const auto bon = BestOfNSelector::select({
        {0, "bad candidate", -0.1, false, 1},
        {1, "verified lower logprob", -0.8, true, 0},
        {2, "verified higher logprob", -0.3, true, 0},
    });
    assert(bon.selected_slot == 2);
}

} // namespace

int main() {
    test_phase3_guard_budget_and_dedup();
    test_phase3_guard_commit_and_hysteresis();
    test_phase3_guard_rejects_invalid_telemetry_without_poisoning_hysteresis();
    test_phase3_guard_ring_json_ssd_and_priority();
    test_vram_telemetry_sampler_selection();
    test_sssd_and_bitset_differential();
    test_goose_knapspec_nanospec_spork_fly_entropy();
    test_storage_and_reliability_components();
    test_tier3_speculative_extensions();
    std::printf("test-phase3-phase6-ext: all assertions passed\n");
    return 0;
}
