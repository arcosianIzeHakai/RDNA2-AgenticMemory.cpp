#pragma once

#include "nlohmann/json.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace server_os_ipc {

// -----------------------------------------------------------------------------
// CapabilityBroker: workspace allowlist, action class, PID, and rate limits
// -----------------------------------------------------------------------------

enum class ActionClass {
    ReadOnly,
    WorkspaceWrite,
    MemoryWrite,
    ProcessExec,
    NetworkLocal,
    Destructive,
    HidInput,
    ScreenCapture,
    AudioCapture,
    ExtensionLoad,
};

struct BrokerPolicy {
    std::vector<std::string> workspace_roots;
    std::vector<std::string> allowed_command_prefixes;
    std::set<ActionClass> allowed_actions = {
        ActionClass::ReadOnly,
        ActionClass::WorkspaceWrite,
        ActionClass::MemoryWrite,
        ActionClass::ProcessExec,
        ActionClass::NetworkLocal,
        ActionClass::HidInput,
        ActionClass::ScreenCapture,
        ActionClass::AudioCapture,
        ActionClass::ExtensionLoad,
    };
    uint32_t allowed_pid            = 0;   // 0 = current process PID
    uint32_t max_actions_per_minute = 240;
    bool     allow_destructive      = false;
};

struct CapabilityDecision {
    bool        allowed = false;
    std::string reason;
};

class CapabilityBroker {
public:
    explicit CapabilityBroker(BrokerPolicy policy = {});

    void set_policy(BrokerPolicy policy);
    BrokerPolicy policy() const;

    CapabilityDecision authorize(
        ActionClass action,
        const std::string & target_path_or_uri = "",
        uint32_t caller_pid = 0);

    CapabilityDecision authorize_command(
        const std::string & working_dir,
        const std::string & command,
        uint32_t caller_pid = 0);

    static bool is_loopback_uri(const std::string & uri);

private:
    bool is_within_workspace_locked(const std::string & path) const;

    mutable std::mutex mu_;
    BrokerPolicy policy_;
    std::deque<std::chrono::steady_clock::time_point> rate_window_;
};

// -----------------------------------------------------------------------------
// ConfinedProcess: restricted-token and job-object confinement for code execution
// -----------------------------------------------------------------------------

// Bounds for one confined child. Memory, process count and lifetime are
// enforced by a job object; the token drops privileges, marks admin groups
// deny-only and runs at low integrity; the environment is rebuilt instead of
// inherited, and the child has no window station access beyond a hidden
// window (CREATE_NO_WINDOW, job UI restrictions).
struct ConfinementLimits {
    uint64_t memory_limit_bytes   = 512ull * 1024 * 1024;
    uint32_t active_process_limit = 1;      // grandchildren cannot be created
    uint32_t timeout_ms           = 10000;
    size_t   max_output_bytes     = 64 * 1024;
    bool     ui_restricted        = true;   // no visible console or desktop
    // Runs the child at low integrity, which additionally denies writes to
    // the ordinary (medium-integrity) workspace. Off by default because a
    // workspace code execution is expected to produce files; read-only
    // analysis can turn it on.
    bool     low_integrity        = false;
};

struct ConfinedProcessResult {
    bool        ok = false;
    bool        launched = false;
    bool        timed_out = false;
    int         exit_code = -1;
    std::string stdout_text;
    std::string stderr_text;
    std::string error;
    bool        token_restricted = false;
    bool        job_assigned = false;
    double      elapsed_ms = 0.0;
};

// Runs argv as a confined child. The CapabilityBroker must authorize
// ProcessExec for the working directory first; a refusal returns the reason
// and starts nothing. On platforms without the confinement primitives the call
// refuses instead of running unconfined.
//
// Honest limit: the token and job confine privileges, integrity, memory, child
// processes and UI, but they do not remove the ability to open network sockets
// (Windows has no per-token network capability outside AppContainer). Network
// use is governed by the broker's NetworkLocal policy, not by this launcher.
class ConfinedProcess {
public:
    explicit ConfinedProcess(CapabilityBroker & broker);

    ConfinedProcessResult run(
        const std::vector<std::string> & argv,
        const std::string & working_dir,
        const std::string & stdin_data = "",
        const ConfinementLimits & limits = {});

private:
    CapabilityBroker & broker_;
};

// -----------------------------------------------------------------------------
// ConPtySessionManager: persistent stateful Windows ConPTY shell sessions
// -----------------------------------------------------------------------------

struct ConPtyExecResult {
    bool        ok         = false;
    bool        timed_out  = false;
    std::string output;
    std::string error;
    double      elapsed_ms = 0.0;
};

struct ConPtySessionSummary {
    std::string session_id;
    std::string working_dir;
    bool        is_powershell = false;
    int64_t     created_at_ms = 0;
    size_t      exec_count    = 0;
    bool        alive         = false;
};

class ConPtySessionManager {
public:
    static constexpr size_t kMaxSessions = 16;

    ConPtySessionManager() = default;
    ~ConPtySessionManager();

    ConPtySessionManager(const ConPtySessionManager &) = delete;
    ConPtySessionManager & operator=(const ConPtySessionManager &) = delete;

    std::string create_session(
        const std::string & shell = "cmd.exe",
        const std::string & working_dir = "",
        int16_t cols = 120,
        int16_t rows = 36,
        std::string * err_out = nullptr);

    ConPtyExecResult exec_command(
        const std::string & session_id,
        const std::string & command,
        const std::string & done_marker = "",
        uint32_t timeout_ms = 10000);

    bool resize(const std::string & session_id, int16_t cols, int16_t rows);
    bool close_session(const std::string & session_id);
    void close_all();

    bool has_session(const std::string & session_id) const;
    std::vector<ConPtySessionSummary> list_sessions() const;

private:
    struct SessionImpl;
    mutable std::mutex mu_;
    std::map<std::string, std::shared_ptr<SessionImpl>> sessions_;
    std::atomic<uint64_t> next_id_{1};
};

// -----------------------------------------------------------------------------
// SharedMemoryIpc: zero-copy named shared-memory IPC + Fletcher-16 checksum
// -----------------------------------------------------------------------------

#pragma pack(push, 1)
struct IpcWireHeader {
    uint32_t magic;       // 0x52444E32 ('R','D','N','2')
    uint16_t opcode;
    uint16_t flags;
    uint32_t payload_len;
};
#pragma pack(pop)

static_assert(sizeof(IpcWireHeader) == 12, "IpcWireHeader must be exactly 12 bytes");

struct IpcResponse {
    bool        ok        = false;
    bool        timed_out = false;
    bool        crc_ok    = false;
    uint16_t    opcode    = 0;
    uint16_t    flags     = 0;
    std::vector<uint8_t> payload;
    std::string error;
    double      latency_us = 0.0;
};

class SharedMemoryIpc {
public:
    static constexpr uint32_t kMagic             = 0x52444E32u;
    static constexpr size_t   kReqPayloadOffset  = 12;
    static constexpr size_t   kControlOffset     = 1008; // 16 bytes (req_seq, ack_seq, resp_opcode, resp_len)
    static constexpr size_t   kRespPayloadOffset = 1024;

    static constexpr uint16_t kFlagReady = 0x0001u;
    static constexpr uint16_t kFlagAck   = 0x0002u;
    static constexpr uint16_t kFlagError = 0x0004u;

    using RequestHandler = std::function<bool(
        uint16_t opcode,
        const std::vector<uint8_t> & req_payload,
        std::vector<uint8_t> & resp_payload)>;

    SharedMemoryIpc() = default;
    ~SharedMemoryIpc();

    SharedMemoryIpc(const SharedMemoryIpc &) = delete;
    SharedMemoryIpc & operator=(const SharedMemoryIpc &) = delete;

    bool create_or_open(const std::string & tag, size_t region_bytes = 65536, std::string * err_out = nullptr);
    void close();
    bool is_open() const;

    bool start_worker(RequestHandler handler);
    void stop_worker();

    IpcResponse dispatch(
        uint16_t opcode,
        const std::vector<uint8_t> & payload,
        uint32_t timeout_ms = 1000);

    // Direct raw view accessor for tamper/checksum unit tests
    uint8_t * raw_view() { return view_; }
    const uint8_t * raw_view() const { return view_; }
    size_t region_size() const { return region_bytes_; }

    static uint16_t fletcher16(const uint8_t * data, size_t len);

private:
    void worker_loop();

    std::string tag_;
    size_t      region_bytes_ = 0;
    uint8_t *   view_         = nullptr;
#if defined(_WIN32)
    void * map_handle_ = nullptr; // HANDLE
    void * req_event_  = nullptr; // HANDLE
    void * ack_event_  = nullptr; // HANDLE
#endif
    RequestHandler handler_;
    std::atomic<bool> worker_running_{false};
    std::thread worker_thread_;
    std::mutex dispatch_mu_;
};

// -----------------------------------------------------------------------------
// WasmSandbox: self-contained C++17 WASM binary parser + bounded stack VM
// -----------------------------------------------------------------------------

struct WasmLimits {
    uint64_t fuel_limit       = 100000;
    uint32_t max_memory_pages = 16;      // 16 * 64 KiB = 1 MiB
    uint32_t max_call_depth   = 128;
    size_t   max_stdout_bytes = 65536;
};

struct WasmVal {
    enum class Kind { I32, I64 } kind = Kind::I32;
    int64_t v = 0;

    static WasmVal i32(int32_t x) { return {Kind::I32, static_cast<int64_t>(x)}; }
    static WasmVal i64(int64_t x) { return {Kind::I64, x}; }
};

struct WasmExecResult {
    bool        ok           = false;
    bool        trapped      = false;
    std::string trap_reason;
    int32_t     exit_code    = 0;
    uint64_t    fuel_used    = 0;
    std::string stdout_text;
    std::string stderr_text;
    std::vector<WasmVal> results;
};

class WasmSandbox {
public:
    explicit WasmSandbox(WasmLimits limits = {});
    ~WasmSandbox();

    bool load_module(const std::vector<uint8_t> & wasm_bytes, std::string * err_out = nullptr);
    bool is_loaded() const;

    WasmExecResult call_export(
        const std::string & export_name,
        const std::vector<WasmVal> & args = {});

    // Read linear memory safely (returns false if out of bounds)
    bool read_memory(uint32_t addr, size_t len, std::vector<uint8_t> & out) const;
    size_t memory_size_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    WasmLimits limits_;
};

// -----------------------------------------------------------------------------
// MmapFilePager: zero-copy read-only CreateFileMappingW + MapViewOfFile reader
// -----------------------------------------------------------------------------

struct MmapSlice {
    bool                 ok          = false;
    uint64_t             file_offset = 0;
    uint64_t             file_size   = 0;
    std::vector<uint8_t> data;
    std::string          sha256_hex;
    std::string          error;
};

class MmapFilePager {
public:
    MmapFilePager() = default;
    ~MmapFilePager();

    MmapFilePager(const MmapFilePager &) = delete;
    MmapFilePager & operator=(const MmapFilePager &) = delete;

    bool open(const std::string & path, std::string * err_out = nullptr);
    void close();
    bool is_open() const;
    uint64_t file_size() const { return file_size_; }

    MmapSlice read_slice(uint64_t offset, size_t length) const;

private:
    uint64_t file_size_ = 0;
    uint32_t alloc_granularity_ = 65536;
#if defined(_WIN32)
    void * file_handle_ = nullptr; // HANDLE
    void * map_handle_  = nullptr; // HANDLE
#endif
};

// -----------------------------------------------------------------------------
// PhysicalController: DXGI/D3D11 Capture, PNG(miniz), SendInput, UIA, Edge CDP, Audio
// -----------------------------------------------------------------------------

enum class MouseButton { Left, Right, Middle };

// Explicit window target for computer-use observations (Lane D): a caller
// may name one top-level window by title substring (case-insensitive),
// owning pid, or native HWND (decimal string). An empty selector means the
// historical focused/desktop behavior. A set selector NEVER silently falls
// back to another window: resolution failure is an explicit
// "window_target_not_found" error naming the request.
struct WindowSelector {
    std::string title;   // case-insensitive substring of the window title
    int         pid = 0; // owning process id; 0 = any
    std::string hwnd;    // native HWND as a decimal string; empty = any

    bool has_any() const { return !title.empty() || pid != 0 || !hwnd.empty(); }
};

// Pure matcher shared by the live resolution and its unit test. A field set
// in the selector must match; unset fields match anything.
bool uia_window_selector_matches(const WindowSelector & selector, const std::string & name,
                                 int pid, const std::string & hwnd);

// Human-readable selector echo for errors/results, e.g.
// "window_title~notepad window_pid=1234 window_hwnd=5678" (set fields only).
std::string window_selector_describe(const WindowSelector & selector);

// Lane D - frame identity header: source identity + geometry + pixel format
// framed before the pixel hash, so identical bytes from a different source
// or at different dimensions can never collide (9.3 + window scoping).
std::string frame_identity_header(const std::string & source_id, uint32_t width,
                                  uint32_t height, const std::string & pixel_format);

struct ScreenFrame {
    bool                 ok          = false;
    uint32_t             width       = 0;
    uint32_t             height      = 0;
    std::vector<uint8_t> rgb;        // tightly packed RGB24, ready for mtmd
    bool                 used_gdi_fallback = false;
    std::string          backend;
    std::string          error;
    // Lane D - window-scoped capture provenance + truthful capture counter
    // snapshot (frames_captured after this capture; unchanged re-reports of
    // a retained desktop frame also count in the historical stats, see
    // `unchanged`).
    uint64_t             captures_total = 0;
    std::string          window_title;
    std::string          window_hwnd;
    int                  window_pid = 0;
    // 9.2 - observation provenance: which source produced this frame, its
    // epoch (increments on loss/recovery), a monotonic observation sequence,
    // and whether this is the retained frame re-reported after a capture
    // timeout on a known-healthy source (never a fresh capture claim).
    std::string          source_id = "display:0";
    std::string          pixel_format = "rgb24";
    uint64_t             source_epoch = 0;
    uint64_t             observation_seq = 0;
    bool                 unchanged = false;
    int64_t              captured_unix_ms = 0;
};

struct CaptureStats {
    uint64_t frames_captured = 0;
    double   last_capture_us = 0.0;
    double   avg_fps         = 0.0;
};

struct HidActionResult {
    bool        ok         = false;
    bool        dry_run    = false;
    uint32_t    events_planned_or_sent = 0;
    std::string error;
};

struct UiaTreeResult {
    bool           ok         = false;
    size_t         node_count = 0; // nodes returned in `tree` (this page)
    nlohmann::json tree;
    std::string    context;   // "<app process name>|<top-level window name>"
    std::string    error;
    // Lane D - pagination/truncation honesty: the walk never silently cuts.
    // `total_nodes` counts every node visited (including skipped pages);
    // when the walk hit its hard cap, `truncated` is true and total_nodes
    // is a lower bound. `next_offset` continues a paged read.
    bool           truncated = false;
    size_t         returned_nodes = 0;
    size_t         total_nodes = 0;
    size_t         next_offset = 0;
    // Lane D - actual observed window identity (focused or targeted).
    std::string    window_title;
    std::string    window_hwnd;
    int            window_pid = 0;
};

// 1180 - Windows UI Automation as a computer-use observation. The raw control
// view tree is projected into a compact indented outline (role, accessible
// name, automation id and bounds for interactive controls) so it fits a model
// prompt; callers fall back to a screenshot when UIA has no tree.
std::string uia_control_type_name(int control_type);
std::string uia_tree_to_compact_text(const nlohmann::json & tree, size_t max_chars = 4096);

// 1180 - UIA element lookup and pattern actions. A query matches on the
// accessible name (exact or substring), the automation id and/or the control
// type id; an all-empty query matches the first element of the walk (the
// desktop root). The walk is bounded exactly like capture_uia_tree.
struct UiaElementQuery {
    std::string name;            // accessible name; empty = any
    bool        name_exact = false;
    std::string automation_id;   // empty = any
    int         control_type = 0; // UIA control type id; 0 = any
    int         max_depth = 6;
    int         max_nodes = 256;
    // Lane D - optional window scope: the walk root becomes the named
    // top-level window instead of the desktop root.
    WindowSelector window;
};

struct UiaElementInfo {
    std::string name;
    std::string automation_id;
    int         control_type = 0;
    bool        enabled = true;
    bool        offscreen = false;
};

// Pure matcher shared by the live lookup and its unit test.
bool uia_element_matches(const UiaElementQuery & query, const UiaElementInfo & info);

struct UiaElementResult {
    bool           ok    = false; // the UIA tree was queried (desktop available)
    bool           found = false;
    size_t         nodes_visited = 0; // elements inspected by the bounded walk
    nlohmann::json element;       // name, automation_id, control type, bounds, enabled/offscreen, pattern support
    std::string    error;
    // Lane D - window scope identity actually walked (empty when unscoped).
    std::string    window_title;
    std::string    window_hwnd;
    int            window_pid = 0;
};

// 126 - glance: the cheapest sufficient observation for computer use.
// Structured text first - the UIA compact text of the focused window, then
// the browser DOM projected to markdown when a CDP page target exists - and
// the screenshot only as the fallback. The text projection is bounded by
// max_chars, the UIA walk by max_depth/max_nodes; a successful text path never
// captures a screenshot.
struct GlanceQuery {
    size_t   max_chars = 4096;
    int      max_depth = 4;
    int      max_nodes = 128;
    uint16_t cdp_port = 9222;
    bool     allow_screenshot = true;
    // Lane D - explicit window target: observe THIS window regardless of
    // focus. Unresolved targets fail explicitly (no focused-window or
    // screenshot substitution).
    WindowSelector window;
};

struct GlanceResult {
    bool                 ok = false;
    std::string          source;      // "uia", "dom" or "screenshot"
    std::string          text;        // compact text for uia/dom
    size_t               text_chars = 0;
    bool                 truncated = false;
    size_t               node_count = 0;
    std::vector<uint8_t> png;         // screenshot fallback only
    uint32_t             width = 0;
    uint32_t             height = 0;
    std::string          error;       // every failed source, in order
    std::string          structural;  // "hit", "miss" or "off"
    std::string          structural_key;
    std::string          structural_context; // URL (dom) or app|window (uia)
    bool                 capture_called = false; // the screenshot source was invoked
    bool                 cache_hit = false;      // unchanged-screen fast path served this observation
    // 128 - the text path succeeded but returned few nodes: the caller should
    // not assume the text is sufficient and may call the screenshot tool.
    bool                 sparse = false;
    // Lane D - actual observed window identity (empty for dom/screenshot
    // sources) and the caller-requested target echo.
    std::string          window_title;
    std::string          window_hwnd;
    int                  window_pid = 0;
    std::string          window_source;  // stable "proc|title" identity (Lane F: never HWND-keyed)
    std::string          requested_window;
};

// One observation source of glance_collect().
struct GlanceObservation {
    bool                 ok = false;
    std::string          text;
    std::string          context; // source identity that scopes the structural key
    size_t               node_count = 0;
    std::vector<uint8_t> png;
    uint32_t             width = 0;
    uint32_t             height = 0;
    std::string          error;
    bool                 cache_hit = false;
    // Lane D - observed window identity carried into GlanceResult.
    std::string          window_title;
    std::string          window_hwnd;
    int                  window_pid = 0;
    std::string          window_source;
};

struct GlanceSources {
    std::function<GlanceObservation()> uia;
    std::function<GlanceObservation()> dom;
    std::function<GlanceObservation()> screenshot;
};

// 127 - canonical form of a structured observation: fragments that change
// without changing the structure (timestamps, clock values, epochs, nonces,
// uuids, long hex ids, data-reactid, styled-components class hashes) are
// replaced by placeholders, so a ticking clock or animation still hashes
// identically.
std::string canonicalize_structural_text(const std::string & text);

// 127 - structural cache of glance observations. The key is the SHA-256 of the
// source name, the source identity (URL for DOM, app + window title for UIA)
// and the canonicalized structured text, so it is stable across font AA,
// cursor blink and timing - unlike the byte-exact PNG key, which only exists
// after the screenshot - and two different pages with the same DOM structure
// do not collide. A hit serves the stored observation without capturing
// anything further. The map is bounded (least recently used entry evicted)
// and every failure is a plain miss.
class GlanceStructuralCache {
public:
    explicit GlanceStructuralCache(size_t max_entries = 64)
        : max_entries_(max_entries == 0 ? 1 : max_entries) {}

    static std::string make_key(const std::string & source, const std::string & context, const std::string & text);

    bool lookup(const std::string & key, GlanceObservation & out); // LRU touch
    void store(const std::string & key, const GlanceObservation & obs); // bounded
    size_t size() const { return entries_.size(); }
    void clear() { entries_.clear(); }

private:
    struct entry {
        std::string      key;
        GlanceObservation obs;
        uint64_t         last_use = 0;
    };
    std::vector<entry> entries_;
    size_t   max_entries_;
    uint64_t clock_ = 0;
};

// Pure selection: tries uia, then dom, then screenshot. A source is only
// invoked when the previous ones failed, so a successful text path never
// captures a screenshot. Text is bounded by max_chars. With a structural cache
// the text observation is keyed, served from the cache on a hit (no further
// capture) and stored on a miss; the result reports structural hit/miss/off.
GlanceResult glance_collect(const GlanceSources & sources, size_t max_chars,
        GlanceStructuralCache * cache = nullptr);

// 129 - GUI action memo: the habit-prefetch idea applied to computer use. The
// key is (structural UI state hash, recent action history hash) and the value is
// the last VERIFIED action spec. On a recurrence the memo only OFFERS the action
// as a draft so the model can verify it with one token instead of reasoning
// again; it has no execution path at all.
struct GuiActionSpec {
    std::string    tool;
    nlohmann::json args = nlohmann::json::object();
};

// 9.5 - execution binding + receipt state for a memo entry. An action may
// only execute while the live observation still matches this binding
// (source, action-state/visual/UIA versions, coordinate transform); a
// mismatch is stale and forces refresh/replan instead of dispatch.
struct GuiActionBinding {
    std::string source_id;
    uint64_t    action_state_version = 0;
    uint64_t    visual_version = 0;
    uint64_t    uia_version = 0;
    std::string transform;
    std::string intended_effect;
};

enum class GuiActionState {
    Planned,          // recorded, never dispatched
    IntentRecorded,   // intent persisted, dispatch not yet confirmed
    Dispatched,       // dispatch returned; effect observed by the executor
    Verified,         // post-action verification confirmed the intended effect
    Failed,           // dispatch or verification positively failed (no retry)
    Stale,            // binding no longer matches the live observation
    NeedsReconcile,   // dispatch outcome unknown (e.g. executor threw after
                      // sending): never blindly re-dispatch
};

const char * gui_action_state_name(GuiActionState state);

struct GuiActionReceipt {
    std::string    memo_key;
    GuiActionState state = GuiActionState::Planned;
    bool           dispatched = false;
    std::string    detail;
    nlohmann::json to_json() const;
};

struct GuiActionMemoEntry {
    std::string  ui_state_sha256;
    std::string  history_sha256;
    GuiActionSpec action;
    uint64_t     verified_count = 1;
    // 9.5 - binding + execution state recorded with the memo.
    GuiActionBinding binding;
    GuiActionState   state = GuiActionState::Planned;
};

struct GuiActionDraft {
    bool           offered = false;
    std::string    memo_key;
    GuiActionSpec  action;
    std::string    reason;
    nlohmann::json to_json() const; // carries auto_executed=false
};

class GuiActionMemo {
public:
    explicit GuiActionMemo(size_t max_entries = 64);

    static std::string make_key(const std::string & ui_state_sha256, const std::string & history_sha256);
    static std::string hash_history(const std::vector<GuiActionSpec> & history);

    void store(const GuiActionMemoEntry & entry);
    GuiActionDraft offer(const std::string & ui_state_sha256, const std::string & history_sha256) const;
    bool invalidate(const std::string & ui_state_sha256, const std::string & history_sha256);
    // 9.5 - executing path: revalidates `current` against the stored binding
    // immediately before dispatch, records intent, dispatches exactly once
    // through `dispatch`, and records the observed outcome. Returns false
    // (no dispatch) when the entry is stale, already dispatched, or in an
    // unknown (needs-reconcile) state; the receipt always says why.
    bool execute(const std::string & ui_state_sha256, const std::string & history_sha256,
            const GuiActionBinding & current,
            const std::function<bool(const GuiActionSpec &, std::string &)> & dispatch,
            GuiActionReceipt & receipt);
    // Records the post-action verification verdict for a dispatched entry.
    bool complete_verification(const std::string & ui_state_sha256, const std::string & history_sha256,
            bool verified, const std::string & detail, GuiActionReceipt & receipt);
    GuiActionState state_of(const std::string & ui_state_sha256, const std::string & history_sha256) const;
    // fix17-review item 9: copy of the stored entry (action + recorded
    // binding) so the hub can resolve FRESH live versions/target for the
    // recorded source/action instead of trusting caller-supplied ones.
    bool entry_of(const std::string & ui_state_sha256, const std::string & history_sha256,
                  GuiActionMemoEntry & out) const;
    size_t size() const;
    void clear();

private:
    struct entry {
        GuiActionMemoEntry memo;
        uint64_t           last_use = 0;
    };
    std::vector<entry> entries_;
    size_t   max_entries_;
    mutable uint64_t clock_ = 0;
    mutable std::mutex mu_;
};

// 130 - coordinate/selector cache for recurring controls. A resolved target is
// remembered under (app identity, action label, structural UI hash) so a
// recurrence resolves from the cache instead of a fresh tree walk; a stale
// entry (element no longer found, or a changed UI hash) falls back to the full
// lookup and refreshes the cache. Default off at the caller (LLAMA_UIA_SELECTOR_CACHE).
struct UiaSelector {
    std::string name;
    std::string automation_id;
    int         control_type = 0;
    int32_t     x = -1;
    int32_t     y = -1;
    bool        has_coords = false;

    bool empty() const { return name.empty() && automation_id.empty() && control_type == 0; }
};

struct UiaSelectorKey {
    std::string app;
    std::string label;
    std::string ui_hash;
};

struct UiaSelectorStats {
    size_t entries      = 0;
    size_t hits         = 0;
    size_t misses       = 0;
    size_t stale        = 0;
    size_t full_lookups = 0;
};

class UiaSelectorCache {
public:
    explicit UiaSelectorCache(size_t max_entries = 64);

    static std::string make_key(const UiaSelectorKey & key);

    bool lookup(const UiaSelectorKey & key, UiaSelector & out);
    void store(const UiaSelectorKey & key, const UiaSelector & selector);
    bool invalidate(const UiaSelectorKey & key, bool stale = false);
    void record_full_lookup() { ++stats_.full_lookups; }
    size_t size() const { return entries_.size(); }
    void clear();
    UiaSelectorStats stats() const { return stats_; }

private:
    struct entry {
        std::string key;
        UiaSelector selector;
        uint64_t    last_use = 0;
    };
    std::vector<entry> entries_;
    size_t   max_entries_;
    uint64_t clock_ = 0;
    UiaSelectorStats stats_;
};

// The live operations a resolve can run: `verify` checks a cached selector with
// a targeted (bounded) lookup, `full` runs the caller's complete query.
struct UiaResolver {
    std::function<bool(const UiaSelector &, size_t &)> verify;
    std::function<bool(const UiaElementQuery &, UiaSelector &, size_t &)> full;
};

struct UiaResolveResult {
    bool        ok = false;
    bool        cache_hit = false;
    bool        stale = false;
    UiaSelector selector;
    size_t      nodes_visited = 0;
    std::string error;
};

// Cache first (verified against the live tree), then the full lookup; a stale
// entry is dropped and refreshed. `query` is the caller's complete lookup.
UiaResolveResult resolve_uia_selector(UiaSelectorCache & cache, const UiaSelectorKey & key,
        const UiaElementQuery & query, const UiaResolver & resolver);

// 131 - bounded action verifier: the structural UI hash is recorded before an
// action and re-sampled after it, so "did it land?" is classified without
// serializing the caller's next step. Sampling runs on a worker thread; the
// handle is polled from the next decode iteration instead of blocking it. A
// deadline yields a timed-out verdict instead of a hang.
enum class ActionExpectedEffect { Change, TextChange, NoChange };
enum class ActionVerdict { Pending, Verified, Unverified, UnexpectedChange, TimedOut };

// 9.5 - structured probe outcome. A probe that failed or was unavailable is
// NEVER evidence of "no change" and can never produce a Verified verdict.
enum class ProbeOutcome { Success, Failure, Unavailable };

const char * probe_outcome_name(ProbeOutcome outcome);

struct ProbeResult {
    ProbeOutcome outcome = ProbeOutcome::Unavailable;
    std::string  hash;   // structural hash of the sampled state (success only)
    std::string  text;   // sampled text evidence (used by TextChange)
    std::string  detail;
};

const char * action_verdict_name(ActionVerdict verdict);

struct ActionVerifyRequest {
    std::string          action_label;
    ActionExpectedEffect expected = ActionExpectedEffect::Change;
    std::string          before_hash;
    std::string          before_text;
    // TextChange is target-specific: verification requires the target text
    // to be present in the sampled text (and the text to have changed);
    // an unrelated structural change never satisfies it.
    std::string          target_text;
    uint32_t             timeout_ms = 2000;
};

struct ActionVerifyOutcome {
    ActionVerdict  verdict = ActionVerdict::Pending;
    std::string    probe; // pending|success|failure|unavailable|timeout
    std::string    before_hash;
    std::string    after_hash;
    std::string    before_text;
    std::string    after_text;
    uint64_t       elapsed_ms = 0;
    std::string    detail;
    nlohmann::json to_json() const;
};

class ActionVerifier {
public:
    explicit ActionVerifier(size_t max_entries = 16);
    ~ActionVerifier();

    // Starts one verification on an OWNED worker thread (joined by poll/clear/
    // destructor - no detached threads). The worker optionally samples the
    // baseline first (when request.before_hash is empty and a baseline probe
    // is given, so callers never block on baseline sampling), then samples
    // the after-state. Probe exceptions are caught and reported, never
    // propagated into the thread. Returns 0 when full/invalid - fail closed.
    uint64_t start(const ActionVerifyRequest & request,
                   std::function<ProbeResult()> sample_after,
                   std::function<ProbeResult()> sample_before = {});
    // Legacy string-probe overload: an empty string is an unavailable probe,
    // never a verified "no change".
    uint64_t start(const ActionVerifyRequest & request, std::function<std::string()> sample_after);

    // Non-blocking: Pending until the worker finishes or the deadline passes;
    // the deadline yields TimedOut (probe=timeout) even if the worker is
    // still running - the owned thread is joined at clear()/destruction.
    ActionVerifyOutcome poll(uint64_t handle);

    size_t size() const;
    size_t pending() const;
    void   clear();

private:
    struct shared_sample {
        std::mutex  mu;
        ProbeResult baseline;
        bool        baseline_done = false;
        ProbeResult after;
        bool        done = false;
    };
    struct entry {
        uint64_t     handle = 0;
        ActionVerifyRequest request;
        ActionVerifyOutcome outcome;
        std::shared_ptr<shared_sample> sample;
        std::thread  worker;
        bool         worker_joined = false;
        std::chrono::steady_clock::time_point started;
    };
    std::vector<entry> entries_;
    size_t   max_entries_;
    uint64_t next_handle_ = 1;
    mutable std::mutex mu_;
};

// 132 - multi-window cache for computer use: one structural observation per
// window, so a focus change back to a known window reuses its cached
// observation instead of capturing again. Background windows stay cached; only
// the window that missed is refreshed. Bounded LRU (default 32 windows).
class WindowObservationCache {
public:
    explicit WindowObservationCache(size_t max_windows = 32);

    // A hit needs the window identity AND the current structural hash to match
    // the cached entry; `capture` then does not run. Otherwise `capture` runs
    // and only this window's entry is refreshed. Returns true on a hit.
    bool resolve(const std::string & window_id, const std::string & current_hash,
            const std::function<GlanceObservation()> & capture, GlanceObservation & out);

    bool contains(const std::string & window_id) const;
    size_t size() const { return entries_.size(); }
    void clear() { entries_.clear(); }

private:
    struct entry {
        std::string      window_id;
        std::string      hash;
        GlanceObservation obs;
        uint64_t         last_use = 0;
    };
    std::vector<entry> entries_;
    size_t   max_windows_;
    uint64_t clock_ = 0;
};

// 1181 - Edge over CDP. The page DOM arrives as raw HTML; this projection
// turns it into token-efficient markdown (headings, lists, links, code,
// tables) bounded by max_chars so a browser observation fits a prompt.
std::string html_to_markdown(const std::string & html, size_t max_chars = 8192);

struct AudioDeviceInfo {
    std::string name;
    uint32_t    index      = 0;
    bool        is_default = false;
};

struct AudioCaptureResult {
    bool                 ok          = false;
    uint32_t             sample_rate = 16000;
    uint16_t             channels    = 1;
    std::vector<int16_t> pcm_s16;
    std::string          error;
};

class EdgeCdpClient {
public:
    explicit EdgeCdpClient(CapabilityBroker * broker = nullptr);

    nlohmann::json list_targets(uint16_t port = 9222, uint32_t timeout_ms = 2000, std::string * err_out = nullptr) const;
    nlohmann::json send_cdp_command(
        const std::string & ws_path,
        const std::string & method,
        const nlohmann::json & params = nlohmann::json::object(),
        uint16_t port = 9222,
        uint32_t timeout_ms = 3000,
        std::string * err_out = nullptr) const;

private:
    CapabilityBroker * broker_ = nullptr;
};

class AudioCaptureProbe {
public:
    explicit AudioCaptureProbe(CapabilityBroker * broker = nullptr);

    std::vector<AudioDeviceInfo> enumerate_capture_devices(std::string * err_out = nullptr) const;
    AudioCaptureResult record_audio_ms(
        uint32_t duration_ms,
        uint32_t sample_rate = 16000,
        uint16_t channels = 1) const;

private:
    CapabilityBroker * broker_ = nullptr;
};

// 9.2 - runtime-owned continuous observation service: the latest retained
// observation per source (display/window/UIA), independent of model
// requests. Visual, UIA and action-state versions are tracked separately
// (UIA change invalidates plans without re-encoding identical pixels; a
// pixel-only change reuses UIA state). Source health is explicit: a failed
// or timeless source is unhealthy/unavailable, never silently "unchanged".
// Timeout on a known-healthy source re-reports the retained frame with
// unchanged=true.
struct ObservationSnapshot {
    std::string source_id;
    uint64_t    source_epoch = 0;
    uint64_t    visual_version = 0;
    uint64_t    uia_version = 0;
    uint64_t    action_state_version = 0;
    uint64_t    observation_seq = 0;
    std::string visual_hash; // geometry+format-framed pixel hash
    std::string uia_hash;
    uint32_t    width = 0;
    uint32_t    height = 0;
    std::string pixel_format = "rgb24";
    std::string backend;     // active capture path actually used
    bool        healthy = false;
    bool        available = false;
    bool        unchanged = false; // last update: healthy, no content change
    std::string error;
    int64_t     observed_unix_ms = 0;
    std::string observation_id() const; // source:epoch:visual_version
    nlohmann::json to_json() const;
};

class ObservationService {
public:
    // Consumes a freshly captured frame (or a retained-frame timeout
    // re-report). Bumps visual_version only on a geometry/content change.
    ObservationSnapshot update_visual(const ScreenFrame & frame);
    // Consumes a UIA observation. A failed probe marks the source
    // unavailable for UIA purposes (healthy=false) - distinct from unchanged.
    ObservationSnapshot update_uia(const std::string & source_id, const std::string & uia_hash,
                                   bool ok, const std::string & error = {});
    // Source lost (display removed, lost device resources, session change):
    // bumps the epoch, marks unhealthy, wakes waiters.
    ObservationSnapshot mark_unavailable(const std::string & source_id, const std::string & error);
    bool latest(const std::string & source_id, ObservationSnapshot & out) const;
    bool retained_frame(const std::string & source_id, ScreenFrame & out) const;
    // Waits until visual or UIA version advances past the given versions
    // (or the source becomes unavailable), bounded by timeout_ms.
    bool wait_for_change(const std::string & source_id, uint64_t after_visual_version,
                         uint64_t after_uia_version, int64_t timeout_ms, ObservationSnapshot & out);
    void clear();

private:
    struct source_state {
        ObservationSnapshot snapshot;
        ScreenFrame         frame;
        bool                have_frame = false;
    };
    mutable std::mutex              mu_;
    mutable std::condition_variable cv_;
    std::map<std::string, source_state> sources_;
};

class PhysicalController {
public:
    explicit PhysicalController(CapabilityBroker & broker);
    ~PhysicalController();

    ScreenFrame capture_screen_rgb();

    // Lane D - capture one named top-level window's frame (PrintWindow /
    // BitBlt). Fails explicitly (window_target_not_found) when the selector
    // matches no visible window; never substitutes the full desktop.
    ScreenFrame capture_window_rgb(const WindowSelector & selector);

    CaptureStats capture_stats() const;
    ObservationService & observations() { return observations_; }
    bool observation(const std::string & source_id, ObservationSnapshot & out) const {
        return observations_.latest(source_id, out);
    }

    // Genuine RGB24 -> PNG encoder using miniz (mz_crc32 + mz_compress)
    static bool encode_rgb_to_png(
        uint32_t width,
        uint32_t height,
        const uint8_t * rgb,
        std::vector<uint8_t> & png_out,
        std::string * err_out = nullptr);

    HidActionResult inject_mouse_move(int32_t x, int32_t y, bool dry_run = false);
    HidActionResult inject_mouse_click(int32_t x, int32_t y, MouseButton button = MouseButton::Left, bool dry_run = false);
    HidActionResult inject_key_text(const std::string & utf8_text, bool dry_run = false);

    UiaTreeResult capture_uia_tree(int max_depth = 3, int max_nodes = 64);

    // 126 - the UIA tree of the focused element (fails when there is none).
    UiaTreeResult capture_uia_tree_focused(int max_depth = 4, int max_nodes = 128);

    // Lane D - the UIA tree of one named top-level window, paged by DFS
    // index (`offset` + `max_nodes` page size). Unresolved selectors fail
    // with window_target_not_found; truncation is always reported with a
    // next_offset continuation.
    UiaTreeResult capture_uia_tree_window(const WindowSelector & selector,
                                          int max_depth = 4, int max_nodes = 128,
                                          size_t offset = 0);

    // 126 - cheapest sufficient observation: UIA text, then DOM markdown,
    // then the screenshot (see glance_collect).
    GlanceResult glance(const GlanceQuery & query);

    // 1180 - locate one element in the control view and act on it through its
    // patterns. Every call is authorized by the broker and fails closed with a
    // clear error when UIA, the element or the pattern is unavailable.
    UiaElementResult    find_uia_element      (const UiaElementQuery & query);
    HidActionResult     invoke_uia_element    (const UiaElementQuery & query);
    HidActionResult     set_uia_element_value (const UiaElementQuery & query, const std::string & value);

    EdgeCdpClient & edge_cdp() { return cdp_; }
    AudioCaptureProbe & audio_probe() { return audio_; }

private:
    CapabilityBroker & broker_;
    EdgeCdpClient cdp_;
    AudioCaptureProbe audio_;

    // 127 - structural observations of recent glances, bounded
    GlanceStructuralCache glance_cache_;
    // 132 - one structural observation per window, bounded
    WindowObservationCache glance_windows_{32};
    // Unchanged-screen fast path: SHA-256 of the last raw RGB frame and its
    // encoded PNG, so an identical frame skips the PNG re-encode.
    std::string frame_cache_hash_;
    std::vector<uint8_t> frame_cache_png_;

    mutable std::mutex stats_mu_;
    CaptureStats stats_;
    double total_capture_us_ = 0.0;

    // 9.2 - retained observation service + retained DXGI capture resources
    // (device/context/duplication created once, reused across captures, and
    // recreated only on loss). io_mu_ serializes controller I/O paths whose
    // internal caches are not internally synchronized.
    ObservationService observations_;
    mutable std::recursive_mutex io_mu_;
    uint64_t capture_epoch_ = 1;
    uint64_t capture_seq_ = 0;
#if defined(_WIN32)
    void * retained_device_ = nullptr;
    void * retained_context_ = nullptr;
    void * retained_duplication_ = nullptr;
    void release_retained_capture();
#endif
};

// -----------------------------------------------------------------------------
// TrainingFlywheel (Unsloth Studio ShareGPT/DPO JSONL) & AdaptiveCascadeRouter
// -----------------------------------------------------------------------------

struct TrajectoryRecord {
    std::string    task_id;
    std::string    prompt;
    nlohmann::json tool_calls   = nlohmann::json::array();
    nlohmann::json tool_results = nlohmann::json::array();
    std::string    chosen_output;
    std::string    rejected_output;
    bool           verified     = false;
    int64_t        timestamp_ms = 0;
};

class TrainingFlywheel {
public:
    static bool log_sharegpt(const std::string & jsonl_path, const TrajectoryRecord & rec, std::string * err_out = nullptr);
    static bool log_dpo(const std::string & jsonl_path, const TrajectoryRecord & rec, std::string * err_out = nullptr);
};

enum class InferencePhase { Idle, Prefill, Decode };

struct CascadeStats {
    double   ema_latency_ms = 0.0;
    double   ema_accuracy   = 0.0;
    uint64_t sample_count   = 0;
};

struct GreenLlmTelemetry {
    InferencePhase phase          = InferencePhase::Idle;
    double         gpu_temp_c     = 50.0;
    uint64_t       vram_used_mb   = 0;
    uint64_t       vram_budget_mb = 16384;
    double         power_watts    = 0.0;
};

struct GreenLlmAdvice {
    uint32_t    recommended_batch_cap = 512;
    std::string clock_profile         = "balanced";
    bool        throttle_recommended  = false;
    std::string reason;
};

class AdaptiveCascadeRouter {
public:
    void record_observation(
        const std::string & task_class,
        const std::string & model_tier,
        double latency_ms,
        double accuracy_score);

    // Latency-only observation for completions whose accuracy was not
    // measured. Never fabricates an accuracy score.
    void record_latency(
        const std::string & task_class,
        const std::string & model_tier,
        double latency_ms);

    std::string select_tier(
        const std::string & task_class,
        double min_accuracy = 0.75,
        double max_latency_ms = 2000.0) const;

    CascadeStats get_stats(const std::string & task_class, const std::string & model_tier) const;

    static GreenLlmAdvice advise_green_llm(const GreenLlmTelemetry & telemetry);

private:
    mutable std::mutex mu_;
    std::map<std::pair<std::string, std::string>, CascadeStats> table_;
};

} // namespace server_os_ipc
