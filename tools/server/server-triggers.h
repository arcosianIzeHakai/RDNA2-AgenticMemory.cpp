#pragma once
// 1261 - Triggered agents.
//
// A durable trigger registry: {id, kind schedule(interval/cron) | event |
// file_watch, mission template, bounds, enabled}. A trigger fires an Argus
// mission through the scheduler when its schedule is due, when an external
// webhook event arrives (delivered by the automation MCP server through the
// runtime op), or when a watched file's mtime/size fingerprint changes (polled
// by the existing timer thread, never a second watcher thread). Mission
// completion produces one alert in the status/event stream so the agent is
// told the moment background work finishes.

#include "nlohmann/json.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace server_triggers {

enum class trigger_kind : uint8_t {
    schedule   = 0,
    event      = 1,
    file_watch = 2,
};

enum class schedule_mode : uint8_t {
    interval = 0,
    cron     = 1,
};

const char * kind_name(trigger_kind value);
const char * schedule_mode_name(schedule_mode value);

struct bounds {
    int     max_fires        = 0; // 0 = unbounded
    int64_t min_interval_ms  = 0; // extra floor between two fires
    int     max_active_missions = 1;

    nlohmann::json to_json() const;
    bool from_json(const nlohmann::json & value, std::string & error);
};

struct mission_template {
    std::string goal;
    std::string role = "manager";
    int     max_steps   = 0; // 0 = unlimited (opt-in budgets only)
    int64_t max_wall_ms = 0;
    int64_t max_tokens  = 0;
    std::vector<std::string> allowed_tools;

    nlohmann::json to_json() const;
    bool from_json(const nlohmann::json & value, std::string & error);
};

struct trigger {
    std::string id;
    trigger_kind kind      = trigger_kind::schedule;
    schedule_mode schedule = schedule_mode::interval;
    int64_t interval_ms    = 0;
    std::string cron;                  // five fields: min hour dom mon dow
    std::string event_name;            // for kind event
    // For kind file_watch: the watched file (bounded) and the last observed
    // mtime/size fingerprint. The first poll after add only records the
    // baseline; a later change fires. The baseline is persisted so a restart
    // does not replay an old change.
    std::string watch_path;
    std::string watch_root;           // trusted canonical workspace at admission
    std::string mission_workspace;    // canonical workspace bound at trigger admission
    std::string watch_fingerprint;
    mission_template mission;
    bounds limits;
    bool enabled = true;
    int  fire_count = 0;
    int64_t last_fire_ms = 0;
    int64_t next_fire_ms = 0;
    int64_t created_ms = 0;

    static constexpr size_t max_watch_path = 1024;

    nlohmann::json to_json() const;
    bool from_json(const nlohmann::json & value, std::string & error);
};

struct fired {
    std::string trigger_id;
    std::string reason;  // "schedule" | "event:<name>"
    std::string mission_id;
    server_triggers::mission_template mission;
    nlohmann::json payload = nlohmann::json::object();
    int64_t at_ms = 0;
    std::string dispatch_id;
};

// Exact delivery identity and input travel through to the mission launcher.
// A completed webhook receipt can be replayed without starting another mission.
struct launch_context {
    std::string dispatch_id;
    std::string trigger_id;
    std::string reason;
    nlohmann::json payload;
    int64_t at_ms = 0;
    std::string workspace;
};

struct event_delivery {
    std::string id;
    std::string state;
    std::string error;
    bool replayed = false;
    std::vector<fired> fired_items;
};

struct alert {
    std::string trigger_id;
    std::string mission_id;
    std::string kind; // mission_completed | mission_failed
    std::string detail;
    int64_t at_ms = 0;

    nlohmann::json to_json() const;
};

class registry {
public:
    using clock_fn = std::function<int64_t()>;
    using launcher_fn = std::function<bool(const mission_template & mission,
            const std::string & trigger_id, std::string & mission_id, std::string & error)>;
    using contextual_launcher_fn = std::function<bool(const mission_template & mission,
            const launch_context & context, std::string & mission_id, std::string & error)>;

    static constexpr size_t max_triggers = 64;
    static constexpr size_t max_alerts   = 64;

    explicit registry(std::string persistence_path = {}, clock_fn clock = {});
    ~registry();
    registry(const registry &) = delete;
    registry & operator=(const registry &) = delete;

    void set_launcher(launcher_fn fn);
    void set_contextual_launcher(contextual_launcher_fn fn);
    void set_watch_root(const std::string & workspace);
    void set_persistence_path(const std::string & path);
    const std::string & persistence_path() const { return persistence_path_; }

    // Runtime-owned timer: evaluates due schedules on its own thread, so an
    // interval/cron trigger fires with no op traffic. The interval is bounded
    // (25 ms .. 60 s); start is idempotent, stop joins the thread. The op path
    // and the timer share the registry mutex, so one due time fires exactly
    // once. Fires produced by the timer are kept bounded and drained by the
    // op/status path.
    void start_timer(int64_t interval_ms = 250);
    void stop_timer();
    bool timer_running() const;
    int64_t timer_interval() const { return timer_interval_ms_.load(); }
    int64_t timer_ticks() const;
    std::vector<fired> take_autonomous_fired();

    bool add(const trigger & value, std::string * error = nullptr);
    bool update(const trigger & value, std::string * error = nullptr);
    bool remove(const std::string & id);
    bool set_enabled(const std::string & id, bool enabled);
    bool get(const std::string & id, trigger & out) const;
    std::vector<trigger> list() const;
    size_t size() const;

    // Runtime bounds from the triggered_agents feature registry. The defaults
    // are the constants above; max_fires_per_trigger caps each trigger's own
    // bounds.max_fires when it is positive.
    void set_max_triggers(size_t value);
    size_t max_triggers_limit() const;
    void set_max_fires_per_trigger(int value);
    int max_fires_per_trigger_limit() const;

    // Drops mission ownership for missions that no longer exist (or are
    // terminal after a restart). A reloaded owner map otherwise keeps
    // max_active_missions full forever. Returns the number released;
    // released_ids receives the mission ids so their scheduler leases can end.
    size_t reconcile_mission_owners(const std::function<bool(const std::string &)> & mission_alive,
            std::vector<std::string> * released_ids = nullptr);
    size_t reconcile_launch_intents(const std::function<std::string(const std::string &)> & find_mission);
    size_t active_missions() const;
    // Autonomous CPU execution is limited to missions owned by this process.
    std::map<std::string, std::string> owned_missions() const;
    bool owns_execution() const;

    // Fires every due schedule trigger once. A trigger never fires twice for
    // the same due time, and bounds are checked before the launcher runs.
    std::vector<fired> poll(int64_t now_ms);
    std::vector<fired> poll();
    // Delivers one external event. Every matching enabled trigger fires at
    // most once per delivery.
    std::vector<fired> dispatch_event(const std::string & event_name,
            const nlohmann::json & payload = nlohmann::json::object());
    event_delivery dispatch_event_once(const std::string & event_name,
            const nlohmann::json & payload, const std::string & delivery_id = {});

    // The launched mission finished. Records at most one alert per mission and
    // returns true when a new alert was recorded.
    bool mission_finished(const std::string & mission_id, bool ok,
            const std::string & detail = std::string());
    std::vector<alert> take_alerts();

    bool save(std::string * error = nullptr);
    bool load(std::string * error = nullptr);
    nlohmann::json status() const;

    // Minimal five-field cron support (minute hour day-of-month month
    // weekday), '*'/n/a-b/a,b/step. Exposed for the tests and the UI.
    static bool cron_matches(const std::string & expression, int64_t unix_ms);
    static int64_t next_cron_time(const std::string & expression, int64_t after_ms);
    static bool watch_path_allowed(const std::string & path, const std::string & workspace, std::string & error);

private:
    struct control_lock;
    std::unique_ptr<control_lock> lock_state(std::string * error) const;
    bool begin_locked(std::unique_ptr<control_lock> & lock, std::string * error) const;
    bool refresh_locked(std::string * error, bool require_existing = false) const;
    bool can_launch_locked();
    bool read_delivery_locked(const std::string & key, nlohmann::json & record, std::string & error) const;
    bool write_delivery_locked(const std::string & key, const nlohmann::json & record, std::string & error);
    event_delivery process_delivery_locked(const std::string & key, nlohmann::json record);
    void process_queued_locked(std::vector<fired> & out);
    bool fire_locked(trigger & t, const std::string & reason, const nlohmann::json & payload,
            int64_t now, std::vector<fired> & out, const std::string & occurrence = {});
    void schedule_next_locked(trigger & t, int64_t now);
    bool persist_locked(std::string * error);
    void timer_loop();
    int effective_max_fires_locked(const trigger & t) const;

    mutable std::mutex mutex_;
    mutable std::map<std::string, trigger> triggers_;
    mutable std::map<std::string, std::string> mission_owner_; // mission id -> trigger id
    mutable std::map<std::string, nlohmann::json> launch_intents_; // reserved before invocation
    std::map<std::string, nlohmann::json> volatile_deliveries_; // only for an explicitly memory-only registry
    mutable std::set<std::string> queued_deliveries_;
    std::map<std::string, int64_t> watch_next_poll_;
    mutable std::vector<alert> alerts_;
    std::string persistence_path_;
    std::string default_watch_root_;
    std::unique_ptr<control_lock> execution_owner_;
    contextual_launcher_fn launcher_;
    mutable bool snapshot_seen_ = false;
    mutable std::string persistence_error_;
    uint64_t delivery_sequence_ = 0;
    clock_fn clock_;
    size_t max_triggers_ = max_triggers;
    int max_fires_per_trigger_ = 0;

    // Timer thread state. timer_mutex_ guards the wait/notify handshake only;
    // the registry mutex above stays the one owner of trigger state.
    std::thread timer_thread_;
    mutable std::mutex timer_mutex_;
    std::condition_variable timer_cv_;
    std::atomic<bool> timer_stop_{false};
    std::atomic<bool> timer_running_{false};
    std::atomic<int64_t> timer_interval_ms_{250};
    std::atomic<int64_t> timer_ticks_{0};
    std::vector<fired> autonomous_fired_;
};

} // namespace server_triggers
