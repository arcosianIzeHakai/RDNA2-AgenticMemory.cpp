#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace server_activity {

struct event {
    std::string type;  // "activity", "mission", "dod"
    std::string data;  // JSON payload string
};

class bus {
public:
    static constexpr size_t MAX_SSE_CLIENTS = 8;
    static constexpr size_t MAX_QUEUE       = 16;
    static constexpr int64_t COALESCE_MS    = 250;

    bus();

    // Hot-path request recorder. Counts only API paths (/v1/*, /tools/*, /props)
    // with status < 400 and without X-Argus-Hud: 1.
    bool record_request(std::string_view path, int status, const std::map<std::string, std::string> & headers);
    bool record_request_flag(std::string_view path, int status, bool has_hud_header);

    // P2 change events (no-op if no SSE subscribers are connected).
    void publish_mission_event(const std::string & mission_id, const std::string & state, int64_t active_missions);
    void publish_dod_event(int64_t open_count, int64_t total_count);

    // Exact query helpers.
    bool     active() const { return active_.load(std::memory_order_relaxed); }
    uint64_t requests_total() const { return requests_total_.load(std::memory_order_relaxed); }
    int64_t  last_request_ms() const { return last_request_ms_.load(std::memory_order_relaxed); }
    int64_t  started_ms() const { return started_ms_; }
    size_t   subscriber_count() const { return subscriber_count_.load(std::memory_order_relaxed); }

    // JSON snapshot matching GET /v1/runtime?op=activity.
    std::string snapshot_json(int64_t active_missions, int64_t dod_open) const;

    // SSE subscriber handle; automatically unregisters on destruction.
    class subscriber {
    public:
        subscriber(bus & owner, uint64_t id);
        ~subscriber();
        subscriber(const subscriber &) = delete;
        subscriber & operator=(const subscriber &) = delete;

        // Waits up to timeout_ms for queued events or shutdown. Returns false
        // if shutting down or should_stop() becomes true. Returns true with
        // empty `out` on heartbeat timeout.
        bool wait_next(std::vector<event> & out, int timeout_ms, const std::function<bool()> & should_stop);

        void push_locked(const event & ev);
        void wake();

    private:
        friend class bus;
        bus & owner_;
        uint64_t id_;
        std::mutex mu_;
        std::condition_variable cv_;
        std::deque<event> queue_;
        bool closed_ = false;
    };

    // Returns nullptr when MAX_SSE_CLIENTS are already connected or shutting down.
    std::shared_ptr<subscriber> subscribe();

    // Unblocks all SSE subscribers cleanly on server shutdown.
    void shutdown();

    // Classification helpers (exposed for unit tests).
    static bool is_api_path(std::string_view raw_path);
    static bool is_static_path(std::string_view raw_path);
    static bool has_hud_marker(const std::map<std::string, std::string> & headers);
    static bool is_counted(std::string_view raw_path, int status, bool has_hud_header);

    // Test helper: clears counters/latch/stopping state.
    void reset_for_test();

private:
    void unsubscribe(uint64_t id);
    void broadcast(const event & ev, bool coalesce_activity);
    static int64_t now_ms();

    int64_t               started_ms_;
    std::atomic<uint64_t> requests_total_{0};
    std::atomic<int64_t>  last_request_ms_{0};
    std::atomic<bool>     active_{false};
    std::atomic<size_t>   subscriber_count_{0};
    std::atomic<bool>     stopping_{false};
    std::atomic<int64_t>  last_emit_ms_{0};
    std::atomic<uint64_t> next_sub_id_{1};

    std::mutex subs_mu_;
    std::vector<std::weak_ptr<subscriber>> subs_;
};

bus & instance();

} // namespace server_activity
