#pragma once
// 1178 - Streaming tool execution.
//
// A read-only tool may start executing the moment its argument JSON closes,
// before the turn ends. The dispatcher is the exactly-once authority: one
// execution per call identity, duplicates observe the existing state instead
// of running again, and cancellation drops queued work. It is feature-flagged
// and fully off by default; with the flag off it dispatches nothing and the
// normal path is unchanged.

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_streaming_tool {

using json = nlohmann::json;

struct config {
    bool enabled = false;
    bool read_only_only = true;
    size_t max_early_dispatches = 4;
    bool dedupe_arguments = true;
};

struct call {
    std::string call_id;
    std::string name;
    json arguments = json::object();
    // Identity of the request that produced the call. It is part of the
    // execution identity, so a result can never be reused across
    // conversations, branches or profiles.
    std::string profile_id;
    std::string conversation_id;
    std::string branch_id;
};

enum class state {
    queued,
    running,
    completed,
    failed,
    cancelled,
};

const char * state_name(state value);

struct result {
    state state_value = state::cancelled;
    std::string call_id;
    std::string name;
    json value = json::object();
    std::string error;
    bool early = false; // executed before the turn ended
};

struct receipt {
    uint64_t submitted = 0;
    uint64_t deduplicated = 0;
    uint64_t executed = 0;
    uint64_t failed = 0;
    uint64_t cancelled = 0;
    uint64_t consumed = 0;

    json to_json() const;
};

// Runs one call to completion. Called on the dispatcher worker, so it must be
// thread-safe and must not touch model state.
using executor = std::function<json(const call &, std::string & error)>;
// True for tools that may run early (the read-only set).
using eligibility = std::function<bool(const std::string & tool_name)>;

// Stable content identity of a call: name plus canonical arguments.
std::string arguments_hash(const call & value);

class dispatcher {
public:
    dispatcher(config cfg, eligibility allowed, executor run);
    ~dispatcher();
    dispatcher(const dispatcher &) = delete;
    dispatcher & operator=(const dispatcher &) = delete;

    // Queues a closed call. False when the feature is off, the call is not
    // eligible, or the per-turn budget is spent. Duplicates return true
    // without a second execution.
    bool submit(const call & value);

    // Waits for this call to finish (bounded). The result stays retained for
    // consume().
    bool wait(const std::string & call_id, result & out, int64_t timeout_ms);

    // Returns a completed result exactly once. Later calls return false and
    // the normal path runs (the receipt prevents a second execution only when
    // the caller checks it before dispatching).
    bool consume(const std::string & call_id, result & out);

    // Drops queued work; in-flight results are marked cancelled when they
    // finish. Called on stop/release.
    void cancel_all();

    // Cancels one call: queued work is dropped, a running call is marked
    // cancelled, an unconsumed finished result is discarded. False when the
    // call is unknown.
    bool cancel(const std::string & call_id);

    receipt stats() const;

private:
    struct entry {
        call value;
        state state_value = state::queued;
        result outcome;
        bool cancel_requested = false;
        bool consumed = false;
    };

    void worker_loop();
    void publish_locked(entry & item, state value);
    void prune_locked();

    config cfg_;
    eligibility allowed_;
    executor run_;

    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::deque<std::shared_ptr<entry>> queue_;
    std::map<std::string, std::shared_ptr<entry>> entries_;
    std::map<std::string, std::string> argument_alias_; // hash -> call_id
    std::thread worker_;
    bool stopping_ = false;
    receipt stats_;
};

} // namespace server_streaming_tool
