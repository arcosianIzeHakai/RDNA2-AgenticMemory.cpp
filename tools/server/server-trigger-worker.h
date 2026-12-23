#pragma once
#include "nlohmann/json.hpp"
#include <chrono>
#include <functional>
#include <string>
#include <vector>

// 1261: synchronous worker. The host schedules it away from the trigger lock,
// binds an already resident inference backend and its ordinary scoped broker,
// then mirrors the terminal receipt into Argus and the completion alert stream.
namespace server_trigger_worker {
using json = nlohmann::json;
using cancel_fn = std::function<bool()>;
struct execution_context {
    int64_t remaining_tokens = 0;
    std::chrono::steady_clock::time_point deadline;
    cancel_fn cancelled;
    bool stopped() const { return (cancelled && cancelled()) || std::chrono::steady_clock::now() >= deadline; }
};
struct job {
    std::string mission_id, dispatch_id, goal, role, workspace;
    int64_t created_ms = 0;
    json payload = json::object();
    std::vector<std::string> allowed_tools;
    int max_steps = 4;
    int64_t max_tokens = 2048, max_wall_ms = 60000;
};
struct inference_result { std::string output; int64_t tokens = 0; };
// Exact response protocol: {"final":"nonempty text"} OR
// {"tool":"allowed name","arguments":{...}}; no extra fields.
// Callbacks must honor deadline/cancellation, token and 64 KiB output limits.
// A synchronous callback cannot be forcibly interrupted by this component.
using inference_fn = std::function<inference_result(const json & transcript, const execution_context &)>;
// Broker envelope must be an object containing explicit boolean `ok`. Preserve
// its exact result/error fields. A false/missing/malformed ok halts the worker.
using tool_fn = std::function<json(const std::string &, const json &, const execution_context &)>;
struct result {
    std::string state, reason, final;
    json evidence = json::object();
    bool replayed = false;
    bool succeeded() const { return state == "completed"; }
};
class worker {
public:
    explicit worker(std::string store_directory) : directory_(std::move(store_directory)) {}
    // Durable intent precedes every invocation. A prior interrupted invocation
    // is refused as uncertain, including inference: no speculative replay of
    // tools after a crash. Terminal calls replay only for identical job input.
    // Keep this directory with Argus state. Never remove a receipt to retry it.
    result run(const job &, inference_fn, tool_fn, cancel_fn = {});
private:
    std::string directory_;
};
} // namespace server_trigger_worker
