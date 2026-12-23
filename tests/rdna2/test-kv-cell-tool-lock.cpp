// 1110 - regression for the tool-path deadlock of the slot-bound KV cell ops.
//
// The kv_checkpoint cell ops (cell_pin / cell_unpin / cell_query / evict_to)
// round-trip to the model thread through the installed checkpoint-control
// callback. The tool dispatch holds the runtime hub lock (state_mu_) for its
// preflight, and the model thread's per-token decode observation also takes
// state_mu_. Holding it across the round trip deadlocks the whole server: the
// tool waits for a control result that the model thread can never produce.
//
// This test simulates the model thread: a blocking control callback stands in
// for the control task, and on_decode_step stands in for the model thread's
// per-token observation. The decode probe must return while the tool is still
// waiting, i.e. the tool dispatch must not hold state_mu_ across the wait.
#include "server-runtime-hub.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

void set_env(const char * name, const std::string & value) {
    if (_putenv_s(name, value.c_str()) != 0) throw std::runtime_error("failed setting test environment");
}

using server_runtime_hub::RuntimeHub;

// Every cell op reaches the control callback with the op the slot handler
// expects (the same mapping the HTTP control route uses).
void test_cell_ops_tool_mapping(RuntimeHub & hub) {
    std::string last_text;
    int calls = 0;
    hub.set_checkpoint_control([&](int32_t id_slot, RuntimeHub::kv_control_kind kind, const std::string & text,
            nlohmann::json & data, std::string & error, const std::function<bool()> &) {
        require(kind == RuntimeHub::kv_control_kind::kv, "cell op posted a non-kv control");
        require(id_slot == 0, "cell op posted to the wrong slot");
        last_text = text;
        ++calls;
        data = nlohmann::json{{"pins", nlohmann::json::array()}, {"pos_min", 0}, {"pos_max", 15}};
        error.clear();
        return 200;
    });
    struct case_ {
        const char * action;
        nlohmann::json args;
        const char * op;
    };
    const case_ cases[] = {
        {"cell_query", {{"id_slot", 0}}, "query"},
        {"cell_pin",   {{"id_slot", 0}, {"begin", 4}, {"end", 8}}, "pin"},
        {"cell_unpin", {{"id_slot", 0}, {"begin", 4}, {"end", 8}}, "unpin"},
        {"evict_to",   {{"id_slot", 0}, {"position", 12}}, "evict_to"},
    };
    for (const auto & c : cases) {
        nlohmann::json args = c.args;
        args["action"] = c.action;
        const auto result = hub.execute_tool("rdna2", "conv-kv-lock", "main", "kv_checkpoint", args, false);
        require(!(result.contains("isError") && result.at("isError").get<bool>()), std::string(c.action) + " failed: " + result.dump());
        const auto posted = nlohmann::json::parse(last_text);
        require(posted.value("op", std::string()) == c.op,
                std::string(c.action) + " posted op " + posted.dump() + ", expected " + c.op);
        if (std::string(c.op) == "pin" || std::string(c.op) == "unpin") {
            require(posted.value("begin", -1) == 4 && posted.value("end", -1) == 8,
                    std::string(c.action) + " posted the wrong range: " + posted.dump());
        }
        if (std::string(c.op) == "evict_to") {
            require(posted.value("position", -1) == 12,
                    std::string(c.action) + " posted the wrong position: " + posted.dump());
        }
    }
    require(calls == 4, "not every cell op reached the control callback");
}

// The deadlock shape: the tool thread is inside the control round trip while
// the model thread tries to observe a decoded token. The decode observation
// must never block on the lock the tool dispatch holds.
void test_no_deadlock_with_model_thread(RuntimeHub & hub) {
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
    hub.set_checkpoint_control([&](int32_t, RuntimeHub::kv_control_kind, const std::string &,
            nlohmann::json & data, std::string & error, const std::function<bool()> &) {
        entered.store(true);
        while (!release.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        data = nlohmann::json{{"pins", nlohmann::json::array()}, {"pos_min", 0}, {"pos_max", 15}};
        error.clear();
        return 200;
    });

    nlohmann::json tool_result;
    std::exception_ptr tool_exception;
    std::thread tool_thread([&] {
        try {
            tool_result = hub.execute_tool("rdna2", "conv-kv-lock", "main", "kv_checkpoint",
                    {{"action", "cell_query"}, {"id_slot", 0}}, false);
        } catch (...) {
            tool_exception = std::current_exception();
        }
    });
    for (int i = 0; i < 10000 && !entered.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(entered.load(), "the cell op never reached the control callback");

    auto decode = std::async(std::launch::async, [&] {
        RuntimeHub::DecodeStepInput in;
        in.token = 7;
        in.speculation_active = true; // forces the trajectory observation section
        hub.on_decode_step(in);
    });
    const bool bounded = decode.wait_for(std::chrono::seconds(5)) == std::future_status::ready;

    release.store(true);
    tool_thread.join();
    decode.wait();
    if (tool_exception) std::rethrow_exception(tool_exception);
    require(bounded, "on_decode_step blocked on state_mu_ held by the tool dispatch (deadlock)");
    require(tool_result.is_object() && !(tool_result.contains("isError") && tool_result.at("isError").get<bool>()),
            "cell op tool result: " + tool_result.dump());
    require(tool_result.contains("data") && tool_result.at("data").contains("pins"),
            "cell op tool result carries no control data: " + tool_result.dump());
}

// The direct HTTP control route (the same control action without the tool
// dispatch) keeps working.
void test_direct_route(RuntimeHub & hub) {
    hub.set_checkpoint_control([](int32_t id_slot, RuntimeHub::kv_control_kind kind, const std::string & text,
            nlohmann::json & data, std::string & error, const std::function<bool()> &) {
        require(kind == RuntimeHub::kv_control_kind::kv, "direct route posted a non-kv control");
        require(id_slot == 0, "direct route posted to the wrong slot");
        require(nlohmann::json::parse(text).value("op", std::string()) == "query", "direct route posted the wrong op");
        data = nlohmann::json{{"pins", nlohmann::json::array()}, {"pos_min", 0}, {"pos_max", 15}};
        error.clear();
        return 200;
    });
    const auto reply = hub.handle_http("POST", "/v1/runtime",
            nlohmann::json{{"op", "workspace.checkpoint"},
                    {"params", nlohmann::json{{"action", "kv"}, {"id_slot", 0}, {"op", "query"}}}}.dump());
    require(reply.status == 200, "direct kv route: " + reply.body);
    const auto body = nlohmann::json::parse(reply.body);
    require(body.value("ok", false), "direct kv route did not report ok: " + reply.body);
    require(body.contains("data") && body.at("data").contains("pins"),
            "direct kv route returned no control data: " + reply.body);
}

} // namespace

int main() {
    try {
        const std::string unique_id = std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count());
        const std::filesystem::path test_root =
                std::filesystem::current_path() / ("kv-cell-tool-lock-data-" + unique_id);
        const auto local_app_data = test_root / "local-app-data";
        const auto workspace = test_root / "workspace";
        std::error_code cleanup_error;
        std::filesystem::remove_all(test_root, cleanup_error);
        std::filesystem::create_directories(local_app_data);
        std::filesystem::create_directories(workspace);
        set_env("LOCALAPPDATA", local_app_data.u8string());
        set_env("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        set_env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        set_env("LLAMA_RUNTIME_EXTENDED_TOOLS", "1");

        auto & hub = RuntimeHub::instance();
        hub.ensure_initialized(workspace.u8string(), local_app_data.u8string());

        test_cell_ops_tool_mapping(hub);
        test_no_deadlock_with_model_thread(hub);
        test_direct_route(hub);

        std::cout << "[PASS] kv cell tool path is bounded and never holds state_mu_ "
                     "across the model-thread round trip\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}

