#include "server-streaming-tool.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace server_streaming_tool;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        // The counting tool: it counts its own executions, so duplicate
        // dispatch is directly observable.
        std::atomic<int> executions{0};
        auto counting = [&executions](const call & value, std::string & error) -> json {
            (void) error;
            const int n = ++executions;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return {{"count", n}, {"tool", value.name}};
        };
        auto read_only = [](const std::string & name) {
            return name == "count_tool" || name == "slow_tool";
        };

        config cfg;
        cfg.enabled = true;
        cfg.max_early_dispatches = 2;

        {
            dispatcher d(cfg, read_only, counting);
            const call a{"call-1", "count_tool", {{"x", 1}}};
            CHECK(d.submit(a));
            CHECK(d.submit(a)); // duplicate call ID: no second execution
            result r;
            CHECK(d.wait("call-1", r, 5000));
            CHECK(executions.load() == 1);
            CHECK(r.state_value == state::completed);
            CHECK(r.early);
            CHECK(r.value["count"] == 1);
            CHECK(d.consume("call-1", r));
            CHECK(!d.consume("call-1", r)); // exactly once
            auto stats = d.stats();
            CHECK(stats.submitted == 1);
            CHECK(stats.deduplicated == 1);
            CHECK(stats.executed == 1);
            CHECK(stats.to_json().contains("executed"));

            // Same arguments, different call ID: still one execution.
            const call b{"call-2", "count_tool", {{"x", 1}}};
            CHECK(d.submit(b));
            CHECK(d.wait("call-2", r, 5000));
            CHECK(executions.load() == 1);
            stats = d.stats();
            CHECK(stats.deduplicated == 2);

            // Different arguments: a new execution within budget.
            const call c{"call-3", "count_tool", {{"x", 2}}};
            CHECK(d.submit(c));
            CHECK(d.wait("call-3", r, 5000));
            CHECK(executions.load() == 2);

            // Budget (2) is spent.
            CHECK(!d.submit(call{"call-4", "count_tool", {{"x", 3}}}));
            // Ineligible tool is refused.
            CHECK(!d.submit(call{"call-5", "other_tool", {}}));
        }

        // Cancellation: queued work is dropped, in-flight results are
        // cancelled and never consumed.
        {
            std::atomic<int> ran{0};
            auto blocking = [&ran](const call &, std::string &) -> json {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                ++ran;
                return json::object();
            };
            config cancel_cfg;
            cancel_cfg.enabled = true;
            cancel_cfg.max_early_dispatches = 4;
            dispatcher d(cancel_cfg, read_only, blocking);
            CHECK(d.submit(call{"slow-1", "slow_tool", {}}));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            d.cancel_all();
            result r;
            CHECK(d.wait("slow-1", r, 5000));
            CHECK(r.state_value == state::cancelled);
            CHECK(!d.consume("slow-1", r));
        }

        // Identity is part of the execution identity: identical arguments in
        // another conversation never alias an existing execution.
        {
            std::atomic<int> ran{0};
            auto counting_identity = [&ran](const call &, std::string &) -> json {
                ++ran;
                return json::object();
            };
            config c;
            c.enabled = true;
            c.max_early_dispatches = 4;
            dispatcher d(c, read_only, counting_identity);
            call a{"id-a", "count_tool", {{"x", 1}}};
            a.profile_id = "p";
            a.conversation_id = "c1";
            a.branch_id = "main";
            call b = a;
            b.call_id = "id-b";
            b.conversation_id = "c2";
            CHECK(d.submit(a));
            CHECK(d.submit(b));
            result r;
            CHECK(d.wait("id-a", r, 5000));
            CHECK(d.wait("id-b", r, 5000));
            CHECK(ran.load() == 2);
            CHECK(d.stats().deduplicated == 0);
        }

        // Targeted cancel: only the named call is cancelled.
        {
            std::atomic<int> ran{0};
            auto blocking = [&ran](const call &, std::string &) -> json {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                ++ran;
                return json::object();
            };
            config c;
            c.enabled = true;
            c.max_early_dispatches = 4;
            dispatcher d(c, read_only, blocking);
            CHECK(d.submit(call{"k1", "slow_tool", {{"x", 1}}}));
            CHECK(d.submit(call{"k2", "slow_tool", {{"x", 2}}}));
            CHECK(d.cancel("k1"));
            CHECK(!d.cancel("missing"));
            result r;
            CHECK(d.wait("k1", r, 5000));
            CHECK(r.state_value == state::cancelled);
            CHECK(!d.consume("k1", r));
            CHECK(d.wait("k2", r, 5000));
            CHECK(r.state_value == state::completed);
            CHECK(d.stats().consumed == 0);
            CHECK(d.consume("k2", r));
            CHECK(d.stats().consumed == 1);
        }

        // Flag off: nothing dispatches and nothing waits.
        {
            config off;
            off.enabled = false;
            dispatcher d(off, read_only, counting);
            CHECK(!d.submit(call{"off-1", "count_tool", {{"x", 9}}}));
            result r;
            CHECK(!d.wait("off-1", r, 10));
        }

        // Stable state names for the UI.
        CHECK(std::string(state_name(state::completed)) == "completed");
        CHECK(std::string(state_name(state::cancelled)) == "cancelled");
        CHECK(std::string(state_name(state::running)) == "running");

        std::cout << "PASS streaming_tool checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL streaming_tool checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
