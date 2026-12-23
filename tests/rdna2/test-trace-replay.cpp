#include "server-agent-safety.h"

#include <iostream>
#include <stdexcept>

using namespace server_agent_safety;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        AgentLedger ledger;
        ledger.append_event("run-a", "run_start", 10, {{"task", "replay"}});
        ledger.append_event("run-a", "step", 11, {{"index", 0}});
        ledger.append_event("run-a", "tool_call", 12, {{"tool_name", "read_file"}});
        ledger.append_event("run-a", "compaction", 13, {{"kept", 3}});
        ledger.append_event("run-b", "run_start", 14, {{"task", "other"}});
        ledger.append_event("run-b", "step", 15, {{"index", 0}});
        CHECK(ledger.verify_chain());

        FrozenReplay replay;
        std::string error;
        CHECK(replay.open(ledger, "run-a", &error));
        CHECK(replay.run_id() == "run-a");
        CHECK(replay.frame_count() == 4);
        CHECK(replay.model_calls() == 0);
        CHECK(replay.head_hash() == ledger.head_hash());
        CHECK(replay.verify(&error));

        // Serving recorded frames is a memory read: no model call is made or
        // even represented.
        const auto frames = replay.frames();
        CHECK(frames.size() == 4);
        CHECK(frames.front().event_type == "run_start");
        CHECK(frames.back().event_type == "compaction");
        CHECK(replay.frames(1, 2).size() == 2);
        CHECK(replay.frames(1, 2).front().seq_no == 2);
        CHECK(replay.frames(99, 2).empty());
        ledger_event frame;
        CHECK(replay.frame_at_seq(3, frame));
        CHECK(frame.payload.at("tool_name") == "read_file");
        CHECK(!replay.frame_at_seq(999, frame));

        // State at any sequence number is reconstructed from the frozen chain.
        const auto state = replay.state_at(4);
        CHECK(state.valid);
        CHECK(state.step_count == 1);
        CHECK(state.compaction_count == 1);
        CHECK(state.tool_calls.size() == 1 && state.tool_calls[0] == "read_file");
        CHECK(state.active_run_id == "run-a");
        const auto earlier = replay.state_at(2);
        CHECK(earlier.compaction_count == 0 && earlier.tool_calls.empty());

        // The replay is frozen: later appends to the source ledger never
        // appear, and the head hash stays the one captured at open().
        const std::string frozen_head = replay.head_hash();
        ledger.append_event("run-a", "step", 16, {{"index", 1}});
        CHECK(replay.frame_count() == 4);
        CHECK(replay.head_hash() == frozen_head);
        CHECK(replay.state_at(5).step_count == 1); // the new step is not replayed

        // A whole-ledger replay serves every run's frames.
        FrozenReplay everything;
        CHECK(everything.open(ledger, std::string(), &error));
        CHECK(everything.frame_count() == 7);

        // Two independently frozen runs can be diffed by run id.
        FrozenReplay other;
        CHECK(other.open(ledger, "run-b", &error));
        const auto same = replay.diff(replay, "run-a", "run-a");
        CHECK(same.identical);
        const auto different = replay.diff(other, "run-a", "run-b");
        CHECK(!different.identical);
        CHECK(!different.summary.empty());

        // A tampered chain is refused at open(), never served.
        AgentLedger tampered;
        tampered.append_event("run-c", "run_start", 20, {{"task", "x"}});
        tampered.append_event("run-c", "step", 21, {{"index", 0}});
        auto & events = tampered.mutable_events_for_testing();
        events[1].payload["index"] = 99;
        FrozenReplay refused;
        CHECK(!refused.open(tampered, "run-c", &error));
        CHECK(error.find("tampered") != std::string::npos);
        CHECK(refused.frame_count() == 0);

        // The status is bounded and states the zero-model-call property.
        const auto status = replay.to_json();
        CHECK(status.at("model_calls").get<uint64_t>() == 0);
        CHECK(status.at("frozen").get<bool>());
        CHECK(status.at("frame_count").get<size_t>() == 4);

        std::cout << "PASS test-trace-replay checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-trace-replay checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
