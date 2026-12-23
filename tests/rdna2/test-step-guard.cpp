// 1166/1218 - step-level loop detection: tool-signature repetition is only a
// signal (a stop needs identical results and no state delta), the no-progress
// counter is keyed on state changes, the external step/wall caps stop the turn,
// and the token-level detectors keep their behavior (a long code/JSON output is
// not a false positive). Model-free.
#include "server-loop-guard.h"

#include <iostream>
#include <stdexcept>
#include <string>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

server_step_guard_limits generous_limits() {
    server_step_guard_limits limits;
    limits.signature_repeat_warn = 3;
    limits.signature_repeat_stop = 5;
    limits.no_progress_warn = 12;
    limits.no_progress_stop = 24;
    limits.max_steps = 512;
    limits.max_wall_ms = 3600000;
    return limits;
}

void test_signature_repetition_stops() {
    int64_t now = 0;
    server_step_guard guard(generous_limits(), [&now]() { return now; });
    guard.reset(0);
    server_step_guard_result call;
    bool saw_warning = false;
    for (int i = 0; i < 5; ++i) {
        call = guard.note_tool_call("shell_exec", {{"command", "cmake --build ."}});
        CHECK(call.signature_repeats == size_t(i + 1));
        guard.note_tool_result(call.signature, server_step_guard::result_hash("error: the same failure"));
        const auto step = guard.note_step(++now);
        if (!step.stop() && step.warn) saw_warning = true;
    }
    CHECK(saw_warning); // a diagnostic precedes the stop
    const auto verdict = guard.check();
    CHECK(verdict.stop());
    CHECK(verdict.verdict == server_step_verdict::signature_loop);
    CHECK(verdict.reason.find("same tool call") != std::string::npos);
    std::cout << "[ok] identical signature + identical result + no delta stops\n";
}

void test_signature_repetition_alone_never_stops() {
    int64_t now = 0;
    server_step_guard guard(generous_limits(), [&now]() { return now; });
    guard.reset(0);
    // The same command with new output every time is a compile/test retry
    // loop that is making progress: never a stop.
    for (int i = 0; i < 100; ++i) {
        const auto call = guard.note_tool_call("shell_exec", {{"command", "cmake --build ."}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash(
                "error at line " + std::to_string(i) + ": different failure"));
        guard.note_step(++now);
        CHECK(!guard.check().stop());
    }
    // An edited file between identical runs resets the counter even when the
    // command and its result are byte-identical.
    for (int i = 0; i < 20; ++i) {
        const auto call = guard.note_tool_call("shell_exec", {{"command", "ctest -R unit"}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash("1 test failed"));
        guard.note_delta("file_revision", "tree-" + std::to_string(i));
        guard.note_step(++now);
        CHECK(!guard.check().stop());
    }
    // A long build sequence with changing results continues freely.
    for (int i = 0; i < 200; ++i) {
        const auto call = guard.note_tool_call("shell_exec", {{"command", "make target-" + std::to_string(i % 3)}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash("object " + std::to_string(i)));
        guard.note_delta("file_revision", "artifact-" + std::to_string(i));
        guard.note_step(++now);
        CHECK(!guard.check().stop());
    }
    std::cout << "[ok] repetition with changed results or a changed tree continues\n";
}

void test_no_progress_stops() {
    int64_t now = 0;
    server_step_guard guard(generous_limits(), [&now]() { return now; });
    guard.reset(0);
    bool saw_warning = false;
    for (int i = 0; i < 24; ++i) {
        // Distinct calls (different signatures) that produce the same state:
        // no new result hash, no new revision, nothing admitted.
        const auto call = guard.note_tool_call("read_file", {{"path", "notes-" + std::to_string(i) + ".txt"}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash("the same content"));
        const auto step = guard.note_step(++now);
        if (!step.stop() && step.warn) saw_warning = true;
    }
    CHECK(saw_warning);
    const auto verdict = guard.check();
    CHECK(verdict.stop());
    CHECK(verdict.verdict == server_step_verdict::no_progress);
    CHECK(verdict.reason.find("without a state change") != std::string::npos);
    std::cout << "[ok] repeated distinct calls without a state delta stop\n";
}

void test_progress_resets_the_counter() {
    int64_t now = 0;
    server_step_guard guard(generous_limits(), [&now]() { return now; });
    guard.reset(0);
    const char * kinds[] = {"tool_result", "working_state", "archive_evidence",
            "admitted_artifact", "checkpoint", "definition_of_done"};
    for (int i = 0; i < 300; ++i) {
        const auto call = guard.note_tool_call("read_file", {{"path", "a.txt"}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash("same"));
        // A real delta of one kind per step: every one resets the counter.
        guard.note_delta(kinds[i % 6], "value-" + std::to_string(i));
        guard.note_step(++now);
        CHECK(!guard.check().stop());
    }
    std::cout << "[ok] any real state delta keeps the turn going\n";
}

void test_external_stop() {
    int64_t now = 0;
    {
        auto limits = generous_limits();
        limits.max_steps = 3;
        server_step_guard guard(limits, [&now]() { return now; });
        guard.reset(0);
        CHECK(guard.note_step(++now).verdict == server_step_verdict::ok);
        CHECK(guard.note_step(++now).verdict == server_step_verdict::ok);
        CHECK(guard.note_step(++now).verdict == server_step_verdict::ok);
        const auto capped = guard.note_step(++now);
        CHECK(capped.stop());
        CHECK(capped.verdict == server_step_verdict::step_cap);
        CHECK(capped.reason.find("step cap") != std::string::npos);
        CHECK(guard.check().verdict == server_step_verdict::step_cap);
    }
    {
        auto limits = generous_limits();
        limits.max_wall_ms = 1000;
        server_step_guard guard(limits, [&now]() { return now; });
        guard.reset(0);
        CHECK(guard.note_step(500).verdict == server_step_verdict::ok);
        const auto wall = guard.note_step(1001);
        CHECK(wall.stop());
        CHECK(wall.verdict == server_step_verdict::wall_time_cap);
        CHECK(wall.reason.find("wall-time cap") != std::string::npos);
    }
    std::cout << "[ok] external step and wall-time caps stop the turn\n";
}

void test_argus_steps_and_auto_compact_integration() {
    int64_t now = 0;
    server_step_guard guard(generous_limits(), [&now]() { return now; });
    guard.reset(0);
    // Argus mission steps: each step that changes the mission state (a new
    // step record, tokens used) is a delta, so a mission loop keeps working.
    for (int i = 0; i < 40; ++i) {
        const auto call = guard.note_tool_call("argus_step", {{"mission_id", "m-1"}, {"tool", "lookup"}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash("same mission reply"));
        guard.note_delta("argus_mission_step", "m-1:step:" + std::to_string(i) +
                ":tokens:" + std::to_string(100 + i));
        guard.note_step(++now);
        CHECK(!guard.check().stop());
    }
    // No mission progress for a while: the counter climbs ...
    for (int i = 0; i < 20; ++i) {
        const auto call = guard.note_tool_call("argus_step", {{"mission_id", "m-2"}, {"tool", "lookup"}});
        guard.note_tool_result(call.signature, server_step_guard::result_hash("same mission reply"));
        guard.note_step(++now);
    }
    CHECK(guard.check().no_progress_steps >= 20);
    // ... and an auto-compact is a checkpoint advance: progress.
    guard.note_delta("auto_compact", "compaction-7");
    CHECK(guard.check().no_progress_steps == 0);
    CHECK(!guard.check().stop());
    std::cout << "[ok] Argus steps and auto-compact feed the progress counter\n";
}

void test_signature_canonicalization() {
    const auto a = server_step_guard::canonical_signature("shell_exec", {{"command", "make   build"}});
    const auto b = server_step_guard::canonical_signature("shell_exec", {{"command", "make build"}});
    CHECK(a == b); // near-duplicate whitespace resistance
    CHECK(a != server_step_guard::canonical_signature("shell_exec", {{"command", "make test"}}));
    CHECK(a != server_step_guard::canonical_signature("read_file", {{"command", "make build"}}));
    // Object key order never changes the identity.
    CHECK(server_step_guard::canonical_signature("t", {{"a", 1}, {"b", 2}}) ==
          server_step_guard::canonical_signature("t", {{"b", 2}, {"a", 1}}));
    // near_duplicate=false turns the whitespace collapse off: the exact bytes
    // are part of the identity.
    CHECK(server_step_guard::canonical_signature("shell_exec", {{"command", "make   build"}}, false) !=
          server_step_guard::canonical_signature("shell_exec", {{"command", "make build"}}, false));
    CHECK(server_step_guard::canonical_signature("shell_exec", {{"command", "make   build"}}, true) ==
          server_step_guard::canonical_signature("shell_exec", {{"command", "make build"}}, true));
    std::cout << "[ok] signature canonicalization is stable and near-duplicate resistant\n";
}

void test_long_code_and_json_output_not_a_false_positive() {
    common_reasoning_loop_guard_params params;
    server_loop_guard guard(params);
    guard.reset();
    // A long code-like output with many distinct tokens never trips the
    // token-level detectors.
    uint64_t state = 12345;
    for (int i = 0; i < 4096; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const llama_token token = llama_token(1000 + (state >> 33) % 30000);
        guard.accept(token, SERVER_LOOP_REGION_VISIBLE);
    }
    CHECK(!guard.check(SERVER_LOOP_REGION_VISIBLE).triggered);

    // A long JSON document (keys, strings, numbers, punctuation) is varied
    // enough as a token stream too.
    server_loop_guard json_guard(params);
    json_guard.reset();
    state = 99;
    for (int i = 0; i < 4096; ++i) {
        state = state * 2862933555777941757ULL + 3037000493ULL;
        const llama_token token = llama_token(100 + (state >> 35) % 20000);
        json_guard.accept(token, SERVER_LOOP_REGION_VISIBLE);
    }
    CHECK(!json_guard.check(SERVER_LOOP_REGION_VISIBLE).triggered);
    std::cout << "[ok] long code/JSON output is not a false positive\n";
}

void test_limits_from_config() {
    const auto defaults = server_step_guard_limits::from_json(nlohmann::json::object());
    CHECK(defaults.max_steps == 512);
    CHECK(defaults.max_wall_ms == 3600000);
    const auto configured = server_step_guard_limits::from_json({
        {"signature_repeat_warn", 4}, {"signature_repeat_stop", 6},
        {"no_progress_warn", 8}, {"no_progress_stop", 10},
        {"max_steps", 40}, {"max_wall_ms", 5000}, {"near_duplicate", false},
    });
    CHECK(configured.signature_repeat_warn == 4);
    CHECK(configured.signature_repeat_stop == 6);
    CHECK(configured.no_progress_stop == 10);
    CHECK(configured.max_steps == 40);
    CHECK(configured.max_wall_ms == 5000);
    CHECK(!configured.near_duplicate);
    CHECK(configured.to_json().at("near_duplicate") == false);
    CHECK(server_step_guard_limits::from_json(nlohmann::json::object()).near_duplicate);
    // Out-of-range values fall back to the generous defaults.
    const auto bad = server_step_guard_limits::from_json({{"max_steps", -1}, {"max_wall_ms", 0}});
    CHECK(bad.max_steps == 512);
    CHECK(bad.max_wall_ms == 3600000);
    std::cout << "[ok] configurable, generous limits\n";
}

void test_common_json_tool_arguments_keep_their_shape() {
    // Tool arguments arrive as common_json (server-common.h's `json`). Its
    // implicit nlohmann conversion targets a JSON *string*, so an object
    // argument threw [json.exception.type_error.302] at the live call site.
    const common_json args = common_json::parse(
            "{\"section\": \"facts\", \"nested\": {\"text\": \"BLUE-COMET-1160\"}, \"items\": [1, 2]}");
    bool raw_threw = false;
    try {
        const nlohmann::json raw = args;
        (void) raw;
    } catch (const std::exception &) {
        raw_threw = true;
    }
    CHECK(raw_threw); // the conversion the helper replaces cannot carry an object

    const nlohmann::json converted = server_step_guard_arguments(args);
    CHECK(converted.is_object());
    CHECK(converted.at("section") == "facts");
    CHECK(converted.at("nested").is_object());
    CHECK(converted.at("nested").at("text") == "BLUE-COMET-1160");
    CHECK(converted.at("items").is_array());

    server_step_guard guard(generous_limits());
    guard.reset(0);
    const auto call = guard.note_tool_call("core_memory_append", converted);
    CHECK(!call.signature.empty());
    CHECK(call.signature_repeats == 1);
    CHECK(guard.note_tool_call("core_memory_append", converted).signature_repeats == 2);
    std::cout << "[ok] common_json tool arguments keep their shape\n";
}

} // namespace

int main() {
    try {
        test_signature_repetition_stops();
        test_signature_repetition_alone_never_stops();
        test_no_progress_stops();
        test_progress_resets_the_counter();
        test_external_stop();
        test_argus_steps_and_auto_compact_integration();
        test_signature_canonicalization();
        test_long_code_and_json_output_not_a_false_positive();
        test_limits_from_config();
        test_common_json_tool_arguments_keep_their_shape();
        std::cout << "PASS test-step-guard checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-step-guard checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
