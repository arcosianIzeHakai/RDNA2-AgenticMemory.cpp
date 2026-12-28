// Regression coverage for the RDNA2 extended runtime tool surface (Tier 3B)
// and the read-only hardware/game-mode telemetry wiring (Tier 3D).
//
// These checks are component/HTTP-fixture results. They are not live ROCm
// inference, external-client qualification, or a performance measurement.
#include "server-runtime-hub.h"
#include "server-delegation-scope.h"
#include "server-capability-pack.h"
#include "server-tool-output-shaper.h"
#include "hash/hash.h"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

void set_env(const char * name, const std::string & value) {
#if defined(_WIN32)
    if (_putenv_s(name, value.c_str()) != 0) throw std::runtime_error("failed setting test environment");
#else
    if (setenv(name, value.c_str(), 1) != 0) throw std::runtime_error("failed setting test environment");
#endif
}

using server_runtime_hub::RuntimeHub;

nlohmann::json http_get(RuntimeHub & hub, const std::string & op) {
    const auto reply = hub.handle_http("GET", "/v1/runtime?op=" + op, "");
    require(reply.status == 200, op + " expected HTTP 200, got " + std::to_string(reply.status) + ": " + reply.body);
    return nlohmann::json::parse(reply.body);
}

nlohmann::json http_post(RuntimeHub & hub, const std::string & op, const nlohmann::json & body,
        int expected_status = 200,
        const std::map<std::string, std::string> & headers = {}) {
    const nlohmann::json envelope = {{"op", op}, {"params", body}};
    const auto reply = hub.handle_http("POST", "/v1/runtime", envelope.dump(), nlohmann::json::object(), headers);
    require(reply.status == expected_status, op + " expected HTTP " + std::to_string(expected_status) +
            ", got " + std::to_string(reply.status) + ": " + reply.body);
    return nlohmann::json::parse(reply.body);
}

RuntimeHub::HttpReply http_op(RuntimeHub & hub, const std::string & op, const nlohmann::json & body,
        const std::map<std::string, std::string> & headers = {}) {
    const nlohmann::json envelope = {{"op", op}, {"params", body}};
    return hub.handle_http("POST", "/v1/runtime", envelope.dump(), nlohmann::json::object(), headers);
}

nlohmann::json run_tool(RuntimeHub & hub, const std::string & name, const nlohmann::json & args) {
    return hub.execute_tool("rdna2", "conv-extended-tools", "main", name, args, false);
}

// Grants the two-key authorization for one exact action/target pair.
void grant_two_key(RuntimeHub & hub, const std::string & action, const std::string & target) {
    http_post(hub, "safety.confirm-key", {{"action", action}, {"target", target}, {"token", "test-key-alpha"}});
    http_post(hub, "safety.confirm-key", {{"action", action}, {"target", target}, {"token", "test-key-beta"}});
}

void write_file(const std::filesystem::path & path, const std::string & content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(ofs), "failed to open fixture file");
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    require(static_cast<bool>(ofs), "failed to write fixture file");
}

// The five dispatchers must appear in the capability manifest with an
// implemented dispatcher and the correct capability class.
void test_capability_manifest(RuntimeHub & hub) {
    const auto manifest = http_get(hub, "capabilities");
    require(manifest.value("schema", std::string()) == "runtime_capability_manifest_v1", "wrong capability manifest schema");

    struct expectation {
        const char * tool;
        const char * capability;
        bool read_only;
        bool confirmation;
    };
    const std::vector<expectation> expected = {
        {"mmap_file",                   "read_only",      true,  false},
        {"ipc_dispatch",               "process_exec",   false, true},
        {"record_audio",               "audio_capture",  true,  false},
        {"compile_and_load_extension", "extension_load", false, true},
        {"spawn_agent",                "process_exec",   false, false},
        {"read_skill_resource",        "read_only",      true,  false},
    };
    for (const auto & want : expected) {
        bool found = false;
        for (const auto & item : manifest.at("tools")) {
            if (item.value("tool", std::string()) != want.tool) continue;
            found = true;
            require(item.value("capability", std::string()) == want.capability,
                    std::string(want.tool) + " capability class mismatch");
            require(item.value("read_only", false) == want.read_only,
                    std::string(want.tool) + " read_only classification mismatch");
            require(item.value("dispatch_implemented", false),
                    std::string(want.tool) + " dispatcher is not implemented");
            require(item.value("requires_confirmation_for_destructive_variant", false) == want.confirmation,
                    std::string(want.tool) + " confirmation requirement mismatch");
        }
        require(found, std::string(want.tool) + " missing from the capability manifest");
    }
}

// Every extended tool must have a registered JSON schema. A tool without a
// schema is rejected before argument validation with a different message, so
// the schema presence is asserted through that distinct rejection path.
void test_tool_schemas_registered(RuntimeHub & hub) {
    struct probe {
        const char * tool;
        nlohmann::json args;
    };
    const std::vector<probe> probes = {
        {"mmap_file",                   {{"path", "missing-workspace-file.bin"}}},
        {"ipc_dispatch",               {{"tag", "probe"}}},
        {"record_audio",               {{"duration_ms", 1}}},
        {"compile_and_load_extension", {{"name", "probe"}}},
        {"spawn_agent",                {{"prompt", "probe"}}},
        {"read_skill_resource",        {{"skill", "probe"}}},
    };
    for (const auto & p : probes) {
        const auto res = run_tool(hub, p.tool, p.args);
        const std::string error = res.value("error", std::string());
        require(error.find("not present in the capability manifest") == std::string::npos,
                std::string(p.tool) + " has no registered JSON schema");
    }

    // The injected manifest must carry the same five names.
    const auto injected = nlohmann::json::parse(
            RuntimeHub::with_runtime_tools(common_json::array(), false).dump());
    require(injected.is_array(), "injected runtime tool manifest is not an array");
    for (const auto & want : {"mmap_file", "ipc_dispatch", "record_audio", "compile_and_load_extension", "spawn_agent"}) {
        bool found = false;
        for (const auto & item : injected) {
            if (item.contains("function") && item["function"].value("name", std::string()) == want) {
                found = true;
                require(item["function"].contains("parameters") &&
                        item["function"]["parameters"].value("type", std::string()) == "object",
                        std::string(want) + " schema has no object parameters block");
            }
        }
        require(found, std::string(want) + " is missing from the injected tool manifest");
    }
}

// mmap_file: reads a bounded workspace file and refuses a path outside the
// workspace allowlist.
void test_mmap_file(RuntimeHub & hub, const std::filesystem::path & workspace) {
    const auto target = workspace / "fixture" / "payload.bin";
    const std::string content = "rdna2-extended-tools-mmap-fixture";
    write_file(target, content);

    const auto ok = run_tool(hub, "mmap_file", {{"path", target.u8string()}, {"offset", 0}, {"length", 64}});
    require(ok.value("ok", false), "mmap_file failed on a workspace file: " + ok.dump());
    require(ok.value("bytes", 0u) == content.size(), "mmap_file returned the wrong byte count: " + ok.dump());
    require(!ok.value("sha256", std::string()).empty(), "mmap_file did not return a content digest");

    const auto outside = run_tool(hub, "mmap_file", {{"path", "C:/Windows/System32/drivers/etc/hosts"}});
    const std::string outside_error = outside.value("error", std::string());
    require(outside_error.find("outside workspace") != std::string::npos ||
            outside_error.find("path_traversal") != std::string::npos ||
            outside_error.find("schema validation") != std::string::npos,
            "mmap_file did not report the workspace refusal: " + outside.dump());
    require(outside.value("ok", false) == false, "mmap_file reported success for an outside-workspace path");
}

// ipc_dispatch: always in the manifest (no feature flag); the two-key gate
// still applies, then it performs one bounded round trip over the shared bus.
void test_ipc_dispatch(RuntimeHub & hub) {
    require(RuntimeHub::extended_tools_enabled(), "extended runtime tools must be unconditional");
    grant_two_key(hub, "ipc_dispatch", "");

    const auto round_trip = run_tool(hub, "ipc_dispatch",
            {{"tag", "rdna2-test-ipc"}, {"opcode", 7}, {"payload_hex", "a1b2"}, {"timeout_ms", 2000}});
    require(round_trip.value("ok", false), "ipc_dispatch round trip failed: " + round_trip.dump());
    require(round_trip.value("crc_ok", false), "ipc_dispatch response failed its wire checksum: " + round_trip.dump());
    require(round_trip.value("response_bytes", 0u) == 4u, "ipc_dispatch returned the wrong response size: " + round_trip.dump());
    require(round_trip.value("response_hex", std::string()) == "0700a1b2",
            "ipc_dispatch returned the wrong echoed payload: " + round_trip.dump());

    // Without the two-key authorization a second tool name must be refused.
    const auto unconfirmed = run_tool(hub, "ipc_dispatch", {{"tag", "rdna2-test-ipc-2"}, {"opcode", 1}});
    require(unconfirmed.value("ok", false) == false, "ipc_dispatch ran without a two-key confirmation");
    require(unconfirmed.value("requires_two_key_confirmation", false),
            "ipc_dispatch did not report the missing two-key confirmation: " + unconfirmed.dump());
}

// compile_and_load_extension: always in the manifest (no feature flag); it
// must reach the compiler stage and fail closed with an explicit reason
// when no compiler is available.
void test_compile_and_load_extension(RuntimeHub & hub) {
    grant_two_key(hub, "compile_and_load_extension", "");

    const auto attempted = run_tool(hub, "compile_and_load_extension",
            {{"name", "rdna2-probe"}, {"cpp_source", R"(extern "C" __declspec(dllexport) int rdna2_ext_entry(const char* in, char* out, size_t cap){ (void)in; const char payload[] = "{\"ok\":true}"; if (cap < sizeof payload) return 1; for (size_t i = 0; i < sizeof payload; ++i) out[i] = payload[i]; return 0; })"}});
    if (!attempted.value("ok", false)) {
        // Fail-closed is acceptable: the compiler may be absent from PATH or
        // its trusted toolchain location may be unconfigured, but the refusal
        // must name a concrete reason rather than fail silently.
        const std::string error = attempted.value("error", std::string());
        require(!error.empty(), "compile_and_load_extension failed without an explicit reason: " + attempted.dump());
        require(error.find("found on PATH") != std::string::npos ||
                error.find("compile") != std::string::npos ||
                error.find("load") != std::string::npos ||
                error.find("toolchain") != std::string::npos,
                "compile_and_load_extension refusal is not a compiler-stage reason: " + attempted.dump());
    }

    // Syntax validation of untrusted source happens inside the isolated
    // compiler stage, never in a host parser. The source below is
    // syntactically invalid C++ but contains no destructive marker, so it must
    // be refused by the compile stage rather than the formal verifier, and it
    // must never produce a loadable artifact. The previous grant was
    // single-use, so a fresh grant is issued here.
    grant_two_key(hub, "compile_and_load_extension", "");
    const auto ast_blocked = run_tool(hub, "compile_and_load_extension",
            {{"name", "rdna2-probe"}, {"cpp_source", "int broken( { return 1; "}});
    require(ast_blocked.value("ok", false) == false, "a syntactically invalid extension source was accepted");
    require(ast_blocked.value("dll_path", std::string()).empty(),
            "the invalid extension source produced a loadable artifact: " + ast_blocked.dump());
    // The isolated compiler rejects the source. Without a configured trusted
    // toolchain (or under host memory pressure) the runtime refuses earlier
    // with its toolchain/admission reason - still fail-closed with no artifact -
    // so those reasons are accepted explicitly rather than making the test
    // depend on the operator environment or free RAM.
    const std::string ast_error = ast_blocked.value("error", std::string());
    require(ast_error.find("compiler") != std::string::npos ||
            ast_error.find("hysteresis") != std::string::npos ||
            ast_error.find("toolchain") != std::string::npos,
            "the invalid extension source was not caught by the isolated compiler stage: " + ast_blocked.dump());
}

// record_audio: must return a bounded, structured result. A machine without a
// capture device must produce a clean refusal, never a hang or a crash.
void test_record_audio(RuntimeHub & hub) {
    const auto res = run_tool(hub, "record_audio", {{"duration_ms", 5}, {"sample_rate", 16000}, {"channels", 1}});
    require(res.contains("ok"), "record_audio did not return a structured result: " + res.dump());
    require(res.contains("sample_count"), "record_audio did not report the captured sample count: " + res.dump());
    require(res.contains("pcm_sha256"), "record_audio did not return a PCM digest: " + res.dump());
    require(res.value("duration_ms", 0) == 5, "record_audio ignored the requested duration: " + res.dump());
}

// spawn_agent: refuses only when no model-backed backend is available, and
// succeeds with one. Both outcomes are asserted to their own invariants. The
// role is a schema: an unknown role is refused before any model work.
void test_spawn_agent(RuntimeHub & hub) {
    const auto unknown = run_tool(hub, "spawn_agent", {{"role", "no-such-role"}, {"prompt", "x"}});
    require(unknown.value("reason_code", std::string()) == "role_unknown",
            "spawn_agent accepted an unknown role: " + unknown.dump());
    require(unknown.at("available_roles").is_array() && unknown.at("available_roles").size() >= 4,
            "spawn_agent did not report the available roles: " + unknown.dump());

    const auto first = run_tool(hub, "spawn_agent", {{"role", "reviewer"}, {"prompt", "review the manifest"}});
    if (!first.value("ok", false)) {
        // No delegated-turn backend installed (this test process loads no
        // model): spawn_agent must refuse as subagent_backend_unavailable —
        // the CPU helper never serves delegated turns, so no other refusal
        // shape is acceptable here.
        const auto reason = first.value("reason_code", std::string());
        require(reason == "subagent_backend_unavailable",
                "spawn_agent refused without reporting the missing sub-agent backend: " + first.dump());
        require(!first.value("error", std::string()).empty(),
                "spawn_agent refused without an explicit error: " + first.dump());
        require(!first.contains("backend"),
                "spawn_agent refusal must not carry a backend label: " + first.dump());
    } else {
        require(first.value("sub_agent_branch_id", std::string()) == "subagent" &&
                first.contains("output"),
                "spawn_agent succeeded without an isolated model-backed result: " + first.dump());
    }

    // A sub-agent backend reply for a role with allowed tools must be a JSON
    // envelope ({"answer": ...} or {"tool": ..., "arguments": ...}), not raw
    // prose: the runtime parses it before accepting the delegated result.
    hub.set_rlm_subcall_handler([](const std::string & prompt, const std::string & slice) -> std::string {
        return nlohmann::json{{"answer", "subagent:" + prompt + ":" + slice}}.dump();
    });
    const auto delegated = run_tool(hub, "spawn_agent",
            {{"role", "reviewer"}, {"prompt", "review the manifest"}, {"context_slice", "ctx"}});
    require(delegated.value("ok", false), "spawn_agent did not run with a registered sub-agent backend: " + delegated.dump());
    require(!delegated.contains("backend"),
            "spawn_agent is a thin delegated-turn entry on the resident model; no backend label may be emitted: " + delegated.dump());
    require(delegated.value("output", std::string()).find("subagent:") == 0 &&
            delegated.value("output", std::string()).find("review the manifest") != std::string::npos,
            "spawn_agent did not return the sub-agent result: " + delegated.dump());
    require(delegated.value("sub_agent_conversation_id", std::string()).find("/subagent/reviewer/") != std::string::npos,
            "spawn_agent did not isolate the sub-agent conversation: " + delegated.dump());
    require(delegated.value("sub_agent_branch_id", std::string()) == "subagent",
            "spawn_agent did not use an isolated sub-agent branch: " + delegated.dump());
}

// fix17-finish1 (A5): Argus engineer reasoning runs on the delegated
// main-model handler installed via set_rlm_subcall_handler — never the CPU
// helper. The handler is resolved at call time, so installing (or clearing)
// it after hub init changes the next step's outcome. Negatives: no handler,
// a throwing handler, and an empty handler reply all refuse honestly inside
// the Argus mutex without killing the process and without any CPU call.
void test_argus_reason_main_model_backend(RuntimeHub & hub) {
    namespace argus = server_argus;
    auto & rt = hub.argus();
    require(rt.is_open(), "argus runtime is not open in the hub fixture");
    server_argus::budgets bounds;
    bounds.max_steps = 8;
    bounds.max_wall_ms = 60000;
    bounds.max_tokens = 1000;
    bounds.allowed_tools = {"repo_search"};
    const auto started = rt.start_mission(argus::role::manager,
            "A5 main-model reason fixture", bounds);
    require(started.ok, "A5 fixture mission did not start: " + started.reason);

    std::string seen_prompt;
    hub.set_rlm_subcall_handler([&seen_prompt](const std::string & prompt, const std::string & slice) {
        seen_prompt = prompt + "|" + slice;
        return std::string("searched via the main model");
    });
    const auto step = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-a5"}});
    require(step.ok, "engineer step refused with a main-model handler installed: " + step.reason);
    require(seen_prompt.find("Argus engineer step") != std::string::npos &&
            seen_prompt.find("repo_search") != std::string::npos,
            "reason prompt did not reach the delegated handler: " + seen_prompt);
    argus::mission view;
    require(rt.get_mission(started.mission_id, view) && view.steps.size() == 1,
            "A5 step was not recorded on the mission");
    require(view.steps[0].output == "searched via the main model",
            "step output is not the delegated handler output: " + view.steps[0].output);
    require(view.steps[0].tokens == 0 && view.tokens_used == 0,
            "handler returns no token count; tokens must stay honestly unknown (0), not estimated");

    // Negative: no handler installed -> honest refusal, no CPU fallback.
    hub.set_rlm_subcall_handler(server_workspace_index::RlmSandbox::LlmSubcallFn{});
    const auto no_handler = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-a5"}});
    require(!no_handler.ok && no_handler.refused &&
            no_handler.reason.find("no main-model reasoning backend installed; load a model first") != std::string::npos,
            "step without a handler must refuse honestly: " + no_handler.reason);

    // Negative: a throwing handler is captured as an error, never propagated
    // into the Argus mutex; the process and the mission survive.
    hub.set_rlm_subcall_handler([](const std::string &, const std::string &) -> std::string {
        throw std::runtime_error("boom-a5");
    });
    const auto throwing = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-a5"}});
    require(!throwing.ok && throwing.refused &&
            throwing.reason.find("main-model reasoning backend failed: boom-a5") != std::string::npos,
            "throwing handler must be captured as a refusal: " + throwing.reason);

    // Negative: an empty handler reply is a refusal, not a fabricated note.
    hub.set_rlm_subcall_handler([](const std::string &, const std::string &) { return std::string(); });
    const auto empty = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-a5"}});
    require(!empty.ok && empty.refused &&
            empty.reason.find("main-model reasoning backend returned no output") != std::string::npos,
            "empty handler reply must refuse: " + empty.reason);

    // Recovery: a working handler serves the next step on the same mission.
    hub.set_rlm_subcall_handler([](const std::string &, const std::string &) {
        return std::string("recovered via the main model");
    });
    const auto recovered = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-a5"}});
    require(recovered.ok, "step did not recover with a restored handler: " + recovered.reason);
    hub.set_rlm_subcall_handler(server_workspace_index::RlmSandbox::LlmSubcallFn{});
}

// fix17-finish2 (A5 router mode): hub-local steps in the ROUTER process have
// no single-model host handler (load_model never runs there). The router
// installs a rich delegated-completion handler instead
// (set_router_delegated_completion): it resolves the resident child model at
// call time and reports real usage tokens. Negatives: handler absent,
// error-returning (no resident model), throwing, and empty-output router
// handlers all refuse honestly; a working handler records its output AND
// its real token count on the step, and spawn_agent delegates through the
// adapter the installer puts into the RLM subcall slot.
// fix17-review item 3: backend clearing lifecycle. Installing a fake
// single-model handler makes spawn_agent work; clearing it must clear the
// RLM subcall and availability (spawn and Argus reason refuse honestly);
// installing the other source (router) works again; clearing one source
// must not clear the other.
void test_backend_clearing_lifecycle(RuntimeHub & hub) {
    using subcall_t = server_workspace_index::RlmSandbox::LlmSubcallFn;
    const auto spawn_ok = [&hub]() {
        const auto r = run_tool(hub, "spawn_agent",
                {{"role", "reviewer"}, {"prompt", "lifecycle probe"}, {"context_slice", "ctx"}});
        return r.value("ok", false);
    };
    hub.set_router_delegated_completion(RuntimeHub::router_completion_fn{});
    hub.set_rlm_subcall_handler(subcall_t{});
    require(!hub.subagent_backend_available(), "no source installed: backend must be unavailable");
    require(!spawn_ok(), "spawn_agent must refuse with no backend installed");

    hub.set_rlm_subcall_handler([](const std::string &, const std::string &) {
        return std::string("single-source answer");
    });
    require(hub.subagent_backend_available(), "single handler installed: backend available");
    require(spawn_ok(), "spawn_agent must work with the single-model handler");

    hub.set_rlm_subcall_handler(subcall_t{});
    require(!hub.subagent_backend_available(),
            "clearing the single handler must clear availability");
    require(!spawn_ok(), "spawn_agent must refuse after the single handler is cleared");

    hub.set_router_delegated_completion(
            [](const std::string &, std::string & output, int64_t & tokens, std::string &) -> bool {
                output = "router-source answer";
                tokens = 1;
                return true;
            });
    require(hub.subagent_backend_available(), "router handler installed: backend available");
    require(spawn_ok(), "spawn_agent must work with the router handler");

    // Clearing the router must not clear a single-model handler installed
    // underneath it: availability stays true and spawn still works via the
    // restored single fn.
    hub.set_rlm_subcall_handler([](const std::string &, const std::string &) {
        return std::string("single-source answer");
    });
    hub.set_router_delegated_completion(RuntimeHub::router_completion_fn{});
    require(hub.subagent_backend_available(),
            "clearing router must not clear the single-model source");
    require(spawn_ok(), "spawn_agent must work via the restored single handler");

    // And symmetrically: clearing the single source while only it remains
    // leaves nothing.
    hub.set_rlm_subcall_handler(subcall_t{});
    require(!hub.subagent_backend_available() && !spawn_ok(),
            "clearing the last source must make spawn_agent refuse again");

    // fix17-review item 4: the injection-site filter helper keeps only
    // allowlisted tools from the fully merged (client+runtime) list.
    const auto merged = RuntimeHub::with_runtime_tools(common_json::array(), false);
    const auto filtered = RuntimeHub::filter_tools_by_allowed(merged, {"spawn_agent"});
    bool saw_spawn = false, saw_other = false;
    for (const auto & tool : filtered) {
        const std::string name = tool.at("function").value("name", std::string());
        if (name == "spawn_agent") saw_spawn = true;
        if (name == "glance") saw_other = true;
    }
    require(saw_spawn && !saw_other && filtered.size() == 1,
            "filter_tools_by_allowed must keep only allowlisted tools from the merged list");
    require(RuntimeHub::filter_tools_by_allowed(merged, {}).size() == merged.size(),
            "empty allowlist must leave the merged list unchanged");

    // fix17-review item 9: stale caller-supplied versions are ignored at
    // execute; fresh live resolution mismatches the recorded binding and
    // refuses BEFORE dispatch (stale, not needs_reconcile).
    const auto recorded = run_tool(hub, "gui_action_memo",
            {{"op", "record"}, {"ui_state_sha256", "ui-stale-fixture"},
             {"history_sha256", "hist-stale-fixture"},
             {"action", {{"tool", "uia_invoke"}, {"args", {{"name", "Save"}}}}},
             {"source_id", "display:0"}, {"visual_version", 999999},
             {"uia_version", 999999}, {"action_state_version", 999999}});
    require(recorded.value("stored", false), "memo record must store: " + recorded.dump());
    const auto executed = run_tool(hub, "gui_action_memo",
            {{"op", "execute"}, {"ui_state_sha256", "ui-stale-fixture"},
             {"history_sha256", "hist-stale-fixture"},
             {"source_id", "display:0"}, {"visual_version", 999999},
             {"uia_version", 999999}, {"action_state_version", 999999}});
    require(!executed.value("auto_executed", true) && !executed.value("dispatched", true) &&
            executed.value("state", std::string()) == "stale",
            "stale-version execute must refuse pre-dispatch as stale: " + executed.dump());
}

void test_argus_reason_router_delegated_backend(RuntimeHub & hub) {
    namespace argus = server_argus;
    auto & rt = hub.argus();
    require(rt.is_open(), "argus runtime is not open in the router-delegated fixture");
    server_argus::budgets bounds;
    bounds.max_steps = 8;
    bounds.max_wall_ms = 60000;
    bounds.max_tokens = 1000;
    bounds.allowed_tools = {"repo_search"};
    const auto started = rt.start_mission(argus::role::manager,
            "A5 router-delegated reason fixture", bounds);
    require(started.ok, "router fixture mission did not start: " + started.reason);

    // Negative: no router handler and no host handler -> the same honest
    // refusal as finish1 (no CPU fallback, no fabricated note).
    hub.set_router_delegated_completion(RuntimeHub::router_completion_fn{});
    hub.set_rlm_subcall_handler(server_workspace_index::RlmSandbox::LlmSubcallFn{});
    const auto absent = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-router"}});
    require(!absent.ok && absent.refused &&
            absent.reason.find("no main-model reasoning backend installed; load a model first") != std::string::npos,
            "step with no router handler must refuse honestly: " + absent.reason);

    // Negative: router handler refuses (no resident model loaded).
    hub.set_router_delegated_completion(
            [](const std::string &, std::string &, int64_t &,
                    std::string & error) -> bool {
                error = "no resident model loaded in router; load a model first";
                return false;
            });
    const auto no_resident = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-router"}});
    require(!no_resident.ok && no_resident.refused &&
            no_resident.reason.find("engineer reasoning failed: no resident model loaded in router; load a model first") != std::string::npos,
            "router refusal must reach the step verbatim: " + no_resident.reason);

    // Negative: a throwing router handler is captured, never propagated.
    hub.set_router_delegated_completion(
            [](const std::string &, std::string &, int64_t &, std::string &) -> bool {
                throw std::runtime_error("boom-router");
            });
    const auto throwing = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-router"}});
    require(!throwing.ok && throwing.refused &&
            throwing.reason.find("router-delegated reasoning backend failed: boom-router") != std::string::npos,
            "throwing router handler must be captured as a refusal: " + throwing.reason);

    // Negative: empty output is a refusal and charges no tokens.
    hub.set_router_delegated_completion(
            [](const std::string &, std::string & output, int64_t & tokens, std::string &) -> bool {
                output.clear();
                tokens = 7;
                return true;
            });
    const auto empty = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-router"}});
    require(!empty.ok && empty.refused &&
            empty.reason.find("router-delegated reasoning backend returned no output") != std::string::npos,
            "empty router reply must refuse: " + empty.reason);

    // Success: prompt reaches the router handler, output is recorded, and
    // the REAL token count comes back (not the host path's honest zero).
    // Delegation identity (STEP 3): reason_ has no /tools scope, so the hub
    // wrapper must establish the lease explicitly (default/argus/main);
    // the router handler must observe exactly that identity.
    std::string seen_prompt;
    server_memory_archive::identity seen_owner;
    hub.set_router_delegated_completion(
            [&seen_prompt, &seen_owner](const std::string & prompt, std::string & output,
                    int64_t & tokens, std::string &) -> bool {
                seen_prompt = prompt;
                seen_owner = server_delegation_scope::current;
                output = "router searched via the resident model";
                tokens = 42;
                return true;
            });
    const auto step = rt.step(argus::role::engineer, started.mission_id, "repo_search",
            {{"query", "argus-router"}});
    require(step.ok, "engineer step refused with a router handler installed: " + step.reason);
    require(seen_prompt.find("Argus engineer step") != std::string::npos &&
            seen_prompt.find("repo_search") != std::string::npos,
            "reason prompt did not reach the router handler: " + seen_prompt);
    require(seen_owner.profile_id == "default" && seen_owner.conversation_id == "argus" &&
            seen_owner.branch_id == "main",
            "Argus reason_ must establish delegation identity default/argus/main, got " +
            seen_owner.profile_id + "/" + seen_owner.conversation_id + "/" + seen_owner.branch_id);
    require(!server_delegation_scope::current,
            "delegation lease must be restored after the reason_ call");
    argus::mission view;
    require(rt.get_mission(started.mission_id, view) && view.steps.size() == 1,
            "router step was not recorded on the mission");
    require(view.steps[0].output == "router searched via the resident model",
            "step output is not the router handler output: " + view.steps[0].output);
    require(view.steps[0].tokens == 42 && view.tokens_used == 42,
            "router handler token count must be recorded as reported (42), not dropped to 0");

    // spawn_agent on the router hub delegates through the adapter the
    // installer puts into the RLM subcall slot (the /tools-on-router path).
    // The execute_tool lease (rdna2/conv-extended-tools/main from run_tool)
    // must reach the router handler unchanged — the adapter preserves an
    // existing caller scope and only establishes its own when absent.
    server_memory_archive::identity spawn_owner;
    hub.set_router_delegated_completion(
            [&spawn_owner](const std::string & prompt, std::string & output, int64_t & tokens,
                    std::string &) -> bool {
                spawn_owner = server_delegation_scope::current;
                output = nlohmann::json{{"answer",
                        "router-spawn:" + prompt}}.dump();
                tokens = 3;
                return true;
            });
    const auto delegated = run_tool(hub, "spawn_agent",
            {{"role", "reviewer"}, {"prompt", "review via router"}, {"context_slice", "ctx"}});
    require(delegated.value("ok", false),
            "spawn_agent did not delegate through the router adapter: " + delegated.dump());
    require(spawn_owner.profile_id == "rdna2" &&
            spawn_owner.conversation_id == "conv-extended-tools" &&
            spawn_owner.branch_id == "main",
            "spawn_agent delegation must inherit the execute_tool scope, got " +
            spawn_owner.profile_id + "/" + spawn_owner.conversation_id + "/" + spawn_owner.branch_id);
    require(delegated.value("output", std::string()).find("router-spawn:") == 0 &&
            delegated.value("output", std::string()).find("review via router") != std::string::npos,
            "spawn_agent did not return the router handler result: " + delegated.dump());

    hub.set_router_delegated_completion(RuntimeHub::router_completion_fn{});
    hub.set_rlm_subcall_handler(server_workspace_index::RlmSandbox::LlmSubcallFn{});
}

// Designated board evaluator: a user-designated model (signal field, else
// LLAMA_RUNTIME_BOARD_EVALUATOR_MODEL) picks the winner through the board
// model host; undesignated, unavailable, or an invalid reply all leave the
// agreement selection standing with the failure recorded — never a garbage
// pick, never the CPU helper.
class fake_evaluator_board_host : public server_runtime_hub::board_model_host {
public:
    std::map<std::string, std::string> answers;
    std::string evaluator_reply;
    bool evaluator_load_ok = true;
    std::vector<std::string> list_models() const override {
        return {"member-a", "member-b", "member-c", "evaluator-x"};
    }
    bool load(const std::string & name, std::string & error) override {
        if (name == "evaluator-x" && !evaluator_load_ok) {
            error = "scripted evaluator load failure";
            return false;
        }
        return true;
    }
    bool unload(const std::string &, std::string &) override { return true; }
    std::string last_evaluator_prompt;
    bool generate(const std::string & name, const std::string & prompt, std::string & output, std::string &) override {
        if (name == "evaluator-x") { last_evaluator_prompt = prompt; output = evaluator_reply; return true; }
        const auto it = answers.find(name);
        output = it == answers.end() ? std::string() : it->second;
        return true;
    }
};

void test_board_designated_evaluator(RuntimeHub & hub, const std::filesystem::path & workspace) {
    const auto model_file = [&](const std::string & name, size_t bytes) {
        const auto path = workspace / name;
        write_file(path, std::string(bytes, 'x'));
        std::string shown = path.u8string();
        std::replace(shown.begin(), shown.end(), '\\', '/');
        return shown;
    };
    const std::string catalogue_path = (workspace / "board-evaluator-catalogue.json").u8string();
    {
        std::ofstream out(catalogue_path);
        out << "{\"models\":["
            << "{\"model_id\":\"member-a\",\"ini\":{\"model\":\"" << model_file("member-a.gguf", 3000) << "\",\"c\":\"4096\"}},"
            << "{\"model_id\":\"member-b\",\"ini\":{\"model\":\"" << model_file("member-b.gguf", 2000) << "\",\"c\":\"4096\"}},"
            << "{\"model_id\":\"member-c\",\"ini\":{\"model\":\"" << model_file("member-c.gguf", 1000) << "\",\"c\":\"4096\"}}"
            << "]}";
    }
    fake_evaluator_board_host host;
    host.answers = {
        {"member-a", "the cat sat on the mat"},
        {"member-b", "the cat sat on a mat"},
        {"member-c", "quantum chromodynamics confines quarks"},
    };
    hub.set_board_model_host(&host);
    set_env("LLAMA_RUNTIME_BOARD_EVALUATOR_MODEL", "");
    server_runtime_hub::board_signal signal;
    signal.reason = "unit";
    signal.conversation_id = "board-evaluator-conv";
    signal.branch_id = "main";

    // Undesignated: agreement stands (member-a/member-b agree, member-c does not).
    auto decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "agreement",
            "undesignated board must keep agreement basis: " + decision.selection_basis);
    require(decision.selected_member == "member-a",
            "undesignated board must keep the agreement winner: " + decision.selected_member);
    require(decision.evaluator_model.empty() && decision.evaluator_error.empty(),
            "undesignated board must not record an evaluator");

    // Designated via the signal field: evaluator picks candidate 3, against agreement.
    signal.evaluator_model = "evaluator-x";
    host.evaluator_reply = "3 - the quantum answer is the only one that is actually correct.";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "designated_model",
            "designated evaluator pick must set designated_model basis: " + decision.selection_basis);
    require(decision.selected_member == "member-c",
            "designated evaluator pick must select its candidate: " + decision.selected_member);
    require(decision.helper_choice == 3,
            "designated evaluator pick must fill helper_choice for compat readers");
    require(decision.helper_verdict.find("quantum") != std::string::npos,
            "designated evaluator reason must fill helper_verdict for compat readers: " + decision.helper_verdict);
    require(decision.evaluator_model == "evaluator-x" && decision.evaluator_error.empty(),
            "designated evaluator success must record the model and no error");

    // Designated but unavailable: load fails, agreement stands, error recorded.
    host.evaluator_load_ok = false;
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "agreement" && decision.selected_member == "member-a",
            "unavailable evaluator must leave the agreement selection standing");
    require(decision.evaluator_model == "evaluator-x" && !decision.evaluator_error.empty(),
            "unavailable evaluator must record model and error");
    host.evaluator_load_ok = true;

    // Negative: out-of-range pick (99 of 3) is invalid — agreement stands.
    host.evaluator_reply = "99 - trust me, candidate ninety-nine.";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "agreement" && decision.selected_member == "member-a",
            "out-of-range evaluator pick must never become a garbage selection");
    require(!decision.evaluator_error.empty(),
            "invalid evaluator reply must record evaluator_error");

    // Negative: no candidate number at all — agreement stands.
    host.evaluator_reply = "no candidate stands out to me.";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "agreement" && decision.selected_member == "member-a",
            "numberless evaluator reply must leave agreement standing");
    require(!decision.evaluator_error.empty(),
            "numberless evaluator reply must record evaluator_error");

    // fix17-review item 2: anchored strict parse. Signs, decimals, and
    // prose-embedded digits are rejected (agreement stands); a leading
    // integer followed by whitespace/delimiter or end-of-reply is valid.
    signal.evaluator_model = "evaluator-x";
    set_env("LLAMA_RUNTIME_BOARD_EVALUATOR_MODEL", "");
    for (const char * bad : {"-1", "1.5", "candidate 2", "", "+2 - signed"}) {
        host.evaluator_reply = bad;
        decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
        require(decision.selection_basis == "agreement" && decision.selected_member == "member-a" &&
                !decision.evaluator_error.empty(),
                std::string("invalid evaluator reply must leave agreement standing: '") + bad + "'");
    }
    host.evaluator_reply = "2 - ok";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "designated_model" && decision.selected_member == "member-b",
            "'2 - ok' must parse as candidate 2");
    host.evaluator_reply = " 3 why";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "designated_model" && decision.selected_member == "member-c",
            "leading-whitespace '3 why' must parse as candidate 3");
    host.evaluator_reply = "1";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "designated_model" && decision.selected_member == "member-a",
            "bare '1' at end-of-reply must parse as candidate 1");

    // fix17-review item 2 (owner correction): no clip — a candidate answer
    // longer than the old 4096-char bound reaches the evaluator in full.
    host.answers["member-a"] = std::string(5000, 'a') + "TAILMARKER";
    host.evaluator_reply = "1 - full answer seen";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "designated_model",
            "evaluator must still decide with a >4096-char candidate");
    require(host.last_evaluator_prompt.find("TAILMARKER") != std::string::npos &&
            host.last_evaluator_prompt.find(std::string(5000, 'a')) != std::string::npos,
            "evaluator prompt must carry the full candidate answer (no clip)");
    host.answers["member-a"] = "the cat sat on the mat";

    // Designated via the environment (consistent with LLAMA_RUNTIME_BOARD_MODELS).
    signal.evaluator_model.clear();
    set_env("LLAMA_RUNTIME_BOARD_EVALUATOR_MODEL", "evaluator-x");
    host.evaluator_reply = "2 - the middle answer states the mechanism best.";
    decision = hub.run_board(signal, "Pick the correct physics statement.", catalogue_path, 3);
    require(decision.selection_basis == "designated_model" && decision.selected_member == "member-b",
            "env-designated evaluator pick must select its candidate: " + decision.selection_basis +
            "/" + decision.selected_member);
    set_env("LLAMA_RUNTIME_BOARD_EVALUATOR_MODEL", "");
    hub.set_board_model_host(nullptr);
}

// 1170: a tool activated from a signed capability pack is a real runtime tool
// and is callable through the dispatcher, by bare or qualified name.
void test_pack_tools(RuntimeHub & hub, const std::filesystem::path & workspace) {
    const std::string key = "extended-tools-pack-key";
    set_env("LLAMA_CAPABILITY_PACK_KEY", key);
    // The hub's own data directory is authoritative (it may be a subdirectory
    // of the db dir passed to ensure_initialized).
    const auto packs_root = std::filesystem::path(hub.runtime_data_dir()) / "capability-packs";
    std::error_code ignored;
    std::filesystem::remove_all(packs_root, ignored);
    const auto staged = workspace / "pack-staged";
    const std::string script =
            "import json, sys\n"
            "with open(sys.argv[1], encoding='utf-8') as fh:\n"
            "    args = json.load(fh)\n"
            "print(json.dumps({'echo': args.get('value', ''), 'tool': 'echo'}))\n";
    write_file(staged / "tools" / "echo.py", script);

    server_capability_pack::manifest manifest;
    manifest.name = "ext-pack";
    manifest.version = "1.0.0";
    manifest.created_at = "2026-12-18T00:00:00Z";
    std::ifstream in(staged / "tools" / "echo.py", std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    manifest.files.push_back({"tools/echo.py", "tool",
            hash_sha256_hex(bytes.data(), bytes.size()), bytes.size()});
    require(server_capability_pack::sign_manifest(manifest, key), "could not sign the test pack");

    server_capability_pack::store store(packs_root.string(), key);
    std::string error;
    const auto installed = store.install(staged.u8string(), manifest);
    require(installed.ok, "capability pack install failed: " + installed.error);
    require(store.activate("ext-pack", "1.0.0", &error), "capability pack activation failed: " + error);
    require(store.active_version("ext-pack") == "1.0.0", "the test store lost its activation");
    const auto applied = hub.apply_capability_pack("ext-pack");
    require(applied.value("tools", 0) == 1, "the active pack did not expose its tool: " + applied.dump() +
            " store_root=" + store.status().at("packs_root").dump() +
            " hub_dir=" + hub.runtime_data_dir());

    const auto called = hub.execute_tool("rdna2", "conv-extended-tools", "main", "echo",
            {{"value", "pack-live"}}, true);
    require(called.value("ok", false), "pack tool was not callable through the dispatcher: " + called.dump());
    require(called.value("pack", std::string()) == "ext-pack", "pack tool did not report its pack");
    const auto & receipt = called.at("receipt");
    require(receipt.value("exit_code", -1) == 0, "pack tool script failed: " + called.dump());
    require(receipt.at("output").get<std::string>().find("pack-live") != std::string::npos,
            "pack tool did not receive its arguments: " + called.dump());

    const auto qualified = hub.execute_tool("rdna2", "conv-extended-tools", "main", "ext-pack/echo",
            {{"value", "qualified"}}, true);
    require(qualified.value("ok", false), "qualified pack tool name did not dispatch: " + qualified.dump());
    const auto unknown = hub.execute_tool("rdna2", "conv-extended-tools", "main", "no-such-pack-tool",
            {{"value", "x"}}, true);
    require(!unknown.value("ok", false), "an unknown pack tool was accepted");
}

// Tier 3D: read-only telemetry, game-mode backoff and the advisory steering
// label must be present on the public runtime endpoints.
void test_tier3d_telemetry(RuntimeHub & hub) {
    const auto status = http_get(hub, "status");
    require(status.contains("preflight"), "runtime status does not expose the preflight telemetry");
    const auto & preflight = status.at("preflight");
    require(preflight.value("schema", std::string()) == "runtime_preflight_telemetry_v1",
            "preflight telemetry has the wrong schema");
    require(preflight.at("memory").contains("available_phys_bytes"), "preflight telemetry has no memory block");
    require(preflight.at("vram").contains("local_budget_bytes"), "preflight telemetry has no VRAM block");
    require(preflight.at("dvfs").contains("phase"), "preflight telemetry has no DVFS block");
    require(preflight.contains("game_mode"), "preflight telemetry has no game-mode block");
    require(preflight.at("privileged_operations").contains("gpu_clock_write"),
            "preflight telemetry does not report privileged host operations");
    require(!preflight.at("privileged_operations").at("gpu_clock_write").value("available", true),
            "gpu clock write must be reported as unavailable");
    require(preflight.at("privileged_operations").at("process_suspend").value("available", true) == false,
            "process suspension must be reported as unavailable");

    require(status.contains("guard_decisions"), "runtime status does not expose the recent guard decisions");
    require(status.at("guard_decisions").is_array(), "guard decisions are not an array");
    require(status.contains("runtime_tool_policy"), "runtime status does not expose the runtime tool policy");
    require(status.contains("scheduling_backoff"), "runtime status does not expose the scheduling backoff state");

    const auto telemetry = http_get(hub, "telemetry");
    require(telemetry.contains("game_mode"), "runtime telemetry has no game-mode block");
    require(telemetry.contains("cascade_recommended_tier"), "runtime telemetry has no cascade routing recommendation");
    require(telemetry.contains("guard_decisions"), "runtime telemetry does not expose the guard decisions");
    require(telemetry.contains("preflight"), "runtime telemetry does not expose the preflight snapshot");

    // The game-mode backoff evaluation must be self-describing.
    const auto backoff = hub.evaluate_scheduling_backoff();
    require(backoff.value("schema", std::string()) == "runtime_scheduling_backoff_v1",
            "scheduling backoff has the wrong schema");
    require(backoff.contains("backoff_optional_work"), "scheduling backoff has no optional-work decision");
    const auto cached = hub.scheduling_backoff_snapshot();
    require(cached.value("evaluated", false), "the cached scheduling backoff was never evaluated");

    // Activation steering must be labelled advisory only.
    const auto steer = http_post(hub, "steer", {{"model_tag", "default"}, {"task_tag", "tool_calling"}, {"hidden_state", {0.0f, 0.0f, 0.0f}}});
    require(steer.value("advisory_only", false), "steering is not labelled advisory only");
    require(steer.value("tensor_hook_applied", true) == false, "steering claims a tensor hook was applied");
}

// Tier 3A: the live decode-step integration must observe the live trajectory,
// detect a repeated decision state, and compute the deterministic tool-call
// envelope suffix.
void test_live_decode_step(RuntimeHub & hub) {
    RuntimeHub::DecodeStepInput input;
    input.token              = 42;
    input.candidate_logits   = {4.0f, 3.5f, 3.0f, 1.0f, 0.5f};
    input.state_key          = "prefix-hash-1:0";
    input.partial_output     = "{\"name\":\"read_file\"";
    input.speculation_active = true;

    const auto first = hub.on_decode_step(input);
    require(first.observed, "the live decode step was not observed");
    require(first.entropy_nats > 0.0, "the live decode step reported no entropy");
    require(first.kept_tokens > 0, "the live decode step retained no top-H candidate");
    require(first.can_fast_forward, "the live decode step did not detect the deterministic tool envelope");
    require(first.fast_forward_suffix == ",\"arguments\":{",
            "the live decode step computed the wrong envelope suffix: " + first.fast_forward_suffix);

    const auto second = hub.on_decode_step(input);
    require(second.decision_memo_hit, "the live decision memo did not report the repeated state");
    require(second.lookahead_ngrams >= first.lookahead_ngrams,
            "the live trajectory buffer did not observe the generated token");
}

// Tier 1/2: the live agent orchestration budget must bound the number of tool
// rounds a single scope may consume.
void test_agent_orchestration_budget(RuntimeHub & hub) {
    const std::string scope = "conv-budget-scope";
    hub.begin_agent_orchestration(scope, 3, 300000);
    for (int i = 0; i < 3; ++i) {
        std::string reason;
        require(hub.agent_orchestration_step_allowed(scope, &reason),
                "the agent orchestration budget refused step " + std::to_string(i) + ": " + reason);
    }
    std::string reason;
    require(!hub.agent_orchestration_step_allowed(scope, &reason),
            "the agent orchestration budget did not refuse the fourth step");
    require(!reason.empty(), "the refused agent orchestration step did not report a reason");
    require(hub.agent_orchestration_steps_used(scope) == 3,
            "the agent orchestration step counter is wrong");
    hub.agent_orchestration_finish(scope);
    require(hub.agent_orchestration_steps_used(scope) == 0,
            "the agent orchestration scope was not released");
}

// Tier 1: the reasoning-trace pruner and the context knapsack must bound
// their inputs.
void test_pruning_and_packing(RuntimeHub & hub) {
    std::vector<server_agent_safety::CoTPrunerMGP::cot_step> steps;
    steps.push_back({"thought", "a", 0.9, 100});
    steps.push_back({"filler", "b", 0.1, 100});
    steps.push_back({"conclusion", "c", 0.8, 100});
    const auto retained = hub.prune_reasoning_trace(steps, 150);
    require(!retained.empty(), "the reasoning trace pruner retained nothing");
    size_t retained_tokens = 0;
    for (const auto & step : retained) {
        retained_tokens += step.tokens;
    }
    require(retained_tokens <= 150, "the reasoning trace pruner exceeded its token budget");

    std::vector<server_memory_intel::context_candidate> candidates;
    for (int i = 0; i < 8; ++i) {
        server_memory_intel::context_candidate candidate;
        candidate.id      = "c" + std::to_string(i);
        candidate.role    = "fact";
        candidate.content = "content";
        candidate.tokens  = 100;
        candidate.value   = (i % 2 == 0) ? 1.0 : 0.1;
        candidates.push_back(std::move(candidate));
    }
    const auto packed = hub.pack_live_context(candidates, 250);
    require(packed.total_tokens <= 250, "the context knapsack exceeded its token budget");
    require(!packed.selected.empty(), "the context knapsack selected nothing");
}

// Tier 1: the live secret redaction must return a usable prompt tail.
void test_secret_redaction(RuntimeHub & hub) {
    const std::string text = "operator note: alpha beta gamma";
    const std::string redacted = hub.redact_secrets_for_prompt("rdna2", "conv-redact", "main", text);
    require(!redacted.empty(), "the secret redaction returned an empty prompt tail");
    require(redacted.find("alpha") != std::string::npos,
            "the secret redaction removed content that is not a stored secret: " + redacted);
}

// Tier 3A: the NanoSpec active vocabulary, the KnapSpec draft-layer budget and
// the SPORK speculative tool-call tracker must all be reachable from the live
// path.
void test_speculative_helper_wiring(RuntimeHub & hub) {
    RuntimeHub::DecodeStepInput input;
    input.token              = 7;
    input.candidate_logits   = {3.0f, 2.0f, 1.0f, 0.5f};
    input.state_key          = "prefix-hash-2:0";
    input.speculation_active = true;

    const auto report = hub.on_decode_step(input);
    require(report.active_vocab_size > 0, "the live decode step produced no NanoSpec active vocabulary");
    require(report.kept_draft_layers <= report.draft_tokens || report.draft_tokens == 0,
            "the live KnapSpec layer budget exceeded the observed draft size");
    require(report.draft_budget_ms >= 0.0, "the live KnapSpec layer budget reported no cost");

    require(hub.register_speculative_tool_call("call-1", "read_file", "{}", "{}"),
            "the live speculative tool call was not registered");
    require(hub.speculative_tool_call_count() >= 1, "the speculative tool call tracker is empty");
    std::string reason;
    require(hub.commit_speculative_tool_call("call-1", "{}", "{}", &reason),
            "the live speculative tool call was not committed: " + reason);
    require(!hub.commit_speculative_tool_call("call-1", "{}", "{}", &reason),
            "a repeated speculative tool call commit was accepted");
}

// Tier 3A: the per-token cost of the live decode-step integration. The number
// is printed so it can be compared against the measured decode step time of the
// target runtime. An idle step (every feature off) must stay a near no-op, and
// the default configuration must not multiply that cost.
void test_decode_step_cost(RuntimeHub & hub) {
    RuntimeHub::DecodeStepInput input;
    input.token            = 11;
    input.candidate_logits = {3.0f, 2.5f, 2.0f, 1.5f, 1.0f, 0.5f};
    input.state_key        = "prefix-hash-3:0";
    input.partial_output   = "{\"name\":\"read_file\"";

    auto measure = [&]() {
        const size_t iterations = 2000;
        const auto started = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iterations; ++i) {
            input.token = static_cast<int32_t>(i & 0x7f);
            hub.on_decode_step(input);
        }
        const auto finished = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(finished - started).count() /
                static_cast<double>(iterations);
    };

    const auto names = hub.features().names();
    for (const auto & name : names) {
        http_post(hub, "features", {{"name", name}, {"enabled", false}});
    }
    const double us_idle = measure();
    for (const auto & name : names) {
        http_post(hub, "features", {{"name", name}, {"enabled", true}});
    }
    const double us_default = measure();
    std::cout << "[MEASURED] live decode-step integration cost: idle " << us_idle
              << " us/token, defaults " << us_default << " us/token\n";
    require(us_idle <= 1.0, "an idle decode step is not a no-op");
    require(us_default <= 25.0, "the default decode step costs more than 25 us per token");
}

// Tier 3A (SPORK): a complete envelope in the partial output starts an early
// dispatch, and the finished result is reused only for the exact arguments.
void test_spork_early_dispatch(RuntimeHub & hub) {
    // The heuristic probe is covered here; the exact streaming dispatcher,
    // which owns early execution when enabled (the default), is turned off
    // for the duration.
    struct streaming_off {
        server_feature_registry::registry & features;
        std::string error;
        explicit streaming_off(server_feature_registry::registry & f) : features(f) {
            features.patch("streaming_tool_execution", {{"enabled", false}}, error);
        }
        ~streaming_off() {
            features.patch("streaming_tool_execution", {{"enabled", true}}, error);
        }
    } streaming_guard(hub.features());
    const std::string partial =
            "I will inspect the workspace. <tool_call>{\"name\":\"repo_symbols\",\"arguments\":{\"pattern\":\"steering\"}}</tool_call>";
    const bool started = hub.maybe_early_dispatch("rdna2", "conv-spork", "main", partial);
    require(started, "the SPORK probe did not start an early dispatch for a complete envelope");

    // A second identical envelope must not start a duplicate dispatch.
    require(!hub.maybe_early_dispatch("rdna2", "conv-spork", "main", partial),
            "the SPORK probe started a duplicate early dispatch");

    // Identity is part of the key: another conversation must not consume it.
    nlohmann::json foreign_early;
    std::string foreign_reason;
    require(!hub.take_early_result("rdna2", "conv-other", "main", "repo_symbols",
                    "{\"pattern\":\"steering\"}", foreign_early, foreign_reason),
            "an early dispatch leaked across conversations");

    // Poll for the worker (a real index query takes a moment), then consume the
    // exact-argument result.
    nlohmann::json early;
    std::string reason;
    bool reused = false;
    for (int attempt = 0; attempt < 400 && !reused; ++attempt) {
        reused = hub.take_early_result("rdna2", "conv-spork", "main", "repo_symbols",
                "{\"pattern\":\"steering\"}", early, reason);
        if (!reused && reason.find("still running") == std::string::npos) break;
        if (!reused) std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    require(reused, "the finished early dispatch was not reused: " + reason);

    // Different arguments must never reuse it.
    require(!hub.take_early_result("rdna2", "conv-spork", "main", "repo_symbols",
                    "{\"pattern\":\"different\"}", early, reason),
            "the early dispatch was reused for different arguments");

    // Cancelling an identity refuses its unconsumed dispatch to the request
    // that owned it, and cancel is scoped (other identities are unaffected).
    require(hub.maybe_early_dispatch("rdna2", "conv-cancel", "main", partial),
            "cancel fixture did not start an early dispatch");
    hub.cancel_early_dispatches("rdna2", "conv-cancel", "main");
    require(!hub.take_early_result("rdna2", "conv-cancel", "main", "repo_symbols",
                    "{\"pattern\":\"steering\"}", early, reason),
            "a cancelled early dispatch was still consumed");
    require(reason.find("cancel") != std::string::npos,
            "cancellation reason was not reported: " + reason);

    const auto stats = hub.early_dispatch_stats();
    require(stats.value("dispatched", 0) >= 1, "the SPORK statistics recorded no dispatch");
    require(stats.value("reused", 0) >= 1, "the SPORK statistics recorded no reuse");
}

// 1178 - the exact streaming dispatcher through its real hub consumer:
// submit at argument close, exactly-once consume, identity-scoped dedupe,
// cancellation at request release and the receipt.
void test_streaming_tool_early_execution(RuntimeHub & hub) {
    std::atomic<int> executions{0};
    hub.set_server_tool_executor([&executions](const std::string & name, const nlohmann::json & args) {
        const int n = ++executions;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return nlohmann::json{{"tool", name}, {"path", args.value("path", std::string())}, {"run", n}};
    });
    const std::string profile = "rdna2";
    const std::string branch  = "main";
    const nlohmann::json args = {{"path", "early.txt"}};

    // The call is submitted the moment its argument JSON closes.
    require(hub.submit_early_call(profile, "conv-1178", branch, "call-1178-a", "read_file", args),
            "submit_early_call refused a read-only call");
    // A duplicate submit observes the existing dispatch, it does not queue a second run.
    require(hub.submit_early_call(profile, "conv-1178", branch, "call-1178-a", "read_file", args),
            "a duplicate submit was refused instead of deduplicated");

    nlohmann::json out;
    std::string reason;
    require(hub.consume_early_call(profile, "conv-1178", branch, "read_file", args, out, reason, 5000),
            "the finished early result was not consumed: " + reason);
    require(out.value("run", 0) == 1, "the consumed result came from a different execution");
    require(executions.load() == 1, "the duplicate submit executed the tool twice");
    require(!hub.consume_early_call(profile, "conv-1178", branch, "read_file", args, out, reason, 0),
            "the early result was consumed twice");

    // Identity is part of the execution identity: another conversation runs
    // its own execution and can never see the first result.
    require(hub.submit_early_call(profile, "conv-1178-other", branch, "call-1178-b", "read_file", args),
            "submit for a second conversation was refused");
    require(hub.consume_early_call(profile, "conv-1178-other", branch, "read_file", args, out, reason, 5000),
            "the second conversation did not consume its own result: " + reason);
    require(out.value("run", 0) == 2, "the second conversation saw a foreign result");
    require(!hub.consume_early_call(profile, "conv-1178", branch, "read_file",
                    {{"path", "other.txt"}}, out, reason, 0),
            "different arguments consumed an early result");

    // Cancellation at request release drops unconsumed work. The worker
    // publishes the cancelled state asynchronously, so the receipt is polled.
    const nlohmann::json cancel_args = {{"path", "cancel.txt"}};
    require(hub.submit_early_call(profile, "conv-1178-cancel", branch, "call-1178-c", "read_file", cancel_args),
            "submit for the cancellation fixture was refused");
    hub.cancel_early_calls(profile, "conv-1178-cancel", branch);
    require(!hub.consume_early_call(profile, "conv-1178-cancel", branch, "read_file", cancel_args, out, reason, 0),
            "a cancelled early dispatch was still consumed");
    for (int attempt = 0; attempt < 100 && hub.streaming_tool_stats().value("cancelled", 0) < 1; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // The receipt reports the executions and consumptions above. A duplicate
    // submit is suppressed by the hub's identity index, so the dispatcher's
    // own deduplicated counter stays at zero here; the guarantee is the single
    // execution observed above.
    const auto receipt = hub.streaming_tool_stats();
    require(receipt.value("submitted", 0) >= 3, "the receipt recorded fewer submissions than happened");
    require(receipt.value("executed", 0) >= 2, "the receipt recorded fewer executions than happened");
    require(receipt.value("consumed", 0) >= 2, "the receipt recorded fewer consumptions than happened");
    require(receipt.value("cancelled", 0) >= 1, "the receipt recorded no cancellation");
    std::cout << "[MEASURED] 1178 receipt: " << receipt.dump() << "\n";

    // Joins the worker and drops the test executor and pending index entries.
    hub.shutdown_streaming_tools();
}

// 1177 - hooks are wired into the live tool dispatch, not only the HTTP op:
// an enabled pre_tool hook refuses the call before it runs, and a post_tool
// hook observes the finished call.
void test_hook_bus_live_path(RuntimeHub & hub) {
    const std::string powershell = std::string(std::getenv("SystemRoot") ? std::getenv("SystemRoot") : "C:\\Windows") +
            "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
    const std::string cwd = hub.hook_bus().workspace_root();
    require(!cwd.empty(), "the hook bus has no workspace root");

    std::string error;
    server_hook_bus::hook_spec deny;
    deny.id = "live-deny";
    deny.ev = server_hook_bus::event::pre_tool;
    deny.enabled = true;
    deny.cwd = cwd;
    deny.command = {powershell, "-NoProfile", "-NonInteractive", "-Command",
            "Write-Output '{\"decision\":\"deny\",\"reason\":\"live-test\"}'"};
    require(hub.hook_bus().register_hook(deny, &error), "pre_tool hook registration failed: " + error);
    const auto denied = run_tool(hub, "hw_telemetry", {});
    require(denied.value("isError", false) &&
                    denied.value("error", std::string()).find("hook_denied") != std::string::npos,
            "the live pre_tool hook did not refuse the call: " + denied.dump());
    require(hub.hook_bus().remove_hook("live-deny"), "pre_tool hook removal failed");
    // A null argument object (an omitted args field) is the empty object, not
    // a crash: this call also covers that normalization.
    const auto again = run_tool(hub, "hw_telemetry", {});
    require(!again.value("isError", false), "the tool stayed refused after the hook was removed");

    server_hook_bus::hook_spec observe;
    observe.id = "live-post";
    observe.ev = server_hook_bus::event::post_tool;
    observe.enabled = true;
    observe.cwd = cwd;
    observe.command = {powershell, "-NoProfile", "-NonInteractive", "-Command",
            "$null=[Console]::In.ReadToEnd(); Write-Output '{\"decision\":\"allow\"}'"};
    require(hub.hook_bus().register_hook(observe, &error), "post_tool hook registration failed: " + error);
    const auto observed = run_tool(hub, "hw_telemetry", {});
    require(observed.contains("hook_post_tool") && observed["hook_post_tool"].value("allow", false),
            "the live post_tool hook did not observe the call: " + observed.dump());
    require(hub.hook_bus().remove_hook("live-post"), "post_tool hook removal failed");

    const auto status = hub.hook_bus().status();
    require(status.value("runs", uint64_t(0)) >= 2, "the hook bus recorded no live runs");
}

// 1166 - instruction files named in the feature config are compiled into
// sourced rules automatically, and the compiled check runs before a tool call.
void test_standing_orders_auto_source(RuntimeHub & hub, const std::filesystem::path & workspace) {
    const auto orders_file = workspace / "auto-standing-orders.md";
    write_file(orders_file, "Never push to a remote.\nAlways answer briefly.\n");
    const std::string source_id = "file:" + orders_file.u8string();
    http_post(hub, "features", {
        {"name", "standing_orders"},
        {"config", {{"source_paths", nlohmann::json::array({orders_file.u8string()})}}},
    });
    bool found_push = false;
    bool found_advisory = false;
    for (const auto & rule : hub.standing_orders().rules()) {
        if (rule.source.source_id != source_id) continue;
        if (rule.family == server_standing_orders::rule_family::block_push) {
            found_push = true;
            require(rule.state == server_standing_orders::enforcement::enforced,
                    "the compiled push rule is not enforced");
            require(rule.verbatim.rfind("Never push to a remote", 0) == 0,
                    "the rule is not the verbatim source span: " + rule.verbatim);
        }
        if (rule.family == server_standing_orders::rule_family::advisory) found_advisory = true;
    }
    require(found_push, "no compiled push rule from the configured instruction file");
    require(found_advisory, "the unrecognized instruction was not kept as advisory");

    // The live dispatch refuses a matching call before it runs (the action is
    // the harmless session listing, so an unblocked call could not push).
    const auto blocked = run_tool(hub, "pty_exec", {{"action", "list"}, {"command", "git push origin main"}});
    require(blocked.value("isError", false), "the compiled standing order did not block the call");
    require(blocked.dump().find("standing_order_violation") != std::string::npos,
            "the refusal carried no standing-order receipt: " + blocked.dump());

    // Removing the path drops its sources and rules again.
    http_post(hub, "features", {
        {"name", "standing_orders"}, {"config", {{"source_paths", nlohmann::json::array()}}}});
    for (const auto & rule : hub.standing_orders().rules()) {
        require(rule.source.source_id != source_id, "a removed source still has compiled rules");
    }
}

// 1179 - a large tool output is a bounded view plus an exact handle, and the
// model pages the rest in by range through the runtime tool itself.
void test_tool_output_paging(RuntimeHub & hub) {
    std::string full(10000, ' ');
    for (size_t i = 0; i < full.size(); ++i) full[i] = static_cast<char>('a' + (i * 7) % 26);
    server_tool_output_shaper::limits bounds;
    bounds.view_bytes = 3000;
    bounds.page_bytes = 4000;
    const auto first = server_tool_output_shaper::shape(full, bounds);
    const std::string handle = first.at("source_id").get<std::string>();
    require(handle.rfind("toolout-", 0) == 0, "the shaper did not return a content-addressed handle");
    require(first.at("has_more").get<bool>(), "the fixture did not need paging");

    std::string reassembled = first.at("text").get<std::string>();
    uint64_t offset = first.at("next_offset").get<uint64_t>();
    size_t pages = 0;
    while (offset < full.size()) {
        const auto next = run_tool(hub, "tool_output_page",
                {{"source_id", handle}, {"offset", offset}, {"max_bytes", 4000}});
        require(!next.value("isError", false), "tool_output_page failed: " + next.dump());
        require(next.at("view_offset").get<uint64_t>() == offset,
                "tool_output_page returned a page at the wrong offset");
        reassembled += next.at("text").get<std::string>();
        offset = next.at("next_offset").get<uint64_t>();
        ++pages;
        if (!next.at("has_more").get<bool>()) break;
    }
    require(reassembled == full, "paged output did not reassemble to the exact original");
    require(pages >= 2, "the fixture was paged in fewer rounds than expected");

    // An unknown/evicted handle is an explicit error, never a silent short read,
    // and a missing handle is refused before dispatch.
    const auto missing = run_tool(hub, "tool_output_page", {{"source_id", "toolout-unknown"}, {"offset", 0}});
    require(missing.value("isError", false), "an unknown handle was not an explicit error");
    const auto no_id = run_tool(hub, "tool_output_page", {{"offset", 0}});
    require(no_id.value("isError", false), "a missing source_id was not refused");
    server_tool_output_shaper::clear();
}

// 1178 - ownership is declared per tool, not inferred from the dispatch path.
void test_execution_ownership(RuntimeHub & hub) {
    // Archive retrieval tools are runtime-owned by the archive's declaration.
    require(RuntimeHub::is_runtime_owned_tool("archive_search"), "archive_search must be runtime-owned");
    require(RuntimeHub::is_runtime_owned_tool("archive_get"), "archive_get must be runtime-owned");
    // load_skill is the first hub tool declared runtime-owned.
    require(RuntimeHub::is_runtime_owned_tool("load_skill"), "load_skill must be runtime-owned");
    // H1 - every extended tool with a hub dispatch branch is runtime-owned,
    // so POST /tools -> execute_tool truly executes it server-side (compile/
    // IPC two-key and broker gates remain inside hub execution).
    for (const char * name : {"hw_telemetry", "repo_search", "repo_symbols", "repo_dependencies",
             "get_range", "repo_impact",
             "check_hallucination", "verify_logic", "verify_code", "core_memory_append",
             "core_memory_replace", "core_memory_get_as_of", "archive_get_as_of", "zoom_in",
             "zoom_out", "fork_timeline", "rewind_timeline", "kv_checkpoint", "rlm_exec",
             "pty_exec", "workspace_edit", "wasm_exec", "mmap_file", "ipc_dispatch",
             "compile_and_load_extension", "spawn_agent", "record_audio", "generate_image",
             "generate_video", "generate_audio", "generate_speech", "load_skill",
             "read_skill_resource", "tool_output_page", "capture_screen", "glance",
             "argus_consult", "task_create", "task_list"}) {
        require(RuntimeHub::is_runtime_owned_tool(name),
                std::string(name) + " must be runtime-owned");
        require(RuntimeHub::is_extended_runtime_tool(name),
                std::string(name) + " must be in the extended runtime set");
    }
    // Lane I: get_range/repo_impact registered as extended runtime tools
    // (hub dispatch executes server-side); covered by the positive list above.
    // Server read-only tools are executed by the /tools endpoint, not the hub.
    require(!RuntimeHub::is_runtime_owned_tool("read_file"), "read_file is a server tool, not hub-owned");

    // Every manifest entry declares an owner, and the manifest reports it.
    const auto manifest = http_get(hub, "capabilities");
    for (const auto & item : manifest.at("tools")) {
        const std::string owner = item.value("execution_owner", std::string());
        require(owner == "runtime" || owner == "client",
                item.value("tool", std::string()) + " has no declared execution owner");
    }
}

// 1251 - read_skill_resource reads a discovered skill's resource through the
// capability manifest; it never escapes the skill root or reads undeclared paths.
void test_skill_resource_tool(RuntimeHub & hub) {
    const auto ok = run_tool(hub, "read_skill_resource", {{"skill", "ext-skill"}, {"path", "notes.txt"}});
    require(ok.value("content", std::string()) == "ext-resource-ok", "read_skill_resource failed: " + ok.dump());
    const auto denied = run_tool(hub, "read_skill_resource", {{"skill", "locked-skill"}, {"path", "hidden.txt"}});
    require(denied.value("isError", false), "read_skill_resource ignored allowed_paths: " + denied.dump());
    require(denied.value("error", std::string()).find("allowed_paths") != std::string::npos,
            "the denial did not name the manifest reason: " + denied.dump());
    const auto escaped = run_tool(hub, "read_skill_resource", {{"skill", "ext-skill"}, {"path", "../outside.txt"}});
    require(escaped.value("isError", false), "read_skill_resource allowed an escaping path: " + escaped.dump());
    const auto unknown = run_tool(hub, "read_skill_resource", {{"skill", "no-such-skill"}, {"path", "x"}});
    require(unknown.value("isError", false), "read_skill_resource accepted an unknown skill");
}

void test_skill_macro_tools(RuntimeHub & hub, const std::filesystem::path & workspace) {
    require(RuntimeHub::is_runtime_owned_tool("list_skill_macros") &&
            RuntimeHub::is_runtime_owned_tool("run_skill_macro"), "macro tools must be runtime-owned");
    const auto listed = run_tool(hub, "list_skill_macros", nlohmann::json::object());
    require(listed.value("ok", false) && listed.at("macros").size() == 1, "unexpected macro list: " + listed.dump());
    require(listed.at("macros").at(0).at("name") == "read-note" &&
            listed.at("macros").at(0).at("arguments") == nlohmann::json::array({"path"}),
            "macro discovery did not expose substituted argument names");
    const nlohmann::json request = {{"skill", "ext-skill"}, {"macro", "read-note"},
            {"args", {{"path", "notes.txt"}}}};
    const auto result = run_tool(hub, "run_skill_macro", request);
    require(result.value("ok", false) && result.at("results").size() == 2 &&
            result.at("results").at(1).at("result").at("content") == "ext-resource-ok",
            "macro did not use real runtime dispatch: " + result.dump());
    auto blocked = request;
    blocked["macro"] = "client-owned";
    const auto denied = run_tool(hub, "run_skill_macro", blocked);
    require(denied.value("isError", false) && denied.at("results").empty(),
            "macro must validate the entire chain before dispatch: " + denied.dump());
    auto malformed = request;
    malformed["args"]["path"] = 42;
    const auto invalid = run_tool(hub, "run_skill_macro", malformed);
    require(invalid.value("isError", false) && invalid.at("results").empty(),
            "macro accepted malformed substituted arguments");
    write_file(workspace / ".agents" / "skills" / "ext-skill" / "macros.json", "invalid");
    const auto stale = run_tool(hub, "run_skill_macro", request);
    require(stale.value("isError", false), "macro executed an obsolete definition");
    const auto after = run_tool(hub, "list_skill_macros", nlohmann::json::object());
    require(after.at("macros").empty(), "invalid definition remained in discovery");
}

// 1252 - the skill router runs on the runtime's real embedding model when one
// is installed against the actual catalog; without one it reports the missing
// model instead of silently substituting the keyword matcher. When the shipped
// skills root is passed by the test driver, the real skill bodies are routed.
void test_skill_router(RuntimeHub & hub, const std::filesystem::path & shipped_skills) {
    if (!shipped_skills.empty()) {
        hub.skill_registry().discover_skills(shipped_skills.u8string());
    }
    const bool model_present = [] {
        const char * path = std::getenv("LLAMA_RUNTIME_EMBED_MODEL");
        if (path && *path) return std::filesystem::exists(path);
        const char * dir = std::getenv("LLAMA_RUNTIME_MODELS_DIR");
        const std::filesystem::path root = dir && *dir ? std::filesystem::path(dir)
#if defined(_WIN32)
                : std::filesystem::path("D:/models");
#else
                : std::filesystem::path("models");
#endif
        return std::filesystem::exists(root / "bge-small-en-v1.5-q4_k_m.gguf");
    }();
    const std::string body = nlohmann::json{
            {"prompt", "read a note resource file from the workspace"},
            {"max_k", 2}, {"min_cosine", 0.0}}.dump();
    if (!model_present) {
        // The explicit no-model error is covered by test-skills-runtime; here
        // there is nothing real to measure without the model file.
        std::cout << "[SKIP] skill router: no embedding model installed\n";
        return;
    }
    const auto reply = http_op(hub, "skills.route", body);
    require(reply.status == 200, "real embedding routing failed: " + reply.body);
    const auto routed = nlohmann::json::parse(reply.body);
    require(routed.value("router", std::string()) == "embedding",
            "the router did not use the real embedding model: " + routed.dump());
    require(!routed.at("candidates").empty(), "the real embedding router ranked nothing");
    require(routed.at("matched").at(0) == "ext-skill",
            "the real embedding router ranked the wrong skill: " + routed.dump());
    require(routed.at("candidates").at(0).at("cosine").get<double>() > 0.2,
            "the real embedding cosine is not meaningful: " + routed.dump());
    const char * model_env = std::getenv("LLAMA_RUNTIME_EMBED_MODEL");
    std::cout << "[MEASURED] skill router: model=" << (model_env ? model_env : "(default models dir)")
              << " matched=" << routed.at("matched").dump()
              << " top_cosine=" << routed.at("candidates").at(0).at("cosine").get<double>() << "\n";
    // The same query is served from the cached summary vectors (no re-embed).
    const auto second = http_op(hub, "skills.route", body);
    require(second.status == 200 && nlohmann::json::parse(second.body).at("candidates") == routed.at("candidates"),
            "the cached router vectors changed between identical queries");

    // The actual shipped skills are in the same catalog: a paraphrase of the
    // slicing workflow ranks slice-model first, not a keyword-identical skill.
    if (!shipped_skills.empty()) {
        const auto slicing = http_op(hub, "skills.route", nlohmann::json{
                {"prompt", "slice a model to fewer layers and experts"},
                {"max_k", 3}, {"min_cosine", 0.0}});
        require(slicing.status == 200, "routing the shipped catalog failed: " + slicing.body);
        const auto ranked = nlohmann::json::parse(slicing.body);
        require(ranked.at("matched").at(0) == "slice-model",
                "the real embedding router mis-ranked the shipped catalog: " + ranked.dump());
        std::cout << "[MEASURED] shipped-catalog router top=" << ranked.at("matched").at(0)
                  << " cosine=" << ranked.at("candidates").at(0).at("cosine").get<double>() << "\n";
    }
}

// 1273 - guarded self-evolving tools: the hub loops discovery -> replay ->
// review -> promotion on the real extension loader, and a promoted extension is
// callable by name. Fixtures are exact archived tool results, and every refusal
// is asserted explicitly.
void test_tool_evolution(RuntimeHub & hub, const std::filesystem::path & workspace) {
    const std::map<std::string, std::string> reviewer{{"Authorization", "Bearer test-reviewer-token"}};
    const std::map<std::string, std::string> fixture_headers{
        {"X-Llama-Profile-Id", "rdna2"},
        {"X-Llama-Conversation-Id", "conv-extended-tools"},
        {"X-Llama-Branch-Id", "main"}};
    auto reviewer_scope = fixture_headers;
    reviewer_scope.insert(reviewer.begin(), reviewer.end());
    const std::string evolution_workspace = std::filesystem::weakly_canonical(workspace).u8string();
    // Echo the JSON input inside a JSON string, escaping it so the extension's
    // output is always one bounded JSON document.
    const std::string source = R"CPP(
#include <string>
#include <cstdio>
extern "C" __declspec(dllexport) int rdna2_ext_entry(const char* in, char* out, size_t cap) {
    std::string s(in ? in : ""), escaped;
    for (const char c : s) { if (c == '\\' || c == '"') escaped += '\\'; escaped += c; }
    std::string r = "{\"echo\":\"" + escaped + "\"}";
    std::snprintf(out, cap, "%s", r.c_str());
    return 0;
}
)CPP";
    // Same archived fixture, different real result: replay must refuse it.
    const std::string different_source = R"CPP(
#include <cstdio>
extern "C" __declspec(dllexport) int rdna2_ext_entry(const char* in, char* out, size_t cap) {
    (void)in; std::snprintf(out, cap, "%s", "{\"echo\":\"different\"}"); return 0;
}
)CPP";
    const nlohmann::json archived_args{{"a", 1}};
    const nlohmann::json archived_result{{"echo", "{\"a\":1}"}};
    const std::string result_bytes = archived_result.dump();
    // The fixture is a verified archived tool result, not a caller-supplied
    // expectation: seed the scoped conversation archive with one exact record.
    server_memory_archive::archive evolution_archive;
    const server_memory_archive::identity evolution_owner{"rdna2", "conv-extended-tools", "main"};
    std::string archive_error, fixture_source;
    const nlohmann::json fixture_payload{
        {"schema", "read_only_tool_replay_v2"},
        {"profile_id", evolution_owner.profile_id},
        {"conversation_id", evolution_owner.conversation_id},
        {"branch_id", evolution_owner.branch_id},
        {"tool_name", "echo_probe"},
        {"arguments_bytes", archived_args.dump()},
        {"canonical_path", ""},
        {"workspace_root", evolution_workspace},
        {"file_sha256", std::string(64, '0')},
        {"context_bytes", ""},
        {"result_success", true},
        {"result_bytes", result_bytes},
        {"receipt", {{"result_sha256", hash_sha256_hex(result_bytes.data(), result_bytes.size())}}},
    };
    require(evolution_archive.append_auxiliary_event(evolution_owner, evolution_owner.branch_id, "tool",
            "read_only_tool_replay_v2", "success", "evolution-fixture-v1",
            server_memory_archive::json::parse(fixture_payload.dump()), fixture_source, archive_error),
            "could not seed the evolution fixture archive: " + archive_error);
    const auto discovered = http_post(hub, "tools.evolve", {
        {"action", "discover"}, {"name", "echo_ext"},
        {"description", "echoes its JSON input"},
        {"source", source}, {"capability", "read_only"}}, 200, fixture_headers);
    require(discovered.value("ok", false), "tool discovery failed: " + discovered.dump());
    const std::string id = discovered.at("id").get<std::string>();
    // An invalid candidate is refused by the same loop.
    require(!http_post(hub, "tools.evolve", {
        {"action", "discover"}, {"name", "Bad Name"}, {"description", "d"},
        {"source", source}, {"capability", "read_only"}}, 400, fixture_headers).value("ok", true),
        "an invalid tool name was discovered");
    // A candidate cannot be reviewed or promoted before a replay. A review of
    // a candidate with no current replay is a state conflict (409), not a
    // malformed request.
    require(!http_post(hub, "tools.evolve", {
        {"action", "review"}, {"id", id}, {"approve", true},
        {"reviewer", "owner"}, {"note", "premature"}}, 409, reviewer_scope).value("ok", true),
        "an unreplayed candidate was reviewed");
    require(!http_post(hub, "tools.evolve", {
        {"action", "promote"}, {"id", id}}, 409, fixture_headers).value("ok", true),
        "an unreviewed candidate was promoted");
    // The scoped conversation is required: an unscoped fixture request is
    // refused before any archive work.
    require(!http_post(hub, "tools.evolve", {
        {"action", "fixture"}, {"id", id}, {"source_id", fixture_source}}, 400).value("ok", true),
        "an unscoped evolve fixture was accepted");
    // A caller-supplied expectation that differs from the archived result is
    // refused, never recorded as a fixture.
    require(!http_post(hub, "tools.evolve", {
        {"action", "fixture"}, {"id", id}, {"source_id", fixture_source},
        {"args", archived_args}, {"expected_result", {{"echo", "wrong"}}}}, 409, fixture_headers).value("ok", true),
        "a caller-supplied fixture expectation overrode the archive");
    const auto fixture_admitted = http_post(hub, "tools.evolve", {
        {"action", "fixture"}, {"id", id}, {"source_id", fixture_source},
        {"args", archived_args}, {"expected_result", archived_result}}, 200, fixture_headers);
    require(fixture_admitted.value("source_id", std::string()) == fixture_source,
            "the evolution fixture was not bound to the archived source: " + fixture_admitted.dump());
    const auto replay_reply = http_op(hub, "tools.evolve",
            nlohmann::json{{"action", "replay"}, {"id", id}}, fixture_headers);
    const auto replayed = nlohmann::json::parse(replay_reply.body);
    if (replay_reply.status != 200 || !replayed.value("ok", false)) {
        // No compiler on PATH: the refusal must name a concrete reason and the
        // candidate must not be reviewable.
        const std::string error = replayed.value("error", std::string());
        require(!error.empty(), "replay failed without an explicit reason: " + replayed.dump());
        require(!http_post(hub, "tools.evolve", {
            {"action", "review"}, {"id", id}, {"approve", true},
            {"reviewer", "owner"}, {"note", "n"}}, 409, reviewer_scope).value("ok", true),
            "a failed replay reached review");
        return;
    }
    const auto reviewed = http_post(hub, "tools.evolve", {
        {"action", "review"}, {"id", id}, {"approve", true},
        {"reviewer", "owner"}, {"note", "reproduced by replay"}}, 200, reviewer_scope);
    require(reviewed.value("ok", false), "the replayed candidate was not reviewed: " + reviewed.dump());
    const auto promoted = http_post(hub, "tools.evolve", {{"action", "promote"}, {"id", id}}, 200, fixture_headers);
    require(promoted.value("ok", false), "the approved candidate was not promoted: " + promoted.dump());
    // The promoted extension is loaded and callable by name.
    const auto invoked = http_post(hub, "tools.evolve", {
        {"action", "invoke"}, {"id", id}, {"input", {{"x", 2}}}}, 200, fixture_headers);
    require(invoked.value("ok", false), "the promoted tool was not callable: " + invoked.dump());
    const auto output = nlohmann::json::parse(invoked.at("output_json").get<std::string>());
    require(output.at("echo").get<std::string>() == "{\"x\":2}",
            "the promoted tool returned the wrong result: " + output.dump());
    // A second candidate admits the same archived fixture but produces a
    // different real result: replay refuses the mismatch and the candidate
    // never reaches review.
    const auto second = http_post(hub, "tools.evolve", {
        {"action", "discover"}, {"name", "echo_ext_two"},
        {"description", "a candidate that does not reproduce the archive"},
        {"source", different_source}, {"capability", "read_only"}}, 200, fixture_headers);
    require(second.value("ok", false), "second discovery failed: " + second.dump());
    const std::string second_id = second.at("id").get<std::string>();
    http_post(hub, "tools.evolve", {
        {"action", "fixture"}, {"id", second_id}, {"source_id", fixture_source},
        {"args", archived_args}, {"expected_result", archived_result}}, 200, fixture_headers);
    const auto mismatched = http_post(hub, "tools.evolve", {{"action", "replay"}, {"id", second_id}}, 409, fixture_headers);
    require(!mismatched.value("ok", true), "a mismatched replay was accepted");
    const auto mismatch_error = mismatched.value("error", std::string());
    require(mismatch_error.find("does not match") != std::string::npos ||
            mismatch_error.find("differs") != std::string::npos,
            "the mismatch was not reported by the replay: " + mismatched.dump());
}

} // namespace

// 1266 - the idle consumer: the self-quiz monitor runs against facts in its
// monitor scope, reports degraded recall for wrong answers, exposes the latest
// status and writes a durable receipt.
void test_self_quiz_monitor(RuntimeHub & hub) {
    const std::string profile = "monitor", conversation = "self-quiz", branch = "main";
    server_memory_intel::memory_scope scope{profile, conversation, branch};
    for (int i = 0; i < 3; ++i) {
        // Seed the same facts table the verified quiz selects from.
        std::string seed_error;
        const int64_t fact_id = hub.memory_intel().upsert_fact(scope,
                server_memory_intel::fact_kind::fact,
                "recall-probe-" + std::to_string(i), "value", std::to_string(100 + i),
                0.9, "test:self-quiz", 1797590000 + i, false, &seed_error);
        require(fact_id > 0, "planting a self-quiz fact failed: " + seed_error);
    }
    hub.set_rlm_subcall_handler([](const std::string &, const std::string &) {
        return std::string("I do not recall.");
    });
    const auto degraded = hub.self_quiz_monitor(true, 3);
    require(degraded.value("asked", size_t(0)) > 0, "the self-quiz monitor asked nothing: " + degraded.dump());
    require(degraded.value("degraded", false), "wrong answers were not reported as degraded: " + degraded.dump());
    const auto exposed = hub.self_quiz_status();
    require(exposed.value("pass_rate", -1.0) == degraded.value("pass_rate", -2.0),
            "the latest self-quiz status is not exposed");
    require(std::filesystem::exists(std::filesystem::path(hub.runtime_data_dir()) / "self-quiz" / "last-recall.json"),
            "the self-quiz receipt was not persisted");
}

// 1181 - the full DOM/vision loop through the browser_cdp server wrapper and
// its hash-chained action ledger, against a real installed Edge (headless).
#if defined(_WIN32)
static std::wstring find_edge() {
    if (const char * env = std::getenv("EDGE_PATH")) {
        std::wstring wide(env, env + std::strlen(env));
        if (GetFileAttributesW(wide.c_str()) != INVALID_FILE_ATTRIBUTES) return wide;
    }
    for (const wchar_t * path : { L"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
                                 L"C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe" }) {
        if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) return path;
    }
    return {};
}

static uint16_t free_loopback_port() {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 0;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    uint16_t port = 0;
    if (s != INVALID_SOCKET && bind(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
        int len = sizeof(addr);
        if (getsockname(s, reinterpret_cast<sockaddr *>(&addr), &len) == 0) port = ntohs(addr.sin_port);
    }
    if (s != INVALID_SOCKET) closesocket(s);
    WSACleanup();
    return port;
}
#endif

void test_browser_cdp(RuntimeHub & hub) {
#if !defined(_WIN32)
    (void) hub;
    std::cout << "[SKIP] browser_cdp: Windows only\n";
#else
    const std::wstring edge = find_edge();
    if (edge.empty()) {
        std::cout << "[SKIP] browser_cdp: msedge.exe is not installed\n";
        return;
    }
    const uint16_t port = free_loopback_port();
    require(port != 0, "no free loopback port for Edge");
    wchar_t temp[MAX_PATH] = {};
    GetTempPathW(MAX_PATH, temp);
    const std::wstring profile = std::wstring(temp) + L"rdna2-hub-edge-" + std::to_wstring(GetCurrentProcessId());
    std::filesystem::create_directories(profile);
    const std::wstring cmd = L"\"" + edge + L"\" --headless=new --disable-gpu --no-first-run --no-default-browser-check "
            L"--remote-debugging-port=" + std::to_wstring(port) + L" --user-data-dir=\"" + profile + L"\" about:blank";
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back(L'\0');
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    }
    PROCESS_INFORMATION pi = {};
    require(CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
            CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi) != 0, "Edge launch failed");
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    const size_t ledger_before = hub.ledger().events().size();
    try {
        nlohmann::json targets;
        for (int i = 0; i < 60; ++i) {
            targets = run_tool(hub, "browser_cdp", {{"action", "targets"}, {"port", port}});
            if (targets.value("ok", false)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        require(targets.value("ok", false), "browser_cdp targets failed: " + targets.dump());
        std::string ws_path;
        for (const auto & t : targets.at("targets")) {
            if (t.value("type", std::string()) == "page" && !t.value("ws_path", std::string()).empty()) {
                ws_path = t.value("ws_path", std::string());
                break;
            }
        }
        require(!ws_path.empty(), "browser_cdp found no page target");

        const auto common = [&](nlohmann::json args) {
            args["port"] = port;
            args["ws_path"] = ws_path;
            return args;
        };
        // Wait for the page context to settle on about:blank before
        // navigating: during Edge startup churn the target context is
        // repeatedly destroyed (first-run sign-in navigation), dom evaluates
        // throw, and three consecutive dom failures trip the hub circuit
        // breaker (10-minute block), after which no poll can succeed.
        // Evaluate polls are transport-ok and never accumulate breaker
        // failures, so they are the safe probe; steer non-blank targets to
        // about:blank first so document.write lands on a stable document.
        for (int attempt = 0; attempt < 300; ++attempt) {
            const auto ready = run_tool(hub, "browser_cdp", common({{"action", "evaluate"},
                    {"expression", "document.body?(location.href.indexOf('about:blank')===0?'ready':'nav'):'wait'"}}));
            if (ready.dump().find("\"value\":\"ready\"") != std::string::npos) break;
            if (ready.dump().find("\"value\":\"nav\"") != std::string::npos) {
                run_tool(hub, "browser_cdp", common({{"action", "evaluate"},
                        {"expression", "location.href='about:blank'"}}));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        nlohmann::json nav_args = {{"action", "evaluate"},
                {"expression", "document.open();document.write('<title>hub-cdp</title><h1 id=probe>hub-edge-ok</h1>');document.close();'set'"}};
        const auto nav = run_tool(hub, "browser_cdp", common(nav_args));
        require(nav.value("ok", false), "browser_cdp evaluate (navigate) failed: " + nav.dump());

        // Poll the text landing via evaluate (never breaker-blocked), not via
        // dom: document.write recreates the execution context, and immediate
        // dom polls can throw three times in that window and trip the breaker
        // for 10 minutes. Once evaluate proves the context stable and the
        // text present, a single dom call must succeed and project it.
        nlohmann::json probe;
        for (int attempt = 0; attempt < 200; ++attempt) {
            probe = run_tool(hub, "browser_cdp", common({{"action", "evaluate"},
                    {"expression", "document.documentElement.outerHTML"}}));
            if (probe.dump().find("hub-edge-ok") != std::string::npos) break;
            if (attempt > 0 && attempt % 50 == 0) run_tool(hub, "browser_cdp", common(nav_args));
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        require(probe.dump().find("hub-edge-ok") != std::string::npos,
                "the page text never landed after navigate: " + probe.dump().substr(0, 400));
        const auto dom = run_tool(hub, "browser_cdp", common({{"action", "dom"}}));
        require(dom.value("ok", false), "browser_cdp dom failed: " + dom.dump());
        require(dom.value("markdown", std::string()).find("hub-edge-ok") != std::string::npos,
                "the DOM projection does not contain the page text: " +
                dom.value("markdown", std::string()).substr(0, 300));

        const auto shot = run_tool(hub, "browser_cdp", common({{"action", "screenshot"}}));
        require(shot.value("ok", false), "browser_cdp screenshot failed: " + shot.dump());
        require(shot.value("png_bytes", 0) > 0 && !shot.value("sha256", std::string()).empty(),
                "the screenshot has no PNG payload");

        nlohmann::json click_args = {{"action", "evaluate"},
                {"expression", "document.getElementById('probe').textContent='clicked'; document.getElementById('probe').textContent"}};
        const auto click = run_tool(hub, "browser_cdp", common(click_args));
        require(click.value("ok", false), "browser_cdp evaluate (interaction) failed: " + click.dump());

        // 1116 - the picture cache in the loop: 10 repetitions of an unchanged
        // page (a hit after the first capture) and a changed page (a miss),
        // recording the per-shot latency of both. A shot is only counted as a
        // cache hit when its bytes are identical to the previous capture - a
        // byte difference is reported as "not identical", never as a miss.
        // The CDP capture still runs on a hit: only the artifact handling is
        // saved, so the honest number is the difference, not a capture skip.
        std::vector<double> hit_ms, miss_ms;
        int cache_hits = 0, cache_misses = 0, not_identical = 0;
        std::string last_sha;
        std::cout << "media cache enabled=" << hub.media_cache().enabled()
                  << " status=" << hub.media_cache().snapshot().to_json().dump() << "\n";
        const auto shot_once = [&](const nlohmann::json & args) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto r = run_tool(hub, "browser_cdp", args);
            const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            require(r.value("ok", false), "browser_cdp screenshot failed: " + r.dump());
            const std::string sha = r.value("sha256", std::string());
            const std::string state = r.value("cache", std::string());
            static int printed = 0;
            if (printed < 8) { ++printed; std::cout << "  shot " << printed << " sha=" << sha.substr(0, 12) << " bytes=" << r.value("png_bytes", 0) << " cache=" << state << "\n"; }
            if (!last_sha.empty() && sha == last_sha) {
                if (state == "hit") { ++cache_hits; hit_ms.push_back(ms); }
                else { ++not_identical; }
            } else {
                if (state == "miss") { ++cache_misses; miss_ms.push_back(ms); }
                else { ++not_identical; }
            }
            last_sha = sha;
        };
        for (int rep = 0; rep < 10; ++rep) {
            // Two captures of the unchanged page back to back, then a change.
            shot_once(common({{"action", "screenshot"}}));
            shot_once(common({{"action", "screenshot"}}));
            run_tool(hub, "browser_cdp", common({{"action", "evaluate"},
                    {"expression", "document.getElementById('probe').textContent='rep" + std::to_string(rep) + "'"}}));
            shot_once(common({{"action", "screenshot"}}));
        }
        const auto median_of = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double hit_median = median_of(hit_ms);
        const double miss_median = median_of(miss_ms);
        std::cout << "picture cache: hits=" << cache_hits << " misses=" << cache_misses
                  << " not_identical=" << not_identical
                  << " hit_rate=" << (double(cache_hits) / double(cache_hits + cache_misses))
                  << " hit_median_ms=" << hit_median << " miss_median_ms=" << miss_median
                  << " total_ms=" << (hit_median * hit_ms.size() + miss_median * miss_ms.size()) << "\n";
        require(cache_hits >= 7, "identical screenshots did not hit the picture cache");
        require(cache_misses >= 8, "changed screenshots did not miss the picture cache");

        // The ledger is hash-chained: every action above is one entry and the
        // chain verifies without gaps.
        std::string ledger_error;
        require(hub.ledger().verify_chain(&ledger_error), "ledger chain broken: " + ledger_error);
        const auto & events = hub.ledger().events();
        require(events.size() > ledger_before, "the ledger recorded no browser action");
        std::size_t browser_actions = 0;
        std::string excerpt;
        for (size_t i = ledger_before; i < events.size(); ++i) {
            if (events[i].run_id != "browser-cdp") continue;
            ++browser_actions;
            if (browser_actions <= 6) {
                excerpt += events[i].payload.value("method", std::string("?")) + "(ok=" +
                        (events[i].payload.value("ok", false) ? "1" : "0") + "," +
                        std::to_string(events[i].payload.value("response_bytes", int64_t(0))) + "B) ";
            }
        }
        require(browser_actions >= 5, "the ledger is missing browser actions (got " + std::to_string(browser_actions) + ")");
        std::cout << "browser_cdp ledger: entries=" << browser_actions << " chain=verified :: " << excerpt << "\n";
    } catch (...) {
        if (job) TerminateJobObject(job, 1);
        if (job) CloseHandle(job);
        CloseHandle(pi.hProcess);
        throw;
    }
    if (job) { TerminateJobObject(job, 1); CloseHandle(job); }
    CloseHandle(pi.hProcess);
#endif
}

int main(int argc, char ** argv) {    try {
        // The data directory is per process. A fixed shared path races with a
        // concurrent instance of this test (the sweep and another lane can run
        // it at the same time in one build tree): each instance's startup
        // remove_all() deletes the other's live media-cache files, and once the
        // in-memory tier is gone under RAM pressure every picture-cache lookup
        // becomes a miss. The unique suffix keeps the instances apart.
        const std::string unique_id = std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count());
        const std::filesystem::path test_root =
                std::filesystem::current_path() / ("runtime-ext-data-" + unique_id);
        const auto local_app_data = test_root / "local-app-data";
        const auto workspace = test_root / "workspace";
        // This test owns its data directory: queued evolution candidates and
        // persisted runtime state from an earlier run must not leak into this
        // one (a queued candidate name blocks discovery).
        std::error_code cleanup_error;
        std::filesystem::remove_all(test_root, cleanup_error);
        std::filesystem::create_directories(local_app_data);
        std::filesystem::create_directories(workspace);
        // 1251 skill fixtures: one readable resource and one restricted manifest.
        const auto skills_root = workspace / ".agents" / "skills";
        write_file(skills_root / "ext-skill" / "SKILL.md",
                "---\nname: ext-skill\ndescription: reads note files and resource text from the workspace\n---\nbody\n");
        write_file(skills_root / "ext-skill" / "manifest.json",
                "{\"allowed_paths\":[\".\"],\"required_tools\":[\"load_skill\",\"read_skill_resource\",\"hw_telemetry\"]}");
        write_file(skills_root / "ext-skill" / "notes.txt", "ext-resource-ok");
        write_file(skills_root / "ext-skill" / "macros.json", R"({"macros":{
            "read-note":{"description":"Read a skill note","steps":[
                {"tool":"load_skill","args":{"name":"ext-skill"}},
                {"tool":"read_skill_resource","args":{"skill":"ext-skill","path":"$path"}}]},
            "client-owned":{"description":"Cannot bypass client ownership","steps":[
                {"tool":"load_skill","args":{"name":"ext-skill"}},
                {"tool":"hw_telemetry","args":{}}]}}})");
        write_file(skills_root / "locked-skill" / "SKILL.md",
                "---\nname: locked-skill\ndescription: locks secret files behind a capability manifest\n---\nbody\n");
        write_file(skills_root / "locked-skill" / "manifest.json", "{\"allowed_paths\":[\"open\"]}");
        write_file(skills_root / "locked-skill" / "hidden.txt", "hidden");
        set_env("LOCALAPPDATA", local_app_data.u8string());
        set_env("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        set_env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        set_env("LLAMA_RUNTIME_EXTENDED_TOOLS", "1");
        set_env("LLAMA_RUNTIME_CONFIRMATION_KEY_A", "test-key-alpha");
        set_env("LLAMA_RUNTIME_CONFIRMATION_KEY_B", "test-key-beta");
        set_env("LLAMA_RUNTIME_OWNER_CONFIRMATION_TOKEN", "test-owner-secret");
        set_env("BELLAMA_DOD_REVIEWER_TOKEN", "test-reviewer-token");

        auto & hub = RuntimeHub::instance();
        hub.ensure_initialized(workspace.u8string(), local_app_data.u8string());

        if (argc > 1 && std::string(argv[1]) == "--skill-macro-only") {
            test_skill_macro_tools(hub, workspace);
            std::cout << "[PASS] native skill macro discovery, dispatch and refusal\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--self-quiz-only") {
            test_self_quiz_monitor(hub);
            std::cout << "[PASS] self-quiz idle consumer" << std::endl;
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--pack-tools-only") {
            test_pack_tools(hub, workspace);
            std::cout << "[PASS] capability-pack tool dispatch through the runtime dispatcher\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--browser-cdp-only") {
            test_browser_cdp(hub);
            std::cout << "[PASS] browser_cdp DOM/vision loop with the hash-chained ledger\n";
            return 0;
        }

        test_capability_manifest(hub);
        test_pack_tools(hub, workspace);
        test_execution_ownership(hub);
        test_tool_schemas_registered(hub);
        test_mmap_file(hub, workspace);
        test_ipc_dispatch(hub);
        test_compile_and_load_extension(hub);
        test_record_audio(hub);
        test_spawn_agent(hub);
        test_argus_reason_main_model_backend(hub);
        test_argus_reason_router_delegated_backend(hub);
        test_backend_clearing_lifecycle(hub);
        test_board_designated_evaluator(hub, workspace);
        test_tier3d_telemetry(hub);
        test_live_decode_step(hub);
        test_speculative_helper_wiring(hub);
        test_spork_early_dispatch(hub);
        test_streaming_tool_early_execution(hub);
        test_hook_bus_live_path(hub);
        test_standing_orders_auto_source(hub, workspace);
        test_tool_output_paging(hub);
        test_skill_resource_tool(hub);
        test_skill_router(hub, argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path());
        test_tool_evolution(hub, workspace);
        test_decode_step_cost(hub);
        test_agent_orchestration_budget(hub);
        test_pruning_and_packing(hub);
        test_secret_redaction(hub);
        test_browser_cdp(hub);

        std::cout << "[PASS] extended runtime tool dispatchers, capability policy, two-key gating, "
                     "AST pre-check, sub-agent refusal, Tier 3D telemetry, and live Tier 3A/1/2 wiring\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
