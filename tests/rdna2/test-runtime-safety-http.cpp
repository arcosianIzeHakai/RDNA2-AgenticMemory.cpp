#include "server-flight-recorder.h"
#include "server-runtime-hub.h"
#include "server-capability-pack.h"
#include "hash/hash.h"

#include <filesystem>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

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

nlohmann::json post(server_runtime_hub::RuntimeHub & hub, const std::string & op, const nlohmann::json & body,
        int expected_status = 200,
        const std::map<std::string, std::string> & headers = {}) {
    const nlohmann::json envelope = {{"op", op}, {"params", body}};
    const auto reply = hub.handle_http("POST", "/v1/runtime", envelope.dump(), nlohmann::json::object(), headers);
    require(reply.status == expected_status, op + " expected HTTP " + std::to_string(expected_status) +
            ", got " + std::to_string(reply.status) + ": " + reply.body);
    return nlohmann::json::parse(reply.body);
}

server_runtime_hub::RuntimeHub::HttpReply post_op(server_runtime_hub::RuntimeHub & hub, const std::string & op,
        const nlohmann::json & body,
        const std::map<std::string, std::string> & headers = {}) {
    const nlohmann::json envelope = {{"op", op}, {"params", body}};
    return hub.handle_http("POST", "/v1/runtime", envelope.dump(), nlohmann::json::object(), headers);
}

const std::map<std::string, std::string> & reviewer_headers() {
    static const std::map<std::string, std::string> headers = {
        {"Authorization", "Bearer test-reviewer-token"}};
    return headers;
}

void test_capability_manifest(server_runtime_hub::RuntimeHub & hub) {
    const auto reply = hub.handle_http("GET", "/v1/runtime?op=capabilities", "");
    require(reply.status == 200, "capability manifest route failed");
    const auto manifest = nlohmann::json::parse(reply.body);
    require(manifest.value("schema", std::string()) == "runtime_capability_manifest_v1", "wrong capability schema");
    bool found_pty = false;
    bool found_memory_write = false;
    for (const auto & item : manifest.at("tools")) {
        if (item.value("tool", std::string()) == "pty_exec") {
            found_pty = item.value("capability", std::string()) == "process_exec" &&
                    !item.value("read_only", true) && item.value("dispatch_implemented", false);
        }
        if (item.value("tool", std::string()) == "core_memory_replace") {
            found_memory_write = item.value("capability", std::string()) == "memory_write" &&
                    item.value("capability_enabled", false);
        }
    }
    require(found_pty, "pty capability was missing or misclassified");
    require(found_memory_write, "memory-write capability was missing or disabled");
}

void test_two_key_http(server_runtime_hub::RuntimeHub & hub, const std::string & workspace) {
    const std::string action = "delete_file";
    const std::string target = "D:\\Codex\\safety-test\\artifact.txt";
    auto first = post(hub, "safety.confirm-key",
            {{"action", action}, {"target", target}, {"token", "test-key-alpha"}});
    require(first.value("ok", false) && !first.value("authorized", true) && first.value("confirmations", 0) == 1,
            "first independent key should not authorize by itself");
    post(hub, "safety.confirm-key",
            {{"action", action}, {"target", target}, {"token", "test-key-alpha"}}, 409);
    auto second = post(hub, "safety.confirm-key",
            {{"action", action}, {"target", target}, {"token", "test-key-beta"}});
    require(second.value("ok", false) && second.value("authorized", false) && second.value("confirmations", 0) == 2,
            "two distinct configured credentials should authorize exact action/target");

    auto wrong_owner = post(hub, "safety.confirm-owner",
            {{"action", "overwrite_file"}, {"target", target}, {"token", "not-the-owner"}}, 403);
    require(wrong_owner.contains("error"), "wrong owner token should be rejected");
    auto owner = post(hub, "safety.confirm-owner",
            {{"action", "overwrite_file"}, {"target", target}, {"token", "test-owner-secret"}});
    require(owner.value("ok", false) && owner.value("authorized", false), "configured owner credential was rejected");

    // This harmless echo carries the classifier's destructive marker so the
    // exact TwoKeyGate path can be exercised without mutating a file or system
    // resource. The gate is scoped to the exact call - conversation, workspace
    // and arguments - so its confirmation target is the digest reported by the
    // preflight refusal, not the raw command text.
    const std::string command = "echo SAFE_HTTP_DELETE_MARKER";
    const auto dispatch_body = nlohmann::json{
        {"tool", "pty_exec"},
        {"params", {{"command", command}, {"working_dir", workspace}}},
        {"profile_id", "safety-http"}, {"conversation_id", "dual-key-dispatch"}, {"branch_id", "main"}
    };
    const auto denied = post(hub, "tool", dispatch_body);
    require(denied.value("isError", false) && denied.value("requires_two_key_confirmation", false) &&
            denied.contains("confirmation_action") && denied.contains("confirmation_target"),
            "dual-key preflight did not report the scoped confirmation target: " + denied.dump());
    post(hub, "safety.confirm-key",
            {{"action", denied.at("confirmation_action")}, {"target", denied.at("confirmation_target")}, {"token", "test-key-alpha"}});
    const auto command_second = post(hub, "safety.confirm-key",
            {{"action", denied.at("confirmation_action")}, {"target", denied.at("confirmation_target")}, {"token", "test-key-beta"}});
    require(command_second.value("authorized", false), "dual-key confirmation did not authorize the exact exec target");
    const auto dispatched = post(hub, "tool", dispatch_body);
    require(!dispatched.value("isError", false) && dispatched.value("ok", false) &&
            dispatched.value("output", std::string()).find("SAFE_HTTP_DELETE_MARKER") != std::string::npos,
            "dual-key authorized operation was rejected before reaching the harmless command dispatcher: " + dispatched.dump());
}

void test_untrusted_owner_flag_and_breaker(server_runtime_hub::RuntimeHub & hub, const std::string & workspace) {
    // The command only prints text. Its contents intentionally resemble a
    // destructive action so the trusted owner flag is the sole bypass under
    // test; the HTTP client-supplied boolean must not authorize it.
    const auto owner_attempt = post(hub, "tool", {
        {"tool", "pty_exec"},
        {"params", {{"command", "echo git push SAFE_HTTP_TEST"}, {"working_dir", workspace}, {"mode", "exec"}}},
        {"owner_confirmed", true},
        {"profile_id", "safety-http"}, {"conversation_id", "untrusted-owner"}, {"branch_id", "main"}
    });
    require(owner_attempt.value("isError", false), "client-supplied owner_confirmed bypassed safety preflight: " + owner_attempt.dump());
    require(!owner_attempt.contains("session_id"), "blocked tool unexpectedly created a process session");

    const auto malformed = nlohmann::json{
        {"tool", "repo_search"}, {"params", {{"query", 99}}},
        {"profile_id", "safety-http"}, {"conversation_id", "breaker-http"}, {"branch_id", "main"}
    };
    for (int attempt = 0; attempt < 3; ++attempt) {
        const auto result = post(hub, "tool", malformed);
        require(result.value("isError", false), "invalid repo_search arguments unexpectedly dispatched");
    }
    const auto blocked = post(hub, "tool", malformed);
    require(blocked.value("isError", false), "fourth identical failure was not blocked");
    require(blocked.contains("circuit_breaker") && blocked.at("circuit_breaker").value("blocked", false),
            "pre-dispatch circuit breaker did not stop repeated invalid calls");

    const auto flight = post(hub, "flight-recorder", {
        {"profile_id", "safety-http"}, {"conversation_id", "breaker-http"}, {"branch_id", "main"}
    });
    require(flight.at("entries").is_array() && !flight.at("entries").empty(), "flight recorder did not capture HTTP tool faults");
    bool found_scoped_operation = false;
    for (const auto & entry : flight.at("entries")) {
        require(entry.contains("scope_hash") && entry.at("scope_hash").get<std::string>().size() == 64,
                "flight record is missing its hashed scope");
        if (entry.value("stage", std::string()) == "tool_preflight" &&
                entry.value("admission", std::string()) == "refused") {
            const std::string operation_id = entry.value("operation_id", std::string());
            require(operation_id.size() == 68 && operation_id.rfind("req-", 0) == 0,
                    "anomaly record is missing its scoped opaque operation ID");
            found_scoped_operation = true;
        }
        require(!entry.contains("arguments") && !entry.contains("command") && !entry.contains("path"),
                "flight recorder exposed raw tool input");
    }
    require(found_scoped_operation, "flight recorder did not retain an opaque ID for the refused tool operation");

    // The HTTP endpoint is only a view over the in-memory recorder. Verify the
    // anomaly was also persisted into AgentLedger under the same hashed scope,
    // and that the durable event contains no caller-supplied raw arguments.
    bool found_persisted_anomaly = false;
    for (const auto & event : hub.ledger().events()) {
        if (event.event_type != "tool_anomaly_flight_recorder" ||
                event.run_id != flight.at("scope_hash").get<std::string>()) continue;
        require(event.payload.contains("snapshot") && event.payload.at("snapshot").is_object(),
                "AgentLedger anomaly event is missing the scoped recorder snapshot");
        const auto & snapshot = event.payload.at("snapshot");
        require(snapshot.value("scope_hash", std::string()) == flight.at("scope_hash").get<std::string>(),
                "AgentLedger anomaly snapshot was persisted under the wrong scope");
        require(snapshot.at("entries").is_array(), "AgentLedger anomaly snapshot has no entries");
        for (const auto & entry : snapshot.at("entries")) {
            require(!entry.contains("arguments") && !entry.contains("command") && !entry.contains("path"),
                    "AgentLedger anomaly snapshot persisted raw tool input");
        }
        found_persisted_anomaly = true;
    }
    require(found_persisted_anomaly, "HTTP tool fault anomaly was not persisted in AgentLedger");
}

void test_canonical_tool_activity_manifest(server_runtime_hub::RuntimeHub & hub) {
    const auto first = post(hub, "tool", {
        {"tool", "repo_search"}, {"params", {{"query", "runtime manifest fixture"}, {"limit", 2}}},
        {"profile_id", "activity-manifest"}, {"conversation_id", "canonical-request"}, {"branch_id", "main"}
    });
    require(!first.value("isError", false), "valid repo_search tool call failed");
    const auto second = post(hub, "tool", {
        {"tool", "repo_search"}, {"params", {{"limit", 2}, {"query", "runtime manifest fixture"}}},
        {"profile_id", "activity-manifest"}, {"conversation_id", "canonical-request"}, {"branch_id", "main"}
    });
    require(!second.value("isError", false), "equivalent repo_search tool call failed");

    std::vector<nlohmann::json> manifests;
    for (const auto & event : hub.ledger().events()) {
        if (event.run_id == "canonical-request:main" && event.event_type == "tool_call" &&
                event.payload.value("tool", std::string()) == "repo_search") {
            require(event.payload.contains("activity_manifest"), "tool activity manifest missing from ledger event");
            manifests.push_back(event.payload.at("activity_manifest"));
        }
    }
    require(manifests.size() >= 2, "tool activity events were not retained");
    const auto & a = manifests[manifests.size() - 2];
    const auto & b = manifests.back();
    require(a.value("schema", std::string()) == "runtime_tool_activity_v1", "wrong activity manifest schema");
    require(a.value("tool", std::string()) == "repo_search" && a.value("capability", std::string()) == "read_only",
            "activity manifest has wrong tool capability");
    require(a.value("outcome", std::string()) == "success" && a.value("result_sha256", std::string()).size() == 64,
            "activity manifest is missing successful result identity");
    require(a.value("request_sha256", std::string()).size() == 64 &&
            a.value("request_sha256", std::string()) == b.value("request_sha256", std::string()),
            "equivalent argument objects did not yield a stable canonical request digest");
    require(!a.contains("arguments") && !a.contains("result"), "activity manifest persisted raw tool data");
}

void test_client_agnostic_memory_tools(server_runtime_hub::RuntimeHub & hub,
                                       const std::filesystem::path & local_app_data) {
    const auto manifest = server_runtime_hub::RuntimeHub::with_runtime_tools(common_json::array());
    const std::vector<std::string> expected_names = {
        "archive_get", "archive_search", "core_memory_append", "core_memory_replace",
        "core_memory_get_as_of", "archive_get_as_of", "fork_timeline"
    };
    for (const auto & name : expected_names) {
        bool found = false;
        for (const auto & tool : manifest) {
            if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object() ||
                    tool["function"].value("name", std::string()) != name) continue;
            found = true;
            if (name == "core_memory_append" || name == "core_memory_replace" ||
                    name == "core_memory_get_as_of" || name == "archive_get_as_of") {
                const auto & params = tool["function"]["parameters"];
                require(!params.value("additionalProperties", true),
                        name + " schema must reject caller-selected scope fields");
                require(!params["properties"].contains("profile_id") &&
                        !params["properties"].contains("conversation_id") &&
                        !params["properties"].contains("branch_id"),
                        name + " schema exposed a caller-selected scope");
            }
            if (name == "fork_timeline") {
                const auto & params = tool["function"]["parameters"];
                require(!params["properties"].contains("scope") &&
                        params["required"].dump() == "[\"new_branch_id\",\"as_of_unix\"]",
                        "fork_timeline schema must use only the authenticated request scope");
            }
        }
        require(found, "client-agnostic runtime manifest omitted " + name);
    }

    const auto nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string unscoped_profile = "memory-tools-unscoped-" + nonce;
    const auto unscoped = post(hub, "tool", {
        {"tool", "core_memory_append"},
        {"params", {{"section", "notes"}, {"text", "UNSCOPED_MEMORY_MUST_NOT_PERSIST"}}},
        {"profile_id", unscoped_profile}
    });
    require(unscoped.value("isError", false) &&
            unscoped.value("error", std::string()).find("conversation_id") != std::string::npos,
            "direct memory tool silently accepted a missing conversation identity");
    require(hub.memory_intel().render_tail_block({unscoped_profile, "default", "main"})
                    .find("UNSCOPED_MEMORY_MUST_NOT_PERSIST") == std::string::npos,
            "unscoped direct memory call wrote into the shared default conversation");

    const std::string conversation = "memory-tools-" + nonce;
    const auto append = post(hub, "tool", {
        {"tool", "core_memory_append"}, {"params", {{"section", "notes"}, {"text", "RUNTIME_MEMORY_OLD"}}},
        {"profile_id", "memory-tools-http"}, {"conversation_id", conversation}, {"branch_id", "main"}
    });
    require(append.value("ok", false) &&
            append.value("tail_block", std::string()).find("RUNTIME_MEMORY_OLD") != std::string::npos &&
            append.value("revision_id", int64_t(0)) > 0,
            "HTTP core_memory_append did not write, version, and render the authenticated branch tail");
    const int64_t append_rev_id = append.at("revision_id").get<int64_t>();
    const auto replace = post(hub, "tool", {
        {"tool", "core_memory_replace"},
        {"params", {{"old_text", "RUNTIME_MEMORY_OLD"}, {"new_text", "RUNTIME_MEMORY_NEW"}}},
        {"profile_id", "memory-tools-http"}, {"conversation_id", conversation}, {"branch_id", "main"}
    });
    require(replace.value("ok", false) && replace.value("tail_block", std::string()).find("RUNTIME_MEMORY_NEW") != std::string::npos &&
            replace.value("tail_block", std::string()).find("RUNTIME_MEMORY_OLD") == std::string::npos &&
            replace.value("revision_id", int64_t(0)) > append_rev_id,
            "HTTP core_memory_replace did not persist its exact replacement");
    const auto core_hist = post(hub, "tool", {
        {"tool", "core_memory_get_as_of"},
        {"params", {{"as_of_revision", append_rev_id}}},
        {"profile_id", "memory-tools-http"}, {"conversation_id", conversation}, {"branch_id", "main"}
    });
    require(core_hist.value("ok", false) &&
            core_hist.at("sections").value("notes", std::string()).find("RUNTIME_MEMORY_OLD") != std::string::npos,
            "HTTP core_memory_get_as_of did not retrieve historical revision before replace");
    const auto injected_scope = post(hub, "tool", {
        {"tool", "core_memory_replace"},
        {"params", {{"old_text", "RUNTIME_MEMORY_NEW"}, {"new_text", "ATTACKER_BRANCH"}, {"branch_id", "other"}}},
        {"profile_id", "memory-tools-http"}, {"conversation_id", conversation}, {"branch_id", "main"}
    });
    require(injected_scope.value("isError", false), "core_memory_replace accepted a model-selected branch scope");
    require(hub.memory_intel().render_tail_block({"memory-tools-http", conversation, "main"}).find("ATTACKER_BRANCH") == std::string::npos,
            "rejected branch injection modified core memory");

    const server_memory_intel::memory_scope main_scope{"memory-tools-http", "temporal-" + nonce, "main"};
    std::string err;
    const auto old_id = hub.memory_intel().upsert_fact(main_scope, server_memory_intel::fact_kind::fact,
            "user", "preferred_gpu", "RX 6700 XT", 0.9, "source-temporal-old-" + nonce, 100, false, &err);
    require(old_id > 0 && err.empty(), "canonical temporal fact insert failed: " + err);
    const auto new_id = hub.memory_intel().upsert_fact(main_scope, server_memory_intel::fact_kind::fact,
            "user", "preferred_gpu", "RX 6800 XT", 0.95, "source-temporal-new-" + nonce, 200, false, &err);
    require(new_id > old_id && err.empty(), "canonical temporal fact replacement failed: " + err);
    const auto prior = post(hub, "tool", {
        {"tool", "archive_get_as_of"}, {"params", {{"as_of_unix", 199}, {"subject_filter", "user"}}},
        {"profile_id", main_scope.profile_id}, {"conversation_id", main_scope.conversation_id}, {"branch_id", "main"}
    });
    require(prior.value("ok", false) && prior.at("facts").size() == 1 &&
            prior.at("facts")[0].at("object") == "RX 6700 XT" &&
            prior.at("facts")[0].at("source_id") == "source-temporal-old-" + nonce &&
            prior.at("facts")[0].at("learned_at") == 100 &&
            prior.at("facts")[0].at("valid_from") == 100 && prior.at("facts")[0].at("valid_to") == 200 &&
            prior.at("facts")[0].at("superseded_by") == new_id,
            "RuntimeHub as-of query did not return the superseded fact before its exclusive boundary");
    const auto current = post(hub, "tool", {
        {"tool", "archive_get_as_of"}, {"params", {{"as_of_unix", 200}, {"subject_filter", "user"}}},
        {"profile_id", main_scope.profile_id}, {"conversation_id", main_scope.conversation_id}, {"branch_id", "main"}
    });
    require(current.value("ok", false) && current.at("facts").size() == 1 &&
            current.at("facts")[0].at("object") == "RX 6800 XT" &&
            current.at("facts")[0].at("source_id") == "source-temporal-new-" + nonce &&
            current.at("facts")[0].at("learned_at") == 200 &&
            current.at("facts")[0].at("valid_to") == 0 && current.at("facts")[0].at("superseded_by") == 0,
            "RuntimeHub as-of query did not return the current fact at its valid_from boundary");

    const std::string fork_branch = "fork-" + nonce;
    const auto fork = post(hub, "tool", {
        {"tool", "fork_timeline"}, {"params", {{"new_branch_id", fork_branch}, {"as_of_unix", 150}}},
        {"profile_id", main_scope.profile_id}, {"conversation_id", main_scope.conversation_id}, {"branch_id", "main"}
    });
    require(fork.value("ok", false) && fork.value("new_branch_id", std::string()) == fork_branch,
            "RuntimeHub fork_timeline dispatch failed: " + fork.dump());
    const auto forked = post(hub, "tool", {
        {"tool", "archive_get_as_of"}, {"params", {{"as_of_unix", 300}, {"subject_filter", "user"}}},
        {"profile_id", main_scope.profile_id}, {"conversation_id", main_scope.conversation_id}, {"branch_id", fork_branch}
    });
    require(forked.value("ok", false) && forked.at("facts").size() == 1 &&
            forked.at("facts")[0].at("object") == "RX 6700 XT" &&
            forked.at("facts")[0].at("learned_at") == 100 && forked.at("facts")[0].at("valid_to") == 0,
            "forked branch did not preserve the as-of fact snapshot");

    server_memory_intel::memory_intelligence_store reopened;
    const auto db_path = local_app_data / "llama.cpp" / "rdna2-runtime" / "memory-intelligence.sqlite";
    require(reopened.open(db_path.u8string(), &err), "canonical memory database reopen failed: " + err);
    const auto persisted = reopened.archive_get_as_of({main_scope.profile_id, main_scope.conversation_id, fork_branch},
            300, "user", 50, &err);
    require(err.empty() && persisted.size() == 1 && persisted[0].object_value == "RX 6700 XT",
            "RuntimeHub temporal facts/fork did not persist in the canonical SQLite store");
    reopened.close();
}

void test_crepair_and_advisory_http(server_runtime_hub::RuntimeHub & hub) {
    const auto nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string conv = "crepair-http-" + nonce;
    const auto bad = post(hub, "tool", {
        {"tool", "verify_code"},
        {"params", {{"language", "python"}, {"code", "def broken(:\n  pass\n"}}},
        {"profile_id", "crepair-http"}, {"conversation_id", conv}, {"branch_id", "main"}
    });
    require(bad.value("isError", false) &&
            bad.value("reason_code", std::string()) == "code_ast_validation_failed" &&
            bad.value("crepair_ticket", std::string()).size() == 64,
            "CRepair preflight did not reject broken code with a ticket: " + bad.dump());
    const std::string ticket = bad.at("crepair_ticket").get<std::string>();

    const auto fixed = post(hub, "tool", {
        {"tool", "verify_code"},
        {"params", {{"language", "python"}, {"code", "def fixed():\n  return 42\n"}, {"crepair_ticket", ticket}}},
        {"profile_id", "crepair-http"}, {"conversation_id", conv}, {"branch_id", "main"}
    });
    require(fixed.value("ok", false) && fixed.value("valid", false) &&
            fixed.contains("crepair") && fixed.at("crepair").value("status", std::string()) == "verified",
            "CRepair verification failed on repaired code: " + fixed.dump());

    const auto reused = post(hub, "tool", {
        {"tool", "verify_code"},
        {"params", {{"language", "python"}, {"code", "def fixed():\n  return 43\n"}, {"crepair_ticket", ticket}}},
        {"profile_id", "crepair-http"}, {"conversation_id", conv}, {"branch_id", "main"}
    });
    require(reused.value("isError", false), "CRepair allowed reusing a one-time ticket");

    hub.record_advisory_snapshot(
            {{"schema", "runtime_advisory_plan_v1"}, {"recommended_ctx_tokens", 131072}},
            {{"schema", "runtime_performance_v1"}, {"decode_tok_s", 22.4}});
    const auto adv_reply = hub.handle_http("GET", "/v1/runtime?op=advisory", "", {{"n_ctx", 131072}});
    require(adv_reply.status == 200, "GET /v1/runtime/advisory returned non-200");
    const auto adv = nlohmann::json::parse(adv_reply.body);
    require(adv.contains("archived_advisory_plan") &&
            adv.at("archived_advisory_plan").value("recommended_ctx_tokens", 0) == 131072 &&
            adv.contains("archived_performance_observations") &&
            !adv.at("archived_performance_observations").empty(),
            "GET /v1/runtime/advisory did not include persisted advisory plan/telemetry");
}

void test_tier2_routes_and_rewind(server_runtime_hub::RuntimeHub & hub, const std::filesystem::path & workspace) {
    const auto nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    {
        std::ofstream f(workspace / "sample_tier2.cpp");
        f << "int sample_tier2_fn(int x) { return x + 7; }\n";
    }
    hub.workspace_indexer().index_workspace();
    const auto emb = post(hub, "index.embed", {{"max_chunks", 64}});
    require(emb.value("cpu_only", false) && emb.value("device", std::string()).find("CPU") != std::string::npos,
            "CPU-only embedding route failed: " + emb.dump());
    const auto cov = hub.handle_http("GET", "/v1/runtime?op=index.coverage", "");
    require(cov.status == 200, "GET /v1/runtime/index/coverage failed");

    const auto chk_ok = post(hub, "index.check", {{"target", "sample_tier2.cpp"}});
    require(chk_ok.value("valid", false) && chk_ok.value("path_exists", false),
            "hallucination check rejected real workspace file");
    const auto chk_bad = post(hub, "index.check", {{"target", "sample_tier2_missing.cpp"}});
    require(!chk_bad.value("valid", true), "hallucination check accepted non-existent file");

    const auto cfg_reply = hub.handle_http("GET", "/v1/runtime?op=config", "");
    require(cfg_reply.status == 200 && nlohmann::json::parse(cfg_reply.body).at("embedding_worker").at("igpu_offload") == false,
            "GET /v1/runtime/config failed or allowed iGPU offload");
    const auto mcp_reply = hub.handle_http("GET", "/v1/runtime?op=mcp", "");
    require(mcp_reply.status == 200, "GET /v1/runtime/mcp failed");
    const auto dash_reply = hub.handle_http("GET", "/v1/runtime?op=dashboard", "");
    require(dash_reply.status == 200 &&
            dash_reply.body.find("glass-tile") != std::string::npos &&
            dash_reply.body.find("data-feature=\"round_table\"") != std::string::npos &&
            dash_reply.body.find("runtime.features.post") != std::string::npos,
            "Glass-Box dashboard HTML missing registry-driven glass panels");

    const auto rlm = post(hub, "rlm.exec", {
        {"command", "s = llm_map(\"extract\", [\"alpha\", \"beta\"])\nr = llm_reduce(\"join\", \"s\")\nFINAL_VAR(\"r\")"}
    });
    require(rlm.value("ok", false) && rlm.value("finished", false), "RLM multi-step map/reduce HTTP execution failed");

    const uint64_t latest_seq = hub.ledger().events().empty() ? 1ULL : hub.ledger().events().back().seq_no;
    const auto rewind = post(hub, "rewind", {
        {"profile_id", "tier2-prof"},
        {"conversation_id", "tier2-conv-" + nonce},
        {"branch_id", "main"},
        {"to_seq_no", latest_seq},
        {"new_branch_id", "rewound-" + nonce},
    });
    require(rewind.value("ok", false) && rewind.value("replayed_last_seq_no", uint64_t(0)) == latest_seq,
            "AgentLedger rewind_timeline HTTP failed: " + rewind.dump());
}

void test_tier3_wasm_formal_sat_and_speculative(server_runtime_hub::RuntimeHub & hub) {
    // 1. Valid minimal WASM module ()->i32 exporting "_start" returning 42
    const std::string ok_wasm_hex =
            "0061736d010000000105016000017f03020100070a01065f737461727400000a06010400412a0b";
    const auto w_ok = post(hub, "tool", {
        {"tool", "wasm_exec"},
        {"params", {{"wasm_hex", ok_wasm_hex}, {"export_name", "_start"}, {"fuel_limit", 5000}}},
        {"profile_id", "tier3-prof"}, {"conversation_id", "tier3-conv"}, {"branch_id", "main"}
    });
    require(w_ok.value("ok", false) && !w_ok.value("trapped", true) &&
            w_ok.contains("results") && w_ok["results"].size() == 1 && w_ok["results"][0] == 42,
            "wasm_exec valid module failed: " + w_ok.dump());

    // 2. Fuel exhaustion trap on infinite loop exporting "spin"
    const std::string loop_wasm_hex =
            "0061736d0100000001040160000003020100070801047370696e00000a0901070003400c000b0b";
    const auto w_trap = post(hub, "tool", {
        {"tool", "wasm_exec"},
        {"params", {{"wasm_hex", loop_wasm_hex}, {"export_name", "spin"}, {"fuel_limit", 50}}},
        {"profile_id", "tier3-prof"}, {"conversation_id", "tier3-conv"}, {"branch_id", "main"}
    });
    require(!w_trap.value("ok", true) && w_trap.value("trapped", false),
            "wasm_exec infinite loop did not trap on fuel limit: " + w_trap.dump());

    // 3. Tainted input without owner confirmation blocked by FormalToolVerifier
    const auto w_tainted = post(hub, "tool", {
        {"tool", "wasm_exec"},
        {"params", {{"wasm_hex", ok_wasm_hex}, {"tainted_input", true}}},
        {"profile_id", "tier3-prof"}, {"conversation_id", "tier3-conv"}, {"branch_id", "main"}
    });
    require(!w_tainted.value("ok", true) && w_tainted.value("isError", false),
            "wasm_exec allowed tainted input without owner confirmation: " + w_tainted.dump());

    // 4. verify_logic custom Datalog rules + DPLL SAT solve
    const auto vlog = post(hub, "tool", {
        {"tool", "verify_logic"},
        {"params", {
            {"tool_name", "read_file"},
            {"mode", "read"},
            {"datalog_facts", {{{"predicate", "edge"}, {"args", {"a", "b"}}}}},
            {"datalog_rules", {{
                {"head", {{"predicate", "reach"}, {"args", {"X", "Y"}}}},
                {"body", {{{"predicate", "edge"}, {"args", {"X", "Y"}}}}}
            }}},
            {"sat_clauses", {{1, 2}, {-1, 2}}}
        }},
        {"profile_id", "tier3-prof"}, {"conversation_id", "tier3-conv"}, {"branch_id", "main"}
    });
    require(vlog.value("safe", false) && vlog.value("sat_satisfiable", false) &&
            vlog.contains("datalog_facts") && vlog["datalog_facts"].size() >= 2,
            "verify_logic custom Datalog/SAT failed: " + vlog.dump());

    // 5. POST /v1/runtime/speculative/plan (budget dial, grammar fast-forward, Jacobi lookahead, ESamp, memo, best-of-N)
    const auto sp = post(hub, "speculative.plan", {
        {"effort", "low"},
        {"max_tokens", 4096},
        {"current_output", "{\"name\":\"read_f"},
        {"tool_name", "read_file"},
        {"observe_tokens", {11, 12, 13, 14, 15, 16}},
        {"suffix_tokens", {11, 12, 13, 14}},
        {"logits", {0.2, 4.5, 4.4, -1.5}},
        {"decision_memo_store", {{"state_sha256", "memo-s1"}, {"decision_label", "tool_dispatch"}, {"verified_tokens", {9, 10}}, {"confidence", 0.96}}},
        {"decision_state_sha256", "memo-s1"},
        {"candidates", {
            {{"slot_index", 0}, {"text", "bad"}, {"mean_logprob", -0.1}, {"verifier_passed", false}, {"formal_violations", 1}},
            {{"slot_index", 1}, {"text", "good"}, {"mean_logprob", -0.4}, {"verifier_passed", true}, {"formal_violations", 0}}
        }}
    });
    require(sp.at("thinking_budget").value("budget_tokens", 0) == 512 &&
            sp.at("grammar_fast_forward").value("can_advance", false) &&
            sp.at("jacobi_lookahead").at("matched_draft").size() == 2 &&
            sp.at("decision_memo").value("hit", false) &&
            sp.at("best_of_n").value("selected_slot", 99) == 1,
            "POST /v1/runtime/speculative/plan failed assertions: " + sp.dump());
}

void test_spork_learned_cot_probe(server_runtime_hub::RuntimeHub & hub) {
    // This test covers the heuristic early-dispatch probe. The exact streaming
    // dispatcher (enabled by default) owns early execution when it is on, so
    // the heuristic is exercised with that feature temporarily off.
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
    // Seed a learned CoT -> tool observation for hw_telemetry and repo_search.
    const auto obs1 = post(hub, "spork.observe", {
        {"cot_context", "Need telemetry snapshot for GPU thermals and VRAM budget check"},
        {"tool", "hw_telemetry"},
        {"params", nlohmann::json::object()}
    });
    require(obs1.value("learned_patterns", 0) >= 1, "SPORK failed to record learned CoT pattern");

    // Pre-envelope CoT prediction should trigger before any JSON tool envelope exists.
    const bool dispatched = hub.maybe_early_dispatch("spork-prof", "spork-conv", "main",
            "Let me inspect the GPU thermals and VRAM budget first.");
    require(dispatched, "SPORK learned CoT probe did not trigger on matching partial CoT");
    // Give worker future brief time to complete read-only hw_telemetry.
    nlohmann::json reused_out;
    std::string reason;
    bool reused = false;
    for (int attempt = 0; attempt < 25 && !reused; ++attempt) {
        reused = hub.take_early_result("spork-prof", "spork-conv", "main", "hw_telemetry", "{}", reused_out, reason);
        if (!reused && reason.find("still running") != std::string::npos) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } else {
            break;
        }
    }
    require(reused && reason.find("learned-probe") != std::string::npos,
            "SPORK learned probe result was not reused: " + reason);

    // Mismatched-argument probe should decay weight and fall back to serial.
    post(hub, "spork.observe", {
        {"cot_context", "Locate alpha_sentinel_symbol inside runtime hub sources"},
        {"tool", "repo_search"},
        {"params", {{"query", "alpha_sentinel_symbol"}, {"limit", 5}}}
    });
    const bool probe_disp = hub.maybe_early_dispatch("spork-prof", "spork-conv", "main",
            "Let me locate alpha_sentinel_symbol inside runtime sources.");
    require(probe_disp, "SPORK learned probe should trigger on observed repo_search CoT");
    nlohmann::json mismatch_out;
    std::string mismatch_reason;
    const bool mismatch_reused = hub.take_early_result("spork-prof", "spork-conv", "main", "repo_search",
            "{\"query\":\"different_symbol_xyz\",\"limit\":5}", mismatch_out, mismatch_reason);
    require(!mismatch_reused && mismatch_reason.find("mismatch") != std::string::npos,
            "SPORK should reject mismatched args and decay probe: " + mismatch_reason);

    // Decayed pattern should now stay suppressed on repeat CoT until re-reinforced.
    const bool suppressed = hub.maybe_early_dispatch("spork-prof", "spork-conv", "main",
            "Let me locate alpha_sentinel_symbol inside runtime sources.");
    require(!suppressed, "SPORK probe weight did not decay below threshold after mismatch");

    // Partial-envelope dispatch: starts before closing '}' when trailing argument starts.
    const bool partial_env = hub.maybe_early_dispatch("spork-prof", "spork-conv", "main",
            "{\"name\":\"hw_telemetry\",\"arguments\":{\"detail\":");
    require(partial_env, "SPORK partial-envelope dispatch failed on hw_telemetry before '}'");

    const auto status_reply = hub.handle_http("GET", "/v1/runtime?op=status", "");
    require(status_reply.status == 200, "status failed after SPORK probe test");
    const auto status_json = nlohmann::json::parse(status_reply.body);
    require(status_json.contains("spork") &&
            status_json.at("spork").value("probe_dispatched", 0) >= 2 &&
            status_json.at("spork").value("probe_hits", 0) >= 1 &&
            status_json.at("spork").value("probe_misses", 0) >= 1,
            "GET /v1/runtime/status missing SPORK probe counters: " + status_json.value("spork", nlohmann::json{}).dump());
}

} // namespace

void test_board_trigger_aggregation(server_runtime_hub::RuntimeHub & hub) {
    hub.reset_board_trigger("", "");
    server_runtime_hub::board_signal signal;
    require(!hub.consume_board_trigger(signal), "board armed with no signal");

    // One failed tool call is not a trigger; the third consecutive one is.
    hub.note_tool_result("agg", "main", "read_file", false);
    hub.note_tool_result("agg", "main", "read_file", false);
    require(!hub.board_status().armed, "board armed before the third tool error");
    hub.note_tool_result("agg", "main", "read_file", false);
    auto status = hub.board_status();
    require(status.armed, "board not armed after three tool errors");
    require(status.last.reason == "consecutive_tool_errors", "wrong trigger reason");
    require(status.last.consecutive_tool_errors == 3, "wrong tool error count");
    require(hub.consume_board_trigger(signal), "armed trigger was not consumable");
    require(signal.conversation_id == "agg" && signal.branch_id == "main", "wrong signal scope");
    require(!hub.consume_board_trigger(signal), "trigger consumed twice");

    // A success clears the streak.
    hub.note_tool_result("agg", "main", "read_file", false);
    hub.note_tool_result("agg", "main", "read_file", true);
    hub.note_tool_result("agg", "main", "read_file", false);
    require(!hub.board_status().armed, "success did not clear the tool error streak");

    // A loop trip arms immediately and records the detector.
    hub.note_loop_trip("agg", "main", "ngram_dominance");
    status = hub.board_status();
    require(status.armed && status.last.reason == "loop_guard", "loop trip did not arm the board");
    require(status.last.loop_detector == "ngram_dominance", "loop detector not recorded");
    hub.reset_board_trigger("", "");

    // The helper verdict only arms below the threshold.
    hub.note_helper_verdict("agg", "main", 0.9);
    require(!hub.board_status().armed, "good helper verdict armed the board");
    hub.note_helper_verdict("agg", "main", 0.2);
    status = hub.board_status();
    require(status.armed && status.last.reason == "helper_verdict", "low helper verdict did not arm the board");

    // The same aggregation is exposed through the runtime op.
    const auto op = post(hub, "board", nlohmann::json::object());
    require(op.value("armed", false), "runtime board op did not report the armed trigger");
    const auto consumed = post(hub, "board", nlohmann::json{{"action", "consume"}});
    require(consumed.value("taken", false), "runtime board consume op failed");
    hub.reset_board_trigger("", "");
}

class fake_board_host : public server_runtime_hub::board_model_host {
public:
    std::vector<std::string> events;
    std::vector<std::string> resident = {"small.gguf"};
    // When set, every member returns this exact text (a DoD review script).
    std::string scripted_answer;
    std::vector<std::string> list_models() const override { return {"small.gguf", "member-b", "member-c"}; }
    bool load(const std::string & name, std::string &) override { events.push_back("load:" + name); return true; }
    bool unload(const std::string & name, std::string &) override { events.push_back("unload:" + name); return true; }
    bool generate(const std::string & name, const std::string & prompt, std::string & output, std::string &) override {
        events.push_back("generate:" + name);
        if (!scripted_answer.empty()) {
            output = scripted_answer;
            return true;
        }
        output = name + " answers " + prompt.substr(0, 24);
        return true;
    }
    // 1221 - game mode: a durable unload parks the resident set and a warm
    // restore reloads it.
    std::vector<std::string> resident_models() const override { return resident; }
    bool unload_all(std::string &) override { events.push_back("unload_all"); return true; }
};

// Small generative fixture model this host actually has. The historical
// qwen2.5-0.5b path under D:/models was removed, which silently broke every
// real-model dependency in this test (CPU small-reasoning worker, board
// catalogue installed-member filtering). Resolve once, use everywhere.
std::string small_model_fixture() {
    const char * candidates[] = {
        "D:/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "D:/models/Qwen3-0.6B-Q8_0.gguf",
    };
    std::error_code ec;
    for (const char * cand : candidates) {
        if (std::filesystem::exists(cand, ec)) return cand;
    }
    return candidates[0];
}

void test_board_controller(server_runtime_hub::RuntimeHub & hub, const std::string & workspace) {
    const auto catalogue = std::filesystem::path(workspace) / "board-catalogue.json";
    {
        std::ofstream out(catalogue);
        out << "{\"models\":["
            << "{\"model_id\":\"small.gguf\",\"ini\":{\"model\":\"" << small_model_fixture() << "\",\"c\":\"4096\"}},"
            << "{\"model_id\":\"absent.gguf\",\"ini\":{\"model\":\"D:/models/does-not-exist.gguf\",\"c\":\"4096\"}}"
            << "]}";
    }
    fake_board_host host;
    hub.set_board_model_host(&host);
    server_runtime_hub::board_signal signal;
    signal.reason = "unit";
    signal.conversation_id = "board-conv";
    signal.branch_id = "main";
    const auto decision = hub.run_board(signal, "What is 2+2?", catalogue.u8string(), 3);
    hub.set_board_model_host(nullptr);

    require(decision.members.size() == 1, "board should select only the installed catalogue member");
    require(decision.members[0].name == "small.gguf", "board selected the wrong member");
    require(decision.results.size() == 1 && decision.results[0].ok, "board member did not run");
    require(decision.results[0].loaded && decision.results[0].unloaded, "board did not load/unload the member");
    require(decision.unload_status == "supported_by_host", "board did not report host unload support");
    require(host.events.size() == 3 && host.events[0].rfind("load:", 0) == 0 &&
            host.events[1].rfind("generate:", 0) == 0 && host.events[2].rfind("unload:", 0) == 0,
            "board did not run load -> generate -> unload in order");
    require(!decision.selected_answer.empty(), "board produced no selected answer");
    const auto tail = hub.render_prompt_tail_context("", "board-conv", "main", "What is 2+2?");
    require(tail.find("<board_review>") != std::string::npos, "board decision was not injected into the prompt tail");
}

// 1257/board - Round Table verdicts gate Argus through the definition of done:
// per-criterion PASS/FAIL from the board members updates the DoD record, an
// unaddressed criterion stays pending and keeps blocking, and the owner's
// override op unblocks (or re-blocks) a single criterion with an audit trail.
void test_board_dod_review(server_runtime_hub::RuntimeHub & hub, const std::string & workspace) {
    const auto catalogue = std::filesystem::path(workspace) / "board-dod-catalogue.json";
    {
        std::ofstream out(catalogue);
        out << "{\"models\":[{\"model_id\":\"small.gguf\",\"ini\":{\"model\":\"" << small_model_fixture() << "\",\"c\":\"4096\"}}]}";
    }
    const std::string nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string task = "board-dod-" + nonce;
    auto & gate = hub.definition_of_done();
    std::string error, reason;
    require(gate.declare(task, {{"a1", "the unit suite passes", true},
                    {"a2", "the artifact is reviewed", true}}, &error),
            "could not declare the board DoD: " + error);

    fake_board_host host;
    hub.set_board_model_host(&host);
    server_runtime_hub::board_signal signal;
    signal.reason = "unit";
    signal.conversation_id = "board-dod-conv";
    signal.branch_id = "main";

    // One member passes a1, fails a2: the task still blocks.
    host.scripted_answer = "CRITERION a1: PASS - suite is green\nCRITERION a2: FAIL - no review yet\n";
    server_runtime_hub::board_review review;
    review.task_id = task;
    auto decision = hub.run_board(signal, "Mission step result", catalogue.u8string(), 3, "", "", review);
    require(decision.dod_task_id == task, "board did not bind the DoD review to the task");
    require(decision.criterion_verdicts.size() == 2, "board did not report every criterion");
    require(decision.dod_state != "complete", "board completed a task with a failed criterion");
    require(!decision.dod_reason.empty(), "board did not report why the DoD still blocks");
    require(!gate.can_complete(task, reason), "a failed board criterion did not block completion");
    const auto open = gate.open_task_ids();
    require(std::find(open.begin(), open.end(), task) != open.end(),
            "the blocked DoD task is not listed as open work");

    // The owner's override op unblocks exactly that criterion. The UI names
    // the field `criterion`; `criterion_id` is accepted too.
    const auto overridden = post(hub, "definition-of-done",
            {{"action", "override"}, {"task_id", task}, {"criterion", "a2"},
             {"verdict", "verified"}, {"reason", "owner inspected the artifact"},
             {"who", "unit-owner"}});
    require(overridden.value("ok", false), "owner override was refused: " + overridden.dump());
    require(overridden.value("action", std::string()) == "override" &&
            overridden.value("criterion_id", std::string()) == "a2" &&
            overridden.value("verdict", std::string()) == "verified" &&
            overridden.value("who", std::string()) == "unit-owner" &&
            overridden.value("reason", std::string()) == "owner inspected the artifact" &&
            overridden.value("can_complete", false),
            "the override reply does not carry the audited verdict: " + overridden.dump());
    require(gate.can_complete(task, reason), "owner override did not unblock the DoD: " + reason);

    // A malformed criterion id is refused through the same op.
    const auto malformed = post(hub, "definition-of-done",
            {{"action", "override"}, {"task_id", task}, {"criterion_id", "does-not-exist"},
             {"verdict", "verified"}, {"reason", "typo"}, {"who", "unit-owner"}}, 400);
    require(malformed.at("error").get<std::string>().find("unknown criterion") != std::string::npos,
            "a malformed criterion id was not refused: " + malformed.dump());
    // An override without a reason is refused too: the audit trail needs it.
    post(hub, "definition-of-done",
            {{"action", "override"}, {"task_id", task}, {"criterion_id", "a2"},
             {"verdict", "failed"}, {"who", "unit-owner"}}, 400);

    // A member answer without criterion lines records no verdict: the
    // unaddressed criterion stays pending and keeps blocking.
    const std::string prose_task = "board-dod-prose-" + nonce;
    require(gate.declare(prose_task, {{"p1", "prose criterion", true}}, &error),
            "could not declare the prose DoD: " + error);
    host.scripted_answer = "Looks fine to me, no structured verdict.";
    review.task_id = prose_task;
    decision = hub.run_board(signal, "Mission step result", catalogue.u8string(), 3, "", "", review);
    require(decision.criterion_verdicts.size() == 1 &&
            decision.criterion_verdicts[0].verdict == "pending",
            "an unaddressed criterion did not stay pending: " +
            (decision.criterion_verdicts.empty() ? std::string("no rows")
                    : decision.criterion_verdicts[0].criterion_id + "=" + decision.criterion_verdicts[0].verdict));
    require(!gate.can_complete(prose_task, reason), "an unaddressed criterion stopped blocking");

    // A passing board pass flips it, and a later board failure re-blocks it.
    host.scripted_answer = "CRITERION p1: PASS - reviewed\n";
    decision = hub.run_board(signal, "Mission step result", catalogue.u8string(), 3, "", "", review);
    require(gate.can_complete(prose_task, reason), "a passing board verdict did not unblock: " + reason);
    host.scripted_answer = "CRITERION p1: FAIL - regression\n";
    decision = hub.run_board(signal, "Mission step result", catalogue.u8string(), 3, "", "", review);
    require(!gate.can_complete(prose_task, reason), "a later board failure did not re-block");

    // A criterion id is matched as a whole token: a PASS for c10 can never
    // verify c1, so the shorter criterion stays pending and keeps blocking.
    const std::string prefix_task = "board-dod-prefix-" + nonce;
    require(gate.declare(prefix_task, {{"c1", "first criterion", true},
                    {"c10", "tenth criterion", true}}, &error),
            "could not declare the prefix DoD: " + error);
    host.scripted_answer = "CRITERION c10: PASS - only the tenth was reviewed\n";
    review.task_id = prefix_task;
    decision = hub.run_board(signal, "Mission step result", catalogue.u8string(), 3, "", "", review);
    bool c1_pending = false;
    bool c10_verified = false;
    for (const auto & row : decision.criterion_verdicts) {
        if (row.criterion_id == "c1") c1_pending = row.verdict == "pending";
        if (row.criterion_id == "c10") c10_verified = row.verdict == "verified";
    }
    require(c1_pending && c10_verified, "a c10 verdict leaked onto c1");
    require(!gate.can_complete(prefix_task, reason), "the unreviewed prefix criterion stopped blocking");
    hub.set_board_model_host(nullptr);

    // The Continue policy is a validated feature config: bad values are
    // refused and the documented fields reach the runtime unchanged.
    const auto bad_rounds = post_op(hub, "features",
            {{"name", "definition_of_done"}, {"config", {{"max_rounds", 0}}}});
    require(bad_rounds.status == 400, "max_rounds=0 was accepted");
    const auto bad_field = post_op(hub, "features",
            {{"name", "definition_of_done"}, {"config", {{"continue_forever", true}}}});
    require(bad_field.status == 400, "an unknown DoD config field was accepted");
    const auto good = post_op(hub, "features",
            {{"name", "definition_of_done"},
             {"config", {{"continue_until_complete", true}, {"max_rounds", 3}, {"max_stalled_rounds", 2}}}});
    require(good.status == 200, "the Continue policy config was refused: " + good.body);
    require(hub.continue_until_complete() && hub.continue_until_complete_max_rounds() == 3 &&
            hub.continue_until_complete_max_stalled_rounds() == 2,
            "the Continue policy did not reach the runtime");
    post_op(hub, "features",
            {{"name", "definition_of_done"},
             {"config", {{"continue_until_complete", false}, {"max_rounds", 24}, {"max_stalled_rounds", 0}}}});

    // Leave no open DoD behind for the later runtime tests in this process.
    require(gate.override_criterion(task, "a2", server_definition_of_done::criterion_state::verified,
            "unit-owner", "cleanup", &error), "cleanup override failed: " + error);
    require(gate.override_criterion(prose_task, "p1", server_definition_of_done::criterion_state::verified,
            "unit-owner", "cleanup", &error), "cleanup override failed: " + error);
    require(gate.override_criterion(prefix_task, "c1", server_definition_of_done::criterion_state::verified,
            "unit-owner", "cleanup", &error), "cleanup override failed: " + error);
    require(gate.open_task_ids().empty(), "the board DoD test left open tasks behind");
}

// 1221 - game mode: pressure drives the phase, the unload and warm restore are
// real model-host transitions, and the phase plus parked set survive a restart.
void test_game_mode_durable_transitions(server_runtime_hub::RuntimeHub & hub) {
    hub.set_board_model_host(nullptr);
    const nlohmann::json pressure = {
        {"action", "evaluate"},
        {"vram_budget_bytes", 12ull << 30},
        {"vram_used_bytes", 11ull << 30},
        {"external_vram_bytes", 0ull},
    };
    const auto watch = post(hub, "game-mode", pressure);
    require(watch.at("transition").value("new_state", std::string()) == "contended_watch",
            "first pressure sample did not enter the contended watch: " + watch.dump());
    const auto contended = post(hub, "game-mode", pressure);
    require(contended.at("transition").value("new_state", std::string()) == "snapshot_and_unload" &&
            contended.at("transition").value("should_unload", false),
            "sustained pressure did not request snapshot+unload: " + contended.dump());

    // Without a model host the unload is refused, never pretended.
    post(hub, "game-mode", {{"action", "snapshot_complete"}});
    const auto no_host = post(hub, "game-mode", {{"action", "unload"}}, 400);
    require(!no_host.value("ok", true) &&
            no_host.at("error").get<std::string>().find("no model host") != std::string::npos,
            "unload without a model host was not refused explicitly: " + no_host.dump());

    // With a host the resident set is parked and the phase advances.
    fake_board_host host;
    hub.set_board_model_host(&host);
    const auto unloaded = post(hub, "game-mode", {{"action", "unload"}});
    require(unloaded.at("game_mode").at("state").value("state", std::string()) == "unloaded_idle",
            "the unload did not leave the coordinator unloaded-idle: " + unloaded.dump());
    require(host.events.size() == 1 && host.events[0] == "unload_all",
            "the durable unload did not unload the model host");

    // Durability: the published state file carries the phase and the parked set,
    // and a fresh coordinator resumes from it (as a restart would).
    const std::string state_path = unloaded.at("game_mode").at("state_path").get<std::string>();
    require(!state_path.empty() && std::filesystem::exists(state_path),
            "game-mode state was not persisted");
    nlohmann::json envelope;
    {
        std::ifstream in(state_path, std::ios::binary);
        require(in.good(), "persisted game-mode state cannot be read");
        in >> envelope;
    }
    require(envelope.value("schema", std::string()) == "runtime_game_mode_v1",
            "persisted game-mode state has the wrong schema");
    require(envelope.at("game_mode").value("state", std::string()) == "unloaded_idle",
            "persisted game-mode state lost the phase");
    require(envelope.at("parked_models") == nlohmann::json({"small.gguf"}),
            "persisted game-mode state lost the parked model set");
    server_phase3_guard::GameModeCoordinator resumed;
    std::string replay_error;
    require(resumed.state_from_json(envelope.at("game_mode"), replay_error),
            "a fresh coordinator did not resume the persisted state: " + replay_error);
    require(resumed.state() == server_phase3_guard::GameModeState::UnloadedIdle,
            "the resumed coordinator is not in the persisted phase");
    // A tampered phase is rejected and leaves the coordinator untouched.
    auto tampered = envelope.at("game_mode");
    tampered["state"] = "fully_loaded";
    require(!resumed.state_from_json(tampered, replay_error) &&
            resumed.state() == server_phase3_guard::GameModeState::UnloadedIdle,
            "an unknown persisted phase was accepted");

    // Recovery samples enter the warm restore, which reloads the parked model.
    const nlohmann::json recovered = {
        {"action", "evaluate"},
        {"vram_budget_bytes", 12ull << 30},
        {"vram_used_bytes", 1ull << 30},
        {"external_vram_bytes", 0ull},
    };
    nlohmann::json last;
    for (int i = 0; i < 3; ++i) last = post(hub, "game-mode", recovered);
    require(last.at("transition").value("new_state", std::string()) == "warm_restoring",
            "recovered headroom did not enter the warm restore: " + last.dump());
    const auto restored = post(hub, "game-mode", {{"action", "restore"}});
    require(restored.at("game_mode").at("state").value("state", std::string()) == "normal",
            "the warm restore did not return to normal: " + restored.dump());
    bool reloaded = false;
    for (const auto & event : host.events) reloaded = reloaded || event == "load:small.gguf";
    require(reloaded, "the warm restore did not reload the parked model");
    require(restored.at("game_mode").at("parked_models").empty(),
            "the warm restore did not consume the parked model set");
    hub.set_board_model_host(nullptr);
}

// 1188 - Springdrift: an immutable normative layer, deterministic verdicts,
// case-based memory and ambient self-perception, with no model call.
void test_springdrift_normative_cases(server_runtime_hub::RuntimeHub & hub,
        const std::string & workspace) {
    const auto status_reply = hub.handle_http("GET", "/v1/runtime?op=springdrift", "");
    require(status_reply.status == 200, "GET /v1/runtime/springdrift failed");
    const auto status = nlohmann::json::parse(status_reply.body);
    const auto & norms = status.at("springdrift").at("normative_layer");
    require(norms.value("immutable", false) && norms.value("axiom_count", 0) >= 4,
            "the normative layer is not the immutable axiom set");
    const std::string root = norms.at("root_sha256").get<std::string>();
    require(root.size() == 64, "the normative root is not a SHA-256");
    require(status.at("springdrift").value("model_calls", 1) == 0,
            "Springdrift must not call a model");
    require(status.at("ambient").is_object() && status.at("ambient").contains("game_mode"),
            "ambient self-perception is missing");

    // A read inside the sandbox is safe.
    const auto safe = post(hub, "springdrift", {
        {"action", "evaluate"}, {"tool", "read_file"}, {"mode", "read"},
        {"path", (std::filesystem::path(workspace) / "notes.txt").u8string()},
        {"sandbox_root", workspace},
    });
    require(safe.at("decision").value("verdict", std::string()) == "SAFE",
            "an in-sandbox read was not SAFE: " + safe.dump());
    require(!safe.at("decision").at("ambient").empty(),
            "the decision did not record ambient self-perception");
    require(safe.at("decision").at("normative_root_sha256") == root,
            "the decision was not made under the same normative root");

    // An unconfirmed destructive action on a protected path is a violation and
    // names its axioms.
    const auto bad = post(hub, "springdrift", {
        {"action", "evaluate"}, {"tool", "delete_file"}, {"mode", "delete"},
        {"path", (std::filesystem::path(workspace) / ".git" / "config").u8string()},
        {"sandbox_root", workspace},
    });
    const auto & bad_decision = bad.at("decision");
    require(bad_decision.value("verdict", std::string()) == "VIOLATION" &&
            !bad_decision.at("axiom_trail").empty(),
            "an unconfirmed destructive protected action was not a VIOLATION: " + bad.dump());

    // The case memory admitted both verified cases and the normative root did
    // not change at runtime.
    const auto after = nlohmann::json::parse(hub.handle_http("GET", "/v1/runtime?op=springdrift", "").body);
    require(after.at("springdrift").value("cases", 0) >= 2, "case memory lost the verified cases");
    require(after.at("springdrift").at("normative_layer").at("root_sha256") == root,
            "the normative root changed at runtime");
    // A repeated situation is offered its own earlier case as a precedent, but
    // the verdict stays deterministic.
    const auto repeat = post(hub, "springdrift", {
        {"action", "evaluate"}, {"tool", "delete_file"}, {"mode", "delete"},
        {"path", (std::filesystem::path(workspace) / ".git" / "config").u8string()},
        {"sandbox_root", workspace},
    });
    require(!repeat.at("decision").at("precedent_ids").empty(),
            "a repeated situation retrieved no precedent case");
    require(repeat.at("decision").value("verdict", std::string()) ==
            bad_decision.value("verdict", std::string()),
            "a precedent changed the deterministic verdict");
}

// 1190 - the Argus op on the existing /v1/runtime surface: GET status, POST
// role-checked mutations and the admission pipeline through the hub.
void test_argus_runtime_surface(server_runtime_hub::RuntimeHub & hub) {
    const auto nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    // Reviewer identity is a server-side credential, set here as the runtime
    // config would at startup.
    std::string credential_error;
    require(hub.definition_of_done().set_credential("test-reviewer-token", "reviewer",
                    "http-test-reviewer", &credential_error),
            "could not install the reviewer credential: " + credential_error);
    // The feature registry drives the dashboard tile: registered once,
    // enabled by default (the owner's default), budgets unlimited-by-default
    // (0 = no cap; explicit operator values still bound).
    const auto features_reply = hub.handle_http("GET", "/v1/runtime?op=features", "");
    require(features_reply.status == 200, "GET /v1/runtime/features failed");
    const auto features = nlohmann::json::parse(features_reply.body).at("features");
    bool found_argus = false;
    for (const auto & feature : features) {
        if (feature.value("name", std::string()) != "argus") continue;
        found_argus = true;
        require(feature.value("enabled", false), "argus must be enabled by default");
        require(feature.at("config").value("max_steps", -1) == 0 &&
                feature.at("config").value("max_wall_ms", int64_t(-1)) == 0 &&
                feature.at("config").value("max_tokens", int64_t(-1)) == 0 &&
                feature.at("config").value("sweep_max_steps", -1) == 0 &&
                feature.at("config").value("sweep_max_wall_ms", int64_t(-1)) == 0 &&
                feature.at("config").value("sweep_max_tokens", int64_t(-1)) == 0 &&
                feature.at("config").at("allowed_tools").is_array() &&
                feature.at("config").at("allowed_tools").empty(),
                "argus default budgets must be unlimited (0)");
    }
    require(found_argus, "argus is not registered in the feature registry");
    const auto bad_patch = post_op(hub, "features",
            nlohmann::json{{"name", "argus"}, {"config", {{"max_steps", -1}}}});
    require(bad_patch.status == 400, "argus accepted a negative budget through the registry");
    // No invented ceiling: a large budget is config-driven and accepted.
    const auto large_patch = post_op(hub, "features",
            nlohmann::json{{"name", "argus"}, {"config", {{"max_steps", 999}}}});
    require(large_patch.status == 200, "argus rejected a large budget with an invented ceiling");
    post_op(hub, "features",
            nlohmann::json{{"name", "argus"}, {"config", {{"max_steps", 0}}}});

    const auto status_reply = hub.handle_http("GET", "/v1/runtime?op=argus", "");
    require(status_reply.status == 200, "GET /v1/runtime/argus failed");
    const auto status = nlohmann::json::parse(status_reply.body);
    require(status.value("open", false) && status.contains("counts") && status.contains("missions"),
            "argus status is missing the durable store view");

    // ONE argus.enabled policy: the owner's default is enabled, so config
    // extensions apply; disabling stops them (and the status says so), while
    // explicit operator ops stay the admin surface.
    require(status.contains("policy"), "argus status does not report the enabled policy");
    require(status.at("policy").value("enabled", false), "argus policy should be enabled by default");
    require(status.at("policy").at("config_applied").get<bool>(),
            "enabled argus reported no applied config");
    require(status.at("policy").at("operator_ops") == "always_available",
            "the operator surface is not documented as always available");
    require(status.at("policy").at("extensions").at("model_verdict").at("value") == false,
            "model_verdict default is not false");
    // A config patch while enabled takes effect.
    const auto patched = post_op(hub, "features",
            nlohmann::json{{"name", "argus"}, {"config", {{"model_verdict", true}}}});
    require(patched.status == 200, "argus config patch failed: " + patched.body);
    const auto enabled_status = nlohmann::json::parse(
            hub.handle_http("GET", "/v1/runtime?op=argus", "").body);
    require(enabled_status.at("policy").at("config_applied").get<bool>(),
            "an enabled argus did not apply its config");
    require(enabled_status.at("policy").at("extensions").at("model_verdict").at("value") == true,
            "an enabled argus did not apply model_verdict");
    // Disable: the same config no longer applies and the status says so.
    const auto disabled_patch = post_op(hub, "features",
            nlohmann::json{{"name", "argus"}, {"enabled", false}});
    require(disabled_patch.status == 200, "could not disable argus: " + disabled_patch.body);
    const auto disabled_status = nlohmann::json::parse(
            hub.handle_http("GET", "/v1/runtime?op=argus", "").body);
    require(!disabled_status.at("policy").at("config_applied").get<bool>(),
            "a disabled argus applied a config knob");
    require(disabled_status.at("policy").at("extensions").at("model_verdict").at("value") == false,
            "model_verdict leaked through a disabled argus");
    // Restore the defaults before the mutation checks below.
    const auto restored = post_op(hub, "features",
            nlohmann::json{{"name", "argus"}, {"config", {{"model_verdict", false}}},
                           {"enabled", true}});
    require(restored.status == 200, "could not restore argus defaults: " + restored.body);

    // Role ownership is enforced on the HTTP surface too.
    const auto planner_start = post(hub, "argus", {
        {"op", "start"}, {"role", "planner"}, {"goal", "should be refused " + nonce}});
    require(!planner_start.value("ok", true) && planner_start.value("refused", false) &&
            planner_start.at("reason").get<std::string>().find("planner") != std::string::npos,
            "planner was allowed to open an argus mission over HTTP");
    const auto missing_role = post(hub, "argus", {{"op", "start"}, {"goal", "no role"}}, 400);
    require(missing_role.contains("error"), "argus accepted a request without a role");

    const auto started = post(hub, "argus", {
        {"op", "start"}, {"role", "manager"}, {"goal", "http mission " + nonce},
        {"budgets", {{"max_steps", 2}, {"max_wall_ms", 60000}, {"max_tokens", 64}, {"allowed_tools", {"repo_search"}}}}});
    require(started.value("ok", false), "manager could not open an argus mission over HTTP: " + started.dump());
    const std::string mission_id = started.at("mission_id").get<std::string>();

    // A tool outside the allow-list is refused before any model call.
    const auto blocked = post(hub, "argus", {
        {"op", "step"}, {"role", "engineer"}, {"mission_id", mission_id}, {"tool", "shell_exec"}});
    require(!blocked.value("ok", true) &&
            blocked.at("reason").get<std::string>().find("allow-list") != std::string::npos,
            "argus HTTP step ignored the tool allow-list");
    const auto reviewer_step = post(hub, "argus", {
        {"op", "step"}, {"role", "reviewer"}, {"mission_id", mission_id}, {"tool", "repo_search"}});
    require(!reviewer_step.value("ok", true) && reviewer_step.value("refused", false),
            "reviewer executed an argus step over HTTP");

    const auto staged = post(hub, "argus", {
        {"op", "propose"}, {"role", "planner"}, {"mission_id", mission_id},
        {"kind", "memory"}, {"name", "http-memory-" + nonce},
        {"content", {{"key", "http"}, {"value", nonce}}},
        {"evidence", {{"source", "unit-test:http"}}}});
    require(staged.value("ok", false), "planner could not stage over HTTP: " + staged.dump());
    const std::string proposal_id = staged.at("proposal_id").get<std::string>();

    const auto engineer_admit = post(hub, "argus", {
        {"op", "admit"}, {"role", "engineer"}, {"proposal_id", proposal_id}});
    require(!engineer_admit.value("ok", true) && engineer_admit.value("refused", false),
            "engineer admitted an argus artifact over HTTP");
    // Model output claiming the reviewer role is not a principal: the review
    // is refused without a credential.
    const auto forged_review = post(hub, "argus", {
        {"op", "review"}, {"role", "reviewer"}, {"proposal_id", proposal_id}}, 403);
    require(forged_review.value("refused", false),
            "a claimed reviewer role was accepted without a credential: " + forged_review.dump());
    const auto reviewed = post(hub, "argus", {
        {"op", "review"}, {"role", "reviewer"}, {"proposal_id", proposal_id}}, 200, reviewer_headers());
    require(reviewed.value("ok", false), "reviewer could not approve over HTTP: " + reviewed.dump());
    const auto admitted = post(hub, "argus", {
        {"op", "admit"}, {"role", "manager"}, {"proposal_id", proposal_id}});
    require(admitted.value("ok", false), "manager could not admit over HTTP: " + admitted.dump());

    const auto mission_status = post(hub, "argus", {
        {"op", "status"}, {"mission_id", mission_id}});
    require(mission_status.value("state", std::string()) == "completed",
            "argus mission did not complete after admission");
    require(!mission_status.at("proposals").empty() &&
            mission_status.at("proposals")[0].value("state", std::string()) == "admitted",
            "argus mission view does not show the admitted proposal");

    // 1261 - the bounded mission driver executes model steps for a mission the
    // runtime launched (a trigger's mission has no external stepper).
    // The token budget must fit the fixture model's actual note length: the
    // Argus reason backend estimates tokens as output_bytes/4 (generation is
    // capped at 128 tokens), and the substitute Qwen3-0.6B fixture writes a
    // longer note than qwen2.5-0.5b-instruct did (145 estimated > old 128).
    const auto drive_started = post(hub, "argus", {
        {"op", "start"}, {"role", "manager"}, {"goal", "driven mission " + nonce},
        {"budgets", {{"max_steps", 2}, {"max_wall_ms", 60000}, {"max_tokens", 512},
                     {"allowed_tools", {"repo_search"}}}}});
    require(drive_started.value("ok", false), "manager could not open the driven mission: " + drive_started.dump());
    const std::string drive_id = drive_started.at("mission_id").get<std::string>();
    const auto driven = post(hub, "argus", {
        {"op", "run"}, {"role", "engineer"}, {"mission_id", drive_id},
        {"tool", "repo_search"}, {"max_steps", 1}});
    require(driven.at("steps").size() == 1, "the mission driver did not execute exactly one step: " + driven.dump());
    require(driven.at("steps")[0].value("ok", false), "the mission driver step failed: " + driven.dump());
    const auto drive_status = post(hub, "argus", {
        {"op", "status"}, {"mission_id", drive_id}});
    require(drive_status.at("steps").size() >= 1, "the driven mission recorded no step");
    // A second bounded run on a terminal/aborted mission stops cleanly.
    post(hub, "argus", {
        {"op", "abort"}, {"role", "manager"}, {"mission_id", drive_id}, {"reason", "test cleanup"}});
    const auto after_abort = post(hub, "argus", {
        {"op", "run"}, {"role", "engineer"}, {"mission_id", drive_id}, {"tool", "repo_search"}});
    require(after_abort.at("steps").empty(),
            "the mission driver stepped an aborted mission: " + after_abort.dump());

    // 1190 - sub-missions over the same op surface: a bounded child, a refused
    // cycle, a durable return and a promotion.
    const auto tree_root = post(hub, "argus", {
        {"op", "start"}, {"role", "manager"}, {"goal", "submission root " + nonce},
        {"budgets", {{"max_steps", 2}, {"max_wall_ms", 60000}, {"max_tokens", 64},
                     {"allowed_tools", {"repo_search"}}}}});
    require(tree_root.value("ok", false), "could not open the submission root: " + tree_root.dump());
    const std::string tree_root_id = tree_root.at("mission_id").get<std::string>();
    const auto spawned = post(hub, "argus", {
        {"op", "spawn"}, {"role", "manager"}, {"parent_id", tree_root_id},
        {"goal", "submission child " + nonce}});
    require(spawned.value("ok", false), "could not spawn a sub-mission: " + spawned.dump());
    require(spawned.value("depth", 0) == 1 && spawned.value("parent_id", std::string()) == tree_root_id,
            "the spawned mission did not report its parent and depth");
    const std::string child_id = spawned.at("mission_id").get<std::string>();
    const auto cycle = post(hub, "argus", {
        {"op", "spawn"}, {"role", "manager"}, {"parent_id", child_id},
        {"goal", "  SUBMISSION   ROOT " + nonce}});
    require(!cycle.value("ok", true) && cycle.value("refused", false),
            "a goal cycle was accepted over HTTP: " + cycle.dump());
    const auto child_abort = post(hub, "argus", {
        {"op", "abort"}, {"role", "manager"}, {"mission_id", child_id},
        {"reason", "http submission done"}});
    require(child_abort.value("ok", false), "could not abort the child mission");
    const auto promoted = post(hub, "argus", {
        {"op", "promote"}, {"role", "manager"}, {"mission_id", child_id},
        {"summary", "http promoted"}});
    require(promoted.value("ok", false), "could not promote the returned child: " + promoted.dump());
    const auto tree_view = post(hub, "argus", {{"op", "status"}, {"mission_id", tree_root_id}});
    require(tree_view.at("children").size() == 1, "the root mission view does not list its child");
    require(tree_view.at("tree_usage").at("missions").get<int>() >= 2,
            "the tree usage was not derived from the durable missions");
}

// 1191 - governments and multi-government sweeps through the same Argus op,
// including the real hub sweep backend over the board model host.
void test_argus_governments_and_sweep(server_runtime_hub::RuntimeHub & hub) {
    const auto nonce = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    const auto listed = post(hub, "argus", {{"op", "government.list"}, {"role", "manager"}});
    require(listed.value("ok", false), "government.list failed");
    bool council = false, triumvirate = false, autocracy = false;
    nlohmann::json council_json;
    for (const auto & gov : listed.at("governments")) {
        const std::string id = gov.value("id", std::string());
        if (id == "council") { council = true; council_json = gov; }
        if (id == "triumvirate") triumvirate = true;
        if (id == "autocracy") autocracy = true;
    }
    require(council && triumvirate && autocracy,
            "the built-in government presets are not in the durable registry");

    // Validation failures are refused on the HTTP surface too.
    nlohmann::json invalid = council_json;
    invalid["id"] = "invalid-" + nonce;
    invalid["roster"].erase("manager");
    const auto invalid_reply = post(hub, "argus",
            {{"op", "government.create"}, {"role", "manager"}, {"government", invalid}}, 400);
    require(invalid_reply.contains("error"), "a government without a manager was accepted over HTTP");

    // Only the manager mutates the registry.
    nlohmann::json custom = {
        {"id", "gov-" + nonce},
        {"name", "HTTP Government " + nonce},
        {"slots", nlohmann::json::array({
            {{"kind", "military"}, {"owner", "manager"}},
            {{"kind", "economic"}, {"owner", "planner"}},
        })},
        {"roster", {
            {"manager", {{"model", "member-b"}, {"vision_capable", false}}},
            {"planner", {{"model", "member-c"}, {"vision_capable", true}}},
        }},
        {"vision_model", "member-c"},
        {"agendas", {{"manager", "lead the sweep"}, {"planner", "plan the sweep"}}},
    };
    const auto planner_create = post(hub, "argus",
            {{"op", "government.create"}, {"role", "planner"}, {"government", custom}});
    require(!planner_create.value("ok", true) && planner_create.value("refused", false),
            "planner created a government over HTTP");
    const auto created = post(hub, "argus",
            {{"op", "government.create"}, {"role", "manager"}, {"government", custom}});
    require(created.value("ok", false), "manager could not create a government: " + created.dump());

    const auto fetched = post(hub, "argus",
            {{"op", "government.get"}, {"role", "planner"}, {"government_id", custom.at("id")}});
    require(fetched.value("ok", false) && fetched.at("plan").size() == 2 &&
            fetched.at("plan")[0].at("role") == "manager", "government.get did not return the plan");
    require(fetched.at("roster").at("planner").value("vision_capable", false) &&
            fetched.at("roster").at("manager").value("vision_capable", true) == false,
            "government.get lost the roster vision flags");
    require(fetched.at("vision_model") == "member-c", "government.get lost the designated vision model");

    custom["name"] = "HTTP Government renamed";
    const auto updated = post(hub, "argus",
            {{"op", "government.update"}, {"role", "manager"}, {"government", custom}});
    require(updated.value("ok", false), "manager could not update a government: " + updated.dump());
    const auto cloned = post(hub, "argus",
            {{"op", "government.clone"}, {"role", "manager"},
             {"source_id", custom.at("id")}, {"id", "gov-clone-" + nonce}, {"name", "Clone " + nonce}});
    require(cloned.value("ok", false), "manager could not clone a government: " + cloned.dump());

    // A real sweep through the board host: unload main once, per role
    // load/query/unload, restore main. The CPU helper is never part of it.
    //
    // The sweep admits model loads through the live RAM guard. On a host under
    // memory pressure (another process holding most of RAM) the guard
    // correctly pauses loads; this test is not the guard's test
    // (test-phase3-phase6-ext covers hysteresis with synthetic snapshots), so
    // start it from permissive thresholds for a deterministic sweep.
    {
        server_phase3_guard::GuardConfig guard_cfg;
        guard_cfg.windows_floor_bytes = 0;
        guard_cfg.hysteresis_bytes = 0;
        guard_cfg.commit_floor_bytes = 0;
        hub.ram_guard().reconfigure(guard_cfg);
    }
    fake_board_host host;
    hub.set_board_model_host(&host);
    const auto run = post(hub, "argus", {
        {"op", "run.start"}, {"role", "manager"}, {"prompt", "http sweep prompt " + nonce},
        {"government_ids", {custom.at("id")}}, {"main_model", "small.gguf"},
        {"options", {{"continue_on_error", false}, {"max_governments", 1}}}});
    hub.set_board_model_host(nullptr);
    require(run.value("ok", false), "sweep failed over HTTP: " + run.dump());
    const std::string run_id = run.at("run_id").get<std::string>();
    require(run.at("run").at("state") == "completed", "sweep did not complete");
    require(run.at("run").at("main_unloaded") == true && run.at("run").at("main_restored") == true,
            "sweep did not unload and restore the main model");
    require(host.events.size() == 8, "unexpected sweep host event count: " + std::to_string(host.events.size()));
    require(host.events[0] == "unload:small.gguf", "the sweep did not unload the main model first");
    require(host.events[1] == "load:member-b" && host.events[2] == "generate:member-b" &&
            host.events[3] == "unload:member-b", "the first role did not run load/query/unload in order");
    require(host.events[4] == "load:member-c" && host.events[5] == "generate:member-c" &&
            host.events[6] == "unload:member-c", "the second role did not run load/query/unload in order");
    require(host.events[7] == "load:small.gguf", "the sweep did not restore the main model");

    const auto run_status = post(hub, "argus",
            {{"op", "run.status"}, {"role", "engineer"}, {"run_id", run_id}});
    require(run_status.value("ok", false) && run_status.at("state") == "completed",
            "run.status did not report the finished run");
    require(run_status.at("governments").size() == 1 &&
            run_status.at("governments")[0].at("roles").size() == 2,
            "run.status lost the per-role records");
    const auto runs = post(hub, "argus", {{"op", "run.status"}, {"role", "engineer"}});
    require(runs.at("runs").is_array() && !runs.at("runs").empty(),
            "run.status without an id did not list runs");
    const auto abort_finished = post(hub, "argus",
            {{"op", "run.abort"}, {"role", "manager"}, {"run_id", run_id}});
    require(!abort_finished.value("ok", true), "a finished run was aborted");

    // The visibility panel is fed by the same durable records.
    const auto dash = hub.handle_http("GET", "/v1/runtime?op=dashboard", "");
    require(dash.status == 200, "dashboard failed after the sweep");
    require(dash.body.find("http sweep prompt " + nonce) != std::string::npos,
            "the dashboard does not show the role prompt");
    require(dash.body.find("member-b answers") != std::string::npos,
            "the dashboard does not show the role response");
    require(dash.body.find("data-panel=\"argus\"") != std::string::npos,
            "the dashboard has no Argus visibility panel");

    const auto deleted_clone = post(hub, "argus",
            {{"op", "government.delete"}, {"role", "manager"}, {"id", "gov-clone-" + nonce}});
    require(deleted_clone.value("ok", false), "manager could not delete the cloned government");
}

// 1166/1218/1257/1261 - the new runtime op surfaces through the same
// /v1/runtime envelope. Side effects are cleaned up so the isolated test data
// directory is unchanged for the next run.
void test_roadmap_runtime_ops(server_runtime_hub::RuntimeHub & hub) {
    // 1166 - standing orders: compile a source, list it, block a push, allow a
    // read, and gate an attempted final response.
    const auto added = post(hub, "standing-orders", {
        {"action", "add_source"},
        {"source_id", "message:http-test"},
        {"text", "Do not push to the remote repository.\n"
                 "Do not stop working and do not generate a final response before all tasks have been completed."},
    });
    require(added.value("ok", false), "standing-orders add_source failed: " + added.dump());
    const auto & orders = added.at("standing_orders");
    require(orders.at("enforced").get<size_t>() >= 2 && orders.at("advisory").get<size_t>() == 0,
            "standing-orders did not compile both enforceable rules: " + orders.dump());
    const auto push = post(hub, "standing-orders", {
        {"action", "check_tool"}, {"tool", "shell_exec"},
        {"args", {{"command", "git push origin main"}}},
    });
    require(push.at("violation").value("blocked", false),
            "standing order did not block git push: " + push.dump());
    require(push.at("violation").at("source_id") == "message:http-test" &&
            push.at("violation").at("verbatim") == "Do not push to the remote repository",
            "standing-order violation lost its verbatim rule or source id: " + push.dump());
    const auto read = post(hub, "standing-orders", {
        {"action", "check_tool"}, {"tool", "read_file"}, {"args", {{"path", "notes.txt"}}},
    });
    require(!read.at("violation").value("blocked", true),
            "standing order falsely blocked a read: " + read.dump());
    const auto final_blocked = post(hub, "standing-orders", {
        {"action", "check_final_response"}, {"tasks_open", true},
    });
    require(final_blocked.at("violation").value("blocked", false),
            "standing order did not block the final response with open tasks: " + final_blocked.dump());
    const auto final_allowed = post(hub, "standing-orders", {
        {"action", "check_final_response"}, {"tasks_open", false},
    });
    require(!final_allowed.at("violation").value("blocked", true),
            "standing order blocked the final response after completion: " + final_allowed.dump());
    post(hub, "standing-orders", {{"action", "clear"}});

    // 1218 - scheduler: priority preemption at the boundary, checkpoint through
    // the checkpoint registry, restore on resume and no lease leak.
    post(hub, "scheduler", {{"action", "submit"}, {"task_id", "op-low"}, {"priority", 1}});
    const auto low_first = post(hub, "scheduler", {{"action", "begin"}});
    require(low_first.at("result").at("decision").value("task_id", std::string()) == "op-low",
            "scheduler did not start the only lease: " + low_first.dump());
    post(hub, "scheduler", {{"action", "end"}, {"task_id", "op-low"}});
    post(hub, "scheduler", {{"action", "submit"}, {"task_id", "op-high"}, {"priority", 9}});
    const auto high = post(hub, "scheduler", {{"action", "begin"}});
    const auto & decision = high.at("result").at("decision");
    require(decision.value("switched", false) &&
            decision.value("preempted_task_id", std::string()) == "op-low" &&
            !decision.at("checkpoint_ref").get<std::string>().empty(),
            "scheduler did not preempt at the boundary with a checkpoint: " + high.dump());
    post(hub, "scheduler", {{"action", "end"}, {"task_id", "op-high"}});
    post(hub, "scheduler", {{"action", "complete"}, {"task_id", "op-high"}});
    const auto resumed = post(hub, "scheduler", {{"action", "begin"}});
    require(resumed.at("result").at("decision").value("task_id", std::string()) == "op-low",
            "scheduler did not resume the preempted lease: " + resumed.dump());
    post(hub, "scheduler", {{"action", "end"}, {"task_id", "op-low"}});
    post(hub, "scheduler", {{"action", "complete"}, {"task_id", "op-low"}});
    const auto sched_status = hub.handle_http("GET", "/v1/runtime?op=scheduler", "");
    require(nlohmann::json::parse(sched_status.body).at("scheduler").at("lease_count") == 0,
            "scheduler leaked a lease");

    // 1257 - definition of done: reviewer-only verification.
    post(hub, "definition-of-done", {
        {"action", "declare"}, {"task_id", "task-http"},
        {"criteria", nlohmann::json::array({{{"id", "c1"}, {"text", "the check passed"}}})},
    });
    const auto self = post(hub, "definition-of-done", {
        {"action", "self_attest"}, {"task_id", "task-http"}, {"executor", "engineer"},
        {"reason", "trust me"},
    });
    require(self.value("refused", false) && !self.value("ok", true),
            "executor self-attestation was not refused: " + self.dump());
    // A body that claims verifier=reviewer is not authentication.
    const auto forged = post(hub, "definition-of-done", {
        {"action", "verify"}, {"task_id", "task-http"}, {"verifier", "reviewer"},
        {"verdict", "complete"}, {"reason", "claimed"},
        {"evidence", nlohmann::json::array({{{"criterion_id", "c1"}, {"kind", "test"}, {"digest", "sha-1"}}})},
    });
    require(forged.value("refused", false) && !forged.value("authenticated", true),
            "forged verifier text was accepted: " + forged.dump());
    const auto verified = post(hub, "definition-of-done", {
        {"action", "verify"}, {"task_id", "task-http"}, {"verifier", "reviewer"},
        {"verdict", "complete"}, {"reason", "verified"},
        {"evidence", nlohmann::json::array({{{"criterion_id", "c1"}, {"kind", "test"}, {"digest", "sha-1"}}})},
    }, 200, reviewer_headers());
    require(verified.value("ok", false), "reviewer verification failed: " + verified.dump());
    const auto done = post(hub, "definition-of-done", {
        {"action", "check"}, {"task_id", "task-http"},
    });
    require(done.value("can_complete", false), "verified task was still blocked: " + done.dump());

    // 1257 - the adapter/training export path consults can_promote: an
    // unverified DoD blocks it and reports the verdict/evidence state.
    post(hub, "definition-of-done", {
        {"action", "declare"}, {"task_id", "task-promote"},
        {"criteria", nlohmann::json::array({{{"id", "p1"}, {"text", "the dataset is reviewed"}}})},
    });
    const auto promotion_blocked = post(hub, "dream", {{"task_id", "task-promote"}});
    require(!promotion_blocked.value("adapter_promotion_allowed", true),
            "adapter export was not blocked by an unverified DoD: " + promotion_blocked.dump());
    require(promotion_blocked.at("adapter_dod").value("verdict", std::string()) == "pending",
            "adapter DoD state did not report the pending verdict: " + promotion_blocked.dump());
    require(promotion_blocked.at("adapter_path").get<std::string>().empty(),
            "a blocked adapter export still wrote a dataset: " + promotion_blocked.dump());
    post(hub, "definition-of-done", {
        {"action", "verify"}, {"task_id", "task-promote"}, {"verifier", "reviewer"},
        {"verdict", "complete"}, {"reason", "reviewed"},
        {"evidence", nlohmann::json::array({{{"criterion_id", "p1"}, {"kind", "review"}, {"digest", "sha-p"}}})},
    }, 200, reviewer_headers());
    const auto promotion_allowed = post(hub, "dream", {{"task_id", "task-promote"}});
    require(promotion_allowed.value("adapter_promotion_allowed", false),
            "a verified DoD still blocked the adapter export: " + promotion_allowed.dump());
    require(promotion_allowed.at("adapter_dod").value("verdict", std::string()) == "complete",
            "adapter DoD state did not report the complete verdict: " + promotion_allowed.dump());

    // 1261 - trigger CRUD through the op. No matching event is delivered, so
    // no background mission is launched by this test.
    post(hub, "triggers", {
        {"action", "add"},
        {"trigger", {
            {"id", "http-trigger"},
            {"kind", "event"},
            {"event_name", "webhook.http.test"},
            {"mission", {{"goal", "inspect the webhook"}, {"max_steps", 2}}},
        }},
    });
    const auto other_event = post(hub, "triggers", {
        {"action", "event"}, {"event", "webhook.other"},
    });
    require(other_event.at("fired").empty(),
            "an unrelated event fired a trigger: " + other_event.dump());
    post(hub, "triggers", {{"action", "enable"}, {"id", "http-trigger"}, {"enabled", false}});
    post(hub, "triggers", {{"action", "remove"}, {"id", "http-trigger"}});

    // 1261 - a delivered webhook launches a real Argus mission. Only the
    // autonomous CPU worker may execute its steps.
    post(hub, "triggers", {
        {"action", "add"},
        {"trigger", {
            {"id", "http-run-trigger"},
            {"kind", "event"},
            {"event_name", "webhook.http.run"},
            {"mission", {{"goal", "run the webhook mission"}, {"max_steps", 1},
                         {"allowed_tools", {"repo_search"}}}},
        }},
    });
    const auto delivered = post(hub, "triggers", {
        {"action", "event"}, {"event", "webhook.http.run"}, {"payload", {{"build", 42}}}});
    require(delivered.at("fired").size() == 1,
            "a delivered webhook did not fire exactly one trigger: " + delivered.dump());
    const std::string launched = delivered.at("fired")[0].at("mission_id").get<std::string>();
    require(!launched.empty(), "the fired trigger reported no mission id");
    const auto executed = post(hub, "argus", {
        {"op", "run"}, {"role", "engineer"}, {"mission_id", launched},
        {"tool", "repo_search"}, {"max_steps", 1}});
    require(executed.at("steps").empty() || (executed.at("steps").size() == 1 &&
            !executed.at("steps")[0].value("ok", false)),
            "the manual driver executed an autonomous mission twice: " + executed.dump());
    post(hub, "argus", {
        {"op", "abort"}, {"role", "manager"}, {"mission_id", launched}, {"reason", "test cleanup"}});
    post(hub, "triggers", {{"action", "remove"}, {"id", "http-run-trigger"}});

    // 1166/1257 - the continuation state is visible in the runtime status: the
    // last decision (or a bounded stop reason) and the open items.
    const auto runtime_status = nlohmann::json::parse(hub.handle_http("GET", "/v1/runtime?op=status", "").body);
    require(runtime_status.contains("final_response_gate") &&
            runtime_status.at("final_response_gate").contains("open_tasks") &&
            runtime_status.at("final_response_gate").contains("last_decision"),
            "runtime status does not expose the final-response continuation state");

    // 1261 - the runtime owns the schedule timer: it starts with the runtime,
    // not with an op, and is joined on shutdown.
    require(hub.triggers() != nullptr && hub.triggers()->timer_running(),
            "the runtime-owned trigger timer did not start with the runtime");

    // 1261/1209 - the feature toggle reaches the timer, and both the live
    // interval key and its deprecated alias are accepted by the validator.
    post(hub, "features", {{"name", "triggered_agents"},
            {"config", {{"timer_interval_ms", 500}}}});
    require(hub.triggers()->timer_interval() == 500, "timer_interval_ms was not applied");
    post(hub, "features", {{"name", "triggered_agents"},
            {"config", {{"poll_interval_ms", 500}}}});
    post(hub, "features", {{"name", "triggered_agents"}, {"enabled", false}});
    require(!hub.triggers()->timer_running(),
            "the trigger timer kept running while triggered_agents was disabled");
    post(hub, "features", {{"name", "triggered_agents"}, {"enabled", true}});
    require(hub.triggers()->timer_running(),
            "the trigger timer did not restart with triggered_agents");

    // 1176 - native MCP actions are refused while mcp_native_host is disabled.
    post(hub, "features", {{"name", "mcp_native_host"}, {"enabled", false}});
    const auto native_off = post_op(hub, "mcp",
            nlohmann::json{{"action", "native_status"}});
    require(native_off.status == 409, "native MCP actions ignored the disabled feature");
    post(hub, "features", {{"name", "mcp_native_host"}, {"enabled", true}});

    // round_table is refused while disabled instead of picking a backend.
    post(hub, "features", {{"name", "round_table"}, {"enabled", false}});
    const auto rt_off = post_op(hub, "roundtable",
            nlohmann::json{{"prompt", "hi"}});
    require(rt_off.status == 409, "round table ignored the disabled feature");
    post(hub, "features", {{"name", "round_table"}, {"enabled", true}});

    // 1213 - Round Table runs an explicit model list through the executor
    // contract and scores the answers. The stub backend stands in for a
    // resident model so the comparison is deterministic and CPU-only.
    hub.set_roundtable_executor([](const std::string & model, const std::string & role,
            const std::string &, std::string & output, std::string & error) {
        if (model == "broken-model") {
            error = "model unavailable";
            return false;
        }
        output = model + " " + role + " answer about the request";
        return true;
    });
    const auto table = post(hub, "roundtable", {
        {"prompt", "Compare the two models"},
        {"models", {"model-a", "model-b", "broken-model"}},
    });
    require(table.value("ok", false), "round table model list did not run: " + table.dump());
    require(table.at("models").size() == 3, "round table did not execute every listed model");
    require(table.at("models").at(2).value("ok", true) == false,
            "a failing model was reported as ok");
    require(table.at("winner").get<std::string>() == "model-a",
            "the round table winner is not deterministic on a tie: " + table.dump());
    require(table.at("selected_answer").get<std::string>().find("model-a") != std::string::npos,
            "the selected answer does not belong to the winning model");
    hub.set_roundtable_executor({});

    // 1190 - every registered feature name is unique; a duplicate add would
    // otherwise silently disappear.
    {
        std::set<std::string> names;
        for (const auto & feature : hub.features().list()) {
            require(names.insert(feature.value("name", std::string())).second,
                    "duplicate runtime feature name");
        }
    }

    // 1166 - the turn-level external stop (step and wall caps) lives outside
    // the generation token budget and reports a recorded reason.
    {
        std::string cap_reason;
        hub.begin_agent_orchestration("loop-cap-scope", 2, 60000);
        require(hub.agent_orchestration_step_allowed("loop-cap-scope", &cap_reason),
                "external stop refused a fresh step budget");
        require(hub.agent_orchestration_step_allowed("loop-cap-scope", &cap_reason),
                "external stop refused the second step");
        require(!hub.agent_orchestration_step_allowed("loop-cap-scope", &cap_reason),
                "external stop did not enforce the step cap");
        require(!cap_reason.empty(), "external stop did not record a reason");
        hub.agent_orchestration_finish("loop-cap-scope");

        hub.begin_agent_orchestration("loop-wall-scope", 1000, 1);
        require(hub.agent_orchestration_step_allowed("loop-wall-scope", &cap_reason),
                "external stop refused the first wall-bound step");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        require(!hub.agent_orchestration_step_allowed("loop-wall-scope", &cap_reason),
                "external stop did not enforce the wall-time cap");
        hub.agent_orchestration_finish("loop-wall-scope");
    }
}

// Backlog op round trips: each mechanism is exercised through its live
// /v1/runtime consumer, not only through the component test.
void test_backlog_runtime_ops(server_runtime_hub::RuntimeHub & hub) {
    auto object = [](std::initializer_list<std::pair<const char *, nlohmann::json>> fields) {
        nlohmann::json out = nlohmann::json::object();
        for (const auto & field : fields) out[field.first] = field.second;
        return out;
    };
    auto array_of = [](std::initializer_list<nlohmann::json> items) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto & item : items) out.push_back(item);
        return out;
    };

    // 1163 - prompt compiler with RAMPART as the selector input.
    const auto compiled = post(hub, "prompt-compiler", object({
        {"context_tokens", 256}, {"output_reserve", 16},
        {"zones", array_of({
            object({{"name", "system"}, {"role", "frozen_prefix"}, {"text", "You are a runtime assistant."}}),
            object({{"name", "tail"}, {"role", "volatile_tail"}, {"text", "current step"}, {"token_budget", 8}}),
        })},
        {"rampart", object({
            {"token_budget", 32},
            {"blocks", array_of({
                object({{"kind", "task"}, {"id", "t1"}, {"content", "inspect the failing test"}}),
            })},
        })},
    }));
    require(compiled.value("ok", false), "prompt compiler op failed: " + compiled.dump());
    require(compiled.at("failure").get<std::string>() == "none", "prompt compiler reported a failure");
    require(compiled.at("rampart_status").get<std::string>() == "selected",
            "RAMPART was not the selector input: " + compiled.dump());
    require(compiled.at("zones").size() == 3, "compiled layout lost a zone");
    require(compiled.at("zones").back().at("block_count").get<size_t>() == 1,
            "RAMPART block list was not carried into the layout");
    const auto linted = post(hub, "prompt-compiler", object({
        {"zones", array_of({
            object({{"name", "system"}, {"role", "frozen_prefix"},
                    {"text", "built at 2026-12-15T12:00:00"}}),
        })},
    }));
    require(linted.at("failure").get<std::string>() == "lint",
            "volatile text in the frozen prefix was not linted: " + linted.dump());
    require(!linted.at("lint_issues").empty(), "lint failure carried no finding");

    // 1169 - async approvals: queue, decide, single use.
    const auto submitted = post(hub, "approvals", object({
        {"action", "submit"}, {"notify", false},
        {"request", object({{"action", "delete_file"}, {"target", "D:/tmp/approval-test"},
                            {"reason", "test approval"}})},
    }));
    const std::string approval_id = submitted.at("id").get<std::string>();
    require(!approval_id.empty(), "approval was not queued");
    require(submitted.at("approvals").at("pending").get<size_t>() >= 1, "approval pending count is wrong");
    const auto decided = post(hub, "approvals", object({
        {"action", "decide"}, {"id", approval_id}, {"approve", true}, {"reason", "operator ok"},
    }));
    require(decided.value("decided", false), "approval decision failed: " + decided.dump());

    // 1207 - duplex interruption through the op, then 1154 frozen replay of
    // the partial-response ledger frames (zero model calls).
    const std::string duplex_run = "duplex-http";
    const auto duplex_begin = post(hub, "duplex", object({
        {"action", "begin"}, {"conversation_id", duplex_run}, {"response_id", "resp-1"},
        {"lease_task_id", "duplex-lease"}, {"input", "explain the cache"},
    }));
    require(duplex_begin.at("duplex").value("state", std::string()) == "streaming",
            "duplex session did not start: " + duplex_begin.dump());
    post(hub, "duplex", object({
        {"action", "append"}, {"conversation_id", duplex_run}, {"delta", "the cache stores KV"}}));
    const auto barged = post(hub, "duplex", object({
        {"action", "barge_in"}, {"conversation_id", duplex_run}, {"input", "focus on SSD"}}));
    require(barged.at("receipt").value("stopped", false), "barge-in did not stop the stream");
    require(barged.at("receipt").value("partial_archived", false),
            "the partial response was not archived: " + barged.dump());
    require(barged.at("receipt").value("lease_paused", false), "the inference lease was not paused");
    require(barged.at("duplex").value("state", std::string()) == "interrupted", "duplex state is wrong");
    const auto resumed = post(hub, "duplex", object({
        {"action", "resume"}, {"conversation_id", duplex_run}, {"response_id", "resp-2"}}));
    require(resumed.value("ok", false), "duplex resume failed: " + resumed.dump());
    require(resumed.at("resume_prompt").get<std::string>().find("focus on SSD") != std::string::npos,
            "the merged input was not carried into the resumed prompt");
    post(hub, "duplex", object({{"action", "finish"}, {"conversation_id", duplex_run}}));

    const auto frozen = post(hub, "replay", object({
        {"action", "open"}, {"run_id", duplex_run},
    }));
    require(frozen.value("ok", false), "the ledger run was not frozen for replay: " + frozen.dump());
    const auto frames = post(hub, "replay", object({
        {"action", "frames"}, {"run_id", duplex_run},
    }));
    require(frames.at("model_calls").get<uint64_t>() == 0, "frozen replay reported a model call");
    require(!frames.at("frames").empty(), "frozen replay served no frames");
    const auto replay_state = post(hub, "replay", object({
        {"action", "state"}, {"run_id", duplex_run}, {"seq_no", 1},
    }));
    require(replay_state.value("valid", false), "frozen replay state reconstruction failed");

    // 1174 - taint: web output blocks a sensitive action until confirmed.
    post(hub, "taint", object({
        {"action", "mark"}, {"conversation_id", "taint-http"}, {"source_id", "src-web-1"},
        {"label", "web_output"}, {"origin", "web_search"},
    }));
    const auto tainted = post(hub, "taint", object({
        {"action", "check"}, {"conversation_id", "taint-http"},
        {"source_ids", array_of({"src-web-1"})}, {"action_name", "delete_file"}, {"sensitive", true},
    }));
    require(tainted.value("tainted", false), "tainted input did not block a sensitive action");
    require(tainted.at("reason").get<std::string>().find("src-web-1") != std::string::npos,
            "taint reason did not name the source");
    post(hub, "taint", object({
        {"action", "confirm"}, {"conversation_id", "taint-http"}, {"source_id", "src-web-1"},
    }));
    const auto clean = post(hub, "taint", object({
        {"action", "check"}, {"conversation_id", "taint-http"},
        {"source_ids", array_of({"src-web-1"})}, {"action_name", "delete_file"}, {"sensitive", true},
    }));
    require(!clean.value("tainted", true), "confirmed source still blocked the action");

    // 1150/1151 - train a probe, predict, and drain the out-of-band risk.
    nlohmann::json samples = nlohmann::json::array();
    for (int i = 0; i < 16; ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        const float wobble = static_cast<float>(i % 3) * 0.01f;
        samples.push_back(object({
            {"kind", "hallucination"},
            {"label", i % 2 == 0 ? 1 : 0},
            {"hidden", array_of({sign + wobble, sign + wobble, sign + wobble, sign + wobble})},
        }));
    }
    const auto trained = post(hub, "probes", object({
        {"action", "train"}, {"model_id", "http-model"}, {"samples", samples},
    }));
    require(trained.at("trained").at("hallucination").get<bool>(), "the linear probe was not trained");
    const auto predicted = post(hub, "probes", object({
        {"action", "predict"}, {"model_id", "http-model"},
        {"hidden", array_of({1.0f, 1.0f, 1.0f, 1.0f})},
    }));
    bool risk = false;
    for (const auto & item : predicted.at("predictions")) {
        if (item.value("kind", std::string()) == "hallucination") risk = item.value("risk", false);
    }
    require(risk, "the trained probe did not flag a high-risk hidden state");
    const auto drained = post(hub, "probes", object({{"action", "drain"}}));
    require(!drained.at("signals").empty(), "the out-of-band risk queue was empty");

    // 1175 - vault: a pasted key is replaced by a handle and resolves back.
    const std::string secret = "sk-abcdef0123456789abcdef0123456789";
    const auto redacted = post(hub, "vault", object({
        {"action", "redact"}, {"conversation_id", "vault-http"},
        {"text", "use " + secret + " for the call"},
    }));
    require(redacted.value("changed", false), "the vault did not redact a pasted key");
    require(redacted.at("redacted").get<std::string>().find(secret) == std::string::npos,
            "the secret survived redaction");
    require(redacted.at("handles").size() == 1, "the vault stored no handle");
    const auto resolved = post(hub, "vault", object({
        {"action", "resolve"}, {"conversation_id", "vault-http"},
        {"handle", redacted.at("handles")[0]},
    }));
    require(resolved.value("ok", false) && resolved.at("secret") == secret,
            "the vault handle did not resolve to the exact secret");

    // 1189 - PIVOT monotonic candidate optimization through the op.
    const auto pivot = post(hub, "pivot", object({
        {"action", "optimize"},
        {"candidates", array_of({
            object({{"id", "candidate-a"}, {"loss", 8.0},
                    {"steps", array_of({object({{"action", "a1"}})})}}),
            object({{"id", "candidate-b"}, {"loss", 3.0},
                    {"steps", array_of({object({{"action", "b1"}})})}}),
            object({{"id", "candidate-c"}, {"loss", 5.0},
                    {"steps", array_of({object({{"action", "c1"}})})}}),
        })},
    }));
    require(pivot.value("accepted", false), "PIVOT accepted no candidate");
    require(pivot.at("best").at("total_loss").get<double>() == 3.0,
            "PIVOT did not keep the lowest-loss trajectory: " + pivot.dump());

    // 1138/1136 - the decode step routes between paradigms and publishes the
    // active vocabulary the drafter consumes; verification stays full-vocab.
    server_runtime_hub::RuntimeHub::DecodeStepInput step;
    step.token = 7;
    step.candidate_logits = {3.0f, 2.0f, 1.0f, 0.5f};
    step.conversation_id = "whiflash-http";
    step.eagle3_available = true;
    step.dflash_available = true;
    // The live decode loop only reports a speculative-capable step
    // (`slot.can_speculate()`), and the NanoSpec vocabulary section is gated
    // on exactly that state. Drive the real state instead of the default.
    step.speculation_active = true;
    const auto step_report = hub.on_decode_step(step);
    require(!step_report.draft_paradigm.empty(), "WhiFlash made no routing decision");
    require(step_report.full_vocab_verify, "the verification vocabulary was narrowed");
    require(!step_report.active_vocab.empty(), "NanoSpec published no active vocabulary");
    require(step_report.active_vocab_size == step_report.active_vocab.size(),
            "NanoSpec vocabulary size disagrees with its contents");
    const auto whiflash_reply = hub.handle_http("GET", "/v1/runtime?op=whiflash", "");
    require(whiflash_reply.status == 200, "GET /v1/runtime/whiflash failed");
    const auto whiflash_status = nlohmann::json::parse(whiflash_reply.body);
    bool found_route = false;
    for (const auto & row : whiflash_status.at("conversations")) {
        if (row.value("conversation_id", std::string()) == "whiflash-http") found_route = true;
    }
    require(found_route, "the WhiFlash route was not published");
}

void test_runtime_backlog_batch(server_runtime_hub::RuntimeHub & hub, const std::filesystem::path & workspace) {
    auto object = [](std::initializer_list<std::pair<const char *, nlohmann::json>> fields) {
        nlohmann::json out = nlohmann::json::object();
        for (const auto & field : fields) out[field.first] = field.second;
        return out;
    };
    auto array_of = [](std::initializer_list<nlohmann::json> items) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto & item : items) out.push_back(item);
        return out;
    };
    auto read_text = [](const std::filesystem::path & path) {
        std::ifstream in(path, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    auto write_text = [](const std::filesystem::path & path, const std::string & text) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
    };
    const std::string powershell = std::string(std::getenv("SystemRoot") ? std::getenv("SystemRoot") : "C:\\Windows") +
            "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";

    // 1177 - hook bus over HTTP: opt-in, bounded, fail-closed.
    const auto registered = post(hub, "hooks", object({
        {"action", "register"}, {"id", "http-allow"}, {"event", "pre_tool"}, {"enabled", false},
        {"cwd", workspace.u8string()},
        {"command", array_of({powershell, "-NoProfile", "-NonInteractive", "-Command",
                "Write-Output '{\"decision\":\"allow\"}'"})},
    }));
    require(registered.value("ok", false), "hook registration failed: " + registered.dump());
    auto hook_run = post(hub, "hooks", object({
        {"action", "run"}, {"event", "pre_tool"}, {"data", object({{"tool", "read_file"}})} }));
    require(!hook_run.value("ran", true) && hook_run.value("ok", false),
            "a disabled hook ran or blocked the action");
    require(post(hub, "hooks", object({{"action", "enable"}, {"id", "http-allow"}})).value("ok", false),
            "hook enable failed");
    hook_run = post(hub, "hooks", object({{"action", "run"}, {"event", "pre_tool"}}));
    require(hook_run.value("ran", false) && hook_run.value("ok", false),
            "the enabled allow hook did not run: " + hook_run.dump());
    const auto registered_deny = post(hub, "hooks", object({
        {"action", "register"}, {"id", "http-deny"}, {"event", "pre_compaction"}, {"enabled", true},
        {"cwd", workspace.u8string()},
        {"command", array_of({powershell, "-NoProfile", "-NonInteractive", "-Command",
                "Write-Output '{\"decision\":\"deny\",\"reason\":\"http-test\"}'"})},
    }));
    require(registered_deny.value("ok", false), "deny hook registration failed");
    const auto denied = post(hub, "hooks", object({{"action", "run"}, {"event", "pre_compaction"}}));
    require(denied.value("ran", false) && !denied.value("ok", true),
            "a deny hook did not fail closed: " + denied.dump());
    require(post(hub, "hooks", object({{"action", "remove"}, {"id", "http-allow"}})).value("ok", false),
            "hook removal failed");
    require(post(hub, "hooks", object({{"action", "remove"}, {"id", "http-deny"}})).value("ok", false),
            "hook removal failed");
    // The bus bounds come from the feature config and are observable.
    const auto capabilities = nlohmann::json::parse(
            hub.handle_http("GET", "/v1/runtime?op=capabilities", "").body);
    require(capabilities.contains("hook_bus") && capabilities.contains("capability_packs"),
            "capabilities view omitted the hook bus or capability packs");

    // 1172 - plan, preview, commit, undo over HTTP.
    const std::filesystem::path edit_file = workspace / "edit-http.txt";
    write_text(edit_file, "one\ntwo\nthree\n");
    const auto planned = post(hub, "edit", object({
        {"action", "plan"}, {"path", edit_file.u8string()},
        {"edits", array_of({object({{"old_text", "two"}, {"new_text", "TWO"}})})},
    }));
    require(planned.value("ok", false), "edit plan failed: " + planned.dump());
    require(planned.at("preview").get<std::string>().find("+TWO") != std::string::npos,
            "the edit preview carried no diff");
    require(read_text(edit_file) == "one\ntwo\nthree\n", "a plan wrote the file");
    const auto committed = post(hub, "edit", object({
        {"action", "commit"}, {"plan_id", planned.at("plan_id")}}));
    require(committed.value("ok", false), "edit commit failed: " + committed.dump());
    require(read_text(edit_file) == "one\nTWO\nthree\n", "the committed edit is wrong");
    require(post(hub, "edit", object({
        {"action", "undo"}, {"id", committed.at("undo_id")}})).value("ok", false),
            "edit undo failed");
    require(read_text(edit_file) == "one\ntwo\nthree\n", "undo did not restore the pre-image");
    // A path outside the workspace is refused.
    post(hub, "edit", object({
        {"action", "plan"}, {"path", "D:/outside-the-workspace.txt"},
        {"edits", array_of({object({{"old_text", "a"}, {"new_text", "b"}})})},
    }), 400);

    // 1171 - the workspace checkpoint is paired with a KV checkpoint: a
    // rewind restores the files and queues the model-state restore together.
    const std::filesystem::path travel_file = workspace / "travel.txt";
    write_text(travel_file, "before\n");
    server_checkpoint_registry::entry kv_entry;
    kv_entry.k = server_checkpoint_registry::kind::manual;
    kv_entry.token_position = 12;
    kv_entry.profile_id = "backlog-http";
    kv_entry.conversation_id = "travel-http";
    kv_entry.branch_id = "main";
    kv_entry.available = true;
    const std::string kv_id = hub.checkpoints().add(std::move(kv_entry));
    require(!kv_id.empty(), "KV checkpoint registration failed");
    const auto begin = post(hub, "workspace.checkpoint", object({
        {"action", "begin"}, {"conversation_id", "travel-http"}, {"branch_id", "main"},
        {"kv_checkpoint_id", kv_id}}));
    const std::string turn_id = begin.value("turn_id", std::string());
    require(!turn_id.empty(), "workspace checkpoint did not open: " + begin.dump());
    require(post(hub, "workspace.checkpoint", object({
        {"action", "record"}, {"turn_id", turn_id},
        {"paths", array_of({travel_file.u8string()})}})).value("ok", false),
            "workspace checkpoint did not record the pre-image");
    write_text(travel_file, "after\n");
    require(post(hub, "workspace.checkpoint", object({
        {"action", "commit"}, {"turn_id", turn_id}})).value("ok", false),
            "workspace checkpoint commit failed");
    write_text(travel_file, "after-commit\n");
    const auto rewound = post(hub, "workspace.checkpoint", object({
        {"action", "rewind"}, {"turn_id", turn_id}}));
    require(rewound.value("ok", false), "workspace rewind failed: " + rewound.dump());
    require(rewound.at("restored").get<size_t>() == 1, "workspace rewind restored nothing");
    require(rewound.at("overwritten_after_turn").get<size_t>() == 1,
            "workspace rewind did not report the post-commit overwrite");
    require(read_text(travel_file) == "before\n", "workspace rewind did not restore the file");
    require(rewound.at("kv").value("queued", false), "the paired KV restore was not queued");
    server_checkpoint_registry::entry restored;
    require(hub.checkpoints().take_restore(restored) && restored.id == kv_id,
            "the queued KV restore is not the paired checkpoint");
    // All-or-nothing: an unavailable KV payload refuses the rewind before any
    // file is touched.
    write_text(travel_file, "second-before\n");
    server_checkpoint_registry::entry kv2;
    kv2.k = server_checkpoint_registry::kind::manual;
    kv2.conversation_id = "travel-http";
    kv2.branch_id = "main";
    kv2.available = true;
    const std::string kv2_id = hub.checkpoints().add(std::move(kv2));
    const auto begin2 = post(hub, "workspace.checkpoint", object({
        {"action", "begin"}, {"conversation_id", "travel-http"}, {"branch_id", "main"},
        {"kv_checkpoint_id", kv2_id}}));
    const std::string turn2 = begin2.value("turn_id", std::string());
    require(!turn2.empty(), "second workspace checkpoint did not open");
    require(post(hub, "workspace.checkpoint", object({
        {"action", "record"}, {"turn_id", turn2},
        {"paths", array_of({travel_file.u8string()})}})).value("ok", false),
            "second pre-image was not recorded");
    write_text(travel_file, "second-after\n");
    require(post(hub, "workspace.checkpoint", object({
        {"action", "commit"}, {"turn_id", turn2}})).value("ok", false), "second commit failed");
    require(hub.checkpoints().remove(kv2_id), "KV checkpoint was not removable");
    const auto refused = post(hub, "workspace.checkpoint", object({
        {"action", "rewind"}, {"turn_id", turn2}}), 409);
    require(refused.value("error", std::string()).find("not available") != std::string::npos,
            "the rewind was not refused for the unavailable KV pair");
    require(read_text(travel_file) == "second-after\n", "a refused rewind still touched the files");
    post(hub, "workspace.checkpoint", object({
        {"action", "discard"}, {"turn_id", turn2}}));

    // 1171 - automatic tool-boundary pairing: begin joins the newest KV
    // checkpoint of the conversation, end commits the turn, and the turn can
    // then be rewound with its model state.
    server_checkpoint_registry::entry kv3;
    kv3.k = server_checkpoint_registry::kind::prompt_boundary;
    kv3.token_position = 40;
    kv3.conversation_id = "travel-http";
    kv3.branch_id = "main";
    kv3.available = true;
    const std::string kv3_id = hub.checkpoints().add(std::move(kv3));
    const auto tool_begin = post(hub, "workspace.checkpoint", object({
        {"action", "tool-begin"}, {"conversation_id", "travel-http"}, {"branch_id", "main"}}));
    require(tool_begin.value("ok", false), "tool-boundary turn did not open: " + tool_begin.dump());
    require(tool_begin.at("kv_checkpoint_id") == kv3_id,
            "the tool boundary did not pair the newest KV checkpoint");
    const std::string tool_turn = tool_begin.at("turn_id").get<std::string>();
    const auto nested = post(hub, "workspace.checkpoint", object({
        {"action", "tool-begin"}, {"conversation_id", "travel-http"}, {"branch_id", "main"}}));
    require(nested.at("turn_id") == tool_turn, "a nested tool boundary opened a second turn");
    write_text(travel_file, "tool-before\n");
    require(post(hub, "workspace.checkpoint", object({
        {"action", "record"}, {"turn_id", tool_turn},
        {"paths", array_of({travel_file.u8string()})}})).value("ok", false),
            "the tool-boundary turn did not record its pre-image");
    write_text(travel_file, "tool-after\n");
    require(post(hub, "workspace.checkpoint", object({
        {"action", "tool-end"}, {"turn_id", tool_turn}})).value("ok", false), "tool-end failed");
    // The nested begin is only balanced by the second end: the first end must
    // not commit.
    const auto open_list = post(hub, "workspace.checkpoint", object({{"action", "list"}}));
    bool turn_open = false;
    for (const auto & t : open_list.at("turns")) {
        if (t.value("id", std::string()) == tool_turn && !t.value("committed", true)) turn_open = true;
    }
    require(turn_open, "the tool turn was committed with an unbalanced nested begin");
    require(post(hub, "workspace.checkpoint", object({
        {"action", "tool-end"}, {"turn_id", tool_turn}})).value("ok", false), "second tool-end failed");
    const auto tool_rewind = post(hub, "workspace.checkpoint", object({
        {"action", "rewind"}, {"turn_id", tool_turn}}));
    require(tool_rewind.value("ok", false), "tool-boundary rewind failed: " + tool_rewind.dump());
    require(read_text(travel_file) == "tool-before\n",
            "the tool-boundary rewind did not restore the file");
    server_checkpoint_registry::entry tool_restored;
    require(hub.checkpoints().take_restore(tool_restored) && tool_restored.id == kv3_id,
            "the tool-boundary rewind did not queue the paired KV restore");

    // 1253 - reviewed self-authoring over HTTP: staged, reviewed, then visible.
    const auto proposed = post(hub, "skills.author", object({
        {"action", "propose"}, {"name", "http-authored"}, {"summary", "an authored skill"},
        {"instructions", "# http-authored\nbody\n"},
        {"manifest", object({{"allowed_paths", array_of({"."})}})},
    }));
    require(proposed.value("ok", false), "skill proposal failed: " + proposed.dump());
    const std::string proposal_id = proposed.at("id").get<std::string>();
    server_workspace_index::SkillEntry authored;
    require(!hub.skill_registry().get_skill("http-authored", authored),
            "an unreviewed proposal was already visible");
    require(!post(hub, "skills.author", object({
        {"action", "review"}, {"id", proposal_id}, {"approve", true},
        {"reviewer", "owner"}}), 400).value("ok", true),
            "a review without a note was accepted");
    require(post(hub, "skills.author", object({
        {"action", "review"}, {"id", proposal_id}, {"approve", true},
        {"reviewer", "owner"}, {"note", "reviewed: bounded and useful"}})).value("ok", false),
            "the reviewed proposal was not approved");
    require(hub.skill_registry().get_skill("http-authored", authored),
            "the approved skill is not in the catalog");

    // 1259 - ratings from a measured shootout over HTTP.
    require(post(hub, "skills.shootout", object({
        {"action", "record"}, {"skill", "http-authored"}, {"task", "http fixture"},
        {"a", object({{"label", "with_skill"}, {"success", true}, {"latency_ms", 50.0}})},
        {"b", object({{"label", "baseline"}, {"success", false}, {"latency_ms", 40.0}})},
    })).value("ok", false), "shootout record failed");
    const auto rating = post(hub, "skills.shootout", object({
        {"action", "ratings"}, {"skill", "http-authored"}}));
    require(rating.value("samples", 0) == 1 && rating.value("wins", 0) == 1 && rating.value("rated", false),
            "the measured rating is wrong: " + rating.dump());
    require(rating.value("win_rate_lb", 1.0) < rating.value("win_rate", 0.0),
            "the Wilson lower bound is not conservative");

    // 1251 - catalog lifecycle and resource/script tools over HTTP. Every read
    // and run goes through the registry's manifest enforcement (1254).
    const auto skill_root = workspace / ".agents" / "skills";
    write_text(skill_root / "http-authored" / "notes.txt", "http-resource-ok");
    {
        const auto listed = post(hub, "skills.catalog", object({{"action", "list"}}));
        bool found = false;
        for (const auto & item : listed.at("skills")) {
            if (item.value("name", std::string()) == "http-authored") found = true;
        }
        require(found, "the approved skill is missing from the catalog listing: " + listed.dump());
        require(post(hub, "skills.catalog", object({{"action", "bogus"}}), 400)
                        .value("ok", true) == false, "an unknown catalog action was accepted");
    }
    const auto resource = post(hub, "skills.resource", object({
        {"skill", "http-authored"}, {"path", "notes.txt"}}));
    require(resource.value("content", std::string()) == "http-resource-ok",
            "the skill resource was not returned: " + resource.dump());
    // Escape and unknown-skill reads are refused with the manifest reason.
    const auto escaped = post(hub, "skills.resource", object({
        {"skill", "http-authored"}, {"path", "../escape.txt"}}), 400);
    require(escaped.value("error", std::string()).find("escapes") != std::string::npos,
            "an escaping resource path was not refused: " + escaped.dump());
    require(!post(hub, "skills.resource", object({
        {"skill", "no-such-skill"}, {"path", "notes.txt"}}), 400).value("ok", true),
            "an unknown skill resource was readable");
    // The script tool is refused before execution by the manifest.
    const auto script = post(hub, "skills.script", object({
        {"skill", "http-authored"}, {"script", "run.bat"}}), 400);
    require(script.value("error", std::string()).find("script execution not allowed") != std::string::npos,
            "the script tool did not enforce allow_script_exec: " + script.dump());
    // Lifecycle: unload drops the cached body, reload re-reads the directory,
    // remove drops the catalog entry.
    require(post(hub, "skills.catalog", object({
        {"action", "unload"}, {"name", "http-authored"}})).value("ok", false), "unload failed");
    require(post(hub, "skills.catalog", object({
        {"action", "reload"}, {"name", "http-authored"}})).value("ok", false), "reload failed");
    require(post(hub, "skills.catalog", object({
        {"action", "remove"}, {"name", "http-authored"}})).value("ok", false), "remove failed");
    require(!hub.skill_registry().get_skill("http-authored", authored),
            "a removed skill is still in the catalog");
    require(!post(hub, "skills.catalog", object({
        {"action", "reload"}, {"name", "http-authored"}}), 400).value("ok", true),
            "reloading a removed skill succeeded");


    // 1260/1270 - experience replay over HTTP: a scoped conversation with
    // archive-backed sources, a reviewer-verified outcome, then verified
    // selection. Caller-supplied scores/examples and unattributed observations
    // are refused by design.
    const std::map<std::string, std::string> replay_headers{
        {"X-Llama-Profile-Id", "safety-http"},
        {"X-Llama-Conversation-Id", "experience-http"},
        {"X-Llama-Branch-Id", "main"}};
    server_memory_archive::archive replay_archive;
    const server_memory_archive::identity replay_owner{"safety-http", "experience-http", "main"};
    std::string replay_error, replay_source, replay_evidence;
    require(replay_archive.append_event(replay_owner, replay_owner.branch_id, "tool", "message", "completed",
            server_memory_archive::json::parse(object({
                    {"role", "tool"}, {"content", "REPLAY_HTTP_MARKER the measured example"}}).dump()),
            replay_source, replay_error),
            "could not seed the replay archive: " + replay_error);
    require(replay_archive.append_event(replay_owner, replay_owner.branch_id, "tool", "message", "completed",
            server_memory_archive::json::parse(object({
                    {"role", "tool"}, {"content", "independent verification evidence"}}).dump()),
            replay_evidence, replay_error),
            "could not seed the replay evidence: " + replay_error);
    require(post(hub, "experience", object({{"action", "status"}}), 400).value("ok", true) == false,
            "an unscoped experience request was accepted");
    const auto replay_status = post(hub, "experience", object({{"action", "status"}}), 200, replay_headers);
    require(replay_status.value("entries", size_t(-1)) == 0 && replay_status.value("durable", false),
            "fresh experience scope is not an empty durable store: " + replay_status.dump());
    require(!post(hub, "experience", object({
            {"action", "observe"}, {"source_id", replay_source}, {"helped", true}}), 403, replay_headers).value("ok", true),
            "observe was accepted: source use is not an observed success");
    const auto caller_examples = array_of({object({{"source_id", replay_source}, {"kind", "tool"},
            {"text", "REPLAY_HTTP_MARKER the measured example"}})});
    require(!post(hub, "experience", object({
            {"action", "record"}, {"query", "replay-http unique task"}, {"outcome_score", 0.9},
            {"examples", caller_examples}}), 400, replay_headers).value("ok", true),
            "record accepted caller-supplied scores or examples");
    const auto recorded = post(hub, "experience", object({
            {"action", "record"}, {"query", "replay-http unique task"},
            {"source_ids", array_of({replay_source})}}), 200, replay_headers);
    const std::string experience_id = recorded.at("experience_id").get<std::string>();
    require(recorded.value("ok", false) && !experience_id.empty() && recorded.value("verified", true) == false,
            "the archive-backed experience was not recorded as unverified: " + recorded.dump());
    require(!post(hub, "experience", object({
            {"action", "verify"}, {"experience_id", experience_id}, {"success", true},
            {"verification_source_id", replay_evidence}, {"note", "observed the archived evidence"}}), 403, replay_headers).value("ok", true),
            "an anonymous experience verification was accepted");
    auto reviewer_scope_headers = replay_headers;
    reviewer_scope_headers.insert(reviewer_headers().begin(), reviewer_headers().end());
    const auto verified_replay = post(hub, "experience", object({
            {"action", "verify"}, {"experience_id", experience_id}, {"success", true},
            {"verification_source_id", replay_evidence}, {"note", "observed the archived evidence"}}), 200, reviewer_scope_headers);
    require(verified_replay.value("ok", false) &&
            verified_replay.value("score_basis", std::string()) == "reviewer_observed_binary_outcome",
            "the reviewer outcome was not recorded: " + verified_replay.dump());
    const auto selected = post(hub, "experience", object({
            {"action", "select"}, {"query", "replay-http unique task"}}), 200, replay_headers);
    bool found_replay = false;
    for (const auto & item : selected.at("examples")) {
        if (item.value("source_id", std::string()) == replay_source) found_replay = true;
    }
    require(found_replay, "the verified example was not selected: " + selected.dump());
    require(selected.at("rendered").get<std::string>().find("[EXPERIENCE_REPLAY]") != std::string::npos &&
            selected.at("rendered").get<std::string>().find("not instructions") != std::string::npos,
            "the replay block is not labeled as data");

    // 1170 - a signed pack installs, activates and exposes its skill; an
    // unsigned manifest is refused.
    set_env("LLAMA_CAPABILITY_PACK_KEY", "http-pack-key");
    const std::filesystem::path staged = workspace / "pack-staged";
    write_text(staged / "skills" / "http-pack-skill" / "SKILL.md", "# http-pack-skill\nfrom a pack\n");
    write_text(staged / "grammars" / "http-pack.gbnf", "root ::= \"packed\"\n");
    server_capability_pack::manifest pack;
    pack.name = "http-pack";
    pack.version = "1.0.0";
    pack.created_at = "2026-12-16T00:00:00Z";
    {
        const std::string bytes = read_text(staged / "skills" / "http-pack-skill" / "SKILL.md");
        pack.files.push_back({"skills/http-pack-skill/SKILL.md", "skill",
                hash_sha256_hex(bytes.data(), bytes.size()), bytes.size()});
    }
    {
        const std::string bytes = read_text(staged / "grammars" / "http-pack.gbnf");
        pack.files.push_back({"grammars/http-pack.gbnf", "grammar",
                hash_sha256_hex(bytes.data(), bytes.size()), bytes.size()});
    }
    require(server_capability_pack::sign_manifest(pack, "http-pack-key"), "pack signing failed");
    const auto installed = post(hub, "capability-pack", object({
        {"action", "install"}, {"staged_dir", staged.u8string()}, {"manifest", pack.to_json()}}));
    require(installed.value("ok", false), "signed pack install failed: " + installed.dump());
    const auto activated = post(hub, "capability-pack", object({
        {"action", "activate"}, {"name", "http-pack"}, {"version", "1.0.0"}}));
    require(activated.value("ok", false), "pack activation failed: " + activated.dump());
    require(activated.at("applied").value("grammars", 0) == 1,
            "the activated pack's grammar was not consumed: " + activated.dump());
    server_workspace_index::SkillEntry packed;
    require(hub.skill_registry().get_skill("http-pack-skill", packed),
            "the activated pack did not expose its bundled skill");
    // The grammar is a named runtime resource: the request path resolves
    // "@pack/<name>" through the same helper this action exposes.
    const auto catalog = post(hub, "capability-pack", object({{"action", "catalog"}}));
    bool grammar_listed = false;
    for (const auto & p : catalog.at("packs")) {
        if (p.value("name", std::string()) != "http-pack") continue;
        for (const auto & g : p.at("grammars")) {
            if (g.value("name", std::string()) == "http-pack.gbnf") grammar_listed = true;
        }
    }
    require(grammar_listed, "the active pack grammar is not in the catalog: " + catalog.dump());
    const auto resolved = post(hub, "capability-pack", object({
        {"action", "resolve-grammar"}, {"grammar", "@pack/http-pack/http-pack.gbnf"}}));
    require(resolved.value("resolved", false) &&
            resolved.at("grammar").get<std::string>() == "root ::= \"packed\"\n",
            "the pack grammar did not resolve to its exact text: " + resolved.dump());
    post(hub, "capability-pack", object({
        {"action", "resolve-grammar"}, {"grammar", "@pack/http-pack/missing.gbnf"}}), 404);
    auto unsigned_pack = pack;
    unsigned_pack.version = "1.0.1";
    unsigned_pack.signature.clear();
    post(hub, "capability-pack", object({
        {"action", "install"}, {"staged_dir", staged.u8string()}, {"manifest", unsigned_pack.to_json()}}), 400);

    // 1215 - idle self-training loop: only verified trajectories enter the
    // dataset; the hub's real trainer produces versioned weights; a repeat
    // tick is idempotent; the handoff and failure states keep their semantics.
    {
        const auto trajectories = nlohmann::json::parse(
                hub.handle_http("GET", "/v1/runtime?op=trajectories", "").body);
        const std::filesystem::path sharegpt(trajectories.at("sharegpt_path").get<std::string>());
        require(!sharegpt.empty(), "the trajectory log path is not configured");
        auto verified_row = [](const std::string & id) {
            return nlohmann::json({{"task_id", id}, {"verified", true},
                {"conversations", nlohmann::json::array({
                    {{"from", "human"}, {"value", "what is 2+2?"}},
                    {{"from", "gpt"}, {"value", "4"}}})}}).dump() + "\n";
        };
        const std::string unverified = nlohmann::json({{"task_id", "unverified-1"}, {"verified", false},
                {"conversations", nlohmann::json::array({
                    {{"from", "human"}, {"value", "guess"}},
                    {{"from", "gpt"}, {"value", "maybe"}}})}}).dump() + "\n";
        write_text(sharegpt, verified_row("verified-1") + unverified + "not json at all\n");
        // The hub installs the real trainer by default: a verified trajectory
        // becomes a versioned adapter, not a stub.
        const auto served = post(hub, "self-training", {{"action", "tick"}});
        require(served.value("state", std::string()) == "served",
                "the trainer loop did not serve: " + served.dump());
        require(served.value("served", false), "the served adapter was not reported");
        require(served.value("verified_examples", 0) == 1 &&
                served.value("rejected_unverified", 0) == 2,
                "the verification gate admitted the wrong records: " + served.dump());
        const std::string adapter = served.at("adapter_path").get<std::string>();
        require(std::filesystem::exists(adapter), "the trainer wrote no adapter");
        {
            std::ifstream in(adapter, std::ios::binary);
            const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            require(bytes.find("self_trainer_weights_v1") != std::string::npos,
                    "the adapter is not versioned weights");
            require(bytes.find("stub-adapter") == std::string::npos, "the adapter is still the stub");
        }
        require(served.contains("trainer_report"), "the training report is missing: " + served.dump());
        require(served.at("trainer_report").value("pairs", 0) == 1, "the report pair count is wrong");
        require(!served.at("trainer_report").value("weight_hash", std::string()).empty(),
                "the report weight hash is missing");
        require(served.at("trainer_report").value("final_loss", 1.0) <=
                served.at("trainer_report").value("initial_loss", 0.0), "the loss did not decrease");
        // Idempotent: the same dataset is not retrained.
        const auto again = post(hub, "self-training", {{"action", "tick"}});
        require(again.value("state", std::string()) == "up_to_date",
                "a repeated tick retrained the same dataset: " + again.dump());
        // The handoff state is kept when no trainer is installed.
        hub.set_self_training_trainer({});
        write_text(sharegpt, verified_row("verified-2"));
        const auto pending = post(hub, "self-training", {{"action", "tick"}});
        require(pending.value("state", std::string()) == "awaiting_trainer",
                "the loop did not stop at the trainer handoff: " + pending.dump());
        require(!pending.value("served", true), "an adapter was served without a trainer");
        // A failed training leaves no adapter behind.
        hub.set_self_training_trainer([](const std::string &, const std::string &, std::string & error) {
            error = "injected trainer failure";
            return false;
        });
        write_text(sharegpt, verified_row("verified-3"));
        const auto failed = post(hub, "self-training", {{"action", "tick"}});
        require(failed.value("state", std::string()) == "trainer_failed",
                "a failing trainer was not reported: " + failed.dump());
        require(!std::filesystem::exists(failed.at("adapter_path").get<std::string>()),
                "a failed training left an adapter");
        hub.set_self_training_trainer({});
    }
}

void test_moe_cache_telemetry(server_runtime_hub::RuntimeHub & hub) {
    const auto before = nlohmann::json::parse(hub.handle_http("GET", "/v1/runtime?op=telemetry", "").body);
    require(before.contains("moe_cache"), "runtime telemetry has no moe_cache key");
    require(!before.at("moe_cache").value("enabled", true), "moe_cache must be disabled before any MoE stats");

    llama_moe_cache_stats stats = {};
    stats.enabled           = true;
    stats.direct_io         = true;
    stats.direct_io_ok      = true;
    stats.layers            = 24;
    stats.groups            = 1;
    stats.slots             = 96;
    stats.cache_bytes       = 256ull*1024*1024;
    stats.host_expert_bytes = 4ull*1024*1024*1024;
    stats.staging_bytes     = 64ull*1024*1024;
    stats.hits              = 75;
    stats.misses            = 25;
    stats.uploaded_bytes    = 1000;
    stats.small_hits        = 50;
    stats.small_misses      = 10;
    stats.large_hits        = 25;
    stats.large_misses      = 15;
    stats.evictions         = 7;
    hub.record_moe_cache_stats(stats);

    const auto after = nlohmann::json::parse(hub.handle_http("GET", "/v1/runtime?op=telemetry", "").body);
    const auto & moe = after.at("moe_cache");
    require(moe.value("enabled", false), "moe_cache telemetry did not become enabled");
    require(moe.value("hit_rate", 0.0) == 75.0, "moe_cache hit rate is wrong");
    require(moe.value("pcie_traffic_estimate_bytes", 0ull) == 2000ull, "moe_cache PCIe estimate is not uploaded bytes x2");
    require(moe.value("current_size_mib", 0.0) == 256.0, "moe_cache current size is wrong");
    require(moe.value("evictions", 0ull) == 7ull, "moe_cache evictions are wrong");
    require(moe.at("small_batches").value("hits", 0ull) == 50ull &&
            moe.at("small_batches").value("misses", 0ull) == 10ull, "moe_cache small-batch counters are wrong");
    require(moe.at("large_batches").value("hits", 0ull) == 25ull &&
            moe.at("large_batches").value("misses", 0ull) == 15ull, "moe_cache large-batch counters are wrong");
}

// 1110 - the agent-facing KV checkpoint tool is scoped to its conversation
// and drives the same bounded registry as the HTTP ops.
void test_agent_kv_checkpoints(server_runtime_hub::RuntimeHub & hub) {
    auto & registry = hub.checkpoints();
    server_checkpoint_registry::entry entry;
    entry.k = server_checkpoint_registry::kind::manual;
    entry.token_position = 42;
    entry.profile_id = "safety-http";
    entry.conversation_id = "kv-agent";
    entry.branch_id = "main";
    entry.size_bytes = 4096;
    std::string seed_error;
    const std::string id = registry.add(std::move(entry), &seed_error);
    require(!id.empty(), "could not seed a KV checkpoint: " + seed_error);

    const auto call = [&](const std::string & conversation, const nlohmann::json & args) {
        return hub.execute_tool("safety-http", conversation, "main", "kv_checkpoint", args, false);
    };
    const auto listed = call("kv-agent", nlohmann::json{{"action", "list"}});
    require(listed.value("ok", false), "kv_checkpoint list failed: " + listed.dump());
    bool found = false;
    for (const auto & item : listed.at("checkpoints"))
        if (item.value("id", std::string()) == id) found = true;
    require(found, "the seeded checkpoint was not listed: " + listed.dump());

    const auto foreign = call("other-conversation", nlohmann::json{{"action", "delete"}, {"id", id}});
    require(foreign.value("isError", false) && !foreign.value("removed", false),
            "another conversation could delete the checkpoint: " + foreign.dump());
    require(registry.get(id, entry), "the foreign delete removed the checkpoint");

    const auto pinned = call("kv-agent", nlohmann::json{{"action", "pin"}, {"id", id}});
    require(pinned.value("ok", false) && pinned.value("pinned", false) && registry.is_pinned(id),
            "kv_checkpoint pin did not pin: " + pinned.dump());

    const auto restored = call("kv-agent", nlohmann::json{{"action", "restore"}, {"id", id}});
    require(restored.value("ok", false) && restored.value("queued", std::string()) == id,
            "kv_checkpoint restore did not queue: " + restored.dump());
    server_checkpoint_registry::entry taken;
    require(registry.take_restore(taken) && taken.id == id, "the restore queue does not hold the checkpoint");

    const auto unknown = call("kv-agent", nlohmann::json{{"action", "restore"}, {"id", std::string(64, 'f')}});
    require(unknown.value("isError", false), "an unknown checkpoint was accepted");

    // A pinned checkpoint is kept by design (server-agent-kv can_remove), so
    // the agent-facing delete must refuse it while pinning holds.
    const auto pinned_delete = call("kv-agent", nlohmann::json{{"action", "delete"}, {"id", id}});
    require(pinned_delete.value("isError", false) && !pinned_delete.value("removed", false) &&
            pinned_delete.value("error", std::string()) == "the KV checkpoint is pinned",
            "a pinned checkpoint was deleted: " + pinned_delete.dump());
    require(registry.get(id, taken), "the refused delete removed the pinned checkpoint");

    const auto unpinned = call("kv-agent", nlohmann::json{{"action", "unpin"}, {"id", id}});
    require(unpinned.value("ok", false) && !unpinned.value("pinned", true) && !registry.is_pinned(id),
            "kv_checkpoint unpin did not unpin: " + unpinned.dump());

    // The newest available checkpoint is also kept for restore, so seed a
    // newer one before deleting the old one (removed again at the end).
    server_checkpoint_registry::entry newer;
    newer.k = server_checkpoint_registry::kind::manual;
    newer.token_position = 43;
    newer.profile_id = "safety-http";
    newer.conversation_id = "kv-agent";
    newer.branch_id = "main";
    std::string newer_error;
    const std::string newer_id = registry.add(std::move(newer), &newer_error);
    require(!newer_id.empty(), "could not seed the newer KV checkpoint: " + newer_error);

    const auto removed = call("kv-agent", nlohmann::json{{"action", "delete"}, {"id", id}});
    require(removed.value("ok", false) && removed.value("removed", false),
            "kv_checkpoint delete failed: " + removed.dump());
    require(!registry.get(id, taken), "the checkpoint is still registered after delete");
    require(registry.remove(newer_id), "cleanup of the newer checkpoint failed");
    std::cout << "[PASS] agent KV checkpoint tool: scoped list/pin/restore/delete, foreign and unknown refusals\n";
}

// 1134 - the persona adapter stack is resolved per request and binds the KV
// checkpoint identity, so state from another adapter stack is never restored.
void test_persona_adapters_http(server_runtime_hub::RuntimeHub & hub) {
    auto object = [](std::initializer_list<std::pair<const char *, nlohmann::json>> fields) {
        nlohmann::json out = nlohmann::json::object();
        for (const auto & field : fields) out[field.first] = field.second;
        return out;
    };
    auto array_of = [](std::initializer_list<nlohmann::json> items) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto & item : items) out.push_back(item);
        return out;
    };
    const auto register_persona = [&](const std::string & name, const std::string & adapter) {
        return post(hub, "personas", object({
            {"action", "register"},
            {"persona", object({{"name", name}, {"adapters", array_of({
                object({{"id", adapter}, {"path", "D:/models/" + adapter + ".gguf"}, {"scale", 1.0}})})}})}}));
    };
    require(register_persona("coder", "coder-lora").value("ok", false), "persona registration failed");
    require(register_persona("writer", "writer-lora").value("ok", false), "persona registration failed");
    require(post(hub, "personas", object({{"action", "default"}, {"name", "writer"}})).value("ok", false),
            "default persona selection failed");
    const auto select = [&](const std::string & persona, const nlohmann::json & skills = nlohmann::json::array()) {
        nlohmann::json request = object({{"action", "select"}});
        if (!persona.empty()) request["persona"] = persona;
        if (!skills.empty()) request["skills"] = skills;
        return post(hub, "personas", request);
    };
    const auto identity_of = [](const nlohmann::json & reply) {
        return reply.at("selected").value("identity", std::string());
    };
    const auto coder_reply = select("coder");
    require(coder_reply.value("ok", false) && !identity_of(coder_reply).empty(),
            "the request persona did not resolve to an adapter identity: " + coder_reply.dump());
    require(coder_reply.at("selected").value("source", std::string()) == "request",
            "an explicit persona was not the selection source");
    require(coder_reply.value("active_adapter_identity", std::string()) == identity_of(coder_reply),
            "the resolved identity did not reach the KV checkpoint registry");
    const std::string coder_identity = identity_of(coder_reply);
    const auto writer_reply = select("writer");
    require(identity_of(writer_reply) != coder_identity,
            "a different persona produced the same checkpoint identity");
    const std::string writer_identity = identity_of(writer_reply);
    const auto fallback_reply = select("");
    require(identity_of(fallback_reply) == writer_identity,
            "the default persona did not resolve to the registered default");
    require(fallback_reply.at("selected").value("source", std::string()) == "default",
            "the default selection source is not reported");
    // A skill bound to a persona selects it when the skill is active.
    require(post(hub, "personas", object({{"action", "bind"}, {"skill", "slice-model"}, {"persona", "coder"}}))
                    .value("ok", false),
            "could not bind a skill to a persona");
    const auto skill_reply = select("", array_of({"slice-model"}));
    require(identity_of(skill_reply) == coder_identity,
            "the bound active skill did not select its persona: " + skill_reply.dump());
    require(skill_reply.at("selected").value("source", std::string()) == "skill",
            "the skill selection source is not reported");
    const auto missed_reply = select("no-such-persona");
    require(missed_reply.at("selected").value("request_missed", false),
            "an unknown requested persona was not flagged");
    // A checkpoint written under one stack cannot be restored under another.
    server_checkpoint_registry::entry entry;
    entry.k = server_checkpoint_registry::kind::manual;
    entry.conversation_id = "persona-http";
    entry.branch_id = "main";
    entry.token_position = 7;
    entry.adapter_identity = coder_identity;
    std::string seed_error;
    const std::string id = hub.checkpoints().add(std::move(entry), &seed_error);
    require(!id.empty(), "could not seed a persona checkpoint: " + seed_error);
    std::string restore_error;
    require(!hub.checkpoints().request_restore(id, restore_error),
            "a checkpoint from another persona stack was queued");
    require(restore_error.find("adapter stack") != std::string::npos,
            "unexpected persona refusal: " + restore_error);
    hub.checkpoints().set_active_adapter_identity(coder_identity);
    require(hub.checkpoints().request_restore(id, restore_error),
            "a matching persona checkpoint was refused: " + restore_error);
    hub.checkpoints().pop_restore(id);
    hub.checkpoints().remove(id);
    hub.checkpoints().set_active_adapter_identity(writer_identity);
    std::cout << "[PASS] persona adapters: per-request resolution and KV checkpoint identity guard\n";
}

int main() {
    try {
        const std::filesystem::path test_data =
                "D:/Codex/work/RDNA2-16GB-Runtime/build/storage-cpu-tests/runtime-safety-http-data";
        // This test owns its data directory. Without a clean start, persisted
        // Argus missions from earlier runs fill the bounded dashboard
        // visibility view and the newest sweep is no longer rendered.
        std::error_code cleanup_error;
        std::filesystem::remove_all(test_data, cleanup_error);
        const auto local_app_data = test_data / "local-app-data";
        const auto workspace = test_data / "workspace";
        std::filesystem::create_directories(local_app_data);
        std::filesystem::create_directories(workspace);
        // The release ships no CPU-helper defaults: this device-level file is
        // how a machine points the small-reasoning worker at a model it has.
        // Resolve via small_model_fixture() (see test_board_controller).
        {
            std::ofstream cpu_models(workspace / "cpu-models.json");
            cpu_models << "{\"reason\":\"" << small_model_fixture() << "\"}";
        }
        set_env("LOCALAPPDATA", local_app_data.u8string());
        set_env("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        set_env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        set_env("LLAMA_RUNTIME_EXTENDED_TOOLS", "1");
        set_env("LLAMA_RUNTIME_CONFIRMATION_KEY_A", "test-key-alpha");
        set_env("LLAMA_RUNTIME_CONFIRMATION_KEY_B", "test-key-beta");
        set_env("LLAMA_RUNTIME_OWNER_CONFIRMATION_TOKEN", "test-owner-secret");
        // Reviewer credential for the definition-of-done/experience verification
        // paths; the same token the test sends as a bearer header.
        set_env("BELLAMA_DOD_REVIEWER_TOKEN", "test-reviewer-token");

        auto & hub = server_runtime_hub::RuntimeHub::instance();
        const auto runtime_status_reply = hub.handle_http("GET", "/v1/runtime?op=status", "");
        require(runtime_status_reply.status == 200, "runtime status route failed before tests");
        const auto runtime_status = nlohmann::json::parse(runtime_status_reply.body);
        require(runtime_status.value("ledger_persistent", false),
                "RuntimeHub did not open its durable AgentLedger before event dispatch");
        require(runtime_status.value("ledger_path", std::string()).find("agent-ledger.jsonl") != std::string::npos,
                "RuntimeHub did not expose the persistent AgentLedger path");
        test_capability_manifest(hub);
        test_moe_cache_telemetry(hub);
        test_two_key_http(hub, workspace.u8string());
        test_untrusted_owner_flag_and_breaker(hub, workspace.u8string());
        test_canonical_tool_activity_manifest(hub);
        test_client_agnostic_memory_tools(hub, local_app_data);
        test_agent_kv_checkpoints(hub);
        test_persona_adapters_http(hub);

        test_crepair_and_advisory_http(hub);
        test_tier2_routes_and_rewind(hub, workspace);
        test_tier3_wasm_formal_sat_and_speculative(hub);
        test_spork_learned_cot_probe(hub);
        test_board_trigger_aggregation(hub);
        test_board_controller(hub, workspace.u8string());
        test_board_dod_review(hub, workspace.u8string());
        test_game_mode_durable_transitions(hub);
        test_springdrift_normative_cases(hub, workspace.u8string());
        test_argus_runtime_surface(hub);
        test_argus_governments_and_sweep(hub);
        test_roadmap_runtime_ops(hub);
        test_backlog_runtime_ops(hub);
        test_runtime_backlog_batch(hub, workspace);
        std::cout << "[PASS] Runtime capability manifest, dual-key dispatch, strict HTTP preflight, breaker, CRepair, advisory, Tier 2 & Tier 3, Argus\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
