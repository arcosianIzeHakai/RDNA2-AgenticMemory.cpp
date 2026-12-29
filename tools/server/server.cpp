#include "server-connect.h"
#include "server-common.h"
#include "server-compat-apis.h"
#include "server-log-service.h"
#include "server-context.h"
#include "server-argus-inference.h"
#include "server-loop-guard.h"
#include "server-http.h"
#include "server-models.h"
#include "server-presets.h"
#include "server-cors-proxy.h"
#include "server-stream.h"
#include "server-tools.h"
#include "server-runtime-hub.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"
#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <clocale>
#include <exception>
#include <mutex>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

#if !defined (_WIN32)
// shutdown_handler locks mutexes, so it cannot run inside a signal handler
// the signal handler wakes up server_signal_handlers, which calls shutdown_handler
// never freed, so a late signal cannot use a destroyed waiter
static server_fd_waiter * signal_waiter = nullptr;
static std::atomic<int> signal_received{0};
#endif

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        server_signal_exit("Received second interrupt, terminating immediately.\n");
    }
#if defined (_WIN32)
    // the console handler runs on its own thread, so it can call shutdown_handler directly
    shutdown_handler(signal);
#else
    server_signal_notify(*signal_waiter, signal_received, signal);
#endif
}

// how the server is run; everything is on when it is the llama-server binary
struct server_run_opts {
    bool install_signal_handlers = true; // off when embedded in llama-cli, which handles them itself
    bool resolve_model           = true; // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

//
// shared by every role
//

static server_role_type server_role_detect(const common_params & params, server_role & role) {
    if (role.is_managed_by_router()) {
        return role.get_role();
    }
    // a server given no model is a router
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty();
    return has_model ? SERVER_ROLE_INSTANCE : SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool server_prepare_params(common_params & params, server_role_type role_type) {
    if (role_type != SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        if (params.n_parallel < 0) {
            // Transactional SSD caching is defined for a single slot, and every
            // shipped preset pins np=1. Auto therefore means one slot; an
            // explicit --parallel above 1 keeps the fail-closed cache preflight.
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 1\n");
            params.n_parallel = 1;
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized = params.kv_unified_per_slot > 0 &&
                                     params.n_ctx == 0 &&
                                     (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n", params.n_parallel,
                params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing llama-connect fails-fast
    if (params.server_connect) {
        const std::string reason = server_connect::unavailable_reason(params);
        if (!reason.empty()) {
            SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.server_connect_code = server_connect::resolve_code(params.server_connect_code);
    } else if (!params.server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.server_connect_code.clear();
    }

    return true;
}

// the API of every server; a router points the handlers in routes at its proxies before calling this
static void server_register_routes(server_http_context & ctx_http, server_routes & routes,
        bool model_selection_enabled = false, bool managed_worker = false) {
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    // A read-only capability marker lets desktop adapters distinguish this
    // managed router from an arbitrary local OpenAI-compatible endpoint.
    ctx_http.get ("/rdna2/status", [model_selection_enabled](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        auto features = common_json::array({"memory-archive", "automatic-compaction"});
        if (model_selection_enabled) features.push_back("model-selection");
        res->data = safe_json_to_str({
            {"implementation", "rdna2-managed-runtime"},
            {"schema", 1},
            {"features", features},
        });
        return res;
    });
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
    ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions",         ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions",      ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts",                      ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech",          ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",             ex_wrapper(routes.post_speech_oai));
    ctx_http.ws  ("/v1/realtime",              routes.ws_realtime);
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/v1/memory/search",         ex_wrapper(routes.post_memory_search));
    ctx_http.post("/v1/memory/get",            ex_wrapper(routes.post_memory_get));
    ctx_http.post("/v1/memory/compaction/status", ex_wrapper(routes.post_memory_compaction_status));
    ctx_http.post("/v1/memory/citations/status", ex_wrapper(routes.post_memory_citation_status));
    // One runtime control endpoint. Every runtime feature is an op on
    // /v1/runtime; the hub owns the op table and dispatches to the original
    // per-path handlers. Only this path is registered: no /v1/runtime/* route
    // exists on the HTTP surface any more.
    ctx_http.get ("/v1/runtime", ex_wrapper(routes.get_runtime_endpoint));
    ctx_http.post("/v1/runtime", ex_wrapper(routes.post_runtime_endpoint));
    ctx_http.del ("/v1/runtime", ex_wrapper(routes.del_runtime_endpoint));
    if (!model_selection_enabled && managed_worker) {
        // Native worker durability barrier; normal API authentication applies.
        ctx_http.post("/internal/cache/flush", ex_wrapper(routes.post_cache_flush));
        // Router-owned delegated sequence release (ownership-checked on the
        // child slot loop; only the exact delegated-<us>-<seq> sequence).
        ctx_http.post("/internal/delegated-release", ex_wrapper(routes.post_delegated_release));
    }
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone",             ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void server_register_stream_routes(
        server_http_context & ctx_http,
        const server_http_context::handler_t & stream_get,
        const server_http_context::handler_t & streams_lookup,
        const server_http_context::handler_t & stream_delete) {
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool server_setup_features(
        server_http_context & ctx_http,
        const common_params & params,
        server_mcp & mcp_mgr,
        server_tools & tools,
        server_role_type role_type) {
    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.server_tools.empty() || !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty() || params.ui_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" || string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without an API key\n");
        SRV_ERR("%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.server_connect) {
        warn_names.push_back("peer-to-peer tunnel (llama-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Llama Chat for MCP)
    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_make_handler("GET",  params.ui_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_make_handler("POST", params.ui_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.ui_mcp_proxy_allow_private_urls
            ? "MCP proxy (experimental, local and private addresses allowed)"
            : "MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    // Shared custom-preset store (user-data/custom-presets.json): the
    // browser editor and the launcher GUI read/write the same file. The
    // handlers enforce the loopback/API-key posture themselves (writes
    // name server-side file paths); reads are guarded the same way.
    {
        const bool presets_has_keys = !params.api_keys.empty();
        ctx_http.get ("/rdna2/presets", ex_wrapper(server_presets::make_list_handler(loopback_only, presets_has_keys)));
        ctx_http.post("/rdna2/presets", ex_wrapper(server_presets::make_create_handler(loopback_only, presets_has_keys)));
        ctx_http.put ("/rdna2/presets", ex_wrapper(server_presets::make_update_handler(loopback_only, presets_has_keys)));
        ctx_http.del ("/rdna2/presets", ex_wrapper(server_presets::make_delete_handler(loopback_only, presets_has_keys)));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr, params.server_tools_runtime);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        // 1178 - the streaming early dispatch executor runs built-in read-only
        // tools through this registry. The registry outlives the dispatcher
        // (server_tools::~server_tools stops it).
        auto & runtime_hub = server_runtime_hub::RuntimeHub::instance();
        tools.mark_runtime_dispatch_owner();
        server_argus_inference::set_tool_backend(
            [&tools] {
                static const server_argus_inference::stop_fn never_stop = [] { return false; };
                auto req = server_argus_inference::chat_request(nlohmann::json::object(), never_stop);
                req.path = "/tools";
                auto response = tools.handle_get(req);
                if (!response || response->status != 200) throw std::runtime_error("tool catalog unavailable");
                auto catalog = nlohmann::json::parse(response->data);
                // Member loops dispatch through this catalog: merge the hub's
                // runtime-owned tools (incl. Argus natives) so members can
                // execute the same tools the chat pipeline offers any client.
                if (catalog.is_array()) {
                    std::set<std::string> present;
                    for (const auto & entry : catalog)
                        if (entry.is_object() && entry.contains("tool")) present.insert(entry.value("tool", std::string()));
                    const auto runtime_tools = nlohmann::json::parse(
                        server_runtime_hub::RuntimeHub::with_runtime_tools(common_json::array(), false).dump());
                    for (const auto & tool : runtime_tools) {
                        if (!tool.is_object() || !tool.contains("function")) continue;
                        const std::string tool_name = tool.at("function").value("name", std::string());
                        if (!tool_name.empty() && !present.count(tool_name)) {
                            catalog.push_back({{"tool", tool_name}, {"definition", tool}});
                            present.insert(tool_name);
                        }
                    }
                }
                return catalog;
            },
            [&tools](const nlohmann::json & scope, const std::string & name, const nlohmann::json & args,
                    const server_argus_inference::stop_fn & stop) {
                auto req = server_argus_inference::chat_request(scope, stop);
                req.path = "/tools";
                req.body = nlohmann::json{{"tool", name}, {"params", args}, {"stream", false},
                    {"conversation_id", scope.value("conversation_id", std::string())},
                    {"profile_id", scope.value("profile_id", std::string("default"))},
                    {"branch_id", scope.value("branch_id", std::string("main"))}}.dump();
                auto response = tools.handle_post(req);
                if (!response || response->next || response->status != 200) {
                    // Hub runtime-owned tools are not /tools-registry entries;
                    // dispatch them through the same hub path chat uses.
                    auto & hub = server_runtime_hub::RuntimeHub::instance();
                    if (server_runtime_hub::RuntimeHub::is_runtime_tool_enabled(name)) {
                        auto result = hub.execute_tool(
                            scope.value("profile_id", std::string("default")),
                            scope.value("conversation_id", std::string()),
                            scope.value("branch_id", std::string("main")), name, args, false);
                        return nlohmann::json{{"result", result}, {"status", 200}, {"headers", nlohmann::json::object()}};
                    }
                    if (!response || response->next) throw std::runtime_error("invalid tool response");
                }
                nlohmann::json result = nlohmann::json::parse(response->data);
                if (response->status != 200) result = {{"isError", true}, {"response", result}};
                nlohmann::json receipt = {{"result", result}, {"status", response->status}, {"headers", response->headers}};
                const auto source = response->headers.find("x-llama-tool-replay-source");
                if (source != response->headers.end()) receipt["source_id"] = source->second;
                response->on_complete();
                return receipt;
            },
            []() -> server_argus_inference::tool_guard_fn {
                auto & hub = server_runtime_hub::RuntimeHub::instance();
                if (!hub.features().is_enabled("loop_guard")) return {};
                const auto limits = server_step_guard_limits::from_json(hub.features().config("loop_guard"));
                auto guard = std::make_shared<server_step_guard>(limits);
                guard->reset();
                return [guard](const std::string & name, const nlohmann::json & args, const nlohmann::json & result) {
                    const auto signature = guard->note_tool_call(name, args).signature;
                    const auto hash = server_step_guard::result_hash(result.dump());
                    guard->note_tool_result(signature, hash);
                    guard->note_delta("tool_result", hash);
                    guard->note_step();
                    const auto verdict = guard->check();
                    return verdict.stop() ? verdict.reason : std::string();
                };
            });
        runtime_hub.set_server_tool_executor(
            [&tools](const std::string & name, const nlohmann::json & args) {
                return tools.invoke_tool(name, args);
            });
        runtime_hub.set_scoped_server_tools(
            [&tools](const server_runtime_hub::RuntimeHub::scoped_tool_context & scope,
                    const std::string & name, const nlohmann::json & args,
                    nlohmann::json & definition, std::string & error) {
                return tools.preflight_read_only({scope.profile_id, scope.conversation_id, scope.branch_id, scope.working_directory},
                        name, args, definition, error);
            },
            [&tools](const server_runtime_hub::RuntimeHub::scoped_tool_context & scope,
                    const std::string & name, const nlohmann::json & args) {
                return tools.invoke_read_only_scoped({scope.profile_id, scope.conversation_id, scope.branch_id, scope.working_directory},
                        name, args);
            });
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(tools.handle_tasks_events));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(tools.handle_tasks_output));
        ctx_http.post("/tools/tasks",        ex_wrapper(tools.handle_tasks_create));
        ctx_http.del ("/tools/tasks",        ex_wrapper(tools.handle_tasks_stop));
        if (!params.server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(res_403));
        ctx_http.post("/tools/tasks",        ex_wrapper(res_403));
        ctx_http.del ("/tools/tasks",        ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty()) features += ", ";
            features += name;
        }
        SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

// must be declared after the variables used by shutdown_handler, so the thread is joined before they are destroyed
struct server_signal_handlers {
    std::thread th;
    std::atomic<bool> stopping{false};

    void install() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (signal_waiter == nullptr) {
            signal_waiter = new server_fd_waiter();
        }
        th = std::thread([this]() {
            std::vector<bool> ready;
            while (!stopping.load()) {
                signal_waiter->wait({}, ready, -1);
                const int signal = signal_received.exchange(0);
                if (signal != 0) {
                    shutdown_handler(signal);
                }
            }
        });
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    ~server_signal_handlers() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (th.joinable()) {
            stopping.store(true);
            signal_waiter->wake();
            th.join();
        }
#endif
    }
};

// once the HTTP server listens: log the addresses and spawn llama-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool server_on_listening(server_http_context & ctx_http, const common_params & params, server_connect & connect_proc) {
    for (const auto & address : ctx_http.listening_addresses) {
        SRV_INF("listening on %s\n", address.c_str());
    }

    if (params.server_connect && !connect_proc.start(params, ctx_http.port)) {
        SRV_ERR("%s", "exiting due to llama-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and the model instances
struct server_download_progress : public common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const common_download_progress &)> on_progress;
    std::function<bool()> should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const common_download_progress & p) override {
        notify(p);
    }
    void on_update(const common_download_progress & p) override {
        int64_t now = ggml_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const common_download_progress & p, bool) override {
        notify(p);
    }
    bool is_cancelled() const override {
        return should_stop ? should_stop() : false;
    }
};

// download messages a child sends to the router, see server_models::handle_child_state()
static void server_notify_download_progress(server_role & role, const common_download_progress & p) {
    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"url", p.url},
        {"downloaded", p.downloaded},
        {"total", p.total},
    });
}

// ends the download phase; the router acts on the role of the child that sent it
static void server_notify_download_result(server_role & role, bool ok) {
    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"result", ok ? "download_finished" : "download_failed"},
    });
}

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int server_run_download(common_params & params, server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread = role.setup([cancelled](int) {
        cancelled->store(true, std::memory_order_relaxed);
    });

    server_download_progress dl;
    dl.on_progress = [&role](const common_download_progress & p) {
        server_notify_download_progress(role, p);
    };
    dl.should_stop = [cancelled]() {
        return cancelled->load(std::memory_order_relaxed);
    };

    bool ok = true;
    try {
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    server_notify_download_result(role, ok);

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int server_run_measure(common_params & params, server_role & role, common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // TODO: mmproj is not in llama_get_memory_breakdown, a multimodal model is underestimated
    json payload;
    try {
        common_memory_reports m = common_measure_memory(params);
        payload = {
            {"result",      "measured"},
            {"n_ctx_train", m.n_ctx_train},
            {"min",         server_model_memory(m.n_ctx_min, m.info_min).to_json()},
            {"max",         server_model_memory(m.n_ctx_max, m.info_max).to_json()},
        };
        SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n",
            model_name.c_str(), m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            {"result", "failed"},
            {"error",  e.what()},
        };
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_MEASURING), payload);
    return 0;
}

//
// router
//

static int server_run_router(common_params & params, int argc, char ** argv, const server_run_opts & opts, bool promoted = false) {
    SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;
    server_runtime_hub::RuntimeHub::instance().set_mcp_host(&mcp_mgr);

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv, promoted);
        // The board of directors loads, runs and unloads real model instances
        // through this router's model manager.
        models_routes->install_board_host();
    } catch (const std::exception & e) {
        SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics                 = models_routes->proxy_get;
    routes.post_props                  = models_routes->proxy_post;
    routes.post_completions            = models_routes->proxy_post;
    routes.post_completions_oai        = models_routes->proxy_post;
    routes.post_chat_completions       = models_routes->proxy_post;
    routes.post_control                = models_routes->proxy_post;
    routes.post_responses_oai          = models_routes->proxy_post;
    routes.post_transcriptions_oai     = models_routes->proxy_post;
    routes.post_tts                    = models_routes->proxy_post;
    routes.post_speech_oai             = models_routes->proxy_post;
    routes.ws_realtime                 = models_routes->proxy_ws;
    routes.post_anthropic_messages     = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_memory_search          = models_routes->proxy_post;
    routes.post_memory_get             = models_routes->proxy_post;
    routes.post_memory_compaction_status = models_routes->proxy_post;
    routes.post_memory_citation_status   = models_routes->proxy_post;
    // In router mode, forward /v1/runtime/* when ?model= or body["model"] is present; otherwise serve locally.
    auto local_runtime_get  = routes.get_runtime_endpoint;
    auto local_runtime_post = routes.post_runtime_endpoint;
    routes.get_runtime_endpoint = [proxy = models_routes->proxy_get, local = std::move(local_runtime_get)](const server_http_req & req) {
        return req.get_param("model").empty() ? local(req) : proxy(req);
    };
    routes.post_runtime_endpoint = [proxy = models_routes->proxy_post, local = std::move(local_runtime_post)](const server_http_req & req) {
        try {
            if (!req.body.empty()) {
                const json body = json::parse(req.body);
                if (body.is_object() && !json_value(body, "model", std::string()).empty()) {
                    return proxy(req);
                }
            }
        } catch (...) {}
        return local(req);
    };
    routes.post_infill                 = models_routes->proxy_post;
    routes.post_embeddings             = models_routes->proxy_post;
    routes.post_embeddings_oai         = models_routes->proxy_post;
    routes.post_rerank                 = models_routes->proxy_post;
    routes.post_systemone              = models_routes->proxy_post;
    routes.post_tokenize               = models_routes->proxy_post;
    routes.post_detokenize             = models_routes->proxy_post;
    routes.post_apply_template         = models_routes->proxy_post;
    routes.post_chat_completions_tok   = models_routes->proxy_post;
    routes.post_responses_tok_oai      = models_routes->proxy_post;
    routes.get_lora_adapters           = models_routes->proxy_get;
    routes.post_lora_adapters          = models_routes->proxy_post;
    routes.get_slots                   = models_routes->proxy_get;
    routes.post_slots                  = models_routes->proxy_post;

    // custom routes for router
    routes.get_props                   = models_routes->get_router_props;
    routes.get_models                  = models_routes->get_router_models;

    ctx_http.post("/models",               ex_wrapper(models_routes->post_router_models));
    ctx_http.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
    ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
    ctx_http.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
    ctx_http.del ("/models",               ex_wrapper(models_routes->del_router_models));

    server_register_routes(ctx_http, routes, true);
    server_register_stream_routes(ctx_http,
        models_routes->router_stream_get,
        models_routes->router_streams_lookup,
        models_routes->router_stream_delete);

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_ROUTER)) {
        return 1;
    }
    server_register_compat_apis(ctx_http, routes, params, tools);

    auto clean_up = [&models_routes, &mcp_mgr]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_runtime_hub::RuntimeHub::instance().stop_argus_worker();
        server_runtime_hub::RuntimeHub::instance().stop_media();
        server_runtime_hub::RuntimeHub::instance().set_media_lifecycle({});
        server_runtime_hub::RuntimeHub::instance().set_media_local_lifecycle({});
        server_argus_inference::reset_backend();
        server_argus_inference::set_tool_backend({}, {});
        server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->models.archive_service.stop();
            models_routes->stopping.store(true); // maybe redundant, but just to be safe
            models_routes->models.unload_all(true);
        }
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    ctx_http.is_ready.store(true);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            models_routes->models.archive_service.stop();
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        ctx_http.stop();
    };

    try {
        models_routes->models.load_startup_models();
    } catch (const std::exception & e) {
        SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    // No model selection, load, wakeup or proxying occurs on this thread. A
    // serving child owns its own CPU idle schedule, including while asleep.
    models_routes->models.archive_service.start([](const std::function<bool()> & should_yield) {
        return server_runtime_hub::RuntimeHub::instance().service_autonomous_archive_maintenance(should_yield);
    });

    ctx_http.join(); // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int server_run_instance(common_params & params, server_role & role, common_models_handler & models_handler, const server_run_opts & opts) {
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.is_managed_by_router();
    const std::string model_name = server_get_model_name(params);
    server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](server_model_status status, json data = json::object()) {
        data["status"] = server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;
    server_runtime_hub::RuntimeHub::instance().set_mcp_host(&mcp_mgr);

    // 1264 - runtime LoRA loading by path: LLAMA_LORA_PATH (with an optional
    // LLAMA_LORA_SCALE) is applied through the ordinary adapter path. Default
    // off; a bad path or scale fails closed before the model is loaded.
    if (const char * lora_path = std::getenv("LLAMA_LORA_PATH"); lora_path && *lora_path) {
        const char * scale_value = std::getenv("LLAMA_LORA_SCALE");
        const float scale = scale_value && *scale_value ? float(std::atof(scale_value)) : 1.0f;
        if (!std::filesystem::is_regular_file(std::filesystem::u8path(lora_path)) ||
                !(scale >= 0.0f && scale <= 10.0f)) {
            SRV_ERR("LLAMA_LORA_PATH is not a readable adapter file or LLAMA_LORA_SCALE is outside [0, 10]: %s\n",
                    lora_path);
            return 1;
        }
        params.lora_adapters.push_back({ lora_path, scale, {}, {}, nullptr });
        SRV_INF("LoRA adapter queued from LLAMA_LORA_PATH: %s (scale %.3f)\n", lora_path, scale);
    }

    // struct that contains llama context and inference
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    // 1253 - the runtime hub has no model of its own; the generative authoring
    // route gets the server's internal completion path (default-off feature).
    server_runtime_hub::RuntimeHub::instance().set_internal_completion(
        [&routes](const std::string & prompt, int32_t max_tokens) {
            return routes.run_internal_completion(prompt, max_tokens);
        });
    // 1225 - the runtime hub has no task queue either; an explicit KV checkpoint
    // is posted from here and handled by the slot loop at a batch boundary.
    server_runtime_hub::RuntimeHub::instance().set_checkpoint_control(
        [&routes](int32_t id_slot, server_runtime_hub::RuntimeHub::kv_control_kind kind, const std::string & text,
                nlohmann::json & data, std::string & error, const std::function<bool()> & should_stop) {
            const server_control_action action = kind == server_runtime_hub::RuntimeHub::kv_control_kind::checkpoint
                    ? SERVER_CONTROL_ACTION_CHECKPOINT : SERVER_CONTROL_ACTION_KV;
            return routes.create_kv_checkpoint(id_slot, action, text, data, error, should_stop);
        });

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    server_register_routes(ctx_http, routes, false, managed);
    server_register_stream_routes(ctx_http,
        server_stream_make_get_handler(),
        server_stream_make_lookup_handler(),
        server_stream_make_delete_handler());
    if (!managed) {
        ctx_http.get("/models/sse", ex_wrapper(sse.make_handler([&sse_stopping]() {
            return sse_stopping.load(std::memory_order_relaxed);
        })));
    }

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_INSTANCE)) {
        return 1;
    }
    server_register_compat_apis(ctx_http, routes, params, tools);

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_runtime_hub::RuntimeHub::instance().stop_argus_worker();
        server_runtime_hub::RuntimeHub::instance().stop_media();
        server_runtime_hub::RuntimeHub::instance().set_media_lifecycle({});
        server_runtime_hub::RuntimeHub::instance().set_media_local_lifecycle({});
        server_argus_inference::reset_backend();
        server_argus_inference::set_tool_backend({}, {});
        server_stream_session_manager_stop();
        sse_stopping.store(true); // disconnect the SSE clients
        ctx_http.stop();
        server_runtime_hub::RuntimeHub::instance().set_rlm_subcall_handler({});
        server_runtime_hub::RuntimeHub::instance().set_single_delegated_completion({});
        ctx_server.terminate();
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    // set before the model loads: a stop request during loading makes start_loop() return at once
    shutdown_handler = [&](int) {
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // -hf / docker: download if needed and resolve the local path; a router child relays the transfer to the router, a single-model server to its own SSE clients
    if (opts.resolve_model) {
        json progress = json::object(); // url -> {done, total}, empty when nothing was downloaded
        server_download_progress dl;
        dl.on_progress = [&](const common_download_progress & p) {
            if (p.total == 0) {
                return; // not started yet, or found in the cache
            }
            progress[p.url] = {
                {"done",  p.downloaded},
                {"total", p.total},
            };
            if (managed) {
                server_notify_download_progress(role, p);
            } else {
                notify("download_progress", {{"progress", progress}});
            }
        };
        try {
            common_models_handler_apply(models_handler, params, &dl);
            if (!progress.empty()) {
                if (managed) {
                    // the router ends the download feed, the instance keeps loading the model
                    server_notify_download_result(role, true);
                } else {
                    notify("download_finished");
                }
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            if (managed) {
                // unconditional: the router client must see the result even when no file was downloaded yet
                server_notify_download_result(role, false);
            }
            notify("download_failed");
            notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.set_state_callback([&](server_state state, json payload) {
        if (managed) {
            role.notify_to_router(server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case SERVER_STATE_LOADING:  notify_status(SERVER_MODEL_STATUS_LOADING, {{"progress", payload}}); break;
            case SERVER_STATE_READY:    notify_status(SERVER_MODEL_STATUS_LOADED);                           break; // wakeup from sleeping
            case SERVER_STATE_SLEEPING: notify_status(SERVER_MODEL_STATUS_SLEEPING);                         break;
            default:                                                                                         break;
        }
    });

    notify_status(SERVER_MODEL_STATUS_LOADING);

    if (!ctx_server.load_model(params)) {
        notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.update_meta(ctx_server);
    routes.install_delegated_host();
    server_media_gen::lifecycle local_media{
        [&ctx_server](const nlohmann::json &, nlohmann::json & checkpoint, std::string & error) {
            return ctx_server.park_for_media(checkpoint, error);
        },
        [&ctx_server](const nlohmann::json & checkpoint, std::string & error) {
            return ctx_server.restore_after_media(checkpoint, error);
        }
    };
    auto & media_hub = server_runtime_hub::RuntimeHub::instance();
    media_hub.set_media_local_lifecycle(local_media);
    if (managed) {
        const char * port_env = std::getenv(SERVER_ENV_ROUTER_PORT);
        const char * token_env = std::getenv("BEELLAMA_MEDIA_LEASE_TOKEN");
        const char * key_env = std::getenv("BEELLAMA_MEDIA_ROUTER_API_KEY");
        const int router_port = port_env ? std::stoi(port_env) : 0;
        const std::string media_token = token_env ? token_env : "";
        const std::string router_api_key = key_env ? key_env : "";
        auto rpc = [router_port, media_token, router_api_key](const std::string & op, const nlohmann::json & input,
                nlohmann::json & output, std::string & error) {
            if (router_port <= 0 || router_port > 65535 || media_token.empty()) {
                error = "router media lease is not configured";
                return false;
            }
            try {
                httplib::Client client("127.0.0.1", router_port);
                client.set_connection_timeout(5);
                client.set_read_timeout(300);
                auto body = input;
                body["op"] = op;
                httplib::Headers headers{{"X-Media-Lease-Token", media_token}};
                if (!router_api_key.empty()) headers.emplace("Authorization", "Bearer " + router_api_key);
                auto response = client.Post("/v1/runtime", headers, body.dump(), "application/json");
                if (!response || response->status != 200) {
                    std::string detail;
                    if (response && !response->body.empty()) {
                        try {
                            const auto err_json = nlohmann::json::parse(response->body);
                            detail = err_json.value("error", std::string());
                        } catch (...) {}
                    }
                    error = detail.empty() ? "router media lease request failed" : detail;
                    return false;
                }
                const auto result = nlohmann::json::parse(response->body);
                if (!result.value("ok", false)) {
                    error = result.value("error", std::string("router refused media lease"));
                    return false;
                }
                output = result.value("checkpoint", nlohmann::json::object());
                return true;
            } catch (const std::exception & e) { error = e.what(); return false; }
        };
        media_hub.set_media_lifecycle({
            [rpc](const nlohmann::json & request, nlohmann::json & checkpoint, std::string & error) {
                return rpc("media.lease_park", request, checkpoint, error);
            },
            [rpc](const nlohmann::json & checkpoint, std::string & error) {
                nlohmann::json ignored;
                return rpc("media.lease_restore", {{"checkpoint", checkpoint}}, ignored, error);
            }
        });
    } else {
        media_hub.set_media_lifecycle(std::move(local_media));
    }
    ctx_http.is_ready.store(true);

    SRV_INF("%s", "model loaded\n");

    json info = routes.get_model_info();
    json memory;
    if (const auto * ll_ctx = ctx_server.get_llama_context()) {
        memory = server_model_memory(llama_n_ctx(ll_ctx), common_memory_breakdown_rows(ll_ctx)).to_json();
    }

    {
        json data = {{"info", info}};
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(SERVER_MODEL_STATUS_LOADED, data);
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    if (!managed) {
        auto serial = std::make_shared<std::mutex>();
        server_argus_inference::set_backend(
            [model_name] { return nlohmann::json::array({{{"id", model_name}}}); },
            [&routes, model_name, serial](const std::string & model, const nlohmann::json & input,
                    const server_argus_inference::stop_fn & stop, const server_argus_inference::progress_fn & progress) {
                std::lock_guard<std::mutex> lock(*serial);
                if (model != model_name) throw std::runtime_error("model is not loaded on this server");
                if (stop && stop()) throw std::runtime_error("chat cancelled");
                nlohmann::json body = input;
                body["model"] = model;
                if (!body.contains("stream")) body["stream"] = true;
                if (body.at("stream").get<bool>()) body["stream_options"]["include_usage"] = true;
                else body.erase("stream_options");
                auto req = server_argus_inference::chat_request(body, stop);
                return server_argus_inference::consume_chat(routes.post_chat_completions(req), stop, progress);
            });
    }
    ctx_server.start_loop();

    clean_up();
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}

//
// entry points
//

// --mcp-serve: the runtime's own MCP server over stdio for external clients
// (the webpage chat interface, editors). No model is loaded and no HTTP server
// is started; the runtime hub provides the archive and status tools.
static int server_run_mcp_serve() {
    auto & hub = server_runtime_hub::RuntimeHub::instance();
    hub.ensure_initialized();
    server_mcp_native::server * mcp = hub.native_mcp_server();
    if (mcp == nullptr) {
        SRV_ERR("%s", "the runtime MCP server could not be initialized\n");
        return 1;
    }
    SRV_INF("%s", "serving the runtime MCP server over stdio (--mcp-serve)\n");
    return server_mcp_native::serve_stdio(*mcp, std::cin, std::cout);
}

static int server_run(common_params & params, int argc, char ** argv, server_role & role, const server_run_opts & opts) {
    if (params.mcp_serve) {
        return server_run_mcp_serve();
    }
    common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    const server_role_type role_type = server_role_detect(params, role);

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    common_params_print_info(params, role_type == SERVER_ROLE_INSTANCE);

    if (!server_prepare_params(params, role_type)) {
        return 1;
    }

    // Standalone launches use the existing router supervisor for the Round
    // Table. Router children and embedded CLI instances stay single-model.
    if (role_type == SERVER_ROLE_INSTANCE && !role.is_managed_by_router() &&
            opts.install_signal_handlers && opts.resolve_model &&
            !params.model.path.empty() && params.model.url.empty() && params.model.hf_repo.empty()) {
        params.models_max = 1;
        return server_run_router(params, argc, argv, opts, true);
    }

    switch (role_type) {
        case SERVER_ROLE_DOWNLOAD: return server_run_download(params, role);
        case SERVER_ROLE_MEASURE:  return server_run_measure(params, role, models_handler);
        case SERVER_ROLE_ROUTER:   return server_run_router(params, argc, argv, opts);
        case SERVER_ROLE_INSTANCE: return server_run_instance(params, role, models_handler, opts);
    }

    GGML_ABORT("invalid server role");
}

int llama_server(int argc, char ** argv) {
    server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // Feed the bounded in-app log ring (GET /v1/runtime?op=logs) before the
    // ordinary console/file sink keeps running unchanged.
    llama_log_set([](enum ggml_log_level level, const char * text, void * user_data) {
        if (text != nullptr) {
            server_log_service::level lvl = server_log_service::level::info;
            switch (level) {
                case GGML_LOG_LEVEL_DEBUG: lvl = server_log_service::level::debug; break;
                case GGML_LOG_LEVEL_WARN:  lvl = server_log_service::level::warn;  break;
                case GGML_LOG_LEVEL_ERROR: lvl = server_log_service::level::error; break;
                case GGML_LOG_LEVEL_CONT:  lvl = server_log_service::level::debug; break;
                default: break;
            }
            const std::string & tagged = server_log_service::current_feature();
            server_log_service::buffer().add(lvl,
                    tagged.empty() ? server_log_service::infer_feature(text) : tagged, text);
        }
        common_log_default_callback(level, text, user_data);
    }, nullptr);

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    SRV_INF("%s", "initializing ...\n");

    llama_backend_init();
    llama_numa_init(params.numa);

    const int result = server_run(params, argc, argv, role, server_run_opts{});
    common_log_flush(common_log_main());
    return result;
}

int llama_server(common_params & params, int argc, char ** argv) {
    // embedded in llama-cli: it handles the signals, and the model is resolved already
    server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model           = false;

    server_role role;
    return server_run(params, argc, argv, role, opts);
}
