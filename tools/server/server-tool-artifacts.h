#pragma once
#include "server-tool-evolution.h"
#include "server-tool-isolation.h"
#include <filesystem>
#include <map>
#include <mutex>

namespace server_tool_artifacts {
struct options {
    std::string private_root;
    // Optional trusted override. Default is a single stable, scope-addressed
    // directory at the configured data volume root. LLVM's Windows startup
    // requires listing short path ancestors; shared ancestor ACLs stay intact.
    std::string isolation_root;
    std::string worker_exe;
    // Trusted host configuration only. Never populate from tool arguments.
    std::string llvm_root, msvc_root, sdk_root, sdk_version;
    std::string nlohmann_header;
    uint64_t compiler_memory_bytes = 2ULL * 1024 * 1024 * 1024;
    uint64_t worker_memory_bytes = 512ULL * 1024 * 1024;
    // Trusted aggregate runtime memory check. Called before every OS launch;
    // the host may reject when its existing runtime budget cannot admit it.
    std::function<bool(uint64_t, std::string &)> memory_admission;
};
// Trusted operator overrides via LLAMA_TOOL_LLVM_ROOT, LLAMA_TOOL_MSVC_ROOT,
// LLAMA_TOOL_SDK_ROOT, LLAMA_TOOL_SDK_VERSION, LLAMA_TOOL_JSON_HEADER.
// Never searches caller PATH or accepts configuration from generated requests.
bool discover_trusted_options(options &, std::string & error);
class manager {
public:
    explicit manager(options config);
    ~manager();
    bool prepare(const server_tool_evolution::candidate &, std::string & error);
    bool replay(const server_tool_evolution::candidate &, const server_tool_evolution::replay_fixture &,
                server_tool_evolution::execution_result &, std::string & error);
    // read_only returns direct JSON. Declared mutation capabilities return a
    // strict {tool,arguments} plan only; the host must authorize and dispatch
    // it through the ordinary capability/schema/broker boundary.
    bool invoke(const server_tool_evolution::candidate &, const nlohmann::json & args,
                nlohmann::json & result, std::string & error, nlohmann::json * execution_receipt = nullptr);
    bool run_direct(const std::string & name, const std::string & source, const nlohmann::json & input,
                    nlohmann::json & result, std::string & error, nlohmann::json * execution_receipt = nullptr);
    bool register_artifact(const server_tool_evolution::candidate &, nlohmann::json & receipt, std::string & error);
    bool verify_replay(const server_tool_evolution::candidate &, const server_tool_evolution::replay_fixture &,
                       const server_tool_evolution::execution_result &, std::string & error) const;
    bool verify_promotion(const server_tool_evolution::candidate &, const nlohmann::json &, std::string & error) const;
    bool recover_interrupted(const server_tool_evolution::candidate &, nlohmann::json & receipt, std::string & error);
    bool reserve_transition(const server_tool_evolution::candidate &, std::string & error);
    bool verify_recovery(const server_tool_evolution::candidate &, const nlohmann::json &, std::string & error) const;
private:
    struct artifact { std::filesystem::path path; std::string hash, compiler_hash, worker_hash; nlohmann::json build; };
    bool stage(std::string &);
    void save_proof(const std::string &, const nlohmann::json &);
    bool load_proofs(std::string &);
    server_tool_isolation::Result launch(const server_tool_evolution::candidate &, const server_tool_isolation::Request &);
    bool prepare_locked(const server_tool_evolution::candidate &, std::string &);
    bool execute_locked(const server_tool_evolution::candidate &, const nlohmann::json &, nlohmann::json &,
                        nlohmann::json & isolation, std::string &);
    options config_;
    mutable std::mutex mutex_;
    std::map<std::string, artifact> artifacts_;
    std::map<std::string, nlohmann::json> authenticated_replays_, authenticated_promotions_;
    std::map<std::string, nlohmann::json> reservations_, authenticated_recoveries_;
    std::map<std::string, std::string> trusted_files_;
    std::filesystem::path root_, sandbox_, staging_, worker_;
    bool staged_ = false;
    std::string proof_key_;
    void * root_lock_ = nullptr;
};
}
