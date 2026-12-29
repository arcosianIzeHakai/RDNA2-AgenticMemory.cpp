#pragma once

#include <nlohmann/json.hpp>
#include <functional>
#include <memory>
#include <string>

namespace server_media_gen {
using json = nlohmann::json;

// OpenAI function-tool schemas generated from the same server-owned action
// catalog that drives media.models and media.submit.
json tool_schemas();

// The host owns inference admission and the GPU lease. Park must acknowledge a
// durable checkpoint before releasing the model. Restore must reacquire it.
struct lifecycle {
    std::function<bool(const json & request, json & checkpoint, std::string & error)> park;
    std::function<bool(const json & checkpoint, std::string & error)> restore;
    // Optional observation hooks. They are invoked without the service mutex
    // held; failures are swallowed so reporting never breaks a media job.
    std::function<void(const json & job)> on_terminal;
    std::function<void(const json & job)> on_attached;
};

// Injectable transport used by deterministic handoff tests.
using progress_fn = std::function<void(const json &)>;
using cancelled_fn = std::function<bool()>;
using worker_fn = std::function<json(const std::string & executable,
        const json & profile, const json & request, const progress_fn &,
        const cancelled_fn &)>;

class service {
public:
    explicit service(worker_fn worker = {});
    ~service();
    service(const service &) = delete;
    service & operator=(const service &) = delete;
    void stop();
    void set_lifecycle(lifecycle hooks);
    json models(const std::string & workspace);
    json defaults(const std::string & workspace);
    json set_default(const std::string & workspace, const json & params);
    json add_profile(const std::string & workspace, const json & params);
    json update_profile(const std::string & workspace, const json & params);
    json remove_profile(const std::string & workspace, const json & params);
    json scan_models(const std::string & workspace, const json & params);
    json upload_reference(const std::string & workspace, const json & params);
    json list_references(const std::string & workspace);
    json attach_conversation(const std::string & workspace, const json & params);
    json status(const json & params, const std::string & workspace = std::string());
    json submit(const std::string & workspace, const std::string & kind,
            const json & params, const json & scope = json::object());
    json cancel(const json & params);
    json artifact(const json & params);
    json transcribe(const std::string & workspace, const json & params);
    // Reconciles durable job records left by an earlier process. Never
    // terminates a process by PID; the runtime's Job Objects already reap
    // children when their owner dies.
    void reconcile(const std::string & workspace = std::string());
private:
    void run_queued(std::string first_id);
    void prune_jobs(const std::string & workspace);
    struct impl;
    std::unique_ptr<impl> p;
};
}