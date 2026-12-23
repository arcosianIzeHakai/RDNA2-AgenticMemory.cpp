#pragma once

#include "server-memory-archive.h"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>

// Adapter for dispatchers that can certify a particular tool implementation
// as a read-only operation on exactly one local file. Registration is an
// explicit code-side allowlist; tool names and schemas from a client are not
// trusted as a read-only declaration.
namespace server_tool_replay {

constexpr size_t max_record_bytes = 256u * 1024u * 1024u;

struct policy {
    std::string path_argument;
    std::string workspace_root;
    std::set<std::string> allowed_arguments;
    bool allow_directory = false;
};

struct result {
    bool ok = false;
    bool replayed = false;
    bool hit = false;
    std::string bytes;
    std::string source_id;
    std::string error;
    struct receipt_data {
        std::string request_sha256;
        std::string file_sha256;
        std::string result_sha256;
        std::string receipt_sha256;
        std::string source_id;
        bool replayable = false;
        bool replayed = false;
    } receipt;
};

using replay_receipt = result::receipt_data;

// Metadata is echoed through otherwise-agnostic client tool-result messages.
// The chat ingress archives this envelope and restores only result_bytes to
// the model after the branch-bound replay receipt has been verified.
struct transcript_result_envelope {
    bool present = false;
    std::string result_bytes;
    std::string receipt_source_id;
    std::string receipt_sha256;
};

server_memory_archive::json make_transcript_result_envelope(
        const std::string & result_bytes, const replay_receipt & receipt);
bool parse_transcript_result_envelope(
        const server_memory_archive::json & content,
        transcript_result_envelope & out,
        std::string & error);

// Process-local single-flight for identical, already fingerprinted
// read-only calls. A waiter must repeat archive/file preflight after it owns
// the turn; it may then consume the durable receipt written by the prior call.
class dispatch_turn {
public:
    dispatch_turn() = default;
    ~dispatch_turn();
    dispatch_turn(const dispatch_turn &) = delete;
    dispatch_turn & operator=(const dispatch_turn &) = delete;

    bool acquire(const std::string & request_sha256, std::chrono::milliseconds timeout, std::string & error,
            const std::function<bool()> & should_cancel = {});
    void release() noexcept;

private:
    std::string request_sha256_;
    std::shared_ptr<void> state_;
    bool acquired_ = false;
};

// Short-lived proof captured when the runtime emits a read-only tool call.
// The host must retain it and present it with the eventual client result.
struct observation {
    bool valid = false;
    server_memory_archive::identity scope;
    std::string tool_name;
    std::string arguments_json;
    std::string canonical_file_path;
    std::string workspace_root;
    std::string file_sha256;
    std::string context_bytes;
    std::string request_sha256;
    std::string error;
};

// Preflight result for a client-driven dispatch. On a cache hit, serve cached
// bytes and do not execute. On a miss, retain `observed` and pass the returned
// bytes to record_dispatch_result before exposing the result to the model.
struct prepared_dispatch {
    bool ok = false;
    observation observed;
    result cached;
    std::string error;
};

class adapter {
public:
    explicit adapter(server_memory_archive::archive & archive);

    // Add a reviewed tool implementation to the allowlist. workspace_root is
    // canonicalized and becomes part of the replay key and path boundary.
    bool register_read_only_file_tool(
            const std::string & tool_name,
            const std::string & path_argument,
            const std::string & workspace_root,
            std::string & error,
            const std::set<std::string> & allowed_arguments = {});

    // Register a deterministic read-only operation whose target may be a
    // directory (for example a recursive file search). Directory results are
    // reusable only when a bounded SHA-256 fingerprint of every path and file
    // beneath the target is unchanged across dispatch.
    bool register_read_only_directory_tool(
            const std::string & tool_name,
            const std::string & path_argument,
            const std::string & workspace_root,
            std::string & error,
            const std::set<std::string> & allowed_arguments = {});

    // Capture a pre-execution file fingerprint before exposing the tool call
    // to a client. A later record_result succeeds only if the same file hash
    // is still present. Persist the observation in the caller's pending-call
    // state and discard it if the call is never returned.
    observation capture_observation(
            const server_memory_archive::identity & id,
            const std::string & tool_name,
            const std::string & arguments_json,
            const std::string & resolved_file_path,
            const std::string & context_bytes = {});

    // Atomically scoped preflight API for host dispatchers. It combines the
    // allowlist/path/file fingerprint with the archive lookup. A hit carries
    // an exact reusable receipt; a miss carries the observation that must be
    // retained through the client call and submitted on completion.
    prepared_dispatch prepare_dispatch(
            const server_memory_archive::identity & id,
            const std::string & tool_name,
            const std::string & arguments_json,
            const std::string & resolved_file_path,
            const std::string & context_bytes = {});

    // Look up an archived result for an identical call whose file is still
    // unchanged. An archive error is returned as an error, never as a miss.
    result lookup(
            const server_memory_archive::identity & id,
            const std::string & tool_name,
            const std::string & arguments_json,
            const std::string & resolved_file_path,
            const std::string & context_bytes = {});

    // Archive a successful client-returned result only when a valid pre-call
    // observation proves the file was unchanged across tool execution.
    bool record_result(
            const observation & observed,
            const std::string & result_bytes,
            bool successful,
            std::string & source_id,
            std::string & error);

    // Journal a returned client result, including failures. Only successful,
    // valid JSON whose registered file stayed unchanged receives a replayable
    // record. Other outcomes get an immutable nonreplayable attempt receipt.
    bool record_dispatch_result(
            const observation & observed,
            const std::string & result_bytes,
            bool successful,
            replay_receipt & receipt,
            std::string & error);

    // Wrap one dispatch. arguments_json and successful result bytes are kept
    // verbatim. resolved_file_path must be the actual path selected by the
    // dispatcher after applying cwd and other host-side resolution.
    // The callback is only invoked after a verified miss. Archive/integrity
    // failures fail closed and do not silently become cache misses.
    result run(
            const server_memory_archive::identity & id,
            const std::string & tool_name,
            const std::string & arguments_json,
            const std::string & resolved_file_path,
            const std::function<std::string()> & execute,
            const std::string & context_bytes = {});

private:
    server_memory_archive::archive & archive_;
    std::map<std::string, policy> policies_;
};

} // namespace server_tool_replay
