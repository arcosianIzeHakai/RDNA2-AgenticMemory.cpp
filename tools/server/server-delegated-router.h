#pragma once

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <string>

// Router-mode delegated completion plan (mirrors the single-model
// run_delegated_completion semantics in server-context.cpp): the parent
// profile is inherited from the in-process delegation-scope lease, a
// distinct "delegated-<us>-<seq>" conversation owns exactly one child
// sequence on branch "main", and the child sequence is released (seal
// pending SSD, then clear only that owned conversation) after success OR
// failure. The delegated body carries no tools, so no tool dispatch can
// re-enter the hub on the child. Lock order: Argus mutex (reason_) ->
// router serial mutex (inside generate) -> child proxy pipe; cleanup runs
// after generate returns (serial released) and takes only the child pipe.
namespace server_delegated_router {

struct plan {
    std::string profile_id;
    std::string conversation_id;
    std::string branch_id = "main";
};

inline plan make_plan(const std::string & parent_profile_id, uint64_t now_us, uint64_t sequence) {
    return {parent_profile_id.empty() ? "default" : parent_profile_id,
            "delegated-" + std::to_string(now_us) + "-" + std::to_string(sequence), "main"};
}

inline nlohmann::json completion_body(const std::string & model, const std::string & prompt,
                                      const plan & owner) {
    return {
        {"model", model},
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", prompt}}})},
        {"n_predict", -1}, // unlimited; same precedent as single-model delegated path
        {"stream", true},
        {"profile_id", owner.profile_id},
        {"conversation_id", owner.conversation_id},
        {"branch_id", owner.branch_id},
        // Deliberately no "tools": delegated turns never dispatch tools.
    };
}

inline nlohmann::json release_body(const plan & owner) {
    return {{"profile_id", owner.profile_id}, {"conversation_id", owner.conversation_id}};
}

inline bool owns(const plan & owner, const std::string & profile_id, const std::string & conversation_id) {
    return owner.profile_id == profile_id && owner.conversation_id == conversation_id;
}

using generate_fn = std::function<nlohmann::json(const std::string & model, const nlohmann::json & body)>;
using release_fn  = std::function<bool(const std::string & model, const nlohmann::json & body, std::string & error)>;

inline int64_t tokens_from_usage(const nlohmann::json & result) {
    const auto usage = result.value("usage", nlohmann::json::object());
    if (!usage.is_object()) return 0;
    if (usage.contains("total_tokens") && usage.at("total_tokens").is_number_integer())
        return usage.at("total_tokens").get<int64_t>();
    int64_t sum = 0;
    bool any    = false;
    for (const char * key : {"prompt_tokens", "completion_tokens"}) {
        if (usage.contains(key) && usage.at(key).is_number_integer()) {
            sum += usage.at(key).get<int64_t>();
            any = true;
        }
    }
    return any ? sum : 0;
}

// Runs one delegated completion and ALWAYS releases the owned child
// sequence afterwards (success, failure result, and exception alike).
// A cleanup failure fails the call honestly, mirroring the single-model
// release() contract. Tokens are the real usage total (0 only when the
// API returns none).
inline bool run(const std::string & model, const std::string & prompt, const plan & owner,
                const generate_fn & generate, const release_fn & release,
                std::string & output, int64_t & tokens, std::string & error) {
    output.clear();
    tokens = 0;
    error.clear();
    nlohmann::json result;
    std::string generation_error;
    try {
        result = generate(model, completion_body(model, prompt, owner));
        if (!result.value("ok", false))
            generation_error = result.value("error", std::string("chat failed"));
    } catch (const std::exception & e) {
        generation_error = e.what();
    } catch (...) {
        generation_error = "unknown delegated generation failure";
    }
    std::string release_error;
    const bool released = release && release(model, release_body(owner), release_error);
    if (!released) {
        error = "delegated sequence cleanup failed: " +
                (release_error.empty() ? std::string("no release backend") : release_error);
        if (!generation_error.empty()) error += "; generation also failed: " + generation_error;
        return false;
    }
    if (!generation_error.empty()) {
        error = generation_error;
        return false;
    }
    output = result.value("content", std::string());
    if (output.empty()) {
        error = "router chat returned no visible answer";
        return false;
    }
    tokens = tokens_from_usage(result);
    return true;
}

} // namespace server_delegated_router
