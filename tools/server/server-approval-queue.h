#pragma once
// 1169 - Async approval queue.
//
// A tool call that needs a human decision is submitted here and the caller
// returns immediately with a pending id: other, non-dependent work keeps
// running on the same request instead of blocking on the answer. A Windows
// toast (a notification-area balloon from a message-only window) tells the
// operator; the dashboard confirm model is the same staged decision
// (pending -> approved/denied with an actor and a reason).
//
// The queue itself never blocks: wait() blocks only the calling thread, and
// the notifier is a seam so tests can record notifications without showing
// any UI.

#include "nlohmann/json.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_approval_queue {

using json = nlohmann::json;

enum class state {
    pending,
    approved,
    denied,
    expired,
    cancelled,
};

const char * state_name(state value);
bool state_from_name(const std::string & text, state & out);
bool terminal(state value);

struct request {
    std::string id;
    std::string action;
    std::string target;
    std::string reason;
    std::string scope;              // profile/conversation/branch identity
    std::string requested_by;       // tool or subsystem that asked
    int64_t     created_unix_ms = 0;
    int64_t     deadline_unix_ms = 0;
    state       st = state::pending;
    std::string decided_by;
    std::string decision_reason;
    int64_t     decided_unix_ms = 0;
    json        context = json::object();

    json to_json() const;
    static bool from_json(const json & value, request & out, std::string & error);
};

// Stable identity from scope + action + target + a caller nonce. Submitting
// the same pending request again is idempotent (no second toast).
std::string make_id(const std::string & scope, const std::string & action,
        const std::string & target, const std::string & nonce = {});

struct stats {
    size_t pending = 0;
    size_t approved = 0;
    size_t denied = 0;
    size_t expired = 0;
    size_t cancelled = 0;
    size_t notifier_calls = 0;
    size_t notifier_failures = 0;
};

class queue {
public:
    // Returns true when the notification was shown. A failure never blocks
    // the approval (the dashboard still lists it) and is counted.
    using notifier = std::function<bool(const request &)>;

    queue() = default;
    explicit queue(notifier notify);
    ~queue();

    void set_notifier(notifier notify);
    void set_limits(size_t max_entries, int64_t default_ttl_ms);

    // Returns the existing pending id for the same identity instead of
    // creating a second entry, and fires the notifier once per new entry.
    std::string submit(request r, int64_t now_unix_ms, std::string * error = nullptr);

    // A decision from the confirm model: actor and reason are recorded.
    bool decide(const std::string & id, bool approve, const std::string & actor,
            const std::string & reason, int64_t now_unix_ms);

    // Marks pending entries past their deadline as expired. Returns the count.
    size_t expire(int64_t now_unix_ms);

    bool get(const std::string & id, request & out) const;
    std::vector<request> pending() const;
    std::vector<request> all() const;

    // Non-blocking state lookup (expires first).
    state poll(const std::string & id, int64_t now_unix_ms);

    // Blocks only this thread until the entry is terminal or the timeout
    // elapses. Returns the observed state (pending on timeout/unknown).
    state wait(const std::string & id, int64_t timeout_ms);

    // Finds an approved entry for the exact action/target and, when
    // consume is true, removes it so one approval authorizes one call.
    bool take_approved(const std::string & action, const std::string & target,
            bool consume, request * out = nullptr);

    stats status() const;
    json status_json() const;
    void reset();

private:
    request * find_locked(const std::string & id);
    const request * find_locked(const std::string & id) const;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::map<std::string, request> entries_;
    notifier notifier_;
    size_t max_entries_ = 256;
    int64_t default_ttl_ms_ = 10 * 60 * 1000;
    size_t notifier_calls_ = 0;
    size_t notifier_failures_ = 0;
};

// The production notifier: a Windows notification-area balloon from a
// message-only window. On non-Windows hosts (and when the shell refuses the
// icon) it returns false and the approval stays visible in the dashboard.
queue::notifier make_windows_toast_notifier();

} // namespace server_approval_queue
