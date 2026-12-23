#include "server-approval-queue.h"

#include <algorithm>
#include <chrono>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace server_approval_queue {

const char * state_name(state value) {
    switch (value) {
        case state::pending:   return "pending";
        case state::approved:  return "approved";
        case state::denied:    return "denied";
        case state::expired:   return "expired";
        case state::cancelled: return "cancelled";
    }
    return "pending";
}

bool state_from_name(const std::string & text, state & out) {
    if (text == "pending")   { out = state::pending;   return true; }
    if (text == "approved")  { out = state::approved;  return true; }
    if (text == "denied")    { out = state::denied;    return true; }
    if (text == "expired")   { out = state::expired;   return true; }
    if (text == "cancelled") { out = state::cancelled; return true; }
    return false;
}

bool terminal(state value) {
    return value == state::approved || value == state::denied ||
           value == state::expired || value == state::cancelled;
}

json request::to_json() const {
    return json{
        {"id", id},
        {"action", action},
        {"target", target},
        {"reason", reason},
        {"scope", scope},
        {"requested_by", requested_by},
        {"created_unix_ms", created_unix_ms},
        {"deadline_unix_ms", deadline_unix_ms},
        {"state", state_name(st)},
        {"decided_by", decided_by},
        {"decision_reason", decision_reason},
        {"decided_unix_ms", decided_unix_ms},
        {"context", context},
    };
}

bool request::from_json(const json & value, request & out, std::string & error) {
    if (!value.is_object()) { error = "approval request must be an object"; return false; }
    out = request{};
    out.id      = value.value("id", std::string());
    out.action  = value.value("action", std::string());
    out.target  = value.value("target", std::string());
    out.reason  = value.value("reason", std::string());
    out.scope   = value.value("scope", std::string());
    out.requested_by = value.value("requested_by", std::string());
    out.created_unix_ms  = value.value("created_unix_ms", int64_t(0));
    out.deadline_unix_ms = value.value("deadline_unix_ms", int64_t(0));
    out.decided_unix_ms  = value.value("decided_unix_ms", int64_t(0));
    out.decided_by       = value.value("decided_by", std::string());
    out.decision_reason  = value.value("decision_reason", std::string());
    out.context = value.contains("context") ? value.at("context") : json::object();
    const std::string st = value.value("state", std::string("pending"));
    if (!state_from_name(st, out.st)) { error = "unknown approval state: " + st; return false; }
    if (out.action.empty() || out.target.empty()) {
        error = "approval request needs an action and a target";
        return false;
    }
    return true;
}

std::string make_id(const std::string & scope, const std::string & action,
        const std::string & target, const std::string & nonce) {
    // FNV-1a over the identity: stable inside and across processes, with no
    // cryptographic claim (the id names an entry, it authorizes nothing).
    uint64_t hash = 1469598103934665603ull;
    const std::string joined = scope + "\n" + action + "\n" + target + "\n" + nonce;
    for (const unsigned char c : joined) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    static const char digits[] = "0123456789abcdef";
    std::string out = "apr-";
    for (int i = 15; i >= 0; --i) {
        out.push_back(digits[(hash >> (i * 4)) & 0xF]);
    }
    return out;
}

queue::queue(notifier notify) : notifier_(std::move(notify)) {}
queue::~queue() = default;

void queue::set_notifier(notifier notify) {
    std::lock_guard<std::mutex> lock(mutex_);
    notifier_ = std::move(notify);
}

void queue::set_limits(size_t max_entries, int64_t default_ttl_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_entries_ = std::max<size_t>(1, max_entries);
    default_ttl_ms_ = std::max<int64_t>(1000, default_ttl_ms);
}

request * queue::find_locked(const std::string & id) {
    auto it = entries_.find(id);
    return it == entries_.end() ? nullptr : &it->second;
}

const request * queue::find_locked(const std::string & id) const {
    auto it = entries_.find(id);
    return it == entries_.end() ? nullptr : &it->second;
}

std::string queue::submit(request r, int64_t now_unix_ms, std::string * error) {
    notifier notify;
    request to_notify;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (r.action.empty() || r.target.empty()) {
            if (error) *error = "approval request needs an action and a target";
            return {};
        }
        if (r.id.empty()) r.id = make_id(r.scope, r.action, r.target);
        if (const auto * existing = find_locked(r.id)) {
            if (!terminal(existing->st)) return existing->id; // idempotent, no second toast
            entries_.erase(r.id);
        }
        // Bound the map: terminal entries first, then the oldest pending one.
        if (entries_.size() >= max_entries_) {
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (terminal(it->second.st)) { entries_.erase(it); break; }
            }
        }
        if (entries_.size() >= max_entries_) {
            if (error) *error = "approval queue is full";
            return {};
        }
        r.created_unix_ms = r.created_unix_ms > 0 ? r.created_unix_ms : now_unix_ms;
        if (r.deadline_unix_ms <= 0) r.deadline_unix_ms = r.created_unix_ms + default_ttl_ms_;
        r.st = state::pending;
        to_notify = r;
        notify = notifier_;
        entries_[r.id] = r;
    }
    if (notify) {
        const bool shown = notify(to_notify);
        std::lock_guard<std::mutex> lock(mutex_);
        ++notifier_calls_;
        if (!shown) ++notifier_failures_;
    }
    return to_notify.id;
}

bool queue::decide(const std::string & id, bool approve, const std::string & actor,
        const std::string & reason, int64_t now_unix_ms) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto * entry = find_locked(id);
        if (entry == nullptr || entry->st != state::pending) return false;
        if (entry->deadline_unix_ms > 0 && now_unix_ms > entry->deadline_unix_ms) {
            entry->st = state::expired;
            entry->decision_reason = "deadline elapsed";
            return false;
        }
        entry->st = approve ? state::approved : state::denied;
        entry->decided_by = actor.empty() ? "operator" : actor;
        entry->decision_reason = reason;
        entry->decided_unix_ms = now_unix_ms;
    }
    cv_.notify_all();
    return true;
}

size_t queue::expire(int64_t now_unix_ms) {
    size_t expired = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & kv : entries_) {
            if (kv.second.st == state::pending && kv.second.deadline_unix_ms > 0 &&
                    now_unix_ms > kv.second.deadline_unix_ms) {
                kv.second.st = state::expired;
                kv.second.decision_reason = "deadline elapsed";
                ++expired;
            }
        }
    }
    if (expired > 0) cv_.notify_all();
    return expired;
}

bool queue::get(const std::string & id, request & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto * entry = find_locked(id);
    if (entry == nullptr) return false;
    out = *entry;
    return true;
}

std::vector<request> queue::pending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<request> out;
    for (const auto & kv : entries_) {
        if (kv.second.st == state::pending) out.push_back(kv.second);
    }
    return out;
}

std::vector<request> queue::all() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<request> out;
    out.reserve(entries_.size());
    for (const auto & kv : entries_) out.push_back(kv.second);
    return out;
}

state queue::poll(const std::string & id, int64_t now_unix_ms) {
    expire(now_unix_ms);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto * entry = find_locked(id);
    return entry == nullptr ? state::cancelled : entry->st;
}

state queue::wait(const std::string & id, int64_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(std::max<int64_t>(0, timeout_ms));
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        const auto * entry = find_locked(id);
        if (entry == nullptr) return state::cancelled;
        if (terminal(entry->st)) return entry->st;
        if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
            const auto * after = find_locked(id);
            return after == nullptr ? state::cancelled : after->st;
        }
    }
}

bool queue::take_approved(const std::string & action, const std::string & target,
        bool consume, request * out) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->second.st != state::approved) continue;
        if (it->second.action != action || it->second.target != target) continue;
        if (out) *out = it->second;
        if (consume) entries_.erase(it);
        return true;
    }
    return false;
}

stats queue::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    stats st;
    for (const auto & kv : entries_) {
        switch (kv.second.st) {
            case state::pending:   ++st.pending;   break;
            case state::approved:  ++st.approved;  break;
            case state::denied:    ++st.denied;    break;
            case state::expired:   ++st.expired;   break;
            case state::cancelled: ++st.cancelled; break;
        }
    }
    st.notifier_calls = notifier_calls_;
    st.notifier_failures = notifier_failures_;
    return st;
}

json queue::status_json() const {
    const auto st = status();
    json pending_list = json::array();
    for (const auto & entry : pending()) pending_list.push_back(entry.to_json());
    return json{
        {"pending", st.pending},
        {"approved", st.approved},
        {"denied", st.denied},
        {"expired", st.expired},
        {"cancelled", st.cancelled},
        {"notifier_calls", st.notifier_calls},
        {"notifier_failures", st.notifier_failures},
        {"requests", pending_list},
    };
}

void queue::reset() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        notifier_calls_ = 0;
        notifier_failures_ = 0;
    }
    cv_.notify_all();
}

#ifdef _WIN32
namespace {
constexpr UINT kToastMessage = WM_APP + 0x51;

LRESULT CALLBACK toast_window_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg == kToastMessage) return 0;
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

HWND toast_window() {
    static HWND window = nullptr;
    if (window != nullptr) return window;
    const wchar_t * class_name = L"BeeLlamaApprovalToast";
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = toast_window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = class_name;
    RegisterClassExW(&wc); // idempotent for the same class
    window = CreateWindowExW(0, class_name, L"", 0, 0, 0, 0, 0,
            HWND_MESSAGE, nullptr, wc.hInstance, nullptr);
    return window;
}
} // namespace
#endif

queue::notifier make_windows_toast_notifier() {
    return [](const request & entry) -> bool {
#ifdef _WIN32
        HWND window = toast_window();
        if (window == nullptr) return false;
        NOTIFYICONDATAW nid = {};
        nid.cbSize = sizeof(nid);
        nid.hWnd = window;
        nid.uID = 1;
        nid.uFlags = NIF_INFO | NIF_ICON;
        nid.hIcon = LoadIconW(nullptr, MAKEINTRESOURCEW(32515)); // IDI_WARNING
        nid.uTimeout = 10000;
        const std::wstring title = L"Approval required: " + std::wstring(entry.action.begin(), entry.action.end());
        const std::wstring body  = std::wstring(entry.reason.begin(), entry.reason.end()) +
                L"\nTarget: " + std::wstring(entry.target.begin(), entry.target.end());
        wcsncpy(nid.szInfoTitle, title.c_str(), ARRAYSIZE(nid.szInfoTitle) - 1);
        wcsncpy(nid.szInfo, body.c_str(), ARRAYSIZE(nid.szInfo) - 1);
        if (!Shell_NotifyIconW(NIM_ADD, &nid)) {
            nid.uFlags = NIF_INFO;
            if (!Shell_NotifyIconW(NIM_MODIFY, &nid)) return false;
        } else {
            nid.uFlags = NIF_INFO;
            Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
        // Do not leave a permanent tray icon behind; the balloon is already
        // queued by the shell.
        NOTIFYICONDATAW cleanup = {};
        cleanup.cbSize = sizeof(cleanup);
        cleanup.hWnd = window;
        cleanup.uID = 1;
        Shell_NotifyIconW(NIM_DELETE, &cleanup);
        return true;
#else
        (void) entry;
        return false;
#endif
    };
}

} // namespace server_approval_queue
