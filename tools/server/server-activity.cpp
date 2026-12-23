#include "server-activity.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace server_activity {
namespace {

std::string strip_query(std::string_view raw_path) {
    const auto q = raw_path.find('?');
    if (q == std::string_view::npos) return std::string(raw_path);
    return std::string(raw_path.substr(0, q));
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    static constexpr char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[(c >> 4) & 0x0f];
                    out += hex[c & 0x0f];
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string trim(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

} // namespace

int64_t bus::now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

bus::bus() : started_ms_(now_ms()) {}

bool bus::is_static_path(std::string_view raw_path) {
    const std::string p = strip_query(raw_path);
    if (p.empty() || p == "/" || p == "/index.html") return true;
    if (p.rfind("/assets/", 0) == 0 || p.rfind("/_app/", 0) == 0 || p.rfind("/favicon", 0) == 0) return true;
    if (ends_with_ci(p, ".js") || ends_with_ci(p, ".mjs") || ends_with_ci(p, ".css") ||
        ends_with_ci(p, ".png") || ends_with_ci(p, ".svg") || ends_with_ci(p, ".ico") ||
        ends_with_ci(p, ".woff2") || ends_with_ci(p, ".webmanifest")) {
        return true;
    }
    return false;
}

bool bus::is_api_path(std::string_view raw_path) {
    const std::string p = strip_query(raw_path);
    if (p == "/v1/health" || p == "/health") return false;
    return p == "/v1" || p.rfind("/v1/", 0) == 0 ||
           p == "/tools" || p.rfind("/tools/", 0) == 0 ||
           p == "/props" || p.rfind("/props/", 0) == 0;
}

bool bus::has_hud_marker(const std::map<std::string, std::string> & headers) {
    for (const auto & kv : headers) {
        if (iequals(kv.first, "x-argus-hud")) {
            return trim(kv.second) == "1";
        }
    }
    return false;
}

bool bus::is_counted(std::string_view raw_path, int status, bool has_hud_header) {
    if (has_hud_header) return false;
    if (status < 0 || status >= 400) return false;
    if (is_static_path(raw_path)) return false;
    return is_api_path(raw_path);
}

bool bus::record_request(std::string_view path, int status, const std::map<std::string, std::string> & headers) {
    return record_request_flag(path, status, has_hud_marker(headers));
}

bool bus::record_request_flag(std::string_view path, int status, bool has_hud_header) {
    if (!is_counted(path, status, has_hud_header)) return false;

    const int64_t ts = now_ms();
    const uint64_t total = requests_total_.fetch_add(1, std::memory_order_relaxed) + 1;
    last_request_ms_.store(ts, std::memory_order_relaxed);
    const bool was_active = active_.exchange(true, std::memory_order_relaxed);

    // Hot path lock-free when no SSE client is connected.
    if (subscriber_count_.load(std::memory_order_relaxed) == 0) {
        return true;
    }

    // Always emit immediately on the first (inactive -> active) transition;
    // coalesce subsequent bursts to at most 1 activity event per COALESCE_MS.
    int64_t prev_emit = last_emit_ms_.load(std::memory_order_relaxed);
    if (was_active && (ts - prev_emit) < COALESCE_MS) {
        return true;
    }
    last_emit_ms_.store(ts, std::memory_order_relaxed);

    std::ostringstream oss;
    oss << "{\"requests_total\":" << total
        << ",\"last_request_ms\":" << ts << "}";
    broadcast({"activity", oss.str()}, true);
    return true;
}

void bus::publish_mission_event(const std::string & mission_id, const std::string & state, int64_t active_missions) {
    if (subscriber_count_.load(std::memory_order_relaxed) == 0) return;
    std::ostringstream oss;
    oss << "{\"mission_id\":\"" << json_escape(mission_id)
        << "\",\"state\":\"" << json_escape(state)
        << "\",\"active\":" << active_missions << "}";
    broadcast({"mission", oss.str()}, false);
}

void bus::publish_dod_event(int64_t open_count, int64_t total_count) {
    if (subscriber_count_.load(std::memory_order_relaxed) == 0) return;
    std::ostringstream oss;
    oss << "{\"open\":" << open_count
        << ",\"count\":" << total_count << "}";
    broadcast({"dod", oss.str()}, false);
}

std::string bus::snapshot_json(int64_t active_missions, int64_t dod_open) const {
    std::ostringstream oss;
    oss << "{\"ok\":true"
        << ",\"active\":" << (active_.load(std::memory_order_relaxed) ? "true" : "false")
        << ",\"requests_total\":" << requests_total_.load(std::memory_order_relaxed)
        << ",\"last_request_ms\":" << last_request_ms_.load(std::memory_order_relaxed)
        << ",\"started_ms\":" << started_ms_
        << ",\"active_missions\":" << active_missions
        << ",\"dod_open\":" << dod_open
        << "}";
    return oss.str();
}

bus::subscriber::subscriber(bus & owner, uint64_t id) : owner_(owner), id_(id) {}

bus::subscriber::~subscriber() {
    owner_.unsubscribe(id_);
}

void bus::subscriber::push_locked(const event & ev) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) return;
    if (ev.type == "activity") {
        // Coalesce pending activity events in place.
        for (auto it = queue_.rbegin(); it != queue_.rend(); ++it) {
            if (it->type == "activity") {
                it->data = ev.data;
                cv_.notify_one();
                return;
            }
        }
    }
    while (queue_.size() >= MAX_QUEUE) {
        queue_.pop_front();
    }
    queue_.push_back(ev);
    cv_.notify_one();
}

void bus::subscriber::wake() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    cv_.notify_all();
}

bool bus::subscriber::wait_next(std::vector<event> & out, int timeout_ms, const std::function<bool()> & should_stop) {
    out.clear();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(10, timeout_ms));
    std::unique_lock<std::mutex> lk(mu_);
    while (queue_.empty() && !closed_) {
        if (owner_.stopping_.load(std::memory_order_relaxed)) return false;
        if (should_stop && should_stop()) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return true; // heartbeat tick
        }
        const auto wait_slice = std::min(std::chrono::milliseconds(250),
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
        cv_.wait_for(lk, wait_slice);
    }
    if (closed_ || owner_.stopping_.load(std::memory_order_relaxed)) return false;
    while (!queue_.empty()) {
        out.push_back(std::move(queue_.front()));
        queue_.pop_front();
    }
    return true;
}

std::shared_ptr<bus::subscriber> bus::subscribe() {
    std::lock_guard<std::mutex> lk(subs_mu_);
    if (stopping_.load(std::memory_order_relaxed)) return nullptr;
    // Prune expired weak pointers first.
    subs_.erase(std::remove_if(subs_.begin(), subs_.end(),
            [](const std::weak_ptr<subscriber> & w) { return w.expired(); }), subs_.end());
    if (subs_.size() >= MAX_SSE_CLIENTS) {
        return nullptr;
    }
    auto sub = std::make_shared<subscriber>(*this, next_sub_id_.fetch_add(1, std::memory_order_relaxed));
    subs_.push_back(sub);
    subscriber_count_.store(subs_.size(), std::memory_order_relaxed);
    return sub;
}

void bus::unsubscribe(uint64_t id) {
    std::lock_guard<std::mutex> lk(subs_mu_);
    subs_.erase(std::remove_if(subs_.begin(), subs_.end(),
            [id](const std::weak_ptr<subscriber> & w) {
                auto p = w.lock();
                return !p || p->id_ == id;
            }), subs_.end());
    subscriber_count_.store(subs_.size(), std::memory_order_relaxed);
}

void bus::broadcast(const event & ev, bool /*coalesce_activity*/) {
    std::vector<std::shared_ptr<subscriber>> targets;
    {
        std::lock_guard<std::mutex> lk(subs_mu_);
        targets.reserve(subs_.size());
        for (const auto & w : subs_) {
            if (auto p = w.lock()) targets.push_back(std::move(p));
        }
    }
    for (const auto & sub : targets) {
        sub->push_locked(ev);
    }
}

void bus::shutdown() {
    stopping_.store(true, std::memory_order_relaxed);
    std::vector<std::shared_ptr<subscriber>> targets;
    {
        std::lock_guard<std::mutex> lk(subs_mu_);
        for (const auto & w : subs_) {
            if (auto p = w.lock()) targets.push_back(std::move(p));
        }
    }
    for (const auto & sub : targets) {
        sub->wake();
    }
}

void bus::reset_for_test() {
    stopping_.store(false, std::memory_order_relaxed);
    requests_total_.store(0, std::memory_order_relaxed);
    last_request_ms_.store(0, std::memory_order_relaxed);
    last_emit_ms_.store(0, std::memory_order_relaxed);
    active_.store(false, std::memory_order_relaxed);
    started_ms_ = now_ms();
    std::lock_guard<std::mutex> lk(subs_mu_);
    for (const auto & w : subs_) {
        if (auto p = w.lock()) p->wake();
    }
    subs_.clear();
    subscriber_count_.store(0, std::memory_order_relaxed);
}

bus & instance() {
    static bus g_bus;
    return g_bus;
}

} // namespace server_activity
