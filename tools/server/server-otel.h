#pragma once
// 1210 - OpenTelemetry span export (OTLP/HTTP JSON).
//
// Header-only on purpose: the server already links nlohmann-json and
// cpp-httplib, so no new translation unit is needed. This module owns the
// standard identifiers, the span/resource model, the OTLP JSON encoding and a
// bounded exporter queue. The transport is a seam (`post_fn`) so tests can
// validate the payload without a network and the hub can supply an httplib
// POST to `endpoint + "/v1/traces"`.
//
// Honest limits: OTLP/HTTP JSON only (no protobuf, no gRPC). The synchronous
// `exporter` is a simple seam; `async_exporter` is what the hub uses, with a
// bounded flush thread, drop counters and a bounded retry (no exponential
// backoff) for a failing collector.

#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace server_otel {

inline constexpr const char * default_endpoint = "http://localhost:4318";
inline constexpr size_t max_finished_spans = 1024;
inline constexpr const char * scope_name = "beellama.server";

// OTLP SpanKind values (opentelemetry.proto.trace.v1.Span.SpanKind).
enum span_kind : int {
    SPAN_KIND_UNSPECIFIED = 0,
    SPAN_KIND_INTERNAL    = 1,
    SPAN_KIND_SERVER      = 2,
    SPAN_KIND_CLIENT      = 3,
};

// OTLP Status.StatusCode values.
enum status_code : int {
    STATUS_UNSET = 0,
    STATUS_OK    = 1,
    STATUS_ERROR = 2,
};

inline int status_from_ok(bool ok) {
    return ok ? STATUS_OK : STATUS_ERROR;
}

inline int64_t now_unix_nano() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

// W3C trace-context identifiers: 32 lowercase hex chars for a trace id and
// 16 for a span id, random and never all zero.
class id_generator {
public:
    id_generator() : rng_(seed()) {}

    std::string trace_id() { return hex_id(16); }
    std::string span_id()  { return hex_id(8); }

private:
    static uint64_t seed() {
        std::random_device rd;
        const uint64_t a = (uint64_t(rd()) << 32) ^ uint64_t(rd());
        const uint64_t b = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
        return a ^ b;
    }

    std::string hex_id(size_t bytes) {
        static const char digits[] = "0123456789abcdef";
        std::string out;
        out.reserve(bytes * 2);
        while (out.size() < bytes * 2) {
            uint64_t value = rng_();
            for (int i = 0; i < 16 && out.size() < bytes * 2; ++i) {
                out.push_back(digits[(value >> 60) & 0xF]);
                value <<= 4;
            }
        }
        // A W3C id of all zeros is invalid.
        if (out.find_first_not_of('0') == std::string::npos) out.back() = '1';
        return out;
    }

    std::mt19937_64 rng_;
};

struct span {
    std::string trace_id;
    std::string span_id;
    std::string parent_span_id;
    std::string name;
    int kind = SPAN_KIND_INTERNAL;
    int64_t start_time_unix_nano = 0;
    int64_t end_time_unix_nano   = 0;
    int status_code = STATUS_UNSET;
    std::string status_message;
    nlohmann::json attributes = nlohmann::json::object();
};

struct resource {
    std::string service_name    = "beellama-server";
    std::string service_version = "0.4.0";
    std::string host_name;
    std::string sdk_name        = "beellama";
    std::string sdk_language    = "cpp";
    std::string sdk_version     = "0.4.0";
    // Standard OTEL_RESOURCE_ATTRIBUTES entries, already percent-decoded.
    std::vector<std::pair<std::string, std::string>> extra_attributes;
};

inline std::string env_or(const char * name, const std::string & fallback) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? std::string(value) : fallback;
}

inline std::string host_name() {
#ifdef _WIN32
    char buffer[MAX_COMPUTERNAME_LENGTH + 1] = {0};
    DWORD size = sizeof(buffer);
    if (GetComputerNameA(buffer, &size) && size > 0) {
        return std::string(buffer, size);
    }
    return "unknown-host";
#else
    char buffer[256] = {0};
    if (gethostname(buffer, sizeof(buffer) - 1) == 0) {
        return std::string(buffer);
    }
    return "unknown-host";
#endif
}

// W3C Baggage-style percent decoding used by OTEL_RESOURCE_ATTRIBUTES.
inline std::string percent_decode(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            const int hi = hex(in[i + 1]);
            const int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

// OTEL_RESOURCE_ATTRIBUTES is the standard "k=v,k2=v2" list; values are
// percent-encoded, an empty key or a pair without '=' is ignored.
inline std::vector<std::pair<std::string, std::string>> parse_resource_attributes(const std::string & raw) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string entry = raw.substr(start,
                comma == std::string::npos ? std::string::npos : comma - start);
        const size_t eq = entry.find('=');
        if (eq != std::string::npos) {
            const std::string key = percent_decode(entry.substr(0, eq));
            const std::string value = percent_decode(entry.substr(eq + 1));
            if (!key.empty()) out.emplace_back(key, value);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// Resource from the standard environment variables. OTEL_SERVICE_NAME wins
// over the default service name and over OTEL_RESOURCE_ATTRIBUTES'
// service.name (the spec's precedence); the endpoint is read by the exporter.
inline resource resource_from_env(const std::string & fallback_service = "beellama-server") {
    resource res;
    res.service_name = env_or("OTEL_SERVICE_NAME", fallback_service);
    res.host_name    = host_name();
    res.extra_attributes = parse_resource_attributes(env_or("OTEL_RESOURCE_ATTRIBUTES", std::string()));
    return res;
}

// AnyValue JSON encoding: int64 is a decimal string per the OTLP JSON spec.
inline nlohmann::json any_value(const nlohmann::json & value) {
    using nlohmann::json;
    if (value.is_string())  return json{{"stringValue", value.get<std::string>()}};
    if (value.is_boolean()) return json{{"boolValue", value.get<bool>()}};
    if (value.is_number_unsigned()) return json{{"intValue", std::to_string(value.get<uint64_t>())}};
    if (value.is_number_integer())  return json{{"intValue", std::to_string(value.get<int64_t>())}};
    if (value.is_number_float())    return json{{"doubleValue", value.get<double>()}};
    if (value.is_array()) {
        json values = json::array();
        for (const auto & item : value) values.push_back(any_value(item));
        return json{{"arrayValue", json{{"values", std::move(values)}}}};
    }
    if (value.is_object()) return json{{"stringValue", value.dump()}};
    return json{{"stringValue", "null"}};
}

inline nlohmann::json otlp_attributes(const nlohmann::json & attributes) {
    nlohmann::json out = nlohmann::json::array();
    if (!attributes.is_object()) return out;
    for (auto it = attributes.begin(); it != attributes.end(); ++it) {
        out.push_back({{"key", it.key()}, {"value", any_value(it.value())}});
    }
    return out;
}

inline nlohmann::json to_otlp_json(const std::vector<span> & spans, const resource & res) {
    using nlohmann::json;
    json resource_attributes = json::array();
    auto add_resource = [&resource_attributes](const char * key, const std::string & value) {
        resource_attributes.push_back({{"key", key}, {"value", {{"stringValue", value}}}});
    };
    add_resource("service.name", res.service_name);
    add_resource("service.version", res.service_version);
    add_resource("host.name", res.host_name);
    add_resource("telemetry.sdk.name", res.sdk_name);
    add_resource("telemetry.sdk.language", res.sdk_language);
    add_resource("telemetry.sdk.version", res.sdk_version);
    // Standard OTEL_RESOURCE_ATTRIBUTES entries never override the
    // well-known keys above.
    for (const auto & extra : res.extra_attributes) {
        bool shadowed = false;
        for (const auto & attribute : resource_attributes) {
            if (attribute.at("key") == extra.first) { shadowed = true; break; }
        }
        if (!shadowed) add_resource(extra.first.c_str(), extra.second);
    }

    json otlp_spans = json::array();
    for (const auto & s : spans) {
        json out = {
            {"traceId", s.trace_id},
            {"spanId",  s.span_id},
            {"name",    s.name},
            {"kind",    s.kind},
            {"startTimeUnixNano", std::to_string(s.start_time_unix_nano)},
            {"endTimeUnixNano",   std::to_string(s.end_time_unix_nano)},
            {"attributes", otlp_attributes(s.attributes)},
            {"status", {{"code", s.status_code}, {"message", s.status_message}}},
        };
        if (!s.parent_span_id.empty()) out["parentSpanId"] = s.parent_span_id;
        otlp_spans.push_back(std::move(out));
    }

    return json{{"resourceSpans", json::array({json{
        {"resource", {{"attributes", resource_attributes}}},
        {"scopeSpans", json::array({json{
            {"scope", {{"name", scope_name}, {"version", res.service_version}}},
            {"spans", std::move(otlp_spans)},
        }})},
    }})}};
}

// Bounded finished-span queue plus counters. Not thread-safe by itself; the
// hub guards one instance with its recursive state mutex.
struct exporter {
    bool enabled = false;
    std::string endpoint = default_endpoint;
    std::deque<span> queue;
    uint64_t exported = 0;
    uint64_t dropped  = 0;
    std::string last_error;

    void configure(bool enable, const std::string & new_endpoint = std::string()) {
        enabled = enable;
        if (!new_endpoint.empty()) endpoint = new_endpoint;
    }

    // false when disabled or full; the span is counted as dropped either way.
    bool enqueue(const span & s) {
        if (!enabled || queue.size() >= max_finished_spans) {
            ++dropped;
            return false;
        }
        queue.push_back(s);
        return true;
    }

    // The transport seam: post_fn(payload, error) returns true on a 2xx.
    // On success the queue is cleared and counted as exported; on failure the
    // spans stay queued (bounded by max_finished_spans) and last_error is set.
    bool flush(const std::function<bool(const std::string &, std::string &)> & post_fn,
               const resource & res) {
        if (queue.empty()) return true;
        if (!post_fn) {
            last_error = "no transport";
            return false;
        }
        const std::vector<span> batch(queue.begin(), queue.end());
        const std::string payload = to_otlp_json(batch, res).dump();
        std::string error;
        if (!post_fn(payload, error)) {
            last_error = error.empty() ? "post failed" : error;
            return false;
        }
        exported += queue.size();
        queue.clear();
        last_error.clear();
        return true;
    }

    nlohmann::json status() const {
        return nlohmann::json{
            {"enabled", enabled},
            {"endpoint", endpoint},
            {"queued", queue.size()},
            {"exported", exported},
            {"dropped", dropped},
            {"last_error", last_error},
        };
    }
};

// Bounded asynchronous exporter. A background thread drains the queue and
// posts outside the recording lock, so a slow or failing collector never
// blocks recording a span: enqueue() only takes the queue mutex for a push.
// The queue is bounded; overflow increments `dropped`. A failed post keeps
// the batch for a bounded retry and increments `failed_batches`; it never
// grows the queue past its bound.
class async_exporter {
public:
    // Transport seam: endpoint, payload, error -> true on a 2xx.
    using post_fn = std::function<bool(const std::string & endpoint,
                                       const std::string & payload,
                                       std::string & error)>;

    async_exporter() = default;
    ~async_exporter() { stop(); }
    async_exporter(const async_exporter &) = delete;
    async_exporter & operator=(const async_exporter &) = delete;

    // Starts the worker (idempotent). `interval_ms` bounds the retry/wakeup
    // cadence, never the recording path.
    void configure(bool enabled, const std::string & endpoint, post_fn post,
            resource res, int64_t interval_ms = 200) {
        std::lock_guard<std::mutex> lock(mutex_);
        enabled_    = enabled;
        endpoint_   = endpoint;
        post_       = std::move(post);
        resource_   = std::move(res);
        interval_ms_ = std::max<int64_t>(10, interval_ms);
        if (!thread_.joinable()) {
            stop_.store(false);
            thread_ = std::thread([this]() { worker_loop(); });
        }
        cv_.notify_all();
    }

    void set_enabled(bool value) {
        std::lock_guard<std::mutex> lock(mutex_);
        enabled_ = value;
    }
    bool enabled() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return enabled_;
    }
    void set_endpoint(const std::string & value) {
        std::lock_guard<std::mutex> lock(mutex_);
        endpoint_ = value;
    }
    std::string endpoint() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return endpoint_;
    }

    // Never blocks on the transport: push under the queue lock only.
    bool enqueue(const span & s) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_ || queue_.size() >= max_finished_spans) {
            ++dropped_;
            return false;
        }
        queue_.push_back(s);
        cv_.notify_all();
        return true;
    }

    void request_flush() {
        std::lock_guard<std::mutex> lock(mutex_);
        flush_requested_ = true;
        cv_.notify_all();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!thread_.joinable()) return;
            stop_.store(true);
        }
        cv_.notify_all();
        thread_.join();
    }

    nlohmann::json status() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return nlohmann::json{
            {"enabled", enabled_},
            {"endpoint", endpoint_},
            {"queued", queue_.size()},
            {"exported", exported_},
            {"dropped", dropped_},
            {"failed_batches", failed_batches_},
            {"last_error", last_error_},
            {"worker_running", thread_.joinable()},
        };
    }

private:
    void worker_loop() {
        while (!stop_.load()) {
            std::vector<span> batch;
            std::string endpoint;
            post_fn post;
            resource res;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(interval_ms_), [this]() {
                    return stop_.load() || flush_requested_ || !queue_.empty();
                });
                if (stop_.load()) break;
                if (queue_.empty()) {
                    flush_requested_ = false;
                    continue;
                }
                batch.assign(std::make_move_iterator(queue_.begin()),
                             std::make_move_iterator(queue_.end()));
                queue_.clear();
                flush_requested_ = false;
                endpoint = endpoint_;
                post = post_;
                res = resource_;
            }
            if (!post) {
                // No transport: the batch is dropped, never silently exported.
                std::lock_guard<std::mutex> lock(mutex_);
                dropped_ += batch.size();
                last_error_ = "no transport";
                continue;
            }
            const std::string payload = to_otlp_json(batch, res).dump();
            std::string error;
            const bool ok = post(endpoint, payload, error);
            std::unique_lock<std::mutex> lock(mutex_);
            if (ok) {
                exported_ += batch.size();
                last_error_.clear();
            } else {
                ++failed_batches_;
                last_error_ = error.empty() ? "post failed" : error;
                // Keep the batch for a retry only while it fits; a failing
                // collector must never grow memory past the queue bound.
                const size_t room = max_finished_spans - queue_.size();
                const size_t keep = std::min(room, batch.size());
                queue_.insert(queue_.begin(), batch.begin(), batch.begin() + keep);
                dropped_ += batch.size() - keep;
                cv_.wait_for(lock, std::chrono::milliseconds(interval_ms_), [this]() {
                    return stop_.load();
                });
            }
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<span> queue_;
    post_fn post_;
    resource resource_;
    std::string endpoint_ = default_endpoint;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    bool enabled_ = false;
    bool flush_requested_ = false;
    int64_t interval_ms_ = 200;
    uint64_t exported_ = 0;
    uint64_t dropped_ = 0;
    uint64_t failed_batches_ = 0;
    std::string last_error_;
};

} // namespace server_otel
