#include "server-otel.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

using nlohmann::json;
using namespace server_otel;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool is_lower_hex(const std::string & value, size_t length) {
    if (value.size() != length) return false;
    for (const char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return value.find_first_not_of('0') != std::string::npos;
}

static const json & find_attribute(const json & attributes, const std::string & key) {
    for (const auto & attribute : attributes) {
        if (attribute.at("key") == key) return attribute.at("value");
    }
    throw std::runtime_error("missing attribute " + key);
}

int main() {
    try {
        // W3C identifiers: length, alphabet, non-zero and unique.
        id_generator ids;
        std::set<std::string> trace_ids;
        std::set<std::string> span_ids;
        for (int i = 0; i < 100; ++i) {
            const std::string trace = ids.trace_id();
            const std::string span  = ids.span_id();
            CHECK(is_lower_hex(trace, 32));
            CHECK(is_lower_hex(span, 16));
            CHECK(trace_ids.insert(trace).second);
            CHECK(span_ids.insert(span).second);
        }

        // Timestamps come from the system clock and are ordered.
        const int64_t start = now_unix_nano();
        const int64_t end   = now_unix_nano();
        CHECK(start > 0);
        CHECK(start <= end);

        // Span model: parent linkage and status mapping.
        span root;
        root.trace_id = ids.trace_id();
        root.span_id  = ids.span_id();
        root.name     = "runtime.test";
        root.kind     = SPAN_KIND_SERVER;
        root.start_time_unix_nano = 1000;
        root.end_time_unix_nano   = 2000;
        root.status_code = status_from_ok(true);
        CHECK(root.status_code == STATUS_OK);
        CHECK(status_from_ok(false) == STATUS_ERROR);
        CHECK(root.parent_span_id.empty());

        span child = root;
        child.span_id = ids.span_id();
        child.parent_span_id = root.span_id;
        child.name = "tool.test";
        child.kind = SPAN_KIND_CLIENT;
        child.status_code = status_from_ok(false);
        child.status_message = "boom";
        CHECK(child.trace_id == root.trace_id);
        CHECK(child.parent_span_id == root.span_id);
        CHECK(child.start_time_unix_nano <= child.end_time_unix_nano);

        // Typed AnyValue conversion.
        CHECK((any_value("hello") == json{{"stringValue", "hello"}}));
        CHECK((any_value(42) == json{{"intValue", "42"}}));
        CHECK((any_value(int64_t(-7)) == json{{"intValue", "-7"}}));
        CHECK((any_value(1.5) == json{{"doubleValue", 1.5}}));
        CHECK((any_value(true) == json{{"boolValue", true}}));
        const json array_value = any_value(json::array({1, "x", false}));
        CHECK(array_value.contains("arrayValue"));
        CHECK(array_value["arrayValue"]["values"].size() == 3);
        CHECK((array_value["arrayValue"]["values"][0] == json{{"intValue", "1"}}));
        CHECK((array_value["arrayValue"]["values"][1] == json{{"stringValue", "x"}}));
        CHECK((array_value["arrayValue"]["values"][2] == json{{"boolValue", false}}));
        const json object_value = any_value(json{{"a", 1}});
        CHECK(object_value.contains("stringValue"));
        CHECK((json::parse(object_value["stringValue"].get<std::string>()) == json{{"a", 1}}));

        root.attributes = {
            {"runtime.conversation_id", "conv-1"},
            {"runtime.tokens", 12},
            {"runtime.ratio", 0.5},
            {"runtime.ok", true},
            {"runtime.list", json::array({"a", 2})},
            {"runtime.object", json{{"nested", true}}},
        };
        const json attributes = otlp_attributes(root.attributes);
        CHECK(attributes.is_array());
        CHECK(attributes.size() == 6);
        CHECK((find_attribute(attributes, "runtime.conversation_id") == json{{"stringValue", "conv-1"}}));
        CHECK((find_attribute(attributes, "runtime.tokens") == json{{"intValue", "12"}}));
        CHECK((find_attribute(attributes, "runtime.ratio") == json{{"doubleValue", 0.5}}));
        CHECK((find_attribute(attributes, "runtime.ok") == json{{"boolValue", true}}));
        CHECK(find_attribute(attributes, "runtime.list")["arrayValue"]["values"].size() == 2);
        CHECK(find_attribute(attributes, "runtime.object")["stringValue"].get<std::string>().find("nested") != std::string::npos);

        // OTLP envelope, field by field.
        resource res;
        res.service_name    = "test-server";
        res.service_version = "1.2.3";
        res.host_name       = "test-host";
        const json otlp = to_otlp_json({root, child}, res);
        CHECK(otlp.contains("resourceSpans"));
        CHECK(otlp["resourceSpans"].is_array());
        CHECK(otlp["resourceSpans"].size() == 1);
        const json & resource_span = otlp["resourceSpans"][0];
        CHECK(resource_span.contains("resource"));
        const json & resource_attributes = resource_span["resource"]["attributes"];
        CHECK(resource_attributes.is_array());
        CHECK((find_attribute(resource_attributes, "service.name") == json{{"stringValue", "test-server"}}));
        CHECK((find_attribute(resource_attributes, "service.version") == json{{"stringValue", "1.2.3"}}));
        CHECK((find_attribute(resource_attributes, "host.name") == json{{"stringValue", "test-host"}}));
        CHECK((find_attribute(resource_attributes, "telemetry.sdk.name") == json{{"stringValue", "beellama"}}));
        CHECK((find_attribute(resource_attributes, "telemetry.sdk.language") == json{{"stringValue", "cpp"}}));
        CHECK(find_attribute(resource_attributes, "telemetry.sdk.version").contains("stringValue"));
        CHECK(resource_span.contains("scopeSpans"));
        const json & scope_span = resource_span["scopeSpans"][0];
        CHECK(scope_span["scope"]["name"] == "beellama.server");
        CHECK(scope_span["scope"]["version"] == "1.2.3");
        CHECK(scope_span["spans"].size() == 2);
        const json & otlp_root = scope_span["spans"][0];
        CHECK(otlp_root["traceId"] == root.trace_id);
        CHECK(otlp_root["spanId"] == root.span_id);
        CHECK(!otlp_root.contains("parentSpanId")); // omitted, never an empty string
        CHECK(otlp_root["name"] == "runtime.test");
        CHECK(otlp_root["kind"] == SPAN_KIND_SERVER);
        CHECK(otlp_root["startTimeUnixNano"] == "1000"); // int64 as a decimal string
        CHECK(otlp_root["endTimeUnixNano"] == "2000");
        CHECK(otlp_root["status"]["code"] == STATUS_OK);
        CHECK(otlp_root["attributes"].is_array());
        const json & otlp_child = scope_span["spans"][1];
        CHECK(otlp_child["parentSpanId"] == root.span_id);
        CHECK(otlp_child["status"]["code"] == STATUS_ERROR);
        CHECK(otlp_child["status"]["message"] == "boom");

        // Standard OTEL_RESOURCE_ATTRIBUTES: percent-decoded k=v pairs, junk
        // ignored, and a well-known key is never overridden by the env list.
        {
            const auto parsed = parse_resource_attributes(
                    "deployment.environment=staging,service.namespace=acme%20corp,bad,=x,empty=");
            CHECK(parsed.size() == 3);
            CHECK(parsed[0].first == "deployment.environment" && parsed[0].second == "staging");
            CHECK(parsed[1].first == "service.namespace" && parsed[1].second == "acme corp");
            CHECK(parsed[2].first == "empty" && parsed[2].second.empty());
            CHECK(percent_decode("a%2Cb%3Dc") == "a,b=c");
            CHECK(percent_decode("100%") == "100%"); // trailing % is literal
            CHECK(parse_resource_attributes("").empty());
            resource with_extra = res;
            with_extra.extra_attributes = parsed;
            with_extra.extra_attributes.emplace_back("service.name", "hijacked");
            const json extra_otlp = to_otlp_json({root}, with_extra);
            const json & extra_attrs = extra_otlp["resourceSpans"][0]["resource"]["attributes"];
            CHECK((find_attribute(extra_attrs, "deployment.environment") == json{{"stringValue", "staging"}}));
            CHECK((find_attribute(extra_attrs, "service.name") == json{{"stringValue", "test-server"}}));
        }

        // Exporter: disabled is a no-op with a drop counter.
        exporter exp;
        CHECK(exp.endpoint == "http://localhost:4318");
        CHECK(!exp.enqueue(root));
        CHECK(exp.queue.empty());
        CHECK(exp.dropped == 1);
        CHECK(!exp.status()["enabled"].get<bool>());

        // Enabled: bounded queue drops past the cap.
        exp.configure(true, "http://collector:4318");
        CHECK(exp.status()["endpoint"] == "http://collector:4318");
        for (size_t i = 0; i < max_finished_spans; ++i) {
            CHECK(exp.enqueue(root));
        }
        CHECK(exp.queue.size() == max_finished_spans);
        CHECK(!exp.enqueue(root));
        CHECK(exp.queue.size() == max_finished_spans);
        CHECK(exp.dropped == 2);

        // Flush through the seam: payload is the OTLP envelope, queue clears.
        std::string captured;
        bool delivered = false;
        const bool flushed = exp.flush([&](const std::string & payload, std::string & error) {
            captured = payload;
            error.clear();
            delivered = true;
            return true;
        }, res);
        CHECK(flushed);
        CHECK(delivered);
        CHECK(exp.queue.empty());
        CHECK(exp.exported == max_finished_spans);
        CHECK(exp.last_error.empty());
        const json payload = json::parse(captured);
        CHECK(payload["resourceSpans"][0]["scopeSpans"][0]["spans"].size() == max_finished_spans);

        // Failure keeps the spans and records the error; a later success drains them.
        CHECK(exp.enqueue(child));
        CHECK(!exp.flush([](const std::string &, std::string & error) {
            error = "connection refused";
            return false;
        }, res));
        CHECK(exp.queue.size() == 1);
        CHECK(exp.last_error == "connection refused");
        CHECK(exp.exported == max_finished_spans);
        CHECK(exp.flush([&](const std::string & payload, std::string & error) {
            captured = payload;
            error.clear();
            return true;
        }, res));
        CHECK(exp.queue.empty());
        CHECK(exp.exported == max_finished_spans + 1);
        CHECK(exp.last_error.empty());

        // Status counters mirror the exporter state.
        const json status = exp.status();
        CHECK(status["enabled"] == true);
        CHECK(status["queued"] == 0);
        CHECK(status["exported"] == max_finished_spans + 1);
        CHECK(status["dropped"] == 2);

        // Async exporter: recording never waits for a slow collector.
        {
            async_exporter async;
            std::atomic<int> posted{0};
            async.configure(true, "http://collector:4318",
                [&posted](const std::string & endpoint, const std::string & payload, std::string &) {
                    if (endpoint != "http://collector:4318" || payload.empty()) return false;
                    ++posted;
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    return true;
                }, res, 20);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) CHECK(async.enqueue(root));
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start).count();
            // A synchronous post would take >= 5 s for 50 spans.
            CHECK(elapsed_ms < 50);
            for (int i = 0; i < 1000 && async.status().at("exported").get<uint64_t>() < 50; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            const json async_status = async.status();
            CHECK(async_status.at("exported").get<uint64_t>() == 50);
            CHECK(async_status.at("dropped").get<uint64_t>() == 0);
            CHECK(async_status.at("failed_batches").get<uint64_t>() == 0);
            CHECK(async_status.at("worker_running").get<bool>());
        }

        // A blocked collector: the queue stays bounded, overflow is counted
        // as dropped, and recording returns immediately.
        {
            async_exporter async;
            std::mutex gate_mutex;
            std::condition_variable gate_cv;
            bool release = false;
            std::atomic<bool> in_post{false};
            async.configure(true, "http://collector:4318",
                [&](const std::string &, const std::string &, std::string &) {
                    in_post.store(true);
                    std::unique_lock<std::mutex> lock(gate_mutex);
                    gate_cv.wait(lock, [&]() { return release; });
                    return true;
                }, res, 20);
            // A watchdog releases the collector so a regression fails the
            // checks below instead of hanging the test.
            std::thread watchdog([&]() {
                std::this_thread::sleep_for(std::chrono::seconds(5));
                { std::lock_guard<std::mutex> lock(gate_mutex); release = true; }
                gate_cv.notify_all();
            });
            CHECK(async.enqueue(root));
            for (int i = 0; i < 1000 && !in_post.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(in_post.load());
            for (size_t i = 0; i < max_finished_spans + 3; ++i) CHECK(!async.enqueue(root) == (i >= max_finished_spans));
            const json blocked_status = async.status();
            CHECK(blocked_status.at("queued").get<size_t>() == max_finished_spans);
            CHECK(blocked_status.at("dropped").get<uint64_t>() == 3);
            { std::lock_guard<std::mutex> lock(gate_mutex); release = true; }
            gate_cv.notify_all();
            watchdog.join();
        }

        // A failing collector: the batch is retried within the bound and the
        // failure is visible, never a hang or unbounded growth.
        {
            async_exporter async;
            std::atomic<int> attempts{0};
            async.configure(true, "http://collector:4318",
                [&attempts](const std::string &, const std::string &, std::string & error) {
                    ++attempts;
                    error = "connection refused";
                    return false;
                }, res, 10);
            for (int i = 0; i < 5; ++i) CHECK(async.enqueue(root));
            for (int i = 0; i < 1000 && async.status().at("failed_batches").get<uint64_t>() == 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            const json failing_status = async.status();
            CHECK(failing_status.at("failed_batches").get<uint64_t>() >= 1);
            CHECK(failing_status.at("last_error") == "connection refused");
            CHECK(failing_status.at("exported").get<uint64_t>() == 0);
            CHECK(failing_status.at("dropped").get<uint64_t>() == 0); // retried, not dropped
            // The batch may be queued or in flight on the retry, but nothing
            // was lost: queued + in flight never exceeds the original 5.
            CHECK(failing_status.at("queued").get<size_t>() <= 5);
            CHECK(attempts.load() >= 1);
        }

        std::cout << "PASS otel_export checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL otel_export checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
