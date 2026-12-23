// Model-free unit tests for server_activity::bus (activity counter + SSE event bus).
#include "server-activity.h"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

int main() {
    auto & b = server_activity::instance();
    b.reset_for_test();

    // 1. Initial inactive state and snapshot shape.
    check(!b.active(), "initially inactive");
    check(b.requests_total() == 0, "initially zero requests");
    const std::string init_json = b.snapshot_json(1, 2);
    check(init_json.find("\"ok\":true") != std::string::npos, "snapshot ok");
    check(init_json.find("\"active\":false") != std::string::npos, "snapshot active false");
    check(init_json.find("\"requests_total\":0") != std::string::npos, "snapshot requests_total 0");
    check(init_json.find("\"active_missions\":1") != std::string::npos, "snapshot active_missions 1");
    check(init_json.find("\"dod_open\":2") != std::string::npos, "snapshot dod_open 2");
    check(init_json.find("\"started_ms\":") != std::string::npos, "snapshot started_ms present");

    // 2. Exclusions: static assets, HUD header, 4xx/5xx, /health.
    check(!b.record_request("/", 200, {}), "root static excluded");
    check(!b.record_request("/assets/app.js", 200, {}), "assets js excluded");
    check(!b.record_request("/_app/immutable/entry/app.js", 200, {}), "_app js excluded");
    check(!b.record_request("/styles.css", 200, {}), "css excluded");
    check(!b.record_request("/favicon.ico", 200, {}), "favicon excluded");
    check(!b.record_request("/health", 200, {}), "health excluded");
    check(!b.record_request("/v1/health", 200, {}), "v1 health excluded");
    check(!b.record_request("/v1/chat/completions", 400, {}), "400 excluded");
    check(!b.record_request("/v1/chat/completions", 500, {}), "500 excluded");
    check(!b.record_request("/v1/runtime", 200, {{"X-Argus-Hud", "1"}}), "HUD header excluded");
    check(!b.record_request("/v1/runtime?op=activity", 200, {{"x-argus-hud", " 1 "}}), "HUD header lowercase/trimmed excluded");
    check(!b.active() && b.requests_total() == 0, "still inactive after excluded requests");

    // 3. First counted API request latches active=true and pushes SSE event immediately.
    auto sub1 = b.subscribe();
    check(sub1 != nullptr, "first subscriber accepted");
    check(b.record_request("/v1/chat/completions", 200, {}), "counted v1 request");
    check(b.active(), "active latched true");
    check(b.requests_total() == 1, "requests_total == 1");
    check(b.last_request_ms() > 0, "last_request_ms set");

    std::vector<server_activity::event> events;
    auto never_stop = []() { return false; };
    check(sub1->wait_next(events, 500, never_stop), "wait_next returned true");
    check(events.size() == 1 && events[0].type == "activity", "got activity event");
    check(events[0].data.find("\"requests_total\":1") != std::string::npos, "event payload requests_total 1");

    // 4. Additional API paths counted; burst coalescing (250 ms).
    check(b.record_request("/tools/execute", 200, {}), "counted /tools request");
    check(b.record_request("/props?autoload=false", 200, {}), "counted /props request");
    check(b.requests_total() == 3, "requests_total == 3");

    // 5. Heartbeat timeout returns true with empty events vector.
    events.clear();
    const auto t0 = std::chrono::steady_clock::now();
    check(sub1->wait_next(events, 80, never_stop), "heartbeat wait_next returned true");
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
    check(events.empty(), "heartbeat has empty events");
    check(elapsed_ms >= 50, "heartbeat actually waited");

    // 6. P2 mission and DoD events delivered.
    b.publish_mission_event("m-42", "running", 1);
    b.publish_dod_event(2, 5);
    check(sub1->wait_next(events, 500, never_stop), "wait_next for P2 events");
    check(events.size() == 2 && events[0].type == "mission" && events[1].type == "dod", "got mission and dod events");

    // 7. Max 8 concurrent SSE clients; 9th rejected (nullptr -> HTTP 503).
    std::vector<std::shared_ptr<server_activity::bus::subscriber>> subs;
    subs.push_back(sub1);
    for (size_t i = 1; i < server_activity::bus::MAX_SSE_CLIENTS; ++i) {
        auto s = b.subscribe();
        check(s != nullptr, "subscriber within cap accepted");
        subs.push_back(s);
    }
    check(b.subscribe() == nullptr, "9th subscriber rejected");
    subs.pop_back();
    auto replacement = b.subscribe();
    check(replacement != nullptr, "slot freed after disconnect");
    subs.push_back(replacement);

    // 8. Clean shutdown unblocks subscribers.
    std::thread waiter([&]() {
        std::vector<server_activity::event> out;
        const bool ok = replacement->wait_next(out, 5000, never_stop);
        check(!ok, "shutdown unblocks wait_next returning false");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    b.shutdown();
    waiter.join();

    // 9. Reset restores clean state.
    b.reset_for_test();
    check(!b.active() && b.requests_total() == 0 && b.subscriber_count() == 0, "reset clean");

    std::puts("PASS: test-runtime-activity");
    return 0;
}
