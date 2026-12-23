// 1261 - triggered agents: durable trigger registry, interval and event
// firing, bounds, disabled triggers, persistence across reload, completion
// alerts, no double-fire and coexistence with on-demand missions.
#include "server-triggers.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace server_triggers;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

struct fake_launcher {
    int64_t now = 0;
    int seq = 0;
    std::vector<std::string> launched;
    std::vector<std::string> missions;

    bool operator()(const mission_template & mission, const std::string & trigger_id,
            std::string & mission_id, std::string &) {
        (void) mission;
        ++seq;
        mission_id = "mission-" + std::to_string(seq);
        launched.push_back(trigger_id);
        missions.push_back(mission_id);
        return true;
    }
};

mission_template goal_template(const std::string & goal) {
    mission_template m;
    m.goal = goal;
    m.max_steps = 2;
    m.max_tokens = 128;
    return m;
}

trigger interval_trigger(const std::string & id, int64_t interval_ms, int max_fires = 0) {
    trigger t;
    t.id = id;
    t.kind = trigger_kind::schedule;
    t.schedule = schedule_mode::interval;
    t.interval_ms = interval_ms;
    t.mission = goal_template("background mission " + id);
    t.limits.max_fires = max_fires;
    return t;
}

void test_interval_and_no_double_fire() {
    int64_t now = 0;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));

    std::string error;
    CHECK(reg.add(interval_trigger("bg", 1000), &error));
    CHECK(!reg.add(interval_trigger("bg", 1000), &error)); // duplicate id

    CHECK(reg.poll(999).empty());
    auto first = reg.poll(1000);
    CHECK(first.size() == 1);
    CHECK(first[0].trigger_id == "bg");
    CHECK(first[0].mission_id == "mission-1");
    CHECK(first[0].reason == "schedule");
    // Same due time twice: never fires twice.
    CHECK(reg.poll(1000).empty());
    CHECK(reg.poll(1500).empty());
    // The first mission still counts as active, so the next due time waits.
    CHECK(reg.poll(2000).empty());
    CHECK(reg.mission_finished("mission-1", true, "done"));
    auto second = reg.poll(2000);
    CHECK(second.size() == 1);
    CHECK(second[0].mission_id == "mission-2");
    trigger view;
    CHECK(reg.get("bg", view));
    CHECK(view.fire_count == 2);
    CHECK(view.last_fire_ms == 2000);
    std::cout << "[ok] interval firing with no double fire\n";
}

void test_bounds_and_disabled() {
    int64_t now = 0;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));
    std::string error;

    CHECK(reg.add(interval_trigger("bounded", 100, 2), &error));
    auto fired = reg.poll(100);
    CHECK(fired.size() == 1);
    CHECK(reg.mission_finished(fired[0].mission_id, true));
    fired = reg.poll(200);
    CHECK(fired.size() == 1);
    CHECK(reg.mission_finished(fired[0].mission_id, true));
    CHECK(reg.poll(300).empty()); // max_fires reached
    CHECK(reg.poll(100000).empty());

    CHECK(reg.add(interval_trigger("disabled", 100), &error));
    CHECK(reg.set_enabled("disabled", false));
    CHECK(reg.poll(1000).empty());
    now = 1000;
    CHECK(reg.set_enabled("disabled", true));
    // Re-enabled: the schedule restarts from the current time, not from the
    // stale due time.
    CHECK(reg.poll(1000).empty());
    CHECK(reg.poll(1100).size() == 1);
    std::cout << "[ok] bounds and disabled triggers\n";
}

void test_event_firing() {
    int64_t now = 100;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));
    std::string error;

    trigger webhook;
    webhook.id = "build-webhook";
    webhook.kind = trigger_kind::event;
    webhook.event_name = "webhook.build.finished";
    webhook.mission = goal_template("inspect the finished build");
    CHECK(reg.add(webhook, &error));

    CHECK(reg.dispatch_event("webhook.other").empty());
    auto fired = reg.dispatch_event("webhook.build.finished", {{"status", "ok"}});
    CHECK(fired.size() == 1);
    CHECK(fired[0].trigger_id == "build-webhook");
    CHECK(fired[0].reason == "event:webhook.build.finished");
    CHECK(fired[0].payload.at("status") == "ok");
    CHECK(reg.mission_finished(fired[0].mission_id, true));
    // A second delivery of the same event fires again (a new event), but bounds
    // still apply.
    trigger view;
    CHECK(reg.get("build-webhook", view));
    CHECK(view.fire_count == 1);
    CHECK(reg.set_enabled("build-webhook", false));
    CHECK(reg.dispatch_event("webhook.build.finished").empty());
    std::cout << "[ok] event firing and disabled events\n";
}

void test_completion_alerts() {
    int64_t now = 0;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));
    std::string error;
    CHECK(reg.add(interval_trigger("alerts", 100), &error));
    const auto fired = reg.poll(100);
    CHECK(fired.size() == 1);
    CHECK(!reg.mission_finished("not-ours", true)); // on-demand mission: no alert
    CHECK(reg.mission_finished(fired[0].mission_id, false, "model unavailable"));
    CHECK(!reg.mission_finished(fired[0].mission_id, false, "model unavailable")); // never twice
    auto alerts = reg.take_alerts();
    CHECK(alerts.size() == 1);
    CHECK(alerts[0].trigger_id == "alerts");
    CHECK(alerts[0].mission_id == fired[0].mission_id);
    CHECK(alerts[0].kind == "mission_failed");
    CHECK(alerts[0].detail == "model unavailable");
    CHECK(reg.take_alerts().empty());
    std::cout << "[ok] completion alerts exactly once\n";
}

void test_persistence(const fs::path & dir) {
    const std::string path = (dir / "triggers.json").u8string();
    int64_t now = 1000;
    {
        registry reg(path, [&now]() { return now; });
        fake_launcher launcher;
        reg.set_launcher(std::ref(launcher));
        std::string error;
        CHECK(reg.add(interval_trigger("durable", 500, 5), &error));
        CHECK(reg.poll(1500).size() == 1);
        CHECK(reg.mission_finished("mission-1", true));
        CHECK(reg.save(&error));
    }
    {
        registry reloaded(path, [&now]() { return now; });
        std::string error;
        CHECK(reloaded.load(&error));
        CHECK(reloaded.size() == 1);
        trigger view;
        CHECK(reloaded.get("durable", view));
        CHECK(view.fire_count == 1);
        CHECK(view.last_fire_ms == 1500);
        CHECK(view.next_fire_ms == 2000);
        fake_launcher launcher;
        reloaded.set_launcher(std::ref(launcher));
        CHECK(reloaded.poll(1999).empty());
        CHECK(reloaded.poll(2000).size() == 1);
    }
    // A corrupt store is refused, never silently replaced.
    {
        std::ofstream out(fs::u8path(path), std::ios::binary | std::ios::trunc);
        out << "{not json";
    }
    registry broken(path);
    std::string error;
    CHECK(!broken.load(&error));
    CHECK(!error.empty());
    std::cout << "[ok] persistence across reload and corrupt store refusal\n";
}

void test_cron() {
    // 2026-01-01T00:00:00Z
    const int64_t epoch = 1767225600000;
    CHECK(registry::cron_matches("*/5 * * * *", epoch));
    CHECK(!registry::cron_matches("*/5 * * * *", epoch + 60000));
    CHECK(registry::cron_matches("*/5 * * * *", epoch + 5 * 60000));
    CHECK(registry::next_cron_time("*/5 * * * *", epoch) == epoch + 5 * 60000);
    CHECK(registry::next_cron_time("0 0 1 1 *", epoch) > epoch);
    CHECK(registry::next_cron_time("not a cron", epoch) == 0);

    int64_t now = epoch;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));
    std::string error;
    trigger t;
    t.id = "cron";
    t.kind = trigger_kind::schedule;
    t.schedule = schedule_mode::cron;
    t.cron = "*/5 * * * *";
    t.mission = goal_template("cron mission");
    CHECK(reg.add(t, &error));
    CHECK(reg.poll(epoch).empty());
    now = epoch + 5 * 60000;
    CHECK(reg.poll(now).size() == 1);
    CHECK(reg.poll(now).empty());
    std::cout << "[ok] cron scheduling\n";
}

void test_coexists_with_on_demand_missions() {
    int64_t now = 0;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));
    std::string error;
    CHECK(reg.add(interval_trigger("background", 100), &error));

    // An on-demand mission goes through the same launcher but not the registry.
    std::string on_demand_id;
    std::string launch_error;
    CHECK(launcher(goal_template("on demand"), "on-demand", on_demand_id, launch_error));
    CHECK(on_demand_id == "mission-1");
    CHECK(!reg.mission_finished(on_demand_id, true)); // the registry does not own it

    const auto fired = reg.poll(100);
    CHECK(fired.size() == 1);
    CHECK(fired[0].mission_id == "mission-2");
    CHECK(reg.mission_finished(fired[0].mission_id, true));
    CHECK(launcher.launched == std::vector<std::string>({"on-demand", "background"}));
    std::cout << "[ok] coexistence with on-demand missions\n";
}

void test_file_watch(const fs::path & root) {
    std::error_code root_ec;
    fs::create_directories(root, root_ec);
    const auto watched = root / "watched.txt";
    { std::ofstream out(watched, std::ios::binary | std::ios::trunc); out << "one"; }

    int64_t now = 0;
    registry reg({}, [&now]() { return now; });
    fake_launcher launcher;
    reg.set_launcher(std::ref(launcher));
    std::string error;

    trigger t;
    t.id = "watch";
    t.kind = trigger_kind::file_watch;
    t.interval_ms = 100;
    t.watch_path = watched.u8string();
    t.mission = goal_template("inspect the changed file");
    CHECK(reg.add(t, &error));
    trigger view;
    CHECK(reg.get("watch", view));
    CHECK(view.kind == trigger_kind::file_watch);
    CHECK(view.to_json().at("kind") == "file_watch");

    // The first poll records the baseline: the existing file is not a change.
    now = 100;
    CHECK(reg.poll(now).empty());
    // Unchanged file (same mtime and size): no fire.
    now = 200;
    CHECK(reg.poll(now).empty());
    CHECK(launcher.launched.empty());

    // A changed file fires with its path and fingerprints.
    { std::ofstream out(watched, std::ios::binary | std::ios::app); out << "-two"; }
    now = 300;
    auto fired = reg.poll(now);
    CHECK(fired.size() == 1);
    CHECK(fired[0].trigger_id == "watch");
    CHECK(fired[0].reason.rfind("file_watch:", 0) == 0);
    CHECK(fired[0].payload.at("path") == watched.u8string());
    CHECK(!fired[0].payload.at("fingerprint").get<std::string>().empty());
    CHECK(fired[0].payload.at("previous_fingerprint") != fired[0].payload.at("fingerprint"));
    CHECK(reg.mission_finished(fired[0].mission_id, true));

    // The same fingerprint again: no fire.
    now = 400;
    CHECK(reg.poll(now).empty());
    CHECK(launcher.launched.size() == 1);

    // A missing file is not a change and never crashes the timer path.
    fs::remove(watched);
    now = 500;
    CHECK(reg.poll(now).empty());
    { std::ofstream out(watched, std::ios::binary | std::ios::trunc); out << "three"; }
    now = 600;
    CHECK(reg.poll(now).size() == 1); // reappeared with a different fingerprint
    CHECK(reg.mission_finished("mission-2", true));

    // Bounds apply: max_fires stops the watcher and the change is not lost
    // silently in a fire storm. The first watcher is disabled so it cannot
    // claim the same file change.
    CHECK(reg.set_enabled("watch", false));
    trigger bounded = t;
    bounded.id = "bounded-watch";
    bounded.limits.max_fires = 1;
    CHECK(reg.add(bounded, &error));
    now = 700;
    CHECK(reg.poll(now).empty()); // baseline for the new trigger
    { std::ofstream out(watched, std::ios::binary | std::ios::app); out << "!"; }
    now = 800;
    CHECK(reg.poll(now).size() == 1);
    CHECK(reg.mission_finished("mission-3", true));
    { std::ofstream out(watched, std::ios::binary | std::ios::app); out << "?"; }
    now = 900;
    CHECK(reg.poll(now).empty());

    // Invalid watch configurations are refused up front.
    trigger bad = t;
    bad.id = "bad-watch";
    bad.watch_path.clear();
    CHECK(!reg.add(bad, &error));
    bad = t;
    bad.id = "long-watch";
    bad.watch_path = std::string(trigger::max_watch_path + 1, 'x');
    CHECK(!reg.add(bad, &error));
    bad = t;
    bad.id = "no-interval";
    bad.interval_ms = 0;
    CHECK(!reg.add(bad, &error));
    std::cout << "[ok] file_watch fires on change only, with bounds\n";
}

void test_runtime_timer() {
    std::atomic<int64_t> now{1000};
    registry reg({}, [&now]() { return now.load(); });
    std::atomic<int> fires{0};
    std::atomic<int> seq{0};
    reg.set_launcher([&](const mission_template &, const std::string &, std::string & mission_id,
            std::string &) {
        ++fires;
        mission_id = "timer-mission-" + std::to_string(++seq);
        return true;
    });

    auto wait_until = [](const std::function<bool()> & predicate, int64_t timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return predicate();
    };

    std::string error;
    CHECK(reg.add(interval_trigger("timer", 1000), &error));
    CHECK(!reg.timer_running());
    reg.start_timer(1); // bounded to the 25 ms floor
    CHECK(reg.timer_running());

    // Not due yet: the timer alone must not fire anything early.
    CHECK(!wait_until([&]() { return fires.load() > 0; }, 150));

    // Due time reached with no op call at all: the timer fires it.
    now.store(2000);
    CHECK(wait_until([&]() { return fires.load() == 1; }, 2000));

    // The op path evaluating the same due time never double-fires.
    CHECK(reg.poll(now.load()).empty());
    CHECK(fires.load() == 1);

    // The mission is still active, so the next due time waits.
    now.store(3000);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(fires.load() == 1);

    // The timer-owned fire is visible without firing again.
    auto autonomous = reg.take_autonomous_fired();
    CHECK(autonomous.size() == 1);
    CHECK(autonomous[0].trigger_id == "timer");
    CHECK(reg.take_autonomous_fired().empty());
    CHECK(reg.mission_finished(autonomous[0].mission_id, true));

    // Once the mission finishes, the next due time fires from the timer again.
    now.store(4000);
    CHECK(wait_until([&]() { return fires.load() == 2; }, 2000));

    // Clean shutdown joins the thread: no tick happens afterwards.
    reg.stop_timer();
    CHECK(!reg.timer_running());
    const int64_t ticks = reg.timer_ticks();
    CHECK(ticks > 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(reg.timer_ticks() == ticks);

    // A running timer is also joined by destruction (no explicit stop).
    {
        registry scoped({}, [&now]() { return now.load(); });
        scoped.start_timer(25);
        CHECK(scoped.timer_running());
    }
    std::cout << "[ok] runtime timer fires without op traffic, exactly once, joined\n";
}

void test_runtime_limits_and_mission_reconcile(const fs::path & root) {
    std::error_code root_ec;
    fs::create_directories(root, root_ec);
    std::string error;

    // Runtime trigger cap replaces the compile-time default.
    {
        registry reg({}, []() { return int64_t(0); });
        fake_launcher launcher;
        reg.set_launcher(std::ref(launcher));
        reg.set_max_triggers(1);
        CHECK(reg.max_triggers_limit() == 1);
        CHECK(reg.add(interval_trigger("only", 100), &error));
        CHECK(!reg.add(interval_trigger("second", 100), &error));
    }

    // Runtime per-trigger fire cap applies even when the trigger itself is
    // unbounded.
    {
        registry reg({}, []() { return int64_t(0); });
        fake_launcher launcher;
        reg.set_launcher(std::ref(launcher));
        reg.set_max_fires_per_trigger(1);
        CHECK(reg.max_fires_per_trigger_limit() == 1);
        CHECK(reg.add(interval_trigger("capped", 100, 0), &error));
        auto fired = reg.poll(100);
        CHECK(fired.size() == 1);
        CHECK(reg.mission_finished(fired[0].mission_id, true));
        CHECK(reg.poll(200).empty());
        reg.set_max_fires_per_trigger(0);
    }

    // A mission owner reloaded from disk blocks max_active_missions until it
    // is reconciled with the Argus store after a restart.
    int64_t persist_now = 0;
    const std::string path = (root / "trigger-reconcile.json").u8string();
    {
        registry writer(path, [&]() { return persist_now; });
        fake_launcher persist_launcher;
        writer.set_launcher(std::ref(persist_launcher));
        CHECK(writer.add(interval_trigger("durable", 100, 0), &error));
        CHECK(writer.poll(100).size() == 1);
        CHECK(writer.save(&error));
    }
    {
        registry reloaded(path, [&]() { return persist_now; });
        CHECK(reloaded.load(&error));
        CHECK(reloaded.active_missions() == 1);
        fake_launcher reload_launcher;
        reloaded.set_launcher(std::ref(reload_launcher));
        // The mission no longer exists (Argus aborted it on open): keep
        // nothing owned and allow the trigger to fire again.
        CHECK(reloaded.reconcile_mission_owners([](const std::string &) { return false; }) == 1);
        CHECK(reloaded.active_missions() == 0);
        persist_now = 200;
        CHECK(reloaded.poll(200).size() == 1);
        CHECK(reloaded.save(&error)); // the new mission owner is durable too
    }
    {
        registry reloaded(path, [&]() { return persist_now; });
        CHECK(reloaded.load(&error));
        // A live mission still blocks a second one.
        CHECK(reloaded.reconcile_mission_owners([](const std::string &) { return true; }) == 0);
        CHECK(reloaded.active_missions() == 1);
    }
    std::filesystem::remove(path);
    std::cout << "[ok] runtime trigger limits and mission-owner reconciliation\n";
}

void test_durable_deliveries(const fs::path & root, const fs::path & executable) {
    fs::create_directories(root);
    const auto path = (root / "triggers.json").u8string();
    int64_t now = 1000;
    std::string error;
    std::vector<launch_context> launches;
    std::string event_mission;
    const nlohmann::json event_payload{{"status", "ok"}, {"checksum", 73194}};
    {
        registry leader(path, [&] { return now; });
        leader.set_contextual_launcher([&](const mission_template &, const launch_context & context, std::string & mission_id, std::string &) {
            std::ifstream disk(fs::u8path(path), std::ios::binary);
            nlohmann::json envelope; disk >> envelope;
            CHECK(envelope.at("payload").at("launch_intents").contains(context.dispatch_id));
            launches.push_back(context);
            mission_id = "durable-mission-" + std::to_string(launches.size());
            return true;
        });
        CHECK(leader.add(interval_trigger("scheduled", 100), &error));
        trigger webhook;
        webhook.id = "webhook"; webhook.kind = trigger_kind::event; webhook.event_name = "build.finished";
        webhook.mission = goal_template("inspect the build");
        CHECK(leader.add(webhook, &error));
        now = 1100;
        const auto scheduled = leader.poll(now);
        CHECK(scheduled.size() == 1 && !scheduled[0].dispatch_id.empty());
        CHECK(leader.mission_finished(scheduled[0].mission_id, true));
#ifdef _WIN32
        std::wstring command = L"\"" + executable.wstring() + L"\" --event-client \"" + fs::u8path(path).wstring() + L"\"";
        STARTUPINFOW startup{}; startup.cb = sizeof(startup);
        PROCESS_INFORMATION child{};
        CHECK(CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                nullptr, nullptr, &startup, &child));
        CHECK(WaitForSingleObject(child.hProcess, 10000) == WAIT_OBJECT_0);
        DWORD code = 99; CHECK(GetExitCodeProcess(child.hProcess, &code));
        CloseHandle(child.hThread); CloseHandle(child.hProcess);
        CHECK(code == 0);
#else
        registry intake(path, [&] { return now; });
        CHECK(intake.load(&error));
        CHECK(intake.dispatch_event_once("build.finished", event_payload, "stable-delivery").state == "queued");
#endif
        CHECK(launches.size() == 1);
        const auto fired_items = leader.poll(now);
        CHECK(fired_items.size() == 1 && launches.size() == 2);
        CHECK(launches.back().payload == event_payload);
        CHECK(launches.back().reason == "event:build.finished");
        event_mission = fired_items[0].mission_id;
        registry observer(path, [&] { return now; });
        CHECK(observer.load(&error));
        const auto replay = observer.dispatch_event_once("build.finished", event_payload, "stable-delivery");
        CHECK(replay.state == "completed" && replay.replayed && replay.fired_items.size() == 1);
        CHECK(replay.fired_items[0].mission_id == event_mission);
        CHECK(replay.fired_items[0].dispatch_id == fired_items[0].dispatch_id);
        CHECK(observer.dispatch_event_once("build.finished", {{"status", "wrong"}}, "stable-delivery").state == "conflict");
        CHECK(launches.size() == 2);
        CHECK(leader.mission_finished(event_mission, true));
    }
    {
        registry reopened(path, [&] { return now; });
        CHECK(reopened.load(&error));
        int attempts = 0;
        reopened.set_contextual_launcher([&](const mission_template &, const launch_context &, std::string &, std::string &) {
            ++attempts; throw std::runtime_error("simulated interruption after reservation"); return false;
        });
        CHECK(reopened.poll(now).empty());
        CHECK(attempts == 0);
        const auto replay = reopened.dispatch_event_once("build.finished", event_payload, "stable-delivery");
        CHECK(replay.replayed && replay.fired_items.at(0).mission_id == event_mission);
        CHECK(reopened.take_alerts().size() == 2);
        const auto unknown = reopened.dispatch_event_once("build.finished", event_payload, "uncertain-delivery");
        CHECK(unknown.state == "outcome_unknown" && attempts == 1);
        CHECK(reopened.status().at("launch_intents").size() == 1);
        CHECK(reopened.dispatch_event_once("build.finished", event_payload, "uncertain-delivery").replayed);
        CHECK(attempts == 1);
    }
    {
        registry recovered(path, [&] { return now; });
        CHECK(recovered.load(&error));
        CHECK(recovered.take_alerts().empty());
        CHECK(recovered.status().at("launch_intents").size() == 1);
        CHECK(recovered.dispatch_event_once("build.finished", event_payload, "uncertain-delivery").state == "outcome_unknown");
        const auto unresolved = recovered.status().at("launch_intents");
        const auto dispatch_id = unresolved.begin().key();
        CHECK(recovered.reconcile_launch_intents([&](const std::string & key) {
            return key == dispatch_id ? std::string("recovered-mission") : std::string();
        }) == 1);
        CHECK(recovered.status().at("launch_intents").empty());
        CHECK(recovered.mission_finished("recovered-mission", false, "interrupted mission recovered"));
        { std::ofstream corrupt(fs::u8path(path), std::ios::binary | std::ios::trunc); corrupt << "damaged trigger store"; }
        CHECK(!recovered.add(interval_trigger("must-not-overwrite", 200), &error));
        std::ifstream disk(fs::u8path(path), std::ios::binary);
        CHECK(std::string(std::istreambuf_iterator<char>(disk), {}) == "damaged trigger store");
    }
    const auto watch_path = root / "watch.txt";
    { std::ofstream out(watch_path); out << "initial"; }
    const auto watch_store = (root / "watch.json").u8string();
    {
        registry watcher(watch_store, [&] { return now; });
        watcher.set_watch_root(root.u8string());
        fake_launcher launcher; watcher.set_launcher(std::ref(launcher));
        trigger entry; entry.id = "file"; entry.kind = trigger_kind::file_watch; entry.interval_ms = 100;
        entry.watch_path = watch_path.u8string(); entry.mission = goal_template("inspect edit");
        CHECK(watcher.add(entry, &error));
        auto outside = entry; outside.id = "outside"; outside.watch_path = (root.parent_path() / "outside.txt").u8string();
        CHECK(!watcher.add(outside, &error));
        now += 100;
        CHECK(watcher.poll(now).empty());
    }
    { std::ofstream out(watch_path, std::ios::app); out << " changed"; }
    {
        registry watcher(watch_store, [&] { return now; });
        CHECK(watcher.load(&error));
        fake_launcher launcher; watcher.set_launcher(std::ref(launcher));
        now += 100;
        CHECK(watcher.poll(now).size() == 1);
        CHECK(watcher.mission_finished("mission-1", true));
    }
    {
        registry watcher(watch_store, [&] { return now; });
        CHECK(watcher.load(&error));
        fake_launcher launcher; watcher.set_launcher(std::ref(launcher));
        now += 100;
        CHECK(watcher.poll(now).empty());
    }
    std::cout << "[ok] durable reservations, cross-process delivery ownership, exact replay, uncertainty and file-watch restart\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--event-client") {
            registry client(argv[2]);
            std::string error;
            if (!client.load(&error)) return 2;
            client.set_contextual_launcher([](const mission_template &, const launch_context &, std::string &, std::string &) {
                throw std::runtime_error("non-owner must not launch"); return false;
            });
            return client.dispatch_event_once("build.finished", {{"status", "ok"}, {"checksum", 73194}}, "stable-delivery").state == "queued" ? 0 : 3;
        }
        fs::path root;
        if (argc > 1) root = fs::path(argv[1]);
        else root = fs::temp_directory_path() / "trigger-test-data";
        root /= "run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        fs::create_directories(root);

        test_interval_and_no_double_fire();
        test_bounds_and_disabled();
        test_event_firing();
        test_completion_alerts();
        test_persistence(root / "persistence");
        test_cron();
        test_coexists_with_on_demand_missions();
        test_file_watch(root / "file-watch");
        test_runtime_timer();
        test_runtime_limits_and_mission_reconcile(root / "runtime-limits");
        test_durable_deliveries(root / "delivery", fs::absolute(fs::u8path(argv[0])));

        std::error_code ec;
        fs::remove_all(root, ec);
        std::cout << "PASS test-triggered-agents checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-triggered-agents checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
