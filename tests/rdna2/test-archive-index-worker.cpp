#include "server-archive-index-worker.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(#x); } while (0)
using worker = server_archive_index_worker;
static const std::string owner(64, 'a'), first(64, 'b'), second(64, 'c'), third(64, 'd');

template<class Predicate> static void until(Predicate predicate) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= end) throw std::runtime_error("worker test deadline");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

static void dedupe_and_supersede() {
    worker indexer;
    std::mutex mutex;
    std::condition_variable changed;
    bool started = false, release = false;
    std::atomic<unsigned> obsolete{0}, latest{0};
    CHECK(indexer.enqueue(owner, first, [&](const worker::cancellation & cancelled) {
        std::unique_lock<std::mutex> lock(mutex);
        started = true;
        changed.notify_all();
        while (!release && !cancelled()) changed.wait_for(lock, std::chrono::milliseconds(1));
        return cancelled() ? worker::outcome::cancelled : worker::outcome::completed;
    }) == worker::admission::queued);
    until([&] { std::lock_guard<std::mutex> lock(mutex); return started; });
    CHECK(indexer.enqueue(owner, first, [&](const auto &) { ++obsolete; return worker::outcome::completed; }) == worker::admission::duplicate);
    CHECK(indexer.enqueue(owner, second, [&](const auto &) { ++obsolete; return worker::outcome::completed; }) == worker::admission::queued);
    CHECK(indexer.enqueue(owner, third, [&](const auto &) { ++latest; return worker::outcome::completed; }) == worker::admission::queued);
    CHECK(indexer.enqueue(owner, third, [&](const auto &) { ++obsolete; return worker::outcome::completed; }) == worker::admission::duplicate);
    CHECK(indexer.snapshot().active && indexer.snapshot().pending);
    { std::lock_guard<std::mutex> lock(mutex); release = true; }
    changed.notify_all();
    until([&] { return indexer.snapshot().completed == 2; });
    indexer.stop();
    const auto state = indexer.snapshot();
    CHECK(latest == 1 && obsolete == 0);
    CHECK(state.completed == 2 && state.failed == 0 && state.superseded == 1);
    CHECK(!state.active && !state.pending && state.stopped);
    CHECK(indexer.enqueue(owner, first, [](const auto &) { return worker::outcome::completed; }) == worker::admission::rejected);
}

static void cancellation_and_failure() {
    worker indexer;
    std::atomic<bool> started{false}, saw_cancel{false};
    CHECK(indexer.enqueue(owner, first, [&](const auto & cancelled) {
        started = true;
        until([&] { return cancelled(); });
        saw_cancel = true;
        return worker::outcome::cancelled;
    }) == worker::admission::queued);
    until([&] { return started.load(); });
    indexer.stop();
    CHECK(saw_cancel && indexer.snapshot().cancelled == 1);
    // A job may have committed its immutable generation before shutdown asks
    // it to stop. Its explicit completion result wins over the late flag.
    worker published;
    std::atomic<bool> committed{false};
    CHECK(published.enqueue(owner, first, [&](const auto & cancelled) {
        committed = true;
        until([&] { return cancelled(); });
        return worker::outcome::completed;
    }) == worker::admission::queued);
    until([&] { return committed.load(); });
    published.stop();
    CHECK(published.snapshot().completed == 1 && published.snapshot().cancelled == 0);
    worker recovery;
    CHECK(recovery.enqueue(owner, first, [](const auto &) -> worker::outcome { throw std::runtime_error("fixture"); }) == worker::admission::queued);
    until([&] { return recovery.snapshot().failed == 1; });
    CHECK(recovery.enqueue(owner, second, [](const auto &) { return worker::outcome::completed; }) == worker::admission::queued);
    until([&] { return recovery.snapshot().completed == 1; });
    CHECK(recovery.enqueue("../bad", first, [](const auto &) { return worker::outcome::completed; }) == worker::admission::rejected);
    CHECK(recovery.enqueue(owner, "bad", [](const auto &) { return worker::outcome::completed; }) == worker::admission::rejected);
    CHECK(recovery.enqueue(owner, third, {}) == worker::admission::rejected);
    recovery.stop();
}

int main() {
    try { dedupe_and_supersede(); cancellation_and_failure(); }
    catch (const std::exception & e) { std::fprintf(stderr, "archive index worker: %s\n", e.what()); return 1; }
    std::printf("archive index worker checks=%u\n", checks);
}
