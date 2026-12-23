#include "server-archive-service.h"

#include <cstdlib>
#include <iostream>
#include <vector>

static int checks = 0;
static void check(bool value, const char * message) {
    ++checks;
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

int main() {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::function<bool()>> predicates;
    auto wait_calls = [&](size_t n) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(2), [&]() { return predicates.size() >= n; });
    };
    auto count = [&]() { std::lock_guard<std::mutex> lock(mutex); return predicates.size(); };
    auto predicate = [&](size_t n) { std::lock_guard<std::mutex> lock(mutex); return predicates.at(n); };
    auto quiet = [&]() {
        std::unique_lock<std::mutex> lock(mutex);
        const size_t n = predicates.size();
        return !cv.wait_for(lock, std::chrono::milliseconds(60), [&]() { return predicates.size() != n; });
    };
    std::function<bool()> retained;
    {
        server_archive_service service;
        auto foreground = service.admit_foreground();
        service.start([&](const std::function<bool()> & stop) {
            std::lock_guard<std::mutex> lock(mutex);
            predicates.push_back(stop);
            cv.notify_all();
            return int64_t(15);
        });
        check(quiet() && count() == 0, "startup foreground blocks CPU callback");
        foreground.reset();
        check(wait_calls(1), "startup without model services CPU archive");
        const auto first = predicate(0);
        check(!first(), "idle predicate initially live");
        foreground = service.admit_foreground();
        check(first(), "foreground admission synchronously cancels old token");
        check(quiet(), "foreground holds service dormant");
        foreground.reset();
        const auto resumed = count() + 1;
        check(wait_calls(resumed), "foreground release resumes service");
        check(first(), "old cancellation stays latched after release");
        auto latest = predicate(resumed - 1);
        check(!latest(), "resumed service has fresh token");
        service.worker_started("awake");
        check(latest(), "worker spawn cancels CPU work");
        check(quiet(), "awake worker suppresses router scheduling");
        service.worker_started("sleeping");
        service.worker_exited("awake");
        check(quiet(), "sleeping worker still owns CPU maintenance");
        service.worker_exited("sleeping");
        const auto after_exit = count() + 1;
        check(wait_calls(after_exit), "last worker reaped resumes router");
        retained = predicate(after_exit - 1);
        service.stop();
        check(retained(), "shutdown synchronously cancels retained work");
        check(quiet(), "joined shutdown produces no callbacks");
        service.stop();
        check(retained(), "repeated stop safe");
    }
    check(retained(), "predicate safe after owner destruction");
    std::atomic<int> calls{0};
    {
        server_archive_service disabled;
        disabled.start([&](const std::function<bool()> &) { ++calls; return int64_t(0); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (calls.load() == 0 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        check(calls.load() == 1, "disabled callback reached");
        auto admission = disabled.admit_foreground();
        admission.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        check(calls.load() == 1, "zero delay permanently disables schedule");
    }
    {
        server_archive_service throwing;
        calls.store(0);
        throwing.start([&](const std::function<bool()> &) -> int64_t {
            if (++calls == 1) throw 1;
            return 0;
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (calls.load() < 2 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        check(calls.load() == 2, "optional exception isolated and retried");
    }
    {
        server_archive_service raai;
        raai.start([&](const std::function<bool()> & stop) {
            std::lock_guard<std::mutex> lock(mutex);
            retained = stop;
            cv.notify_all();
            return int64_t(60000);
        });
        std::unique_lock<std::mutex> lock(mutex);
        check(cv.wait_for(lock, std::chrono::seconds(2), [&]() { return !retained(); }), "RAII callback started");
    }
    check(retained(), "RAII destruction cancels and joins long deadline immediately");
    std::cout << checks << " router CPU/no-model lifecycle checks passed\n";
}
