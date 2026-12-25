#include "server-queue.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
using namespace std::chrono_literals;
struct owner {
    server_queue & queue;
    std::future<void> loop;
    ~owner() { queue.terminate(); if (loop.valid()) loop.wait(); }
};
int main() {
    ggml_time_init();
    try {
        {
            server_queue q;
            std::atomic<bool> durable{false}, released{false}, fail_restore{false};
            std::thread::id model_thread;
            q.on_new_task([](server_task &&, bool) { return true; });
            q.on_update_slots([&] { model_thread = std::this_thread::get_id(); });
            q.on_before_sleep([&] { return durable.load(); });
            q.on_sleeping_state([&](bool sleep) {
                CHECK(std::this_thread::get_id() == model_thread);
                if (!sleep && fail_restore.exchange(false)) throw std::runtime_error("synthetic load refusal");
                released = sleep;
            });
            CHECK(q.acquire_awake_lease());
            owner run{q, std::async(std::launch::async, [&] { q.start_loop(-1); })};
            bool was_sleeping = true;
            std::string error;
            CHECK(!q.park_for_external_worker(30, was_sleeping, error));
            CHECK(!released);
            durable = true;
            CHECK(q.park_for_external_worker(3000, was_sleeping, error));
            CHECK(!was_sleeping && released);
            CHECK(!q.try_hold_awake());
            auto admission = std::async(std::launch::async, [&] {
                q.wait_until_no_sleep();
                CHECK(!released);
                q.release_inflight();
            });
            CHECK(admission.wait_for(30ms) == std::future_status::timeout);
            CHECK(q.resume_after_external_worker(3000, error));
            CHECK(admission.wait_for(3s) == std::future_status::ready);
            admission.get();
            CHECK(!released);
            CHECK(q.park_for_external_worker(3000, was_sleeping, error));
            fail_restore = true;
            CHECK(!q.resume_after_external_worker(3000, error));
            CHECK(q.is_sleeping() && released);
            q.wait_until_no_sleep();
            CHECK(!released);
            q.release_inflight();
            q.release_awake_lease();
        }
        {
            server_queue q;
            std::atomic<unsigned> unloads{0}, loads{0};
            q.on_new_task([](server_task &&, bool) { return true; });
            q.on_update_slots([] {});
            q.on_before_sleep([] { return true; });
            q.on_sleeping_state([&](bool sleep) { if (sleep) ++unloads; else ++loads; });
            owner run{q, std::async(std::launch::async, [&] { q.start_loop(0); })};
            for (int i = 0; i < 3000 && !q.is_sleeping(); ++i) std::this_thread::sleep_for(1ms);
            CHECK(q.is_sleeping());
            bool was_sleeping = false;
            std::string error;
            CHECK(q.park_for_external_worker(3000, was_sleeping, error));
            CHECK(was_sleeping);
            CHECK(q.resume_after_external_worker(3000, error));
            CHECK(q.is_sleeping() && unloads == 1 && loads == 0);
        }
        std::puts("queue media handoff passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
