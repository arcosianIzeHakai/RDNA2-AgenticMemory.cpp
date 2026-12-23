#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>

// CPU-only admission and lifecycle for a router with no serving child. The
// predicate handed to asynchronous archive work owns only a cancellation token.
class server_archive_service {
    struct state {
        std::mutex mutex;
        std::condition_variable cv;
        bool stopped = false;
        size_t foreground = 0;
        uint64_t revision = 0;
        std::set<std::string> workers;
        std::shared_ptr<std::atomic<bool>> cancelled;

        void changed() {
            if (cancelled) cancelled->store(true);
            cancelled.reset();
            ++revision;
            cv.notify_all();
        }
    };
    std::shared_ptr<state> shared = std::make_shared<state>();
    std::thread thread;

public:
    class admission {
        std::shared_ptr<state> shared;
    public:
        explicit admission(std::shared_ptr<state> s) : shared(std::move(s)) {
            std::lock_guard<std::mutex> lock(shared->mutex);
            ++shared->foreground;
            shared->changed();
        }
        admission(const admission &) = delete;
        admission & operator=(const admission &) = delete;
        ~admission() {
            std::lock_guard<std::mutex> lock(shared->mutex);
            --shared->foreground;
            shared->changed();
        }
    };

    std::shared_ptr<admission> admit_foreground() {
        return std::make_shared<admission>(shared);
    }

    // Called while the model manager holds its own mutex. No callback ever
    // acquires that mutex, and the scheduler never accesses the model manager.
    void worker_started(const std::string & name) {
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->workers.insert(name);
        shared->changed();
    }
    void worker_exited(const std::string & name) {
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->workers.erase(name);
        shared->changed();
    }

    void start(std::function<int64_t(const std::function<bool()> &)> service) {
        thread = std::thread([s = shared, service = std::move(service)]() {
            std::unique_lock<std::mutex> lock(s->mutex);
            while (!s->stopped) {
                s->cv.wait(lock, [&]() { return s->stopped || (s->foreground == 0 && s->workers.empty()); });
                if (s->stopped) break;
                if (!s->cancelled) s->cancelled = std::make_shared<std::atomic<bool>>(false);
                const auto token = s->cancelled;
                const auto revision = s->revision;
                lock.unlock();
                int64_t delay = 1000;
                try {
                    delay = service([token]() { return token->load(); });
                } catch (...) {
                    // Optional maintenance must not terminate the serving router.
                }
                lock.lock();
                if (delay == 0) break;
                s->cv.wait_for(lock, std::chrono::milliseconds(delay > 0 ? delay : 1), [&]() {
                    return s->stopped || s->revision != revision;
                });
            }
            if (s->cancelled) s->cancelled->store(true);
        });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->stopped = true;
            shared->changed();
        }
        if (thread.joinable()) thread.join();
    }
    ~server_archive_service() { stop(); }
};
