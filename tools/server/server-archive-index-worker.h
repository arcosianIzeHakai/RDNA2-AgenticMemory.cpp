#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

// One CPU-only build plus one replaceable pending build. It owns no model,
// tokenizer, archive or KV state. The context owner must stop/join it before
// destroying resources borrowed by a job. Jobs poll cancellation at bounded
// archive/tokenizer/SQLite boundaries and publish only through the archive's
// transactional generation API. Ordinary appends never cancel an active job.
class server_archive_index_worker {
public:
    using cancellation = std::function<bool()>;
    enum class outcome { completed, cancelled };
    using work = std::function<outcome(const cancellation &)>;
    enum class admission { queued, duplicate, rejected };
    struct statistics {
        uint64_t completed = 0, failed = 0, cancelled = 0, superseded = 0;
        bool active = false, pending = false, stopped = false;
    };

    server_archive_index_worker() : thread_([this] { run(); }) {}
    ~server_archive_index_worker() { stop(); }
    server_archive_index_worker(const server_archive_index_worker &) = delete;
    server_archive_index_worker & operator=(const server_archive_index_worker &) = delete;

    admission enqueue(std::string owner_key, std::string snapshot_key, work callback) {
        if (!hex64(owner_key) || !hex64(snapshot_key) || !callback) return admission::rejected;
        auto next = std::make_shared<job>();
        next->owner = std::move(owner_key);
        next->snapshot = std::move(snapshot_key);
        next->callback = std::move(callback);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) return admission::rejected;
            const auto same = [&](const std::shared_ptr<job> & item) {
                return item && item->owner == next->owner && item->snapshot == next->snapshot;
            };
            if (same(active_) || same(pending_)) return admission::duplicate;
            if (pending_) ++stats_.superseded;
            pending_ = std::move(next);
        }
        changed_.notify_one();
        return admission::queued;
    }

    // Context/model-thread operation only; never call from a work callback.
    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            if (active_) active_->cancelled.store(true);
            if (pending_) { ++stats_.cancelled; pending_.reset(); }
        }
        changed_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    statistics snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto out = stats_;
        out.active = bool(active_);
        out.pending = bool(pending_);
        out.stopped = stopping_;
        return out;
    }

private:
    struct job {
        std::string owner, snapshot;
        work callback;
        std::atomic<bool> cancelled{false};
    };
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::shared_ptr<job> active_, pending_;
    statistics stats_;
    bool stopping_ = false;
    // Last member: all state exists before the worker can start.
    std::thread thread_;

    static bool hex64(const std::string & value) {
        return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
    }
    void run() noexcept {
        for (;;) {
            std::shared_ptr<job> current;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [&] { return stopping_ || pending_; });
                if (stopping_) return;
                current = std::move(pending_);
                active_ = current;
            }
            bool failed = false;
            outcome result = outcome::completed;
            try { result = current->callback([current] { return current->cancelled.load(); }); }
            catch (...) { failed = true; }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (failed) ++stats_.failed;
                else if (result == outcome::cancelled) ++stats_.cancelled;
                else ++stats_.completed;
                active_.reset();
            }
        }
    }
};
