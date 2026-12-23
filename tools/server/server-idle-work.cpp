#include "server-idle-work.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

bool server_idle_work::append_source_id_if_bounded(std::vector<std::string> & source_ids,
        const std::string & source_id) {
    if (source_id.empty() || source_id.size() > MAX_ID_BYTES ||
            source_ids.size() >= MAX_SOURCE_IDS) return false;

    size_t source_bytes = 0;
    for (const auto & id : source_ids) {
        if (id.empty() || id.size() > MAX_ID_BYTES || id.size() > MAX_SOURCE_BYTES - source_bytes) {
            return false;
        }
        source_bytes += id.size();
    }
    if (source_id.size() > MAX_SOURCE_BYTES - source_bytes) return false;
    source_ids.push_back(source_id);
    return true;
}

bool server_idle_work::valid_request(const server_idle_work_request & request, size_t & source_bytes) {
    source_bytes = 0;
    auto add_bytes = [&](size_t bytes) {
        if (bytes > MAX_SOURCE_BYTES - source_bytes) return false;
        source_bytes += bytes;
        return true;
    };
    if (request.key.profile.empty() || request.key.chat_id.empty() || request.key.branch_id.empty() ||
            request.key.profile.size() > MAX_KEY_FIELD_BYTES || request.key.chat_id.size() > MAX_KEY_FIELD_BYTES ||
            request.key.branch_id.size() > MAX_KEY_FIELD_BYTES || request.archive.source_hash.size() > MAX_HASH_BYTES ||
            request.archive.source_hash.empty() ||
            request.archive.prefix_revision != request.key.prefix_revision ||
            request.archive.source_ids.size() > MAX_SOURCE_IDS || !request.step || !request.is_current || !request.commit) {
        return false;
    }
    if (!add_bytes(request.key.profile.size()) || !add_bytes(request.key.chat_id.size()) ||
            !add_bytes(request.key.branch_id.size()) || !add_bytes(request.archive.source_hash.size())) {
        return false;
    }
    for (const auto & id : request.archive.source_ids) {
        if (id.empty() || id.size() > MAX_ID_BYTES || !add_bytes(id.size())) return false;
    }
    return true;
}

bool server_idle_work::same_identity(const server_idle_work_request & a, const server_idle_work_request & b) {
    return a.kind == b.kind && a.key == b.key && a.archive.prefix_revision == b.archive.prefix_revision &&
           a.archive.source_hash == b.archive.source_hash && a.archive.source_ids == b.archive.source_ids;
}

void server_idle_work::erase_cancelled_locked() {
    auto it = jobs_.begin();
    while (it != jobs_.end()) {
        if ((*it)->cancelled.load(std::memory_order_relaxed)) {
            source_bytes_ -= (*it)->source_bytes;
            it = jobs_.erase(it);
        } else {
            ++it;
        }
    }
}

server_idle_enqueue_result server_idle_work::enqueue(server_idle_work_request request) {
    size_t source_bytes = 0;
    if (!valid_request(request, source_bytes)) return server_idle_enqueue_result::rejected;

    // Do not retain caller-reserved capacity beyond the checked metadata
    // bounds. The job owns compact copies of every key/hash/source string.
    auto compact_string = [](std::string & value) {
        std::string compact(value.data(), value.size());
        value.swap(compact);
    };
    compact_string(request.key.profile);
    compact_string(request.key.chat_id);
    compact_string(request.key.branch_id);
    compact_string(request.archive.source_hash);
    std::vector<std::string> compact_source_ids;
    compact_source_ids.reserve(request.archive.source_ids.size());
    for (const auto & id : request.archive.source_ids) {
        compact_source_ids.emplace_back(id.data(), id.size());
    }
    request.archive.source_ids = std::move(compact_source_ids);

    std::unique_lock<std::mutex> lock(mutex_);
    erase_cancelled_locked();
    for (const auto & existing : jobs_) {
        if (same_identity(existing->request, request)) return server_idle_enqueue_result::duplicate;
    }

    // A newer branch/revision supersedes speculative jobs for the same chat.
    for (const auto & existing : jobs_) {
        const auto & old_key = existing->request.key;
        if (existing->request.kind == request.kind &&
                old_key.profile == request.key.profile && old_key.chat_id == request.key.chat_id &&
                (old_key.branch_id != request.key.branch_id || old_key.prefix_revision != request.key.prefix_revision ||
                 existing->request.archive.source_hash != request.archive.source_hash ||
                 existing->request.archive.source_ids != request.archive.source_ids)) {
            existing->cancelled.store(true, std::memory_order_relaxed);
        }
    }
    erase_cancelled_locked();
    if (jobs_.size() >= MAX_JOBS || source_bytes > MAX_SOURCE_BYTES - source_bytes_) {
        return server_idle_enqueue_result::rejected;
    }

    auto job = std::make_shared<node>();
    job->request = std::move(request);
    job->source_bytes = source_bytes;
    source_bytes_ += source_bytes;
    jobs_.push_back(std::move(job));
    return server_idle_enqueue_result::queued;
}

size_t server_idle_work::invalidate_chat(const std::string & profile, const std::string & chat_id,
                                        const std::string & active_branch, uint64_t current_revision,
                                        const std::string & current_source_hash) {
    std::unique_lock<std::mutex> lock(mutex_);
    size_t cancelled = 0;
    for (const auto & job : jobs_) {
        const auto & key = job->request.key;
        if (key.profile == profile && key.chat_id == chat_id &&
                (key.branch_id != active_branch || key.prefix_revision != current_revision ||
                 (!current_source_hash.empty() && job->request.archive.source_hash != current_source_hash))) {
            if (!job->cancelled.exchange(true, std::memory_order_relaxed)) ++cancelled;
        }
    }
    erase_cancelled_locked();
    return cancelled;
}

size_t server_idle_work::cancel_chat(const std::string & profile, const std::string & chat_id) {
    std::unique_lock<std::mutex> lock(mutex_);
    size_t cancelled = 0;
    for (const auto & job : jobs_) {
        const auto & key = job->request.key;
        if (key.profile == profile && key.chat_id == chat_id) {
            if (!job->cancelled.exchange(true, std::memory_order_relaxed)) ++cancelled;
        }
    }
    erase_cancelled_locked();
    return cancelled;
}

size_t server_idle_work::cancel_kind(server_idle_work_kind kind) {
    std::unique_lock<std::mutex> lock(mutex_);
    size_t cancelled = 0;
    for (const auto & job : jobs_) {
        if (job->request.kind == kind) {
            if (!job->cancelled.exchange(true, std::memory_order_relaxed)) ++cancelled;
        }
    }
    erase_cancelled_locked();
    return cancelled;
}

void server_idle_work::cancel_all() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (const auto & job : jobs_) job->cancelled.store(true, std::memory_order_relaxed);
    erase_cancelled_locked();
}

bool server_idle_work::run_one_step(const std::function<bool()> & should_yield) {
    std::shared_ptr<node> job;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        erase_cancelled_locked();
        if (running_ || jobs_.empty()) return false;
        running_ = true;
        // Complete a pending native-state export before optional archive
        // preparation; stage a frozen summary before emitting an advisory.
        // Stable priority selection preserves FIFO ordering within each kind.
        auto priority = [](server_idle_work_kind kind) {
            switch (kind) {
                case server_idle_work_kind::model_state_export: return 0;
                case server_idle_work_kind::speculative_precompaction: return 1;
                case server_idle_work_kind::advisory_plan: return 2;
            }
            return 3;
        };
        const auto selected = std::min_element(jobs_.begin(), jobs_.end(), [&](const auto & a, const auto & b) {
            return priority(a->request.kind) < priority(b->request.kind);
        });
        job = *selected;
    }

    auto stop_requested = [&]() {
        return job->cancelled.load(std::memory_order_relaxed) || (should_yield && should_yield());
    };
    bool remove_job = false;
    bool make_ready = false;
    bool attempted = false;
    std::exception_ptr failure;
    try {
        if (stop_requested()) {
            // A newly arrived real request preempts this unit; retain it for
            // the next idle interval unless an explicit invalidation cancels it.
        } else {
            attempted = true;
            if (!job->request.is_current(job->request.key, job->request.archive)) {
                job->cancelled.store(true, std::memory_order_relaxed);
                remove_job = true;
            } else if (job->ready_to_commit) {
                if (stop_requested()) {
                    // Keep the completed result ready, but never delay a real task.
                } else if (!job->request.is_current(job->request.key, job->request.archive)) {
                    job->cancelled.store(true, std::memory_order_relaxed);
                    remove_job = true;
                } else {
                    job->request.commit(job->request.key, job->request.archive);
                    remove_job = true;
                }
            } else {
                const auto result = job->request.step(job->request.key, job->request.archive, stop_requested);
                if (result == server_idle_step_result::failed) {
                    failure = std::make_exception_ptr(std::runtime_error("idle work step failed"));
                    remove_job = true;
                } else if (result == server_idle_step_result::complete) {
                    make_ready = true;
                }

                // A one-step completion may be committed in this idle slot only
                // while still quiescent. Otherwise retain it as ready-to-commit.
                if (make_ready && !stop_requested()) {
                    if (!job->request.is_current(job->request.key, job->request.archive)) {
                        job->cancelled.store(true, std::memory_order_relaxed);
                        remove_job = true;
                    } else {
                        job->request.commit(job->request.key, job->request.archive);
                        remove_job = true;
                    }
                }
            }
        }
    } catch (...) {
        failure = std::current_exception();
        remove_job = true;
    }

    if (failure && job->request.on_error) {
        try {
            job->request.on_error(failure);
        } catch (...) {
            // Preserve the scheduler loop even if the logging/error hook fails.
        }
    }

    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (make_ready && !remove_job && !job->cancelled.load(std::memory_order_relaxed)) {
            job->ready_to_commit = true;
        }
        if (remove_job || job->cancelled.load(std::memory_order_relaxed)) {
            const auto it = std::find(jobs_.begin(), jobs_.end(), job);
            if (it != jobs_.end()) {
                source_bytes_ -= job->source_bytes;
                jobs_.erase(it);
            }
        }
        running_ = false;
    }
    return attempted;
}

size_t server_idle_work::size() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return jobs_.size();
}

size_t server_idle_work::source_bytes() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return source_bytes_;
}
