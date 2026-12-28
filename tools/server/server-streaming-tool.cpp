#include "server-streaming-tool.h"

#include "server-tool-result.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace server_streaming_tool {

namespace {

uint64_t fnv1a(const std::string & value) {
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : value) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    return hash;
}

} // namespace

const char * state_name(state value) {
    switch (value) {
        case state::queued:    return "queued";
        case state::running:   return "running";
        case state::completed: return "completed";
        case state::failed:    return "failed";
        case state::cancelled: return "cancelled";
    }
    return "cancelled";
}

json receipt::to_json() const {
    return {
        {"submitted", submitted},
        {"deduplicated", deduplicated},
        {"executed", executed},
        {"failed", failed},
        {"cancelled", cancelled},
        {"consumed", consumed},
    };
}

std::string arguments_hash(const call & value) {
    // Identity is part of the hash: identical arguments in another
    // conversation or branch are a different execution.
    const std::string material = value.profile_id + "\n" + value.conversation_id + "\n" +
            value.branch_id + "\n" + value.name + "\n" + value.arguments.dump();
    char buffer[24];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(fnv1a(material)));
    return buffer;
}

dispatcher::dispatcher(config cfg, eligibility allowed, executor run)
    : cfg_(std::move(cfg)), allowed_(std::move(allowed)), run_(std::move(run)) {
    if (cfg_.enabled && run_) {
        worker_ = std::thread([this] { worker_loop(); });
    }
}

dispatcher::~dispatcher() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        for (auto & item : queue_) {
            publish_locked(*item, state::cancelled);
            item->consumed = true;
        }
        queue_.clear();
        for (auto & item : entries_) {
            item.second->cancel_requested = true;
        }
    }
    work_cv_.notify_all();
    done_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

bool dispatcher::submit(const call & value) {
    if (!cfg_.enabled || !run_ || value.call_id.empty() || value.name.empty()) return false;
    if (cfg_.read_only_only && allowed_ && !allowed_(value.name)) return false;

    const std::string hash = arguments_hash(value);
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.count(value.call_id)) {
        ++stats_.deduplicated;
        return true;
    }
    if (cfg_.dedupe_arguments) {
        const auto alias = argument_alias_.find(hash);
        if (alias != argument_alias_.end()) {
            const auto existing = entries_.find(alias->second);
            if (existing != entries_.end()) {
                // Same call content under a different ID: observe the one run.
                entries_.emplace(value.call_id, existing->second);
                ++stats_.deduplicated;
                return true;
            }
        }
    }
    if (stats_.executed + stats_.failed + queue_.size() >= cfg_.max_early_dispatches) {
        return false;
    }

    auto item = std::make_shared<entry>();
    item->value = value;
    item->outcome.call_id = value.call_id;
    item->outcome.name = value.name;
    item->outcome.early = true;
    prune_locked();
    entries_.emplace(value.call_id, item);
    if (cfg_.dedupe_arguments) argument_alias_.emplace(hash, value.call_id);
    queue_.push_back(item);
    ++stats_.submitted;
    work_cv_.notify_one();
    return true;
}

bool dispatcher::wait(const std::string & call_id, result & out, int64_t timeout_ms) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto it = entries_.find(call_id);
    if (it == entries_.end()) return false;
    const auto & item = it->second;
    const bool finished = done_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return item->state_value == state::completed || item->state_value == state::failed ||
               item->state_value == state::cancelled;
    });
    if (!finished) return false;
    out = item->outcome;
    return true;
}

bool dispatcher::consume(const std::string & call_id, result & out) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(call_id);
    if (it == entries_.end()) return false;
    auto & item = it->second;
    if (item->consumed) return false;
    if (item->state_value != state::completed && item->state_value != state::failed) return false;
    item->consumed = true;
    out = item->outcome;
    ++stats_.consumed;
    return true;
}

void dispatcher::cancel_all() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & item : queue_) {
            publish_locked(*item, state::cancelled);
            item->consumed = true;
        }
        queue_.clear();
        for (auto & pair : entries_) {
            auto & item = pair.second;
            if (item->consumed) continue;
            if (item->state_value == state::running) {
                item->cancel_requested = true;
            } else {
                publish_locked(*item, state::cancelled);
                item->consumed = true;
            }
        }
    }
    done_cv_.notify_all();
}

bool dispatcher::cancel(const std::string & call_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(call_id);
    if (it == entries_.end()) return false;
    auto & item = it->second;
    if (item->consumed) return true;
    if (item->state_value == state::queued) {
        queue_.erase(std::remove(queue_.begin(), queue_.end(), item), queue_.end());
        publish_locked(*item, state::cancelled);
        item->consumed = true;
    } else if (item->state_value == state::running) {
        // The worker publishes the final state; it must not hand out a
        // result this request can no longer consume.
        item->cancel_requested = true;
        item->consumed = true;
    } else {
        publish_locked(*item, state::cancelled);
        item->consumed = true;
    }
    done_cv_.notify_all();
    return true;
}

receipt dispatcher::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void dispatcher::publish_locked(entry & item, state value) {
    item.state_value = value;
    item.outcome.state_value = value;
    if (value == state::cancelled) ++stats_.cancelled;
}

void dispatcher::worker_loop() {
    while (true) {
        std::shared_ptr<entry> item;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stopping_) return;
                continue;
            }
            item = queue_.front();
            queue_.pop_front();
            item->state_value = state::running;
        }

        std::string error;
        json value = json::object();
        bool returned = false;
        try {
            value = run_(item->value, error);
            returned = true;
        } catch (const std::exception & e) {
            error = e.what();
        } catch (...) {
            error = "tool execution failed";
        }
        // 9.10 - a returned error object/string is a failure, never a
        // completed early execution: publish the failed state with the
        // failure receipt and count it as failed, not executed. Cancellation
        // after dispatch stays distinct (cancel_requested wins below).
        const bool ok = returned && error.empty() && server_tool_result::is_success(value);
        if (returned && !ok && error.empty()) {
            error = server_tool_result::error_text(value);
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (item->cancel_requested || stopping_) {
                publish_locked(*item, state::cancelled);
            } else if (!ok) {
                publish_locked(*item, state::failed);
                item->outcome.error = error;
                item->outcome.value = std::move(value);
                ++stats_.failed;
            } else {
                publish_locked(*item, state::completed);
                item->outcome.value = std::move(value);
                ++stats_.executed;
            }
        }
        done_cv_.notify_all();
    }
}

void dispatcher::prune_locked() {
    // Finished, consumed entries are dead weight. The map stays bounded so a
    // long-lived server with the feature enabled cannot accumulate one entry
    // per early call forever.
    static constexpr size_t max_entries = 512;
    if (entries_.size() < max_entries) return;
    for (auto it = entries_.begin(); it != entries_.end(); ) {
        if (it->second->consumed) {
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = argument_alias_.begin(); it != argument_alias_.end(); ) {
        if (entries_.count(it->second) == 0) {
            it = argument_alias_.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace server_streaming_tool
