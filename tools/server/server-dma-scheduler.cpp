#include "server-dma-scheduler.h"

#include <algorithm>
#include <stdexcept>

namespace server_dma {

const char * pulse_kind_name(pulse_kind kind) {
    return kind == pulse_kind::directed ? "directed" : "undirected";
}

scheduler::scheduler(config cfg) : cfg_(cfg) {
    if (cfg_.pulse_period_ms <= 0 || cfg_.directed_burst < 1 || cfg_.undirected_burst < 1 ||
            cfg_.window_periods < 1 || cfg_.max_undirected_per_window < 0 ||
            cfg_.max_pulses_per_tick < 1 || cfg_.history_cap < 1) {
        throw std::invalid_argument("invalid DMA scheduler configuration");
    }
}

void scheduler::enqueue_directed(const std::string & work_id) {
    if (work_id.empty()) throw std::invalid_argument("directed work needs an id");
    directed_.push_back(work_id);
}

void scheduler::enqueue_undirected(const std::string & work_id) {
    if (work_id.empty()) throw std::invalid_argument("undirected work needs an id");
    undirected_.push_back(work_id);
}

void scheduler::record(const pulse & value) {
    history_.push_back(value);
    if (history_.size() > cfg_.history_cap) history_.erase(history_.begin());
    if (value.kind == pulse_kind::directed) ++directed_count_;
    else ++undirected_count_;
}

std::vector<pulse> scheduler::tick(int64_t now_ms) {
    if (!started_) {
        started_ = true;
        next_period_ = now_ms;
    }
    if (now_ms < last_now_ms_) {
        throw std::invalid_argument("DMA time went backwards");
    }
    last_now_ms_ = now_ms;
    std::vector<pulse> ran;
    while (next_period_ <= now_ms && int32_t(ran.size()) < cfg_.max_pulses_per_tick) {
        bool emitted = false;
        // Directed work first, up to the burst.
        for (int32_t n = 0; n < cfg_.directed_burst && !directed_.empty(); ++n) {
            pulse value{ next_period_, pulse_kind::directed, directed_.front() };
            directed_.pop_front();
            record(value);
            ran.push_back(value);
            emitted = true;
        }
        // Undirected only when no directed work ran in this period, rate
        // limited to one burst per `window_periods` periods (a cumulative
        // token bucket, so the long-run share is bounded exactly).
        const int64_t allowed = (period_index_ + 1) / cfg_.window_periods;
        if (!emitted && !undirected_.empty() && int64_t(undirected_count_) < allowed) {
            for (int32_t n = 0; n < cfg_.undirected_burst && !undirected_.empty(); ++n) {
                pulse value{ next_period_, pulse_kind::undirected, undirected_.front() };
                undirected_.pop_front();
                record(value);
                ran.push_back(value);
            }
        }
        ++period_index_;
        next_period_ += cfg_.pulse_period_ms;
    }
    return ran;
}

size_t scheduler::directed_pulses() const { return directed_count_; }
size_t scheduler::undirected_pulses() const { return undirected_count_; }

int scheduler::undirected_share_percent() const {
    // Duty cycle over elapsed periods, not over pulses: idle periods count.
    if (period_index_ == 0) return 0;
    return int((100 * int64_t(undirected_count_) + period_index_ / 2) / period_index_);
}

} // namespace server_dma
