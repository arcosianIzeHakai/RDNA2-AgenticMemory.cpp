#pragma once
// 1183 PIA & DMA - second slice: the DMA dual-pulse scheduler.
//
// A deterministic rhythm of directed work (queued goals) and undirected work
// (exploration/maintenance). Directed work always preempts undirected work,
// and undirected work is capped per sliding window so idle exploration can
// never crowd out the agent's own goals. Every pulse is recorded.
//
// The scheduler is pure: the caller supplies the time and executes the pulses.
// No thread, no model, no clock of its own.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace server_dma {

enum class pulse_kind { directed, undirected };

const char * pulse_kind_name(pulse_kind kind);

struct config {
    int64_t pulse_period_ms          = 60000; // one scheduling period
    int32_t directed_burst          = 2;      // directed pulses per period while work is pending
    int32_t undirected_burst        = 1;      // undirected pulses per period when idle
    int32_t window_periods          = 4;      // sliding window for the undirected cap
    int32_t max_undirected_per_window = 1;    // cap inside one window
    int32_t max_pulses_per_tick     = 8;      // bounded work per call
    size_t  history_cap             = 256;    // bounded receipt history
};

struct pulse {
    int64_t     at_ms = 0;
    pulse_kind  kind = pulse_kind::directed;
    std::string work_id;
};

class scheduler {
public:
    explicit scheduler(config cfg = {});

    void enqueue_directed(const std::string & work_id);
    void enqueue_undirected(const std::string & work_id);

    // Advances the clock to now_ms and returns the pulses that ran. Time must
    // not go backwards.
    std::vector<pulse> tick(int64_t now_ms);

    size_t directed_pending() const { return directed_.size(); }
    size_t undirected_pending() const { return undirected_.size(); }
    // Measured over the recorded history.
    size_t directed_pulses() const;
    size_t undirected_pulses() const;
    int    undirected_share_percent() const;
    const std::vector<pulse> & history() const { return history_; }

private:
    void record(const pulse & value);

    config cfg_;
    int64_t next_period_ = 0;
    bool    started_ = false;
    int64_t last_now_ms_ = -1;
    int64_t period_index_ = 0;
    std::deque<std::string> directed_;
    std::deque<std::string> undirected_;
    std::vector<pulse> history_;
    size_t directed_count_ = 0;
    size_t undirected_count_ = 0;
};

} // namespace server_dma
