#include "server-pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace server_pipeline {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int stream_of(device dev) { return int(dev); }

// Merged busy intervals of one stream: sorted, disjoint.
std::vector<std::pair<double, double>> merged_intervals(
        const std::vector<std::pair<double, double>> & intervals) {
    std::vector<std::pair<double, double>> sorted = intervals;
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::pair<double, double>> merged;
    for (const auto & interval : sorted) {
        if (!merged.empty() && interval.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, interval.second);
        } else {
            merged.push_back(interval);
        }
    }
    return merged;
}

double busy_time(const std::vector<std::pair<double, double>> & merged) {
    double total = 0.0;
    for (const auto & interval : merged) total += interval.second - interval.first;
    return total;
}

double intersection_time(const std::vector<std::pair<double, double>> & a,
        const std::vector<std::pair<double, double>> & b) {
    double total = 0.0;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        const double lo = std::max(a[i].first, b[j].first);
        const double hi = std::min(a[i].second, b[j].second);
        if (hi > lo) total += hi - lo;
        if (a[i].second < b[j].second) ++i;
        else ++j;
    }
    return total;
}

} // namespace

bool schedule(const std::vector<op> & ops, const config & cfg, timeline & out,
        std::string * error) {
    out = {};
    if (ops.size() > cfg.max_ops) return fail(error, "too many ops");
    if (!std::isfinite(cfg.event_overhead) || cfg.event_overhead < 0.0) {
        return fail(error, "event overhead must be finite and >= 0");
    }
    if (!std::isfinite(cfg.gpu_launch_overhead) || cfg.gpu_launch_overhead < 0.0) {
        return fail(error, "GPU launch overhead must be finite and >= 0");
    }

    // Validate ids and dependencies.
    std::unordered_map<int, size_t> index_of;
    index_of.reserve(ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        if (ops[i].id < 0) return fail(error, "op id must be >= 0");
        if (!index_of.emplace(ops[i].id, i).second) return fail(error, "duplicate op id");
        if (!std::isfinite(ops[i].duration) || ops[i].duration < 0.0) {
            return fail(error, "duration must be finite and >= 0");
        }
    }
    std::vector<std::vector<size_t>> dependents(ops.size());
    std::vector<size_t> in_degree(ops.size(), 0);
    for (size_t i = 0; i < ops.size(); ++i) {
        for (const int dep : ops[i].deps) {
            const auto it = index_of.find(dep);
            if (it == index_of.end()) return fail(error, "unknown dependency");
            dependents[it->second].push_back(i);
            ++in_degree[i];
        }
    }

    // Greedy schedule in deterministic topological order (smallest id first).
    std::vector<uint8_t> done(ops.size(), 0);
    std::vector<double> end_of(ops.size(), 0.0);
    std::vector<size_t> ready;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (in_degree[i] == 0) ready.push_back(i);
    }
    double stream_free[2] = { 0.0, 0.0 };
    size_t processed = 0;
    while (!ready.empty()) {
        size_t pick = 0;
        for (size_t r = 1; r < ready.size(); ++r) {
            if (ops[ready[r]].id < ops[ready[pick]].id) pick = r;
        }
        const size_t i = ready[pick];
        ready.erase(ready.begin() + long(pick));
        const int stream = stream_of(ops[i].dev);
        double start = stream_free[stream];
        for (const int dep : ops[i].deps) {
            const size_t d = index_of[dep];
            const double event = end_of[d] +
                    (ops[d].dev != ops[i].dev ? cfg.event_overhead : 0.0);
            start = std::max(start, event);
        }
        const double occupancy = ops[i].duration +
                (ops[i].dev == device::gpu ? cfg.gpu_launch_overhead : 0.0);
        scheduled_op entry;
        entry.id = ops[i].id;
        entry.dev = ops[i].dev;
        entry.stream = stream;
        entry.start = start;
        entry.end = start + occupancy;
        entry.wait_events = ops[i].deps;
        out.ops.push_back(entry);
        stream_free[stream] = entry.end;
        end_of[i] = entry.end;
        done[i] = 1;
        ++processed;
        for (const size_t next : dependents[i]) {
            if (--in_degree[next] == 0) ready.push_back(next);
        }
    }
    if (processed != ops.size()) {
        out = {};
        return fail(error, "dependency cycle");
    }

    // Timeline statistics.
    std::vector<std::pair<double, double>> intervals[2];
    for (const auto & entry : out.ops) {
        intervals[entry.stream].push_back({ entry.start, entry.end });
        out.makespan = std::max(out.makespan, entry.end);
        out.serial_sum += entry.end - entry.start;
    }
    const auto cpu = merged_intervals(intervals[0]);
    const auto gpu = merged_intervals(intervals[1]);
    out.cpu_busy = busy_time(cpu);
    out.gpu_busy = busy_time(gpu);
    out.cpu_idle = out.makespan - out.cpu_busy;
    out.gpu_idle = out.makespan - out.gpu_busy;
    out.overlap = intersection_time(cpu, gpu);
    out.overlap_fraction = out.makespan > 0.0 ? out.overlap / out.makespan : 0.0;
    return true;
}

bool execute(const timeline & plan, exec_stream streams[2], exec_stats & out,
        std::string * error) {
    out = {};
    if (!streams[0].run || !streams[1].run) return fail(error, "both streams need a run body");

    // The plan must be a topological order: a dependency has to appear before
    // its consumer, otherwise no event can exist when the consumer waits.
    std::unordered_map<int, size_t> index_of;
    index_of.reserve(plan.ops.size());
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        const scheduled_op & entry = plan.ops[i];
        if (entry.id < 0) return fail(error, "op id must be >= 0");
        if (!index_of.emplace(entry.id, i).second) return fail(error, "duplicate op id in timeline");
        if (entry.stream < 0 || entry.stream > 1) return fail(error, "stream out of range");
        if (!std::isfinite(entry.start) || !std::isfinite(entry.end) || entry.end < entry.start) {
            return fail(error, "op times must be finite and ordered");
        }
        for (const int dep : entry.wait_events) {
            if (index_of.find(dep) == index_of.end()) {
                return fail(error, "dependency not scheduled before its consumer");
            }
        }
    }

    std::vector<void *> events(plan.ops.size(), nullptr);
    std::vector<std::pair<double, double>> intervals[2];
    const double t0 = now_seconds();
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        const scheduled_op & entry = plan.ops[i];
        exec_stream & stream = streams[entry.stream];
        for (const int dep : entry.wait_events) {
            const size_t producer_index = index_of.at(dep);
            const scheduled_op & producer = plan.ops[producer_index];
            if (producer.stream == entry.stream) continue; // stream order already covers it
            void * event = events[producer_index];
            if (!event) {
                // Host work is complete by the time the host reaches the
                // consumer; anything else without an event must be drained.
                if (streams[producer.stream].host) continue;
                exec_stream & producer_stream = streams[producer.stream];
                if (!producer_stream.drain) return fail(error, "missing event and no drain on the producer stream");
                producer_stream.drain();
                ++out.drains;
                continue;
            }
            if (stream.host) {
                if (!stream.host_wait) return fail(error, "host stream needs host_wait for GPU dependencies");
                stream.host_wait(event);
                ++out.host_waits;
            } else {
                if (!stream.wait) return fail(error, "non-host stream needs wait for cross-stream dependencies");
                stream.wait(event);
                ++out.waits;
            }
        }
        const double begin = now_seconds();
        stream.run(entry);
        const double end = now_seconds();
        intervals[entry.stream].push_back({ begin, end });
        ++out.ops;
        if (!stream.host && stream.record) {
            events[i] = stream.record(entry.id);
            if (events[i]) ++out.events;
        }
    }
    // Nothing may outlive the plan: wait for every stream to finish.
    for (int s = 0; s < 2; ++s) {
        if (!streams[s].host) {
            if (!streams[s].drain) return fail(error, "non-host stream needs a drain");
            streams[s].drain();
        }
    }
    out.wall = now_seconds() - t0;

    const auto busy0 = merged_intervals(intervals[0]);
    const auto busy1 = merged_intervals(intervals[1]);
    for (const auto & interval : busy0) out.stream_busy[0] += interval.second - interval.first;
    for (const auto & interval : busy1) out.stream_busy[1] += interval.second - interval.first;
    out.overlap = intersection_time(busy0, busy1);
    out.overlap_fraction = out.wall > 0.0 ? out.overlap / out.wall : 0.0;
    return true;
}

} // namespace server_pipeline
