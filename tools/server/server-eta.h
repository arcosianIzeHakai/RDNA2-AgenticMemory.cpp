#pragma once
// 1209 - calibrated, honest ETA and progress estimates.
//
// Header-only so both the server translation units and the CPU tests can use
// it without new build targets. The estimator is deliberately conservative:
// an estimate is only produced after enough measured samples, a wide spread
// widens the bounds instead of pretending precision, and unavailable numbers
// are omitted from JSON rather than serialized as a fake zero.

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace server_eta {

struct estimate;

// EWMA of measured tokens/ms plus a relative spread (stddev / mean).
class rate_estimator {
public:
    static constexpr int64_t min_samples = 3;
    static constexpr int64_t min_tokens  = 64;
    static constexpr double  alpha       = 0.25;

    // Runtime-configured calibration floor. Defaults are the constants above;
    // the eta_progress feature patches them per request.
    void configure(int64_t samples_floor, int64_t tokens_floor) {
        min_samples_ = std::max<int64_t>(1, samples_floor);
        min_tokens_  = std::max<int64_t>(1, tokens_floor);
    }

    void observe(int64_t tokens, int64_t elapsed_ms) {
        if (tokens <= 0 || elapsed_ms <= 0) return;
        const double sample = double(tokens) / double(elapsed_ms); // tokens per ms
        if (samples_ == 0) {
            rate_     = sample;
            variance_ = 0.0;
        } else {
            const double diff = sample - rate_;
            rate_     += alpha * diff;
            variance_  = (1.0 - alpha) * (variance_ + alpha * diff * diff);
        }
        ++samples_;
        tokens_ += tokens;
    }

    void reset() {
        samples_  = 0;
        tokens_   = 0;
        rate_     = 0.0;
        variance_ = 0.0;
    }

    bool calibrated() const {
        return samples_ >= min_samples_ && tokens_ >= min_tokens_ && rate_ > 0.0;
    }

    double tokens_per_second() const { return rate_ * 1000.0; }

    double spread() const {
        if (rate_ <= 0.0) return 1.0;
        return std::sqrt(std::max(0.0, variance_)) / rate_;
    }

    int64_t samples() const { return samples_; }
    int64_t observed_tokens() const { return tokens_; }

    // Convenience overload defined after `estimate` below.
    estimate project(int64_t tokens_done, int64_t tokens_remaining, int64_t elapsed_ms = 0) const;

private:
    int64_t samples_  = 0;
    int64_t tokens_   = 0;
    int64_t min_samples_ = min_samples;
    int64_t min_tokens_  = min_tokens;
    double  rate_     = 0.0;
    double  variance_ = 0.0;
};

struct estimate {
    bool available = false;
    std::string source = "uncalibrated"; // "measured" | "queue" | "uncalibrated"
    int64_t elapsed_ms      = 0;
    int64_t eta_ms          = 0;
    int64_t low_ms          = 0;
    int64_t high_ms         = 0;
    double  confidence      = 0.0;
    double  tokens_per_second = 0.0;
    int64_t tokens_done     = 0;
    int64_t tokens_remaining = 0;
};

inline estimate project(const rate_estimator & rate, int64_t tokens_done, int64_t tokens_remaining,
        int64_t elapsed_ms = 0) {
    estimate out;
    out.source           = "uncalibrated";
    out.elapsed_ms       = std::max<int64_t>(0, elapsed_ms);
    out.tokens_done      = std::max<int64_t>(0, tokens_done);
    out.tokens_remaining = std::max<int64_t>(0, tokens_remaining);
    if (!rate.calibrated()) return out; // no fake numbers before calibration

    out.available         = true;
    out.source            = "measured";
    out.tokens_per_second = rate.tokens_per_second();
    const double ms_per_token = 1000.0 / std::max(1e-9, out.tokens_per_second);
    const double eta = double(out.tokens_remaining) * ms_per_token;
    out.eta_ms = std::max<int64_t>(0, (int64_t) std::llround(eta));

    // Widen with spread, never below +/-10%. Clamp so low <= eta <= high and
    // nothing can be negative.
    const double widen = std::max(0.1, 1.5 * std::max(0.0, rate.spread()));
    out.low_ms  = std::max<int64_t>(0, (int64_t) std::floor(eta * std::max(0.0, 1.0 - widen)));
    out.high_ms = std::max<int64_t>(0, (int64_t) std::ceil(eta * (1.0 + widen)));
    out.low_ms  = std::min(out.low_ms, out.eta_ms);
    out.high_ms = std::max(out.high_ms, out.eta_ms);

    // Confidence grows with samples and shrinks with spread.
    const double sample_factor = std::min(1.0, double(rate.samples()) / 8.0);
    const double spread_factor = 1.0 / (1.0 + std::max(0.0, rate.spread()));
    out.confidence = std::clamp(sample_factor * spread_factor, 0.0, 1.0);
    return out;
}

inline estimate rate_estimator::project(int64_t tokens_done, int64_t tokens_remaining,
        int64_t elapsed_ms) const {
    return server_eta::project(*this, tokens_done, tokens_remaining, elapsed_ms);
}

struct queue_estimate {
    bool available = false;
    int position = 0;
    int64_t wait_ms = 0;
    int64_t low_ms  = 0;
    int64_t high_ms = 0;
};

// wait = running work + every known queued request. When fewer queued
// expectations are known than there are queued positions, the upper bound is
// widened by one average entry per unknown instead of pretending certainty.
inline queue_estimate estimate_queue(int position, int64_t running_remaining_ms,
        const std::vector<int64_t> & queued_expected_ms) {
    queue_estimate out;
    out.position = std::max(0, position);
    int64_t known = std::max<int64_t>(0, running_remaining_ms);
    for (const int64_t expected : queued_expected_ms) {
        known += std::max<int64_t>(0, expected);
    }
    if (known <= 0) return out;

    out.available = true;
    out.wait_ms   = known;
    out.low_ms    = known;
    out.high_ms   = known;
    const int64_t unknown = int64_t(out.position) - int64_t(queued_expected_ms.size());
    if (unknown > 0) {
        const int64_t per_entry = known / std::max<int64_t>(1, int64_t(out.position));
        out.high_ms = known + unknown * per_entry;
    }
    return out;
}

// Unavailable estimates keep only availability/source/position so clients can
// never mistake an omitted number for a measured zero.
inline nlohmann::json to_json(const estimate & e) {
    nlohmann::json out = {{"available", e.available}, {"source", e.source}};
    if (!e.available) return out;
    out["elapsed_ms"]         = e.elapsed_ms;
    out["eta_ms"]             = e.eta_ms;
    out["low_ms"]             = e.low_ms;
    out["high_ms"]            = e.high_ms;
    out["confidence"]         = e.confidence;
    out["tokens_per_second"]   = e.tokens_per_second;
    out["tokens_done"]        = e.tokens_done;
    out["tokens_remaining"]   = e.tokens_remaining;
    return out;
}

inline nlohmann::json to_json(const queue_estimate & q) {
    nlohmann::json out = {{"available", q.available}, {"position", q.position}};
    if (!q.available) return out;
    out["wait_ms"] = q.wait_ms;
    out["low_ms"]  = q.low_ms;
    out["high_ms"] = q.high_ms;
    return out;
}

// One slot's published measurement, as the model thread snapshots it: the HTTP
// thread never reads live slot fields. Decode and prefill stay separate - a
// prompt-processing rate is never mixed into the decode estimate.
struct slot_sample {
    bool    decode_calibrated = false;
    int64_t decode_samples = 0;
    double  decode_tokens_per_second = 0.0;
    int64_t remaining_tokens = -1;
    bool    prefill_calibrated = false;
    double  prefill_tokens_per_second = 0.0;
};

// Status projection for GET /v1/runtime/status: the queue estimate from the
// measured slots plus the best measured decode and prefill rates. Unmeasured
// values serialize as null, never as a fake zero.
inline nlohmann::json status(const std::vector<slot_sample> & slots, size_t queued_tasks,
        double mean_request_ms) {
    int64_t running_remaining_ms = 0;
    bool    running_known = false;
    int64_t best_samples = 0;
    double  best_tokens_per_second = 0.0;
    double  best_prefill_tokens_per_second = 0.0;
    for (const auto & item : slots) {
        if (item.prefill_calibrated) {
            best_prefill_tokens_per_second = std::max(best_prefill_tokens_per_second,
                    item.prefill_tokens_per_second);
        }
        if (!item.decode_calibrated) continue;
        if (best_samples == 0 || item.decode_samples > best_samples) {
            best_samples = item.decode_samples;
            best_tokens_per_second = item.decode_tokens_per_second;
        }
        const int64_t remaining = item.remaining_tokens;
        if (remaining <= 0) continue;
        const double ms_per_token = 1000.0 / std::max(1e-9, item.decode_tokens_per_second);
        const int64_t ms = int64_t(std::llround(double(remaining) * ms_per_token));
        running_remaining_ms = running_known ? std::min(running_remaining_ms, ms) : ms;
        running_known = true;
    }
    std::vector<int64_t> queued_expected;
    if (mean_request_ms > 0.0) {
        queued_expected.assign(queued_tasks, int64_t(std::llround(mean_request_ms)));
    }
    const auto queue = estimate_queue(int(queued_tasks), running_remaining_ms, queued_expected);
    nlohmann::json out = nlohmann::json::object();
    out["queue"] = to_json(queue);
    out["decode_tokens_per_second"] = best_tokens_per_second > 0.0
            ? nlohmann::json(best_tokens_per_second) : nlohmann::json(nullptr);
    out["prefill_tokens_per_second"] = best_prefill_tokens_per_second > 0.0
            ? nlohmann::json(best_prefill_tokens_per_second) : nlohmann::json(nullptr);
    out["mean_request_ms"] = mean_request_ms > 0.0
            ? nlohmann::json(mean_request_ms) : nlohmann::json(nullptr);
    return out;
}

} // namespace server_eta
