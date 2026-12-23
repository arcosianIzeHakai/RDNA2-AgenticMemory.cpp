#include "server-eta.h"

#include <iostream>
#include <stdexcept>

using nlohmann::json;
using namespace server_eta;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        // No estimate before calibration - and no fake numeric fields.
        rate_estimator rate;
        CHECK(!rate.calibrated());
        CHECK(rate.spread() == 1.0);
        estimate early = project(rate, 10, 90, 500);
        CHECK(!early.available);
        CHECK(early.source == "uncalibrated");
        CHECK(early.eta_ms == 0);
        json early_json = to_json(early);
        CHECK(early_json["available"] == false);
        CHECK(early_json["source"] == "uncalibrated");
        CHECK(!early_json.contains("eta_ms"));
        CHECK(!early_json.contains("low_ms"));
        CHECK(!early_json.contains("high_ms"));
        CHECK(!early_json.contains("tokens_per_second"));

        // Two samples are not enough even with many tokens.
        rate.observe(64, 200);
        rate.observe(64, 200);
        CHECK(!rate.calibrated());
        // A third sample calibrates.
        rate.observe(64, 200);
        CHECK(rate.calibrated());
        CHECK(rate.samples() == 3);
        CHECK(rate.observed_tokens() == 192);
        CHECK(rate.tokens_per_second() > 0.0);

        // Bound ordering: low <= eta <= high, none negative.
        estimate mid = project(rate, 192, 100, 600);
        CHECK(mid.available);
        CHECK(rate.project(192, 100, 600).eta_ms == mid.eta_ms); // member overload
        CHECK(mid.source == "measured");
        CHECK(mid.eta_ms >= 0);
        CHECK(mid.low_ms >= 0);
        CHECK(mid.low_ms <= mid.eta_ms);
        CHECK(mid.eta_ms <= mid.high_ms);
        CHECK(mid.confidence >= 0.0 && mid.confidence <= 1.0);
        CHECK(mid.tokens_done == 192);
        CHECK(mid.tokens_remaining == 100);
        CHECK(mid.tokens_per_second > 0.0);
        const json mid_json = to_json(mid);
        CHECK(mid_json["available"] == true);
        CHECK(mid_json["source"] == "measured");
        CHECK(mid_json["low_ms"].get<int64_t>() <= mid_json["eta_ms"].get<int64_t>());
        CHECK(mid_json["eta_ms"].get<int64_t>() <= mid_json["high_ms"].get<int64_t>());

        // Monotone decreasing remaining time at a steady rate.
        int64_t previous = project(rate, 0, 1000).eta_ms;
        CHECK(previous > 0);
        for (int64_t remaining = 900; remaining >= 100; remaining -= 100) {
            const int64_t eta = project(rate, 1000 - remaining, remaining).eta_ms;
            CHECK(eta <= previous);
            previous = eta;
        }
        CHECK(project(rate, 100, 0).eta_ms == 0);

        // An absurd observation must not produce a negative or collapsed ETA.
        rate.observe(1, 1000000);
        CHECK(rate.calibrated()); // still calibrated, just less confident
        const estimate after_outlier = project(rate, 200, 500);
        CHECK(after_outlier.available);
        CHECK(after_outlier.eta_ms >= 0);
        CHECK(after_outlier.low_ms >= 0);
        CHECK(after_outlier.low_ms <= after_outlier.eta_ms);
        CHECK(after_outlier.eta_ms <= after_outlier.high_ms);
        CHECK(after_outlier.eta_ms > 0); // 500 tokens cannot take zero time
        CHECK(after_outlier.confidence <= mid.confidence + 1e-9);

        // Reset drops calibration.
        rate.reset();
        CHECK(!rate.calibrated());
        CHECK(!project(rate, 0, 10).available);

        // The calibration floor is configurable (eta_progress feature):
        // min_samples and min_tokens are both honored, and values below one
        // are clamped instead of disabling calibration.
        rate_estimator tuned;
        tuned.configure(5, 600);
        for (int i = 0; i < 5; ++i) tuned.observe(100, 100);
        CHECK(tuned.samples() == 5);
        CHECK(!tuned.calibrated()); // 500 observed tokens < 600
        tuned.observe(200, 100);
        CHECK(tuned.calibrated());
        rate_estimator loose;
        loose.configure(0, 0); // clamped to 1/1
        loose.observe(1, 1);
        CHECK(loose.calibrated());

        // Queue estimate sums running + queued work.
        queue_estimate queue = estimate_queue(2, 500, {300, 200});
        CHECK(queue.available);
        CHECK(queue.position == 2);
        CHECK(queue.wait_ms == 1000);
        CHECK(queue.low_ms == 1000);
        CHECK(queue.high_ms == 1000);
        const json queue_json = to_json(queue);
        CHECK(queue_json["available"] == true);
        CHECK(queue_json["wait_ms"] == 1000);

        // Unknown queued entries widen only the upper bound.
        queue = estimate_queue(3, 400, {200});
        CHECK(queue.available);
        CHECK(queue.wait_ms == 600);
        CHECK(queue.high_ms >= queue.wait_ms);
        CHECK(queue.low_ms <= queue.wait_ms);

        // No known work: unavailable, and serialization omits wait numbers.
        queue = estimate_queue(5, 0, {});
        CHECK(!queue.available);
        CHECK(queue.position == 5);
        const json empty_queue = to_json(queue);
        CHECK(empty_queue["available"] == false);
        CHECK(empty_queue["position"] == 5);
        CHECK(!empty_queue.contains("wait_ms"));
        CHECK(!empty_queue.contains("low_ms"));
        CHECK(!empty_queue.contains("high_ms"));

        // Negative inputs are clamped, never propagated.
        queue = estimate_queue(-3, -100, {-50});
        CHECK(queue.position == 0);
        CHECK(!queue.available);

        // Status projection (the /v1/runtime/status "eta" section): unmeasured
        // values are null, never a fake zero.
        {
            const json empty = status(std::vector<slot_sample>{}, 0, 0.0);
            CHECK(empty["queue"]["available"] == false);
            CHECK(empty["decode_tokens_per_second"].is_null());
            CHECK(empty["prefill_tokens_per_second"].is_null());
            CHECK(empty["mean_request_ms"].is_null());

            slot_sample decode;
            decode.decode_calibrated = true;
            decode.decode_samples = 4;
            decode.decode_tokens_per_second = 50.0; // 20 ms per token
            decode.remaining_tokens = 100;
            slot_sample prefill;
            prefill.prefill_calibrated = true;
            prefill.prefill_tokens_per_second = 400.0;
            slot_sample unmeasured; // never surfaces a rate
            const json projected = status(std::vector<slot_sample>{decode, prefill, unmeasured}, 0, 0.0);
            CHECK(projected["queue"]["available"] == true);
            CHECK(projected["queue"]["wait_ms"] == 2000); // 100 tokens at 20 ms
            CHECK(projected["decode_tokens_per_second"] == 50.0);
            CHECK(projected["prefill_tokens_per_second"] == 400.0); // separate measured rate
            CHECK(projected["mean_request_ms"].is_null());

            // A queued request adds the measured mean request time.
            const json queued = status(std::vector<slot_sample>{decode}, 2, 500.0);
            CHECK(queued["queue"]["wait_ms"] == 2000 + 1000);
            CHECK(queued["mean_request_ms"] == 500.0);

            // Several slots: the largest sample count wins the decode rate and
            // the shortest remaining work bounds the wait.
            slot_sample second = decode;
            second.decode_samples = 9;
            second.decode_tokens_per_second = 100.0; // 10 ms per token
            second.remaining_tokens = 50;            // 500 ms
            const json merged = status(std::vector<slot_sample>{decode, second}, 0, 0.0);
            CHECK(merged["decode_tokens_per_second"] == 100.0);
            CHECK(merged["queue"]["wait_ms"] == 500);

            // An uncalibrated prefill rate is never surfaced.
            slot_sample warming;
            warming.prefill_tokens_per_second = 900.0; // measured but not calibrated
            CHECK(status(std::vector<slot_sample>{warming}, 0, 0.0)["prefill_tokens_per_second"].is_null());
        }

        std::cout << "PASS eta_estimator checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL eta_estimator checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
