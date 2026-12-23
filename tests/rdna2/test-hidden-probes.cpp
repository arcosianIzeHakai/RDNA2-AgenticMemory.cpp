#include "server-hidden-probes.h"

#include <iostream>
#include <stdexcept>

using namespace server_hidden_probes;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::vector<sample> separable(size_t dim, float sign) {
    std::vector<sample> data;
    for (int i = 0; i < 16; ++i) {
        sample positive;
        positive.positive = true;
        positive.hidden.resize(dim);
        sample negative;
        negative.positive = false;
        negative.hidden.resize(dim);
        for (size_t d = 0; d < dim; ++d) {
            const float wobble = static_cast<float>((i * 7 + d * 3) % 5) * 0.01f;
            positive.hidden[d] = sign * 1.0f + wobble;
            negative.hidden[d] = -sign * 1.0f - wobble;
        }
        data.push_back(std::move(positive));
        data.push_back(std::move(negative));
    }
    return data;
}

int main() {
    try {
        CHECK(std::string(kind_name(probe_kind::hallucination)) == "hallucination");
        probe_kind parsed;
        CHECK(parse_kind("prompt_injection", parsed) && parsed == probe_kind::prompt_injection);
        CHECK(!parse_kind("bogus", parsed));

        probe_set probes;
        config cfg;
        cfg.epochs = 400;
        cfg.learning_rate = 0.1;
        std::string error;
        for (int k = 0; k < 4; ++k) {
            CHECK(probes.train(static_cast<probe_kind>(k), separable(4, 1.0f), cfg, &error));
        }
        CHECK(probes.size() == 4);

        prediction pred;
        CHECK(probes.predict(probe_kind::loop, {1.0f, 1.0f, 1.0f, 1.0f}, pred));
        CHECK(pred.risk);
        CHECK(pred.probability > 0.5);
        CHECK(probes.predict(probe_kind::loop, {-1.0f, -1.0f, -1.0f, -1.0f}, pred));
        CHECK(!pred.risk);
        CHECK(pred.probability < 0.5);
        CHECK(probes.predict_all({1.0f, 1.0f, 1.0f, 1.0f}).size() == 4);

        // Wrong dimension never silently scores.
        CHECK(!probes.predict(probe_kind::loop, {1.0f, 1.0f}, pred));
        // Untrained kind is absent.
        probe_set empty;
        CHECK(!empty.predict(probe_kind::loop, {1.0f}, pred));

        // One-class data is refused, never silently biased.
        std::vector<sample> one_class = separable(4, 1.0f);
        for (auto & s : one_class) s.positive = true;
        CHECK(!probes.train(probe_kind::tool_need, one_class, cfg, &error));
        CHECK(error.find("both") != std::string::npos);

        // Inconsistent dimensions inside one dataset are refused.
        std::vector<sample> mixed = separable(4, 1.0f);
        mixed[0].hidden.push_back(0.5f);
        CHECK(!probes.train(probe_kind::tool_need, mixed, cfg, &error));

        // Serialization round trip keeps every trained probe.
        const auto encoded = probes.to_json("qwen2.5-0.5b");
        probe_set restored;
        CHECK(restored.from_json(encoded, error));
        CHECK(restored.size() == probes.size());
        CHECK(restored.predict(probe_kind::hallucination, {1.0f, 1.0f, 1.0f, 1.0f}, pred) && pred.risk);
        CHECK(!restored.from_json({{"schema", 99}}, error));

        // Trainable per model on the runtime journal.
        nlohmann::json journal = nlohmann::json::array();
        for (const auto & s : separable(4, 1.0f)) {
            journal.push_back({
                {"event_type", "hidden_probe_sample"},
                {"payload", {
                    {"model_id", "model-a"},
                    {"kind", "hallucination"},
                    {"label", s.positive ? 1 : 0},
                    {"hidden", s.hidden},
                }},
            });
        }
        // Another model's samples and a malformed sample are ignored/counted.
        journal.push_back({{"event_type", "hidden_probe_sample"},
                {"payload", {{"model_id", "model-b"}, {"kind", "loop"}, {"label", 1},
                             {"hidden", {1.0f, 0.0f, 0.0f, 0.0f}}}}});
        journal.push_back({{"event_type", "hidden_probe_sample"},
                {"payload", {{"model_id", "model-a"}, {"kind", "loop"}, {"label", 1},
                             {"hidden", "not-an-array"}}}});
        probe_set journaled;
        error.clear();
        CHECK(journaled.train_from_journal(journal, "model-a", cfg, &error) == 1);
        CHECK(journaled.size() == 1);
        CHECK(error.find("skipped") != std::string::npos);
        CHECK(journaled.predict(probe_kind::hallucination, {1.0f, 1.0f, 1.0f, 1.0f}, pred) && pred.risk);

        // Out-of-band risk bus is bounded and never blocks.
        risk_bus bus(2);
        for (int i = 0; i < 5; ++i) {
            risk_signal signal;
            signal.kind = probe_kind::loop;
            signal.probability = 0.9;
            signal.risk = true;
            signal.unix_ms = i;
            bus.emit(signal);
        }
        const auto status = bus.status();
        CHECK(status.at("queued").get<size_t>() == 2);
        CHECK(status.at("dropped").get<uint64_t>() == 3);
        const auto drained = bus.drain();
        CHECK(drained.size() == 2);
        CHECK(drained.back().unix_ms == 4);
        CHECK(bus.size() == 0);

        std::cout << "PASS test-hidden-probes checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-hidden-probes checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
