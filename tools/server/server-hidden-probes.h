#pragma once
// 1150/1151 - Hidden-state probes.
//
// A linear probe is a tiny logistic model over one hidden-state vector. Four
// probes are trained per model: hallucination, loop, tool-need and
// prompt-injection. They reuse the 1153 prefill hook: the runtime already
// captures the last prompt token's hidden state through
// llama_get_embeddings_layer_inp, so probing costs one dot product per kind and
// no extra forward pass.
//
// Risk signals are emitted out of band: a bounded queue the caller drains
// after the request. Nothing is written into the prompt and nothing changes
// sampling; a caller may retrieve evidence, ask a tool or abstain based on a
// high-risk reading.
//
// Probes are trainable per model on the runtime's journal: ledger events of
// type `hidden_probe_sample` carry {model_id, kind, label, hidden}. The
// trainer is deterministic gradient descent with an L2 penalty and bounded
// dimensions, so the same journal always produces the same weights.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace server_hidden_probes {

using json = nlohmann::json;

enum class probe_kind {
    hallucination,
    loop,
    tool_need,
    prompt_injection,
};

const char * kind_name(probe_kind value);
bool parse_kind(const std::string & text, probe_kind & out);
constexpr size_t kind_count = 4;

struct sample {
    std::vector<float> hidden;
    bool positive = false;
};

struct config {
    size_t epochs = 200;
    double learning_rate = 0.05;
    double l2 = 1e-3;
    double threshold = 0.5;
    size_t max_dim = 8192;
};

struct probe {
    probe_kind         kind = probe_kind::hallucination;
    std::vector<float> weights;
    double             bias = 0.0;
    double             threshold = 0.5;
    size_t             positives = 0;
    size_t             negatives = 0;
    bool               trained = false;
};

struct prediction {
    probe_kind kind = probe_kind::hallucination;
    double     probability = 0.0;
    bool       risk = false;
};

class probe_set {
public:
    // Trains one probe. All samples must share the hidden dimension; at least
    // one positive and one negative sample are required (a one-class probe is
    // refused, never silently biased). Returns false with the reason.
    bool train(probe_kind kind, const std::vector<sample> & samples,
            const config & cfg, std::string * error = nullptr);

    bool predict(probe_kind kind, const std::vector<float> & hidden, prediction & out) const;
    std::vector<prediction> predict_all(const std::vector<float> & hidden) const;

    const probe * get(probe_kind kind) const;
    size_t size() const;
    void clear();

    json to_json(const std::string & model_id) const;
    bool from_json(const json & value, std::string & error);

    // Reads `hidden_probe_sample` events for one model from the runtime
    // journal and trains every kind that has both classes. Returns the number
    // of probes trained. Bad samples are counted and skipped, never fatal.
    size_t train_from_journal(const json & events, const std::string & model_id,
            const config & cfg, std::string * error = nullptr);

private:
    std::vector<probe> probes_;
    std::string       model_id_;
};

struct risk_signal {
    probe_kind  kind = probe_kind::hallucination;
    double      probability = 0.0;
    bool        risk = false;
    std::string model_id;
    int64_t     unix_ms = 0;

    json to_json() const;
};

// Bounded out-of-band signal queue. Never blocks the caller.
class risk_bus {
public:
    explicit risk_bus(size_t capacity = 1024) : capacity_(capacity ? capacity : 1) {}
    void emit(const risk_signal & signal);
    std::vector<risk_signal> drain();
    size_t size() const;
    json status() const;

private:
    mutable std::mutex mutex_;
    std::deque<risk_signal> queue_;
    size_t capacity_ = 1024;
    uint64_t emitted_ = 0;
    uint64_t dropped_ = 0;
};

} // namespace server_hidden_probes
