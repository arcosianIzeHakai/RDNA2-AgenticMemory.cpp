#include "server-hidden-probes.h"

#include <algorithm>
#include <cmath>

namespace server_hidden_probes {

const char * kind_name(probe_kind value) {
    switch (value) {
        case probe_kind::hallucination:    return "hallucination";
        case probe_kind::loop:             return "loop";
        case probe_kind::tool_need:        return "tool_need";
        case probe_kind::prompt_injection:  return "prompt_injection";
    }
    return "hallucination";
}

bool parse_kind(const std::string & text, probe_kind & out) {
    for (int i = 0; i < static_cast<int>(kind_count); ++i) {
        const auto kind = static_cast<probe_kind>(i);
        if (text == kind_name(kind)) { out = kind; return true; }
    }
    return false;
}

namespace {

double sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

// Keeps the dot product finite for hostile journal values.
double bounded(float value) {
    if (std::isnan(value)) return 0.0;
    return std::max(-1.0e6, std::min(1.0e6, static_cast<double>(value)));
}

} // namespace

bool probe_set::train(probe_kind kind, const std::vector<sample> & samples,
        const config & cfg, std::string * error) {
    size_t positives = 0;
    size_t negatives = 0;
    size_t dim = 0;
    for (const auto & entry : samples) {
        if (entry.hidden.empty()) continue;
        if (dim == 0) dim = entry.hidden.size();
        if (entry.hidden.size() != dim) {
            if (error) *error = "hidden-state dimensions differ inside one probe dataset";
            return false;
        }
        if (entry.positive) ++positives; else ++negatives;
    }
    if (dim == 0) {
        if (error) *error = "no hidden-state samples";
        return false;
    }
    if (dim > cfg.max_dim) {
        if (error) *error = "hidden dimension exceeds the probe bound";
        return false;
    }
    if (positives == 0 || negatives == 0) {
        if (error) *error = "a probe needs both positive and negative samples";
        return false;
    }

    probe trained;
    trained.kind = kind;
    trained.weights.assign(dim, 0.0f);
    trained.bias = 0.0;
    trained.threshold = cfg.threshold;
    trained.positives = positives;
    trained.negatives = negatives;

    const size_t epochs = std::max<size_t>(1, cfg.epochs);
    const double lr = std::max(1e-6, cfg.learning_rate);
    const double l2 = std::max(0.0, cfg.l2);
    const double n = static_cast<double>(samples.size());
    for (size_t epoch = 0; epoch < epochs; ++epoch) {
        std::vector<double> grad(dim, 0.0);
        double grad_bias = 0.0;
        for (const auto & entry : samples) {
            if (entry.hidden.size() != dim) continue;
            double z = trained.bias;
            for (size_t d = 0; d < dim; ++d) z += trained.weights[d] * bounded(entry.hidden[d]);
            const double diff = sigmoid(z) - (entry.positive ? 1.0 : 0.0);
            for (size_t d = 0; d < dim; ++d) grad[d] += diff * bounded(entry.hidden[d]);
            grad_bias += diff;
        }
        for (size_t d = 0; d < dim; ++d) {
            trained.weights[d] -= static_cast<float>(lr * (grad[d] / n + l2 * trained.weights[d]));
        }
        trained.bias -= lr * (grad_bias / n);
    }
    trained.trained = true;

    auto it = std::find_if(probes_.begin(), probes_.end(),
            [&](const probe & p) { return p.kind == kind; });
    if (it == probes_.end()) probes_.push_back(std::move(trained));
    else *it = std::move(trained);
    return true;
}

bool probe_set::predict(probe_kind kind, const std::vector<float> & hidden, prediction & out) const {
    const probe * p = get(kind);
    if (p == nullptr || !p->trained || hidden.size() != p->weights.size()) return false;
    double z = p->bias;
    for (size_t d = 0; d < hidden.size(); ++d) z += p->weights[d] * bounded(hidden[d]);
    out.kind = kind;
    out.probability = sigmoid(z);
    out.risk = out.probability >= p->threshold;
    return true;
}

std::vector<prediction> probe_set::predict_all(const std::vector<float> & hidden) const {
    std::vector<prediction> out;
    for (const auto & p : probes_) {
        prediction pred;
        if (predict(p.kind, hidden, pred)) out.push_back(pred);
    }
    return out;
}

const probe * probe_set::get(probe_kind kind) const {
    for (const auto & p : probes_) if (p.kind == kind) return &p;
    return nullptr;
}

size_t probe_set::size() const { return probes_.size(); }
void probe_set::clear() { probes_.clear(); model_id_.clear(); }

json probe_set::to_json(const std::string & model_id) const {
    json probes = json::array();
    for (const auto & p : probes_) {
        probes.push_back({
            {"kind", kind_name(p.kind)},
            {"weights", p.weights},
            {"bias", p.bias},
            {"threshold", p.threshold},
            {"positives", p.positives},
            {"negatives", p.negatives},
        });
    }
    return json{{"schema", 1}, {"model_id", model_id.empty() ? model_id_ : model_id}, {"probes", probes}};
}

bool probe_set::from_json(const json & value, std::string & error) {
    if (!value.is_object()) { error = "probe set must be an object"; return false; }
    if (value.value("schema", 0) != 1) { error = "unsupported probe set schema"; return false; }
    std::vector<probe> loaded;
    const auto & probes = value.contains("probes") ? value.at("probes") : json::array();
    if (!probes.is_array()) { error = "probes must be an array"; return false; }
    size_t dim = 0;
    for (const auto & entry : probes) {
        if (!entry.is_object()) { error = "probe entry must be an object"; return false; }
        probe p;
        if (!parse_kind(entry.value("kind", std::string()), p.kind)) {
            error = "unknown probe kind";
            return false;
        }
        if (!entry.contains("weights") || !entry.at("weights").is_array()) {
            error = "probe weights must be an array";
            return false;
        }
        for (const auto & w : entry.at("weights")) {
            if (!w.is_number()) { error = "probe weight is not a number"; return false; }
            p.weights.push_back(w.get<float>());
        }
        if (p.weights.empty()) { error = "probe has no weights"; return false; }
        if (dim == 0) dim = p.weights.size();
        if (p.weights.size() != dim) { error = "probes disagree on the hidden dimension"; return false; }
        p.bias = entry.value("bias", 0.0);
        p.threshold = entry.value("threshold", 0.5);
        p.positives = entry.value("positives", size_t(0));
        p.negatives = entry.value("negatives", size_t(0));
        p.trained = true;
        loaded.push_back(std::move(p));
    }
    probes_ = std::move(loaded);
    model_id_ = value.value("model_id", std::string());
    return true;
}

size_t probe_set::train_from_journal(const json & events, const std::string & model_id,
        const config & cfg, std::string * error) {
    if (!events.is_array()) {
        if (error) *error = "journal events must be an array";
        return 0;
    }
    std::vector<std::vector<sample>> by_kind(kind_count);
    size_t skipped = 0;
    for (const auto & event : events) {
        if (!event.is_object()) { ++skipped; continue; }
        const std::string type = event.value("event_type", event.value("type", std::string()));
        if (type != "hidden_probe_sample") continue;
        const json & payload = event.contains("payload") ? event.at("payload") : event;
        if (!payload.is_object()) { ++skipped; continue; }
        if (payload.value("model_id", std::string()) != model_id) continue;
        probe_kind kind;
        if (!parse_kind(payload.value("kind", std::string()), kind)) { ++skipped; continue; }
        if (!payload.contains("hidden") || !payload.at("hidden").is_array()) { ++skipped; continue; }
        sample s;
        for (const auto & v : payload.at("hidden")) {
            if (!v.is_number()) { s.hidden.clear(); break; }
            s.hidden.push_back(v.get<float>());
        }
        if (s.hidden.empty()) { ++skipped; continue; }
        s.positive = payload.value("label", 0) != 0;
        by_kind[static_cast<size_t>(kind)].push_back(std::move(s));
    }
    size_t trained = 0;
    for (size_t i = 0; i < by_kind.size(); ++i) {
        if (by_kind[i].empty()) continue;
        if (train(static_cast<probe_kind>(i), by_kind[i], cfg, nullptr)) ++trained;
    }
    model_id_ = model_id;
    if (trained == 0 && error && !by_kind.empty()) *error = "no probe had both classes";
    if (skipped > 0 && error && error->empty()) *error = std::to_string(skipped) + " sample(s) skipped";
    return trained;
}

json risk_signal::to_json() const {
    return json{
        {"kind", kind_name(kind)},
        {"probability", probability},
        {"risk", risk},
        {"model_id", model_id},
        {"unix_ms", unix_ms},
    };
}

void risk_bus::emit(const risk_signal & signal) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++emitted_;
    if (queue_.size() >= capacity_) {
        queue_.pop_front();
        ++dropped_;
    }
    queue_.push_back(signal);
}

std::vector<risk_signal> risk_bus::drain() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<risk_signal> out(queue_.begin(), queue_.end());
    queue_.clear();
    return out;
}

size_t risk_bus::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
}

json risk_bus::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    json pending = json::array();
    for (const auto & s : queue_) pending.push_back(s.to_json());
    return json{
        {"queued", queue_.size()},
        {"capacity", capacity_},
        {"emitted", emitted_},
        {"dropped", dropped_},
        {"pending", pending},
    };
}

} // namespace server_hidden_probes
