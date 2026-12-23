#include "server-self-trainer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace server_self_trainer {

namespace {

constexpr size_t kMaxFeatures = 1024;
constexpr size_t kMaxHidden   = 1024;
constexpr size_t kMaxRawBytes = 1024 * 1024;

uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

float normal(uint64_t & state) {
    auto uniform = [&state] {
        state = splitmix64(state);
        return (double(state >> 11) + 1.0) / (double(1ULL << 53) + 1.0);
    };
    const double u1 = uniform();
    const double u2 = uniform();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

double sigmoid(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

void validate_config(const config & cfg) {
    if (cfg.features == 0 || cfg.features > kMaxFeatures || cfg.hidden > kMaxHidden ||
            cfg.epochs == 0 || cfg.epochs > 100000 || !(cfg.learning_rate > 0.0f) ||
            !std::isfinite(cfg.learning_rate) || cfg.weight_decay < 0.0f ||
            !std::isfinite(cfg.weight_decay) || cfg.max_pairs == 0 || cfg.max_pairs > 1 << 20) {
        throw std::invalid_argument("invalid self-trainer configuration");
    }
}

weights initialize(const config & cfg) {
    weights w;
    w.features = cfg.features;
    w.hidden   = cfg.hidden;
    w.seed     = cfg.seed;
    uint64_t state = cfg.seed;
    if (cfg.hidden > 0) {
        w.w1.resize(cfg.hidden * cfg.features);
        w.b1.resize(cfg.hidden);
        w.w2.resize(cfg.hidden);
        for (auto & value : w.w1) value = normal(state) * 0.1f;
        for (auto & value : w.b1) value = normal(state) * 0.1f;
    } else {
        w.w2.resize(cfg.features);
    }
    for (auto & value : w.w2) value = normal(state) * 0.1f;
    w.b2 = normal(state) * 0.1f;
    return w;
}

double pair_loss(const weights & w, const training_pair & pair) {
    const double p = std::clamp(double(forward(w, pair.features)), 1e-7, 1.0 - 1e-7);
    const double t = pair.target;
    return -(t * std::log(p) + (1.0 - t) * std::log(1.0 - p));
}

} // namespace

collection collect_pairs(const std::vector<signal> & signals, const config & cfg) {
    validate_config(cfg);
    collection out;
    std::vector<std::string> order;
    std::vector<training_pair> by_key;
    auto index_of = [&](const std::string & key) {
        for (size_t i = 0; i < order.size(); ++i) {
            if (order[i] == key) return i;
        }
        return order.size();
    };
    for (const auto & s : signals) {
        const bool known = s.kind == "tool_call" || s.kind == "acceptance" || s.kind == "eviction";
        if (!known || !std::isfinite(s.first) || !std::isfinite(s.second) ||
                s.first < 0.0 || s.second < 0.0) {
            ++out.filtered;
            continue;
        }
        training_pair pair;
        pair.features.assign(cfg.features, 0.0f);
        if (cfg.features > 0) pair.features[0] = s.kind == "tool_call" ? 1.0f : 0.0f;
        if (cfg.features > 1) pair.features[1] = s.kind == "acceptance" ? 1.0f : 0.0f;
        if (cfg.features > 2) pair.features[2] = s.kind == "eviction" ? 1.0f : 0.0f;
        if (cfg.features > 3) pair.features[3] = float(std::clamp(s.first, 0.0, 1.0));
        if (cfg.features > 4) pair.features[4] = float(std::clamp(s.second, 0.0, 1.0));
        if (cfg.features > 5) pair.features[5] = float(std::clamp(s.first / std::max(1.0, s.second), 0.0, 1.0));
        pair.target = s.outcome ? 1.0f : 0.0f;
        pair.key = s.kind + ":" + std::to_string(s.first) + ":" + std::to_string(s.second);
        pair.source = s.kind;
        const size_t at = index_of(pair.key);
        if (at < order.size()) {
            ++out.duplicates;
            by_key[at] = pair; // the latest recorded outcome wins
            continue;
        }
        if (order.size() >= cfg.max_pairs) {
            ++out.filtered;
            continue;
        }
        order.push_back(pair.key);
        by_key.push_back(std::move(pair));
    }
    out.pairs = std::move(by_key);
    return out;
}

float forward(const weights & w, const std::vector<float> & features) {
    if (features.size() != w.features) throw std::invalid_argument("feature dimension mismatch");
    double logit = double(w.b2);
    if (w.hidden > 0) {
        for (size_t h = 0; h < w.hidden; ++h) {
            double z = w.b1[h];
            for (size_t j = 0; j < w.features; ++j) z += double(w.w1[h * w.features + j]) * features[j];
            logit += double(w.w2[h]) * std::tanh(z);
        }
    } else {
        for (size_t j = 0; j < w.features; ++j) logit += double(w.w2[j]) * features[j];
    }
    return float(sigmoid(logit));
}

double loss(const weights & w, const std::vector<training_pair> & pairs) {
    if (pairs.empty()) return 0.0;
    double total = 0.0;
    for (const auto & pair : pairs) total += pair_loss(w, pair);
    return total / double(pairs.size());
}

weights train(const std::vector<training_pair> & pairs, const config & cfg,
        std::vector<double> * epoch_loss) {
    validate_config(cfg);
    for (const auto & pair : pairs) {
        if (pair.features.size() != cfg.features) throw std::invalid_argument("training pair feature dimension mismatch");
        if (!(pair.target >= 0.0f && pair.target <= 1.0f)) throw std::invalid_argument("training pair target outside [0,1]");
    }
    weights w = initialize(cfg);
    w.examples = pairs.size();
    if (epoch_loss) epoch_loss->clear();
    if (pairs.empty()) return w;

    const size_t F = cfg.features;
    const size_t H = cfg.hidden;
    std::vector<double> m1(w.w1.size(), 0.0), v1(w.w1.size(), 0.0);
    std::vector<double> mb1(w.b1.size(), 0.0), vb1(w.b1.size(), 0.0);
    std::vector<double> m2(w.w2.size(), 0.0), v2(w.w2.size(), 0.0);
    double mb2 = 0.0, vb2 = 0.0;
    const double beta1 = 0.9, beta2 = 0.999;

    for (size_t epoch = 0; epoch < cfg.epochs; ++epoch) {
        std::vector<double> gw1(w.w1.size(), 0.0), gb1(w.b1.size(), 0.0);
        std::vector<double> gw2(w.w2.size(), 0.0);
        double gb2 = 0.0;
        for (const auto & pair : pairs) {
            const auto & x = pair.features;
            const double target = pair.target;
            double p = 0.0;
            if (H > 0) {
                std::vector<double> h(H, 0.0), z(H, 0.0);
                double logit = w.b2;
                for (size_t i = 0; i < H; ++i) {
                    z[i] = w.b1[i];
                    for (size_t j = 0; j < F; ++j) z[i] += double(w.w1[i * F + j]) * x[j];
                    h[i] = std::tanh(z[i]);
                    logit += double(w.w2[i]) * h[i];
                }
                p = sigmoid(logit);
                const double d = p - target;
                for (size_t i = 0; i < H; ++i) {
                    gw2[i] += d * h[i];
                    const double dz = d * double(w.w2[i]) * (1.0 - h[i] * h[i]);
                    gb1[i] += dz;
                    for (size_t j = 0; j < F; ++j) gw1[i * F + j] += dz * x[j];
                }
                gb2 += d;
            } else {
                double logit = w.b2;
                for (size_t j = 0; j < F; ++j) logit += double(w.w2[j]) * x[j];
                p = sigmoid(logit);
                const double d = p - target;
                for (size_t j = 0; j < F; ++j) gw2[j] += d * x[j];
                gb2 += d;
            }
        }
        const double n = double(pairs.size());
        const double b1_pow = std::pow(beta1, double(epoch + 1));
        const double b2_pow = std::pow(beta2, double(epoch + 1));
        auto adam = [&](std::vector<float> & param, const std::vector<double> & grad,
                std::vector<double> & m, std::vector<double> & v) {
            for (size_t i = 0; i < param.size(); ++i) {
                const double g = grad[i] / n + double(cfg.weight_decay) * param[i];
                m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                const double mh = m[i] / (1.0 - b1_pow);
                const double vh = v[i] / (1.0 - b2_pow);
                param[i] = float(double(param[i]) - double(cfg.learning_rate) * mh / (std::sqrt(vh) + 1e-8));
            }
        };
        adam(w.w1, gw1, m1, v1);
        adam(w.b1, gb1, mb1, vb1);
        adam(w.w2, gw2, m2, v2);
        {
            const double g = gb2 / n;
            mb2 = beta1 * mb2 + (1.0 - beta1) * g;
            vb2 = beta2 * vb2 + (1.0 - beta2) * g * g;
            const double mh = mb2 / (1.0 - b1_pow);
            const double vh = vb2 / (1.0 - b2_pow);
            w.b2 = float(double(w.b2) - double(cfg.learning_rate) * mh / (std::sqrt(vh) + 1e-8));
        }
        if (epoch_loss) epoch_loss->push_back(loss(w, pairs));
    }
    return w;
}

std::string serialize(const weights & w) {
    return nlohmann::json{
        {"schema", "self_trainer_weights_v1"},
        {"features", w.features},
        {"hidden", w.hidden},
        {"w1", w.w1},
        {"b1", w.b1},
        {"w2", w.w2},
        {"b2", w.b2},
        {"examples", w.examples},
        {"seed", w.seed},
    }.dump(2) + "\n";
}

bool deserialize(const std::string & raw, weights & out, std::string & error) {
    error.clear();
    out = weights{};
    if (raw.size() > kMaxRawBytes) {
        error = "the weights document exceeds the byte bound";
        return false;
    }
    try {
        std::vector<std::set<std::string>> objects;
        const auto document = nlohmann::json::parse(raw, [&](int depth, nlohmann::json::parse_event_t event, nlohmann::json & value) {
            if (depth > 16) throw std::runtime_error("weights JSON nesting exceeds the limit");
            if (event == nlohmann::json::parse_event_t::object_start) objects.emplace_back();
            if (event == nlohmann::json::parse_event_t::key) {
                if (objects.empty() || !objects.back().insert(value.get<std::string>()).second) {
                    throw std::runtime_error("duplicate key in the weights document");
                }
            }
            if (event == nlohmann::json::parse_event_t::object_end) objects.pop_back();
            return true;
        });
        if (!document.is_object()) throw std::runtime_error("the weights document must be an object");
        if (document.value("schema", std::string()) != "self_trainer_weights_v1") {
            throw std::runtime_error("unsupported weights schema");
        }
        out.features = document.at("features").get<size_t>();
        out.hidden   = document.at("hidden").get<size_t>();
        out.examples = document.at("examples").get<size_t>();
        out.seed     = document.at("seed").get<uint64_t>();
        if (out.features == 0 || out.features > kMaxFeatures || out.hidden > kMaxHidden ||
                out.examples > (size_t(1) << 32)) {
            throw std::runtime_error("weights dimensions are out of range");
        }
        auto read_vector = [&](const char * key, size_t expected) {
            const auto & node = document.at(key);
            if (!node.is_array() || node.size() != expected) throw std::runtime_error(std::string(key) + " has the wrong length");
            std::vector<float> values;
            values.reserve(expected);
            for (const auto & item : node) {
                if (!item.is_number()) throw std::runtime_error(std::string(key) + " holds a non-number");
                const float value = item.get<float>();
                if (!std::isfinite(value)) throw std::runtime_error(std::string(key) + " holds a non-finite value");
                values.push_back(value);
            }
            return values;
        };
        out.w1 = read_vector("w1", out.hidden * out.features);
        out.b1 = read_vector("b1", out.hidden);
        out.w2 = read_vector("w2", out.hidden > 0 ? out.hidden : out.features);
        out.b2 = document.at("b2").get<float>();
        if (!std::isfinite(out.b2)) throw std::runtime_error("b2 is not finite");
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        out = weights{};
        return false;
    }
}

bool save(const std::string & path, const weights & w, std::string & error) {
    error.clear();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "the weights file cannot be written";
        return false;
    }
    const std::string raw = serialize(w);
    out.write(raw.data(), std::streamsize(raw.size()));
    if (!out) {
        error = "the weights file write failed";
        return false;
    }
    return true;
}

bool load(const std::string & path, weights & out, std::string & error) {
    error.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "the weights file cannot be read";
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return deserialize(raw, out, error);
}

bool train_dataset(const std::string & dataset_path, const std::string & adapter_out,
        const config & cfg, nlohmann::json & report, std::string & error) {
    error.clear();
    report = nlohmann::json::object();
    std::ifstream in(dataset_path, std::ios::binary);
    if (!in) {
        error = "the verified dataset cannot be read";
        return false;
    }
    // Bounded read: the loop caps the rows it exports, but the file is re-read
    // here as untrusted input.
    constexpr size_t kMaxDatasetBytes = 16 * 1024 * 1024;
    std::vector<signal> signals;
    size_t rows = 0, rejected = 0, bytes = 0;
    std::string line;
    while (std::getline(in, line)) {
        bytes += line.size() + 1;
        if (bytes > kMaxDatasetBytes) {
            error = "the verified dataset exceeds the byte bound";
            return false;
        }
        if (line.empty()) continue;
        ++rows;
        nlohmann::json row;
        try {
            row = nlohmann::json::parse(line);
        } catch (...) {
            ++rejected;
            continue;
        }
        std::string human, gpt;
        if (row.contains("conversations") && row.at("conversations").is_array()) {
            for (const auto & turn : row.at("conversations")) {
                const std::string from = turn.value("from", std::string());
                const std::string value = turn.value("value", std::string());
                if (from == "human") human = value;
                else if (from == "gpt") gpt = value;
            }
        }
        if (!row.value("verified", false) || human.empty() || gpt.empty()) {
            ++rejected;
            continue;
        }
        signal s;
        s.kind = "tool_call"; // one verified agent trajectory
        s.outcome = true;
        s.first = std::min(1.0, double(human.size()) / 4096.0);
        s.second = std::min(1.0, double(gpt.size()) / 4096.0);
        signals.push_back(std::move(s));
    }
    const auto collected = collect_pairs(signals, cfg);
    if (collected.pairs.empty()) {
        error = "no verified training pairs were collected";
        return false;
    }
    std::vector<double> epoch_loss;
    const weights w = train(collected.pairs, cfg, &epoch_loss);
    const std::string raw = serialize(w);
    uint64_t fingerprint = 0xcbf29ce484222325ULL;
    for (const unsigned char c : raw) {
        fingerprint = (fingerprint ^ c) * 0x100000001b3ULL;
    }
    // Atomic handoff: the temp file is renamed only after the bytes verify.
    const std::string temporary = adapter_out + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "the adapter handoff cannot be written";
            return false;
        }
        out.write(raw.data(), std::streamsize(raw.size()));
        if (!out) {
            std::error_code ec;
            std::filesystem::remove(temporary, ec);
            error = "the adapter handoff write failed";
            return false;
        }
    }
    weights check;
    std::string check_error;
    if (!load(temporary, check, check_error)) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        error = "the written adapter does not validate: " + check_error;
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(temporary, adapter_out, ec);
    if (ec) {
        std::filesystem::remove(temporary, ec);
        error = "the adapter handoff rename failed";
        return false;
    }
    report = nlohmann::json{
        {"schema", "self_training_trainer_report_v1"},
        {"dataset_path", dataset_path},
        {"rows", rows},
        {"rejected_rows", rejected},
        {"pairs", collected.pairs.size()},
        {"filtered", collected.filtered},
        {"duplicates", collected.duplicates},
        {"epochs", cfg.epochs},
        {"initial_loss", epoch_loss.empty() ? 0.0 : epoch_loss.front()},
        {"final_loss", epoch_loss.empty() ? 0.0 : epoch_loss.back()},
        {"features", w.features},
        {"hidden", w.hidden},
        {"weight_hash", std::to_string(fingerprint)}, // FNV-1a 64 over the serialized weights
    };
    // The report rides beside the adapter for the loop to pick up (best
    // effort: the adapter is already committed).
    {
        const std::string report_path = adapter_out + ".report.json";
        const std::string report_tmp = report_path + ".tmp";
        std::ofstream out(report_tmp, std::ios::binary | std::ios::trunc);
        if (out) {
            out << report.dump(2) << "\n";
            out.close();
            std::filesystem::rename(report_tmp, report_path, ec);
            if (ec) std::filesystem::remove(report_tmp, ec);
        }
    }
    return true;
}

} // namespace server_self_trainer
