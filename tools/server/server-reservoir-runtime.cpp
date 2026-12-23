#include "server-reservoir-runtime.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace server_reservoir_runtime {

namespace {

uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

} // namespace

config config_from_env() {
    config cfg;
    const char * text = getenv("LLAMA_RESERVOIR");
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "0") == 0) {
        return cfg;
    }
    // "layer=8,units=64,assist=0.05,..."
    std::string list(text);
    size_t start = 0;
    while (start <= list.size()) {
        const size_t comma = list.find(',', start);
        const std::string item = list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const size_t eq = item.find('=');
        if (eq != std::string::npos) {
            const std::string key = item.substr(0, eq);
            const std::string value = item.substr(eq + 1);
            if      (key == "layer")  cfg.layer  = std::atoi(value.c_str());
            else if (key == "units")  cfg.units  = (size_t) std::strtoull(value.c_str(), nullptr, 10);
            else if (key == "assist") cfg.assist = std::atof(value.c_str());
            else if (key == "window") cfg.window = std::atoi(value.c_str());
            else if (key == "warmup") cfg.warmup = std::atoi(value.c_str());
            else if (key == "retrain") cfg.retrain_every = std::atoi(value.c_str());
            else if (key == "history") cfg.history = (size_t) std::strtoull(value.c_str(), nullptr, 10);
            else if (key == "ridge")  cfg.ridge  = std::atof(value.c_str());
            else if (key == "seed")   cfg.seed   = std::strtoull(value.c_str(), nullptr, 10);
            else if (key == "radius") cfg.spectral_radius = std::atof(value.c_str());
            else if (key == "leak")   cfg.leak   = std::atof(value.c_str());
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    cfg.enabled = cfg.layer >= 0 && cfg.assist > 0.0 && cfg.units >= 8;
    return cfg;
}

bool layer_name_matches(const char * tensor_name, int layer) {
    if (tensor_name == nullptr || layer < 0) return false;
    const std::string expected = "kqv_out-" + std::to_string(layer);
    return expected == tensor_name;
}

bool is_copy_token(const std::vector<int32_t> & recent, int32_t token, int window) {
    if (window <= 0) return false;
    const int n = std::min<int>(window, (int) recent.size());
    for (int i = 0; i < n; ++i) {
        if (recent[recent.size() - 1 - i] == token) return true;
    }
    return false;
}

bool steering_allowed(const config & cfg, bool readout_trained, int64_t pairs) {
    return cfg.enabled && readout_trained && pairs >= cfg.warmup && cfg.assist > 0.0;
}

runtime::runtime(config cfg)
    : cfg_(cfg),
      res_(server_reservoir::config{ cfg.units, cfg.spectral_radius, cfg.leak, cfg.input_scale, cfg.seed }) {
}

bool runtime::eval_cb(ggml_tensor * tensor, bool ask, void * user_data) {
    return static_cast<runtime *>(user_data)->eval(tensor, ask);
}

bool runtime::eval(ggml_tensor * tensor, bool ask) {
    if (!cfg_.enabled || tensor == nullptr) {
        return false;
    }
    const bool wanted = layer_name_matches(tensor->name, cfg_.layer) ||
            std::strcmp(tensor->name, "inp_tokens") == 0;
    if (ask) {
        return wanted; // only observe these nodes
    }
    if (!wanted) {
        return true;
    }
    if (std::strcmp(tensor->name, "inp_tokens") == 0) {
        // token ids of this batch, in order: labels for the copy indicator
        if (tensor->type == GGML_TYPE_I32 && tensor->data != nullptr) {
            batch_tokens_.resize(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, batch_tokens_.data(), 0, batch_tokens_.size() * sizeof(int32_t));
        }
    } else {
        observe(tensor);
    }
    return true;
}

void runtime::observe(ggml_tensor * tensor) {
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] <= 0 || ggml_nrows(tensor) <= 0) {
        return;
    }
    const size_t n_embd    = (size_t) tensor->ne[0];
    const size_t n_tokens  = (size_t) ggml_nrows(tensor);
    const size_t row_bytes = n_embd * sizeof(float);
    st.layer_seen = true;

    if (direction_.empty()) {
        uint64_t state = cfg_.seed ^ 0x1242ULL;
        direction_.resize(n_embd);
        double norm2 = 0.0;
        for (auto & value : direction_) {
            state = splitmix64(state);
            value = double(state >> 11) / double(1ULL << 53) * 2.0 - 1.0;
            norm2 += value * value;
        }
        const double norm = std::sqrt(norm2);
        for (auto & value : direction_) value /= norm;
    }
    if (n_embd != direction_.size()) {
        return; // fail closed: the layer width is not the expected embedding size
    }

    std::vector<float> row(n_embd);
    ggml_backend_tensor_get(tensor, row.data(), (n_tokens - 1) * row_bytes, row_bytes);
    st.captures += 1;

    double mean = 0.0;
    for (float value : row) mean += value;
    mean /= double(n_embd);

    const std::vector<double> & state = res_.step(mean);

    // the label is known for the last token of the batch
    if (!batch_tokens_.empty()) {
        const int32_t token = batch_tokens_.back();
        std::vector<int32_t> recent(recent_tokens_.begin(), recent_tokens_.end());
        const double label = is_copy_token(recent, token, cfg_.window) ? 1.0 : 0.0;
        st.copy_labels += label > 0.5 ? 1 : 0;
        train_states_.push_back(state);
        train_targets_.push_back(label);
        if (train_states_.size() > cfg_.history) {
            train_states_.erase(train_states_.begin());
            train_targets_.erase(train_targets_.begin());
        }
        st.tokens += 1;
        pairs_ += 1;
        since_train_ += 1;
        for (int32_t value : batch_tokens_) {
            recent_tokens_.push_back(value);
            while (recent_tokens_.size() > (size_t) std::max(cfg_.window, 1)) recent_tokens_.pop_front();
        }
        batch_tokens_.clear();
    }

    if (since_train_ >= cfg_.retrain_every && train_states_.size() >= (size_t) cfg_.warmup) {
        since_train_ = 0;
        if (readout_.train(train_states_, train_targets_, cfg_.ridge)) {
            st.trains += 1;
        }
    }

    if (steering_allowed(cfg_, readout_.trained(), pairs_)) {
        const double score = readout_.predict(state);
        const double clamped = std::max(0.0, std::min(1.0, score));
        const float strength = (float) (cfg_.assist * clamped);
        if (strength > 0.0f) {
            for (size_t i = 0; i < n_embd; ++i) {
                row[i] += strength * (float) direction_[i];
            }
            ggml_backend_tensor_set(tensor, row.data(), (n_tokens - 1) * row_bytes, row_bytes);
            st.steers += 1;
        }
    }
}

} // namespace server_reservoir_runtime
