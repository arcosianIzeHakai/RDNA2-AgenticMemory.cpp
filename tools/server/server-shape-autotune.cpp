#include "server-shape-autotune.h"

#include "ggml-backend.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace server_shape_autotune {

table::table(config cfg) : cfg_(cfg) {
    if (cfg_.max_entries == 0 || cfg_.min_samples == 0 || cfg_.max_variants == 0 ||
            !(cfg_.min_improvement >= 0.0 && cfg_.min_improvement < 1.0)) {
        throw std::invalid_argument("invalid shape autotuner configuration");
    }
}

void table::record(const std::string & shape, int variant, double us) {
    if (shape.empty() || variant < 0) throw std::invalid_argument("shape and variant are required");
    if (!std::isfinite(us) || us <= 0.0) throw std::invalid_argument("timing must be finite and positive");
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shapes_.find(shape);
    if (it == shapes_.end()) {
        if (shapes_.size() >= cfg_.max_entries) {
            // Bounded: evict the lexicographically first shape, deterministically.
            shapes_.erase(shapes_.begin());
        }
        it = shapes_.emplace(shape, shape_entry{}).first;
    }
    auto & entry = it->second;
    if (entry.variants.count(variant) == 0 && entry.variants.size() >= cfg_.max_variants) return;
    auto & t = entry.variants[variant];
    t.samples += 1;
    t.total_us += us;
}

int table::best(const std::string & shape) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = shapes_.find(shape);
    if (it == shapes_.end()) return -1;
    auto & entry = it->second;
    // Every contender needs enough samples before any decision is made.
    for (const auto & [variant, t] : entry.variants) {
        (void) variant;
        if (t.samples < cfg_.min_samples) return -1;
    }
    int fastest = -1;
    double fastest_mean = 0.0;
    for (const auto & [variant, t] : entry.variants) {
        const double mean = t.total_us / double(t.samples);
        if (fastest < 0 || mean < fastest_mean) {
            fastest = variant;
            fastest_mean = mean;
        }
    }
    if (entry.chosen < 0) {
        entry.chosen = fastest;
        return fastest;
    }
    const auto current = entry.variants.find(entry.chosen);
    if (current == entry.variants.end()) {
        entry.chosen = fastest;
        return fastest;
    }
    const double current_mean = current->second.total_us / double(current->second.samples);
    // Keep the current variant unless the fastest is clearly better.
    if (fastest_mean < current_mean * (1.0 - cfg_.min_improvement)) entry.chosen = fastest;
    return entry.chosen;
}

double table::mean_us(const std::string & shape, int variant) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = shapes_.find(shape);
    if (it == shapes_.end()) return 0.0;
    const auto v = it->second.variants.find(variant);
    if (v == it->second.variants.end() || v->second.samples == 0) return 0.0;
    return v->second.total_us / double(v->second.samples);
}

size_t table::samples(const std::string & shape, int variant) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = shapes_.find(shape);
    if (it == shapes_.end()) return 0;
    const auto v = it->second.variants.find(variant);
    return v == it->second.variants.end() ? 0 : v->second.samples;
}

size_t table::entries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (const auto & [name, entry] : shapes_) {
        (void) name;
        total += entry.variants.size();
    }
    return total;
}

void table::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    shapes_.clear();
}

namespace {

int hook_select(const char * shape, int n_variants, int default_variant, void * user) {
    auto * tune = static_cast<table *>(user);
    if (tune == nullptr || shape == nullptr || n_variants <= 0) {
        return default_variant;
    }
    const int best = tune->best(shape);
    return best >= 0 && best < n_variants ? best : default_variant;
}

void hook_record(const char * shape, int variant, double us, void * user) {
    auto * tune = static_cast<table *>(user);
    if (tune == nullptr || shape == nullptr) {
        return;
    }
    try {
        tune->record(shape, variant, us);
    } catch (...) {
        // A bad timing never breaks the dispatch.
    }
}

struct hook_owner {
    table instance;
    ggml_shape_autotune_hook hook = { nullptr, nullptr, nullptr };
};

} // namespace

table * install_hook_from_env() {
    static hook_owner owner;
    static table * installed = []() -> table * {
        const char * value = std::getenv("LLAMA_SHAPE_AUTOTUNE");
        if (value == nullptr || std::atoi(value) == 0) {
            return nullptr;
        }
        owner.hook.select = hook_select;
        owner.hook.record = hook_record;
        owner.hook.user   = &owner.instance;
        ggml_shape_autotune_set_hook(&owner.hook);
        return &owner.instance;
    }();
    return installed;
}

} // namespace server_shape_autotune
