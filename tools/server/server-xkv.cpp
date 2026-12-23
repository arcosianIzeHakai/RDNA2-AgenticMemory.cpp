#include "server-xkv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// 1119 xKV reference consumer. The sharing plan and callback math live in
// src/llama-xkv.cpp now; this file keeps the shared store and the attention
// reader that proves a member layer reads its group's buffer exactly.

namespace server_xkv {

bool shared_kv_store::init(const plan & sharing, size_t head_dim, std::string * error) {
    if (sharing.group_of.empty()) {
        if (error) *error = "empty plan";
        return false;
    }
    if (head_dim == 0) {
        if (error) *error = "no head_dim";
        return false;
    }
    head_dim_ = head_dim;
    group_of_ = sharing.group_of;
    buffers_.assign(sharing.groups(), {});
    return true;
}

bool shared_kv_store::append(size_t group, const std::vector<float> & k, const std::vector<float> & v,
        std::string * error) {
    if (group >= buffers_.size()) {
        if (error) *error = "group out of range";
        return false;
    }
    if (k.size() != head_dim_ || v.size() != head_dim_) {
        if (error) *error = "row width mismatch";
        return false;
    }
    buffers_[group].push_back(kv_row{ k, v });
    return true;
}

const std::vector<kv_row> * shared_kv_store::view(size_t layer) const {
    if (layer >= group_of_.size()) return nullptr;
    const size_t group = group_of_[layer];
    if (group >= buffers_.size()) return nullptr;
    return &buffers_[group];
}

size_t shared_kv_store::group_rows(size_t group) const {
    return group < buffers_.size() ? buffers_[group].size() : 0;
}

size_t shared_kv_store::group_size(size_t group) const {
    size_t count = 0;
    for (const size_t g : group_of_) {
        if (g == group) ++count;
    }
    return count;
}

size_t shared_kv_store::shared_bytes() const {
    size_t bytes = 0;
    for (const auto & buffer : buffers_) {
        bytes += buffer.size() * 2 * head_dim_ * sizeof(float);
    }
    return bytes;
}

size_t shared_kv_store::per_layer_bytes() const {
    size_t bytes = 0;
    for (size_t g = 0; g < buffers_.size(); ++g) {
        bytes += buffers_[g].size() * group_size(g) * 2 * head_dim_ * sizeof(float);
    }
    return bytes;
}

std::vector<float> attention(const std::vector<kv_row> & rows, const std::vector<float> & query,
        std::vector<float> * weights) {
    if (weights) weights->clear();
    std::vector<float> out(query.size(), 0.0f);
    if (rows.empty() || query.empty()) return out;
    for (const auto & row : rows) {
        if (row.k.size() != query.size() || row.v.size() != query.size()) return out;
    }
    // Exact softmax weighting - never approximated.
    std::vector<double> scores(rows.size(), 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (size_t r = 0; r < rows.size(); ++r) {
        double dot = 0.0;
        for (size_t d = 0; d < query.size(); ++d) dot += double(rows[r].k[d]) * query[d];
        scores[r] = dot;
        max_score = std::max(max_score, dot);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = std::exp(score - max_score);
        sum += score;
    }
    if (weights) weights->assign(rows.size(), 0.0f);
    for (size_t r = 0; r < rows.size(); ++r) {
        const double weight = sum > 0.0 ? scores[r] / sum : 0.0;
        if (weights) (*weights)[r] = float(weight);
        for (size_t d = 0; d < query.size(); ++d) out[d] += float(weight * double(rows[r].v[d]));
    }
    return out;
}

bool attend(const shared_kv_store & store, size_t layer, const std::vector<float> & query,
        std::vector<float> & out, std::vector<float> * weights, std::string * error) {
    out.clear();
    if (weights) weights->clear();
    const auto * rows = store.view(layer);
    if (rows == nullptr) {
        if (error) *error = "layer has no shared view";
        return false;
    }
    if (query.size() != store.head_dim()) {
        if (error) *error = "query width mismatch";
        return false;
    }
    if (rows->empty()) {
        if (error) *error = "no shared K/V rows";
        return false;
    }
    out = attention(*rows, query, weights);
    return true;
}

} // namespace server_xkv
