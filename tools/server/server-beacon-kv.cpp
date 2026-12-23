#include "server-beacon-kv.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace server_beacon {

namespace {

double effective_mass(const token_record & record, const config & cfg) {
    return record.attention_mass * (record.is_reasoning ? cfg.beacon_weight : 1.0);
}

// Attention over an explicit index subset; exact softmax weighting.
bool attention_core(const std::vector<kv_row> & rows, const std::vector<size_t> & indices,
        const std::vector<float> & query, std::vector<float> & out,
        std::vector<float> * weights, std::string * error) {
    out.assign(query.size(), 0.0f);
    if (weights) weights->clear();
    if (query.empty()) {
        if (error) *error = "empty query";
        return false;
    }
    for (const size_t i : indices) {
        if (i >= rows.size()) {
            if (error) *error = "row index out of range";
            return false;
        }
        if (rows[i].k.size() != query.size() || rows[i].v.size() != query.size()) {
            if (error) *error = "row width mismatch";
            return false;
        }
    }
    if (indices.empty()) return true;
    std::vector<double> scores(indices.size(), 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (size_t s = 0; s < indices.size(); ++s) {
        double dot = 0.0;
        for (size_t d = 0; d < query.size(); ++d) dot += double(rows[indices[s]].k[d]) * query[d];
        scores[s] = dot;
        max_score = std::max(max_score, dot);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = std::exp(score - max_score);
        sum += score;
    }
    if (weights) weights->assign(indices.size(), 0.0f);
    for (size_t s = 0; s < indices.size(); ++s) {
        const double weight = sum > 0.0 ? scores[s] / sum : 0.0;
        if (weights) (*weights)[s] = float(weight);
        for (size_t d = 0; d < query.size(); ++d) {
            out[d] += float(weight * double(rows[indices[s]].v[d]));
        }
    }
    return true;
}

} // namespace

bool plan_eviction(const std::vector<token_record> & records, const config & cfg,
        eviction_plan & out, std::string * error) {
    out = {};
    if (!std::isfinite(cfg.beacon_weight) || cfg.beacon_weight < 0.0) {
        if (error) *error = "beacon weight must be finite and >= 0";
        return false;
    }
    if (!(cfg.min_kept_fraction >= 0.0 && cfg.min_kept_fraction <= 1.0)) {
        if (error) *error = "min kept fraction must be in [0, 1]";
        return false;
    }
    std::vector<int64_t> positions;
    positions.reserve(records.size());
    for (const auto & record : records) {
        if (record.position < 0) {
            if (error) *error = "position must be >= 0";
            return false;
        }
        if (!std::isfinite(record.attention_mass) || record.attention_mass < 0.0) {
            if (error) *error = "attention mass must be finite and >= 0";
            return false;
        }
        if (!std::isfinite(record.recency) || record.recency < 0.0) {
            if (error) *error = "recency must be finite and >= 0";
            return false;
        }
        positions.push_back(record.position);
        out.total_mass += record.attention_mass;
    }
    std::sort(positions.begin(), positions.end());
    if (std::adjacent_find(positions.begin(), positions.end()) != positions.end()) {
        if (error) *error = "duplicate position";
        return false;
    }

    const size_t n = records.size();
    const size_t budget = std::min(cfg.budget, n);
    std::vector<uint8_t> kept(n, 0);
    std::vector<keep_reason> reasons(n, keep_reason::mass);
    size_t kept_count = 0;

    // (a) Attention sinks, in ascending record order.
    for (size_t i = 0; i < n && kept_count < budget; ++i) {
        if (records[i].is_sink) {
            kept[i] = 1;
            reasons[i] = keep_reason::sink;
            ++kept_count;
        }
    }

    // (b) Recent window: the newest positions among the rows not kept yet.
    {
        std::vector<size_t> order;
        for (size_t i = 0; i < n; ++i) if (!kept[i]) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (records[a].position != records[b].position) return records[a].position > records[b].position;
            return a < b;
        });
        size_t taken = 0;
        for (const size_t i : order) {
            if (taken >= cfg.recent_window || kept_count >= budget) break;
            kept[i] = 1;
            reasons[i] = keep_reason::recent;
            ++kept_count;
            ++taken;
        }
    }

    // (c) FPS beacons: the selector's picks get beacon treatment even when
    // their raw attention mass is low.
    for (size_t i = 0; i < n && kept_count < budget; ++i) {
        if (!kept[i] && records[i].is_fps_beacon) {
            kept[i] = 1;
            reasons[i] = keep_reason::fps;
            ++kept_count;
        }
    }

    // (d) Competitive phase: beacon and plain rows ranked by effective mass.
    // Explicit tie-breaks keep the policy deterministic: mass, reasoning,
    // recency, position, index.
    {
        std::vector<size_t> order;
        for (size_t i = 0; i < n; ++i) if (!kept[i]) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const double sa = effective_mass(records[a], cfg);
            const double sb = effective_mass(records[b], cfg);
            if (sa != sb) return sa > sb;
            if (records[a].is_reasoning != records[b].is_reasoning) return records[a].is_reasoning;
            if (records[a].recency != records[b].recency) return records[a].recency > records[b].recency;
            if (records[a].position != records[b].position) return records[a].position > records[b].position;
            return a < b;
        });
        for (const size_t i : order) {
            if (kept_count >= budget) break;
            kept[i] = 1;
            reasons[i] = records[i].is_reasoning ? keep_reason::beacon : keep_reason::mass;
            ++kept_count;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (kept[i]) {
            out.keep.push_back(i);
            out.keep_reason.push_back(reasons[i]);
            out.kept_mass += records[i].attention_mass;
            if (reasons[i] == keep_reason::fps) ++out.fps_rows;
            if (reasons[i] == keep_reason::beacon || reasons[i] == keep_reason::mass) ++out.mass_rows;
        } else {
            out.evict.push_back(i);
            if (records[i].is_reasoning) {
                out.evict_reason.push_back(evict_reason::reasoning_low_mass);
            } else if (records[i].attention_mass <= 0.0) {
                out.evict_reason.push_back(evict_reason::outside_window);
            } else {
                out.evict_reason.push_back(evict_reason::plain_low_mass);
            }
        }
    }
    out.worthwhile = out.kept_mass + 1e-12 >= cfg.min_kept_fraction * out.total_mass;
    return true;
}

bool attention_kept(const std::vector<kv_row> & rows, const eviction_plan & plan,
        const std::vector<float> & query, std::vector<float> & out,
        std::vector<float> * weights, std::string * error) {
    out.clear();
    if (weights) weights->clear();
    if (rows.size() != plan.keep.size() + plan.evict.size()) {
        if (error) *error = "plan does not cover the rows";
        return false;
    }
    return attention_core(rows, plan.keep, query, out, weights, error);
}

std::vector<float> attention_full(const std::vector<kv_row> & rows, const std::vector<float> & query) {
    std::vector<size_t> all(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) all[i] = i;
    std::vector<float> out;
    std::string error;
    attention_core(rows, all, query, out, nullptr, &error);
    return out;
}


namespace {
bool refuse(std::string * error, const char * message) { if (error) *error = message; return false; }
} // namespace

// ---- 1118 attention-mass producer ----

bool accumulate_attention_mass(const float * weights, int32_t n_head, int32_t n_kv,
        attention_mass & out, std::string * error) {
    if (weights == nullptr) return refuse(error, "no attention weights");
    if (n_head <= 0 || n_kv <= 0) return refuse(error, "empty attention shape");
    std::vector<double> add(size_t(n_kv), 0.0);
    for (int32_t h = 0; h < n_head; ++h) {
        const float * head = weights + size_t(h) * size_t(n_kv);
        double sum = 0.0;
        for (int32_t i = 0; i < n_kv; ++i) {
            if (!std::isfinite(head[i]) || head[i] < 0.0f) {
                return refuse(error, "attention weight is not finite and non-negative");
            }
            add[size_t(i)] += double(head[i]);
            sum += double(head[i]);
        }
        if (std::fabs(sum - 1.0) > 1e-3) return refuse(error, "attention head row is not a distribution");
    }
    if (out.rows.size() < size_t(n_kv)) out.rows.resize(size_t(n_kv), 0.0);
    double added = 0.0;
    for (int32_t i = 0; i < n_kv; ++i) {
        out.rows[size_t(i)] += add[size_t(i)];
        added += add[size_t(i)];
    }
    out.total += added;
    ++out.layers;
    return true;
}

bool records_from_attention(const attention_mass & mass, const std::vector<int64_t> & positions,
        int64_t think_begin, int64_t think_end, double recency_half_life,
        std::vector<token_record> & out, std::string * error) {
    out.clear();
    if (positions.size() != mass.rows.size()) return refuse(error, "one position per row is required");
    if (think_end < think_begin) return refuse(error, "empty thinking segment");
    int64_t newest = -1;
    for (const int64_t p : positions) newest = std::max(newest, p);
    if (newest < 0) return refuse(error, "no used rows");
    for (size_t row = 0; row < positions.size(); ++row) {
        const int64_t p = positions[row];
        if (p < 0) continue;
        if (!std::isfinite(mass.rows[row]) || mass.rows[row] < 0.0) return refuse(error, "invalid mass");
        token_record record;
        record.position = p;
        record.is_reasoning = p >= think_begin && p < think_end;
        record.attention_mass = mass.rows[row];
        const double age = double(newest - p);
        record.recency = recency_half_life > 0.0
                ? std::exp(-0.6931471805599453 * age / recency_half_life) : 1.0;
        out.push_back(record);
    }
    std::sort(out.begin(), out.end(), [](const token_record & a, const token_record & b) {
        return a.position < b.position;
    });
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i].position == out[i - 1].position) return refuse(error, "duplicate positions");
    }
    return true;
}

// ---- 1118 live consumer ----

bool evict_low_mass(llama_context * ctx, int32_t seq_id, int32_t layer, const config & cfg,
        evicted_state & out, std::string * error) {
    out = {};
    if (ctx == nullptr) return refuse(error, "no context");
    int32_t n_head = 0, n_kv = 0;
    const float * weights = llama_get_attention_weights(ctx, layer, &n_head, &n_kv);
    if (weights == nullptr || n_head <= 0 || n_kv <= 0) {
        return refuse(error, "no captured attention for this layer (non-FA path only)");
    }
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_pos pos_max = llama_memory_seq_pos_max(mem, seq_id);
    if (pos_max < 0 || size_t(pos_max) >= size_t(n_kv)) {
        return refuse(error, "captured rows do not match the sequence");
    }
    // The attention view is the sequence in positional order: rows 0..pos_max.
    // records_from_attention wants one position per mass row (the KV extent is
    // padded past the sequence), so unused rows are marked -1 and skipped.
    const size_t rows = size_t(pos_max) + 1;
    attention_mass mass;
    if (!accumulate_attention_mass(weights, n_head, n_kv, mass, error)) return false;
    std::vector<int64_t> positions(mass.rows.size(), -1);
    for (size_t i = 0; i < rows; ++i) positions[i] = int64_t(i);
    std::vector<token_record> records;
    if (!records_from_attention(mass, positions, 0, 0, 0.0, records, error)) return false;
    eviction_plan plan;
    if (!plan_eviction(records, cfg, plan, error)) return false;

    // Archive first: the full sequence state is the existing serialization.
    const size_t size = llama_state_seq_get_size(ctx, seq_id);
    if (size == 0) return refuse(error, "the sequence state cannot be saved");
    out.archive.resize(size);
    if (llama_state_seq_get_data(ctx, out.archive.data(), out.archive.size(), seq_id) == 0) {
        out.archive.clear();
        return refuse(error, "the sequence state could not be archived");
    }
    for (const size_t index : plan.evict) {
        const llama_pos p = llama_pos(records[index].position);
        if (!llama_memory_seq_rm(mem, seq_id, p, p + 1)) {
            // Keep the archive: some cells may already be gone and this is the
            // only checkpoint of the original sequence (fail closed).
            return refuse(error, "a planned cell could not be evicted; the pre-eviction archive is kept");
        }
        out.evicted_positions.push_back(uint32_t(p));
    }
    out.kept_rows = plan.keep.size();
    return true;
}

bool config_from_env(const char * value, size_t used_rows, config & out) {
    out = {};
    if (value == nullptr || *value == '\0') return false;
    const std::string text(value);
    if (text == "0") return false;
    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    const bool numeric = end != value && (end == nullptr || *end == '\0');
    size_t budget = 0;
    if (numeric && parsed > 1) {
        budget = size_t(parsed);
    } else if ((numeric && parsed == 1) || !numeric) {
        // truthy word or 1: keep half of the used rows
        budget = std::max<size_t>(used_rows / 2, 1);
    } else {
        return false; // negative or out-of-range number
    }
    if (used_rows == 0) return false;
    budget = std::min(budget, used_rows);
    out.budget = budget;
    out.recent_window = std::min<size_t>(std::max<size_t>(budget / 4, 1), 64);
    return true;
}

int32_t capture_layer(const char * override_value, int32_t n_layer) {
    if (n_layer <= 0) return -1;
    int32_t layer = n_layer / 2;
    if (override_value != nullptr && *override_value != '\0') {
        char * end = nullptr;
        const long parsed = std::strtol(override_value, &end, 10);
        if (end != override_value && (end == nullptr || *end == '\0') &&
                parsed >= 0 && parsed < n_layer) {
            layer = int32_t(parsed);
        }
    }
    return layer;
}

} // namespace server_beacon
