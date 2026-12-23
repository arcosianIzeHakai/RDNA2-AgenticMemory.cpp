#include "llama-kv-merge.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace server_kvmerge {

double cosine_distance(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) return 2.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 2.0;
    const double cosine = dot / std::sqrt(na * nb);
    return 1.0 - std::max(-1.0, std::min(1.0, cosine));
}

result merge(const std::vector<std::vector<float>> & vectors, const config & cfg) {
    result out;
    if (!(cfg.distance_threshold >= 0.0 && cfg.distance_threshold <= 2.0)) {
        out.error = "distance threshold must be in [0, 2]";
        return out;
    }
    if (vectors.size() > cfg.max_vectors) {
        out.error = "too many vectors";
        return out;
    }
    if (vectors.empty()) {
        out.ok = true;
        return out;
    }
    const size_t dim = vectors.front().size();
    if (dim == 0) {
        out.error = "vectors must be non-empty";
        return out;
    }
    for (const auto & v : vectors) {
        if (v.size() != dim) {
            out.error = "vector dimension mismatch";
            return out;
        }
    }
    std::vector<std::vector<double>> sums;
    std::vector<size_t> counts;
    out.assignment.resize(vectors.size(), 0);
    for (size_t i = 0; i < vectors.size(); ++i) {
        size_t best = counts.size();
        double best_distance = 2.0;
        for (size_t c = 0; c < counts.size(); ++c) {
            std::vector<float> centroid(dim);
            for (size_t d = 0; d < dim; ++d) centroid[d] = float(sums[c][d] / double(counts[c]));
            const double distance = cosine_distance(vectors[i], centroid);
            if (distance < best_distance) {
                best_distance = distance;
                best = c;
            }
        }
        if (best < counts.size() && best_distance <= cfg.distance_threshold) {
            for (size_t d = 0; d < dim; ++d) sums[best][d] += vectors[i][d];
            ++counts[best];
            out.assignment[i] = best;
        } else {
            if (cfg.max_centroids != 0 && counts.size() >= cfg.max_centroids) {
                // At the cap: merge into the nearest centroid even if it is
                // outside the threshold, and record the worse radius.
                size_t nearest = 0;
                double nearest_distance = 2.0;
                for (size_t c = 0; c < counts.size(); ++c) {
                    std::vector<float> centroid(dim);
                    for (size_t d = 0; d < dim; ++d) centroid[d] = float(sums[c][d] / double(counts[c]));
                    const double distance = cosine_distance(vectors[i], centroid);
                    if (distance < nearest_distance) {
                        nearest_distance = distance;
                        nearest = c;
                    }
                }
                for (size_t d = 0; d < dim; ++d) sums[nearest][d] += vectors[i][d];
                ++counts[nearest];
                out.assignment[i] = nearest;
                out.max_radius = std::max(out.max_radius, nearest_distance);
                continue;
            }
            sums.push_back(std::vector<double>(dim, 0.0));
            for (size_t d = 0; d < dim; ++d) sums.back()[d] = vectors[i][d];
            counts.push_back(1);
            out.assignment[i] = counts.size() - 1;
        }
    }
    out.centroids.resize(counts.size());
    for (size_t c = 0; c < counts.size(); ++c) {
        out.centroids[c].resize(dim);
        for (size_t d = 0; d < dim; ++d) out.centroids[c][d] = float(sums[c][d] / double(counts[c]));
    }
    out.members = counts;
    // Radius: worst member-to-centroid distance after all merges.
    for (size_t i = 0; i < vectors.size(); ++i) {
        out.max_radius = std::max(out.max_radius, cosine_distance(vectors[i], out.centroids[out.assignment[i]]));
    }
    out.ok = true;
    return out;
}

bool compact(const kv_snapshot & in, const config & cfg, compacted_kv & out, std::string * error) {
    out = {};
    if (in.k.empty() || in.k.size() != in.v.size() || in.k.size() != in.positions.size()) {
        if (error) *error = "snapshot needs one V row and position per K row";
        return false;
    }
    if (!(cfg.distance_threshold >= 0.0 && cfg.distance_threshold <= 2.0)) {
        if (error) *error = "distance threshold must be in [0, 2]";
        return false;
    }
    if (!(cfg.radius_cap >= 0.0 && cfg.radius_cap <= 2.0)) {
        if (error) *error = "radius cap must be in [0, 2]";
        return false;
    }
    if (in.k.size() > cfg.max_vectors) {
        if (error) *error = "too many rows";
        return false;
    }
    const size_t dim = in.k.front().size();
    if (dim == 0) {
        if (error) *error = "K rows must be non-empty";
        return false;
    }
    for (const auto & row : in.k) {
        if (row.size() != dim) {
            if (error) *error = "K row dimension mismatch";
            return false;
        }
    }
    if (in.v.front().size() != dim) {
        if (error) *error = "K and V rows must have the same width";
        return false;
    }

    // Greedy radius-capped clustering: a row merges into the nearest centroid
    // (tried in distance order) whose tentative mean keeps every member within
    // the cap. A refused row forms its own centroid, so the cap wins over
    // max_centroids.
    struct cluster {
        std::vector<double> sum;
        std::vector<size_t> members;
    };
    std::vector<cluster> clusters;
    out.mapping.resize(in.k.size());
    for (size_t i = 0; i < in.k.size(); ++i) {
        std::vector<std::pair<double, size_t>> candidates;
        for (size_t c = 0; c < clusters.size(); ++c) {
            std::vector<float> mean(dim);
            for (size_t d = 0; d < dim; ++d) {
                mean[d] = float(clusters[c].sum[d] / double(clusters[c].members.size()));
            }
            const double distance = cosine_distance(in.k[i], mean);
            if (distance <= cfg.distance_threshold) candidates.emplace_back(distance, c);
        }
        std::sort(candidates.begin(), candidates.end());
        bool merged = false;
        for (const auto & candidate : candidates) {
            const size_t c = candidate.second;
            if (cfg.radius_cap <= 0.0) continue; // cap 0 refuses every merge
            std::vector<float> mean(dim);
            for (size_t d = 0; d < dim; ++d) {
                mean[d] = float((clusters[c].sum[d] + in.k[i][d]) / double(clusters[c].members.size() + 1));
            }
            if (cosine_distance(in.k[i], mean) > cfg.radius_cap) continue;
            bool fits = true;
            for (const size_t m : clusters[c].members) {
                if (cosine_distance(in.k[m], mean) > cfg.radius_cap) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;
            for (size_t d = 0; d < dim; ++d) clusters[c].sum[d] += in.k[i][d];
            clusters[c].members.push_back(i);
            out.mapping[i] = c;
            merged = true;
            break;
        }
        if (!merged) {
            if (!candidates.empty()) ++out.refused;
            cluster fresh;
            fresh.sum.assign(dim, 0.0);
            for (size_t d = 0; d < dim; ++d) fresh.sum[d] = in.k[i][d];
            fresh.members.push_back(i);
            clusters.push_back(std::move(fresh));
            out.mapping[i] = clusters.size() - 1;
        }
    }

    out.k.assign(clusters.size(), std::vector<float>(dim, 0.0f));
    out.members.resize(clusters.size());
    for (size_t c = 0; c < clusters.size(); ++c) {
        out.members[c] = clusters[c].members.size();
        for (size_t d = 0; d < dim; ++d) {
            out.k[c][d] = float(clusters[c].sum[d] / double(clusters[c].members.size()));
        }
    }
    out.v.assign(out.k.size(), std::vector<float>(dim, 0.0f));
    out.positions.assign(out.k.size(), INT64_MIN);
    for (size_t i = 0; i < in.k.size(); ++i) {
        const size_t c = out.mapping[i];
        for (size_t d = 0; d < dim; ++d) out.v[c][d] += in.v[i][d];
        out.positions[c] = std::max(out.positions[c], in.positions[i]);
    }
    for (size_t c = 0; c < out.v.size(); ++c) {
        if (out.members[c] == 0) continue;
        for (auto & value : out.v[c]) value /= float(out.members[c]);
    }
    for (size_t i = 0; i < in.k.size(); ++i) {
        out.max_radius = std::max(out.max_radius, cosine_distance(in.k[i], out.k[out.mapping[i]]));
    }
    return true;
}

std::vector<float> attention(const std::vector<float> & query, const kv_snapshot & kv, int64_t query_pos) {
    std::vector<float> out(query.size(), 0.0f);
    if (kv.k.empty() || kv.k.size() != kv.v.size() || kv.k.size() != kv.positions.size()) return out;
    std::vector<double> scores(kv.k.size(), -1e30);
    double max_score = -1e30;
    for (size_t i = 0; i < kv.k.size(); ++i) {
        if (kv.positions[i] > query_pos) continue;
        if (kv.k[i].size() != query.size() || kv.v[i].size() != query.size()) return out;
        double dot = 0.0;
        for (size_t d = 0; d < query.size(); ++d) dot += double(query[d]) * kv.k[i][d];
        scores[i] = dot;
        max_score = std::max(max_score, dot);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = score <= -1e29 ? 0.0 : std::exp(score - max_score);
        sum += score;
    }
    if (sum <= 0.0) return out;
    for (size_t i = 0; i < kv.k.size(); ++i) {
        const double weight = scores[i] / sum;
        if (weight == 0.0) continue;
        for (size_t d = 0; d < query.size(); ++d) out[d] += float(weight * kv.v[i][d]);
    }
    return out;
}

std::vector<float> attention_compacted(const std::vector<float> & query, const compacted_kv & kv, int64_t query_pos) {
    std::vector<float> out(query.size(), 0.0f);
    if (kv.k.empty() || kv.k.size() != kv.v.size() || kv.k.size() != kv.members.size()) return out;
    std::vector<double> scores(kv.k.size(), -1e30);
    double max_score = -1e30;
    for (size_t i = 0; i < kv.k.size(); ++i) {
        if (kv.positions[i] > query_pos) continue; // a centroid is causal when any member is
        double dot = 0.0;
        for (size_t d = 0; d < query.size(); ++d) dot += double(query[d]) * kv.k[i][d];
        const double weighted = dot + std::log(double(kv.members[i])); // one centroid, N members
        scores[i] = weighted;
        max_score = std::max(max_score, weighted);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = score <= -1e29 ? 0.0 : std::exp(score - max_score);
        sum += score;
    }
    if (sum <= 0.0) return out;
    for (size_t i = 0; i < kv.k.size(); ++i) {
        const double weight = scores[i] / sum;
        if (weight == 0.0) continue;
        for (size_t d = 0; d < query.size(); ++d) out[d] += float(weight * kv.v[i][d]);
    }
    return out;
}

impact measure_impact(const kv_snapshot & snapshot, double threshold,
        const std::vector<std::vector<float>> & queries) {
    config cfg;
    cfg.distance_threshold = threshold;
    cfg.radius_cap = 2.0; // legacy uncapped curve (cosine distance never exceeds 2)
    return measure_impact(snapshot, cfg, queries);
}

impact measure_impact(const kv_snapshot & snapshot, const config & cfg,
        const std::vector<std::vector<float>> & queries) {
    impact out;
    out.rows = snapshot.k.size();
    compacted_kv compacted;
    std::string error;
    if (!compact(snapshot, cfg, compacted, &error)) return out;
    out.centroids = compacted.k.size();
    out.compression_ratio = out.rows == 0 ? 0.0 : double(out.centroids) / double(out.rows);
    out.max_radius = compacted.max_radius;
    out.refused = compacted.refused;
    const int64_t last = snapshot.positions.empty()
            ? 0 : *std::max_element(snapshot.positions.begin(), snapshot.positions.end());
    double total = 0.0;
    size_t counted = 0;
    for (const auto & query : queries) {
        const auto exact = attention(query, snapshot, last);
        const auto merged = attention_compacted(query, compacted, last);
        double worst = 0.0;
        for (size_t d = 0; d < exact.size() && d < merged.size(); ++d) {
            worst = std::max(worst, double(std::fabs(exact[d] - merged[d])));
        }
        out.max_output_error = std::max(out.max_output_error, worst);
        total += worst;
        ++counted;
    }
    out.mean_output_error = counted == 0 ? 0.0 : total / double(counted);
    return out;
}

std::vector<double> centroid_radii(const kv_snapshot & in, const compacted_kv & compacted) {
    std::vector<double> radii;
    if (compacted.k.empty() || compacted.k.size() != compacted.members.size() ||
            compacted.mapping.size() != in.k.size()) {
        return radii;
    }
    radii.assign(compacted.k.size(), 0.0);
    for (size_t i = 0; i < in.k.size(); ++i) {
        const size_t c = compacted.mapping[i];
        if (c >= radii.size()) return {};
        radii[c] = std::max(radii[c], cosine_distance(in.k[i], compacted.k[c]));
    }
    return radii;
}

rebuild_plan plan_rebuild(const kv_snapshot & in, const compacted_kv & compacted, double cap) {
    rebuild_plan plan;
    const size_t n = compacted.k.size();
    const auto radii = centroid_radii(in, compacted);
    if (radii.size() != n) {
        // Unverifiable set: fail closed and rebuild everything.
        plan.actions.assign(n, centroid_action::rebuild);
        for (size_t c = 0; c < n; ++c) plan.rebuilt.push_back(c);
        plan.rebuilt_count = n;
        return plan;
    }
    plan.actions.assign(n, centroid_action::keep);
    for (size_t c = 0; c < n; ++c) {
        if (radii[c] > cap) {
            plan.actions[c] = centroid_action::rebuild;
            plan.rebuilt.push_back(c);
            ++plan.rebuilt_count;
        } else {
            ++plan.kept;
            plan.max_kept_radius = std::max(plan.max_kept_radius, radii[c]);
        }
    }
    return plan;
}

compacted_kv apply_rebuild_plan(const kv_snapshot & in, const compacted_kv & compacted,
        const rebuild_plan & plan) {
    compacted_kv out;
    const size_t n = compacted.k.size();
    if (plan.actions.size() != n || compacted.mapping.size() != in.k.size() ||
            compacted.v.size() != n || compacted.members.size() != n ||
            compacted.positions.size() != n) {
        return out;
    }
    std::vector<std::vector<size_t>> members_of(n);
    for (size_t i = 0; i < compacted.mapping.size(); ++i) {
        if (compacted.mapping[i] >= n) return compacted_kv{};
        members_of[compacted.mapping[i]].push_back(i);
    }
    out.mapping.assign(in.k.size(), SIZE_MAX);
    for (size_t c = 0; c < n; ++c) {
        if (plan.actions[c] == centroid_action::keep) {
            const size_t index = out.k.size();
            out.k.push_back(compacted.k[c]);
            out.v.push_back(compacted.v[c]);
            out.members.push_back(compacted.members[c]);
            out.positions.push_back(compacted.positions[c]);
            for (const size_t m : members_of[c]) out.mapping[m] = index;
        } else {
            for (const size_t m : members_of[c]) {
                const size_t index = out.k.size();
                out.k.push_back(in.k[m]);
                out.v.push_back(in.v[m]);
                out.members.push_back(1);
                out.positions.push_back(in.positions[m]);
                out.mapping[m] = index;
            }
        }
    }
    for (size_t i = 0; i < in.k.size(); ++i) {
        if (out.mapping[i] == SIZE_MAX) return compacted_kv{};
        out.max_radius = std::max(out.max_radius, cosine_distance(in.k[i], out.k[out.mapping[i]]));
    }
    return out;
}

std::vector<size_t> representatives(const kv_snapshot & in, const compacted_kv & compacted) {
    std::vector<size_t> out(compacted.k.size(), SIZE_MAX);
    if (compacted.mapping.size() != in.positions.size() ||
            compacted.positions.size() != compacted.k.size()) {
        return {};
    }
    for (size_t i = 0; i < in.positions.size(); ++i) {
        const size_t c = compacted.mapping[i];
        if (c >= out.size()) return {};
        if (out[c] == SIZE_MAX || in.positions[i] >= in.positions[out[c]]) {
            out[c] = i;
        }
    }
    for (const size_t rep : out) {
        if (rep == SIZE_MAX) return {};
    }
    return out;
}

} // namespace server_kvmerge
