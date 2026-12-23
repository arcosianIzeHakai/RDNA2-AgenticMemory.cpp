#pragma once

// 1272: derive next-retrieval hints from observed transitions. This component
// has no tool executor, model loader, KV interface, or filesystem writer.
#include "server-experience-replay.h"
#include <algorithm>
#include <cctype>
#include <map>
#include <set>

namespace server_habit_prefetch {

struct prediction {
    std::string query;
    std::vector<std::string> source_ids;
    std::vector<std::string> outcome_receipts;
    size_t observations = 0;
    size_t context_observations = 0;
    double confidence() const {
        return context_observations ? double(observations) / double(context_observations) : 0.0;
    }
};

struct limits {
    size_t min_observations = 2;
    double min_confidence = 0.6;
    size_t max_predictions = 2;
    size_t max_sources = 8;
    size_t max_query_bytes = 2048;
};

inline std::string normalize(const std::string & text) {
    std::string out;
    bool space = false;
    for (unsigned char c : text) {
        if (std::isspace(c)) { space = !out.empty(); continue; }
        if (space) out += ' ';
        space = false;
        out += static_cast<char>(std::tolower(c));
    }
    return out;
}

inline std::vector<prediction> predict(const std::vector<server_experience_replay::experience> & history,
        const server_experience_replay::scope & owner, const std::string & query, const limits & budget = {}) {
    std::vector<prediction> out;
    if (query.empty() || query.size() > budget.max_query_bytes || !budget.max_predictions || !budget.max_sources) return out;
    const auto key = normalize(query);
    std::map<std::string, prediction> candidates;
    size_t contexts = 0;
    // Adjacent records only: a failure, unobserved result, or scope change is
    // a barrier rather than permission to invent an unseen transition.
    for (size_t i = 1; i < history.size(); ++i) {
        const auto & before = history[i - 1];
        const auto & after = history[i];
        if (!(before.owner == owner) || !(after.owner == owner) || normalize(before.query) != key) continue;
        if (before.outcome_receipt.empty() || !before.success) continue;
        ++contexts;
        if (after.outcome_receipt.empty() || !after.success || after.query.empty() ||
                after.query.size() > budget.max_query_bytes || after.examples.empty()) continue;
        const auto next_key = normalize(after.query);
        auto & row = candidates[next_key];
        row.query = after.query;
        ++row.observations;
        row.outcome_receipts.push_back(before.outcome_receipt);
        row.outcome_receipts.push_back(after.outcome_receipt);
        for (const auto & source : after.examples) {
            if (!source.source_id.empty() && row.source_ids.size() < budget.max_sources &&
                    std::find(row.source_ids.begin(), row.source_ids.end(), source.source_id) == row.source_ids.end())
                row.source_ids.push_back(source.source_id);
        }
    }
    for (auto & kv : candidates) {
        auto & row = kv.second;
        row.context_observations = contexts;
        if (row.observations >= std::max<size_t>(1, budget.min_observations) &&
                row.confidence() >= budget.min_confidence && !row.source_ids.empty()) out.push_back(std::move(row));
    }
    std::stable_sort(out.begin(), out.end(), [](const prediction & a, const prediction & b) {
        return a.observations > b.observations;
    });
    if (out.size() > std::min<size_t>(budget.max_predictions, 8)) out.resize(std::min<size_t>(budget.max_predictions, 8));
    return out;
}

// The caller supplies a read-only evidence-index warming operation. Hints
// are data and can never be interpreted here as instructions to run a tool.
template<class EvidenceReader>
nlohmann::json prefetch(const std::vector<prediction> & predictions, EvidenceReader && read_evidence) {
    nlohmann::json receipts = nlohmann::json::array();
    std::set<std::string> seen;
    for (const auto & row : predictions) {
        if (receipts.size() >= 8) break;
        if (!seen.insert(normalize(row.query)).second) continue;
        bool warmed = false;
        std::string error;
        try { warmed = read_evidence(row.query, row.source_ids); }
        catch (...) { error = "evidence prefetch failed"; }
        receipts.push_back({{"query", row.query}, {"source_ids", row.source_ids},
                {"observations", row.observations}, {"context_observations", row.context_observations},
                {"confidence", row.confidence()}, {"outcome_receipts", row.outcome_receipts},
                {"warmed", warmed}, {"error", error}, {"operation", "evidence_index_read"}});
    }
    return receipts;
}

} // namespace server_habit_prefetch
