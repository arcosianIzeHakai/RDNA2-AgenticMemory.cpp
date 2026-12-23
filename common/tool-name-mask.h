#pragma once

#include <algorithm>
#include <cmath>
#include <cctype>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Soft preferences are attached to named grammar rules, never to global token IDs.
// This keeps identical spellings in arguments or prose out of scope.
struct common_tool_name_bias {
    std::string name;
    float bias = 0.0f;
};

inline std::string common_tool_name_rule_name(std::string_view name) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string result = "tool-name-mask-";
    result.reserve(result.size() + name.size() * 2);
    for (unsigned char c : name) {
        result.push_back(hex[c >> 4]);
        result.push_back(hex[c & 0x0f]);
    }
    return result;
}

// Keep all declared names available. Clamp only the size of the additive preference;
// do not turn it into a mask or a client-visible tool list.
inline std::vector<common_tool_name_bias> common_tool_name_biases(
        const std::vector<std::pair<std::string, float>> & relevance,
        float max_bias = 1.5f) {
    if (!std::isfinite(max_bias) || max_bias < 0.0f) {
        max_bias = 0.0f;
    }
    std::vector<common_tool_name_bias> result;
    result.reserve(relevance.size());
    for (const auto & entry : relevance) {
        const auto & name=entry.first;
        const auto score=entry.second;
        if (name.empty() || !std::isfinite(score)) {
            continue;
        }
        const float bias = std::clamp(score, 0.0f, max_bias);
        auto found = std::find_if(result.begin(), result.end(), [&](const auto & entry) {
            return entry.name == name;
        });
        if (found == result.end()) {
            result.push_back({name, bias});
        } else {
            found->bias = std::max(found->bias, bias);
        }
    }
    return result;
}

// Client-agnostic lexical routing input. Keep tool metadata in manifest order;
// this helper returns every declared name in that same order, with positive
// finite preferences only for the best matching candidates.
using common_tool_name_description = std::pair<std::string, std::string>;

inline std::vector<common_tool_name_bias> common_tool_name_relevance_biases(
        std::string_view last_user_text,
        const std::vector<common_tool_name_description> & tools,
        size_t max_preferred = 5,
        float max_bias = 1.25f) {
    constexpr size_t max_query_bytes = 16 * 1024;
    constexpr size_t max_tools = 512;
    constexpr size_t max_name_bytes = 256;
    constexpr size_t max_description_bytes = 4 * 1024;
    last_user_text = last_user_text.substr(0, max_query_bytes);
    const size_t n_tools = std::min(tools.size(), max_tools);
    max_preferred = std::min(max_preferred, n_tools);
    if (!std::isfinite(max_bias) || max_bias < 0.0f) {
        max_bias = 0.0f;
    }
    max_bias = std::min(max_bias, 1.5f);
    auto terms = [](std::string_view text) {
        std::unordered_set<std::string> result;
        std::string current;
        for (unsigned char ch : text) {
            if (std::isalnum(ch) || ch == '_') {
                current.push_back(static_cast<char>(std::tolower(ch)));
            } else if (!current.empty()) {
                result.insert(std::move(current));
                current.clear();
            }
        }
        if (!current.empty()) {
            result.insert(std::move(current));
        }
        return result;
    };

    const auto query_terms = terms(last_user_text);
    struct scored_tool { size_t index; float score; };
    std::vector<scored_tool> scored;
    scored.reserve(n_tools);
    std::string query_lower;
    query_lower.reserve(last_user_text.size());
    for (unsigned char ch : last_user_text) {
        query_lower.push_back(static_cast<char>(std::tolower(ch)));
    }

    for (size_t i = 0; i < n_tools; ++i) {
        const std::string_view name(tools[i].first.data(), std::min(tools[i].first.size(), max_name_bytes));
        const std::string_view description(tools[i].second.data(), std::min(tools[i].second.size(), max_description_bytes));
        const auto name_terms = terms(name);
        const auto desc_terms = terms(description);
        float score = 0.0f;
        for (const auto & term : name_terms) {
            if (query_terms.find(term) != query_terms.end()) {
                score += 3.0f;
            }
        }
        for (const auto & term : desc_terms) {
            if (query_terms.find(term) != query_terms.end()) {
                score += 1.0f;
            }
        }
        if (!name.empty() && query_lower.find(name) != std::string::npos) {
            score += 2.0f;
        }
        if (score > 0.0f && std::isfinite(score)) {
            scored.push_back({i, score});
        }
    }

    std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        return a.score > b.score;
    });
    if (scored.size() > max_preferred) {
        scored.resize(max_preferred);
    }

    std::vector<float> by_manifest_index(tools.size(), 0.0f);
    const size_t count = scored.size();
    for (size_t rank = 0; rank < count; ++rank) {
        const float rank_scale = count <= 1 ? 1.0f : 1.0f - 0.55f * static_cast<float>(rank) / static_cast<float>(count - 1);
        by_manifest_index[scored[rank].index] = std::clamp(max_bias * rank_scale, 0.0f, 1.5f);
    }

    std::vector<common_tool_name_bias> result;
    result.reserve(tools.size());
    for (size_t i = 0; i < tools.size(); ++i) {
        result.push_back({tools[i].first, by_manifest_index[i]});
    }
    return result;
}
