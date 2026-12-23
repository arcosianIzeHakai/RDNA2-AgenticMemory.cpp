#pragma once

#include "json.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace server_prefix_diagnostics {

struct component_range {
    size_t begin_token = 0; // inclusive
    size_t end_token = 0;   // exclusive
    std::string component;
};

inline constexpr size_t max_diagnostic_tokens = 16u * 1024u * 1024u;
inline constexpr size_t max_component_ranges = 4096;

inline bool is_known_component(const std::string & value) {
    return value == "template" || value == "tool_schema" || value == "persona" ||
            value == "system" || value == "history" || value == "setup" || value == "unknown";
}

// Return the contiguous renderer-known static prefix beginning at token 0.
// Ranges are consumed in caller order: malformed ordering/overlap is rejected
// rather than sorted into a plausible-looking attribution. A gap or any
// history/unknown component ends the prefix; later setup-like spans cannot
// extend it.
inline size_t static_prefix_tokens(const std::vector<component_range> & ranges, size_t requested_count) {
    if (requested_count > max_diagnostic_tokens || ranges.size() > max_component_ranges) {
        throw std::invalid_argument("static prefix token count or range count exceeds the limit");
    }

    size_t previous_begin = 0;
    size_t previous_end = 0;
    bool have_previous = false;
    for (const auto & range : ranges) {
        if (range.begin_token >= range.end_token || range.end_token > requested_count ||
                !is_known_component(range.component)) {
            throw std::invalid_argument("static prefix component range is invalid");
        }
        if (have_previous && (range.begin_token < previous_begin || range.begin_token < previous_end)) {
            throw std::invalid_argument("static prefix component ranges are unordered or overlap");
        }
        previous_begin = range.begin_token;
        previous_end = range.end_token;
        have_previous = true;
    }

    size_t prefix_end = 0;
    for (const auto & range : ranges) {
        if (range.begin_token != prefix_end) break;
        const std::string & component = range.component;
        if (component != "template" && component != "tool_schema" && component != "system" &&
                component != "persona" && component != "setup") {
            break;
        }
        prefix_end = range.end_token;
    }
    return prefix_end;
}

// Return the end of setup immediately before the first explicitly marked
// history token. Jinja template text has no input-origin mark, so unlike
// static_prefix_tokens this renderer-specific path permits gaps between
// marked static spans. Callers must bind those gaps to the exact server
// template identity and validate the resulting token-prefix hash. An explicit
// unknown span before history makes the boundary unusable.
inline size_t renderer_setup_boundary_tokens(const std::vector<component_range> & ranges, size_t requested_count) {
    if (requested_count > max_diagnostic_tokens || ranges.size() > max_component_ranges) {
        throw std::invalid_argument("renderer setup token count or range count exceeds the limit");
    }
    size_t previous_begin = 0;
    size_t previous_end = 0;
    bool have_previous = false;
    for (const auto & range : ranges) {
        if (range.begin_token >= range.end_token || range.end_token > requested_count ||
                !is_known_component(range.component)) {
            throw std::invalid_argument("renderer setup component range is invalid");
        }
        if (have_previous && (range.begin_token < previous_begin || range.begin_token < previous_end)) {
            throw std::invalid_argument("renderer setup component ranges are unordered or overlap");
        }
        previous_begin = range.begin_token;
        previous_end = range.end_token;
        have_previous = true;
    }
    const auto history = std::find_if(ranges.begin(), ranges.end(), [](const auto & range) {
        return range.component == "history";
    });
    if (history == ranges.end()) return 0;
    for (auto it = ranges.begin(); it != history; ++it) {
        if (it->component == "unknown" || it->component == "history" ||
                (it->component != "template" && it->component != "tool_schema" &&
                 it->component != "system" && it->component != "persona" && it->component != "setup")) {
            return 0;
        }
    }
    return history->begin_token;
}

// Compare token counts and an externally calculated LCP. Ranges describe
// renderer-known token spans on the requested prompt, using [begin,end).
// Missing coverage is deliberately reported as unknown rather than guessed.
inline common_json comparison_descriptor(
        size_t saved_count,
        size_t requested_count,
        size_t lcp,
        const std::optional<std::vector<component_range>> & component_ranges = std::nullopt) {
    if (saved_count > max_diagnostic_tokens || requested_count > max_diagnostic_tokens ||
            lcp > std::min(saved_count, requested_count)) {
        throw std::invalid_argument("prefix diagnostic token counts or LCP are out of bounds");
    }
    if (component_ranges && component_ranges->size() > max_component_ranges) {
        throw std::invalid_argument("prefix diagnostic component range count exceeds the limit");
    }

    std::vector<component_range> ranges = component_ranges.value_or(std::vector<component_range>{});
    for (const auto & range : ranges) {
        if (range.begin_token >= range.end_token || range.end_token > requested_count ||
                !is_known_component(range.component)) {
            throw std::invalid_argument("prefix diagnostic component range is invalid");
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) {
        return a.begin_token < b.begin_token ||
                (a.begin_token == b.begin_token && a.end_token < b.end_token);
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].begin_token < ranges[i - 1].end_token) {
            throw std::invalid_argument("prefix diagnostic component ranges overlap");
        }
    }

    const bool both_empty = saved_count == 0 && requested_count == 0;
    const bool equal = saved_count == requested_count && lcp == saved_count;
    const char * relationship = "mismatch";
    if (saved_count == 0 || requested_count == 0) relationship = "empty";
    else if (equal) relationship = "equal";
    else if (lcp == saved_count && requested_count > saved_count) relationship = "extension";
    else if (lcp == requested_count && saved_count > requested_count) relationship = "truncation";

    common_json first_divergent = nullptr;
    if (!equal && !both_empty) first_divergent = lcp;

    std::string component = "unknown";
    bool attribution_complete = false;
    if (!equal && !both_empty) {
        const size_t token = lcp;
        for (const auto & range : ranges) {
            if (range.begin_token <= token && token < range.end_token) {
                component = range.component;
                attribution_complete = component != "unknown";
                break;
            }
        }
    }

    return common_json{
        {"saved_token_count", saved_count},
        {"requested_token_count", requested_count},
        {"common_prefix_tokens", lcp},
        {"relationship", relationship},
        {"first_divergent_token", first_divergent},
        {"component", component},
        {"attribution_complete", attribution_complete},
    };
}

} // namespace server_prefix_diagnostics
