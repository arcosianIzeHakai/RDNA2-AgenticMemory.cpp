#include "suffix-automaton.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace {

constexpr uint32_t NO_INDEX = std::numeric_limits<uint32_t>::max();
constexpr llama_token SEPARATOR = static_cast<llama_token>(-1);
constexpr size_t ALLOCATOR_PADDING_BYTES = 64;

struct suffix_automaton_state {
    uint32_t link = NO_INDEX;
    uint32_t length = 0;
    uint32_t best_source = NO_INDEX;
    uint32_t best_end = 0;
    uint32_t first_edge = NO_INDEX;
};

struct suffix_automaton_edge_label {
    llama_token token = 0;
    uint32_t next = NO_INDEX;
};

struct suffix_automaton_transition {
    uint32_t state = NO_INDEX;
    llama_token token = 0;
    uint32_t target = NO_INDEX;
};

struct suffix_automaton_source {
    size_t offset = 0;
    size_t length = 0;
};

static uint64_t hash_transition(uint32_t state, llama_token token) noexcept {
    uint64_t x = (uint64_t(state) << 32) | uint32_t(token);
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static bool checked_add(size_t a, size_t b, size_t & out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

static bool checked_mul(size_t a, size_t b, size_t & out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

static bool add_product(size_t & total, size_t count, size_t width) noexcept {
    size_t bytes = 0;
    return checked_mul(count, width, bytes) && checked_add(total, bytes, total);
}

} // namespace

struct common_suffix_automaton::impl {
    std::vector<suffix_automaton_state> states;
    std::vector<suffix_automaton_edge_label> edge_labels;
    std::vector<suffix_automaton_transition> transitions;
    std::vector<llama_token> tokens;
    std::vector<suffix_automaton_source> sources;
    size_t peak_build_bytes = 0;

    bool find_transition(uint32_t state, llama_token token, uint32_t & target) const noexcept {
        if (transitions.empty()) return false;
        const size_t mask = transitions.size() - 1;
        size_t slot = static_cast<size_t>(hash_transition(state, token)) & mask;
        for (size_t probes = 0; probes < transitions.size(); ++probes) {
            const auto & entry = transitions[slot];
            if (entry.state == NO_INDEX) return false;
            if (entry.state == state && entry.token == token) {
                target = entry.target;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        return false;
    }

    bool set_transition(uint32_t state, llama_token token, uint32_t target, bool & inserted) noexcept {
        const size_t mask = transitions.size() - 1;
        size_t slot = static_cast<size_t>(hash_transition(state, token)) & mask;
        for (size_t probes = 0; probes < transitions.size(); ++probes) {
            auto & entry = transitions[slot];
            if (entry.state == NO_INDEX) {
                if (edge_labels.size() == edge_labels.capacity()) return false;
                entry.state = state;
                entry.token = token;
                entry.target = target;
                edge_labels.push_back({token, states[state].first_edge});
                states[state].first_edge = static_cast<uint32_t>(edge_labels.size() - 1);
                inserted = true;
                return true;
            }
            if (entry.state == state && entry.token == token) {
                entry.target = target;
                inserted = false;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        return false;
    }

    size_t owned_bytes() const noexcept {
        // Six owned allocations: this implementation object and five vectors.
        size_t total = sizeof(*this) + 6 * ALLOCATOR_PADDING_BYTES;
        size_t bytes = 0;
        const size_t capacities[] = {
            states.capacity(), edge_labels.capacity(), transitions.capacity(),
            tokens.capacity(), sources.capacity(),
        };
        const size_t widths[] = {
            sizeof(suffix_automaton_state), sizeof(suffix_automaton_edge_label),
            sizeof(suffix_automaton_transition), sizeof(llama_token),
            sizeof(suffix_automaton_source),
        };
        for (size_t i = 0; i < sizeof(capacities) / sizeof(capacities[0]); ++i) {
            if (!checked_mul(capacities[i], widths[i], bytes) || !checked_add(total, bytes, total)) {
                return std::numeric_limits<size_t>::max();
            }
        }
        return total;
    }
};

common_suffix_automaton::common_suffix_automaton() = default;
common_suffix_automaton::~common_suffix_automaton() = default;
common_suffix_automaton::common_suffix_automaton(common_suffix_automaton && other) noexcept = default;
common_suffix_automaton & common_suffix_automaton::operator=(common_suffix_automaton && other) noexcept = default;

void common_suffix_automaton::clear() noexcept {
    pimpl.reset();
}

size_t common_suffix_automaton::resident_bytes() const noexcept {
    return pimpl ? pimpl->owned_bytes() : 0;
}

size_t common_suffix_automaton::source_count() const noexcept {
    return pimpl ? pimpl->sources.size() : 0;
}

size_t common_suffix_automaton::token_count() const noexcept {
    return pimpl ? pimpl->tokens.size() : 0;
}

size_t common_suffix_automaton::peak_build_bytes() const noexcept {
    return pimpl ? pimpl->peak_build_bytes : 0;
}

bool common_suffix_automaton::build(
        const std::vector<llama_tokens> & input_sources,
        size_t max_resident_bytes) {
    size_t total_tokens = 0;
    size_t nonempty_sources = 0;
    if (input_sources.empty() || input_sources.size() >= NO_INDEX) {
        clear();
        return false;
    }

    for (const auto & source : input_sources) {
        for (llama_token token : source) {
            if (token < 0) {
                clear();
                return false;
            }
        }
        if (!checked_add(total_tokens, source.size(), total_tokens)) {
            clear();
            return false;
        }
        nonempty_sources += !source.empty();
    }
    if (total_tokens == 0) {
        clear();
        return false;
    }

    // Empty sources are retained in source numbering but need no separator.
    // Separators between nonempty sources prevent any indexed substring from
    // spanning source boundaries. The query alphabet is nonnegative.
    size_t stream_length = total_tokens;
    if (nonempty_sources > 0 && !checked_add(stream_length, nonempty_sources - 1, stream_length)) {
        clear();
        return false;
    }
    if (stream_length >= (size_t(NO_INDEX) - 1) / 2) {
        clear();
        return false;
    }

    const size_t max_states = 2 * stream_length + 1;
    const size_t max_edges = 3 * stream_length + 1;
    if (max_states >= NO_INDEX || max_edges >= NO_INDEX) {
        clear();
        return false;
    }
    size_t table_capacity = 1;
    size_t required_table_capacity = 0;
    if (!checked_mul(max_edges, 2, required_table_capacity)) {
        clear();
        return false;
    }
    while (table_capacity < required_table_capacity) {
        if (table_capacity > std::numeric_limits<size_t>::max() / 2) {
            clear();
            return false;
        }
        table_capacity *= 2;
    }

    // Preflight a conservative peak allocation bound. State/edge/hash arrays
    // are reserved to their SAM linear bounds, and counting-sort scratch is
    // included even though it is released before the index becomes resident.
    size_t peak_bytes = sizeof(impl);
    const size_t previous_bytes = resident_bytes();
    if (!add_product(peak_bytes, max_states, sizeof(suffix_automaton_state)) ||
            !add_product(peak_bytes, max_edges, sizeof(suffix_automaton_edge_label)) ||
            !add_product(peak_bytes, table_capacity, sizeof(suffix_automaton_transition)) ||
            !add_product(peak_bytes, total_tokens, sizeof(llama_token)) ||
            !add_product(peak_bytes, input_sources.size(), sizeof(suffix_automaton_source)) ||
            !add_product(peak_bytes, max_states, sizeof(uint32_t)) ||
            !add_product(peak_bytes, stream_length + 1, sizeof(uint32_t)) ||
            !checked_add(peak_bytes, 8 * ALLOCATOR_PADDING_BYTES, peak_bytes) ||
            !checked_add(peak_bytes, previous_bytes, peak_bytes) ||
            peak_bytes > max_resident_bytes) {
        clear();
        return false;
    }

    try {
        auto built = std::make_unique<impl>();
        built->states.reserve(max_states);
        built->edge_labels.reserve(max_edges);
        built->transitions.resize(table_capacity);
        built->tokens.reserve(total_tokens);
        built->sources.reserve(input_sources.size());
        for (const auto & source : input_sources) {
            suffix_automaton_source span;
            span.offset = built->tokens.size();
            span.length = source.size();
            built->sources.push_back(span);
            built->tokens.insert(built->tokens.end(), source.begin(), source.end());
        }

        built->states.emplace_back(); // root
        uint32_t last = 0;

        const auto extend = [&](llama_token token, uint32_t source, uint32_t end, bool eligible,
                                uint32_t & current_last) -> bool {
            if (built->states.size() >= built->states.capacity() || built->states.size() >= NO_INDEX) return false;
            const uint32_t current = static_cast<uint32_t>(built->states.size());
            built->states.emplace_back();
            built->states[current].length = built->states[current_last].length + 1;
            if (eligible) {
                built->states[current].best_source = source;
                built->states[current].best_end = end;
            }

            uint32_t p = current_last;
            while (p != NO_INDEX) {
                uint32_t ignored = NO_INDEX;
                if (built->find_transition(p, token, ignored)) break;
                bool inserted = false;
                if (!built->set_transition(p, token, current, inserted) || !inserted) return false;
                p = built->states[p].link;
            }
            if (p == NO_INDEX) {
                built->states[current].link = 0;
            } else {
                uint32_t q = NO_INDEX;
                if (!built->find_transition(p, token, q)) return false;
                if (built->states[p].length + 1 == built->states[q].length) {
                    built->states[current].link = q;
                } else {
                    if (built->states.size() >= built->states.capacity() || built->states.size() >= NO_INDEX) return false;
                    const uint32_t clone = static_cast<uint32_t>(built->states.size());
                    built->states.emplace_back();
                    built->states[clone].length = built->states[p].length + 1;
                    built->states[clone].link = built->states[q].link;
                    built->states[clone].best_source = NO_INDEX;
                    built->states[clone].best_end = 0;

                    for (uint32_t edge = built->states[q].first_edge; edge != NO_INDEX;
                            edge = built->edge_labels[edge].next) {
                        const llama_token label = built->edge_labels[edge].token;
                        uint32_t target = NO_INDEX;
                        if (!built->find_transition(q, label, target)) return false;
                        bool inserted = false;
                        if (!built->set_transition(clone, label, target, inserted) || !inserted) return false;
                    }

                    while (p != NO_INDEX) {
                        uint32_t target = NO_INDEX;
                        if (!built->find_transition(p, token, target) || target != q) break;
                        bool inserted = false;
                        if (!built->set_transition(p, token, clone, inserted) || inserted) return false;
                        p = built->states[p].link;
                    }
                    built->states[q].link = clone;
                    built->states[current].link = clone;
                }
            }
            current_last = current;
            return true;
        };

        for (size_t source_index = 0; source_index < input_sources.size(); ++source_index) {
            const auto & source = input_sources[source_index];
            for (size_t offset = 0; offset < source.size(); ++offset) {
                if (offset >= NO_INDEX || source_index >= NO_INDEX) return clear(), false;
                const bool eligible = offset + 1 < source.size();
                if (!extend(source[offset], static_cast<uint32_t>(source_index), static_cast<uint32_t>(offset), eligible, last)) {
                    clear();
                    return false;
                }
            }
            if (!source.empty() && source_index + 1 < input_sources.size()) {
                // Empty sources do not create their own boundary token.
                size_t next = source_index + 1;
                while (next < input_sources.size() && input_sources[next].empty()) ++next;
                if (next < input_sources.size() && !extend(SEPARATOR, NO_INDEX, 0, false, last)) {
                    clear();
                    return false;
                }
            }
        }

        std::vector<uint32_t> counts(stream_length + 1, 0);
        for (const auto & state : built->states) {
            if (state.length >= counts.size()) {
                clear();
                return false;
            }
            ++counts[state.length];
        }
        for (size_t i = 1; i < counts.size(); ++i) counts[i] += counts[i - 1];
        std::vector<uint32_t> order(built->states.size());
        for (size_t i = 0; i < built->states.size(); ++i) {
            const uint32_t length = built->states[i].length;
            order[--counts[length]] = static_cast<uint32_t>(i);
        }
        for (size_t i = order.size(); i > 1; --i) {
            const uint32_t child = order[i - 1];
            const uint32_t parent = built->states[child].link;
            if (parent == NO_INDEX) continue;
            auto & dst = built->states[parent];
            const auto & src = built->states[child];
            if (src.best_source < dst.best_source ||
                    (src.best_source == dst.best_source && src.best_end > dst.best_end)) {
                dst.best_source = src.best_source;
                dst.best_end = src.best_end;
            }
        }

        size_t actual_peak = built->owned_bytes();
        if (!add_product(actual_peak, counts.capacity(), sizeof(uint32_t)) ||
                !add_product(actual_peak, order.capacity(), sizeof(uint32_t)) ||
                !checked_add(actual_peak, 2 * ALLOCATOR_PADDING_BYTES, actual_peak) ||
                !checked_add(actual_peak, previous_bytes, actual_peak) ||
                actual_peak > max_resident_bytes) {
            clear();
            return false;
        }
        built->peak_build_bytes = actual_peak;
        pimpl = std::move(built);
        return true;
    } catch (...) {
        clear();
        return false;
    }
}

bool common_suffix_automaton::draft(
        const llama_tokens & prompt,
        size_t max_tokens,
        common_suffix_automaton_match & out) const noexcept {
    out = {};
    try {
        if (!pimpl || prompt.empty() || max_tokens == 0 || pimpl->states.empty()) return false;
        if (std::any_of(prompt.begin(), prompt.end(), [](llama_token token) { return token < 0; })) return false;

        uint32_t state = 0;
        size_t matched = 0;
        for (llama_token token : prompt) {
            uint32_t target = NO_INDEX;
            while (state != 0 && !pimpl->find_transition(state, token, target)) {
                state = pimpl->states[state].link;
                matched = pimpl->states[state].length;
            }
            if (pimpl->find_transition(state, token, target)) {
                state = target;
                ++matched;
            } else {
                state = 0;
                matched = 0;
            }
        }

        while (matched > 0) {
            const auto & candidate = pimpl->states[state];
            if (candidate.best_source != NO_INDEX && candidate.best_source < pimpl->sources.size()) {
                const auto & source = pimpl->sources[candidate.best_source];
                const size_t continuation_offset = size_t(candidate.best_end) + 1;
                if (continuation_offset < source.length) {
                    const size_t count = std::min(max_tokens, source.length - continuation_offset);
                    out.source_index = candidate.best_source;
                    out.continuation_offset = continuation_offset;
                    out.matched_tokens = matched;
                    const auto begin = pimpl->tokens.begin() + source.offset + continuation_offset;
                    out.continuation.assign(begin, begin + count);
                    return !out.continuation.empty();
                }
            }
            state = pimpl->states[state].link;
            if (state == NO_INDEX) break;
            matched = std::min(matched, size_t(pimpl->states[state].length));
        }
    } catch (...) {
        out = {};
        return false;
    }
    out = {};
    return false;
}
