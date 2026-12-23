#include "suffix-automaton.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
static uint64_t kmp_reference_mismatches = 0;
#define CHECK(x) do { ++checks; if (!(x)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
    throw std::runtime_error("check failed"); } } while (0)

using sources_t = std::vector<llama_tokens>;

static bool same_match(const common_suffix_automaton_match & a,
        const common_suffix_automaton_match & b) {
    return a.source_index == b.source_index &&
            a.continuation_offset == b.continuation_offset &&
            a.matched_tokens == b.matched_tokens && a.continuation == b.continuation;
}

// Independent quadratic oracle: longest suffix of prompt found before at least
// one following source token; ties keep the earliest source and latest valid
// occurrence within that source.
static bool oracle_match(const sources_t & sources, const llama_tokens & prompt,
        size_t max_tokens, common_suffix_automaton_match & out) {
    out = {};
    if (!max_tokens || prompt.empty() || std::any_of(prompt.begin(), prompt.end(),
            [](llama_token t) { return t < 0; })) return false;
    size_t best_source = 0, best_start = 0, best_len = 0;
    for (size_t source_index = 0; source_index < sources.size(); ++source_index) {
        const auto & source = sources[source_index];
        if (std::any_of(source.begin(), source.end(), [](llama_token t) { return t < 0; })) continue;
        for (size_t start = 0; start + 1 < source.size(); ++start) {
            const size_t limit = std::min(prompt.size(), source.size() - start - 1);
            for (size_t candidate = limit; candidate > 0; --candidate) {
                if (!std::equal(prompt.end() - static_cast<std::ptrdiff_t>(candidate), prompt.end(),
                        source.begin() + static_cast<std::ptrdiff_t>(start))) continue;
                if (candidate > best_len || (candidate == best_len && source_index == best_source && start > best_start)) {
                    best_source = source_index;
                    best_start = start;
                    best_len = candidate;
                }
                break;
            }
        }
    }
    if (!best_len) return false;
    out.source_index = best_source;
    out.matched_tokens = best_len;
    out.continuation_offset = best_start + best_len;
    const auto & source = sources[best_source];
    const size_t count = std::min(max_tokens, source.size() - out.continuation_offset);
    out.continuation.assign(source.begin() + static_cast<std::ptrdiff_t>(out.continuation_offset),
            source.begin() + static_cast<std::ptrdiff_t>(out.continuation_offset + count));
    return !out.continuation.empty();
}

// Faithful CPU baseline for the current per-source reversed-prompt KMP matcher.
static std::pair<size_t, size_t> kmp_one(const llama_tokens & prompt_tail, const llama_tokens & source) {
    if (prompt_tail.empty() || source.size() < 2) return {0, 0};
    llama_tokens pattern(prompt_tail.rbegin(), prompt_tail.rend());
    std::vector<size_t> prefix(pattern.size(), 0);
    for (size_t i = 1, j = 0; i < pattern.size(); ++i) {
        while (j > 0 && pattern[i] != pattern[j]) j = prefix[j - 1];
        if (pattern[i] == pattern[j]) ++j;
        prefix[i] = j;
    }
    size_t matched = 0, best_len = 0, best_offset = 0;
    for (size_t reverse_i = 0; reverse_i < source.size(); ++reverse_i) {
        const llama_token token = source[source.size() - 1 - reverse_i];
        while (matched > 0 && token != pattern[matched]) matched = prefix[matched - 1];
        if (token == pattern[matched]) ++matched;
        // Keep the current matcher’s source-end fallback: if this complete
        // match ends at the final source token, its proper prefix may still
        // be an eligible shorter match with a following token.
        const size_t eligible = matched == reverse_i + 1 && matched > 0 ? prefix[matched - 1] : matched;
        const size_t start_in_reverse = reverse_i + 1 - eligible;
        if (eligible > best_len && start_in_reverse > 0) {
            best_len = eligible;
            best_offset = source.size() - start_in_reverse;
        }
        if (matched == pattern.size()) matched = prefix[matched - 1];
    }
    return {best_len, best_offset};
}

static bool kmp_match(const sources_t & sources, const llama_tokens & prompt,
        size_t max_tokens, common_suffix_automaton_match & out) {
    out = {};
    if (prompt.empty() || !max_tokens || std::any_of(prompt.begin(), prompt.end(),
            [](llama_token t) { return t < 0; })) return false;
    const size_t suffix_size = std::min<size_t>(8192, prompt.size());
    const llama_tokens prompt_tail(prompt.end() - static_cast<std::ptrdiff_t>(suffix_size), prompt.end());
    size_t best_len = 0, best_offset = 0, best_source = 0;
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto match = kmp_one(prompt_tail, sources[i]);
        if (match.first <= best_len || match.second >= sources[i].size()) continue;
        best_len = match.first;
        best_offset = match.second;
        best_source = i;
    }
    if (!best_len) return false;
    out.source_index = best_source;
    out.matched_tokens = best_len;
    out.continuation_offset = best_offset;
    const auto & source = sources[best_source];
    const size_t count = std::min(max_tokens, source.size() - best_offset);
    out.continuation.assign(source.begin() + static_cast<std::ptrdiff_t>(best_offset),
            source.begin() + static_cast<std::ptrdiff_t>(best_offset + count));
    return !out.continuation.empty();
}

static void check_equivalent(const sources_t & sources, const llama_tokens & prompt, size_t max_tokens) {
    common_suffix_automaton_match expected, oracle;
    common_suffix_automaton index;
    const bool has_tokens = std::any_of(sources.begin(), sources.end(),
            [](const llama_tokens & source) { return !source.empty(); });
    CHECK(index.build(sources, std::numeric_limits<size_t>::max()) == has_tokens);
    const bool oracle_found = oracle_match(sources, prompt, max_tokens, oracle);
    const bool kmp_found = kmp_match(sources, prompt, max_tokens, expected);
    common_suffix_automaton_match actual;
    const bool sam_found = index.draft(prompt, max_tokens, actual);
    CHECK(sam_found == oracle_found);
    if (kmp_found != oracle_found || (kmp_found && !same_match(expected, oracle)))
        ++kmp_reference_mismatches;
    CHECK(kmp_found == oracle_found);
    if (oracle_found) CHECK(same_match(expected, oracle));
    if (oracle_found) {
        CHECK(same_match(actual, oracle));
    } else {
        CHECK(actual.continuation.empty());
        CHECK(actual.matched_tokens == 0);
    }
}

static uint64_t elapsed_ns(const std::function<void()> & f) {
    const auto start = std::chrono::steady_clock::now();
    f();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
}

static uint64_t median(std::vector<uint64_t> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

static sources_t corpus(size_t source_count, size_t total_tokens, uint32_t seed, bool skewed) {
    std::mt19937 rng(seed);
    sources_t sources(source_count);
    size_t remaining = total_tokens;
    std::vector<size_t> weights(source_count, 1);
    if (skewed) for (size_t i = 0; i < source_count; ++i) weights[i] = size_t(1) << (i % 4);
    size_t weights_remaining = 0;
    for (size_t weight : weights) weights_remaining += weight;
    for (size_t i = 0; i < source_count; ++i) {
        const size_t size = i + 1 == source_count ? remaining :
                std::max<size_t>(1, remaining * weights[i] / weights_remaining);
        remaining -= size;
        weights_remaining -= weights[i];
        sources[i].reserve(size);
        for (size_t j = 0; j < size; ++j) sources[i].push_back(static_cast<llama_token>(1 + (rng() % 1000000)));
    }
    return sources;
}

static std::vector<llama_tokens> query_set(const sources_t & sources) {
    std::vector<llama_tokens> queries;
    const size_t source_index = sources.size() - 1;
    const auto & source = sources[source_index];
    for (size_t wanted : {size_t(3), size_t(64), size_t(512), size_t(4096), size_t(8192)}) {
        if (source.size() < 2) continue;
        const size_t match_len = std::min(wanted, source.size() - 1);
        const size_t filler = std::min<size_t>(128, 8192 - match_len);
        llama_tokens prompt(filler, static_cast<llama_token>(std::numeric_limits<llama_token>::max()));
        prompt.insert(prompt.end(), source.begin(), source.begin() + static_cast<std::ptrdiff_t>(match_len));
        queries.push_back(std::move(prompt));
    }
    if (!source.empty()) {
        llama_tokens miss(8192, static_cast<llama_token>(std::numeric_limits<llama_token>::max()));
        queries.push_back(std::move(miss));
    }
    return queries;
}

static void benchmark_json(const std::string & path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open benchmark JSON output");
    out << "{\"scope\":\"CPU-only component benchmark; no model or end-to-end claim\",\"repetitions\":7"
        << ",\"correctness_kmp_reference_mismatches\":" << kmp_reference_mismatches << ",\"corpora\":[";
    bool first = true;
    for (size_t source_count : {size_t(1), size_t(4), size_t(8), size_t(16)}) {
      for (bool skewed : {false, true}) {
        for (size_t total_tokens : {size_t(8192), size_t(65536), size_t(262144)}) {
            const auto sources = corpus(source_count, total_tokens,
                    static_cast<uint32_t>(source_count * 65537 + total_tokens + (skewed ? 17 : 0)), skewed);
            const auto queries = query_set(sources);
            common_suffix_automaton verify_index;
            CHECK(verify_index.build(sources, std::numeric_limits<size_t>::max()));
            size_t kmp_mismatches = 0;
            for (const auto & query : queries) {
                common_suffix_automaton_match kmp, sam, oracle;
                const bool kmp_found = kmp_match(sources, query, 256, kmp);
                const bool sam_found = verify_index.draft(query, 256, sam);
                const bool oracle_found = oracle_match(sources, query, 256, oracle);
                CHECK(sam_found == oracle_found);
                if (sam_found) CHECK(same_match(sam, oracle));
                if (kmp_found != oracle_found || (kmp_found && !same_match(kmp, oracle))) ++kmp_mismatches;
                CHECK(kmp_found == oracle_found);
                if (oracle_found) CHECK(same_match(kmp, oracle));
            }
            std::vector<uint64_t> build_samples, kmp_query_samples, sam_query_samples;
            size_t resident = 0;
            volatile uint64_t sink = 0;
            for (size_t rep = 0; rep < 7; ++rep) {
                common_suffix_automaton index;
                build_samples.push_back(elapsed_ns([&] {
                    if (!index.build(sources, std::numeric_limits<size_t>::max()))
                        throw std::runtime_error("SAM build failed in benchmark");
                }));
                resident = index.resident_bytes();
                kmp_query_samples.push_back(elapsed_ns([&] {
                    for (const auto & query : queries) {
                        common_suffix_automaton_match result;
                        if (kmp_match(sources, query, 256, result)) sink += result.matched_tokens;
                    }
                }));
                sam_query_samples.push_back(elapsed_ns([&] {
                    for (const auto & query : queries) {
                        common_suffix_automaton_match result;
                        if (index.draft(query, 256, result)) sink += result.matched_tokens;
                    }
                }));
            }
            if (!first) out << ',';
            first = false;
            out << "{\"source_count\":" << source_count << ",\"token_count\":" << total_tokens
                << ",\"distribution\":\"" << (skewed ? "skewed" : "balanced") << "\""
                << ",\"queries_per_sample\":" << queries.size() << ",\"resident_bytes\":" << resident
                << ",\"kmp_reference_mismatches\":" << kmp_mismatches
                << ",\"build_ns_samples\":[";
            for (size_t i = 0; i < build_samples.size(); ++i) { if (i) out << ','; out << build_samples[i]; }
            out << "],\"build_ns_median\":" << median(build_samples) << ",\"build_ns_min\":"
                << *std::min_element(build_samples.begin(), build_samples.end()) << ",\"kmp_query_ns_samples\":[";
            for (size_t i = 0; i < kmp_query_samples.size(); ++i) { if (i) out << ','; out << kmp_query_samples[i]; }
            out << "],\"kmp_query_ns_median\":" << median(kmp_query_samples) << ",\"kmp_query_ns_min\":"
                << *std::min_element(kmp_query_samples.begin(), kmp_query_samples.end()) << ",\"sam_query_ns_samples\":[";
            for (size_t i = 0; i < sam_query_samples.size(); ++i) { if (i) out << ','; out << sam_query_samples[i]; }
            out << "],\"sam_query_ns_median\":" << median(sam_query_samples) << ",\"sam_query_ns_min\":"
                << *std::min_element(sam_query_samples.begin(), sam_query_samples.end()) << '}';
            (void)sink;
        }
      }
    }
    out << "]}\n";
    out.flush();
    if (!out) throw std::runtime_error("failed writing benchmark JSON");
}

static void exhaustive_small_differential() {
    std::vector<llama_tokens> tiny;
    for (size_t length = 0; length <= 4; ++length) {
        for (size_t mask = 0; mask < (size_t(1) << length); ++mask) {
            llama_tokens value;
            for (size_t bit = 0; bit < length; ++bit) value.push_back((mask >> bit) & 1);
            tiny.push_back(std::move(value));
        }
    }
    for (const auto & first_source : tiny) {
        for (const auto & second_source : tiny) {
            if (first_source.empty() && second_source.empty()) continue;
            const sources_t sources{first_source, second_source};
            common_suffix_automaton index;
            CHECK(index.build(sources, 1024 * 1024));
            for (const auto & prompt : tiny) {
                for (size_t depth : {size_t(1), size_t(3)}) {
                    common_suffix_automaton_match oracle, kmp, sam;
                    const bool oracle_found = oracle_match(sources, prompt, depth, oracle);
                    const bool kmp_found = kmp_match(sources, prompt, depth, kmp);
                    const bool sam_found = index.draft(prompt, depth, sam);
                    CHECK(sam_found == oracle_found);
                    if (sam_found) CHECK(same_match(sam, oracle));
                    if (kmp_found != oracle_found || (kmp_found && !same_match(kmp, oracle)))
                        ++kmp_reference_mismatches;
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    try {
        if (argc != 1 && !(argc == 3 && std::string(argv[1]) == "--benchmark-json"))
            throw std::runtime_error("usage: test-suffix-automaton [--benchmark-json D:/path/result.json]");

        common_suffix_automaton index;
        common_suffix_automaton_match actual, expected;
        CHECK(index.build({{1, 2, 3, 4}}, 1024 * 1024));
        CHECK(index.source_count() == 1 && index.token_count() == 4 && index.resident_bytes() > 0);

        // Empty/end-only matches cannot supply continuation; a shorter earlier
        // occurrence remains eligible.
        sources_t fallback = {{1, 2, 3, 4, 1, 2}};
        CHECK(index.build(fallback, 1024 * 1024));
        CHECK(index.draft({1, 2}, 8, actual));
        CHECK(actual.matched_tokens == 2 && actual.continuation_offset == 2);
        CHECK(actual.continuation == llama_tokens({3, 4, 1, 2}));
        CHECK(index.build({{1, 1}}, 1024 * 1024));
        CHECK(index.draft({1, 1}, 8, actual));
        CHECK(actual.matched_tokens == 1 && actual.continuation_offset == 1);
        CHECK(actual.continuation == llama_tokens({1}));
        check_equivalent({{1, 1}}, {1, 1}, 8);

        // Equal matches use earliest document; same-document occurrence ties
        // choose the latest occurrence that still has a continuation.
        sources_t ties = {{1, 2, 10, 1, 2, 11}, {1, 2, 10, 1, 2, 12}};
        CHECK(index.build(ties, 1024 * 1024));
        CHECK(index.draft({1, 2}, 1, actual));
        CHECK(actual.source_index == 0 && actual.continuation_offset == 5);
        CHECK(actual.continuation == llama_tokens({11}));
        check_equivalent(ties, {1, 2}, 1);

        // A source-end match has no continuation and must not borrow from the
        // next document. Adding an in-document continuation makes it eligible.
        CHECK(index.build({{10, 11, 12}, {13, 14}}, 1024 * 1024));
        CHECK(!index.draft({10, 11, 12}, 8, actual));
        CHECK(actual.continuation.empty() && actual.matched_tokens == 0);
        CHECK(index.build({{10, 11, 12, 99}, {13, 14}}, 1024 * 1024));
        CHECK(index.draft({10, 11, 12}, 8, actual));
        CHECK(actual.source_index == 0 && actual.continuation == llama_tokens({99}));

        // Token zero and maximum positive token ID are valid; negatives are not.
        const llama_token max_token = std::numeric_limits<llama_token>::max();
        CHECK(index.build({{0, max_token, 8}}, 1024 * 1024));
        CHECK(index.draft({0, max_token}, 4, actual));
        CHECK(actual.continuation == llama_tokens({8}));
        CHECK(!index.draft({-1, 0}, 4, actual));
        CHECK(actual.continuation.empty());
        CHECK(!index.build({{4, -1, 5}}, 1024 * 1024));
        CHECK(index.source_count() == 0 && index.token_count() == 0 && index.resident_bytes() == 0);
        CHECK(!index.draft({0, max_token}, 4, actual)); // Failed rebuild revoked old contents.

        // Invalid budgets clear prior resident data; huge budgets do not wrap.
        CHECK(index.build({{0, max_token, 8}}, std::numeric_limits<size_t>::max()));
        CHECK(index.resident_bytes() <= std::numeric_limits<size_t>::max());
        CHECK(!index.build({{0, max_token, 8}}, 0));
        CHECK(index.source_count() == 0 && index.resident_bytes() == 0);
        CHECK(index.build({{1, 2, 3}}, 1024 * 1024));
        index.clear();
        CHECK(index.source_count() == 0 && index.token_count() == 0 && index.resident_bytes() == 0);
        CHECK(!index.draft({1, 2}, 8, actual));
        CHECK(!index.build({{1, 2, 3}}, 1));
        CHECK(index.source_count() == 0 && index.resident_bytes() == 0);
        CHECK(!index.draft({1, 2}, 0, actual));

        // Differential randomized set against both exact reference KMP and a
        // quadratic oracle; seeded so failures are reproducible.
        std::mt19937 rng(20261213);
        for (size_t case_id = 0; case_id < 3000; ++case_id) {
            const size_t docs = 1 + (rng() % 8);
            sources_t sample(docs);
            for (auto & source : sample) {
                const size_t length = rng() % 48;
                for (size_t i = 0; i < length; ++i) source.push_back(static_cast<llama_token>(rng() % 9));
            }
            llama_tokens prompt;
            const size_t prompt_len = rng() % 24;
            for (size_t i = 0; i < prompt_len; ++i) prompt.push_back(static_cast<llama_token>(rng() % 9));
            check_equivalent(sample, prompt, 1 + (rng() % 12));
        }
        exhaustive_small_differential();
        std::fprintf(stderr, "KMP reference mismatches vs oracle=%llu\n",
                static_cast<unsigned long long>(kmp_reference_mismatches));
        if (argc == 3) benchmark_json(argv[2]);
        std::printf("suffix automaton checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "suffix automaton test: %s\n", e.what());
        return 1;
    }
}
