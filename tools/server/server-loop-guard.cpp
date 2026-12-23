#include "server-loop-guard.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>

server_loop_guard::server_loop_guard(common_reasoning_loop_guard_params params)
    : params(params) {
}

void server_loop_guard::configure(common_reasoning_loop_guard_params params) {
    this->params = params;
    reset();
}

void server_loop_guard::reset() {
    reasoning_tail.clear();
    visible_tail.clear();
    reasoning_seen = 0;
    visible_seen = 0;
}

std::vector<llama_token> & server_loop_guard::tail(server_loop_guard_region region) {
    return region == SERVER_LOOP_REGION_REASONING ? reasoning_tail : visible_tail;
}

const std::vector<llama_token> & server_loop_guard::tail(server_loop_guard_region region) const {
    return region == SERVER_LOOP_REGION_REASONING ? reasoning_tail : visible_tail;
}

void server_loop_guard::accept(llama_token token, server_loop_guard_region region) {
    auto & tokens = tail(region);
    tokens.push_back(token);
    if ((int32_t) tokens.size() > params.window_tokens) {
        tokens.erase(tokens.begin(), tokens.begin() + ((int32_t) tokens.size() - params.window_tokens));
    }

    if (region == SERVER_LOOP_REGION_REASONING) {
        reasoning_seen++;
    } else {
        visible_seen++;
    }
}

int32_t server_loop_guard::seen(server_loop_guard_region region) const {
    return region == SERVER_LOOP_REGION_REASONING ? reasoning_seen : visible_seen;
}

bool server_loop_guard::should_check(server_loop_guard_region region, bool token_is_eog, bool forcing_reasoning_end) const {
    if (params.mode == COMMON_REASONING_LOOP_GUARD_OFF || token_is_eog || forcing_reasoning_end) {
        return false;
    }
    const int32_t n_seen = seen(region);
    if (region == SERVER_LOOP_REGION_REASONING && n_seen < params.min_reasoning_tokens) {
        return false;
    }
    return n_seen > 0 && n_seen % params.check_interval == 0;
}

server_loop_guard_result server_loop_guard::check(server_loop_guard_region region) const {
    if (params.mode == COMMON_REASONING_LOOP_GUARD_OFF) {
        return {};
    }
    if (region == SERVER_LOOP_REGION_REASONING && reasoning_seen < params.min_reasoning_tokens) {
        return {};
    }

    const auto & tokens = tail(region);
    auto periodic = check_periodic_tail(tokens);
    if (periodic.triggered) {
        return periodic;
    }

    if (region == SERVER_LOOP_REGION_REASONING) {
        auto ngram = check_ngram_dominance(tokens);
        if (ngram.triggered) {
            return ngram;
        }
    }

    return check_low_entropy(tokens);
}

server_loop_guard_result server_loop_guard::check_periodic_tail(const std::vector<llama_token> & tokens) const {
    server_loop_guard_result best;
    const int32_t n = (int32_t) tokens.size();
    const int32_t max_period = std::min(params.max_period, n / 3);

    for (int32_t p = 1; p <= max_period; ++p) {
        const int32_t coverage = n - p;
        if (coverage < params.min_repeated_coverage) {
            continue;
        }

        const float threshold = p <= 8 ? 0.995f : (p <= 64 ? 0.990f : 0.980f);
        const int32_t max_mismatches = (int32_t) std::floor((1.0f - threshold) * coverage);
        int32_t mismatches = 0;
        int32_t matches = 0;

        for (int32_t i = p; i < n; ++i) {
            if (tokens[i] == tokens[i - p]) {
                matches++;
            } else if (++mismatches > max_mismatches) {
                break;
            }
        }

        if (mismatches <= max_mismatches) {
            const float score = (float) matches / (float) coverage;
            return server_loop_guard_result {
                true,
                "periodic_tail",
                p,
                coverage,
                score,
            };
        }

        const float score = (float) matches / (float) coverage;
        if (score > best.score) {
            best = server_loop_guard_result {
                false,
                "periodic_tail",
                p,
                coverage,
                score,
            };
        }
    }

    // Nothing triggered: return the closest period/score so the caller can see
    // why (triggered stays false and the guard decision is unchanged).
    return best;
}

static uint64_t server_loop_guard_hash_ngram(const std::vector<llama_token> & tokens, int start, int ngram) {
    uint64_t hash = 1469598103934665603ULL;
    for (int i = 0; i < ngram; ++i) {
        hash ^= (uint64_t) (uint32_t) tokens[start + i] + 0x9e3779b97f4a7c15ULL;
        hash *= 1099511628211ULL;
    }
    return hash;
}

static bool server_loop_guard_equal_ngram(const std::vector<llama_token> & tokens, int a, int b, int ngram) {
    for (int i = 0; i < ngram; ++i) {
        if (tokens[a + i] != tokens[b + i]) {
            return false;
        }
    }
    return true;
}

server_loop_guard_result server_loop_guard::check_ngram_dominance(const std::vector<llama_token> & tokens) const {
    const int32_t n = (int32_t) tokens.size();
    if (n < params.min_repeated_coverage) {
        return {};
    }

    const int ngrams[] = {8, 16, 32};
    for (int ngram : ngrams) {
        if (n < ngram * 2) {
            continue;
        }

        // One restatement is not a loop. Only count exact n-grams with at least
        // three non-overlapping occurrences, including their original occurrence.
        struct ngram_group {
            int representative;
            int last_start;
            int occurrences;
            std::vector<int> starts;
        };
        std::unordered_map<uint64_t, std::vector<ngram_group>> groups_by_hash;
        std::vector<std::pair<int, int>> intervals;

        for (int start = 0; start + ngram <= n; ++start) {
            const uint64_t hash = server_loop_guard_hash_ngram(tokens, start, ngram);
            auto & groups = groups_by_hash[hash];
            ngram_group * matching = nullptr;
            for (auto & group : groups) {
                if (server_loop_guard_equal_ngram(tokens, group.representative, start, ngram)) {
                    matching = &group;
                    break;
                }
            }
            if (matching == nullptr) {
                groups.push_back({start, start, 1, {start}});
                continue;
            }
            if (start - matching->last_start < ngram) {
                continue;
            }
            matching->last_start = start;
            matching->starts.push_back(start);
            matching->occurrences++;
            if (matching->occurrences == 3) {
                for (int occurrence : matching->starts) {
                    intervals.emplace_back(occurrence, occurrence + ngram);
                }
            } else if (matching->occurrences > 3) {
                intervals.emplace_back(start, start + ngram);
            }
        }

        if (intervals.empty()) {
            continue;
        }

        std::sort(intervals.begin(), intervals.end());
        int coverage = 0;
        int cur_begin = intervals[0].first;
        int cur_end = intervals[0].second;
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i].first <= cur_end) {
                cur_end = std::max(cur_end, intervals[i].second);
            } else {
                coverage += cur_end - cur_begin;
                cur_begin = intervals[i].first;
                cur_end = intervals[i].second;
            }
        }
        coverage += cur_end - cur_begin;

        if (coverage >= params.min_repeated_coverage && coverage * 2 >= n) {
            return server_loop_guard_result {
                true,
                "ngram_dominance",
                ngram,
                coverage,
                (float) coverage / (float) n,
            };
        }
    }

    return {};
}

server_loop_guard_result server_loop_guard::check_low_entropy(const std::vector<llama_token> & tokens) const {
    const int32_t n_tail = std::min<int32_t>({(int32_t) tokens.size(), params.window_tokens, 1024});
    if (n_tail < 1024 || n_tail < params.min_repeated_coverage) {
        return {};
    }

    std::unordered_map<llama_token, int> counts;
    counts.reserve((size_t) n_tail);
    const int32_t start = (int32_t) tokens.size() - n_tail;
    for (int32_t i = start; i < (int32_t) tokens.size(); ++i) {
        counts[tokens[i]]++;
    }

    std::vector<int> sorted_counts;
    sorted_counts.reserve(counts.size());
    for (const auto & kv : counts) {
        sorted_counts.push_back(kv.second);
    }
    std::sort(sorted_counts.begin(), sorted_counts.end(), std::greater<int>());

    int top8 = 0;
    for (int i = 0; i < std::min<int>(8, sorted_counts.size()); ++i) {
        top8 += sorted_counts[i];
    }

    const float coverage = (float) top8 / (float) n_tail;
    if (counts.size() <= 32 && coverage >= 0.95f) {
        return server_loop_guard_result {
            true,
            "low_entropy",
            0,
            top8,
            coverage,
        };
    }

    return {};
}

// ---------------------------------------------------------------------------
// server_step_guard
// ---------------------------------------------------------------------------

namespace {

int64_t step_guard_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

uint64_t step_guard_hash(const std::string & bytes) {
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char c : bytes) {
        hash ^= uint64_t(c) + 0x9e3779b97f4a7c15ULL;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string step_guard_hex(uint64_t value) {
    static const char digits[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[size_t(i)] = digits[value & 0xF];
        value >>= 4;
    }
    return out;
}

std::string step_guard_dump(const nlohmann::json & value) {
    try {
        return value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    } catch (...) {
        return std::string();
    }
}

// Near-duplicate resistance without changing the contract: object keys are
// already ordered by nlohmann, and - when enabled - whitespace runs inside
// string values are collapsed so "make   build" and "make build" share one
// identity. With near_duplicate off the arguments keep their exact bytes.
std::string step_guard_canonical(const nlohmann::json & value, bool near_duplicate = true) {
    if (value.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!first) out += ",";
            first = false;
            out += nlohmann::json(it.key()).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
            out += ":";
            out += step_guard_canonical(it.value(), near_duplicate);
        }
        out += "}";
        return out;
    }
    if (value.is_array()) {
        std::string out = "[";
        bool first = true;
        for (const auto & item : value) {
            if (!first) out += ",";
            first = false;
            out += step_guard_canonical(item, near_duplicate);
        }
        out += "]";
        return out;
    }
    if (value.is_string()) {
        if (!near_duplicate) return value.dump();
        const std::string & text = value.get_ref<const std::string &>();
        std::string out;
        out.reserve(text.size());
        bool in_space = false;
        for (const char c : text) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                in_space = true;
                continue;
            }
            if (in_space && !out.empty()) out.push_back(' ');
            in_space = false;
            out.push_back(c);
        }
        return nlohmann::json(out).dump();
    }
    return value.dump();
}

size_t limit_from_json(const nlohmann::json & config, const char * key, size_t fallback,
        size_t low, size_t high) {
    if (!config.is_object() || !config.contains(key) || !config.at(key).is_number_integer()) return fallback;
    const int64_t value = config.at(key).get<int64_t>();
    if (value < int64_t(low) || value > int64_t(high)) return fallback;
    return size_t(value);
}

} // namespace

server_step_guard_limits server_step_guard_limits::from_json(const nlohmann::json & config) {
    server_step_guard_limits limits;
    limits.signature_repeat_warn = limit_from_json(config, "signature_repeat_warn", limits.signature_repeat_warn, 1, 64);
    limits.signature_repeat_stop = limit_from_json(config, "signature_repeat_stop", limits.signature_repeat_stop, 2, 128);
    if (limits.signature_repeat_stop < limits.signature_repeat_warn) {
        limits.signature_repeat_stop = limits.signature_repeat_warn;
    }
    limits.no_progress_warn = limit_from_json(config, "no_progress_warn", limits.no_progress_warn, 1, 1024);
    limits.no_progress_stop = limit_from_json(config, "no_progress_stop", limits.no_progress_stop, 2, 4096);
    if (limits.no_progress_stop < limits.no_progress_warn) {
        limits.no_progress_stop = limits.no_progress_warn;
    }
    limits.max_steps = limit_from_json(config, "max_steps", limits.max_steps, 1, 1000000);
    if (config.is_object() && config.contains("max_wall_ms") && config.at("max_wall_ms").is_number_integer()) {
        const int64_t value = config.at("max_wall_ms").get<int64_t>();
        if (value >= 1 && value <= 7LL * 24 * 3600 * 1000) limits.max_wall_ms = value;
    }
    if (config.is_object() && config.contains("near_duplicate") && config.at("near_duplicate").is_boolean()) {
        limits.near_duplicate = config.at("near_duplicate").get<bool>();
    }
    return limits;
}

nlohmann::json server_step_guard_limits::to_json() const {
    return {
        {"signature_repeat_warn", signature_repeat_warn},
        {"signature_repeat_stop", signature_repeat_stop},
        {"no_progress_warn", no_progress_warn},
        {"no_progress_stop", no_progress_stop},
        {"max_steps", max_steps},
        {"max_wall_ms", max_wall_ms},
        {"near_duplicate", near_duplicate},
    };
}

const char * server_step_verdict_name(server_step_verdict value) {
    switch (value) {
        case server_step_verdict::ok:             return "ok";
        case server_step_verdict::signature_loop: return "signature_loop";
        case server_step_verdict::no_progress:    return "no_progress";
        case server_step_verdict::step_cap:       return "step_cap";
        case server_step_verdict::wall_time_cap:  return "wall_time_cap";
    }
    return "ok";
}

nlohmann::json server_step_guard_result::to_json() const {
    return {
        {"verdict", server_step_verdict_name(verdict)},
        {"warn", warn},
        {"reason", reason},
        {"signature", signature},
        {"steps", steps},
        {"no_progress_steps", no_progress_steps},
        {"signature_repeats", signature_repeats},
        {"identical_results", identical_results},
    };
}

server_step_guard::server_step_guard(server_step_guard_limits limits, clock_fn clock)
    : limits_(limits), clock_(std::move(clock)) {
    if (!clock_) clock_ = step_guard_now_ms;
}

void server_step_guard::configure(server_step_guard_limits limits) {
    std::lock_guard<std::mutex> lock(mutex_);
    limits_ = limits;
}

void server_step_guard::reset(int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    started_ms_ = now_ms >= 0 ? now_ms : clock_();
    steps_ = 0;
    no_progress_steps_ = 0;
    last_signature_.clear();
    last_result_hash_.clear();
    signature_repeats_ = 0;
    identical_results_ = true;
    seen_delta_.clear();
}

nlohmann::json server_step_guard_arguments(const common_json & value) {
    try {
        return nlohmann::json::parse(value.dump_safe());
    } catch (...) {
        return nlohmann::json();
    }
}

std::string server_step_guard::canonical_signature(const std::string & tool, const nlohmann::json & args,
        bool near_duplicate) {
    return tool + ":" + step_guard_hex(step_guard_hash(step_guard_canonical(args, near_duplicate)));
}

std::string server_step_guard::result_hash(const std::string & result) {
    return step_guard_hex(step_guard_hash(result));
}

server_step_guard_result server_step_guard::note_tool_call(const std::string & tool, const nlohmann::json & args) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string signature = canonical_signature(tool, args, limits_.near_duplicate);
    if (!last_signature_.empty() && signature == last_signature_) {
        ++signature_repeats_;
    } else {
        last_signature_ = signature;
        last_result_hash_.clear();
        signature_repeats_ = 1;
        identical_results_ = true;
    }
    server_step_guard_result result;
    result.signature = signature;
    result.steps = steps_;
    result.no_progress_steps = no_progress_steps_;
    result.signature_repeats = signature_repeats_;
    result.identical_results = identical_results_;
    return result;
}

server_step_guard_result server_step_guard::note_tool_result(const std::string & signature,
        const std::string & result_hash_value) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (signature == last_signature_) {
        if (!last_result_hash_.empty() && result_hash_value != last_result_hash_) {
            // A different result is progress: the repeated command is doing
            // something new (new errors, new artifacts, changed files).
            identical_results_ = false;
            signature_repeats_ = 1;
            no_progress_steps_ = 0;
        }
        last_result_hash_ = result_hash_value;
    }
    server_step_guard_result result;
    result.signature = last_signature_;
    result.steps = steps_;
    result.no_progress_steps = no_progress_steps_;
    result.signature_repeats = signature_repeats_;
    result.identical_results = identical_results_;
    return result;
}

server_step_guard_result server_step_guard::note_delta(const std::string & kind, const std::string & value) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool known = seen_delta_.count(kind) != 0;
    if (!kind.empty() && (known || seen_delta_.size() < max_delta_kinds)) {
        auto & seen = seen_delta_[kind];
        if (std::find(seen.begin(), seen.end(), value) == seen.end()) {
            seen.push_back(value);
            while (seen.size() > max_seen_values) seen.pop_front();
            // Real progress restarts both counters, even for an identical
            // command: an edited file or a new revision is a state change.
            no_progress_steps_ = 0;
            signature_repeats_ = 0;
            identical_results_ = true;
        }
    }
    server_step_guard_result result;
    result.steps = steps_;
    result.no_progress_steps = no_progress_steps_;
    result.signature_repeats = signature_repeats_;
    return result;
}

server_step_guard_result server_step_guard::note_step(int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t now = now_ms >= 0 ? now_ms : clock_();
    if (started_ms_ < 0) started_ms_ = now;
    ++steps_;
    ++no_progress_steps_;
    server_step_guard_result result;
    result.steps = steps_;
    result.no_progress_steps = no_progress_steps_;
    result.signature_repeats = signature_repeats_;
    result.identical_results = identical_results_;
    result.signature = last_signature_;

    if (steps_ > limits_.max_steps) {
        result.verdict = server_step_verdict::step_cap;
        result.reason = "turn step cap reached (" + std::to_string(steps_) + " > " +
                std::to_string(limits_.max_steps) + ")";
    } else if (now - started_ms_ > limits_.max_wall_ms) {
        result.verdict = server_step_verdict::wall_time_cap;
        result.reason = "turn wall-time cap reached (" + std::to_string(now - started_ms_) +
                " ms > " + std::to_string(limits_.max_wall_ms) + " ms)";
    } else {
        result.warn = no_progress_steps_ >= limits_.no_progress_warn ||
                (identical_results_ && signature_repeats_ >= limits_.signature_repeat_warn);
    }
    return result;
}

server_step_guard_result server_step_guard::check() const {
    std::lock_guard<std::mutex> lock(mutex_);
    server_step_guard_result result;
    result.steps = steps_;
    result.no_progress_steps = no_progress_steps_;
    result.signature_repeats = signature_repeats_;
    result.identical_results = identical_results_;
    result.signature = last_signature_;
    const int64_t now = clock_();
    if (steps_ > limits_.max_steps) {
        result.verdict = server_step_verdict::step_cap;
        result.reason = "turn step cap reached (" + std::to_string(steps_) + " > " +
                std::to_string(limits_.max_steps) + ")";
    } else if (started_ms_ >= 0 && now - started_ms_ > limits_.max_wall_ms) {
        result.verdict = server_step_verdict::wall_time_cap;
        result.reason = "turn wall-time cap reached (" + std::to_string(now - started_ms_) +
                " ms > " + std::to_string(limits_.max_wall_ms) + " ms)";
    } else if (signature_repeats_ >= limits_.signature_repeat_stop && identical_results_) {
        result.verdict = server_step_verdict::signature_loop;
        result.reason = "the same tool call repeated " + std::to_string(signature_repeats_) +
                " times with an identical result and no state change";
    } else if (no_progress_steps_ >= limits_.no_progress_stop) {
        result.verdict = server_step_verdict::no_progress;
        result.reason = std::to_string(no_progress_steps_) +
                " steps without a state change (tool result, working state, archive evidence, "
                "artifact, checkpoint, DoD/standing-order resolution)";
    } else {
        result.warn = no_progress_steps_ >= limits_.no_progress_warn ||
                (identical_results_ && signature_repeats_ >= limits_.signature_repeat_warn);
    }
    return result;
}

nlohmann::json server_step_guard::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {
        {"limits", limits_.to_json()},
        {"steps", steps_},
        {"no_progress_steps", no_progress_steps_},
        {"signature_repeats", signature_repeats_},
        {"identical_results", identical_results_},
        {"last_signature", last_signature_},
        {"delta_kinds", seen_delta_.size()},
    };
}
