#include "server-standing-orders.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>

namespace server_standing_orders {

namespace {

const char * kSchema = "standing_orders_v1";

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

std::string trim(const std::string & text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && is_space(text[begin])) ++begin;
    while (end > begin && is_space(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

std::string to_lower_ascii(std::string text) {
    for (char & c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return text;
}

std::string collapse_ws(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    bool in_space = false;
    for (const char c : text) {
        if (is_space(c)) {
            if (!in_space) out.push_back(' ');
            in_space = true;
        } else {
            out.push_back(c);
            in_space = false;
        }
    }
    return trim(out);
}

bool is_word_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

// Whole-word (ASCII) containment: "push" matches "git push" but not "pushback".
bool contains_word(const std::string & haystack, const std::string & needle) {
    if (needle.empty()) return false;
    std::size_t pos = haystack.find(needle);
    while (pos != std::string::npos) {
        const bool left_ok = pos == 0 || !is_word_char(haystack[pos - 1]);
        const std::size_t end = pos + needle.size();
        const bool right_ok = end >= haystack.size() || !is_word_char(haystack[end]);
        if (left_ok && right_ok) return true;
        pos = haystack.find(needle, pos + 1);
    }
    return false;
}

bool starts_with(const std::string & text, const char * prefix) {
    const std::size_t len = std::char_traits<char>::length(prefix);
    return text.size() >= len && text.compare(0, len, prefix) == 0;
}

// An extracted clause is kept only when it opens like an explicit imperative
// or a negation ("do not ...", "never ...", "no resume", ...). Ordinary
// declarative prose is not turned into a rule.
bool looks_imperative(const std::string & low) {
    static const char * prefixes[] = {
        "do not ", "don't ", "never ", "no ", "must not ", "must never ",
        "you must not ", "you must never ", "please do not ", "please don't ",
        "avoid ", "forbid ", "stop ", "always ", "must ",
    };
    for (const char * prefix : prefixes) {
        if (starts_with(low, prefix)) return true;
    }
    return false;
}

bool is_prohibitive(const std::string & low) {
    if (starts_with(low, "always ") || starts_with(low, "must ")) return false;
    for (const char * marker : {"do not", "don't", "never", "must not", "must never",
                                "avoid", "forbid", "stop"}) {
        if (low.find(marker) != std::string::npos) return true;
    }
    return starts_with(low, "no ");
}

// The predicate lexicon. Only prohibitive rules map to executable checks;
// everything else stays advisory.
std::vector<std::string> classify(const std::string & low) {
    std::vector<std::string> out;
    if (!is_prohibitive(low)) return out;
    if (contains_word(low, "push")) out.push_back("git_push");
    if (contains_word(low, "resume")) out.push_back("resume");
    const bool response_topic = low.find("final response") != std::string::npos ||
            low.find("stop working") != std::string::npos;
    const bool task_topic = low.find("task") != std::string::npos ||
            low.find("complete") != std::string::npos || low.find("before") != std::string::npos;
    if (response_topic && task_topic) out.push_back("final_response_before_tasks");
    return out;
}

rule_family family_for(const std::vector<std::string> & predicates) {
    for (const auto & predicate : predicates) {
        if (predicate == "final_response_before_tasks") return rule_family::block_final_response;
        if (predicate == "git_push") return rule_family::block_push;
        if (predicate == "resume") return rule_family::block_resume;
    }
    return rule_family::advisory;
}

// Splits one source into sentence-like clauses while remembering exact byte
// offsets. Terminators stay out of the span; leading/trailing space is trimmed.
struct clause {
    std::size_t offset = 0;
    std::string text;
};

std::vector<clause> split_clauses(const std::string & text) {
    std::vector<clause> out;
    std::size_t start = 0;
    auto flush = [&](std::size_t end) {
        std::size_t begin = start;
        while (begin < end && is_space(text[begin])) ++begin;
        std::size_t last = end;
        while (last > begin && is_space(text[last - 1])) --last;
        if (last > begin) out.push_back({begin, text.substr(begin, last - begin)});
        start = end + 1;
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '\n') { flush(i); continue; }
        if (c != '.' && c != '!' && c != '?' && c != ';') continue;
        // A terminator ends a clause only when followed by space or end of text.
        if (i + 1 < text.size() && !is_space(text[i + 1])) continue;
        flush(i);
    }
    if (start < text.size()) {
        std::size_t begin = start;
        while (begin < text.size() && is_space(text[begin])) ++begin;
        if (begin < text.size()) out.push_back({begin, text.substr(begin)});
    }
    return out;
}

std::string padded_index(std::size_t index) {
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "%04zu", index);
    return buffer;
}

bool command_surface(const std::string & tool_low, const nlohmann::json & args) {
    static const char * tool_markers[] = {
        "exec", "shell", "command", "pty", "terminal", "process", "run", "push",
    };
    for (const char * marker : tool_markers) {
        if (tool_low.find(marker) != std::string::npos) return true;
    }
    if (args.is_object()) {
        for (const char * key : {"command", "cmd", "script", "shell_command", "argv"}) {
            if (args.contains(key) && !args.at(key).is_null()) return true;
        }
    }
    return false;
}

bool matches_push(const std::string & tool_low, const nlohmann::json & args) {
    if (tool_low.find("push") != std::string::npos) return true;
    if (!command_surface(tool_low, args)) return false;
    const std::string text = to_lower_ascii(args.dump());
    return contains_word(text, "push");
}

bool matches_resume(const std::string & tool_low, const nlohmann::json & args) {
    if (tool_low.find("resume") != std::string::npos) return true;
    if (args.is_object() && args.contains("action") && args.at("action").is_string()) {
        if (contains_word(to_lower_ascii(args.at("action").get<std::string>()), "resume")) return true;
    }
    if (!command_surface(tool_low, args)) return false;
    return contains_word(to_lower_ascii(args.dump()), "resume");
}

bool has_predicate(const rule & r, const std::string & predicate) {
    return std::find(r.predicates.begin(), r.predicates.end(), predicate) != r.predicates.end();
}

violation blocked_by(const rule & r, const std::string & detail) {
    violation v;
    v.blocked = true;
    v.rule_id = r.id;
    v.family = family_name(r.family);
    v.verbatim = r.verbatim;
    v.source_id = r.source.source_id;
    v.offset = r.source.offset;
    v.reason = "standing order: " + r.verbatim + " [source " + r.source.source_id +
            "@" + std::to_string(r.source.offset) + "]" +
            (detail.empty() ? std::string() : " (" + detail + ")");
    return v;
}

} // namespace

const char * family_name(rule_family value) {
    switch (value) {
        case rule_family::block_push:           return "block_push";
        case rule_family::block_resume:         return "block_resume";
        case rule_family::block_final_response: return "block_final_response";
        case rule_family::advisory:             break;
    }
    return "advisory";
}

const char * enforcement_name(enforcement value) {
    return value == enforcement::enforced ? "enforced" : "advisory";
}

nlohmann::json violation::to_json() const {
    return {
        {"blocked", blocked},
        {"rule_id", rule_id},
        {"family", family},
        {"verbatim", verbatim},
        {"source_id", source_id},
        {"offset", offset},
        {"reason", reason},
    };
}

bool standing_orders::add_source(const std::string & source_id, const std::string & text,
        std::string * error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (source_id.empty()) {
        if (error) *error = "source_id must be non-empty";
        return false;
    }
    if (source_id.size() > 512) {
        if (error) *error = "source_id is bounded to 512 bytes";
        return false;
    }
    if (text.size() > max_source_bytes_) {
        if (error) *error = "instruction source exceeds " + std::to_string(max_source_bytes_) + " bytes";
        return false;
    }
    auto it = std::find_if(sources_.begin(), sources_.end(),
            [&](const source_text & s) { return s.id == source_id; });
    if (it == sources_.end()) {
        if (sources_.size() >= max_sources) {
            if (error) *error = "standing-order source limit reached";
            return false;
        }
        sources_.push_back({source_id, text});
    } else {
        it->text = text;
    }
    compile();
    return true;
}

bool standing_orders::remove_source(const std::string & source_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const auto before = sources_.size();
    sources_.erase(std::remove_if(sources_.begin(), sources_.end(),
            [&](const source_text & s) { return s.id == source_id; }), sources_.end());
    if (sources_.size() == before) return false;
    compile();
    return true;
}

void standing_orders::clear() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    sources_.clear();
    rules_.clear();
}

std::size_t standing_orders::compile() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    rules_.clear();
    ++revision_;
    std::size_t index = 0;
    bool truncated = false;
    for (const auto & source : sources_) {
        for (const auto & c : split_clauses(source.text)) {
            const std::string low = collapse_ws(to_lower_ascii(c.text));
            if (low.empty() || !looks_imperative(low)) continue;
            if (rules_.size() >= max_rules) { truncated = true; break; }
            rule r;
            r.id = "so-" + padded_index(index++);
            r.verbatim = c.text;
            r.source.source_id = source.id;
            r.source.offset = c.offset;
            r.source.length = c.text.size();
            r.predicates = classify(low);
            r.family = family_for(r.predicates);
            r.state = r.predicates.empty() ? enforcement::advisory : enforcement::enforced;
            rules_.push_back(std::move(r));
        }
        if (truncated) break;
    }
    return rules_.size();
}

std::vector<std::string> standing_orders::source_ids() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(sources_.size());
    for (const auto & s : sources_) out.push_back(s.id);
    return out;
}

uint64_t standing_orders::revision() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return revision_;
}

violation standing_orders::check_tool(const std::string & tool_name,
        const nlohmann::json & args) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const std::string tool_low = to_lower_ascii(tool_name);
    for (const auto & r : rules_) {
        if (r.state != enforcement::enforced) continue;
        if (has_predicate(r, "git_push") && matches_push(tool_low, args)) {
            return blocked_by(r, "tool " + tool_name + " would push");
        }
        if (has_predicate(r, "resume") && matches_resume(tool_low, args)) {
            return blocked_by(r, "tool " + tool_name + " would resume");
        }
    }
    return {};
}

violation standing_orders::check_action(const std::string & action) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const std::string low = to_lower_ascii(action);
    for (const auto & r : rules_) {
        if (r.state != enforcement::enforced) continue;
        if (has_predicate(r, "resume") && low.find("resume") != std::string::npos) {
            return blocked_by(r, "action " + action + " is forbidden");
        }
    }
    return {};
}

violation standing_orders::check_final_response(bool tasks_open) const {
    if (!tasks_open) return {};
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    for (const auto & r : rules_) {
        if (r.state != enforcement::enforced) continue;
        if (has_predicate(r, "final_response_before_tasks")) {
            return blocked_by(r, "tasks are still open; finish them before the final response");
        }
    }
    return {};
}

nlohmann::json standing_orders::rules_json() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & r : rules_) {
        out.push_back({
            {"id", r.id},
            {"verbatim", r.verbatim},
            {"source_id", r.source.source_id},
            {"offset", r.source.offset},
            {"length", r.source.length},
            {"family", family_name(r.family)},
            {"enforcement", enforcement_name(r.state)},
            {"predicates", r.predicates},
        });
    }
    return out;
}

nlohmann::json standing_orders::status_json() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::size_t enforced = 0;
    std::size_t advisory = 0;
    for (const auto & r : rules_) {
        if (r.state == enforcement::enforced) ++enforced;
        else ++advisory;
    }
    return {
        {"schema", kSchema},
        {"sources", sources_.size()},
        {"source_ids", source_ids()},
        {"rules", rules_.size()},
        {"enforced", enforced},
        {"advisory", advisory},
        {"list", rules_json()},
    };
}

std::string standing_orders::serialize() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    nlohmann::json sources = nlohmann::json::array();
    for (const auto & s : sources_) sources.push_back({{"id", s.id}, {"text", s.text}});
    return nlohmann::json({{"schema", kSchema}, {"sources", std::move(sources)}}).dump();
}

bool standing_orders::deserialize(const std::string & payload, std::string * error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(payload);
    } catch (const std::exception & e) {
        if (error) *error = std::string("standing orders payload is not JSON: ") + e.what();
        return false;
    }
    if (!parsed.is_object() || parsed.value("schema", std::string()) != kSchema) {
        if (error) *error = "standing orders payload has an unknown schema";
        return false;
    }
    if (!parsed.contains("sources") || !parsed.at("sources").is_array()) {
        if (error) *error = "standing orders payload has no sources array";
        return false;
    }
    if (parsed.at("sources").size() > max_sources) {
        if (error) *error = "standing orders payload exceeds the source limit";
        return false;
    }
    std::vector<source_text> loaded;
    for (const auto & item : parsed.at("sources")) {
        if (!item.is_object() || !item.contains("id") || !item.at("id").is_string() ||
                !item.contains("text") || !item.at("text").is_string()) {
            if (error) *error = "standing orders source entry is malformed";
            return false;
        }
        const std::string id = item.at("id").get<std::string>();
        const std::string text = item.at("text").get<std::string>();
        if (id.empty() || text.size() > max_source_bytes_) {
            if (error) *error = "standing orders source entry is out of bounds";
            return false;
        }
        loaded.push_back({id, text});
    }
    sources_ = std::move(loaded);
    compile();
    return true;
}

namespace {

struct shared_state {
    std::mutex mutex;
    std::shared_ptr<standing_orders> orders;
    family_filter_fn filter;
};

shared_state & shared_instance() {
    static shared_state state;
    return state;
}

} // namespace

void install_shared(std::shared_ptr<standing_orders> orders, family_filter_fn filter) {
    auto & state = shared_instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.orders = std::move(orders);
    state.filter = std::move(filter);
}

std::shared_ptr<standing_orders> shared() {
    auto & state = shared_instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.orders;
}

namespace {

family_filter_fn shared_filter() {
    auto & state = shared_instance();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.filter;
}

bool filter_allows(const violation & verdict) {
    const auto filter = shared_filter();
    if (!filter) return true;
    rule_family family = rule_family::advisory;
    if (verdict.family == family_name(rule_family::block_push)) family = rule_family::block_push;
    else if (verdict.family == family_name(rule_family::block_resume)) family = rule_family::block_resume;
    else if (verdict.family == family_name(rule_family::block_final_response)) family = rule_family::block_final_response;
    return filter(family);
}

} // namespace

violation check_shared_tool(const std::string & tool_name, const nlohmann::json & args) {
    const auto orders = shared();
    if (!orders) return violation{};
    violation verdict = orders->check_tool(tool_name, args);
    if (verdict.blocked && !filter_allows(verdict)) return violation{};
    return verdict;
}

violation check_shared_action(const std::string & action) {
    const auto orders = shared();
    if (!orders) return violation{};
    violation verdict = orders->check_action(action);
    if (verdict.blocked && !filter_allows(verdict)) return violation{};
    return verdict;
}

violation check_shared_final_response(bool tasks_open) {
    const auto orders = shared();
    if (!orders) return violation{};
    violation verdict = orders->check_final_response(tasks_open);
    if (verdict.blocked && !filter_allows(verdict)) return violation{};
    return verdict;
}

void standing_orders::set_max_source_bytes(std::size_t value) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (value >= 1) max_source_bytes_ = value;
}

std::size_t standing_orders::max_source_bytes_limit() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return max_source_bytes_;
}

} // namespace server_standing_orders
