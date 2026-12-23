#include "server-rampart.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace server_rampart {
namespace {

constexpr size_t MAX_ID_BYTES = 512;
constexpr size_t MAX_SOURCE_ID_BYTES = 128;
constexpr size_t MAX_BRANCH_ID_BYTES = 256;
// A merged constraint wording is bounded; past this it keeps the configured
// floor excerpt plus the archive reference instead of growing without limit.
constexpr size_t MAX_MERGED_CONSTRAINT_BYTES = 8 * 1024;

int priority_rank(priority_level value) {
    return static_cast<int>(value);
}

int kind_rank(block_kind value) {
    return static_cast<int>(value);
}

bool order_less(const block & a, const block & b) {
    const int pa = priority_rank(a.priority);
    const int pb = priority_rank(b.priority);
    if (pa != pb) return pa < pb;
    if (a.updated_seq != b.updated_seq) return a.updated_seq > b.updated_seq; // recency
    const int ka = kind_rank(a.kind);
    const int kb = kind_rank(b.kind);
    if (ka != kb) return ka < kb;
    return a.id < b.id;
}

std::string lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// Canonical text for the "identical canonical text" merge rule: trimmed with
// whitespace runs collapsed. It is only an identity key; the stored content
// stays exact.
std::string canonical_text(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    bool pending_space = false;
    for (unsigned char c : text) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            pending_space = !out.empty();
            continue;
        }
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(static_cast<char>(c));
    }
    return out;
}

// Longest prefix of at most `max_bytes` that ends on a UTF-8 boundary.
std::string utf8_prefix(const std::string & text, size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    return text.substr(0, cut);
}

bool contains_text(const std::string & haystack, const std::string & needle) {
    return !needle.empty() && haystack.find(needle) != std::string::npos;
}

int64_t wall_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string join(const std::vector<std::string> & values, const char * separator) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += separator;
        out += values[i];
    }
    return out;
}

} // namespace

const char * kind_name(block_kind value) {
    switch (value) {
        case block_kind::task: return "task";
        case block_kind::plan: return "plan";
        case block_kind::constraint: return "constraint";
        case block_kind::evidence: return "evidence";
        case block_kind::working_state_item: return "working_state_item";
        case block_kind::decision: return "decision";
    }
    return "working_state_item";
}

const char * priority_name(priority_level value) {
    switch (value) {
        case priority_level::critical: return "critical";
        case priority_level::high: return "high";
        case priority_level::normal: return "normal";
        case priority_level::low: return "low";
    }
    return "normal";
}

bool parse_kind(const std::string & text, block_kind & out) {
    if (text == "task") out = block_kind::task;
    else if (text == "plan") out = block_kind::plan;
    else if (text == "constraint") out = block_kind::constraint;
    else if (text == "evidence") out = block_kind::evidence;
    else if (text == "working_state_item") out = block_kind::working_state_item;
    else if (text == "decision") out = block_kind::decision;
    else return false;
    return true;
}

bool parse_priority(const std::string & text, priority_level & out) {
    if (text == "critical") out = priority_level::critical;
    else if (text == "high") out = priority_level::high;
    else if (text == "normal") out = priority_level::normal;
    else if (text == "low") out = priority_level::low;
    else return false;
    return true;
}

assigned_priority assign_priority(block_kind kind, const std::string & subkind, bool superseded) {
    if (superseded) return {priority_level::low, "runtime:superseded->low"};
    switch (kind) {
        case block_kind::constraint:
            return {priority_level::critical, "runtime:constraint:active->critical"};
        case block_kind::task:
            return {priority_level::high, "runtime:task:active->high"};
        case block_kind::plan:
            return {priority_level::high, "runtime:plan:active->high"};
        case block_kind::evidence:
            return {priority_level::normal, "runtime:evidence->normal"};
        case block_kind::decision:
            return {priority_level::normal, "runtime:decision:recent->normal"};
        case block_kind::working_state_item:
        default:
            if (subkind == "current_step") {
                return {priority_level::critical, "runtime:working_state_item:current_step->critical"};
            }
            if (subkind == "constraint") {
                return {priority_level::critical, "runtime:working_state_item:constraint->critical"};
            }
            if (subkind == "open_item") {
                return {priority_level::high, "runtime:working_state_item:open_item->high"};
            }
            if (subkind == "goal") {
                return {priority_level::high, "runtime:working_state_item:goal->high"};
            }
            if (subkind == "decision") {
                return {priority_level::normal, "runtime:working_state_item:decision->normal"};
            }
            if (subkind == "closed" || subkind == "superseded") {
                return {priority_level::low, "runtime:working_state_item:closed->low"};
            }
            if (subkind == "key_value") {
                return {priority_level::normal, "runtime:working_state_item:key_value->normal"};
            }
            return {priority_level::normal, "runtime:working_state_item:unclassified->normal"};
    }
}

json stats_to_json(const stats & value) {
    return json{
        {"blocks_tracked", value.blocks_tracked},
        {"critical_count", value.critical_count},
        {"compressions", value.compressions},
        {"over_budget_events", value.over_budget_events},
        {"last_over_budget_ms", value.last_over_budget_ms},
    };
}

json selection_to_json(const selection & value) {
    const char * status = value.status == selection_status::selected ? "selected" :
            (value.status == selection_status::over_budget ? "over_budget" : "impossible");
    return json{
        {"status", status},
        {"error", value.error},
        {"token_budget", value.token_budget},
        {"token_total", value.token_total},
        {"block_count", value.blocks.size()},
        {"overage", value.overage},
        {"offending_ids", value.offending_ids},
        {"audit_count", value.audit.size()},
    };
}

std::string render_block(const block & value) {
    std::string out = "- [";
    out += priority_name(value.priority);
    out += "] ";
    out += kind_name(value.kind);
    out += " ";
    out += value.id;
    if (!value.provenance.source_id.empty()) {
        out += " (source ";
        out += value.provenance.source_id;
        out += ")";
    }
    out += ": ";
    out += value.content;
    return out;
}

namespace {

// Bounded excerpt plus a pointer at the exact archived text. The reference is
// the block's archive source id when it has one; otherwise the block id is the
// stable handle into the persisted registry.
std::string compress_content(const block & value, size_t floor_bytes) {
    const std::string excerpt = utf8_prefix(value.content, floor_bytes);
    std::string reference = "\n[... " + std::to_string(value.content.size()) + " bytes compressed; exact text ";
    if (!value.provenance.source_id.empty()) reference += "archived at source " + value.provenance.source_id;
    else reference += "retained in registry block " + value.id;
    reference += "]";
    return excerpt + reference;
}

} // namespace

std::string validate_config(const json & value) {
    if (!value.is_object()) return "config must be an object";
    const std::set<std::string> allowed = {"enabled", "max_blocks", "critical_budget_share",
            "compression_floor_bytes", "merge_window"};
    for (const auto & item : value.items()) {
        if (!allowed.count(item.key())) return "unknown config field: " + item.key();
    }
    if (value.contains("enabled") && !value.at("enabled").is_boolean()) {
        return "enabled must be a boolean";
    }
    auto integer = [&](const char * key, int64_t low, int64_t high) -> std::string {
        if (!value.contains(key)) return {};
        if (!value.at(key).is_number_integer()) return std::string(key) + " must be an integer";
        const int64_t v = value.at(key).get<int64_t>();
        if (v < low || v > high) return std::string(key) + " is out of range";
        return {};
    };
    if (const auto error = integer("max_blocks", 1, 4096); !error.empty()) return error;
    if (const auto error = integer("compression_floor_bytes", 16, 65536); !error.empty()) return error;
    if (const auto error = integer("merge_window", 0, 4096); !error.empty()) return error;
    if (value.contains("critical_budget_share")) {
        if (!value.at("critical_budget_share").is_number()) {
            return "critical_budget_share must be a number";
        }
        const double share = value.at("critical_budget_share").get<double>();
        if (!(share >= 0.0 && share <= 1.0)) return "critical_budget_share must be in [0, 1]";
    }
    return {};
}

bool config_from_json(const json & value, config & out, std::string & error) {
    error = validate_config(value);
    if (!error.empty()) return false;
    config result;
    if (value.contains("enabled")) result.enabled = value.at("enabled").get<bool>();
    if (value.contains("max_blocks")) result.max_blocks = static_cast<size_t>(value.at("max_blocks").get<int64_t>());
    if (value.contains("critical_budget_share")) result.critical_budget_share = value.at("critical_budget_share").get<double>();
    if (value.contains("compression_floor_bytes")) {
        result.compression_floor_bytes = static_cast<size_t>(value.at("compression_floor_bytes").get<int64_t>());
    }
    if (value.contains("merge_window")) result.merge_window = static_cast<uint64_t>(value.at("merge_window").get<int64_t>());
    out = result;
    return true;
}

json config_to_json(const config & value) {
    return json{
        {"enabled", value.enabled},
        {"max_blocks", value.max_blocks},
        {"critical_budget_share", value.critical_budget_share},
        {"compression_floor_bytes", value.compression_floor_bytes},
        {"merge_window", value.merge_window},
    };
}

void registry::configure(const config & value) {
    config_ = value;
}

void registry::assign(block & value) const {
    const assigned_priority assigned = assign_priority(value.kind, value.subkind, value.superseded);
    value.priority = assigned.value;
    value.priority_rule = assigned.rule;
}

bool registry::add(block value, std::string & error) {
    error.clear();
    if (blocks_.size() >= MAX_BLOCKS) {
        error = "RAMPART registry is full";
        return false;
    }
    if (value.id.empty() || value.id.size() > MAX_ID_BYTES) {
        error = "RAMPART block id is empty or unbounded";
        return false;
    }
    if (value.content.empty()) {
        error = "RAMPART block content is empty";
        return false;
    }
    if (value.content.size() > MAX_BLOCK_BYTES) {
        error = "RAMPART block content exceeds its bound";
        return false;
    }
    if (value.provenance.source_id.size() > MAX_SOURCE_ID_BYTES || value.provenance.branch_id.size() > MAX_BRANCH_ID_BYTES) {
        error = "RAMPART block provenance is unbounded";
        return false;
    }
    if (value.updated_seq == 0) {
        value.updated_seq = next_seq_++;
    } else if (value.updated_seq >= next_seq_) {
        next_seq_ = value.updated_seq + 1;
    }
    assign(value);
    blocks_.push_back(std::move(value));
    return true;
}

bool registry::add_entries(const json & entries, const std::string & branch_id, std::string & error) {
    error.clear();
    if (!entries.is_array()) {
        error = "RAMPART entries are not an array";
        return false;
    }
    if (entries.size() > MAX_BLOCKS) {
        error = "RAMPART entries exceed the block bound";
        return false;
    }
    if (!branch_id.empty()) branch_id_ = branch_id;
    size_t ordinal = 0;
    for (const auto & entry : entries) {
        if (!entry.is_object()) continue;
        const std::string field = entry.value("field", std::string());
        const std::string text = entry.value("text", std::string());
        if (text.empty()) continue;
        block value;
        value.subkind = field;
        if (field == "constraint") value.kind = block_kind::constraint;
        else if (field == "decision") value.kind = block_kind::decision;
        else value.kind = block_kind::working_state_item;
        value.id = field + ":" + std::to_string(ordinal++) + ":" + entry.value("source_id", std::string());
        value.content = text;
        value.provenance.source_id = entry.value("source_id", std::string());
        value.provenance.branch_id = branch_id;
        value.updated_seq = entry.value("updated_seq", uint64_t(0));
        value.superseded = entry.value("superseded", false);
        if (value.superseded) value.subkind = "closed";
        if (!add(std::move(value), error)) return false;
    }
    return true;
}

bool registry::add_working_state(const json & working_state, const std::string & branch_id, std::string & error) {
    error.clear();
    if (!working_state.is_object()) {
        error = "RAMPART working state is not an object";
        return false;
    }
    json entries = json::array();
    auto push = [&](const char * field, const json & entry) {
        if (!entry.is_object()) return;
        const std::string text = entry.value("text", std::string());
        if (text.empty()) return;
        const bool closed = entry.value("superseded", false) || entry.value("closed", false) ||
                entry.value("status", std::string()) == "closed";
        json item = {
            {"field", field},
            {"text", text},
            {"source_id", entry.value("source_id", std::string())},
            {"superseded", closed},
        };
        entries.push_back(std::move(item));
    };
    if (working_state.contains("goal")) push("goal", working_state.at("goal"));
    if (working_state.contains("current_step")) push("current_step", working_state.at("current_step"));
    const std::map<std::string, std::string> containers = {
        {"constraints", "constraint"},
        {"open_items", "open_item"},
        {"decisions", "decision"},
        {"key_values", "key_value"},
    };
    for (const auto & item : containers) {
        if (!working_state.contains(item.first)) continue;
        const json & values = working_state.at(item.first);
        if (!values.is_array()) continue;
        for (const auto & entry : values) push(item.second.c_str(), entry);
    }
    return add_entries(entries, branch_id, error);
}

selection registry::select(size_t token_budget, const token_counter & counter, int64_t now_ms) {
    selection result;
    result.token_budget = token_budget;
    if (!counter) {
        result.status = selection_status::impossible;
        result.error = "rampart impossible request: a token counter is required (there is no parallel byte budget)";
        return result;
    }
    if (blocks_.size() > MAX_BLOCKS) {
        result.status = selection_status::impossible;
        result.error = "rampart impossible request: registry exceeds the block bound";
        return result;
    }
    if (!config_.enabled) {
        // Disabled is a valid empty selection, not a failure.
        return result;
    }

    std::vector<block> work = blocks_;
    std::stable_sort(work.begin(), work.end(), order_less);
    std::vector<bool> erased(work.size(), false);
    std::vector<audit_entry> audit;
    auto audit_push = [&](const block & value, const char * reason, const std::string & target) {
        audit.push_back({value.id, kind_name(value.kind), reason, target});
    };

    // ---- per-kind merges ---------------------------------------------------
    // merge_window bounds how many of the newest blocks of one kind take part;
    // 0 disables merging entirely.
    auto merge_groups = [&](block_kind kind, const std::function<std::string(const block &)> & key,
            const std::function<void(const std::vector<size_t> &)> & merge) {
        if (config_.merge_window == 0) return;
        std::vector<size_t> candidates;
        for (size_t i = 0; i < work.size(); ++i) {
            if (erased[i] || work[i].kind != kind) continue;
            candidates.push_back(i);
        }
        if (candidates.size() > config_.merge_window) candidates.resize(static_cast<size_t>(config_.merge_window));
        std::map<std::string, std::vector<size_t>> groups;
        for (const size_t index : candidates) groups[key(work[index])].push_back(index);
        for (auto & item : groups) {
            if (item.second.size() < 2) continue;
            merge(item.second);
        }
    };

    // Constraints: join both wordings; never dedupe away a nuance.
    merge_groups(block_kind::constraint, [](const block & value) { return lower_ascii(value.id); },
            [&](const std::vector<size_t> & group) {
        const size_t survivor = group.front();
        for (size_t i = 1; i < group.size(); ++i) {
            const size_t other = group[i];
            if (erased[other]) continue;
            if (!contains_text(work[survivor].content, work[other].content)) {
                work[survivor].content += "\n[also] " + work[other].content;
            } else {
                work[survivor].content += "\n[also, identical wording] " + work[other].content;
            }
            erased[other] = true;
            audit_push(work[other], "merged_into", work[survivor].id);
        }
        if (work[survivor].content.size() > MAX_MERGED_CONSTRAINT_BYTES) {
            work[survivor].content = compress_content(work[survivor], config_.compression_floor_bytes);
            work[survivor].archived = true;
            audit_push(work[survivor], "compressed", work[survivor].provenance.source_id);
        }
    });

    // Tasks and plans: merge only on identical canonical text.
    for (const block_kind kind : {block_kind::task, block_kind::plan}) {
        merge_groups(kind, [](const block & value) { return value.id; },
                [&](const std::vector<size_t> & group) {
            const size_t survivor = group.front();
            for (size_t i = 1; i < group.size(); ++i) {
                const size_t other = group[i];
                if (erased[other]) continue;
                if (canonical_text(work[other].content) != canonical_text(work[survivor].content)) continue;
                erased[other] = true;
                audit_push(work[other], "merged_into", work[survivor].id);
            }
        });
    }

    // Decisions: supersession replaces the active entry; the older one stays
    // in the archive (and in the persisted registry) as history.
    merge_groups(block_kind::decision, [](const block & value) { return value.id; },
            [&](const std::vector<size_t> & group) {
        const size_t survivor = group.front();
        for (size_t i = 1; i < group.size(); ++i) {
            const size_t other = group[i];
            if (erased[other]) continue;
            work[other].superseded = true;
            work[other].archived = true;
            work[other].priority = priority_level::low;
            work[other].priority_rule = "runtime:superseded->low";
            erased[other] = true;
            audit_push(work[other], "merged_into", work[survivor].id);
        }
    });

    // Evidence: merge by source id into one block with a combined reference.
    merge_groups(block_kind::evidence, [](const block & value) { return value.provenance.source_id; },
            [&](const std::vector<size_t> & group) {
        if (work[group.front()].provenance.source_id.empty()) return;
        const size_t survivor = group.front();
        std::vector<std::string> refs;
        refs.push_back(work[survivor].id);
        for (size_t i = 1; i < group.size(); ++i) {
            const size_t other = group[i];
            if (erased[other]) continue;
            if (!contains_text(work[survivor].content, work[other].content)) {
                work[survivor].content += "\n" + work[other].content;
            }
            refs.push_back(work[other].id);
            erased[other] = true;
            audit_push(work[other], "merged_into", work[survivor].id);
        }
        work[survivor].content += "\n[combined evidence refs: " + join(refs, ", ") + "]";
    });

    // Ambiguous same-id blocks of one kind: keep both for critical/high,
    // replace by recency for normal/low.
    merge_groups(block_kind::working_state_item, [](const block & value) { return value.id; },
            [&](const std::vector<size_t> & group) {
        const size_t survivor = group.front();
        for (size_t i = 1; i < group.size(); ++i) {
            const size_t other = group[i];
            if (erased[other]) continue;
            if (canonical_text(work[other].content) == canonical_text(work[survivor].content)) {
                erased[other] = true;
                audit_push(work[other], "merged_into", work[survivor].id);
                continue;
            }
            if (work[survivor].priority == priority_level::critical ||
                    work[survivor].priority == priority_level::high) {
                continue; // keep both
            }
            erased[other] = true;
            audit_push(work[other], "merged_into", work[survivor].id);
        }
    });

    // ---- stale versions demoted -------------------------------------------
    {
        std::map<std::pair<int, std::string>, std::vector<size_t>> groups;
        for (size_t i = 0; i < work.size(); ++i) {
            if (erased[i]) continue;
            groups[{kind_rank(work[i].kind), work[i].id}].push_back(i);
        }
        for (auto & item : groups) {
            if (item.second.size() < 2) continue;
            size_t newest = item.second.front();
            for (const size_t index : item.second) {
                if (work[index].updated_seq > work[newest].updated_seq) newest = index;
            }
            for (const size_t index : item.second) {
                if (index == newest) continue;
                work[index].superseded = true;
                work[index].priority = priority_level::low;
                work[index].priority_rule = "runtime:stale->low";
            }
        }
    }

    // ---- capacity ---------------------------------------------------------
    if (config_.max_blocks > 0) {
        size_t kept = 0;
        for (size_t i = 0; i < work.size(); ++i) {
            if (erased[i]) continue;
            if (work[i].pinned || work[i].priority == priority_level::critical) continue;
            if (kept < config_.max_blocks) {
                ++kept;
                continue;
            }
            erased[i] = true;
            audit_push(work[i], "dropped_low_priority", work[i].provenance.source_id);
        }
    }

    // ---- low-priority compression ----------------------------------------
    for (auto & value : work) {
        if (value.priority != priority_level::low) continue;
        if (value.pinned || value.superseded) continue;
        if (value.content.size() <= config_.compression_floor_bytes) continue;
        const std::string compressed = compress_content(value, config_.compression_floor_bytes);
        if (compressed.size() >= value.content.size()) continue;
        value.content = compressed;
        value.archived = true;
        audit_push(value, "compressed", value.provenance.source_id);
    }

    std::vector<block> survivors;
    survivors.reserve(work.size());
    for (size_t i = 0; i < work.size(); ++i) {
        if (!erased[i]) survivors.push_back(std::move(work[i]));
    }

    // ---- one tokenization pass per candidate block -----------------------
    for (auto & value : survivors) {
        value.token_count = counter(render_block(value));
    }
    std::stable_sort(survivors.begin(), survivors.end(), order_less);

    // ---- admission --------------------------------------------------------
    std::vector<block> admitted;
    size_t total = 0;
    size_t critical_count = 0;
    for (const auto & value : survivors) {
        if (!(value.pinned || value.priority == priority_level::critical)) continue;
        admitted.push_back(value);
        total += value.token_count;
        ++critical_count;
    }
    if (total > token_budget) {
        result.status = selection_status::over_budget;
        result.overage = total - token_budget;
        std::string id_list;
        for (const auto & value : admitted) {
            result.offending_ids.push_back(value.id);
            if (result.offending_ids.size() <= 8) id_list += (id_list.empty() ? "" : ",") + value.id;
        }
        if (result.offending_ids.size() > 8) id_list += ",+" + std::to_string(result.offending_ids.size() - 8);
        result.error = "rampart over budget: critical blocks need " + std::to_string(total) +
                " tokens but the budget is " + std::to_string(token_budget) +
                " (overage " + std::to_string(result.overage) + ", offending: " + id_list +
                "); the server keeps every critical block";
        // Every non-critical block that lost its place to the critical
        // overflow is still audited; it remains in the registry.
        for (const auto & value : survivors) {
            if (value.pinned || value.priority == priority_level::critical) continue;
            audit_push(value, "dropped_low_priority", value.provenance.source_id);
        }
    } else {
        // critical_budget_share reserves headroom for critical content. The
        // reservation is not handed to lower priorities when unused, which
        // keeps the survival guarantee monotone as the registry grows.
        const size_t reserve = critical_count == 0 ? 0 :
                std::min(token_budget, static_cast<size_t>(std::ceil(
                        config_.critical_budget_share * static_cast<double>(token_budget))));
        const size_t ceiling = token_budget - std::max(total, reserve);
        size_t noncritical = 0;
        for (const auto & value : survivors) {
            if (value.pinned || value.priority == priority_level::critical) continue;
            if (value.archived && value.superseded) continue;
            if (noncritical + value.token_count > ceiling || total + value.token_count > token_budget) {
                audit_push(value, "dropped_low_priority", value.provenance.source_id);
                continue;
            }
            admitted.push_back(value);
            noncritical += value.token_count;
            total += value.token_count;
        }
    }
    std::stable_sort(admitted.begin(), admitted.end(), order_less);

    result.blocks = std::move(admitted);
    result.audit = std::move(audit);
    result.token_total = total;
    if (!result.blocks.empty()) {
        result.render = "[RAMPART tail selection: " + std::to_string(result.blocks.size()) +
                " blocks, " + std::to_string(result.token_total) + "/" +
                std::to_string(result.token_budget) +
                " tokens, priority assigned by the runtime]";
        for (const auto & value : result.blocks) {
            result.render += "\n";
            result.render += render_block(value);
        }
    }

    stats_.blocks_tracked = blocks_.size();
    stats_.critical_count = 0;
    for (const auto & value : survivors) {
        if (value.priority == priority_level::critical) ++stats_.critical_count;
    }
    size_t compressed = 0;
    for (const auto & entry : result.audit) {
        if (entry.reason == "compressed") ++compressed;
    }
    stats_.compressions += compressed;
    if (result.over_budget()) {
        ++stats_.over_budget_events;
        stats_.last_over_budget_ms = now_ms != 0 ? now_ms : wall_ms();
    }
    audit_ = result.audit;
    if (audit_.size() > MAX_AUDIT_RETAINED) {
        audit_.erase(audit_.begin(), audit_.end() - static_cast<std::ptrdiff_t>(MAX_AUDIT_RETAINED));
    }
    return result;
}

json registry::to_json() const {
    json out = json::object();
    out["schema"] = 1;
    out["branch_id"] = branch_id_;
    out["prefix_sha256"] = prefix_sha256_;
    out["source_revision"] = source_revision_;
    out["migrations"] = migrations_;
    out["forks"] = forks_;
    out["next_seq"] = next_seq_;
    out["config"] = config_to_json(config_);
    json blocks = json::array();
    for (const auto & value : blocks_) {
        json item = json::object();
        item["kind"] = kind_name(value.kind);
        item["id"] = value.id;
        // Recorded for the reader; never trusted on load.
        item["priority"] = priority_name(value.priority);
        item["priority_rule"] = value.priority_rule;
        item["pinned"] = value.pinned;
        item["content"] = value.content;
        item["provenance"] = json{
            {"source_id", value.provenance.source_id},
            {"branch_id", value.provenance.branch_id},
        };
        item["token_count"] = value.token_count;
        item["updated_seq"] = value.updated_seq;
        item["subkind"] = value.subkind;
        item["superseded"] = value.superseded;
        item["archived"] = value.archived;
        blocks.push_back(std::move(item));
    }
    out["blocks"] = std::move(blocks);
    out["stats"] = stats_to_json(stats_);
    json audit = json::array();
    for (const auto & entry : audit_) {
        audit.push_back(json{
            {"block_id", entry.block_id},
            {"kind", entry.kind},
            {"reason", entry.reason},
            {"target_id", entry.target_id},
        });
    }
    out["audit"] = std::move(audit);
    return out;
}

bool registry::from_json(const json & value, std::string & error) {
    error.clear();
    stats_ = stats{};
    if (!value.is_object()) {
        error = "RAMPART registry is not an object";
        return false;
    }
    if (value.value("schema", int64_t(0)) != 1) {
        error = "RAMPART registry schema is unsupported";
        return false;
    }
    config cfg;
    if (value.contains("config") && !config_from_json(value.at("config"), cfg, error)) return false;
    const std::string branch_id = value.value("branch_id", std::string());
    if (branch_id.size() > MAX_BRANCH_ID_BYTES) {
        error = "RAMPART branch id is unbounded";
        return false;
    }
    const std::string prefix = value.value("prefix_sha256", std::string());
    if (!prefix.empty() && prefix.size() != 64) {
        error = "RAMPART prefix identity is malformed";
        return false;
    }
    const std::string source_revision = value.value("source_revision", std::string());
    if (source_revision.size() > 128) {
        error = "RAMPART source revision is unbounded";
        return false;
    }
    std::vector<block> loaded;
    if (value.contains("blocks")) {
        const json & blocks = value.at("blocks");
        if (!blocks.is_array() || blocks.size() > MAX_BLOCKS) {
            error = "RAMPART registry blocks are not a bounded array";
            return false;
        }
        for (const auto & item : blocks) {
            if (!item.is_object()) {
                error = "RAMPART registry contains a non-object block";
                return false;
            }
            block entry;
            const std::string kind = item.value("kind", std::string());
            if (!parse_kind(kind, entry.kind)) {
                error = "RAMPART registry block has an unknown kind";
                return false;
            }
            entry.id = item.value("id", std::string());
            if (entry.id.empty() || entry.id.size() > MAX_ID_BYTES) {
                error = "RAMPART registry block id is empty or unbounded";
                return false;
            }
            entry.content = item.value("content", std::string());
            if (entry.content.empty() || entry.content.size() > MAX_BLOCK_BYTES) {
                error = "RAMPART registry block content is empty or unbounded";
                return false;
            }
            entry.pinned = item.value("pinned", false);
            entry.subkind = item.value("subkind", std::string());
            entry.superseded = item.value("superseded", false);
            entry.archived = item.value("archived", false);
            entry.updated_seq = item.value("updated_seq", uint64_t(0));
            entry.token_count = item.value("token_count", uint64_t(0));
            if (item.contains("provenance")) {
                const json & saved_provenance = item.at("provenance");
                if (!saved_provenance.is_object()) {
                    error = "RAMPART registry block provenance is not an object";
                    return false;
                }
                entry.provenance.source_id = saved_provenance.value("source_id", std::string());
                entry.provenance.branch_id = saved_provenance.value("branch_id", std::string());
            }
            if (entry.provenance.source_id.size() > MAX_SOURCE_ID_BYTES ||
                    entry.provenance.branch_id.size() > MAX_BRANCH_ID_BYTES) {
                error = "RAMPART registry block provenance is unbounded";
                return false;
            }
            // A persisted priority must still be a known name, but it is
            // discarded: the runtime table is the only authority.
            if (item.contains("priority")) {
                const std::string text = item.value("priority", std::string());
                priority_level ignored;
                if (!parse_priority(text, ignored)) {
                    error = "RAMPART registry block has an unknown priority";
                    return false;
                }
            }
            assign(entry);
            loaded.push_back(std::move(entry));
        }
    }
    blocks_ = std::move(loaded);
    stats_.blocks_tracked = blocks_.size();
    config_ = cfg;
    branch_id_ = branch_id;
    prefix_sha256_ = prefix;
    source_revision_ = source_revision;
    migrations_ = value.value("migrations", uint64_t(0));
    forks_ = value.value("forks", uint64_t(0));
    next_seq_ = value.value("next_seq", uint64_t(1));
    for (const auto & entry : blocks_) next_seq_ = std::max(next_seq_, entry.updated_seq + 1);
    if (value.contains("stats") && value.at("stats").is_object()) {
        const json & saved = value.at("stats");
        stats_.blocks_tracked = static_cast<size_t>(saved.value("blocks_tracked", uint64_t(0)));
        stats_.critical_count = static_cast<size_t>(saved.value("critical_count", uint64_t(0)));
        stats_.compressions = static_cast<size_t>(saved.value("compressions", uint64_t(0)));
        stats_.over_budget_events = saved.value("over_budget_events", uint64_t(0));
        stats_.last_over_budget_ms = saved.value("last_over_budget_ms", int64_t(0));
        stats_.blocks_tracked = blocks_.size();
    }
    audit_.clear();
    if (value.contains("audit") && value.at("audit").is_array()) {
        for (const auto & item : value.at("audit")) {
            if (!item.is_object()) continue;
            audit_entry entry;
            entry.block_id = item.value("block_id", std::string());
            entry.kind = item.value("kind", std::string());
            entry.reason = item.value("reason", std::string());
            entry.target_id = item.value("target_id", std::string());
            if (entry.reason != "compressed" && entry.reason != "dropped_low_priority" &&
                    entry.reason != "merged_into") continue;
            audit_.push_back(std::move(entry));
            if (audit_.size() >= MAX_AUDIT_RETAINED) break;
        }
    }
    return true;
}

void registry::fork_to(const std::string & branch_id) {
    branch_id_ = branch_id;
    ++forks_;
}

void registry::mark_migrated(const std::string & prefix_sha256) {
    prefix_sha256_ = prefix_sha256;
    ++migrations_;
}

void registry::inherit_history(const json & previous) {
    if (!previous.is_object() || !previous.contains("stats") || !previous.at("stats").is_object()) return;
    const json & saved = previous.at("stats");
    stats_.compressions += static_cast<size_t>(saved.value("compressions", uint64_t(0)));
    stats_.over_budget_events += saved.value("over_budget_events", uint64_t(0));
    stats_.last_over_budget_ms = std::max(stats_.last_over_budget_ms,
            saved.value("last_over_budget_ms", int64_t(0)));
}

size_t tail_budget(size_t context_tokens, size_t output_reserve, size_t base_tokens,
        size_t safety_margin) {
    if (context_tokens == 0) return 0;
    const size_t reserved = output_reserve > context_tokens ? context_tokens : output_reserve;
    const size_t available = context_tokens - reserved;
    if (base_tokens >= available) return 0;
    const size_t headroom = available - base_tokens;
    return headroom > safety_margin ? headroom - safety_margin : 0;
}

} // namespace server_rampart
