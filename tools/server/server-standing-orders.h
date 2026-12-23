#pragma once
// 1166 - Standing-orders compiler.
//
// Trusted instruction text (an operator message or an instruction file) is
// compiled into rules that are kept VERBATIM: every rule is the exact byte span
// it was extracted from, never a paraphrase, together with a source id and the
// byte offset in that source. A deterministic predicate lexicon maps the rules
// it recognizes to executable checks:
//
//   "do not push"            -> block a tool/command that pushes
//   "no resume"              -> block the resume action
//   "do not stop working and do not generate a final response before all
//    tasks have been completed" -> block an attempted final response while
//                                  Argus/working-state tasks remain open
//
// A rule the lexicon does not recognize stays advisory: it is listed, never
// silently dropped, and never reported as enforced.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace server_standing_orders {

enum class rule_family : uint8_t {
    advisory           = 0,
    block_push         = 1,
    block_resume       = 2,
    block_final_response = 3,
};

enum class enforcement : uint8_t {
    advisory = 0,
    enforced = 1,
};

const char * family_name(rule_family value);
const char * enforcement_name(enforcement value);

// One trusted instruction source. `source_id` is caller-chosen and unique,
// for example "message:3" or "file:D:/prompts/orders.md".
struct source_span {
    std::string source_id;
    std::size_t offset = 0; // byte offset of the verbatim span in the source text
    std::size_t length = 0;
};

struct rule {
    std::string id;        // stable: "so-" + zero-padded index in source order
    std::string verbatim;  // exact substring of the source text
    source_span source;
    rule_family family = rule_family::advisory;
    enforcement state = enforcement::advisory;
    // Recognized predicates ("git_push", "resume", "final_response_before_tasks").
    // Empty means the rule is advisory.
    std::vector<std::string> predicates;
};

struct violation {
    bool blocked = false;
    std::string rule_id;
    std::string family;
    std::string verbatim;
    std::string source_id;
    std::size_t offset = 0;
    std::string reason;

    nlohmann::json to_json() const;
};

class standing_orders {
public:
    static constexpr std::size_t max_source_bytes = 256 * 1024;
    static constexpr std::size_t max_sources      = 64;
    static constexpr std::size_t max_rules        = 256;

    // Runtime bound from the standing_orders feature registry.
    void set_max_source_bytes(std::size_t value);
    std::size_t max_source_bytes_limit() const;

    // Adds (or replaces) one trusted source and recompiles. Text over the
    // bound is an error, never silently truncated.
    bool add_source(const std::string & source_id, const std::string & text,
            std::string * error = nullptr);
    bool remove_source(const std::string & source_id);
    void clear();

    // Deterministic extraction + classification. Idempotent.
    std::size_t compile();

    const std::vector<rule> & rules() const noexcept { return rules_; }
    std::vector<std::string> source_ids() const;
    // Monotonic revision: every recompile (source added/removed/reloaded)
    // advances it. Step-level loop detection treats it as progress.
    uint64_t revision() const;

    // Checks. A blocked violation carries the verbatim rule and its source id.
    violation check_tool(const std::string & tool_name, const nlohmann::json & args) const;
    violation check_action(const std::string & action) const;
    // Only a rule that explicitly covers final responses blocks, and only
    // while tasks remain open.
    violation check_final_response(bool tasks_open) const;

    nlohmann::json rules_json() const;
    nlohmann::json status_json() const;

    // Persistence: schema-tagged JSON holding the trusted sources; a reload
    // recompiles them, so the verbatim spans are always re-derivable.
    std::string serialize() const;
    bool deserialize(const std::string & payload, std::string * error = nullptr);

private:
    struct source_text {
        std::string id;
        std::string text;
    };
    // The shared instance is read by concurrent dispatch preflights while an
    // operator may add a source; recursive so compile() can be called from
    // add_source()/deserialize() under the same lock.
    mutable std::recursive_mutex mutex_;
    std::vector<source_text> sources_;
    std::vector<rule> rules_;
    uint64_t revision_ = 0;
    std::size_t max_source_bytes_ = max_source_bytes;
};

// Process-wide instance used by dispatch preflights that do not own a runtime
// hub (the MCP dispatcher). The runtime installs its instance at init; tests
// install their own. Nothing installed means no standing orders, so existing
// dispatch behavior is unchanged. The optional family filter lets the owner
// honor the feature toggle and per-family switches without teaching the
// dispatcher about the runtime hub.
using family_filter_fn = std::function<bool(rule_family)>;
void install_shared(std::shared_ptr<standing_orders> orders, family_filter_fn filter = {});
std::shared_ptr<standing_orders> shared();
violation check_shared_tool(const std::string & tool_name, const nlohmann::json & args);
violation check_shared_action(const std::string & action);
violation check_shared_final_response(bool tasks_open);

} // namespace server_standing_orders
