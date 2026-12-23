#include "server-prompt-compiler.h"

#include "server-agent-safety.h"

#include <algorithm>
#include <limits>

namespace server_prompt_compiler {

const char * zone_role_name(zone_role value) {
    switch (value) {
        case zone_role::frozen_prefix: return "frozen_prefix";
        case zone_role::static_layer:  return "static_layer";
        case zone_role::volatile_tail: return "volatile_tail";
    }
    return "volatile_tail";
}

bool parse_zone_role(const std::string & text, zone_role & out) {
    if (text == "frozen_prefix") { out = zone_role::frozen_prefix; return true; }
    if (text == "static_layer")  { out = zone_role::static_layer;  return true; }
    if (text == "volatile_tail") { out = zone_role::volatile_tail; return true; }
    return false;
}

const char * failure_class_name(failure_class value) {
    switch (value) {
        case failure_class::none:     return "none";
        case failure_class::invalid:  return "invalid";
        case failure_class::selector: return "selector";
        case failure_class::lint:     return "lint";
        case failure_class::budget:   return "budget";
    }
    return "invalid";
}

compile_result compile(const compile_request & request, const token_counter & counter) {
    compile_result out;
    out.available_tokens = request.context_tokens >
            request.output_reserve + request.safety_margin
            ? request.context_tokens - request.output_reserve - request.safety_margin
            : 0;

    if (!counter) {
        out.failure = failure_class::invalid;
        out.error = "no token counter was supplied";
        return out;
    }

    std::vector<std::string> prefix_texts;
    std::vector<std::string> layer_texts;
    std::string tail_text;
    for (const auto & zone : request.zones) {
        if (zone.name.empty()) {
            out.failure = failure_class::invalid;
            out.error = "every prompt zone needs a name";
            return out;
        }
        if (zone.role == zone_role::frozen_prefix) prefix_texts.push_back(zone.text);
        else if (zone.role == zone_role::static_layer) layer_texts.push_back(zone.text);
        else tail_text += zone.text;
    }

    // The linter runs before any budget decision so the two classes can never
    // be confused: volatile text in the frozen prefix is its own failure.
    const auto lint = server_agent_safety::PrefixDiagnostics::lint_prompt_zones(
            prefix_texts.empty() ? std::string() : prefix_texts.front(),
            layer_texts,
            tail_text);
    for (const auto & issue : lint) {
        out.lint_issues.push_back({issue.zone, issue.code, issue.detail});
    }

    auto push_zone = [&](const zone_spec & spec, const std::string & text,
            size_t block_count = 0, const std::vector<size_t> & block_tokens = {}) {
        compiled_zone cz;
        cz.name   = spec.name;
        cz.role   = spec.role;
        cz.text   = text;
        cz.budget = spec.token_budget;
        cz.block_count = block_count;
        cz.block_tokens = block_tokens;
        cz.tokens = counter(text);
        cz.over_budget = spec.token_budget > 0 && cz.tokens > spec.token_budget;
        out.total_tokens += cz.tokens;
        out.render += text;
        out.zones.push_back(std::move(cz));
    };

    for (const auto & zone : request.zones) {
        push_zone(zone, zone.text);
    }

    // RAMPART's selected block list is the selector input. Its own status is
    // preserved verbatim: `impossible` is the selector class, `over_budget`
    // is the budget class, and neither is turned into the other.
    if (request.has_rampart) {
        out.rampart_status = request.rampart.status;
        out.rampart_offending_ids = request.rampart.offending_ids;
        out.rampart_over_budget = request.rampart.over_budget();
        if (request.rampart.status == server_rampart::selection_status::impossible) {
            out.failure = failure_class::selector;
            out.error = request.rampart.error.empty()
                    ? "RAMPART could not produce a selection"
                    : request.rampart.error;
            return out;
        }
        zone_spec rampart_zone;
        rampart_zone.name = "rampart";
        rampart_zone.role = zone_role::volatile_tail;
        rampart_zone.token_budget = request.rampart.token_budget;
        std::vector<size_t> block_tokens;
        block_tokens.reserve(request.rampart.blocks.size());
        for (const auto & block : request.rampart.blocks) block_tokens.push_back(block.token_count);
        push_zone(rampart_zone, request.rampart.render,
                request.rampart.blocks.size(), block_tokens);
        if (out.rampart_over_budget) {
            out.overage += request.rampart.overage;
        }
    }

    for (const auto & zone : out.zones) {
        if (zone.over_budget) {
            out.overage += zone.tokens - zone.budget;
        }
    }
    if (request.context_tokens > 0 && out.total_tokens > out.available_tokens) {
        out.overage += out.total_tokens - out.available_tokens;
    }

    if (!out.lint_issues.empty()) {
        out.failure = failure_class::lint;
        out.error = "volatile text entered a frozen zone (" +
                std::to_string(out.lint_issues.size()) + " finding(s))";
        return out;
    }
    if (out.overage > 0) {
        out.failure = failure_class::budget;
        if (out.rampart_over_budget) {
            out.error = "RAMPART selection is over budget: " + request.rampart.error;
        } else if (request.context_tokens > 0 && out.total_tokens > out.available_tokens) {
            out.error = "compiled prompt does not fit the context budget";
        } else {
            out.error = "a prompt zone exceeded its token budget";
        }
        return out;
    }
    return out;
}

json result_to_json(const compile_result & value) {
    json zones = json::array();
    for (const auto & zone : value.zones) {
        json blocks = json::array();
        for (const size_t tokens : zone.block_tokens) blocks.push_back(tokens);
        zones.push_back({
            {"name", zone.name},
            {"role", zone_role_name(zone.role)},
            {"tokens", zone.tokens},
            {"budget", zone.budget},
            {"over_budget", zone.over_budget},
            {"block_count", zone.block_count},
            {"block_tokens", blocks},
        });
    }
    json lint = json::array();
    for (const auto & issue : value.lint_issues) {
        lint.push_back({{"zone", issue.zone}, {"code", issue.code}, {"detail", issue.detail}});
    }
    json offending = json::array();
    for (const auto & id : value.rampart_offending_ids) offending.push_back(id);
    return json{
        {"ok", value.ok()},
        {"failure", failure_class_name(value.failure)},
        {"error", value.error},
        {"zones", zones},
        {"total_tokens", value.total_tokens},
        {"available_tokens", value.available_tokens},
        {"overage", value.overage},
        {"lint_issues", lint},
        {"rampart_over_budget", value.rampart_over_budget},
        {"rampart_offending_ids", offending},
        {"rampart_status", value.rampart_status == server_rampart::selection_status::impossible
                ? "impossible"
                : value.rampart_status == server_rampart::selection_status::over_budget
                        ? "over_budget" : "selected"},
        {"render_bytes", value.render.size()},
    };
}

json zones_to_json(const std::vector<zone_spec> & zones) {
    json out = json::array();
    for (const auto & zone : zones) {
        out.push_back({
            {"name", zone.name},
            {"role", zone_role_name(zone.role)},
            {"budget", zone.token_budget},
            {"pinned", zone.pinned},
            {"bytes", zone.text.size()},
        });
    }
    return out;
}

} // namespace server_prompt_compiler
