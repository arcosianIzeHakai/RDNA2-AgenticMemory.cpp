#include "server-prompt-compiler.h"

#include <iostream>
#include <stdexcept>

using namespace server_prompt_compiler;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

// Deterministic word-count tokenizer: one token per whitespace-separated word.
static size_t word_counter(const std::string & text) {
    size_t count = 0;
    bool in_word = false;
    for (const char c : text) {
        const bool space = c == ' ' || c == '\n' || c == '\t';
        if (!space && !in_word) ++count;
        in_word = !space;
    }
    return count;
}

static zone_spec make_zone(const std::string & name, zone_role role, const std::string & text,
        size_t budget = 0) {
    zone_spec zone;
    zone.name = name;
    zone.role = role;
    zone.text = text;
    zone.token_budget = budget;
    return zone;
}

int main() {
    try {
        CHECK(std::string(zone_role_name(zone_role::frozen_prefix)) == "frozen_prefix");
        zone_role parsed_role = zone_role::volatile_tail;
        CHECK(parse_zone_role("static_layer", parsed_role) && parsed_role == zone_role::static_layer);
        CHECK(!parse_zone_role("bogus", parsed_role));

        // --- token-exact layout ---
        compile_request req;
        req.zones.push_back(make_zone("system", zone_role::frozen_prefix, "You are a helpful assistant."));
        req.zones.push_back(make_zone("history", zone_role::static_layer, "user asked one question"));
        req.zones.push_back(make_zone("tail", zone_role::volatile_tail, "current step is running"));
        req.context_tokens = 100;
        req.output_reserve = 10;
        req.safety_margin = 5;
        auto result = compile(req, word_counter);
        CHECK(result.ok());
        CHECK(result.failure == failure_class::none);
        CHECK(result.available_tokens == 85);
        CHECK(result.total_tokens == 5 + 4 + 4);
        CHECK(result.render == "You are a helpful assistant.user asked one questioncurrent step is running");
        CHECK(result.zones.size() == 3);
        CHECK(result.zones[0].tokens == 5 && result.zones[2].tokens == 4);
        CHECK(result.lint_issues.empty());
        CHECK(result_to_json(result).at("ok").get<bool>());

        // A missing tokenizer is an invalid request, not a selector failure.
        result = compile(req, token_counter{});
        CHECK(result.failure == failure_class::invalid);
        CHECK(std::string(failure_class_name(result.failure)) == "invalid");

        // An unnamed zone is invalid too.
        compile_request unnamed = req;
        unnamed.zones[0].name.clear();
        CHECK(compile(unnamed, word_counter).failure == failure_class::invalid);

        // --- per-zone budget ---
        compile_request zoned = req;
        zoned.zones[0].token_budget = 3; // 5 tokens
        result = compile(zoned, word_counter);
        CHECK(result.failure == failure_class::budget);
        CHECK(result.overage == 2);
        CHECK(result.zones[0].over_budget);
        CHECK(!result.zones[1].over_budget);

        // --- context budget ---
        compile_request tight = req;
        tight.context_tokens = 12;
        tight.output_reserve = 2;
        tight.safety_margin = 0;
        result = compile(tight, word_counter);
        CHECK(result.failure == failure_class::budget);
        CHECK(result.available_tokens == 10);
        CHECK(result.overage == 13 - 10);

        // --- linter: volatile text in the frozen prefix ---
        compile_request linted = req;
        linted.zones[0].text = "system built at 2026-12-15T12:00:00 for session_id=42.";
        result = compile(linted, word_counter);
        CHECK(result.failure == failure_class::lint);
        CHECK(!result.lint_issues.empty());
        CHECK(result.lint_issues[0].zone == "prefix");

        // Volatile text in the tail is expected and never linted.
        compile_request tail_volatile = req;
        tail_volatile.zones[2].text = "current step at 2026-12-15T12:00:00";
        result = compile(tail_volatile, word_counter);
        CHECK(result.ok());

        // Lint outranks budget when both would fire: the classes stay distinct.
        compile_request both = linted;
        both.zones[0].token_budget = 1;
        result = compile(both, word_counter);
        CHECK(result.failure == failure_class::lint);
        CHECK(result.overage > 0);

        // --- RAMPART as the selector input ---
        server_rampart::registry rampart;
        server_rampart::block block;
        block.kind = server_rampart::block_kind::task;
        block.id = "task-1";
        block.content = "summarize the failing test";
        std::string error;
        CHECK(rampart.add(block, error));
        server_rampart::block evidence;
        evidence.kind = server_rampart::block_kind::evidence;
        evidence.id = "evidence-1";
        evidence.content = "the test output shows one assertion";
        CHECK(rampart.add(evidence, error));
        const auto selection = rampart.select(64, word_counter, 1);
        CHECK(selection.status == server_rampart::selection_status::selected);

        compile_request with_rampart;
        with_rampart.zones.push_back(make_zone("system", zone_role::frozen_prefix, "You are a helpful assistant."));
        with_rampart.rampart = selection;
        with_rampart.has_rampart = true;
        with_rampart.context_tokens = 256;
        result = compile(with_rampart, word_counter);
        CHECK(result.ok());
        CHECK(result.rampart_status == server_rampart::selection_status::selected);
        CHECK(!result.rampart_over_budget);
        // The RAMPART zone carries the selector's per-block sizes.
        CHECK(result.zones.back().name == "rampart");
        CHECK(result.zones.back().block_count == selection.blocks.size());
        CHECK(result.zones.back().block_tokens.size() == selection.blocks.size());
        // Token-exact layout: the total is exactly the sum of the per-zone
        // counts. The word counter can merge across a boundary, so the
        // rendered text never counts more than the layout says.
        size_t zone_sum = 0;
        for (const auto & zone : result.zones) zone_sum += zone.tokens;
        CHECK(result.total_tokens == zone_sum);
        CHECK(word_counter(result.render) <= result.total_tokens);

        // Selector failure: impossible selection, distinct from over-budget.
        server_rampart::selection impossible;
        impossible.status = server_rampart::selection_status::impossible;
        impossible.error = "no token counter";
        compile_request selector_req = with_rampart;
        selector_req.rampart = impossible;
        result = compile(selector_req, word_counter);
        CHECK(result.failure == failure_class::selector);
        CHECK(result.error == "no token counter");
        CHECK(!result.rampart_over_budget);

        // Over-budget selection: critical blocks are kept and reported.
        server_rampart::registry crowded;
        server_rampart::block critical;
        critical.kind = server_rampart::block_kind::working_state_item;
        critical.id = "ws-current";
        critical.subkind = "current_step";
        critical.content = "one two three four five six seven eight";
        CHECK(crowded.add(critical, error));
        const auto over = crowded.select(2, word_counter, 1);
        CHECK(over.status == server_rampart::selection_status::over_budget);
        CHECK(!over.offending_ids.empty());
        compile_request over_req;
        over_req.rampart = over;
        over_req.has_rampart = true;
        over_req.context_tokens = 256;
        result = compile(over_req, word_counter);
        CHECK(result.failure == failure_class::budget);
        CHECK(result.rampart_over_budget);
        CHECK(result.failure != failure_class::selector);
        CHECK(result.rampart_offending_ids == over.offending_ids);
        const auto over_json = result_to_json(result);
        CHECK(over_json.at("rampart_over_budget").get<bool>());
        CHECK(over_json.at("failure").get<std::string>() == "budget");

        // A selection whose budget zone exceeds the tail budget is a budget
        // failure even when RAMPART itself reported the overage.
        compile_request context_tight;
        context_tight.rampart = over;
        context_tight.has_rampart = true;
        context_tight.context_tokens = 4;
        context_tight.safety_margin = 0;
        CHECK(compile(context_tight, word_counter).failure == failure_class::budget);

        // --- JSON zone description ---
        const auto described = zones_to_json(req.zones);
        CHECK(described.size() == 3);
        CHECK(described[0].at("role").get<std::string>() == "frozen_prefix");
        CHECK(described[0].at("bytes").get<size_t>() == std::string("You are a helpful assistant.").size());

        std::cout << "PASS test-prompt-compiler checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-prompt-compiler checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
