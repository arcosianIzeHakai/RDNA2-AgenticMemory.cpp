// Model-free CPU checks for RAMPART (1187): registry identity, runtime
// priority assignment, deterministic transformation/selection and the
// projection persistence contract.
#include "server-rampart.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace server_rampart;
using json = server_rampart::json;

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("rampart assertion failed"); } } while (0)

// Deterministic stand-in for the projection tokenizer: four bytes per token,
// counted once per rendered candidate block.
static size_t token_calls = 0;
static std::set<std::string> tokenized_texts;
static size_t test_counter(const std::string & text) {
    ++token_calls;
    if (!tokenized_texts.insert(text).second) {
        throw std::runtime_error("a candidate block was tokenized twice in one selection");
    }
    return (text.size() + 3) / 4;
}

static void reset_counter() {
    token_calls = 0;
    tokenized_texts.clear();
}

static block make_block(block_kind kind, const std::string & id, const std::string & content,
        uint64_t seq = 0, const std::string & source = std::string()) {
    block value;
    value.kind = kind;
    value.id = id;
    value.content = content;
    value.updated_seq = seq;
    value.provenance.source_id = source;
    value.provenance.branch_id = "main";
    return value;
}

static void add_block(registry & reg, block value) {
    std::string error;
    CHECK(reg.add(std::move(value), error));
    CHECK(error.empty());
}

static std::vector<std::string> ids_of(const std::vector<block> & values) {
    std::vector<std::string> out;
    for (const auto & value : values) out.push_back(value.id);
    return out;
}

static bool has_audit(const selection & sel, const std::string & block_id, const std::string & reason) {
    for (const auto & entry : sel.audit) {
        if (entry.block_id == block_id && entry.reason == reason) return true;
    }
    return false;
}

int main() {
    try {
        // ---- runtime priority table -------------------------------------
        {
            const std::vector<std::pair<std::pair<block_kind, std::string>, priority_level>> table = {
                {{block_kind::working_state_item, "current_step"}, priority_level::critical},
                {{block_kind::working_state_item, "constraint"}, priority_level::critical},
                {{block_kind::constraint, ""}, priority_level::critical},
                {{block_kind::working_state_item, "open_item"}, priority_level::high},
                {{block_kind::working_state_item, "goal"}, priority_level::high},
                {{block_kind::task, ""}, priority_level::high},
                {{block_kind::plan, ""}, priority_level::high},
                {{block_kind::working_state_item, "decision"}, priority_level::normal},
                {{block_kind::working_state_item, "key_value"}, priority_level::normal},
                {{block_kind::evidence, ""}, priority_level::normal},
                {{block_kind::decision, ""}, priority_level::normal},
                {{block_kind::working_state_item, "closed"}, priority_level::low},
            };
            for (const auto & row : table) {
                const auto assigned = assign_priority(row.first.first, row.first.second);
                CHECK(assigned.value == row.second);
                CHECK(assigned.rule.rfind("runtime:", 0) == 0);
            }
            CHECK(assign_priority(block_kind::constraint, "", true).value == priority_level::low);
            CHECK(assign_priority(block_kind::constraint, "", true).rule == "runtime:superseded->low");
            // A caller cannot declare its own priority: the runtime table wins.
            registry reg;
            block claim = make_block(block_kind::evidence, "evidence-claim", "ordinary evidence");
            claim.priority = priority_level::critical;
            claim.priority_rule = "user:declared->critical";
            add_block(reg, claim);
            CHECK(reg.blocks().at(0).priority == priority_level::normal);
            CHECK(reg.blocks().at(0).priority_rule == "runtime:evidence->normal");
        }

        // ---- working state is subdivided per item, never one block -----
        {
            registry reg;
            const json working_state = {
                {"goal", json{{"text", "ship RAMPART"}, {"source_id", "src-goal"}}},
                {"current_step", json{{"text", "write the tests"}, {"source_id", "src-step"}}},
                {"constraints", json::array({
                    json{{"text", "never drop critical"}, {"source_id", "src-c1"}},
                    json{{"text", "keep the prefix frozen"}, {"source_id", "src-c2"}},
                    json{{"text", "no byte budget"}, {"source_id", "src-c3"}}})},
                {"open_items", json::array({
                    json{{"text", "wire the projection"}, {"source_id", "src-o1"}},
                    json{{"text", "write the ledger"}, {"source_id", "src-o2"}}})},
                {"decisions", json::array({
                    json{{"text", "tokens are authoritative"}, {"source_id", "src-d1"}},
                    json{{"text", "priority is runtime-assigned"}, {"source_id", "src-d2"}}})},
                {"key_values", json::array({
                    json{{"text", "context=4096"}, {"source_id", "src-k1"}},
                    json{{"text", "branch=main"}, {"source_id", "src-k2"}}})},
            };
            std::string error;
            CHECK(reg.add_working_state(working_state, "main", error));
            CHECK(error.empty());
            CHECK(reg.size() == 3 + 1 + 1 + 2 + 2 + 2); // constraints + goal + step + opens + decisions + keys
            size_t critical = 0, high = 0, normal = 0;
            for (const auto & value : reg.blocks()) {
                if (value.priority == priority_level::critical) ++critical;
                if (value.priority == priority_level::high) ++high;
                if (value.priority == priority_level::normal) ++normal;
            }
            CHECK(critical == 4); // current step + three constraints
            CHECK(high == 3);     // goal + two open items
            CHECK(normal == 4);   // two decisions + two key values
            // No block holds the whole working state.
            for (const auto & value : reg.blocks()) {
                CHECK(value.content.find("tool_activity") == std::string::npos);
            }
            // A closed item is low priority.
            registry closed;
            const json closed_state = {
                {"open_items", json::array({
                    json{{"text", "old item"}, {"source_id", "src-old"}, {"closed", true}}})},
            };
            CHECK(closed.add_working_state(closed_state, "main", error));
            CHECK(closed.blocks().at(0).priority == priority_level::low);
        }

        // ---- deterministic ordering: priority, recency, kind, id --------
        {
            registry ordered;
            block open_item = make_block(block_kind::working_state_item, "ws-open", "open item", 9, "src-open");
            open_item.subkind = "open_item";
            add_block(ordered, open_item);
            add_block(ordered, make_block(block_kind::constraint, "constraint-b", "second constraint", 5, "src-b"));
            add_block(ordered, make_block(block_kind::constraint, "constraint-a", "first constraint", 5, "src-a"));
            add_block(ordered, make_block(block_kind::evidence, "evidence-a", "evidence text", 9));
            add_block(ordered, make_block(block_kind::decision, "decision-z", "old decision", 9));
            add_block(ordered, make_block(block_kind::working_state_item, "ws-key", "key value", 9, "src-k"));
            reset_counter();
            const selection sel = ordered.select(4096, test_counter, 1234);
            CHECK(sel.status == selection_status::selected);
            const std::vector<std::string> expected = {
                "constraint-a", "constraint-b", // critical, then id
                "ws-open",                     // high
                "evidence-a", "ws-key", "decision-z", // normal: recency tie, kind order
            };
            CHECK(ids_of(sel.blocks) == expected);
            // Same inputs, same output.
            reset_counter();
            const selection again = ordered.select(4096, test_counter, 1234);
            CHECK(ids_of(again.blocks) == expected);
        }

        // ---- merge rules ------------------------------------------------
        {
            // Constraints join both wordings.
            registry reg;
            add_block(reg, make_block(block_kind::constraint, "c-1", "must keep the prefix frozen", 2, "src-c1"));
            add_block(reg, make_block(block_kind::constraint, "c-1", "must never drop critical", 1, "src-c2"));
            reset_counter();
            selection sel = reg.select(4096, test_counter);
            CHECK(sel.blocks.size() == 1);
            CHECK(sel.blocks.at(0).content.find("must keep the prefix frozen") != std::string::npos);
            CHECK(sel.blocks.at(0).content.find("must never drop critical") != std::string::npos);
            CHECK(sel.blocks.at(0).content.find("[also]") != std::string::npos);
            CHECK(has_audit(sel, "c-1", "merged_into"));
        }
        {
            // Tasks merge only on identical canonical text.
            registry reg;
            add_block(reg, make_block(block_kind::task, "t-1", "index the corpus", 2));
            add_block(reg, make_block(block_kind::task, "t-1", "index   the\ncorpus", 1));
            reset_counter();
            selection sel = reg.select(4096, test_counter);
            CHECK(sel.blocks.size() == 1);
            CHECK(has_audit(sel, "t-1", "merged_into"));

            registry different;
            add_block(different, make_block(block_kind::task, "t-2", "index the corpus", 2));
            add_block(different, make_block(block_kind::task, "t-2", "index the other corpus", 1));
            reset_counter();
            sel = different.select(4096, test_counter);
            CHECK(sel.blocks.size() == 2); // both kept
        }
        {
            // Decisions: supersession replaces the active entry, history stays.
            registry reg;
            add_block(reg, make_block(block_kind::decision, "d-1", "use the byte budget", 2));
            add_block(reg, make_block(block_kind::decision, "d-1", "use the token budget", 1));
            reset_counter();
            selection sel = reg.select(4096, test_counter);
            CHECK(sel.blocks.size() == 1);
            CHECK(sel.blocks.at(0).content == "use the byte budget");
            CHECK(has_audit(sel, "d-1", "merged_into"));
            const json saved = reg.to_json();
            CHECK(saved.at("blocks").size() == 2); // the older stays in the registry/archive
        }
        {
            // Evidence merges by source id with a combined reference.
            registry reg;
            add_block(reg, make_block(block_kind::evidence, "e-1", "first citation", 2, "src-e"));
            add_block(reg, make_block(block_kind::evidence, "e-2", "second citation", 1, "src-e"));
            reset_counter();
            selection sel = reg.select(4096, test_counter);
            CHECK(sel.blocks.size() == 1);
            CHECK(sel.blocks.at(0).content.find("first citation") != std::string::npos);
            CHECK(sel.blocks.at(0).content.find("second citation") != std::string::npos);
            CHECK(sel.blocks.at(0).content.find("[combined evidence refs: e-1, e-2]") != std::string::npos);
            CHECK(has_audit(sel, "e-2", "merged_into"));
        }
        {
            // Ambiguous same-id blocks: keep both for high, replace for normal.
            registry high;
            block a = make_block(block_kind::working_state_item, "ws-1", "first wording", 2, "src-a");
            a.subkind = "open_item";
            block b = make_block(block_kind::working_state_item, "ws-1", "second wording", 1, "src-b");
            b.subkind = "open_item";
            add_block(high, a);
            add_block(high, b);
            reset_counter();
            selection sel = high.select(4096, test_counter);
            CHECK(sel.blocks.size() == 2);

            registry normal;
            block c = make_block(block_kind::working_state_item, "ws-2", "first wording", 2, "src-c");
            c.subkind = "key_value";
            block d = make_block(block_kind::working_state_item, "ws-2", "second wording", 1, "src-d");
            d.subkind = "key_value";
            add_block(normal, c);
            add_block(normal, d);
            reset_counter();
            sel = normal.select(4096, test_counter);
            CHECK(sel.blocks.size() == 1);
            CHECK(sel.blocks.at(0).content == "first wording");
            CHECK(has_audit(sel, "ws-2", "merged_into"));
        }

        // ---- compression audit records ---------------------------------
        {
            registry reg;
            reg.configure(config{true, 64, 0.5, 24, 16});
            const std::string source = "src-long-value";
            const std::string content = [] {
                std::string value;
                for (int i = 0; i < 12; ++i) value += "abcdefghijklmnopqrstuvwxyz-0123456789-";
                return value;
            }();
            block low = make_block(block_kind::working_state_item, "ws-low", content, 2, source);
            low.subkind = "closed";
            add_block(reg, low);
            reset_counter();
            const selection sel = reg.select(4096, test_counter, 77);
            CHECK(sel.blocks.size() == 1);
            const std::string & compressed = sel.blocks.at(0).content;
            CHECK(compressed.size() < content.size());
            CHECK(compressed.find("archived at source " + source) != std::string::npos);
            CHECK(content.rfind(compressed.substr(0, 24), 0) == 0); // excerpt is a real prefix
            CHECK(has_audit(sel, "ws-low", "compressed"));
            CHECK(reg.status().compressions >= 1);
            // The exact text is still in the registry, not lost.
            bool exact_retained = false;
            const json saved_blocks = reg.to_json().at("blocks");
            for (const auto & value : saved_blocks) {
                if (value.value("content", std::string()) == content) exact_retained = true;
            }
            CHECK(exact_retained);
        }

        // ---- over-budget semantics -------------------------------------
        {
            registry reg;
            add_block(reg, make_block(block_kind::constraint, "c-a", std::string(40, 'a'), 2, "src-a"));
            add_block(reg, make_block(block_kind::constraint, "c-b", std::string(40, 'b'), 1, "src-b"));
            reset_counter();
            const selection sel = reg.select(5, test_counter, 1234);
            CHECK(sel.status == selection_status::over_budget);
            CHECK(sel.over_budget());
            CHECK(sel.ok()); // the selector itself produced a usable result
            CHECK(!sel.error.empty());
            CHECK(sel.error.find("over budget") != std::string::npos);
            CHECK(sel.overage > 0);
            CHECK(sel.offending_ids.size() == 2);
            CHECK(sel.blocks.size() == 2); // the server proceeds with every critical block
            CHECK(sel.token_total > sel.token_budget);
            CHECK(reg.status().over_budget_events == 1);
            CHECK(reg.status().last_over_budget_ms == 1234);
            // The server path: an over-budget selection is accepted, never a
            // hard failure. Only the projection assembler may refuse a prompt
            // that does not fit the context window afterwards.
            size_t rendered = 0;
            if (sel.over_budget()) rendered = sel.blocks.size();
            CHECK(rendered == 2);
            // A second event accumulates the counters.
            reset_counter();
            reg.select(5, test_counter, 1235);
            CHECK(reg.status().over_budget_events == 2);
            CHECK(reg.status().last_over_budget_ms == 1235);
        }
        {
            // Impossible request: no token counter, no byte fallback.
            registry reg;
            add_block(reg, make_block(block_kind::task, "t", "task"));
            const selection sel = reg.select(10, token_counter());
            CHECK(sel.status == selection_status::impossible);
            CHECK(!sel.ok());
            CHECK(sel.error.find("impossible request") != std::string::npos);
            CHECK(sel.blocks.empty());
            CHECK(sel.render.empty());
        }

        // ---- budget selection is token-based ---------------------------
        {
            registry reg;
            reg.configure(config{true, 64, 0.5, 16, 16});
            for (int i = 0; i < 8; ++i) {
                add_block(reg, make_block(block_kind::evidence, "e-" + std::to_string(i),
                        std::string(32, 'x'), static_cast<uint64_t>(i + 1), "src-" + std::to_string(i)));
            }
            reset_counter();
            const selection sel = reg.select(40, test_counter);
            CHECK(sel.status == selection_status::selected);
            CHECK(sel.token_total <= 40);
            CHECK(sel.blocks.size() < 8);
            // No critical blocks: the whole budget is available to normal blocks.
            // Each rendered evidence line is 72 bytes = 18 tokens here, so two
            // blocks (36) fit and a third (54) does not.
            CHECK(sel.blocks.size() == 2);
            // Every candidate was tokenized exactly once; no duplicates.
            CHECK(token_calls == 8);
        }

        // ---- persistence round-trip and fork isolation -----------------
        {
            registry parent;
            parent.configure(config{true, 32, 0.6, 48, 8});
            std::string error;
            const json working_state = {
                {"goal", json{{"text", "persist me"}, {"source_id", "src-goal"}}},
                {"constraints", json::array({
                    json{{"text", "keep this exact"}, {"source_id", "src-c"}}})},
            };
            CHECK(parent.add_working_state(working_state, "main", error));
            parent.mark_migrated(std::string(64, 'a'));
            parent.set_source_revision("rev-1");
            // One over-budget selection so the cumulative counters are non-zero.
            reset_counter();
            const selection over = parent.select(1, test_counter, 4242);
            CHECK(over.status == selection_status::over_budget);
            CHECK(parent.status().over_budget_events == 1);
            CHECK(parent.status().last_over_budget_ms == 4242);
            const json saved = parent.to_json();
            CHECK(saved.at("migrations").get<uint64_t>() == 1);

            registry loaded;
            CHECK(loaded.from_json(saved, error));
            CHECK(error.empty());
            CHECK(loaded.size() == parent.size());
            CHECK(loaded.branch_id() == "main");
            CHECK(loaded.migrations() == 1);
            CHECK(loaded.source_revision() == "rev-1");
            CHECK(loaded.settings().critical_budget_share == 0.6);
            registry inherited;
            inherited.inherit_history(saved);
            CHECK(inherited.status().over_budget_events == 1);
            CHECK(inherited.status().last_over_budget_ms == 4242);

            // A persisted priority string is re-derived, never trusted.
            json tampered = saved;
            tampered.at("blocks").at(0)["priority"] = "critical";
            tampered.at("blocks").at(0)["kind"] = "evidence";
            registry rederived;
            CHECK(rederived.from_json(tampered, error));
            CHECK(rederived.blocks().at(0).priority == priority_level::normal);
            CHECK(rederived.blocks().at(0).priority_rule == "runtime:evidence->normal");
            json broken = saved;
            broken.at("blocks").at(0)["priority"] = "made-up";
            registry rejected;
            CHECK(!rejected.from_json(broken, error));
            CHECK(!error.empty());

            // Fork isolation: the fork inherits a copy at fork time; mutating
            // it never reaches the parent registry or its saved projection.
            registry fork;
            CHECK(fork.from_json(saved, error));
            fork.fork_to("fork-branch");
            CHECK(fork.forks() == 1);
            CHECK(fork.branch_id() == "fork-branch");
            add_block(fork, make_block(block_kind::task, "fork-only", "fork work", 99));
            CHECK(fork.size() == parent.size() + 1);
            CHECK(parent.size() == saved.at("blocks").size());
            registry parent_reloaded;
            CHECK(parent_reloaded.from_json(saved, error));
            CHECK(parent_reloaded.size() == fork.size() - 1);
            for (const auto & value : parent_reloaded.blocks()) {
                CHECK(value.id != "fork-only");
            }
        }

        // ---- acceptance: a constraint survives truncation --------------
        {
            // "Before": the old tail policy keeps the newest blocks only, so an
            // older constraint is truncated at the budget boundary.
            // "After": RAMPART keeps the critical constraint and compresses or
            // drops lower-priority blocks instead.
            registry reg;
            reg.configure(config{true, 256, 0.5, 24, 32});
            add_block(reg, make_block(block_kind::constraint, "constraint-keep", "always keep the prefix frozen", 1, "src-constraint"));
            for (int i = 0; i < 40; ++i) {
                block value = make_block(block_kind::working_state_item, "kv-" + std::to_string(i),
                        "key value " + std::to_string(i) + " with some ordinary text", static_cast<uint64_t>(i + 2),
                        "src-kv-" + std::to_string(i));
                value.subkind = "key_value";
                add_block(reg, value);
            }
            reset_counter();
            const size_t budget = 60;
            // Full-budget pass gives the exact per-block token counts.
            const selection full = reg.select(1 << 20, test_counter);
            std::map<std::string, size_t> cost;
            for (const auto & value : full.blocks) cost[value.id] = value.token_count;
            reset_counter();
            const selection after = reg.select(budget, test_counter);
            bool constraint_survives = false;
            for (const auto & value : after.blocks) {
                if (value.id == "constraint-keep") constraint_survives = true;
            }
            CHECK(constraint_survives);
            CHECK(after.render.find("always keep the prefix frozen") != std::string::npos);
            CHECK(after.token_total <= budget);

            // The deterministic "before" trace: newest-first truncation with
            // the same measured per-block costs and budget.
            std::vector<std::pair<uint64_t, std::string>> by_recency;
            for (const auto & value : reg.blocks()) by_recency.push_back({value.updated_seq, value.id});
            std::sort(by_recency.begin(), by_recency.end(),
                    [](const auto & a, const auto & b) { return a.first > b.first; });
            size_t used = 0;
            bool before_survives = false;
            for (const auto & value : by_recency) {
                const size_t block_cost = cost.at(value.second);
                if (used + block_cost > budget) break;
                used += block_cost;
                if (value.second == "constraint-keep") before_survives = true;
            }
            CHECK(!before_survives); // the constraint is at the truncation boundary
            std::printf("acceptance trace: budget=%zu before=constraint_truncated after=constraint_kept tokens=%zu/%zu\n",
                    budget, after.token_total, budget);
            std::printf("  before (newest-first truncation):");
            size_t printed = 0;
            for (const auto & value : by_recency) {
                if (printed++ >= 8) break;
                std::printf(" %s", value.second.c_str());
            }
            std::printf(" ...\n  after (RAMPART):");
            for (const auto & value : after.blocks) std::printf(" %s(%zu)", value.id.c_str(), value.token_count);
            std::printf("\n  after audit: %zu compressed, %zu merged, %zu dropped\n",
                    static_cast<size_t>(std::count_if(after.audit.begin(), after.audit.end(),
                            [](const audit_entry & e) { return e.reason == "compressed"; })),
                    static_cast<size_t>(std::count_if(after.audit.begin(), after.audit.end(),
                            [](const audit_entry & e) { return e.reason == "merged_into"; })),
                    static_cast<size_t>(std::count_if(after.audit.begin(), after.audit.end(),
                            [](const audit_entry & e) { return e.reason == "dropped_low_priority"; })));
        }

        // ---- auto-compact coexistence ----------------------------------
        {
            // The tail budget goes to zero once the base prompt reaches the
            // context limit: auto-compact owns that case, with or without
            // RAMPART enabled.
            const size_t context = 4096;
            const size_t reserve = 512;
            CHECK(tail_budget(context, reserve, 1000) == context - reserve - 1000 - 32);
            CHECK(tail_budget(context, reserve, context - reserve) == 0);
            CHECK(tail_budget(context, reserve, context - reserve + 10) == 0);
            CHECK(tail_budget(context, reserve, context + 100) == 0);
            CHECK(tail_budget(0, reserve, 0) == 0);

            // An over-limit projection with RAMPART enabled: the registry
            // selects nothing to add (no critical blocks), so the prompt that
            // auto-compact sees is byte-identical.
            registry reg;
            reg.configure(config{true, 64, 0.5, 16, 16});
            for (int i = 0; i < 12; ++i) {
                add_block(reg, make_block(block_kind::evidence, "e-" + std::to_string(i),
                        std::string(64, 'y'), static_cast<uint64_t>(i + 1), "src-" + std::to_string(i)));
            }
            const size_t base_tokens = context; // already over the limit
            const size_t budget = tail_budget(context, reserve, base_tokens);
            CHECK(budget == 0);
            reset_counter();
            const selection nothing = reg.select(budget, test_counter);
            CHECK(nothing.status == selection_status::selected);
            CHECK(nothing.blocks.empty());
            CHECK(nothing.render.empty());

            // Simulated auto-compact batching: split an over-limit document
            // into context-sized batches and archive each exact batch. With
            // RAMPART enabled but zero tail budget the batches and the exact
            // archived text are unchanged.
            const std::string document = std::string(9000, 'z');
            const size_t batch_limit = 4096;
            auto run_batches = [&](bool rampart_enabled) {
                std::vector<std::string> batches;
                std::map<std::string, std::string> archive;
                size_t offset = 0;
                size_t batch = 0;
                while (offset < document.size()) {
                    const size_t take = std::min(batch_limit, document.size() - offset);
                    const std::string exact = document.substr(offset, take);
                    const std::string id = "batch-" + std::to_string(batch++);
                    archive[id] = exact;
                    batches.push_back(id);
                    offset += take;
                }
                if (rampart_enabled) {
                    // RAMPART only decorates the tail; it never removes a
                    // batch or changes an archived byte.
                    const selection tail = reg.select(tail_budget(context, reserve, base_tokens), test_counter);
                    CHECK(tail.blocks.empty());
                }
                return std::make_pair(batches, archive);
            };
            reset_counter();
            const auto without = run_batches(false);
            reset_counter();
            const auto with = run_batches(true);
            CHECK(without.first == with.first);
            CHECK(without.second == with.second);
            CHECK(with.first.size() == 3);
            std::string reassembled;
            for (const auto & id : with.first) reassembled += with.second.at(id);
            CHECK(reassembled == document); // every byte archived exactly once
            std::printf("auto-compact trace: context=%zu reserve=%zu base=%zu tail_budget=%zu batches=%zu archived_bytes=%zu rampart_blocks=%zu\n",
                    context, reserve, base_tokens, budget, with.first.size(), reassembled.size(),
                    nothing.blocks.size());
        }

        // ---- a compressed block points at the archived exact copy -----
        {
            std::map<std::string, std::string> archive; // source id -> exact text
            const std::string source = "aux-0123456789abcdef";
            const std::string exact = [] {
                std::string value = "the exact archived constraint text that must remain recoverable";
                for (int i = 0; i < 8; ++i) value += " and its nuance " + std::to_string(i);
                return value;
            }();
            archive[source] = exact;
            registry reg;
            reg.configure(config{true, 64, 0.5, 20, 16});
            block value = make_block(block_kind::working_state_item, "ws-archive", exact, 1, source);
            value.subkind = "closed";
            add_block(reg, value);
            reset_counter();
            const selection sel = reg.select(4096, test_counter);
            CHECK(sel.blocks.size() == 1);
            const std::string & compressed = sel.blocks.at(0).content;
            CHECK(compressed.find(source) != std::string::npos);
            CHECK(archive.count(source) == 1);
            CHECK(archive.at(source) == exact);
            CHECK(exact.rfind(compressed.substr(0, 20), 0) == 0);
            CHECK(has_audit(sel, "ws-archive", "compressed"));
            // A dropped block's audit record also carries the archive reference.
            registry tight;
            tight.configure(config{true, 64, 0.0, 16, 0});
            for (int i = 0; i < 4; ++i) {
                block drop = make_block(block_kind::evidence, "drop-" + std::to_string(i),
                        std::string(40, 'q'), static_cast<uint64_t>(i + 1), "src-drop-" + std::to_string(i));
                add_block(tight, drop);
            }
            reset_counter();
            const selection dropped = tight.select(30, test_counter);
            CHECK(dropped.blocks.size() == 1);
            bool drop_reference = false;
            for (const auto & entry : dropped.audit) {
                if (entry.reason == "dropped_low_priority" && entry.target_id.rfind("src-drop-", 0) == 0) {
                    drop_reference = true;
                }
            }
            CHECK(drop_reference);
        }

        // ---- config validation -----------------------------------------
        {
            std::string error;
            config cfg;
            CHECK(config_from_json(json{{"enabled", true}, {"max_blocks", 8},
                    {"critical_budget_share", 0.25}, {"compression_floor_bytes", 64},
                    {"merge_window", 4}}, cfg, error));
            CHECK(cfg.max_blocks == 8);
            CHECK(!config_from_json(json{{"max_blocks", 0}}, cfg, error));
            CHECK(!config_from_json(json{{"critical_budget_share", 1.5}}, cfg, error));
            CHECK(!config_from_json(json{{"unknown", 1}}, cfg, error));
            CHECK(!validate_config(json::array()).empty());
        }

        std::printf("PASS test-rampart checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
