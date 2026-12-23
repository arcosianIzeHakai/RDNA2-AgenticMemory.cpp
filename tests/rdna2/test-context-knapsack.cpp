#include "server-runtime-hub.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace server_memory_intel;

static unsigned checks = 0;
#define CHECK(value) do { ++checks; if (!(value)) throw std::runtime_error("check failed at " + std::to_string(__LINE__)); } while (false)

static void environment(const char * key, const std::string & value) {
#if defined(_WIN32)
    if (_putenv_s(key, value.c_str())) throw std::runtime_error("cannot set private fixture environment");
#else
    if (setenv(key, value.c_str(), 1)) throw std::runtime_error("cannot set private fixture environment");
#endif
}

int main(int argc, char ** argv) {
    try {
        CHECK(argc == 2);
        const auto base = fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name() == L"D:");
#endif
        const auto root = base / ("context-pack-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "workspace");
        environment("LOCALAPPDATA", (root / "local-app-data").u8string());
        environment("APPDATA", (root / "app-data").u8string());
        environment("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string());
        environment("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        environment("LLAMA_RUNTIME_MODELS_DIR", (root / "missing-models").u8string());
        for (const char * key : {"LLAMA_RUNTIME_EMBED_MODEL", "LLAMA_RUNTIME_RERANK_MODEL", "LLAMA_RUNTIME_SMALL_MODEL"}) {
            environment(key, (root / "missing-models" / "absent.gguf").u8string());
        }
        environment("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");

        const std::vector<context_candidate> inputs = {
            {"high-value", "fact", "first", 6, 1000, 1, false},
            {"required", "constraint", "retain exact caveat", 5, 1, 10, true},
            {"small", "fact", "second", 3, 8, 2, false},
            {"second-required", "constraint", "retain this too", 2, 1, 9, true},
            {"invalid", "fact", "not selected", 1, std::numeric_limits<double>::infinity(), 0, false}
        };
        auto packed = pack_context_knapsack(inputs, 10);
        CHECK(packed.total_tokens == 10);
        CHECK(packed.omitted_pinned.empty());
        CHECK(packed.selected.size() == 3);
        CHECK(packed.selected.front().id == "required");
        CHECK(packed.selected.back().id == "second-required");
        packed = pack_context_knapsack(inputs, 5);
        CHECK(packed.total_tokens == 5);
        CHECK(packed.selected.size() == 1);
        CHECK(packed.selected[0].id == "required");
        CHECK(packed.omitted_pinned == std::vector<std::string>{"second-required"});
        packed = pack_context_knapsack(inputs, std::numeric_limits<size_t>::max());
        CHECK(packed.total_tokens == 16);
        CHECK(packed.selected.size() == 4);
        CHECK(packed.omitted_pinned.empty());
        const std::vector<context_candidate> exact = {
            {"a", "fact", "a", 6, 60, 0, false},
            {"b", "fact", "b", 5, 50, 0, false},
            {"c", "fact", "c", 5, 50, 0, false},
            {"d", "fact", "d", 4, 30, 0, false}
        };
        packed = pack_context_knapsack(exact, 10);
        CHECK(packed.total_value == 100);
        CHECK(packed.selected.size() == 2 && packed.selected[0].id == "b" && packed.selected[1].id == "c");

        // 1160 - real per-candidate value changes the selection: at the same
        // costs the constant-valued set fills the budget with many cheap items
        // while the real values keep the one item that is worth most.
        const std::vector<context_candidate> priced = {
            {"big",   "fact", "big",   6, 12.0, 0, false},
            {"small", "fact", "small", 3,  6.0, 0, false},
            {"tiny",  "fact", "tiny",  1,  5.0, 0, false}
        };
        const auto priced_pack = pack_context_knapsack(priced, 6);
        CHECK(priced_pack.selected.size() == 1 && priced_pack.selected[0].id == "big");
        CHECK(priced_pack.total_value == 12.0);
        std::vector<context_candidate> flat = priced;
        for (auto & candidate : flat) candidate.value = 1.0;
        const auto flat_pack = pack_context_knapsack(flat, 6);
        CHECK(flat_pack.selected.size() == 2);
        CHECK(flat_pack.selected[0].id == "small" && flat_pack.selected[1].id == "tiny");
        CHECK(flat_pack.total_value == 2.0);

        // 1160 - budget edges: nothing fits, and everything fits.
        const std::vector<context_candidate> edge = {
            {"a", "fact", "a", 4, 2.0, 0, false},
            {"b", "fact", "b", 3, 1.0, 0, false}
        };
        const auto none_pack = pack_context_knapsack(edge, 0);
        CHECK(none_pack.selected.empty() && none_pack.total_tokens == 0 && none_pack.total_value == 0.0);
        const auto all_pack = pack_context_knapsack(edge, 7);
        CHECK(all_pack.selected.size() == 2 && all_pack.total_tokens == 7 && all_pack.total_value == 3.0);

        auto & hub = server_runtime_hub::RuntimeHub::instance();
        auto & memory = hub.memory_intel();
        const memory_scope scope{"context-fixture", "chat", "main"};
        std::string error;
        CHECK(memory.core_memory_append(scope, "facts", "PINNED_CONTEXT_3871 exact caveat", error));
        const auto core = memory.render_tail_block(scope);
        CHECK(core.find("PINNED_CONTEXT_3871") != std::string::npos);
        const auto count = [](const std::string & value) { return value.size(); };
        const std::string uncertainty = "VERIFIED_PENDING_948271";
        hub.queue_uncertainty_evidence(scope.profile_id, scope.conversation_id, scope.branch_id, uncertainty);
        std::string admitted;
        const std::string tight = hub.render_prompt_tail_context(scope.profile_id, scope.conversation_id, scope.branch_id,
                "exact caveat", core.size() + 2, count, &admitted);
        CHECK(tight.find("PINNED_CONTEXT_3871") != std::string::npos);
        CHECK(tight.find(uncertainty) == std::string::npos);
        CHECK(admitted.empty());
        const size_t roomy_budget = core.size() + uncertainty.size() + 8;
        const auto roomy = hub.render_prompt_tail_context(scope.profile_id, scope.conversation_id, scope.branch_id,
                "exact caveat", roomy_budget, count, &admitted);
        CHECK(roomy.size() <= roomy_budget);
        CHECK(roomy.find(uncertainty) != std::string::npos);
        CHECK(admitted == uncertainty);
        // 1160 - the packed selection is the final prompt tail, in candidate
        // order and joined by the separator: core memory first, the uncertainty
        // evidence last, separated by exactly one blank line.
        CHECK(roomy.find("PINNED_CONTEXT_3871") != std::string::npos);
        CHECK(roomy.find("PINNED_CONTEXT_3871") < roomy.find(uncertainty));
        CHECK(roomy.compare(roomy.size() - uncertainty.size(), uncertainty.size(), uncertainty) == 0);
        CHECK(roomy.compare(roomy.size() - uncertainty.size() - 2, 2, "\n\n") == 0);
        hub.acknowledge_prompt_tail_uncertainty(scope.profile_id, scope.conversation_id, admitted);
        const auto after = hub.render_prompt_tail_context(scope.profile_id, scope.conversation_id, scope.branch_id,
                "exact caveat", roomy_budget, count, &admitted);
        CHECK(after.find(uncertainty) == std::string::npos);
        CHECK(admitted.empty());
        CHECK(after.find("PINNED_CONTEXT_3871") != std::string::npos);
        // 1160 - measured fixed-top-k comparison on a planted archive-backed
        // workload: a required constraint ranks below query-matching noise, so
        // a rank-truncating top-k policy drops it while the knapsack keeps it
        // under the same token budget.
        const memory_scope workload{"context-workload", "chat", "main"};
        const int64_t workload_now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::string workload_error;
        for (int i = 0; i < 8; ++i) {
            CHECK(memory.upsert_fact(workload, fact_kind::fact, "deployment", "topic-" + std::to_string(i),
                    "deployment note number " + std::to_string(i) + " with filler text",
                    0.9, "src-noise", 100 + i, false, &workload_error) > 0);
        }
        CHECK(memory.upsert_fact(workload, fact_kind::constraint, "ops", "policy",
                "never delete production data", 0.8, "src-policy", 200, false, &workload_error) > 0);
        const auto retrieved = memory.retrieve_facts(workload, "deployment note", 512, workload_now, {}, &workload_error);
        CHECK(!retrieved.empty());
        std::vector<context_candidate> workload_candidates;
        size_t constraint_index = SIZE_MAX;
        for (size_t i = 0; i < retrieved.size(); ++i) {
            const auto & fact = retrieved[i];
            const bool required = fact.is_trauma || fact.kind == fact_kind::constraint;
            context_candidate candidate;
            candidate.id       = "fact:" + std::to_string(i);
            candidate.role     = required ? "constraint" : "fact";
            candidate.content  = render_fact_block({fact});
            candidate.tokens   = int(estimate_tokens(candidate.content));
            candidate.value    = (1.0 + std::clamp(fact.confidence, 0.0, 1.0)) / (1.0 + static_cast<double>(i));
            candidate.priority = required ? 90 : 50;
            candidate.pinned   = required;
            if (required) constraint_index = workload_candidates.size();
            workload_candidates.push_back(std::move(candidate));
        }
        CHECK(constraint_index != SIZE_MAX && workload_candidates.size() >= 3);
        // The budget covers only the first two ranked candidates, but is large
        // enough for the pinned constraint alone.
        const size_t workload_budget = std::max<size_t>(workload_candidates[constraint_index].tokens,
                size_t(workload_candidates[0].tokens + workload_candidates[1].tokens));
        const auto workload_packed = pack_context_knapsack(workload_candidates, workload_budget);
        bool knapsack_kept = false;
        for (const auto & item : workload_packed.selected)
            if (item.id == workload_candidates[constraint_index].id) knapsack_kept = true;
        size_t topk_used = 0;
        double topk_value = 0.0;
        bool topk_kept = false;
        for (const auto & candidate : workload_candidates) {
            if (size_t(candidate.tokens) > workload_budget - topk_used) break;
            topk_used += size_t(candidate.tokens);
            topk_value += candidate.value;
            if (candidate.id == workload_candidates[constraint_index].id) topk_kept = true;
        }
        std::printf("1160 measured: candidates=%zu budget=%zu constraint_rank=%zu "
                "fixed_topk_kept=%d fixed_topk_value=%.3f knapsack_kept=%d knapsack_value=%.3f\n",
                workload_candidates.size(), workload_budget, constraint_index,
                int(topk_kept), topk_value, int(knapsack_kept), workload_packed.total_value);
        CHECK(!topk_kept);
        CHECK(knapsack_kept);
        CHECK(workload_packed.total_tokens <= workload_budget);
        // The live tail consumer keeps the required constraint too (roomy
        // budget: the tight-budget pinned retention is proven above with the
        // core-memory fixture).
        std::string workload_admitted;
        const auto workload_tail = hub.render_prompt_tail_context(workload.profile_id, workload.conversation_id,
                workload.branch_id, "deployment note", 4096, count, &workload_admitted);
        CHECK(workload_tail.find("never delete production data") != std::string::npos);
        std::cout << "context knapsack host checks=" << checks << " PASS; fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
