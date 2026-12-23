#include "server-completion-archive.h"

#include <cstdio>
#include <stdexcept>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

int main() {
    using server_memory_archive::json;
    try {
        // Two prompts, each requesting two completions: response indices are global.
        server_completion_archive::aggregate aggregate(4);
        std::string error;
        CHECK(aggregate.add(0, {100, 40, 12}, error));
        CHECK(aggregate.add(1, {100, 60, 21}, error));
        aggregate.mark_partial_choice(2);
        CHECK(aggregate.partial_choices() == 1);
        CHECK(!aggregate.complete());
        bool incomplete_rejected = false;
        try { (void) aggregate.receipt_details(); }
        catch (const std::logic_error &) { incomplete_rejected = true; }
        CHECK(incomplete_rejected);

        CHECK(aggregate.add(3, {80, 30, 17}, error));
        CHECK(aggregate.add(2, {80, 50, 9}, error));
        CHECK(aggregate.complete());
        CHECK(aggregate.completed_choices() == 4);
        CHECK(aggregate.partial_choices() == 0);
        const json details = aggregate.receipt_details();
        CHECK(details.at("choice_count") == 4);
        CHECK(details.at("prompt_tokens") == 360);
        CHECK(details.at("cached_tokens") == 180);
        CHECK(details.at("cache_n_after") == 180);
        CHECK(details.at("reprocessed_tokens") == 180);
        CHECK(details.at("generated_tokens") == 59);

        // Repeated identical final delivery remains idempotent and preserves
        // the exact same request-level receipt body for an append retry.
        CHECK(aggregate.add(0, {100, 40, 12}, error));
        CHECK(aggregate.receipt_details() == details);
        CHECK(!aggregate.add(0, {100, 40, 13}, error));
        CHECK(!error.empty());

        CHECK(!aggregate.add(4, {1, 0, 1}, error));
        CHECK(!aggregate.add(0, {1, 2, 1}, error));

        server_completion_archive::aggregate single(1);
        CHECK(single.add(0, {41, 39, 7}, error));
        const json single_details = single.receipt_details();
        CHECK(single_details.at("prompt_tokens") == 41);
        CHECK(single_details.at("cached_tokens") == 39);
        CHECK(single_details.at("reprocessed_tokens") == 2);
        CHECK(single_details.at("generated_tokens") == 7);

        std::printf("completion-archive checks passed: %u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "completion-archive fixture failed after %u checks: %s\n", checks, e.what());
        return 1;
    }
}
