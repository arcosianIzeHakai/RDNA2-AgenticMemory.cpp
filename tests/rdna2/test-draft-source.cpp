// 1146 draft-source seam: selection flag, turn boundaries, proposals into the
// draft token list and acceptance feedback. Pure CPU: no model, no GPU.
#include "server-draft-source.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_draft_source;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static tokens repeat(const tokens & pattern, size_t times) {
    tokens out;
    for (size_t i = 0; i < times; ++i) out.insert(out.end(), pattern.begin(), pattern.end());
    return out;
}

int main() {
    try {
        // The selection flag picks the drafter; the default is off.
        CHECK(select("") == kind::none);
        CHECK(select("none") == kind::none);
        CHECK(select("suffix") == kind::suffix);
        CHECK(select("ngram") == kind::ngram);
        CHECK(std::string(kind_name(kind::suffix)) == "suffix");
        bool threw = false;
        try { (void) parse_kind("turbo"); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        // Chaining selection: the suffix source stands alone only when no
        // primary spec-type is configured; otherwise it chains after it and
        // never replaces the ngram/none behavior.
        CHECK(select_mode(kind::none, false) == mode::off);
        CHECK(select_mode(kind::none, true) == mode::off);
        CHECK(select_mode(kind::ngram, true) == mode::off);
        CHECK(select_mode(kind::suffix, false) == mode::standalone);
        CHECK(select_mode(kind::suffix, true) == mode::chained);
        CHECK(std::string(mode_name(mode::chained)) == "chained");

        // Multi-turn: turn 2 drafts from turn 1's output, no rebuild.
        server_suffix_drafter::config cfg;
        cfg.min_occurrences = 1;
        // A zero floor is clamped to one, not honored (the CPU-11 dead-stop
        // fix): a zero limit drafts nothing and so could never receive the
        // accepted feedback that raises it again.
        cfg.min_adaptive_draft = 0;
        suffix_source source(cfg);
        source.begin_turn({1, 2, 3, 4});
        source.end_turn({9, 8, 7, 6});
        CHECK(source.turn_count() == 1);
        source.begin_turn({});
        const tokens drafts = source.propose({9, 8, 7}, 4);
        CHECK(!drafts.empty() && drafts[0] == 6);
        CHECK(drafts.size() <= 4);
        source.end_turn({});
        CHECK(source.turn_count() == 2);

        // A mock verifier consumes the draft list and reports acceptance.
        {
            std::vector<int32_t> verifier_input;
            for (const int32_t token : drafts) verifier_input.push_back(token);
            CHECK(verifier_input == drafts);
            source.record_acceptance(std::min<size_t>(2, drafts.size()), drafts.size());
        }

        // Rejected feedback shrinks the adaptive length to the one-token floor
        // and drafting keeps flowing, so acceptance can always recover it.
        for (int i = 0; i < 16; ++i) source.record_acceptance(0, 4);
        CHECK(source.adaptive_limit() == 1);
        CHECK(!source.propose({9, 8, 7}, 4).empty());
        // Accepted feedback grows it back and drafts expand.
        for (int i = 0; i < 16; ++i) source.record_acceptance(4, 4);
        CHECK(source.adaptive_limit() > 1);
        CHECK(!source.propose({9, 8, 7}, 4).empty());

        // The default floor cannot dead-stop at zero: even after a full window
        // of rejections at least one token is in flight, so acceptance can
        // recover; a new turn resets the rolling window to the full width.
        {
            suffix_source floored;
            floored.begin_turn(repeat({1, 2, 3, 4}, 8));
            for (int i = 0; i < 64; ++i) floored.record_acceptance(0, 4);
            CHECK(floored.adaptive_limit() >= 1);
            CHECK(floored.adaptive_limit() == floored.drafter().shape().min_adaptive_draft);
            CHECK(!floored.propose({1, 2, 3}, 4).empty());
            floored.begin_turn({});
            CHECK(floored.adaptive_limit() == floored.drafter().shape().max_draft);
            CHECK(floored.turn_count() == 2);
        }

        // The draft list is bounded by the caller's max_tokens and the
        // drafter's own limit.
        suffix_source long_source(server_suffix_drafter::config{});
        long_source.begin_turn(repeat({1, 2, 3, 4}, 8));
        const tokens many = long_source.propose({1, 2, 3}, 100);
        CHECK(many.size() == long_source.adaptive_limit());
        CHECK(long_source.propose({1, 2, 3}, 3).size() == 3);
        CHECK(long_source.propose({1, 2, 3}, 0).empty());

        // Chained drafts as a tree: the primary is one chain, the suffix
        // branches from the deepest shared node and the node/leaf bounds hold.
        {
            draft_tree tree;
            std::string tree_error;
            CHECK(build_chained_tree({1, 2, 3}, {1, 2, 9, 8}, 16, 2, tree, &tree_error));
            CHECK(tree.token == tokens({1, 2, 3, 9, 8}));
            CHECK(tree.parent == std::vector<int>({-1, 0, 1, 1, 3}));
            CHECK(tree.suffix_offset == 2);
            CHECK(tree.suffix_nodes == std::vector<size_t>({3, 4}));
            // The node bound truncates the suffix branch, never the primary.
            draft_tree bounded;
            CHECK(build_chained_tree({1, 2, 3}, {1, 2, 9, 8}, 4, 2, bounded, &tree_error));
            CHECK(bounded.token.size() == 4 && bounded.suffix_nodes.size() == 1);
            // One leaf means no second branch.
            draft_tree single;
            CHECK(build_chained_tree({1, 2, 3}, {1, 2, 9}, 16, 1, single, &tree_error));
            CHECK(single.token.size() == 3 && single.suffix_nodes.empty());
            // A suffix that diverges at the root starts a second root branch.
            draft_tree fresh;
            CHECK(build_chained_tree({1, 2}, {7, 8}, 16, 2, fresh, &tree_error));
            CHECK(fresh.suffix_offset == 0 && fresh.parent[2] == -1);
            // Acceptance accounting credits only the suffix branch's tail.
            CHECK(suffix_accepted(0, 3, 2) == 0);
            CHECK(suffix_accepted(3, 3, 2) == 0);
            CHECK(suffix_accepted(4, 3, 2) == 1);
            CHECK(suffix_accepted(9, 3, 2) == 2);
            CHECK(suffix_accepted(2, 0, 0) == 0);
            // The merged tree's accepted path: tokens are credited to the
            // suffix branch only while the path follows it past the split.
            const tokens path_suffix = {1, 2, 9, 8, 5};
            CHECK(tree_suffix_accepted(path_suffix, 4, {9, 8}, 2) == 2);
            CHECK(tree_suffix_accepted(path_suffix, 3, {9, 8}, 2) == 1);
            CHECK(tree_suffix_accepted(path_suffix, 2, {9, 8}, 2) == 0);
            const tokens path_primary = {1, 2, 3, 4, 5};
            CHECK(tree_suffix_accepted(path_primary, 4, {9, 8}, 2) == 0);
            CHECK(tree_suffix_accepted(path_primary, 5, {}, 2) == 0);
        }

        // A novel context drafts nothing; an empty index drafts nothing.
        CHECK(long_source.propose({99, 98, 97}, 4).empty());
        suffix_source empty_source;
        CHECK(empty_source.propose({1, 2}, 4).empty());

        std::printf("PASS draft_source checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL draft_source checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
