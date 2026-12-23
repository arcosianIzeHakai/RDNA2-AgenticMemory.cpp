// 1146 SuffixDecoding suffix-array drafter: longest-suffix matching, ranked
// and bounded continuations, incremental update, determinism, edge cases and
// refusals. Pure CPU: no model, no GPU.
#include "server-suffix-drafter.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_suffix_drafter;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static tokens repeat(const tokens & pattern, size_t times) {
    tokens out;
    for (size_t i = 0; i < times; ++i) out.insert(out.end(), pattern.begin(), pattern.end());
    return out;
}

static proposal propose(const suffix_drafter & drafter, const tokens & context) {
    return drafter.propose(context);
}

int main() {
    try {
        // A repeated pattern drafts the correct continuation.
        {
            suffix_drafter drafter;
            const tokens pattern{10, 20, 30, 40};
            drafter.assign(repeat(pattern, 4));
            CHECK(drafter.verify_index());
            const auto p = propose(drafter, {10, 20, 30});
            CHECK(p.matched == 3);
            CHECK(!p.from_root);
            CHECK(!p.continuation.empty() && p.continuation[0] == 40);
            CHECK(p.occurrences >= 2);
        }
        // A novel suffix drafts nothing and is reported from the root.
        {
            suffix_drafter drafter;
            drafter.assign(repeat({1, 2, 3, 4}, 3));
            const auto p = propose(drafter, {99, 98, 97});
            CHECK(p.from_root);
            CHECK(p.matched == 0);
            CHECK(p.continuation.empty());
        }
        // Only continuations that reach the occurrence threshold are drafted.
        {
            config cfg;
            cfg.min_occurrences = 3;
            suffix_drafter drafter(cfg);
            // After 7 8: 9 appears twice, 6 appears once.
            drafter.assign({7, 8, 9, 7, 8, 9, 7, 8, 6});
            const auto p = propose(drafter, {7, 8});
            CHECK(p.matched == 2);
            CHECK(p.continuation.empty()); // 9 only occurs twice
            config lower;
            lower.min_occurrences = 2;
            suffix_drafter lenient(lower);
            lenient.assign({7, 8, 9, 7, 8, 9, 7, 8, 6});
            const auto q = propose(lenient, {7, 8});
            CHECK(!q.continuation.empty() && q.continuation[0] == 9);
        }
        // Ranking: the more frequent continuation wins, ties break on the token.
        {
            suffix_drafter drafter;
            drafter.assign({1, 2, 9, 1, 2, 9, 1, 2, 7});
            const auto p = propose(drafter, {1, 2});
            CHECK(p.matched == 2);
            CHECK(!p.continuation.empty() && p.continuation[0] == 9); // 9 occurs 2x, 7 1x
            config one;
            one.min_occurrences = 1;
            suffix_drafter tie(one);
            tie.assign({1, 2, 5, 1, 2, 3});
            const auto q = propose(tie, {1, 2});
            CHECK(!q.continuation.empty() && q.continuation[0] == 3); // equal counts, smaller token
        }
        // Determinism: identical calls give identical proposals.
        {
            suffix_drafter drafter;
            drafter.assign(repeat({3, 1, 4, 1, 5}, 5));
            const auto a = propose(drafter, {3, 1, 4});
            const auto b = propose(drafter, {3, 1, 4});
            CHECK(a.continuation == b.continuation);
            CHECK(a.matched == b.matched && a.occurrences == b.occurrences);
        }
        // Incremental append equals a rebuild, token for token.
        {
            suffix_drafter incremental;
            const tokens sequence = repeat({2, 7, 1, 8, 2, 8}, 6);
            for (const token value : sequence) incremental.append({value});
            CHECK(incremental.verify_index());
            suffix_drafter rebuilt;
            rebuilt.assign(sequence);
            CHECK(incremental.index_size() == rebuilt.index_size());
            CHECK(incremental.token_count() == rebuilt.token_count());
            for (const tokens context : {tokens{2, 7}, tokens{8, 2}, tokens{7, 1, 8}, tokens{2, 8}}) {
                const auto a = incremental.propose(context);
                const auto b = rebuilt.propose(context);
                CHECK(a.continuation == b.continuation);
                CHECK(a.matched == b.matched && a.occurrences == b.occurrences);
            }
        }
        // The index is bounded: a longer sequence keeps the newest tokens.
        {
            config cfg;
            cfg.max_index_tokens = 8;
            suffix_drafter drafter(cfg);
            drafter.assign({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
            CHECK(drafter.token_count() == 8);
            CHECK(drafter.verify_index());
            const auto p = propose(drafter, {9});
            CHECK(p.matched == 1);
        }
        // Edge cases: empty sequence, one token, max draft 0.
        {
            suffix_drafter empty;
            CHECK(propose(empty, {1, 2, 3}).continuation.empty());
            CHECK(propose(empty, {}).continuation.empty()); // empty context
            suffix_drafter single;
            single.assign({42});
            CHECK(single.verify_index());
            const auto p = propose(single, {42});
            CHECK(p.matched == 1);
            CHECK(p.continuation.empty()); // nothing follows, and one occurrence
            config no_draft;
            no_draft.max_draft = 0;
            suffix_drafter silent(no_draft);
            silent.assign(repeat({1, 2}, 4));
            const auto q = propose(silent, {1, 2});
            CHECK(q.matched == 0 && q.continuation.empty());
        }
        // A context longer than max_context still matches its suffix.
        {
            config cfg;
            cfg.max_context = 4;
            suffix_drafter drafter(cfg);
            drafter.assign({9, 9, 1, 2, 3, 4, 1, 2, 3, 4});
            const auto p = propose(drafter, {7, 7, 7, 1, 2, 3, 4});
            CHECK(p.matched == 4); // only the last max_context tokens are compared
        }
        // Persistence across turns: the index spans prompt/output boundaries,
        // so turn 2 drafts from turn 1's output.
        {
            config cfg;
            cfg.min_occurrences = 1;
            suffix_drafter multi(cfg);
            multi.begin_turn({1, 2, 3, 4});
            CHECK(multi.in_turn());
            multi.end_turn({9, 8, 7, 6});
            CHECK(!multi.in_turn());
            CHECK(multi.turn_count() == 1);
            multi.begin_turn({5});
            CHECK(multi.turn_count() == 2);
            const auto p = propose(multi, {9, 8, 7});
            CHECK(p.matched == 3);
            CHECK(!p.from_root);
            CHECK(!p.continuation.empty() && p.continuation[0] == 6);
            multi.end_turn({});
            CHECK(multi.token_count() == 9);
        }
        // Persistence survives a bounded-history trim: the newest tokens stay.
        {
            config cfg;
            cfg.max_index_tokens = 10;
            cfg.min_occurrences = 1;
            suffix_drafter bounded(cfg);
            bounded.begin_turn({1, 1, 1, 1});
            bounded.end_turn({2, 2, 2, 2});
            bounded.begin_turn({3, 3, 3, 3});
            bounded.end_turn({4, 4, 4, 4});
            CHECK(bounded.token_count() == 10);
            CHECK(bounded.verify_index());
            CHECK(propose(bounded, {4, 4, 4}).matched == 3);
            CHECK(propose(bounded, {1, 1, 1}).from_root); // trimmed away
        }
        // Adaptive draft length: rejected feedback shrinks it to a floor that
        // cannot dead-stop (a zero limit drafts nothing, so it could never see
        // the accepted feedback that raises it), accepted feedback grows it.
        {
            config adaptive_cfg;
            adaptive_cfg.min_adaptive_draft = 0; // a zero floor is clamped, not honored
            suffix_drafter adaptive(adaptive_cfg);
            adaptive.assign(repeat({1, 2, 3, 4}, 8));
            CHECK(adaptive.adaptive_draft_limit() == adaptive.shape().max_draft);
            for (int i = 0; i < 16; ++i) adaptive.record_acceptance(3, 0, 4);
            // Dead-stop reproduction: with the old zero floor the limit was 0
            // here and stayed 0 forever. It is now clamped to one.
            CHECK(adaptive.adaptive_draft_limit() == 1);
            for (int i = 0; i < 200; ++i) {
                adaptive.record_acceptance(3, 0, 4);
                CHECK(adaptive.adaptive_draft_limit() >= 1);
            }
            const auto none = propose(adaptive, {1, 2, 3});
            CHECK(!none.continuation.empty());
            CHECK(none.draft_limit == 1);
            size_t previous = adaptive.adaptive_draft_limit();
            bool grew = false;
            for (int i = 0; i < 16; ++i) {
                adaptive.record_acceptance(3, 4, 4);
                const size_t now = adaptive.adaptive_draft_limit();
                CHECK(now >= previous);
                grew = grew || now > previous;
                previous = now;
            }
            CHECK(grew);
            CHECK(adaptive.adaptive_draft_limit() == adaptive.shape().max_draft);
            CHECK(!propose(adaptive, {1, 2, 3}).continuation.empty());
            const auto stats = adaptive.acceptance();
            CHECK(stats.accepted == 64);
            CHECK(stats.rejected == 864);
            CHECK(stats.window_accepted + stats.window_rejected == 64);
        }
        // The default floor keeps the drafter alive under total rejection and
        // a new turn resets the rolling window.
        {
            suffix_drafter floored;
            floored.assign(repeat({1, 2, 3, 4}, 8));
            CHECK(floored.shape().min_adaptive_draft >= 1);
            for (int i = 0; i < 64; ++i) floored.record_acceptance(3, 0, 4);
            CHECK(floored.adaptive_draft_limit() == floored.shape().min_adaptive_draft);
            CHECK(!propose(floored, {1, 2, 3}).continuation.empty());
            floored.begin_turn({});
            CHECK(floored.adaptive_draft_limit() == floored.shape().max_draft);
        }
        // Determinism: the same feedback sequence gives the same limit and
        // proposal.
        {
            auto replay = [] {
                suffix_drafter d;
                d.assign(repeat({5, 6, 7, 8}, 6));
                for (int i = 0; i < 12; ++i) d.record_acceptance(3, size_t(i % 3), 3);
                return std::make_pair(d.adaptive_draft_limit(), d.propose({5, 6, 7}).continuation);
            };
            const auto a = replay();
            const auto b = replay();
            CHECK(a.first == b.first);
            CHECK(a.second == b.second);
        }
        // Per-match-length feedback is tracked and its table bounded.
        {
            suffix_drafter d;
            d.record_acceptance(3, 2, 4);
            d.record_acceptance(3, 1, 2);
            d.record_acceptance(5, 0, 1);
            const auto stats = d.acceptance();
            CHECK(stats.accepted == 3);
            CHECK(stats.rejected == 4);
            CHECK(stats.matched_contexts == 2);
        }
        // Edge cases and refusals for turns and feedback.
        {
            suffix_drafter d;
            d.begin_turn();
            d.end_turn();
            CHECK(d.turn_count() == 1);
            CHECK(d.token_count() == 0);
            d.record_acceptance(0, 0, 0); // no feedback, no change
            CHECK(d.acceptance().window_accepted + d.acceptance().window_rejected == 0);
            bool threw = false;
            try { d.record_acceptance(1, 3, 2); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { suffix_drafter bad(config{16, 2, 2, 4096, 16384, true, 0, 0}); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
        }

        // Refusals: invalid configurations throw.
        {
            bool threw = false;
            try { suffix_drafter bad(config{16, 0, 2, 4096, 65536}); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { suffix_drafter bad(config{16, 2, 2, 0, 65536}); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { suffix_drafter bad(config{16, 2, 2, 4096, 0}); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
            threw = false;
            try { suffix_drafter bad(config{257, 2, 2, 4096, 65536}); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
        }

        std::printf("PASS suffix_drafter checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL suffix_drafter checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
