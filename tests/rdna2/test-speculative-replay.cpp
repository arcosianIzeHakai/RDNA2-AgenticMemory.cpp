#include "speculative-replay.h"

#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

const std::string H0(64, '0');
const std::string H1(64, '1');
const std::string H2(64, '2');
const std::string H3(64, '3');
const std::string H4(64, '4');
const std::string H5(64, '5');
const std::string H6(64, '6');
const std::string H7(64, '7');

common_speculative_replay_scope make_scope(const std::string & request, uint64_t epoch,
        const std::string & branch, uint64_t transcript_revision, const std::string & source_revision_sha256) {
    common_speculative_replay_scope scope;
    scope.request_id = request;
    scope.request_epoch = epoch;
    scope.model_sha256 = H0;
    scope.tokenizer_sha256 = H1;
    scope.n_vocab = 32000;
    scope.profile_id = "profile-a";
    scope.conversation_id = "conversation-a";
    scope.branch_id = branch;
    scope.transcript_revision = transcript_revision;
    scope.source_revision_sha256 = source_revision_sha256;
    scope.prefix_position = 118;
    scope.prefix_sha256 = H2;
    scope.sampler_sha256 = H3;
    scope.sampler_state_sha256 = H4;
    scope.grammar_sha256 = H5;
    scope.grammar_state_sha256 = H6;
    scope.relevant_state_sha256 = H7;
    return scope;
}

bool remember_and_offer(common_speculative_replay_cache & cache,
        const common_speculative_replay_scope & source,
        const common_speculative_replay_scope & target,
        common_speculative_replay_kind kind = common_speculative_replay_kind::completion_replay) {
    require(cache.remember(kind, source, "source-001", H0, { 11, 12, 13 }), "remember fixture");
    return cache.offer(kind, target);
}

} // namespace

int main() {
    const auto origin_scope = make_scope("request-old", 4, "branch-old", 8, H7);
    const auto current_scope = make_scope("request-new", 1, "branch-new", 2, H0);

    // Old request and branch identity is provenance, not a destination equality
    // requirement. The new offer is explicitly bound to the current scope.
    common_speculative_replay_cache cache(8, 64);
    require(remember_and_offer(cache, origin_scope, current_scope), "cross-request re-offer succeeds");
    llama_tokens proposed;
    common_speculative_replay_origin origin;
    require(cache.take(current_scope, 2, proposed, origin), "take exact live offer");
    require(proposed == llama_tokens({ 11, 12 }), "take is bounded to target draft capacity");
    require(origin.source_scope.request_id == "request-old" &&
            origin.source_scope.branch_id == "branch-old" &&
            origin.source_scope.source_revision_sha256 == H7 && origin.source_id == "source-001" &&
            origin.source_payload_sha256 == H0,
            "source provenance remains distinct from destination scope");
    proposed = { 99 };
    require(!cache.take(current_scope, 8, proposed, origin), "offer is one-shot");
    require(proposed.empty(), "failed take clears token output");

    // Every field that binds the live offer must match at consume time.
    const std::vector<std::function<void(common_speculative_replay_scope &)>> mutations = {
        [](auto & s) { s.request_id += "-changed"; },
        [](auto & s) { ++s.request_epoch; },
        [](auto & s) { s.model_sha256 = H1; },
        [](auto & s) { s.tokenizer_sha256 = H2; },
        [](auto & s) { ++s.n_vocab; },
        [](auto & s) { s.profile_id += "-changed"; },
        [](auto & s) { s.conversation_id += "-changed"; },
        [](auto & s) { s.branch_id += "-changed"; },
        [](auto & s) { ++s.transcript_revision; },
        [](auto & s) { s.source_revision_sha256 = H1; },
        [](auto & s) { ++s.prefix_position; },
        [](auto & s) { s.prefix_sha256 = H3; },
        [](auto & s) { s.sampler_sha256 = H4; },
        [](auto & s) { s.sampler_state_sha256 = H5; },
        [](auto & s) { s.grammar_sha256 = H6; },
        [](auto & s) { s.grammar_state_sha256 = H7; },
        [](auto & s) { s.relevant_state_sha256 = H0; },
    };
    for (const auto & mutate : mutations) {
        common_speculative_replay_cache isolated(4, 32);
        require(remember_and_offer(isolated, origin_scope, current_scope), "offer for scope-mismatch case");
        auto altered = current_scope;
        mutate(altered);
        proposed = { 55 };
        require(!isolated.take(altered, 8, proposed, origin), "changed live scope rejected");
        require(proposed.empty(), "mismatched take returns no stale proposal");
        if (altered.request_id != current_scope.request_id || altered.request_epoch != current_scope.request_epoch) {
            require(isolated.take(current_scope, 8, proposed, origin),
                    "different request identity cannot steal the original request offer");
        } else {
            require(!isolated.take(current_scope, 8, proposed, origin), "same-request scope mismatch revokes active offer");
        }
    }

    // Cross-request and cross-branch replay offers can reuse an old completion
    // after sampler/RNG/grammar edits; those current settings remain exact at
    // take time. Decision memos keep semantic/config identity while allowing
    // historical branch/prefix and live RNG-state hashes to differ.
    const std::vector<std::function<void(common_speculative_replay_scope &)>> incompatible = {
        [](auto & s) { s.model_sha256 = H1; },
        [](auto & s) { s.tokenizer_sha256 = H2; },
        [](auto & s) { ++s.n_vocab; },
        [](auto & s) { s.profile_id += "-other"; },
        [](auto & s) { s.conversation_id += "-other"; },
        [](auto & s) { s.sampler_sha256 = H4; },
        [](auto & s) { s.grammar_sha256 = H6; },
        [](auto & s) { s.relevant_state_sha256 = H0; },
    };
    for (const auto & mutate : incompatible) {
        common_speculative_replay_cache isolated(4, 32);
        require(isolated.remember(common_speculative_replay_kind::decision_memo,
                    origin_scope, "source-decision", H0, { 21, 22 }), "remember decision memo");
        auto altered = current_scope;
        mutate(altered);
        require(!isolated.offer(common_speculative_replay_kind::decision_memo, altered),
                "incompatible identity is not offered");
    }
    {
        common_speculative_replay_cache decision(4, 32);
        require(decision.remember(common_speculative_replay_kind::decision_memo,
                    origin_scope, "source-decision", H0, { 21, 22 }), "remember decision memo across historical state");
        auto revised = current_scope;
        revised.branch_id = "branch-edited";
        revised.transcript_revision = 10;
        revised.source_revision_sha256 = H6;
        revised.prefix_position = 900;
        revised.prefix_sha256 = H5;
        revised.sampler_state_sha256 = H4;
        revised.grammar_state_sha256 = H3;
        require(decision.offer(common_speculative_replay_kind::decision_memo, revised),
                "decision memo reuse ignores historical branch, prefix, and live state hashes");
        auto changed_live = revised;
        changed_live.grammar_state_sha256 = H2;
        require(!decision.take(changed_live, 8, proposed, origin),
                "decision memo still rejects current grammar-state mutation after offer");
        require(decision.offer(common_speculative_replay_kind::decision_memo, revised),
                "decision memo can be rebound after stale offer rejection");
        require(decision.take(revised, 8, proposed, origin),
                "exact current decision scope consumes memo proposal");
    }
    {
        common_speculative_replay_cache replay(4, 32);
        require(replay.remember(common_speculative_replay_kind::completion_replay,
                    origin_scope, "historical-completion", H0, {31,32}), "remember completion across config revisions");
        auto edited=current_scope; edited.sampler_sha256=H4; edited.sampler_state_sha256=H5;
        edited.grammar_sha256=H6; edited.grammar_state_sha256=H7;
        require(replay.offer(common_speculative_replay_kind::completion_replay,edited),
                "completion replay survives historical sampler and grammar state changes");
        auto changed_after_offer=edited; changed_after_offer.sampler_state_sha256=H0;
        require(!replay.take(changed_after_offer,8,proposed,origin), "current sampler mutation after offer is rejected");
        require(replay.offer(common_speculative_replay_kind::completion_replay,edited), "rebind after stale take");
        require(replay.take(edited,8,proposed,origin), "exact live scope still consumes completion proposal");
        for (auto alter : {0,1,2}) {
            auto isolated_scope=current_scope;
            if (alter==0) isolated_scope.model_sha256=H1;
            if (alter==1) isolated_scope.tokenizer_sha256=H2;
            if (alter==2) isolated_scope.profile_id += "-other";
            require(!replay.offer(common_speculative_replay_kind::completion_replay,isolated_scope),
                    "completion proposal remains isolated by model/tokenizer/profile");
        }
    }
    {
        common_speculative_replay_cache isolated(4, 32);
        require(isolated.remember(common_speculative_replay_kind::completion_replay,
                    origin_scope, "source-completion", H0, { 21, 22 }), "remember completion for kind check");
        require(!isolated.offer(common_speculative_replay_kind::decision_memo, current_scope),
                "completion and decision memo kinds do not alias");
    }

    // Invalid replacement revokes the older value with the same reuse key.
    {
        common_speculative_replay_cache isolated(4, 32);
        require(isolated.remember(common_speculative_replay_kind::decision_memo,
                    origin_scope, "source-decision", H0, { 21 }), "remember before bad replacement");
        require(!isolated.remember(common_speculative_replay_kind::decision_memo,
                    origin_scope, "source-decision", H0, { -1 }), "negative token replacement rejected");
        require(isolated.entry_count() == 0, "bad replacement revokes previous entry");
        require(!isolated.offer(common_speculative_replay_kind::decision_memo, current_scope),
                "revoked memo cannot be offered");
        require(!isolated.remember(common_speculative_replay_kind::decision_memo,
                    origin_scope, "source-decision", "not-a-sha256", { 21 }), "malformed source digest rejected");
        auto malformed = origin_scope;
        malformed.grammar_state_sha256.clear();
        require(!isolated.remember(common_speculative_replay_kind::decision_memo,
                    malformed, "source-decision", H0, { 21 }), "incomplete source scope rejected");
    }

    // An offered entry remains included in the token budget and is not evicted
    // while a request holds it. Once consumed, normal bounded eviction resumes.
    {
        common_speculative_replay_cache isolated(1, 3);
        require(isolated.remember(common_speculative_replay_kind::completion_replay,
                    origin_scope, "source-pinned", H0, { 41, 42, 43 }), "remember pinned-budget entry");
        require(isolated.offer(common_speculative_replay_kind::completion_replay, current_scope), "offer pinned-budget entry");
        auto another_key = origin_scope;
        another_key.relevant_state_sha256 = H1;
        require(!isolated.remember(common_speculative_replay_kind::completion_replay,
                    another_key, "source-other", H0, { 44, 45 }), "active entry cannot be evicted under budget pressure");
        require(isolated.cached_token_count() == 3, "active proposal bytes remain charged");
        require(isolated.take(current_scope, 3, proposed, origin), "active entry remains usable");
        require(isolated.remember(common_speculative_replay_kind::completion_replay,
                    another_key, "source-other", H0, { 44, 45 }), "unoffered entry may be evicted safely");
        require(isolated.cached_token_count() == 2, "post-eviction token accounting exact");
    }

    // Archive source revision changes revoke source-derived entries and any
    // request offer that still points at their old branch revision.
    {
        common_speculative_replay_cache isolated(4, 32);
        require(isolated.remember(common_speculative_replay_kind::decision_memo,
                    origin_scope, "source-stale", H0, { 51 }), "remember source-revision case");
        require(isolated.offer(common_speculative_replay_kind::decision_memo, current_scope), "offer before source revision change");
        isolated.invalidate_source_branch(origin_scope.profile_id, origin_scope.conversation_id,
                origin_scope.branch_id, H1);
        require(isolated.entry_count() == 0 && isolated.cached_token_count() == 0,
                "source revision change drops old source memo");
        require(!isolated.take(current_scope, 8, proposed, origin), "source revision change revokes active offer");
    }

    // Request-bound offers die at teardown while reusable source entries stay
    // available for explicit binding to a later request.
    {
        common_speculative_replay_cache isolated(4, 32);
        require(isolated.remember(common_speculative_replay_kind::completion_replay,
                    origin_scope, "source-completion", H0, { 31, 32 }), "remember for clear-request case");
        require(isolated.offer(common_speculative_replay_kind::completion_replay, current_scope), "offer before clear");
        isolated.clear_request(current_scope.request_id, current_scope.request_epoch);
        require(!isolated.take(current_scope, 8, proposed, origin), "request clear revokes live offer");
        require(isolated.entry_count() == 1, "request clear retains source memo");
        const auto next_scope = make_scope("request-next", 2, "branch-next", 5, H4);
        require(isolated.offer(common_speculative_replay_kind::completion_replay, next_scope),
                "source can be explicitly offered to another request");
    }

    // Entry and token caps bound persistence independently of request offers.
    {
        common_speculative_replay_cache isolated(2, 3);
        auto s1 = origin_scope;
        auto s2 = origin_scope;
        auto s3 = origin_scope;
        s1.relevant_state_sha256 = H0;
        s2.relevant_state_sha256 = H1;
        s3.relevant_state_sha256 = H2;
        require(isolated.remember(common_speculative_replay_kind::decision_memo, s1, "source-1", H0, { 1, 2 }), "cap entry 1");
        require(isolated.remember(common_speculative_replay_kind::decision_memo, s2, "source-2", H0, { 3 }), "cap entry 2");
        require(isolated.remember(common_speculative_replay_kind::decision_memo, s3, "source-3", H0, { 4, 5 }), "bounded eviction admits newest");
        require(isolated.entry_count() == 2 && isolated.cached_token_count() == 3, "entry/token bounds enforced");
        require(!isolated.remember(common_speculative_replay_kind::decision_memo, s3, "source-3", H0, { 4, 5, 6, 7 }),
                "oversized entry rejected");
        require(!isolated.offer(common_speculative_replay_kind::decision_memo, s3),
                "oversized replacement revokes matching old value");
    }

    std::cout << "PASS speculative replay envelope; target verification remains caller-owned\n";
    return 0;
}

