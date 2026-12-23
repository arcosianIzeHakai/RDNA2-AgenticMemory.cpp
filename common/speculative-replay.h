#pragma once

#include "common.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class common_speculative_replay_provider;

// Complete identity of a live request at the point a replay proposal may be
// offered. A memo's historical origin remains separately identified. Fields
// may include opaque live-instance identities; they are compared byte-for-byte
// and are not assumed to be serialized sampler/RNG state. Native callers
// authenticate the origin and its authorized lineage before offering tokens.
// Both completion and decision memos are untrusted token proposals only: they
// are never factual retrieval, tool results, or authority to execute a tool.
struct common_speculative_replay_scope {
    std::string request_id;
    uint64_t    request_epoch = 0;

    std::string model_sha256;
    std::string tokenizer_sha256;
    uint32_t    n_vocab = 0;

    std::string profile_id;
    std::string conversation_id;
    std::string branch_id;
    uint64_t    transcript_revision = 0;
    std::string source_revision_sha256;
    uint64_t    prefix_position = 0;
    std::string prefix_sha256;

    std::string sampler_sha256;
    std::string sampler_state_sha256;
    std::string grammar_sha256;
    std::string grammar_state_sha256;

    // Per-kind stable historical reuse key: the replay boundary for completion
    // proposals, or the exact semantic input/config identity for decision
    // proposals. Current prefix and live bindings remain separate fields.
    std::string relevant_state_sha256;
};

enum class common_speculative_replay_kind : uint8_t {
    completion_replay = 1,
    decision_memo = 2,
};

struct common_speculative_replay_origin {
    common_speculative_replay_scope source_scope;
    std::string                     source_id;
    std::string                     source_payload_sha256;
};

// In-memory bounded proposal cache for replay-draft and decision-memo paths.
// It stores only token IDs and provenance. It has no API for committing,
// accepting, executing tools, or returning a memoized tool result. Every token
// returned by take() remains an ordinary draft and must go through the target
// verifier. This object is intentionally not serializable across restarts.
class common_speculative_replay_cache {
public:
    common_speculative_replay_cache(size_t max_entries, size_t max_cached_tokens);
    ~common_speculative_replay_cache();

    common_speculative_replay_cache(const common_speculative_replay_cache &) = delete;
    common_speculative_replay_cache & operator=(const common_speculative_replay_cache &) = delete;

    // Remember a source completion/tool-call token sequence that was read and
    // authenticated from the archive original identified by source_id and
    // source_payload_sha256. The source request, branch and revisions are
    // provenance; they intentionally need not equal the current request when
    // later offered. The caller authenticates origin and lineage before
    // remember(); neither kind supplies facts, tool results, nor tool
    // execution authority. Decision proposals are selected by exact semantic
    // state and configuration; target verification remains authoritative.
    // Replacing a matching reuse key with invalid data removes its older value.
    bool remember(common_speculative_replay_kind kind,
            const common_speculative_replay_scope & source_scope,
            const std::string & source_id,
            const std::string & source_payload_sha256,
            const llama_tokens & tokens);

    // Bind the best matching stored proposal to this exact live request scope.
    // Completion replay compatibility requires profile/conversation,
    // model/tokenizer/vocabulary and the stable replay-boundary fingerprint.
    // Decision memos additionally require identical sampler and grammar
    // configuration and the exact relevant-state fingerprint. Historical
    // branch/prefix and sampler/grammar state hashes are provenance, not reuse
    // keys. Current request and branch state remains exact at take time for
    // both kinds.
    bool offer(common_speculative_replay_kind kind,
            const common_speculative_replay_scope & current_scope);

    // Consume the one-shot offer only for the exact request/branch/revision/
    // prefix/sampler/grammar scope passed to offer(). False clears outputs.
    // max_tokens bounds the returned draft; any unused tail is not reoffered.
    bool take(const common_speculative_replay_scope & current_scope,
            size_t max_tokens, llama_tokens & tokens,
            common_speculative_replay_origin & origin);

    // Consume a one-shot offer while sharing the immutable cached token vector
    // with a provider. `max_tokens` must cover the whole vector; partial
    // truncation would require a second allocation. The cache continues to
    // account for a leased vector until it is released, even after invalidation.
    bool take_shared(const common_speculative_replay_scope & current_scope,
            size_t max_tokens, std::shared_ptr<const llama_tokens> & tokens,
            common_speculative_replay_origin & origin);

    // Clear request-bound offers while retaining reusable source entries.
    void clear_request(const std::string & request_id, uint64_t request_epoch);
    // Revoke sources from a branch whose archive revision changed, or clear
    // every cached source from a deleted branch. Current request offers whose
    // provenance points at the branch are revoked as well.
    void invalidate_source_branch(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id,
            const std::string & current_source_revision_sha256);
    void clear_source_branch(const std::string & profile_id,
            const std::string & conversation_id, const std::string & branch_id);
    void clear();

    size_t entry_count() const;
    size_t cached_token_count() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// Returns a 64-hex SHA-256 binding over every live scope field. Empty means the
// scope is invalid. This is an in-process identity, not a persistent memo key.
std::string common_speculative_replay_scope_key(const common_speculative_replay_scope & scope);

// Make a proposal-only provider sharing the immutable cached token vector.
// The provider validates the sampled anchor and bounds each requested draft.
// The caller must keep the cache alive while this provider holds its lease so
// cache entry/token limits continue accounting for the shared allocation.
std::shared_ptr<const common_speculative_replay_provider> common_speculative_replay_make_provider(
        std::shared_ptr<const llama_tokens> tokens,
        const common_speculative_replay_scope & bound_scope);

