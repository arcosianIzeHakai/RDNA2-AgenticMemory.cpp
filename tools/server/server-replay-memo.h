#pragma once

#include "../../common/speculative-replay.h"
#include "server-memory-archive.h"

#include <cstddef>
#include <cstdint>
#include <string>

// Persistent archive-backed storage for speculative token proposals. The
// persisted tokens are drafts only; the ordinary target verifier remains the
// sole authority for accepting them. Callers of capture() must be native code
// holding the sampled token IDs and the source event created for that same
// assistant generation. Client supplied source IDs, state hashes, or token
// arrays must never be passed here as trusted capture data.
namespace server_replay_memo {

enum class capture_status { stored, skipped, invalid_input };
enum class restore_status { restored, miss, skipped, invalid_memo };

struct limits {
    // Per-call workspace admission, not an archive or SSD usage ceiling.
    // Zero disables memo I/O. The estimate is checked before JSON/vector
    // allocation; optional memo failures must not fail the owning request.
    size_t workspace_bytes = 0;
};

struct result {
    size_t token_count = 0;
    std::string memo_source_id;
    std::string origin_source_id;
    std::string origin_payload_sha256;
    std::string origin_branch_id;
    // Exact request binding that common replay cache users must pass to both
    // offer/take. Completion replay preserves all live scope fields and
    // changes only relevant_state_sha256 to the authenticated origin-source
    // selection key; it never substitutes the old prefix.
    common_speculative_replay_scope bound_scope;
};

// Construct matching source/current scopes from native inputs. Prefix token
// IDs are hashed as an exact little-endian sequence; sampler/grammar configs
// are hashed from their complete common_params_sampling fields. The opaque
// sampler_state_sha256 and grammar_state_sha256 values bind this live request
// instance only and do not claim to serialize RNG state.
bool make_scope(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & request_id,
        uint64_t request_epoch,
        const std::string & model_sha256,
        const std::string & tokenizer_sha256,
        uint32_t n_vocab,
        uint64_t transcript_revision,
        const llama_tokens & prefix_tokens,
        const std::string & relevant_state_sha256,
        const common_params_sampling & sampling,
        common_speculative_replay_scope & out,
        std::string & error);

// Shared preflight for the same capture/restore workspace estimator. Native
// admission should call this before reserving or copying a completion vector.
bool workspace_required(const common_speculative_replay_scope & scope,
        size_t token_count, size_t & required_bytes);

// Store the exact sampled token sequence associated with an authenticated
// original assistant output. `scope.branch_id` is the explicitly selected
// origin branch (including a previous-generation branch selected by trusted
// native restore logic). Only assistant_output/{unknown,completed} and
// runtime_model_output_v1/completed source events are eligible. The function
// returns skipped for workspace/storage unavailability and never turns that
// optional failure into a task failure.
capture_status capture(server_memory_archive::archive & archive,
        const server_memory_archive::identity & origin_identity,
        common_speculative_replay_kind kind,
        const common_speculative_replay_scope & scope,
        const std::string & origin_source_id,
        const llama_tokens & sampled_tokens,
        const limits & budget,
        result & out,
        std::string & error);

// Rehydrate one memo from the explicitly selected origin branch, after
// checking both origin and current snapshots.
// The original source ID is recovered only from the authenticated memo payload.
// Completion replay may cross to another branch only when the native caller
// explicitly supplies that old origin branch and the same profile and
// conversation. Decision memos require the same exact semantic input hash and
// sampler/grammar configuration; their live branch/prefix and opaque instance
// bindings are current-request fields. The memo is installed as an ordinary bounded cache
// entry and offered using `result.bound_scope`; target verification is still
// required. Completion proposals are selected by latest on the explicit prior
// branch. Decision proposals are keyed by exact relevant-state hash.
restore_status restore(server_memory_archive::archive & archive,
        const server_memory_archive::identity & current_identity,
        const server_memory_archive::identity & origin_identity,
        common_speculative_replay_kind kind,
        const common_speculative_replay_scope & current_scope,
        const limits & budget,
        common_speculative_replay_cache & cache,
        result & out,
        std::string & error);

} // namespace server_replay_memo
