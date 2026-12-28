#pragma once

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace server_memory_archive {

using json                                           = common_json;
static constexpr size_t MAX_BRANCH_VIEW_SOURCE_IDS   = 65536;
static constexpr size_t MAX_BRANCH_VIEW_SOURCE_BYTES = 8u * 1024u * 1024u;

struct identity {
    std::string profile_id;
    std::string conversation_id;
    std::string branch_id;
    // Set only when a client supplied no durable chat ID. The archive then
    // follows exact ordered transcript prefixes and isolates ambiguous shorter
    // prefixes into a new branch instead of guessing that they are one chat.
    bool        transcript_scoped = false;

    explicit operator bool() const { return !profile_id.empty() && !conversation_id.empty() && !branch_id.empty(); }
};

// Exact filesystem identity recorded for a private immutable source index.
// Values are opaque fixed-format device/volume and file IDs supplied by the
// storage layer; a database filename or random generation name is not enough.
struct source_index_file_identity {
    std::string volume_id;
    std::string file_id;
};

struct source_index_retirement_candidate {
    std::string conversation_id;
    std::string branch_id;
    std::string owner_key_sha256;
    std::string generation_id;
    std::string file_id;
    source_index_file_identity filesystem_id;
    uint64_t physical_bytes = 0;
    std::string existing_claim_id;
    uint64_t claim_process_id = 0;
    std::string claim_process_instance;
};

// A persisted process lease keeps one active immutable generation out of
// retirement. The database row is released on destruction; stale rows may be
// reaped only when process liveness is positively disproved.
class source_index_lease {
  public:
    source_index_lease();
    ~source_index_lease();
    source_index_lease(source_index_lease &&) noexcept;
    source_index_lease & operator=(source_index_lease &&) noexcept;
    source_index_lease(const source_index_lease &) = delete;
    source_index_lease & operator=(const source_index_lease &) = delete;
    explicit operator bool() const noexcept;
    void reset() noexcept;

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
    friend class archive;
};

struct capture_result {
    bool                     enabled        = false;
    bool                     is_prefix_only = false;
    std::string              branch_id;
    std::string              error;
    std::vector<std::string> source_ids;
};

// Summary preparation may be unavailable for an ordinary resource or
// processing reason while the archived originals are still intact. Keep that
// outcome distinct from failures that make continuing unsafe (for example a
// missing/corrupt source or a durable archive write failure).
enum class frozen_summary_prepare_status {
    ready,
    unavailable,
    archive_failure,
};

struct frozen_summary_prepare_result {
    frozen_summary_prepare_status status = frozen_summary_prepare_status::archive_failure;
    json                          state  = json::object();
    std::string                   error;

    static frozen_summary_prepare_result ready(json state);
    static frozen_summary_prepare_result unavailable(std::string reason);
    static frozen_summary_prepare_result archive_failure(std::string reason);
};

enum class archive_json_read_status {
    loaded,
    size_limit,
    failed,
};

enum class exact_source_verification_status {
    verified,
    failed,
};

struct exact_source_verification_result {
    exact_source_verification_status status         = exact_source_verification_status::failed;
    size_t                           verified_count = 0;
    std::string                      error;

    explicit operator bool() const { return status == exact_source_verification_status::verified; }
};

// Immutable transcript boundary used to create isolated runtime-choice
// branches. The watermark snapshots the set of branch archive links that
// existed when the raw transcript was captured; later auxiliary writes on the
// parent are deliberately excluded from forked choices.
struct branch_view {
    std::string              parent_branch_id;
    std::vector<std::string> exact_raw_source_ids;
    uint64_t                 auxiliary_visibility_watermark = 0;
  private:
    std::string validation_tag_;
    friend class archive;
};

struct search_hit {
    std::string source_id;
    std::string role;
    std::string kind;
    std::string text;
    uint64_t    byte_offset = 0;
    // How the hit was ranked: "fts", "dense", "hybrid", "fallback_cpu" (the
    // labeled trigram lexical baseline), "cpu_backfill" (real CPU embedding
    // backfill) or "lexical_baseline" when no model was available.
    std::string rank_source;
};

// 1153 - pooled hidden-state vector captured during prefill. Vectors are
// bound to one exact embedding space (model identity, layer, pooling and
// normalization); a vector from another space is never compared.
struct source_embedding {
    std::string        source_id;
    std::string        space_id;
    int32_t            dim          = 0;
    int32_t            dtype        = 0; // 0 = f32, 1 = f16
    int64_t            n_tokens     = 0;
    std::vector<float> values;
    int64_t            created_ms   = 0;
    int64_t            last_used_ms = 0;
};

struct embedding_match {
    std::string source_id;
    double      score = 0.0;
};

struct text_range {
    std::string text;
    uint64_t    byte_offset = 0;
    uint64_t    next_offset = 0;
    uint64_t    total_bytes = 0;
};

struct text_chunk {
    uint64_t    byte_offset = 0;
    std::string text;
};

// Metadata for one event linked to an authenticated conversation branch.
// This contains no event payload or indexed text.
struct source_metadata {
    std::string source_id;
    std::string role;
    std::string kind;
    std::string status;
    std::string payload_sha256;
    uint64_t    raw_bytes = 0;
};

// A small, payload-verified recent auxiliary event page. The reader is bounded
// by both event count and raw bytes so idle advisory work cannot materialize an
// unbounded conversation history.
struct auxiliary_event_record {
    std::string source_id;
    std::string role;
    std::string status;
    json        payload;
};

// Two-phase delivery for verified source text. stage() receives provisional
// decoded chunks before whole-blob verification; it must keep them private.
// commit() is called once only after full integrity, complete-JSON, and final
// source checks, and may accept them only into a private index generation; it
// is not authority to publish a live index. Final manifest publication must
// revalidate the complete source_scan snapshot. On any failure, abort()
// discards staged state.
// Callback-owned allocations are owned/charged by the callback provider.
struct source_text_sink {
    std::function<bool(std::string_view, bool in_root_content)>         stage;
    std::function<bool(const source_metadata &, bool has_root_content)> commit;
    std::function<void()>                                               abort;
    // Optional second projection, streamed in the same verified JSON pass.
    // `in_tool_call` distinguishes arguments/name text from root content;
    // callback chunks remain provisional until commit.
    std::function<bool(std::string_view, bool in_tool_call)>             semantic_stage;
    // If set, replaces `commit` and additionally reports whether a root
    // tool_calls envelope was present (even when content is null).
    std::function<bool(const source_metadata &, bool has_root_content, bool has_root_tool_calls)>
            commit_with_semantics;
};

using archive_cancel_fn = std::function<bool()>;  // true requests cancellation between verified/decompressed chunks.

// Opaque, short-transaction keyset scan over the branch's archive links.
// The scan is bound to its opening profile/conversation/branch, rowid cutoff,
// and revocation revision. It does not hold a SQLite transaction between
// calls. Any detected revocation or malformed page invalidates the scan.
class source_scan {
  public:
    ~source_scan();
    source_scan(source_scan && other) noexcept;
    source_scan & operator=(source_scan && other) noexcept;
    source_scan(const source_scan &)             = delete;
    source_scan & operator=(const source_scan &) = delete;

    // Return at most 4096 metadata rows, ordered by source_id. Ordinary appends
    // after open are excluded by the rowid cutoff; low/reused rowids invalidate
    // the scan. Calls after the final
    // page still recheck revocation. On failure, out is cleared and the scan
    // becomes invalid.
    bool next(size_t page_entries, std::vector<source_metadata> & out, bool & done, std::string & error);
    // Validate and look up one branch source without changing the page cursor.
    // A missing source is a successful lookup with found=false; malformed rows
    // or an invalidated snapshot fail and invalidate this scan.
    bool find(const std::string & source_id, source_metadata & out, bool & found, std::string & error);

    // Opaque digest over exact profile/conversation/branch, rowid cutoff and
    // branch-source revision captured at open. Empty after invalidation.
    std::string                  snapshot_identity() const;
    // Opaque digest over exact profile/conversation/branch and captured
    // branch-source revision, excluding the append cutoff. Stable across
    // ordinary appends; changes when source visibility is rewritten.
    std::string                  source_revision_identity() const;
    // Restart the same opening cutoff after revalidation. Normal later appends
    // remain excluded; revocation invalidates both scans.
    std::unique_ptr<source_scan> restart_snapshot(std::string & error);

  private:
    struct impl;
    explicit source_scan(std::unique_ptr<impl> state);
    std::unique_ptr<impl> pimpl;
    friend class archive;
};

class archive {
  public:
    archive();
    archive(std::filesystem::path root, uint64_t quota_bytes, uint64_t reserve_bytes);

    static identity identity_from_request(const std::map<std::string, std::string> & headers, const json & request);

    capture_result                   capture_messages(const identity & id, const json & messages);
    // Open a consistent, bounded-metadata scan of every existing archive link
    // visible in this exact branch. The snapshot includes compacted originals
    // and excludes later appends; link revocation invalidates subsequent pages.
    std::unique_ptr<source_scan>     open_source_scan(const identity &    id,
                                                      const std::string & branch_id,
                                                      std::string &       error);
    // Persist a bounded active-generation manifest independently of archive
    // source links. Publication requires the completed, still-valid scan
    // capability and rechecks its full catalog under a write transaction.
    bool                             publish_source_index_manifest(source_scan &       scan,
                                                                   const std::string & owner_key_sha256,
                                                                   const std::string & catalog_sha256,
                                                                   const std::string & bounded_json_payload,
                                                                   std::string &       generation_id,
                                                                   std::string &       error);
    // Persist generation provenance before creating files, then record the
    // exact immutable file identity before making it active.
    bool begin_source_index_build(const identity & id, const std::string & branch_id,
                                  const std::string & owner_key_sha256, const std::string & file_id,
                                  std::string & error);
    bool record_source_index_file_ready(const identity & id, const std::string & branch_id,
                                        const std::string & owner_key_sha256, const std::string & file_id,
                                        const std::string & generation_id,
                                        const source_index_file_identity & filesystem_id,
                                        uint64_t physical_bytes, std::string & error);
    // Atomically reads and validates the active pointer and inserts a durable
    // lease. The caller must acquire/verify its OS file pin before using the
    // returned payload; on failure it must release the lease.
    bool acquire_source_index_manifest(const identity & id, const std::string & branch_id,
                                       const std::string & owner_key_sha256, std::string & json_payload,
                                       std::string & generation_id, std::string & file_id,
                                       source_index_file_identity & filesystem_id,
                                       source_index_lease & lease, std::string & error);
    // Retirement is a two-phase exact-file operation. Claim marks a DB-known
    // inactive, unleased file as retiring; callers must verify its persisted
    // volume/file ID before unlinking. Completion deletes only the matching
    // claimed row, or restores it to ready when no file was removed.
    bool page_source_index_retirement_candidates(const identity & id, const std::string & after_file_id,
                                                 size_t page_entries,
                                                 std::vector<source_index_retirement_candidate> & out,
                                                 std::string & next_after_file_id, bool & done,
                                                 std::string & error);
    bool claim_source_index_retirement(const identity & id, const source_index_retirement_candidate & candidate,
                                       std::string & claim_id, std::string & error);
    bool finish_source_index_retirement(const identity & id, const source_index_retirement_candidate & candidate,
                                        const std::string & claim_id, bool file_removed, std::string & error);
    // Remove only provably dead process leases. Uncertain PID/process-instance
    // state is retained conservatively.
    bool reap_stale_source_index_leases(const identity & id, uint64_t & removed, std::string & error,
                                        const archive_cancel_fn & cancelled = {});
    // Return the current branch-local manifest only while its opening snapshot
    // remains valid. Later append-only sources are outside its pinned cutoff.
    bool                             get_source_index_manifest(const identity &    id,
                                                               const std::string & branch_id,
                                                               const std::string & owner_key_sha256,
                                                               std::string &       json_payload,
                                                               std::string &       generation_id,
                                                               std::string &       error);
    // Admission snapshot for scratch plus immutable index files inside this
    // profile tree. This is not a reservation; publish rechecks after writes.
    bool source_index_admission_remaining(const identity & id, uint64_t & remaining_bytes, std::string & error);
    // Stream-extract one source returned by this scan. The row, branch link,
    // and blob metadata are rechecked against the scan snapshot before staging,
    // immediately before private-generation commit, and after it. No decoded
    // text is retained here. A caller must still finish/revalidate the whole
    // scan before publishing its final index manifest.
    bool                             visit_source_text_staged(source_scan &             scan,
                                                              const source_metadata &   expected,
                                                              const source_text_sink &  sink,
                                                              const archive_cancel_fn & cancelled,
                                                              std::string &             error);
    bool                             snapshot_current_branch(const identity &                 id,
                                                             const std::string &              branch_id,
                                                             const std::vector<std::string> & expected_raw_source_ids,
                                                             branch_view &                    view,
                                                             std::string &                    error);
    bool                             fork_branch_view(const identity &    id,
                                                      const branch_view & view,
                                                      const std::string & stable_outer_operation,
                                                      const std::string & choice_key,
                                                      capture_result &    result,
                                                      std::string &       error);
    // Returns true when ancestor_branch_id equals descendant_branch_id or is a
    // direct/transitive parent recorded in this conversation's branches table.
    bool                             is_branch_or_ancestor(const identity &    id,
                                                           const std::string & ancestor_branch_id,
                                                           const std::string & descendant_branch_id,
                                                           std::string &       error);
    // 1206 - zero-copy branch-store fork. Materializes every payload file the
    // branch can see into dest_dir (content-addressed names preserved) and
    // forks the branch metadata database (archive.sqlite, copied consistently
    // through the SQLite backup API: branch ids, parent links, source links
    // and compaction receipt references exactly as of the fork). On a volume
    // with block reference counting (ReFS) each payload file is block-cloned;
    // anywhere else it is a byte-verified copy. The payloads themselves are
    // never modified, and the source store stays authoritative.
    struct branch_store_fork {
        uint64_t    files             = 0;
        uint64_t    bytes             = 0;
        uint64_t    cloned_files      = 0;
        uint64_t    copied_files      = 0;
        bool        block_cloning     = false;
        std::string filesystem_name;
        bool        metadata_forked   = false; // the branch metadata database was forked too
        uint64_t    metadata_bytes    = 0;
    };
    bool                             fork_branch_store(const identity &    id,
                                                       const std::string & branch_id,
                                                       const std::string & dest_dir,
                                                       branch_store_fork & result,
                                                       std::string &       error);
    // 1206 - restores a forked branch store directory as a live archive profile
    // under dest_root: the metadata snapshot is checkpointed out of WAL and
    // every materialized payload is placed at the path the archive itself
    // expects, so a fresh archive(dest_root) reads and writes the forked branch
    // with its identity intact. The fork is validated completely before
    // anything is published, an existing profile is never overwritten, and the
    // source store is never touched (copy, not alias).
    struct branch_store_restore {
        uint64_t    files       = 0;
        uint64_t    bytes       = 0;
        std::string profile_dir; // the restored live profile directory
    };
    bool                             restore_branch_store_fork(const identity &    id,
                                                               const std::string & branch_id,
                                                               const std::string & fork_dir,
                                                               const std::string & dest_root,
                                                               branch_store_restore & result,
                                                               std::string &       error);
    // Internal continuation only: succeeds only when the supplied raw message
    // transcript exactly matches this selected branch. It never auto-selects,
    // forks, or accepts an ambiguous shorter anonymous prefix.
    capture_result                   capture_messages_on_branch(const identity &    id,
                                                                const std::string & branch_id,
                                                                const json &        messages);
    // Anonymous transcript-lineage isolation: forks an exact raw transcript
    // prefix from source_branch_id onto a fresh root target_branch_id without
    // copying auxiliary/derived records (such as another model's pinned
    // chat_prefix_manifest_v4). Idempotent when target_branch_id already
    // exists with the exact same raw transcript.
    capture_result                   capture_messages_on_isolated_branch(const identity &    id,
                                                                         const std::string & source_branch_id,
                                                                         const std::string & target_branch_id,
                                                                         const json &        messages);
    std::string                      active_branch(const identity & id, std::string & error);
    std::string                      find_choice_with_checkpoint(const identity &                                 id,
                                                                 const std::function<bool(const std::string &)> & has_checkpoint);
    bool                             append_event(const identity &    id,
                                                  const std::string & branch_id,
                                                  const std::string & role,
                                                  const std::string & kind,
                                                  const std::string & status,
                                                  const json &        payload,
                                                  std::string &       source_id,
                                                  std::string &       error);
    // Append a transcript-visible event once under a stable operation key.
    // A retry after an ambiguous commit returns the existing source when the
    // payload and event metadata match, and rejects conflicting reuse.
    bool                             append_event_once(const identity &    id,
                                                       const std::string & branch_id,
                                                       const std::string & role,
                                                       const std::string & kind,
                                                       const std::string & status,
                                                       const std::string & dedupe_key,
                                                       const json &        payload,
                                                       std::string &       source_id,
                                                       std::string &       error);
    struct auxiliary_event_batch_item {
        std::string role;
        std::string kind;
        std::string status;
        std::string dedupe_key;
        json        payload;
        std::string source_id;  // populated on success
    };
    bool                             append_auxiliary_events_batch(const identity &                           id,
                                                                   const std::string &                        branch_id,
                                                                   std::vector<auxiliary_event_batch_item> &  items,
                                                                   std::string &                              error);
    // Reconcile the durable profile used_bytes counter against the physical
    // profile directory tree (including orphaned blobs).
    bool                             reconcile_quota_usage(const identity & id,
                                                           uint64_t &       used_bytes_out,
                                                           std::string &    error);
    bool                             append_auxiliary_event(const identity &    id,
                                                            const std::string & branch_id,
                                                            const std::string & role,
                                                            const std::string & kind,
                                                            const std::string & status,
                                                            const std::string & dedupe_key,
                                                            const json &        payload,
                                                            std::string &       source_id,
                                                            std::string &       error);
    // Atomically append a new auxiliary event only if `expected_latest_source_id`
    // is still the latest event of `kind` on this branch. An empty expected ID
    // means that the kind has no event yet. A retry with the same dedupe key
    // and payload returns the original source ID before evaluating the CAS.
    bool                             append_auxiliary_event_if_latest(const identity &    id,
                                                                      const std::string & branch_id,
                                                                      const std::string & role,
                                                                      const std::string & kind,
                                                                      const std::string & status,
                                                                      const std::string & dedupe_key,
                                                                      const std::string & expected_latest_source_id,
                                                                      const json &        payload,
                                                                      std::string &       source_id,
                                                                      std::string &       error);
    bool                             get_auxiliary_event(const identity &    id,
                                                         const std::string & branch_id,
                                                         const std::string & kind,
                                                         const std::string & dedupe_key,
                                                         json &              payload,
                                                         std::string &       source_id,
                                                         std::string &       error);
    bool                             get_auxiliary_event_bounded(const identity &    id,
                                                                 const std::string & branch_id,
                                                                 const std::string & kind,
                                                                 const std::string & dedupe_key,
                                                                 size_t              max_raw_bytes,
                                                                 json &              payload,
                                                                 std::string &       source_id,
                                                                 std::string &       error);
    bool                             get_latest_auxiliary_event(const identity &    id,
                                                                const std::string & branch_id,
                                                                const std::string & kind,
                                                                json &              payload,
                                                                std::string &       source_id,
                                                                std::string &       error);
    bool                             get_latest_auxiliary_event_bounded(const identity &    id,
                                                                        const std::string & branch_id,
                                                                        const std::string & kind,
                                                                        size_t              max_raw_bytes,
                                                                        json &              payload,
                                                                        std::string &       source_id,
                                                                        std::string &       error);
    bool                             get_recent_auxiliary_events_bounded(const identity & id,
                                                                         const std::string & branch_id,
                                                                         const std::string & kind,
                                                                         size_t max_events,
                                                                         size_t max_item_raw_bytes,
                                                                         size_t max_total_raw_bytes,
                                                                         std::vector<auxiliary_event_record> & events,
                                                                         std::string & error);
    // Verify exact evt-/aux- source IDs in this conversation and branch by
    // streaming each stored payload through the archive SHA-256 check. The
    // receipt contains no source payload bytes.
    json                             verify_citations(const identity &                 id,
                                                      const std::string &              branch_id,
                                                      const std::vector<std::string> & source_ids);
    std::vector<search_hit>          search(const identity &              id,
                                            const std::string &           branch_id,
                                            const std::string &           query,
                                            const std::set<std::string> & excluded_source_ids,
                                            size_t                        limit,
                                            std::string &                 error);
    // 1153 - deterministic SimHash sketch of a vector (ANN bucket key).
    static uint64_t                   embedding_simhash(const std::vector<float> & values);
    // 1153 - prefill-derived embedding store, branch-scoped and keyed by
    // (branch, space, source). The byte cap is enforced by LRU eviction.
    bool                             put_source_embedding(const identity & id,
                                                            const std::string & branch_id,
                                                            const source_embedding & record,
                                                            int64_t cap_bytes,
                                                            std::string & error);
    bool                             get_source_embedding(const identity & id,
                                                            const std::string & branch_id,
                                                            const std::string & space_id,
                                                            const std::string & source_id,
                                                            source_embedding & out,
                                                            std::string & error);
    std::vector<embedding_match>     search_source_embeddings(const identity & id,
                                                            const std::string & space_id,
                                                            const std::vector<float> & query,
                                                            size_t limit,
                                                            size_t max_scan,
                                                            std::string & error);
    // FTS hits and dense candidates merged by normalized score
    // (score = alpha * cosine + (1 - alpha) * fts_rank_score).
    // When backfill_fallback is set, records without a primary vector are ranked
    // in a separately labeled space. By default that space is the deterministic
    // character-trigram lexical baseline; a caller may pass a real embedding
    // function and space instead (1153/1211), and the trigram baseline remains
    // available unchanged.
    struct hybrid_backfill {
        std::string space_id;
        std::function<bool(const std::string & text, std::vector<float> & out)> embed;
    };
    std::vector<search_hit>          search_hybrid(const identity & id,
                                            const std::string & branch_id,
                                            const std::string & query,
                                            const std::vector<float> & query_vec,
                                            const std::string & space_id,
                                            const std::set<std::string> & excluded_source_ids,
                                            size_t limit,
                                            double alpha,
                                            bool backfill_fallback,
                                            int64_t cap_bytes,
                                            std::string & error,
                                            const hybrid_backfill & backfill = {});
    json                             source_embedding_status(const identity & id,
                                                            const std::string & space_id,
                                                            std::string & error);
    size_t                           clear_source_embeddings(const identity & id,
                                                            const std::string & branch_id,
                                                            const std::string & space_id,
                                                            std::string & error);
    bool                             get_json(const identity &    id,
                                              const std::string & branch_id,
                                              const std::string & source_id,
                                              json &              payload,
                                              std::string &       error);
    // Like get_json, but rejects oversized records before allocating the raw
    // JSON payload. The archive-wide 256 MiB ceiling remains authoritative.
    bool                             get_json_bounded(const identity &           id,
                                                      const std::string &        branch_id,
                                                      const std::string &        source_id,
                                                      size_t                     max_raw_bytes,
                                                      json &                     payload,
                                                      std::string &              error,
                                                      archive_json_read_status * read_status = nullptr);
    // Bounded structural diff of a fork branch against its parent after the
    // fork point. Entries align by sequence: same, changed, added or removed.
    // Text excerpts and the entry count are bounded; `truncated` reports cuts.
    json                             diff_branch_tail(const identity &    id,
                                                       const std::string & parent_branch,
                                                       const std::string & fork_branch,
                                                       size_t              max_entries,
                                                       std::string &       error);
    // Re-parents an existing branch so a counterfactual fork branch is a child
    // of the checkpoint branch it was restored from. Used only for the fork
    // branch the runtime created for one counterfactual run, never for a
    // client-visible transcript branch.
    bool                             set_branch_parent(const identity &    id,
                                                        const std::string & branch_id,
                                                        const std::string & parent_branch_id,
                                                        std::string &       error);
    // Stream-verify every source in branch scope, retaining no original payload
    // bodies. The result is all-or-nothing; existing archive verification
    // checks each stored payload digest.
    exact_source_verification_result verify_exact_sources_for_compaction_fallback(
        const identity &                 id,
        const std::string &              branch_id,
        const std::vector<std::string> & source_ids);
    // Returns database metadata for a source before consumers interpret its
    // payload. `found` means the source exists in this profile database;
    // `visible_in_branch` means its archive link is scoped to this branch.
    bool get_source_kind(const identity &    id,
                         const std::string & branch_id,
                         const std::string & source_id,
                         std::string &       kind,
                         bool &              found,
                         bool &              visible_in_branch,
                         std::string &       error);
    bool get_text_range(const identity &    id,
                        const std::string & branch_id,
                        const std::string & source_id,
                        uint64_t            byte_offset,
                        size_t              max_bytes,
                        text_range &        result,
                        std::string &       error);

    std::filesystem::path root() const { return root_; }

    struct cold_recompression_result {
        bool verified = false;
        bool replaced = false;
        uint64_t original_bytes = 0;
        uint64_t replacement_bytes = 0;
        std::string raw_sha256;
        std::string original_path;
        std::string replacement_path;
        // Replacement publication retains its original; retirement separately
        // requires the cooperative protocol epoch and an exclusive reader fence.
        std::string maintenance_state;
    };
    // Idle-only lossless archival transcode. Never alters sources, KV, or the
    // original immutable file. Both generations remain charged to disk quota.
    bool recompress_cold_source(const identity & id, const std::string & source_id,
                                cold_recompression_result & result, std::string & error,
                                const archive_cancel_fn & cancelled = {});
    struct cold_retirement_result {
        bool verified = false;
        bool retired = false;
        bool recovered = false;
        // Bytes actually removed by this invocation; recovery never credits missing files.
        uint64_t retired_bytes = 0;
        std::string maintenance_state;
    };
    // Trusted deployment declaration: the operator must already have excluded
    // legacy binaries and drained their outstanding snapshots. This records a
    // precondition; it cannot discover or stop uncooperative legacy processes.
    // Newly created archives receive the same declaration at creation.
    bool declare_cooperative_blob_readers(const identity & id, std::string & error);
    bool cooperative_blob_readers_declared(const identity & id, std::string & error);
    struct cold_maintenance_candidate {
        identity scope;
        std::string source_id;
        bool pending_retirement = false;
    };
    std::vector<cold_maintenance_candidate> find_cold_maintenance(const std::string & profile_id,
        int64_t created_before_ms, size_t limit, std::string & error);
    std::vector<std::string> find_cold_retirements(const identity & id, size_t limit, std::string & error);
    // Existing unqualified profiles and old receipts lacking exact original
    // descriptors remain retained. Reader contention is a retryable failure.
    bool retire_cold_source(const identity & id, const std::string & source_id,
                            cold_retirement_result & result, std::string & error,
                            const archive_cancel_fn & cancelled = {});
    std::vector<std::string> find_cold_sources(const identity & id, int64_t created_before_ms,
                                              size_t limit, std::string & error);

    // Internal autonomous sweep capability: callers cannot supply a storage path.
    struct cold_autonomous_cursor {
        std::string profile_hash, source_key;
        bool pending_phase = true;
    };
    struct cold_autonomous_result {
        bool worked = false, more = false, cancelled = false, lease_busy = false;
        bool recompressed = false, retired = false;
        std::string raw_sha256;
        std::string profile_hash, conversation_id, branch_id, source_id, maintenance_state;
        uint64_t original_bytes = 0, replacement_bytes = 0, retired_bytes = 0;
    };
    // true includes idle/cancel/busy; false reports a safe retained error.
    // `more` requests another idle page; otherwise periodically retry (age/busy).
    bool run_cold_maintenance_step(int64_t created_before_ms, cold_autonomous_cursor & cursor,
        cold_autonomous_result & result, std::string & error, const archive_cancel_fn & cancelled = {});
    bool run_profile_cold_maintenance_step(const identity & id, int64_t created_before_ms,
        cold_autonomous_result & result, std::string & error, const archive_cancel_fn & cancelled = {});

    uint64_t quota_bytes() const { return quota_bytes_; }

    uint64_t reserve_bytes() const { return reserve_bytes_; }

  private:
    std::filesystem::path root_;
    uint64_t              quota_bytes_;
    uint64_t              reserve_bytes_;
    mutable std::shared_ptr<std::mutex>            quota_mu_;
    mutable std::shared_ptr<std::set<std::string>> reconciled_profiles_;
    bool                  ensure_quota_reconciled(const std::filesystem::path & profile) const;
    void                  mark_quota_dirty(const std::filesystem::path & profile) const;

    std::filesystem::path profile_dir(const identity & id) const;
    bool recompress_cold_source_at_profile(const std::filesystem::path &, const identity &,
        const std::string &, cold_recompression_result &, std::string &, const archive_cancel_fn &);
    bool retire_cold_source_at_profile(const std::filesystem::path &, const identity &,
        const std::string &, cold_retirement_result &, std::string &, const archive_cancel_fn &);
    bool cold_unit_at_profile(const std::filesystem::path &, const identity &, const std::string &,
        bool pending, cold_autonomous_result &, std::string &, const archive_cancel_fn &);

};

std::string extract_text(const json & value, size_t max_bytes = 1024 * 1024);
std::string extract_message_query_text(const json & content, size_t max_bytes);
json        canonical_tool_manifest(const json & tools);
json        canonical_tool_manifest_preserve_order(const json & tools);
// Runtime-owned retrieval tools are injected into every archived chat request
// before the per-chat tool manifest is pinned. Repeated client submissions of
// the exact same schemas are accepted; a conflicting reserved-name schema is
// rejected rather than silently shadowed.
json        runtime_retrieval_tools();
json        with_runtime_retrieval_tools(const json & tools);
json        with_runtime_retrieval_tools_preserve_order(const json & tools);
json        with_reserved_runtime_tools(const json & tools, const json & reserved_tools, bool preserve_order = false);
bool        is_runtime_retrieval_tool(const std::string & name);
// Build a bounded, deterministic working-state record from original archived
// messages. Every claim keeps its source ID; previous claims are carried
// forward only when the caller has verified that its frontier is an exact
// transcript prefix.
json        build_working_state(const json &                     messages,
                                const std::vector<std::string> & source_ids,
                                const json &                     previous_state,
                                const std::string &              frontier_sha256,
                                size_t                           frontier_count);
json        make_frozen_summary_message(const std::string & layer_source_id, const json & summary_state);
bool        parse_frozen_summary_message(const json & message, std::string & layer_source_id);
std::string extract_requested_labeled_fields(const std::string & query, const std::string & source, size_t max_bytes);
std::string make_prompt_projection(const std::string & source_id,
                                   const std::string & task_text,
                                   const std::string & retrieved_evidence,
                                   size_t              edge_bytes = 2048);
std::vector<text_chunk> split_text_chunks(const std::string & text, size_t target_bytes);

}  // namespace server_memory_archive
