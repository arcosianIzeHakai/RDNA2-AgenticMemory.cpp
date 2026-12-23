#pragma once

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// RAMPART - Registry-Based Memory with Priority-Aware Transformation (1187).
//
// What this module is
// -------------------
// A deterministic selector over volatile prompt-tail memory blocks. It does
// not write the prompt, decide what is true, or call the model: it turns a
// registry of blocks (a task, a plan, a constraint, evidence, one working-state
// item, a decision) into an ordered, audited selection that fits a TOKEN
// budget supplied by the caller. The projection assembler renders the
// selection into the tail layout and keeps its own token-exact check.
//
// Zone discipline
// ---------------
// RAMPART operates only on volatile TAIL-zone blocks. The frozen prefix and
// frozen summaries are outside its jurisdiction and outside its budget: it
// never receives them, selects them, reorders them or compresses them. A
// working-state block must never enter the frozen prefix - updating it would
// invalidate the prefix checkpoint. The caller appends the selection to the
// tail (or hands it to a prompt compiler) and leaves the frozen prefix
// byte-identical.
//
// Auto-compact coexistence
// ------------------------
// The existing auto-compact path owns documents and prompts that exceed the
// context limit: it compacts them, sends them in batches and archives the exact
// text. RAMPART never touches that path. It only selects inside whatever tail
// budget the projection hands it (tail_budget() returns zero once the base
// prompt already reaches the limit, so RAMPART adds nothing there), it never
// mutates the message list auto-compact batches, and every compressed or
// dropped non-critical block keeps a reference to the archived exact text
// (block provenance source id / the audit target id). Content is never lost,
// only its live-prompt presence is reduced.
//
// Priority is assigned by the runtime
// -----------------------------------
// Priority is never read from user or model input. The runtime derives it from
// the block kind and, for working-state items, the item role:
//   current step            -> critical
//   active constraint       -> critical
//   open item               -> high
//   goal                    -> high
//   recent decision         -> normal
//   closed/superseded item  -> low
// Every block records the rule that assigned its priority
// ("runtime:working_state_item:current_step->critical") so "critical" can
// never be misread as "the model declared it critical". Persisted priority
// strings are re-derived on load and never trusted.
//
// Two failure classes (kept distinct)
// -----------------------------------
// Selector ("impossible request"): the registry cannot produce a selection,
// e.g. no token counter (there is no parallel byte budget) or a malformed
// registry. selection::status == impossible; nothing is rendered.
// Over budget: the critical/pinned blocks alone exceed the token budget. The
// selection still returns every critical block (never silently dropped),
// reports the overage and the offending ids, and increments the over-budget
// counters. The server accepts the overflow with a diagnostic; the
// projection assembler's token-exact gate remains authoritative for whether
// the resulting prompt fits the context ("resulting prompt does not fit
// context" is the assembler's failure class, not RAMPART's).
//
// Audit trail
// -----------
// Every compression or drop of a non-critical block emits
// {block_id, kind, reason: compressed|dropped_low_priority|merged_into,
// target_id}. For drops target_id names the archived exact-source reference
// (empty when the block had none); for merges it names the surviving block.

namespace server_rampart {

using json = common_json;

enum class block_kind { task, plan, constraint, evidence, working_state_item, decision };
enum class priority_level { critical, high, normal, low };

const char * kind_name(block_kind value);
const char * priority_name(priority_level value);
bool parse_kind(const std::string & text, block_kind & out);
bool parse_priority(const std::string & text, priority_level & out);

struct provenance {
    std::string source_id; // archive source holding the exact original text
    std::string branch_id;
};

struct block {
    block_kind          kind    = block_kind::working_state_item;
    std::string         id;
    priority_level      priority = priority_level::normal;
    bool                pinned  = false;
    std::string         content; // exact bounded text (or excerpt + reference)
    provenance          provenance;
    size_t              token_count = 0;
    uint64_t            updated_seq = 0; // larger is newer
    // Runtime sub-classification of a working-state item: current_step,
    // constraint, open_item, goal, decision, key_value, closed, ...
    std::string         subkind;
    // The rule that assigned `priority`; never caller-supplied.
    std::string         priority_rule;
    bool                superseded = false;
    // True when the exact full text is no longer in `content` (compressed) or
    // the block is retained only as archive history (superseded decision).
    bool                archived = false;
};

struct config {
    bool        enabled = true;              // false = valid empty selection
    size_t      max_blocks = 24;             // cap on admitted non-critical blocks
    double      critical_budget_share = 0.5; // budget reserved for critical content
    size_t      compression_floor_bytes = 96; // minimum bytes kept by a compressed excerpt
    uint64_t    merge_window = 16;           // newest blocks per kind that may merge; 0 disables
};

std::string validate_config(const json & value);
bool config_from_json(const json & value, config & out, std::string & error);
json config_to_json(const config & value);

struct assigned_priority {
    priority_level value = priority_level::normal;
    std::string    rule;
};

// Runtime priority table. `subkind` is only consulted for working-state
// items; `superseded` always demotes to low.
assigned_priority assign_priority(block_kind kind, const std::string & subkind,
        bool superseded = false);

struct audit_entry {
    std::string block_id;
    std::string kind;
    std::string reason; // compressed | dropped_low_priority | merged_into
    std::string target_id;
};

struct stats {
    size_t   blocks_tracked = 0;
    size_t   critical_count = 0;
    size_t   compressions = 0;
    uint64_t over_budget_events = 0;
    int64_t  last_over_budget_ms = 0;
};

json stats_to_json(const stats & value);

enum class selection_status { selected, over_budget, impossible };

struct selection {
    selection_status         status = selection_status::selected;
    std::string              error;
    std::vector<block>       blocks;
    std::vector<audit_entry> audit;
    size_t                   token_budget = 0;
    size_t                   token_total = 0;
    size_t                   overage = 0;
    std::vector<std::string> offending_ids;
    // Rendered tail text; empty when nothing is selected.
    std::string              render;

    bool ok() const { return status != selection_status::impossible; }
    bool over_budget() const { return status == selection_status::over_budget; }
};

json selection_to_json(const selection & value);

// The tokenizer already in the projection path. Exactly one pass is made per
// candidate block; there is no byte budget.
using token_counter = std::function<size_t(const std::string &)>;

class registry {
public:
    static constexpr size_t MAX_BLOCKS = 4096;
    static constexpr size_t MAX_BLOCK_BYTES = 1024 * 1024;
    static constexpr size_t MAX_AUDIT_RETAINED = 64;

    void configure(const config & value);
    const config & settings() const { return config_; }

    // Adds one block. The runtime overwrites its priority from the table, so a
    // caller can never declare a block critical. Invalid or unbounded input is
    // an error, never silent truncation.
    bool add(block value, std::string & error);

    // Subdivides one working-state object per item. Recognized containers:
    // goal/current_step objects and decisions/constraints/open_items/
    // key_values arrays of {text, source_id, role}, each entry becoming its
    // own block. Entries marked closed/superseded become low priority.
    bool add_working_state(const json & working_state, const std::string & branch_id,
            std::string & error);

    // Adds explicit {field, text, source_id, superseded, updated_seq} entries,
    // e.g. resolved working-state v2 values.
    bool add_entries(const json & entries, const std::string & branch_id, std::string & error);

    // Applies the deterministic transformation pipeline and selects blocks
    // under `token_budget`. now_ms == 0 uses the wall clock for the
    // over-budget timestamp.
    selection select(size_t token_budget, const token_counter & counter, int64_t now_ms = 0);

    json to_json() const;
    bool from_json(const json & value, std::string & error);

    // A fork inherits a copy of the registry at fork time; later mutations on
    // either branch stay in that branch's own persisted projection.
    void fork_to(const std::string & branch_id);
    void mark_migrated(const std::string & prefix_sha256);

    // The working-state revision this registry was built from. A projection
    // reuse keeps the registry when the revision is unchanged instead of
    // rebuilding it and losing its counters.
    void set_source_revision(const std::string & revision) { source_revision_ = revision; }
    const std::string & source_revision() const { return source_revision_; }

    // Carries cumulative diagnostic counters across a rebuild. Previous
    // blocks are never carried: the new registry is built from current state.
    void inherit_history(const json & previous);

    size_t size() const { return blocks_.size(); }
    const std::vector<block> & blocks() const { return blocks_; }
    const stats & status() const { return stats_; }
    const std::string & branch_id() const { return branch_id_; }
    uint64_t migrations() const { return migrations_; }
    uint64_t forks() const { return forks_; }

private:
    void assign(block & value) const;

    config               config_;
    std::vector<block>   blocks_;
    std::vector<audit_entry> audit_;
    stats                stats_;
    std::string          branch_id_;
    std::string          prefix_sha256_;
    std::string          source_revision_;
    uint64_t             next_seq_ = 1;
    uint64_t             migrations_ = 0;
    uint64_t             forks_ = 0;
};

// Tokens available to tail blocks: the context window minus the output
// reserve, minus the already-rendered base prompt, minus a fixed safety
// margin. Returns 0 when the base prompt already reaches the limit; that case
// belongs to auto-compact, and RAMPART adds nothing to it.
size_t tail_budget(size_t context_tokens, size_t output_reserve, size_t base_tokens,
        size_t safety_margin = 32);

// One rendered block line, exactly what token_count measures.
std::string render_block(const block & value);

// Informational only: a conservative bytes-per-token factor for display. It is
// never a selection budget; the tokenizer above is authoritative.
constexpr size_t INFORMATIONAL_BYTES_PER_TOKEN = 3;

} // namespace server_rampart
