#pragma once
// 1163 - Prompt compiler with linter.
//
// What this module is
// -------------------
// The prompt is described as ordered ZONES with a role and a token budget:
//
//   frozen_prefix  - the reusable, byte-stable prefix (system text, frozen
//                    summaries, tool manifest). Volatile text must never
//                    enter it: it would invalidate the prefix checkpoint.
//   static_layer   - semi-static layers (history projection, documents).
//   volatile_tail  - per-request tail (working state, retrieval, RAMPART
//                    selection). Volatile content is expected here.
//
// compile() counts every zone with the caller's tokenizer (the same one the
// projection uses), enforces each zone's budget and the context budget, and
// renders the exact concatenation. The layout is token-exact by construction:
// total_tokens is the sum of the per-zone counts and render is the
// concatenation of exactly those texts, so a caller can assert
// counter(render) == total_tokens (for a tokenizer without cross-boundary
// merges; the per-zone counts are still the authoritative layout numbers).
//
// The linter is PrefixDiagnostics::lint_prompt_zones: it scans the frozen
// zones for volatile markers (timestamps, uuids, nonce/request/session ids).
// A finding is a LINT failure, never a budget failure.
//
// Selector input
// --------------
// RAMPART (server-rampart.*) already returns a selected block list with
// sizes. compile() consumes that selection directly: its blocks are described
// in the layout, its rendered text becomes the volatile tail, and its token
// budget is honoured. RAMPART's own two failure classes stay distinct:
//
//   selector   - selection_status::impossible (no tokenizer, malformed
//                registry): nothing can be selected.
//   budget     - the selection is over budget (critical blocks alone exceed
//                the tail budget): the selection is still returned, with the
//                overage and the offending ids.
//
// A lint finding is reported separately from both.

#include "json.h"
#include "server-rampart.h"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace server_prompt_compiler {

using json = common_json;

enum class zone_role {
    frozen_prefix,
    static_layer,
    volatile_tail,
};

const char * zone_role_name(zone_role value);
bool parse_zone_role(const std::string & text, zone_role & out);

struct zone_spec {
    std::string name;
    zone_role   role = zone_role::volatile_tail;
    std::string text;
    // 0 means unbounded (the context budget still applies).
    size_t      token_budget = 0;
    bool        pinned = false;
};

struct compiled_zone {
    std::string name;
    zone_role   role = zone_role::volatile_tail;
    size_t      tokens = 0;
    size_t      budget = 0;
    bool        over_budget = false;
    // For a RAMPART-backed zone: the per-block sizes the selector returned.
    size_t      block_count = 0;
    std::vector<size_t> block_tokens;
    std::string text;
};

// The failure classes are distinct values, never collapsed into one bool:
//   invalid  - malformed request (empty zone name, no tokenizer).
//   selector - RAMPART could not produce a selection.
//   lint     - volatile text was found in a frozen zone.
//   budget   - a zone or the context budget was exceeded (includes RAMPART's
//              own over-budget class).
enum class failure_class {
    none,
    invalid,
    selector,
    lint,
    budget,
};

const char * failure_class_name(failure_class value);

using token_counter = std::function<size_t(const std::string &)>;

struct compile_request {
    std::vector<zone_spec>     zones;
    // Optional RAMPART selection. has_rampart distinguishes "no selection"
    // from an empty-but-valid one.
    server_rampart::selection  rampart;
    bool                       has_rampart = false;
    size_t                     context_tokens = 0;
    size_t                     output_reserve = 0;
    size_t                     safety_margin = 32;
};

struct lint_finding {
    std::string zone;
    std::string code;
    std::string detail;
};

struct compile_result {
    failure_class             failure = failure_class::none;
    std::string               error;
    std::vector<compiled_zone> zones;
    size_t                    total_tokens = 0;
    size_t                    available_tokens = 0;
    size_t                    overage = 0;
    std::string               render;
    std::vector<lint_finding>  lint_issues;
    bool                      rampart_over_budget = false;
    std::vector<std::string>  rampart_offending_ids;
    server_rampart::selection_status rampart_status = server_rampart::selection_status::selected;

    bool ok() const { return failure == failure_class::none; }
};

// Token-exact compile. A missing counter is an `invalid` request; a null
// RAMPART counter inside a registry is the selector failure, never a byte
// estimate.
compile_result compile(const compile_request & request, const token_counter & counter);

json result_to_json(const compile_result & value);
json zones_to_json(const std::vector<zone_spec> & zones);

} // namespace server_prompt_compiler
