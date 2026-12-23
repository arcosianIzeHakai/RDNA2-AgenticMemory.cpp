#pragma once

#include "common.h"

#include <cstddef>
#include <memory>
#include <vector>

// A longest-suffix index over independent token sources. This is an archive
// drafting aid only: returned continuations must still pass the normal target
// verifier. The index does not combine occurrences across source boundaries.
// Construction and queries use linear-size SAM state/edge storage; transition
// lookup is expected O(1) via a bounded open-addressed table, so build is
// expected O(total indexed tokens) and query O(prompt length + output length).
struct common_suffix_automaton_match {
    size_t source_index = 0;
    size_t continuation_offset = 0;
    size_t matched_tokens = 0;
    llama_tokens continuation;
};

class common_suffix_automaton {
public:
    common_suffix_automaton();
    ~common_suffix_automaton();

    common_suffix_automaton(common_suffix_automaton && other) noexcept;
    common_suffix_automaton & operator=(common_suffix_automaton && other) noexcept;

    common_suffix_automaton(const common_suffix_automaton &) = delete;
    common_suffix_automaton & operator=(const common_suffix_automaton &) = delete;

    // Rebuild from independent sources. Negative source tokens are invalid.
    // On any failure, including an allocation or budget failure, this object
    // is cleared so it cannot expose a stale corpus. max_resident_bytes bounds
    // owned container payload capacity, including build-time ordering scratch;
    // allocator bookkeeping is implementation-specific and is not included.
    bool build(const std::vector<llama_tokens> & sources, size_t max_resident_bytes);

    void clear() noexcept;

    // Find the longest suffix of prompt that occurs in a source with at least
    // one following token. Ties use the earliest source, then its latest
    // eligible occurrence. The returned continuation never crosses a source
    // boundary and contains at most max_tokens. False leaves out empty.
    bool draft(
            const llama_tokens & prompt,
            size_t max_tokens,
            common_suffix_automaton_match & out) const noexcept;

    // Estimated owned bytes currently resident: exact vector capacities and
    // implementation object size, plus fixed per-allocation allocator padding.
    size_t resident_bytes() const noexcept;
    // Peak estimated owned bytes during the most recent successful build,
    // including a replaced prior corpus and temporary ordering arrays.
    size_t peak_build_bytes() const noexcept;
    size_t source_count() const noexcept;
    size_t token_count() const noexcept;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
