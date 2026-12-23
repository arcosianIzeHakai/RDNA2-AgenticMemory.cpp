#pragma once

#include "common.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Incremental prompt rendering/tokenization cache.
//
// A rendered prompt is a sequence of segments (usually one per message part).
// The cache keeps the tokens of each segment and, on the next request, reuses
// the unchanged ones instead of re-tokenizing the whole history.
//
// Boundary safety: tokenizers may merge across a segment boundary, so cached
// tokens are never emitted blindly. Every seam between a reused and a freshly
// tokenized block is re-tokenized in a probe window spanning both sides; the
// seam is accepted only if the probe reproduces the cached tokens exactly. A
// seam that fails forces the whole run to be re-tokenized. The probe window is
// wide enough to contain any token that crosses the seam, so the assembled
// result matches a full re-tokenization; the cache only decides how much work
// is saved. Segment slices are stored only where a segment boundary is also a
// token boundary, and a whole-run entry covers tokenizers whose detokenization
// is not invertible (e.g. WPM).
struct common_prompt_cache_segment {
    // Caller identity of the logical source, e.g. "message:3". Empty means
    // content-addressed. The text is validated as well, so a stale key can
    // never return tokens for different text.
    std::string key;
    std::string text;
    // Template text keeps parse_special=true; request-provided content uses
    // false so embedded special-token text is not executed.
    bool parse_special = true;
};

struct common_prompt_cache_stats {
    uint64_t requests = 0;
    uint64_t segments = 0;
    uint64_t segment_hits = 0;
    uint64_t segment_misses = 0;
    uint64_t boundary_probes = 0;
    uint64_t boundary_failures = 0;
    uint64_t full_retokenizations = 0;
    uint64_t reused_tokens = 0;
    uint64_t tokenized_tokens = 0;
    uint64_t entries = 0;
    uint64_t cached_bytes = 0;
};

class common_prompt_token_cache {
  public:
    // max_entries/max_bytes bound the retained tokens; probe_bytes is the
    // per-side window used to validate a seam. A larger window makes verified
    // reuse safer; a mismatch always falls back to full re-tokenization.
    explicit common_prompt_token_cache(size_t max_entries = 8192,
                                       size_t max_bytes = 64u * 1024u * 1024u,
                                       size_t probe_bytes = 512);
    ~common_prompt_token_cache();

    common_prompt_token_cache(const common_prompt_token_cache &) = delete;
    common_prompt_token_cache & operator=(const common_prompt_token_cache &) = delete;

    // Not thread-safe: use one cache per conversation/slot.
    std::vector<llama_token> tokenize(const llama_vocab * vocab,
                                      const std::vector<common_prompt_cache_segment> & segments,
                                      bool add_special);

    void clear();

    const common_prompt_cache_stats & stats() const;

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
