#include "prompt-token-cache.h"

#include "chat.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace {

std::string sha256_hex(const std::string & data) {
    sha256_t state;
    sha256_init(&state);
    if (!data.empty()) {
        sha256_update(&state, reinterpret_cast<const unsigned char *>(data.data()), data.size());
    }
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_SIZE * 2, '0');
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        out[2 * i]     = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 15];
    }
    return out;
}

// Token pieces must reproduce the original text byte for byte; otherwise the
// cache cannot attribute tokens to segment boundaries and declines to store.
bool tokens_to_text(const llama_vocab * vocab, const llama_tokens & tokens,
                    std::string & text, std::vector<size_t> * lengths = nullptr) {
    text.clear();
    if (lengths) {
        lengths->clear();
    }
    for (const llama_token token : tokens) {
        const std::string piece = common_token_to_piece(vocab, token, true);
        if (piece.empty() && lengths) {
            // zero-length pieces make byte offsets ambiguous
            return false;
        }
        text += piece;
        if (lengths) {
            lengths->push_back(piece.size());
        }
    }
    return true;
}

} // namespace

struct common_prompt_token_cache::impl {
    struct entry {
        std::string key;
        std::string text;
        bool parse_special = true;
        bool add_special = false;
        // True only for the first non-empty segment of a run: its slice keeps
        // the run's leading BOS/dummy-prefix tokens, which are not part of the
        // segment text. The same text elsewhere tokenizes differently.
        bool run_start = false;
        llama_tokens tokens;
        uint64_t last_use = 0;

        size_t bytes() const {
            return key.size() + text.size() + tokens.size() * sizeof(llama_token) + sizeof(entry);
        }
    };

    struct block {
        size_t begin = 0; // first segment index
        size_t end = 0;   // one past the last segment index
        std::string text;
        llama_tokens tokens;
        bool cached = false;
    };

    size_t max_entries;
    size_t max_bytes;
    size_t probe_bytes;
    uint64_t clock = 0;
    size_t cached_bytes = 0;

    std::unordered_map<std::string, entry> entries;
    // Seams already proven against this exact pair of token sequences. The
    // probe input depends only on the two sequences, so a repeated pair needs
    // no second probe.
    std::set<std::string> verified_seams;

    common_prompt_cache_stats stats;

    impl(size_t max_entries, size_t max_bytes, size_t probe_bytes) :
        max_entries(std::max<size_t>(1, max_entries)),
        max_bytes(std::max<size_t>(1, max_bytes)),
        probe_bytes(std::max<size_t>(8, probe_bytes)) {}

    static std::string entry_key(const std::string & key, bool parse_special,
                                 bool add_special, bool run_start, const std::string & text) {
        std::string composite = key;
        composite += '\x1f';
        composite += parse_special ? '1' : '0';
        composite += add_special ? '1' : '0';
        composite += run_start ? '1' : '0';
        composite += '\x1f';
        composite += sha256_hex(text);
        return composite;
    }

    entry * find(const std::string & key, const std::string & text, bool parse_special,
                 bool add_special, bool run_start) {
        const auto it = entries.find(entry_key(key, parse_special, add_special, run_start, text));
        if (it == entries.end() || it->second.text != text ||
                it->second.parse_special != parse_special ||
                it->second.add_special != add_special ||
                it->second.run_start != run_start) {
            return nullptr;
        }
        it->second.last_use = ++clock;
        return &it->second;
    }

    void put(entry value) {
        const std::string map_key = entry_key(value.key, value.parse_special,
                                              value.add_special, value.run_start, value.text);
        const auto old = entries.find(map_key);
        if (old != entries.end()) {
            cached_bytes -= old->second.bytes();
            entries.erase(old);
        }
        const size_t value_bytes = value.bytes();
        if (value_bytes > max_bytes) {
            return;
        }
        while (!entries.empty() && (entries.size() >= max_entries || cached_bytes + value_bytes > max_bytes)) {
            auto victim = entries.begin();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) {
                    victim = it;
                }
            }
            cached_bytes -= victim->second.bytes();
            entries.erase(victim);
        }
        value.last_use = ++clock;
        cached_bytes += value_bytes;
        entries.emplace(map_key, std::move(value));

        if (verified_seams.size() > max_entries * 4) {
            verified_seams.clear();
        }
    }

    bool seam_probe(const llama_vocab * vocab, const block & left, const block & right,
                    bool parse_special) {
        if (left.tokens.empty() || right.tokens.empty()) {
            return true;
        }

        // Build the probe text from complete tokens on both sides, so the
        // expected token split is unambiguous.
        llama_tokens left_window;
        std::string left_suffix;
        for (size_t i = left.tokens.size(); i-- > 0;) {
            const std::string piece = common_token_to_piece(vocab, left.tokens[i], true);
            if (!left_window.empty() && left_suffix.size() + piece.size() > probe_bytes) {
                break;
            }
            left_suffix.insert(0, piece);
            left_window.insert(left_window.begin(), left.tokens[i]);
            if (left_suffix.size() >= probe_bytes) {
                break;
            }
        }
        if (left_suffix.empty() || left.text.size() < left_suffix.size() ||
                left.text.compare(left.text.size() - left_suffix.size(), left_suffix.size(), left_suffix) != 0) {
            // Drop leading tokens (e.g. BOS, which has text but belongs to no
            // segment) until the window is a real suffix of the segment text.
            while (!left_window.empty()) {
                left_suffix.erase(0, common_token_to_piece(vocab, left_window.front(), true).size());
                left_window.erase(left_window.begin());
                if (!left_suffix.empty() && left.text.size() >= left_suffix.size() &&
                        left.text.compare(left.text.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
                    break;
                }
            }
        }
        if (left_window.empty() || left_suffix.empty()) {
            return false;
        }

        llama_tokens right_window;
        std::string right_prefix;
        for (const llama_token token : right.tokens) {
            const std::string piece = common_token_to_piece(vocab, token, true);
            if (!right_window.empty() && right_prefix.size() + piece.size() > probe_bytes) {
                break;
            }
            right_prefix += piece;
            right_window.push_back(token);
            if (right_prefix.size() >= probe_bytes) {
                break;
            }
        }
        if (right_prefix.empty() || right.text.compare(0, right_prefix.size(), right_prefix) != 0) {
            // Symmetric trim for a trailing token that has text but belongs to
            // no segment.
            while (!right_window.empty()) {
                const size_t piece_bytes = common_token_to_piece(vocab, right_window.back(), true).size();
                right_prefix.resize(right_prefix.size() - piece_bytes);
                right_window.pop_back();
                if (!right_prefix.empty() && right.text.compare(0, right_prefix.size(), right_prefix) == 0) {
                    break;
                }
            }
        }
        if (right_window.empty() || right_prefix.empty()) {
            return false;
        }

        ++stats.boundary_probes;
        const std::string probe_text = left_suffix + right_prefix;
        const llama_tokens probe = common_tokenize(vocab, probe_text, false, parse_special);

        std::string joined;
        std::vector<size_t> lengths;
        if (!tokens_to_text(vocab, probe, joined, &lengths) || joined != probe_text) {
            return false;
        }
        size_t split = 0;
        size_t offset = 0;
        for (; split < lengths.size(); ++split) {
            if (offset == left_suffix.size()) {
                break;
            }
            offset += lengths[split];
        }
        if (offset != left_suffix.size() || split > probe.size()) {
            return false;
        }
        if (probe.size() - split != right_window.size()) {
            return false;
        }
        return std::equal(left_window.begin(), left_window.end(), probe.begin()) &&
                std::equal(right_window.begin(), right_window.end(), probe.begin() + split);
    }

    bool seam_verified(const llama_vocab * vocab, const block & left, const block & right,
                       bool parse_special) {
        std::string key;
        key.reserve((left.tokens.size() + right.tokens.size()) * sizeof(llama_token) + 2);
        key.append(reinterpret_cast<const char *>(left.tokens.data()),
                   left.tokens.size() * sizeof(llama_token));
        key += '\x1f';
        key.append(reinterpret_cast<const char *>(right.tokens.data()),
                   right.tokens.size() * sizeof(llama_token));
        key += parse_special ? '1' : '0';
        key = sha256_hex(key);
        if (verified_seams.count(key)) {
            return true;
        }
        if (!seam_probe(vocab, left, right, parse_special)) {
            return false;
        }
        verified_seams.insert(key);
        return true;
    }

    // Store per-segment slices of a reference tokenization, but only where a
    // segment boundary is also a token boundary. Ambiguous segments are
    // simply not cached.
    size_t store_block_slices(const llama_vocab * vocab,
                            const std::vector<common_prompt_cache_segment> & segments,
                            const block & value, bool parse_special, bool run_add_special,
                            size_t first_nonempty) {
        size_t stored = 0;
        std::string joined;
        std::vector<size_t> lengths;
        if (!tokens_to_text(vocab, value.tokens, joined, &lengths)) {
            return stored;
        }
        // The BOS token (when add_special applies) has text but belongs to no
        // segment, and SPM may render one extra dummy space on the first
        // content token. Find the leading token count and the text offset such
        // that the remainder is the block text (modulo that dummy space). The
        // first segment keeps the BOS tokens in its slice.
        size_t text_base = 0;
        {
            size_t prefix_bytes = 0;
            bool found = false;
            for (size_t skip = 0; skip <= lengths.size() && skip < 8; ++skip) {
                if (skip > 0) {
                    prefix_bytes += lengths[skip - 1];
                }
                if (prefix_bytes > joined.size() || joined.size() < value.text.size()) {
                    break;
                }
                const size_t extra = joined.size() - prefix_bytes - value.text.size();
                if (extra <= 4 &&
                        joined.compare(joined.size() - value.text.size(), value.text.size(), value.text) == 0 &&
                        joined.compare(prefix_bytes, extra, std::string(extra, ' ')) == 0) {
                    text_base = prefix_bytes + extra;
                    found = true;
                    break;
                }
            }
            if (!found) {
                return stored;
            }
        }
        std::vector<size_t> ends(lengths.size() + 1, 0);
        for (size_t i = 0; i < lengths.size(); ++i) {
            ends[i + 1] = ends[i] + lengths[i];
        }
        for (size_t i = 1; i < ends.size(); ++i) {
            if (ends[i] <= ends[i - 1]) {
                return stored; // empty pieces make alignment ambiguous
            }
        }

        size_t offset = 0;
        for (size_t i = value.begin; i < value.end; ++i) {
            if (segments[i].text.empty()) {
                continue;
            }
            const size_t seg_begin = offset;
            const size_t seg_end   = offset + segments[i].text.size();
            offset = seg_end;
            const bool seg_add_special = run_add_special && i == first_nonempty;

            const auto it_begin = std::lower_bound(ends.begin(), ends.end(), seg_begin + text_base);
            const auto it_end   = std::lower_bound(ends.begin(), ends.end(), seg_end + text_base);
            if (it_begin == ends.end() || it_end == ends.end() ||
                    *it_begin != seg_begin + text_base || *it_end != seg_end + text_base) {
                continue;
            }
            const size_t token_begin = i == first_nonempty ? 0 : size_t(it_begin - ends.begin());
            const size_t token_end   = size_t(it_end - ends.begin());
            if (token_begin >= token_end) {
                continue;
            }
            entry entry_value;
            entry_value.key           = segments[i].key;
            entry_value.text          = segments[i].text;
            entry_value.parse_special = parse_special;
            entry_value.add_special   = seg_add_special;
            entry_value.run_start     = i == first_nonempty;
            entry_value.tokens.assign(value.tokens.begin() + std::ptrdiff_t(token_begin),
                                      value.tokens.begin() + std::ptrdiff_t(token_end));
            put(std::move(entry_value));
            ++stored;
        }
        return stored;
    }

    llama_tokens tokenize_run(const llama_vocab * vocab,
                              const std::vector<common_prompt_cache_segment> & segments,
                              size_t begin, size_t end, bool parse_special,
                              bool run_add_special) {
        std::string run_text;
        size_t first_nonempty = end;
        for (size_t i = begin; i < end; ++i) {
            if (!segments[i].text.empty()) {
                if (first_nonempty == end) {
                    first_nonempty = i;
                }
                run_text += segments[i].text;
            }
        }
        if (run_text.empty()) {
            return {};
        }

        // Whole-run entry: exact repeats are served without any seam work and
        // cover tokenizers whose detokenization is not invertible (e.g. WPM),
        // where per-segment slices cannot be stored safely.
        if (entry * hit = find("\x02whole-run", run_text, parse_special, run_add_special, true)) {
            ++stats.segment_hits;
            stats.reused_tokens += hit->tokens.size();
            return hit->tokens;
        }

        std::vector<block> blocks;
        for (size_t i = begin; i < end; ++i) {
            if (segments[i].text.empty()) {
                continue;
            }
            const bool seg_add_special = run_add_special && i == first_nonempty;
            if (entry * hit = find(segments[i].key, segments[i].text, parse_special,
                                   seg_add_special, i == first_nonempty)) {
                ++stats.segment_hits;
                blocks.push_back({i, i + 1, hit->text, hit->tokens, true});
            } else {
                ++stats.segment_misses;
                if (!blocks.empty() && !blocks.back().cached) {
                    blocks.back().end = i + 1;
                    blocks.back().text += segments[i].text;
                } else {
                    blocks.push_back({i, i + 1, segments[i].text, {}, false});
                }
            }
        }

        for (auto & current : blocks) {
            if (current.cached) {
                continue;
            }
            const bool bos = run_add_special && current.begin == first_nonempty;
            current.tokens = common_tokenize(vocab, current.text, bos, parse_special);
            stats.tokenized_tokens += current.tokens.size();
        }

        bool seams_ok = true;
        for (size_t i = 0; i + 1 < blocks.size() && seams_ok; ++i) {
            seams_ok = seam_verified(vocab, blocks[i], blocks[i + 1], parse_special);
        }

        if (!seams_ok) {
            ++stats.boundary_failures;
            ++stats.full_retokenizations;
            llama_tokens reference = common_tokenize(vocab, run_text, run_add_special, parse_special);
            stats.tokenized_tokens += reference.size();
            const block whole{begin, end, run_text, reference, false};
            if (store_block_slices(vocab, segments, whole, parse_special, run_add_special, first_nonempty) == 0) {
                entry fallback;
                fallback.key           = "\x02whole-run";
                fallback.text          = run_text;
                fallback.parse_special = parse_special;
                fallback.add_special   = run_add_special;
                fallback.run_start     = true;
                fallback.tokens        = reference;
                put(std::move(fallback));
            }
            return reference;
        }

        llama_tokens result;
        size_t stored = 0;
        for (auto & current : blocks) {
            if (current.cached) {
                stats.reused_tokens += current.tokens.size();
            } else {
                stored += store_block_slices(vocab, segments, current, parse_special, run_add_special, first_nonempty);
            }
            result.insert(result.end(), current.tokens.begin(), current.tokens.end());
        }
        if (stored == 0) {
            entry fallback;
            fallback.key           = "\x02whole-run";
            fallback.text          = run_text;
            fallback.parse_special = parse_special;
            fallback.add_special   = run_add_special;
            fallback.run_start     = true;
            fallback.tokens        = result;
            put(std::move(fallback));
        }
        return result;
    }

    llama_tokens tokenize(const llama_vocab * vocab,
                          const std::vector<common_prompt_cache_segment> & segments,
                          bool add_special) {
        ++stats.requests;
        stats.segments += segments.size();
        if (segments.empty()) {
            return {};
        }
        if (vocab == nullptr) {
            throw std::invalid_argument("prompt token cache: vocab is null");
        }

        llama_tokens result;
        bool first_nonempty_seen = false;
        size_t i = 0;
        while (i < segments.size()) {
            const bool parse_special = segments[i].parse_special;
            size_t j = i + 1;
            while (j < segments.size() && segments[j].parse_special == parse_special) {
                ++j;
            }
            const bool run_add_special = add_special && !first_nonempty_seen;
            llama_tokens run = tokenize_run(vocab, segments, i, j, parse_special, run_add_special);
            if (!run.empty()) {
                first_nonempty_seen = true;
            }
            result.insert(result.end(), run.begin(), run.end());
            i = j;
        }
        stats.entries = entries.size();
        stats.cached_bytes = cached_bytes;
        return result;
    }
};

common_prompt_token_cache::common_prompt_token_cache(size_t max_entries, size_t max_bytes,
                                                     size_t probe_bytes) :
    pimpl(new impl(max_entries, max_bytes, probe_bytes)) {}

common_prompt_token_cache::~common_prompt_token_cache() = default;

std::vector<llama_token> common_prompt_token_cache::tokenize(
        const llama_vocab * vocab,
        const std::vector<common_prompt_cache_segment> & segments,
        bool add_special) {
    return pimpl->tokenize(vocab, segments, add_special);
}

void common_prompt_token_cache::clear() {
    pimpl->entries.clear();
    pimpl->verified_seams.clear();
    pimpl->cached_bytes = 0;
    pimpl->clock = 0;
    pimpl->stats.entries = 0;
    pimpl->stats.cached_bytes = 0;
}

const common_prompt_cache_stats & common_prompt_token_cache::stats() const {
    return pimpl->stats;
}

std::vector<llama_token> common_tokenize_parts_cached(
        const struct llama_vocab * vocab,
        const std::vector<common_chat_prompt_part> & parts,
        bool add_special,
        common_prompt_token_cache & cache) {
    // Mirror common_tokenize_parts(): the protection path is chosen by the
    // presence of special-token text in request-provided content, not by the
    // mere existence of input parts.
    const bool protect = common_chat_parts_have_special_input(vocab, parts);
    std::vector<common_prompt_cache_segment> segments;
    segments.reserve(parts.size());
    for (const auto & part : parts) {
        segments.push_back({std::string(), part.text, protect ? !part.is_input() : true});
    }
    return cache.tokenize(vocab, segments, add_special);
}
