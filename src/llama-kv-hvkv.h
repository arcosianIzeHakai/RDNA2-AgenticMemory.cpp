#pragma once
// 1241 HVKV (Hypervector KV Cache Retrieval) - first pure-math slice.
//
// Related source: no HVKV or hierarchical/heterogeneous KV code exists in src
// or ggml (the only "hierarchical" matches are unrelated reduction comments),
// so this slice establishes the mechanism: a hierarchical KV layout with a
// coarse summary level per page and a fine level of full rows, a two-level
// attention reader that scores the coarse level first and refines only the
// deterministic top-k pages from the fine level, and error/byte accounting
// against flat attention. Self-describing, versioned header, validated.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_hvkv {

constexpr uint32_t kBlockMagic = 0x564B5648; // "HVKV"
constexpr uint16_t kBlockVersion = 2;
constexpr uint64_t kSerializedHeaderBytes = 40;

// Coarse-level K representation: the plain page mean (v1) or a seeded random
// hyperplane projection of the page mean (v2). V coarse always stays the mean.
enum class projection_kind : uint8_t { mean = 0, hyperplane = 1 };

struct config {
    projection_kind projection = projection_kind::mean;
    uint16_t hv_dim = 64;   // hypervector dimensions for the projection
    uint32_t seed = 1234;   // deterministic projection seed
};

struct block_header {
    uint32_t magic = kBlockMagic;
    uint16_t version = kBlockVersion;
    uint16_t flags = 0;
    uint32_t rows = 0;
    uint32_t head_dim = 0;
    uint32_t page_rows = 0;
    uint32_t pages = 0;
    uint32_t top_k = 0;
    uint8_t  projection = 0; // projection_kind
    uint16_t hv_dim = 0;
    uint32_t projection_seed = 0;
};

// Fine level: the full K/V rows. Coarse level: one mean K and mean V per page.
struct block {
    block_header header;
    std::vector<float> k;        // rows * head_dim
    std::vector<float> v;        // rows * head_dim
    std::vector<float> k_coarse; // pages * head_dim
    std::vector<float> v_coarse; // pages * head_dim
};

bool validate(const block & in, std::string * error = nullptr);

// Encodes real K/V rows into {coarse page summaries, fine rows}. The legacy
// signature uses the plain page-mean coarse level; the config overload selects
// the projection.
bool encode(const std::vector<std::vector<float>> & k, const std::vector<std::vector<float>> & v,
        size_t page_rows, size_t top_k, block & out, std::string * error = nullptr);
bool encode(const std::vector<std::vector<float>> & k, const std::vector<std::vector<float>> & v,
        size_t page_rows, size_t top_k, const config & cfg, block & out,
        std::string * error = nullptr);

// The fine level is exact: rows come back bit-identical.
bool decode_rows(const block & in, std::vector<std::vector<float>> & k_out,
        std::vector<std::vector<float>> & v_out, std::string * error = nullptr);

struct read_accounting {
    uint64_t header_bytes = 0;
    uint64_t coarse_bytes = 0; // coarse K read while scoring
    uint64_t fine_bytes = 0;   // K and V of the refined rows
    uint64_t total_bytes = 0;  // header + coarse + fine
    uint64_t flat_bytes = 0;   // header + every row's K and V
    size_t pages_scored = 0;
    size_t pages_refined = 0;
    size_t rows_refined = 0;
};

struct two_level_result {
    std::vector<float> out;
    std::vector<float> weights;       // softmax over the refined rows only
    std::vector<size_t> refined_rows;  // ascending row indices
    std::vector<size_t> ranked_pages;  // coarse ranking, best first
    read_accounting accounting;
};

// Scores every coarse page summary, takes the deterministic top-k (score
// descending, page index ascending) and computes exact softmax attention over
// the fine rows of those pages only.
bool attention_two_level(const block & in, const std::vector<float> & query, size_t top_k,
        two_level_result & out, std::string * error = nullptr);

// Exact softmax attention over every row - the reference the two-level reader
// is measured against.
std::vector<float> attention_flat(const block & in, const std::vector<float> & query,
        std::vector<float> * weights = nullptr);

// Serialized size of one hierarchical block (header + coarse K/V + fine K/V,
// all f32 - the smallest form the reader accepts).
uint64_t block_bytes(size_t rows, size_t head_dim, size_t page_rows, bool hyperplane, size_t hv_dim);

// Whether the cache rows a page summarizes can hold its hierarchical block.
// rows K rows of row_bytes_k and rows V rows of row_bytes_v are available.
bool page_fits(size_t rows, size_t head_dim, size_t row_bytes_k, size_t row_bytes_v,
        bool hyperplane, size_t hv_dim);

// Bounded owner of second-level rows kept outside the dense KV row space.
// A released slot is reused with a new generation, so a stale handle is
// refused instead of reading another page's row.
class arena {
public:
    struct handle {
        uint32_t owner = 0;
        uint32_t slot = UINT32_MAX;
        uint32_t generation = 0;
    };

    arena(size_t capacity, size_t row_dim);

    // Bounds: a full arena refuses. Lifetime: every reuse bumps the slot's
    // generation, so handles from before a release stop being valid.
    bool allocate(handle & out, std::string * error = nullptr);
    bool release(handle h, std::string * error = nullptr);
    bool valid(handle h) const;

    // nullptr when the handle is out of bounds, released or stale.
    const float * get(handle h) const;
    float * get(handle h);

    size_t capacity() const { return capacity_; }
    size_t row_dim() const { return row_dim_; }
    size_t used() const { return used_; }

private:
    size_t capacity_ = 0;
    size_t row_dim_ = 0;
    size_t used_ = 0;
    uint32_t owner_ = 0;
    std::vector<float> data_;
    std::vector<uint32_t> generations_;
    std::vector<uint8_t> live_;
};

// Moves the coarse level of a validated block into the arenas: one K row and
// one V row per page, each owned by its arena. The block keeps only the fine
// rows and the header; validate() no longer accepts it, validate_detached does.
bool detach_coarse(block & in, arena & coarse_k, arena & coarse_v,
        std::vector<arena::handle> & k_pages, std::vector<arena::handle> & v_pages,
        std::string * error = nullptr);

// Copies the arena-owned coarse level back into the block (the inverse of
// detach_coarse), for serialization or the in-block reader.
bool reattach_coarse(block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        std::string * error = nullptr);

// Header/fine validation plus the arena handles: counts match the header, every
// handle is live, the arena row widths match the coarse widths and the fine
// payload is complete.
bool validate_detached(const block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        std::string * error = nullptr);

// Query-aware two-level read over the arena-owned second level: query_row
// selects a dense first-level K row as the query, the coarse pages are scored
// from the arena, and exact attention runs over the fine rows of the top-k
// pages. Fails closed on a row/width/shape mismatch or a stale handle.
bool attention_two_level_arena(const block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        size_t query_row, size_t top_k, two_level_result & out, std::string * error = nullptr);

// Same read with the computed query supplied by the caller (the graph's q
// tensor after RoPE): the shape must match head_dim exactly.
bool attention_two_level_arena_query(const block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        const std::vector<float> & query, size_t top_k, two_level_result & out,
        std::string * error = nullptr);

} // namespace server_hvkv
