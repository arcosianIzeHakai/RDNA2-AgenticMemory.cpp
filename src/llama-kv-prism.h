#pragma once
// 1121 PrismKV - 3-D stacked-plane (triplet) KV quantization.
//
// KV dimensions are grouped into triplets (z, x, y). z is coarsely
// scalar-quantized to select a 2-D polar codebook for (x, y): per z slice the
// radius is binned against that slice's extent and the angle uniformly. The
// codebook captures the joint (x, y) structure that independent scalar
// quantization misses.
//
// This file lives in src/ because the KV cache consumes it: the block codec
// (encode_block/decode_block), the single-plane form used by one cache row,
// and the row framing that stores a plane block inside one KV row.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_prism {

struct config {
    int z_levels      = 8; // 3 bits
    int radius_levels = 4; // 2 bits
    int angle_levels  = 8; // 3 bits
};

struct codebook {
    std::vector<float> z_center;
    std::vector<float> slice_radius; // per z slice
};

struct encoded {
    codebook             book;
    int                  z_levels      = 0;
    int                  radius_levels = 0;
    int                  angle_levels  = 0;
    std::vector<uint8_t> z;
    std::vector<uint8_t> radius;
    std::vector<uint8_t> angle;
};

bool encode(const std::vector<std::array<float, 3>> & triplets, const config & cfg,
        encoded & out, std::string * error = nullptr);
std::vector<std::array<float, 3>> decode(const encoded & in);

double mse(const std::vector<std::array<float, 3>> & a, const std::vector<std::array<float, 3>> & b);

// Independent per-coordinate uniform scalar quantization at `levels` per
// coordinate - the baseline PrismKV must beat at a comparable bit budget.
double scalar_mse(const std::vector<std::array<float, 3>> & triplets, int levels);

// ---- KV-cache consumer: prism block with a per-block header ----
//
// A prism block packs real K/V rows into one self-describing unit. Each plane
// (K and V) carries its own header with the z slice centers and extents, the
// radius/angle bin counts and the per-block metadata (rows, head_dim, flags);
// the payload holds one (z, radius, angle) index per triplet. head_dim need
// not be a multiple of 3: the last triplet of a row is zero-padded and the
// padding dims are dropped on decode. The attention reference reader consumes
// the block directly - it decodes K/V internally and applies the exact softmax
// weighting, so the caller never materializes dense K/V.

constexpr uint32_t kBlockMagic   = 0x5052534D; // "PRSM"
constexpr uint16_t kBlockVersion = 2;
constexpr uint16_t kBlockHasK    = 1u << 0;
constexpr uint16_t kBlockHasV    = 1u << 1;

struct block_header {
    uint32_t magic        = kBlockMagic;
    uint16_t version      = kBlockVersion;
    uint16_t flags        = 0; // kBlockHasK | kBlockHasV
    uint32_t rows         = 0; // KV rows in the block
    uint32_t head_dim     = 0; // real head width; triplets pad to a multiple of 3
    uint16_t z_levels     = 0;
    uint16_t radius_levels = 0;
    uint16_t angle_levels = 0;
    std::vector<float> z_center;        // per z slice, member mean
    std::vector<float> z_extent;        // per z slice, half the member z range
    std::vector<float> slice_radius;    // per z slice, robust radius upper bound
    std::vector<float> slice_radius_min; // per z slice, robust radius lower bound
};

// Bit allocation for KV-cache blocks at 8 bits per triplet. z is
// scalar-quantized first and already fixes most of the radius, so the (x, y)
// pair is better spent on angle resolution: a measured sweep at 8 bits gave
// 8/2/16 K 0.003459 / V 0.003777 against 8/4/8 K 0.008458 / V 0.009067.
config kv_block_config();

struct plane {
    block_header         header;
    std::vector<uint8_t> z;
    std::vector<uint8_t> radius;
    std::vector<uint8_t> angle;
};

struct prism_block {
    plane k;
    plane v;
};

// ceil(head_dim / 3): triplets stored per row (padding included).
int triplets_per_row(int head_dim);

bool encode_block(const float * k, const float * v, int rows, int head_dim,
        const config & cfg, prism_block & out, std::string * error = nullptr);
bool decode_block(const prism_block & in, std::vector<float> & k_out,
        std::vector<float> & v_out, std::string * error = nullptr);

// Attention reference reader over a prism block. queries are [n_queries,
// head_dim] row-major. When `weights` is given it receives n_queries * rows
// normalized softmax weights (row-major). Refuses malformed headers/payloads.
bool attention_reference(const std::vector<float> & queries, int n_queries,
        const prism_block & block, std::vector<float> & out,
        std::vector<float> * weights = nullptr, std::string * error = nullptr);

// Dense reference attention over the original rows - the comparison target.
std::vector<float> attention_dense(const std::vector<float> & queries, int n_queries,
        const std::vector<float> & k, const std::vector<float> & v, int rows, int head_dim);

// ---- single plane (one K or V side of the cache) ----
bool encode_plane_block(const float * src, int rows, int head_dim, const config & cfg,
        plane & out, std::string * error = nullptr);
bool decode_plane_block(const plane & in, std::vector<float> & out, std::string * error = nullptr);

// ---- KV cache row framing ----
//
// One cache row stores one prism plane block at the start of the row:
//
//   offset  size          field
//   0       4             magic "PRS1"
//   4       2             version = 1
//   6       2             flags (kBlockHasK / kBlockHasV)
//   8       4             rows
//   12      4             head_dim
//   16      2             z_levels
//   18      2             radius_levels
//   20      2             angle_levels
//   22      2             reserved
//   24      4             checksum (FNV-1a over [0,24) and [28,end), never 0)
//   28      8*z           codebook, f16: z_center, z_extent, slice_radius,
//                         slice_radius_min
//   ...     3*tpr*rows    payload: z, radius, angle indices
//
// The checksum makes a false positive on plain row data practically
// impossible, so a row can be recognized and decoded by inspecting it.
size_t row_block_bytes(int head_dim, int z_levels, int rows = 1);
bool store_plane_row(uint8_t * dst, size_t dst_size, const plane & in, std::string * error = nullptr);
bool load_plane_row(const uint8_t * src, size_t src_size, plane & out, std::string * error = nullptr);
bool is_plane_row(const uint8_t * src, size_t src_size);

} // namespace server_prism
