#pragma once
// 1120 BitDecoding - bit-plane KV block codec.
//
// Related source: src/llama-kv-codecs.{h,cpp} already defines the 1120
// foundation codec (f16 bit patterns transposed into 16 bit planes, MSB-first,
// plane-major, so a reader can decode a prefix and stop). This is the KV-block
// consumer: a self-describing versioned block header for K/V rows, sign +
// magnitude plane packing, progressive decode, a reference attention reader
// over partially decoded rows, and a compute estimator counting the bytes
// actually read per plane count. The plane decoder and the f16 conversions
// dispatch at runtime on the CPU features actually present (SIMD kernels when
// available, a scalar reference otherwise).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_bitdecoding {

constexpr uint32_t kBlockMagic = 0x4443424B; // "KBCD"
constexpr uint16_t kBlockVersion = 1;
constexpr int kMaxPlanes = 16; // f16: 1 sign plane + 15 magnitude planes
constexpr uint64_t kSerializedHeaderBytes = 32;
constexpr uint16_t kBlockHasK = 1u << 0;
constexpr uint16_t kBlockHasV = 1u << 1;

// Self-describing block header: magic, version, plane counts and dimensions.
struct block_header {
    uint32_t magic = kBlockMagic;
    uint16_t version = kBlockVersion;
    uint16_t flags = kBlockHasK | kBlockHasV;
    uint32_t rows = 0;
    uint32_t head_dim = 0;
    uint16_t k_planes = 0; // stored planes
    uint16_t v_planes = 0;
};

// A K/V block. Planes are packed plane-major: plane 0 is the sign plane (f16
// bit 15), planes 1..15 are the magnitude bits MSB-first (bits 14..0), each
// plane holding rows*head_dim bits, MSB-first inside every byte.
struct block {
    block_header header;
    std::vector<uint8_t> k_planes;
    std::vector<uint8_t> v_planes;
};

// Nearest-even f16 bit pattern of a finite float, and back. The hardware-aware
// path uses the CPU's F16C conversion when it is present; the scalar reference
// is used otherwise and gives the same bit patterns.
uint16_t f32_to_f16_bits(float value);
float f16_bits_to_f32(uint16_t bits);

// Name of the kernel the runtime selected: "scalar" or "avx2". Hardware-aware
// is a runtime property, not a build flag.
std::string kernel_name();

// Validates the header and payload sizes. Refuses bad magic/version, missing
// K/V, zero dimensions and truncated or over-long plane payloads.
bool validate(const block & in, std::string * error = nullptr);

// Encodes real K/V rows into a block storing `planes` planes (1..16).
bool encode(const std::vector<float> & k, const std::vector<float> & v, int rows, int head_dim,
        int planes, block & out, std::string * error = nullptr);

// Progressive decode: reads only the first `planes` planes (clamped to what was
// stored); every plane not read decodes as 0. A plane count of 16 recovers the
// fp16 round-trip of the input exactly.
bool decode(const block & in, int planes, std::vector<float> & k_out, std::vector<float> & v_out,
        std::string * error = nullptr);

// Bytes read versus planes used: the header plus the packed bits of the decoded
// planes for K and V, against the full stored block.
struct compute_estimate {
    uint64_t header_bytes = 0;
    uint64_t k_bytes = 0;
    uint64_t v_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t full_bytes = 0;
    double fraction = 0.0; // total / full
};

bool estimate(const block & in, int planes, compute_estimate & out, std::string * error = nullptr);

// Exact softmax attention over already (partially) decoded rows.
bool attention(const std::vector<float> & k_rows, const std::vector<float> & v_rows,
        int rows, int head_dim, const std::vector<float> & query, std::vector<float> & out,
        std::vector<float> * weights = nullptr, std::string * error = nullptr);

// Convenience: decode `planes` planes from the block and attend over them.
bool attention_block(const block & in, int planes, const std::vector<float> & query,
        std::vector<float> & out, std::vector<float> * weights = nullptr,
        std::string * error = nullptr);

// In-place row layout for the KV-cache row codec: a compact self-describing
// header followed by plane-major payload for one vector. A row is only read as
// a block when its header matches the expected width and plane count, so an
// untouched dense row is never misread.
constexpr uint32_t kRowMagic = 0x3150424B; // "KBP1"
constexpr uint16_t kRowVersion = 1;
constexpr uint64_t kRowHeaderBytes = 8;

// Bytes one row needs at `planes` planes for `n` values (0 when invalid).
size_t row_bytes(size_t n, int planes);

// True when the row holds a valid block header for this width and plane count.
bool is_row(const uint8_t * row, size_t row_size, size_t n, int planes);

// Encodes `values` (f16 bit patterns) into the row. The row must hold at least
// row_bytes(n, planes) bytes.
bool encode_row(uint8_t * row, size_t row_size, const uint16_t * values, size_t n, int planes,
        std::string * error = nullptr);

// Decodes a row written by encode_row back into f16 bit patterns.
bool decode_row(const uint8_t * row, size_t row_size, uint16_t * values, size_t n,
        std::string * error = nullptr);

} // namespace server_bitdecoding
