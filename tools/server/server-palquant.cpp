#include "server-palquant.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace server_palquant {

double quantize_error(const float * values, size_t n, int bits) {
    if (values == nullptr || n == 0) throw std::invalid_argument("PalQuant needs values");
    if (bits < 2 || bits > 8) throw std::invalid_argument("PalQuant bits must be 2..8");
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) max_abs = std::max(max_abs, std::fabs(values[i]));
    if (max_abs == 0.0f) return 0.0;
    const float levels = float((1 << (bits - 1)) - 1);
    const float scale = max_abs / levels;
    double error = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float q = std::round(values[i] / scale) * scale;
        const double diff = double(values[i]) - double(q);
        error += diff * diff;
    }
    return error / double(n);
}

block_choice select_block(const float * values, size_t n, const config & cfg) {
    block_choice best;
    if (values == nullptr || n == 0 || cfg.formats.empty()) return best;
    const double reference = quantize_error(values, n, cfg.reference_bits);
    int chosen = -1;
    double chosen_error = 0.0;
    for (const int bits : cfg.formats) {
        if (bits > cfg.reference_bits) continue; // never spend more than the reference
        const double error = quantize_error(values, n, bits);
        if (error <= reference + cfg.tolerance && (chosen < 0 || bits < chosen)) {
            chosen = bits;
            chosen_error = error;
        }
    }
    best.bits = chosen;
    best.error = chosen < 0 ? reference : chosen_error;
    return best;
}

std::vector<uint8_t> pack_codes(const std::vector<int8_t> & codes, int bits) {
    if (bits < 1 || bits > 8) throw std::invalid_argument("PalQuant code width must be 1..8");
    const uint8_t mask = uint8_t((1u << bits) - 1u);
    std::vector<uint8_t> out((codes.size() * size_t(bits) + 7) / 8, 0);
    size_t bit = 0;
    for (const int8_t code : codes) {
        const uint8_t field = uint8_t(code) & mask;
        for (int b = 0; b < bits; ++b) {
            if ((field >> b) & 1u) out[bit / 8] |= uint8_t(1u << (bit % 8));
            ++bit;
        }
    }
    return out;
}

bool unpack_codes(const uint8_t * data, size_t nbytes, size_t count, int bits,
        std::vector<int8_t> & out, std::string * error) {
    if (bits < 1 || bits > 8) {
        if (error) *error = "code width must be 1..8";
        return false;
    }
    if (nbytes < (count * size_t(bits) + 7) / 8 || (count > 0 && data == nullptr)) {
        if (error) *error = "code payload is too short";
        return false;
    }
    out.assign(count, 0);
    const int sign = 1 << (bits - 1);
    const int span = 1 << bits;
    size_t bit = 0;
    for (size_t i = 0; i < count; ++i) {
        int field = 0;
        for (int b = 0; b < bits; ++b) {
            if ((data[bit / 8] >> (bit % 8)) & 1u) field |= 1 << b;
            ++bit;
        }
        out[i] = int8_t(field >= sign ? field - span : field);
    }
    return true;
}

bool dequantize_block(uint8_t format, const packed_block & block, size_t count,
        std::vector<float> & out, std::string * error) {
    std::vector<int8_t> codes;
    if (!unpack_codes(block.bytes.data(), block.bytes.size(), count, int(format), codes, error)) {
        return false;
    }
    out.resize(count);
    for (size_t i = 0; i < count; ++i) out[i] = float(codes[i]) * block.scale;
    return true;
}

bool dequantize_set(const format_set & header, const std::vector<packed_block> & blocks,
        size_t count_per_block, std::vector<float> & out, std::string * error) {
    if (header.formats.size() != blocks.size()) {
        if (error) *error = "block header count does not match the block payload count";
        return false;
    }
    std::vector<float> result;
    result.reserve(header.formats.size() * count_per_block);
    std::vector<float> block_values;
    for (size_t b = 0; b < blocks.size(); ++b) {
        if (!dequantize_block(header.formats[b], blocks[b], count_per_block, block_values, error)) {
            return false;
        }
        result.insert(result.end(), block_values.begin(), block_values.end());
    }
    out = std::move(result);
    return true;
}

bool attention_scores(const std::vector<float> & query,
        const format_set & key_header, const std::vector<packed_block> & key_blocks,
        size_t count_per_block, std::vector<float> & scores, std::string * error) {
    if (query.size() != count_per_block) {
        if (error) *error = "query width does not match the KV block width";
        return false;
    }
    std::vector<float> keys;
    if (!dequantize_set(key_header, key_blocks, count_per_block, keys, error)) {
        return false;
    }
    const size_t n = key_header.formats.size();
    scores.assign(n, 0.0f);
    for (size_t t = 0; t < n; ++t) {
        double dot = 0.0;
        for (size_t i = 0; i < count_per_block; ++i) {
            dot += double(query[i]) * keys[t * count_per_block + i];
        }
        scores[t] = float(dot);
    }
    return true;
}

bool attention_output(const std::vector<float> & query,
        const format_set & key_header, const std::vector<packed_block> & key_blocks,
        const format_set & value_header, const std::vector<packed_block> & value_blocks,
        size_t count_per_block, float & out, std::string * error) {
    std::vector<float> scores;
    if (!attention_scores(query, key_header, key_blocks, count_per_block, scores, error)) {
        return false;
    }
    std::vector<float> values;
    if (!dequantize_set(value_header, value_blocks, 1, values, error)) {
        return false;
    }
    if (values.size() != scores.size()) {
        if (error) *error = "value count does not match the key count";
        return false;
    }
    const float max_score = *std::max_element(scores.begin(), scores.end());
    double sum = 0.0;
    double acc = 0.0;
    for (size_t t = 0; t < scores.size(); ++t) {
        const double w = std::exp(double(scores[t]) - max_score);
        sum += w;
        acc += w * values[t];
    }
    out = float(sum > 0.0 ? acc / sum : 0.0);
    return true;
}

bool write_block(const float * values, size_t n, const config & cfg,
        format_set & header, written_block & out, std::string * error) {
    if (values == nullptr || n == 0) {
        if (error) *error = "write_block needs values";
        return false;
    }
    const block_choice choice = select_block(values, n, cfg);
    if (choice.bits < 0) {
        if (error) *error = "no format qualifies for this block";
        return false;
    }
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) max_abs = std::max(max_abs, std::fabs(values[i]));
    const float levels = float((1 << (choice.bits - 1)) - 1);
    const float scale = max_abs == 0.0f ? 1.0f : max_abs / levels;
    std::vector<int8_t> codes(n);
    for (size_t i = 0; i < n; ++i) {
        const float code = std::round(values[i] / scale);
        codes[i] = int8_t(std::max(-levels, std::min(levels, code)));
    }
    written_block written;
    written.format = uint8_t(choice.bits);
    written.block.scale = scale;
    written.block.bytes = pack_codes(codes, choice.bits);
    header.formats.push_back(written.format);
    out = std::move(written);
    return true;
}

bool block_header::set(size_t index, uint8_t format) {
    if (index >= blocks_per_word || format >= (1u << bits_per_format)) return false;
    const size_t shift = index * bits_per_format;
    const uint32_t field = uint32_t(1u << bits_per_format) - 1u;
    word = (word & ~(field << shift)) | (uint32_t(format) << shift);
    return true;
}

uint8_t block_header::get(size_t index) const {
    if (index >= blocks_per_word) return unset;
    const uint32_t field = uint32_t(1u << bits_per_format) - 1u;
    return uint8_t((word >> (index * bits_per_format)) & field);
}

std::vector<uint32_t> format_set::pack() const {
    std::vector<uint32_t> out(block_header::words_for(formats.size()), 0);
    for (size_t i = 0; i < formats.size(); ++i) {
        block_header header{ out[i / block_header::blocks_per_word] };
        if (!header.set(i % block_header::blocks_per_word, formats[i])) {
            throw std::invalid_argument("PalQuant format does not fit the header field");
        }
        out[i / block_header::blocks_per_word] = header.word;
    }
    return out;
}

bool format_set::unpack(const std::vector<uint32_t> & words, size_t n_blocks,
        format_set & out, std::string * error) {
    if (words.size() != block_header::words_for(n_blocks)) {
        if (error) *error = "header word count does not match the block count";
        return false;
    }
    format_set parsed;
    parsed.words = words;
    parsed.formats.resize(n_blocks, block_header::unset);
    for (size_t i = 0; i < n_blocks; ++i) {
        const block_header header{ words[i / block_header::blocks_per_word] };
        parsed.formats[i] = header.get(i % block_header::blocks_per_word);
    }
    out = std::move(parsed);
    return true;
}

} // namespace server_palquant
