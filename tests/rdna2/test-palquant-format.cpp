// 1117 PalQuant first slice: per-block format selection by measured
// reconstruction error. No model, no GPU.
#include "server-palquant.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// A ggml custom op on the CPU backend that dispatches to the mixed-format
// reference: src[0] = query [count] F32, src[1] = K payload bytes I8,
// src[2] = block header words I32. dst = scores [n_blocks] F32.
struct attention_op_state {
    size_t count = 0;
};

void attention_custom_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * state = static_cast<const attention_op_state *>(userdata);
    const auto * query  = static_cast<const float *>(dst->src[0]->data);
    const auto * keys   = static_cast<const uint8_t *>(dst->src[1]->data);
    const auto * header = static_cast<const int32_t *>(dst->src[2]->data);
    auto * out = static_cast<float *>(dst->data);
    const size_t n_blocks = size_t(dst->ne[0]);
    size_t offset = 0;
    for (size_t t = 0; t < n_blocks; ++t) {
        const int bits = (header[t / 8] >> ((t % 8) * 4)) & 0xF;
        float scale = 0.0f;
        std::memcpy(&scale, keys + offset, sizeof(scale));
        offset += sizeof(scale);
        const size_t code_bytes = (state->count * size_t(bits) + 7) / 8;
        std::vector<int8_t> codes;
        std::string error;
        if (!server_palquant::unpack_codes(keys + offset, code_bytes, state->count, bits, codes, &error)) {
            out[t] = 0.0f;
            offset += code_bytes;
            continue;
        }
        offset += code_bytes;
        double dot = 0.0;
        for (size_t i = 0; i < state->count; ++i) {
            dot += double(query[i]) * double(codes[i]) * double(scale);
        }
        out[t] = float(dot);
    }
}

} // namespace

using namespace server_palquant;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        const size_t n = 32;
        // A constant block is exact at every width: the cheapest format wins.
        std::vector<float> flat(n, 0.5f);
        const auto flat_choice = select_block(flat.data(), n);
        CHECK(flat_choice.bits == 2);
        CHECK(flat_choice.error == 0.0);

        // A zero block is exact too.
        std::vector<float> zeros(n, 0.0f);
        CHECK(select_block(zeros.data(), n).bits == 2);

        // A smooth block: with the literal no-worse rule nothing shrinks, but
        // with an explicit absolute error allowance a cheaper format qualifies.
        std::vector<float> smooth(n);
        for (size_t i = 0; i < n; ++i) smooth[i] = std::sin(0.2f * float(i));
        const double smooth_reference = quantize_error(smooth.data(), n, 8);
        const auto smooth_literal = select_block(smooth.data(), n);
        CHECK(smooth_literal.bits == 8);
        config budgeted;
        budgeted.tolerance = 0.02;
        const auto smooth_budgeted = select_block(smooth.data(), n, budgeted);
        CHECK(smooth_budgeted.bits < 8);
        CHECK(smooth_budgeted.error <= smooth_reference + budgeted.tolerance);

        // A noisy block keeps the reference width (never lower precision).
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
        std::vector<float> noisy(n);
        for (auto & value : noisy) value = noise(rng);
        const auto noisy_choice = select_block(noisy.data(), n);
        CHECK(noisy_choice.bits == 8);
        CHECK(noisy_choice.error == quantize_error(noisy.data(), n, 8));

        // Over many random blocks the chosen error never exceeds the reference.
        // Under the literal rule nothing shrinks (precision is never lowered at
        // a cost); with an explicit allowance easy blocks do shrink.
        config allowed;
        allowed.tolerance = 0.05;
        size_t shrunken_literal = 0;
        size_t shrunken_allowed = 0;
        for (int trial = 0; trial < 64; ++trial) {
            std::vector<float> block(n);
            const float scale = (trial % 4 == 0) ? 0.01f : 1.0f;
            for (auto & value : block) value = noise(rng) * scale;
            const double reference = quantize_error(block.data(), n, 8);
            const auto choice = select_block(block.data(), n);
            CHECK(choice.error <= reference + 1e-12);
            if (choice.bits < 8) ++shrunken_literal;
            const auto budgeted_choice = select_block(block.data(), n, allowed);
            CHECK(budgeted_choice.error <= reference + allowed.tolerance + 1e-12);
            if (budgeted_choice.bits < 8) ++shrunken_allowed;
        }
        std::printf("PalQuant: shrunken blocks literal %zu/64, allowed %zu/64\n",
                shrunken_literal, shrunken_allowed);
        CHECK(shrunken_literal == 0);
        CHECK(shrunken_allowed > 0);

        // A format wider than the reference is never selected.
        config capped;
        capped.formats = { 16 };
        CHECK(select_block(flat.data(), n, capped).bits == -1);

        // Invalid inputs are refused.
        bool threw = false;
        try { (void) quantize_error(flat.data(), n, 1); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { (void) quantize_error(nullptr, n, 8); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        // The KV block header packs mixed per-block formats and round-trips.
        {
            CHECK(block_header::words_for(0) == 0);
            CHECK(block_header::words_for(8) == 1);
            CHECK(block_header::words_for(9) == 2);
            block_header header;
            CHECK(header.set(0, 2));
            CHECK(header.set(7, 8));
            CHECK(header.get(0) == 2 && header.get(7) == 8);
            CHECK(!header.set(8, 2));      // index beyond one word
            CHECK(!header.set(1, 16));     // format does not fit 4 bits
            CHECK(header.get(9) == block_header::unset);

            format_set mixed;
            for (uint32_t i = 0; i < 20; ++i) mixed.formats.push_back(uint8_t((i % 4) == 0 ? 2 : (i % 4 == 1 ? 3 : (i % 4 == 2 ? 4 : 8))));
            const auto words = mixed.pack();
            CHECK(words.size() == 3);
            format_set loaded;
            std::string header_error;
            CHECK(format_set::unpack(words, mixed.formats.size(), loaded, &header_error));
            CHECK(loaded.formats == mixed.formats);
            CHECK(loaded.words == words);

            // A wrong word count is refused and the target is untouched.
            format_set intact = loaded;
            CHECK(!format_set::unpack({ words[0], words[1] }, mixed.formats.size(), intact, &header_error));
            CHECK(!header_error.empty());
            CHECK(intact.formats == loaded.formats);
        }

        // Mixed-format dequantize/read path: bit-packed codes round-trip and
        // each block is read at its own format.
        {
            for (int bits : { 2, 3, 4, 8 }) {
                const int limit = (1 << (bits - 1)) - 1;
                std::vector<int8_t> codes;
                for (int i = 0; i < 9; ++i) codes.push_back(int8_t(((i * 7) % (2 * limit + 1)) - limit));
                const auto packed = pack_codes(codes, bits);
                CHECK(packed.size() == (codes.size() * size_t(bits) + 7) / 8);
                std::vector<int8_t> back;
                std::string code_error;
                CHECK(unpack_codes(packed.data(), packed.size(), codes.size(), bits, back, &code_error));
                CHECK(back == codes);
            }

            // One block per format: value = code * scale exactly.
            format_set header;
            std::vector<packed_block> blocks;
            std::vector<float> reference;
            const std::vector<uint8_t> formats = { 2, 3, 4, 8 };
            const size_t count = 8;
            for (size_t f = 0; f < formats.size(); ++f) {
                const int bits = formats[f];
                const int limit = (1 << (bits - 1)) - 1;
                std::vector<int8_t> codes(count);
                for (size_t i = 0; i < count; ++i) codes[i] = int8_t(int((i * 3) % (2 * limit + 1)) - limit);
                packed_block block;
                block.scale = 0.25f;
                block.bytes = pack_codes(codes, bits);
                header.formats.push_back(uint8_t(bits));
                blocks.push_back(std::move(block));
                for (int8_t code : codes) reference.push_back(float(code) * 0.25f);
            }
            std::vector<float> mixed;
            std::string mixed_error;
            CHECK(dequantize_set(header, blocks, count, mixed, &mixed_error));
            CHECK(mixed == reference);

            // A short payload and a header/payload mismatch are refused.
            packed_block short_block;
            short_block.scale = 1.0f;
            short_block.bytes = { 1 };
            std::vector<float> out;
            std::string read_error;
            CHECK(!dequantize_block(8, short_block, 8, out, &read_error));
            CHECK(!read_error.empty());
            CHECK(!dequantize_set(header, { blocks[0] }, count, out, &read_error));
        }

        // Attention dot-product consumer over mixed formats, against a dense
        // reference computed from the same dequantized values.
        {
            const size_t count = 8;
            format_set k_header, v_header;
            std::vector<packed_block> k_blocks, v_blocks;
            std::mt19937 attn_rng(77);
            std::uniform_real_distribution<float> scale_dist(0.05f, 0.5f);
            const std::vector<uint8_t> formats = { 2, 3, 4, 8 };
            for (size_t t = 0; t < formats.size(); ++t) {
                const int bits = formats[t];
                const int limit = (1 << (bits - 1)) - 1;
                std::vector<int8_t> kcodes(count), vcodes(1);
                for (auto & code : kcodes) code = int8_t(int(attn_rng() % (2 * limit + 1)) - limit);
                vcodes[0] = int8_t(int(attn_rng() % (2 * limit + 1)) - limit);
                packed_block kb, vb;
                kb.scale = scale_dist(attn_rng);
                vb.scale = scale_dist(attn_rng);
                kb.bytes = pack_codes(kcodes, bits);
                vb.bytes = pack_codes(vcodes, bits);
                k_header.formats.push_back(uint8_t(bits));
                v_header.formats.push_back(uint8_t(bits));
                k_blocks.push_back(std::move(kb));
                v_blocks.push_back(std::move(vb));
            }
            std::vector<float> dense_k, dense_v;
            std::string attn_error;
            CHECK(dequantize_set(k_header, k_blocks, count, dense_k, &attn_error));
            CHECK(dequantize_set(v_header, v_blocks, 1, dense_v, &attn_error));

            std::vector<float> query(count);
            for (auto & q : query) q = scale_dist(attn_rng);
            std::vector<float> scores;
            CHECK(attention_scores(query, k_header, k_blocks, count, scores, &attn_error));
            std::vector<float> reference(scores.size(), 0.0f);
            for (size_t t = 0; t < scores.size(); ++t) {
                double dot = 0.0;
                for (size_t i = 0; i < count; ++i) dot += double(query[i]) * dense_k[t * count + i];
                reference[t] = float(dot);
            }
            CHECK(scores == reference);

            float out = 0.0f, reference_out = 0.0f;
            CHECK(attention_output(query, k_header, k_blocks, v_header, v_blocks, count, out, &attn_error));
            double max_score = -1e30, sum = 0.0, acc = 0.0;
            for (float s : reference) max_score = std::max(max_score, double(s));
            for (size_t t = 0; t < reference.size(); ++t) {
                const double w = std::exp(double(reference[t]) - max_score);
                sum += w;
                acc += w * dense_v[t];
            }
            reference_out = float(acc / sum);
            CHECK(std::fabs(out - reference_out) < 1e-6f);

            // A query of the wrong width is refused.
            CHECK(!attention_scores({ 1.0f }, k_header, k_blocks, count, scores, &attn_error));
        }

        // Write path: select -> pack -> header -> dequantize. Every block's
        // reproduced error is within its selection criterion and the header
        // names the chosen formats.
        {
            const size_t count = 16;
            format_set header;
            std::vector<packed_block> payloads;
            std::vector<std::vector<float>> originals;
            std::mt19937 write_rng(123);
            std::uniform_real_distribution<float> value_dist(-1.0f, 1.0f);
            for (int b = 0; b < 24; ++b) {
                std::vector<float> values(count);
                for (auto & value : values) value = value_dist(write_rng) * ((b % 3 == 0) ? 0.02f : 1.0f);
                written_block written;
                std::string write_error;
                CHECK(write_block(values.data(), count, config{}, header, written, &write_error));
                CHECK(header.formats.back() == written.format);
                payloads.push_back(written.block);
                originals.push_back(values);
            }
            std::vector<float> reproduced;
            std::string write_error;
            CHECK(dequantize_set(header, payloads, count, reproduced, &write_error));
            for (size_t b = 0; b < payloads.size(); ++b) {
                double mse = 0.0;
                for (size_t i = 0; i < count; ++i) {
                    const double diff = double(reproduced[b * count + i]) - originals[b][i];
                    mse += diff * diff;
                }
                mse /= double(count);
                const double criterion = quantize_error(originals[b].data(), count, 8);
                CHECK(mse <= criterion + 1e-6);
                CHECK(std::fabs(mse - quantize_error(originals[b].data(), count, header.formats[b])) < 1e-6);
            }

            // A block with no qualifying format is refused and appends nothing.
            config narrow;
            narrow.formats = { 16 };
            format_set untouched;
            written_block refused;
            std::string refusal;
            const std::vector<float> values(count, 0.5f);
            CHECK(!write_block(values.data(), count, narrow, untouched, refused, &refusal));
            CHECK(!refusal.empty());
            CHECK(untouched.formats.empty());
        }

        // The CPU-backend custom op consumes the header layout through a real
        // ggml graph and matches the dense attention reference.
        {
            const size_t count = 8;
            format_set header;
            std::vector<packed_block> blocks;
            std::vector<float> dense_k;
            std::mt19937 op_rng(9);
            std::uniform_real_distribution<float> op_dist(-1.0f, 1.0f);
            for (uint8_t bits : { 2, 4, 8 }) {
                std::vector<int8_t> codes(count);
                for (auto & code : codes) code = int8_t(int(op_rng() % ((1 << bits) - 1)) - ((1 << (bits - 1)) - 1));
                packed_block block;
                block.scale = 0.25f;
                block.bytes = pack_codes(codes, bits);
                header.formats.push_back(bits);
                blocks.push_back(std::move(block));
            }
            std::string op_error;
            CHECK(dequantize_set(header, blocks, count, dense_k, &op_error));
            std::vector<float> query(count);
            for (auto & q : query) q = op_dist(op_rng);
            std::vector<float> reference(header.formats.size(), 0.0f);
            for (size_t t = 0; t < header.formats.size(); ++t) {
                double dot = 0.0;
                for (size_t i = 0; i < count; ++i) dot += double(query[i]) * dense_k[t * count + i];
                reference[t] = float(dot);
            }

            // Serialize the mixed blocks as [scale][codes] payload bytes.
            std::vector<uint8_t> payload;
            for (const auto & block : blocks) {
                const uint8_t * scale = reinterpret_cast<const uint8_t *>(&block.scale);
                payload.insert(payload.end(), scale, scale + sizeof(float));
                payload.insert(payload.end(), block.bytes.begin(), block.bytes.end());
            }
            const auto header_words = header.pack();

            ggml_init_params init_params{ 4 * 1024 * 1024, nullptr, /*no_alloc*/ true };
            ggml_context * graph_ctx = ggml_init(init_params);
            CHECK(graph_ctx != nullptr);
            ggml_tensor * q_t  = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, count);
            ggml_tensor * k_t  = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I8, payload.size());
            ggml_tensor * h_t  = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, header_words.size());
            attention_op_state state{ count };
            ggml_tensor * args[3] = { q_t, k_t, h_t };
            ggml_tensor * scores_t = ggml_custom_4d(graph_ctx, GGML_TYPE_F32, header.formats.size(), 1, 1, 1,
                    args, 3, attention_custom_op, 1, &state);
            CHECK(scores_t != nullptr);
            ggml_cgraph * graph = ggml_new_graph(graph_ctx);
            ggml_build_forward_expand(graph, scores_t);
            ggml_backend_t backend = ggml_backend_cpu_init();
            CHECK(backend != nullptr);
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(graph_ctx, backend);
            CHECK(buffer != nullptr);
            ggml_backend_tensor_set(q_t, query.data(), 0, query.size() * sizeof(float));
            ggml_backend_tensor_set(k_t, payload.data(), 0, payload.size());
            ggml_backend_tensor_set(h_t, header_words.data(), 0, header_words.size() * sizeof(int32_t));
            CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            std::vector<float> scores(header.formats.size(), 0.0f);
            ggml_backend_tensor_get(scores_t, scores.data(), 0, scores.size() * sizeof(float));
            for (size_t t = 0; t < scores.size(); ++t) {
                CHECK(std::fabs(scores[t] - reference[t]) < 1e-5f);
            }
            ggml_backend_buffer_free(buffer);
            ggml_backend_free(backend);
            ggml_free(graph_ctx);
        }

        std::printf("PASS palquant_format checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL palquant_format checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
