#include "models.h"
#include <cstring>
// Experimental opt-in centering of standard quantized Qwen2 key caches.
// This is after native RoPE and before build_attn()'s cache Hadamard transform,
// so body, current keys and exact tails all receive the same constant shift.
// Values and all original model tensors remain unchanged.
#include "../llama-kv-cache.h"
#include "ggml-backend.h"
#include <cerrno>
#include <cstdlib>
#include <stdexcept>

namespace {
static uint32_t codex_qwen2_center_prefix() {
    const char * value = std::getenv("LLAMA_QWEN2_K_CENTER_PREFIX");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
        return 0;
    }
    char * end = nullptr;
    errno = 0;
    const unsigned long result = std::strtoul(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || result == 0 || result > 1048576) {
        throw std::runtime_error("LLAMA_QWEN2_K_CENTER_PREFIX must be0(disabled) or an integer1..1048576");
    }
    return uint32_t(result);
}

static bool codex_qwen2_standard_quant_key(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0S: case GGML_TYPE_Q2_1:
        case GGML_TYPE_Q3_0: case GGML_TYPE_Q3_1:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0: case GGML_TYPE_Q6_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

class codex_qwen2_key_center_input final : public llm_graph_input_i {
public:
    ggml_tensor * tensor;
    std::vector<float> center;

    codex_qwen2_key_center_input(ggml_context * ctx, ggml_tensor * bias,
            int64_t head_dim, int64_t kv_heads, const llama_rope_params & rope,
            uint32_t prefix, bool metadata_only) {
        if (head_dim != 128 || kv_heads != 4 || bias == nullptr ||
                bias->type != GGML_TYPE_F32 || ggml_nelements(bias) != head_dim * kv_heads ||
                rope.type != LLAMA_ROPE_TYPE_NEOX || rope.n_rot != head_dim ||
                rope.n_offs != 0 || rope.factors != nullptr || rope.ext_factor != 0.0f ||
                !std::isfinite(rope.freq_base) || rope.freq_base <= 1.0f ||
                !std::isfinite(rope.freq_scale) || rope.freq_scale <= 0.0f ||
                rope.attn_factor != 1.0f) {
            throw std::runtime_error("Qwen2 analytic key centering requires standardD128/GQA4 F32 K bias and unextended NEOX RoPE");
        }
        std::vector<float> source(size_t(head_dim * kv_heads), 0.0f);
        if (!metadata_only) {
            ggml_backend_tensor_get(bias, source.data(), 0, source.size() * sizeof(float));
        }
        center.resize(source.size());
        const int64_t half = head_dim / 2;
        for (int64_t head = 0; head < kv_heads; ++head) {
            const int64_t offset = head * head_dim;
            for (int64_t d = 0; d < half; ++d) {
                const double theta = std::pow(double(rope.freq_base), -2.0 * d / head_dim) * rope.freq_scale;
                const double amplitude = prefix == 1 ? 1.0 :
                    std::sin(double(prefix) * theta / 2.0) / (double(prefix) * std::sin(theta / 2.0));
                const double phase = double(prefix - 1) * theta / 2.0;
                const double c = amplitude * std::cos(phase);
                const double s = amplitude * std::sin(phase);
                const double a = source[size_t(offset + d)];
                const double b = source[size_t(offset + d + half)];
                center[size_t(offset + d)] = float(a * c - b * s);
                center[size_t(offset + d + half)] = float(a * s + b * c);
            }
        }
        tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, kv_heads, 1);
        ggml_set_input(tensor);
    }

    void set_input(const llama_ubatch *) override {
        ggml_backend_tensor_set(tensor, center.data(), 0, center.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params &) override {
        // Fixed model, RoPE settings and environment for this context's life.
        return true;
    }
};
} // namespace


void llama_model_qwen2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_5B : LLM_TYPE_1B; break;
        case 28: type = hparams.n_embd == 1536 ? LLM_TYPE_1_5B : LLM_TYPE_7B; break;
        case 32: type = LLM_TYPE_7B; break;
        case 36: type = LLM_TYPE_3B; break;
        case 40: type = hparams.n_head() == 20 ? LLM_TYPE_4B : LLM_TYPE_13B; break;
        case 48: type = LLM_TYPE_14B; break;
        case 64: type = LLM_TYPE_32B; break;
        case 80: type = LLM_TYPE_70B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    output_b    = create_tensor(tn(LLM_TENSOR_OUTPUT,      "bias"),   {n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_qwen2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();
    const uint32_t key_center_prefix = codex_qwen2_center_prefix();
    const bool key_center_enabled = key_center_prefix > 0 &&
        codex_qwen2_standard_quant_key(inp_attn->mctx->type_k());
    if (key_center_enabled) {
        const char * context_shift = std::getenv("LLAMA_ARG_CONTEXT_SHIFT");
        if (context_shift == nullptr || std::strcmp(context_shift, "0") != 0) {
            throw std::runtime_error("Qwen2 key centering requires LLAMA_ARG_CONTEXT_SHIFT=0 (--no-context-shift)");
        }
        LLAMA_LOG_INFO("Qwen2 K centering enabled: analytic-prefix=%u layers=%lld; original weights unchanged; requires --no-context-shift\n",
            key_center_prefix, (long long) n_layer);
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        // Layer input (= output of the previous layer), read by the
        // embeddings-layer-input extraction path (1153 prefill capture).
        res->t_layer_inp[il] = inpL;
        ggml_tensor * inpSA = inpL;
        ggml_tensor * ffn_inp = nullptr;

        if (!knapspec_skip_attn(il)) {
            // norm
            cur = build_norm(inpL,
                    model.layers[il].attn_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            // self-attention
            {
                // compute Q and K and RoPE them
                auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                        n_embd_head, n_head, n_head_kv, il);

                Qcur = build_rope(Qcur, inp_pos, il);
                Kcur = build_rope(Kcur, inp_pos, il);

                if (key_center_enabled) {
                    auto input = std::make_unique<codex_qwen2_key_center_input>(
                        ctx0, model.layers[il].wk_b, n_embd_head, n_head_kv,
                        model.get_rope_params(cparams, il), key_center_prefix, model.no_alloc());
                    ggml_tensor * center = input->tensor;
                    ggml_format_name(center, "qwen2_key_center-%d", il);
                    res->add_input(std::move(input));
                    Kcur = ggml_sub(ctx0, Kcur, center);
                    cb(Kcur, "Kcur_centered", il);
                }

                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                cur = build_attn(inp_attn,
                        model.layers[il].wo, model.layers[il].wo_b,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
            }
            if (il == n_layer - 1 && inp_out_ids) {
                cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }
            ffn_inp = ggml_add(ctx0, cur, inpSA);
        } else {
            ffn_inp = inpL;
            if (il == n_layer - 1 && inp_out_ids) {
                ffn_inp = ggml_get_rows(ctx0, ffn_inp, inp_out_ids);
            }
        }
        cb(ffn_inp, "ffn_inp", il);

        if (!knapspec_skip_mlp(il)) {
            // feed-forward network
            cur = build_norm(ffn_inp,
                    model.layers[il].ffn_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);

            cur = ggml_add(ctx0, cur, ffn_inp);
        } else {
            cur = ffn_inp;
        }

        // Activation steering (CAA-style): the steering vector is added to the
        // residual stream at the selected layer. It is a no-op unless a
        // steering vector was installed for this layer.
        cur = build_steering(cur, il);
        cb(cur, "l_out_steered", il);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (model.output_b != nullptr) {
        cur = ggml_add(ctx0, cur, model.output_b);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
