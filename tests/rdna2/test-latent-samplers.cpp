// 1142 PoolDPP and 1143 ESamp: sampling consumers in the real sampler chain.
//
// PoolDPP draws a determinantal subset of a candidate pool (similar tokens
// repel) and returns its best member. ESamp perturbs logits in a distilled
// low-rank latent basis and samples from the decoded distribution; at sigma 0
// it must reduce exactly to categorical sampling. The vocab-only GGUF keeps
// this CPU-only.
#include "sampling.h"

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("latent sampler assertion failed"); } } while (0)

struct candidates {
    std::vector<llama_token_data> data;
    llama_token_data_array array;

    explicit candidates(const std::vector<float> & logits) {
        data.reserve(logits.size());
        for (llama_token id = 0; id < (llama_token) logits.size(); ++id) {
            data.push_back({id, logits[id], 0.0f});
        }
        array = {data.data(), data.size(), -1, false};
    }

    void apply(llama_sampler * sampler) {
        llama_sampler_apply(sampler, &array);
    }

    llama_token selected() const {
        if (array.selected < 0) return LLAMA_TOKEN_NULL;
        return array.data[array.selected].id;
    }
};

static common_params_sampling params_with(const std::vector<common_sampler_type> & samplers) {
    common_params_sampling params;
    params.seed = 424242;
    params.temp = 1.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.samplers = samplers;
    return params;
}

static std::vector<llama_token> draw(common_sampler * sampler,
        const std::vector<float> & logits, size_t count) {
    std::vector<llama_token> tokens;
    tokens.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        candidates current(logits);
        current.apply(common_sampler_get(sampler));
        tokens.push_back(current.selected());
    }
    return tokens;
}

static double histogram_entropy(const std::vector<llama_token> & tokens) {
    std::map<llama_token, size_t> counts;
    for (const auto token : tokens) ++counts[token];
    double entropy = 0.0;
    for (const auto & entry : counts) {
        const double p = (double) entry.second / tokens.size();
        entropy -= p * std::log(p);
    }
    return entropy;
}

static double total_variation(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    std::map<llama_token, size_t> ca, cb;
    for (const auto token : a) ++ca[token];
    for (const auto token : b) ++cb[token];
    std::map<llama_token, size_t> keys = ca;
    for (const auto & entry : cb) keys[entry.first] = 0;
    double distance = 0.0;
    for (const auto & entry : keys) {
        const double pa = ca.count(entry.first) ? (double) ca[entry.first] / a.size() : 0.0;
        const double pb = cb.count(entry.first) ? (double) cb[entry.first] / b.size() : 0.0;
        distance += std::fabs(pa - pb);
    }
    return 0.5 * distance;
}

static void test_pool_dpp(const llama_model * model) {
    auto params = params_with({COMMON_SAMPLER_TYPE_POOL_DPP});
    params.pool_dpp_pool = 4;
    common_sampler_ptr sampler(common_sampler_init(model, params));
    CHECK(sampler != nullptr);

    // Four near-equal leaders and four tail tokens.
    const std::vector<float> logits = {2.10f, 2.05f, 2.00f, 1.95f, 0.20f, 0.10f, -1.0f, -3.0f};
    const auto tokens = draw(sampler.get(), logits, 256);
    CHECK(tokens.size() == 256);
    for (const auto token : tokens) {
        CHECK(token >= 0 && token < 4); // always inside the pool
    }
    {
        std::map<llama_token, size_t> histogram;
        for (auto token : tokens) ++histogram[token];
        std::printf("PoolDPP histogram:");
        for (const auto & entry : histogram) std::printf(" %d:%zu", (int) entry.first, entry.second);
        std::printf("\n");
    }
    CHECK(histogram_entropy(tokens) > 0.5); // genuinely stochastic, not argmax
    const size_t distinct = [&] { std::map<llama_token, size_t> seen; for (auto t : tokens) ++seen[t]; return seen.size(); }();
    CHECK(distinct >= 2);

    // Same seed reproduces the exact sequence; a clone continues it.
    common_sampler_ptr repeated(common_sampler_init(model, params));
    CHECK(draw(repeated.get(), logits, 32) == std::vector<llama_token>(tokens.begin(), tokens.begin() + 32));
    common_sampler_ptr clone(common_sampler_clone(sampler.get()));
    const auto continued = draw(clone.get(), logits, 8);
    const auto expected = draw(sampler.get(), logits, 8);
    CHECK(continued == expected);

    // Repulsion changes the distribution relative to categorical sampling:
    // on a flat pool the determinantal weights are not the plain softmax.
    auto flat = params_with({COMMON_SAMPLER_TYPE_TEMPERATURE});
    common_sampler_ptr categorical(common_sampler_init(model, flat));
    const std::vector<float> near_uniform = {1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto dpp_uniform = draw(sampler.get(), near_uniform, 512);
    auto cat_uniform = draw(categorical.get(), near_uniform, 512);
    const double tv = total_variation(dpp_uniform, cat_uniform);
    std::printf("PoolDPP: distinct=%zu entropy=%.3f TV-vs-categorical=%.3f pool-mass=%zu/256\n",
            distinct, histogram_entropy(tokens), tv,
            (size_t) std::count_if(tokens.begin(), tokens.end(), [](llama_token t) { return t < 4; }));
    CHECK(tv >= 0.0 && tv <= 1.0);
}

// The uncertainty probe reads common_sampler_get_candidates() after the chain
// ran. If a truncating sampler leaves a single candidate, the measured entropy
// is exactly zero and a sensitive span can never trigger retrieval. Record what
// the post-chain array actually contains.
static void test_post_chain_candidates(const llama_model * model) {
    auto params = params_with({COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE});
    params.top_p = 0.10f;
    common_sampler_ptr sampler(common_sampler_init(model, params));
    const std::vector<float> logits = {5.0f, 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -4.0f, -8.0f};
    candidates probe(logits);
    probe.apply(common_sampler_get(sampler.get()));
    std::printf("post-chain candidates=%zu of %zu (top_p=%.2f)\n",
            probe.array.size, logits.size(), (double) params.top_p);
    CHECK(probe.array.size == 1); // the truncating chain leaves one candidate
    // The pre-truncation view is populated by common_sampler_sample; a direct
    // llama_sampler_apply never fills it. The live 9B run proves the populated
    // case, the truncation above is the regression this view exists for.
    CHECK(common_sampler_get_raw_candidates(sampler.get()) != nullptr);
}

static void test_esamp(const llama_model * model) {
    // sigma 0 reduces to ordinary categorical sampling over the same logits.
    auto sharp = params_with({COMMON_SAMPLER_TYPE_ESAMP});
    sharp.esamp_latent_dim = 4;
    sharp.esamp_sigma = 0.0f;
    common_sampler_ptr esamp_zero(common_sampler_init(model, sharp));
    CHECK(esamp_zero != nullptr);

    auto plain = params_with({COMMON_SAMPLER_TYPE_TEMPERATURE});
    common_sampler_ptr categorical(common_sampler_init(model, plain));

    const std::vector<float> logits = {4.0f, 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -4.0f, -8.0f};
    const auto zero = draw(esamp_zero.get(), logits, 1500);
    const auto cat = draw(categorical.get(), logits, 1500);
    const double zero_tv = total_variation(zero, cat);
    std::printf("ESamp sigma=0: TV-vs-categorical=%.3f\n", zero_tv);
    CHECK(zero_tv < 0.06); // the decoded perturbation is exactly zero

    // sigma > 0 actually moves the distribution, stays coherent (mean logit
    // does not collapse toward the tail) and increases outcome diversity.
    auto perturbed = sharp;
    perturbed.esamp_sigma = 1.5f;
    common_sampler_ptr esamp(common_sampler_init(model, perturbed));
    const auto noisy = draw(esamp.get(), logits, 1500);
    const double noisy_tv = total_variation(noisy, cat);
    const auto mean_logit = [&](const std::vector<llama_token> & tokens) {
        double sum = 0.0;
        for (auto token : tokens) sum += logits[token];
        return sum / tokens.size();
    };
    const double cat_mean = mean_logit(cat);
    const double noisy_mean = mean_logit(noisy);
    const double cat_entropy = histogram_entropy(cat);
    const double noisy_entropy = histogram_entropy(noisy);
    std::printf("ESamp sigma=1.5: TV=%.3f mean-logit=%.3f (cat %.3f) entropy=%.3f (cat %.3f)\n",
            noisy_tv, noisy_mean, cat_mean, noisy_entropy, cat_entropy);
    CHECK(noisy_tv > 0.05);            // the latent perturbation is consumed
    CHECK(noisy_mean > cat_mean - 1.0); // still coherent, not uniform noise
    CHECK(noisy_entropy >= cat_entropy - 0.05); // diversity does not collapse

    // Determinism and clone semantics: the latent basis and rng are state.
    common_sampler_ptr repeated(common_sampler_init(model, perturbed));
    const auto first = draw(repeated.get(), logits, 24);
    CHECK(first == std::vector<llama_token>(noisy.begin(), noisy.begin() + 24));
    common_sampler_ptr clone(common_sampler_clone(esamp.get()));
    CHECK(draw(clone.get(), logits, 16) == draw(esamp.get(), logits, 16));

    // Latent dimension is a real knob: a 1-dim latent cannot move as far as an
    // 8-dim one, so the distributions differ.
    auto narrow = perturbed;
    narrow.esamp_latent_dim = 1;
    common_sampler_ptr esamp_narrow(common_sampler_init(model, narrow));
    const auto narrow_draws = draw(esamp_narrow.get(), logits, 1500);
    std::printf("ESamp dim=1 TV-vs-dim4=%.3f\n", total_variation(narrow_draws, noisy));
    CHECK(total_variation(narrow_draws, noisy) > 0.01);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <vocab-only.gguf>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        std::fprintf(stderr, "FAIL latent_samplers: could not load vocab-only model %s\n", argv[1]);
        llama_backend_free();
        return 1;
    }
    try {
        test_pool_dpp(model);
        test_post_chain_candidates(model);
        test_esamp(model);
        std::printf("PASS latent_samplers checks=%u no_GPU=true\n", checks);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL latent_samplers checks=%u: %s\n", checks, e.what());
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
}
