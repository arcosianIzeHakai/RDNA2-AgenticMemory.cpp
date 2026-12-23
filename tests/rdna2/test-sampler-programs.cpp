// 1131 - sampler programs: phase-aware sampler profiles.
//
// Proves that a program switches the sampler chain by phase: the
// tool-arguments phase samples with a lowered temperature, and a repeated
// suffix (or an explicit switch) activates the DRY phase, which actually
// penalizes the repeated tokens. The vocab-only GGUF keeps this CPU-only.
#include "sampling.h"

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("sampler program assertion failed"); } } while (0)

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

    double max_probability() const {
        double best = 0.0;
        for (size_t i = 0; i < array.size; ++i) {
            best = std::max(best, (double) array.data[i].p);
        }
        return best;
    }

    double entropy() const {
        double h = 0.0;
        for (size_t i = 0; i < array.size; ++i) {
            const double p = array.data[i].p;
            if (p > 0.0) h -= p * std::log(p);
        }
        return h;
    }

    float logit_of(llama_token id) const {
        for (size_t i = 0; i < array.size; ++i) {
            if (array.data[i].id == id) return array.data[i].logit;
        }
        return 0.0f;
    }

    double probability_of(llama_token id) const {
        for (size_t i = 0; i < array.size; ++i) {
            if (array.data[i].id == id) return array.data[i].p;
        }
        return 0.0;
    }
};

static common_params_sampling base_params() {
    common_params_sampling params;
    params.seed = 1234;
    params.temp = 1.0f;
    params.top_k = 40;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.dry_multiplier = 0.0f; // inert until the repetition phase raises it
    params.dry_base = 1.75f;
    params.dry_allowed_length = 8;
    params.dry_penalty_last_n = 256;
    params.samplers = {
        COMMON_SAMPLER_TYPE_DRY,
        COMMON_SAMPLER_TYPE_TOP_K,
        COMMON_SAMPLER_TYPE_TEMPERATURE,
    };
    return params;
}

static void test_tool_phase_lowers_temperature(const llama_model * model) {
    auto params = base_params();
    common_sampler_ptr smpl(common_sampler_init(model, params));
    CHECK(smpl != nullptr);

    std::map<common_sampler_phase, common_sampler_phase_overrides> program;
    common_sampler_phase_overrides tool;
    tool.temperature = 0.05f;
    program[COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS] = tool;
    common_sampler_set_phase_program(smpl.get(), program, false);

    const std::vector<float> logits = {2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    candidates base(logits);
    base.apply(common_sampler_get(smpl.get()));
    const double base_entropy = base.entropy();

    CHECK(common_sampler_get_phase(smpl.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    common_sampler_set_phase(smpl.get(), COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    CHECK(common_sampler_get_phase(smpl.get()) == COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    candidates tool_args(logits);
    tool_args.apply(common_sampler_get(smpl.get()));
    // A lower temperature sharpens the same logits: higher max probability,
    // lower entropy, and the argmax does not move.
    CHECK(tool_args.max_probability() > base.max_probability());
    CHECK(tool_args.entropy() < base_entropy);
    CHECK(tool_args.array.selected >= 0 && tool_args.array.data[tool_args.array.selected].id == 0);

    // Back to the default phase restores the configured temperature.
    common_sampler_set_phase(smpl.get(), COMMON_SAMPLER_PHASE_DEFAULT);
    candidates restored(logits);
    restored.apply(common_sampler_get(smpl.get()));
    CHECK(std::fabs(restored.entropy() - base_entropy) < 1e-6);
}

static void test_repetition_trigger_activates_dry(const llama_model * model) {
    auto params = base_params();
    common_sampler_ptr smpl(common_sampler_init(model, params));
    CHECK(smpl != nullptr);

    std::map<common_sampler_phase, common_sampler_phase_overrides> program;
    common_sampler_phase_overrides repetition;
    repetition.dry_multiplier = 4.0f;
    repetition.dry_allowed_length = 2;
    program[COMMON_SAMPLER_PHASE_REPETITION] = repetition;
    common_sampler_set_phase_program(smpl.get(), program, true);

    // Feed a suffix repeated three times; the program switches itself.
    const std::vector<llama_token> loop = {11, 12, 13, 14, 11, 12, 13, 14, 11, 12, 13, 14};
    for (const llama_token token : loop) {
        common_sampler_accept(smpl.get(), token, true);
    }
    CHECK(common_sampler_get_phase(smpl.get()) == COMMON_SAMPLER_PHASE_REPETITION);

    // DRY is now live: the token that would repeat the loop is penalized
    // against a control sampler that has no program.
    common_sampler_ptr control(common_sampler_init(model, params));
    const std::vector<float> logits = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                      0.0f, 0.0f, 0.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
    candidates programmed(logits);
    programmed.apply(common_sampler_get(smpl.get()));
    candidates plain(logits);
    plain.apply(common_sampler_get(control.get()));
    const double programmed_mass = programmed.probability_of(11) + programmed.probability_of(12) +
            programmed.probability_of(13) + programmed.probability_of(14);
    const double plain_mass = plain.probability_of(11) + plain.probability_of(12) +
            plain.probability_of(13) + plain.probability_of(14);
    std::printf("repetition phase: repeated-token mass %.6f vs control %.6f\n", programmed_mass, plain_mass);
    CHECK(programmed_mass < plain_mass);

    // An explicit switch works without the auto trigger.
    common_sampler_set_phase(control.get(), COMMON_SAMPLER_PHASE_REPETITION);
    CHECK(common_sampler_get_phase(control.get()) == COMMON_SAMPLER_PHASE_DEFAULT); // no program: inert
}

static void test_no_program_is_unchanged(const llama_model * model) {
    auto params = base_params();
    common_sampler_ptr smpl(common_sampler_init(model, params));
    CHECK(smpl != nullptr);
    CHECK(common_sampler_get_phase(smpl.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    const std::vector<float> logits = {1.0f, 1.0f, 1.0f, 1.0f};
    candidates before(logits);
    before.apply(common_sampler_get(smpl.get()));
    common_sampler_set_phase(smpl.get(), COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    CHECK(common_sampler_get_phase(smpl.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    candidates after(logits);
    after.apply(common_sampler_get(smpl.get()));
    CHECK(std::fabs(before.entropy() - after.entropy()) < 1e-6);
}

static void test_clone_keeps_phase(const llama_model * model) {
    auto params = base_params();
    common_sampler_ptr smpl(common_sampler_init(model, params));
    std::map<common_sampler_phase, common_sampler_phase_overrides> program;
    common_sampler_phase_overrides tool;
    tool.temperature = 0.1f;
    program[COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS] = tool;
    common_sampler_set_phase_program(smpl.get(), program, true);
    common_sampler_set_phase(smpl.get(), COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    common_sampler_ptr clone(common_sampler_clone(smpl.get()));
    CHECK(clone != nullptr);
    CHECK(common_sampler_get_phase(clone.get()) == COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
}

static void test_live_phase_follows_grammar_and_generated_tokens(const llama_model * model) {
    auto params = base_params();
    params.grammar = common_grammar(COMMON_GRAMMAR_TYPE_TOOL_CALLS, "root ::= <[11]> <[12]>");
    params.grammar_lazy = true;
    params.grammar_triggers = {{COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", 11}};
    params.reasoning_budget_start = {20};
    params.reasoning_budget_end = {llama_tokens{21}};
    params.reasoning_budget_tracking = true;
    common_sampler_ptr sampler(common_sampler_init(model, params));
    CHECK(sampler != nullptr);
    std::map<common_sampler_phase, common_sampler_phase_overrides> program;
    program[COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS].temperature = 0.2f;
    program[COMMON_SAMPLER_PHASE_REPETITION].dry_multiplier = 0.8f;
    common_sampler_set_phase_program(sampler.get(), program, true, true);
    CHECK(common_sampler_get_phase(sampler.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (llama_token token : {12, 13, 14, 15}) common_sampler_accept(sampler.get(), token, false);
    }
    CHECK(common_sampler_get_phase(sampler.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    common_sampler_accept(sampler.get(), 20, true);
    common_sampler_accept(sampler.get(), 11, true); // inside reasoning, not a tool grammar trigger
    CHECK(common_sampler_get_phase(sampler.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    common_sampler_accept(sampler.get(), 21, true);
    CHECK(common_sampler_get_phase(sampler.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
    common_sampler_accept(sampler.get(), 11, true);
    CHECK(common_sampler_get_phase(sampler.get()) == COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    common_sampler_ptr clone(common_sampler_clone(sampler.get()));
    CHECK(clone && common_sampler_get_phase(clone.get()) == COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    // Resetting the sampler chain preserves the accepted grammar frontier.
    common_sampler_reset(sampler.get());
    CHECK(common_sampler_get_phase(sampler.get()) == COMMON_SAMPLER_PHASE_TOOL_ARGUMENTS);
    auto repeat_params = base_params();
    common_sampler_ptr repeated(common_sampler_init(model, repeat_params));
    common_sampler_set_phase_program(repeated.get(), program, true, true);
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (llama_token token : {12, 13, 14, 15}) common_sampler_accept(repeated.get(), token, true);
    }
    CHECK(common_sampler_get_phase(repeated.get()) == COMMON_SAMPLER_PHASE_REPETITION);
    common_sampler_reset(repeated.get());
    CHECK(common_sampler_get_phase(repeated.get()) == COMMON_SAMPLER_PHASE_DEFAULT);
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
        std::fprintf(stderr, "FAIL sampler_programs: could not load vocab-only model %s\n", argv[1]);
        llama_backend_free();
        return 1;
    }
    try {
        test_tool_phase_lowers_temperature(model);
        test_repetition_trigger_activates_dry(model);
        test_no_program_is_unchanged(model);
        test_clone_keeps_phase(model);
        test_live_phase_follows_grammar_and_generated_tokens(model);
        std::printf("PASS sampler_programs checks=%u no_GPU=true\n", checks);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL sampler_programs checks=%u: %s\n", checks, e.what());
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
}
