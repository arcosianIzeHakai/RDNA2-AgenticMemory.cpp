// 120 - default-path tok/s audit enforcement.
//
// With every feature environment variable unset, the default runtime
// configuration must engage NONE of the tok/s-cost features:
//   * KV row codecs: LLAMA_KV_PALETTE / PRISM / MERGE / HVKV / H1B / BIT
//   * BeaconKV eviction + attention capture (LLAMA_BEACON_EVICT)
//   * the lm_head grammar slice (LLAMA_LM_HEAD_SLICE)
//   * H1B-KV (part of the KV row codecs, checked on its own as well)
//   * the SSD tier of the prompt cache (LLAMA_PROMPT_CACHE_TIER_DIR)
//
// The runtime reports engagement through its log receipt and the codec
// accessors are not part of the exported ABI, so the test captures the
// context-creation log, checks that no feature announces itself as enabled
// (the KV codec receipt is only printed when a codec is requested, so its
// absence is the all-off state), and reads the two server-side switches
// through their own parsers. It fails loudly when any default flips on.
// CPU only, no GPU use.
#include "llama.h"

#include "server-beacon-kv.h"
#include "server-slot-sched.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", reason);
        std::exit(1);
    }
}

void clear_env(const char * name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// Every switch that can make the default path pay for a feature.
const char * const feature_env[] = {
    "LLAMA_KV_PALETTE", "LLAMA_KV_PRISM", "LLAMA_KV_MERGE", "LLAMA_KV_HVKV",
    "LLAMA_KV_H1B", "LLAMA_KV_BIT",
    "LLAMA_BEACON_EVICT", "LLAMA_BEACON_EVICT_LAYER",
    "LLAMA_LM_HEAD_SLICE",
    "LLAMA_PROMPT_CACHE_TIER_DIR", "LLAMA_PROMPT_CACHE_TIER_MIB",
    "LLAMA_PROMPT_CACHE_FIFO",
};

std::string captured_log;

void capture_log(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    (void) level;
    if (text != nullptr) {
        captured_log += text;
    }
}

bool log_contains(const char * needle) {
    return captured_log.find(needle) != std::string::npos;
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "usage: test-default-path-audit <model.gguf>");

    // Host-local fixture model outside the repo: absence is an explicit skip
    // (CTest SKIP_RETURN_CODE 77), matching test-prompt-ram-budget-live.
    // Registration used to depend on a configure-time EXISTS check, which
    // silently dropped this test when the file was removed after configure.
    std::error_code ec;
    if (!std::filesystem::exists(argv[1], ec)) {
        std::printf("SKIP live model fixture missing: %s\n", argv[1]);
        return 77;
    }

    for (const char * name : feature_env) {
        clear_env(name);
    }

    llama_backend_init();

    // Capture the engagement lines the runtime prints while the context is
    // created, so the receipt is checked from the actual log as well.
    captured_log.clear();
    llama_log_set(capture_log, nullptr);

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    require(model != nullptr, "failed to load the model");

    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx      = 256;
    ctx_params.n_batch    = 8;
    ctx_params.n_ubatch   = 8;
    ctx_params.n_threads  = 2;
    ctx_params.n_threads_batch = 2;
    ctx_params.offload_kqv = false;
    ctx_params.op_offload  = false;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    require(ctx != nullptr, "failed to create the context");

    // one token so the cache is live
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens = 1;
    batch.token[0] = 1;
    batch.pos[0] = 0;
    batch.logits[0] = 1;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    require(llama_decode(ctx, batch) == 0, "decode failed");
    llama_batch_free(batch);

    // ---- KV row codecs (H1B among them) ----
    // Engagement is reported by the codec receipt lines; a codec that is not
    // requested prints nothing, and the combined receipt is only printed when
    // at least one is requested.
    const bool palette = log_contains("KV palette storage enabled");
    const bool prism   = log_contains("PrismKV row storage enabled");
    const bool merge   = log_contains("KV merge enabled");
    const bool hvkv    = log_contains("HVKV two-level reader enabled");
    const bool h1b     = log_contains("H1B hybrid rows enabled");
    const bool bit     = log_contains("BitDecoding row storage enabled");

    // ---- lm_head grammar slice ----
    const bool lm_head_slice = log_contains("lm_head grammar slice enabled");

    // ---- BeaconKV eviction / capture ----
    server_beacon::config beacon_cfg;
    const bool beacon_evict = server_beacon::config_from_env(std::getenv("LLAMA_BEACON_EVICT"), 256, beacon_cfg);
    // The capture hook is only armed by the live consumer when eviction is on.
    const bool beacon_capture = beacon_evict;

    // ---- SSD tier of the prompt cache ----
    server_prompt_cache prompt_cache(-1, 0);
    const bool prompt_ssd_tier = prompt_cache.tier_enabled;

    std::fprintf(stderr,
            "receipt: palette=%s prism=%s merge=%s hvkv=%s h1b=%s bit=%s "
            "beacon_evict=%s beacon_capture=%s lm_head_slice=%s prompt_ssd_tier=%s\n",
            palette ? "engaged" : "idle",
            prism   ? "engaged" : "idle",
            merge   ? "engaged" : "idle",
            hvkv    ? "engaged" : "idle",
            h1b     ? "engaged" : "idle",
            bit     ? "engaged" : "idle",
            beacon_evict   ? "engaged" : "idle",
            beacon_capture ? "engaged" : "idle",
            lm_head_slice  ? "engaged" : "idle",
            prompt_ssd_tier ? "engaged" : "idle");

    require(!palette, "KV palette engaged by default");
    require(!prism,   "PrismKV engaged by default");
    require(!merge,   "KV merge engaged by default");
    require(!hvkv,    "HVKV engaged by default");
    require(!h1b,     "H1B-KV engaged by default");
    require(!bit,     "BitDecoding engaged by default");
    require(!beacon_evict,   "BeaconKV eviction requested by default");
    require(!beacon_capture, "BeaconKV attention capture armed by default");
    require(!lm_head_slice,  "lm_head grammar slice enabled by default");
    require(!prompt_ssd_tier, "SSD prompt-cache tier enabled by default");

    // The combined receipt must not appear at all on the default path.
    require(!log_contains("KV row codecs on body"), "KV codec receipt printed on the default path");

    std::fprintf(stderr, "PASS default_path_audit receipt_all_idle=true no_GPU=true\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
