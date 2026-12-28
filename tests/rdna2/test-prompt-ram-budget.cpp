// 125 - the dynamic prompt-cache RAM budget (`-cram auto`).
//
// Two modes:
//   --policy-only        pure policy math: samples in -> budget out.
//   <model.gguf>         live on the 0.5B (CPU): measure the real budget from
//                        GlobalMemoryStatusEx + working set + KV projection,
//                        then drive the same cache through simulated RAM
//                        pressure and recovery. CPU only, no GPU use.
#include "server-prompt-ram.h"
#include "server-slot-sched.h"

#include "llama.h"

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

constexpr uint64_t mib = 1024ull*1024ull;

using namespace server_prompt_ram;

void test_policy() {
    policy p;

    // target = half of (free - reserve), reserve = margin + KV.
    sample s;
    s.free_ram_bytes     = 10ull*1024*mib;
    s.kv_projected_bytes = 1024*mib;
    s.process_ws_bytes   = 2048*mib;
    require(reserve_bytes(s, p) == 1536*mib + 1024*mib, "reserve is margin + KV");
    require(target_bytes(s, p) == (10ull*1024 - 2560)/2*mib, "target is half of free after reserve");

    // floor: free below the reserve still leaves the floor.
    sample low;
    low.free_ram_bytes = 100*mib;
    require(target_bytes(low, p) == p.floor_bytes, "target never goes below the floor");

    // cap: an explicit cap bounds the target.
    policy capped = p;
    capped.cap_bytes = 512*mib;
    require(target_bytes(s, capped) == 512*mib, "target is capped");

    // shrink immediately.
    state st;
    auto d = update(st, s, p);
    require(d.grew && std::string(d.reason) == "initial" && st.budget_bytes == target_bytes(s, p),
            "first sample initializes the budget");
    d = update(st, low, p);
    require(d.shrank && st.budget_bytes == p.floor_bytes, "a low sample shrinks immediately to the floor");

    // grow slowly: one step only after the sustained-headroom streak.
    policy grow = p;
    grow.grow_after_samples = 4;
    grow.grow_step_bytes = 32*mib;
    state gt;
    update(gt, low, grow);
    require(gt.budget_bytes == grow.floor_bytes, "starts at the floor");
    sample high;
    high.free_ram_bytes = 16ull*1024*mib;
    for (uint32_t i = 0; i + 1 < grow.grow_after_samples; ++i) {
        d = update(gt, high, grow);
        require(!d.grew && gt.budget_bytes == grow.floor_bytes, "grows only after the full streak");
    }
    d = update(gt, high, grow);
    require(d.grew && gt.budget_bytes == grow.floor_bytes + grow.grow_step_bytes, "one grow step after the streak");
    d = update(gt, high, grow);
    require(!d.grew && d.reason == std::string("grow-wait"), "the streak restarts after a grow");

    // a sample that neither shrinks nor offers 25% headroom resets the streak.
    policy hold = grow;
    update(gt, high, hold);
    update(gt, high, hold);
    const uint64_t before = gt.budget_bytes;
    sample mid;
    mid.free_ram_bytes = reserve_bytes(mid, hold) + 2*(before + 4*mib);
    d = update(gt, mid, hold);
    require(!d.grew && !d.shrank && gt.budget_bytes == before && gt.headroom_samples == 0,
            "a sample without headroom resets the streak without shrinking");

    // cap holds through the update as well.
    state ct;
    update(ct, high, capped);
    for (int i = 0; i < 100; ++i) {
        update(ct, high, capped);
    }
    require(ct.budget_bytes <= capped.cap_bytes, "the budget never exceeds the cap");
    require(ct.budget_bytes >= capped.floor_bytes, "the budget never drops below the floor");

    std::printf("PASS prompt_ram_policy no_GPU=true\n");
}

void test_live(const char * model_path) {
    // tiny SSD tier so a demotion has a destination
    std::error_code ec;
    const auto tier_dir = std::filesystem::temp_directory_path(ec) / "rdna2-prompt-ram-tier";
    std::filesystem::remove_all(tier_dir, ec);
    std::filesystem::create_directories(tier_dir, ec);
#if defined(_WIN32)
    _putenv_s("LLAMA_PROMPT_CACHE_TIER_DIR", tier_dir.u8string().c_str());
#else
    setenv("LLAMA_PROMPT_CACHE_TIER_DIR", tier_dir.u8string().c_str(), 1);
#endif

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    require(model != nullptr, "failed to load the model");

    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.op_offload = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "failed to create the context");

    server_prompt_cache cache(8192, 512);
    require(cache.tier_enabled, "the tiny SSD tier is not enabled");

    // the real measurement
    const sample first = sample_system(ctx);
    std::printf("live sample: free=%.1f MiB ws=%.1f MiB kv=%.1f MiB\n",
            double(first.free_ram_bytes)/mib, double(first.process_ws_bytes)/mib,
            double(first.kv_projected_bytes)/mib);
    require(first.free_ram_bytes > 0, "no free RAM reported");
    require(first.process_ws_bytes > 0, "no working set reported");
    require(first.kv_projected_bytes > 0, "no KV projection reported");

    policy p;
    p.cap_bytes = 8192*mib;

    uint64_t fake_free = first.free_ram_bytes;
    auto sampler = [&]() {
        sample s = first;
        s.free_ram_bytes = fake_free;
        return s;
    };
    cache.set_ram_auto(p, sampler, first);

    const uint64_t launch = cache.ram_budget_bytes();
    std::printf("launch budget: %.1f MiB (limit_size %.1f MiB)\n",
            double(launch)/mib, double(cache.limit_size)/mib);
    require(launch == target_bytes(first, p), "the launch budget is the policy target");
    require(launch >= p.floor_bytes && launch <= p.cap_bytes, "the launch budget is clamped");
    require(cache.limit_size == size_t(launch), "limit_size follows the budget");

    // simulated pressure: free RAM falls below the reserve
    fake_free = 256*mib;
    cache.rebalance_ram(true);
    std::printf("pressure budget: %.1f MiB (limit_size %.1f MiB)\n",
            double(cache.ram_budget_bytes())/mib, double(cache.limit_size)/mib);
    require(cache.ram_budget_bytes() == p.floor_bytes, "pressure shrinks the budget to the floor");
    require(cache.limit_size == size_t(p.floor_bytes), "limit_size follows the shrink");

    // recovery: sustained free RAM grows one step at a time
    fake_free = 16ull*1024*mib;
    cache.rebalance_ram(true);
    const uint64_t after_one = cache.ram_budget_bytes();
    require(after_one == p.floor_bytes, "one good sample does not grow");
    for (uint32_t i = 0; i < p.grow_after_samples; ++i) {
        cache.rebalance_ram(true);
    }
    std::printf("recovered budget: %.1f MiB\n", double(cache.ram_budget_bytes())/mib);
    require(cache.ram_budget_bytes() == p.floor_bytes + p.grow_step_bytes, "sustained free RAM grows one step");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::printf("PASS prompt_ram_live no_GPU=true\n");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--policy-only") == 0) {
        test_policy();
        return 0;
    }
    require(argc == 2, "usage: test-prompt-ram-budget --policy-only | <model.gguf>");
    test_policy();
    // The live fixture is a host-local model outside the repo. Its absence is
    // an explicit skip (CTest SKIP_RETURN_CODE 77), not a pass and not a
    // failure: registration used to depend on a configure-time EXISTS check,
    // which went stale when the file was removed after configure.
    std::error_code ec;
    if (!std::filesystem::exists(argv[1], ec)) {
        std::printf("SKIP live model fixture missing: %s\n", argv[1]);
        return 77;
    }
    test_live(argv[1]);
    return 0;
}
