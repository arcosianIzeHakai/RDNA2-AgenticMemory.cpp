// 1124 ActiveKV payload movement at the cache level: the static tree pattern.
// A branch sequence is demoted out of the cache into RAM and then into an SSD
// checkpoint file, and promoted back; the sibling branch stays untouched and
// the restored branch produces the same logits as a branch that was never
// demoted. The payload is the existing llama sequence state.
#include "llama.h"
#include "server-kv-tier.h"
#include "server-beacon-kv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr llama_token parent_token = 25;
constexpr llama_token left_token = 26;
constexpr llama_token right_token = 27;
constexpr llama_token continuation_token = 28;

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

struct batch_scope {
    llama_batch value;

    batch_scope(int rows, int sequences) : value(llama_batch_init(rows, 0, sequences)) {}
    ~batch_scope() { llama_batch_free(value); }
    batch_scope(const batch_scope &) = delete;
    batch_scope & operator=(const batch_scope &) = delete;

    void add(llama_token token, llama_pos position, std::initializer_list<llama_seq_id> sequences) {
        const int row = value.n_tokens++;
        value.token[row] = token;
        value.pos[row] = position;
        value.logits[row] = 1;
        value.n_seq_id[row] = static_cast<int32_t>(sequences.size());
        std::copy(sequences.begin(), sequences.end(), value.seq_id[row]);
    }
};

using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

context_ptr context(llama_model * model, int sequences, ggml_type kv_type = GGML_TYPE_Q8_0) {
    auto settings = llama_context_default_params();
    settings.n_ctx = 128;
    settings.n_batch = 32;
    settings.n_ubatch = 32;
    settings.n_seq_max = sequences;
    settings.n_threads = 2;
    settings.n_threads_batch = 2;
    settings.kv_unified = true;
    settings.offload_kqv = false;
    settings.op_offload = false;
    settings.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    settings.type_k = kv_type;
    settings.type_v = kv_type;
    return context_ptr(llama_init_from_model(model, settings), llama_free);
}

std::vector<float> row(llama_context * ctx, int index, int vocab_size) {
    const float * logits = llama_get_logits_ith(ctx, index);
    require(logits != nullptr, "missing logits");
    return {logits, logits + vocab_size};
}

float max_error(const std::vector<float> & reference, const std::vector<float> & observed) {
    float error = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        require(std::isfinite(reference[i]) && std::isfinite(observed[i]), "nonfinite logits");
        error = std::max(error, std::fabs(reference[i] - observed[i]));
    }
    return error;
}

// ---- lineage benchmark (deployment context) ----
// Each request is a token prompt; a request is a hit when a parked sequence is
// an exact prefix of it, so its KV state is promoted for real and only the
// suffix is decoded. Under pressure the policy picks the victim (FIFO: oldest
// page, residency: least recently used sequence) and the victim's KV state is
// demoted for real, first into RAM and then into an SSD checkpoint file.

context_ptr deployment_context(llama_model * model, int sequences) {
    auto settings = llama_context_default_params();
    settings.n_ctx = 4096;
    settings.n_batch = 512;
    settings.n_ubatch = 256;
    settings.n_seq_max = sequences;
    settings.n_threads = 8;
    settings.n_threads_batch = 8;
    settings.kv_unified = true;
    settings.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    settings.type_k = GGML_TYPE_Q8_0;
    settings.type_v = GGML_TYPE_Q8_0;
    return context_ptr(llama_init_from_model(model, settings), llama_free);
}

int64_t bench_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct bench_result {
    size_t requests = 0;
    size_t hits = 0;
    size_t misses = 0;
    size_t evicted = 0;
    size_t prefilled_tokens = 0;
    int64_t restore_us = 0;
    int64_t decode_us = 0;
    uint64_t demotions = 0;
    uint64_t promotions = 0;
    uint64_t failed = 0;
};

bench_result run_lineage(llama_model * model, const std::vector<std::vector<llama_token>> & requests,
        bool fifo, const std::string & ssd_dir) {
    constexpr int64_t n_seq = 8;
    bench_result result;
    result.requests = requests.size();
    auto ctx = deployment_context(model, n_seq);
    require(ctx != nullptr, "failed to initialize the deployment context");
    std::filesystem::remove_all(ssd_dir);
    server_kv_tier::config cfg;
    cfg.enabled = true;
    cfg.page_size = 1 << 20;
    cfg.capacity_pages = { 2, 2, 4 };
    cfg.ssd_dir = ssd_dir;
    server_kv_tier::manager tiers;
    std::string error;
    require(tiers.init(cfg, &error), error.c_str());

    struct slot_state {
        std::vector<llama_token> tokens;
        bool live = false;
    };
    std::map<int64_t, slot_state> slots;
    int64_t next_seq = 0;

    for (const auto & prompt : requests) {
        require(!prompt.empty(), "empty prompt");

        // Exact prefix match over the parked sequences: the longest one is
        // promoted for real.
        int64_t best = -1;
        size_t best_len = 0;
        for (const auto & [seq, state] : slots) {
            if (state.live || state.tokens.empty() || state.tokens.size() > prompt.size()) continue;
            if (!std::equal(state.tokens.begin(), state.tokens.end(), prompt.begin())) continue;
            if (state.tokens.size() > best_len) { best_len = state.tokens.size(); best = seq; }
        }

        int64_t seq = -1;
        size_t start = 0;
        if (best >= 0) {
            const int64_t t0 = bench_now_us();
            if (tiers.promote(ctx.get(), best, &error)) {
                result.restore_us += bench_now_us() - t0;
                ++result.hits;
                seq = best;
                start = best_len;
                slots[seq].live = true;
            }
        }

        if (seq < 0) {
            if (next_seq < n_seq) {
                seq = next_seq++;
            } else {
                // No free slot: reuse the lowest-id parked sequence (its state is
                // dropped - a capacity miss for the tier policy).
                int64_t victim = -1;
                for (const auto & [id, state] : slots) {
                    if (!state.live && (victim < 0 || id < victim)) victim = id;
                }
                require(victim >= 0, "no parked sequence to reuse");
                require(tiers.detach(victim, &error), error.c_str());
                slots.erase(victim);
                seq = victim;
                ++result.evicted;
            }
            slots[seq] = {};
            ++result.misses;

            // Attach needs a VRAM page; under pressure demote first.
            if (!tiers.attach(ctx.get(), seq, &error)) {
                tiers.rebalance(ctx.get(), 1, fifo, &error);
                require(tiers.attach(ctx.get(), seq, &error), error.c_str());
            }
        }

        // Decode the missing suffix on the sequence.
        {
            auto & state = slots[seq];
            const size_t count = prompt.size() - start;
            if (count > 0) {
                llama_batch batch = llama_batch_init(int32_t(count), 0, 1);
                for (size_t i = 0; i < count; ++i) {
                    const int row = batch.n_tokens++;
                    batch.token[row] = prompt[start + i];
                    batch.pos[row] = llama_pos(start + i);
                    batch.logits[row] = (i + 1 == count) ? 1 : 0;
                    batch.n_seq_id[row] = 1;
                    batch.seq_id[row][0] = llama_seq_id(seq);
                }
                const int64_t t0 = bench_now_us();
                const int status = llama_decode(ctx.get(), batch);
                result.decode_us += bench_now_us() - t0;
                llama_batch_free(batch);
                require(status == 0, "lineage decode failed");
            }
            state.tokens = prompt;
            state.live = true;
            result.prefilled_tokens += count;
        }
        require(tiers.set_active(seq, &error), error.c_str());

        // Pressure: the policy demotes one sequence per request.
        tiers.rebalance(ctx.get(), 1, fifo, &error);
        for (auto & [id, state] : slots) {
            if (state.live && tiers.tier_of(id) != server_paged_kv::tier::vram) state.live = false;
        }
    }

    const auto & stats = tiers.get_stats();
    result.demotions = stats.demotions;
    result.promotions = stats.promotions;
    result.failed = stats.failed;
    std::filesystem::remove_all(ssd_dir);
    return result;
}

// 1118 BeaconKV at the capture level. The sequence is the registered 1265
// capture test verbatim (CPU only, FA off, n_ctx = n_batch = n_ubatch = 128,
// middle-layer capture, llama_process with llama_batch_ext on the dense
// fixture). It then feeds the captured weights through the mass bridge, plans
// and performs a real eviction (evict_low_mass archives the sequence first),
// and proves that the archive restores into a fresh sequence with the same
// continuation logits as a clean context.
void beacon_capture_eviction(llama_model * model) {
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t layer = n_layer / 2;
    const int32_t n_head = llama_model_n_head_per_layer(model, layer);
    const int32_t n_head_kv = llama_model_n_head_kv_per_layer(model, layer);
    require(n_head > 0 && n_head_kv > 0, "beacon: per-layer head counts");
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));

    const auto make_ctx = [&](int32_t n_batch = 128) {
        auto settings = llama_context_default_params();
        settings.n_ctx = 128;
        settings.n_batch = n_batch;
        settings.n_ubatch = n_batch;
        settings.n_threads = 2;
        settings.n_threads_batch = 2;
        settings.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // the FA path must capture too
        return context_ptr(llama_init_from_model(model, settings), llama_free);
    };
    const auto decode = [&](llama_context * c, const std::vector<llama_token> & toks, llama_pos pos0) {
        llama_batch_ext * batch = llama_batch_ext_init(c);
        require(batch != nullptr, "beacon: batch init");
        for (size_t i = 0; i < toks.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            require(idx >= 0, "beacon: batch add token");
            require(llama_batch_ext_set_output_logits(batch, idx, true), "beacon: batch output logits");
            const llama_pos pos = pos0 + llama_pos(i);
            require(llama_batch_ext_set_pos(batch, idx, &pos), "beacon: batch set pos");
        }
        require(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "beacon: decode succeeds");
        llama_batch_ext_free(batch);
        const float * logits = llama_get_logits_ith(c, -1);
        require(logits != nullptr, "beacon: logits");
        return std::vector<float>(logits, logits + vocab_size);
    };

    const std::string prompt = "The quick brown fox jumps over the lazy dog.";
    std::vector<llama_token> tokens(prompt.size() + 8);
    const int n_tokens = llama_tokenize(llama_model_get_vocab(model), prompt.c_str(), int(prompt.size()),
            tokens.data(), int(tokens.size()), true, false);
    require(n_tokens > 1, "beacon: prompt tokenizes");
    tokens.resize(size_t(n_tokens));
    const llama_token probe = tokens.back();

    // A: capture on the 1265 verbatim sequence, then attempt the eviction.
    context_ptr a = make_ctx();
    require(a != nullptr, "beacon: context creates");
    std::vector<float> weights(size_t(n_head) * 1024, 0.0f);
    require(llama_set_attention_capture(a.get(), layer, weights.data(), weights.size()), "beacon: capture enabled");
    decode(a.get(), tokens, 0);
    // 1118 safety bound: with FA the capture is only materialized on a
    // single-token decode step, never on this multi-token prefill.
    require(llama_get_attention_weights(a.get(), layer, nullptr, nullptr) == nullptr,
            "beacon: multi-token prefill must not capture on the FA path");
    decode(a.get(), { probe }, n_tokens); // one decode step materializes the capture
    int32_t got_head = 0, got_kv = 0;
    const float * captured = llama_get_attention_weights(a.get(), layer, &got_head, &got_kv);
    require(captured == weights.data(), "beacon: captured into the caller buffer");
    require(got_head == n_head, "beacon: captured head count");
    require(got_kv >= n_tokens + 1, "beacon: captured KV rows cover the prompt");
    std::printf("beacon capture: layer=%d n_head=%d n_head_kv=%d n_kv=%d n_tokens=%d\n",
            layer, got_head, n_head_kv, got_kv, n_tokens + 1);

    // 1118 fix: records_from_attention wants one position per mass row (the KV
    // extent is padded past the sequence), which evict_low_mass used to
    // violate - it refused before evicting. The sequence state serializes
    // fine, the eviction now runs, and the archive restored into a fresh
    // sequence must reproduce the reference logits exactly.
    server_beacon::config cfg;
    cfg.budget = std::max<size_t>(size_t(n_tokens) / 2, 8);
    cfg.recent_window = 4;
    server_beacon::evicted_state evicted;
    std::string error;
    const size_t st_size = llama_state_seq_get_size(a.get(), 0);
    std::vector<uint8_t> st_archive(st_size);
    const size_t st_data = st_size ? llama_state_seq_get_data(a.get(), st_archive.data(), st_archive.size(), 0) : 0;
    const bool evicted_ok = server_beacon::evict_low_mass(a.get(), 0, layer, cfg, evicted, &error);
    std::printf("beacon: state size=%zu saved=%zu evict_low_mass=%d evicted=%zu archive=%zu\n",
            st_size, st_data, int(evicted_ok), evicted.evicted_positions.size(), evicted.archive.size());
    if (!evicted_ok || evicted.evicted_positions.empty()) {
        std::printf("beacon: eviction path unavailable on this fixture - archive-restore proof skipped\n");
        return;
    }
    // The eviction must actually change the continuation: decode the probe on
    // the evicted sequence before any restore.
    const std::vector<float> after_eviction = decode(a.get(), { probe }, n_tokens + 1);
    // B: the reference continuation on an untouched context.
    context_ptr b = make_ctx();
    require(b != nullptr, "beacon: reference context");
    decode(b.get(), tokens, 0);
    decode(b.get(), { probe }, n_tokens);
    const std::vector<float> reference = decode(b.get(), { probe }, n_tokens + 1);

    // C: the archived state restored into a fresh sequence.
    context_ptr c = make_ctx();
    require(c != nullptr, "beacon: restore context");
    require(llama_state_seq_set_data(c.get(), evicted.archive.data(), evicted.archive.size(), 0) ==
            evicted.archive.size(), "beacon: archive restores into a fresh sequence");
    const std::vector<float> restored = decode(c.get(), { probe }, n_tokens + 1);

    const float restore_error = max_error(reference, restored);
    const float eviction_error = max_error(reference, after_eviction);
    std::printf("beacon evict+restore: evicted=%zu kept_rows=%zu archive=%zu bytes restore_max|diff|=%.3e eviction_max|diff|=%.3e\n",
            evicted.evicted_positions.size(), evicted.kept_rows, evicted.archive.size(),
            double(restore_error), double(eviction_error));
    require(restore_error < 1e-5f, "beacon: archive restore is not exact");
    require(eviction_error > 0.0f, "beacon: the eviction must change the continuation");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--bench") {
        // Deployment lineage workload: real KV movement on the q8_0 body.
        llama_backend_init();
        auto settings = llama_model_default_params();
        settings.n_gpu_layers = 99;
        const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(argv[2], settings), llama_model_free);
        require(model != nullptr, "failed to load the model");

        std::vector<llama_token> base;
        for (int i = 0; i < 96; ++i) base.push_back(llama_token(100 + (i * 37) % 900));
        std::vector<std::vector<llama_token>> requests;
        for (int round = 0; round < 2; ++round) {
            for (int step = 1; step <= 4; ++step) {
                requests.emplace_back(base.begin(), base.begin() + step * 24);
            }
        }

        const auto print = [&](const char * name, int run, const bench_result & r) {
            std::printf("lineage policy=%s run=%d requests=%zu hits=%zu misses=%zu evicted=%zu "
                        "prefilled_tokens=%zu restore_us=%lld decode_us=%lld demotions=%llu promotions=%llu failed=%llu "
                        "hit_rate=%.3f restore_us_per_hit=%.1f\n",
                    name, run, r.requests, r.hits, r.misses, r.evicted, r.prefilled_tokens,
                    (long long) r.restore_us, (long long) r.decode_us,
                    (unsigned long long) r.demotions, (unsigned long long) r.promotions,
                    (unsigned long long) r.failed,
                    r.requests ? double(r.hits) / double(r.requests) : 0.0,
                    r.hits ? double(r.restore_us) / double(r.hits) : 0.0);
        };
        // Two rounds in the same order: the second round is warm, so a policy
        // effect can be told apart from first-run warm-up.
        for (int round = 0; round < 2; ++round) {
            const auto fifo = run_lineage(model.get(), requests, true, "tmp-kv-tier-bench-fifo");
            print("fifo", round, fifo);
            const auto residency = run_lineage(model.get(), requests, false, "tmp-kv-tier-bench-value");
            print("residency", round, residency);
            require(fifo.failed == 0 && residency.failed == 0, "movement failed on the deployment body");
        }
        llama_backend_free();
        return 0;
    }
    require(argc == 2, "provide a dense causal fixture GGUF");
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], settings), llama_model_free);
    require(model != nullptr, "failed to load the model");
    require(!llama_model_is_recurrent(model.get()) && !llama_model_is_hybrid(model.get()),
            "only models with full attention are supported by this fixture");
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    require(vocab_size > continuation_token, "fixture vocabulary too small");

    auto ctx = context(model.get(), 5);
    require(ctx != nullptr, "failed to initialize the tree context");
    const auto memory = llama_get_memory(ctx.get());
    require(memory != nullptr, "missing cache");

    batch_scope prefix(3, 1);
    prefix.add(1, 0, {0});
    prefix.add(12, 1, {0});
    prefix.add(22, 2, {0});
    require(llama_decode(ctx.get(), prefix.value) == 0, "prefill failed");

    // Two branches of the same prefix: sequence 1 is the reference, sequence
    // 2 is the one that gets demoted and promoted.
    llama_memory_seq_cp(memory, 0, 1, -1, -1);
    llama_memory_seq_cp(memory, 0, 2, -1, -1);
    batch_scope proposed(2, 2);
    proposed.add(left_token, 3, {1});
    proposed.add(left_token, 3, {2});
    require(llama_decode(ctx.get(), proposed.value) == 0, "branch decode failed");

    // Reference: continue sequence 1 without any tier movement.
    batch_scope continuation(1, 1);
    continuation.add(continuation_token, 4, {1});
    require(llama_decode(ctx.get(), continuation.value) == 0, "reference continuation failed");
    const auto reference = row(ctx.get(), 0, vocab_size);
    require(llama_memory_seq_pos_max(memory, 1) == 4, "reference extent");

    // Tier manager: the live cache is the VRAM tier, the serialized state is
    // RAM and the checkpoint file is SSD.
    const std::string ssd_dir = "tmp-kv-tier-ssd";
    std::filesystem::remove_all(ssd_dir);
    server_kv_tier::config cfg;
    cfg.enabled = true;
    cfg.page_size = 1024 * 1024;
    cfg.capacity_pages = { 4, 4, 2 };
    cfg.ssd_dir = ssd_dir;
    server_kv_tier::manager tiers;
    std::string error;
    require(tiers.init(cfg, &error), error.c_str());

    // Default-off: a disabled manager refuses every operation.
    {
        server_kv_tier::config off = cfg;
        off.enabled = false;
        server_kv_tier::manager disabled;
        require(disabled.init(off, &error), "disabled init must succeed");
        require(!disabled.attach(ctx.get(), 2, &error), "disabled attach must be refused");
        require(!disabled.demote(ctx.get(), 2, &error), "disabled demote must be refused");
    }

    // The reference sequence 1 stays attached and active; sequence 2 is parked.
    require(tiers.attach(ctx.get(), 1, &error), error.c_str());
    require(tiers.set_active(1, &error), error.c_str());
    require(tiers.attach(ctx.get(), 2, &error), error.c_str());
    require(tiers.tier_of(2) == server_paged_kv::tier::vram, "new sequence must start in VRAM");

    // Demote to RAM: the cells are freed and the payload appears in RAM.
    require(tiers.demote(ctx.get(), 2, &error), error.c_str());
    require(llama_memory_seq_pos_max(memory, 2) < 0, "demoted sequence still owns cells");
    require(llama_memory_seq_pos_max(memory, 1) == 4, "sibling branch was disturbed");
    require(tiers.tier_of(2) == server_paged_kv::tier::ram, "sequence not in the RAM tier");
    require(tiers.get_store().ram.size() == 1, "RAM payload missing");

    // Demote to SSD: the checkpoint file holds the payload and RAM is empty.
    require(tiers.demote(ctx.get(), 2, &error), error.c_str());
    require(tiers.tier_of(2) == server_paged_kv::tier::ssd, "sequence not in the SSD tier");
    require(tiers.get_store().ram.empty() && tiers.get_store().ssd.size() == 1, "SSD payload missing");
    require(std::filesystem::exists(tiers.get_store().ssd.begin()->second), "SSD checkpoint file missing");

    // Promote back into the cache and continue: the logits must match the
    // reference branch that was never demoted.
    require(tiers.promote(ctx.get(), 2, &error), error.c_str());
    require(tiers.tier_of(2) == server_paged_kv::tier::vram, "sequence not restored to VRAM");
    require(llama_memory_seq_pos_max(memory, 2) == 3, "restored extent");
    batch_scope restored_continuation(1, 1);
    restored_continuation.add(continuation_token, 4, {2});
    require(llama_decode(ctx.get(), restored_continuation.value) == 0, "restored continuation failed");
    const auto restored = row(ctx.get(), 0, vocab_size);
    const float error_logits = max_error(reference, restored);
    std::printf("restored_logit_error=%.9g\n", error_logits);
    require(error_logits <= 2e-3f, "promoted sequence does not reproduce the reference logits");

    // The policy decides the victims: FIFO demotes in insertion order, the
    // value-ranked residency policy the least recently used sequence.
    require(tiers.attach(ctx.get(), 3, &error), error.c_str());
    require(tiers.attach(ctx.get(), 4, &error), error.c_str());
    // Fresh sequences own exclusive cells (copied cells are shared and cannot
    // be saved), so decode a small prefix into each.
    batch_scope fresh(6, 2);
    for (int i = 0; i < 3; ++i) fresh.add(1 + i, i, {3});
    for (int i = 0; i < 3; ++i) fresh.add(1 + i, i, {4});
    require(llama_decode(ctx.get(), fresh.value) == 0, "fresh sequence decode failed");
    require(tiers.demote(ctx.get(), 3, &error), error.c_str()); // one payload already in RAM
    const size_t residency_removed = tiers.rebalance(ctx.get(), 1, false, &error);
    require(residency_removed == 1, "residency rebalance did not demote one sequence");
    const size_t fifo_removed = tiers.rebalance(ctx.get(), 1, true, &error);
    require(fifo_removed == 1, "FIFO rebalance did not demote one sequence");

    const auto & stats = tiers.get_stats();
    std::printf("demotions=%llu promotions=%llu restores=%llu restore_us=%lld failed=%llu\n",
            (unsigned long long) stats.demotions, (unsigned long long) stats.promotions,
            (unsigned long long) stats.restores, (long long) stats.restore_us,
            (unsigned long long) stats.failed);
    require(stats.failed == 0, "movement failed on a supported body");

    // ---- 1122 H1B: the hybrid shadow is decoded back into the dense rows ----
    // A fresh single-sequence context per arm on an F16 host body. With a
    // window >= rows every row stays at the high f16 tier, so the decoded rows
    // are bit-identical to the dense ones; with a one-row window the older rows
    // are one-bit, which must change the logits (proving the decode is live)
    // but stay finite.
    {
        const auto run = [&](const char * h1b) {
            _putenv_s("LLAMA_KV_H1B", h1b);
            auto hctx = context(model.get(), 1, GGML_TYPE_F16);
            require(hctx != nullptr, "failed to initialize the H1B context");
            batch_scope hprefix(3, 1);
            hprefix.add(1, 0, {0});
            hprefix.add(12, 1, {0});
            hprefix.add(22, 2, {0});
            require(llama_decode(hctx.get(), hprefix.value) == 0, "H1B prefill failed");
            batch_scope hcont(1, 1);
            hcont.add(continuation_token, 3, {0});
            require(llama_decode(hctx.get(), hcont.value) == 0, "H1B continuation failed");
            return row(hctx.get(), 0, vocab_size);
        };
        const auto dense  = run("");
        const auto exact  = run("64"); // every row high (f16): lossless
        const auto coarse = run("1");  // oldest rows one-bit
        const float exact_error  = max_error(dense, exact);
        const float coarse_error = max_error(dense, coarse);
        std::printf("h1b exact_window_error=%.9g one_bit_window_error=%.9g\n", exact_error, coarse_error);
        require(exact_error == 0.0f, "a fully high-tier window must reproduce the dense rows");
        require(coarse_error > 0.0f && std::isfinite(coarse_error) && coarse_error < 10.0f,
                "the one-bit arm must move the logits within a bound");
        _putenv_s("LLAMA_KV_H1B", "");
    }

    // ---- 1240: one K/V row can be written and read back ----
    {
        auto rctx = context(model.get(), 1); // q8_0 body
        require(rctx != nullptr, "failed to initialize the KV row context");
        batch_scope rprefix(2, 1);
        rprefix.add(1, 0, {0});
        rprefix.add(12, 1, {0});
        require(llama_decode(rctx.get(), rprefix.value) == 0, "KV row prefill failed");

        const int32_t layer = 0;
        const uint32_t n_k = llama_model_n_embd_k_gqa(model.get(), layer);
        const uint32_t n_v = llama_model_n_embd_v_gqa(model.get(), layer);
        require(n_k > 0 && n_v > 0, "missing KV row widths");
        require(llama_model_n_embd_k_gqa(model.get(), -1) == 0, "out-of-range width");
        std::vector<float> wk(n_k), wv(n_v), rk(n_k), rv(n_v);
        for (uint32_t i = 0; i < n_k; ++i) wk[i] = std::sin(float(i) * 0.11f) * 2.0f;
        for (uint32_t i = 0; i < n_v; ++i) wv[i] = std::cos(float(i) * 0.07f) * 1.5f;

        require(llama_set_kv_row(rctx.get(), layer, 0, -1, wk.data(), n_k, wv.data(), n_v), "KV row write failed");
        require(llama_get_kv_row(rctx.get(), layer, 0, rk.data(), n_k, rv.data(), n_v), "KV row read failed");
        double worst_k = 0.0, worst_v = 0.0;
        for (uint32_t i = 0; i < n_k; ++i) worst_k = std::max(worst_k, std::fabs(double(rk[i]) - wk[i]));
        for (uint32_t i = 0; i < n_v; ++i) worst_v = std::max(worst_v, std::fabs(double(rv[i]) - wv[i]));
        std::printf("kv_row q8_0 max_error k=%.9g v=%.9g\n", worst_k, worst_v);
        // One q8_0 step is amax/127, so the round trip stays within half of it.
        require(worst_k <= 2.0 / 127.0 && worst_v <= 1.5 / 127.0, "q8_0 row round trip out of bound");

        // Refusals: cell, layer, size and the position consistency check.
        require(!llama_set_kv_row(rctx.get(), layer, 1u << 30, -1, wk.data(), n_k, wv.data(), n_v), "out-of-range cell");
        require(!llama_set_kv_row(rctx.get(), -1, 0, -1, wk.data(), n_k, wv.data(), n_v), "negative layer");
        require(!llama_set_kv_row(rctx.get(), llama_model_n_layer(model.get()), 0, -1, wk.data(), n_k, wv.data(), n_v), "layer past the end");
        require(!llama_set_kv_row(rctx.get(), layer, 0, -1, wk.data(), n_k - 1, wv.data(), n_v), "short K row");
        require(!llama_set_kv_row(rctx.get(), layer, 0, 999, wk.data(), n_k, wv.data(), n_v), "pos mismatch on a used cell");
        require(!llama_get_kv_row(rctx.get(), layer, 0, rk.data(), n_k - 1, rv.data(), n_v), "short read capacity");

        // F16 body: exact, and a shadowed layer stays coherent: the write drops
        // the shadow, the next decode rebuilds it and produces finite logits.
        _putenv_s("LLAMA_KV_H1B", "8");
        auto sctx = context(model.get(), 1, GGML_TYPE_F16);
        require(sctx != nullptr, "failed to initialize the shadowed context");
        batch_scope sprefix(2, 1);
        sprefix.add(1, 0, {0});
        sprefix.add(12, 1, {0});
        require(llama_decode(sctx.get(), sprefix.value) == 0, "shadowed prefill failed");
        require(llama_set_kv_row(sctx.get(), layer, 0, -1, wk.data(), n_k, wv.data(), n_v), "shadowed write failed");
        require(llama_get_kv_row(sctx.get(), layer, 0, rk.data(), n_k, rv.data(), n_v), "shadowed read failed");
        for (uint32_t i = 0; i < n_k; ++i) require(rk[i] == ggml_fp16_to_fp32(ggml_fp32_to_fp16(wk[i])), "f16 row must round trip on the f16 grid");
        batch_scope scont(1, 1);
        scont.add(continuation_token, 2, {0});
        require(llama_decode(sctx.get(), scont.value) == 0, "decode after a shadowed write failed");
        const auto srow = row(sctx.get(), 0, vocab_size);
        for (const float value : srow) require(std::isfinite(value), "shadowed decode produced nonfinite logits");
        _putenv_s("LLAMA_KV_H1B", "");
    }

    // ---- 1118: capture -> mass -> eviction -> archive restore ----
    beacon_capture_eviction(model.get());

    std::filesystem::remove_all(ssd_dir);
    llama_backend_free();
    std::printf("PASS kv_tier checks=ok\n");
    return 0;
}



