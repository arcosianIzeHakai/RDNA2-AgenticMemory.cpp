#include "vram-preflight.h"

#include "common.h"
#include "log.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

//
// Pre-flight VRAM estimate for llama-server.
//
// The estimate is built from GGUF metadata only: no weights are mapped or
// allocated. It mirrors the placement rules of the model loader:
//   - the output layer is offloaded whenever at least one layer is,
//   - repeating layers are offloaded from the top (block n-1, n-2, ...),
//   - the KV cache of a layer follows that layer's device, so with partial
//     offload only the KV of the offloaded layers consumes VRAM,
//   - NextN/MTP blocks hold no weights (and no KV) unless MTP is loaded.
//
// Calibration on the RX 6800 XT (16 GB, gfx1030, ROCm 10.2):
//   - B1-9B Q8_0, 262K, b 2048, ub 512, q8_0/q8_0 KV: measured 13793 MiB
//     (model 8045, KV 4352, compute 1344, recurrent state 50, rotation 2).
//     This estimate: weights 8045 + kv 4352 + compute 1352 + overhead 384.
//   - B1-9B Q8_0, 8K, b 2048, ub 512, f16 KV: measured compute 112 MiB.
//     This estimate: 72 + 2 * 8192 * (2048 + 512) = 112 MiB.
//   - The context-dependent compute term was fitted from those two runs:
//     2 bytes per cell of n_ctx * (n_batch + n_ubatch); the 72 MiB base
//     covers the fixed graph allocations of a ~9B model.
//

namespace {

constexpr uint64_t MiB = 1024ull * 1024ull;
constexpr uint64_t GiB = 1024ull * MiB;

// Only refuse when the estimate exceeds free memory by more than this: the
// estimate is approximate and a false rejection is worse than a false accept.
constexpr uint64_t PREFLIGHT_TOLERANCE = 256 * MiB;

// Fixed runtime cost that is not part of the model/KV/compute buffers:
// the shared 192 MiB snapshot/IO workspace, graph execution state, the
// recurrent (SSM) state of hybrid models and allocator slack. The HIP primary
// context is already excluded from the free memory reported by the backend.
constexpr uint64_t FIXED_OVERHEAD = 384 * MiB;

// Approximate compute cost of the vision projector path when it is on the GPU.
constexpr uint64_t MMPROJ_COMPUTE = 256 * MiB;

// Windows WDDM shared-memory spill. Calibrated on the RX 6800 XT / gfx1030 /
// ROCm 10.2 context sweep (evidence/context-sweep.log): shared adapter usage
// above the pre-runtime baseline measured 1.283 / 1.346 / 1.377 / 1.440 /
// 2.423 GiB at n_ctx 16K / 32K / 64K / 128K / 256K (same Qwen3.5-9B Q8,
// q8_0 K/V, batch 512). A fixed WDDM/HIP working set plus 20% of (KV+compute)
// estimates 1.515 / 1.555 / 1.675 / 1.915 / 2.375 GiB: it over-predicts the
// smaller contexts by at most ~0.48 GiB and matches the full 262144-context
// spill within ~0.05 GiB. The driver maps this beyond dedicated VRAM into
// host-backed shared memory, so the preflight gates dedicated need against
// free VRAM and separately requires the predicted spill to fit free host RAM.
// Measured throughput cost at 262144 vs <=65536 contexts: decode 44.94 vs
// 47.14 tok/s (-4.7%), prefill 1642 vs 1692 tok/s (-3.0%).
constexpr uint64_t WDDM_SHARED_BASE = 1408 * MiB;

uint64_t estimate_wddm_shared_spill(uint64_t kv, uint64_t compute) {
#ifdef _WIN32
    return WDDM_SHARED_BASE + (kv + compute) / 5;
#else
    (void) kv;
    (void) compute;
    return 0;
#endif
}

bool env_is_falsey(const char * value) {
    if (value == nullptr) {
        return false;
    }
    std::string v = value;
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return v == "0" || v == "false" || v == "off" || v == "no";
}

// read an integer-ish metadata value; arrays use their first element
bool gguf_meta_u64(const gguf_context * ctx, const char * key, uint64_t & out) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return false;
    }
    const auto non_negative = [&out](int64_t v) {
        if (v < 0) {
            return false;
        }
        out = (uint64_t) v;
        return true;
    };
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  out = gguf_get_val_u8 (ctx, id); return true;
        case GGUF_TYPE_INT8:   return non_negative(gguf_get_val_i8 (ctx, id));
        case GGUF_TYPE_UINT16: out = gguf_get_val_u16(ctx, id); return true;
        case GGUF_TYPE_INT16:  return non_negative(gguf_get_val_i16(ctx, id));
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(ctx, id); return true;
        case GGUF_TYPE_INT32:  return non_negative(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT64: out = gguf_get_val_u64(ctx, id); return true;
        case GGUF_TYPE_INT64:  return non_negative(gguf_get_val_i64(ctx, id));
        case GGUF_TYPE_FLOAT32: {
            const float f = gguf_get_val_f32(ctx, id);
            if (f < 0.0f) {
                return false;
            }
            out = (uint64_t) f;
            return true;
        }
        case GGUF_TYPE_ARRAY: {
            if (gguf_get_arr_n(ctx, id) == 0) {
                return false;
            }
            const void * data = gguf_get_arr_data(ctx, id);
            switch (gguf_get_arr_type(ctx, id)) {
                case GGUF_TYPE_UINT32: out = ((const uint32_t *) data)[0]; return true;
                case GGUF_TYPE_INT32:  return non_negative(((const int32_t *) data)[0]);
                case GGUF_TYPE_UINT64: out = ((const uint64_t *) data)[0]; return true;
                default: return false;
            }
        }
        default: return false;
    }
}

std::string gguf_meta_str(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return {};
    }
    return gguf_get_val_str(ctx, id);
}

// "blk.12.attn_k.weight" -> 12, -1 for other names
int block_index_of(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) {
        return -1;
    }
    int value = 0;
    bool any = false;
    size_t pos = 4;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        value = value * 10 + (name[pos] - '0');
        ++pos;
        any = true;
    }
    if (!any || pos >= name.size() || name[pos] != '.') {
        return -1;
    }
    return value;
}

// exact dot-separated component match: attn_k matches attn_k.weight but not attn_k_norm.weight
bool has_component(const std::string & name, const char * component) {
    size_t start = 0;
    while (start <= name.size()) {
        size_t dot = name.find('.', start);
        if (dot == std::string::npos) {
            dot = name.size();
        }
        if (name.compare(start, dot - start, component) == 0) {
            return true;
        }
        start = dot + 1;
    }
    return false;
}

bool ends_with(const std::string & name, const char * suffix) {
    const size_t n = strlen(suffix);
    return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
}

struct model_info {
    int64_t n_block      = 0; // block slots, including NextN/MTP blocks
    int64_t n_ctx_train  = 0;
    int64_t n_swa        = 0;
    int64_t kv_lora_rank = 0;
    int64_t qk_rope_dim  = 0;

    // metadata fallback for architectures with fused QKV tensors
    int64_t n_head_kv = 0;
    int64_t key_length = 0;
    int64_t value_length = 0;

    std::map<int, uint64_t> block_bytes;
    // per-token KV elements of a block: K and V (absent when the block has no KV)
    std::map<int, std::pair<int64_t, int64_t>> block_kv_dim;
    std::set<int> nextn_blocks;

    uint64_t output_bytes = 0; // non-block tensors placed on the output layer
    bool have_kv_tensors  = false;
    bool ok               = false;
};

bool read_model_info(const std::vector<std::string> & paths, model_info & info) {
    bool first = true;
    bool read_any = false;
    for (const auto & path : paths) {
        if (path.empty()) {
            continue;
        }
        gguf_init_params gp = {
            /* .no_alloc = */ true,
            /* .ctx      = */ nullptr,
        };
        gguf_context * ctx = gguf_init_from_file(path.c_str(), gp);
        if (ctx == nullptr) {
            LOG_WRN("vram preflight: cannot read metadata of '%s', skipping it\n", path.c_str());
            if (first) {
                return false;
            }
            continue;
        }

        if (first) {
            std::string arch = gguf_meta_str(ctx, "general.architecture");
            if (arch.empty()) {
                arch = "llama";
            }
            uint64_t value = 0;
            if (gguf_meta_u64(ctx, (arch + ".block_count").c_str(), value)) {
                info.n_block = (int64_t) value;
            }
            if (gguf_meta_u64(ctx, (arch + ".context_length").c_str(), value)) {
                info.n_ctx_train = (int64_t) value;
            }
            if (gguf_meta_u64(ctx, (arch + ".attention.sliding_window").c_str(), value)) {
                info.n_swa = (int64_t) value;
            }
            if (gguf_meta_u64(ctx, (arch + ".attention.kv_lora_rank").c_str(), value)) {
                info.kv_lora_rank = (int64_t) value;
            }
            if (gguf_meta_u64(ctx, (arch + ".attention.qk_rope_head_dim").c_str(), value)) {
                info.qk_rope_dim = (int64_t) value;
            }
            if (gguf_meta_u64(ctx, (arch + ".attention.head_count_kv").c_str(), value)) {
                info.n_head_kv = (int64_t) value;
            }
            uint64_t n_head = 0;
            uint64_t n_embd = 0;
            if (gguf_meta_u64(ctx, (arch + ".attention.head_count").c_str(), value)) {
                n_head = value;
            }
            if (gguf_meta_u64(ctx, (arch + ".embedding_length").c_str(), value)) {
                n_embd = value;
            }
            const int64_t head_dim = n_head > 0 ? (int64_t) (n_embd / n_head) : 0;
            info.key_length = head_dim;
            info.value_length = head_dim;
            if (gguf_meta_u64(ctx, (arch + ".attention.key_length").c_str(), value) && value > 0) {
                info.key_length = (int64_t) value;
            }
            if (gguf_meta_u64(ctx, (arch + ".attention.value_length").c_str(), value) && value > 0) {
                info.value_length = (int64_t) value;
            }
        }

        const int64_t n_tensors = gguf_get_n_tensors(ctx);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const std::string name = gguf_get_tensor_name(ctx, i);
            const uint64_t size = gguf_get_tensor_size(ctx, i);
            const int64_t * ne = gguf_get_tensor_ne(ctx, i);
            const int blk = block_index_of(name);
            if (blk >= 0) {
                info.block_bytes[blk] += size;
                if (has_component(name, "nextn")) {
                    info.nextn_blocks.insert(blk);
                }
                if (has_component(name, "attn_k") && ends_with(name, ".weight")) {
                    // weight shape is [n_embd, kv_dim]: one KV row per token is ne[1]
                    // Restrict to .weight so companion tensors like .sinq_scale2 ([n_embd])
                    // cannot overwrite kv_dim with n_embd.
                    info.block_kv_dim[blk].first = ne[1] > 1 ? ne[1] : ne[0];
                    info.have_kv_tensors = true;
                }
                if (has_component(name, "attn_v") && ends_with(name, ".weight")) {
                    info.block_kv_dim[blk].second = ne[1] > 1 ? ne[1] : ne[0];
                    info.have_kv_tensors = true;
                }
            } else if (name.find("token_embd") == std::string::npos) {
                // every non-input, non-block tensor lives on the output layer
                info.output_bytes += size;
            }
        }
        gguf_free(ctx);
        first = false;
        read_any = true;
    }

    int max_block = -1;
    for (const auto & entry : info.block_bytes) {
        max_block = std::max(max_block, entry.first);
    }
    info.n_block = std::max<int64_t>(info.n_block, max_block + 1);

    // architectures with fused QKV tensors expose no attn_k/attn_v: fall back
    // to the metadata formula for every block (may overestimate hybrid models)
    if (!info.have_kv_tensors && info.n_block > 0 && info.n_head_kv > 0 && info.key_length > 0) {
        for (int64_t il = 0; il < info.n_block; ++il) {
            info.block_kv_dim[(int) il] = {
                info.n_head_kv * info.key_length,
                info.n_head_kv * info.value_length,
            };
        }
    }

    info.ok = read_any;
    return info.ok;
}

double ggml_type_bytes_per_element(ggml_type type) {
    if ((int) type < 0 || (int) type >= GGML_TYPE_COUNT) {
        return 2.0;
    }
    const int64_t blck = ggml_blck_size(type);
    const int64_t size = ggml_type_size(type);
    if (blck <= 0 || size <= 0) {
        return 2.0;
    }
    return double(size) / double(blck);
}

// bytes per cached element for the configured cache type, honoring KVarN
double cache_bytes_per_element(ggml_type type, int32_t kvarn_bits) {
    const double base = ggml_type_bytes_per_element(type);
    if (kvarn_bits <= 0) {
        return base;
    }
    // KVarN stores `bits` per element plus record scales and transforms
    return std::min(base, double(kvarn_bits) / 8.0 * 1.10);
}

struct estimate_config {
    int32_t  n_gpu_layers  = -1;
    uint32_t n_ctx         = 4096;
    int32_t  n_batch       = 2048;
    int32_t  n_ubatch      = 512;
    uint32_t n_streams     = 1;
    double   bpe_k         = 2.0;
    double   bpe_v         = 2.0;
    bool     no_kv_offload = false;
    bool     swa_full      = false;
    bool     load_mtp      = false;
};

struct model_estimate {
    uint64_t weights = 0;
    uint64_t kv      = 0;
    uint64_t compute = 0;

    void add(const model_estimate & other) {
        weights += other.weights;
        kv      += other.kv;
        compute += other.compute;
    }
};

model_estimate estimate_model(const model_info & info, const estimate_config & cfg) {
    model_estimate est;

    const int64_t n_slots = info.n_block;
    int64_t ngl = cfg.n_gpu_layers < 0 ? n_slots + 1 : (int64_t) cfg.n_gpu_layers;
    ngl = std::min<int64_t>(ngl, n_slots + 1);
    if (ngl <= 0) {
        return est;
    }

    // the output layer is offloaded whenever at least one layer is
    est.weights += info.output_bytes;

    const int64_t n_rep     = std::max<int64_t>(ngl - 1, 0);
    const int64_t first_gpu = std::max<int64_t>(n_slots - n_rep, 0);

    for (const auto & entry : info.block_bytes) {
        const int blk = entry.first;
        if (blk < first_gpu) {
            continue;
        }
        if (info.nextn_blocks.count(blk) && !cfg.load_mtp) {
            continue;
        }
        est.weights += entry.second;
    }

    if (!cfg.no_kv_offload) {
        for (const auto & entry : info.block_kv_dim) {
            const int blk = entry.first;
            if (blk < first_gpu) {
                continue;
            }
            if (info.nextn_blocks.count(blk) && !cfg.load_mtp) {
                continue;
            }
            uint64_t tokens = (uint64_t) cfg.n_ctx * cfg.n_streams;
            if (info.n_swa > 0 && !cfg.swa_full) {
                // upstream sizes the SWA cache as n_swa * streams + n_ubatch
                const uint64_t window = (uint64_t) info.n_swa * cfg.n_streams +
                                        (uint64_t) std::max(cfg.n_ubatch, 0);
                tokens = std::min(tokens, window);
            }
            double bytes;
            if (info.kv_lora_rank > 0) {
                // MLA keeps one compressed latent per token
                bytes = double(tokens) * double(info.kv_lora_rank + info.qk_rope_dim) * cfg.bpe_k;
            } else {
                bytes = double(tokens) * (double(entry.second.first) * cfg.bpe_k +
                                          double(entry.second.second) * cfg.bpe_v);
            }
            est.kv += (uint64_t) bytes;
        }
    }

    // calibrated on this host, see the file header
    est.compute = 72 * MiB +
        2ull * (uint64_t) cfg.n_ctx * (uint64_t) std::max(cfg.n_batch, 0) +
        2ull * (uint64_t) cfg.n_ctx * (uint64_t) std::max(cfg.n_ubatch, 0);
    return est;
}

std::vector<ggml_backend_dev_t> preflight_devices(const common_params & params) {
    std::vector<ggml_backend_dev_t> result;
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                result.push_back(dev);
            }
        }
        return result;
    }

    std::vector<ggml_backend_dev_t> gpus;
    std::vector<ggml_backend_dev_t> igpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_GPU:  gpus.push_back(dev);  break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU: igpus.push_back(dev); break;
            default: break;
        }
    }
    // the model loader only falls back to integrated GPUs when no discrete GPU exists
    return gpus.empty() ? igpus : gpus;
}

std::string join_device_names(const std::vector<ggml_backend_dev_t> & devs) {
    std::string names;
    for (size_t i = 0; i < devs.size(); ++i) {
        if (i > 0) {
            names += ", ";
        }
        names += ggml_backend_dev_name(devs[i]);
    }
    return names;
}

enum class estimate_status { ok, no_device, no_metadata, no_free_memory };

struct estimate_bundle {
    model_estimate est;
    std::vector<ggml_backend_dev_t> devices;
    uint64_t free_total = 0;
    uint64_t total_total = 0;
    uint64_t shared_spill = 0;
    uint64_t host_free = 0;
    uint64_t host_total = 0;
};

// Everything the preflight checks, built from GGUF metadata and backend memory
// only. Shared by common_vram_preflight() and common_vram_estimate_fill().
estimate_status estimate_bundle_for(const common_params & params, estimate_bundle & out) {
    out = {};
    out.devices = preflight_devices(params);
    if (out.devices.empty()) {
        return estimate_status::no_device;
    }

    model_info target;
    if (!read_model_info(params.model.get_paths(), target)) {
        return estimate_status::no_metadata;
    }

    estimate_config cfg;
    cfg.n_gpu_layers  = params.n_gpu_layers;
    cfg.n_ctx         = params.n_ctx > 0 ? (uint32_t) params.n_ctx : (uint32_t) target.n_ctx_train;
    if (cfg.n_ctx == 0) {
        cfg.n_ctx = 4096;
    }
    cfg.n_batch       = params.n_batch;
    cfg.n_ubatch      = params.n_ubatch;
    cfg.n_streams     = params.kv_unified ? 1 : (uint32_t) std::max(params.n_parallel, 1);
    cfg.bpe_k         = cache_bytes_per_element(params.cache_type_k, params.cache_kvarn_bits_k);
    cfg.bpe_v         = cache_bytes_per_element(params.cache_type_v, params.cache_kvarn_bits_v);
    cfg.no_kv_offload = params.no_kv_offload;
    cfg.swa_full      = params.swa_full;
    cfg.load_mtp      = params.load_mtp ||
        std::find(params.speculative.types.begin(), params.speculative.types.end(),
                  COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    out.est = estimate_model(target, cfg);

    // the draft model (also the MTP companion when it is a separate file)
    if (params.speculative.has_dft()) {
        const auto & draft = params.speculative.draft;
        model_info draft_info;
        if (read_model_info(draft.mparams.get_paths(), draft_info)) {
            estimate_config dcfg = cfg;
            dcfg.n_gpu_layers = draft.n_gpu_layers;
            dcfg.n_ctx        = cfg.n_ctx;
            dcfg.n_ubatch     = draft.n_ubatch > 0 ? draft.n_ubatch :
                                (draft.n_ubatch_inherit_target ? params.n_ubatch : 128);
            dcfg.n_streams    = params.kv_unified ? 1 : (uint32_t) std::max(params.n_parallel, 1);
            dcfg.bpe_k        = cache_bytes_per_element(draft.cache_type_k, draft.cache_kvarn_bits_k);
            dcfg.bpe_v        = cache_bytes_per_element(draft.cache_type_v, draft.cache_kvarn_bits_v);
            dcfg.no_kv_offload = false;
            dcfg.swa_full     = params.swa_full;
            dcfg.load_mtp     = true;
            out.est.add(estimate_model(draft_info, dcfg));
        }
    }

    // the vision projector is loaded on the GPU after the text model
    if (!params.mmproj.path.empty() && params.mmproj_use_gpu) {
        model_info mmproj_info;
        if (read_model_info({ params.mmproj.path }, mmproj_info)) {
            out.est.weights += mmproj_info.output_bytes;
            for (const auto & entry : mmproj_info.block_bytes) {
                out.est.weights += entry.second;
            }
            out.est.compute += MMPROJ_COMPUTE;
        }
    }

    out.shared_spill = estimate_wddm_shared_spill(out.est.kv, out.est.compute);

    for (auto * dev : out.devices) {
        size_t dev_free = 0;
        size_t dev_total = 0;
        ggml_backend_dev_memory(dev, &dev_free, &dev_total);
        out.free_total += dev_free;
        out.total_total += dev_total;
    }
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        size_t host_free = 0;
        size_t host_total = 0;
        ggml_backend_dev_memory(cpu, &host_free, &host_total);
        out.host_free = host_free;
        out.host_total = host_total;
    }
    if (out.free_total == 0) {
        return estimate_status::no_free_memory;
    }
    return estimate_status::ok;
}

} // namespace

bool common_vram_estimate_fill(const common_params & params, common_vram_estimate & out) {
    out = {};
    estimate_bundle bundle;
    if (estimate_bundle_for(params, bundle) != estimate_status::ok) {
        return false;
    }
    out.valid = true;
    out.has_gpu = true;
    out.weights = bundle.est.weights;
    out.kv = bundle.est.kv;
    out.compute = bundle.est.compute;
    out.overhead = FIXED_OVERHEAD;
    out.shared_spill = bundle.shared_spill;
    out.gpu_free = bundle.free_total;
    out.gpu_total = bundle.total_total;
    out.host_free = bundle.host_free;
    out.host_total = bundle.host_total;
    return true;
}

bool common_vram_preflight(const common_params & params) {
    if (env_is_falsey(std::getenv("GGML_RDNA2_VRAM_PREFLIGHT"))) {
        return true;
    }
    if (!params.vram_preflight) {
        return true;
    }

    estimate_bundle bundle;
    switch (estimate_bundle_for(params, bundle)) {
        case estimate_status::no_device:
            LOG_DBG("%s", "vram preflight: no GPU device to offload to, skipping\n");
            return true;
        case estimate_status::no_metadata:
            LOG_WRN("%s", "vram preflight: model metadata is not readable, skipping the check\n");
            return true;
        case estimate_status::no_free_memory:
            LOG_WRN("%s", "vram preflight: the backend reported no free device memory, skipping the check\n");
            return true;
        case estimate_status::ok:
            break;
    }
    const model_estimate & est = bundle.est;
    const uint64_t free_total = bundle.free_total;

    if (est.weights + est.kv + est.compute == 0) {
        // nothing is placed on the GPU (all layers on the CPU, no GPU projector)
        LOG_DBG("%s", "vram preflight: nothing is offloaded to the GPU, skipping\n");
        return true;
    }

    const uint64_t total = est.weights + est.kv + est.compute + FIXED_OVERHEAD;
    const uint64_t shared_spill = bundle.shared_spill;
    const uint64_t total_with_spill = total + shared_spill;
    const auto to_gib = [](uint64_t bytes) { return double(bytes) / double(GiB); };
    const std::string dev_names = join_device_names(bundle.devices);

    if (total > free_total + PREFLIGHT_TOLERANCE) {
        // --fit can still reduce an unset context size or an unset layer count
        // later in the load path; refusing here would be a false rejection.
        const bool fit_can_adjust = params.fit_params && (params.n_ctx == 0 || params.n_gpu_layers < 0);
        if (fit_can_adjust) {
            LOG_INF("vram preflight: estimated %.1f GiB dedicated need (weights %.1f + kv %.1f + compute %.1f + overhead %.1f) + %.1f GiB WDDM shared spill = %.1f GiB total, "
                    "%.1f GiB free on %s - over the free memory, but --fit is enabled and may reduce the context or layers; continuing\n",
                    to_gib(total), to_gib(est.weights), to_gib(est.kv), to_gib(est.compute), to_gib(FIXED_OVERHEAD),
                    to_gib(shared_spill), to_gib(total_with_spill), to_gib(free_total), dev_names.c_str());
            return true;
        }
        LOG_ERR("vram preflight: estimated %.1f GiB dedicated need (weights %.1f + kv %.1f + compute %.1f + overhead %.1f) + %.1f GiB WDDM shared spill = %.1f GiB total, "
                "%.1f GiB free on %s - refusing to load; reduce -c, -ub or -ngl, or pass --no-vram-preflight\n",
                to_gib(total), to_gib(est.weights), to_gib(est.kv), to_gib(est.compute), to_gib(FIXED_OVERHEAD),
                to_gib(shared_spill), to_gib(total_with_spill), to_gib(free_total), dev_names.c_str());
        return false;
    }
    if (shared_spill > 0 && bundle.host_free > 0 && shared_spill > bundle.host_free) {
        LOG_ERR("vram preflight: estimated %.1f GiB WDDM shared spill for a %.1f GiB dedicated need exceeds %.1f GiB free host memory on %s - refusing to load; reduce -c, -ub or -ngl, or pass --no-vram-preflight\n",
                to_gib(shared_spill), to_gib(total), to_gib(bundle.host_free), dev_names.c_str());
        return false;
    }

    LOG_INF("vram preflight: estimated %.1f GiB dedicated need (weights %.1f + kv %.1f + compute %.1f + overhead %.1f) + %.1f GiB WDDM shared spill = %.1f GiB total, "
            "%.1f GiB free on %s - ok\n",
            to_gib(total), to_gib(est.weights), to_gib(est.kv), to_gib(est.compute), to_gib(FIXED_OVERHEAD),
            to_gib(shared_spill), to_gib(total_with_spill), to_gib(free_total), dev_names.c_str());
    return true;
}
