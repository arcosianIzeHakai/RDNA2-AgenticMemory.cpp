#pragma once

// RDNA2 per-shape dispatch autotuner (roadmap items 1220 / 1234).
//
// The MMQ/MMVQ crossover in ggml-cuda is a static per-type table. This tuner
// microbenchmarks the legal kernel families for an exact (type, K, M, batch)
// shape the first time it is seen, keeps the fastest one, and caches the
// decision for the lifetime of the process. It is dispatch-only: every
// candidate computes the same tensor, so the decision cannot change results
// beyond the existing family-to-family floating point ordering.
//
// Opt-in via GGML_CUDA_AUTOTUNE=1 (never active under graph capture, never on
// non-RDNA2 devices, bounded entry count and kernel-size floor). The Infinity
// Cache variant of the same idea lives in mmvq.cu (GGML_RDNA2_MALL_SLC + the
// GGML_CUDA_RDNA2_MALL runtime gate): non-temporal weight loads when the weight
// matrix exceeds the 128 MB Infinity Cache.

#if defined(GGML_USE_HIP)

#include "common.cuh"
#include "ggml-backend.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace rdna2_autotune {

enum family : int {
    FAM_MMVQ = 0, // mul_mat_vec_q
    FAM_MMQ  = 1, // mul_mat_q
    FAM_COUNT,
};

// FlashAttention variants share the same hook; their own numbering keeps the
// mul_mat family table and its cache format unchanged.
enum fa_family : int {
    FAM_FA_VEC  = 0, // fattn vector kernel
    FAM_FA_TILE = 1, // fattn tile kernel
    FAM_FA_COUNT,
};

struct key {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t   ne00 = 0; // K
    int64_t   ne01 = 0; // M
    int64_t   ncols = 0; // tokens
    bool      id    = false;

    bool operator==(const key & o) const {
        return type == o.type && ne00 == o.ne00 && ne01 == o.ne01 && ncols == o.ncols && id == o.id;
    }
};

struct key_hash {
    size_t operator()(const key & k) const {
        size_t h = (size_t) k.type;
        h = h * 1000003u + (size_t) k.ne00;
        h = h * 1000003u + (size_t) k.ne01;
        h = h * 1000003u + (size_t) k.ncols;
        h = h * 1000003u + (size_t) k.id;
        return h;
    }
};

struct entry {
    float ms[FAM_COUNT] = { 0.0f, 0.0f };
    int   winner  = -1;
    bool  decided = false;
};

struct state {
    std::mutex mtx;
    std::unordered_map<key, entry, key_hash> table;
    bool loaded = false;
};

inline const char * cache_path() {
    static const char * path = getenv("GGML_CUDA_AUTOTUNE_CACHE");
    return path;
}

inline void load_cache_locked(state & st) {
    if (st.loaded) {
        return;
    }
    st.loaded = true;
    const char * path = cache_path();
    if (path == nullptr) {
        return;
    }
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), f) != nullptr) {
        int type = 0, id = 0, winner = 0;
        long long k = 0, m = 0, n = 0;
        float ms_v = 0.0f, ms_q = 0.0f;
        if (sscanf(line, "%d %lld %lld %lld %d %d %f %f", &type, &k, &m, &n, &id, &winner, &ms_v, &ms_q) != 8) {
            continue;
        }
        if (type <= GGML_TYPE_COUNT && winner >= 0 && winner < FAM_COUNT) {
            entry e;
            e.ms[FAM_MMVQ] = ms_v;
            e.ms[FAM_MMQ]  = ms_q;
            e.winner       = winner;
            e.decided      = true;
            st.table.emplace(key{ (ggml_type) type, k, m, n, id != 0 }, e);
        }
    }
    fclose(f);
}

inline void append_cache_locked(const key & k, const entry & e) {
    const char * path = cache_path();
    if (path == nullptr) {
        return;
    }
    FILE * f = fopen(path, "a");
    if (f == nullptr) {
        return;
    }
    fprintf(f, "%d %lld %lld %lld %d %d %.4f %.4f\n", (int) k.type, (long long) k.ne00, (long long) k.ne01,
            (long long) k.ncols, (int) k.id, e.winner, e.ms[FAM_MMVQ], e.ms[FAM_MMQ]);
    fclose(f);
}

inline state & get_state() {
    static state st;
    return st;
}

inline bool enabled(const int cc) {
    static const bool env_on = [] {
        const char * s = getenv("GGML_CUDA_AUTOTUNE");
        return s != nullptr && atoi(s) != 0;
    }();
    return env_on && GGML_CUDA_CC_IS_RDNA2(cc);
}

inline const char * family_name(const int f) {
    switch (f) {
        case FAM_MMVQ: return "mmvq";
        case FAM_MMQ:  return "mmq";
        default:       return "none";
    }
}

// A shape worth tuning: decode-sized batch, big enough that event noise is small.
inline bool shape_is_tunable(const key & k) {
    return k.ncols >= 1 && k.ncols <= 8 && k.ne00 * k.ne01 >= (int64_t) (1 << 20);
}

// Returns the decided family, or -1 while the shape is still being measured.
inline int lookup(state & st, const key & k) {
    std::lock_guard<std::mutex> lock(st.mtx);
    load_cache_locked(st);
    const auto it = st.table.find(k);
    if (it != st.table.end() && it->second.decided) {
        return it->second.winner;
    }
    return -1;
}

// Measures every legal family once (plus one warmup launch each) and caches the
// winner. run(family) must launch that family's kernel on stream. Returns the
// winner, or -1 when the measurement could not be done (capture, no legal
// candidates, table full).
template <typename Fn>
int tune(state & st, const key & k, const uint32_t legal_mask, Fn && run, hipStream_t stream) {
    if (!shape_is_tunable(k)) {
        return -1;
    }

    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusNone) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(st.mtx);

    load_cache_locked(st);
    const auto it = st.table.find(k);
    if (it != st.table.end()) {
        return it->second.decided ? it->second.winner : -1;
    }

    int n_legal = 0;
    for (int f = 0; f < FAM_COUNT; ++f) {
        n_legal += (legal_mask >> f) & 1u;
    }
    if (n_legal < 2) {
        return -1;
    }

    entry e;
    constexpr int reps = 3;
    for (int f = 0; f < FAM_COUNT; ++f) {
        if (!((legal_mask >> f) & 1u)) {
            continue;
        }
        run(f); // warmup
        if (hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        // HIP event timings come back negative/tiny on this Windows runtime, so measure
        // host-side around a stream sync. The sync cost is the same for every candidate.
        float best = 0.0f;
        for (int r = 0; r < reps; ++r) {
            const int64_t t0 = ggml_time_us();
            run(f);
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            const float ms = (float) (ggml_time_us() - t0) / 1000.0f;
            if (r == 0 || ms < best) {
                best = ms;
            }
        }
        e.ms[f] = best;
    }

    e.winner = -1;
    for (int f = 0; f < FAM_COUNT; ++f) {
        if (!((legal_mask >> f) & 1u)) {
            continue;
        }
        if (e.winner < 0 || e.ms[f] < e.ms[e.winner]) {
            e.winner = f;
        }
    }
    e.decided = true;

    GGML_LOG_DEBUG("rdna2 autotune: %s K=%" PRId64 " M=%" PRId64 " n=%" PRId64 " id=%d -> %s (mmvq %.3f ms, mmq %.3f ms)\n",
        ggml_type_name(k.type), k.ne00, k.ne01, k.ncols, (int) k.id, family_name(e.winner), e.ms[FAM_MMVQ], e.ms[FAM_MMQ]);

    st.table.emplace(k, e);
    append_cache_locked(k, e);
    return e.winner;
}

// [TAG_SHAPE_AUTOTUNE] application-owned per-shape table (roadmap 1220).
//
// The table lives outside ggml (server_shape_autotune::table is registered as a
// hook). When a shape has no decision yet, every legal family is measured once
// (warmup + best of 3, host-timed around a stream sync because HIP event
// timings are unreliable on this Windows runtime) and the timings are recorded
// back. Returns the chosen family, or -1 when no hook is registered or the
// measurement cannot run (graph capture, fewer than two candidates).
template <typename Fn>
int hook_pick(const char * shape, const int n_variants, const uint32_t legal_mask, Fn && run, hipStream_t stream) {
    const ggml_shape_autotune_hook hook = ggml_shape_autotune_get_hook();
    if (hook.select == nullptr) {
        return -1;
    }
    const int decided = ggml_shape_autotune_select(shape, n_variants, -1);
    const bool debug = getenv("GGML_SHAPE_AUTOTUNE_DEBUG") != nullptr;
    if (debug) {
        fprintf(stderr, "hook_pick %s legal=%u decided=%d record=%d\n", shape, legal_mask, decided, hook.record != nullptr);
    }
    if (decided >= 0) {
        return decided;
    }
    if (hook.record == nullptr) {
        return -1;
    }

    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusNone) {
        if (debug) {
            fprintf(stderr, "hook_pick %s capture status=%d\n", shape, (int) status);
        }
        return -1;
    }

    int n_legal = 0;
    for (int f = 0; f < n_variants; ++f) {
        n_legal += (legal_mask >> f) & 1u;
    }
    if (n_legal < 2) {
        return -1;
    }

    constexpr int reps = 3;
    for (int f = 0; f < n_variants; ++f) {
        if (!((legal_mask >> f) & 1u)) {
            continue;
        }
        run(f); // warmup
        if (hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        double best_us = 0.0;
        for (int r = 0; r < reps; ++r) {
            const int64_t t0 = ggml_time_us();
            run(f);
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            const double us = double(ggml_time_us() - t0);
            if (r == 0 || us < best_us) {
                best_us = us;
            }
            ggml_shape_autotune_record(shape, f, us);
        }
        if (debug) {
            fprintf(stderr, "hook_pick %s family=%d best_us=%.1f\n", shape, f, best_us);
        }
    }
    return ggml_shape_autotune_select(shape, n_variants, -1);
}

} // namespace rdna2_autotune

#endif // GGML_USE_HIP
