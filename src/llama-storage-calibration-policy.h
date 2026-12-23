#ifndef LLAMA_STORAGE_CALIBRATION_POLICY_H
#define LLAMA_STORAGE_CALIBRATION_POLICY_H

#include "llama-storage.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <initializer_list>
#include <vector>

// Private pure policy helpers for the bounded read-calibration refinement.
namespace llama_storage_calibration_policy {

inline bool same_geometry(const llama_storage_tuning & a, const llama_storage_tuning & b) {
    return a.mode == b.mode && a.block_bytes == b.block_bytes && a.queue_depth == b.queue_depth;
}

inline std::vector<llama_storage_tuning> read_finalists(const std::vector<llama_storage_tuning> & candidates) {
    std::vector<llama_storage_tuning> finalists;
    finalists.reserve(7);
    auto add = [&](const llama_storage_tuning & candidate) {
        if (finalists.size() < 7 && std::none_of(finalists.begin(), finalists.end(),
                    [&](const llama_storage_tuning & current) { return same_geometry(candidate, current); })) {
            finalists.push_back(candidate);
        }
    };

    std::vector<llama_storage_tuning> ranked = candidates;
    ranked.erase(std::remove_if(ranked.begin(),ranked.end(),[](const auto &value){
        return !std::isfinite(value.bytes_per_second) || value.bytes_per_second<=0 ||
            !value.block_bytes || !value.queue_depth ||
            (value.mode!=LLAMA_STORAGE_UNBUFFERED && value.mode!=LLAMA_STORAGE_BUFFERED);
    }),ranked.end());
    std::sort(ranked.begin(), ranked.end(), [](const llama_storage_tuning & a, const llama_storage_tuning & b) {
        if (a.bytes_per_second != b.bytes_per_second) return a.bytes_per_second > b.bytes_per_second;
        if (a.mode != b.mode) return a.mode == LLAMA_STORAGE_UNBUFFERED;
        if (a.queue_depth != b.queue_depth) return a.queue_depth > b.queue_depth;
        return a.block_bytes > b.block_bytes;
    });
    for (std::size_t i = 0; i < std::min<std::size_t>(3, ranked.size()); ++i) add(ranked[i]);

    for (uint32_t mode : {uint32_t(LLAMA_STORAGE_UNBUFFERED), uint32_t(LLAMA_STORAGE_BUFFERED)}) {
        const llama_storage_tuning * best = nullptr;
        const llama_storage_tuning * endpoint = nullptr;
        for (const auto & candidate : ranked) {
            if (candidate.mode != mode) continue;
            if (!best || candidate.bytes_per_second > best->bytes_per_second) best = &candidate;
            // Keep the outer sweep's largest valid block/depth endpoint in each mode.
            if (!endpoint || candidate.queue_depth > endpoint->queue_depth ||
                    (candidate.queue_depth == endpoint->queue_depth && candidate.block_bytes > endpoint->block_bytes)) {
                endpoint = &candidate;
            }
        }
        if (best) add(*best);
        if (endpoint) add(*endpoint);
    }
    return finalists;
}

inline const llama_storage_tuning * choose_read_median(const std::vector<llama_storage_tuning> & medians) {
    double best_rate = 0;
    for (const auto & candidate : medians) if (std::isfinite(candidate.bytes_per_second)) best_rate = std::max(best_rate, candidate.bytes_per_second);
    if (!(best_rate > 0)) return nullptr;

    const llama_storage_tuning * chosen = nullptr;
    for (const auto & candidate : medians) {
        if (!std::isfinite(candidate.bytes_per_second) || candidate.bytes_per_second < best_rate * 0.97) continue;
        if (!chosen ||
                (candidate.mode == LLAMA_STORAGE_UNBUFFERED && chosen->mode != LLAMA_STORAGE_UNBUFFERED) ||
                (candidate.mode == chosen->mode && candidate.queue_depth > chosen->queue_depth) ||
                (candidate.mode == chosen->mode && candidate.queue_depth == chosen->queue_depth && candidate.block_bytes > chosen->block_bytes) ||
                (candidate.mode == chosen->mode && candidate.queue_depth == chosen->queue_depth && candidate.block_bytes == chosen->block_bytes && candidate.bytes_per_second > chosen->bytes_per_second)) {
            chosen = &candidate;
        }
    }
    return chosen;
}

} // namespace llama_storage_calibration_policy

#endif
