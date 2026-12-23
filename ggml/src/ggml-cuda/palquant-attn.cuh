#pragma once
// 1117 - host launcher for the mixed-format attention score kernel.
//
// The caller supplies host-side buffers (query, K payload, header words and the
// score output); the launcher owns the device buffers, the launch configuration,
// the error check and the cleanup. It returns false on any failure, so the
// caller can keep its default path unchanged.
//
// A graph node opts in with the magic in op_params[0] (see fattn.cu); no
// ordinary graph sets it.

#include <hip/hip_runtime.h>

#include <cstddef>

constexpr int PALQUANT_ATTN_MAGIC = 0x50414C51; // "PALQ"

bool palquant_attn_score_launch(
        const float * query, const unsigned char * k_payload, const int * header,
        float * scores, int n_blocks, int head_dim, hipStream_t stream);
