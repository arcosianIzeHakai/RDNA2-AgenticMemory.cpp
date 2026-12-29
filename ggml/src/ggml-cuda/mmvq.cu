#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_PQ2_0:   return vec_dot_pq2_0_q8_1;
        case GGML_TYPE_PTQ1_0:  return vec_dot_ptq1_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q6_0:    return vec_dot_q6_0_q8_1;
        case GGML_TYPE_Q6_1:    return vec_dot_q6_1_q8_1;
        case GGML_TYPE_Q3_0:    return vec_dot_q3_0_q8_1;
        case GGML_TYPE_Q3_1:    return vec_dot_q3_1_q8_1;
        case GGML_TYPE_Q2_0S:    return vec_dot_q2_0s_q8_1;
        case GGML_TYPE_Q2_1:    return vec_dot_q2_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:
#if defined(RDNA3_0) || defined(RDNA3_5) || defined(RDNA4)
            return vec_dot_q4_K_q8_1_vdr4;
#else
            return vec_dot_q4_K_q8_1;
#endif
        case GGML_TYPE_Q5_K:
#if defined(RDNA3_0) || defined(RDNA3_5) || defined(RDNA4)
            return vec_dot_q5_K_q8_1_vdr4;
#else
            return vec_dot_q5_K_q8_1;
#endif
        case GGML_TYPE_Q6_K:
#if defined(RDNA3_0) || defined(RDNA3_5) || defined(RDNA4)
            return vec_dot_q6_K_q8_1_vdr2;
#else
            return vec_dot_q6_K_q8_1;
#endif
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q6_0:    return VDR_Q6_0_Q8_1_MMVQ;
        case GGML_TYPE_Q6_1:    return VDR_Q6_1_Q8_1_MMVQ;
        case GGML_TYPE_Q3_0:    return VDR_Q3_0_Q8_1_MMVQ;
        case GGML_TYPE_Q3_1:    return VDR_Q3_1_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0S:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_1:    return VDR_Q2_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_PQ2_0: return VDR_PQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_PTQ1_0: return VDR_PTQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:  return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:  return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_5,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q6_0:    return 5;
        case GGML_TYPE_Q6_1:    return 5;
        case GGML_TYPE_Q3_0:    return 5;
        case GGML_TYPE_Q3_1:    return 5;
        case GGML_TYPE_Q2_0S:    return 5;
        case GGML_TYPE_Q2_1:    return 5;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 7;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q6_0:    return 6;
        case GGML_TYPE_Q6_1:    return 6;
        case GGML_TYPE_Q3_0:    return 6;
        case GGML_TYPE_Q3_1:    return 6;
        case GGML_TYPE_Q2_0S:    return 6;
        case GGML_TYPE_Q2_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
#if !defined(GGML_USE_HIP)
    if (type == GGML_TYPE_PTQ1_0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) {
        return ne11 <= 7;
    }
#endif
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

#ifndef GGML_RDNA2_MMVQ_IQ_WIDE
#define GGML_RDNA2_MMVQ_IQ_WIDE 0
#endif
#ifndef GGML_RDNA2_MMVQ_IQ_HOIST_B1
#define GGML_RDNA2_MMVQ_IQ_HOIST_B1 1
#endif
#ifndef GGML_RDNA2_MMVQ_RPB2
#define GGML_RDNA2_MMVQ_RPB2 1
#endif

static constexpr __host__ __device__ bool mmvq_rdna2_simple_or_k(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ bool mmvq_rdna2_iq_bitpar(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q6_0:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q6_0:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_5) {
        // gfx1151 (Strix Halo iGPU): nwarps=1 (the RDNA2 table) underutilizes the
        // wave32 datapath on the large-K decode matmuls; nwarps=8 (the RDNA3_0
        // table) over-parallelizes the small ones. Swept 2025-08: nwarps=2 wins
        // (~+0.6% decode on Qwen3.6-35B-A3B Q8_0), nwarps=4 regresses.
        // Apply to the whole mmvq range (ncols_dst 1..8), not just decode: the
        // speculative verify batch (n_draft+1 tokens) must use the same nwarps
        // as decode so its per-row dot-product accumulation is bit-identical.
        if (ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
            switch (type) {
                case GGML_TYPE_Q8_0:
                    return 2;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_PQ2_0:
                    return generic + generic / 2;
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        if (ncols_dst == 1) {
            if (!small_k && halve_iters &&
                    (mmvq_rdna2_simple_or_k(type) || (GGML_RDNA2_MMVQ_IQ_WIDE && mmvq_rdna2_iq_bitpar(type)))) {
                return 4;
            }
            return 2;
        }
        if (ncols_dst >= 2 && ncols_dst <= 4) {
            return mmvq_rdna2_simple_or_k(type) ? 4 : 2;
        }
        return (ncols_dst >= 5 && ncols_dst <= 8) ? 2 : 1;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        if (ncols_dst == 1) {
            return small_k ? nwarps : ((GGML_RDNA2_MMVQ_RPB2 && mmvq_rdna2_simple_or_k(type)) ? 2 : 1);
        }
        return (ncols_dst >= 2 && ncols_dst <= 8) ? 2 : 1;
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

#ifndef GGML_RDNA2_IQ_LDS_MIN_NCOLS
#define GGML_RDNA2_IQ_LDS_MIN_NCOLS 2
#endif
#ifndef GGML_RDNA2_MMVQ_FUSE_MAX_NCOLS
#define GGML_RDNA2_MMVQ_FUSE_MAX_NCOLS 1
#endif
#ifndef GGML_RDNA2_MMVQ_Q8_CACHE
#define GGML_RDNA2_MMVQ_Q8_CACHE 1
#endif
#ifndef GGML_RDNA2_MMVQ_HOIST
#define GGML_RDNA2_MMVQ_HOIST 1
#endif
#ifndef GGML_RDNA2_HALVE_ITERS_FACTOR
#define GGML_RDNA2_HALVE_ITERS_FACTOR 6
#endif
#ifndef GGML_RDNA2_MALL_SLC
#define GGML_RDNA2_MALL_SLC 1
#endif
#ifndef GGML_RDNA2_MALL_MIN_BYTES
#define GGML_RDNA2_MALL_MIN_BYTES (110ull * 1024 * 1024)
#endif
// Runtime gate for the Infinity Cache non-temporal weight loads (roadmap 1234).
// Measured on gfx1030; GGML_CUDA_RDNA2_MALL=0/1 overrides the built-in default.
#ifndef GGML_RDNA2_MALL_DEFAULT
#define GGML_RDNA2_MALL_DEFAULT 0
#endif

#if defined(GGML_USE_HIP) && GGML_RDNA2_MALL_SLC
static __device__ __forceinline__ int nt_int_b2(const void * x, const int i32) {
    const uint16_t * x16 = (const uint16_t *) x;
    const uint32_t lo = __builtin_nontemporal_load(x16 + 2 * i32 + 0);
    const uint32_t hi = __builtin_nontemporal_load(x16 + 2 * i32 + 1);
    return (int) (lo | (hi << 16));
}

static __device__ __forceinline__ int nt_int_b4(const void * x, const int i32) {
    return __builtin_nontemporal_load(((const int *) x) + i32);
}

static __device__ __forceinline__ half2 nt_half2(const half2 * p) {
    const uint32_t raw = __builtin_nontemporal_load((const uint32_t *) p);
    half2 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
}

static __device__ __forceinline__ float nt_half_to_float(const half * p) {
    const uint16_t raw = __builtin_nontemporal_load((const uint16_t *) p);
    half h;
    memcpy(&h, &raw, sizeof(h));
    return __half2float(h);
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1_nt(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = nt_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }
    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, nt_half_to_float(&bq8_0->d), __low2half(bq8_1->ds));
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_nt(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;
    int v[2], u[2*QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2) % 4));
    v[0] = nt_int_b4(q4, 0);
    v[1] = nt_int_b4(q4, 4);

    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = __builtin_nontemporal_load(scales + jm + 0);
    const uint32_t s2 = __builtin_nontemporal_load(scales + jm + 2);
    const uint32_t s4 = __builtin_nontemporal_load(scales + jm + 4);
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *) bq8i->qs + ((iqs/2) % 4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, nt_half2(&bq4_K->dm), d8);
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_nt(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;
    int vl[2], vh[2], u[2*QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2) % 4));
    const int * qh = (const int *) (bq5_K->qh + 4 * ((iqs/2) % 4));
    vl[0] = nt_int_b4(ql, 0);
    vl[1] = nt_int_b4(ql, 4);
    vh[0] = nt_int_b4(qh, 0) >> bq8_offset;
    vh[1] = nt_int_b4(qh, 4) >> bq8_offset;

    const uint16_t * scales = (const uint16_t *) bq5_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = __builtin_nontemporal_load(scales + jm + 0);
    const uint32_t s2 = __builtin_nontemporal_load(scales + jm + 2);
    const uint32_t s4 = __builtin_nontemporal_load(scales + jm + 4);
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *) bq8i->qs + ((iqs/2) % 4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, nt_half2(&bq5_K->dm), d8);
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1_nt(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
    int vl[VDR_Q6_K_Q8_1_MMVQ], vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = nt_int_b2(bq6_K->ql, iqs + j);
        vh[j] = nt_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
    }
    const int32_t sc_lo = nt_int_b2(bq6_K->scales + scale_offset, 0);
    const int32_t sc_hi = nt_int_b2(bq6_K->scales + scale_offset, 1);
    int8_t scales[8];
    memcpy(scales + 0, &sc_lo, 4);
    memcpy(scales + 4, &sc_hi, 4);
    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            u[VDR_Q6_K_Q8_1_MMVQ*i + j] = get_int_b4(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1 + j);
        }
        d8[i] = __low2float(bq8_1[bq8_offset + 2*i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, nt_half_to_float(&bq6_K->d), d8);
}

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1_nt(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;
    const int2 q3_packed = make_int2(nt_int_b2(bq3->qs, iqs), nt_int_b2(bq3->qs, iqs + 1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = nt_int_b2(bq3->qs, QK_K/16 + iqs/2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = make_uint2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t s8 = ggml_cuda_ksigns_byte(aux32 >> (7*l0/2));
        const int grid_l = ggml_cuda_iq_negate4(grid_pos.x, s8);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int grid_h = ggml_cuda_iq_negate4(grid_pos.y, s8 >> 4);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    return nt_half_to_float(&bq3->d) * __low2float(bq8_1[iqs/2].ds) * sumi;
}
#endif

#undef GGML_RDNA2_IQ_LDS_MMVQ
#define GGML_RDNA2_IQ_LDS_MMVQ 1

#if defined(GGML_USE_HIP) && GGML_RDNA2_MMVQ_HOIST
// Fused B=1 Q4_K / Q5_K dot helpers that reuse preloaded u/d8/dot2 across vx and vgate.
static __device__ __forceinline__ float mmvq_dot_q4k_with_y(
        const void * __restrict__ vbq, const int kbx, const int kqs,
        const int (&u)[4], const float (&d8)[2], const int (&dot2)[2]) {
    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;
    const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
    const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * ((kqs/2) % 4));
    const int v0 = q4[0];
    const int v1 = q4[4];

    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int k = 0; k < QR4_K; ++k) {
        const int v0i = (v0 >> (4*k)) & 0x0F0F0F0F;
        const int v1i = (v1 >> (4*k)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2*k+1], ggml_cuda_dp4a(v0i, u[2*k+0], 0));
        sumf_d += d8[k] * (dot1 * sc[k]);
        sumf_m += d8[k] * (dot2[k] * m[k]);
    }
    const float2 dm4f = __half22float2(bq4_K->dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

static __device__ __forceinline__ float mmvq_dot_q5k_with_y(
        const void * __restrict__ vbq, const int kbx, const int kqs,
        const int (&u)[4], const float (&d8)[2], const int (&dot2)[2]) {
    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;
    const int bq8_offset = QR5_K * ((kqs/2) / (QI8_1/2));
    const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * ((kqs/2) % 4));
    const int * qh = (const int *) (bq5_K->qh + 4 * ((kqs/2) % 4));
    const int vl0 = ql[0], vl1 = ql[4];
    const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;

    const uint16_t * scales = (const uint16_t *) bq5_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int k = 0; k < QR5_K; ++k) {
        const int v0i = ((vl0 >> (4*k)) & 0x0F0F0F0F) | (((vh0 >> k) << 4) & 0x10101010);
        const int v1i = ((vl1 >> (4*k)) & 0x0F0F0F0F) | (((vh1 >> k) << 4) & 0x10101010);
        const int dot1 = ggml_cuda_dp4a(v0i, u[2*k+0], ggml_cuda_dp4a(v1i, u[2*k+1], 0));
        sumf_d += d8[k] * (dot1 * sc[k]);
        sumf_m += d8[k] * (dot2[k] * m[k]);
    }
    const float2 dm5f = __half22float2(bq5_K->dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

#if defined(GGML_USE_HIP) && GGML_RDNA2_MMVQ_IQ_HOIST_B1
static __device__ __forceinline__ float mmvq_dot_iq3xxs_with_y(
        const void * __restrict__ vbq, const int kbx, const int iqs,
        const int (&u)[8], const float d8, const uint32_t * __restrict__ lut) {
    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = make_uint2(lut[q3[l0 + 0]], lut[q3[l0 + 1]]);
        const uint32_t s8     = ggml_cuda_ksigns_byte(aux32 >> (7*l0/2));
        const int      grid_l = ggml_cuda_iq_negate4(grid_pos.x, s8);
        const int      grid_h = ggml_cuda_iq_negate4(grid_pos.y, s8 >> 4);
        sumi = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi);
        sumi = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    const float d = __half2float(bq3->d) * d8;
    return d * sumi;
}
#endif

template <ggml_type type>
static constexpr __device__ bool mmvq_supports_weight_hoist() {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}
#endif

template <ggml_type type>
struct mmvq_iq_lut_storage {
    struct empty_t {};
    using elem_t = empty_t;
    static constexpr int n_elems = 0;
    static constexpr int shmem_elems = 1;
};

#if defined(GGML_USE_HIP) && GGML_RDNA2_IQ_LDS_MMVQ
template <> struct mmvq_iq_lut_storage<GGML_TYPE_IQ3_XXS> {
    using elem_t = uint32_t;
    static constexpr int n_elems = 256;
    static constexpr int shmem_elems = 256;
    static __device__ __forceinline__ const uint32_t * src() { return iq3xxs_grid; }
};
template <> struct mmvq_iq_lut_storage<GGML_TYPE_IQ3_S> {
    using elem_t = uint32_t;
    static constexpr int n_elems = 512;
    static constexpr int shmem_elems = 512;
    static __device__ __forceinline__ const uint32_t * src() { return iq3s_grid; }
};
template <> struct mmvq_iq_lut_storage<GGML_TYPE_IQ2_XXS> {
    using elem_t = uint64_t;
    static constexpr int n_elems = 256;
    static constexpr int shmem_elems = 256;
    static __device__ __forceinline__ const uint64_t * src() { return iq2xxs_grid; }
};
template <> struct mmvq_iq_lut_storage<GGML_TYPE_IQ2_XS> {
    using elem_t = uint64_t;
    static constexpr int n_elems = 512;
    static constexpr int shmem_elems = 512;
    static __device__ __forceinline__ const uint64_t * src() { return iq2xs_grid; }
};
#if GGML_RDNA2_IQ2S_LDS_MMVQ
template <> struct mmvq_iq_lut_storage<GGML_TYPE_IQ2_S> {
    using elem_t = uint64_t;
    static constexpr int n_elems = 1024;
    static constexpr int shmem_elems = 1024;
    static __device__ __forceinline__ const uint64_t * src() { return iq2s_grid; }
};
#endif
#endif

// [TAG_ACTIVATION_SPARSITY] block visits of the sparse mmvq path, read back by the host
static bool ggml_cuda_sparsity_stats_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_SPARSITY_STATS");
        return s != nullptr && atoi(s) != 0;
    }();
    return enabled;
}

// [skipped, total] counters in device memory, zeroed once and read back after each
// uncaptured sparse op when stats are on. Graph capture keeps accumulating them.
static unsigned long long * ggml_cuda_sparsity_counters() {
    static unsigned long long * counters = [] {
        unsigned long long * ptr = nullptr;
        if (cudaMalloc(&ptr, 2 * sizeof(unsigned long long)) != cudaSuccess) {
            return (unsigned long long *) nullptr;
        }
        cudaMemset(ptr, 0, 2 * sizeof(unsigned long long));
        return ptr;
    }();
    return counters;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool separate_inputs = false, bool stream_slc = false, bool has_sparsity = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t nrows_x, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
                dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const block_q8_1 * ygate = y;
    if constexpr (separate_inputs) {
        static_assert(has_fusion, "separate gate input requires fused gate");
        ygate = (const block_q8_1 *) fusion.gate_input;
    }
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    constexpr int iq_lut_elems = ncols_dst >= GGML_RDNA2_IQ_LDS_MIN_NCOLS ? mmvq_iq_lut_storage<type>::n_elems : 0;
    __shared__ typename mmvq_iq_lut_storage<type>::elem_t iq_lut[iq_lut_elems > 0 ? mmvq_iq_lut_storage<type>::shmem_elems : 1];
    if constexpr (iq_lut_elems > 0) {
        const auto * __restrict__ src_lut = mmvq_iq_lut_storage<type>::src();
        for (int idx = tid; idx < iq_lut_elems; idx += nwarps * warp_size) {
            iq_lut[idx] = src_lut[idx];
        }
        __syncthreads();
    }

    auto call_vec_dot = [&](const void * __restrict__ w, const block_q8_1 * __restrict__ y_blk, const int kbx_idx, const int iqs_idx) -> float {
#if defined(GGML_USE_HIP) && GGML_RDNA2_MALL_SLC
        if constexpr (stream_slc && ncols_dst == 1) {
            if constexpr (type == GGML_TYPE_Q4_K) {
                return vec_dot_q4_K_q8_1_nt(w, y_blk, kbx_idx, iqs_idx);
            } else if constexpr (type == GGML_TYPE_Q5_K) {
                return vec_dot_q5_K_q8_1_nt(w, y_blk, kbx_idx, iqs_idx);
            } else if constexpr (type == GGML_TYPE_Q6_K) {
                return vec_dot_q6_K_q8_1_nt(w, y_blk, kbx_idx, iqs_idx);
            } else if constexpr (type == GGML_TYPE_Q8_0) {
                return vec_dot_q8_0_q8_1_nt(w, y_blk, kbx_idx, iqs_idx);
            } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
                return vec_dot_iq3_xxs_q8_1_nt(w, y_blk, kbx_idx, iqs_idx);
            }
        }
#endif
        if constexpr (iq_lut_elems > 0 && type == GGML_TYPE_IQ3_XXS) {
            return vec_dot_iq3_xxs_q8_1_lut(w, y_blk, kbx_idx, iqs_idx, iq_lut);
        } else if constexpr (iq_lut_elems > 0 && type == GGML_TYPE_IQ3_S) {
            return vec_dot_iq3_s_q8_1_lut(w, y_blk, kbx_idx, iqs_idx, iq_lut);
        } else if constexpr (iq_lut_elems > 0 && type == GGML_TYPE_IQ2_XXS) {
            return vec_dot_iq2_xxs_q8_1_lut(w, y_blk, kbx_idx, iqs_idx, (const uint2 *) iq_lut);
        } else if constexpr (iq_lut_elems > 0 && type == GGML_TYPE_IQ2_XS) {
            return vec_dot_iq2_xs_q8_1_lut(w, y_blk, kbx_idx, iqs_idx, (const uint2 *) iq_lut);
        } else if constexpr (iq_lut_elems > 0 && type == GGML_TYPE_IQ2_S) {
            return vec_dot_iq2_s_q8_1_lut(w, y_blk, kbx_idx, iqs_idx, iq_lut);
        } else {
            return vec_dot_q_cuda(w, y_blk, kbx_idx, iqs_idx);
        }
    };
    if constexpr (iq_lut_elems > 0) {
        GGML_UNUSED(vec_dot_q_cuda);
    }

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // [TAG_ACTIVATION_SPARSITY] skip a block whose activations are all below the threshold.
        // Every thread of a kbx group sees the same y block, so the decision is uniform per group.
        if constexpr (has_sparsity && ncols_dst == 1 && type == GGML_TYPE_Q8_0 && !has_fusion && !separate_inputs) {
            if (fusion.sparsity > 0.0f && ids == nullptr) {
                const block_q8_1 * yb = &y[kby];
                const float d = __low2float(yb->ds);
                int amax = 0;
#pragma unroll
                for (int i = 0; i < QK8_1; ++i) {
                    const int v = (int) yb->qs[i];
                    amax = v < 0 ? (amax > -v ? amax : -v) : (amax > v ? amax : v);
                }
                const bool leader = tid % (qi/vdr) == 0;
                if (leader && fusion.sparsity_counters) {
                    atomicAdd(&fusion.sparsity_counters[1], 1ull);
                }
                if (d * amax < fusion.sparsity) {
                    if (leader && fusion.sparsity_counters) {
                        atomicAdd(&fusion.sparsity_counters[0], 1ull);
                    }
                    continue;
                }
            }
        }

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif
#if !defined(GGML_USE_HIP)
        // PTQ1_0 decodes a whole 128-wide block of trits at once, so a few columns can share that decode.
        if constexpr (type == GGML_TYPE_PTQ1_0 && ncols_dst > 1 && ncols_dst <= 3) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if (uint32_t(row0 + i) >= nrows_x) {
                    continue;
                }
                float dots[ncols_dst];
                vec_dot_ptq1_0_q8_1_multi<ncols_dst>(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, stride_col_y, dots);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) tmp[j][i] += dots[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        vec_dot_ptq1_0_q8_1_multi<ncols_dst>(vgate, &ygate[kby], kbx_offset + i*stride_row_x + kbx, kqs, stride_col_y, dots);
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) tmp_gate[j][i] += dots[j];
                    }
                }
            }
        } else
#endif
        {

#if defined(GGML_USE_HIP) && GGML_RDNA2_MMVQ_HOIST
        if constexpr (!stream_slc && has_fusion && ncols_dst == 1 && rows_per_cuda_block == 1 &&
                      (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            if (use_gate) {
                const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
                const int q8_sub_off = (kqs/2) % 4;
                int   u[4];
                float d8[2];
                int   dot2[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const block_q8_1 * bq8i = &ygate[kby] + bq8_offset + k;
                    d8[k] = __low2float(bq8i->ds);
                    const int * q8 = (const int *) bq8i->qs + q8_sub_off;
                    u[2*k+0] = q8[0];
                    u[2*k+1] = q8[4];
                    dot2[k]  = ggml_cuda_dp4a(0x01010101, u[2*k+1], ggml_cuda_dp4a(0x01010101, u[2*k+0], 0));
                }
                if constexpr (type == GGML_TYPE_Q4_K) {
                    tmp[0][0]      += mmvq_dot_q4k_with_y(vx,    kbx_offset + kbx, kqs, u, d8, dot2);
                    tmp_gate[0][0] += mmvq_dot_q4k_with_y(vgate, kbx_offset + kbx, kqs, u, d8, dot2);
                } else {
                    tmp[0][0]      += mmvq_dot_q5k_with_y(vx,    kbx_offset + kbx, kqs, u, d8, dot2);
                    tmp_gate[0][0] += mmvq_dot_q5k_with_y(vgate, kbx_offset + kbx, kqs, u, d8, dot2);
                }
                continue;
            }
        }
#if GGML_RDNA2_MMVQ_IQ_HOIST_B1
        if constexpr (!stream_slc && has_fusion && ncols_dst == 1 && rows_per_cuda_block == 1 &&
                      type == GGML_TYPE_IQ3_XXS) {
            if (use_gate) {
                const block_q8_1 * bq8_i = &ygate[kby] + kqs/2;
                const float d8 = __low2float(bq8_i->ds);
                int u[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    u[l] = get_int_b4(bq8_i->qs, l);
                }
                const uint32_t * lut_ptr = [&]() -> const uint32_t * {
                    if constexpr (iq_lut_elems > 0) { return iq_lut; } else { return iq3xxs_grid; }
                }();
                tmp[0][0]      += mmvq_dot_iq3xxs_with_y(vx,    kbx_offset + kbx, kqs, u, d8, lut_ptr);
                tmp_gate[0][0] += mmvq_dot_iq3xxs_with_y(vgate, kbx_offset + kbx, kqs, u, d8, lut_ptr);
                continue;
            }
        }
#endif

        if constexpr (!has_fusion && ncols_dst >= 2 && mmvq_supports_weight_hoist<type>()) {
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
                const int q8_sub_off = (kqs/2) % 4;
                const int jj = bq8_offset / 2;
                const int jm = jj & 1;
                const uint32_t hi = (uint32_t) -(int32_t) (jj >= 2);
                constexpr int y_cache_cols = ncols_dst <= 4 ? ncols_dst : 1;
                float d8_j[y_cache_cols][2];
                int   dot2_j[y_cache_cols][2];
                int   u0_j[y_cache_cols][2];
                int   u1_j[y_cache_cols][2];
                if constexpr (ncols_dst <= 4) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const block_q8_1 * bq8i = &y[j*stride_col_y + kby] + bq8_offset + k;
                            d8_j[j][k]   = __low2float(bq8i->ds);
                            const int * q8 = (const int *) bq8i->qs + q8_sub_off;
                            u0_j[j][k]   = q8[0];
                            u1_j[j][k]   = q8[4];
                            dot2_j[j][k] = ggml_cuda_dp4a(0x01010101, q8[4], ggml_cuda_dp4a(0x01010101, q8[0], 0));
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const int row_kbx = kbx_offset + i*stride_row_x + kbx;
                    int vw[4];
                    const uint16_t * scales_ptr;
                    half2 dm;
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        const block_q4_K * bq4_K = (const block_q4_K *) vx + row_kbx;
                        const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * q8_sub_off);
                        const int q4_0 = q4[0], q4_1 = q4[4];
                        vw[0] = (q4_0 >> 0) & 0x0F0F0F0F;
                        vw[1] = (q4_1 >> 0) & 0x0F0F0F0F;
                        vw[2] = (q4_0 >> 4) & 0x0F0F0F0F;
                        vw[3] = (q4_1 >> 4) & 0x0F0F0F0F;
                        scales_ptr = (const uint16_t *) bq4_K->scales;
                        dm = bq4_K->dm;
                    } else {
                        const block_q5_K * bq5_K = (const block_q5_K *) vx + row_kbx;
                        const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * q8_sub_off);
                        const int * qh = (const int *) (bq5_K->qh + 4 * q8_sub_off);
                        const int vl0 = ql[0], vl1 = ql[4];
                        const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
                        vw[0] = ((vl0 >> 0) & 0x0F0F0F0F) | (((vh0 >> 0) << 4) & 0x10101010);
                        vw[1] = ((vl1 >> 0) & 0x0F0F0F0F) | (((vh1 >> 0) << 4) & 0x10101010);
                        vw[2] = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
                        vw[3] = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
                        scales_ptr = (const uint16_t *) bq5_K->scales;
                        dm = bq5_K->dm;
                    }
                    const uint32_t s0 = scales_ptr[jm + 0];
                    const uint32_t s2 = scales_ptr[jm + 2];
                    const uint32_t s4 = scales_ptr[jm + 4];
                    uint16_t aux[2];
                    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
                    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
                    const uint8_t * sc = (const uint8_t *) aux;
                    const uint8_t * m  = sc + 2;
                    const float2 dmf = __half22float2(dm);

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        float sumf_d = 0.0f;
                        float sumf_m = 0.0f;
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            int uu0, uu1, dt2;
                            float dd8;
                            if constexpr (ncols_dst <= 4) {
                                uu0 = u0_j[j][k];
                                uu1 = u1_j[j][k];
                                dt2 = dot2_j[j][k];
                                dd8 = d8_j[j][k];
                            } else {
                                const block_q8_1 * bq8i = &y[j*stride_col_y + kby] + bq8_offset + k;
                                dd8 = __low2float(bq8i->ds);
                                const int * q8 = (const int *) bq8i->qs + q8_sub_off;
                                uu0 = q8[0];
                                uu1 = q8[4];
                                dt2 = ggml_cuda_dp4a(0x01010101, uu1, ggml_cuda_dp4a(0x01010101, uu0, 0));
                            }
                            const int dot1 = ggml_cuda_dp4a(vw[2*k+1], uu1, ggml_cuda_dp4a(vw[2*k+0], uu0, 0));
                            sumf_d += dd8 * (dot1 * sc[k]);
                            sumf_m += dd8 * (dt2 * m[k]);
                        }
                        tmp[j][i] += dmf.x * sumf_d - dmf.y * sumf_m;
                    }
                }
                continue;
            } else if constexpr (type == GGML_TYPE_Q6_K) {
                const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/4);
                const int scale_offset = (QI6_K/4) * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/8);
                const int vh_shift     = 2 * ((kqs % (QI6_K/2)) / (QI6_K/4));
                const int u_sub        = kqs % QI8_1;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const block_q6_K * bq6_K = (const block_q6_K *) vx + (kbx_offset + i*stride_row_x + kbx);
                    const int vl0 = get_int_b2(bq6_K->ql, kqs + 0);
                    const int vl1 = get_int_b2(bq6_K->ql, kqs + 1);
                    const int vh_off = (QI6_K/4) * (kqs / (QI6_K/2)) + kqs % (QI6_K/4);
                    const int vh0 = get_int_b2(bq6_K->qh, vh_off + 0) >> vh_shift;
                    const int vh1 = get_int_b2(bq6_K->qh, vh_off + 1) >> vh_shift;
                    const int8_t * scales = bq6_K->scales + scale_offset;
                    const int   sc0 = scales[0];
                    const int   sc1 = scales[4];
                    const float d6  = bq6_K->d;
                    const int   v00 = ((vl0 >> 0) & 0x0F0F0F0F) | (((vh0 >> 0) << 4) & 0x30303030);
                    const int   v01 = ((vl1 >> 0) & 0x0F0F0F0F) | (((vh1 >> 0) << 4) & 0x30303030);
                    const int   v10 = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 4) << 4) & 0x30303030);
                    const int   v11 = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 4) << 4) & 0x30303030);
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 * y_col = &y[j*stride_col_y + kby];
                        const int u00 = get_int_b4(y_col[bq8_offset + 0].qs, u_sub + 0);
                        const int u01 = get_int_b4(y_col[bq8_offset + 0].qs, u_sub + 1);
                        const float d80 = __low2float(y_col[bq8_offset + 0].ds);
                        int sumi0 = ggml_cuda_dp4a(v00, u00, 0);
                        sumi0 = ggml_cuda_dp4a(0xE0E0E0E0, u00, sumi0);
                        sumi0 = ggml_cuda_dp4a(v01, u01, sumi0);
                        sumi0 = ggml_cuda_dp4a(0xE0E0E0E0, u01, sumi0);

                        const int u10 = get_int_b4(y_col[bq8_offset + 2].qs, u_sub + 0);
                        const int u11 = get_int_b4(y_col[bq8_offset + 2].qs, u_sub + 1);
                        const float d81 = __low2float(y_col[bq8_offset + 2].ds);
                        int sumi1 = ggml_cuda_dp4a(v10, u10, 0);
                        sumi1 = ggml_cuda_dp4a(0xE0E0E0E0, u10, sumi1);
                        sumi1 = ggml_cuda_dp4a(v11, u11, sumi1);
                        sumi1 = ggml_cuda_dp4a(0xE0E0E0E0, u11, sumi1);

                        tmp[j][i] += d6 * (d80 * (sumi0 * sc0) + d81 * (sumi1 * sc1));
                    }
                }
                continue;
            } else if constexpr (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                                 type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const int row_kbx = kbx_offset + i*stride_row_x + kbx;
                    int wg[8];
                    int ls0 = 0, ls1 = 0;
                    float d_blk = 0.0f;
                    if constexpr (type == GGML_TYPE_IQ3_XXS) {
                        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vx + row_kbx;
                        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
                        const uint8_t * q3 = (const uint8_t *) &q3_packed;
                        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + kqs/2);
                        const uint32_t * lut_ptr = [&]() -> const uint32_t * {
                            if constexpr (iq_lut_elems > 0) { return iq_lut; } else { return iq3xxs_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = make_uint2(lut_ptr[q3[l0 + 0]], lut_ptr[q3[l0 + 1]]);
                            const uint32_t s8 = ggml_cuda_ksigns_byte(aux32 >> (7*l0/2));
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = aux32 >> 28;
                        d_blk = __half2float(bq3->d);
                    } else if constexpr (type == GGML_TYPE_IQ3_S) {
                        const block_iq3_s * bq3 = (const block_iq3_s *) vx + row_kbx;
                        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
                        const uint8_t * qs = (const uint8_t *) &qs_packed;
                        const int qh = bq3->qh[kqs/2];
                        const int signs_packed_32 = get_int_b2(bq3->signs, kqs/2);
                        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
                        const uint32_t * lut_ptr = [&]() -> const uint32_t * {
                            if constexpr (iq_lut_elems > 0) { return iq_lut; } else { return iq3s_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = make_uint2(
                                lut_ptr[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                lut_ptr[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
                            const uint32_t s8 = signs_packed_8[l0/2];
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = 1 + 2 * ((bq3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
                        d_blk = __half2float(bq3->d);
                    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
                        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vx + row_kbx;
                        const int q2 = get_int_b2(bq2->qs, kqs);
                        const uint8_t * aux8 = (const uint8_t *) &q2;
                        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
                        const uint2 * lut_ptr = [&]() -> const uint2 * {
                            if constexpr (iq_lut_elems > 0) { return (const uint2 *) iq_lut; } else { return (const uint2 *) iq2xxs_grid; }
                        }();
#pragma unroll
                        for (int k0 = 0; k0 < 8; k0 += 2) {
                            const uint2 gp = lut_ptr[aux8[k0/2]];
                            const uint32_t s8 = ggml_cuda_ksigns_byte(aux32 >> (7 * k0 / 2));
                            wg[k0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[k0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = (aux32 >> 27) | 1;
                        d_blk = __half2float(bq2->d);
                    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
                        const block_iq2_xs * bq2 = (const block_iq2_xs *) vx + row_kbx;
                        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
                        const uint16_t * q2 = (const uint16_t *) &q2_packed;
                        const uint2 * lut_ptr = [&]() -> const uint2 * {
                            if constexpr (iq_lut_elems > 0) { return (const uint2 *) iq_lut; } else { return (const uint2 *) iq2xs_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = lut_ptr[q2[l0/2] & 0x1FF];
                            const uint32_t s8 = ggml_cuda_ksigns_byte(q2[l0/2] >> 9);
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = bq2->scales[kqs/2] & 0x0F;
                        ls1   = bq2->scales[kqs/2] >> 4;
                        d_blk = __half2float(bq2->d);
                    } else { // GGML_TYPE_IQ2_S
                        const block_iq2_s * bq2 = (const block_iq2_s *) vx + row_kbx;
                        const int qs_packed = get_int_b2(bq2->qs, kqs/2);
                        const uint8_t * qs = (const uint8_t *) &qs_packed;
                        const int qh = bq2->qh[kqs/2];
                        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + kqs/2);
                        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
                        const uint2 * lut_ptr = [&]() -> const uint2 * {
                            if constexpr (iq_lut_elems > 0) { return (const uint2 *) iq_lut; } else { return (const uint2 *) iq2s_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = lut_ptr[qs[l0/2] | ((qh << (8-l0)) & 0x300)];
                            const uint32_t s8 = signs_packed_8[l0/2];
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = bq2->scales[kqs/2] & 0x0F;
                        ls1   = bq2->scales[kqs/2] >> 4;
                        d_blk = __half2float(bq2->d);
                    }

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 & yq = y[j*stride_col_y + kby + kqs/2];
                        int sumi0 = 0;
                        int sumi1 = 0;
                        if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi0 = ggml_cuda_dp4a(wg[l + 0], get_int_b4(yq.qs, l + 0), sumi0);
                                sumi1 = ggml_cuda_dp4a(wg[l + 4], get_int_b4(yq.qs, l + 4), sumi1);
                            }
                            const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
                            tmp[j][i] += d_blk * __low2float(yq.ds) * sumi;
                        } else {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                sumi0 = ggml_cuda_dp4a(wg[l], get_int_b4(yq.qs, l), sumi0);
                            }
                            int sumi = sumi0;
                            if constexpr (type == GGML_TYPE_IQ3_XXS) {
                                sumi = (ls0*sumi + sumi/2)/2;
                            } else if constexpr (type == GGML_TYPE_IQ3_S) {
                                sumi *= ls0;
                            } else { // GGML_TYPE_IQ2_XXS
                                sumi = sumi * ls0 / 8;
                            }
                            tmp[j][i] += d_blk * __low2float(yq.ds) * sumi;
                        }
                    }
                }
                continue;
            }
        }
#endif

#if defined(GGML_USE_HIP) && GGML_RDNA2_MMVQ_HOIST
        if constexpr (!stream_slc && has_fusion && ncols_dst == 1 && rows_per_cuda_block == 1 &&
                      (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            if (use_gate) {
                const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
                const int q8_sub_off = (kqs/2) % 4;
                int   u[4];
                float d8[2];
                int   dot2[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const block_q8_1 * bq8i = &y[kby] + bq8_offset + k;
                    d8[k] = __low2float(bq8i->ds);
                    const int * q8 = (const int *) bq8i->qs + q8_sub_off;
                    u[2*k+0] = q8[0];
                    u[2*k+1] = q8[4];
                    dot2[k]  = ggml_cuda_dp4a(0x01010101, u[2*k+1], ggml_cuda_dp4a(0x01010101, u[2*k+0], 0));
                }
                if constexpr (type == GGML_TYPE_Q4_K) {
                    tmp[0][0]      += mmvq_dot_q4k_with_y(vx,    kbx_offset + kbx, kqs, u, d8, dot2);
                    tmp_gate[0][0] += mmvq_dot_q4k_with_y(vgate, kbx_offset + kbx, kqs, u, d8, dot2);
                } else {
                    tmp[0][0]      += mmvq_dot_q5k_with_y(vx,    kbx_offset + kbx, kqs, u, d8, dot2);
                    tmp_gate[0][0] += mmvq_dot_q5k_with_y(vgate, kbx_offset + kbx, kqs, u, d8, dot2);
                }
                continue;
            }
        }
#if GGML_RDNA2_MMVQ_IQ_HOIST_B1
        if constexpr (!stream_slc && has_fusion && ncols_dst == 1 && rows_per_cuda_block == 1 &&
                      type == GGML_TYPE_IQ3_XXS) {
            if (use_gate) {
                const block_q8_1 * bq8_i = &y[kby] + kqs/2;
                const float d8 = __low2float(bq8_i->ds);
                int u[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    u[l] = get_int_b4(bq8_i->qs, l);
                }
                const uint32_t * lut_ptr = [&]() -> const uint32_t * {
                    if constexpr (iq_lut_elems > 0) { return iq_lut; } else { return iq3xxs_grid; }
                }();
                tmp[0][0]      += mmvq_dot_iq3xxs_with_y(vx,    kbx_offset + kbx, kqs, u, d8, lut_ptr);
                tmp_gate[0][0] += mmvq_dot_iq3xxs_with_y(vgate, kbx_offset + kbx, kqs, u, d8, lut_ptr);
                continue;
            }
        }
#endif

        if constexpr (!has_fusion && ncols_dst >= 2 && mmvq_supports_weight_hoist<type>()) {
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
                const int q8_sub_off = (kqs/2) % 4;
                const int jj = bq8_offset / 2;
                const int jm = jj & 1;
                const uint32_t hi = (uint32_t) -(int32_t) (jj >= 2);
                constexpr int y_cache_cols = ncols_dst <= 4 ? ncols_dst : 1;
                float d8_j[y_cache_cols][2];
                int   dot2_j[y_cache_cols][2];
                int   u0_j[y_cache_cols][2];
                int   u1_j[y_cache_cols][2];
                if constexpr (ncols_dst <= 4) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const block_q8_1 * bq8i = &y[j*stride_col_y + kby] + bq8_offset + k;
                            d8_j[j][k]   = __low2float(bq8i->ds);
                            const int * q8 = (const int *) bq8i->qs + q8_sub_off;
                            u0_j[j][k]   = q8[0];
                            u1_j[j][k]   = q8[4];
                            dot2_j[j][k] = ggml_cuda_dp4a(0x01010101, q8[4], ggml_cuda_dp4a(0x01010101, q8[0], 0));
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const int row_kbx = kbx_offset + i*stride_row_x + kbx;
                    int vw[4];
                    const uint16_t * scales_ptr;
                    half2 dm;
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        const block_q4_K * bq4_K = (const block_q4_K *) vx + row_kbx;
                        const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * q8_sub_off);
                        const int q4_0 = q4[0], q4_1 = q4[4];
                        vw[0] = (q4_0 >> 0) & 0x0F0F0F0F;
                        vw[1] = (q4_1 >> 0) & 0x0F0F0F0F;
                        vw[2] = (q4_0 >> 4) & 0x0F0F0F0F;
                        vw[3] = (q4_1 >> 4) & 0x0F0F0F0F;
                        scales_ptr = (const uint16_t *) bq4_K->scales;
                        dm = bq4_K->dm;
                    } else {
                        const block_q5_K * bq5_K = (const block_q5_K *) vx + row_kbx;
                        const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * q8_sub_off);
                        const int * qh = (const int *) (bq5_K->qh + 4 * q8_sub_off);
                        const int vl0 = ql[0], vl1 = ql[4];
                        const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
                        vw[0] = ((vl0 >> 0) & 0x0F0F0F0F) | (((vh0 >> 0) << 4) & 0x10101010);
                        vw[1] = ((vl1 >> 0) & 0x0F0F0F0F) | (((vh1 >> 0) << 4) & 0x10101010);
                        vw[2] = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
                        vw[3] = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
                        scales_ptr = (const uint16_t *) bq5_K->scales;
                        dm = bq5_K->dm;
                    }
                    const uint32_t s0 = scales_ptr[jm + 0];
                    const uint32_t s2 = scales_ptr[jm + 2];
                    const uint32_t s4 = scales_ptr[jm + 4];
                    uint16_t aux[2];
                    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
                    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
                    const uint8_t * sc = (const uint8_t *) aux;
                    const uint8_t * m  = sc + 2;
                    const float2 dmf = __half22float2(dm);

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        float sumf_d = 0.0f;
                        float sumf_m = 0.0f;
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            int uu0, uu1, dt2;
                            float dd8;
                            if constexpr (ncols_dst <= 4) {
                                uu0 = u0_j[j][k];
                                uu1 = u1_j[j][k];
                                dt2 = dot2_j[j][k];
                                dd8 = d8_j[j][k];
                            } else {
                                const block_q8_1 * bq8i = &y[j*stride_col_y + kby] + bq8_offset + k;
                                dd8 = __low2float(bq8i->ds);
                                const int * q8 = (const int *) bq8i->qs + q8_sub_off;
                                uu0 = q8[0];
                                uu1 = q8[4];
                                dt2 = ggml_cuda_dp4a(0x01010101, uu1, ggml_cuda_dp4a(0x01010101, uu0, 0));
                            }
                            const int dot1 = ggml_cuda_dp4a(vw[2*k+1], uu1, ggml_cuda_dp4a(vw[2*k+0], uu0, 0));
                            sumf_d += dd8 * (dot1 * sc[k]);
                            sumf_m += dd8 * (dt2 * m[k]);
                        }
                        tmp[j][i] += dmf.x * sumf_d - dmf.y * sumf_m;
                    }
                }
                continue;
            } else if constexpr (type == GGML_TYPE_Q6_K) {
                const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/4);
                const int scale_offset = (QI6_K/4) * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/8);
                const int vh_shift     = 2 * ((kqs % (QI6_K/2)) / (QI6_K/4));
                const int u_sub        = kqs % QI8_1;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const block_q6_K * bq6_K = (const block_q6_K *) vx + (kbx_offset + i*stride_row_x + kbx);
                    const int vl0 = get_int_b2(bq6_K->ql, kqs + 0);
                    const int vl1 = get_int_b2(bq6_K->ql, kqs + 1);
                    const int vh_off = (QI6_K/4) * (kqs / (QI6_K/2)) + kqs % (QI6_K/4);
                    const int vh0 = get_int_b2(bq6_K->qh, vh_off + 0) >> vh_shift;
                    const int vh1 = get_int_b2(bq6_K->qh, vh_off + 1) >> vh_shift;
                    const int8_t * scales = bq6_K->scales + scale_offset;
                    const int   sc0 = scales[0];
                    const int   sc1 = scales[4];
                    const float d6  = bq6_K->d;
                    const int   v00 = ((vl0 >> 0) & 0x0F0F0F0F) | (((vh0 >> 0) << 4) & 0x30303030);
                    const int   v01 = ((vl1 >> 0) & 0x0F0F0F0F) | (((vh1 >> 0) << 4) & 0x30303030);
                    const int   v10 = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 4) << 4) & 0x30303030);
                    const int   v11 = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 4) << 4) & 0x30303030);
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 * y_col = &y[j*stride_col_y + kby];
                        const int u00 = get_int_b4(y_col[bq8_offset + 0].qs, u_sub + 0);
                        const int u01 = get_int_b4(y_col[bq8_offset + 0].qs, u_sub + 1);
                        const float d80 = __low2float(y_col[bq8_offset + 0].ds);
                        int sumi0 = ggml_cuda_dp4a(v00, u00, 0);
                        sumi0 = ggml_cuda_dp4a(0xE0E0E0E0, u00, sumi0);
                        sumi0 = ggml_cuda_dp4a(v01, u01, sumi0);
                        sumi0 = ggml_cuda_dp4a(0xE0E0E0E0, u01, sumi0);

                        const int u10 = get_int_b4(y_col[bq8_offset + 2].qs, u_sub + 0);
                        const int u11 = get_int_b4(y_col[bq8_offset + 2].qs, u_sub + 1);
                        const float d81 = __low2float(y_col[bq8_offset + 2].ds);
                        int sumi1 = ggml_cuda_dp4a(v10, u10, 0);
                        sumi1 = ggml_cuda_dp4a(0xE0E0E0E0, u10, sumi1);
                        sumi1 = ggml_cuda_dp4a(v11, u11, sumi1);
                        sumi1 = ggml_cuda_dp4a(0xE0E0E0E0, u11, sumi1);

                        tmp[j][i] += d6 * (d80 * (sumi0 * sc0) + d81 * (sumi1 * sc1));
                    }
                }
                continue;
            } else if constexpr (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                                 type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    const int row_kbx = kbx_offset + i*stride_row_x + kbx;
                    int wg[8];
                    int ls0 = 0, ls1 = 0;
                    float d_blk = 0.0f;
                    if constexpr (type == GGML_TYPE_IQ3_XXS) {
                        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vx + row_kbx;
                        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
                        const uint8_t * q3 = (const uint8_t *) &q3_packed;
                        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + kqs/2);
                        const uint32_t * lut_ptr = [&]() -> const uint32_t * {
                            if constexpr (iq_lut_elems > 0) { return iq_lut; } else { return iq3xxs_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = make_uint2(lut_ptr[q3[l0 + 0]], lut_ptr[q3[l0 + 1]]);
                            const uint32_t s8 = ggml_cuda_ksigns_byte(aux32 >> (7*l0/2));
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = aux32 >> 28;
                        d_blk = __half2float(bq3->d);
                    } else if constexpr (type == GGML_TYPE_IQ3_S) {
                        const block_iq3_s * bq3 = (const block_iq3_s *) vx + row_kbx;
                        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
                        const uint8_t * qs = (const uint8_t *) &qs_packed;
                        const int qh = bq3->qh[kqs/2];
                        const int signs_packed_32 = get_int_b2(bq3->signs, kqs/2);
                        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
                        const uint32_t * lut_ptr = [&]() -> const uint32_t * {
                            if constexpr (iq_lut_elems > 0) { return iq_lut; } else { return iq3s_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = make_uint2(
                                lut_ptr[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                lut_ptr[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
                            const uint32_t s8 = signs_packed_8[l0/2];
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = 1 + 2 * ((bq3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
                        d_blk = __half2float(bq3->d);
                    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
                        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vx + row_kbx;
                        const int q2 = get_int_b2(bq2->qs, kqs);
                        const uint8_t * aux8 = (const uint8_t *) &q2;
                        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
                        const uint2 * lut_ptr = [&]() -> const uint2 * {
                            if constexpr (iq_lut_elems > 0) { return (const uint2 *) iq_lut; } else { return (const uint2 *) iq2xxs_grid; }
                        }();
#pragma unroll
                        for (int k0 = 0; k0 < 8; k0 += 2) {
                            const uint2 gp = lut_ptr[aux8[k0/2]];
                            const uint32_t s8 = ggml_cuda_ksigns_byte(aux32 >> (7 * k0 / 2));
                            wg[k0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[k0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = (aux32 >> 27) | 1;
                        d_blk = __half2float(bq2->d);
                    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
                        const block_iq2_xs * bq2 = (const block_iq2_xs *) vx + row_kbx;
                        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
                        const uint16_t * q2 = (const uint16_t *) &q2_packed;
                        const uint2 * lut_ptr = [&]() -> const uint2 * {
                            if constexpr (iq_lut_elems > 0) { return (const uint2 *) iq_lut; } else { return (const uint2 *) iq2xs_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = lut_ptr[q2[l0/2] & 0x1FF];
                            const uint32_t s8 = ggml_cuda_ksigns_byte(q2[l0/2] >> 9);
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = bq2->scales[kqs/2] & 0x0F;
                        ls1   = bq2->scales[kqs/2] >> 4;
                        d_blk = __half2float(bq2->d);
                    } else { // GGML_TYPE_IQ2_S
                        const block_iq2_s * bq2 = (const block_iq2_s *) vx + row_kbx;
                        const int qs_packed = get_int_b2(bq2->qs, kqs/2);
                        const uint8_t * qs = (const uint8_t *) &qs_packed;
                        const int qh = bq2->qh[kqs/2];
                        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + kqs/2);
                        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
                        const uint2 * lut_ptr = [&]() -> const uint2 * {
                            if constexpr (iq_lut_elems > 0) { return (const uint2 *) iq_lut; } else { return (const uint2 *) iq2s_grid; }
                        }();
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint2 gp = lut_ptr[qs[l0/2] | ((qh << (8-l0)) & 0x300)];
                            const uint32_t s8 = signs_packed_8[l0/2];
                            wg[l0 + 0] = ggml_cuda_iq_negate4(gp.x, s8);
                            wg[l0 + 1] = ggml_cuda_iq_negate4(gp.y, s8 >> 4);
                        }
                        ls0   = bq2->scales[kqs/2] & 0x0F;
                        ls1   = bq2->scales[kqs/2] >> 4;
                        d_blk = __half2float(bq2->d);
                    }

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 & yq = y[j*stride_col_y + kby + kqs/2];
                        int sumi0 = 0;
                        int sumi1 = 0;
                        if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi0 = ggml_cuda_dp4a(wg[l + 0], get_int_b4(yq.qs, l + 0), sumi0);
                                sumi1 = ggml_cuda_dp4a(wg[l + 4], get_int_b4(yq.qs, l + 4), sumi1);
                            }
                            const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
                            tmp[j][i] += d_blk * __low2float(yq.ds) * sumi;
                        } else {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                sumi0 = ggml_cuda_dp4a(wg[l], get_int_b4(yq.qs, l), sumi0);
                            }
                            int sumi = sumi0;
                            if constexpr (type == GGML_TYPE_IQ3_XXS) {
                                sumi = (ls0*sumi + sumi/2)/2;
                            } else if constexpr (type == GGML_TYPE_IQ3_S) {
                                sumi *= ls0;
                            } else { // GGML_TYPE_IQ2_XXS
                                sumi = sumi * ls0 / 8;
                            }
                            tmp[j][i] += d_blk * __low2float(yq.ds) * sumi;
                        }
                    }
                }
                continue;
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if (uint32_t(row0 + i) >= nrows_x) {
                    continue;
                }
                tmp[j][i] += call_vec_dot(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += call_vec_dot(
                            vgate, &ygate[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t nrows_x, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, const bool stream_slc, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
#if defined(GGML_USE_HIP) && GGML_RDNA2_MALL_SLC
    constexpr bool can_slc_type = (c_ncols_dst == 1) &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
         type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ3_XXS);
    if constexpr (can_slc_type) {
        if (stream_slc) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            if (has_fusion) {
                if (fusion.gate_input) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, true, true>, launch_params,
                         vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, false, true>, launch_params,
                         vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                }
            } else {
                if constexpr (type == GGML_TYPE_Q8_0 && c_ncols_dst == 1) {
                    if (fusion.sparsity > 0.0f && ids == nullptr) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, true, true>, launch_params,
                             vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                        return;
                    }
                }
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, true, false>, launch_params,
                     vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            }
            return;
        }
    }
#else
    GGML_UNUSED(stream_slc);
#endif
    if constexpr (c_ncols_dst <= GGML_RDNA2_MMVQ_FUSE_MAX_NCOLS) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            if (fusion.gate_input) {
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, true>, launch_params,
                     vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                     vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            }
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion not supported for this ncols_dst");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    if constexpr (type == GGML_TYPE_Q8_0 && c_ncols_dst == 1) {
        if (fusion.sparsity > 0.0f && ids == nullptr) {
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, false, true>, launch_params,
                vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, false, false>, launch_params,
        vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const bool stream_slc, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;
        // on CDNA the small_k geometry (rows_per_block = nwarps) is several times slower than the default split-K geometry for these types, and with wave64 it triggers for every K < 4096 projection
        if (GGML_CUDA_CC_IS_CDNA(cc) && (type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PQ2_0)) {
            use = false;
        }

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10 && table_id != MMVQ_PARAMETERS_RDNA2) {
            return false;
        }
        if (type == GGML_TYPE_PQ2_0 && ncols_x == 6144 && nrows_x == 2048) {
            return false;
        }


        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;
        const int factor = (table_id == MMVQ_PARAMETERS_RDNA2) ? GGML_RDNA2_HALVE_ITERS_FACTOR : 8;

        return idle * factor <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    (calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10,  false, true) !=
                     calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10,  false, false)) ||
                    (calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA2, false, true) !=
                     calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA2, false, false));

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream_slc, stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, nrows_x, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, false, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const bool stream_slc, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_PQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_PQ2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_PTQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_PTQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q6_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q6_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q3_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q3_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q2_0S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q2_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream_slc, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// [TAG_ACTIVATION_SPARSITY] copy the block counters back when stats were requested
static void ggml_cuda_sparsity_collect(unsigned long long * counters, cudaStream_t stream) {
    if (counters == nullptr) {
        return;
    }
    // a capturing stream forbids the sync; the counters keep accumulating and the
    // next uncaptured op reads the total
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        return;
    }
    static unsigned long long * host = [] {
        void * ptr = nullptr;
        if (cudaMallocHost(&ptr, 2 * sizeof(unsigned long long)) != cudaSuccess) {
            return (unsigned long long *) nullptr;
        }
        return (unsigned long long *) ptr;
    }();
    if (host == nullptr) {
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(host, counters, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    static unsigned long long last[2] = { 0, 0 };
    const int64_t delta_skipped = host[0] >= last[0] ? (int64_t)(host[0] - last[0]) : 0;
    const int64_t delta_total   = host[1] >= last[1] ? (int64_t)(host[1] - last[1]) : 0;
    ggml_sparsity_note_blocks(delta_skipped, delta_total);
    last[0] = host[0];
    last[1] = host[1];
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const ggml_tensor * input_scale) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(!input_scale || src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] <= GGML_RDNA2_MMVQ_FUSE_MAX_NCOLS);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const bool paired_input = fusion && fusion->gate_input_scale;
    const size_t q8_1_bytes = (size_t) ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const size_t input_bytes = q8_1_bytes;
    const void * src1_q8_1_ptr = nullptr;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());

#if defined(GGML_USE_HIP) && GGML_RDNA2_MMVQ_Q8_CACHE
    const int dev = ctx.device;
    const int sno = ctx.curr_stream_no;
    const int64_t s11_src = src1->nb[1] / ts_src1;
    const int64_t s12_src = src1->nb[2] / ts_src1;
    const int64_t s13_src = src1->nb[3] / ts_src1;
    const char * src1_begin = (const char *) src1->data;
    const size_t src1_span  =
        (ne13 > 1 ? size_t(ne13 - 1) * src1->nb[3] : 0) +
        (ne12 > 1 ? size_t(ne12 - 1) * src1->nb[2] : 0) +
        (ne11 > 1 ? size_t(ne11 - 1) * src1->nb[1] : 0) +
        size_t(ne10) * ts_src1;
    const char * src1_end   = src1_begin + src1_span;

    bool cache_has_graph_users = false;
#ifdef USE_CUDA_GRAPH
    cache_has_graph_users = ctx.any_cuda_graph_has_instance();
#endif

    const bool can_cache_q8_1 =
        (sno == 0) &&
        !paired_input && !input_scale &&
        (q8_1_bytes <= ctx.q8_1_cache_capacity[dev][sno] ||
         (!ctx.q8_1_cache_capturing && !cache_has_graph_users));

    if (can_cache_q8_1) {
        if (q8_1_bytes > ctx.q8_1_cache_capacity[dev][sno]) {
            ggml_cuda_set_device(dev);
            const size_t new_cap = std::max<size_t>(q8_1_bytes, 2ull * 1024 * 1024);
            if (ctx.q8_1_cache_data[dev][sno] != nullptr) {
                CUDA_CHECK(cudaFree(ctx.q8_1_cache_data[dev][sno]));
                ctx.q8_1_cache_data[dev][sno] = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&ctx.q8_1_cache_data[dev][sno], new_cap));
            ctx.q8_1_cache_capacity[dev][sno] = new_cap;
            ctx.invalidate_q8_1_cache(dev, sno);
        }

        const bool cache_hit =
            ctx.q8_1_cache_src1_begin[dev][sno] == src1_begin &&
            ctx.q8_1_cache_src1_end[dev][sno]   == src1_end &&
            ctx.q8_1_cache_src1_type[dev][sno]  == src1->type &&
            ctx.q8_1_cache_ne[dev][sno][0]      == ne10 &&
            ctx.q8_1_cache_ne[dev][sno][1]      == ne11 &&
            ctx.q8_1_cache_ne[dev][sno][2]      == ne12 &&
            ctx.q8_1_cache_ne[dev][sno][3]      == ne13 &&
            ctx.q8_1_cache_strides[dev][sno][0] == s11_src &&
            ctx.q8_1_cache_strides[dev][sno][1] == s12_src &&
            ctx.q8_1_cache_strides[dev][sno][2] == s13_src &&
            ctx.q8_1_cache_ne10_padded[dev][sno] == ne10_padded;

        if (!cache_hit) {
            quantize_row_q8_1_cuda(src1->data, src1->type, ctx.q8_1_cache_data[dev][sno], ne10, s11_src, s12_src, s13_src, ne10_padded, ne11, ne12, ne13, stream);
            ctx.q8_1_cache_src1_begin[dev][sno]  = src1_begin;
            ctx.q8_1_cache_src1_end[dev][sno]    = src1_end;
            ctx.q8_1_cache_src1_type[dev][sno]   = src1->type;
            ctx.q8_1_cache_ne[dev][sno][0]       = ne10;
            ctx.q8_1_cache_ne[dev][sno][1]       = ne11;
            ctx.q8_1_cache_ne[dev][sno][2]       = ne12;
            ctx.q8_1_cache_ne[dev][sno][3]       = ne13;
            ctx.q8_1_cache_strides[dev][sno][0]  = s11_src;
            ctx.q8_1_cache_strides[dev][sno][1]  = s12_src;
            ctx.q8_1_cache_strides[dev][sno][2]  = s13_src;
            ctx.q8_1_cache_ne10_padded[dev][sno] = ne10_padded;
        }
        src1_q8_1_ptr = ctx.q8_1_cache_data[dev][sno];
    } else
#endif
    {
        src1_q8_1.alloc(input_bytes * (paired_input ? 2 : 1));
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        if (paired_input) {
            GGML_ASSERT(!ids && input_scale && fusion->gate && !fusion->shared_up);
            GGML_ASSERT(ne11 == 1 && ne12 == 1 && ne13 == 1 && ggml_is_contiguous(src1));
            GGML_ASSERT(input_scale->type == GGML_TYPE_F32 && ggml_nelements(input_scale) == ne10);
            GGML_ASSERT(fusion->gate_input_scale->type == GGML_TYPE_F32 && ggml_nelements(fusion->gate_input_scale) == ne10);
            quantize_row_q8_1_pair_cuda((const float *) src1->data, (const float *) input_scale->data,
                                      (const float *) fusion->gate_input_scale->data, src1_q8_1.get(),
                                      ne10, ne10_padded, stream);
            fusion_local.gate_input = src1_q8_1.get() + input_bytes;
        } else if (input_scale) {
            GGML_ASSERT(!ids && input_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(input_scale));
            GGML_ASSERT(ggml_nelements(input_scale) == ne10);
            quantize_row_q8_1_scaled_cuda((const float *) src1->data, (const float *) input_scale->data, src1_q8_1.get(), src0->type,
                                        ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        } else {
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
        src1_q8_1_ptr = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // [TAG_ACTIVATION_SPARSITY] threshold-skip for Q8_0 decode-shaped matmuls
    const float sparsity = ggml_mul_mat_get_sparsity(dst);
    fusion_local.sparsity = sparsity;
    unsigned long long * sparsity_counters = nullptr;
    if (sparsity > 0.0f && src0->type == GGML_TYPE_Q8_0 && ids == nullptr && ncols_dst == 1 &&
            ggml_cuda_sparsity_stats_enabled()) {
        sparsity_counters = ggml_cuda_sparsity_counters();
    }
    fusion_local.sparsity_counters = sparsity_counters;

    bool stream_slc = false;
#if defined(GGML_USE_HIP) && GGML_RDNA2_MALL_SLC
    static const bool rdna2_mall_enabled = [] {
        const char * s = getenv("GGML_CUDA_RDNA2_MALL");
        return s != nullptr ? atoi(s) != 0 : (GGML_RDNA2_MALL_DEFAULT != 0);
    }();
    if (rdna2_mall_enabled && ncols_dst == 1 && !ids && src0->buffer &&
        ggml_backend_buffer_get_size(src0->buffer) > GGML_RDNA2_MALL_MIN_BYTES) {
        stream_slc = true;
    }
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_ptr, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream_slc, stream);

    if (sparsity > 0.0f && src0->type == GGML_TYPE_Q8_0 && ids == nullptr && ncols_dst == 1 &&
            fusion_local.gate == nullptr && fusion_local.x_bias == nullptr) {
        ggml_sparsity_note_op(true);
        ggml_cuda_sparsity_collect(sparsity_counters, stream);
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    fusion_local.sparsity = ggml_mul_mat_get_sparsity(dst);
    unsigned long long * sparsity_counters = nullptr;
    if (fusion_local.sparsity > 0.0f && src0->type == GGML_TYPE_Q8_0 && src1_ncols == 1 &&
            ggml_cuda_sparsity_stats_enabled()) {
        sparsity_counters = ggml_cuda_sparsity_counters();
    }
    fusion_local.sparsity_counters = sparsity_counters;
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, false, stream);

    if (fusion_local.sparsity > 0.0f && src0->type == GGML_TYPE_Q8_0 && src1_ncols == 1) {
        ggml_sparsity_note_op(true);
        ggml_cuda_sparsity_collect(sparsity_counters, stream);
    }

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
