#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "rdna3-kacq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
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
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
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
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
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
        case GGML_TYPE_IQ2_S:   return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_IQ2_XS:  return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_IQ2_XXS: return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_IQ3_S:   return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_IQ3_XXS: return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q4_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q5_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q6_K:    return MMVQ_MAX_BATCH_SIZE;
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
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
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
            static const int env_cap = []() {
                const char * env = std::getenv("GGML_RDNA3_MMVQ_MMID_MAX");
                return env ? std::atoi(env) : MMVQ_MAX_BATCH_SIZE;
            }();
            const int base = get_mmvq_mmid_max_batch_rdna3(type);
            return env_cap > 0 ? std::min(base, env_cap) : base;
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
        if (ncols_dst >= 2 && ncols_dst <= 4) {
            return type == GGML_TYPE_Q8_0 ? 4 : 2;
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
        if (ncols_dst >= 2 && ncols_dst <= 6 && halve_iters) {
            if (type == GGML_TYPE_Q8_0) {
                return 4;
            }
            if (type == GGML_TYPE_Q6_K) {
                return 2;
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
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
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
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && ncols_dst == 1 && small_k) {
        return nwarps;
    }
    return 1;
}

#if defined(GGML_USE_HIP)
template <int ncols_dst, int rows_per_cuda_block>
static __device__ __forceinline__ void vec_dot_q6_K_q8_1_batched(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int kby, const int stride_col_y, const int kbx, const int iqs,
        const int row_i, float (&tmp)[ncols_dst][rows_per_cuda_block]) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;

    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift     = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
    }

    const int sc0 = bq6_K->scales[scale_offset + 0];
    const int sc1 = bq6_K->scales[scale_offset + 4];
    const float d6 = __half2float(bq6_K->d);

    // Unpack signed int8 weights ONCE across all ncols_dst columns:
    // Each byte of (vil | vih) is in [0, 63]; (raw + 0x60606060) ^ 0x80808080 == (int8)(raw - 32) with zero carry.
    int w0[VDR_Q6_K_Q8_1_MMVQ];
    int w1[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const uint32_t raw0 = (uint32_t)(((vl[j] >> 0) & 0x0F0F0F0F) | (((vh[j] >> 0) << 4) & 0x30303030));
        const uint32_t raw1 = (uint32_t)(((vl[j] >> 4) & 0x0F0F0F0F) | (((vh[j] >> 4) << 4) & 0x30303030));
        w0[j] = (int)((raw0 + 0x60606060u) ^ 0x80808080u);
        w1[j] = (int)((raw1 + 0x60606060u) ^ 0x80808080u);
    }

    const int u_off = iqs % QI8_1;
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const block_q8_1 * bq8 = &y[c*stride_col_y + kby + bq8_offset];
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            sumi0 = ggml_cuda_dp4a(w0[j], get_int_b4(bq8[0].qs, u_off + j), sumi0);
            sumi1 = ggml_cuda_dp4a(w1[j], get_int_b4(bq8[2].qs, u_off + j), sumi1);
        }
        const float sumf = fmaf(__low2float(bq8[2].ds), (float)(sumi1 * sc1), __low2float(bq8[0].ds) * (float)(sumi0 * sc0));
        tmp[c][row_i] += d6 * sumf;
    }
}

template <int ncols_dst, int rows_per_cuda_block>
static __device__ __forceinline__ void vec_dot_q8_0_q8_1_batched(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int kby, const int stride_col_y, const int kbx, const int iqs,
        const int row_i, float (&tmp)[ncols_dst][rows_per_cuda_block]) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
    }
    const float d0 = __half2float(bq8_0->d);
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const block_q8_1 * bq8 = &y[c*stride_col_y + kby];
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
            sumi = ggml_cuda_dp4a(v[i], get_int_b4(bq8->qs, iqs + i), sumi);
        }
        tmp[c][row_i] += (d0 * __low2float(bq8->ds)) * (float) sumi;
    }
}
#endif

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    GGML_RDNA3_KACQ();
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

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
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
#endif
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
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
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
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
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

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

#if defined(GGML_USE_HIP)
        if constexpr (ncols_dst >= 2 && type == GGML_TYPE_Q6_K) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                vec_dot_q6_K_q8_1_batched<ncols_dst, rows_per_cuda_block>(
                    vx, y, kby, stride_col_y, kbx_offset + i*stride_row_x + kbx, kqs, i, tmp);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        vec_dot_q6_K_q8_1_batched<ncols_dst, rows_per_cuda_block>(
                            vgate, y, kby, stride_col_y, kbx_offset + i*stride_row_x + kbx, kqs, i, tmp_gate);
                    }
                }
            }
        } else if constexpr (ncols_dst >= 2 && type == GGML_TYPE_Q8_0) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                vec_dot_q8_0_q8_1_batched<ncols_dst, rows_per_cuda_block>(
                    vx, y, kby, stride_col_y, kbx_offset + i*stride_row_x + kbx, kqs, i, tmp);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        vec_dot_q8_0_q8_1_batched<ncols_dst, rows_per_cuda_block>(
                            vgate, y, kby, stride_col_y, kbx_offset + i*stride_row_x + kbx, kqs, i, tmp_gate);
                    }
                }
            }
        } else
#endif
        {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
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

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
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

                if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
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
                        if (fusion.dst_scale != 1.0f) {
                            result *= fusion.dst_scale;
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
#endif
        default:
            __trap(); // the host code allows F32 and BF16 results only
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
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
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
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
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
            if (fusion.dst_scale != 1.0f) {
                result *= fusion.dst_scale;
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

#ifdef GGML_USE_HIP
static __device__ __forceinline__ float rdna3_vec_dot_iq3_s_q8_1_u(
        const void * __restrict__ vbq, const int (&u)[8], const float yd,
        const int kbx, const int iqs) {
    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

        const int grid_l = ggml_hip_iq_negate4_nibble(grid_pos.x, signs_packed_32 >> (4*l0));
        const int grid_h = ggml_hip_iq_negate4_nibble(grid_pos.y, signs_packed_32 >> (4*l0 + 4));

        sumi = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi);
        sumi = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(bq3->d) * yd;
    return d * sumi;
}

static __device__ __forceinline__ float rdna3_vec_dot_iq3_xxs_q8_1_u(
        const void * __restrict__ vbq, const int (&u)[8], const float yd,
        const int kbx, const int iqs) {
    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

    const int2      q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * q3        = (const uint8_t *) &q3_packed;
    const uint32_t  aux32     = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs8 = unpack_ksigns_u8(static_cast<uint8_t>(aux32 >> (7*l0/2)));

        const int grid_l = ggml_hip_iq_negate4_nibble(grid_pos.x, signs8);
        const int grid_h = ggml_hip_iq_negate4_nibble(grid_pos.y, signs8 >> 4);

        sumi = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi);
        sumi = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    const float d = __half2float(bq3->d) * yd;
    return d * sumi;
}

// Phase 4C-1b: Fused RDNA3 Routed MoE Gate+Up+GLU + exact quantize_q8_1 cache emission
// Block: (32, 16) = 512 threads = 16 warps, each warp computes 2 consecutive rows -> 32 rows/block (1 block_q8_1).
// Matches mul_mat_vec_q_moe's exact 2-row inner loop & low VGPR footprint while eliminating quantize_q8_1 (40 launches/step).
template <ggml_type type, bool use_lds_lut = true>
__launch_bounds__(512, 1)
static __global__ void rdna3_mul_mat_vec_q_moe_glu_q8(
        const void * __restrict__ vx,
        const void * __restrict__ vgate,
        const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out,
        const uint32_t ncols_x,
        const uint3 nchannels_y,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst,
        const uint32_t ids_stride,
        const ggml_glu_op active_glu,
        const float glu_limit,
        const float dst_scale) {
    GGML_RDNA3_KACQ();
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t lane        = threadIdx.x; // 0..31
    const uint32_t wy          = threadIdx.y; // 0..15
    const uint32_t token_idx   = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t row_base    = blockIdx.x * 32 + wy * 2;
    const int blocks_per_row_x = ncols_x / qk;

    const uint32_t channel_x = (uint32_t) ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
    const int kbx_offset = channel_x * stride_channel_x + row_base * stride_row_x;

#ifdef GGML_USE_HIP
    constexpr bool has_lds_lut = use_lds_lut && (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS);
#endif

    float tmp0 = 0.0f, tmp1 = 0.0f;
    float g0   = 0.0f, g1   = 0.0f;

    if constexpr (type == GGML_TYPE_Q6_K) {
        // Bit-exact match with mul_mat_vec_q<Q6_K, b4_wide> (nwarps=2 even/odd K-reduction + vec_dot_q6_K_q8_1_batched)
        float tmp_e[1][2] = {{0.0f, 0.0f}};
        float tmp_o[1][2] = {{0.0f, 0.0f}};
        float g_e[1][2]   = {{0.0f, 0.0f}};
        float g_o[1][2]   = {{0.0f, 0.0f}};
        const int kqs = vdr * (lane % (qi / vdr));
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += 2 * blocks_per_iter) {
            const int kby_e = kbx * (qk / QK8_1);
            const int kb_e  = kbx_offset + kbx;
            vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_e, stride_col_y, kb_e + 0 * stride_row_x, kqs, 0, tmp_e);
            vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_e, stride_col_y, kb_e + 0 * stride_row_x, kqs, 0, g_e);
            vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_e, stride_col_y, kb_e + 1 * stride_row_x, kqs, 1, tmp_e);
            vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_e, stride_col_y, kb_e + 1 * stride_row_x, kqs, 1, g_e);
            const int kbx_o = kbx + blocks_per_iter;
            if (kbx_o < blocks_per_row_x) {
                const int kby_o = kbx_o * (qk / QK8_1);
                const int kb_o  = kbx_offset + kbx_o;
                vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_o, stride_col_y, kb_o + 0 * stride_row_x, kqs, 0, tmp_o);
                vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_o, stride_col_y, kb_o + 0 * stride_row_x, kqs, 0, g_o);
                vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_o, stride_col_y, kb_o + 1 * stride_row_x, kqs, 1, tmp_o);
                vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_o, stride_col_y, kb_o + 1 * stride_row_x, kqs, 1, g_o);
            }
        }
        tmp0 = tmp_e[0][0] + tmp_o[0][0];
        tmp1 = tmp_e[0][1] + tmp_o[0][1];
        g0   = g_e[0][0]   + g_o[0][0];
        g1   = g_e[0][1]   + g_o[0][1];
    } else {
#ifdef GGML_USE_HIP
        if constexpr (has_lds_lut) {
            for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (lane % (qi / vdr));
                const block_q8_1 & by = y[kby + (kqs >> 1)];
                int u[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    u[l] = get_int_b4(by.qs, l);
                }
                const float yd = __low2float(by.ds);
                const int kb0 = kbx_offset + kbx;
                if constexpr (type == GGML_TYPE_IQ3_S) {
                    tmp0 += rdna3_vec_dot_iq3_s_q8_1_u(vx,    u, yd, kb0 + 0 * stride_row_x, kqs);
                    g0   += rdna3_vec_dot_iq3_s_q8_1_u(vgate, u, yd, kb0 + 0 * stride_row_x, kqs);
                    tmp1 += rdna3_vec_dot_iq3_s_q8_1_u(vx,    u, yd, kb0 + 1 * stride_row_x, kqs);
                    g1   += rdna3_vec_dot_iq3_s_q8_1_u(vgate, u, yd, kb0 + 1 * stride_row_x, kqs);
                } else {
                    tmp0 += rdna3_vec_dot_iq3_xxs_q8_1_u(vx,    u, yd, kb0 + 0 * stride_row_x, kqs);
                    g0   += rdna3_vec_dot_iq3_xxs_q8_1_u(vgate, u, yd, kb0 + 0 * stride_row_x, kqs);
                    tmp1 += rdna3_vec_dot_iq3_xxs_q8_1_u(vx,    u, yd, kb0 + 1 * stride_row_x, kqs);
                    g1   += rdna3_vec_dot_iq3_xxs_q8_1_u(vgate, u, yd, kb0 + 1 * stride_row_x, kqs);
                }
            }
        } else
#endif
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const int kb0 = kbx_offset + kbx;
            tmp0 += vec_dot_q_cuda(vx,    &y[kby], kb0 + 0 * stride_row_x, kqs);
            g0   += vec_dot_q_cuda(vgate, &y[kby], kb0 + 0 * stride_row_x, kqs);
            tmp1 += vec_dot_q_cuda(vx,    &y[kby], kb0 + 1 * stride_row_x, kqs);
            g1   += vec_dot_q_cuda(vgate, &y[kby], kb0 + 1 * stride_row_x, kqs);
        }
    }

    tmp0 = warp_reduce_sum<32, true>(tmp0);
    g0   = warp_reduce_sum<32, true>(g0);
    tmp1 = warp_reduce_sum<32>(tmp1);
    g1   = warp_reduce_sum<32>(g1);

    __shared__ float smem_out[32];

    if (lane < 2) {
        float result     = (lane == 0) ? tmp0 : tmp1;
        float gate_value = (lane == 0) ? g0   : g1;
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
        if (dst_scale != 1.0f) {
            result *= dst_scale;
        }
        dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row_base + lane] = result;
        smem_out[wy * 2 + lane] = result;
    }

    if (q8_out != nullptr) {
        __syncthreads();
        if (wy == 0) {
            const float xi   = smem_out[lane];
            const float amax = warp_reduce_max<32>(fabsf(xi));
            const float d    = amax / 127.0f;
            const int8_t q   = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
            const int qsum   = warp_reduce_sum<32, true>((int) q);
            const uint32_t blk_idx = (token_idx * gridDim.y + channel_dst) * (nrows_x >> 5) + blockIdx.x;
            q8_out[blk_idx].qs[lane] = q;
            if (lane == 0) {
                q8_out[blk_idx].ds = make_half2(d, d * qsum);
            }
        }
    }
}

// Phase 4C-2a: Fused RDNA3 Shared-Expert Multi-Token Gate+Up+GLU + Q8_1 cache emission
// Block: (32, 16) = 512 threads = 16 warps x 2 rows = 32 rows/block (1 block_q8_1), Grid: (nrows_x/32, 1, ncols_dst).
// Keeps 64 CUs busy in parallel on small shared experts (nrows=512 -> 16*4=64 blocks) with low VGPRs and L2 weight reuse.
template <ggml_type type>
__launch_bounds__(512, 1)
static __global__ void rdna3_mul_mat_vec_q_shexp_glu_q8(
        const void * __restrict__ vx,
        const void * __restrict__ vgate,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const ggml_glu_op active_glu,
        const float glu_limit,
        const float dst_scale) {
    GGML_RDNA3_KACQ();
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t lane      = threadIdx.x; // 0..31
    const uint32_t wy        = threadIdx.y; // 0..15
    const uint32_t token_idx = blockIdx.z;
    const uint32_t row_base  = blockIdx.x * 32 + wy * 2;
    const int blocks_per_row_x = ncols_x / qk;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + token_idx * stride_col_y;
    const int kbx_offset = row_base * stride_row_x;

    float tmp0 = 0.0f, tmp1 = 0.0f;
    float g0   = 0.0f, g1   = 0.0f;

    if constexpr (type == GGML_TYPE_Q6_K) {
        // Bit-exact match with mul_mat_vec_q<Q6_K, b4_wide> (nwarps=2 even/odd K-reduction + vec_dot_q6_K_q8_1_batched)
        float tmp_e[1][2] = {{0.0f, 0.0f}};
        float tmp_o[1][2] = {{0.0f, 0.0f}};
        float g_e[1][2]   = {{0.0f, 0.0f}};
        float g_o[1][2]   = {{0.0f, 0.0f}};
        const int kqs = vdr * (lane % (qi / vdr));
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += 2 * blocks_per_iter) {
            const int kby_e = kbx * (qk / QK8_1);
            const int kb_e  = kbx_offset + kbx;
            vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_e, stride_col_y, kb_e + 0 * stride_row_x, kqs, 0, tmp_e);
            vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_e, stride_col_y, kb_e + 0 * stride_row_x, kqs, 0, g_e);
            vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_e, stride_col_y, kb_e + 1 * stride_row_x, kqs, 1, tmp_e);
            vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_e, stride_col_y, kb_e + 1 * stride_row_x, kqs, 1, g_e);
            const int kbx_o = kbx + blocks_per_iter;
            if (kbx_o < blocks_per_row_x) {
                const int kby_o = kbx_o * (qk / QK8_1);
                const int kb_o  = kbx_offset + kbx_o;
                vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_o, stride_col_y, kb_o + 0 * stride_row_x, kqs, 0, tmp_o);
                vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_o, stride_col_y, kb_o + 0 * stride_row_x, kqs, 0, g_o);
                vec_dot_q6_K_q8_1_batched<1, 2>(vx,    y, kby_o, stride_col_y, kb_o + 1 * stride_row_x, kqs, 1, tmp_o);
                vec_dot_q6_K_q8_1_batched<1, 2>(vgate, y, kby_o, stride_col_y, kb_o + 1 * stride_row_x, kqs, 1, g_o);
            }
        }
        tmp0 = tmp_e[0][0] + tmp_o[0][0];
        tmp1 = tmp_e[0][1] + tmp_o[0][1];
        g0   = g_e[0][0]   + g_o[0][0];
        g1   = g_e[0][1]   + g_o[0][1];
    } else {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const int kb0 = kbx_offset + kbx;
            tmp0 += vec_dot_q_cuda(vx,    &y[kby], kb0 + 0 * stride_row_x, kqs);
            g0   += vec_dot_q_cuda(vgate, &y[kby], kb0 + 0 * stride_row_x, kqs);
            tmp1 += vec_dot_q_cuda(vx,    &y[kby], kb0 + 1 * stride_row_x, kqs);
            g1   += vec_dot_q_cuda(vgate, &y[kby], kb0 + 1 * stride_row_x, kqs);
        }
    }

    tmp0 = warp_reduce_sum<32, true>(tmp0);
    g0   = warp_reduce_sum<32, true>(g0);
    tmp1 = warp_reduce_sum<32, true>(tmp1);
    g1   = warp_reduce_sum<32, true>(g1);

    __shared__ float smem_out[32];

    if (lane == 0) {
        auto apply_glu = [&](float result, float gate_value) -> float {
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
            if (dst_scale != 1.0f) {
                result *= dst_scale;
            }
            return result;
        };
        const float r0 = apply_glu(tmp0, g0);
        const float r1 = apply_glu(tmp1, g1);
        dst[token_idx * stride_col_dst + row_base + 0] = r0;
        dst[token_idx * stride_col_dst + row_base + 1] = r1;
        smem_out[wy * 2 + 0] = r0;
        smem_out[wy * 2 + 1] = r1;
    }

    if (q8_out != nullptr) {
        __syncthreads();
        if (wy == 0) {
            // Bit-exact match to rdna3_swiglu_q8_f32 / quantize_q8_1 (roundf(xi / d) + d * sum(q))
            const float xi   = smem_out[lane];
            const float amax = warp_reduce_max<32>(fabsf(xi));
            const float d    = amax / 127.0f;
            const int8_t q   = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
            const int qsum   = warp_reduce_sum<32, true>((int) q);
            const uint32_t blk_idx = token_idx * (nrows_x >> 5) + blockIdx.x;
            q8_out[blk_idx].qs[lane] = q;
            if (lane == 0) {
                q8_out[blk_idx].ds = make_half2(d, d * qsum);
            }
        }
    }
}

static bool rdna3_launch_mul_mat_vec_q_moe_glu_q8(
        const ggml_type type,
        const void * vx, const void * vgate, const void * vy, const int32_t * ids,
        float * dst, block_q8_1 * q8_out,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t nchannels_dst, const uint32_t ids_stride,
        const ggml_glu_op active_glu, const float glu_limit, const float dst_scale, cudaStream_t stream) {
    const dim3 block_nums(nrows_x / 32, nchannels_dst, ncols_dst);
    const dim3 block_dims(32, 16, 1);
    static const bool rdna3_iq3_lds_lut = []() {
        const char * s = std::getenv("GGML_RDNA3_IQ3_LDS_LUT");
        return !s || s[0] != '0';
    }();
    auto launch = [&](auto type_tag) {
        constexpr ggml_type T = decltype(type_tag)::value;
        if constexpr (T == GGML_TYPE_IQ3_S || T == GGML_TYPE_IQ3_XXS) {
            if (rdna3_iq3_lds_lut) {
                rdna3_mul_mat_vec_q_moe_glu_q8<T, true><<<block_nums, block_dims, 0, stream>>>(
                    vx, vgate, vy, ids, dst, q8_out,
                    ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    ids_stride, active_glu, glu_limit, dst_scale);
                return;
            }
        }
        rdna3_mul_mat_vec_q_moe_glu_q8<T, false><<<block_nums, block_dims, 0, stream>>>(
            vx, vgate, vy, ids, dst, q8_out,
            ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ids_stride, active_glu, glu_limit, dst_scale);
    };
    switch (type) {
        case GGML_TYPE_Q4_0:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q4_1:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_1>{});    return true;
        case GGML_TYPE_Q5_0:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{});    return true;
        case GGML_TYPE_Q5_1:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_1>{});    return true;
        case GGML_TYPE_Q8_0:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_Q2_K:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ2_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        case GGML_TYPE_IQ1_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{});   return true;
        case GGML_TYPE_IQ1_M:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   return true;
        case GGML_TYPE_IQ4_NL:  launch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  launch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        default: return false;
    }
}

static bool rdna3_launch_mul_mat_vec_q_shexp_glu_q8(
        const ggml_type type,
        const void * vx, const void * vgate, const void * vy,
        float * dst, block_q8_1 * q8_out,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ncols_dst,
        const ggml_glu_op active_glu, const float glu_limit, const float dst_scale, cudaStream_t stream) {
    if (ncols_dst < 1 || ncols_dst > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    const dim3 block_nums(nrows_x / 32, 1, ncols_dst);
    const dim3 block_dims(32, 16, 1);
    auto launch = [&](auto type_tag) {
        constexpr ggml_type T = decltype(type_tag)::value;
        rdna3_mul_mat_vec_q_shexp_glu_q8<T><<<block_nums, block_dims, 0, stream>>>(
            vx, vgate, vy, dst, q8_out, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            active_glu, glu_limit, dst_scale);
    };
    switch (type) {
        case GGML_TYPE_Q4_0:   launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});   return true;
        case GGML_TYPE_Q8_0:   launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});   return true;
        case GGML_TYPE_Q3_K:   launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});   return true;
        case GGML_TYPE_Q4_K:   launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});   return true;
        case GGML_TYPE_Q5_K:   launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});   return true;
        case GGML_TYPE_Q6_K:   launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});   return true;
        case GGML_TYPE_IQ3_S:  launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});  return true;
        case GGML_TYPE_IQ4_NL: launch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{}); return true;
        case GGML_TYPE_IQ4_XS: launch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); return true;
        default: return false;
    }
}
#endif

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
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.dst_scale != 1.0f;
    const bool only_dst_scale = fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                                fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.dst_scale != 1.0f;
    if constexpr (c_ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (has_fusion && (c_ncols_dst == 1 || only_dst_scale)) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

#ifdef GGML_USE_HIP
// P0-2: Half-warp K=512 MoE down-projection for qi/vdr == 8 (IQ3_S, IQ3_XXS, IQ2_S):
// 2 half-warps per Wave32 each compute c_rows_per_hw rows across kbx=0..1, eliminating 50% idle lanes.
template <ggml_type type, int c_rows_per_hw, bool use_lds_lut = true>
static __global__ void rdna3_mul_mat_vec_q_moe_hw16(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    GGML_RDNA3_KACQ();
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    constexpr bool has_lds_lut = use_lds_lut && (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS);

    const uint32_t token_idx = threadIdx.y;
    if (token_idx >= ncols_dst) {
        return;
    }

    const uint32_t hw     = threadIdx.x >> 4;
    const uint32_t lane16 = threadIdx.x & 15;
    const uint32_t row_hw = (uint32_t) blockIdx.x * (2 * c_rows_per_hw) + hw * c_rows_per_hw;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y   = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
    const int kbx_offset = channel_x * stride_channel_x + row_hw * stride_row_x;
    const int kbx = lane16 >> 3;
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (lane16 & 7);

    float tmp[c_rows_per_hw] = {};
    if constexpr (has_lds_lut) {
        const block_q8_1 & by = y[kby + (kqs >> 1)];
        int u[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            u[l] = get_int_b4(by.qs, l);
        }
        const float yd = __low2float(by.ds);
#pragma unroll
        for (int i = 0; i < c_rows_per_hw; ++i) {
            if (row_hw + i < nrows_x) {
                if constexpr (type == GGML_TYPE_IQ3_S) {
                    tmp[i] = rdna3_vec_dot_iq3_s_q8_1_u(vx, u, yd, kbx_offset + i * stride_row_x + kbx, kqs);
                } else {
                    tmp[i] = rdna3_vec_dot_iq3_xxs_q8_1_u(vx, u, yd, kbx_offset + i * stride_row_x + kbx, kqs);
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < c_rows_per_hw; ++i) {
            if (row_hw + i < nrows_x) {
                tmp[i] = vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < c_rows_per_hw; ++i) {
        tmp[i] = warp_reduce_sum<16>(tmp[i]);
    }
    if (lane16 == 0) {
#pragma unroll
        for (int i = 0; i < c_rows_per_hw; ++i) {
            if (row_hw + i < nrows_x) {
                dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row_hw + i] = tmp[i];
            }
        }
    }
}
#endif

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.dst_scale != 1.0f;

#ifdef GGML_USE_HIP
    if constexpr (ggml_cuda_type_traits<type>::qk == 256 && (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type)) == 8) {
        static const bool rdna3_moe_down_hw16 = []() {
            const char * s = std::getenv("GGML_RDNA3_MOE_DOWN_HW16");
            return !s || s[0] != '0';
        }();
        static const bool rdna3_iq3_lds_lut = []() {
            const char * s = std::getenv("GGML_RDNA3_IQ3_LDS_LUT");
            return !s || s[0] != '0';
        }();
        static const int rdna3_hw16_rows_env = []() {
            const char * s = std::getenv("GGML_RDNA3_MOE_DOWN_HW16_ROWS");
            return s ? std::atoi(s) : 0;
        }();
        if (rdna3_moe_down_hw16 && type_dst == GGML_TYPE_F32 && !has_fusion && !fusion.shared_up && warp_size == 32 && ncols_x == 512) {
            constexpr bool is_iq3 = (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS);
            const int rows_cfg = rdna3_hw16_rows_env ? rdna3_hw16_rows_env : (is_iq3 ? 4 : 2);
            const int c_rows = (rows_cfg >= 4) ? 4 : 2;
            const int64_t nblocks_rows = (nrows_x + 2 * c_rows - 1) / (2 * c_rows);
            const dim3 block_nums(nblocks_rows, nchannels_dst);
            const dim3 block_dims(32, ncols_dst);
            auto launch_hw16 = [&](auto rows_tag, auto lds_tag) {
                rdna3_mul_mat_vec_q_moe_hw16<type, decltype(rows_tag)::value, decltype(lds_tag)::value>
                    <<<block_nums, block_dims, 0, stream>>>(
                        vx, vy, ids, (float *) dst, ncols_x, nchannels_y, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        ncols_dst, ids_stride);
            };
            if (c_rows == 4) {
                if (is_iq3 && rdna3_iq3_lds_lut) {
                    launch_hw16(std::integral_constant<int, 4>{}, std::true_type{});
                } else {
                    launch_hw16(std::integral_constant<int, 4>{}, std::false_type{});
                }
            } else {
                if (is_iq3 && rdna3_iq3_lds_lut) {
                    launch_hw16(std::integral_constant<int, 2>{}, std::true_type{});
                } else {
                    launch_hw16(std::integral_constant<int, 2>{}, std::false_type{});
                }
            }
            return;
        }
    }
#endif

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
#endif
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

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
        } else if (GGML_CUDA_CC_IS_RDNA(cc)) {
            static const int rdna3_q8_small_k = [] {
                const char * v = std::getenv("GGML_RDNA3_Q8_SMALL_K");
                return v ? std::atoi(v) : 2;
            }();
            if (table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_Q8_0 && c_ncols_dst == 1 && rdna3_q8_small_k > 0) {
                if (rdna3_q8_small_k == 1) {
                    use = blocks_per_row_x < nwarps * blocks_per_iter_1warp;
                } else if (rdna3_q8_small_k == 2) {
                    use = (blocks_per_row_x < nwarps * blocks_per_iter_1warp) ||
                          (blocks_per_row_x == nwarps * blocks_per_iter_1warp && nrows_x >= 2048);
                } else if (rdna3_q8_small_k == 4) {
                    use = (blocks_per_row_x < nwarps * blocks_per_iter_1warp) ||
                          (blocks_per_row_x == nwarps * blocks_per_iter_1warp && nrows_x >= 512);
                } else {
                    use = ncols_x <= 4096 && nrows_x >= 1024;
                }
            } else {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end())) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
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

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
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
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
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
            static constexpr int c_ncols_dst = 2;
            constexpr bool is_rdna3_b4_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
            if constexpr (is_rdna3_b4_wide) {
                static const bool b4_wide = [] {
                    const char * e = std::getenv("GGML_RDNA3_MMVQ_B4_WIDE");
                    return !e || e[0] != '0';
                }();
                if (table_id == MMVQ_PARAMETERS_RDNA3_0 && b4_wide) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            static constexpr int c_ncols_dst = 3;
            constexpr bool is_rdna3_b4_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
            if constexpr (is_rdna3_b4_wide) {
                static const bool b4_wide = [] {
                    const char * e = std::getenv("GGML_RDNA3_MMVQ_B4_WIDE");
                    return !e || e[0] != '0';
                }();
                if (table_id == MMVQ_PARAMETERS_RDNA3_0 && b4_wide) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            static constexpr int c_ncols_dst = 4;
            constexpr bool is_rdna3_b4_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
            if constexpr (is_rdna3_b4_wide) {
                static const bool b4_wide = [] {
                    const char * e = std::getenv("GGML_RDNA3_MMVQ_B4_WIDE");
                    return !e || e[0] != '0';
                }();
                if (table_id == MMVQ_PARAMETERS_RDNA3_0 && b4_wide) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            static constexpr int c_ncols_dst = 5;
            constexpr bool is_rdna3_b6_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
            if constexpr (is_rdna3_b6_wide) {
                static const bool wide_b6 = [] {
                    const char * e = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
                    return !e || std::atoi(e) > 0;
                }();
                if (table_id == MMVQ_PARAMETERS_RDNA3_0 && wide_b6) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            static constexpr int c_ncols_dst = 6;
            constexpr bool is_rdna3_b6_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
            if constexpr (is_rdna3_b6_wide) {
                static const bool wide_b6 = [] {
                    const char * e = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
                    return !e || std::atoi(e) > 0;
                }();
                if (table_id == MMVQ_PARAMETERS_RDNA3_0 && wide_b6) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
#if defined(GGML_USE_HIP)
// WS-20D: Frequency-remapped Q6_K lm_head MMVQ via graph-input int32 vocab LUT (0 extra lm_head VRAM).
template <int ncols_dst>
static __global__ __launch_bounds__(64, 4) void rdna3_mmvq_q6k_vocab_lut(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ y,
        const int32_t    * __restrict__ vocab_lut,
        float            * __restrict__ dst,
        const int blocks_per_row_x,
        const int stride_row_x,
        const int stride_col_y,
        const int stride_col_dst) {
    const int out_row = (int) blockIdx.x;
    const int src_row = vocab_lut[out_row];
    const int lane    = (int) threadIdx.x; // 0..31
    const int wave    = (int) threadIdx.y; // 0..1
    const int tid     = 32 * wave + lane;  // 0..63
    constexpr int qi_per_vdr      = QI6_K / VDR_Q6_K_Q8_1_MMVQ; // 32 / 2 = 16
    constexpr int blocks_per_iter = 64 / qi_per_vdr;             // 4
    const int kqs     = VDR_Q6_K_Q8_1_MMVQ * (tid % qi_per_vdr);

    float tmp[ncols_dst][1] = {{0.0f}};
    const int kbx_offset = src_row * stride_row_x;

    for (int kbx = tid / qi_per_vdr; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K / QK8_1);
        vec_dot_q6_K_q8_1_batched<ncols_dst, 1>(vx, y, kby, stride_col_y, kbx_offset + kbx, kqs, 0, tmp);
    }

    __shared__ float s_buf[ncols_dst][2];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float wsum = warp_reduce_sum<32>(tmp[c][0]);
        if (lane == 0) {
            s_buf[c][wave] = wsum;
        }
    }
    __syncthreads();
    if (wave == 0 && lane < ncols_dst) {
        dst[(int64_t) lane * stride_col_dst + out_row] = s_buf[lane][0] + s_buf[lane][1];
    }
}
#endif

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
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
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const bool only_dst_scale = !fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
                                    !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up &&
                                    fusion->dst_scale != 1.0f;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (only_dst_scale && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE) ||
                      (GGML_CUDA_CC_IS_RDNA3_0(cc) && fusion->gate != nullptr && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE));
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
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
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
        fusion_local.dst_scale = fusion->dst_scale;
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
    const size_t q8_bytes = size_t(ne13) * size_t(ne12) * size_t(ne11) * size_t(ne10_padded) * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> owned(ctx.pool());
    const void * src1_q8_1_d = nullptr;
    bool need_quantize = true;
#ifdef GGML_USE_HIP
    static const bool rdna3_moe_fuse_q8 = []() {
        const char * s = std::getenv("GGML_RDNA3_MOE_FUSE_Q8");
        return s && s[0] != '0';
    }();
    static const bool rdna3_fuse_shared_expert = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_SHARED_EXPERT");
        return s && s[0] != '0';
    }();
    if (ctx.rdna3_cache.enabled && src1->type == GGML_TYPE_F32 && ne13 == 1) {
        if (ne12 == 1 && ne11 >= 1 && ne11 <= 8) {
            if (char * hit = ctx.rdna3_cache.lookup(src1->data, ne10, ne11, src1->nb[1], uint8_t(0))) {
                src1_q8_1_d = hit;
                need_quantize = false;
            } else if (src1->view_src != nullptr && src1->view_offs > 0 &&
                       src1->nb[1] == size_t(ne10) * sizeof(float) && (src1->view_offs % src1->nb[1]) == 0 &&
                       src1->view_src->ne[0] == ne10 && src1->view_src->nb[1] == src1->nb[1]) {
                const int64_t row_off = (int64_t) (src1->view_offs / src1->nb[1]);
                if (row_off + ne11 <= src1->view_src->ne[1]) {
                    if (char * hit = ctx.rdna3_cache.lookup(src1->view_src->data, ne10, src1->view_src->ne[1], src1->nb[1], uint8_t(0))) {
                        src1_q8_1_d = hit + size_t(row_off) * size_t(ne10_padded / QK8_1) * sizeof(block_q8_1);
                        need_quantize = false;
                    }
                }
            }
        } else if (rdna3_moe_fuse_q8 && ids != nullptr) {
            if (ne11 == 1 && ne12 >= 1 && ne12 <= 8 && src1->nb[2] == size_t(ne10) * sizeof(float)) {
                // Phase 4C-1a: RESHAPE([ne10, nt, 1] -> [ne10, 1, nt]) hits exact quantize_q8_1 (is_panel=3) from dsv4_hc_pre
                if (char * hit = ctx.rdna3_cache.lookup(src1->data, ne10, ne12, src1->nb[2], uint8_t(3))) {
                    src1_q8_1_d = hit;
                    need_quantize = false;
                }
            } else if (ne11 > 1 && ggml_is_contiguous(src1) && ne11 * ne12 <= 64) {
                // Phase 4C-1b: Routed MoE SwiGLU output [ne10, n_exp_used, nt] cached under is_panel=3
                if (char * hit = ctx.rdna3_cache.lookup(src1->data, ne10, ne11 * ne12, src1->nb[1], uint8_t(3))) {
                    src1_q8_1_d = hit;
                    need_quantize = false;
                }
            }
        }
    }
#endif
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    if (need_quantize) {
        if (const void * convert_hit = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
            src1_q8_1_d = convert_hit;
            need_quantize = false;
        }
    }
    if (need_quantize) {
        char * src1_q8_1_dst = nullptr;
#ifdef GGML_USE_HIP
        if (ctx.rdna3_cache.enabled && src1->type == GGML_TYPE_F32 && ne13 == 1 && ne12 == 1 && ne11 >= 1 && ne11 <= 8) {
            const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src1->data);
            const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst->data);
            const size_t s_nb = ggml_nbytes(src1);
            const size_t d_nb = ggml_nbytes(dst);
            const bool overlaps_dst = (s_lo < d_lo + d_nb) && (d_lo < s_lo + s_nb);
            if (!overlaps_dst) {
                if (char * slot = ctx.rdna3_cache.allocate(src1->data, s_nb, ne10, ne11, src1->nb[1], uint8_t(0), q8_bytes)) {
                    src1_q8_1_dst = slot;
                }
            }
        }
#endif
        if (!src1_q8_1_dst) {
            src1_q8_1_dst = owned.alloc(q8_bytes);
        }
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_dst, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1_dst;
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

#ifdef GGML_USE_HIP
    if (ctx.rdna3_cache.enabled) {
        ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
    }
    if (dst->type == GGML_TYPE_F32 && fusion && fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
            !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up &&
            GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[ctx.device].cc) &&
            ne03 == 1 && ne13 == 1 && ne3 == 1 && (ne01 % 32) == 0 &&
            ncols_dst >= 1 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        const bool try_moe    = (ids != nullptr) && rdna3_moe_fuse_q8 && ncols_dst > 1;
        const bool try_shared = (ids == nullptr) && rdna3_fuse_shared_expert && nchannels_dst == 1 && ncols_dst >= 2 && ne01 <= 1024;
        if (try_moe || try_shared) {
            block_q8_1 * dst_q8_out = nullptr;
            if (ctx.rdna3_cache.enabled && (ne01 % MATRIX_ROW_PADDING) == 0 && ggml_is_contiguous(dst)) {
                if (try_moe) {
                    const int64_t total_rows = ne1 * ne2;
                    if (total_rows <= 64) {
                        const size_t out_q8_bytes = size_t(total_rows) * size_t(ne01 / QK8_1) * sizeof(block_q8_1);
                        dst_q8_out = reinterpret_cast<block_q8_1 *>(ctx.rdna3_cache.allocate(
                            dst->data, ggml_nbytes(dst), ne01, total_rows, dst->nb[1], uint8_t(3), out_q8_bytes, src1_q8_1_d));
                    }
                } else {
                    const size_t out_q8_bytes = size_t(ne1) * size_t(ne01 / QK8_1) * sizeof(block_q8_1);
                    dst_q8_out = reinterpret_cast<block_q8_1 *>(ctx.rdna3_cache.allocate(
                        dst->data, ggml_nbytes(dst), ne01, ne1, dst->nb[1], uint8_t(0), out_q8_bytes, src1_q8_1_d));
                }
            }
            const uint3 nchannels_y_fd = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
            const bool dispatched = try_moe
                ? rdna3_launch_mul_mat_vec_q_moe_glu_q8(
                    src0->type, src0->data, fusion->gate->data, src1_q8_1_d, ids_d,
                    (float *) dst_d, dst_q8_out, ne00, nchannels_y_fd, ne01,
                    s01, stride_col_y, stride_col_dst,
                    s02, stride_channel_y, stride_channel_dst,
                    ncols_dst, nchannels_dst, ids_stride,
                    fusion->glu_op, fusion->glu_limit, fusion->dst_scale, stream)
                : rdna3_launch_mul_mat_vec_q_shexp_glu_q8(
                    src0->type, src0->data, fusion->gate->data, src1_q8_1_d,
                    (float *) dst_d, dst_q8_out, ne00, ne01,
                    s01, stride_col_y, stride_col_dst,
                    ncols_dst,
                    fusion->glu_op, fusion->glu_limit, fusion->dst_scale, stream);
            if (dispatched) {
                return;
            }
            if (dst_q8_out) {
                ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
            }
        }
    }
#endif

#ifdef GGML_USE_HIP
    if (dst->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_Q6_K && !ids &&
        (!fusion || (!fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && fusion->dst_scale == 1.0f)) &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ncols_dst >= 1 && ncols_dst <= 6 &&
        strcmp(src0->name, "dflash2_vocab_trim_w_lut") == 0) {
        const ggml_tensor * lut_t = (dst->src[4] != nullptr) ? dst->src[4] : ctx.rdna3_dflash2_vocab_lut;
        GGML_ASSERT(lut_t != nullptr && lut_t->data != nullptr && lut_t->type == GGML_TYPE_I32 &&
            lut_t->ne[0] == 1 && lut_t->ne[1] == ne01 && lut_t->ne[2] == 1 && lut_t->ne[3] == 1 &&
            ggml_is_contiguous(lut_t));
        const int32_t * vocab_lut = reinterpret_cast<const int32_t *>(lut_t->data);
        const int blocks_per_row_x = (int) (ne00 / QK_K);
        const dim3 grid((uint32_t) ne01, 1, 1);
        const dim3 block(32, 2, 1);
        const block_q8_1 * y_ptr = reinterpret_cast<const block_q8_1 *>(src1_q8_1_d);
        switch (ncols_dst) {
            case 1: rdna3_mmvq_q6k_vocab_lut<1><<<grid, block, 0, stream>>>(src0->data, y_ptr, vocab_lut, (float *) dst_d, blocks_per_row_x, (int) s01, (int) stride_col_y, (int) stride_col_dst); return;
            case 2: rdna3_mmvq_q6k_vocab_lut<2><<<grid, block, 0, stream>>>(src0->data, y_ptr, vocab_lut, (float *) dst_d, blocks_per_row_x, (int) s01, (int) stride_col_y, (int) stride_col_dst); return;
            case 3: rdna3_mmvq_q6k_vocab_lut<3><<<grid, block, 0, stream>>>(src0->data, y_ptr, vocab_lut, (float *) dst_d, blocks_per_row_x, (int) s01, (int) stride_col_y, (int) stride_col_dst); return;
            case 4: rdna3_mmvq_q6k_vocab_lut<4><<<grid, block, 0, stream>>>(src0->data, y_ptr, vocab_lut, (float *) dst_d, blocks_per_row_x, (int) s01, (int) stride_col_y, (int) stride_col_dst); return;
            case 5: rdna3_mmvq_q6k_vocab_lut<5><<<grid, block, 0, stream>>>(src0->data, y_ptr, vocab_lut, (float *) dst_d, blocks_per_row_x, (int) s01, (int) stride_col_y, (int) stride_col_dst); return;
            case 6: rdna3_mmvq_q6k_vocab_lut<6><<<grid, block, 0, stream>>>(src0->data, y_ptr, vocab_lut, (float *) dst_d, blocks_per_row_x, (int) s01, (int) stride_col_y, (int) stride_col_dst); return;
            default: break;
        }
    }
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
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
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

#ifdef GGML_USE_HIP
// Phase 4D-1: Fused HC down-projection Q8_0 (8192 -> 260) + SCALE(0.25) + VIEW(256) + SiLU
// Eliminates rdna3_scale_silu_q8_256 (80 launches/step) with 0-ULP match to mul_mat_vec_q + scale_silu.
template <int ncols_dst>
static __global__ __launch_bounds__(128, 4) void rdna3_hc_down_scale_silu_q8_0(
        const void       * __restrict__ w,
        const block_q8_1 * __restrict__ y,
        float            * __restrict__ scale_dst,
        float            * __restrict__ silu_dst,
        const int stride_row_x,
        const int stride_col_y,
        const int64_t sd1,
        const float scale) {
    GGML_RDNA3_KACQ();
    const int row  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3

    const int kbx0 = lane >> 2;         // 0..7
    const int iqs  = (lane & 3) * 2;    // 0, 2, 4, 6

    float tmp[ncols_dst][1] = {};
    for (int kbx = warp * 8; kbx < stride_row_x; kbx += 32) {
        vec_dot_q8_0_q8_1_batched<ncols_dst, 1>(
            w, y, kbx + kbx0, stride_col_y, row * stride_row_x + kbx + kbx0, iqs, 0, tmp);
    }

    __shared__ float smem[3][ncols_dst][32];
    if (warp > 0) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            smem[warp - 1][c][lane] = tmp[c][0];
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        float v = tmp[c][0];
        v += smem[0][c][lane];
        v += smem[1][c][lane];
        v += smem[2][c][lane];
        v = warp_reduce_sum<32, true>(v);
        if (lane == 0) {
            const float val = v * scale;
            scale_dst[(int64_t) c * sd1 + row] = val;
            if (row < 256) {
                silu_dst[(int64_t) c * 256 + row] = val / (1.0f + expf(-val));
            }
        }
    }
}

bool ggml_cuda_op_rdna3_hc_down_scale_silu_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * x,
        ggml_tensor * scale_dst, ggml_tensor * silu_dst, float scale) {
    const int64_t ne00      = w->ne[0];
    const int64_t nrows     = w->ne[1];
    const int64_t ncols_dst = x->ne[1];
    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 ||
        scale_dst->type != GGML_TYPE_F32 || silu_dst->type != GGML_TYPE_F32 ||
        (ne00 % 1024) != 0 || nrows < 256 || nrows > 512 ||
        ncols_dst < 1 || ncols_dst > MMVQ_MAX_BATCH_SIZE ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(scale_dst) || !ggml_is_contiguous(silu_dst) ||
        x->nb[0] != sizeof(float)) {
        return false;
    }

    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const int stride_row_x    = (int) (ne00 / QK8_0);
    const int stride_col_y    = (int) (ne10_padded / QK8_1);
    const size_t q8_bytes     = size_t(ncols_dst) * size_t(stride_col_y) * sizeof(block_q8_1);
    cudaStream_t stream       = ctx.stream();

    ggml_cuda_pool_alloc<char> owned(ctx.pool());
    const block_q8_1 * y_ptr = nullptr;
    if (ctx.rdna3_cache.enabled) {
        if (char * hit = ctx.rdna3_cache.lookup(x->data, ne00, ncols_dst, x->nb[1], uint8_t(0))) {
            y_ptr = reinterpret_cast<const block_q8_1 *>(hit);
        }
    }
    if (y_ptr == nullptr) {
        owned.alloc(q8_bytes);
        quantize_row_q8_1_cuda(
            x->data, x->type, owned.get(),
            ne00, x->nb[1] / sizeof(float), 1, 1,
            ne10_padded, ncols_dst, 1, 1, stream);
        y_ptr = reinterpret_cast<const block_q8_1 *>(owned.get());
    }

    if (ctx.rdna3_cache.enabled) {
        ctx.rdna3_cache.invalidate_range(scale_dst->data, ggml_nbytes(scale_dst));
        ctx.rdna3_cache.invalidate_range(silu_dst->data, ggml_nbytes(silu_dst));
    }

    const dim3 grid((uint32_t) nrows, 1, 1);
    const dim3 block(32, 4, 1);
    const int64_t sd1 = scale_dst->nb[1] / sizeof(float);
    auto launch = [&](auto tag) {
        constexpr int NC = decltype(tag)::value;
        rdna3_hc_down_scale_silu_q8_0<NC><<<grid, block, 0, stream>>>(
            w->data, y_ptr,
            static_cast<float *>(scale_dst->data),
            static_cast<float *>(silu_dst->data),
            stride_row_x, stride_col_y, sd1, scale);
    };
    switch (ncols_dst) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return true;
}

// Phase 4D-2: Fused HC up-projection Q6_K (256 -> 8192) + DSV4_HC_PRE_GATED + Q8/MMQ/Q8_EXACT cache
// 1024 threads (32 warps = 64 half-warps) per block x 64 blocks = 2048 waves;
// coalesced hc_norm prefetch into LDS in parallel with lo_silu Q8_1 quantization; 2 Q6_K rows/half-warp.
template <ggml_type wtype, int ncols_dst, bool emit_q8, bool emit_mmq, bool emit_mmq_d4, bool emit_q8_exact>
static __global__ __launch_bounds__(1024, 1) void rdna3_hc_up_pre_kernel(
        const void  * __restrict__ w_up,
        const float * __restrict__ lo_silu,
        const float * __restrict__ hc_norm,
        float       * __restrict__ dst,
        const int64_t lo_s1,
        const int64_t xn_s1,
        const int64_t xn_s2,
        const int64_t dst_s1,
        const float   scale,
        block_q8_1  * __restrict__ q8_out,
        int4        * __restrict__ mmq_q8_out,
        int4        * __restrict__ mmq_d4_out,
        block_q8_1  * __restrict__ q8_exact_out) {
    GGML_RDNA3_KACQ();
    const int tid     = threadIdx.x; // 0..1023
    const int warp    = tid >> 5;    // 0..31
    const int lane    = tid & 31;    // 0..31
    const int i0_base = blockIdx.x * 32;

    __shared__ block_q8_1 smem_y[ncols_dst][8];
    __shared__ float      smem_w[ncols_dst][4][32];

    // Step 1: Warps 0..7 quantize lo_silu [256, ncols_dst] into smem_y (0-ULP match to rdna3_scale_silu_q8_256)
    if (warp < 8) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float yv   = lo_silu[(int64_t) c * lo_s1 + tid];
            const float amax = warp_reduce_max<32>(fabsf(yv));
            const float d    = amax / 127.0f;
            const int8_t q   = (amax == 0.0f) ? 0 : (int8_t) roundf(yv / d);
            const int qsum   = warp_reduce_sum<32, true>((int) q);
            smem_y[c][warp].qs[lane] = q;
            if (lane == 0) {
                smem_y[c][warp].ds = make_half2(d, d * qsum);
            }
        }
    }
    __syncthreads();

    // Step 2: 64 half-warps cover all (32 i0s x 2 h-pairs) = only 2 rows per half-warp!
    const int hw       = tid >> 4; // 0..63
    const int lane16   = tid & 15; // 0..15
    const int i0_local = hw & 31;  // 0..31
    const int h_pair   = hw >> 5;  // 0 or 1
    const int i0       = i0_base + i0_local;

    if constexpr (wtype == GGML_TYPE_Q6_K) {
        const int iqs = lane16 * 2;
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int h = h_pair * 2 + hp;
            float tmp[ncols_dst][1] = {};
            if constexpr (ncols_dst == 1) {
                tmp[0][0] = vec_dot_q6_K_q8_1(w_up, &smem_y[0][0], i0 + h * 2048, iqs);
            } else {
                vec_dot_q6_K_q8_1_batched<ncols_dst, 1>(
                    w_up, &smem_y[0][0], 0, 8, i0 + h * 2048, iqs, 0, tmp);
            }
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                const float g = warp_reduce_sum<16>(tmp[c][0]);
                if (lane16 == 0) {
                    smem_w[c][h][i0_local] = 1.0f / (1.0f + expf(-g));
                }
            }
        }
    } else if constexpr (wtype == GGML_TYPE_Q8_0) {
        const int blk_idx = lane16 >> 1; // 0..7
        const int qhalf   = lane16 & 1;  // 0 or 1 (16 int8s per half-block = 4 int32s)
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int h = h_pair * 2 + hp;
            const block_q8_0 * bx = ((const block_q8_0 *) w_up) + (int64_t)(i0 + h * 2048) * 8 + blk_idx;
            const float wd = __half2float(bx->d);
            const int w0 = get_int_b2(bx->qs, 4 * qhalf + 0);
            const int w1 = get_int_b2(bx->qs, 4 * qhalf + 1);
            const int w2 = get_int_b2(bx->qs, 4 * qhalf + 2);
            const int w3 = get_int_b2(bx->qs, 4 * qhalf + 3);
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                const block_q8_1 & by = smem_y[c][blk_idx];
                const int y0 = get_int_b4(by.qs, 4 * qhalf + 0);
                const int y1 = get_int_b4(by.qs, 4 * qhalf + 1);
                const int y2 = get_int_b4(by.qs, 4 * qhalf + 2);
                const int y3 = get_int_b4(by.qs, 4 * qhalf + 3);
                int sumi = 0;
                sumi = ggml_cuda_dp4a(w0, y0, sumi);
                sumi = ggml_cuda_dp4a(w1, y1, sumi);
                sumi = ggml_cuda_dp4a(w2, y2, sumi);
                sumi = ggml_cuda_dp4a(w3, y3, sumi);
                const float val = (wd * __low2float(by.ds)) * float(sumi);
                const float g = warp_reduce_sum<16>(val);
                if (lane16 == 0) {
                    smem_w[c][h][i0_local] = 1.0f / (1.0f + expf(-g));
                }
            }
        }
    }
    __syncthreads();

    // Step 3: Exact 0-ULP FMA reduction over h=0..3 (matches dsv4_hc_pre_f32) + store dst + emit Q8/Q8_EXACT/MMQ
    if (warp < ncols_dst) {
        const int it = warp;
        const int i0_out = i0_base + lane;
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float xv = hc_norm[i0_out + (int64_t) h * xn_s1 + (int64_t) it * xn_s2];
            sum += xv * smem_w[it][h][lane];
        }
        const float out_val = scale * sum;
        dst[(int64_t) it * dst_s1 + i0_out] = out_val;

        float amax = 0.0f;
        if constexpr (emit_q8 || emit_mmq || emit_mmq_d4 || emit_q8_exact) {
            amax = warp_reduce_max<32>(fabsf(out_val));
        }

        if constexpr (emit_q8) {
            const float d    = amax / 127.0f;
            const int8_t q   = (amax == 0.0f) ? 0 : (int8_t) roundf(out_val / d);
            const int qsum   = warp_reduce_sum<32, true>((int) q);
            const int64_t blk_idx = (int64_t) it * 64 + (i0_out >> 5);
            q8_out[blk_idx].qs[lane] = q;
            if (lane == 0) {
                q8_out[blk_idx].ds = make_half2(d, d * qsum);
            }
        } else {
            GGML_UNUSED(q8_out);
        }

        if constexpr (emit_q8_exact) {
            const float d  = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(out_val / d);
            const int qsum = warp_reduce_sum<32, true>((int) q);
            const int64_t blk_idx = (int64_t) it * 64 + (i0_out >> 5);
            q8_exact_out[blk_idx].qs[lane] = q;
            if (lane == 0) {
                q8_exact_out[blk_idx].ds = make_half2(d, d * qsum);
            }
        } else {
            GGML_UNUSED(q8_exact_out);
        }

        if constexpr (emit_mmq || emit_mmq_d4) {
            const int s = (i0_out & 255) >> 5;
            const int64_t unit = i0_out >> 8;
            const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            const int8_t qm   = (int8_t) roundf(out_val * d_inv);
            const float dm    = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
            if constexpr (emit_mmq) {
                int4 * yg = mmq_q8_out + unit * MMQ_FEW_WMMA_Q8_1_INT4;
                const float sum_m = dm * float(warp_reduce_sum<32>((int) qm));
                ((int8_t *) yg)[(s * MMQ_FEW_WMMA_NCOLS + it) * 32 + lane] = qm;
                if (lane == 0) {
                    int * ds = (int *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (it & 1)) * 8 + (it >> 1);
                    *(half2 *) ds = make_half2(dm, sum_m);
                }
                if (it == 0) {
                    for (int g = ncols_dst; g < MMQ_FEW_WMMA_NCOLS; ++g) {
                        ((int8_t *) yg)[(s * MMQ_FEW_WMMA_NCOLS + g) * 32 + lane] = 0;
                        if (lane == 0) {
                            int * ds = (int *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (g & 1)) * 8 + (g >> 1);
                            *ds = 0;
                        }
                    }
                }
            } else {
                GGML_UNUSED(mmq_q8_out);
            }
            if constexpr (emit_mmq_d4) {
                int4 * yg = mmq_d4_out + unit * MMQ_FEW_WMMA_Q8_1_INT4;
                ((int8_t *) yg)[(s * MMQ_FEW_WMMA_NCOLS + it) * 32 + lane] = qm;
                if (lane == 0) {
                    float * ds = (float *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (it & 1)) * 8 + (it >> 1);
                    *ds = dm;
                }
                if (it == 0) {
                    for (int g = ncols_dst; g < MMQ_FEW_WMMA_NCOLS; ++g) {
                        ((int8_t *) yg)[(s * MMQ_FEW_WMMA_NCOLS + g) * 32 + lane] = 0;
                        if (lane == 0) {
                            int * ds = (int *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (g & 1)) * 8 + (g >> 1);
                            *ds = 0;
                        }
                    }
                }
            } else {
                GGML_UNUSED(mmq_d4_out);
            }
        } else {
            GGML_UNUSED(mmq_q8_out);
            GGML_UNUSED(mmq_d4_out);
        }
    }
}

template <ggml_type wtype, int ncols_dst>
static void rdna3_launch_hc_up_pre(
        const void * w_up, const float * lo_silu, const float * hc_norm, float * dst,
        int64_t lo_s1, int64_t xn_s1, int64_t xn_s2, int64_t dst_s1, float scale,
        block_q8_1 * q8_out, int4 * mmq_q8_out, int4 * mmq_d4_out, block_q8_1 * q8_exact_out, cudaStream_t stream) {
    const dim3 grid(64, 1, 1);
    const dim3 block(1024, 1, 1);
    auto launch = [&](auto eq8, auto emmq, auto ed4, auto eex) {
        rdna3_hc_up_pre_kernel<wtype, ncols_dst, decltype(eq8)::value, decltype(emmq)::value, decltype(ed4)::value, decltype(eex)::value>
            <<<grid, block, 0, stream>>>(
                w_up, lo_silu, hc_norm, dst,
                lo_s1, xn_s1, xn_s2, dst_s1, scale,
                q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out);
    };
    if (q8_out && mmq_d4_out && q8_exact_out) {
        launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
    } else if (q8_out && mmq_d4_out) {
        launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
    } else if (q8_out && mmq_q8_out && q8_exact_out) {
        launch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
    } else if (q8_out && mmq_q8_out) {
        launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    } else if (q8_out && q8_exact_out) {
        launch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
    } else if (q8_out) {
        launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
}

template <ggml_type wtype>
static bool ggml_cuda_op_rdna3_hc_up_pre_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * lo_silu,
        const ggml_tensor * hc_norm, ggml_tensor * dst, float scale, int mmq_mode) {
    const int64_t ncols_dst = lo_silu->ne[1];
    if (w->type != wtype || w->ne[0] != 256 || w->ne[1] != 8192 ||
        lo_silu->type != GGML_TYPE_F32 || lo_silu->ne[0] != 256 ||
        hc_norm->type != GGML_TYPE_F32 || hc_norm->ne[0] != 2048 || hc_norm->ne[1] != 4 || hc_norm->ne[2] != ncols_dst ||
        dst->type != GGML_TYPE_F32 || dst->ne[0] != 2048 || dst->ne[1] != ncols_dst ||
        ncols_dst < 1 || ncols_dst > MMVQ_MAX_BATCH_SIZE ||
        !ggml_is_contiguous(w) || lo_silu->nb[0] != sizeof(float) ||
        hc_norm->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || dst->nb[1] != 2048 * sizeof(float)) {
        return false;
    }

    static const bool rdna3_gdn_mmq_norm = []() {
        const char * s = std::getenv("GGML_RDNA3_GDN_MMQ_NORM");
        return s && s[0] != '0';
    }();
    static const bool rdna3_moe_fuse_q8 = []() {
        const char * s = std::getenv("GGML_RDNA3_MOE_FUSE_Q8");
        return s && s[0] != '0';
    }();

    block_q8_1 * q8_out       = nullptr;
    block_q8_1 * q8_exact_out = nullptr;
    int4       * mmq_q8_out   = nullptr;
    int4       * mmq_d4_out   = nullptr;
    if (ctx.rdna3_cache.enabled) {
        ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
        const size_t q8_bytes = size_t(ncols_dst) * 64 * sizeof(block_q8_1);
        q8_out = reinterpret_cast<block_q8_1 *>(ctx.rdna3_cache.allocate(
            dst->data, ggml_nbytes(dst), 2048, ncols_dst, dst->nb[1], uint8_t(0), q8_bytes));
        if (rdna3_moe_fuse_q8) {
            q8_exact_out = reinterpret_cast<block_q8_1 *>(ctx.rdna3_cache.allocate(
                dst->data, ggml_nbytes(dst), 2048, ncols_dst, dst->nb[1], uint8_t(3), q8_bytes));
        }
        if (rdna3_gdn_mmq_norm && ncols_dst >= 2 && mmq_mode != 0) {
            const size_t mmq_bytes = size_t(2048 / QK_K) * MMQ_FEW_WMMA_Q8_1_INT4 * sizeof(int4);
            if (mmq_mode == 2) {
                mmq_d4_out = reinterpret_cast<int4 *>(ctx.rdna3_cache.allocate(
                    dst->data, ggml_nbytes(dst), 2048, ncols_dst, dst->nb[1], uint8_t(4), mmq_bytes));
            } else {
                mmq_q8_out = reinterpret_cast<int4 *>(ctx.rdna3_cache.allocate(
                    dst->data, ggml_nbytes(dst), 2048, ncols_dst, dst->nb[1], uint8_t(2), mmq_bytes));
            }
        }
    }

    const int64_t lo_s1  = lo_silu->nb[1] / sizeof(float);
    const int64_t xn_s1  = hc_norm->nb[1] / sizeof(float);
    const int64_t xn_s2  = hc_norm->nb[2] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);
    cudaStream_t stream  = ctx.stream();
    switch (ncols_dst) {
        case 1: rdna3_launch_hc_up_pre<wtype, 1>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 2: rdna3_launch_hc_up_pre<wtype, 2>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 3: rdna3_launch_hc_up_pre<wtype, 3>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 4: rdna3_launch_hc_up_pre<wtype, 4>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 5: rdna3_launch_hc_up_pre<wtype, 5>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 6: rdna3_launch_hc_up_pre<wtype, 6>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 7: rdna3_launch_hc_up_pre<wtype, 7>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        case 8: rdna3_launch_hc_up_pre<wtype, 8>(w->data, (const float *)lo_silu->data, (const float *)hc_norm->data, (float *)dst->data, lo_s1, xn_s1, xn_s2, dst_s1, scale, q8_out, mmq_q8_out, mmq_d4_out, q8_exact_out, stream); break;
        default: return false;
    }
    return true;
}

bool ggml_cuda_op_rdna3_hc_up_pre_q6_K(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * lo_silu,
        const ggml_tensor * hc_norm, ggml_tensor * dst, float scale, int mmq_mode) {
    return ggml_cuda_op_rdna3_hc_up_pre_impl<GGML_TYPE_Q6_K>(ctx, w, lo_silu, hc_norm, dst, scale, mmq_mode);
}

bool ggml_cuda_op_rdna3_hc_up_pre_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * lo_silu,
        const ggml_tensor * hc_norm, ggml_tensor * dst, float scale, int mmq_mode) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_HC_UP_PRE_Q8_0");
        return !s || s[0] != '0';
    }();
    if (!en) {
        return false;
    }
    return ggml_cuda_op_rdna3_hc_up_pre_impl<GGML_TYPE_Q8_0>(ctx, w, lo_silu, hc_norm, dst, scale, mmq_mode);
}
#endif
