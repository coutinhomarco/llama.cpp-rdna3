#include "common.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#ifdef GGML_USE_HIP
bool ggml_cuda_op_rdna3_indexer_topk_mask(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * top_k,
    ggml_tensor * dst,
    bool use_const_mask = false,
    float const_mask_val = 0.0f);
#endif
