#include "common-context.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#ifdef GGML_USE_HIP
bool ggml_cuda_op_rdna3_indexer_topk_mask(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * top_k,
    ggml_tensor * dst,
    bool use_const_mask = false,
    float const_mask_val = 0.0f);

// WS-18B: Multi-WG parallel Top-K emitting compact kv_rows[B][MAX_ACTIVE] + kv_count[B]
// into ctx.rdna3_qsa_sparse (eliminates dense -INF mask fill and 4-WG bottleneck).
bool ggml_cuda_op_rdna3_indexer_topk_compact(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * top_k,
    const ggml_tensor * dst);
#endif

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
