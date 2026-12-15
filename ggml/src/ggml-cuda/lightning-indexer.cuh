#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

#ifdef GGML_USE_HIP
bool ggml_cuda_lightning_indexer_const_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float const_w);
bool ggml_cuda_lightning_indexer_const_w_indirect(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_tensor * k_src,
        const ggml_tensor * k_idxs,
        float const_w);
#endif
