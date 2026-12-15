#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

#ifdef GGML_USE_HIP
// WS-18A: RDNA3 indirect-kv_rows GQA=8 Q5_0/Q4_0 Sparse Flash Attention consuming ctx.rdna3_qsa_sparse
bool ggml_cuda_flash_attn_ext_rdna3_qsa_gqa8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
