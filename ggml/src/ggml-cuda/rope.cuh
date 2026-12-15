#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// out: the SET_ROWS or CPY that takes the rope result
void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * out);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out);

#ifdef GGML_USE_HIP
void ggml_cuda_op_rms_norm_mul_rope_fwht256_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * fwht_dst);

bool ggml_cuda_op_rms_norm_mul_rope_fwht256_set_rows_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows);

bool ggml_cuda_op_rdna3_qsa_kpool_mean_norm_rope_set_rows(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * rows_3d,
    float scale_val,
    const ggml_tensor * rms_norm,
    const ggml_tensor * mul_w,
    const ggml_tensor * rope,
    ggml_tensor * set_rows);

bool ggml_cuda_op_rdna3_qsa_kpool_gather_mean_norm_rope_set_rows(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * key_gate,
    const ggml_tensor * member_idxs,
    int kpool,
    int n_new,
    float scale_val,
    const ggml_tensor * rms_norm,
    const ggml_tensor * mul_w,
    const ggml_tensor * rope,
    ggml_tensor * set_rows);
#endif
