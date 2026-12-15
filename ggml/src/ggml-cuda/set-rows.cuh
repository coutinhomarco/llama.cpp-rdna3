#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#ifdef GGML_USE_HIP
bool ggml_cuda_op_rdna3_qsa_pack_zero_set_rows(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * k_raw,
    const ggml_tensor * k_idxs,
    ggml_tensor * dst);
#endif
