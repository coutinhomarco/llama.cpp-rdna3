#pragma once

#include "common-context.cuh"

#ifdef GGML_USE_HIP
bool ggml_cuda_op_gated_delta_net_chunked_bf16_gfx11(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * state_d_ext = nullptr);
#endif
