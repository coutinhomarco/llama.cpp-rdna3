#pragma once

#include "common-context.cuh"

#ifdef GGML_USE_HIP
bool ggml_cuda_mmb_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

void ggml_cuda_mmb_set_active_ctx(const ggml_backend_cuda_context * ctx);
void ggml_cuda_mmb_begin_graph();
void ggml_cuda_mmb_invalidate_range(const void * ptr, size_t bytes);
void ggml_cuda_mmb_end_graph(const ggml_backend_cuda_context * ctx);
void ggml_cuda_mmb_destroy_ctx(const ggml_backend_cuda_context * ctx);
void ggml_cuda_mmb_release_all();
#endif
