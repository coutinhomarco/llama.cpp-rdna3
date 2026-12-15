#include "common-context.cuh"
#include "fill.cuh"
#include "convert.cuh"

#define CUDA_FILL_BLOCK_SIZE 256

template <typename T>
static __global__ void fill_kernel(T * dst, const int64_t k, const T value) {
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    dst[i] = value;
}

static __global__ void fill_kernel_u4(uint4 * __restrict__ dst, const int64_t k4, const uint4 value) {
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    dst[i] = value;
}

void ggml_cuda_op_fill_value(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float value) {
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t k = ggml_nelements(dst);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(dst_d) & 15) == 0;

    switch (dst->type) {
        case GGML_TYPE_F32:
            if (aligned16 && (k % 4) == 0 && k >= 1024) {
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                const uint4 v4 = make_uint4(bits, bits, bits, bits);
                const int64_t k4 = k / 4;
                const int64_t nb = (k4 + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                fill_kernel_u4<<<nb, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((uint4 *)dst_d, k4, v4);
            } else {
                const int64_t nb = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                fill_kernel<<<nb, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((float *)dst_d, k, value);
            }
            break;
        case GGML_TYPE_F16:
            if (aligned16 && (k % 8) == 0 && k >= 2048) {
                const half hv = ggml_cuda_cast<half>(value);
                uint16_t h16;
                memcpy(&h16, &hv, sizeof(h16));
                const uint32_t h32 = uint32_t(h16) | (uint32_t(h16) << 16);
                const uint4 v4 = make_uint4(h32, h32, h32, h32);
                const int64_t k8 = k / 8;
                const int64_t nb = (k8 + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                fill_kernel_u4<<<nb, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((uint4 *)dst_d, k8, v4);
            } else {
                const int64_t nb = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                fill_kernel<<<nb, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((half *)dst_d, k, ggml_cuda_cast<half>(value));
            }
            break;
        case GGML_TYPE_BF16:
            if (aligned16 && (k % 8) == 0 && k >= 2048) {
                const nv_bfloat16 bv = ggml_cuda_cast<nv_bfloat16>(value);
                uint16_t b16;
                memcpy(&b16, &bv, sizeof(b16));
                const uint32_t b32 = uint32_t(b16) | (uint32_t(b16) << 16);
                const uint4 v4 = make_uint4(b32, b32, b32, b32);
                const int64_t k8 = k / 8;
                const int64_t nb = (k8 + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                fill_kernel_u4<<<nb, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((uint4 *)dst_d, k8, v4);
            } else {
                const int64_t nb = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                fill_kernel<<<nb, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((nv_bfloat16 *)dst_d, k, ggml_cuda_cast<nv_bfloat16>(value));
            }
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

void ggml_cuda_op_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float value;
    memcpy(&value, dst->op_params, sizeof(float));
    ggml_cuda_op_fill_value(ctx, dst, value);
}
