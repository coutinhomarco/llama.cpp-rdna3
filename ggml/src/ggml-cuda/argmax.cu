#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __device__ __forceinline__ bool argmax_better(const float val, const int col, const float maxval, const int argmax) {
    return (val > maxval) || (val == maxval && col < argmax);
}

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = INT_MAX;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (argmax_better(val, col, maxval, argmax)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (argmax_better(val, col, maxval, argmax)) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            } else {
                maxval = -INFINITY;
                argmax = INT_MAX;
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (argmax_better(val, col, maxval, argmax)) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = (argmax == INT_MAX) ? 0 : argmax;
    }
}

// Fast 2-stage multi-block float4 argmax for large vocab (e.g. 248320) & small nrows (1..16)
static __global__ void argmax_f32_part(
        const float * __restrict__ x,
        float       * __restrict__ part_val,
        int32_t     * __restrict__ part_idx,
        const int32_t ncols,
        const int32_t n_parts) {
    const int32_t part = blockIdx.x;
    const int32_t row  = blockIdx.y;

    const float4 * __restrict__ rowx4 = reinterpret_cast<const float4 *>(x + (int64_t) row * ncols);
    const int32_t ncols4 = ncols >> 2;

    const int32_t chunk4 = (ncols4 + n_parts - 1) / n_parts;
    const int32_t beg4   = part * chunk4;
    const int32_t end4   = min(ncols4, beg4 + chunk4);

    float maxval = -INFINITY;
    int   argmax = INT_MAX;

    for (int32_t i4 = beg4 + threadIdx.x; i4 < end4; i4 += blockDim.x) {
        const float4 v = rowx4[i4];
        const int32_t base = i4 << 2;
        if (argmax_better(v.x, base + 0, maxval, argmax)) { maxval = v.x; argmax = base + 0; }
        if (argmax_better(v.y, base + 1, maxval, argmax)) { maxval = v.y; argmax = base + 1; }
        if (argmax_better(v.z, base + 2, maxval, argmax)) { maxval = v.z; argmax = base + 2; }
        if (argmax_better(v.w, base + 3, maxval, argmax)) { maxval = v.w; argmax = base + 3; }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (argmax_better(val, col, maxval, argmax)) {
            maxval = val;
            argmax = col;
        }
    }

    constexpr int max_warps = 256 / WARP_SIZE;
    __shared__ float shared_maxval[max_warps];
    __shared__ int   shared_argmax[max_warps];
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;

    if (lane_id == 0) {
        shared_maxval[warp_id] = maxval;
        shared_argmax[warp_id] = argmax;
    }
    __syncthreads();

    if (warp_id == 0) {
        if (lane_id < n_warps) {
            maxval = shared_maxval[lane_id];
            argmax = shared_argmax[lane_id];
        } else {
            maxval = -INFINITY;
            argmax = INT_MAX;
        }
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
            const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
            if (argmax_better(val, col, maxval, argmax)) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            part_val[row * n_parts + part] = maxval;
            part_idx[row * n_parts + part] = argmax;
        }
    }
}

static __global__ void argmax_f32_final(
        const float   * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t       * __restrict__ dst,
        const int32_t n_parts) {
    const int32_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;

    float maxval = -INFINITY;
    int   argmax = INT_MAX;
    if (tid < n_parts) {
        maxval = part_val[row * n_parts + tid];
        argmax = part_idx[row * n_parts + tid];
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (argmax_better(val, col, maxval, argmax)) {
            maxval = val;
            argmax = col;
        }
    }

    if (tid == 0) {
        dst[row] = (argmax == INT_MAX) ? 0 : argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    if (nrows <= 16 && ne00 >= 32768 && ne00 <= INT32_MAX && (ne00 & 3) == 0 && (((uintptr_t) src0_d) & 15) == 0) {
        constexpr int32_t n_parts = 16;
        ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), (size_t) nrows * n_parts);
        ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), (size_t) nrows * n_parts);
        const dim3 grid1(n_parts, (uint32_t) nrows, 1);
        const dim3 block1(256, 1, 1);
        argmax_f32_part<<<grid1, block1, 0, stream>>>(src0_d, part_val.get(), part_idx.get(), (int32_t) ne00, n_parts);
        argmax_f32_final<<<(uint32_t) nrows, WARP_SIZE, 0, stream>>>(part_val.get(), part_idx.get(), dst_d, n_parts);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
