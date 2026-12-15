#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    if (value == 0.0f) {
        value = 0.0f; // map -0.0f to +0.0f so ties match IEEE-754 == (lowest index wins)
    }
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

#ifdef GGML_USE_HIP
// Package 3D-1: 2-stage Block Top-K for small k (e.g. DFlash2 k=16 over vocab logits)
// Replaces 10-launch 4-pass radix top-k with 2 single-pass launches (~64 us -> ~8 us).
static __device__ __forceinline__ bool rdna3_topk_better(uint32_t ka, int ia, uint32_t kb, int ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (ka > kb) || (ka == kb && ia < ib);
}

template<int ELEMS_PER_THREAD>
static __global__ __launch_bounds__(256) void rdna3_topk_part(
        const float * __restrict__ src,
        uint32_t    * __restrict__ tmp_keys,
        int         * __restrict__ tmp_idxs,
        const int ncols,
        const int k,
        const int n_blocks) {
    static_assert(ELEMS_PER_THREAD >= 1 && ELEMS_PER_THREAD <= 32, "ELEMS_PER_THREAD must fit in uint32_t mask");
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = 256 / warp_size;
    constexpr int block_elems = 256 * ELEMS_PER_THREAD;

    const int bid    = blockIdx.x;
    const int row    = blockIdx.y;
    const int tid    = threadIdx.x;
    const int lane   = tid % warp_size;
    const int warp   = tid / warp_size;
    const int base_c = bid * block_elems + tid;

    const float * row_src = src + (size_t) row * ncols;
    uint32_t k_reg[ELEMS_PER_THREAD];
    uint32_t valid_mask = 0;
#pragma unroll
    for (int m = 0; m < ELEMS_PER_THREAD; ++m) {
        const int c = base_c + m * 256;
        if (c < ncols) {
            k_reg[m] = top_k_float_to_ordered(row_src[c]);
            valid_mask |= (1u << m);
        } else {
            k_reg[m] = 0;
        }
    }

    __shared__ uint32_t s_k[nwarps];
    __shared__ int      s_i[nwarps];
    __shared__ int      s_win_i;

    const size_t out_base = ((size_t) row * n_blocks + bid) * k;
    for (int r = 0; r < k; ++r) {
        uint32_t bk = 0;
        int      bi = -1;
#pragma unroll
        for (int m = 0; m < ELEMS_PER_THREAD; ++m) {
            if (valid_mask & (1u << m)) {
                const int c = base_c + m * 256;
                if (rdna3_topk_better(k_reg[m], c, bk, bi)) {
                    bk = k_reg[m];
                    bi = c;
                }
            }
        }
#pragma unroll
        for (int off = warp_size / 2; off > 0; off >>= 1) {
            const uint32_t ok = ggml_cuda_shfl_xor(bk, off, warp_size);
            const int      oi = ggml_cuda_shfl_xor(bi, off, warp_size);
            if (rdna3_topk_better(ok, oi, bk, bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_k[warp] = bk;
            s_i[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t wk = (lane < nwarps) ? s_k[lane] : 0;
            int      wi = (lane < nwarps) ? s_i[lane] : -1;
#pragma unroll
            for (int off = nwarps / 2; off > 0; off >>= 1) {
                const uint32_t ok = ggml_cuda_shfl_xor(wk, off, warp_size);
                const int      oi = ggml_cuda_shfl_xor(wi, off, warp_size);
                if (rdna3_topk_better(ok, oi, wk, wi)) {
                    wk = ok;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_win_i = wi;
                tmp_keys[out_base + r] = wk;
                tmp_idxs[out_base + r] = wi;
            }
        }
        __syncthreads();
        const int win_i = s_win_i;
        if (win_i >= base_c) {
            const int diff = win_i - base_c;
            if ((diff & 255) == 0) {
                const int wm = diff >> 8;
                if (wm < ELEMS_PER_THREAD) {
                    valid_mask &= ~(1u << wm);
                }
            }
        }
    }
}

static __global__ __launch_bounds__(256) void rdna3_topk_final(
        const uint32_t * __restrict__ tmp_keys,
        const int      * __restrict__ tmp_idxs,
        int            * __restrict__ dst,
        const int M,
        const int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = 256 / warp_size;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    __shared__ uint32_t sk[4096];
    __shared__ int      si[4096];
    __shared__ uint32_t s_k[nwarps];
    __shared__ int      s_i[nwarps];
    __shared__ int      s_p[nwarps];

    const uint32_t * row_k = tmp_keys + (size_t) row * M;
    const int      * row_i = tmp_idxs + (size_t) row * M;
    for (int j = tid; j < M; j += 256) {
        sk[j] = row_k[j];
        si[j] = row_i[j];
    }
    __syncthreads();

    int * row_dst = dst + (size_t) row * k;
    for (int r = 0; r < k; ++r) {
        uint32_t bk = 0;
        int      bi = -1;
        int      bp = -1;
        for (int j = tid; j < M; j += 256) {
            const int      ci = si[j];
            const uint32_t ck = sk[j];
            if (rdna3_topk_better(ck, ci, bk, bi)) {
                bk = ck;
                bi = ci;
                bp = j;
            }
        }
#pragma unroll
        for (int off = warp_size / 2; off > 0; off >>= 1) {
            const uint32_t ok = ggml_cuda_shfl_xor(bk, off, warp_size);
            const int      oi = ggml_cuda_shfl_xor(bi, off, warp_size);
            const int      op = ggml_cuda_shfl_xor(bp, off, warp_size);
            if (rdna3_topk_better(ok, oi, bk, bi)) {
                bk = ok;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            s_k[warp] = bk;
            s_i[warp] = bi;
            s_p[warp] = bp;
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t wk = (lane < nwarps) ? s_k[lane] : 0;
            int      wi = (lane < nwarps) ? s_i[lane] : -1;
            int      wp = (lane < nwarps) ? s_p[lane] : -1;
#pragma unroll
            for (int off = nwarps / 2; off > 0; off >>= 1) {
                const uint32_t ok = ggml_cuda_shfl_xor(wk, off, warp_size);
                const int      oi = ggml_cuda_shfl_xor(wi, off, warp_size);
                const int      op = ggml_cuda_shfl_xor(wp, off, warp_size);
                if (rdna3_topk_better(ok, oi, wk, wi)) {
                    wk = ok;
                    wi = oi;
                    wp = op;
                }
            }
            if (lane == 0) {
                row_dst[r] = wi;
                if (wp >= 0) {
                    si[wp] = -1;
                }
            }
        }
        __syncthreads();
    }
}
#endif

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef GGML_USE_HIP
    static const bool fast_topk_en = []() {
        const char * s = std::getenv("GGML_RDNA3_FAST_TOPK");
        return !s || s[0] != '0';
    }();
    if (fast_topk_en && GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[device].cc) &&
        k >= 1 && k <= 64 && nrows >= 1 && nrows <= 16 && ncols >= 4096 && ncols <= 262144) {
        int elems_per_thread = 0;
        int n_blocks = 0;
        for (int ept : {4, 8, 16}) {
            const int block_elems = 256 * ept;
            const int nb = (int) ((ncols + block_elems - 1) / block_elems);
            if (nb * (int) k <= 4096) {
                elems_per_thread = ept;
                n_blocks = nb;
                break;
            }
        }
        if (elems_per_thread > 0) {
            const int M = n_blocks * (int) k;
            const size_t tmp_elems = std::max<size_t>((size_t) nrows * M, (size_t) 6 * 4096);
            ggml_cuda_pool_alloc<uint32_t> tmp_keys(pool, tmp_elems);
            ggml_cuda_pool_alloc<int>      tmp_idxs(pool, tmp_elems);
            if (elems_per_thread == 4) {
                rdna3_topk_part<4><<<dim3((uint32_t) n_blocks, (uint32_t) nrows), 256, 0, stream>>>(
                    src0_d, tmp_keys.get(), tmp_idxs.get(), (int) ncols, (int) k, n_blocks);
            } else if (elems_per_thread == 8) {
                rdna3_topk_part<8><<<dim3((uint32_t) n_blocks, (uint32_t) nrows), 256, 0, stream>>>(
                    src0_d, tmp_keys.get(), tmp_idxs.get(), (int) ncols, (int) k, n_blocks);
            } else {
                rdna3_topk_part<16><<<dim3((uint32_t) n_blocks, (uint32_t) nrows), 256, 0, stream>>>(
                    src0_d, tmp_keys.get(), tmp_idxs.get(), (int) ncols, (int) k, n_blocks);
            }
            rdna3_topk_final<<<(uint32_t) nrows, 256, 0, stream>>>(
                tmp_keys.get(), tmp_idxs.get(), dst_d, M, (int) k);
            return;
        }
    }
#endif

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
