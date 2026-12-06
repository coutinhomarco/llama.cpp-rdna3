#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

#ifdef GGML_USE_HIP
static __device__ __forceinline__ uint32_t rdna3_float_to_desc_key(float f) {
    if (f == 0.0f) {
        f = 0.0f; // normalize -0.0f to +0.0f
    }
    const uint32_t u = __float_as_uint(f);
    // Ascending order-preserving: negative -> ~u, non-negative -> u | 0x80000000u.
    // Invert for descending (larger float -> smaller uint32_t key).
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~asc;
}

// Phase 4E-2: Fused TOP_K + TOP_K_MASK (replaces k_argsort_f32_i32 + copyBufferRectAligned + top_k_mask_kernel).
// 100% HIP-graph capture-safe; fast path when n_top >= n_pool; O(N) 4-pass 8-bit MSB radix select with exact
// lowest-index stable tie-breaking for arbitrary n_pool (tested across N in {64, 512, 2048, 8192, 32768}).
template <typename T>
static __global__ __launch_bounds__(512) void rdna3_indexer_topk_mask_kernel(
        const T * __restrict__ mask,
        const float * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        T * __restrict__ dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pool, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec,
        const T const_mask_val = ggml_cuda_cast<T>(0.0f)) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1 * ne2);
    const int tid    = threadIdx.x; // 0..511

    const T     * mask_row  = mask ? (mask + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3) : nullptr;
    T           * dst_row   = dst   + i1 * sd1 + i2 * sd2 + i3 * sd3;
    const float * score_row = score + i1 * ss1 + i2 * ss2 + i3 * ss3;

    // Step 1: Fill dst_row with -INFINITY
    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4) / sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = tid; i < n_kv / nv; i += 512) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = tid; i < n_kv; i += 512) {
            dst_row[i] = ninf;
        }
    }
    __syncthreads();

    // Step 2: Scatter extra/tail cells
    for (int64_t i = tid; i < n_extra; i += 512) {
        const int32_t c = extra[i * se0 + i1 * se1 + i2 * se2 + i3 * se3];
        if (c >= 0 && c < n_kv) {
            dst_row[c] = mask_row ? mask_row[c] : const_mask_val;
        }
    }

    auto scatter_pool = [&](int64_t p) {
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row ? mask_row[p] : const_mask_val;
            }
            return;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row ? mask_row[c] : const_mask_val;
            }
        }
    };

    // Step 3A: Fast path when n_top >= n_pool (all live pools selected, zero sorting!)
    if (n_top >= n_pool) {
        for (int64_t p = tid; p < n_pool; p += 512) {
            if (score_row[p * ss0] > -INFINITY) {
                scatter_pool(p);
            }
        }
        return;
    }

    // Step 3B: Exact 4-pass 8-bit MSB radix select (n_top < n_pool) with lowest-index stable tie-breaking
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_k_rem;
    __shared__ uint32_t s_ties_taken;
    __shared__ uint32_t s_warp_cnt[16];

    if (tid == 0) {
        s_prefix     = 0u;
        s_k_rem      = (uint32_t) n_top;
        s_ties_taken = 0u;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) {
            s_hist[tid] = 0u;
        }
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        const uint32_t match_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        for (int64_t p = tid; p < n_pool; p += 512) {
            const uint32_t key = rdna3_float_to_desc_key(score_row[p * ss0]);
            if (pass == 0 || ((key & match_mask) == cur_prefix)) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            const uint32_t krem = s_k_rem;
            for (uint32_t b = 0; b < 256u; ++b) {
                const uint32_t c = s_hist[b];
                if (acc + c >= krem) {
                    s_prefix = cur_prefix | (b << shift);
                    s_k_rem  = krem - acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh    = s_prefix;
    const uint32_t need_ties = s_k_rem;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int64_t base = 0; base < n_pool; base += 512) {
        const int64_t p = base + tid;
        bool is_lt = false;
        bool is_eq = false;
        float sv   = -INFINITY;
        if (p < n_pool) {
            sv = score_row[p * ss0];
            const uint32_t key = rdna3_float_to_desc_key(sv);
            is_lt = (key < thresh);
            is_eq = (key == thresh);
        }

        const uint64_t mask_eq = __ballot(is_eq);
        const uint32_t w_cnt   = (uint32_t) __popcll(mask_eq);
        const uint64_t lo_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        const uint32_t lane_off = (uint32_t) __popcll(mask_eq & lo_mask);
        if (lane == 0) {
            s_warp_cnt[warp] = w_cnt;
        }
        __syncthreads();

        uint32_t warp_off = 0u;
        uint32_t chunk_ties = 0u;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (w < warp) {
                warp_off += s_warp_cnt[w];
            }
            chunk_ties += s_warp_cnt[w];
        }
        const uint32_t tie_rank = s_ties_taken + warp_off + lane_off;
        if ((is_lt || (is_eq && tie_rank < need_ties)) && sv > -INFINITY) {
            scatter_pool(p);
        }
        __syncthreads();
        if (tid == 0) {
            s_ties_taken += chunk_ties;
        }
        __syncthreads();
    }
}

bool ggml_cuda_op_rdna3_indexer_topk_mask(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * top_k,
        ggml_tensor * dst,
        bool use_const_mask,
        float const_mask_val) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    if (!mask || !score || top_k->src[0] != score || score->type != GGML_TYPE_F32 ||
        (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) ||
        mask->type != dst->type) {
        return false;
    }
    const int64_t n_kv   = mask->ne[0];
    const int64_t n_pool = score->ne[0];
    const int64_t n_top  = top_k->ne[0];
    if (n_top <= 0 || n_pool <= 0 || (blocks && blocks->ne[1] != n_pool)) {
        return false;
    }

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        const bool vec = (n_kv * sizeof(T)) % sizeof(int4) == 0 &&
            dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
            (uintptr_t) dst->data % sizeof(int4) == 0;
        const size_t si = sizeof(int32_t);
        const size_t sf = sizeof(float);
        const dim3 block_dims(512, 1, 1);
        const dim3 grid_dims((uint32_t) ggml_nrows(dst), 1, 1);
        rdna3_indexer_topk_mask_kernel<T><<<grid_dims, block_dims, 0, ctx.stream()>>>(
            use_const_mask ? nullptr : (const T *) mask->data, (const float *) score->data,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            n_top, n_pool, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1] / sizeof(T), mask->nb[2] / sizeof(T), mask->nb[3] / sizeof(T),
            dst->nb[1]  / sizeof(T), dst->nb[2]  / sizeof(T), dst->nb[3]  / sizeof(T),
            score->nb[0] / sf, score->nb[1] / sf, score->nb[2] / sf, score->nb[3] / sf,
            blocks ? blocks->nb[0] / si : 0, blocks ? blocks->nb[1] / si : 0,
            extra  ? extra->nb[0]  / si : 0, extra  ? extra->nb[1]  / si : 0,
            extra  ? extra->nb[2]  / si : 0, extra  ? extra->nb[3]  / si : 0,
            vec, ggml_cuda_cast<T>(const_mask_val));
    };
    if (dst->type == GGML_TYPE_F16) {
        launch(half(0));
    } else {
        launch(float(0));
    }
    return true;
}
#endif
