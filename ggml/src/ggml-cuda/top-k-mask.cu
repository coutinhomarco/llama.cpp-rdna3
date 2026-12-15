#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "rdna3-kacq.cuh"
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
    GGML_RDNA3_KACQ();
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

// ============================================================================
// WS-18B: Multi-WG Parallel Top-K -> Compact kv_rows[B][MAX_ACTIVE] + kv_count[B]
// Zero cooperative launch (uses RDNA3 coherent atomic last-block glc/ACQ_REL),
// zero dense -INF mask fill, 100% HIP-Graph replay safe (self-zeroing state).
// ============================================================================

static __device__ __forceinline__ void rdna3_scan256_find_kth(
        const uint32_t * __restrict__ s_hist,
        const int n_bins_per_thr, // 4 (1024 bins) or 16 (4096 bins)
        const uint32_t k_target,
        const int tid,
        uint32_t * s_warp,
        uint32_t & out_bin,
        uint32_t & out_rem,
        bool & out_found,
        uint32_t & out_total) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t lsum = 0u;
    const int base_bin = tid * n_bins_per_thr;
    for (int j = 0; j < n_bins_per_thr; ++j) {
        lsum += s_hist[base_bin + j];
    }
    uint32_t w_inc = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up(w_inc, off, 32);
        if (lane >= off) {
            w_inc += up;
        }
    }
    if (lane == 31) {
        s_warp[warp] = w_inc;
    }
    __syncthreads();
    uint32_t w_base = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            w_base += s_warp[w];
        }
    }
    const uint32_t t_base = w_base + (w_inc - lsum);
    const uint32_t t_end  = w_base + w_inc;
    out_total = w_base + s_warp[7];
    out_found = (t_base < k_target && t_end >= k_target);
    if (out_found) {
        uint32_t acc = t_base;
        for (int j = 0; j < n_bins_per_thr; ++j) {
            const uint32_t c = s_hist[base_bin + j];
            if (acc + c >= k_target) {
                out_bin = (uint32_t)(base_bin + j);
                out_rem = k_target - acc;
                break;
            }
            acc += c;
        }
    }
}

static __global__ __launch_bounds__(256, 4) void rdna3_qsa_topk_hist_kernel(
        const float * __restrict__ score,
        uint32_t    * __restrict__ g_hist,       // [B, 4096]
        uint32_t    * __restrict__ g_done,       // [B]
        uint32_t    * __restrict__ g_thresh_bin, // [B]
        uint32_t    * __restrict__ g_rem_ties,   // [B]
        const int64_t n_pool,
        const int64_t n_top,
        const int64_t ss0,
        const int64_t ss1) {
    const int tid = threadIdx.x; // 0..255
    const int bx  = blockIdx.x;
    const int G   = gridDim.x;
    const int b   = blockIdx.y;

    __shared__ uint32_t s_hist[4096];
    __shared__ uint32_t s_warp[8];
    __shared__ int      s_last;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_hist[tid + j * 256] = 0u;
    }
    __syncthreads();

    const float * score_row = score + (int64_t) b * ss1;
    const int64_t chunk     = (n_pool + G - 1) / G;
    const int64_t p_beg     = (int64_t) bx * chunk;
    const int64_t p_end     = min(n_pool, p_beg + chunk);

    const int lane_h = tid & 31;
    for (int64_t p_base = p_beg; p_base < p_end; p_base += 256) {
        const int64_t p = p_base + tid;
        bool is_zero = false;
        if (p < p_end) {
            const float sv = score_row[p * ss0];
            if (sv == 0.0f) {
                is_zero = true;
            } else if (sv > -INFINITY) {
                const uint32_t key = rdna3_float_to_desc_key(sv);
                atomicAdd(&s_hist[key >> 20], 1u);
            }
        }
        const uint32_t z_cnt = (uint32_t) __popcll(__ballot(is_zero));
        if (lane_h == 0 && z_cnt > 0u) {
            atomicAdd(&s_hist[2047], z_cnt);
        }
    }
    __syncthreads();

    uint32_t * g_hist_b = g_hist + (size_t) b * 4096;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = tid + j * 256;
        const uint32_t c = s_hist[idx];
        if (c) {
            __hip_atomic_fetch_add(&g_hist_b[idx], c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&g_done[b], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (prev == (uint32_t)(G - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }

    if (tid == 0) {
        __hip_atomic_store(&g_done[b], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    // Load global histogram coherently into registers + self-zero g_hist_b for HIP graph replay
    uint32_t c[16];
    uint32_t lsum = 0u;
    const int base_bin = tid * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t v = __hip_atomic_load(&g_hist_b[base_bin + j], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        c[j] = v;
        lsum += v;
        if (v) {
            __hip_atomic_store(&g_hist_b[base_bin + j], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t w_inc = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up(w_inc, off, 32);
        if (lane >= off) {
            w_inc += up;
        }
    }
    if (lane == 31) {
        s_warp[warp] = w_inc;
    }
    __syncthreads();

    uint32_t w_base = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            w_base += s_warp[w];
        }
    }
    const uint32_t t_base = w_base + (w_inc - lsum);
    const uint32_t t_end  = w_base + w_inc;

    const uint32_t k_target = (uint32_t) n_top;
    if (t_base < k_target && t_end >= k_target) {
        uint32_t acc = t_base;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (acc + c[j] >= k_target) {
                __hip_atomic_store(&g_thresh_bin[b], (uint32_t)(base_bin + j), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&g_rem_ties[b], k_target - acc, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                break;
            }
            acc += c[j];
        }
    }
    if (tid == 255 && t_end < k_target) {
        __hip_atomic_store(&g_thresh_bin[b], 4096u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_rem_ties[b], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

static __device__ __forceinline__ void rdna3_emit_pool_cells(
        const int64_t p,
        const int32_t * __restrict__ blocks,
        const int64_t n_blk,
        const int64_t sb0,
        const int64_t sb1,
        const int64_t n_kv,
        int32_t * __restrict__ kv_rows_b,
        uint32_t * __restrict__ g_emit_b,
        const uint32_t max_active) {
    if (!blocks) {
        if (p >= 0 && p < n_kv) {
            const uint32_t pos = __hip_atomic_fetch_add(g_emit_b, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (pos < max_active) {
                kv_rows_b[pos] = (int32_t) p;
            }
        }
        return;
    }
    int32_t vals[8];
    uint32_t vc = 0u;
    for (int64_t k = 0; k < n_blk; ++k) {
        const int32_t c = blocks[k * sb0 + p * sb1];
        if (c >= 0 && c < n_kv) {
            if (vc < 8u) {
                vals[vc] = c;
            }
            ++vc;
        }
    }
    if (vc > 0u) {
        const uint32_t base = __hip_atomic_fetch_add(g_emit_b, vc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (vc <= 8u) {
            for (uint32_t j = 0; j < vc; ++j) {
                if (base + j < max_active) {
                    kv_rows_b[base + j] = vals[j];
                }
            }
        } else {
            uint32_t j = 0;
            for (int64_t k = 0; k < n_blk; ++k) {
                const int32_t c = blocks[k * sb0 + p * sb1];
                if (c >= 0 && c < n_kv) {
                    if (base + j < max_active) {
                        kv_rows_b[base + j] = c;
                    }
                    ++j;
                }
            }
        }
    }
}

static __global__ __launch_bounds__(256, 4) void rdna3_qsa_topk_emit_kernel(
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        const uint32_t * __restrict__ g_thresh_bin, // [B]
        const uint32_t * __restrict__ g_rem_ties,   // [B]
        uint32_t      * __restrict__ g_done,        // [B]
        uint32_t      * __restrict__ g_emit_cnt,    // [B]
        uint32_t      * __restrict__ g_tie_cnt,     // [B]
        uint32_t      * __restrict__ g_tie_keys,    // [B, MAX_TIES]
        int32_t       * __restrict__ g_tie_pools,   // [B, MAX_TIES]
        int32_t       * __restrict__ kv_rows,       // [B, MAX_ACTIVE]
        int32_t       * __restrict__ kv_count,      // [B]
        const int64_t n_kv,
        const int64_t n_pool,
        const int64_t n_blk,
        const int64_t n_extra,
        const int64_t ss0, const int64_t ss1,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1) {
    constexpr uint32_t MAX_ACTIVE = ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_ACTIVE;
    constexpr uint32_t MAX_TIES   = ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_TIES;

    const int tid = threadIdx.x;
    const int bx  = blockIdx.x;
    const int G   = gridDim.x;
    const int b   = blockIdx.y;

    const uint32_t thresh_bin = g_thresh_bin[b];
    const uint32_t rem_ties   = g_rem_ties[b];

    const float * score_row = score + (int64_t) b * ss1;
    int32_t * kv_rows_b     = kv_rows + (size_t) b * MAX_ACTIVE;
    uint32_t * tie_keys_b   = g_tie_keys  + (size_t) b * MAX_TIES;
    int32_t  * tie_pools_b  = g_tie_pools + (size_t) b * MAX_TIES;

    const int64_t chunk = (n_pool + G - 1) / G;
    const int64_t p_beg = (int64_t) bx * chunk;
    const int64_t p_end = min(n_pool, p_beg + chunk);

    for (int64_t p = p_beg + tid; p < p_end; p += 256) {
        const float sv = score_row[p * ss0];
        if (sv > -INFINITY) {
            const uint32_t key = rdna3_float_to_desc_key(sv);
            const uint32_t bin = key >> 20;
            if (bin < thresh_bin) {
                rdna3_emit_pool_cells(p, blocks, n_blk, sb0, sb1, n_kv, kv_rows_b, &g_emit_cnt[b], MAX_ACTIVE);
            } else if (bin == thresh_bin && rem_ties > 0u) {
                const uint32_t t_idx = __hip_atomic_fetch_add(&g_tie_cnt[b], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (t_idx < MAX_TIES) {
                    __hip_atomic_store(&tie_keys_b[t_idx],  key,        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&tie_pools_b[t_idx], (int32_t)p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&g_done[b], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (prev == (uint32_t)(G - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }

    // Last block resolves ties in thresh_bin (exact key DESC, pool_idx ASC), appends tail_idxs, writes kv_count, resets counters.
    const uint32_t n_ties = __hip_atomic_load(&g_tie_cnt[b], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

    __shared__ uint32_t s_h[1024];
    __shared__ uint32_t s_tk[2048];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_sel_bin;
    __shared__ uint32_t s_sel_rem;
    __shared__ uint32_t s_eq_cnt;
    __shared__ uint32_t s_ties_taken;

    if (rem_ties > 0u && n_ties > 0u) {
        if (n_ties <= MAX_TIES) {
            if (n_ties <= rem_ties) {
                for (uint32_t i = tid; i < n_ties; i += 256) {
                    const int32_t p = __hip_atomic_load(&tie_pools_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    rdna3_emit_pool_cells((int64_t) p, blocks, n_blk, sb0, sb1, n_kv, kv_rows_b, &g_emit_cnt[b], MAX_ACTIVE);
                }
            } else {
                const bool use_lds_tk = (n_ties <= 2048u);
                if (use_lds_tk) {
                    for (uint32_t i = tid; i < n_ties; i += 256) {
                        s_tk[i] = __hip_atomic_load(&tie_keys_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    __syncthreads();
                }
                auto load_tk = [&](uint32_t idx) -> uint32_t {
                    return use_lds_tk ? s_tk[idx] : __hip_atomic_load(&tie_keys_b[idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                };

                // Pass 0: bits 19..10 (1024 bins)
#pragma unroll
                for (int j = 0; j < 4; ++j) s_h[tid + j * 256] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < n_ties; i += 256) {
                    const uint32_t key = load_tk(i);
                    atomicAdd(&s_h[(key >> 10) & 0x3FFu], 1u);
                }
                __syncthreads();
                uint32_t b0 = 0u, rem0 = 0u, tot0 = 0u; bool found0 = false;
                rdna3_scan256_find_kth(s_h, 4, rem_ties, tid, s_warp, b0, rem0, found0, tot0);
                if (found0) { s_sel_bin = b0; s_sel_rem = rem0; }
                __syncthreads();
                const uint32_t k_b0  = s_sel_bin;
                const uint32_t k_rem0 = s_sel_rem;

                // Pass 1: bits 9..0 (1024 bins)
#pragma unroll
                for (int j = 0; j < 4; ++j) s_h[tid + j * 256] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < n_ties; i += 256) {
                    const uint32_t key = load_tk(i);
                    if (((key >> 10) & 0x3FFu) == k_b0) {
                        atomicAdd(&s_h[key & 0x3FFu], 1u);
                    }
                }
                __syncthreads();
                uint32_t b1 = 0u, rem1 = 0u, tot1 = 0u; bool found1 = false;
                rdna3_scan256_find_kth(s_h, 4, k_rem0, tid, s_warp, b1, rem1, found1, tot1);
                if (found1) { s_sel_bin = b1; s_sel_rem = rem1; }
                if (tid == 0) { s_eq_cnt = 0u; }
                __syncthreads();

                const uint32_t exact_thresh = (thresh_bin << 20) | (k_b0 << 10) | s_sel_bin;
                const uint32_t exact_rem    = s_sel_rem;

                // Emit strictly better keys, count exact-key ties
                for (uint32_t i = tid; i < n_ties; i += 256) {
                    const uint32_t key = load_tk(i);
                    if (key < exact_thresh) {
                        const int32_t p = __hip_atomic_load(&tie_pools_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                        rdna3_emit_pool_cells((int64_t) p, blocks, n_blk, sb0, sb1, n_kv, kv_rows_b, &g_emit_cnt[b], MAX_ACTIVE);
                    } else if (key == exact_thresh) {
                        atomicAdd(&s_eq_cnt, 1u);
                    }
                }
                __syncthreads();

                if (s_eq_cnt <= exact_rem) {
                    for (uint32_t i = tid; i < n_ties; i += 256) {
                        const uint32_t key = load_tk(i);
                        if (key == exact_thresh) {
                            const int32_t p = __hip_atomic_load(&tie_pools_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                            rdna3_emit_pool_cells((int64_t) p, blocks, n_blk, sb0, sb1, n_kv, kv_rows_b, &g_emit_cnt[b], MAX_ACTIVE);
                        }
                    }
                } else {
                    // Exact lowest-pool_idx tie-breaking via 2-pass 10-bit radix on pool_idx (supports up to 1M pools)
#pragma unroll
                    for (int j = 0; j < 4; ++j) s_h[tid + j * 256] = 0u;
                    __syncthreads();
                    for (uint32_t i = tid; i < n_ties; i += 256) {
                        const uint32_t key = load_tk(i);
                        if (key == exact_thresh) {
                            const uint32_t pu = (uint32_t) __hip_atomic_load(&tie_pools_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                            atomicAdd(&s_h[(pu >> 10) & 0x3FFu], 1u);
                        }
                    }
                    __syncthreads();
                    uint32_t pb0 = 0u, prem0 = 0u, ptot0 = 0u; bool pfound0 = false;
                    rdna3_scan256_find_kth(s_h, 4, exact_rem, tid, s_warp, pb0, prem0, pfound0, ptot0);
                    if (pfound0) { s_sel_bin = pb0; s_sel_rem = prem0; }
                    __syncthreads();
                    const uint32_t k_pb0  = s_sel_bin;
                    const uint32_t k_prem = s_sel_rem;

#pragma unroll
                    for (int j = 0; j < 4; ++j) s_h[tid + j * 256] = 0u;
                    __syncthreads();
                    for (uint32_t i = tid; i < n_ties; i += 256) {
                        const uint32_t key = load_tk(i);
                        if (key == exact_thresh) {
                            const uint32_t pu = (uint32_t) __hip_atomic_load(&tie_pools_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                            if (((pu >> 10) & 0x3FFu) == k_pb0) {
                                atomicAdd(&s_h[pu & 0x3FFu], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    uint32_t pb1 = 0u, prem1 = 0u, ptot1 = 0u; bool pfound1 = false;
                    rdna3_scan256_find_kth(s_h, 4, k_prem, tid, s_warp, pb1, prem1, pfound1, ptot1);
                    if (pfound1) { s_sel_bin = pb1; }
                    __syncthreads();
                    const uint32_t thresh_pool = (k_pb0 << 10) | s_sel_bin;

                    for (uint32_t i = tid; i < n_ties; i += 256) {
                        const uint32_t key = load_tk(i);
                        if (key == exact_thresh) {
                            const uint32_t pu = (uint32_t) __hip_atomic_load(&tie_pools_b[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                            if (pu <= thresh_pool) {
                                rdna3_emit_pool_cells((int64_t) pu, blocks, n_blk, sb0, sb1, n_kv, kv_rows_b, &g_emit_cnt[b], MAX_ACTIVE);
                            }
                        }
                    }
                }
            }
        } else {
            // Degenerate fallback (n_ties > MAX_TIES, e.g. >4096 pools with identical top-12 bits such as 0.0f)
#pragma unroll
            for (int j = 0; j < 4; ++j) s_h[tid + j * 256] = 0u;
            __syncthreads();
            for (int64_t p = tid; p < n_pool; p += 256) {
                const float sv = score_row[p * ss0];
                if (sv > -INFINITY) {
                    const uint32_t key = rdna3_float_to_desc_key(sv);
                    if ((key >> 20) == thresh_bin) {
                        atomicAdd(&s_h[(key >> 10) & 0x3FFu], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t b0 = 0u, rem0 = 0u, tot0 = 0u; bool found0 = false;
            rdna3_scan256_find_kth(s_h, 4, rem_ties, tid, s_warp, b0, rem0, found0, tot0);
            if (found0) { s_sel_bin = b0; s_sel_rem = rem0; }
            __syncthreads();
            const uint32_t k_b0  = s_sel_bin;
            const uint32_t k_rem0 = s_sel_rem;

#pragma unroll
            for (int j = 0; j < 4; ++j) s_h[tid + j * 256] = 0u;
            __syncthreads();
            for (int64_t p = tid; p < n_pool; p += 256) {
                const float sv = score_row[p * ss0];
                if (sv > -INFINITY) {
                    const uint32_t key = rdna3_float_to_desc_key(sv);
                    if ((key >> 20) == thresh_bin && ((key >> 10) & 0x3FFu) == k_b0) {
                        atomicAdd(&s_h[key & 0x3FFu], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t b1 = 0u, rem1 = 0u, tot1 = 0u; bool found1 = false;
            rdna3_scan256_find_kth(s_h, 4, k_rem0, tid, s_warp, b1, rem1, found1, tot1);
            if (found1) { s_sel_bin = b1; s_sel_rem = rem1; }
            if (tid == 0) { s_ties_taken = 0u; }
            __syncthreads();

            const uint32_t exact_thresh = (thresh_bin << 20) | (k_b0 << 10) | s_sel_bin;
            const uint32_t exact_rem    = s_sel_rem;
            const int warp = tid >> 5;
            const int lane = tid & 31;

            for (int64_t base = 0; base < n_pool; base += 256) {
                const int64_t p = base + tid;
                bool is_lt = false;
                bool is_eq = false;
                if (p < n_pool) {
                    const float sv = score_row[p * ss0];
                    if (sv > -INFINITY) {
                        const uint32_t key = rdna3_float_to_desc_key(sv);
                        if ((key >> 20) == thresh_bin) {
                            is_lt = (key < exact_thresh);
                            is_eq = (key == exact_thresh);
                        }
                    }
                }
                const uint64_t mask_eq  = __ballot(is_eq);
                const uint32_t w_cnt    = (uint32_t) __popcll(mask_eq);
                const uint64_t lo_mask  = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
                const uint32_t lane_off = (uint32_t) __popcll(mask_eq & lo_mask);
                if (lane == 0) {
                    s_warp[warp] = w_cnt;
                }
                __syncthreads();
                uint32_t warp_off = 0u, chunk_ties = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) warp_off += s_warp[w];
                    chunk_ties += s_warp[w];
                }
                const uint32_t tie_rank = s_ties_taken + warp_off + lane_off;
                if (is_lt || (is_eq && tie_rank < exact_rem)) {
                    rdna3_emit_pool_cells(p, blocks, n_blk, sb0, sb1, n_kv, kv_rows_b, &g_emit_cnt[b], MAX_ACTIVE);
                }
                __syncthreads();
                if (tid == 0) {
                    s_ties_taken += chunk_ties;
                }
                __syncthreads();
            }
        }
    }

    // Append valid tail/extra cells
    for (int64_t i = tid; i < n_extra; i += 256) {
        const int32_t c = extra[i * se0 + (int64_t) b * se1];
        if (c >= 0 && c < n_kv) {
            const uint32_t pos = __hip_atomic_fetch_add(&g_emit_cnt[b], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (pos < MAX_ACTIVE) {
                kv_rows_b[pos] = c;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t final_cnt = __hip_atomic_load(&g_emit_cnt[b], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        kv_count[b] = (int32_t) min(final_cnt, MAX_ACTIVE);
        __hip_atomic_store(&g_done[b],     0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_emit_cnt[b], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_tie_cnt[b],  0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

bool ggml_cuda_op_rdna3_indexer_topk_compact(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * top_k,
        const ggml_tensor * dst) {
    auto & sb = ctx.rdna3_qsa_sparse;
    if (!sb.base) {
        return false;
    }
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    if (!mask || !score || top_k->src[0] != score || score->type != GGML_TYPE_F32 ||
        dst->ne[1] <= 0 || dst->ne[1] > sb.MAX_B || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t n_kv    = mask->ne[0];
    const int64_t n_pool  = score->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;
    const int64_t B       = dst->ne[1];
    if (n_top <= 0 || n_pool <= 0 || n_pool > (1LL << 20) || (blocks && blocks->ne[1] != n_pool) ||
        n_top * n_blk + n_extra > sb.MAX_ACTIVE) {
        return false;
    }

    const uint32_t G = (n_pool <= 4096) ? 8u : ((n_pool <= 8192) ? 16u : 32u);
    const dim3 grid_dims(G, (uint32_t) B, 1);
    const dim3 block_dims(256, 1, 1);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    rdna3_qsa_topk_hist_kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
        (const float *) score->data,
        sb.hist, sb.block_done, sb.thresh_bin, sb.rem_ties,
        n_pool, n_top,
        score->nb[0] / sf, score->nb[1] / sf);

    rdna3_qsa_topk_emit_kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
        (const float *) score->data,
        blocks ? (const int32_t *) blocks->data : nullptr,
        extra  ? (const int32_t *) extra->data  : nullptr,
        sb.thresh_bin, sb.rem_ties,
        sb.block_done, sb.emit_cnt, sb.tie_cnt,
        sb.tie_keys, sb.tie_pools,
        sb.kv_rows, sb.kv_count,
        n_kv, n_pool, n_blk, n_extra,
        score->nb[0] / sf, score->nb[1] / sf,
        blocks ? blocks->nb[0] / si : 0, blocks ? blocks->nb[1] / si : 0,
        extra  ? extra->nb[0]  / si : 0, extra  ? extra->nb[1]  / si : 0);

    return true;
}
#endif

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }
    __syncthreads();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if (e < n_top*n_blk) {
            const int64_t k = e / n_blk;
            const int32_t p = picks[k];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < k);
            }
            d = r*n_blk + e % n_blk;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const size_t smem = top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
