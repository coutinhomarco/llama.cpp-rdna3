#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include <type_traits>

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

#ifdef GGML_USE_HIP
// Exact 0-ULP Q5_0 dequantizer using 2-byte-aligned nontemporal loads (eliminates L2/IC pollution).
static __device__ __forceinline__ void dequantize_q5_0_nt_f4(const void * __restrict__ vx, float4 & dst, const int i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;
    const int ib    =  i0 / QK5_0;
    const int idq   =  i0 % QK5_0;
    const int iqs   =  i0 % (QK5_0 / 2);
    const int shift = (i0 % QK5_0) / (QK5_0 / 2);

    const uint16_t * p16 = (const uint16_t *) &x[ib];
    const uint16_t d_bits = __builtin_nontemporal_load(p16 + 0);
    const uint16_t qh_lo  = __builtin_nontemporal_load(p16 + 1);
    const uint16_t qh_hi  = __builtin_nontemporal_load(p16 + 2);
    const uint32_t qh     = (uint32_t) qh_lo | ((uint32_t) qh_hi << 16);

    const int iqs2 = iqs >> 1;
    const uint16_t qs_lo  = __builtin_nontemporal_load(p16 + 3 + iqs2);
    const uint16_t qs_hi  = __builtin_nontemporal_load(p16 + 4 + iqs2);
    uint32_t q            = ((uint32_t) qs_lo | ((uint32_t) qs_hi << 16)) >> (4 * shift);
    q &= 0x0F0F0F0Fu;
    q |= ((qh >> (idq + 0)) & 1u) <<  4;
    q |= ((qh >> (idq + 1)) & 1u) << 12;
    q |= ((qh >> (idq + 2)) & 1u) << 20;
    q |= ((qh >> (idq + 3)) & 1u) << 28;

    union { uint16_t u; half h; } du;
    du.u = d_bits;
    const float d = __half2float(du.h);

    dst.x = d * (float) ((int) ((q >>  0) & 0x1Fu) - 16);
    dst.y = d * (float) ((int) ((q >>  8) & 0x1Fu) - 16);
    dst.z = d * (float) ((int) ((q >> 16) & 0x1Fu) - 16);
    dst.w = d * (float) ((int) ((q >> 24) & 0x1Fu) - 16);
}

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, ggml_type TYPE_K, int NQ, bool CONST_W = false, bool INDIRECT_K = false, bool RANGE_MASK = false>
static __global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4) void lightning_indexer_kernel_qsa_rows(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        float const_w = 0.0f,
        const int32_t * __restrict__ k_idxs = nullptr,
        size_t k_row_stride = 0) {
    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2, k_idxs, k_row_stride);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * 32 + i_lane;
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    // Fast block-level skip when all K_VECS_PER_BLOCK pools are masked (-INFINITY) across all NQ queries
    if constexpr (RANGE_MASK) {
        // WS-18D analytic causal pool_mask: M points to int32_t [2, n_tokens] storing [p0, p1) per query token.
        // Zero mask bandwidth & zero shared/atomic barrier for tail block skip!
        const int32_t * m_rng = (const int32_t *) ((const char *) M + (i_stream % nem3) * nbm3);
        int32_t min_p0 = 0x7fffffff;
        int32_t max_p1 = 0;
#pragma unroll
        for (int b = 0; b < NQ; ++b) {
            const int32_t * rb = (const int32_t *) ((const char *) m_rng + b * nbm1);
            const int32_t p0 = rb[0];
            const int32_t p1 = rb[1];
            if (p0 < min_p0) min_p0 = p0;
            if (p1 > max_p1) max_p1 = p1;
        }
        if (start_kv_block + K_VECS_PER_BLOCK <= min_p0 || start_kv_block >= max_p1) {
            if (tid < K_VECS_PER_BLOCK) {
                const int i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
#pragma unroll
                    for (int b = 0; b < NQ; ++b) {
                        float * dst_base = (float *) ((char *) dst + b * nb1 + i_stream * nb3);
                        dst_base[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    } else {
        __shared__ int s_any_live;
        if (tid == 0) {
            s_any_live = 0;
        }
        __syncthreads();
        if (tid < K_VECS_PER_BLOCK) {
            const int i_kv = start_kv_block + tid;
            if (i_kv < n_kv) {
                bool live = false;
#pragma unroll
                for (int b = 0; b < NQ; ++b) {
                    const half * m_base = (const half *) ((const char *) M + b * nbm1 + (i_stream % nem3) * nbm3);
                    if (__half2float(m_base[i_kv]) > -INFINITY) {
                        live = true;
                    }
                }
                if (live) {
                    atomicOr(&s_any_live, 1);
                }
            }
        }
        __syncthreads();
        if (s_any_live == 0) {
            if (tid < K_VECS_PER_BLOCK) {
                const int i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
#pragma unroll
                    for (int b = 0; b < NQ; ++b) {
                        float * dst_base = (float *) ((char *) dst + b * nb1 + i_stream * nb3);
                        dst_base[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    }

    // Load NQ queries (4 heads each) into registers; only allocate w_reg when !CONST_W (saves 16 VGPRs for NQ=4)
    float4 q_reg[NQ][4];
    float  w_reg[CONST_W ? 1 : NQ][CONST_W ? 1 : 4];
#pragma unroll
    for (int b = 0; b < NQ; ++b) {
        const char * qb = (const char *) Q + b * nbq2 + i_stream * nbq3;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            q_reg[b][h] = *(const float4 *) (qb + h * nbq1 + i_lane * sizeof(float4));
        }
        if constexpr (!CONST_W) {
            const float * wb = W ? (const float *) ((const char *) W + b * nbw1 + i_stream * nbw3) : nullptr;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                w_reg[b][h] = wb ? wb[h] : const_w;
            }
        }
    }

    __shared__ float dst_shared[NQ][K_VECS_PER_BLOCK];

    // Stream K one vector at a time (k outer, b inner): keeps live VGPRs <= 96 (16 waves/SIMD32, 0 B spill)
    // while still loading & dequantizing each K row only once across all NQ queries.
#pragma unroll 1
    for (int k = 0; k < K_VECS_PER_WARP; ++k) {
        const int i_kv = start_kv + k;
        float4 k_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i_kv < n_kv) {
            const char * k_row_ptr;
            if constexpr (INDIRECT_K) {
                const int64_t row = (int64_t) k_idxs[i_kv];
                k_row_ptr = K + row * k_row_stride;
            } else {
                k_row_ptr = K + (size_t) i_kv * nbk2 + (size_t) i_stream * nbk3;
            }

            if constexpr (TYPE_K == GGML_TYPE_F32) {
                const float * kf = (const float *) k_row_ptr + i_lane * 4;
                k_vec.x = __builtin_nontemporal_load(kf + 0);
                k_vec.y = __builtin_nontemporal_load(kf + 1);
                k_vec.z = __builtin_nontemporal_load(kf + 2);
                k_vec.w = __builtin_nontemporal_load(kf + 3);
            } else if constexpr (TYPE_K == GGML_TYPE_Q5_0) {
                dequantize_q5_0_nt_f4(k_row_ptr, k_vec, i_lane * 4);
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_row_ptr, &k_vec, i_lane * 4);
            }
        }

#pragma unroll
        for (int b = 0; b < NQ; ++b) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            ggml_cuda_mad(s0, q_reg[b][0].x, k_vec.x); ggml_cuda_mad(s0, q_reg[b][0].y, k_vec.y);
            ggml_cuda_mad(s0, q_reg[b][0].z, k_vec.z); ggml_cuda_mad(s0, q_reg[b][0].w, k_vec.w);
            ggml_cuda_mad(s1, q_reg[b][1].x, k_vec.x); ggml_cuda_mad(s1, q_reg[b][1].y, k_vec.y);
            ggml_cuda_mad(s1, q_reg[b][1].z, k_vec.z); ggml_cuda_mad(s1, q_reg[b][1].w, k_vec.w);
            ggml_cuda_mad(s2, q_reg[b][2].x, k_vec.x); ggml_cuda_mad(s2, q_reg[b][2].y, k_vec.y);
            ggml_cuda_mad(s2, q_reg[b][2].z, k_vec.z); ggml_cuda_mad(s2, q_reg[b][2].w, k_vec.w);
            ggml_cuda_mad(s3, q_reg[b][3].x, k_vec.x); ggml_cuda_mad(s3, q_reg[b][3].y, k_vec.y);
            ggml_cuda_mad(s3, q_reg[b][3].z, k_vec.z); ggml_cuda_mad(s3, q_reg[b][3].w, k_vec.w);

            // Scatter-reduce 4 heads across Wave32 in 6 shuffles (xor 16, 8, 4, 2, 1) — identical order for 0-ULP parity
            const bool b16 = (i_lane & 16) != 0;
            const float x01 = __shfl_xor(b16 ? s0 : s1, 16);
            const float x23 = __shfl_xor(b16 ? s2 : s3, 16);
            const float s01 = (b16 ? s1 : s0) + x01;
            const float s23 = (b16 ? s3 : s2) + x23;
            const bool b8 = (i_lane & 8) != 0;
            const float x_all = __shfl_xor(b8 ? s01 : s23, 8);
            float sa = (b8 ? s23 : s01) + x_all;
            sa += __shfl_xor(sa, 4);
            sa += __shfl_xor(sa, 2);
            sa += __shfl_xor(sa, 1);

            const float h1 = __shfl(sa, 16);
            const float h2 = __shfl(sa, 8);
            const float h3 = __shfl(sa, 24);
            if (i_lane == 0) {
                float sc = 0.0f;
                if constexpr (CONST_W) {
                    sc += (sa > 0.0f ? sa : 0.0f) * const_w;
                    sc += (h1 > 0.0f ? h1 : 0.0f) * const_w;
                    sc += (h2 > 0.0f ? h2 : 0.0f) * const_w;
                    sc += (h3 > 0.0f ? h3 : 0.0f) * const_w;
                } else {
                    sc += (sa > 0.0f ? sa : 0.0f) * w_reg[b][0];
                    sc += (h1 > 0.0f ? h1 : 0.0f) * w_reg[b][1];
                    sc += (h2 > 0.0f ? h2 : 0.0f) * w_reg[b][2];
                    sc += (h3 > 0.0f ? h3 : 0.0f) * w_reg[b][3];
                }
                dst_shared[b][i_warp * K_VECS_PER_WARP + k] = sc;
            }
        }
    }
    __syncthreads();

    if (tid < K_VECS_PER_BLOCK) {
        const int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
#pragma unroll
            for (int b = 0; b < NQ; ++b) {
                float * dst_base = (float *) ((char *) dst + b * nb1 + i_stream * nb3);
                if constexpr (RANGE_MASK) {
                    const int32_t * rb = (const int32_t *) ((const char *) M + b * nbm1 + (i_stream % nem3) * nbm3);
                    dst_base[i_kv] = (i_kv >= rb[0] && i_kv < rb[1]) ? dst_shared[b][tid] : -INFINITY;
                } else {
                    const half * m_base = (const half *) ((const char *) M + b * nbm1 + (i_stream % nem3) * nbm3);
                    dst_base[i_kv] = dst_shared[b][tid] + __half2float(m_base[i_kv]);
                }
            }
        }
    }
}
#endif

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int DIM_PASSES        = (N_EMBD >= 128 && N_EMBD % 64 == 0) ? 2 : 1;
    constexpr int N_EMBD_PASS       = N_EMBD / DIM_PASSES;
    constexpr int N_EMBD_PASS_H2    = N_EMBD_PASS / 2;
    constexpr int N_EMBD_PASS_V4    = N_EMBD_PASS / 4;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // Tile N_EMBD across DIM_PASSES so K_VECS_PER_BLOCK=64 fits in <25 KiB LDS with FP32 keys (#61)
    using k_shared_t = std::conditional_t<TYPE_K == GGML_TYPE_F16, half2, float2>;
    __shared__ k_shared_t k_shared[K_VECS_PER_BLOCK][N_EMBD_PASS_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_PASS_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // stage the weights of every head once, tokens past n_batch are zero
    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int d_pass = 0; d_pass < DIM_PASSES; ++d_pass) {
        if (d_pass > 0) {
            __syncthreads();
        }

        // stage the key sub-tile four elements at a time, rows past n_kv are zero
#pragma unroll
        for (int i = tid; i < K_VECS_PER_BLOCK * N_EMBD_PASS_V4; i += THREADS_PER_BLOCK) {
            const int r    = i / N_EMBD_PASS_V4;
            const int c4   = i % N_EMBD_PASS_V4;
            const int c4_g = d_pass * N_EMBD_PASS_V4 + c4;

            k_shared_t lo{};
            k_shared_t hi{};
            if (start_kv + r < n_kv) {
                const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
                if constexpr (TYPE_K == GGML_TYPE_F16) {
                    lo = ((const half2 *) k_row)[2*c4_g + 0];
                    hi = ((const half2 *) k_row)[2*c4_g + 1];
                } else {
                    float4 v;
                    if constexpr (TYPE_K == GGML_TYPE_F32) {
                        v = ((const float4 *) k_row)[c4_g];
                    } else {
                        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                        dequantize_k(k_row, &v, c4_g * 4);
                    }
                    lo = make_float2(v.x, v.y);
                    hi = make_float2(v.z, v.w);
                }
            }

            k_shared[r][2*c4 + 0] = lo;
            k_shared[r][2*c4 + 1] = hi;
        }

#pragma unroll
        for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
            // the previous pass is fully consumed before its queries are replaced
            if (h0 > 0) {
                __syncthreads();
            }

            // stage the queries of the heads of this pass, tokens past n_batch are zero
#pragma unroll
            for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * N_EMBD_PASS_V4; i += THREADS_PER_BLOCK) {
                const int h    = i / (TOKENS_PER_BLOCK * N_EMBD_PASS_V4);
                const int r    = i / N_EMBD_PASS_V4 % TOKENS_PER_BLOCK;
                const int c4   = i % N_EMBD_PASS_V4;
                const int c4_g = d_pass * N_EMBD_PASS_V4 + c4;

                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (start_batch + r < n_batch) {
                    v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4_g*sizeof(float4));
                }

                q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
                q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
            }

            __syncthreads();

            // float products of the widened keys for the heads of this pass
#pragma unroll 8
            for (int c = 0; c < N_EMBD_PASS_H2; ++c) {
                float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    if constexpr (TYPE_K == GGML_TYPE_F16) {
                        k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
                    } else {
                        k_val[j] = k_shared[kl + j*KEY_LANES][c];
                    }
                }
#pragma unroll
                for (int h = 0; h < HEADS_PER_PASS; ++h) {
                    const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                        qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                    }
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    const bool is_range_mask_in = (m->type == GGML_TYPE_I32 && m->ne[0] == 2);
    GGML_ASSERT(m->type == GGML_TYPE_F16 || is_range_mask_in);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        GGML_ASSERT(m->type == GGML_TYPE_F16);
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        GGML_ASSERT(m->type == GGML_TYPE_F16);
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        GGML_ASSERT(m->type == GGML_TYPE_F16);
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS &&
               !(m->type == GGML_TYPE_I32 && m->ne[0] == 2)) {
        GGML_ASSERT(m->type == GGML_TYPE_F16);
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
#ifdef GGML_USE_HIP
        static const bool use_qsa_rows = []() {
            const char * env = std::getenv("GGML_RDNA3_QSA_ROWS");
            return !env || env[0] != '0';
        }();
        const bool is_range_mask = (m->type == GGML_TYPE_I32 && m->ne[0] == 2);
        if ((use_qsa_rows || is_range_mask) && GGML_CUDA_CC_IS_RDNA3_0(cc) && n_batch >= 1 && n_batch <= 8) {
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;
            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK;
            dim3 grid(num_kv_blocks, 1, n_stream);
            for (int64_t b0 = 0; b0 < n_batch; b0 += 4) {
                const int chunk = (int) std::min<int64_t>(4, n_batch - b0);
                const float * q_ptr   = (const float *) ((const char *) q->data   + b0 * nbq2);
                const float * w_ptr   = (const float *) ((const char *) w->data   + b0 * nbw1);
                const half  * m_ptr   = (const half  *) ((const char *) m->data   + b0 * nbm1);
                float       * dst_ptr = (float       *) ((char       *) dst->data + b0 * nb1);
                auto launch_nq = [&](auto nq_tag, auto rm_tag) {
                    constexpr int  NQ = decltype(nq_tag)::value;
                    constexpr bool RM = decltype(rm_tag)::value;
                    switch (k->type) {
                        case GGML_TYPE_F16:  lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_F16,  NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_Q4_0: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q4_0, NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_Q4_1: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q4_1, NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_Q5_0: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q5_0, NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_Q5_1: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q5_1, NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_Q8_0: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q8_0, NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_BF16: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_BF16, NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        case GGML_TYPE_F32:  lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_F32,  NQ, false, false, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, (const char *)k->data, w_ptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3); break;
                        default: GGML_ABORT("fatal error");
                    }
                };
                auto dispatch_rm = [&](auto rm_tag) {
                    if      (chunk == 1) launch_nq(std::integral_constant<int, 1>{}, rm_tag);
                    else if (chunk == 2) launch_nq(std::integral_constant<int, 2>{}, rm_tag);
                    else if (chunk == 3) launch_nq(std::integral_constant<int, 3>{}, rm_tag);
                    else                 launch_nq(std::integral_constant<int, 4>{}, rm_tag);
                };
                if (is_range_mask) dispatch_rm(std::true_type{});
                else               dispatch_rm(std::false_type{});
            }
            return;
        }
#endif
        // a batch smaller than a token tile, use vector kernel
        GGML_ASSERT(m->type == GGML_TYPE_F16);
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
#ifndef GGML_USE_HIP
    GGML_UNUSED(device);
#endif

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

#ifdef GGML_USE_HIP
    const bool is_range_mask = (m->type == GGML_TYPE_I32 && m->ne[0] == 2);
    if (m->type != GGML_TYPE_F16 &&
        !(is_range_mask && neq1 == 4 && neq2 >= 1 && neq2 <= 8 &&
          GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[device].cc))) {
        return false;
    }
#else
    if (m->type != GGML_TYPE_F16) {
        return false;
    }
#endif

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

#ifdef GGML_USE_HIP
template <bool INDIRECT_K>
static bool ggml_cuda_lightning_indexer_const_w_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_tensor * k_src,
        const ggml_tensor * k_idxs,
        float const_w) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool is_range_mask = (m->type == GGML_TYPE_I32 && m->ne[0] == 2);
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc) || q->ne[0] != 128 || q->ne[1] != 4 ||
        q->ne[2] < 1 || q->ne[2] > 8 || q->type != GGML_TYPE_F32 ||
        (m->type != GGML_TYPE_F16 && !is_range_mask)) {
        return false;
    }
    if constexpr (INDIRECT_K) {
        if (!k_src || !k_idxs || k_src->ne[0] != 128 || k_src->ne[2] != 1 || k_src->ne[3] != 1 ||
            k_idxs->type != GGML_TYPE_I32 || k_idxs->ne[0] != k->ne[2] ||
            k_idxs->ne[1] != 1 || k_idxs->ne[2] != 1 || k_idxs->ne[3] != 1 ||
            !ggml_is_contiguous(k_idxs) || q->ne[3] != 1) {
            return false;
        }
    }
    GGML_TENSOR_LOCALS(int64_t, neq, q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k, nb)
    GGML_TENSOR_LOCALS(size_t,  nbw, w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)
    GGML_UNUSED_VARS(neq0, neq1, nek0, nek1, nek3, nem0, nem1, nem2, nbq0, nbk0, nbw0, nbm0, nb0);

    const ggml_type k_type    = INDIRECT_K ? k_src->type : k->type;
    const char    * k_data    = (const char *) (INDIRECT_K ? k_src->data : k->data);
    const int32_t * k_idx_ptr = INDIRECT_K ? (const int32_t *) k_idxs->data : nullptr;
    const size_t    k_rstride = INDIRECT_K ? k_src->nb[1] : 0;

    const int64_t n_stream = neq3;
    const int64_t n_batch  = neq2;
    const int64_t n_kv     = nek2;
    constexpr int K_VECS_PER_WARP  = 8;
    constexpr int WARPS_PER_BLOCK  = 8;
    constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;
    dim3 block(32, WARPS_PER_BLOCK);
    int num_kv_blocks = (int) ((n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK);
    dim3 grid(num_kv_blocks, 1, (uint32_t) n_stream);
    static const int rdna3_wide_b6 = []() {
        const char * s = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
        return s ? std::atoi(s) : 1;
    }();
    const int64_t max_chunk = (rdna3_wide_b6 > 0 && k_type == GGML_TYPE_Q5_0 && (n_batch == 5 || n_batch == 6)) ? n_batch : 4;
    for (int64_t b0 = 0; b0 < n_batch; b0 += max_chunk) {
        const int chunk = (int) std::min<int64_t>(max_chunk, n_batch - b0);
        const float * q_ptr   = (const float *) ((const char *) q->data   + b0 * nbq2);
        const half  * m_ptr   = (const half  *) ((const char *) m->data   + b0 * nbm1);
        float       * dst_ptr = (float       *) ((char       *) dst->data + b0 * nb1);
        auto launch_nq = [&](auto nq_tag, auto rm_tag) -> bool {
            constexpr int  NQ = decltype(nq_tag)::value;
            constexpr bool RM = decltype(rm_tag)::value;
            switch (k_type) {
                case GGML_TYPE_F16:  lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_F16,  NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_Q4_0: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q4_0, NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_Q4_1: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q4_1, NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_Q5_0: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q5_0, NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_Q5_1: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q5_1, NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_Q8_0: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q8_0, NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_BF16: lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_BF16, NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                case GGML_TYPE_F32:  lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_F32,  NQ, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride); return true;
                default: return false;
            }
        };
        auto dispatch_rm = [&](auto rm_tag) -> bool {
            if (chunk == 5 && k_type == GGML_TYPE_Q5_0) {
                constexpr bool RM = decltype(rm_tag)::value;
                lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q5_0, 5, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride);
                return true;
            }
            if (chunk == 6 && k_type == GGML_TYPE_Q5_0) {
                constexpr bool RM = decltype(rm_tag)::value;
                lightning_indexer_kernel_qsa_rows<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, GGML_TYPE_Q5_0, 6, true, INDIRECT_K, RM><<<grid, block, 0, ctx.stream()>>>(q_ptr, k_data, nullptr, m_ptr, dst_ptr, n_stream, chunk, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, const_w, k_idx_ptr, k_rstride);
                return true;
            }
            return (chunk == 1) ? launch_nq(std::integral_constant<int, 1>{}, rm_tag)
                 : (chunk == 2) ? launch_nq(std::integral_constant<int, 2>{}, rm_tag)
                 : (chunk == 3) ? launch_nq(std::integral_constant<int, 3>{}, rm_tag)
                                : launch_nq(std::integral_constant<int, 4>{}, rm_tag);
        };
        bool ok = is_range_mask ? dispatch_rm(std::true_type{}) : dispatch_rm(std::false_type{});
        if (!ok) return false;
    }
    return true;
}

bool ggml_cuda_lightning_indexer_const_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float const_w) {
    return ggml_cuda_lightning_indexer_const_w_impl<false>(ctx, dst, nullptr, nullptr, const_w);
}

bool ggml_cuda_lightning_indexer_const_w_indirect(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_tensor * k_src,
        const ggml_tensor * k_idxs,
        float const_w) {
    return ggml_cuda_lightning_indexer_const_w_impl<true>(ctx, dst, k_src, k_idxs, const_w);
}
#endif
