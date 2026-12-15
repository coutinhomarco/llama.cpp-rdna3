#pragma once

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "rdna3-kacq.cuh"
#include "fattn-common.cuh"

#ifdef GGML_USE_HIP

// WS-18A: RDNA3 Indirect-kv_rows GQA=8 Q5_0/Q4_0 Sparse Flash Attention (D=256)
// - grid  = (split_k, H_kv, B)
// - block = (32, 8) = 256 threads = 8 Wave32s (1 wave per Q-head hq = h_kv*8 + wy)
// - Lane lx = [0..31] owns 8 elements of D=256 matching Q5_0/Q4_0 block layout:
//     ib  = lx >> 2  (0..7: 8 blocks of 32 elements)
//     sub = lx & 3   (0..3: 4 bytes of qs[16], giving 4 low-half + 4 high-half elements)
//     d_lo = ib*32 + sub*4      (+0..3)
//     d_hi = ib*32 + 16 + sub*4 (+0..3)
// - All 8 waves cooperatively load & dequantize T=8 indirect KV rows into bank-conflict-free
//   LDS s_k[8][8][32] + s_v[8][8][32] (16 KB total -> 8 blocks/WGP = full 16-wave occupancy).
// - Zero Q8_1 quantization error (exact FP32 Q * dequant(K_Q5_0) and P * dequant(V_Q4_0)),
//   target <= 64 VGPR, 0 B spill.

static __global__ __launch_bounds__(256, 8) void rdna3_flash_attn_qsa_gqa8_q5_0_q4_0(
        const float   * __restrict__ Q,
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const int32_t * __restrict__ kv_rows,  // [B, MAX_ACTIVE]
        const int32_t * __restrict__ kv_count, // [B]
        float         * __restrict__ vkq_parts, // [B, H_q, split_k, 256] (or dst if split_k == 1)
        float2        * __restrict__ vkq_meta,  // [B, H_q, split_k] (unused if split_k == 1)
        const float   scale,
        const int32_t H_q,
        const int32_t split_k,
        const int64_t s01, // Q stride dim1 (floats)
        const int64_t s02, // Q stride dim2 (floats)
        const int64_t s11, // K stride dim1 (bytes)
        const int64_t s12, // K stride dim2 (bytes)
        const int64_t s21, // V stride dim1 (bytes)
        const int64_t s22) // V stride dim2 (bytes)
{
    GGML_RDNA3_KACQ();
    constexpr int MAX_ACTIVE = ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_ACTIVE;

    const int lx   = threadIdx.x; // 0..31
    const int wy   = threadIdx.y; // 0..7 (Q-head within GQA=8 group)
    const int sk   = blockIdx.x;  // 0..split_k-1
    const int h_kv = blockIdx.y;  // 0..H_kv-1
    const int b    = blockIdx.z;  // 0..B-1
    const int hq   = h_kv * 8 + wy;

    const int ib   = lx >> 2; // 0..7
    const int sub  = lx & 3;  // 0..3
    const int d_lo = ib * 32 + sub * 4;
    const int d_hi = d_lo + 16;

    // Load Q[b, hq, d_lo..d_lo+3] and [d_hi..d_hi+3] into 8 FP32 registers, pre-scaled
    const float * Q_row = Q + (int64_t) b * s01 + (int64_t) hq * s02;
    const float4 q4_lo  = *reinterpret_cast<const float4 *>(Q_row + d_lo);
    const float4 q4_hi  = *reinterpret_cast<const float4 *>(Q_row + d_hi);
    const float q0 = q4_lo.x * scale;
    const float q1 = q4_lo.y * scale;
    const float q2 = q4_lo.z * scale;
    const float q3 = q4_lo.w * scale;
    const float q4 = q4_hi.x * scale;
    const float q5 = q4_hi.y * scale;
    const float q6 = q4_hi.z * scale;
    const float q7 = q4_hi.w * scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m     = -FLT_MAX / 2.0f;
    float l_sum = 0.0f;

    const int32_t * kv_rows_b = kv_rows + (size_t) b * MAX_ACTIVE;
    const int n_active = kv_count[b];
    const int per_sk   = (n_active + split_k - 1) / split_k;
    const int idx_beg  = sk * per_sk;
    const int idx_end  = min(n_active, idx_beg + per_sk);

    const char * K_head = K + (int64_t) h_kv * s12;
    const char * V_head = V + (int64_t) h_kv * s22;

    __shared__ float s_k[8][8][32]; // 8 KB, zero bank conflicts on lx
    __shared__ float s_v[8][8][32]; // 8 KB, zero bank conflicts on lx

    const int sh_lo = sub * 4;
    const int sh_hi = 16 + sub * 4;

    for (int k0 = idx_beg; k0 < idx_end; k0 += 8) {
        const int n_tile = min(8, idx_end - k0);

        if (wy < n_tile) {
            const int32_t row = kv_rows_b[k0 + wy];

            // Dequantize K (Q5_0, 22B per 32 elems, 2-byte aligned)
            const block_q5_0 * kb  = reinterpret_cast<const block_q5_0 *>(K_head + (int64_t) row * s11) + ib;
            const uint16_t   * k16 = reinterpret_cast<const uint16_t *>(kb);
            const float dk         = __half2float(__ushort_as_half(k16[0]));
            const uint32_t qh      = (uint32_t) k16[1] | ((uint32_t) k16[2] << 16);
            const uint32_t kqs     = (uint32_t) k16[3 + sub * 2] | ((uint32_t) k16[4 + sub * 2] << 16);

            // Dequantize V (Q4_0, 18B per 32 elems, 2-byte aligned)
            const block_q4_0 * vb  = reinterpret_cast<const block_q4_0 *>(V_head + (int64_t) row * s21) + ib;
            const uint16_t   * v16 = reinterpret_cast<const uint16_t *>(vb);
            const float dv         = __half2float(__ushort_as_half(v16[0]));
            const uint32_t vqs     = (uint32_t) v16[1 + sub * 2] | ((uint32_t) v16[2 + sub * 2] << 16);

            const int k0i = (int)(((kqs >>  0) & 0xFu) | (((qh >> (sh_lo + 0)) & 1u) << 4)) - 16;
            const int k1i = (int)(((kqs >>  8) & 0xFu) | (((qh >> (sh_lo + 1)) & 1u) << 4)) - 16;
            const int k2i = (int)(((kqs >> 16) & 0xFu) | (((qh >> (sh_lo + 2)) & 1u) << 4)) - 16;
            const int k3i = (int)(((kqs >> 24) & 0xFu) | (((qh >> (sh_lo + 3)) & 1u) << 4)) - 16;
            const int k4i = (int)(((kqs >>  4) & 0xFu) | (((qh >> (sh_hi + 0)) & 1u) << 4)) - 16;
            const int k5i = (int)(((kqs >> 12) & 0xFu) | (((qh >> (sh_hi + 1)) & 1u) << 4)) - 16;
            const int k6i = (int)(((kqs >> 20) & 0xFu) | (((qh >> (sh_hi + 2)) & 1u) << 4)) - 16;
            const int k7i = (int)(((kqs >> 28) & 0xFu) | (((qh >> (sh_hi + 3)) & 1u) << 4)) - 16;

            s_k[wy][0][lx] = (float) k0i * dk;
            s_k[wy][1][lx] = (float) k1i * dk;
            s_k[wy][2][lx] = (float) k2i * dk;
            s_k[wy][3][lx] = (float) k3i * dk;
            s_k[wy][4][lx] = (float) k4i * dk;
            s_k[wy][5][lx] = (float) k5i * dk;
            s_k[wy][6][lx] = (float) k6i * dk;
            s_k[wy][7][lx] = (float) k7i * dk;

            s_v[wy][0][lx] = (float)((int)((vqs >>  0) & 0xFu) - 8) * dv;
            s_v[wy][1][lx] = (float)((int)((vqs >>  8) & 0xFu) - 8) * dv;
            s_v[wy][2][lx] = (float)((int)((vqs >> 16) & 0xFu) - 8) * dv;
            s_v[wy][3][lx] = (float)((int)((vqs >> 24) & 0xFu) - 8) * dv;
            s_v[wy][4][lx] = (float)((int)((vqs >>  4) & 0xFu) - 8) * dv;
            s_v[wy][5][lx] = (float)((int)((vqs >> 12) & 0xFu) - 8) * dv;
            s_v[wy][6][lx] = (float)((int)((vqs >> 20) & 0xFu) - 8) * dv;
            s_v[wy][7][lx] = (float)((int)((vqs >> 28) & 0xFu) - 8) * dv;
        }
        __syncthreads();

        if (n_tile == 8) {
            float sc[8];
            float m_tile = m;
#pragma unroll 2
            for (int t = 0; t < 8; ++t) {
                float acc = q0 * s_k[t][0][lx];
                acc = fmaf(q1, s_k[t][1][lx], acc);
                acc = fmaf(q2, s_k[t][2][lx], acc);
                acc = fmaf(q3, s_k[t][3][lx], acc);
                acc = fmaf(q4, s_k[t][4][lx], acc);
                acc = fmaf(q5, s_k[t][5][lx], acc);
                acc = fmaf(q6, s_k[t][6][lx], acc);
                acc = fmaf(q7, s_k[t][7][lx], acc);
                acc = warp_reduce_sum<32>(acc);
                sc[t] = acc;
                m_tile = fmaxf(m_tile, acc);
            }
            const float alpha = expf(m - m_tile);
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            l_sum *= alpha;
            m = m_tile;

#pragma unroll 2
            for (int t = 0; t < 8; ++t) {
                const float w = expf(sc[t] - m);
                l_sum += w;
                o0 = fmaf(w, s_v[t][0][lx], o0);
                o1 = fmaf(w, s_v[t][1][lx], o1);
                o2 = fmaf(w, s_v[t][2][lx], o2);
                o3 = fmaf(w, s_v[t][3][lx], o3);
                o4 = fmaf(w, s_v[t][4][lx], o4);
                o5 = fmaf(w, s_v[t][5][lx], o5);
                o6 = fmaf(w, s_v[t][6][lx], o6);
                o7 = fmaf(w, s_v[t][7][lx], o7);
            }
        } else {
            float sc[8];
            float m_tile = m;
            for (int t = 0; t < n_tile; ++t) {
                float acc = q0 * s_k[t][0][lx];
                acc = fmaf(q1, s_k[t][1][lx], acc);
                acc = fmaf(q2, s_k[t][2][lx], acc);
                acc = fmaf(q3, s_k[t][3][lx], acc);
                acc = fmaf(q4, s_k[t][4][lx], acc);
                acc = fmaf(q5, s_k[t][5][lx], acc);
                acc = fmaf(q6, s_k[t][6][lx], acc);
                acc = fmaf(q7, s_k[t][7][lx], acc);
                acc = warp_reduce_sum<32>(acc);
                sc[t] = acc;
                m_tile = fmaxf(m_tile, acc);
            }
            const float alpha = expf(m - m_tile);
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            l_sum *= alpha;
            m = m_tile;

            for (int t = 0; t < n_tile; ++t) {
                const float w = expf(sc[t] - m);
                l_sum += w;
                o0 = fmaf(w, s_v[t][0][lx], o0);
                o1 = fmaf(w, s_v[t][1][lx], o1);
                o2 = fmaf(w, s_v[t][2][lx], o2);
                o3 = fmaf(w, s_v[t][3][lx], o3);
                o4 = fmaf(w, s_v[t][4][lx], o4);
                o5 = fmaf(w, s_v[t][5][lx], o5);
                o6 = fmaf(w, s_v[t][6][lx], o6);
                o7 = fmaf(w, s_v[t][7][lx], o7);
            }
        }
        __syncthreads();
    }

    if (split_k == 1) {
        o0 = fattn_normalize(o0, l_sum);
        o1 = fattn_normalize(o1, l_sum);
        o2 = fattn_normalize(o2, l_sum);
        o3 = fattn_normalize(o3, l_sum);
        o4 = fattn_normalize(o4, l_sum);
        o5 = fattn_normalize(o5, l_sum);
        o6 = fattn_normalize(o6, l_sum);
        o7 = fattn_normalize(o7, l_sum);
        float * dst_row = vkq_parts + (int64_t)(b * H_q + hq) * 256;
        *reinterpret_cast<float4 *>(dst_row + d_lo) = make_float4(o0, o1, o2, o3);
        *reinterpret_cast<float4 *>(dst_row + d_hi) = make_float4(o4, o5, o6, o7);
    } else {
        const int64_t slice_idx = (int64_t)(b * H_q + hq) * split_k + sk;
        float * out_row = vkq_parts + slice_idx * 256;
        *reinterpret_cast<float4 *>(out_row + d_lo) = make_float4(o0, o1, o2, o3);
        *reinterpret_cast<float4 *>(out_row + d_hi) = make_float4(o4, o5, o6, o7);
        if (lx == 0) {
            vkq_meta[slice_idx] = make_float2(m, l_sum);
        }
    }
}

static __global__ __launch_bounds__(256, 4) void rdna3_qsa_combine_256(
        const float  * __restrict__ vkq_parts,
        const float2 * __restrict__ vkq_meta,
        float        * __restrict__ dst,
        const int32_t split_k) {
    GGML_RDNA3_KACQ();
    const int col  = blockIdx.x; // b
    const int head = blockIdx.y; // hq
    const int H_q  = gridDim.y;
    const int tid  = threadIdx.x; // 0..255

    const int64_t j = (int64_t) col * H_q + head;
    const float  * parts = vkq_parts + j * split_k * 256;
    const float2 * meta  = vkq_meta  + j * split_k;
    float        * out   = dst       + j * 256;

    __shared__ float2 s_meta[32];
    if (tid < split_k) {
        s_meta[tid] = meta[tid];
    }
    __syncthreads();

    float kqmax = s_meta[0].x;
    for (int l = 1; l < split_k; ++l) {
        kqmax = fmaxf(kqmax, s_meta[l].x);
    }

    float num = 0.0f;
    float den = 0.0f;
    for (int l = 0; l < split_k; ++l) {
        const float w = expf(s_meta[l].x - kqmax);
        num = fmaf(w, parts[l * 256 + tid], num);
        den = fmaf(w, s_meta[l].y, den);
    }
    out[tid] = fattn_normalize(num, den);
}

#endif // GGML_USE_HIP
