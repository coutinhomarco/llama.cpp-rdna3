#if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
#include <memory>
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "mmb.cuh"
#include "unary.cuh"
#include <unordered_map>
#include <map>
#include <utility>
#include "mmid.cuh"
#include "mmvf.cuh"
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unordered_set>

namespace {

typedef float v8f  __attribute__((ext_vector_type(8)));

// Fragment-layout shim.  Both gens compute a 16x16x16 tile with fp32 accumulation; only the lane
// bookkeeping differs (gated_delta_net_chunked_bf16.cu vs ..._gfx11.cu):
//   gfx11: 16 halfs/lane (the whole K row), accumulator m = 2*e + hi
//   gfx12:  8 halfs/lane ("two runs of four": k = 4*hi + {0..3} and 4*hi + 8 + {0..3}), m = 8*hi + e
#if defined(RDNA4)
typedef short    mmb_frag_t      __attribute__((ext_vector_type(8)));
typedef __bf16   mmb_bf16_frag_t __attribute__((ext_vector_type(8)));
typedef _Float16 mmb_f16_frag_t  __attribute__((ext_vector_type(8)));
#define MMB_ACC_M(e, hi) (8*(hi) + (e))
// K-contiguous fragment from a 16-wide LDS row: this lane's two runs of four.
__device__ __forceinline__ mmb_frag_t mmb_ld_frag(const uint16_t * p, const int hi) {
    const uint16_t * q = p + 4 * hi;
    return __builtin_bit_cast(mmb_frag_t, (uint2[2]){*reinterpret_cast<const uint2 *>(q), *reinterpret_cast<const uint2 *>(q + 8)});
}
#else
typedef short mmb_frag_t      __attribute__((ext_vector_type(16)));
typedef short mmb_bf16_frag_t __attribute__((ext_vector_type(16)));
typedef short mmb_f16_frag_t  __attribute__((ext_vector_type(16)));
#define MMB_ACC_M(e, hi) (2*(e) + (hi))
// gfx11 keeps the whole 16-half row in one lane.  A macro (not a function) so the preprocessed
// source at every call site is the original expression -- the gfx11 asm stays bit-identical.
#define mmb_ld_frag(p, hi) (__builtin_bit_cast(mmb_frag_t, (uint4[2]){*reinterpret_cast<const uint4 *>(p), *reinterpret_cast<const uint4 *>((p) + 8)}))
#endif
constexpr int MMB_BK = 64, MMB_NT = 256, MMB_LDS_STRIDE = MMB_BK + 8;

__device__ __forceinline__ uint16_t mmb_f2bf(float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
// RNE float->bf16.  `v_cvt_pk_bf16_f32` does not exist on gfx11, and `__bf16` lowers to a
// truncating convert (10/4096 values differ from RNE), so the rounding is done in integer and the
// pair is assembled with `v_perm_b32` (bytes 2,3 of each rounded word) -- one instruction where the
// shift/or form needed two, and no `>>16` per value.  Selector 0x03020706 = {ua.b2, ua.b3, ub.b2,
// ub.b3}: v_perm's byte 0..3 come from its second operand, 4..7 from its first.  Bit-identical
// (incl. +0/-0, `d == 0` weights) -- verified 1M random pairs, `PPL`/greedy/width gates.
// The shift/or form.  Kept for the IQ3 dequants: they are LUT-latency bound and the v_perm form,
// which needs all eight rounded words before it can start, is measurably slower there
// (IQ3_S GLU 1318 -> 1355 ms without DBUF, 1225 -> 1258 with).  Every other dequant prefers perm.
__device__ __forceinline__ uint32_t mmb_pack2_so(float a, float b) { return (uint32_t)mmb_f2bf(a) | ((uint32_t)mmb_f2bf(b) << 16); }

__device__ __forceinline__ uint32_t mmb_pack2(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ua, ub, 0x03020706u);
}
__constant__ int8_t mmb_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ float mmb_h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

// Portable WMMA dispatch: gfx12 renamed the builtins and uses the 8-half fragment above; gfx11 keeps
// the first-gen builtin and its 16-half fragment.  The kernels are runtime-gated to RDNA3_5/RDNA4
// (mmb_enabled), so only the matching arm is ever launched.
__device__ __forceinline__ v8f mmb_wmma_bf16(mmb_frag_t a, mmb_frag_t b, v8f c) {
#if defined(RDNA4)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(mmb_bf16_frag_t, a), __builtin_bit_cast(mmb_bf16_frag_t, b), c);
#elif defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    return c; // RDNA1/RDNA2: no WMMA; mmb_enabled() is false so this is never executed
#endif
}
__device__ __forceinline__ v8f mmb_wmma_f16(mmb_frag_t a, mmb_frag_t b, v8f c) {
#if defined(RDNA4)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(mmb_f16_frag_t, a), __builtin_bit_cast(mmb_f16_frag_t, b), c);
#elif defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c; // RDNA1/RDNA2: no WMMA; mmb_enabled() is false so this is never executed
#endif
}

__global__ void mmb_cvt_f32_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, const size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const float4 a = *(const float4 *)(x + i), b = *(const float4 *)(x + i + 4);
        uint4 o; o.x = mmb_pack2(a.x, a.y); o.y = mmb_pack2(a.z, a.w); o.z = mmb_pack2(b.x, b.y); o.w = mmb_pack2(b.z, b.w);
        *(uint4 *)(y + i) = o;
    } else {
        for (; i < n; ++i) y[i] = mmb_f2bf(x[i]);
    }
}

// dequantize one weight row's 64-value quarter of an IQ4_XS super-block (136 B: half d, uint16
// scales_h, uint8 scales_l[4], qs[128]).  Same nibble LUT as IQ4_NL; the 6-bit sub-block scale is
// split scale = (scales_l[q4] nibble) | (scales_h bits 4*q4 .. +1) << 4, then value = d*(scale-32)*kv.
__device__ __forceinline__ void mmb_dq_row_iq4xs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float dh = mmb_h2f(*(const uint16_t *) base);
    const uint32_t sh = *(const uint16_t *)(base + 2);
    const uint32_t sl = *(const uint8_t  *)(base + 4 + q4);
    const uint32_t * qA = (const uint32_t *)(base + 8 + 32 * q4);
    const uint32_t * qB = (const uint32_t *)(base + 8 + 32 * q4 + 16);
    const int sA = (int)((sl & 0xf) | (((sh >> (4 * q4))     & 3) << 4));
    const int sB = (int)((sl >> 4)  | (((sh >> (4 * q4 + 2)) & 3) << 4));
    const float dA = dh * (float)(sA - 32), dB = dh * (float)(sB - 32);
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? dB : dA; const float md = -128.0f * d; const uint32_t * q = blk ? qB : qA; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t nib[2] = { v & 0x0F0F0F0Fu, (v >> 4) & 0x0F0F0F0Fu };
            float x[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t n = nib[h];
                const uint32_t sel = n & 0x07070707u;
                const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);
                const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);
                const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;
                const uint32_t u  = (pA & ~m) | (pB & m);
                x[h][0] = fmaf((float)(u & 0xFFu), d, md);
                x[h][1] = fmaf((float)((u >> 8) & 0xFFu), d, md);
                x[h][2] = fmaf((float)((u >> 16) & 0xFFu), d, md);
                x[h][3] = fmaf((float)(u >> 24), d, md);
            }
            out[2*w]         = mmb_pack2(x[0][0], x[0][1]); out[2*w + 1]     = mmb_pack2(x[0][2], x[0][3]);
            out[8 + 2*w]     = mmb_pack2(x[1][0], x[1][1]); out[8 + 2*w + 1] = mmb_pack2(x[1][2], x[1][3]);
        }
    }
}

// dequantize one weight row's 64-value quarter of a Q3_K super-block (110 B: hmask[32], qs[64],
// scales[12], half d) into 64 bf16.  Quarter q4: half n = q4>>1; two 32-value groups at j =
// 2*(q4&1)+jj, 2-bit field shift 2*j, high bit hmask bit (4n+j); 16-value sub-blocks is0 carry the
// 6-bit scale.  value = d*(scale-32) * ((qs>>shift)&3 - (high ? 0 : 4)).
__device__ __forceinline__ void mmb_dq_row_q3k(const uint8_t * base, const int q4, uint32_t * arow) {
    const uint8_t * hm = base;
    const uint8_t * qn = base + 32 + 32 * (q4 >> 1);
    const uint8_t * sc = base + 96;
    const float d = mmb_h2f(*(const uint16_t *)(base + 108));
    const int n = q4 >> 1;
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        const int j = 2 * (q4 & 1) + jj;
        const int shift = 2 * j;
        const uint32_t m = 1u << (4 * n + j);
        uint32_t * out = arow + 16 * jj;
#pragma unroll
        for (int is0 = 0; is0 < 2; ++is0) {
            const int is = 8 * n + 2 * j + is0;
            int us;
            if (is < 4)       us = (sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4);
            else if (is < 8)  us = (sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4);
            else if (is < 12) us = (sc[is - 8] >> 4) | (((sc[is]     >> 4) & 3) << 4);
            else              us = (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4);
            const float dl = d * (float)(us - 32);
#pragma unroll
            for (int l = 0; l < 16; l += 2) {
                const int li = 16 * is0 + l;
                const float v0 = dl * (float)((int)((qn[li]     >> shift) & 3) - ((hm[li]     & m) ? 0 : 4));
                const float v1 = dl * (float)((int)((qn[li + 1] >> shift) & 3) - ((hm[li + 1] & m) ? 0 : 4));
                out[li / 2] = mmb_pack2(v0, v1);
            }
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ3_XXS super-block (98 B: half d, qs[96]) into
// 64 bf16.  Quarter q4 = groups ib = 2*q4, 2*q4+1; each group is 4x8 values from the 256-entry grid
// with signs + a 4-bit sub-scale packed into the gas word at qs[64 + 4*ib].
__device__ __forceinline__ void mmb_dq_row_iq3xxs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d0 = mmb_h2f(*(const uint16_t *) base);
    const uint8_t * qs = base + 2;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2 * q4 + g;
        const uint8_t * q3 = qs + 8 * ib;
        const uint32_t aux32 = *(const uint32_t *)(qs + 64 + 4 * ib);
        const float d = d0 * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint32_t * out = arow + 16 * g;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t grid1 = iq3xxs_grid[q3[2 * il]];
            const uint32_t grid2 = iq3xxs_grid[q3[2 * il + 1]];
            const uint32_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = d * (float)((grid1 >> (8 * j)) & 0xFFu);
                const float g2 = d * (float)((grid2 >> (8 * j)) & 0xFFu);
                v[j]     = (signs >> j)       & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4 + j)) & 1u ? -g2 : g2;
            }
            out[4 * il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4 * il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4 * il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4 * il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's two consecutive IQ4_NL blocks (36 bytes) into 64 bf16 in LDS.
// LUT held in registers as (kv + 128) bytes and applied with v_perm_b32 (4 nibbles per op pair) instead of a per-lane
// indexed constant array (which lowers to one scalar-byte memory load per element). The value kv*d is produced as
// fma(kv+128, d, -128*d): -128*d is exact, so the single rounding equals RN(kv*d) -> bitwise the same BF16 as before.
__device__ __forceinline__ void mmb_dq_row36(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t ws[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[4] >> 16));
    const uint32_t q0[4] = { (ws[0] >> 16) | (ws[1] << 16), (ws[1] >> 16) | (ws[2] << 16), (ws[2] >> 16) | (ws[3] << 16), (ws[3] >> 16) | (ws[4] << 16) };
    const uint32_t q1[4] = { ws[5], ws[6], ws[7], ws[8] };
    // kv + 128 = {1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241} packed little-endian, 4 per dword
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; const float md = -128.0f * d; const uint32_t * q = blk ? q1 : q0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t nib[2] = { v & 0x0F0F0F0Fu, (v >> 4) & 0x0F0F0F0Fu };
            float x[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t n = nib[h];
                const uint32_t sel = n & 0x07070707u;
                const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);   // entries 0..7
                const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);   // entries 8..15
                const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;      // 0xFF where the nibble >= 8
                const uint32_t u  = (pA & ~m) | (pB & m);
                x[h][0] = fmaf((float)(u & 0xFFu), d, md);
                x[h][1] = fmaf((float)((u >> 8) & 0xFFu), d, md);
                x[h][2] = fmaf((float)((u >> 16) & 0xFFu), d, md);
                x[h][3] = fmaf((float)(u >> 24), d, md);
            }
            out[2*w] = mmb_pack2(x[0][0], x[0][1]); out[2*w + 1] = mmb_pack2(x[0][2], x[0][3]);
            out[8 + 2*w] = mmb_pack2(x[1][0], x[1][1]); out[8 + 2*w + 1] = mmb_pack2(x[1][2], x[1][3]);
        }
    }
}

// dequantize one weight row's two consecutive Q8_0 blocks (68 bytes: d0 qs0[32] d1 qs1[32]) into 64 bf16 in LDS
__device__ __forceinline__ void mmb_dq_row68(const uint4 w0, const uint4 w1, const uint4 w2, const uint4 w3, const uint32_t w4, uint32_t * arow) {
    const uint32_t ws[17] = {w0.x,w0.y,w0.z,w0.w, w1.x,w1.y,w1.z,w1.w, w2.x,w2.y,w2.z,w2.w, w3.x,w3.y,w3.z,w3.w, w4};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[8] >> 16));
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = blk ? ws[9 + w] : ((ws[w] >> 16) | (ws[w + 1] << 16));
            const float e0 = d * (float)(int8_t)(v      ), e1 = d * (float)(int8_t)(v >>  8);
            const float e2 = d * (float)(int8_t)(v >> 16), e3 = d * (float)(int8_t)(v >> 24);
            out[2*w] = mmb_pack2(e0, e1); out[2*w + 1] = mmb_pack2(e2, e3);
        }
    }
}

// dequantize one weight row's 64-value quarter of a Q4_K super-block. A 256-value super-block is
// 144 B: half2 dm at +0, scales[12] at +4, qs[128] at +16; the quarter (ksh & 3) takes qs 32 bytes
// at +16 + 32*(ksh&3). Low nibbles -> values 0..31, high nibbles -> 32..63; sub-block scales are
// is = 2*(ksh&3) and is+1 via get_scale_min_k4. On-the-fly so a 120 GB model needs no bf16 shadow.
__device__ __forceinline__ void mmb_dq_row_q4k(const uint4 hdr, const uint4 q0, const uint4 q1, const int ksh, uint32_t * arow) {
    const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff));
    const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16));
    auto sbyte = [&](const int i) -> uint32_t {
        const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
        return (w >> (8 * (i & 3))) & 0xFFu;
    };
    auto gsm = [&](const int j, float & dd, float & mm) {
        const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
        uint32_t sc, mi;
        if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
        else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
        dd = dall * (float) sc; mm = dmin * (float) mi;
    };
    const int is = 2 * (ksh & 3);
    float d1, m1, d2, m2; gsm(is, d1, m1); gsm(is + 1, d2, m2);
    const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = qs[w];
        const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
        arow[2*w]             = mmb_pack2(fmaf((float)( lo        & 0xFFu), d1, -m1), fmaf((float)((lo >>  8) & 0xFFu), d1, -m1));
        arow[2*w + 1]         = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), d1, -m1), fmaf((float)((lo >> 24)      ), d1, -m1));
        arow[16 + 2*w]        = mmb_pack2(fmaf((float)( hi        & 0xFFu), d2, -m2), fmaf((float)((hi >>  8) & 0xFFu), d2, -m2));
        arow[16 + 2*w + 1]    = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), d2, -m2), fmaf((float)((hi >> 24)      ), d2, -m2));
    }
}

// dequantize one weight row's two consecutive Q5_1 blocks (48 B: per 32 values, half2 dm + qh[4] +
// qs[16]) into 64 bf16. value = d * ((qs nibble) | (qh bit << 4)) + m.
__device__ __forceinline__ void mmb_dq_row_q5_1(const uint4 w0, const uint4 w1, const uint4 w2, uint32_t * arow) {
    const uint32_t ws[12] = {w0.x,w0.y,w0.z,w0.w, w1.x,w1.y,w1.z,w1.w, w2.x,w2.y,w2.z,w2.w};
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint32_t * b = ws + blk * 6;
        const float d = mmb_h2f((uint16_t)(b[0] & 0xffff));
        const float m = mmb_h2f((uint16_t)(b[0] >> 16));
        const uint32_t qh = b[1];
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = b[2 + w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            const uint32_t bl = (qh >> (4 * w))      & 0xFu;
            const uint32_t bh = (qh >> (4 * w + 16)) & 0xFu;
            const uint32_t sl = (bl & 1 ? 0x10u : 0u) | (bl & 2 ? 0x1000u : 0u) | (bl & 4 ? 0x100000u : 0u) | (bl & 8 ? 0x10000000u : 0u);
            const uint32_t sh = (bh & 1 ? 0x10u : 0u) | (bh & 2 ? 0x1000u : 0u) | (bh & 4 ? 0x100000u : 0u) | (bh & 8 ? 0x10000000u : 0u);
            const uint32_t vl = lo | sl, vh = hi | sh;
            out[2*w]         = mmb_pack2(fmaf((float)( vl        & 0xFFu), d, m), fmaf((float)((vl >>  8) & 0xFFu), d, m));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((vl >> 16) & 0xFFu), d, m), fmaf((float)((vl >> 24)      ), d, m));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( vh        & 0xFFu), d, m), fmaf((float)((vh >>  8) & 0xFFu), d, m));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((vh >> 16) & 0xFFu), d, m), fmaf((float)((vh >> 24)      ), d, m));
        }
    }
}

// dequantize one weight row's two consecutive Q4_0 blocks (36 B: per 32 values, half d + qs[16])
// into 64 bf16. value = d * (nibble - 8).  Same 18-byte footprint as IQ4_NL, so the load shape and
// output ordering match mmb_dq_row36; only the value map differs.
__device__ __forceinline__ void mmb_dq_row_q4_0(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 18;
        const float d = mmb_h2f(*(const uint16_t *) b), md = -8.0f * d;
        const uint32_t * q = (const uint32_t *)(b + 2);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(fmaf((float)( lo        & 0xFFu), d, md), fmaf((float)((lo >>  8) & 0xFFu), d, md));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), d, md), fmaf((float)((lo >> 24)      ), d, md));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( hi        & 0xFFu), d, md), fmaf((float)((hi >>  8) & 0xFFu), d, md));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), d, md), fmaf((float)((hi >> 24)      ), d, md));
        }
    }
}

// dequantize one weight row's two consecutive Q4_1 blocks (40 B: per 32 values, half2 dm + qs[16])
// into 64 bf16. value = d * nibble + m.
__device__ __forceinline__ void mmb_dq_row_q4_1(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 20;
        const uint32_t dm = *(const uint32_t *) b;
        const float d = mmb_h2f((uint16_t)(dm & 0xffff)), m = mmb_h2f((uint16_t)(dm >> 16));
        const uint32_t * q = (const uint32_t *)(b + 4);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(fmaf((float)( lo        & 0xFFu), d, m), fmaf((float)((lo >>  8) & 0xFFu), d, m));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), d, m), fmaf((float)((lo >> 24)      ), d, m));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( hi        & 0xFFu), d, m), fmaf((float)((hi >>  8) & 0xFFu), d, m));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), d, m), fmaf((float)((hi >> 24)      ), d, m));
        }
    }
}

// dequantize one weight row's two consecutive Q5_0 blocks (44 B: per 32 values, half d + qh[4] +
// qs[16]) into 64 bf16. value = d * ((qs nibble) | (qh 5th bit << 4) - 16).  Same field layout as
// Q5_1; the 5th bit selection mirrors mmb_dq_row_q5_1 exactly (qh bit e in both halves).
__device__ __forceinline__ void mmb_dq_row_q5_0(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 22;
        const float d = mmb_h2f(*(const uint16_t *) b), md = -16.0f * d;
        const uint32_t qh = *(const uint32_t *)(b + 2);
        const uint32_t * q = (const uint32_t *)(b + 6);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            const uint32_t bl = (qh >> (4 * w))      & 0xFu;
            const uint32_t bh = (qh >> (4 * w + 16)) & 0xFu;
            const uint32_t sl = (bl & 1 ? 0x10u : 0u) | (bl & 2 ? 0x1000u : 0u) | (bl & 4 ? 0x100000u : 0u) | (bl & 8 ? 0x10000000u : 0u);
            const uint32_t sh = (bh & 1 ? 0x10u : 0u) | (bh & 2 ? 0x1000u : 0u) | (bh & 4 ? 0x100000u : 0u) | (bh & 8 ? 0x10000000u : 0u);
            const uint32_t vl = lo | sl, vh = hi | sh;
            out[2*w]         = mmb_pack2(fmaf((float)( vl        & 0xFFu), d, md), fmaf((float)((vl >>  8) & 0xFFu), d, md));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((vl >> 16) & 0xFFu), d, md), fmaf((float)((vl >> 24)      ), d, md));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( vh        & 0xFFu), d, md), fmaf((float)((vh >>  8) & 0xFFu), d, md));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((vh >> 16) & 0xFFu), d, md), fmaf((float)((vh >> 24)      ), d, md));
        }
    }
}

// dequantize one weight row's two consecutive MXFP4 blocks (34 B: per 32 values, uint8 e (E8M0)
// shared exponent + qs[16]) into 64 bf16. value = 2^(e-127) * kvalues_mxfp4[nibble] * 0.5 (the
// table holds the doubled E2M1 values).  Same nibble positions as Q4_0, so the output ordering
// mirrors mmb_dq_row_q4_0.
__device__ __forceinline__ void mmb_dq_row_mxfp4(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 17;
        const float d = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
        const uint32_t * q = (const uint32_t *)(b + 1);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(d * (float)kvalues_mxfp4[ lo        & 0xFu], d * (float)kvalues_mxfp4[(lo >>  8) & 0xFu]);
            out[2*w + 1]     = mmb_pack2(d * (float)kvalues_mxfp4[(lo >> 16) & 0xFu], d * (float)kvalues_mxfp4[(lo >> 24)      & 0xFu]);
            out[8 + 2*w]     = mmb_pack2(d * (float)kvalues_mxfp4[ hi        & 0xFu], d * (float)kvalues_mxfp4[(hi >>  8) & 0xFu]);
            out[8 + 2*w + 1] = mmb_pack2(d * (float)kvalues_mxfp4[(hi >> 16) & 0xFu], d * (float)kvalues_mxfp4[(hi >> 24)      & 0xFu]);
        }
    }
}

// dequantize one weight row's NVFP4 block (36 B: 64 values, uint8 d[4] UE4M3 per-16-element scales
// + qs[32]) into 64 bf16.  value = ue4m3(d[sub]) * kvalues_mxfp4[nibble] (the UE4M3 scale is halved
// and the E2M1 table doubled, so the product is exact).  One 64-value block per K-step.
// The E2M1 values (kvalues_fp4: 0 1 2 3 4 6 8 12, then the negatives) of the 4 nibble indices in the bytes of `idx` (each
// 0..15), as 4 int8 bytes: byte selects from the table held in registers, not one table load per value (GGML_CUDA_MMB_FP4_PERM=0:
// the table loads).  Same values, so the same products and bf16 roundings.
__device__ __forceinline__ uint32_t mmb_fp4_lut4(const uint32_t idx) {
    const uint32_t lo  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx & 0x07070707u);  // table[0..7]
    const uint32_t hi  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx & 0x07070707u);  // table[8..15]
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((idx & 0x08080808u) >> 1));
}
__device__ __forceinline__ float mmb_s8(const uint32_t x, const int j) { return (float) (int8_t) (x >> (8*j)); }
// bf16 pair of two floats that bf16 holds exactly (the low 16 bits are zero): mmb_pack2's round-to-nearest adds nothing, so
// this is the same bits without the rounding adds.  An NVFP4 value d * e2m1 is such a float: the UE4M3 scale has at most 4
// significant bits and the E2M1 value (0, 1, 1.5 times a power of two) at most 2, so the product has at most 6 (bf16 has 8),
// and its exponent stays inside bf16's (= fp32's) range.
__device__ __forceinline__ uint32_t mmb_pack2_exact(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(a), __float_as_uint(b), 0x03020706u);  // as mmb_pack2: a low, b high
}

// ggml_cuda_ue4m3_to_fp32 without branches (the same values for all 256 codes): exponent field e, mantissa m;
// e > 0: (1 + m/8) * 2^(e-7) / 2 built as fp32 bits, e == 0: m * 2^-10 (exact), 0x7F (NaN) -> 0.
__device__ __forceinline__ float mmb_ue4m3_f32(const uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    const float r = e != 0 ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : (float) m * 0x1p-10f;
    return x == 0x7Fu ? 0.0f : r;
}

// mmb_dq_row_mxfp4 with the E2M1 table held in registers (mmb_fp4_lut4) and the exact bf16 pack (WTYPE 14; WTYPE 20 =
// mmb_dq_row_mxfp4, GGML_CUDA_MMB_FP4_PERM=0).  Same float products d * e2m1: d = 2^(e-127) * 0.5 is a power of two (e = 0:
// 2^-128, e = 255: inf) and the E2M1 value has at most 2 significant bits, so every product (inf * 0 = NaN included) has its
// low 16 bits zero and mmb_pack2's rounding adds nothing: the same bf16 bits.
__device__ __forceinline__ void mmb_dq_row_mxfp4_perm(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 17;
        const float d = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
        const uint32_t * q = (const uint32_t *)(b + 1);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t vl = mmb_fp4_lut4(v & 0x0F0F0F0Fu), vh = mmb_fp4_lut4((v >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
            out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
            out[8 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
            out[8 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
        }
    }
}

// mmb_dq_row_nvfp4 from the block already in registers (load_regs prefetch, the WTYPE 0 layout: w0 = bytes 0-15,
// w1 = 16-31, w2 = 32-35): d[4] is w0.x, the 8 qs words follow.  Same values and bf16 bits as the pointer form.
__device__ __forceinline__ void mmb_dq_regs_nvfp4(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t q[8] = { w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2 };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float d = mmb_ue4m3_f32((w0.x >> (8*s)) & 0xFFu);
        uint32_t * out = arow + s * 8;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t v = q[s * 2 + w];
            const uint32_t vl = mmb_fp4_lut4(v & 0x0F0F0F0Fu), vh = mmb_fp4_lut4((v >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
            out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
            out[4 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
            out[4 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
        }
    }
}

__device__ __forceinline__ void mmb_dq_row_nvfp4(const uint8_t * base, uint32_t * arow, const bool fp4_perm) {
    const uint8_t * sc = base;
    const uint32_t * q = (const uint32_t *)(base + 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float d = ggml_cuda_ue4m3_to_fp32(sc[s]);
        uint32_t * out = arow + s * 8;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t v = q[s * 2 + w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            if (fp4_perm) {
                const uint32_t vl = mmb_fp4_lut4(lo), vh = mmb_fp4_lut4(hi);
                out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
                out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
                out[4 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
                out[4 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
                continue;
            }
            out[2*w]     = mmb_pack2(d * (float)kvalues_mxfp4[ lo        & 0xFu], d * (float)kvalues_mxfp4[(lo >>  8) & 0xFu]);
            out[2*w + 1] = mmb_pack2(d * (float)kvalues_mxfp4[(lo >> 16) & 0xFu], d * (float)kvalues_mxfp4[(lo >> 24)      & 0xFu]);
            out[4 + 2*w]     = mmb_pack2(d * (float)kvalues_mxfp4[ hi        & 0xFu], d * (float)kvalues_mxfp4[(hi >>  8) & 0xFu]);
            out[4 + 2*w + 1] = mmb_pack2(d * (float)kvalues_mxfp4[(hi >> 16) & 0xFu], d * (float)kvalues_mxfp4[(hi >> 24)      & 0xFu]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ3_S super-block (110 B: half d, qs[64],
// qh[8], signs[32], scales[4]) into 64 bf16. q4 = ksh & 3 selects the 64-value quarter
// (groups ib = 2*q4, 2*q4+1). Fields are non-contiguous, so this loads straight from the row base
// (called from store_lds, not the register prefetch).  value = d*(1+2*scale_nibble) * grid[3-bit]*sign.
__device__ __forceinline__ void mmb_dq_row_iq3s(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t sc = *(const uint8_t *)(base + 106 + q4);
    const uint8_t * qs = base + 2 + 16 * q4;
    const uint8_t * qh = base + 66 + 2 * q4;
    const uint8_t * sg = base + 74 + 8 * q4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float dg = d * (float)(1 + 2 * ((sc >> (4 * g)) & 0xf));
        uint32_t * out = arow + 16 * g;
        const uint32_t qhg = qh[g];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t grid1 = iq3s_grid[qs[8*g + 2*il    ] | ((qhg << (8 - 2*il)) & 256)];
            const uint32_t grid2 = iq3s_grid[qs[8*g + 2*il + 1] | ((qhg << (7 - 2*il)) & 256)];
            const uint32_t signs = sg[4*g + il];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = dg * (float)((grid1 >> (8*j)) & 0xFFu);
                const float g2 = dg * (float)((grid2 >> (8*j)) & 0xFFu);
                v[j]     = (signs >> j)     & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4+j)) & 1u ? -g2 : g2;
            }
            out[4*il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ2_S super-block (82 B: half d, qs[64],
// qh[8], scales[8]) into 64 bf16.  q4 = ksh & 3 selects the 64-value quarter (sub-blocks
// ib = 2*q4, 2*q4+1); each 32-value sub-block is 4 groups of 8.  Fields are non-contiguous, so this
// loads straight from the row base.  value = d*(0.5 + scale_nibble)*0.25 * iq2s_grid[idx][j] * sign,
// idx = qs[4*ib+l] | ((qh[ib] << (8-2*l)) & 0x300).
__device__ __forceinline__ void mmb_dq_row_iq2s(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t * qs     = base + 2;    // [0..31] grid-index low byte, [32..63] signs
    const uint8_t * qh     = base + 66;   // 8 x 2-bit index highs
    const uint8_t * scales = base + 74;   // 8 x 2 x 4-bit
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2*q4 + g;
        const uint8_t sc = scales[ib];
        uint32_t * out = arow + 16*g;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = d * (0.5f + (float)((sc >> (4*(l/2))) & 0xf)) * 0.25f;
            const uint64_t grid = iq2s_grid[qs[4*ib + l] | ((qh[ib] << (8 - 2*l)) & 0x300)];
            const uint8_t signs = qs[32 + 4*ib + l];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = dl * (float)((grid >> (8*j)) & 0xFFu);
                v[j] = (signs >> j) & 1u ? -gv : gv;
            }
            out[4*l + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*l + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*l + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*l + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ2_XS super-block (74 B: half d, qs[64],
// scales[8]) into 64 bf16.  q4 = ksh & 3 selects the quarter (sub-blocks ib = 2*q4, 2*q4+1); each
// sub-block is 4 uint16 = 4 groups of 8.  idx = q2[l]: low 9 bits -> iq2xs_grid[512], bits 9..15 ->
// ksigns_iq2xs[128]; value = d*(0.5 + scales[ib] nibble)*0.25 * grid[j] * sign.
__device__ __forceinline__ void mmb_dq_row_iq2xs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint16_t * qs = (const uint16_t *)(base + 2);   // QK_K/8 uint16
    const uint8_t  * scales = base + 66;                  // QK_K/32
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2*q4 + g;
        const uint16_t * q2 = qs + 4*ib;
        const uint8_t sc = scales[ib];
        uint32_t * out = arow + 16*g;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx  = q2[l];
            const uint64_t grid = iq2xs_grid[idx & 511];
            const float    dl   = d * (0.5f + (float)((sc >> (4*(l/2))) & 0xf)) * 0.25f;
            const uint8_t signs = ksigns_iq2xs[idx >> 9];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = dl * (float)((grid >> (8*j)) & 0xFFu);
                v[j] = (signs >> j) & 1u ? -gv : gv;
            }
            out[4*l + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*l + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*l + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*l + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ2_XXS super-block (66 B: half d, qs[32] as
// uint16) into 64 bf16.  q4 = ksh & 3 selects the quarter (sub-blocks ib = 2*q4, 2*q4+1); each
// sub-block is 8 bytes = 2 uint32: bytes 0..3 are four 8-bit iq2xxs_grid[256] indices, the second
// uint32 holds the 4-bit scale (bits 28..31) and four 7-bit ksigns_iq2xs indices (bits 0,7,14,21).
__device__ __forceinline__ void mmb_dq_row_iq2xxs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t * qs = base + 2;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2*q4 + g;
        const uint32_t a0 = *(const uint32_t *)(qs + 8*ib);
        const uint32_t a1 = *(const uint32_t *)(qs + 8*ib + 4);
        const uint8_t * aux8 = (const uint8_t *) &a0;
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        uint32_t * out = arow + 16*g;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq2xxs_grid[aux8[l]];
            const uint8_t signs = ksigns_iq2xs[(a1 >> (7*l)) & 127];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = db * (float)((grid >> (8*j)) & 0xFFu);
                v[j] = (signs >> j) & 1u ? -gv : gv;
            }
            out[4*l + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*l + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*l + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*l + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// PARTS-way split of the above across the threads that share one A row, so that a BM < MMB_NT tile
// (the GLU's BM=64) does not run the A dequant on only MMB_NT/BM of the warps.  Thread `p` takes the
// `il` groups {p, p+PARTS, ...} for both g, writing the same LDS dwords as the whole-row form.
template <int PARTS>
__device__ __forceinline__ void mmb_dq_row_iq3s_p(const uint8_t * base, const int q4, uint32_t * arow, const int p) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t sc = *(const uint8_t *)(base + 106 + q4);
    const uint8_t * qs = base + 2 + 16 * q4;
    const uint8_t * qh = base + 66 + 2 * q4;
    const uint8_t * sg = base + 74 + 8 * q4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float dg = d * (float)(1 + 2 * ((sc >> (4 * g)) & 0xf));
        uint32_t * out = arow + 16 * g;
        const uint32_t qhg = qh[g];
#pragma unroll
        for (int il = p; il < 4; il += PARTS) {
            const uint32_t grid1 = iq3s_grid[qs[8*g + 2*il    ] | ((qhg << (8 - 2*il)) & 256)];
            const uint32_t grid2 = iq3s_grid[qs[8*g + 2*il + 1] | ((qhg << (7 - 2*il)) & 256)];
            const uint32_t signs = sg[4*g + il];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = dg * (float)((grid1 >> (8*j)) & 0xFFu);
                const float g2 = dg * (float)((grid2 >> (8*j)) & 0xFFu);
                v[j]     = (signs >> j)     & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4+j)) & 1u ? -g2 : g2;
            }
            out[4*il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// Register-resident form of the split dequant above.  `mmb_iq3s_preload` runs inside the
// `load_regs` prefetch (which overlaps the previous K-step's WMMA) and `mmb_dq_iq3s_r` then works
// purely out of registers, so the dequant phase that runs exposed between the WMMA phases issues no
// global loads at all.  Only the `il` groups this thread owns are fetched (4/PARTS of them), and the
// two `qs` bytes a grid lookup needs are adjacent, so they come back as one uint16.
template <int PARTS>
struct mmb_iq3s_r {
    uint32_t d, sc, qh;
    uint16_t qs[2][4 / PARTS];
    uint8_t  sg[2][4 / PARTS];
};

template <int PARTS>
__device__ __forceinline__ mmb_iq3s_r<PARTS> mmb_iq3s_preload(const uint8_t * base, const int q4, const int p) {
    mmb_iq3s_r<PARTS> r;
    r.d  = *(const uint16_t *) base;
    r.sc = *(const uint8_t *)(base + 106 + q4);
    r.qh = *(const uint16_t *)(base + 66 + 2 * q4);
    const uint8_t * qs = base + 2 + 16 * q4;
    const uint8_t * sg = base + 74 + 8 * q4;
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int it = 0; it < 4 / PARTS; ++it) {
            const int il = p + it * PARTS;
            r.qs[g][it] = *(const uint16_t *)(qs + 8 * g + 2 * il);
            r.sg[g][it] = sg[4 * g + il];
        }
    return r;
}

template <int PARTS>
__device__ __forceinline__ void mmb_dq_iq3s_r(const mmb_iq3s_r<PARTS> & R, uint32_t * arow, const int p) {
    const float d = mmb_h2f((uint16_t) R.d);
    const uint8_t sc = (uint8_t) R.sc;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float dg = d * (float)(1 + 2 * ((sc >> (4 * g)) & 0xf));
        uint32_t * out = arow + 16 * g;
        const uint32_t qhg = (R.qh >> (8 * g)) & 0xff;
#pragma unroll
        for (int it = 0; it < 4 / PARTS; ++it) {
            const int il = p + it * PARTS;
            const uint32_t qs2 = R.qs[g][it];
            const uint32_t grid1 = iq3s_grid[(qs2 & 0xffu)     | ((qhg << (8 - 2*il)) & 256)];
            const uint32_t grid2 = iq3s_grid[(qs2 >> 8)        | ((qhg << (7 - 2*il)) & 256)];
            const uint32_t signs = R.sg[g][it];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = dg * (float)((grid1 >> (8*j)) & 0xFFu);
                const float g2 = dg * (float)((grid2 >> (8*j)) & 0xFFu);
                v[j]     = (signs >> j)     & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4+j)) & 1u ? -g2 : g2;
            }
            out[4*il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of a Q5_K super-block (176 B: half2 dm, scales[12],
// qh[32], qs[128]) into 64 bf16.  Same affine form as Q4_K plus the 5th bit from qh (bit 2*q4 for
// the low nibbles, 2*q4+1 for the high nibbles).  Loaded from the row base in store_lds.
__device__ __forceinline__ void mmb_dq_row_q5k(const uint8_t * base, const int q4, uint32_t * arow) {
    const uint4 hdr = *(const uint4 *) base;
    const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff));
    const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16));
    auto sbyte = [&](const int i) -> uint32_t {
        const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
        return (w >> (8 * (i & 3))) & 0xFFu;
    };
    auto gsm = [&](const int j, float & dd, float & mm) {
        const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
        uint32_t sc, mi;
        if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
        else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
        dd = dall * (float) sc; mm = dmin * (float) mi;
    };
    const int is = 2 * q4;
    float d1, m1, d2, m2; gsm(is, d1, m1); gsm(is + 1, d2, m2);
    const uint8_t * qh = base + 16;
    const uint8_t * qs = base + 48 + 32 * q4;
    const int bit_lo = 2 * q4, bit_hi = 2 * q4 + 1;
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
        const uint8_t p0 = qs[j], p1 = qs[j+1], h0 = qh[j], h1 = qh[j+1];
        const float lo0 = fmaf((float)((p0 & 0xF) + (((h0 >> bit_lo) & 1) ? 16 : 0)), d1, -m1);
        const float lo1 = fmaf((float)((p1 & 0xF) + (((h1 >> bit_lo) & 1) ? 16 : 0)), d1, -m1);
        const float hi0 = fmaf((float)((p0 >> 4) + (((h0 >> bit_hi) & 1) ? 16 : 0)), d2, -m2);
        const float hi1 = fmaf((float)((p1 >> 4) + (((h1 >> bit_hi) & 1) ? 16 : 0)), d2, -m2);
        arow[j/2]      = mmb_pack2(lo0, lo1);
        arow[16 + j/2] = mmb_pack2(hi0, hi1);
    }
}

// dequantize one weight row's 64-value quarter of a Q6_K super-block (210 B: ql[128], qh[64],
// scales[16] int8, half d) into 64 bf16.  value = d * scales[..] * (q6 - 32); q6 = 4-bit ql |
// (2-bit qh << 4).  Quarter q4: ip = q4>>1 (half), high = q4&1 (ql nibble), bit sh = high?4:0.
__device__ __forceinline__ void mmb_dq_row_q6k(const uint8_t * base, const int q4, uint32_t * arow) {
    const int ip = q4 >> 1, high = q4 & 1;
    const float d = mmb_h2f(*(const uint16_t *)(base + 208));
    const uint8_t * ql = base + 64 * ip;
    const uint8_t * qh = base + 128 + 32 * ip;
    const int8_t  * sc = (const int8_t *)(base + 192);
    const int sh = high ? 4 : 0;
    const int ib = 8 * ip + (high ? 4 : 0);
#pragma unroll
    for (int il = 0; il < 32; il += 2) {
        float va[2], vb[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = il + t;
            const uint8_t qa = ql[j], qb = ql[32 + j], h = qh[j];
            const int sa = ib + (j >> 4);
            const int a6 = (high ? (qa >> 4) : (qa & 0xF)) | (((h >> sh)       & 3) << 4);
            const int b6 = (high ? (qb >> 4) : (qb & 0xF)) | (((h >> (sh + 2)) & 3) << 4);
            va[t] = d * (float) sc[sa]     * (float)(a6 - 32);
            vb[t] = d * (float) sc[sa + 2] * (float)(b6 - 32);
        }
        arow[il/2]      = mmb_pack2(va[0], va[1]);
        arow[16 + il/2] = mmb_pack2(vb[0], vb[1]);
    }
}

template <typename DRowFn>
__device__ __forceinline__ void mmb_store_tile(const v8f & acc, float * __restrict__ stg, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, DRowFn drow, const int n_base, const int m_base, const int lane) {
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) { stg[MMB_ACC_M(e, cn) * 16 + cm] = acc[e]; }
    __syncthreads();
    const int n = lane >> 1, half = lane & 1;
    const int dr = drow(n_base + n);
    if (dr >= 0) {
        const float4 v0 = *(const float4 *)(stg + n * 16 + half * 8), v1 = *(const float4 *)(stg + n * 16 + half * 8 + 4);
        const size_t base = (size_t)dr * M + m_base + half * 8;
        const bool full = m_base + 16 <= M;
        if (store_f32) {
            if (full && (M & 3) == 0) { *(float4 *)(D + base) = v0; *(float4 *)(D + base + 4) = v1; }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) D[base + k] = vv[k]; } }
        }
        if (Dh) {
            if (full && (M & 7) == 0) { *(uint4 *)(Dh + base) = make_uint4(mmb_pack2(v0.x, v0.y), mmb_pack2(v0.z, v0.w), mmb_pack2(v1.x, v1.y), mmb_pack2(v1.z, v1.w)); }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = mmb_f2bf(vv[k]); } }
        }
    }
    __syncthreads();
}
template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DBUF, bool DBUF2, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_tile_gemm(const uint8_t * __restrict__ Wbase, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * As, uint16_t * Bs) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    // WTYPE 5 (IQ3_S): when BM < MMB_NT the row-per-thread A mapping leaves warps idle, so the
    // threads sharing a row split its 8 (g,il) groups instead (see mmb_dq_row_iq3s_p).
    constexpr bool SPLIT_A = (WTYPE == 5 && MMB_NT > BM && MMB_NT % BM == 0);
    constexpr int PARTS = SPLIT_A ? (MMB_NT / BM) : 1;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 a0[A_ITEMS], a1[A_ITEMS], a3[A_ITEMS], a4[A_ITEMS], a5[A_ITEMS], a6[A_ITEMS], a7[A_ITEMS], a8[A_ITEMS]; uint32_t a2[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }

    auto load_regs = [&](const int ks) {
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if (row < BM && row < a_rows) {
                if constexpr (WTYPE == 0) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 36;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 1) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 68;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a3[i] = *(const uint4 *)(p + 32); a4[i] = *(const uint4 *)(p + 48); a2[i] = *(const uint32_t *)(p + 64); }
                else if constexpr (WTYPE == 3) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)(ks >> 2) * 144;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16 + (size_t)(ks & 3) * 32); a3[i] = *(const uint4 *)(p + 32 + (size_t)(ks & 3) * 32); }
                else if constexpr (WTYPE == 4) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 48;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a3[i] = *(const uint4 *)(p + 32); }
                else if constexpr (WTYPE == 15) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 36;   // NVFP4: prefetched like WTYPE 0
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 5) { /* IQ3_S: fields non-contiguous, store_lds loads from Wbase */ }
                else if constexpr (WTYPE >= 6) { /* K-quant / i-quant: store_lds loads from Wbase */ }
                else { const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 128);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2]; a4[i] = p[3]; a5[i] = p[4]; a6[i] = p[5]; a7[i] = p[6]; a8[i] = p[7]; }
            } else { a0[i] = make_uint4(0,0,0,0); a1[i] = make_uint4(0,0,0,0); a3[i] = make_uint4(0,0,0,0); a4[i] = make_uint4(0,0,0,0); a5[i] = a6[i] = a7[i] = a8[i] = make_uint4(0,0,0,0); a2[i] = 0; }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds_a = [&](int ksh, const int abo) {
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) { const int row = SPLIT_A ? (tid % BM) : (tid + i * MMB_NT); if (row < BM) {
            if (row >= a_rows) {
                if constexpr (SPLIT_A) {
                    constexpr int PARTS = MMB_NT / BM;
                    constexpr int U32_PER_PART = (MMB_BK / 2) / PARTS;
                    const int part = tid / BM;
                    uint32_t * d = (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE);
#pragma unroll
                    for (int u = 0; u < U32_PER_PART; ++u) d[part * U32_PER_PART + u] = 0u;
                } else {
                    uint4 * d = (uint4 *)(As + (abo + row) * MMB_LDS_STRIDE);
#pragma unroll
                    for (int u = 0; u < MMB_BK / 8; ++u) d[u] = make_uint4(0, 0, 0, 0);
                }
            } else if constexpr (WTYPE == 0) mmb_dq_row36(a0[i], a1[i], a2[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 1) mmb_dq_row68(a0[i], a1[i], a3[i], a4[i], a2[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 3) mmb_dq_row_q4k(a0[i], a1[i], a3[i], ksh, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 4) mmb_dq_row_q5_1(a0[i], a1[i], a3[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (SPLIT_A) {
                constexpr int PARTS = MMB_NT / BM;
                mmb_dq_row_iq3s_p<PARTS>(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 110, ksh & 3,
                                         (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE), tid / BM);
            }
            else if constexpr (WTYPE == 5) mmb_dq_row_iq3s(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 110, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 6) mmb_dq_row_q5k(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 176, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 7) mmb_dq_row_q6k(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 210, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 8) mmb_dq_row_iq4xs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 136, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 9) mmb_dq_row_q3k(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 110, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 10) mmb_dq_row_iq3xxs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 98, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 11) mmb_dq_row_q4_0(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 36, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 12) mmb_dq_row_q4_1(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 40, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 13) mmb_dq_row_q5_0(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 44, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 14) mmb_dq_row_mxfp4_perm(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 34, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 20) mmb_dq_row_mxfp4(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 34, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 15) mmb_dq_regs_nvfp4(a0[i], a1[i], a2[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 19) mmb_dq_row_nvfp4(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 36, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE), false);
            else if constexpr (WTYPE == 16) mmb_dq_row_iq2s(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 82, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 17) mmb_dq_row_iq2xs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 74, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 18) mmb_dq_row_iq2xxs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 66, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else { uint4 * d = (uint4 *)(As + (abo + row) * MMB_LDS_STRIDE); d[0] = a0[i]; d[1] = a1[i]; d[2] = a3[i]; d[3] = a4[i]; d[4] = a5[i]; d[5] = a6[i]; d[6] = a7[i]; d[7] = a8[i]; } } }
    };
    auto store_lds_b = [&](const int bbo) {
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (bbo + (c >> 3)) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;   // whole fragments past the valid columns are never stored
    const int nks = K / MMB_BK;
    load_regs(0); store_lds_a(0, 0); store_lds_b(0); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
        // DBUF: the NEXT K-step's weight dequant writes the other A buffer, so it overlaps this
        // step's WMMA instead of serializing behind the A single-buffer barrier hazard (this is the
        // session-21 win; it requires As to be 2x).  DBUF2 additionally double-buffers B to drop the
        // second barrier -- MEASURED REFUTED (GLU 1225 -> 1433 ms): the extra LDS traffic costs more
        // than the removed barrier buys.  Kept guarded so it can be re-tested cheaply.
        if (DBUF && ks + 1 < nks) store_lds_a(ks + 1, ((ks + 1) & 1) * BM);
        if (DBUF2 && ks + 1 < nks) store_lds_b(((ks + 1) & 1) * BN);
        const int ab = DBUF ? ((ks & 1) * BM) : 0;
        const int bb = DBUF2 ? ((ks & 1) * BN) : 0;
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            mmb_frag_t a[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const uint16_t * p = As + (ab + wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                a[i] = mmb_ld_frag(p, lane >> 4); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (bb + wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = mmb_ld_frag(p, lane >> 4); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } acc[i][j] = mmb_wmma_bf16(b[j], a[i], acc[i][j]); }
        }
        __syncthreads();
        if constexpr (!DBUF2) {
            if (!DBUF && ks + 1 < nks) store_lds_a(ks + 1, 0);
            if (ks + 1 < nks) store_lds_b(0);
            __syncthreads();
        }
    }
    // epilogue through LDS (per-wave 1 KB stage in the now-free A/B tile area); tiles are 16 rows, a_rows is a
    // multiple of 32 in this model, so whole tiles are either valid or beyond a_rows
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : As) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) mmb_store_tile(acc[i][j], stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            else { __syncthreads(); __syncthreads(); }
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, bool DBUF = false, bool DBUF2 = false>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_dense_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, const int K, const int T) {
    __shared__ __align__(16) uint16_t As[(DBUF ? 2 : 1) * BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[(DBUF2 ? 2 : 1) * BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = WTYPE == 2 ? (size_t) K * 2 :
                              WTYPE == 3 ? (size_t)(K / 256) * 144 :
                              WTYPE == 4 ? (size_t)(K / 32) * 24 :
                              WTYPE == 5 ? (size_t)(K / 256) * 110 :
                              WTYPE == 6 ? (size_t)(K / 256) * 176 :
                              WTYPE == 7 ? (size_t)(K / 256) * 210 :
                              WTYPE == 8 ? (size_t)(K / 256) * 136 :
                              WTYPE == 9 ? (size_t)(K / 256) * 110 :
                              WTYPE == 10 ? (size_t)(K / 256) * 98 :
                              WTYPE == 11 ? (size_t)(K / 32) * 18 :
                              WTYPE == 12 ? (size_t)(K / 32) * 20 :
                              WTYPE == 13 ? (size_t)(K / 32) * 22 :
                              (WTYPE == 14 || WTYPE == 20) ? (size_t)(K / 32) * 17 :
                              (WTYPE == 15 || WTYPE == 19) ? (size_t)(K / 64) * 36 :
                              WTYPE == 16 ? (size_t)(K / 256) * 82 :
                              WTYPE == 17 ? (size_t)(K / 256) * 74 :
                              WTYPE == 18 ? (size_t)(K / 256) * 66 :
                              (size_t)(K / 32) * (WTYPE == 0 ? 18 : 34);
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, false, DBUF, DBUF2>(W + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, D, Dh, store_f32, M, [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, m0, T - t0, As, Bs);
}


static int mmb_env_flag(const char * name, int def_val) {
    const char * e = std::getenv(name);
    return e ? std::atoi(e) : def_val;
}

static bool mmb_enabled() {
    static const bool en = mmb_env_flag("GGML_RDNA3_MMB", 1) != 0;
    if (!en) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[dev].cc;
    return GGML_CUDA_CC_IS_RDNA3_0(cc);
}

static int mmb_min_t() {
    static const int v = mmb_env_flag("GGML_RDNA3_MMB_MIN_T", 512);
    return v;
}

static bool mmb_bf16w_enabled() {
    static const bool v = mmb_env_flag("GGML_RDNA3_MMB_BF16W", 0) != 0;
    return v;
}

static bool mmb_q8_0_enabled() {
    static const bool v = mmb_env_flag("GGML_RDNA3_MMB_Q8_0", 0) != 0;
    return v;
}

static bool mmb_q6_k_enabled() {
    static const bool v = mmb_env_flag("GGML_RDNA3_MMB_Q6_K", 0) != 0;
    return v;
}

static bool mmb_fp4_perm() {
    static const bool v = mmb_env_flag("GGML_RDNA3_MMB_FP4_PERM", 1) != 0;
    return v;
}

static bool mmb_wtype_supported(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        case GGML_TYPE_Q8_0:
            return mmb_q8_0_enabled();
        case GGML_TYPE_Q6_K:
            return mmb_q6_k_enabled();
        case GGML_TYPE_BF16:
            return mmb_bf16w_enabled();
        default:
            return false;
    }
}

struct mmb_act_cache_entry {
    const void * data = nullptr;
    size_t n = 0;
    bool valid = false;
    std::unique_ptr<ggml_cuda_pool_alloc<uint16_t>> buf;
};

struct mmb_act_cache_state {
    std::vector<mmb_act_cache_entry> entries;
};

static mmb_act_cache_state & mmb_state_ensure(ggml_backend_cuda_context & ctx) {
    if (!ctx.rdna3_mmb_state) {
        ctx.rdna3_mmb_state = new mmb_act_cache_state();
    }
    return *static_cast<mmb_act_cache_state *>(ctx.rdna3_mmb_state);
}

static mmb_act_cache_state * mmb_state_get(ggml_backend_cuda_context & ctx) {
    return static_cast<mmb_act_cache_state *>(ctx.rdna3_mmb_state);
}

static const uint16_t * mmb_bf16_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const size_t n, cudaStream_t stream) {
    auto & entries = mmb_state_ensure(ctx).entries;
    for (auto & e : entries) {
        if (e.valid && e.data == src1->data && e.n == n && e.buf) {
            return e.buf->get();
        }
    }

    uint16_t * dst_bf16 = nullptr;
    // Reuse an invalidated slot first if large enough (never outlives the graph)
    for (auto & e : entries) {
        if (!e.valid && e.buf && e.buf->actual_size >= n * sizeof(uint16_t)) {
            e.data = src1->data;
            e.n = n;
            e.valid = true;
            dst_bf16 = e.buf->get();
            break;
        }
    }
    if (!dst_bf16) {
        constexpr size_t kMaxEntries = 4;
        if (entries.size() >= kMaxEntries) {
            mmb_act_cache_entry & oldest = entries.front();
            if (oldest.buf && oldest.buf->actual_size >= n * sizeof(uint16_t)) {
                mmb_act_cache_entry reused = std::move(oldest);
                entries.erase(entries.begin());
                reused.data = src1->data;
                reused.n = n;
                reused.valid = true;
                dst_bf16 = reused.buf->get();
                entries.push_back(std::move(reused));
            } else {
                entries.erase(entries.begin());
            }
        }
        if (!dst_bf16) {
            mmb_act_cache_entry e;
            e.data = src1->data;
            e.n = n;
            e.valid = true;
            e.buf = std::make_unique<ggml_cuda_pool_alloc<uint16_t>>(ctx.pool(), n);
            dst_bf16 = e.buf->get();
            entries.push_back(std::move(e));
        }
    }

    mmb_cvt_f32_bf16<<<(unsigned)((n / 8 + 255) / 256), 256, 0, stream>>>((const float *) src1->data, dst_bf16, n);
    return dst_bf16;
}

} // namespace

void ggml_cuda_mmb_begin_graph(ggml_backend_cuda_context & ctx) {
    if (auto * st = mmb_state_get(ctx)) {
        for (auto & e : st->entries) {
            e.valid = false;
        }
    }
}

void ggml_cuda_mmb_invalidate_range(ggml_backend_cuda_context & ctx, const void * ptr, size_t bytes) {
    auto * st = mmb_state_get(ctx);
    if (!st || !ptr || bytes == 0) {
        return;
    }
    const uintptr_t w0 = (uintptr_t) ptr;
    const uintptr_t w1 = w0 + bytes;
    for (auto & e : st->entries) {
        if (!e.valid || !e.data) {
            continue;
        }
        const uintptr_t a0 = (uintptr_t) e.data;
        const uintptr_t a1 = a0 + e.n * sizeof(float);
        if (w0 < a1 && a0 < w1) {
            e.valid = false;
        }
    }
}

void ggml_cuda_mmb_end_graph(ggml_backend_cuda_context & ctx) {
    auto * st = mmb_state_get(ctx);
    if (!st) {
        return;
    }
    while (!st->entries.empty()) {
        st->entries.pop_back();
    }
}

void ggml_cuda_mmb_destroy_ctx(ggml_backend_cuda_context & ctx) {
    auto * st = mmb_state_get(ctx);
    if (!st) {
        return;
    }
    while (!st->entries.empty()) {
        st->entries.pop_back();
    }
    delete st;
    ctx.rdna3_mmb_state = nullptr;
}

bool ggml_cuda_mmb_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!mmb_enabled() || !src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if ((((uintptr_t) src1->data & 15u) != 0) || (((uintptr_t) dst->data & 15u) != 0)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (!mmb_wtype_supported(src0->type)) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K % 64 != 0 || src1->ne[0] != K || dst->ne[0] != M) {
        return false;
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
         src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ3_S ||
         src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ2_XS ||
         src0->type == GGML_TYPE_IQ2_XXS) && K % 256 != 0) {
        return false;
    }
    if (T < mmb_min_t() || T > INT32_MAX / 4) {
        return false;
    }
    return ggml_nrows(dst) == T;
}

void ggml_cuda_mul_mat_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);

    {
        static const int lg = mmb_env_flag("GGML_RDNA3_MMB_LOG", 0);
        if (lg) {
            static unsigned cnt = 0;
            if (cnt++ < 80) {
                std::fprintf(stderr, "MMB_DENSE %s type=%s M=%d K=%d T=%d\n",
                    src0->name, ggml_type_name(src0->type), M, K, T);
            }
        }
    }

    const size_t n_act = (size_t) K * (size_t) T;
    const uint16_t * xhp = mmb_bf16_activation(ctx, src1, n_act, stream);
    const uint8_t * W = (const uint8_t *) src0->data;
    float * D = (float *) dst->data;
    uint16_t * Dh = nullptr;
    const bool store_f32 = true;

    // On RDNA3_0 (gfx1100): big_q4k_only = 1 (128x256 only for Q4_K, 128x128 non-spilling for all other types).
    const bool big = (src0->type == GGML_TYPE_Q4_K) && (M >= 4096 && K >= 2048);
    const dim3 grid((M + 127) / 128, big ? (T + 255) / 256 : (T + 127) / 128);

    switch ((int) src0->type) {
        case GGML_TYPE_IQ4_NL:
            if (big) mmb_dense_kernel<128, 256, 64, 64,  0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            else     mmb_dense_kernel<128, 128, 32, 64,  0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q8_0:
            mmb_dense_kernel<128, 128, 32, 64,  1><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q4_K:
            if (big) mmb_dense_kernel<128, 256, 64, 64,  3><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            else     mmb_dense_kernel<128, 128, 32, 64,  3><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q5_1:
            mmb_dense_kernel<128, 128, 32, 64,  4><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_IQ3_S:
            mmb_dense_kernel<128, 128, 32, 64,  5><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q5_K:
            mmb_dense_kernel<128, 128, 32, 64,  6><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q6_K:
            mmb_dense_kernel<128, 128, 32, 64,  7><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_IQ4_XS:
            mmb_dense_kernel<128, 128, 32, 64,  8><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q3_K:
            mmb_dense_kernel<128, 128, 32, 64,  9><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_IQ3_XXS:
            mmb_dense_kernel<128, 128, 32, 64, 10><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q4_0:
            mmb_dense_kernel<128, 128, 32, 64, 11><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q4_1:
            mmb_dense_kernel<128, 128, 32, 64, 12><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_Q5_0:
            mmb_dense_kernel<128, 128, 32, 64, 13><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_MXFP4:
            if (mmb_fp4_perm()) mmb_dense_kernel<128, 128, 32, 64, 14><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            else                mmb_dense_kernel<128, 128, 32, 64, 20><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_NVFP4:
            if (mmb_fp4_perm()) mmb_dense_kernel<128, 128, 32, 64, 15><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            else                mmb_dense_kernel<128, 128, 32, 64, 19><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_IQ2_S:
            mmb_dense_kernel<128, 128, 32, 64, 16><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_IQ2_XS:
            mmb_dense_kernel<128, 128, 32, 64, 17><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        case GGML_TYPE_IQ2_XXS:
            mmb_dense_kernel<128, 128, 32, 64, 18><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
        default: // GGML_TYPE_BF16
            mmb_dense_kernel<128, 128, 32, 64,  2><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif // GGML_USE_HIP && __HIP_PLATFORM_AMD__
