#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "unary.cuh"
#include "rdna3-kacq.cuh"
#include "convert.cuh"

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_relu_sqr(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return roundf(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[i])));
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel<op, T>, launch_params, x, dst, k);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    int64_t rem = i;
    const int64_t i0 = rem % ne00; rem /= ne00;
    const int64_t i1 = rem % ne01; rem /= ne01;
    const int64_t i2 = rem % ne02;
    const int64_t i3 = rem / ne02;
    const size_t src_byte_offset = i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const size_t dst_byte_offset = i0 * nb0  + i1 * nb1  + i2 * nb2  + i3 * nb3;
    const T * src_ptr = (const T *)((const char *)x   + src_byte_offset);
          T * dst_ptr = (      T *)((      char *)dst + dst_byte_offset);

    ggml_cuda_pdl_sync();
    *dst_ptr = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(*src_ptr)));
}

template <float (*op)(float), typename T>
static void unary_cuda_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_strided<op, T>, launch_params,
        x, dst, k, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), stream);
        } else {
            unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream);
        }
    } else {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda_strided<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda_strided<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else {
            unary_cuda_strided<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        }
    }
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_neg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_neg>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

void ggml_cuda_op_gelu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu>(ctx, dst);
}

void ggml_cuda_op_gelu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_gelu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_quick>(ctx, dst);
}

#ifdef GGML_USE_HIP
static __global__ __launch_bounds__(256) void rdna3_silu_q8_256(
        const float * __restrict__ x,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out,
        const int64_t s01) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int tok  = blockIdx.x;

    const float val = x[int64_t(tok) * s01 + tid];
    const float y   = val / (1.0f + expf(-val));
    dst[int64_t(tok) * 256 + tid] = y;

    float amax = fabsf(y);
    amax = warp_reduce_max<32>(amax);
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(y / d);
    const int qsum = warp_reduce_sum<32, true>((int) q);

    const int blk = tok * 16 + (tid >> 5);
    q8_out[blk].qs[lane] = q;
    if (lane == 0) {
        q8_out[blk].ds = make_half2(d, d * qsum);
    }

    const int pad_blk = tok * 16 + 8 + (tid >> 5);
    q8_out[pad_blk].qs[lane] = 0;
    if (lane == 0) {
        q8_out[pad_blk].ds = make_half2(__float2half(0.0f), __float2half(0.0f));
    }
}

static __global__ __launch_bounds__(256) void rdna3_scale_silu_q8_256(
        const float * src,
        float * scale_dst,
        float * silu_dst,
        block_q8_1 * __restrict__ q8_out,
        const int64_t s01,
        const int64_t sd1,
        const int n_tail,
        const float scale) {
    GGML_RDNA3_KACQ();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int tok  = blockIdx.x;

    const float val = src[int64_t(tok) * s01 + tid] * scale;
    const float y   = val / (1.0f + expf(-val));
    silu_dst[int64_t(tok) * 256 + tid] = y;

    if (scale_dst != nullptr) {
        scale_dst[int64_t(tok) * sd1 + tid] = val;
        if (tid < n_tail) {
            scale_dst[int64_t(tok) * sd1 + 256 + tid] = src[int64_t(tok) * s01 + 256 + tid] * scale;
        }
    }

    if (q8_out != nullptr) {
        float amax = fabsf(y);
        amax = warp_reduce_max<32>(amax);
        const float d = amax / 127.0f;
        const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(y / d);
        const int qsum = warp_reduce_sum<32, true>((int) q);

        const int blk = tok * 16 + (tid >> 5);
        q8_out[blk].qs[lane] = q;
        if (lane == 0) {
            q8_out[blk].ds = make_half2(d, d * qsum);
        }

        const int pad_blk = tok * 16 + 8 + (tid >> 5);
        q8_out[pad_blk].qs[lane] = 0;
        if (lane == 0) {
            q8_out[pad_blk].ds = make_half2(__float2half(0.0f), __float2half(0.0f));
        }
    }
}

void ggml_cuda_op_scale_silu_q8_256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_tensor * scale_dst,
        ggml_tensor * silu_dst,
        float scale) {
    block_q8_1 * q8_ptr = nullptr;
    if (ctx.rdna3_cache.enabled) {
        if (scale_dst != nullptr) {
            ctx.rdna3_cache.invalidate_range(scale_dst->data, ggml_nbytes(scale_dst));
        }
        ctx.rdna3_cache.invalidate_range(silu_dst->data, ggml_nbytes(silu_dst));
        const size_t q8_bytes = size_t(silu_dst->ne[1]) * 16 * sizeof(block_q8_1);
        if (char * slot = ctx.rdna3_cache.allocate(
                silu_dst->data, ggml_nbytes(silu_dst), 256, silu_dst->ne[1], silu_dst->nb[1], uint8_t(0), q8_bytes)) {
            q8_ptr = reinterpret_cast<block_q8_1 *>(slot);
        }
    }
    const int64_t s01 = src->nb[1] / sizeof(float);
    const int64_t sd1 = scale_dst ? (scale_dst->nb[1] / sizeof(float)) : 0;
    const int n_tail  = scale_dst ? int(scale_dst->ne[0] - 256) : 0;
    rdna3_scale_silu_q8_256<<<dim3(int(silu_dst->ne[1])), 256, 0, ctx.stream()>>>(
        static_cast<const float *>(src->data),
        scale_dst ? static_cast<float *>(scale_dst->data) : nullptr,
        static_cast<float *>(silu_dst->data),
        q8_ptr, s01, sd1, n_tail, scale);
}

static __global__ __launch_bounds__(512) void rdna3_silu_mul_q8_512(
        const float * __restrict__ u,
        const float * __restrict__ o,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out,
        const int64_t su1,
        const int64_t so1) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int tok  = blockIdx.x;

    const float uv = u[int64_t(tok) * su1 + tid];
    const float ov = o[int64_t(tok) * so1 + tid];
    const float y  = (uv / (1.0f + expf(-uv))) * ov;
    dst[int64_t(tok) * 512 + tid] = y;

    float amax = fabsf(y);
    amax = warp_reduce_max<32>(amax);
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(y / d);
    const int qsum = warp_reduce_sum<32, true>((int) q);

    const int blk = tok * 16 + (tid >> 5);
    q8_out[blk].qs[lane] = q;
    if (lane == 0) {
        q8_out[blk].ds = make_half2(d, d * qsum);
    }
}
#endif

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    if (ctx.rdna3_cache.enabled) {
        ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
        const ggml_tensor * src0 = dst->src[0];
        if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_RDNA3 &&
                src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src0->ne[0] == 256 && src0->ne[1] >= 1 && src0->ne[1] <= 8 &&
                src0->ne[2] == 1 && src0->ne[3] == 1 &&
                src0->nb[0] == sizeof(float) && ggml_is_contiguous(dst)) {
            const size_t q8_bytes = size_t(dst->ne[1]) * 16 * sizeof(block_q8_1);
            if (char * slot = ctx.rdna3_cache.allocate(
                    dst->data, ggml_nbytes(dst), 256, dst->ne[1], dst->nb[1], uint8_t(0), q8_bytes)) {
                rdna3_silu_q8_256<<<dim3(int(dst->ne[1])), 256, 0, ctx.stream()>>>(
                    static_cast<const float *>(src0->data),
                    static_cast<float *>(dst->data),
                    reinterpret_cast<block_q8_1 *>(slot),
                    src0->nb[1] / sizeof(float));
                return;
            }
        }
    }
#endif
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_relu>(ctx, dst);
}

#ifdef GGML_USE_HIP
static __global__ __launch_bounds__(256) void rdna3_shgate_sigmoid_f32(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        const int64_t ne00_4,
        const int64_t nb1_f32) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 * w4 = reinterpret_cast<const float4 *>(w);
    const float4 * x4 = reinterpret_cast<const float4 *>(x + tok * nb1_f32);

    float sum = 0.0f;
    for (int64_t i = tid; i < ne00_4; i += 256) {
        const float4 wv = w4[i];
        const float4 xv = x4[i];
        sum = __fmaf_rn(wv.x, xv.x, sum);
        sum = __fmaf_rn(wv.y, xv.y, sum);
        sum = __fmaf_rn(wv.z, xv.z, sum);
        sum = __fmaf_rn(wv.w, xv.w, sum);
    }

    sum = warp_reduce_sum<32>(sum);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum<8>(v);
        if (lane == 0) {
            dst[tok] = 1.0f / (1.0f + expf(-v));
        }
    }
}
#endif

void ggml_cuda_op_shgate_sigmoid_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_node, ggml_tensor * sig_node) {
#ifdef GGML_USE_HIP
    const ggml_tensor * w = mm_node->src[0];
    const ggml_tensor * x = mm_node->src[1];
    ctx.rdna3_cache.invalidate_range(sig_node->data, ggml_nbytes(sig_node));
    rdna3_shgate_sigmoid_f32<<<dim3(int(x->ne[1])), 256, 0, ctx.stream()>>>(
        static_cast<const float *>(w->data),
        static_cast<const float *>(x->data),
        static_cast<float *>(sig_node->data),
        w->ne[0] / 4,
        x->nb[1] / sizeof(float));
#else
    GGML_UNUSED_VARS(ctx, mm_node, sig_node);
#endif
}

#ifdef GGML_USE_HIP
__launch_bounds__(256, 4)
static __global__ void rdna3_shgate_sigmoid_mul_add_f32(
        const float * __restrict__ w,
        const float * x,
        const float * shexp,
        const float * moe,
        float * dst,
        const int64_t ne00_4,
        const int64_t x_nb1_f32,
        const int64_t shexp_nb1_f32,
        const int64_t moe_nb1_f32,
        const int64_t dst_nb1_f32) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 * w4 = reinterpret_cast<const float4 *>(w);
    const float4 * x4 = reinterpret_cast<const float4 *>(x + tok * x_nb1_f32);

    float sum = 0.0f;
    for (int64_t i = tid; i < ne00_4; i += 256) {
        const float4 wv = w4[i];
        const float4 xv = x4[i];
        sum = __fmaf_rn(wv.x, xv.x, sum);
        sum = __fmaf_rn(wv.y, xv.y, sum);
        sum = __fmaf_rn(wv.z, xv.z, sum);
        sum = __fmaf_rn(wv.w, xv.w, sum);
    }

    sum = warp_reduce_sum<32>(sum);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum<8>(v);
        if (lane == 0) {
            smem[0] = 1.0f / (1.0f + expf(-v));
        }
    }
    __syncthreads();

    const float g = smem[0];
    const float4 * s4 = reinterpret_cast<const float4 *>(shexp + tok * shexp_nb1_f32);
    const float4 * m4 = reinterpret_cast<const float4 *>(moe   + tok * moe_nb1_f32);
    float4 *       d4 = reinterpret_cast<float4 *>(dst         + tok * dst_nb1_f32);
    for (int64_t i = tid; i < ne00_4; i += 256) {
        const float4 sv = s4[i];
        const float4 mv = m4[i];
        float4 out;
        out.x = __fadd_rn(mv.x, __fmul_rn(sv.x, g));
        out.y = __fadd_rn(mv.y, __fmul_rn(sv.y, g));
        out.z = __fadd_rn(mv.z, __fmul_rn(sv.z, g));
        out.w = __fadd_rn(mv.w, __fmul_rn(sv.w, g));
        d4[i] = out;
    }
}
#endif

void ggml_cuda_op_shgate_sigmoid_mul_add_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_node,
        const ggml_tensor * shexp,
        const ggml_tensor * moe,
        ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    const ggml_tensor * w = mm_node->src[0];
    const ggml_tensor * x = mm_node->src[1];
    ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
    rdna3_shgate_sigmoid_mul_add_f32<<<dim3(int(x->ne[1])), 256, 0, ctx.stream()>>>(
        static_cast<const float *>(w->data),
        static_cast<const float *>(x->data),
        static_cast<const float *>(shexp->data),
        static_cast<const float *>(moe->data),
        static_cast<float *>(dst->data),
        w->ne[0] / 4,
        x->nb[1] / sizeof(float),
        shexp->nb[1] / sizeof(float),
        moe->nb[1] / sizeof(float),
        dst->nb[1] / sizeof(float));
#else
    GGML_UNUSED_VARS(ctx, mm_node, shexp, moe, dst);
#endif
}

#ifdef GGML_USE_HIP
template <bool emit_q8 = false>
__launch_bounds__(256, 4)
static __global__ void rdna3_dflash2_conv_k2_f32(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out,
        const int H,
        const int n_tokens,
        const int block_size,
        const int group_size,
        const int n_groups,
        const int side) {
    GGML_RDNA3_KACQ();
    const int h   = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (h >= H || tok >= n_tokens) {
        return;
    }
    const int t = tok % block_size;
    const int g = h / group_size;
    const float * dyn_tok  = dynamic + (size_t) tok * (4 * n_groups) + (size_t) side * (2 * n_groups);
    const float * base_s   = base    + (size_t) side * (2 * H);

    const float w0 = dyn_tok[g] + base_s[h];
    float acc = hidden[(size_t) tok * H + h] * w0;
    if (t > 0) {
        const float w1 = dyn_tok[n_groups + g] + base_s[H + h];
        acc += hidden[(size_t) (tok - 1) * H + h] * w1;
    }
    dst[(size_t) tok * H + h] = acc;

    if constexpr (emit_q8) {
        const int lane = threadIdx.x & 31;
        const float  amax = warp_reduce_max<32>(fabsf(acc));
        const float  d    = amax / 127.0f;
        const int8_t q    = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(acc / d);
        const int    qsum = warp_reduce_sum<32, true>((int) q);
        const int64_t blk = (int64_t) tok * (H / QK8_1) + (h >> 5);
        q8_out[blk].qs[lane] = q;
        if (lane == 0) {
            q8_out[blk].ds = make_half2(d, d * qsum);
        }
    } else {
        GGML_UNUSED(q8_out);
    }
}
#endif

void ggml_cuda_op_dflash2_conv_k2_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * dynamic,
        const ggml_tensor * base,
        ggml_tensor * dst,
        int64_t block_size,
        int64_t group_size,
        int side) {
#ifdef GGML_USE_HIP
    const int H        = (int) hidden->ne[0];
    const int n_tokens = (int) hidden->ne[1];
    const int n_groups = (int) (H / group_size);
    ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
    const dim3 grid((H + 255) / 256, n_tokens);
    static const bool draft_q8_en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_DRAFT_Q8");
        return s && s[0] != '0';
    }();
    if (draft_q8_en && side == 0 && ctx.rdna3_cache.enabled &&
        n_tokens >= 1 && n_tokens <= 8 && (H % MATRIX_ROW_PADDING) == 0 &&
        GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[ctx.device].cc)) {
        const size_t q8_bytes = size_t(n_tokens) * size_t(H / QK8_1) * sizeof(block_q8_1);
        if (char * slot = ctx.rdna3_cache.allocate(
                dst->data, ggml_nbytes(dst), H, n_tokens,
                size_t(H) * sizeof(float), uint8_t(0), q8_bytes)) {
            rdna3_dflash2_conv_k2_f32<true><<<grid, 256, 0, ctx.stream()>>>(
                static_cast<const float *>(hidden->data),
                static_cast<const float *>(dynamic->data),
                static_cast<const float *>(base->data),
                static_cast<float *>(dst->data),
                reinterpret_cast<block_q8_1 *>(slot),
                H, n_tokens, (int) block_size, (int) group_size, n_groups, side);
            return;
        }
    }
    rdna3_dflash2_conv_k2_f32<false><<<grid, 256, 0, ctx.stream()>>>(
        static_cast<const float *>(hidden->data),
        static_cast<const float *>(dynamic->data),
        static_cast<const float *>(base->data),
        static_cast<float *>(dst->data),
        nullptr,
        H, n_tokens, (int) block_size, (int) group_size, n_groups, side);
#else
    GGML_UNUSED_VARS(ctx, hidden, dynamic, base, dst, block_size, group_size, side);
#endif
}

#ifdef GGML_USE_HIP
template <bool emit_q8>
static __global__ __launch_bounds__(512) void rdna3_dflash2_conv_k2_add_rms_mul_q8_2048(
        const float4 * __restrict__ hidden4,
        const float  * __restrict__ dynamic,
        const float4 * __restrict__ base4,
        const float4 * __restrict__ res4,
        const float4 * __restrict__ norm_w4,
        float4       * __restrict__ add_dst4,
        float4       * __restrict__ mul_dst4,
        block_q8_1   * __restrict__ q8_out,
        const int block_size,
        const int group_size,
        const int n_groups,
        const int side,
        const float eps) {
    GGML_RDNA3_KACQ();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int tok  = blockIdx.x;

    const int64_t row_off = int64_t(tok) * 512;
    const int t = tok % block_size;
    const int g = (tid * 4) / group_size;

    const float  * dyn_tok = dynamic + (size_t) tok * (4 * n_groups) + (size_t) side * (2 * n_groups);
    const float4 * base_s0 = base4   + (size_t) side * 1024;

    const float  d0 = dyn_tok[g];
    const float4 b0 = base_s0[tid];
    const float4 h0 = hidden4[row_off + tid];

    float c0 = h0.x * (d0 + b0.x);
    float c1 = h0.y * (d0 + b0.y);
    float c2 = h0.z * (d0 + b0.z);
    float c3 = h0.w * (d0 + b0.w);

    if (t > 0) {
        const float  d1 = dyn_tok[n_groups + g];
        const float4 b1 = base_s0[512 + tid];
        const float4 h1 = hidden4[row_off - 512 + tid];
        c0 += h1.x * (d1 + b1.x);
        c1 += h1.y * (d1 + b1.y);
        c2 += h1.z * (d1 + b1.z);
        c3 += h1.w * (d1 + b1.w);
    }

    const float4 vr = res4[row_off + tid];
    const float4 vx = make_float4(vr.x + c0, vr.y + c1, vr.z + c2, vr.w + c3);
    add_dst4[row_off + tid] = vx;

    float sq = vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
    sq = warp_reduce_sum<32>(sq);

    __shared__ float smem[16];
    __shared__ float s_scale;
    if (lane == 0) {
        smem[wave] = sq;
    }
    __syncthreads();

    if (wave == 0) {
        float sum = (lane < 16) ? smem[lane] : 0.0f;
        sum = warp_reduce_sum<32>(sum);
        if (lane == 0) {
            s_scale = rsqrtf(sum / 2048.0f + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_scale;
    const float4 vw = norm_w4[tid];
    const float4 vy = make_float4(vx.x * inv_rms * vw.x, vx.y * inv_rms * vw.y,
                                  vx.z * inv_rms * vw.z, vx.w * inv_rms * vw.w);
    mul_dst4[row_off + tid] = vy;

    if constexpr (emit_q8) {
        float amax = fmaxf(fmaxf(fabsf(vy.x), fabsf(vy.y)), fmaxf(fabsf(vy.z), fabsf(vy.w)));
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffULL, amax, mask, 32));
        }
        const float d = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(vy.x / d);
        const int8_t q1 = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(vy.y / d);
        const int8_t q2 = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(vy.z / d);
        const int8_t q3 = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(vy.w / d);
        int qsum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            qsum += __shfl_xor_sync(0xffffffffULL, qsum, mask, 32);
        }
        const int sub_lane    = tid & 7;
        const int64_t blk_idx = int64_t(tok) * 64 + (tid >> 3);
        q8_out[blk_idx].qs[sub_lane * 4 + 0] = q0;
        q8_out[blk_idx].qs[sub_lane * 4 + 1] = q1;
        q8_out[blk_idx].qs[sub_lane * 4 + 2] = q2;
        q8_out[blk_idx].qs[sub_lane * 4 + 3] = q3;
        if (sub_lane == 0) {
            q8_out[blk_idx].ds = make_half2(d, d * qsum);
        }
    } else {
        GGML_UNUSED(q8_out);
    }
}
#endif

void ggml_cuda_op_dflash2_conv_k2_add_rms_mul_q8_2048(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * dynamic,
        const ggml_tensor * base,
        const ggml_tensor * residual,
        const ggml_tensor * norm_w,
        ggml_tensor * add_dst,
        ggml_tensor * mul_dst,
        int64_t block_size,
        int64_t group_size,
        int side,
        float eps) {
#ifdef GGML_USE_HIP
    const int n_tokens = (int) hidden->ne[1];
    const int n_groups = (int) (2048 / group_size);
    ctx.rdna3_cache.invalidate_range(add_dst->data, ggml_nbytes(add_dst));
    ctx.rdna3_cache.invalidate_range(mul_dst->data, ggml_nbytes(mul_dst));
    const dim3 grid(n_tokens, 1, 1);
    if (ctx.rdna3_cache.enabled && n_tokens >= 1 && n_tokens <= 8) {
        const size_t q8_bytes = size_t(n_tokens) * 64 * sizeof(block_q8_1);
        if (char * slot = ctx.rdna3_cache.allocate(
                mul_dst->data, ggml_nbytes(mul_dst), 2048, n_tokens,
                2048 * sizeof(float), uint8_t(0), q8_bytes)) {
            rdna3_dflash2_conv_k2_add_rms_mul_q8_2048<true><<<grid, 512, 0, ctx.stream()>>>(
                static_cast<const float4 *>(hidden->data),
                static_cast<const float *>(dynamic->data),
                static_cast<const float4 *>(base->data),
                static_cast<const float4 *>(residual->data),
                static_cast<const float4 *>(norm_w->data),
                static_cast<float4 *>(add_dst->data),
                static_cast<float4 *>(mul_dst->data),
                reinterpret_cast<block_q8_1 *>(slot),
                (int) block_size, (int) group_size, n_groups, side, eps);
            return;
        }
    }
    rdna3_dflash2_conv_k2_add_rms_mul_q8_2048<false><<<grid, 512, 0, ctx.stream()>>>(
        static_cast<const float4 *>(hidden->data),
        static_cast<const float *>(dynamic->data),
        static_cast<const float4 *>(base->data),
        static_cast<const float4 *>(residual->data),
        static_cast<const float4 *>(norm_w->data),
        static_cast<float4 *>(add_dst->data),
        static_cast<float4 *>(mul_dst->data),
        nullptr,
        (int) block_size, (int) group_size, n_groups, side, eps);
#else
    GGML_UNUSED_VARS(ctx, hidden, dynamic, base, residual, norm_w, add_dst, mul_dst, block_size, group_size, side, eps);
#endif
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_hardsigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardsigmoid>(ctx, dst);
}

void ggml_cuda_op_hardswish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardswish>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqr>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_sin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sin>(ctx, dst);
}

void ggml_cuda_op_cos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_cos>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_elu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_elu>(ctx, dst);
}

void ggml_cuda_op_floor(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_floor>(ctx, dst);
}

void ggml_cuda_op_ceil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_ceil>(ctx, dst);
}

void ggml_cuda_op_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_round>(ctx, dst);
}

void ggml_cuda_op_trunc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_trunc>(ctx, dst);
}

void ggml_cuda_op_expm1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_expm1>(ctx, dst);
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[j0])) * ggml_cuda_cast<float>(g[j1]));
}

template <float (*op)(float), typename T>
static void unary_gated_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_gated_op_kernel<op, T>, launch_params, x, g, dst, k, n, o0, o1);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        nv_bfloat16 * src0_p = (nv_bfloat16 *) src0_d;
        nv_bfloat16 * src1_p = (nv_bfloat16 *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (nv_bfloat16 *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(nv_bfloat16), src1_o / sizeof(nv_bfloat16), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream);
    }
}

void ggml_cuda_op_reglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_relu>(ctx, dst);
}

void ggml_cuda_op_geglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu>(ctx, dst);
}

#ifdef GGML_USE_HIP
// Package 3D-3: Fused SWIGLU + Q8_1 cache emission (eliminates 40 quantize_q8_1 launches/step on shared expert FFN)
static __global__ __launch_bounds__(32) void rdna3_swiglu_q8_f32(
        const float * __restrict__ x,
        const float * __restrict__ g,
        float       * __restrict__ dst,
        block_q8_1  * __restrict__ q8_out,
        const int64_t nc,
        const int64_t o0,
        const int64_t o1) {
    GGML_RDNA3_KACQ();
    const int64_t blk  = blockIdx.x;
    const int64_t tok  = blockIdx.y;
    const int32_t lane = threadIdx.x; // 0..31
    const int64_t col  = blk * 32 + lane;

    const float y = op_silu(x[tok * o0 + col]) * g[tok * o1 + col];
    dst[tok * nc + col] = y;

    // Bit-exact match with quantize_q8_1
    const float  amax = warp_reduce_max<32>(fabsf(y));
    const float  d    = amax / 127.0f;
    const int8_t q    = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(y / d);
    const int    sum  = warp_reduce_sum<32, true>((int) q);
    const int64_t qb  = tok * (nc / 32) + blk;
    q8_out[qb].qs[lane] = q;
    if (lane == 0) {
        q8_out[qb].ds = make_half2(d, d * sum);
    }
}
#endif

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    static const bool swiglu_q8_en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_SWIGLU_Q8");
        return !s || s[0] != '0';
    }();
    if (ctx.rdna3_cache.enabled) {
        ctx.rdna3_cache.invalidate_range(dst->data, ggml_nbytes(dst));
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * src1 = dst->src[1];
        const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
        const int64_t nt = dst->ne[1];
        if (swiglu_q8_en && GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
            src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && (!src1 || src1->type == GGML_TYPE_F32) &&
            dst->ne[2] == 1 && dst->ne[3] == 1 && nt >= 1 && nt <= 8 &&
            (nc % MATRIX_ROW_PADDING) == 0 && ggml_is_contiguous_1(src0) && ggml_is_contiguous(dst) &&
            (!src1 || ggml_is_contiguous_1(src1))) {
            const size_t q8_bytes = size_t(nt) * size_t(nc / QK8_1) * sizeof(block_q8_1);
            if (char * slot = ctx.rdna3_cache.allocate(
                    dst->data, ggml_nbytes(dst), nc, nt, size_t(nc) * sizeof(float), uint8_t(0), q8_bytes)) {
                const float * src0_p = (const float *) src0->data;
                const float * src1_p = (const float *) (src1 ? src1->data : src0->data);
                const int64_t o0 = src0->nb[1] / sizeof(float);
                const int64_t o1 = (src1 ? src1->nb[1] : src0->nb[1]) / sizeof(float);
                const int32_t swapped = ((const int32_t *) dst->op_params)[1];
                if (!src1) {
                    src0_p += swapped ? nc : 0;
                    src1_p += swapped ? 0 : nc;
                }
                rdna3_swiglu_q8_f32<<<dim3((uint32_t)(nc / 32), (uint32_t) nt), 32, 0, ctx.stream()>>>(
                    src0_p, src1_p, (float *) dst->data, reinterpret_cast<block_q8_1 *>(slot), nc, o0, o1);
                return;
            }
        }
    }
#endif
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_geglu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_quick>(ctx, dst);
}

// swiglu_oai

template <typename T>
static __global__ void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float alpha, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_cuda_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float alpha, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_oai_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1, alpha, limit);
}

void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    //const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    float * src0_p = (float *) src0_d;
    float * src1_p = (float *) src1_d;

    if (!src1) {
        src0_p += swapped ? nc : 0;
        src1_p += swapped ? 0 : nc;
    }

    swiglu_oai_cuda(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), alpha, limit, stream);
}

// swiglu_clamp

template <typename T>
static __global__ void swiglu_clamp_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_swiglu_clamp_single((float) gate[j0], (float) up[j1], limit);
}

template <typename T>
static void swiglu_clamp_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_clamp_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, limit);
}

void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float limit = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */

template <typename T>
static __global__ void xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float xi = ggml_cuda_cast<float>(x[i]);

    const float gate_pos = (xi > 0.0f);
    const float y_pos = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = fminf(xi, eps);
    const float y_neg = (expm1f(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;

    dst[i] = ggml_cuda_cast<T>(out);
}

template <typename T>
static void xielu_cuda(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_XIELU_BLOCK_SIZE) / CUDA_XIELU_BLOCK_SIZE;
    xielu_kernel<<<num_blocks, CUDA_XIELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, alpha_n, alpha_p, beta, eps);
}

void ggml_cuda_op_xielu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);

    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);

    if (src0->type == GGML_TYPE_F16) {
        xielu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        xielu_cuda((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else {
        xielu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    }
}



/* silu_back */

static __device__ __forceinline__ float op_silu_back(float grad, float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return grad * s * (1.0f + x * (1.0f - s));
}

template <class T>
static __global__ void silu_back_kernel(const T * grad, const T * xf, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_silu_back((float)grad[i], (float)xf[i]);
}

template <class T>
static void silu_back_cuda(const T * grad, const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SILU_BACK_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE;
    silu_back_kernel<<<num_blocks, CUDA_SILU_BACK_BLOCK_SIZE, 0, stream>>>(grad, x, dst, k);
}

void ggml_cuda_op_silu_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // input from forward pass
    const ggml_tensor * src1 = dst->src[1]; // grads of forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        silu_back_cuda((const half *)src0_d, (const half *)src1_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        silu_back_cuda((const float*)src0_d, (const float*)src1_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

/* leaky relu */

static __device__ __forceinline__ float op_leaky_relu(float x, const float negative_slope) {
    return fmaxf(x, 0) + fminf(x, 0.0f) * negative_slope;
}

template <class T>
static __global__ void leaky_relu_kernel(const T * x, T * dst, const int k, const float negative_slope) {
    const int i  = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_leaky_relu((float)x[i], negative_slope);
}

template <class T>
static void leaky_relu_cuda(const T * x, T * dst, const int k, const float negative_slope, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_RELU_BLOCK_SIZE - 1) / CUDA_RELU_BLOCK_SIZE;
    leaky_relu_kernel<<<num_blocks, CUDA_RELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, negative_slope);
}

void ggml_cuda_op_leaky_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F16) {
        leaky_relu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), negative_slope, stream);
    } else {
        leaky_relu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), negative_slope, stream);
    }
}

/* fused unary + mul */

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // Output goes to mul_node->data

    const ggml_tensor * unary_src = unary_node->src[0];  // input to the unary op
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(unary_src));
    GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
    GGML_ASSERT(ggml_is_contiguous_1(other_src));
    GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
    GGML_ASSERT(ggml_are_same_shape(unary_src, other_src));

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16 || unary_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(unary_src->type == other_src->type);
    GGML_ASSERT(unary_src->type == mul_node->type);

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = other_src->nb[1];

    if (unary_src->type == GGML_TYPE_F16) {
        unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                             (half *) mul_node->data, k, nc,
                             unary_stride / sizeof(half), other_stride / sizeof(half), stream);
    } else if (unary_src->type == GGML_TYPE_BF16) {
        unary_gated_cuda<op>((const nv_bfloat16 *) unary_src->data, (const nv_bfloat16 *) other_src->data,
                             (nv_bfloat16 *) mul_node->data, k, nc,
                             unary_stride / sizeof(nv_bfloat16), other_stride / sizeof(nv_bfloat16), stream);
    } else {
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream);
    }
}

void ggml_cuda_op_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
#ifdef GGML_USE_HIP
            if (ctx.rdna3_cache.enabled) {
                ctx.rdna3_cache.invalidate_range(mul_node->data, ggml_nbytes(mul_node));
                const ggml_tensor * unary_src = unary_node->src[0];
                const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
                if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_RDNA3 &&
                        unary_src->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 &&
                        mul_node->type == GGML_TYPE_F32 &&
                        mul_node->ne[0] == 512 && mul_node->ne[1] >= 1 && mul_node->ne[1] <= 8 &&
                        mul_node->ne[2] == 1 && mul_node->ne[3] == 1 &&
                        ggml_is_contiguous_1(unary_src) && unary_src->nb[0] == sizeof(float) &&
                        ggml_is_contiguous_1(other_src) && other_src->nb[0] == sizeof(float) &&
                        ggml_are_same_shape(unary_src, other_src) && ggml_is_contiguous(mul_node)) {
                    const size_t q8_bytes = size_t(mul_node->ne[1]) * 16 * sizeof(block_q8_1);
                    if (char * slot = ctx.rdna3_cache.allocate(
                            mul_node->data, ggml_nbytes(mul_node), 512, mul_node->ne[1], mul_node->nb[1], uint8_t(0), q8_bytes)) {
                        rdna3_silu_mul_q8_512<<<dim3(int(mul_node->ne[1])), 512, 0, ctx.stream()>>>(
                            static_cast<const float *>(unary_src->data),
                            static_cast<const float *>(other_src->data),
                            static_cast<float *>(mul_node->data),
                            reinterpret_cast<block_q8_1 *>(slot),
                            unary_src->nb[1] / sizeof(float),
                            other_src->nb[1] / sizeof(float));
                        return;
                    }
                }
            }
#endif
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused relu + sqr */

void ggml_cuda_op_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * relu_node, ggml_tensor * sqr_node) {
    const ggml_tensor * src = relu_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(src->type == sqr_node->type);

    const int k = ggml_nelements(src);
    if (src->type == GGML_TYPE_F16) {
        unary_cuda<op_relu_sqr>((const half *)src->data, (half *)sqr_node->data, k, stream);
    } else {
        unary_cuda<op_relu_sqr>((const float *)src->data, (float *)sqr_node->data, k, stream);
    }
}

static __global__ void sigmoid_mul_add_f32(
        const float * __restrict__ gate_in,
        const float * __restrict__ x,
        const float * __restrict__ resid,
        float * __restrict__ dst,
        const int64_t ne0,
        const int64_t nt) {
    const int64_t ir = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t nr = ne0 * nt;
    if (ir >= nr) {
        return;
    }
    const int64_t tok = ir / ne0;
    const float g = 1.0f / (1.0f + expf(-gate_in[tok]));
    dst[ir] = resid[ir] + x[ir] * g;
}

void ggml_cuda_op_sigmoid_mul_add(ggml_backend_cuda_context & ctx, ggml_tensor * sigmoid_node, ggml_tensor * mul_node, ggml_tensor * add_node) {
    const ggml_tensor * gate_in = sigmoid_node->src[0];
    const ggml_tensor * x       = (mul_node->src[0] == sigmoid_node) ? mul_node->src[1] : mul_node->src[0];
    const ggml_tensor * resid   = (add_node->src[0] == mul_node) ? add_node->src[1] : add_node->src[0];

    const int64_t ne0 = x->ne[0];
    const int64_t nt  = x->ne[1];
    const int64_t nr  = ne0 * nt;
    const int block_size = 256;
    const int64_t grid   = (nr + block_size - 1) / block_size;
    sigmoid_mul_add_f32<<<dim3(int(grid)), block_size, 0, ctx.stream()>>>(
        static_cast<const float *>(gate_in->data),
        static_cast<const float *>(x->data),
        static_cast<const float *>(resid->data),
        static_cast<float *>(add_node->data),
        ne0, nt);
}
