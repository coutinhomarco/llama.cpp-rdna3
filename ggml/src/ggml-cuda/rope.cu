#include "convert.cuh"
#include "rdna3-kacq.cuh"
#include "cpy-utils.cuh"
#include "dequantize.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/common-math.cuh"
#include "ggml.h"
#include "rope.cuh"

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        } else if constexpr (std::is_same_v<nv_bfloat16, D>) {
            const __align__(4) nv_bfloat16 v[2] = { ggml_cuda_cast<nv_bfloat16>(x0), ggml_cuda_cast<nv_bfloat16>(x1) };
            ggml_cuda_memcpy_1<sizeof(v)>(dst + idst, v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        store_coaelsced(ggml_cuda_cast<float>(x[ix + 0]), ggml_cuda_cast<float>(x[ix + 1]));
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + 1]);

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    ggml_cuda_pdl_lc();
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs/2 + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_multi(const T *            x,
                                  D *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int            n_offs,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope,
                                  const int64_t *      row_indices,
                                  const int            set_rows_stride,
                                  const bool           inplace) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0/2 + 0] = ggml_cuda_cast<D>(x[ix + i0/2 + 0]);
        dst[idst + i0/2 + 1] = ggml_cuda_cast<D>(x[ix + i0/2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[rope_mrope_pos_idx(iw, i2, ne02, sections, is_imrope)] * powf(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]        = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_offs/2 + n_dims/2] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_dims]);

    dst[idst + 0]      = ggml_cuda_cast<T>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_dims] = ggml_cuda_cast<T>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};

    if (freq_factors == nullptr) {
        ggml_cuda_kernel_launch(rope_neox<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        ggml_cuda_kernel_launch(rope_neox<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_multi_cuda(const T *            x,
                            D *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            n_offs,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            const int64_t *      row_indices,
                            const int            set_rows_stride,
                            const bool           inplace,
                            cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         fused_out = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    // fused_out is the SET_ROWS (ROPE+VIEW+SET_ROWS) or the CPY (ROPE+CPY) that takes the rope result, it is written instead of dst
    if (fused_out != nullptr) {
        GGML_ASSERT(forward);
        dst_d    = fused_out->data;
        dst_type = fused_out->type;
        if (fused_out->op == GGML_OP_SET_ROWS) {
            row_indices     = (const int64_t *) fused_out->src[1]->data;
            set_rows_stride = fused_out->nb[1] / ggml_type_size(fused_out->type);
        }
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS or ROPE+CPY), the fused output can have another type (dst_type), the dispatch below checks the type pairs
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    mrope_sections sections;

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = dst_d == src0->data;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_neox_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                        set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                   s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                   ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                   row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                  row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                 row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_multi_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                               s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                               ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                               row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                        row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                         s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                         ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                         row_indices, set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            rope_vision_cuda<forward>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_norm_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                        set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * out) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, out);
}

// fused RMS_NORM + MUL + ROPE (+ VIEW + SET_ROWS or + CPY)
// one block per row: block_reduce gives the norm scale, then each thread applies mul and rope to the elements it owns
template <int block_size, bool has_ff, typename T, typename D, bool supports_mrope>
static __global__ void rms_norm_mul_rope(
        const T * x, D * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope) {
    GGML_RDNA3_KACQ();
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc = x + sample*s03 + channel*s02 + row*s01;

            const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
            const float * mulc = mul + mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = ggml_cuda_cast<float>(xc[col]);
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float scale = rsqrtf(tmp/ncols + eps);

            int64_t idst = sample*s3 + channel*s2 + row*s1;
            if (set_rows_stride != 0) {
                idst = row*s1 + row_indices[channel]*set_rows_stride;
            }
            D * dstc = dst + idst;

            for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                int ix0;
                int ix1;
                if ((is_neox || (supports_mrope && is_mrope)) && i0 < n_dims) {
                    ix0 = i0/2;
                    ix1 = i0/2 + n_dims/2;
                } else {
                    ix0 = i0 + 0;
                    ix1 = i0 + 1;
                }

                const float x0 = scale * ggml_cuda_cast<float>(xc[ix0]) * mulc[fastmodulo(ix0, mul_ncols_packed)];
                const float x1 = scale * ggml_cuda_cast<float>(xc[ix1]) * mulc[fastmodulo(ix1, mul_ncols_packed)];

                if (i0 >= n_dims) {
                    dstc[ix0] = ggml_cuda_cast<D>(x0);
                    dstc[ix1] = ggml_cuda_cast<D>(x1);
                    continue;
                }

                const int pos_idx = supports_mrope && is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;

                const float theta_base  = pos[pos_idx]*powf(theta_scale, i0/2.0f);
                const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

                float cos_theta;
                float sin_theta;
                rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

                dstc[ix0] = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
                dstc[ix1] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <typename T, typename D>
static void rms_norm_mul_rope_cuda(
        const T * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint32_t mul_ncols, const uint32_t mul_nrows,
        const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope, cudaStream_t stream) {
    GGML_ASSERT(ncols % 2 == 0);

    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    auto launch_block = [&](auto bs_tag, auto mrope_tag) {
        constexpr int block_size = decltype(bs_tag)::value;
        constexpr bool supports_mrope = decltype(mrope_tag)::value;
        const dim3 block_dims(block_size, 1, 1);
        const size_t shmem = block_size > WARP_SIZE ? 32 * sizeof(float) : 0;
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, shmem, stream};
        if (freq_factors == nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_rope<block_size, false, T, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_rope<block_size, true, T, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        }
    };

    // Keep the wider launch and compile out multi-axis indexing for single-token NEOX.
    if (is_neox && !is_mrope && nchannels == 1 && nsamples == 1 && ncols <= 8 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 256>{}, std::false_type{});
    } else if (ncols <= 2 * WARP_SIZE) {
        launch_block(std::integral_constant<int, WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 4 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 8 * WARP_SIZE) {
        if (nchannels == 1 && nsamples == 1) {
            launch_block(std::integral_constant<int, 256>{}, std::true_type{});
        } else {
            launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
        }
    } else if (ncols < 1024) {
        launch_block(std::integral_constant<int, 256>{}, std::true_type{});
    } else {
        launch_block(std::integral_constant<int, 1024>{}, std::true_type{});
    }
}

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == x->type);

    void *          dst_d           = rope->data;
    ggml_type       dst_type        = rope->type;
    const int64_t * row_indices     = nullptr;
    int             set_rows_stride = 0;

    // out is the SET_ROWS or the CPY that takes the rope result, it is written instead of rope
    if (out != nullptr) {
        dst_d    = out->data;
        dst_type = out->type;
        if (out->op == GGML_OP_SET_ROWS) {
            row_indices     = (const int64_t *) out->src[1]->data;
            set_rows_stride = out->nb[1] / ggml_type_size(out->type);
        }
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    mrope_sections sections;

    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    const float * freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);

    const size_t ts0 = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts0);
    const int64_t s01 = x->nb[1] / ts0;
    const int64_t s02 = x->nb[2] / ts0;
    const int64_t s03 = x->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const size_t ts_dst = ggml_type_size(rope->type);
    const int64_t s1 = rope->nb[1] / ts_dst;
    const int64_t s2 = rope->nb[2] / ts_dst;
    const int64_t s3 = rope->nb[3] / ts_dst;

    cudaStream_t stream = ctx.stream();

    auto launch = [&](const auto * x_d, auto * dst_t) {
        rms_norm_mul_rope_cuda(x_d, dst_t,
            x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    };

    if (x->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
        launch((const float *) x->data, (float *) dst_d);
    } else if (x->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
        launch((const float *) x->data, (half *) dst_d);
    } else if (x->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
        launch((const nv_bfloat16 *) x->data, (float *) dst_d);
    } else if (x->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
        launch((const nv_bfloat16 *) x->data, (half *) dst_d);
    } else if (x->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
        launch((const nv_bfloat16 *) x->data, (nv_bfloat16 *) dst_d);
    } else {
        GGML_ABORT("fatal error");
    }
}

#ifdef GGML_USE_HIP
// Package 3C-2: Fused RMSNorm + Mul + RoPE + FWHT-256 (0-ULP exact with rms_norm_mul_rope_f32 + fwht_cuda<256>)
template <bool has_ff, bool fuse_set_rows_q5_0 = false>
static __global__ __launch_bounds__(64) void rdna3_rms_norm_mul_rope_fwht256_f32(
        const float * x, float * dst,
        const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const mrope_sections sections,
        const bool is_neox, const bool is_mrope, const bool is_imrope,
        const int64_t * __restrict__ row_idxs = nullptr,
        block_q5_0    * __restrict__ kv_dst   = nullptr,
        const int64_t idx_s0 = 0,
        const int64_t kv_s1_blk = 0) {
    GGML_RDNA3_KACQ();
    constexpr int ncols = 256;
    constexpr int block_size = 64;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float s_sum[32];
    __shared__ float s_fwht[256];

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc = x + sample*s03 + channel*s02 + row*s01;

            const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
            const float * mulc = mul + mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;

            float tmp = 0.0f;
            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
            const float scale = rsqrtf(tmp / ncols + eps);

            for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                int ix0, ix1;
                if ((is_neox || is_mrope) && i0 < n_dims) {
                    ix0 = i0 / 2;
                    ix1 = i0 / 2 + n_dims / 2;
                } else {
                    ix0 = i0 + 0;
                    ix1 = i0 + 1;
                }

                const float x0 = scale * xc[ix0] * mulc[fastmodulo(ix0, mul_ncols_packed)];
                const float x1 = scale * xc[ix1] * mulc[fastmodulo(ix1, mul_ncols_packed)];

                if (i0 >= n_dims) {
                    s_fwht[ix0] = x0;
                    s_fwht[ix1] = x1;
                    continue;
                }

                const int pos_idx = is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;
                const float theta_base  = pos[pos_idx] * powf(theta_scale, i0 / 2.0f);
                const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;

                float cos_theta, sin_theta;
                rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

                s_fwht[ix0] = x0 * cos_theta - x1 * sin_theta;
                s_fwht[ix1] = x0 * sin_theta + x1 * cos_theta;
            }

            __syncthreads();

            if (tid < 32) {
                constexpr int warp_size = 32;
                constexpr int el_w = 8; // 256 / 32
                float reg[el_w];
#pragma unroll
                for (int i = 0; i < el_w; ++i) {
                    reg[i] = s_fwht[i * warp_size + tid] * 0.0625f;
                }
#pragma unroll
                for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
                    for (int j = 0; j < el_w; ++j) {
                        const float val  = reg[j];
                        const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
                        reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
                    }
                }
#pragma unroll
                for (int h = warp_size; h < 256; h *= 2) {
                    const int step = h / warp_size;
#pragma unroll
                    for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
                        for (int k = 0; k < step; ++k) {
                            const float a = reg[j + k];
                            const float b = reg[j + k + step];
                            reg[j + k]        = a + b;
                            reg[j + k + step] = a - b;
                        }
                    }
                }
                if constexpr (fuse_set_rows_q5_0) {
#pragma unroll
                    for (int i = 0; i < el_w; ++i) {
                        s_fwht[i * warp_size + tid] = reg[i];
                    }
                } else {
                    float * dstc = dst + sample*s3 + channel*s2 + row*s1;
#pragma unroll
                    for (int i = 0; i < el_w; ++i) {
                        dstc[i * warp_size + tid] = reg[i];
                    }
                }
            }
            __syncthreads();
            if constexpr (fuse_set_rows_q5_0) {
                if (tid < 8) {
                    const int64_t dst_row = row_idxs[channel * idx_s0];
                    block_q5_0 * dst_blk = kv_dst + dst_row * kv_s1_blk + (int64_t) row * 8 + tid;
                    quantize_f32_q5_0_block(s_fwht + tid * 32, dst_blk);
                }
                __syncthreads();
            }
        }
    }
}

void ggml_cuda_op_rms_norm_mul_rope_fwht256_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * fwht_dst) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos = (const int32_t *) rope->src[1]->data;
    const float * freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);

    const int64_t s01 = x->nb[1] / sizeof(float);
    const int64_t s02 = x->nb[2] / sizeof(float);
    const int64_t s03 = x->nb[3] / sizeof(float);
    const int64_t mul_s01 = mul_src->nb[1] / sizeof(float);
    const int64_t mul_s02 = mul_src->nb[2] / sizeof(float);
    const int64_t mul_s03 = mul_src->nb[3] / sizeof(float);
    const int64_t s1 = rope->nb[1] / sizeof(float);
    const int64_t s2 = rope->nb[2] / sizeof(float);
    const int64_t s3 = rope->nb[3] / sizeof(float);

    const dim3 blocks_num(x->ne[1], MIN(x->ne[2], UINT16_MAX), MIN(x->ne[3], UINT16_MAX));
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_src->ne[0]);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_src->ne[1]);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_src->ne[2]);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_src->ne[3]);

    if (freq_factors == nullptr) {
        rdna3_rms_norm_mul_rope_fwht256_f32<false><<<blocks_num, 64, 0, ctx.stream()>>>(
            (const float *) x->data, (float *) fwht_dst->data,
            x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            freq_factors, sections, is_neox, is_mrope, is_imrope);
    } else {
        rdna3_rms_norm_mul_rope_fwht256_f32<true, false><<<blocks_num, 64, 0, ctx.stream()>>>(
            (const float *) x->data, (float *) fwht_dst->data,
            x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            freq_factors, sections, is_neox, is_mrope, is_imrope);
    }
}

// WS-4b3: Fused K RMS_NORM + MUL + IMRoPE + FWHT256 + SET_ROWS(Q5_0) (-10 launches/step)
bool ggml_cuda_op_rms_norm_mul_rope_fwht256_set_rows_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * idxs = set_rows->src[1];
    if (set_rows->type != GGML_TYPE_Q5_0 || !idxs || idxs->type != GGML_TYPE_I64 ||
        x->ne[0] != 256 || x->ne[3] != 1 || set_rows->ne[2] != 1 || set_rows->ne[3] != 1 ||
        set_rows->ne[0] != 256 * x->ne[1] || idxs->ne[0] != x->ne[2] || idxs->ne[1] != 1 || idxs->ne[2] != 1 ||
        (set_rows->nb[1] % sizeof(block_q5_0)) != 0 || (idxs->nb[0] % sizeof(int64_t)) != 0) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos = (const int32_t *) rope->src[1]->data;
    const float * freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);

    const int64_t s01 = x->nb[1] / sizeof(float);
    const int64_t s02 = x->nb[2] / sizeof(float);
    const int64_t s03 = x->nb[3] / sizeof(float);
    const int64_t mul_s01 = mul_src->nb[1] / sizeof(float);
    const int64_t mul_s02 = mul_src->nb[2] / sizeof(float);
    const int64_t mul_s03 = mul_src->nb[3] / sizeof(float);

    const dim3 blocks_num(x->ne[1], MIN(x->ne[2], UINT16_MAX), 1);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_src->ne[0]);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_src->ne[1]);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_src->ne[2]);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_src->ne[3]);

    const int64_t * row_idxs = (const int64_t *) idxs->data;
    block_q5_0    * kv_dst   = (block_q5_0 *) set_rows->data;
    const int64_t   idx_s0   = idxs->nb[0] / sizeof(int64_t);
    const int64_t   kv_s1_blk = set_rows->nb[1] / sizeof(block_q5_0);

    if (freq_factors == nullptr) {
        rdna3_rms_norm_mul_rope_fwht256_f32<false, true><<<blocks_num, 64, 0, ctx.stream()>>>(
            (const float *) x->data, nullptr,
            x->ne[2], x->ne[3], s01, s02, s03, 0, 0, 0, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            freq_factors, sections, is_neox, is_mrope, is_imrope,
            row_idxs, kv_dst, idx_s0, kv_s1_blk);
    } else {
        rdna3_rms_norm_mul_rope_fwht256_f32<true, true><<<blocks_num, 64, 0, ctx.stream()>>>(
            (const float *) x->data, nullptr,
            x->ne[2], x->ne[3], s01, s02, s03, 0, 0, 0, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            freq_factors, sections, is_neox, is_mrope, is_imrope,
            row_idxs, kv_dst, idx_s0, kv_s1_blk);
    }
    return true;
}

// Phase 4E-1b: Fused QSA k-pool mean(kpool) + scale + RMSNorm [+ mul] + M-RoPE + SET_ROWS (quantized/F16/F32)
// Collapses 8 kernels (copyBuffer + 3x k_bin_bcast + scale + rms_norm + rope_multi + set_rows) into 1 kernel (-70 launches/step).
template <bool has_ff, typename idx_t, typename dst_t, bool is_quant, int qk, void (*quantize_func)(const float *, dst_t *)>
static __global__ __launch_bounds__(64) void rdna3_qsa_kpool_mean_norm_rope_set_rows_128(
        const float   * __restrict__ rows,
        const float   * __restrict__ mul_w,
        const int32_t * __restrict__ pos,
        const float   * __restrict__ freq_factors,
        const idx_t   * __restrict__ row_indices,
        dst_t         * __restrict__ dst,
        const int     kpool,
        const int     n_new,
        const int64_t r_s1,
        const int64_t r_s2,
        const int64_t idx_s0,
        const int64_t dst_s1_bytes,
        const float   scale_val,
        const float   eps,
        const int     n_dims,
        const int     n_offs,
        const float   freq_scale,
        const float   ext_factor,
        const float   attn_factor,
        const rope_corr_dims corr_dims,
        const float   theta_scale,
        const mrope_sections sections,
        const bool    is_neox,
        const bool    is_mrope,
        const bool    is_imrope) {
    const int j    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..63
    const int warp = tid >> 5;    // 0 or 1
    const int lane = tid & 31;

    const float * rbase = rows + (int64_t) j * r_s2;
    float a = rbase[tid];
    float b = rbase[tid + 64];
    for (int k = 1; k < kpool; ++k) {
        a += rbase[(int64_t) k * r_s1 + tid];
        b += rbase[(int64_t) k * r_s1 + tid + 64];
    }
    a *= scale_val;
    b *= scale_val;

    float ss = a * a + b * b;
    ss = warp_reduce_sum<32>(ss);
    __shared__ float s_warp[2];
    __shared__ float s_v[128];
    __shared__ float s_out[128];
    if (lane == 0) {
        s_warp[warp] = ss;
    }
    __syncthreads();

    const float inv_rms = rsqrtf((s_warp[0] + s_warp[1]) / 128.0f + eps);
    a *= inv_rms;
    b *= inv_rms;
    if (mul_w != nullptr) {
        a *= mul_w[tid];
        b *= mul_w[tid + 64];
    }
    s_v[tid]      = a;
    s_v[tid + 64] = b;
    __syncthreads();

    const int i0 = 2 * tid;
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        s_out[i0 + 0] = s_v[i0 + 0];
        s_out[i0 + 1] = s_v[i0 + 1];
    } else {
        const int iw = i0 - n_offs;
        const int pos_idx = is_mrope ? rope_mrope_pos_idx(iw, j, n_new, sections, is_imrope) : j;
        const float theta_base  = pos[pos_idx] * powf(theta_scale, iw / 2.0f);
        const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;
        float cos_theta, sin_theta;
        rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

        int ix0, ix1;
        if (is_neox || is_mrope) {
            ix0 = n_offs + iw / 2;
            ix1 = n_offs + iw / 2 + n_dims / 2;
        } else {
            ix0 = i0 + 0;
            ix1 = i0 + 1;
        }
        const float x0 = s_v[ix0];
        const float x1 = s_v[ix1];
        s_out[ix0] = x0 * cos_theta - x1 * sin_theta;
        s_out[ix1] = x0 * sin_theta + x1 * cos_theta;
    }
    __syncthreads();

    const int64_t dst_row = (int64_t) row_indices[(int64_t) j * idx_s0];
    if constexpr (is_quant) {
        if (tid < (128 / qk)) {
            dst_t * dst_blk = dst + (dst_row * dst_s1_bytes) / sizeof(dst_t) + tid;
            quantize_func(s_out + tid * qk, dst_blk);
        }
    } else {
        dst_t * dst_row_p = dst + (dst_row * dst_s1_bytes) / sizeof(dst_t);
        dst_row_p[tid]      = ggml_cuda_cast<dst_t>(s_out[tid]);
        dst_row_p[tid + 64] = ggml_cuda_cast<dst_t>(s_out[tid + 64]);
    }
}

bool ggml_cuda_op_rdna3_qsa_kpool_mean_norm_rope_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rows_3d,
        float scale_val,
        const ggml_tensor * rms_norm,
        const ggml_tensor * mul_w,
        const ggml_tensor * rope,
        ggml_tensor * set_rows) {
    const ggml_tensor * row_idxs = set_rows->src[1];
    if (!rows_3d || !rms_norm || !rope || !row_idxs ||
        rows_3d->type != GGML_TYPE_F32 || rows_3d->nb[0] != sizeof(float) ||
        rows_3d->ne[0] != 128 || rows_3d->ne[1] < 2 || rows_3d->ne[1] > 16 || rows_3d->ne[3] != 1 ||
        (mul_w && (mul_w->type != GGML_TYPE_F32 || mul_w->ne[0] != 128 || mul_w->ne[1] != 1 || !ggml_is_contiguous(mul_w))) ||
        (row_idxs->type != GGML_TYPE_I64 && row_idxs->type != GGML_TYPE_I32) ||
        row_idxs->ne[0] != rows_3d->ne[2] || row_idxs->ne[1] != 1 ||
        set_rows->ne[0] != 128 || set_rows->ne[2] != 1 || set_rows->ne[3] != 1) {
        return false;
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    if (mode == GGML_ROPE_TYPE_VISION) {
        return false;
    }
    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const int  n_offs    = 0;

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const int32_t * pos = (const int32_t *) rope->src[1]->data;
    const float   * ff  = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;
    const int kpool = (int) rows_3d->ne[1];
    const int n_new = (int) rows_3d->ne[2];
    const int64_t r_s1 = rows_3d->nb[1] / sizeof(float);
    const int64_t r_s2 = rows_3d->nb[2] / sizeof(float);
    const dim3 grid((uint32_t) n_new, 1, 1);
    const dim3 block(64, 1, 1);
    cudaStream_t stream = ctx.stream();

    auto dispatch_ff = [&](auto ff_tag, auto idx_tag) -> bool {
        constexpr bool HAS_FF = decltype(ff_tag)::value;
        using idx_t = decltype(idx_tag);
        const int64_t idx_s0 = row_idxs->nb[0] / sizeof(idx_t);
        const auto * idx_p   = static_cast<const idx_t *>(row_idxs->data);
        const auto * r_p     = static_cast<const float *>(rows_3d->data);
        const auto * mw_p    = mul_w ? static_cast<const float *>(mul_w->data) : nullptr;
        switch (set_rows->type) {
            case GGML_TYPE_Q5_0:
                rdna3_qsa_kpool_mean_norm_rope_set_rows_128<HAS_FF, idx_t, block_q5_0, true, QK5_0, quantize_f32_q5_0_block><<<grid, block, 0, stream>>>(
                    r_p, mw_p, pos, ff, idx_p, (block_q5_0 *)set_rows->data, kpool, n_new, r_s1, r_s2, idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_Q4_0:
                rdna3_qsa_kpool_mean_norm_rope_set_rows_128<HAS_FF, idx_t, block_q4_0, true, QK4_0, quantize_f32_q4_0_block><<<grid, block, 0, stream>>>(
                    r_p, mw_p, pos, ff, idx_p, (block_q4_0 *)set_rows->data, kpool, n_new, r_s1, r_s2, idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_Q8_0:
                rdna3_qsa_kpool_mean_norm_rope_set_rows_128<HAS_FF, idx_t, block_q8_0, true, QK8_0, quantize_f32_q8_0_block><<<grid, block, 0, stream>>>(
                    r_p, mw_p, pos, ff, idx_p, (block_q8_0 *)set_rows->data, kpool, n_new, r_s1, r_s2, idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_F16:
                rdna3_qsa_kpool_mean_norm_rope_set_rows_128<HAS_FF, idx_t, half, false, 1, nullptr><<<grid, block, 0, stream>>>(
                    r_p, mw_p, pos, ff, idx_p, (half *)set_rows->data, kpool, n_new, r_s1, r_s2, idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_F32:
                rdna3_qsa_kpool_mean_norm_rope_set_rows_128<HAS_FF, idx_t, float, false, 1, nullptr><<<grid, block, 0, stream>>>(
                    r_p, mw_p, pos, ff, idx_p, (float *)set_rows->data, kpool, n_new, r_s1, r_s2, idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            default:
                return false;
        }
    };
    if (ff == nullptr) {
        return (row_idxs->type == GGML_TYPE_I64) ? dispatch_ff(std::false_type{}, int64_t(0)) : dispatch_ff(std::false_type{}, int32_t(0));
    }
    return (row_idxs->type == GGML_TYPE_I64) ? dispatch_ff(std::true_type{}, int64_t(0)) : dispatch_ff(std::true_type{}, int32_t(0));
}

template <int kind>
static __device__ __forceinline__ void rdna3_dequant_pair_128(
        const char * row_ptr, int tid, float & v0, float & v1, int & el0, int & el1) {
    if constexpr (kind == 0) { // Q5_0
        const int ib  = tid >> 4;
        const int iqs = tid & 15;
        float2 v;
        dequantize_q5_0(row_ptr, ib, iqs, v);
        v0 = v.x;
        v1 = v.y;
        el0 = ib * 32 + iqs;
        el1 = el0 + 16;
    } else if constexpr (kind == 1) { // Q4_0
        const int ib  = tid >> 4;
        const int iqs = tid & 15;
        float2 v;
        dequantize_q4_0(row_ptr, ib, iqs, v);
        v0 = v.x;
        v1 = v.y;
        el0 = ib * 32 + iqs;
        el1 = el0 + 16;
    } else if constexpr (kind == 2) { // Q8_0
        const int ib  = tid >> 4;
        const int iqs = (tid & 15) * 2;
        float2 v;
        dequantize_q8_0(row_ptr, ib, iqs, v);
        v0 = v.x;
        v1 = v.y;
        el0 = ib * 32 + iqs;
        el1 = el0 + 1;
    } else if constexpr (kind == 3) { // F16
        const half * p = reinterpret_cast<const half *>(row_ptr);
        v0 = __half2float(p[tid]);
        v1 = __half2float(p[tid + 64]);
        el0 = tid;
        el1 = tid + 64;
    } else { // F32
        const float * p = reinterpret_cast<const float *>(row_ptr);
        v0 = p[tid];
        v1 = p[tid + 64];
        el0 = tid;
        el1 = tid + 64;
    }
}

// Fused GET_ROWS + mean + norm + rope + set_rows with early exit on dummy padded blocks (#48)
template <int kind, bool has_ff, typename idx_t, typename dst_t, bool is_quant, int qk, void (*quantize_func)(const float *, dst_t *)>
static __global__ __launch_bounds__(64) void rdna3_qsa_kpool_gather_mean_norm_rope_set_rows_128(
        const char    * __restrict__ key_gate,
        const int32_t * __restrict__ member_idxs,
        const float   * __restrict__ mul_w,
        const int32_t * __restrict__ pos,
        const float   * __restrict__ freq_factors,
        const idx_t   * __restrict__ row_indices,
        dst_t         * __restrict__ dst,
        const int     kpool,
        const int     n_new,
        const int64_t src_s1_bytes,
        const int64_t idx_s0,
        const int64_t dst_s1_bytes,
        const float   scale_val,
        const float   eps,
        const int     n_dims,
        const int     n_offs,
        const float   freq_scale,
        const float   ext_factor,
        const float   attn_factor,
        const rope_corr_dims corr_dims,
        const float   theta_scale,
        const mrope_sections sections,
        const bool    is_neox,
        const bool    is_mrope,
        const bool    is_imrope) {
    GGML_RDNA3_KACQ();
    const int j       = blockIdx.x;
    const int tid     = threadIdx.x; // 0..63
    const int32_t c0  = member_idxs[(int64_t) j * kpool + 0];
    const int32_t c1  = member_idxs[(int64_t) j * kpool + 1];
    const int64_t dst_row = (int64_t) row_indices[(int64_t) j * idx_s0];
    if (c0 == c1 && (int64_t) c0 == dst_row) {
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = 0.0f, v1 = 0.0f;
    int el0 = 0, el1 = 0;
    rdna3_dequant_pair_128<kind>(key_gate + (int64_t) c0 * src_s1_bytes, tid, v0, v1, el0, el1);
    float acc0 = v0;
    float acc1 = v1;
    for (int k = 1; k < kpool; ++k) {
        const int32_t ck = member_idxs[(int64_t) j * kpool + k];
        rdna3_dequant_pair_128<kind>(key_gate + (int64_t) ck * src_s1_bytes, tid, v0, v1, el0, el1);
        acc0 += v0;
        acc1 += v1;
    }
    acc0 *= scale_val;
    acc1 *= scale_val;

    __shared__ float s_warp[2];
    __shared__ float s_v[128];
    __shared__ float s_out[128];

    // Canonicalize lane layout into [tid, tid+64] so RMSNorm reduction order matches non-gather path bit-for-bit
    s_v[el0] = acc0;
    s_v[el1] = acc1;
    __syncthreads();

    float a = s_v[tid];
    float b = s_v[tid + 64];
    float ss = a * a + b * b;
    ss = warp_reduce_sum<32>(ss);
    if (lane == 0) {
        s_warp[warp] = ss;
    }
    __syncthreads();

    const float inv_rms = rsqrtf((s_warp[0] + s_warp[1]) / 128.0f + eps);
    a *= inv_rms;
    b *= inv_rms;
    if (mul_w != nullptr) {
        a *= mul_w[tid];
        b *= mul_w[tid + 64];
    }
    s_v[tid]      = a;
    s_v[tid + 64] = b;
    __syncthreads();

    const int i0 = 2 * tid;
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        s_out[i0 + 0] = s_v[i0 + 0];
        s_out[i0 + 1] = s_v[i0 + 1];
    } else {
        const int iw = i0 - n_offs;
        const int pos_idx = is_mrope ? rope_mrope_pos_idx(iw, j, n_new, sections, is_imrope) : j;
        const float theta_base  = pos[pos_idx] * powf(theta_scale, iw / 2.0f);
        const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;
        float cos_theta, sin_theta;
        rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

        int ix0, ix1;
        if (is_neox || is_mrope) {
            ix0 = n_offs + iw / 2;
            ix1 = n_offs + iw / 2 + n_dims / 2;
        } else {
            ix0 = i0 + 0;
            ix1 = i0 + 1;
        }
        const float x0 = s_v[ix0];
        const float x1 = s_v[ix1];
        s_out[ix0] = x0 * cos_theta - x1 * sin_theta;
        s_out[ix1] = x0 * sin_theta + x1 * cos_theta;
    }
    __syncthreads();

    if constexpr (is_quant) {
        if (tid < (128 / qk)) {
            dst_t * dst_blk = dst + (dst_row * dst_s1_bytes) / sizeof(dst_t) + tid;
            quantize_func(s_out + tid * qk, dst_blk);
        }
    } else {
        dst_t * dst_row_p = dst + (dst_row * dst_s1_bytes) / sizeof(dst_t);
        dst_row_p[tid]      = ggml_cuda_cast<dst_t>(s_out[tid]);
        dst_row_p[tid + 64] = ggml_cuda_cast<dst_t>(s_out[tid + 64]);
    }
}

bool ggml_cuda_op_rdna3_qsa_kpool_gather_mean_norm_rope_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * key_gate,
        const ggml_tensor * member_idxs,
        int kpool,
        int n_new,
        float scale_val,
        const ggml_tensor * rms_norm,
        const ggml_tensor * mul_w,
        const ggml_tensor * rope,
        ggml_tensor * set_rows) {
    const ggml_tensor * row_idxs = set_rows->src[1];
    if (!key_gate || !member_idxs || !rms_norm || !rope || !row_idxs ||
        key_gate->type != set_rows->type || key_gate->ne[0] != 128 ||
        kpool < 2 || kpool > 16 || n_new <= 0 ||
        member_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(member_idxs) ||
        ggml_nelements(member_idxs) != (int64_t) kpool * n_new ||
        (mul_w && (mul_w->type != GGML_TYPE_F32 || mul_w->ne[0] != 128 || mul_w->ne[1] != 1 || !ggml_is_contiguous(mul_w))) ||
        (row_idxs->type != GGML_TYPE_I64 && row_idxs->type != GGML_TYPE_I32) ||
        row_idxs->ne[0] != n_new || row_idxs->ne[1] != 1 ||
        set_rows->ne[0] != 128 || set_rows->ne[2] != 1 || set_rows->ne[3] != 1) {
        return false;
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    if (mode == GGML_ROPE_TYPE_VISION) {
        return false;
    }
    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const int  n_offs    = 0;

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const int32_t * pos = (const int32_t *) rope->src[1]->data;
    const float   * ff  = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;
    const dim3 grid((uint32_t) n_new, 1, 1);
    const dim3 block(64, 1, 1);
    cudaStream_t stream = ctx.stream();

    auto dispatch_ff = [&](auto ff_tag, auto idx_tag) -> bool {
        constexpr bool HAS_FF = decltype(ff_tag)::value;
        using idx_t = decltype(idx_tag);
        const int64_t idx_s0 = row_idxs->nb[0] / sizeof(idx_t);
        const auto * idx_p   = static_cast<const idx_t *>(row_idxs->data);
        const auto * kg_p    = static_cast<const char *>(key_gate->data);
        const auto * midx_p  = static_cast<const int32_t *>(member_idxs->data);
        const auto * mw_p    = mul_w ? static_cast<const float *>(mul_w->data) : nullptr;
        switch (set_rows->type) {
            case GGML_TYPE_Q5_0:
                rdna3_qsa_kpool_gather_mean_norm_rope_set_rows_128<0, HAS_FF, idx_t, block_q5_0, true, QK5_0, quantize_f32_q5_0_block><<<grid, block, 0, stream>>>(
                    kg_p, midx_p, mw_p, pos, ff, idx_p, (block_q5_0 *)set_rows->data, kpool, n_new, key_gate->nb[1], idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_Q4_0:
                rdna3_qsa_kpool_gather_mean_norm_rope_set_rows_128<1, HAS_FF, idx_t, block_q4_0, true, QK4_0, quantize_f32_q4_0_block><<<grid, block, 0, stream>>>(
                    kg_p, midx_p, mw_p, pos, ff, idx_p, (block_q4_0 *)set_rows->data, kpool, n_new, key_gate->nb[1], idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_Q8_0:
                rdna3_qsa_kpool_gather_mean_norm_rope_set_rows_128<2, HAS_FF, idx_t, block_q8_0, true, QK8_0, quantize_f32_q8_0_block><<<grid, block, 0, stream>>>(
                    kg_p, midx_p, mw_p, pos, ff, idx_p, (block_q8_0 *)set_rows->data, kpool, n_new, key_gate->nb[1], idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_F16:
                rdna3_qsa_kpool_gather_mean_norm_rope_set_rows_128<3, HAS_FF, idx_t, half, false, 1, nullptr><<<grid, block, 0, stream>>>(
                    kg_p, midx_p, mw_p, pos, ff, idx_p, (half *)set_rows->data, kpool, n_new, key_gate->nb[1], idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            case GGML_TYPE_F32:
                rdna3_qsa_kpool_gather_mean_norm_rope_set_rows_128<4, HAS_FF, idx_t, float, false, 1, nullptr><<<grid, block, 0, stream>>>(
                    kg_p, midx_p, mw_p, pos, ff, idx_p, (float *)set_rows->data, kpool, n_new, key_gate->nb[1], idx_s0, set_rows->nb[1],
                    scale_val, eps, n_dims, n_offs, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_neox, is_mrope, is_imrope);
                return true;
            default:
                return false;
        }
    };
    if (ff == nullptr) {
        return (row_idxs->type == GGML_TYPE_I64) ? dispatch_ff(std::false_type{}, int64_t(0)) : dispatch_ff(std::false_type{}, int32_t(0));
    }
    return (row_idxs->type == GGML_TYPE_I64) ? dispatch_ff(std::true_type{}, int64_t(0)) : dispatch_ff(std::true_type{}, int32_t(0));
}
#endif
