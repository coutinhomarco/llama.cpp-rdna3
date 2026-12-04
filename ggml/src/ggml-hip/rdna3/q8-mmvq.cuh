#pragma once

namespace rdna3_q8_mmvq {

template <int WAVES, int ROWS_PER_WAVE>
static __global__ __launch_bounds__(32 * WAVES) void kernel_q8_0(
        const block_q8_0 * __restrict__ x,
        const block_q8_1 * __restrict__ y,
        float * __restrict__ dst,
        const int kblocks,
        const int nrows,
        const int stride_row_x) {
    const int lane     = threadIdx.x & 31;
    const int wave     = threadIdx.x >> 5;
    const int row_base = (blockIdx.x * WAVES + wave) * ROWS_PER_WAVE;
    const int iqs      = 2 * (lane & 3);

    float sum[ROWS_PER_WAVE] = {};
    for (int b = (lane >> 2); b < kblocks; b += 8) {
        const int  u0 = get_int_b4(y[b].qs, iqs);
        const int  u1 = get_int_b4(y[b].qs, iqs + 1);
        const half d8 = __low2half(y[b].ds);

#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            if (row_base + r < nrows) {
                const block_q8_0 * bx = x + static_cast<size_t>(row_base + r) * stride_row_x + b;
                int v[2] = { get_int_b2(bx->qs, iqs), get_int_b2(bx->qs, iqs + 1) };
                int u[2] = { u0, u1 };
                sum[r] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, bx->d, d8);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const float total = warp_reduce_sum<32>(sum[r]);
        if (lane == 0 && row_base + r < nrows) {
            dst[row_base + r] = total;
        }
    }
}

static bool dispatch(
        const void * vx,
        const void * vy,
        float * dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_row_x,
        cudaStream_t stream) {
    static const int mode = [] {
        const char * v = std::getenv("GGML_RDNA3_Q8_MMVQ");
        return v ? std::atoi(v) : 0;
    }();
    if (mode <= 0 || ncols_x % 256 != 0 || nrows_x < 512 || stride_row_x < ncols_x / 32) {
        return false;
    }
    const int kblocks = ncols_x / 32;
    const auto * x = static_cast<const block_q8_0 *>(vx);
    const auto * y = static_cast<const block_q8_1 *>(vy);
    if (mode == 2) {
        constexpr int W = 4, R = 4;
        const int blocks = (nrows_x + W * R - 1) / (W * R);
        kernel_q8_0<W, R><<<blocks, 32 * W, 0, stream>>>(x, y, dst, kblocks, nrows_x, stride_row_x);
    } else if (mode == 3) {
        constexpr int W = 2, R = 2;
        const int blocks = (nrows_x + W * R - 1) / (W * R);
        kernel_q8_0<W, R><<<blocks, 32 * W, 0, stream>>>(x, y, dst, kblocks, nrows_x, stride_row_x);
    } else {
        constexpr int W = 4, R = 2;
        const int blocks = (nrows_x + W * R - 1) / (W * R);
        kernel_q8_0<W, R><<<blocks, 32 * W, 0, stream>>>(x, y, dst, kblocks, nrows_x, stride_row_x);
    }
    return true;
}

}  // namespace rdna3_q8_mmvq
