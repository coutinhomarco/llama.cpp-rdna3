#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ggml-cpp.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}
#endif

#if defined(GGML_USE_HIP)
namespace {
struct hip_batch_copy_stage {
    static constexpr size_t CHUNK_BYTES = 16 * 1024 * 1024;
    static constexpr size_t MAX_DESCS   = 2048;

    int             device   = -1;
    unsigned char * h_data   = nullptr;
    unsigned char * d_data   = nullptr;
    ggml_cuda_batch_copy_descriptor * h_descs = nullptr;
    ggml_cuda_batch_copy_descriptor * d_descs = nullptr;

    bool init(int dev) {
        if (h_data && device == dev) {
            return true;
        }
        reset();
        device = dev;
        ggml_cuda_set_device(dev);
        if (hipHostMalloc((void **) &h_data, CHUNK_BYTES, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void **) &d_data, h_data, 0) != hipSuccess ||
            hipHostMalloc((void **) &h_descs, MAX_DESCS * sizeof(ggml_cuda_batch_copy_descriptor), hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void **) &d_descs, h_descs, 0) != hipSuccess) {
            (void) hipGetLastError();
            reset();
            return false;
        }
        return true;
    }

    void reset() {
        if (h_descs) {
            (void) hipHostFree(h_descs);
            h_descs = nullptr;
            d_descs = nullptr;
        }
        if (h_data) {
            (void) hipHostFree(h_data);
            h_data = nullptr;
            d_data = nullptr;
        }
        device = -1;
    }

    ~hip_batch_copy_stage() = default; // OS reclaims pinned host memory cleanly on exit (avoids post-ROCm-unload hipHostFree)
};
} // namespace
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;

    ggml_cuda_batch_copy_mapping(void * host, size_t size) {
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#elif defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_RDNA3_BATCH_COPY");
        return !s || s[0] != '0';
    }();
    if (!enabled || n_tensors < 2) {
        return false;
    }
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    size_t n_nonempty = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        n_nonempty += sizes[i] > 0;
    }
    if (n_nonempty < 2) {
        return false;
    }

    static std::mutex stage_mtx;
    static hip_batch_copy_stage stage;
    std::lock_guard<std::mutex> lk(stage_mtx);
    if (!stage.init(device)) {
        return false;
    }

    ggml_cuda_set_device(device);
    const size_t nsm = ggml_cuda_info().devices[device].nsm;
    const int threads = 256;

    struct pending_copy {
        size_t idx;
        size_t stage_off;
        size_t sz;
        uintptr_t dst_lo;
        uintptr_t dst_hi;
    };
    std::vector<pending_copy> chunk;
    chunk.reserve(std::min(n_tensors, hip_batch_copy_stage::MAX_DESCS));

    auto flush_chunk = [&]() {
        if (chunk.empty()) {
            return;
        }
        const size_t count = chunk.size();
        for (size_t k = 0; k < count; ++k) {
            const auto & pc = chunk[k];
            const unsigned char * dev_ptr = (const unsigned char *) tensors[pc.idx]->data + offsets[pc.idx];
            if (to_host) {
                stage.h_descs[k] = { dev_ptr, stage.d_data + pc.stage_off, pc.sz };
            } else {
                std::memcpy(stage.h_data + pc.stage_off, data[pc.idx], pc.sz);
                stage.h_descs[k] = { stage.d_data + pc.stage_off, const_cast<unsigned char *>(dev_ptr), pc.sz };
            }
        }
        const size_t blocks_per_copy = std::min<size_t>(16, std::max<size_t>(1, (nsm * 2 + count - 1) / count));
        const dim3 blocks((unsigned int) count, (unsigned int) blocks_per_copy);
        ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(stage.d_descs, count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        if (to_host) {
            for (size_t k = 0; k < count; ++k) {
                const auto & pc = chunk[k];
                std::memcpy(const_cast<void *>(data[pc.idx]), stage.h_data + pc.stage_off, pc.sz);
            }
        }
        chunk.clear();
    };

    size_t cur_off = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        const size_t sz = sizes[i];
        if (sz == 0) {
            continue;
        }
        if (sz > hip_batch_copy_stage::CHUNK_BYTES) {
            flush_chunk();
            cur_off = 0;
            void * host_p = const_cast<void *>(data[i]);
            void * dev_p  = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host_p : dev_p, to_host ? dev_p : host_p, sz, direction, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            continue;
        }
        const uintptr_t dst_lo = to_host ? (uintptr_t) data[i] : (uintptr_t) tensors[i]->data + offsets[i];
        const uintptr_t dst_hi = dst_lo + sz;
        bool overlaps_pending = false;
        for (const auto & pc : chunk) {
            if (dst_lo < pc.dst_hi && pc.dst_lo < dst_hi) {
                overlaps_pending = true;
                break;
            }
        }
        const size_t aligned_sz = (sz + 15u) & ~size_t(15u);
        if (overlaps_pending || cur_off + aligned_sz > hip_batch_copy_stage::CHUNK_BYTES || chunk.size() >= hip_batch_copy_stage::MAX_DESCS) {
            flush_chunk();
            cur_off = 0;
        }
        chunk.push_back({ i, cur_off, sz, dst_lo, dst_hi });
        cur_off += aligned_sz;
    }
    flush_chunk();
    return true;
#else
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Register and map the CPU span for direct kernel access.
    ggml_cuda_batch_copy_mapping mapping((void *) begin, end - begin);
    if (!mapping.host) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    size_t n_reads_kernel = mapping.device && n_reads_small >= min_batch_reads ? n_reads_small : 0;
    // Keep descriptor storage alive until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    ggml_backend_buffer_ptr descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes) : nullptr);
    if (!descriptors) {
        n_reads_kernel = 0;
    }
    const auto host_type = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_ptr host_descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(host_type, bytes) : nullptr);
    if (!host_descriptors || ggml_backend_buffer_get_type(host_descriptors.get()) != host_type) {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel) {
        auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(host_descriptors.get()));
        auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(descriptors.get()));
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * host = mapping.device + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : host, to_host ? host : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}
