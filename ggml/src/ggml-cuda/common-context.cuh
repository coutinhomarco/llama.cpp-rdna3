#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

#if defined(GGML_USE_HIP) && !defined(_WIN32)
class ggml_rdna3_own_dispatch;
#endif

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from graph_key (first_node_ptr + shape hash) to cuda_graph - allows multiple graphs per context
    // (including variable speculative batch sizes B=1..8 and CPU/GPU splits)
    std::unordered_map<uint64_t, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(uint64_t graph_key, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;
#if defined(GGML_USE_HIP) && !defined(_WIN32)
    std::unique_ptr<ggml_rdna3_own_dispatch> rdna3_own_dispatch;
#endif

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }

#ifdef GGML_USE_HIP
    struct rdna3_act_cache {
        static constexpr int    MAX_SLOTS  = 16;
        static constexpr size_t SLOT_BYTES = 262144; // 256 KiB per slot (4 MiB total)

        struct Entry {
            const void * src_ptr   = nullptr;
            size_t       src_bytes = 0;
            int64_t      ne0       = 0;
            int64_t      ne1       = 0;
            size_t       nb1       = 0;
            uint8_t      is_panel  = 0;
            bool         valid     = false;
        };

        char * base      = nullptr;
        Entry  entries[MAX_SLOTS];
        int    next_slot = 0;
        bool   enabled   = false;

        void ensure_allocated(int dev) {
            if (!base) {
                ggml_cuda_set_device(dev);
                if (cudaMalloc(&base, size_t(MAX_SLOTS) * SLOT_BYTES) != cudaSuccess) {
                    (void) cudaGetLastError();
                    base = nullptr;
                }
            }
        }

        void reset(bool enable) {
            enabled   = enable && (base != nullptr);
            next_slot = 0;
            for (int i = 0; i < MAX_SLOTS; ++i) {
                entries[i].valid = false;
            }
        }

        void invalidate_range(const void * ptr, size_t nbytes) {
            if (!enabled || !ptr || nbytes == 0) {
                return;
            }
            const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t hi = lo + nbytes;
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (!entries[i].valid) {
                    continue;
                }
                const uintptr_t elo = reinterpret_cast<uintptr_t>(entries[i].src_ptr);
                const uintptr_t ehi = elo + entries[i].src_bytes;
                if (lo < ehi && elo < hi) {
                    entries[i].valid = false;
                }
            }
        }

        char * lookup(const void * src_ptr, int64_t ne0, int64_t ne1, size_t nb1, uint8_t is_panel) const {
            if (!enabled || !base) {
                return nullptr;
            }
            for (int i = 0; i < MAX_SLOTS; ++i) {
                const Entry & e = entries[i];
                if (e.valid && e.src_ptr == src_ptr && e.ne0 == ne0 && e.ne1 == ne1 &&
                    e.nb1 == nb1 && e.is_panel == is_panel) {
                    return base + size_t(i) * SLOT_BYTES;
                }
            }
            return nullptr;
        }

        char * allocate(const void * src_ptr, size_t src_bytes, int64_t ne0, int64_t ne1, size_t nb1,
                        uint8_t is_panel, size_t needed_bytes, const void * pinned_slot_ptr = nullptr) {
            if (!enabled || !base || needed_bytes > SLOT_BYTES) {
                return nullptr;
            }
            int pinned_slot = -1;
            if (pinned_slot_ptr) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(pinned_slot_ptr);
                const uintptr_t b = reinterpret_cast<uintptr_t>(base);
                if (p >= b && p < b + size_t(MAX_SLOTS) * SLOT_BYTES) {
                    pinned_slot = int((p - b) / SLOT_BYTES);
                }
            }
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (i == pinned_slot) {
                    continue;
                }
                const Entry & e = entries[i];
                if (e.valid && e.src_ptr == src_ptr && e.ne0 == ne0 && e.ne1 == ne1 &&
                    e.nb1 == nb1 && e.is_panel == is_panel) {
                    return base + size_t(i) * SLOT_BYTES;
                }
            }
            int slot = -1;
            for (int k = 0; k < MAX_SLOTS; ++k) {
                const int idx = (next_slot + k) % MAX_SLOTS;
                if (idx != pinned_slot && !entries[idx].valid) {
                    slot = idx;
                    break;
                }
            }
            if (slot < 0) {
                slot = (next_slot == pinned_slot) ? ((next_slot + 1) % MAX_SLOTS) : next_slot;
            }
            next_slot     = (slot + 1) % MAX_SLOTS;
            entries[slot] = Entry{ src_ptr, src_bytes, ne0, ne1, nb1, is_panel, true };
            return base + size_t(slot) * SLOT_BYTES;
        }

        void destroy() {
            if (base) {
                (void) cudaFree(base);
                base = nullptr;
            }
        }
    };

    rdna3_act_cache rdna3_cache;

    // WS-18B + WS-18A: Persistent compact QSA sparse Top-K + split-K FA scratch (HIP-graph capture-safe, ~1.5 MiB)
    struct rdna3_qsa_sparse_buf {
        static constexpr int MAX_B       = 8;
        static constexpr int MAX_ACTIVE  = 2064; // 512*4 + 8 tail + align
        static constexpr int HIST_BINS   = 4096; // 12-bit top-of-key histogram
        static constexpr int MAX_TIES    = 4096;
        static constexpr int MAX_SLICES  = 2304; // B * H_q * split_k <= 2304 (e.g. 6 * 16 * 24 = 2304)
        static constexpr int HEAD_DIM    = 256;

        char     * base       = nullptr;
        int32_t  * kv_rows    = nullptr; // [MAX_B][MAX_ACTIVE]
        int32_t  * kv_count   = nullptr; // [MAX_B]
        uint32_t * hist       = nullptr; // [MAX_B][HIST_BINS] (zero-initialized & self-zeroed)
        uint32_t * thresh_bin = nullptr; // [MAX_B]
        uint32_t * rem_ties   = nullptr; // [MAX_B]
        uint32_t * block_done = nullptr; // [MAX_B] (zero-initialized & self-zeroed)
        uint32_t * emit_cnt   = nullptr; // [MAX_B] (zero-initialized & self-zeroed)
        uint32_t * tie_cnt    = nullptr; // [MAX_B] (zero-initialized & self-zeroed)
        uint32_t * tie_keys   = nullptr; // [MAX_B][MAX_TIES]
        int32_t  * tie_pools  = nullptr; // [MAX_B][MAX_TIES]
        float    * vkq_parts  = nullptr; // [MAX_SLICES * HEAD_DIM]
        float2   * vkq_meta   = nullptr; // [MAX_SLICES]

        void ensure_allocated(int dev) {
            if (base) {
                return;
            }
            auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
            size_t off = 0;
            const size_t off_kv_rows    = off; off += align256(size_t(MAX_B) * MAX_ACTIVE * sizeof(int32_t));
            const size_t off_kv_count   = off; off += align256(size_t(MAX_B) * sizeof(int32_t));
            const size_t off_hist       = off; off += align256(size_t(MAX_B) * HIST_BINS * sizeof(uint32_t));
            const size_t off_thresh_bin = off; off += align256(size_t(MAX_B) * sizeof(uint32_t));
            const size_t off_rem_ties   = off; off += align256(size_t(MAX_B) * sizeof(uint32_t));
            const size_t off_block_done = off; off += align256(size_t(MAX_B) * sizeof(uint32_t));
            const size_t off_emit_cnt   = off; off += align256(size_t(MAX_B) * sizeof(uint32_t));
            const size_t off_tie_cnt    = off; off += align256(size_t(MAX_B) * sizeof(uint32_t));
            const size_t off_tie_keys   = off; off += align256(size_t(MAX_B) * MAX_TIES * sizeof(uint32_t));
            const size_t off_tie_pools  = off; off += align256(size_t(MAX_B) * MAX_TIES * sizeof(int32_t));
            const size_t off_vkq_parts  = off; off += align256(size_t(MAX_SLICES) * HEAD_DIM * sizeof(float));
            const size_t off_vkq_meta   = off; off += align256(size_t(MAX_SLICES) * sizeof(float2));

            ggml_cuda_set_device(dev);
            if (cudaMalloc(&base, off) != cudaSuccess) {
                (void) cudaGetLastError();
                base = nullptr;
                return;
            }
            if (cudaMemset(base, 0, off) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaFree(base);
                base = nullptr;
                return;
            }
            kv_rows    = reinterpret_cast<int32_t  *>(base + off_kv_rows);
            kv_count   = reinterpret_cast<int32_t  *>(base + off_kv_count);
            hist       = reinterpret_cast<uint32_t *>(base + off_hist);
            thresh_bin = reinterpret_cast<uint32_t *>(base + off_thresh_bin);
            rem_ties   = reinterpret_cast<uint32_t *>(base + off_rem_ties);
            block_done = reinterpret_cast<uint32_t *>(base + off_block_done);
            emit_cnt   = reinterpret_cast<uint32_t *>(base + off_emit_cnt);
            tie_cnt    = reinterpret_cast<uint32_t *>(base + off_tie_cnt);
            tie_keys   = reinterpret_cast<uint32_t *>(base + off_tie_keys);
            tie_pools  = reinterpret_cast<int32_t  *>(base + off_tie_pools);
            vkq_parts  = reinterpret_cast<float    *>(base + off_vkq_parts);
            vkq_meta   = reinterpret_cast<float2   *>(base + off_vkq_meta);
        }

        void destroy() {
            if (base) {
                (void) cudaFree(base);
                base = nullptr;
                kv_rows = nullptr; kv_count = nullptr; hist = nullptr;
                thresh_bin = nullptr; rem_ties = nullptr; block_done = nullptr;
                emit_cnt = nullptr; tie_cnt = nullptr; tie_keys = nullptr;
                tie_pools = nullptr; vkq_parts = nullptr; vkq_meta = nullptr;
            }
        }
    };

    rdna3_qsa_sparse_buf rdna3_qsa_sparse;

    struct rdna3_def_gdn_gates_state {
        const ggml_cgraph * cg         = nullptr;
        const ggml_tensor * node       = nullptr;
        const float       * ba         = nullptr;
        const float       * ssm_dt     = nullptr;
        const float       * ssm_a      = nullptr;
        int64_t             ba_stride1 = 0;
        int64_t             alpha_off  = 0;
        int64_t             beta_off   = 0;
        void clear() { cg = nullptr; node = nullptr; ba = nullptr; }
    };
    rdna3_def_gdn_gates_state rdna3_def_gdn_gates;

    struct rdna3_def_moe_red_state {
        const ggml_cgraph * cg            = nullptr;
        const ggml_tensor * moe_dst       = nullptr;
        const ggml_tensor * experts       = nullptr;
        const ggml_tensor * weights       = nullptr;
        int                 n_expert_used = 0;
        void clear() { cg = nullptr; moe_dst = nullptr; experts = nullptr; weights = nullptr; n_expert_used = 0; }
    };
    rdna3_def_moe_red_state rdna3_def_moe_red;

    struct rdna3_def_fill_tkm_state {
        const ggml_cgraph * cg    = nullptr;
        const ggml_tensor * tkm_n = nullptr;
        float               val   = 0.0f;
        void clear() { cg = nullptr; tkm_n = nullptr; val = 0.0f; }
    };
    rdna3_def_fill_tkm_state rdna3_def_fill_tkm;

    struct rdna3_active_sparse_fa_state {
        const ggml_cgraph * cg   = nullptr;
        const ggml_tensor * fa_n = nullptr;
        void clear() { cg = nullptr; fa_n = nullptr; }
    };
    rdna3_active_sparse_fa_state rdna3_active_sparse_fa;

    struct rdna3_def_v_fwht_state {
        const ggml_cgraph * cg    = nullptr;
        const ggml_tensor * sr_n  = nullptr;
        const ggml_tensor * v_raw = nullptr;
        void clear() { cg = nullptr; sr_n = nullptr; v_raw = nullptr; }
    };
    rdna3_def_v_fwht_state rdna3_def_v_fwht;

    void clear_rdna3_deferred_fusions() {
        rdna3_def_gdn_gates.clear();
        rdna3_def_moe_red.clear();
        rdna3_def_fill_tkm.clear();
        rdna3_active_sparse_fa.clear();
        rdna3_def_v_fwht.clear();
    }

    void * rdna3_mmb_state = nullptr;
    void * rdna3_rocblas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};

    uint32_t * rdna3_router_counters[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};

    uint32_t * ensure_rdna3_router_counter(int dev, int s_no) {
        if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || s_no < 0 || s_no >= GGML_CUDA_MAX_STREAMS) {
            return nullptr;
        }
        if (!rdna3_router_counters[dev][s_no]) {
            ggml_cuda_set_device(dev);
            uint32_t * ptr = nullptr;
            if (cudaMalloc(&ptr, sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            if (cudaMemset(ptr, 0, sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaFree(ptr);
                return nullptr;
            }
            rdna3_router_counters[dev][s_no] = ptr;
        }
        return rdna3_router_counters[dev][s_no];
    }

    void destroy_rdna3_router_counters() {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
                if (rdna3_router_counters[d][s]) {
                    (void) cudaFree(rdna3_router_counters[d][s]);
                    rdna3_router_counters[d][s] = nullptr;
                }
            }
        }
    }

    const ggml_tensor * rdna3_dflash2_vocab_lut = nullptr;
#endif
};
