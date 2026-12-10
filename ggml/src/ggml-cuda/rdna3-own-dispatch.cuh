#pragma once

#if defined(GGML_USE_HIP) && !defined(_WIN32)

#include "common.cuh"
#include <cstddef>
#include <functional>
#include <memory>

bool ggml_rdna3_own_dispatch_enabled();
bool ggml_rdna3_own_dispatch_log();

class ggml_rdna3_own_dispatch {
public:
    ggml_rdna3_own_dispatch(int device, cudaStream_t stream);
    ggml_rdna3_own_dispatch(const ggml_rdna3_own_dispatch &) = delete;
    ggml_rdna3_own_dispatch & operator=(const ggml_rdna3_own_dispatch &) = delete;
    ~ggml_rdna3_own_dispatch();

    bool launch(cudaGraphExec_t graph, size_t nodes, cudaError_t & err,
                const std::function<bool(cudaGraphExec_t)> & alive);
    void forget(cudaGraphExec_t graph);
    void mark_stream_dirty();

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

#endif
