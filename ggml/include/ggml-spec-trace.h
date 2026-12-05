#pragma once

#ifdef SPEC_TIMING_TRACE

#include "ggml.h"

#include <chrono>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

GGML_API bool ggml_spec_trace_enabled(void);
GGML_API bool ggml_spec_trace_copy_audit(void);
GGML_API void ggml_spec_trace_logf(const char * fmt, ...);
GGML_API void ggml_spec_trace_flush(void);

#ifdef __cplusplus
}

inline int64_t ggml_spec_trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

#endif // SPEC_TIMING_TRACE
