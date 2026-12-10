#pragma once

#define GGML_RDNA3_KACQ_MAGIC        0x5175616B61637121ull
#define GGML_RDNA3_KACQ_MAGIC_OFFSET 24

#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define GGML_RDNA3_KACQ()                                                                                               \
    do {                                                                                                                \
        if (((const unsigned long long *) __builtin_amdgcn_implicitarg_ptr())[GGML_RDNA3_KACQ_MAGIC_OFFSET / 8] ==      \
                GGML_RDNA3_KACQ_MAGIC) {                                                                                \
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");                                                          \
            asm volatile("s_gl1_inv\n\ts_dcache_inv" ::: "memory");                                                     \
        }                                                                                                               \
    } while (0)
#else
#define GGML_RDNA3_KACQ()
#endif
