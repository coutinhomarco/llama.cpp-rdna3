#if defined(GGML_USE_HIP) && !defined(_WIN32)

#include "rdna3-own-dispatch.cuh"
#include "rdna3-kacq.cuh"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

__global__ void rdna3_own_dispatch_probe_kernel(unsigned long long * out) {
    if (threadIdx.x != 0) {
        return;
    }
    out[0] = (unsigned long long) (uintptr_t) __builtin_amdgcn_queue_ptr();
    out[1] = (unsigned long long) (uintptr_t) __builtin_amdgcn_dispatch_ptr();
    __threadfence_system();
    *(volatile unsigned long long *) &out[2] = 1ull;
}

__global__ void rdna3_own_dispatch_stream_fence_kernel() {}

struct OwnDispatchHsa {
    uint64_t (*add_write_index)(const hsa_queue_t *, uint64_t) = nullptr;
    uint64_t (*load_write_index)(const hsa_queue_t *) = nullptr;
    uint64_t (*load_read_index)(const hsa_queue_t *) = nullptr;
    void (*store_doorbell)(hsa_signal_t, hsa_signal_value_t) = nullptr;
    hsa_status_t (*memory_copy)(void *, const void *, size_t) = nullptr;
    hsa_status_t (*ext_table)(uint16_t, uint16_t, size_t, void *) = nullptr;
    bool ok = false;

    static const OwnDispatchHsa & get() {
        static const OwnDispatchHsa h = [] {
            OwnDispatchHsa r;
            void * lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
            if (lib == nullptr) {
                return r;
            }
            r.add_write_index  = (uint64_t (*)(const hsa_queue_t *, uint64_t)) dlsym(lib, "hsa_queue_add_write_index_scacq_screl");
            r.load_write_index = (uint64_t (*)(const hsa_queue_t *)) dlsym(lib, "hsa_queue_load_write_index_scacquire");
            r.load_read_index  = (uint64_t (*)(const hsa_queue_t *)) dlsym(lib, "hsa_queue_load_read_index_scacquire");
            r.store_doorbell   = (void (*)(hsa_signal_t, hsa_signal_value_t)) dlsym(lib, "hsa_signal_store_screlease");
            r.memory_copy      = (hsa_status_t (*)(void *, const void *, size_t)) dlsym(lib, "hsa_memory_copy");
            r.ext_table        = (hsa_status_t (*)(uint16_t, uint16_t, size_t, void *)) dlsym(lib, "hsa_system_get_major_extension_table");
            r.ok = r.add_write_index && r.load_write_index && r.load_read_index && r.store_doorbell && r.memory_copy;
            return r;
        }();
        return h;
    }
};

} // namespace

bool ggml_rdna3_own_dispatch_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("GGML_RDNA3_OWN_DISPATCH");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool ggml_rdna3_own_dispatch_log() {
    static const bool on = [] {
        const char * v = std::getenv("GGML_RDNA3_OWN_DISPATCH_LOG");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

static bool ggml_rdna3_own_dispatch_no_drop_acq() {
    static const bool on = [] {
        const char * v = std::getenv("GGML_RDNA3_OWN_DISPATCH_NO_DROP_ACQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

struct ggml_rdna3_own_dispatch::impl {
    static constexpr int    kFirstCapture = 2;
    static constexpr size_t kKargAlign    = 256;

    struct Tape {
        int launches = 0;
        bool dead = false;
        bool ready = false;
        std::vector<hsa_kernel_dispatch_packet_t> cap;
        std::vector<std::vector<uint8_t>> cap_args;
        std::vector<hsa_kernel_dispatch_packet_t> pk;
        std::vector<uint32_t> hdr;
        char * karg = nullptr;
    };

    struct KInfo {
        uint32_t karg = 0;
        bool pro = false;
        bool ok  = false;
    };

    int device_;
    cudaStream_t stream_;
    bool broken_ = false;
    hsa_queue_t * q_ = nullptr;
    amd_signal_t * sig_ = nullptr;
    int64_t sig_next_ = 0;
    unsigned long long * probe_ = nullptr;
    std::unordered_map<cudaGraphExec_t, Tape> tapes_;
    std::unordered_map<uint64_t, KInfo> kinfo_;
    std::unordered_map<uint64_t, uint32_t> sym_karg_;
    std::map<uint64_t, std::string> names_;
    std::vector<char *> retired_;
    bool stream_dirty_ = true;

    impl(int device, cudaStream_t stream) : device_(device), stream_(stream) {}

    ~impl() {
        for (auto & kv : tapes_) {
            if (kv.second.karg != nullptr) {
                (void) cudaFree(kv.second.karg);
            }
        }
        for (char * p : retired_) {
            (void) cudaFree(p);
        }
        if (sig_ != nullptr) {
            (void) cudaFree(sig_);
        }
        if (probe_ != nullptr) {
            (void) cudaFreeHost(probe_);
        }
    }

    void reclaim_retired() {
        if (retired_.size() >= 16) {
            if (hipStreamQuery(stream_) == hipSuccess) {
                for (char * p : retired_) {
                    (void) cudaFree(p);
                }
                retired_.clear();
            } else {
                (void) hipGetLastError();
            }
        }
    }

    void retire(char * p) {
        if (p != nullptr) {
            retired_.push_back(p);
        }
        reclaim_retired();
    }

    void mark_stream_dirty() {
        stream_dirty_ = true;
    }

    bool flush_stream_dirty() {
        if (!stream_dirty_) {
            return true;
        }
        rdna3_own_dispatch_stream_fence_kernel<<<1, 1, 0, stream_>>>();
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
        stream_dirty_ = false;
        return true;
    }

    void forget(cudaGraphExec_t graph) {
        auto it = tapes_.find(graph);
        if (it == tapes_.end()) {
            return;
        }
        retire(it->second.karg);
        tapes_.erase(it);
    }

    bool fail(const char * why) {
        broken_ = true;
        (void) cudaGetLastError();
        std::fprintf(stderr, "rdna3 own-dispatch: card %d: %s - keeping hipGraphLaunch\n", device_, why);
        return false;
    }

    bool setup() {
        if (q_ != nullptr) {
            return true;
        }
        const OwnDispatchHsa & h = OwnDispatchHsa::get();
        if (!h.ok) {
            return fail("ROCr queue functions not found");
        }
        if (probe_ == nullptr) {
            if (cudaHostAlloc((void **) &probe_, 64, cudaHostAllocMapped) != cudaSuccess) {
                probe_ = nullptr;
                return fail("probe buffer");
            }
            std::memset(probe_, 0, 64);
            rdna3_own_dispatch_probe_kernel<<<1, 32, 0, stream_>>>(probe_);
            if (cudaGetLastError() != cudaSuccess) {
                return fail("probe kernel launch");
            }
            return false;
        }
        if (((volatile unsigned long long *) probe_)[2] != 1) {
            return false;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        auto * q = (hsa_queue_t *) (uintptr_t) probe_[0];
        const uint64_t pkt = probe_[1];
        if (q == nullptr || q->base_address == nullptr || q->size == 0 || (q->size & (q->size - 1)) != 0 ||
            pkt < (uint64_t) (uintptr_t) q->base_address ||
            pkt >= (uint64_t) (uintptr_t) q->base_address + 64ull * q->size) {
            return fail("stream HSA queue not identified");
        }
        q_ = q;
        if (cudaMalloc((void **) &sig_, sizeof(amd_signal_t)) != cudaSuccess) {
            sig_ = nullptr;
            return fail("signal alloc");
        }
        amd_signal_t s;
        std::memset(&s, 0, sizeof s);
        s.kind = AMD_SIGNAL_KIND_USER;
        s.value = sig_next_ = (int64_t) 1 << 60;
        if (cudaMemcpy(sig_, &s, sizeof s, cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("signal init");
        }
        if (ggml_rdna3_own_dispatch_log()) {
            std::fprintf(stderr, "rdna3 own-dispatch: card %d: HSA queue %p (%u packets)\n",
                         device_, (void *) q_, q_->size);
        }
        return true;
    }

    void prune(cudaGraphExec_t keep, const std::function<bool(cudaGraphExec_t)> & alive) {
        for (auto it = tapes_.begin(); it != tapes_.end();) {
            if (it->first != keep && !alive(it->first)) {
                retire(it->second.karg);
                it = tapes_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void refresh_loader_symbols() {
        const OwnDispatchHsa & h = OwnDispatchHsa::get();
        hsa_ven_amd_loader_1_03_pfn_t ld;
        std::memset(&ld, 0, sizeof ld);
        if (h.ext_table != nullptr &&
            h.ext_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof ld, &ld) == HSA_STATUS_SUCCESS &&
            ld.hsa_ven_amd_loader_iterate_executables != nullptr) {
            void * lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
            using SymFn  = hsa_status_t (*)(hsa_executable_t, hsa_status_t (*)(hsa_executable_t, hsa_executable_symbol_t, void *), void *);
            using InfoFn = hsa_status_t (*)(hsa_executable_symbol_t, hsa_executable_symbol_info_t, void *);
            static SymFn  iter = lib ? (SymFn)  dlsym(lib, "hsa_executable_iterate_symbols") : nullptr;
            static InfoFn info = lib ? (InfoFn) dlsym(lib, "hsa_executable_symbol_get_info") : nullptr;
            if (iter != nullptr && info != nullptr) {
                struct Ctx {
                    std::unordered_map<uint64_t, uint32_t> * sym_karg;
                    std::map<uint64_t, std::string> * names;
                } ctx{&sym_karg_, &names_};
                ld.hsa_ven_amd_loader_iterate_executables(
                    [](hsa_executable_t ex, void * d) -> hsa_status_t {
                        iter(ex, [](hsa_executable_t, hsa_executable_symbol_t s, void * d2) -> hsa_status_t {
                            hsa_symbol_kind_t k;
                            if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &k) != HSA_STATUS_SUCCESS ||
                                k != HSA_SYMBOL_KIND_KERNEL) {
                                return HSA_STATUS_SUCCESS;
                            }
                            uint64_t obj = 0;
                            if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &obj) != HSA_STATUS_SUCCESS || obj == 0) {
                                return HSA_STATUS_SUCCESS;
                            }
                            auto * c = (Ctx *) d2;
                            uint32_t ksz = 0;
                            if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ksz) == HSA_STATUS_SUCCESS) {
                                (*c->sym_karg)[obj] = ksz;
                            }
                            if (c->names->find(obj) == c->names->end()) {
                                uint32_t len = 0;
                                if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len) == HSA_STATUS_SUCCESS) {
                                    std::string n(len, '\0');
                                    if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME, &n[0]) == HSA_STATUS_SUCCESS) {
                                        (*c->names)[obj] = std::move(n);
                                    }
                                }
                            }
                            return HSA_STATUS_SUCCESS;
                        }, d);
                        return HSA_STATUS_SUCCESS;
                    },
                    &ctx);
            }
        }
    }

    const KInfo & kinfo(uint64_t kobj) {
        auto it = kinfo_.find(kobj);
        if (it != kinfo_.end()) {
            return it->second;
        }
        KInfo k;
        const OwnDispatchHsa & h = OwnDispatchHsa::get();
        uint8_t kd[64];
        if (h.memory_copy(kd, (const void *) (uintptr_t) kobj, sizeof kd) == HSA_STATUS_SUCCESS) {
            uint32_t kd_ka = 0;
            int64_t entry = 0;
            std::memcpy(&kd_ka, kd + 8, 4);
            std::memcpy(&entry, kd + 16, 8);
            auto sit = sym_karg_.find(kobj);
            if (sit == sym_karg_.end()) {
                refresh_loader_symbols();
                sit = sym_karg_.find(kobj);
            }
            const uint32_t sym_ka = (sit != sym_karg_.end()) ? sit->second : 0u;
            const uint32_t ka = std::max(kd_ka, sym_ka);
            k.karg = ka;
            k.ok = true;
            if (kd_ka >= 256 + 8 && ka == kd_ka) {
                uint32_t code[96];
                if (h.memory_copy(code, (const void *) (uintptr_t) (kobj + (uint64_t) entry), sizeof code) == HSA_STATUS_SUCCESS) {
                    static const uint32_t want[4][2] = {
                        {0xE0B00000u, 0}, {0xE0AC0000u, 0}, {0xF4800000u, 0}, {0xF4840000u, 0}
                    };
                    int m = 0;
                    for (int i = 0; i + 1 < 96 && m < 4; ++i) {
                        if (code[i] == want[m][0] && code[i + 1] == want[m][1]) {
                            ++m;
                            ++i;
                        }
                    }
                    k.pro = (m == 4);
                }
            }
        }
        return kinfo_.emplace(kobj, k).first->second;
    }

    std::string kname(uint64_t kobj) {
        auto it = names_.find(kobj);
        if (it == names_.end()) {
            refresh_loader_symbols();
            it = names_.find(kobj);
        }
        return it == names_.end() ? std::string("?") : it->second;
    }

    bool snap(cudaGraphExec_t graph, std::vector<hsa_kernel_dispatch_packet_t> & out, cudaError_t & err) {
        if (!flush_stream_dirty()) {
            err = hipErrorUnknown;
            return false;
        }
        const OwnDispatchHsa & h = OwnDispatchHsa::get();
        const uint64_t w0 = h.load_write_index(q_);
        err = cudaGraphLaunch(graph, stream_);
        const uint64_t w1 = h.load_write_index(q_);
        out.clear();
        if (err != cudaSuccess || w1 <= w0 || w1 - w0 > q_->size) {
            return false;
        }
        const auto * ring = (const hsa_kernel_dispatch_packet_t *) q_->base_address;
        out.reserve(w1 - w0);
        for (uint64_t k = w0; k < w1; ++k) {
            out.push_back(ring[k & (q_->size - 1)]);
        }
        return true;
    }

    bool snap_args(const std::vector<hsa_kernel_dispatch_packet_t> & p, std::vector<std::vector<uint8_t>> & args) {
        const OwnDispatchHsa & h = OwnDispatchHsa::get();
        args.assign(p.size(), {});
        uint64_t lo = ~0ull, hi = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            const KInfo & k = kinfo(p[i].kernel_object);
            if (!k.ok) {
                return false;
            }
            args[i].resize(k.karg);
            if (k.karg == 0) {
                if (p[i].kernarg_address != nullptr) {
                    return false;
                }
                continue;
            }
            if (p[i].kernarg_address == nullptr) {
                return false;
            }
            const uint64_t a = (uint64_t) (uintptr_t) p[i].kernarg_address;
            lo = std::min(lo, a);
            hi = std::max(hi, a + k.karg);
        }
        if (hi == 0) {
            return true;
        }
        if (hi - lo <= ((uint64_t) 16 << 20)) {
            std::vector<uint8_t> span(hi - lo);
            if (h.memory_copy(span.data(), (const void *) (uintptr_t) lo, span.size()) != HSA_STATUS_SUCCESS) {
                return false;
            }
            for (size_t i = 0; i < p.size(); ++i) {
                if (!args[i].empty()) {
                    std::memcpy(args[i].data(), span.data() + ((uint64_t) (uintptr_t) p[i].kernarg_address - lo),
                                args[i].size());
                }
            }
            return true;
        }
        for (size_t i = 0; i < p.size(); ++i) {
            if (!args[i].empty() &&
                h.memory_copy(args[i].data(), p[i].kernarg_address, args[i].size()) != HSA_STATUS_SUCCESS) {
                return false;
            }
        }
        return true;
    }

    static bool is_kernel(const hsa_kernel_dispatch_packet_t & p) {
        return p.kernel_object != 0 && p.workgroup_size_x != 0;
    }

    static int kernel_prefix(const std::vector<hsa_kernel_dispatch_packet_t> & p) {
        size_t nk = 0;
        while (nk < p.size() && is_kernel(p[nk])) {
            ++nk;
        }
        if (nk == p.size() || p.size() - nk > 2) {
            return -1;
        }
        for (size_t i = nk; i < p.size(); ++i) {
            const auto * b = (const hsa_barrier_and_packet_t *) &p[i];
            if (b->reserved0 != 0) {
                return -1;
            }
            for (int d = 0; d < 5; ++d) {
                if (b->dep_signal[d].handle != 0) {
                    return -1;
                }
            }
        }
        return (int) nk;
    }

    bool build(cudaGraphExec_t graph, Tape & t, size_t nodes) {
        const size_t n = t.cap.size();
        std::vector<size_t> off(n);
        size_t total = 0;
        for (size_t i = 0; i < n; ++i) {
            off[i] = total;
            total += (t.cap_args[i].size() + kKargAlign - 1) / kKargAlign * kKargAlign;
        }
        std::vector<uint8_t> host(total ? total : kKargAlign, 0);
        for (size_t i = 0; i < n; ++i) {
            if (!t.cap_args[i].empty()) {
                std::memcpy(host.data() + off[i], t.cap_args[i].data(), t.cap_args[i].size());
            }
        }
        const bool no_drop = ggml_rdna3_own_dispatch_no_drop_acq();
        for (size_t i = 0; i < n; ++i) {
            if (!no_drop && kinfo(t.cap[i].kernel_object).pro) {
                const uint64_t m = GGML_RDNA3_KACQ_MAGIC;
                std::memcpy(host.data() + off[i] + t.cap_args[i].size() - 256 + GGML_RDNA3_KACQ_MAGIC_OFFSET,
                            &m, sizeof m);
            }
        }
        if (cudaMalloc((void **) &t.karg, host.size()) != cudaSuccess) {
            t.karg = nullptr;
            (void) cudaGetLastError();
            t.dead = true;
            return true;
        }
        if (cudaMemcpy(t.karg, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            retire(t.karg);
            t.karg = nullptr;
            t.dead = true;
            return true;
        }
        t.pk = t.cap;
        t.hdr.resize(n);
        int keep = 0;
        std::map<std::string, int> kept;
        for (size_t i = 0; i < n; ++i) {
            auto & p = t.pk[i];
            p.kernarg_address = t.karg + off[i];
            p.reserved2 = 0;
            const bool first = (i == 0);
            const bool last  = (i + 1 == n);
            p.completion_signal.handle = last ? (uint64_t) (uintptr_t) sig_ : 0;
            const bool pro = !no_drop && kinfo(p.kernel_object).pro;
            const int acq = first ? HSA_FENCE_SCOPE_SYSTEM : (pro ? HSA_FENCE_SCOPE_NONE : HSA_FENCE_SCOPE_AGENT);
            const int rel = last ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            if (!pro) {
                ++keep;
                if (ggml_rdna3_own_dispatch_log()) {
                    ++kept[kname(p.kernel_object)];
                }
            }
            const uint16_t h = (uint16_t) ((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                                           (1 << HSA_PACKET_HEADER_BARRIER) |
                                           (acq << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                                           (rel << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE));
            t.hdr[i] = (uint32_t) h | ((uint32_t) t.cap[i].setup << 16);
        }
        t.cap.clear();
        t.cap_args.clear();
        t.ready = true;
        if (ggml_rdna3_own_dispatch_log()) {
            std::fprintf(stderr,
                         "rdna3 own-dispatch: card %d: exec %p (%zu nodes) captured: %zu packets, %d keep packet acquire\n",
                         device_, (void *) graph, nodes, n, keep);
            for (const auto & kv : kept) {
                std::fprintf(stderr, "rdna3 own-dispatch:   keeps acquire x%d %s\n",
                             kv.second, kv.first.c_str());
            }
        }
        return true;
    }

    bool capture(cudaGraphExec_t graph, Tape & t, size_t nodes, cudaError_t & err) {
        std::vector<hsa_kernel_dispatch_packet_t> p;
        const bool got = snap(graph, p, err);
        if (err != cudaSuccess) {
            return true;
        }
        const int nk = got ? kernel_prefix(p) : -1;
        auto give_up = [&](const char * why) {
            t.dead = true;
            t.cap.clear();
            t.cap_args.clear();
            if (ggml_rdna3_own_dispatch_log()) {
                std::fprintf(stderr, "rdna3 own-dispatch: card %d: exec %p (%zu nodes) stays on hipGraphLaunch: %s\n",
                             device_, (void *) graph, nodes, why);
            }
            return true;
        };
        if (nk < 0 || (size_t) nk != nodes) {
            if (t.launches < kFirstCapture + 3) {
                return true;
            }
            return give_up("packets do not map one kernel packet per node");
        }
        p.resize(nk);
        std::vector<std::vector<uint8_t>> args;
        if (!snap_args(p, args)) {
            return give_up("kernel arguments not readable");
        }
        if (t.cap.empty()) {
            t.cap = std::move(p);
            t.cap_args = std::move(args);
            return true;
        }
        bool same = (t.cap.size() == p.size());
        for (size_t i = 0; same && i < p.size(); ++i) {
            const auto & a = t.cap[i];
            const auto & b = p[i];
            same = (a.setup == b.setup || a.setup == 0 || b.setup == 0) &&
                   a.workgroup_size_x == b.workgroup_size_x &&
                   a.workgroup_size_y == b.workgroup_size_y &&
                   a.workgroup_size_z == b.workgroup_size_z &&
                   a.grid_size_x == b.grid_size_x &&
                   a.grid_size_y == b.grid_size_y &&
                   a.grid_size_z == b.grid_size_z &&
                   a.private_segment_size == b.private_segment_size &&
                   a.group_segment_size == b.group_segment_size &&
                   a.kernel_object == b.kernel_object &&
                   t.cap_args[i] == args[i];
        }
        for (size_t i = 0; same && i < p.size(); ++i) {
            if (t.cap[i].setup == 0) {
                t.cap[i].setup = (p[i].setup != 0 ? p[i].setup : 3);
            }
        }
        if (!same) {
            t.cap = std::move(p);
            t.cap_args = std::move(args);
            if (t.launches < kFirstCapture + 4) {
                return true;
            }
            return give_up("two launches did not submit identical packets");
        }
        return build(graph, t, nodes);
    }

    bool replay(Tape & t, cudaError_t & err) {
        const OwnDispatchHsa & h = OwnDispatchHsa::get();
        const uint64_t n = t.pk.size();
        if (h.load_write_index(q_) + n + 72 > h.load_read_index(q_) + q_->size) {
            return false;
        }
        if (!flush_stream_dirty()) {
            return false;
        }
        const uint64_t w = h.add_write_index(q_, n);
        while (w + n > h.load_read_index(q_) + q_->size) {
        }
        auto * ring = (hsa_kernel_dispatch_packet_t *) q_->base_address;
        const uint64_t mask = q_->size - 1;
        for (uint64_t i = 0; i < n; ++i) {
            hsa_kernel_dispatch_packet_t * p = &ring[(w + i) & mask];
            std::memcpy(((char *) p) + 4, ((const char *) &t.pk[i]) + 4, sizeof(*p) - 4);
            __atomic_store_n((uint32_t *) p, t.hdr[i], __ATOMIC_RELEASE);
        }
        h.store_doorbell(q_->doorbell_signal, (hsa_signal_value_t) (w + n - 1));
        --sig_next_;
        err = hipStreamWaitValue64(stream_, (void *) &sig_->value, (uint64_t) sig_next_, hipStreamWaitValueEq, ~0ull);
        return true;
    }

    bool launch(cudaGraphExec_t graph, size_t nodes, cudaError_t & err,
                const std::function<bool(cudaGraphExec_t)> & alive) {
        if (broken_ || nodes == 0) {
            return false;
        }
        Tape & t = tapes_[graph];
        if (t.dead) {
            return false;
        }
        if (t.ready) {
            return replay(t, err);
        }
        ++t.launches;
        if (!setup() || t.launches < kFirstCapture) {
            return false;
        }
        prune(graph, alive);
        return capture(graph, t, nodes, err);
    }
};

ggml_rdna3_own_dispatch::ggml_rdna3_own_dispatch(int device, cudaStream_t stream)
    : p_(std::make_unique<impl>(device, stream)) {}

ggml_rdna3_own_dispatch::~ggml_rdna3_own_dispatch() = default;

bool ggml_rdna3_own_dispatch::launch(cudaGraphExec_t graph, size_t nodes, cudaError_t & err,
                                     const std::function<bool(cudaGraphExec_t)> & alive) {
    return p_->launch(graph, nodes, err, alive);
}

void ggml_rdna3_own_dispatch::forget(cudaGraphExec_t graph) {
    p_->forget(graph);
}

void ggml_rdna3_own_dispatch::mark_stream_dirty() {
    p_->mark_stream_dirty();
}

#endif // GGML_USE_HIP && !_WIN32
