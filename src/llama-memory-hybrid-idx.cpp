#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }
        dev_kpool_invalidate_all();

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
    if (p0 == 0) {
        dev_kpool_invalidate_all();
    }
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct kpool_cell {
    llama_pos pos  = 0;
    uint32_t  cell = 0;
    uint64_t  ord  = 0;

    bool operator<(const kpool_cell & o) const {
        if (pos != o.pos) { return pos < o.pos; }
        if (ord != o.ord) { return ord < o.ord; }
        return cell < o.cell;
    }
};

struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<kpool_cell> cells; // Position and stream local cells, sorted by (pos, ord, cell).
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Persistent device-resident kpool metadata (WS-18D: GGML_RDNA3_PERSISTENT_KPOOL_META)
struct llama_memory_hybrid_idx::kpool_dev_meta {
    ggml_context_ptr        ctx_meta;
    ggml_backend_buffer_ptr buf_meta;
    ggml_tensor *           dev_pool_cells = nullptr; // I32 [cap]
    ggml_tensor *           dev_pool_idxs  = nullptr; // I32 [kpool, cap]
    uint32_t                cap            = 0;
    uint32_t                kpool          = 0;

    std::vector<int32_t>    h_pool_cells;
    std::vector<int32_t>    h_pool_idxs;
    uint32_t                synced_n_real   = 0;
    uint32_t                synced_n_pad    = 0;
    int32_t                 synced_sentinel = -1;
    int32_t                 synced_dummy    = -1;
    llama_seq_id            synced_seq      = -1;
    bool                    dirty_all       = true;
    uint32_t                dirty_from_pool = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::unique_ptr<llama_memory_hybrid_idx::kpool_stamp_buf> stamps;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    static const uint32_t quantum = []() -> uint32_t {
        const char * s = std::getenv("GGML_RDNA3_KV_PAD_STRIDE_FIX");
        if (!s || s[0] == '0') {
            return 64u;
        }
        int v = std::atoi(s);
        uint32_t pad = (v >= 256 && (v % 256) == 0) ? (uint32_t) v : 512u;
        return std::max<uint32_t>(64u, pad / 4u);
    }();
    const uint64_t padded = (((uint64_t) n_pool + 1 + quantum - 1) / quantum) * quantum;
    return std::max<uint32_t>(quantum, (uint32_t) padded);
}

// Rank of (pos, ord, cell) in a sequence's cells sorted by position then insertion order then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<kpool_cell> & cells, llama_pos pos, uint64_t ord, uint32_t cell) {
    const kpool_cell key { pos, cell, ord };
    auto it = std::lower_bound(cells.begin(), cells.end(), key);
    return it != cells.end() && it->cell == cell && it->pos == pos && it->ord == ord ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

std::unique_ptr<llama_memory_hybrid_idx::kpool_stamp_buf> llama_memory_hybrid_idx::kpool_stamp_acquire() {
    if (kpool_stamps) {
        return std::move(kpool_stamps);
    }
    return std::make_unique<kpool_stamp_buf>();
}

void llama_memory_hybrid_idx::kpool_stamp_release(std::unique_ptr<kpool_stamp_buf> buf) {
    if (buf && !kpool_stamps) {
        kpool_stamps = std::move(buf);
    }
}

bool llama_memory_hybrid_idx::has_dev_kpool() const {
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_RDNA3_PERSISTENT_KPOOL_META");
        return !s || s[0] != '0';
    }();
    if (!enabled || !mem_idx || get_kpool() == 0) {
        return false;
    }
    if (!kpool_dev) {
        ggml_backend_buffer_type_t dev_buft = nullptr;
        {
            const size_t psize = ggml_tensor_overhead() * 8;
            std::vector<uint8_t> pbuf(psize);
            ggml_init_params pp = { psize, pbuf.data(), true };
            ggml_context * pctx = ggml_init(pp);
            ggml_tensor * pq = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, 128, 4, 1, 1);
            ggml_tensor * pk = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, 128, 1, 4, 1);
            ggml_tensor * pw = ggml_new_tensor_4d(pctx, GGML_TYPE_F32,   4, 1, 1, 1);
            ggml_tensor * pm = ggml_new_tensor_4d(pctx, GGML_TYPE_I32,   2, 1, 1, 1);
            ggml_tensor * pop = ggml_lightning_indexer(pctx, pq, pk, pw, pm);
            for (const auto & kv : mem_idx->memory_breakdown()) {
                if (kv.first && !ggml_backend_buft_is_host(kv.first) && kv.second > 0) {
                    ggml_backend_dev_t dev = ggml_backend_buft_get_device(kv.first);
                    if (dev && ggml_backend_dev_supports_op(dev, pop)) {
                        dev_buft = kv.first;
                        break;
                    }
                }
            }
            ggml_free(pctx);
        }
        if (!dev_buft) {
            return false;
        }
        const uint32_t kpool = get_kpool();
        const uint32_t n_pool_max = (mem_idx->get_size() / kpool) * mem_idx->get_n_seq_max();
        const uint32_t cap = kpool_pad(n_pool_max);

        auto dev = std::make_unique<kpool_dev_meta>();
        dev->cap   = cap;
        dev->kpool = kpool;
        ggml_init_params ip = {
            /* .mem_size   = */ ggml_tensor_overhead() * 4,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        dev->ctx_meta.reset(ggml_init(ip));
        if (!dev->ctx_meta) {
            return false;
        }
        dev->dev_pool_cells = ggml_new_tensor_1d(dev->ctx_meta.get(), GGML_TYPE_I32, cap);
        dev->dev_pool_idxs  = ggml_new_tensor_2d(dev->ctx_meta.get(), GGML_TYPE_I32, kpool, cap);
        dev->buf_meta.reset(ggml_backend_alloc_ctx_tensors_from_buft(dev->ctx_meta.get(), dev_buft));
        if (!dev->buf_meta) {
            return false;
        }
        dev->h_pool_cells.resize(cap, 0);
        dev->h_pool_idxs.resize((size_t) cap * kpool, 0);
        const_cast<llama_memory_hybrid_idx *>(this)->kpool_dev = std::move(dev);
    }
    return kpool_dev != nullptr && kpool_dev->dev_pool_cells != nullptr && kpool_dev->dev_pool_idxs != nullptr;
}

ggml_tensor * llama_memory_hybrid_idx::get_dev_pool_cells() const {
    return kpool_dev ? kpool_dev->dev_pool_cells : nullptr;
}

ggml_tensor * llama_memory_hybrid_idx::get_dev_pool_idxs() const {
    return kpool_dev ? kpool_dev->dev_pool_idxs : nullptr;
}

void llama_memory_hybrid_idx::dev_kpool_invalidate_all() {
    if (kpool_dev) {
        kpool_dev->dirty_all       = true;
        kpool_dev->dirty_from_pool = 0;
    }
}

void llama_memory_hybrid_idx::dev_kpool_invalidate_from(uint32_t pool_idx) {
    if (kpool_dev) {
        kpool_dev->dirty_from_pool = std::min(kpool_dev->dirty_from_pool, pool_idx);
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), kpool_cell{ stale, 0, 0 });
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                if (!kpool_dev || kpool_dev->synced_seq == s) {
                    dev_kpool_invalidate_from((uint32_t) sq.pools.size());
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            const size_t n_prev = sq.cells.size();
            if (stale == POS_CLEAN) {
                const kpool_cell last = sq.cells.back();
                for (auto it = sp.lower_bound({ last.pos, 0 }); it != sp.end(); ++it) {
                    const kpool_cell cur { it->first, it->second, cells.ord_get(it->second) };
                    if (last < cur) {
                        sq.cells.push_back(cur);
                    }
                }
            } else {
                for (auto it = sp.lower_bound({ stale, 0 }); it != sp.end(); ++it) {
                    sq.cells.push_back({ it->first, it->second, cells.ord_get(it->second) });
                }
            }
            if (sq.cells.size() - n_prev > 1) {
                std::sort(sq.cells.begin() + n_prev, sq.cells.end());
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            if ((!sq.cells.empty() || !sp.empty()) && (!kpool_dev || kpool_dev->synced_seq == s)) {
                dev_kpool_invalidate_all();
            }
            sq.cells.clear();
            sq.cells.reserve(sp.size());
            for (const auto & pc : sp) {
                sq.cells.push_back({ pc.first, pc.second, cells.ord_get(pc.second) });
            }
            std::sort(sq.cells.begin(), sq.cells.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].pos;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].pos != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() {
    if (mem != nullptr && kpool_st && kpool_st->stamps) {
        mem->kpool_stamp_release(std::move(kpool_st->stamps));
    }
}

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    if (!st.stamps) {
        st.stamps = mem->kpool_stamp_acquire();
    }
    auto & sb = *st.stamps;

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    sb.new_pools.clear();
    if (++sb.generation == 0) {
        std::fill(sb.is_new.begin(),  sb.is_new.end(),  0);
        std::fill(sb.rep_gen.begin(), sb.rep_gen.end(), 0);
        sb.generation = 1;
    }
    sb.is_new.resize(lay.n_pool_real, 0);
    sb.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].cell;
        if (sb.rep_gen[rep] != sb.generation) {
            sb.rep_gen[rep] = sb.generation;
            sb.is_new[pool_start[s] + k] = sb.generation;
            sb.new_pools.emplace_back(s, (uint32_t) k);
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].pos < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == sb.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const uint32_t cell_i = sinfo->idxs[i / n_tps][i % n_tps];
                const int64_t r = kpool_rank(sq.cells, p, idx->get_cells(s).ord_get(cell_i), cell_i);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].pos; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].pos) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

bool llama_memory_hybrid_idx_context::has_dev_kpool() const {
    return mem != nullptr && mem->has_dev_kpool();
}

ggml_tensor * llama_memory_hybrid_idx_context::view_dev_pool_cells(ggml_context * ctx, uint32_t n_pool) const {
    GGML_ASSERT(has_dev_kpool());
    ggml_tensor * base = mem->get_dev_pool_cells();
    GGML_ASSERT((int64_t) n_pool <= base->ne[0]);
    return ggml_view_1d(ctx, base, n_pool, 0);
}

ggml_tensor * llama_memory_hybrid_idx_context::view_dev_pool_idxs(ggml_context * ctx, uint32_t n_pool) const {
    GGML_ASSERT(has_dev_kpool());
    ggml_tensor * base = mem->get_dev_pool_idxs();
    GGML_ASSERT((int64_t) n_pool <= base->ne[1]);
    return ggml_view_2d(ctx, base, base->ne[0], n_pool, base->nb[1], 0);
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    const bool dev_meta = mem->get_dev_kpool_meta() != nullptr &&
        pool_cells->view_src == mem->get_dev_pool_cells() &&
        pool_idxs->view_src  == mem->get_dev_pool_idxs();
    const bool range_mask = (pool_mask->type == GGML_TYPE_I32 && pool_mask->ne[0] == 2);
    if (!dev_meta) {
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.stamps != nullptr && st.stamps->is_new.size() == st.n_pool_real);
    GGML_ASSERT((range_mask || pool_mask->ne[0] == (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // WS-18D O(1) fast path: persistent device pool_cells/pool_idxs + incremental delta upload + analytic I32 range mask
    if (dev_meta && by_order && sel_mask == nullptr && ubatch->n_seqs_unq == 1) {
        const llama_seq_id s_act = ubatch->seq_id_unq[0];
        const auto & sq = lay.seqs[s_act];
        const auto & sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();
        const int32_t sentinel = (int32_t) n_kv;
        const uint32_t n_pool_real = (uint32_t) sq.pools.size();
        GGML_ASSERT(n_pool_real == st.n_pool_ub && n_pool_real < n_pool);

        // 1. O(n_tokens * log N) ranks for causal pool bounds and tail cells
        std::array<int64_t, 8> rank_arr;
        std::vector<int64_t> rank_vec;
        int64_t * rank_p = (n_tokens <= 8) ? rank_arr.data() : (rank_vec.resize(n_tokens), rank_vec.data());
        const auto & idx_cells = mem->get_mem_idx()->get_cells(s_act);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const uint32_t cell_i = sinfo.idxs[i / n_tps][i % n_tps];
            rank_p[i] = kpool_rank(sq.cells, ubatch->pos[i], idx_cells.ord_get(cell_i), cell_i);
            GGML_ASSERT(rank_p[i] >= 0);
        }

        // 2. O(n_new) new pool metadata (zero scan over all 30K pools!)
        int32_t * nidx = (int32_t *) new_pool_idxs->data;
        int64_t * nrep = (int64_t *) new_pool_rep->data;
        int32_t * npos = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;
        if (npos != nullptr) {
            std::fill(npos, npos + 4*n_new_g, 0);
        }
        uint32_t i_new = 0;
        for (const auto & np : st.stamps->new_pools) {
            const auto & nsq = lay.seqs[np.first];
            const uint32_t j   = nsq.pools[np.second];
            const uint32_t rep = nsq.cells[j + kpool - 1].cell;
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(nsq, nsq.cells[j + k].cell);
            }
            nrep[i_new] = gcell(nsq, rep);
            if (npos != nullptr) {
                const uint32_t c = nsq.cells[j].cell;
                const auto &   e = mem->get_mem_idx()->get_cells(np.first).ext_get(c);
                npos[0*n_new_g + i_new] = nsq.cells[j].pos;
                npos[1*n_new_g + i_new] = e.y;
                npos[2*n_new_g + i_new] = e.x;
                npos[3*n_new_g + i_new] = nsq.cells[j].pos;
            }
            ++i_new;
        }
        GGML_ASSERT(i_new == n_new);

        // O(1) non-rep pad cells when n_new_g > n_new: in order mode, reps are strictly at pi*kpool + (kpool - 1).
        // Every cell at idx = (p / (kpool - 1))*kpool + (p % (kpool - 1)) is guaranteed NOT a rep!
        if (n_new_g > n_new) {
            const uint32_t need = n_new_g - n_new;
            const size_t n_non_rep_order = (kpool >= 2) ? ((sq.cells.size() / kpool) * (kpool - 1) + (sq.cells.size() % kpool)) : 0;
            const bool fast_pad = (n_stream_kv == 1 && kpool >= 2 && need <= n_non_rep_order && st.n_pool_real == n_pool_real);
            if (fast_pad) {
                for (uint32_t p = 0; p < need; ++p) {
                    const size_t c_idx = (size_t) (p / (kpool - 1)) * kpool + (p % (kpool - 1));
                    const int64_t pad_cell = gcell(sq, sq.cells[c_idx].cell);
                    const uint32_t idx_o = n_new + p;
                    for (uint32_t k = 0; k < kpool; ++k) {
                        nidx[(size_t) idx_o*kpool + k] = (int32_t) pad_cell;
                    }
                    nrep[idx_o] = pad_cell;
                }
            } else {
                const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
                std::vector<uint8_t> is_rep(n_cells, 0);
                for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    const auto & lsq = lay.seqs[s];
                    for (size_t pi = 0; pi < lsq.pools.size(); ++pi) {
                        is_rep[gcell(lsq, lsq.cells[lsq.pools[pi] + kpool - 1].cell)] = 1;
                    }
                }
                int64_t pad_cell = 0;
                for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
                    while (pad_cell < n_cells && is_rep[pad_cell]) {
                        ++pad_cell;
                    }
                    GGML_ASSERT(pad_cell < n_cells);
                    for (uint32_t k = 0; k < kpool; ++k) {
                        nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
                    }
                    nrep[i] = pad_cell;
                }
            }
        }

        // 3. O(1) incremental sync of persistent device dev_pool_cells & dev_pool_idxs
        auto * dm = mem->get_dev_kpool_meta();
        int32_t dummy_cell = 0;
        if (!sq.cells.empty()) {
            dummy_cell = (int32_t) gcell(sq, sq.cells[0].cell);
        } else {
            dummy_cell = (int32_t) gcell(sq, sinfo.idxs[0][0]);
        }

        const bool full_sync = dm->dirty_all || (dm->synced_seq != s_act);
        uint32_t u_lo = n_pool;
        uint32_t u_hi = 0;

        const uint32_t real_lo = full_sync ? 0u : std::min(dm->dirty_from_pool, dm->synced_n_real);
        if (real_lo < n_pool_real) {
            for (uint32_t ip = real_lo; ip < n_pool_real; ++ip) {
                const uint32_t j = sq.pools[ip];
                dm->h_pool_cells[ip] = (int32_t) gcell(sq, sq.cells[j + kpool - 1].cell);
                for (uint32_t k = 0; k < kpool; ++k) {
                    dm->h_pool_idxs[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].cell;
                }
            }
            u_lo = std::min(u_lo, real_lo);
            u_hi = std::max(u_hi, n_pool_real);
        }

        // Padded tail [n_pool_real .. n_pool)
        const bool tail_meta_changed = full_sync || (dm->synced_sentinel != sentinel) || (dm->synced_dummy != dummy_cell);
        uint32_t tail_lo = n_pool;
        uint32_t tail_hi = n_pool_real;
        if (tail_meta_changed) {
            tail_lo = n_pool_real;
            tail_hi = n_pool;
        } else {
            if (n_pool_real < dm->synced_n_real) {
                tail_lo = std::min(tail_lo, n_pool_real);
                tail_hi = std::max(tail_hi, std::min(dm->synced_n_real, n_pool));
            }
            if (n_pool > dm->synced_n_pad) {
                tail_lo = std::min(tail_lo, std::max(n_pool_real, dm->synced_n_pad));
                tail_hi = std::max(tail_hi, n_pool);
            }
        }
        if (tail_lo < tail_hi) {
            for (uint32_t ip = tail_lo; ip < tail_hi; ++ip) {
                dm->h_pool_cells[ip] = dummy_cell;
                for (uint32_t k = 0; k < kpool; ++k) {
                    dm->h_pool_idxs[(size_t) ip*kpool + k] = sentinel;
                }
            }
            u_lo = std::min(u_lo, tail_lo);
            u_hi = std::max(u_hi, tail_hi);
        }

        if (u_lo < u_hi) {
            const uint32_t cnt = u_hi - u_lo;
            ggml_backend_t dev_be = mem->get_dev_backend();
            const bool use_async = dev_be != nullptr && cnt <= 64 &&
                ggml_backend_supports_buft(dev_be, ggml_backend_buffer_get_type(dm->buf_meta.get()));
            if (use_async) {
                ggml_backend_tensor_set_async(dev_be, dm->dev_pool_cells, dm->h_pool_cells.data() + u_lo,
                        (size_t) u_lo * sizeof(int32_t), (size_t) cnt * sizeof(int32_t));
                ggml_backend_tensor_set_async(dev_be, dm->dev_pool_idxs, dm->h_pool_idxs.data() + (size_t) u_lo * kpool,
                        (size_t) u_lo * kpool * sizeof(int32_t), (size_t) cnt * kpool * sizeof(int32_t));
            } else {
                if (dev_be != nullptr) {
                    ggml_backend_synchronize(dev_be);
                }
                ggml_backend_tensor_set(dm->dev_pool_cells, dm->h_pool_cells.data() + u_lo,
                        (size_t) u_lo * sizeof(int32_t), (size_t) cnt * sizeof(int32_t));
                ggml_backend_tensor_set(dm->dev_pool_idxs, dm->h_pool_idxs.data() + (size_t) u_lo * kpool,
                        (size_t) u_lo * kpool * sizeof(int32_t), (size_t) cnt * kpool * sizeof(int32_t));
            }
        }

        dm->synced_n_real   = n_pool_real;
        dm->synced_n_pad    = n_pool;
        dm->synced_sentinel = sentinel;
        dm->synced_dummy    = dummy_cell;
        dm->synced_seq      = s_act;
        dm->dirty_all       = false;
        dm->dirty_from_pool = n_pool_real;

        // 4. Analytic causal pool_mask (32 B I32 [2, n_tokens]) or legacy F16 fallback
        if (range_mask) {
            int32_t * mr = (int32_t *) pool_mask->data;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                const uint32_t nv = std::min(n_pool_real, (uint32_t) ((rank_p[i] + 1) / kpool));
                mr[2*i + 0] = 0;
                mr[2*i + 1] = (int32_t) nv;
            }
        } else {
            ggml_fp16_t * data = (ggml_fp16_t *) pool_mask->data;
            const ggml_fp16_t keep = llama_cast<ggml_fp16_t>(0.0f);
            const ggml_fp16_t drop = llama_cast<ggml_fp16_t>(-INFINITY);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                ggml_fp16_t * row = data + (size_t) i*n_pool;
                const uint32_t nv = std::min(n_pool_real, (uint32_t) ((rank_p[i] + 1) / kpool));
                std::fill(row,      row + nv,     keep);
                std::fill(row + nv, row + n_pool, drop);
            }
        }

        // 5. Tail cells (O(n_tokens * kpool))
        int32_t * tidx = (int32_t *) tail_idxs->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const uint32_t n_tail = (uint32_t) ((rank_p[i] + 1) % kpool);
            for (uint32_t k = 0; k < kpool - 1; ++k) {
                if (k < n_tail) {
                    const size_t r = (size_t) rank_p[i] - (n_tail - 1 - k);
                    tidx[(size_t) i*(kpool - 1) + k] = (int32_t) sq.cells[r].cell;
                } else {
                    tidx[(size_t) i*(kpool - 1) + k] = sentinel;
                }
            }
        }
        return;
    }

    // Sequences present in this ubatch, only their pools are scored.
    GGML_ASSERT(!dev_meta);
    GGML_ASSERT(!range_mask || (by_order && sel_mask == nullptr));
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), kpool_cell{ ubatch->pos[0], 0u, 0 });
        GGML_ASSERT(it != sq.cells.end() && it->pos == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->cell);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const uint32_t cell_i = sinfo.idxs[i / n_tps][i % n_tps];
            rank[i] = kpool_rank(lay.seqs[s].cells, ubatch->pos[i], mem->get_mem_idx()->get_cells(s).ord_get(cell_i), cell_i);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].cell;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.stamps->is_new[ip_all] == st.stamps->generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].cell);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].cell;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].pos;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].pos;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].cell;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].pos);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (range_mask) {
        int32_t * mr = (int32_t *) pool_mask->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s  = ubatch->seq_id[i][0];
            const uint32_t     p0 = seq_pool_start[s];
            const uint32_t     p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t     nv = std::min(p1 - p0, (uint32_t) ((rank[i] + 1) / kpool));
            mr[2*i + 0] = (int32_t) p0;
            mr[2*i + 1] = (int32_t) (p0 + nv);
        }
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].cell;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), kpool_cell{ pt, 0u, 0 });
                if (it != sq.cells.end() && it->pos == pt) {
                    cell = (int32_t) it->cell;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
