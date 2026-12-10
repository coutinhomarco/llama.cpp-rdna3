#include "fusion.cuh"
#include "rdna3-kacq.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "cpy-utils.cuh"
#include "dsv4-hc.cuh"
#include "fattn.cuh"
#include "fp8.cuh"
#include "fwht.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "lightning-indexer.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "quantize.cuh"
#include "rope.cuh"
#include "set-rows.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "top-k-mask.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <cstring>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

static bool rdna3_fuse_mmq_glu_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_RDNA3_FUSE_MMQ_GLU");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA Turing+ and AMD RDNA3 (WMMA_256B): the fused write-back relies on the MMA accumulator layout.
    const int cc = ggml_cuda_info().devices[device].cc;
    return turing_mma_available(cc) || (GGML_CUDA_CC_IS_RDNA3(cc) && rdna3_fuse_mmq_glu_enabled());
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    // the kernel skips writing the state tail into gdn's own output buffer, so abort if
    // any other node or graph output reads bytes from [tail_off, ...)
    if ((src->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    auto overlaps_gdn_tail = [&](const ggml_tensor * t) -> bool {
        size_t off = 0;
        const ggml_tensor * cur = t;
        while (cur->view_src != nullptr) {
            off += cur->view_offs;
            cur = cur->view_src;
        }
        if (cur != gdn) {
            return false;
        }
        if (t == gdn) {
            return true;
        }
        size_t span = 0;
        if (ggml_is_contiguous(t)) {
            span = ggml_nbytes(t);
        } else {
            span = (size_t) (t->ne[0] - 1) * t->nb[0]
                 + (size_t) (t->ne[1] - 1) * t->nb[1]
                 + (size_t) (t->ne[2] - 1) * t->nb[2]
                 + (size_t) (t->ne[3] - 1) * t->nb[3]
                 + ggml_element_size(t);
        }
        return (off + span) > tail_off;
    };
    for (int k = node_idx + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * kn = cgraph->nodes[k];
        if (kn == cpy) {
            continue;
        }
        if ((kn->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && overlaps_gdn_tail(kn)) {
            return 0;
        }
        if (!ggml_cuda_is_view_or_noop(kn)) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (kn->src[s] && overlaps_gdn_tail(kn->src[s])) {
                    return 0;
                }
            }
        }
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes       = cgraph->n_nodes;
    ggml_tensor ** nodes         = cgraph->nodes;
    int64_t        n_expert_used = 0;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        if (ggml_get_op_params_i32(nodes[node_idx], 0) != GGML_SORT_ORDER_DESC) {
            return false;
        }
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT (descending order)
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection ||
                ggml_get_op_params_i32(nodes[node_idx], 0) != GGML_SORT_ORDER_DESC) {
            return false;
        }

        node_idx++;

        // ARGSORT -> prefix VIEW (offset 0, contiguous row of top-k experts)
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        {
            const ggml_tensor * argsort_n = nodes[node_idx - 1];
            const ggml_tensor * view_n    = nodes[node_idx];
            if (view_n->view_offs != 0 || view_n->nb[0] != sizeof(int32_t) ||
                    view_n->nb[1] != argsort_n->nb[1] || view_n->ne[1] != argsort_n->ne[1] ||
                    view_n->ne[2] != 1 || view_n->ne[3] != 1) {
                return false;
            }
            n_expert_used = view_n->ne[0];
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW -> ARGSORT (prefix VIEW: offset 0, contiguous row of top-k experts)
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        {
            const ggml_tensor * argsort_n = nodes[node_idx - 1];
            const ggml_tensor * view_n    = nodes[node_idx];
            if (view_n->view_offs != 0 || view_n->nb[0] != sizeof(int32_t) ||
                    view_n->nb[1] != argsort_n->nb[1] || view_n->ne[1] != argsort_n->ne[1] ||
                    view_n->ne[2] != 1 || view_n->ne[3] != 1) {
                return false;
            }
            n_expert_used = view_n->ne[0];
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below with a nonbinding ceiling, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        if (is_clamp) {
            const float clamp_min = ggml_get_op_params_f32(denom, 0);
            const float clamp_max = ggml_get_op_params_f32(denom, 1);
            const bool clamp_max_ok = (clamp_min <= clamp_max) && (
                (args.softmax || args.delayed_softmax) ? (clamp_max >= 1.0f) :
                args.sigmoid ? (clamp_max >= (float) n_expert_used) :
                (std::isinf(clamp_max) && clamp_max > 0.0f));
            if (!clamp_max_ok) {
                args.norm = false;
                return true;
            }
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE &&
            nodes[node_idx]->src[0] == nodes[node_idx - 1] &&
            ggml_get_op_params_f32(nodes[node_idx], 1) == 0.0f) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias))) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate3_ops = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate3_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> sigmoid_mul_add_ops = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };

    if (is_equal(sigmoid_mul_add_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid = cgraph->nodes[node_idx];
        const ggml_tensor * mul     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * add     = cgraph->nodes[node_idx + 2];
        if (ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID) {
            const ggml_tensor * gate_in = sigmoid->src[0];
            const ggml_tensor * x     = (mul->src[0] == sigmoid) ? mul->src[1] : (mul->src[1] == sigmoid ? mul->src[0] : nullptr);
            const ggml_tensor * resid = (add->src[0] == mul)     ? add->src[1] : (add->src[1] == mul     ? add->src[0] : nullptr);
            if (x && resid &&
                    gate_in->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                    resid->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(gate_in) && ggml_is_contiguous(x) &&
                    ggml_is_contiguous(resid) && ggml_is_contiguous(add) &&
                    gate_in->ne[0] == 1 && gate_in->ne[1] == x->ne[1] &&
                    gate_in->ne[2] == 1 && gate_in->ne[3] == 1 &&
                    x->ne[2] == 1 && x->ne[3] == 1 &&
                    ggml_are_same_shape(x, resid) && ggml_are_same_shape(x, add)) {
                int out_nodes[] = { node_idx + 2 };
                return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, 3, out_nodes, 1);
            }
        }
        return false;
    }
    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

static bool rdna3_tensors_column_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    if (!ggml_cuda_tensors_overlap(a, b)) {
        return true;
    }
    if (a->nb[1] == 0 || a->nb[1] != b->nb[1] || a->type != b->type) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const size_t a_row = ggml_row_size(a->type, a->ne[0]);
    const size_t b_row = ggml_row_size(b->type, b->ne[0]);
    const ptrdiff_t diff = b0 - a0;
    const ptrdiff_t stride = (ptrdiff_t) a->nb[1];
    // Both views share the same row stride and are strictly within a single row's disjoint columns
    if (diff >= (ptrdiff_t) a_row && diff + (ptrdiff_t) b_row <= stride) {
        return true;
    }
    if (-diff >= (ptrdiff_t) b_row && -diff + (ptrdiff_t) a_row <= stride) {
        return true;
    }
    return false;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// try and fuse nodes and return the number of nodes to skip
extern void ggml_cuda_op_shgate_sigmoid_mul_add_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_node,
        const ggml_tensor * shexp,
        const ggml_tensor * moe,
        ggml_tensor * dst);

extern void ggml_cuda_op_fill_value(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float value);

// Fuse DFlash2 grouped depthwise 1D conv (kernel_size=2, n_taps=2): 18-node subgraph -> 1 kernel launch.
static int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool fuse_dflash2_conv = []() {
        const char * env = std::getenv("GGML_RDNA3_FUSE_DFLASH2_CONV");
        return !env || env[0] != '0';
    }();
    if (!fuse_dflash2_conv || i + 18 > cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }

    static const enum ggml_op expected_ops[18] = {
        GGML_OP_CONT,    // 0: cont_c
        GGML_OP_RESHAPE, // 1: coeff_r4
        GGML_OP_REPEAT,  // 2: coeff_all
        GGML_OP_VIEW,    // 3: base_v1 (external view of base)
        GGML_OP_RESHAPE, // 4: base_side
        GGML_OP_ADD,     // 5: weight_all
        GGML_OP_VIEW,    // 6: view_w0
        GGML_OP_CONT,    // 7: cont_w0
        GGML_OP_RESHAPE, // 8: weight0
        GGML_OP_MUL,     // 9: term0
        GGML_OP_VIEW,    // 10: prev1 (external view of blocks)
        GGML_OP_PAD,     // 11: pad1
        GGML_OP_RESHAPE, // 12: values1
        GGML_OP_VIEW,    // 13: view_w1
        GGML_OP_CONT,    // 14: cont_w1
        GGML_OP_RESHAPE, // 15: weight1
        GGML_OP_MUL,     // 16: term1
        GGML_OP_ADD,     // 17: result
    };
    for (int k = 0; k < 18; ++k) {
        const ggml_tensor * nd = cgraph->nodes[i + k];
        if (nd->op != expected_ops[k] || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        if (k < 17 && (nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
    }
    // Check that every intermediate node (0..16) is ONLY consumed inside [i .. i+17]
    for (int k = 0; k < 17; ++k) {
        const ggml_tensor * nd = cgraph->nodes[i + k];
        if (nd->op == GGML_OP_VIEW && nd->src[0] && nd->src[0]->op == GGML_OP_NONE) {
            continue; // scheduler-split leaf view (e.g. anchor_ids view replaced by ROCm0# copy)
        }
        int sub_uses = 0;
        for (int j = k + 1; j < 18; ++j) {
            const ggml_tensor * other = cgraph->nodes[i + j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (other->src[s] == nd) {
                    sub_uses++;
                }
            }
        }
        if (sub_uses != ggml_node_get_use_count(cgraph, i + k)) {
            return 0;
        }
    }

    const ggml_tensor * cont_c     = cgraph->nodes[i + 0];
    const ggml_tensor * coeff_r4   = cgraph->nodes[i + 1];
    const ggml_tensor * coeff_all  = cgraph->nodes[i + 2];
    const ggml_tensor * base_v1    = cgraph->nodes[i + 3];
    const ggml_tensor * base_side  = cgraph->nodes[i + 4];
    const ggml_tensor * weight_all = cgraph->nodes[i + 5];
    const ggml_tensor * view_w0    = cgraph->nodes[i + 6];
    const ggml_tensor * cont_w0    = cgraph->nodes[i + 7];
    const ggml_tensor * weight0    = cgraph->nodes[i + 8];
    const ggml_tensor * term0      = cgraph->nodes[i + 9];
    const ggml_tensor * prev1      = cgraph->nodes[i + 10];
    const ggml_tensor * pad1       = cgraph->nodes[i + 11];
    const ggml_tensor * values1    = cgraph->nodes[i + 12];
    const ggml_tensor * view_w1    = cgraph->nodes[i + 13];
    const ggml_tensor * cont_w1    = cgraph->nodes[i + 14];
    const ggml_tensor * weight1    = cgraph->nodes[i + 15];
    const ggml_tensor * term1      = cgraph->nodes[i + 16];
    ggml_tensor *       result     = cgraph->nodes[i + 17];

    // Verify internal dataflow edges
    if (coeff_r4->src[0] != cont_c || coeff_all->src[0] != coeff_r4 ||
        base_side->src[0] != base_v1 ||
        weight_all->src[0] != coeff_all || weight_all->src[1] != base_side ||
        view_w0->view_src != weight_all || view_w0->view_offs != 0 ||
        cont_w0->src[0] != view_w0 || weight0->src[0] != cont_w0 ||
        term0->src[1] != weight0 ||
        pad1->src[0] != prev1 || values1->src[0] != pad1 ||
        view_w1->view_src != weight_all || view_w1->view_offs != weight_all->nb[2] ||
        cont_w1->src[0] != view_w1 || weight1->src[0] != cont_w1 ||
        term1->src[0] != values1 || term1->src[1] != weight1 ||
        result->src[0] != term0 || result->src[1] != term1) {
        return 0;
    }

    // Verify pad_ext(0, 0, 1, 0, 0, 0, 0, 0)
    if (ggml_get_op_params_i32(pad1, 0) != 0 || ggml_get_op_params_i32(pad1, 1) != 0 ||
        ggml_get_op_params_i32(pad1, 2) != 1 || ggml_get_op_params_i32(pad1, 3) != 0 ||
        ggml_get_op_params_i32(pad1, 4) != 0 || ggml_get_op_params_i32(pad1, 5) != 0 ||
        ggml_get_op_params_i32(pad1, 6) != 0 || ggml_get_op_params_i32(pad1, 7) != 0) {
        return 0;
    }

    // Extract dynamic, base, hidden
    const ggml_tensor * coeffs_side = cont_c->src[0];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW || !coeffs_side->src[0] ||
        coeffs_side->src[0]->op != GGML_OP_RESHAPE || !coeffs_side->src[0]->src[0]) {
        return 0;
    }
    const ggml_tensor * coeffs  = coeffs_side->src[0];
    const ggml_tensor * dynamic = coeffs->src[0];

    const ggml_tensor * base = base_v1->view_src;
    if (!base) {
        return 0;
    }

    const ggml_tensor * values0 = term0->src[0];
    if (!values0 || values0->op != GGML_OP_RESHAPE || !values0->src[0] ||
        values0->src[0]->op != GGML_OP_RESHAPE || !values0->src[0]->src[0]) {
        return 0;
    }
    const ggml_tensor * blocks = values0->src[0];
    const ggml_tensor * hidden = blocks->src[0];
    if (prev1->src[0] != blocks || prev1->view_offs != 0) {
        return 0;
    }

    const int64_t group_size = coeff_all->ne[0];
    const int64_t n_groups   = coeff_all->ne[1];
    const int64_t k_size     = coeff_all->ne[2];
    const int64_t n_tokens   = coeff_all->ne[3];
    const int64_t H          = hidden->ne[0];
    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks   = blocks->ne[2];

    if (k_size != 2 || group_size <= 0 || n_groups <= 0 || H != group_size * n_groups ||
        block_size < 2 || n_blocks <= 0 || n_tokens != block_size * n_blocks ||
        coeffs->ne[0] != n_groups || coeffs->ne[1] != 2 || coeffs->ne[2] != 2 || coeffs->ne[3] != n_tokens ||
        base->ne[0] != H || base->ne[1] != 2 || base->ne[2] != 2 ||
        prev1->ne[0] != H || prev1->ne[1] != block_size - 1 || prev1->ne[2] != n_blocks ||
        hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 ||
        base->type != GGML_TYPE_F32 || result->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) ||
        !ggml_is_contiguous(base) || !ggml_is_contiguous(result)) {
        return 0;
    }

    int side = -1;
    if (coeffs_side->view_offs == 0 && base_v1->view_offs == 0) {
        side = 0;
    } else if (coeffs_side->view_offs == coeffs->nb[2] && base_v1->view_offs == base->nb[2]) {
        side = 1;
    } else {
        return 0;
    }

    // WS-4d: Fuse conv_k2(side=1) + ADD(residual) + RMS_NORM + MUL(w) + Q8_1_EXACT (10 sites/step in dflash2)
#ifdef GGML_USE_HIP
    static const bool fuse_draft_conv_norm = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_DRAFT_CONV_NORM");
        return !s || s[0] != '0';
    }();
    if (fuse_draft_conv_norm && H == 2048 && (group_size % 4) == 0 && i + 21 <= cgraph->n_nodes &&
        (result->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i + 17) == 1) {
        ggml_tensor * add_n  = cgraph->nodes[i + 18];
        ggml_tensor * norm_n = cgraph->nodes[i + 19];
        ggml_tensor * mul_n  = cgraph->nodes[i + 20];
        if (add_n->op == GGML_OP_ADD && norm_n->op == GGML_OP_RMS_NORM && mul_n->op == GGML_OP_MUL &&
            (norm_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i + 19) == 1 &&
            norm_n->src[0] == add_n && (mul_n->src[0] == norm_n || mul_n->src[1] == norm_n)) {
            const ggml_tensor * res_t = (add_n->src[0] == result) ? add_n->src[1]
                                      : (add_n->src[1] == result) ? add_n->src[0] : nullptr;
            const ggml_tensor * w_t   = (mul_n->src[0] == norm_n) ? mul_n->src[1] : mul_n->src[0];
            if (res_t && w_t &&
                res_t->type == GGML_TYPE_F32 && w_t->type == GGML_TYPE_F32 &&
                add_n->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 &&
                res_t->ne[0] == 2048 && res_t->ne[1] == n_tokens && res_t->ne[2] == 1 && res_t->ne[3] == 1 &&
                w_t->ne[0] == 2048 && w_t->ne[1] == 1 && w_t->ne[2] == 1 && w_t->ne[3] == 1 &&
                add_n->ne[0] == 2048 && add_n->ne[1] == n_tokens && mul_n->ne[0] == 2048 && mul_n->ne[1] == n_tokens &&
                ggml_is_contiguous(res_t) && ggml_is_contiguous(w_t) &&
                ggml_is_contiguous(add_n) && ggml_is_contiguous(mul_n) &&
                !ggml_cuda_tensors_overlap(add_n, hidden) && !ggml_cuda_tensors_overlap(add_n, dynamic) &&
                !ggml_cuda_tensors_overlap(add_n, base)   && !ggml_cuda_tensors_overlap(add_n, w_t) &&
                !ggml_cuda_tensors_overlap(mul_n, hidden) && !ggml_cuda_tensors_overlap(mul_n, dynamic) &&
                !ggml_cuda_tensors_overlap(mul_n, base)   && !ggml_cuda_tensors_overlap(mul_n, res_t) &&
                !ggml_cuda_tensors_overlap(mul_n, w_t)    && !ggml_cuda_tensors_overlap(mul_n, add_n)) {
                int out_nodes_ext[] = { i + 18, i + 20 };
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 21, out_nodes_ext, 2)) {
                    float eps = 0.0f;
                    memcpy(&eps, norm_n->op_params, sizeof(float));
                    ggml_cuda_op_dflash2_conv_k2_add_rms_mul_q8_2048(
                        *cuda_ctx, hidden, dynamic, base, res_t, w_t, add_n, mul_n,
                        block_size, group_size, side, eps);
                    return 20;
                }
            }
        }
    }
#endif

    int out_nodes[] = { i + 17 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 18, out_nodes, 1)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(result, hidden) ||
        ggml_cuda_tensors_overlap(result, dynamic) ||
        ggml_cuda_tensors_overlap(result, base)) {
        return 0;
    }

    ggml_cuda_op_dflash2_conv_k2_f32(*cuda_ctx, hidden, dynamic, base, result, block_size, group_size, side);
    return 17;
}

#ifdef GGML_USE_HIP
static void rdna3_fusion_hit(const char * tag) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSION_STATS");
        return s && s[0] != '0';
    }();
    if (!en) {
        return;
    }
    static std::unordered_map<std::string, int> counts;
    int c = ++counts[tag];
    if (c == 1 || c == 10 || c == 30 || c == 80 || c == 81 || (c % 200) == 0) {
        fprintf(stderr, "[RDNA3_FUSE] %s hits=%d\n", tag, c);
    }
}
#endif

#ifdef GGML_USE_HIP
// Phase 4B-2: Fused GDN Conv-Prep (GET_ROWS conv_hist + CONCAT + CPY -> cache_r + 3x sp GET_ROWS + SSM_CONV + SiLU + Q/K L2Norm)
// Eliminates 6 kernel launches per GDN layer (180 launches/step across 30 GDN layers).
static __global__ __launch_bounds__(32) void rdna3_gdn_conv_prep_silu_l2norm_128(
        const float   * __restrict__ conv_hist,   // [conv_ch, n_hist] with row stride hist_s4 (float4)
        const int32_t * __restrict__ rep_cols,    // [3]
        const float   * __restrict__ qkv_mixed,   // [conv_ch, nt] with row stride qkv_s4 (float4)
        float         * __restrict__ hist_dst,    // [conv_ch, n_dst] with row stride dst_s4 (float4) (may alias conv_hist!)
        const float   * __restrict__ conv_w,      // [4, conv_ch] contiguous
        float         * __restrict__ silu_dst,    // [conv_ch, nt] contiguous
        float         * __restrict__ q_dst,       // [128, n_q, nt] contiguous
        float         * __restrict__ k_dst,       // [128, n_k, nt] contiguous
        const int32_t * __restrict__ s_copy,      // [1] or nullptr
        const float   * __restrict__ spk_src,     // [spk_ch, n_rows] or nullptr
        float         * __restrict__ spk_dst,     // [spk_ch] or nullptr
        const float   * __restrict__ spv_src,     // [spv_ch, n_rows] or nullptr
        float         * __restrict__ spv_dst,     // [spv_ch] or nullptr
        const float   * __restrict__ spgb_src,    // [spgb_ch, n_rows] or nullptr
        float         * __restrict__ spgb_dst,    // [spgb_ch] or nullptr
        const int64_t conv_ch,
        const int64_t hist_s4,
        const int64_t qkv_s4,
        const int64_t dst_s4,
        const int32_t nt,
        const int32_t n_dst,
        const int32_t tail_off,
        const int32_t n_q,
        const int32_t n_k,
        const float   eps_q,
        const float   scale_q,
        const float   eps_k,
        const float   scale_k,
        const int64_t spk_n4,
        const int64_t spk_s4,
        const int64_t spv_n4,
        const int64_t spv_s4,
        const int64_t spgb_n4,
        const int64_t spgb_s4) {
    GGML_RDNA3_KACQ();
    const int32_t head = blockIdx.x;
    const int32_t lane = threadIdx.x; // 0..31

    const int64_t c4_base = ((int64_t) head * 128 + lane * 4) >> 2;
    const int64_t ch4     = conv_ch >> 2;

    const float4 * hist4  = reinterpret_cast<const float4 *>(conv_hist);
    const float4 * qkv4   = reinterpret_cast<const float4 *>(qkv_mixed);
    float4       * hdst4  = reinterpret_cast<float4 *>(hist_dst);
    const float4 * w4_all = reinterpret_cast<const float4 *>(conv_w);
    float4       * silu4  = reinterpret_cast<float4 *>(silu_dst);

    // Step 1: Read 3 history cols into registers FIRST (100% aliasing-safe vs hist_dst!)
    const int32_t r0 = rep_cols[0];
    const int32_t r1 = rep_cols[1];
    const int32_t r2 = rep_cols[2];
    float4 h0 = hist4[c4_base + (int64_t) r0 * hist_s4];
    float4 h1 = hist4[c4_base + (int64_t) r1 * hist_s4];
    float4 h2 = hist4[c4_base + (int64_t) r2 * hist_s4];

    // Step 2: Store history portion of updated conv state back to hist_dst
    if (0 >= tail_off && (0 - tail_off) < n_dst) {
        hdst4[c4_base + (int64_t) (0 - tail_off) * dst_s4] = h0;
    }
    if (1 >= tail_off && (1 - tail_off) < n_dst) {
        hdst4[c4_base + (int64_t) (1 - tail_off) * dst_s4] = h1;
    }
    if (2 >= tail_off && (2 - tail_off) < n_dst) {
        hdst4[c4_base + (int64_t) (2 - tail_off) * dst_s4] = h2;
    }

    // Step 3: Load 4-tap conv weights ONCE and reuse across all nt tokens
    const int64_t c0 = (int64_t) head * 128 + lane * 4;
    const float4 w0 = w4_all[c0 + 0];
    const float4 w1 = w4_all[c0 + 1];
    const float4 w2 = w4_all[c0 + 2];
    const float4 w3 = w4_all[c0 + 3];

    auto conv_silu = [](float a0, float a1, float a2, float a3, float4 w) -> float {
        float acc = 0.0f;
        acc += a0 * w.x;
        acc += a1 * w.y;
        acc += a2 * w.z;
        acc += a3 * w.w;
        return acc / (1.0f + expf(-acc));
    };

    const bool is_qk = head < (n_q + n_k);
    const bool is_q  = head < n_q;
    const float eps  = is_q ? eps_q : eps_k;
    const float sf   = is_q ? scale_q : scale_k;

    for (int32_t tok = 0; tok < nt; ++tok) {
        const float4 xt = qkv4[c4_base + (int64_t) tok * qkv_s4];
        const int32_t dst_col = 3 + tok - tail_off;
        if (dst_col >= 0 && dst_col < n_dst) {
            hdst4[c4_base + (int64_t) dst_col * dst_s4] = xt;
        }

        const float4 y = make_float4(
            conv_silu(h0.x, h1.x, h2.x, xt.x, w0),
            conv_silu(h0.y, h1.y, h2.y, xt.y, w1),
            conv_silu(h0.z, h1.z, h2.z, xt.z, w2),
            conv_silu(h0.w, h1.w, h2.w, xt.w, w3));

        silu4[c4_base + (int64_t) tok * ch4] = y;

        if (is_qk) {
            float ss = y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w;
            ss = warp_reduce_sum<32>(ss);
            const float inv = rsqrtf(ss / 128.0f + eps);
            const float4 r  = make_float4(
                (inv * y.x) * sf,
                (inv * y.y) * sf,
                (inv * y.z) * sf,
                (inv * y.w) * sf);
            float4 * out4 = is_q
                ? (reinterpret_cast<float4 *>(q_dst) + ((int64_t) tok * n_q + head) * 32 + lane)
                : (reinterpret_cast<float4 *>(k_dst) + ((int64_t) tok * n_k + (head - n_q)) * 32 + lane);
            *out4 = r;
        }

        h0 = h1;
        h1 = h2;
        h2 = xt;
    }

    // Step 4: Coalesced copy of spk / spv / spgb replay rows (dead VGPRs reused)
    if (s_copy != nullptr) {
        const int64_t s_row    = (int64_t) s_copy[0];
        const int64_t tid      = (int64_t) head * 32 + lane;
        const int64_t nthreads = (int64_t) gridDim.x * 32;
        if (spk_dst != nullptr) {
            const float4 * src4 = reinterpret_cast<const float4 *>(spk_src) + s_row * spk_s4;
            float4       * dst4 = reinterpret_cast<float4 *>(spk_dst);
            for (int64_t idx = tid; idx < spk_n4; idx += nthreads) {
                dst4[idx] = src4[idx];
            }
        }
        if (spv_dst != nullptr) {
            const float4 * src4 = reinterpret_cast<const float4 *>(spv_src) + s_row * spv_s4;
            float4       * dst4 = reinterpret_cast<float4 *>(spv_dst);
            for (int64_t idx = tid; idx < spv_n4; idx += nthreads) {
                dst4[idx] = src4[idx];
            }
        }
        if (spgb_dst != nullptr) {
            const float4 * src4 = reinterpret_cast<const float4 *>(spgb_src) + s_row * spgb_s4;
            float4       * dst4 = reinterpret_cast<float4 *>(spgb_dst);
            for (int64_t idx = tid; idx < spgb_n4; idx += nthreads) {
                dst4[idx] = src4[idx];
            }
        }
    }
}

// Package 3B-1: Fused GDN channel-major SSM-Conv (d_conv=4) + SiLU + Q/K head-128 RMSNorm+Scale
// Eliminates cpy_scalar_transpose + 2x rms_norm_scale per GDN layer (90 launches/step).
static __global__ __launch_bounds__(32) void rdna3_gdn_conv_silu_l2norm_128(
        const float * __restrict__ cols,      // [conv_ch, 3 + nt] contiguous
        const float * __restrict__ conv_w,    // [4, conv_ch] contiguous
        float       * __restrict__ silu_dst,  // [conv_ch, nt] contiguous
        float       * __restrict__ q_dst,     // [128, n_q, nt] contiguous
        float       * __restrict__ k_dst,     // [128, n_k, nt] contiguous
        const int64_t conv_ch,
        const int32_t n_q,
        const int32_t n_k,
        const float   eps_q,
        const float   scale_q,
        const float   eps_k,
        const float   scale_k) {
    const int32_t head = blockIdx.x;
    const int32_t tok  = blockIdx.y;
    const int32_t lane = threadIdx.x; // 0..31

    const int64_t c4_base = ((int64_t) head * 128 + lane * 4) >> 2;
    const int64_t ch4     = conv_ch >> 2;
    const float4 * cols4  = reinterpret_cast<const float4 *>(cols);
    const float4 * w4_all = reinterpret_cast<const float4 *>(conv_w);

    const float4 x0 = cols4[c4_base + (int64_t) (tok + 0) * ch4];
    const float4 x1 = cols4[c4_base + (int64_t) (tok + 1) * ch4];
    const float4 x2 = cols4[c4_base + (int64_t) (tok + 2) * ch4];
    const float4 x3 = cols4[c4_base + (int64_t) (tok + 3) * ch4];

    const int64_t c0 = (int64_t) head * 128 + lane * 4;
    const float4 w0 = w4_all[c0 + 0];
    const float4 w1 = w4_all[c0 + 1];
    const float4 w2 = w4_all[c0 + 2];
    const float4 w3 = w4_all[c0 + 3];

    auto conv_silu = [](float a0, float a1, float a2, float a3, float4 w) -> float {
        float acc = 0.0f;
        acc += a0 * w.x;
        acc += a1 * w.y;
        acc += a2 * w.z;
        acc += a3 * w.w;
        return acc / (1.0f + expf(-acc));
    };

    const float4 y = make_float4(
        conv_silu(x0.x, x1.x, x2.x, x3.x, w0),
        conv_silu(x0.y, x1.y, x2.y, x3.y, w1),
        conv_silu(x0.z, x1.z, x2.z, x3.z, w2),
        conv_silu(x0.w, x1.w, x2.w, x3.w, w3));

    reinterpret_cast<float4 *>(silu_dst)[c4_base + (int64_t) tok * ch4] = y;

    if (head < n_q + n_k) {
        float ss = y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w;
        ss = warp_reduce_sum<32>(ss);
        const bool is_q = head < n_q;
        const float inv = rsqrtf(ss / 128.0f + (is_q ? eps_q : eps_k));
        const float sf  = is_q ? scale_q : scale_k;
        const float4 r  = make_float4(
            (inv * y.x) * sf,
            (inv * y.y) * sf,
            (inv * y.z) * sf,
            (inv * y.w) * sf);
        float4 * out4 = is_q
            ? (reinterpret_cast<float4 *>(q_dst) + ((int64_t) tok * n_q + head) * 32 + lane)
            : (reinterpret_cast<float4 *>(k_dst) + ((int64_t) tok * n_k + (head - n_q)) * 32 + lane);
        *out4 = r;
    }
}

// Package 3B-2: Fused GDN Decay Gates (ADD dt + SOFTPLUS + MUL ssm_a) + (SIGMOID beta)
// Eliminates 60 launches/step across 30 GDN layers.
static __global__ __launch_bounds__(256) void rdna3_gdn_decay_gates_f32(
        const float * __restrict__ ba,       // [2*H, nt] (beta at [0..H), alpha at [H..2*H))
        const float * __restrict__ ssm_dt,   // [H]
        const float * __restrict__ ssm_a,    // [H]
        float       * __restrict__ gate_dst, // [H, nt]
        float       * __restrict__ beta_dst, // [H, nt]
        const int64_t H,
        const int64_t ba_stride1,
        const int64_t alpha_off,
        const int64_t beta_off,
        const int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t h   = idx % H;
    const int64_t tok = idx / H;
    const float a_in  = ba[tok * ba_stride1 + alpha_off + h] + ssm_dt[h];
    const float sp    = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    gate_dst[idx]     = sp * ssm_a[h];
    const float b_in  = ba[tok * ba_stride1 + beta_off + h];
    beta_dst[idx]     = 1.0f / (1.0f + expf(-b_in));
}

// Package 3B-3: Fused Post-GDN RMSNorm(128) * ssm_norm * sigmoid(z) + Q8_1 cache emission
// Eliminates 60 launches/step (30 unary_gated + 30 quantize_q8_1) across 30 GDN layers.
static __global__ __launch_bounds__(32) void rdna3_gdn_norm_sigmoid_q8_128(
        const float * __restrict__ attn_out, // [128, n_heads, nt] contiguous
        const float * __restrict__ ssm_norm, // [128]
        const float * __restrict__ z_src,    // [128, n_heads, nt] with tok stride sz2
        float       * __restrict__ dst,      // [128, n_heads, nt] contiguous
        block_q8_1  * __restrict__ q8_out,   // [nt * n_heads * 4] or nullptr
        const int32_t n_heads,
        const int64_t sz2,
        const float   eps) {
    GGML_RDNA3_KACQ();
    const int32_t head = blockIdx.x;
    const int32_t tok  = blockIdx.y;
    const int32_t lane = threadIdx.x; // 0..31

    const int64_t row4 = ((int64_t) tok * n_heads + head) * 32 + lane;
    const float4 x = reinterpret_cast<const float4 *>(attn_out)[row4];
    float ss = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    ss = warp_reduce_sum<32>(ss);
    const float inv = rsqrtf(ss / 128.0f + eps);

    const float4 w = reinterpret_cast<const float4 *>(ssm_norm)[lane];
    const float4 z = reinterpret_cast<const float4 *>(z_src + (int64_t) tok * sz2 + (int64_t) head * 128)[lane];

    const float4 y = make_float4(
        ((inv * x.x) * w.x) * (1.0f / (1.0f + expf(-z.x))),
        ((inv * x.y) * w.y) * (1.0f / (1.0f + expf(-z.y))),
        ((inv * x.z) * w.z) * (1.0f / (1.0f + expf(-z.z))),
        ((inv * x.w) * w.w) * (1.0f / (1.0f + expf(-z.w))));

    reinterpret_cast<float4 *>(dst)[row4] = y;

    if (q8_out != nullptr) {
        // Each 8 consecutive lanes hold 32 consecutive elements = 1 Q8_1 block!
        float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, 32));

        const float d  = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(y.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(y.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(y.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(y.w / d);
        int qsum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
        qsum += ggml_cuda_shfl_xor(qsum, 4, 32);
        qsum += ggml_cuda_shfl_xor(qsum, 2, 32);
        qsum += ggml_cuda_shfl_xor(qsum, 1, 32);
        const int sub_blk  = lane >> 3;      // 0..3
        const int sub_lane = (lane & 7) * 4; // 0,4,8..28
        const int64_t blk  = ((int64_t) tok * n_heads + head) * 4 + sub_blk;
        q8_out[blk].qs[sub_lane + 0] = q0;
        q8_out[blk].qs[sub_lane + 1] = q1;
        q8_out[blk].qs[sub_lane + 2] = q2;
        q8_out[blk].qs[sub_lane + 3] = q3;
        if ((lane & 7) == 0) {
            q8_out[blk].ds = make_half2(d, d * qsum);
        }
    }
}

// Phase 4B-1: Fused Post-GDN RMSNorm(128) * ssm_norm * sigmoid(z) + MMQ-FEW-WMMA DS4/D4 Q8_1 emission
// Eliminates quantize_mmq_few_q8_1 before ssm_out (30 launches/step across 30 GDN layers).
template <bool is_d4 = false>
static __global__ __launch_bounds__(32) void rdna3_gdn_norm_sigmoid_mmq_q8_128(
        const float * __restrict__ attn_out,   // [128, n_heads, nt] contiguous
        const float * __restrict__ ssm_norm,   // [128]
        const float * __restrict__ z_src,      // [128, n_heads, nt] with tok stride sz2
        float       * __restrict__ dst,        // [128, n_heads, nt] contiguous
        int4        * __restrict__ mmq_q8_out, // [nunits * MMQ_FEW_WMMA_Q8_1_INT4]
        const int32_t n_heads,
        const int32_t nt,
        const int64_t sz2,
        const float   eps) {
    GGML_RDNA3_KACQ();
    const int32_t head = blockIdx.x;
    const int32_t tok  = blockIdx.y;
    const int32_t lane = threadIdx.x; // 0..31

    const int64_t row4 = ((int64_t) tok * n_heads + head) * 32 + lane;
    const float4 x = reinterpret_cast<const float4 *>(attn_out)[row4];
    float ss = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    ss = warp_reduce_sum<32>(ss);
    const float inv = rsqrtf(ss / 128.0f + eps);

    const float4 w = reinterpret_cast<const float4 *>(ssm_norm)[lane];
    const float4 z = reinterpret_cast<const float4 *>(z_src + (int64_t) tok * sz2 + (int64_t) head * 128)[lane];

    const float4 y = make_float4(
        ((inv * x.x) * w.x) * (1.0f / (1.0f + expf(-z.x))),
        ((inv * x.y) * w.y) * (1.0f / (1.0f + expf(-z.y))),
        ((inv * x.z) * w.z) * (1.0f / (1.0f + expf(-z.z))),
        ((inv * x.w) * w.w) * (1.0f / (1.0f + expf(-z.w))));

    reinterpret_cast<float4 *>(dst)[row4] = y;

    // Exact match to quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4, true>
    const int32_t unit = head >> 1;
    const int32_t s    = ((head & 1) << 2) + (lane >> 3); // 0..7
    const int32_t k4   = lane & 7;                        // 0..7
    int4 * yg = mmq_q8_out + (int64_t) unit * MMQ_FEW_WMMA_Q8_1_INT4;

    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
    amax = warp_reduce_max<8>(amax);
    const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    char4 q;
    q.x = roundf(y.x * d_inv);
    q.y = roundf(y.y * d_inv);
    q.z = roundf(y.z * d_inv);
    q.w = roundf(y.w * d_inv);
    const float d   = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
    ((int *) yg)[(s * MMQ_FEW_WMMA_NCOLS + tok) * 8 + k4] = *(const int *) &q;
    if constexpr (is_d4) {
        if (k4 == 0) {
            float * ds = (float *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (tok & 1)) * 8 + (tok >> 1);
            *ds = d;
        }
    } else {
        const float sum = d * warp_reduce_sum<8, true>(float(q.x + q.y + q.z + q.w));
        if (k4 == 0) {
            int * ds = (int *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (tok & 1)) * 8 + (tok >> 1);
            *(half2 *) ds = make_half2(d, sum);
        }
    }
    if (tok == 0) {
        for (int32_t g = nt; g < MMQ_FEW_WMMA_NCOLS; ++g) {
            ((int *) yg)[(s * MMQ_FEW_WMMA_NCOLS + g) * 8 + k4] = 0;
            if (k4 == 0) {
                int * ds = (int *) (yg + 8 * MMQ_FEW_WMMA_NCOLS * 2) + (s * 2 + (g & 1)) * 8 + (g >> 1);
                *ds = 0;
            }
        }
    }
}

static int ggml_cuda_try_fuse_gdn_conv_prep_silu_l2norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_GDN_FUSE_CONV_PREP");
        return s && s[0] != '0';
    }();
    if (!en || i + 16 >= cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }

    // Prefix: 0:GET_ROWS(conv_hist, rep_cols), 1:CONCAT(node_33, qkv_mixed), 2:VIEW(tail), 3:RESHAPE(hist_all), 4:VIEW(hist_dst), 5:CPY(tail -> hist_dst)
    ggml_tensor * get_hist = cgraph->nodes[i + 0];
    ggml_tensor * concat_n = cgraph->nodes[i + 1];
    ggml_tensor * tail_v   = cgraph->nodes[i + 2];
    ggml_tensor * hall_r   = cgraph->nodes[i + 3];
    ggml_tensor * hdst_v   = cgraph->nodes[i + 4];
    ggml_tensor * cpy_n    = cgraph->nodes[i + 5];

    if (get_hist->op != GGML_OP_GET_ROWS || concat_n->op != GGML_OP_CONCAT ||
        tail_v->op   != GGML_OP_VIEW     || hall_r->op   != GGML_OP_RESHAPE ||
        hdst_v->op   != GGML_OP_VIEW     || cpy_n->op    != GGML_OP_CPY) {
        return 0;
    }
    if (concat_n->src[0] != get_hist || !concat_n->src[1] ||
        tail_v->src[0]   != concat_n || hdst_v->src[0] != hall_r ||
        cpy_n->src[0]    != tail_v   || cpy_n->src[1]  != hdst_v) {
        return 0;
    }
    int32_t concat_dim = 0;
    memcpy(&concat_dim, concat_n->op_params, sizeof(int32_t));
    if (concat_dim != 1) {
        return 0;
    }

    const ggml_tensor * conv_hist = get_hist->src[0];
    const ggml_tensor * rep_cols  = get_hist->src[1];
    const ggml_tensor * qkv_mixed = concat_n->src[1];
    if (!conv_hist || !rep_cols || !qkv_mixed) {
        return 0;
    }

    const int64_t conv_ch = get_hist->ne[0];
    const int64_t nt      = qkv_mixed->ne[1];
    const int64_t n_dst   = tail_v->ne[1];
    if (get_hist->ne[1] != 3 || get_hist->ne[2] != 1 || get_hist->ne[3] != 1 ||
        rep_cols->type != GGML_TYPE_I32 || rep_cols->ne[0] != 3 || rep_cols->ne[1] != 1 || !ggml_is_contiguous(rep_cols) ||
        qkv_mixed->ne[0] != conv_ch || qkv_mixed->ne[2] != 1 || qkv_mixed->ne[3] != 1 ||
        nt < 1 || nt > 64 || (conv_ch % 128) != 0 ||
        concat_n->ne[0] != conv_ch || concat_n->ne[1] != nt + 3 || concat_n->ne[2] != 1 || concat_n->ne[3] != 1 ||
        tail_v->ne[0] != conv_ch || n_dst < 1 || n_dst > nt + 3 || tail_v->ne[2] != 1 || tail_v->ne[3] != 1 ||
        hdst_v->ne[0] != conv_ch || hdst_v->ne[1] != n_dst || hdst_v->ne[2] != 1 || hdst_v->ne[3] != 1 ||
        conv_hist->type != GGML_TYPE_F32 || qkv_mixed->type != GGML_TYPE_F32 || hdst_v->type != GGML_TYPE_F32 ||
        conv_hist->nb[0] != sizeof(float) || (conv_hist->nb[1] & 15) != 0 ||
        qkv_mixed->nb[0] != sizeof(float) || (qkv_mixed->nb[1] & 15) != 0 ||
        hdst_v->nb[0]    != sizeof(float) || (hdst_v->nb[1]    & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(conv_hist->data) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(qkv_mixed->data) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(hdst_v->data)    & 15) != 0 ||
        (tail_v->view_offs % concat_n->nb[1]) != 0) {
        return 0;
    }
    const int64_t tail_off = (int64_t) (tail_v->view_offs / concat_n->nb[1]);
    if (tail_off < 0 || tail_off + n_dst > nt + 3) {
        return 0;
    }
    if ((get_hist->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 0) != 1 ||
        (concat_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 1) != 2 ||
        (tail_v->flags   & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 2) != 1 ||
        (cpy_n->flags    & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }

    // Scan middle region: only noops (RESHAPE/VIEW/TRANSPOSE/empty ops) + up to 3 sp GET_ROWS sharing s_copy
    ggml_tensor * sp_gets[3] = { nullptr, nullptr, nullptr };
    int n_sp = 0;
    const ggml_tensor * s_copy = nullptr;
    int cont_idx = -1;
    const int scan_lim = std::min(cgraph->n_nodes - 8, i + 72);
    for (int p = i + 6; p < scan_lim; ++p) {
        ggml_tensor * nd = cgraph->nodes[p];
        if (nd->op == GGML_OP_CONT) {
            const ggml_tensor * tr = nd->src[0];
            if (tr && tr->op == GGML_OP_TRANSPOSE && tr->src[0] == concat_n) {
                cont_idx = p;
                break;
            }
            return 0;
        }
        if (ggml_is_empty(nd) || nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_VIEW || nd->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (nd->op == GGML_OP_GET_ROWS && n_sp < 3) {
            const ggml_tensor * src0 = nd->src[0];
            const ggml_tensor * src1 = nd->src[1];
            if (!src0 || !src1 || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_I32 ||
                nd->type != GGML_TYPE_F32 || !ggml_is_contiguous(nd) ||
                nd->ne[1] != 1 || nd->ne[2] != 1 || nd->ne[3] != 1 ||
                src1->ne[0] != 1 || src1->ne[1] != 1 ||
                (nd->ne[0] & 3) != 0 || src0->nb[0] != sizeof(float) || (src0->nb[1] & 15) != 0 ||
                (reinterpret_cast<uintptr_t>(src0->data) & 15) != 0 ||
                (reinterpret_cast<uintptr_t>(nd->data)   & 15) != 0) {
                return 0;
            }
            if (s_copy == nullptr) {
                s_copy = src1;
            } else if (src1->data != s_copy->data) {
                return 0;
            }
            sp_gets[n_sp++] = nd;
            continue;
        }
        return 0;
    }
    if (cont_idx < 0 || cont_idx + 8 >= cgraph->n_nodes) {
        return 0;
    }

    // Suffix at cont_idx: 0:CONT, 1:SSM_CONV, 2:UNARY(SILU), 3:VIEW(q), 4:RMS_NORM, 5:SCALE(q), 6:VIEW(k), 7:RMS_NORM, 8:SCALE(k)
    static const enum ggml_op suffix_ops[9] = {
        GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
        GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE
    };
    for (int k = 0; k < 9; ++k) {
        if (cgraph->nodes[cont_idx + k]->op != suffix_ops[k]) {
            return 0;
        }
    }
    ggml_tensor * cont_n  = cgraph->nodes[cont_idx + 0];
    ggml_tensor * conv_n  = cgraph->nodes[cont_idx + 1];
    ggml_tensor * silu_n  = cgraph->nodes[cont_idx + 2];
    ggml_tensor * q_view  = cgraph->nodes[cont_idx + 3];
    ggml_tensor * q_norm  = cgraph->nodes[cont_idx + 4];
    ggml_tensor * q_scale = cgraph->nodes[cont_idx + 5];
    ggml_tensor * k_view  = cgraph->nodes[cont_idx + 6];
    ggml_tensor * k_norm  = cgraph->nodes[cont_idx + 7];
    ggml_tensor * k_scale = cgraph->nodes[cont_idx + 8];

    if (ggml_get_unary_op(silu_n) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * conv_w = conv_n->src[1];
    if (conv_n->src[0] != cont_n || !conv_w || silu_n->src[0] != conv_n ||
        q_view->src[0] != silu_n || q_norm->src[0] != q_view || q_scale->src[0] != q_norm ||
        k_view->src[0] != silu_n || k_norm->src[0] != k_view || k_scale->src[0] != k_norm) {
        return 0;
    }

    const int64_t n_q = q_view->ne[1];
    const int64_t n_k = k_view->ne[1];
    if (conv_w->ne[0] != 4 || conv_w->ne[1] != conv_ch ||
        silu_n->ne[0] != conv_ch || silu_n->ne[1] != nt || silu_n->ne[2] != 1 || silu_n->ne[3] != 1 ||
        q_view->ne[0] != 128 || k_view->ne[0] != 128 ||
        q_view->ne[2] != nt || k_view->ne[2] != nt || q_view->ne[3] != 1 || k_view->ne[3] != 1 ||
        q_view->view_offs != 0 || k_view->view_offs != (size_t) n_q * 128 * sizeof(float) ||
        q_view->nb[1] != 128 * sizeof(float) || k_view->nb[1] != 128 * sizeof(float) ||
        conv_w->type != GGML_TYPE_F32 || silu_n->type != GGML_TYPE_F32 ||
        q_scale->type != GGML_TYPE_F32 || k_scale->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv_w) || !ggml_is_contiguous(silu_n) ||
        !ggml_is_contiguous(q_scale) || !ggml_is_contiguous(k_scale) ||
        (reinterpret_cast<uintptr_t>(conv_w->data) & 15) != 0) {
        return 0;
    }

    float eps_q = 0.0f, eps_k = 0.0f, scale_q = 1.0f, bias_q = 0.0f, scale_k = 1.0f, bias_k = 0.0f;
    memcpy(&eps_q, q_norm->op_params, sizeof(float));
    memcpy(&eps_k, k_norm->op_params, sizeof(float));
    memcpy(&scale_q, (const float *) q_scale->op_params + 0, sizeof(float));
    memcpy(&bias_q,  (const float *) q_scale->op_params + 1, sizeof(float));
    memcpy(&scale_k, (const float *) k_scale->op_params + 0, sizeof(float));
    memcpy(&bias_k,  (const float *) k_scale->op_params + 1, sizeof(float));
    if (bias_q != 0.0f || bias_k != 0.0f) {
        return 0;
    }

    int suffix_outs[3] = { cont_idx + 2, cont_idx + 5, cont_idx + 8 };
    if (!ggml_can_fuse_subgraph(cgraph, cont_idx, 9, suffix_ops, suffix_outs, 3)) {
        return 0;
    }

    // Memory overlap checks:
    // Outputs: hdst_v, silu_n, q_scale, k_scale, sp_gets[0..n_sp-1]
    // Inputs:  conv_hist (may overlap hdst_v ONLY!), rep_cols, qkv_mixed, conv_w, s_copy, sp_gets[k]->src[0]
    const ggml_tensor * outs[7] = { hdst_v, silu_n, q_scale, k_scale, sp_gets[0], sp_gets[1], sp_gets[2] };
    const int n_outs = 4 + n_sp;
    for (int a = 0; a < n_outs; ++a) {
        for (int b = a + 1; b < n_outs; ++b) {
            if (ggml_cuda_tensors_overlap(outs[a], outs[b])) {
                return 0;
            }
        }
        if (ggml_cuda_tensors_overlap(outs[a], rep_cols) ||
            ggml_cuda_tensors_overlap(outs[a], qkv_mixed) ||
            ggml_cuda_tensors_overlap(outs[a], conv_w) ||
            (s_copy && ggml_cuda_tensors_overlap(outs[a], s_copy))) {
            return 0;
        }
        if (a != 0 && ggml_cuda_tensors_overlap(outs[a], conv_hist)) {
            return 0;
        }
        for (int k = 0; k < n_sp; ++k) {
            if (ggml_cuda_tensors_overlap(outs[a], sp_gets[k]->src[0])) {
                return 0;
            }
        }
    }

    const int32_t n_heads_tot = (int32_t) (conv_ch / 128);
    rdna3_gdn_conv_prep_silu_l2norm_128<<<n_heads_tot, 32, 0, cuda_ctx->stream()>>>(
        static_cast<const float *>(conv_hist->data),
        static_cast<const int32_t *>(rep_cols->data),
        static_cast<const float *>(qkv_mixed->data),
        static_cast<float *>(hdst_v->data),
        static_cast<const float *>(conv_w->data),
        static_cast<float *>(silu_n->data),
        static_cast<float *>(q_scale->data),
        static_cast<float *>(k_scale->data),
        s_copy ? static_cast<const int32_t *>(s_copy->data) : nullptr,
        (n_sp > 0) ? static_cast<const float *>(sp_gets[0]->src[0]->data) : nullptr,
        (n_sp > 0) ? static_cast<float *>(sp_gets[0]->data)               : nullptr,
        (n_sp > 1) ? static_cast<const float *>(sp_gets[1]->src[0]->data) : nullptr,
        (n_sp > 1) ? static_cast<float *>(sp_gets[1]->data)               : nullptr,
        (n_sp > 2) ? static_cast<const float *>(sp_gets[2]->src[0]->data) : nullptr,
        (n_sp > 2) ? static_cast<float *>(sp_gets[2]->data)               : nullptr,
        conv_ch,
        conv_hist->nb[1] / sizeof(float4),
        qkv_mixed->nb[1] / sizeof(float4),
        hdst_v->nb[1]    / sizeof(float4),
        (int32_t) nt,
        (int32_t) n_dst,
        (int32_t) tail_off,
        (int32_t) n_q,
        (int32_t) n_k,
        eps_q, scale_q, eps_k, scale_k,
        (n_sp > 0) ? sp_gets[0]->ne[0] / 4 : 0,
        (n_sp > 0) ? sp_gets[0]->src[0]->nb[1] / sizeof(float4) : 0,
        (n_sp > 1) ? sp_gets[1]->ne[0] / 4 : 0,
        (n_sp > 1) ? sp_gets[1]->src[0]->nb[1] / sizeof(float4) : 0,
        (n_sp > 2) ? sp_gets[2]->ne[0] / 4 : 0,
        (n_sp > 2) ? sp_gets[2]->src[0]->nb[1] / sizeof(float4) : 0);
    rdna3_fusion_hit("4B2_gdn_conv_prep_silu_l2norm");
    return (cont_idx + 8) - i;
}

static int ggml_cuda_try_fuse_gdn_conv_silu_l2norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_GDN_CONV");
        return !s || s[0] != '0';
    }();
    if (!en || i + 9 >= cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    // Pattern starting at CONT (TRANSPOSE was skipped as noop):
    // 0:CONT, 1:SSM_CONV, 2:UNARY(SILU), 3:VIEW(q), 4:RMS_NORM, 5:SCALE(q), 6:VIEW(k), 7:RMS_NORM, 8:SCALE(k)
    static const enum ggml_op ops[9] = {
        GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
        GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE
    };
    for (int k = 0; k < 9; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    ggml_tensor * cont_n   = cgraph->nodes[i + 0];
    ggml_tensor * conv_n   = cgraph->nodes[i + 1];
    ggml_tensor * silu_n   = cgraph->nodes[i + 2];
    ggml_tensor * q_view   = cgraph->nodes[i + 3];
    ggml_tensor * q_norm   = cgraph->nodes[i + 4];
    ggml_tensor * q_scale  = cgraph->nodes[i + 5];
    ggml_tensor * k_view   = cgraph->nodes[i + 6];
    ggml_tensor * k_norm   = cgraph->nodes[i + 7];
    ggml_tensor * k_scale  = cgraph->nodes[i + 8];

    if (ggml_get_unary_op(silu_n) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * tr_n = cont_n->src[0];
    if (!tr_n || tr_n->op != GGML_OP_TRANSPOSE || !tr_n->src[0]) {
        return 0;
    }
    const ggml_tensor * cols   = tr_n->src[0];
    const ggml_tensor * conv_w = conv_n->src[1];
    if (conv_n->src[0] != cont_n || !conv_w || silu_n->src[0] != conv_n ||
        q_view->src[0] != silu_n || q_norm->src[0] != q_view || q_scale->src[0] != q_norm ||
        k_view->src[0] != silu_n || k_norm->src[0] != k_view || k_scale->src[0] != k_norm) {
        return 0;
    }

    const int64_t conv_ch = silu_n->ne[0];
    const int64_t nt      = silu_n->ne[1];
    const int64_t n_q     = q_view->ne[1];
    const int64_t n_k     = k_view->ne[1];
    if (conv_w->ne[0] != 4 || conv_w->ne[1] != conv_ch ||
        cols->ne[0] != conv_ch || cols->ne[1] != nt + 3 || cols->ne[2] != 1 || cols->ne[3] != 1 ||
        silu_n->ne[2] != 1 || silu_n->ne[3] != 1 || nt < 1 || nt > 64 ||
        (conv_ch % 128) != 0 || q_view->ne[0] != 128 || k_view->ne[0] != 128 ||
        q_view->ne[2] != nt || k_view->ne[2] != nt || q_view->ne[3] != 1 || k_view->ne[3] != 1 ||
        q_view->view_offs != 0 || k_view->view_offs != (size_t) n_q * 128 * sizeof(float) ||
        q_view->nb[1] != 128 * sizeof(float) || k_view->nb[1] != 128 * sizeof(float) ||
        cols->type != GGML_TYPE_F32 || conv_w->type != GGML_TYPE_F32 || silu_n->type != GGML_TYPE_F32 ||
        q_scale->type != GGML_TYPE_F32 || k_scale->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(cols) || !ggml_is_contiguous(conv_w) || !ggml_is_contiguous(silu_n) ||
        !ggml_is_contiguous(q_scale) || !ggml_is_contiguous(k_scale) ||
        (reinterpret_cast<uintptr_t>(conv_w->data) & 15) != 0) {
        return 0;
    }
    float eps_q = 0.0f, eps_k = 0.0f, scale_q = 1.0f, bias_q = 0.0f, scale_k = 1.0f, bias_k = 0.0f;
    memcpy(&eps_q, q_norm->op_params, sizeof(float));
    memcpy(&eps_k, k_norm->op_params, sizeof(float));
    memcpy(&scale_q, (const float *) q_scale->op_params + 0, sizeof(float));
    memcpy(&bias_q,  (const float *) q_scale->op_params + 1, sizeof(float));
    memcpy(&scale_k, (const float *) k_scale->op_params + 0, sizeof(float));
    memcpy(&bias_k,  (const float *) k_scale->op_params + 1, sizeof(float));
    if (bias_q != 0.0f || bias_k != 0.0f) {
        return 0;
    }
    int out_nodes[3] = { i + 2, i + 5, i + 8 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 9, ops, out_nodes, 3) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 9, out_nodes, 3)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(silu_n, cols) || ggml_cuda_tensors_overlap(q_scale, cols) ||
        ggml_cuda_tensors_overlap(k_scale, cols) || ggml_cuda_tensors_overlap(q_scale, silu_n) ||
        ggml_cuda_tensors_overlap(k_scale, silu_n) || ggml_cuda_tensors_overlap(q_scale, k_scale)) {
        return 0;
    }

    const int32_t n_heads_tot = (int32_t) (conv_ch / 128);
    rdna3_gdn_conv_silu_l2norm_128<<<dim3(n_heads_tot, (uint32_t) nt), 32, 0, cuda_ctx->stream()>>>(
        static_cast<const float *>(cols->data),
        static_cast<const float *>(conv_w->data),
        static_cast<float *>(silu_n->data),
        static_cast<float *>(q_scale->data),
        static_cast<float *>(k_scale->data),
        conv_ch, (int32_t) n_q, (int32_t) n_k, eps_q, scale_q, eps_k, scale_k);
    rdna3_fusion_hit("3B1_gdn_conv_silu_l2norm");
    return 8;
}

static int ggml_cuda_try_fuse_gdn_decay_gates(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_GDN_GATES");
        return !s || s[0] != '0';
    }();
    if (!en || i + 6 > cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    static const enum ggml_op ops[6] = {
        GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY
    };
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    ggml_tensor * add_n  = cgraph->nodes[i + 0];
    ggml_tensor * sp_n   = cgraph->nodes[i + 1];
    ggml_tensor * mul_n  = cgraph->nodes[i + 2];
    ggml_tensor * resh_n = cgraph->nodes[i + 3];
    ggml_tensor * view_b = cgraph->nodes[i + 4];
    ggml_tensor * sig_n  = cgraph->nodes[i + 5];

    if (ggml_get_unary_op(sp_n) != GGML_UNARY_OP_SOFTPLUS ||
        ggml_get_unary_op(sig_n) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const ggml_tensor * view_a = add_n->src[0];
    const ggml_tensor * ssm_dt = add_n->src[1];
    const ggml_tensor * ssm_a  = (mul_n->src[0] == sp_n) ? mul_n->src[1] : nullptr;
    if (!view_a || view_a->op != GGML_OP_VIEW || !view_a->view_src || !ssm_dt || !ssm_a ||
        sp_n->src[0] != add_n || resh_n->src[0] != mul_n || sig_n->src[0] != view_b ||
        !view_b->view_src || view_b->view_src != view_a->view_src) {
        return 0;
    }
    const ggml_tensor * ba = view_a->view_src;
    const int64_t H  = mul_n->ne[0];
    const int64_t nt = mul_n->ne[1];
    if (mul_n->ne[2] != 1 || mul_n->ne[3] != 1 ||
        sig_n->ne[0] != 1 || sig_n->ne[1] != H || sig_n->ne[2] != nt || sig_n->ne[3] != 1 ||
        ssm_dt->ne[0] != H || ssm_dt->ne[1] != 1 || ssm_a->ne[0] != H || ssm_a->ne[1] != 1 ||
        ba->type != GGML_TYPE_F32 || ssm_dt->type != GGML_TYPE_F32 || ssm_a->type != GGML_TYPE_F32 ||
        mul_n->type != GGML_TYPE_F32 || sig_n->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(ba) || !ggml_is_contiguous(ssm_dt) || !ggml_is_contiguous(ssm_a) ||
        !ggml_is_contiguous(mul_n) || !ggml_is_contiguous(sig_n) ||
        view_a->nb[0] != sizeof(float) || view_b->nb[1] != sizeof(float) ||
        view_a->nb[1] != ba->nb[1] || view_b->nb[2] != ba->nb[1]) {
        return 0;
    }
    // Check that intermediate nodes (0,1,2,4) are only consumed inside [i..i+5]
    for (int k = 0; k < 6; ++k) {
        const ggml_tensor * nd = cgraph->nodes[i + k];
        if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        if (k == 3 || k == 5) {
            continue; // outputs: gate (reshaped) and beta_sigmoid
        }
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        if (nd->op == GGML_OP_VIEW && nd->src[0] && nd->src[0]->op == GGML_OP_NONE) {
            continue; // scheduler-split leaf view (e.g. anchor_ids view replaced by ROCm0# copy)
        }
        int sub_uses = 0;
        for (int j = k + 1; j < 6; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[i + j]->src[s] == nd) {
                    sub_uses++;
                }
            }
        }
        if (sub_uses != ggml_node_get_use_count(cgraph, i + k)) {
            return 0;
        }
    }
    int out_nodes[2] = { i + 3, i + 5 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, out_nodes, 2)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mul_n, ba) || ggml_cuda_tensors_overlap(sig_n, ba) ||
        ggml_cuda_tensors_overlap(mul_n, sig_n)) {
        return 0;
    }

    static const int rdna3_gdn_w32 = []() {
        const char * s = std::getenv("GGML_RDNA3_GDN_W32_FUSED");
        return s ? std::atoi(s) : 1;
    }();
    if (rdna3_gdn_w32 > 0 && nt >= 1 && nt <= 8 &&
        GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
        (resh_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        (sig_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        // Defer decay_gates into the downstream GGML_OP_GATED_DELTA_NET (-30 launches/step)
        const int max_j = std::min(cgraph->n_nodes - 1, i + 48);
        for (int j = i + 6; j <= max_j; ++j) {
            const ggml_tensor * gdn_n = cgraph->nodes[j];
            if (gdn_n->op == GGML_OP_GATED_DELTA_NET &&
                gdn_n->src[0] && gdn_n->src[1] && gdn_n->src[2] && gdn_n->src[3] && gdn_n->src[4] && gdn_n->src[5] &&
                gdn_n->src[2]->ne[0] == 128 && gdn_n->src[2]->ne[1] == H &&
                gdn_n->src[2]->ne[2] == nt && gdn_n->src[2]->ne[3] == 1 &&
                gdn_n->src[3]->ne[0] == 1 && ggml_get_op_params_i32(gdn_n, 0) <= 1 &&
                gdn_n->src[4] == sig_n) {
                const ggml_tensor * g_src = gdn_n->src[3];
                if (g_src->op == GGML_OP_RESHAPE) {
                    g_src = g_src->src[0];
                }
                if (g_src == mul_n) {
                    ggml_cuda_gated_delta_net_fused_cache probe_cache;
                    const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, j, probe_cache);
                    const bool replay_cpy_ok = cache_skip > 0 && probe_cache.in_dst[0] != nullptr;
                    auto check_only_gdn_uses = [&](auto && self, int prod_idx, int depth) -> bool {
                        const ggml_tensor * nd = cgraph->nodes[prod_idx];
                        int counted = 0;
                        for (int u = prod_idx + 1; u < cgraph->n_nodes; ++u) {
                            const ggml_tensor * un = cgraph->nodes[u];
                            int hits = 0;
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                if (un->src[s] == nd) {
                                    hits++;
                                }
                            }
                            if (hits == 0) {
                                continue;
                            }
                            const bool is_allowed_cpy = replay_cpy_ok && u > j && u <= j + cache_skip && un->op == GGML_OP_CPY;
                            const bool is_allowed_view = depth < 2 && ggml_cuda_is_view_or_noop(un) &&
                                (un->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && self(self, u, depth + 1);
                            if (u != j && !is_allowed_cpy && !is_allowed_view) {
                                return false;
                            }
                            counted += hits;
                        }
                        return counted == ggml_node_get_use_count(cgraph, prod_idx);
                    };
                    bool safe = check_only_gdn_uses(check_only_gdn_uses, i + 3, 0) &&
                                check_only_gdn_uses(check_only_gdn_uses, i + 5, 0);
                    for (int k = i + 6; k < j && safe; ++k) {
                        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k]) &&
                            (ggml_cuda_tensors_overlap(cgraph->nodes[k], ba) ||
                             ggml_cuda_tensors_overlap(cgraph->nodes[k], ssm_dt) ||
                             ggml_cuda_tensors_overlap(cgraph->nodes[k], ssm_a))) {
                            safe = false;
                        }
                    }
                    if (safe) {
                        cuda_ctx->rdna3_def_gdn_gates.cg         = cgraph;
                        cuda_ctx->rdna3_def_gdn_gates.node       = gdn_n;
                        cuda_ctx->rdna3_def_gdn_gates.ba         = static_cast<const float *>(ba->data);
                        cuda_ctx->rdna3_def_gdn_gates.ssm_dt     = static_cast<const float *>(ssm_dt->data);
                        cuda_ctx->rdna3_def_gdn_gates.ssm_a      = static_cast<const float *>(ssm_a->data);
                        cuda_ctx->rdna3_def_gdn_gates.ba_stride1 = (int64_t) (ba->nb[1] / sizeof(float));
                        cuda_ctx->rdna3_def_gdn_gates.alpha_off  = (int64_t) (view_a->view_offs / sizeof(float));
                        cuda_ctx->rdna3_def_gdn_gates.beta_off   = (int64_t) (view_b->view_offs / sizeof(float));
                        rdna3_fusion_hit("WS20A_defer_gdn_decay_gates");
                        return 5;
                    }
                }
                break;
            }
        }
    }

    const int64_t total = H * nt;
    const int blocks = (int) ((total + 255) / 256);
    rdna3_gdn_decay_gates_f32<<<blocks, 256, 0, cuda_ctx->stream()>>>(
        static_cast<const float *>(ba->data),
        static_cast<const float *>(ssm_dt->data),
        static_cast<const float *>(ssm_a->data),
        static_cast<float *>(mul_n->data),
        static_cast<float *>(sig_n->data),
        H, ba->nb[1] / sizeof(float),
        view_a->view_offs / sizeof(float),
        view_b->view_offs / sizeof(float),
        total);
    rdna3_fusion_hit("3B2_gdn_decay_gates");
    return 5;
}

static int ggml_cuda_try_fuse_gdn_norm_sigmoid_q8(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_GDN_NORM_GATE");
        return !s || s[0] != '0';
    }();
    if (!en || i + 6 > cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    static const enum ggml_op ops[6] = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL
    };
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    ggml_tensor * norm_n = cgraph->nodes[i + 0];
    ggml_tensor * mul0_n = cgraph->nodes[i + 1];
    ggml_tensor * z_v0   = cgraph->nodes[i + 2];
    ggml_tensor * z_v1   = cgraph->nodes[i + 3];
    ggml_tensor * sig_n  = cgraph->nodes[i + 4];
    ggml_tensor * mul1_n = cgraph->nodes[i + 5];

    if (ggml_get_unary_op(sig_n) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const ggml_tensor * attn_out = norm_n->src[0];
    const ggml_tensor * ssm_norm = (mul0_n->src[0] == norm_n) ? mul0_n->src[1] : nullptr;
    if (!attn_out || !ssm_norm || z_v1->src[0] != z_v0 || sig_n->src[0] != z_v1 ||
        !((mul1_n->src[0] == mul0_n && mul1_n->src[1] == sig_n) ||
          (mul1_n->src[1] == mul0_n && mul1_n->src[0] == sig_n))) {
        return 0;
    }
    const int64_t head_dim = attn_out->ne[0];
    const int64_t n_heads  = attn_out->ne[1];
    const int64_t nt       = attn_out->ne[2];
    if (head_dim != 128 || n_heads <= 0 || attn_out->ne[3] != 1 || nt < 1 || nt > 64 ||
        ssm_norm->ne[0] != 128 || ssm_norm->ne[1] != 1 ||
        z_v1->ne[0] != 128 || z_v1->ne[1] != n_heads || z_v1->ne[2] != nt || z_v1->ne[3] != 1 ||
        z_v1->nb[0] != sizeof(float) || z_v1->nb[1] != 128 * sizeof(float) ||
        attn_out->type != GGML_TYPE_F32 || ssm_norm->type != GGML_TYPE_F32 ||
        z_v1->type != GGML_TYPE_F32 || mul1_n->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(attn_out) || !ggml_is_contiguous(ssm_norm) || !ggml_is_contiguous(mul1_n)) {
        return 0;
    }
    // Check that intermediate nodes (0..4) are only consumed inside [i..i+5]
    for (int k = 0; k < 6; ++k) {
        const ggml_tensor * nd = cgraph->nodes[i + k];
        if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        if (k == 5) {
            continue;
        }
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        if (nd->op == GGML_OP_VIEW && nd->src[0] && nd->src[0]->op == GGML_OP_NONE) {
            continue; // scheduler-split leaf view (e.g. anchor_ids view replaced by ROCm0# copy)
        }
        int sub_uses = 0;
        for (int j = k + 1; j < 6; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[i + j]->src[s] == nd) {
                    sub_uses++;
                }
            }
        }
        if (sub_uses != ggml_node_get_use_count(cgraph, i + k)) {
            return 0;
        }
    }
    int out_nodes[1] = { i + 5 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, out_nodes, 1)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mul1_n, attn_out) || ggml_cuda_tensors_overlap(mul1_n, z_v1)) {
        return 0;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_n->op_params, sizeof(float));

    static const bool rdna3_gdn_mmq_norm = []() {
        const char * s = std::getenv("GGML_RDNA3_GDN_MMQ_NORM");
        return s && s[0] != '0';
    }();
    auto rdna3_mmq_few_panel_mode = [](const ggml_type wt, const int64_t cols) -> int {
        if (cols < 2 || cols > MMQ_FEW_WMMA_NCOLS) {
            return 0;
        }
        static const int wide_b6 = []() {
            const char * s = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
            return s ? std::atoi(s) : 1;
        }();
        static const bool q8_few = []() {
            const char * s = std::getenv("GGML_RDNA3_MMQ_FEW_Q8_0");
            return s && s[0] != '0';
        }();
        switch (wt) {
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return 1;
            case GGML_TYPE_IQ4_NL:
                return cols >= 5 ? 2 : 0;
            case GGML_TYPE_Q6_K:
                return cols >= (wide_b6 > 0 ? 7 : 5) ? 2 : 0;
            case GGML_TYPE_Q8_0:
                return cols >= (q8_few ? 2 : 7) ? 2 : 0;
            default:
                return 0;
        }
    };
    block_q8_1 * q8_ptr = nullptr;
    int4 * mmq_q8_ptr = nullptr;
    bool mmq_is_d4 = false;
    const int64_t flat_dim = n_heads * 128;
    if (cuda_ctx->rdna3_cache.enabled) {
        cuda_ctx->rdna3_cache.invalidate_range(mul1_n->data, ggml_nbytes(mul1_n));
        bool want_mmq = false;
        if (rdna3_gdn_mmq_norm && nt >= 2 && nt <= MMQ_FEW_WMMA_NCOLS && (flat_dim % QK_K) == 0 &&
                i + 7 < cgraph->n_nodes) {
            const ggml_tensor * resh = cgraph->nodes[i + 6];
            const ggml_tensor * mm   = cgraph->nodes[i + 7];
            if (resh->op == GGML_OP_RESHAPE && resh->src[0] == mul1_n &&
                mm->op == GGML_OP_MUL_MAT && mm->src[1] == resh && mm->src[0]) {
                const int m = rdna3_mmq_few_panel_mode(mm->src[0]->type, nt);
                if (m != 0) {
                    want_mmq = true;
                    mmq_is_d4 = (m == 2);
                }
            }
        }
        if (want_mmq) {
            const size_t mmq_bytes = size_t(flat_dim / QK_K) * MMQ_FEW_WMMA_Q8_1_INT4 * sizeof(int4);
            if (char * slot = cuda_ctx->rdna3_cache.allocate(
                    mul1_n->data, ggml_nbytes(mul1_n), flat_dim, nt,
                    size_t(flat_dim) * sizeof(float), uint8_t(mmq_is_d4 ? 4 : 2), mmq_bytes)) {
                mmq_q8_ptr = reinterpret_cast<int4 *>(slot);
            }
        } else if (nt <= 8 && (flat_dim % MATRIX_ROW_PADDING) == 0) {
            const size_t q8_bytes = size_t(nt) * size_t(flat_dim / QK8_1) * sizeof(block_q8_1);
            if (char * slot = cuda_ctx->rdna3_cache.allocate(
                    mul1_n->data, ggml_nbytes(mul1_n), flat_dim, nt,
                    size_t(flat_dim) * sizeof(float), uint8_t(0), q8_bytes)) {
                q8_ptr = reinterpret_cast<block_q8_1 *>(slot);
            }
        }
    }

    if (mmq_q8_ptr != nullptr) {
        if (mmq_is_d4) {
            rdna3_gdn_norm_sigmoid_mmq_q8_128<true><<<dim3((uint32_t) n_heads, (uint32_t) nt), 32, 0, cuda_ctx->stream()>>>(
                static_cast<const float *>(attn_out->data),
                static_cast<const float *>(ssm_norm->data),
                static_cast<const float *>(z_v1->data),
                static_cast<float *>(mul1_n->data),
                mmq_q8_ptr,
                (int32_t) n_heads,
                (int32_t) nt,
                z_v1->nb[2] / sizeof(float),
                eps);
        } else {
            rdna3_gdn_norm_sigmoid_mmq_q8_128<false><<<dim3((uint32_t) n_heads, (uint32_t) nt), 32, 0, cuda_ctx->stream()>>>(
                static_cast<const float *>(attn_out->data),
                static_cast<const float *>(ssm_norm->data),
                static_cast<const float *>(z_v1->data),
                static_cast<float *>(mul1_n->data),
                mmq_q8_ptr,
                (int32_t) n_heads,
                (int32_t) nt,
                z_v1->nb[2] / sizeof(float),
                eps);
        }
        rdna3_fusion_hit("4B1_gdn_norm_sigmoid_mmq_q8");
    } else {
        rdna3_gdn_norm_sigmoid_q8_128<<<dim3((uint32_t) n_heads, (uint32_t) nt), 32, 0, cuda_ctx->stream()>>>(
            static_cast<const float *>(attn_out->data),
            static_cast<const float *>(ssm_norm->data),
            static_cast<const float *>(z_v1->data),
            static_cast<float *>(mul1_n->data),
            q8_ptr,
            (int32_t) n_heads,
            z_v1->nb[2] / sizeof(float),
            eps);
        rdna3_fusion_hit("3B3_gdn_norm_sigmoid_q8");
    }
    return 5;
}
// Package 3C-1: Fused Post-Attn FWHT-64 + Strided Gate Sigmoid + Mul + Q8_1 cache emission
// Eliminates fwht_cuda<64> + cpy_scalar + unary_gated + quantize_q8_1 (30 launches/step across 10 QSA layers).
static __global__ __launch_bounds__(32) void rdna3_attn_fwht64_sigmoid_mul_q8(
        const float * __restrict__ kqv_src,  // [4096, nt] contiguous (viewed as [64, 64*nt])
        const float * __restrict__ gate_src, // strided view of Qcur_full: [256, n_heads, nt]
        float       * __restrict__ dst,      // [4096, nt] contiguous
        block_q8_1  * __restrict__ q8_out,   // [nt * 128] or nullptr
        const int32_t n_blk64_per_tok,       // 64 (= 4096 / 64)
        const int64_t sg1,                   // gate nb[1] / sizeof(float) (e.g. 512)
        const int64_t sg2) {                 // gate nb[2] / sizeof(float) (e.g. 8192)
    GGML_RDNA3_KACQ();
    const int32_t blk64 = blockIdx.x;
    const int32_t tok   = blockIdx.y;
    const int32_t lane  = threadIdx.x; // 0..31

    const int64_t base = ((int64_t) tok * n_blk64_per_tok + blk64) * 64;
    float reg0 = kqv_src[base + lane] * 0.125f;
    float reg1 = kqv_src[base + 32 + lane] * 0.125f;

    // Exact fwht_cuda<64> wave32 butterfly
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float v0 = ggml_cuda_shfl_xor(reg0, h, 32);
        const float v1 = ggml_cuda_shfl_xor(reg1, h, 32);
        reg0 = (lane & h) == 0 ? reg0 + v0 : v0 - reg0;
        reg1 = (lane & h) == 0 ? reg1 + v1 : v1 - reg1;
    }
    {
        const float a = reg0;
        const float b = reg1;
        reg0 = a + b;
        reg1 = a - b;
    }

    const int32_t head = blk64 >> 2;         // 256 / 64 = 4 blocks per head
    const int32_t sub  = (blk64 & 3) * 64;
    const int64_t g_base = (int64_t) tok * sg2 + (int64_t) head * sg1 + sub;
    const float g0 = gate_src[g_base + lane];
    const float g1 = gate_src[g_base + 32 + lane];

    const float y0 = reg0 * (1.0f / (1.0f + expf(-g0)));
    const float y1 = reg1 * (1.0f / (1.0f + expf(-g1)));

    dst[base + lane]      = y0;
    dst[base + 32 + lane] = y1;

    if (q8_out != nullptr) {
        // Exact bit-for-bit match with quantize_q8_1 (quantize.cu)
        // Block 0 (elements 0..31)
        {
            const float amax = warp_reduce_max<32>(fabsf(y0));
            const float d    = amax / 127.0f;
            const int8_t q   = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(y0 / d);
            const int sum    = warp_reduce_sum<32, true>((int) q);
            const int64_t blk = ((int64_t) tok * n_blk64_per_tok + blk64) * 2;
            q8_out[blk].qs[lane] = q;
            if (lane == 0) {
                q8_out[blk].ds = make_half2(d, d * sum);
            }
        }
        // Block 1 (elements 32..63)
        {
            const float amax = warp_reduce_max<32>(fabsf(y1));
            const float d    = amax / 127.0f;
            const int8_t q   = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(y1 / d);
            const int sum    = warp_reduce_sum<32, true>((int) q);
            const int64_t blk = ((int64_t) tok * n_blk64_per_tok + blk64) * 2 + 1;
            q8_out[blk].qs[lane] = q;
            if (lane == 0) {
                q8_out[blk].ds = make_half2(d, d * sum);
            }
        }
    }
}

static int ggml_cuda_try_fuse_attn_fwht64_gate_q8(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_ATTN_FWHT_GATE");
        return !s || s[0] != '0';
    }();
    if (!en || i + 6 > cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    // 0:MUL_MAT(FWHT-64), 1:RESHAPE(pregate), 2:VIEW(gate strided), 3:CONT(gate), 4:UNARY(SIGMOID), 5:MUL(attn_gated)
    static const enum ggml_op ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL
    };
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    ggml_tensor * mm_n    = cgraph->nodes[i + 0];
    ggml_tensor * resh_n  = cgraph->nodes[i + 1];
    ggml_tensor * view_g  = cgraph->nodes[i + 2];
    ggml_tensor * cont_g  = cgraph->nodes[i + 3];
    ggml_tensor * sig_n   = cgraph->nodes[i + 4];
    ggml_tensor * mul_n   = cgraph->nodes[i + 5];

    if (!ggml_cuda_op_mul_mat_use_fwht(mm_n) || mm_n->ne[0] != 64 ||
        ggml_get_unary_op(sig_n) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const ggml_tensor * kqv_src = mm_n->src[1];
    if (!kqv_src || resh_n->src[0] != mm_n || cont_g->src[0] != view_g || sig_n->src[0] != cont_g ||
        !((mul_n->src[0] == resh_n && mul_n->src[1] == sig_n) ||
          (mul_n->src[1] == resh_n && mul_n->src[0] == sig_n))) {
        return 0;
    }
    const int64_t flat_dim = mul_n->ne[0];
    const int64_t nt       = mul_n->ne[1];
    if (mul_n->ne[2] != 1 || mul_n->ne[3] != 1 || nt < 1 || nt > 64 ||
        (flat_dim % 256) != 0 ||
        view_g->ne[0] != 256 || view_g->ne[1] != flat_dim / 256 || view_g->ne[2] != nt || view_g->ne[3] != 1 ||
        view_g->nb[0] != sizeof(float) ||
        kqv_src->type != GGML_TYPE_F32 || view_g->type != GGML_TYPE_F32 || mul_n->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(kqv_src) || !ggml_is_contiguous(mul_n)) {
        return 0;
    }
    for (int k = 0; k < 6; ++k) {
        const ggml_tensor * nd = cgraph->nodes[i + k];
        if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        if (k == 5) continue;
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        if (nd->op == GGML_OP_VIEW && nd->src[0] && nd->src[0]->op == GGML_OP_NONE) {
            continue; // scheduler-split leaf view (e.g. anchor_ids view replaced by ROCm0# copy)
        }
        int sub_uses = 0;
        for (int j = k + 1; j < 6; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[i + j]->src[s] == nd) sub_uses++;
            }
        }
        if (sub_uses != ggml_node_get_use_count(cgraph, i + k)) {
            return 0;
        }
    }
    int out_nodes[1] = { i + 5 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, out_nodes, 1)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mul_n, kqv_src) || ggml_cuda_tensors_overlap(mul_n, view_g)) {
        return 0;
    }

    block_q8_1 * q8_ptr = nullptr;
    if (cuda_ctx->rdna3_cache.enabled) {
        cuda_ctx->rdna3_cache.invalidate_range(mul_n->data, ggml_nbytes(mul_n));
        if (nt <= 8 && (flat_dim % MATRIX_ROW_PADDING) == 0) {
            const size_t q8_bytes = size_t(nt) * size_t(flat_dim / QK8_1) * sizeof(block_q8_1);
            if (char * slot = cuda_ctx->rdna3_cache.allocate(
                    mul_n->data, ggml_nbytes(mul_n), flat_dim, nt,
                    size_t(flat_dim) * sizeof(float), uint8_t(0), q8_bytes)) {
                q8_ptr = reinterpret_cast<block_q8_1 *>(slot);
            }
        }
    }

    const int32_t n_blk64 = (int32_t) (flat_dim / 64);
    rdna3_attn_fwht64_sigmoid_mul_q8<<<dim3((uint32_t) n_blk64, (uint32_t) nt), 32, 0, cuda_ctx->stream()>>>(
        static_cast<const float *>(kqv_src->data),
        static_cast<const float *>(view_g->data),
        static_cast<float *>(mul_n->data),
        q8_ptr,
        n_blk64,
        view_g->nb[1] / sizeof(float),
        view_g->nb[2] / sizeof(float));
    rdna3_fusion_hit("3C1_attn_fwht64_gate_q8");
    return 5;
}

static int ggml_cuda_try_fuse_rms_norm_mul_rope_fwht256(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_ROPE_FWHT");
        return !s || s[0] != '0';
    }();
    if (!en || i + 5 > cgraph->n_nodes) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    static const enum ggml_op ops[5] = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT
    };
    for (int k = 0; k < 5; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    ggml_tensor * norm_n = cgraph->nodes[i + 0];
    ggml_tensor * mul_n  = cgraph->nodes[i + 1];
    ggml_tensor * rope_n = cgraph->nodes[i + 2];
    ggml_tensor * resh_n = cgraph->nodes[i + 3];
    ggml_tensor * mm_n   = cgraph->nodes[i + 4];

    if (!ggml_cuda_op_mul_mat_use_fwht(mm_n) || mm_n->ne[0] != 256 ||
        resh_n->src[0] != rope_n || mm_n->src[1] != resh_n ||
        rope_n->src[0] != mul_n ||
        !(mul_n->src[0] == norm_n || mul_n->src[1] == norm_n)) {
        return 0;
    }
    const ggml_tensor * x = norm_n->src[0];
    const ggml_tensor * mul_src = (mul_n->src[0] == norm_n) ? mul_n->src[1] : mul_n->src[0];
    if (!x || !mul_src || x->ne[0] != 256 || x->type != GGML_TYPE_F32 || mul_src->type != GGML_TYPE_F32 ||
        rope_n->type != GGML_TYPE_F32 || mm_n->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || mul_src->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(rope_n) || !ggml_is_contiguous(mm_n) ||
        ggml_nelements(rope_n) != ggml_nelements(mm_n)) {
        return 0;
    }
    int out_nodes[1] = { i + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops, out_nodes, 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_nodes, 1)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mm_n, x) || ggml_cuda_tensors_overlap(mm_n, mul_src)) {
        return 0;
    }

    // WS-4b3: Extend 3C-2 (Kcur) to absorb immediately following [RESHAPE] + VIEW + SET_ROWS(Q5_0) (-10 launches/step)
    static const bool en_k_set_rows = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS");
        return !s || s[0] != '0';
    }();
    if (en_k_set_rows &&
        (mm_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i + 4) == 1) {
        int k = i + 5;
        const ggml_tensor * cur_t = mm_n;
        bool ok_sr = true;
        if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[k]->src[0] == cur_t &&
            (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(cgraph, k) == 1) {
            cur_t = cgraph->nodes[k++];
        }
        if (k + 1 < cgraph->n_nodes &&
            cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->src[0] == cur_t &&
            cgraph->nodes[k]->view_offs == 0 &&
            (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(cgraph, k) == 1 &&
            cgraph->nodes[k + 1]->op == GGML_OP_SET_ROWS &&
            cgraph->nodes[k + 1]->src[0] == cgraph->nodes[k]) {
            ggml_tensor * sr_n = cgraph->nodes[k + 1];
            if (sr_n->type == GGML_TYPE_Q5_0 && sr_n->src[1] && sr_n->src[1]->type == GGML_TYPE_I64 &&
                !ggml_cuda_tensors_overlap(sr_n, x) && !ggml_cuda_tensors_overlap(sr_n, mul_src) &&
                !ggml_cuda_tensors_overlap(sr_n, rope_n->src[1]) &&
                !ggml_cuda_tensors_overlap(sr_n, sr_n->src[1])) {
                if (ggml_cuda_op_rms_norm_mul_rope_fwht256_set_rows_fused(*cuda_ctx, norm_n, mul_n, rope_n, sr_n)) {
                    rdna3_fusion_hit("WS4b3_k_rope_fwht256_set_rows_q5_0");
                    return (k + 1) - i;
                }
            }
        }
        GGML_UNUSED(ok_sr);
    }

    ggml_cuda_op_rms_norm_mul_rope_fwht256_fused(*cuda_ctx, norm_n, mul_n, rope_n, mm_n);
    rdna3_fusion_hit("3C2_rms_norm_mul_rope_fwht256");
    return 4;
}

// WS-4b4: Fused Vcur FWHT-64 + SET_ROWS(Q4_0) (-10 launches/step, 0-ULP match to fwht_cuda<64> + k_set_rows_quant)
static __global__ __launch_bounds__(32) void rdna3_fwht64_set_rows_q4_0(
        const float   * __restrict__ v_raw,
        const int64_t * __restrict__ row_idxs,
        block_q4_0    * __restrict__ kv_dst,
        const int32_t n_blk64_per_tok,
        const int64_t idx_s0,
        const int64_t kv_s1_blk) {
    GGML_RDNA3_KACQ();
    const int32_t blk64 = blockIdx.x;
    const int32_t tok   = blockIdx.y;
    const int32_t lane  = threadIdx.x; // 0..31

    const int64_t base = ((int64_t) tok * n_blk64_per_tok + blk64) * 64;
    float reg0 = v_raw[base + lane] * 0.125f;
    float reg1 = v_raw[base + 32 + lane] * 0.125f;

#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float v0 = ggml_cuda_shfl_xor(reg0, h, 32);
        const float v1 = ggml_cuda_shfl_xor(reg1, h, 32);
        reg0 = (lane & h) == 0 ? reg0 + v0 : v0 - reg0;
        reg1 = (lane & h) == 0 ? reg1 + v1 : v1 - reg1;
    }
    const float a = reg0;
    const float b = reg1;
    reg0 = a + b;
    reg1 = a - b;

    __shared__ float s_buf[64];
    s_buf[lane]      = reg0;
    s_buf[32 + lane] = reg1;
    __syncwarp();

    if (lane < 2) {
        const int64_t dst_row = row_idxs[(int64_t) tok * idx_s0];
        block_q4_0 * dst_blk  = kv_dst + dst_row * kv_s1_blk + (int64_t) blk64 * 2 + lane;
        quantize_f32_q4_0_block(s_buf + lane * 32, dst_blk);
    }
}

// Phase 4A: Fused DFlash2 post-TopK selector lattice packer (replaces ~32 tail kernels with 1)
static __device__ __forceinline__ void rdna3_dequant_q6k_lane64(
        const block_q6_K * __restrict__ blk,
        const int tid,
        float & v0, float & v1, float & v2, float & v3) {
    const int ip = tid >> 5;          // 0 or 1
    const int il = tid & 31;          // 0..31
    const int is = 8 * ip + (il >> 4);
    const float d = __half2float(blk->d);
    const uint8_t * ql = blk->ql + 64 * ip + il;
    const uint8_t   qh = blk->qh[32 * ip + il];
    const int8_t  * sc = blk->scales + is;
    v0 = d * (float) sc[0] * (float) ((int8_t) ((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
    v1 = d * (float) sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
    v2 = d * (float) sc[4] * (float) ((int8_t) ((ql[ 0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32);
    v3 = d * (float) sc[6] * (float) ((int8_t) ((ql[32]  >> 4) | (((qh >> 6) & 3) << 4)) - 32);
}

// Phase 4A: Fused DFlash2 post-TopK selector lattice packer (replaces ~32 tail kernels with 1)

static bool rdna3_is_dflash2_lattice_name(const char * name) {
    return name && (strcmp(name, "dflash2_lattice") == 0 || strcmp(name, "dflash2_lattice_compact") == 0);
}

template <bool compact = false>
static __global__ __launch_bounds__(64) void rdna3_dflash2_post_topk_pack_q6k(
        const int32_t    * __restrict__ candidates,   // [16, n_scored]
        const float      * __restrict__ logits,       // [vocab, n_scored], stride vocab_stride
        const float      * __restrict__ gate,         // [256, n_scored], stride gate_stride
        const int32_t    * __restrict__ anchor_ptr,   // [>=1], anchor_ptr[0] = anchor token id
        const block_q6_K * __restrict__ next_w,       // [vocab] (1 block_q6_K per 256-dim row)
        const block_q6_K * __restrict__ prev_w,       // [vocab] (1 block_q6_K per 256-dim row)
        const int32_t    * __restrict__ vocab_lut,    // optional [vocab_trim] -> target vocab id
        float            * __restrict__ out,          // [n_embd, block_size] or compact [32 + 272*(K-1)]
        const int64_t vocab_stride,
        const int64_t gate_stride,
        const int32_t n_embd,
        const int32_t pos_offset) {
    const int j   = blockIdx.x; // 0..15 (successor candidate)
    const int p   = compact ? (int) blockIdx.y + 1 : (int) blockIdx.y; // 1..K or 0..block_size-1
    const int tid = threadIdx.x; // 0..63
    const int lane = tid & 31;
    const int wave = tid >> 5;

    float * row_out = compact
        ? (p == 1 ? out : out + 32 + (int64_t) (p - 2) * 272)
        : (out + (int64_t) p * n_embd);

    if constexpr (!compact) {
        if (p == 0) {
            // Anchor row: all zeros (16 blocks * 64 threads = 1024 threads)
            for (int idx = j * 64 + tid; idx < n_embd; idx += 1024) {
                row_out[idx] = 0.0f;
            }
            return;
        }
    }

    const int scored_idx = p - pos_offset;
    const int32_t succ_idx = candidates[scored_idx * 16 + j];
    const float   unary    = logits[(int64_t) scored_idx * vocab_stride + succ_idx];
    const int32_t succ_id  = vocab_lut ? vocab_lut[succ_idx] : succ_idx;

    const int ip = wave;
    const int il = lane;
    const int base_r = 128 * ip + il;
    const float * g_row = gate + (int64_t) scored_idx * gate_stride;
    const float g0 = g_row[base_r +  0];
    const float g1 = g_row[base_r + 32];
    const float g2 = g_row[base_r + 64];
    const float g3 = g_row[base_r + 96];

    float s0, s1, s2, s3;
    rdna3_dequant_q6k_lane64(next_w + succ_id, tid, s0, s1, s2, s3);

    __shared__ float s_wave[2];

    if (p == 1) {
        const int32_t pred_id = anchor_ptr[0];
        float p0, p1, p2, p3;
        rdna3_dequant_q6k_lane64(prev_w + pred_id, tid, p0, p1, p2, p3);
        float acc = s0 * (p0 * g0) + s1 * (p1 * g1) + s2 * (p2 * g2) + s3 * (p3 * g3);
        acc = warp_reduce_sum<32>(acc);
        if (lane == 0) {
            s_wave[wave] = acc;
        }
        __syncthreads();
        const float score = (s_wave[0] + s_wave[1]) + unary;
        if constexpr (compact) {
            if (tid == 0) {
                row_out[16 + j] = score;
            }
        } else {
            if (tid < 16) {
                row_out[16 + tid * 16 + j] = score;
            }
        }
    } else {
        const int prev_scored = (p - 1) - pos_offset;
        for (int i = 0; i < 16; ++i) {
            const int32_t pred_idx = candidates[prev_scored * 16 + i];
            const int32_t pred_id  = vocab_lut ? vocab_lut[pred_idx] : pred_idx;
            float p0, p1, p2, p3;
            rdna3_dequant_q6k_lane64(prev_w + pred_id, tid, p0, p1, p2, p3);
            float acc = s0 * (p0 * g0) + s1 * (p1 * g1) + s2 * (p2 * g2) + s3 * (p3 * g3);
            acc = warp_reduce_sum<32>(acc);
            if (lane == 0) {
                s_wave[wave] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                row_out[16 + i * 16 + j] = (s_wave[0] + s_wave[1]) + unary;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        row_out[j] = (float) succ_id;
    }
    if constexpr (!compact) {
        for (int idx = 272 + j * 64 + tid; idx < n_embd; idx += 1024) {
            row_out[idx] = 0.0f;
        }
    }
}

static bool rdna3_find_dflash2_tail_inputs(
        const ggml_cgraph * cgraph,
        int first_idx,
        int last_idx,
        const ggml_tensor * & cand_n,
        const ggml_tensor * & logits_n,
        const ggml_tensor * & gate_n,
        const ggml_tensor * & anchor_src,
        const ggml_tensor * & next_w,
        const ggml_tensor * & prev_w,
        const ggml_tensor * & vocab_lut_t) {
    cand_n = logits_n = gate_n = anchor_src = next_w = prev_w = vocab_lut_t = nullptr;
    auto in_tail = [&](const ggml_tensor * t) -> bool {
        for (int k = first_idx; k <= last_idx; ++k) {
            if (cgraph->nodes[k] == t) return true;
        }
        return false;
    };
    for (int k = first_idx; k <= last_idx; ++k) {
        const ggml_tensor * nd = cgraph->nodes[k];
        if (nd->op == GGML_OP_UNARY && ggml_get_unary_op(nd) == GGML_UNARY_OP_TANH) {
            return false; // softcap active
        }
        if (nd->op == GGML_OP_GET_ROWS && nd->src[0]) {
            if (strcmp(nd->src[0]->name, "selector_successor.weight") == 0) {
                next_w = nd->src[0];
            } else if (strcmp(nd->name, "dflash2_cand_mapped") == 0 ||
                       strcmp(nd->src[0]->name, "dflash2_vocab_lut") == 0) {
                vocab_lut_t = nd->src[0];
            } else if (strcmp(nd->src[0]->name, "selector_predecessor.weight") == 0) {
                prev_w = nd->src[0];
                if (nd->ne[1] == 1 && nd->src[1]) {
                    const ggml_tensor * id_t = nd->src[1];
                    while (id_t && id_t->op == GGML_OP_RESHAPE) id_t = id_t->src[0];
                    if (id_t && id_t->op == GGML_OP_CONT && id_t->src[0]) {
                        anchor_src = id_t->src[0];
                    }
                }
            }
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nd->src[s];
            if (!src || in_tail(src)) continue;
            if (src->op == GGML_OP_TOP_K) {
                cand_n = src;
                logits_n = src->src[0];
            } else if (src->op == GGML_OP_MUL_MAT && src->src[0] &&
                       strcmp(src->src[0]->name, "selector_hidden.weight") == 0) {
                gate_n = src;
            }
        }
    }
    return cand_n && logits_n && gate_n && anchor_src && next_w && prev_w;
}

static int ggml_cuda_try_fuse_dflash2_selector_tail(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_FUSE_DRAFT_TAIL");
        return s && s[0] != '0';
    }();
    const int last = cgraph->n_nodes - 1;
    if (!en || last <= i + 4 || !rdna3_is_dflash2_lattice_name(cgraph->nodes[last]->name)) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }

    const ggml_tensor * cand_n = nullptr, * logits_n = nullptr, * gate_n = nullptr;
    const ggml_tensor * anchor_src = nullptr, * next_w = nullptr, * prev_w = nullptr, * vocab_lut_t = nullptr;
    if (!rdna3_find_dflash2_tail_inputs(cgraph, i, last, cand_n, logits_n, gate_n, anchor_src, next_w, prev_w, vocab_lut_t)) {
        return 0;
    }
    ggml_tensor * lattice = cgraph->nodes[last];
    const bool is_compact  = strcmp(lattice->name, "dflash2_lattice_compact") == 0;
    const int64_t top_k    = cand_n->ne[0];
    const int64_t n_scored = cand_n->ne[1];
    const int64_t n_embd   = lattice->ne[0];
    const int64_t block_size = is_compact
        ? ((lattice->ne[0] >= 32 && (lattice->ne[0] - 32) % 272 == 0) ? (2 + (lattice->ne[0] - 32) / 272) : -1)
        : lattice->ne[1];
    const int64_t pos_offset = block_size - n_scored;
    if (top_k != 16 || gate_n->ne[0] != 256 || gate_n->ne[1] != n_scored ||
        (!is_compact && n_embd < 272) || (is_compact && lattice->ne[1] != 1) ||
        block_size < 2 || block_size > 16 ||
        (pos_offset != 0 && pos_offset != 1) ||
        lattice->ne[2] != 1 || lattice->ne[3] != 1 ||
        cand_n->type != GGML_TYPE_I32 || logits_n->type != GGML_TYPE_F32 ||
        gate_n->type != GGML_TYPE_F32 || anchor_src->type != GGML_TYPE_I32 ||
        lattice->type != GGML_TYPE_F32 ||
        next_w->type != GGML_TYPE_Q6_K || prev_w->type != GGML_TYPE_Q6_K ||
        next_w->ne[0] != 256 || prev_w->ne[0] != 256 ||
        !ggml_is_contiguous(cand_n) || !ggml_is_contiguous(gate_n) || !ggml_is_contiguous(lattice)) {
        return 0;
    }

    // Verify every node in [i..last-1] is strictly internal to the tail
    const bool last_is_resh = (lattice->op == GGML_OP_RESHAPE && lattice->src[0] == cgraph->nodes[last - 1]);
    for (int k = i; k < last; ++k) {
        const ggml_tensor * nd = cgraph->nodes[k];
        if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && !(last_is_resh && k == last - 1)) {
            return 0;
        }
        if (nd->op == GGML_OP_VIEW && nd->src[0] && nd->src[0]->op == GGML_OP_NONE) {
            continue; // scheduler-split leaf view (e.g. anchor_ids view replaced by ROCm0# copy)
        }
        int sub_uses = 0;
        for (int j = k; j <= last; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[j]->src[s] == nd) sub_uses++;
            }
        }
        if (sub_uses != ggml_node_get_use_count(cgraph, k)) {
            return 0;
        }
    }

    // Only the 4 live runtime inputs (cand_n, logits_n, gate_n, anchor_src) are read by the fused kernel;
    // all intermediate nodes in [i..last-1] are completely elided.
    if (ggml_cuda_tensors_overlap(lattice, cand_n) || ggml_cuda_tensors_overlap(lattice, logits_n) ||
        ggml_cuda_tensors_overlap(lattice, gate_n) || ggml_cuda_tensors_overlap(lattice, anchor_src)) {
        return 0;
    }

    if (vocab_lut_t &&
        (vocab_lut_t->type != GGML_TYPE_I32 || vocab_lut_t->ne[0] != 1 || vocab_lut_t->ne[1] != logits_n->ne[0] ||
         vocab_lut_t->ne[2] != 1 || vocab_lut_t->ne[3] != 1 || !ggml_is_contiguous(vocab_lut_t) ||
         ggml_cuda_tensors_overlap(lattice, vocab_lut_t))) {
        return 0;
    }

    const int32_t * vocab_lut = vocab_lut_t ? static_cast<const int32_t *>(vocab_lut_t->data) : nullptr;
    if (is_compact) {
        rdna3_dflash2_post_topk_pack_q6k<true><<<dim3(16, (uint32_t) (block_size - 1)), 64, 0, cuda_ctx->stream()>>>(
            static_cast<const int32_t *>(cand_n->data),
            static_cast<const float *>(logits_n->data),
            static_cast<const float *>(gate_n->data),
            static_cast<const int32_t *>(anchor_src->data),
            static_cast<const block_q6_K *>(next_w->data),
            static_cast<const block_q6_K *>(prev_w->data),
            vocab_lut,
            static_cast<float *>(lattice->data),
            logits_n->nb[1] / sizeof(float),
            gate_n->nb[1] / sizeof(float),
            (int32_t) n_embd,
            (int32_t) pos_offset);
    } else {
        rdna3_dflash2_post_topk_pack_q6k<false><<<dim3(16, (uint32_t) block_size), 64, 0, cuda_ctx->stream()>>>(
            static_cast<const int32_t *>(cand_n->data),
            static_cast<const float *>(logits_n->data),
            static_cast<const float *>(gate_n->data),
            static_cast<const int32_t *>(anchor_src->data),
            static_cast<const block_q6_K *>(next_w->data),
            static_cast<const block_q6_K *>(prev_w->data),
            vocab_lut,
            static_cast<float *>(lattice->data),
            logits_n->nb[1] / sizeof(float),
            gate_n->nb[1] / sizeof(float),
            (int32_t) n_embd,
            (int32_t) pos_offset);
    }
    rdna3_fusion_hit("4A_dflash2_post_topk_pack");
    return last - i;
}
// Phase 4C-2b (+ WS-4c2): Fused Shared-Expert Gate [+ MoE Weighted Reduction] + DSV4_HC_POST
template <bool fuse_moe_red = false>
static __global__ __launch_bounds__(256, 4) void rdna3_shgate_dsv4_hc_post_f32(
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ shexp,
        const float * __restrict__ moe,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float       * __restrict__ dst,
        const int64_t ne00_4,
        const int64_t x_nb1_f32,
        const int64_t shexp_nb1_f32,
        const int64_t moe_nb1_f32,
        const int64_t res_s1_4,
        const int64_t res_s2_4,
        const int64_t post_s0,
        const int64_t post_s1,
        const int64_t dst_s1_4,
        const int64_t dst_s2_4,
        const float   gate_scale_out,
        const float4 * __restrict__ moe_experts = nullptr,
        const float  * __restrict__ moe_weights = nullptr,
        const int                   n_expert_used = 0) {
    GGML_RDNA3_KACQ();
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 * w4 = reinterpret_cast<const float4 *>(w);
    const float4 * x4 = reinterpret_cast<const float4 *>(x + (int64_t) tok * x_nb1_f32);

    float sum = 0.0f;
    for (int64_t j = tid; j < ne00_4; j += 256) {
        const float4 wv = w4[j];
        const float4 xv = x4[j];
        sum = __fmaf_rn(wv.x, xv.x, sum);
        sum = __fmaf_rn(wv.y, xv.y, sum);
        sum = __fmaf_rn(wv.z, xv.z, sum);
        sum = __fmaf_rn(wv.w, xv.w, sum);
    }

    sum = warp_reduce_sum<32>(sum);
    __shared__ float smem[8];
    __shared__ float smem_p[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem[warp] = sum;
    }
    if (tid < 4) {
        const float pv = post[(int64_t) tid * post_s0 + (int64_t) tok * post_s1];
        smem_p[tid] = gate_scale_out * (1.0f / (1.0f + expf(-pv)));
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

    const float g  = smem[0];
    const float p0 = smem_p[0];
    const float p1 = smem_p[1];
    const float p2 = smem_p[2];
    const float p3 = smem_p[3];

    const float4 * s4 = reinterpret_cast<const float4 *>(shexp + (int64_t) tok * shexp_nb1_f32);
    const float4 * m4 = reinterpret_cast<const float4 *>(moe   + (int64_t) tok * moe_nb1_f32);
    const float4 * r4 = reinterpret_cast<const float4 *>(residual) + (int64_t) tok * res_s2_4;
    float4       * d4 = reinterpret_cast<float4 *>(dst)            + (int64_t) tok * dst_s2_4;

    for (int64_t j = tid; j < ne00_4; j += 256) {
        const float4 sv = s4[j];
        float4 mv;
        if constexpr (fuse_moe_red) {
            const int64_t first_row = (int64_t) tok * n_expert_used;
            const float   w0        = moe_weights[first_row];
            const float4  e0        = moe_experts[first_row * ne00_4 + j];
            mv = make_float4(e0.x * w0, e0.y * w0, e0.z * w0, e0.w * w0);
            for (int e = 1; e < n_expert_used; ++e) {
                const int64_t row = first_row + e;
                const float   we  = moe_weights[row];
                const float4  ee  = moe_experts[row * ne00_4 + j];
                mv.x += ee.x * we;
                mv.y += ee.y * we;
                mv.z += ee.z * we;
                mv.w += ee.w * we;
            }
        } else {
            mv = m4[j];
        }
        const float x0 = __fadd_rn(mv.x, __fmul_rn(sv.x, g));
        const float x1 = __fadd_rn(mv.y, __fmul_rn(sv.y, g));
        const float x2 = __fadd_rn(mv.z, __fmul_rn(sv.z, g));
        const float x3 = __fadd_rn(mv.w, __fmul_rn(sv.w, g));

        const float4 rv0 = r4[0 * res_s1_4 + j];
        d4[0 * dst_s1_4 + j] = make_float4(x0 * p0 + rv0.x, x1 * p0 + rv0.y, x2 * p0 + rv0.z, x3 * p0 + rv0.w);
        const float4 rv1 = r4[1 * res_s1_4 + j];
        d4[1 * dst_s1_4 + j] = make_float4(x0 * p1 + rv1.x, x1 * p1 + rv1.y, x2 * p1 + rv1.z, x3 * p1 + rv1.w);
        const float4 rv2 = r4[2 * res_s1_4 + j];
        d4[2 * dst_s1_4 + j] = make_float4(x0 * p2 + rv2.x, x1 * p2 + rv2.y, x2 * p2 + rv2.z, x3 * p2 + rv2.w);
        const float4 rv3 = r4[3 * res_s1_4 + j];
        d4[3 * dst_s1_4 + j] = make_float4(x0 * p3 + rv3.x, x1 * p3 + rv3.y, x2 * p3 + rv3.z, x3 * p3 + rv3.w);
    }
}

// Phase 4D-3a: Fused DSV4_HC_POST (Attn->FFN) + HC RMSNorm(2048)*w + Q8_1 cache emission (40 launches/step eliminated)
static __global__ __launch_bounds__(512) void rdna3_hc_post_rms_norm_mul_q8_2048(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float4 * __restrict__ w_norm,
        float4       * __restrict__ hc_post_dst,
        float4       * __restrict__ hc_norm_dst,
        block_q8_1   * __restrict__ q8_out,
        const int64_t x_s1_4,
        const int64_t res_s1_4,
        const int64_t res_s2_4,
        const int64_t post_s0,
        const int64_t post_s1,
        const int64_t pdst_s1_4,
        const int64_t pdst_s2_4,
        const int     mul_nrows,
        const float   gate_scale_in,
        const float   gate_scale_out,
        const float   eps) {
    GGML_RDNA3_KACQ();
    const int tid       = threadIdx.x; // 0..511
    const int lane      = tid & 31;
    const int wave      = tid >> 5;
    const int stream_id = blockIdx.x;  // 0..3
    const int tok       = blockIdx.y;  // 0..nt-1

    const float pv = post[(int64_t) stream_id * post_s0 + (int64_t) tok * post_s1];
    const float p  = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * pv))));

    const float4 vxin = x[(int64_t) tok * x_s1_4 + tid];
    const float4 vr   = residual[(int64_t) tok * res_s2_4 + (int64_t) stream_id * res_s1_4 + tid];
    const float4 vx   = make_float4(vxin.x * p + vr.x, vxin.y * p + vr.y, vxin.z * p + vr.z, vxin.w * p + vr.w);
    hc_post_dst[(int64_t) tok * pdst_s2_4 + (int64_t) stream_id * pdst_s1_4 + tid] = vx;

    const float4 vw = w_norm[int64_t(mul_nrows == 4 ? stream_id : 0) * 512 + tid];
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
    const float4 vy = make_float4(vx.x * inv_rms * vw.x, vx.y * inv_rms * vw.y,
                                  vx.z * inv_rms * vw.z, vx.w * inv_rms * vw.w);
    const int64_t row_off = (int64_t(tok) * 4 + stream_id) * 512;
    hc_norm_dst[row_off + tid] = vy;

    if (q8_out != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(vy.x), fabsf(vy.y)), fmaxf(fabsf(vy.z), fabsf(vy.w)));
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffULL, amax, mask, 32));
        }
        const float d = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.w / d);
        int qsum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            qsum += __shfl_xor_sync(0xffffffffULL, qsum, mask, 32);
        }
        const int sub_lane    = tid & 7;
        const int64_t blk_idx = (int64_t(tok) * 4 + stream_id) * 64 + (tid >> 3);
        q8_out[blk_idx].qs[sub_lane * 4 + 0] = q0;
        q8_out[blk_idx].qs[sub_lane * 4 + 1] = q1;
        q8_out[blk_idx].qs[sub_lane * 4 + 2] = q2;
        q8_out[blk_idx].qs[sub_lane * 4 + 3] = q3;
        if (sub_lane == 0) {
            q8_out[blk_idx].ds = make_half2(d, d * qsum);
        }
    }
}

// Phase 4D-3b (+ WS-4c2): Fused Shared-Expert Gate [+ MoE Weighted Reduction] + DSV4_HC_POST (FFN->Attn) + HC RMSNorm(2048)*w + Q8_1 cache
template <bool fuse_moe_red = false>
static __global__ __launch_bounds__(512) void rdna3_shgate_hc_post_rms_norm_mul_q8_2048(
        const float  * __restrict__ w_sh,
        const float  * __restrict__ x_sh,
        const float  * __restrict__ shexp,
        const float  * __restrict__ moe,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float4 * __restrict__ w_norm,
        float4       * __restrict__ hc_post_dst,
        float4       * __restrict__ hc_norm_dst,
        block_q8_1   * __restrict__ q8_out,
        const int64_t x_nb1_f32,
        const int64_t shexp_nb1_f32,
        const int64_t moe_nb1_f32,
        const int64_t res_s1_4,
        const int64_t res_s2_4,
        const int64_t post_s0,
        const int64_t post_s1,
        const int64_t pdst_s1_4,
        const int64_t pdst_s2_4,
        const int     mul_nrows,
        const float   gate_scale_out,
        const float   eps,
        const float4 * __restrict__ moe_experts = nullptr,
        const float  * __restrict__ moe_weights = nullptr,
        const int                   n_expert_used = 0) {
    GGML_RDNA3_KACQ();
    const int tid       = threadIdx.x; // 0..511
    const int lane      = tid & 31;
    const int wave      = tid >> 5;
    const int stream_id = blockIdx.x;  // 0..3
    const int tok       = blockIdx.y;  // 0..nt-1

    __shared__ float smem[16];
    __shared__ float s_g;
    __shared__ float s_scale;

    // Step 1: 0-ULP match to rdna3_shgate_dsv4_hc_post_f32 dot product (256 threads x 2 float4s)
    if (tid < 256) {
        const float4 * w4 = reinterpret_cast<const float4 *>(w_sh);
        const float4 * x4 = reinterpret_cast<const float4 *>(x_sh + (int64_t) tok * x_nb1_f32);
        const float4 wv0 = w4[tid];
        const float4 xv0 = x4[tid];
        float sum = 0.0f;
        sum = __fmaf_rn(wv0.x, xv0.x, sum);
        sum = __fmaf_rn(wv0.y, xv0.y, sum);
        sum = __fmaf_rn(wv0.z, xv0.z, sum);
        sum = __fmaf_rn(wv0.w, xv0.w, sum);
        const float4 wv1 = w4[tid + 256];
        const float4 xv1 = x4[tid + 256];
        sum = __fmaf_rn(wv1.x, xv1.x, sum);
        sum = __fmaf_rn(wv1.y, xv1.y, sum);
        sum = __fmaf_rn(wv1.z, xv1.z, sum);
        sum = __fmaf_rn(wv1.w, xv1.w, sum);
        sum = warp_reduce_sum<32>(sum);
        if (lane == 0) {
            smem[wave] = sum;
        }
    }
    __syncthreads();

    if (wave == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum<8>(v);
        if (lane == 0) {
            s_g = 1.0f / (1.0f + expf(-v));
        }
    }
    __syncthreads();

    const float g  = s_g;
    const float pv = post[(int64_t) stream_id * post_s0 + (int64_t) tok * post_s1];
    const float p  = gate_scale_out * (1.0f / (1.0f + expf(-pv)));

    const float4 sv = reinterpret_cast<const float4 *>(shexp + (int64_t) tok * shexp_nb1_f32)[tid];
    float4 mv;
    if constexpr (fuse_moe_red) {
        const int64_t first_row = (int64_t) tok * n_expert_used;
        const float   w0        = moe_weights[first_row];
        const float4  e0        = moe_experts[first_row * 512 + tid];
        mv = make_float4(e0.x * w0, e0.y * w0, e0.z * w0, e0.w * w0);
        for (int e = 1; e < n_expert_used; ++e) {
            const int64_t row = first_row + e;
            const float   we  = moe_weights[row];
            const float4  ee  = moe_experts[row * 512 + tid];
            mv.x += ee.x * we;
            mv.y += ee.y * we;
            mv.z += ee.z * we;
            mv.w += ee.w * we;
        }
    } else {
        mv = reinterpret_cast<const float4 *>(moe + (int64_t) tok * moe_nb1_f32)[tid];
    }
    const float x0 = __fadd_rn(mv.x, __fmul_rn(sv.x, g));
    const float x1 = __fadd_rn(mv.y, __fmul_rn(sv.y, g));
    const float x2 = __fadd_rn(mv.z, __fmul_rn(sv.z, g));
    const float x3 = __fadd_rn(mv.w, __fmul_rn(sv.w, g));

    const float4 vr = residual[(int64_t) tok * res_s2_4 + (int64_t) stream_id * res_s1_4 + tid];
    const float4 vx = make_float4(x0 * p + vr.x, x1 * p + vr.y, x2 * p + vr.z, x3 * p + vr.w);
    hc_post_dst[(int64_t) tok * pdst_s2_4 + (int64_t) stream_id * pdst_s1_4 + tid] = vx;

    const float4 vw = w_norm[int64_t(mul_nrows == 4 ? stream_id : 0) * 512 + tid];
    float sq = vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
    sq = warp_reduce_sum<32>(sq);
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
    const float4 vy = make_float4(vx.x * inv_rms * vw.x, vx.y * inv_rms * vw.y,
                                  vx.z * inv_rms * vw.z, vx.w * inv_rms * vw.w);
    const int64_t row_off = (int64_t(tok) * 4 + stream_id) * 512;
    hc_norm_dst[row_off + tid] = vy;

    if (q8_out != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(vy.x), fabsf(vy.y)), fmaxf(fabsf(vy.z), fabsf(vy.w)));
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffULL, amax, mask, 32));
        }
        const float d = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(vy.w / d);
        int qsum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            qsum += __shfl_xor_sync(0xffffffffULL, qsum, mask, 32);
        }
        const int sub_lane    = tid & 7;
        const int64_t blk_idx = (int64_t(tok) * 4 + stream_id) * 64 + (tid >> 3);
        q8_out[blk_idx].qs[sub_lane * 4 + 0] = q0;
        q8_out[blk_idx].qs[sub_lane * 4 + 1] = q1;
        q8_out[blk_idx].qs[sub_lane * 4 + 2] = q2;
        q8_out[blk_idx].qs[sub_lane * 4 + 3] = q3;
        if (sub_lane == 0) {
            q8_out[blk_idx].ds = make_half2(d, d * qsum);
        }
    }
}
#endif

#ifdef GGML_USE_HIP
struct rdna3_deferred_moe_red_t {
    const ggml_cgraph * cg            = nullptr;
    const ggml_tensor * moe_dst       = nullptr;
    const ggml_tensor * experts       = nullptr;
    const ggml_tensor * weights       = nullptr;
    int                 n_expert_used = 0;
};
static thread_local rdna3_deferred_moe_red_t rdna3_deferred_moe_red;

struct rdna3_deferred_fill_tkm_t {
    const ggml_cgraph * cg    = nullptr;
    const ggml_tensor * tkm_n = nullptr;
    float               val   = 0.0f;
};
static thread_local rdna3_deferred_fill_tkm_t rdna3_deferred_fill_tkm;

struct rdna3_active_sparse_fa_t {
    const ggml_cgraph * cg   = nullptr;
    const ggml_tensor * fa_n = nullptr;
};
static thread_local rdna3_active_sparse_fa_t rdna3_active_sparse_fa;

struct rdna3_deferred_v_fwht_t {
    const ggml_cgraph * cg    = nullptr;
    const ggml_tensor * sr_n  = nullptr;
    const ggml_tensor * v_raw = nullptr;
};
static thread_local rdna3_deferred_v_fwht_t rdna3_deferred_v_fwht;

static int rdna3_find_shgate_for_moe_red(const ggml_cgraph * cgraph, int i, const ggml_cuda_moe_weighted_reduction_match & match) {
    if (match.expert_scale != nullptr || !match.experts || !match.weights || !match.dst) {
        return -1;
    }
    const int64_t n_tokens = match.experts->ne[2] * match.experts->ne[3];
    if (match.experts->type != GGML_TYPE_F32 || match.weights->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(match.experts) || !ggml_is_contiguous(match.weights) ||
        (match.experts->ne[0] % 4) != 0 || match.experts->ne[1] < 2 || match.experts->ne[1] > 8 ||
        n_tokens < 1 || n_tokens > 8 ||
        (match.dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_node_get_use_count(cgraph, i + match.node_count - 1) != 1) {
        return -1;
    }
    const int start_j = i + match.node_count;
    const int max_j   = std::min(cgraph->n_nodes - 8, start_j + 16);
    for (int j = start_j; j <= max_j; ++j) {
        if (cgraph->nodes[j + 0]->op == GGML_OP_MUL_MAT &&
            cgraph->nodes[j + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[j + 1]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[j + 2]->op == GGML_OP_MUL &&
            cgraph->nodes[j + 3]->op == GGML_OP_ADD &&
            cgraph->nodes[j + 4]->op == GGML_OP_VIEW &&
            cgraph->nodes[j + 5]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[j + 5]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[j + 6]->op == GGML_OP_SCALE &&
            cgraph->nodes[j + 7]->op == GGML_OP_DSV4_HC_POST) {
            const ggml_tensor * add_n = cgraph->nodes[j + 3];
            if (add_n->src[0] == match.dst || add_n->src[1] == match.dst) {
                return j;
            }
        }
    }
    return -1;
}
#endif

static bool ggml_rdna3_upstream_gdn_fuse() {
#ifdef GGML_USE_HIP
    static const bool en = []() {
        const char * s = std::getenv("GGML_RDNA3_UPSTREAM_GDN_FUSE");
        return s && s[0] != '0';
    }();
    return en;
#else
    return true;
#endif
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && !ggml_rdna3_upstream_gdn_fuse()) {
#ifdef GGML_USE_HIP
        if (int n = ggml_cuda_try_fuse_gdn_conv_prep_silu_l2norm(cuda_ctx, cgraph, i)) {
            return n;
        }
#endif
    }
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (int n = ggml_cuda_try_fuse_dflash2_conv(cuda_ctx, cgraph, i)) {
            return n;
        }
#ifdef GGML_USE_HIP
        if (!ggml_rdna3_upstream_gdn_fuse()) {
            if (int n = ggml_cuda_try_fuse_gdn_conv_silu_l2norm(cuda_ctx, cgraph, i)) {
                return n;
            }
        }
#endif
    }
#ifdef GGML_USE_HIP
    if (cgraph->nodes[i]->op == GGML_OP_ADD && !ggml_rdna3_upstream_gdn_fuse()) {
        if (int n = ggml_cuda_try_fuse_gdn_decay_gates(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_norm_sigmoid_q8(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_rms_norm_mul_rope_fwht256(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_attn_fwht64_gate_q8(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (cgraph->n_nodes > i + 4 && rdna3_is_dflash2_lattice_name(cgraph->nodes[cgraph->n_nodes - 1]->name)) {
        if (int n = ggml_cuda_try_fuse_dflash2_selector_tail(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
#endif

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS && ggml_rdna3_upstream_gdn_fuse()) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT && ggml_rdna3_upstream_gdn_fuse()) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM && ggml_rdna3_upstream_gdn_fuse()) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
#ifdef GGML_USE_HIP
                static const bool en_moe_red_shgate = []() {
                    const char * s = std::getenv("GGML_RDNA3_FUSE_MOE_RED_SHGATE");
                    return !s || s[0] != '0';
                }();
                static const bool en_shexp_chk = []() {
                    const char * s = std::getenv("GGML_RDNA3_FUSE_SHARED_EXPERT");
                    return s && s[0] != '0';
                }();
                const int cc_mr = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                if (en_moe_red_shgate && en_shexp_chk && GGML_CUDA_CC_IS_RDNA3_0(cc_mr) &&
                    (reinterpret_cast<uintptr_t>(match.experts->data) & 15) == 0) {
                    const int j = rdna3_find_shgate_for_moe_red(cgraph, i, match);
                    if (j >= 0) {
                        const ggml_tensor * mm_n    = cgraph->nodes[j + 0];
                        const ggml_tensor * sig1_n  = cgraph->nodes[j + 1];
                        const ggml_tensor * mul_n   = cgraph->nodes[j + 2];
                        const ggml_tensor * add_n   = cgraph->nodes[j + 3];
                        const ggml_tensor * view_p  = cgraph->nodes[j + 4];
                        const ggml_tensor * sig2_n  = cgraph->nodes[j + 5];
                        const ggml_tensor * scale_p = cgraph->nodes[j + 6];
                        const ggml_tensor * hc_post = cgraph->nodes[j + 7];
                        const ggml_tensor * w       = mm_n->src[0];
                        const ggml_tensor * x       = mm_n->src[1];
                        const ggml_tensor * shexp   = (mul_n->src[0] == sig1_n) ? mul_n->src[1]
                                                    : (mul_n->src[1] == sig1_n) ? mul_n->src[0] : nullptr;
                        const ggml_tensor * resid   = hc_post->src[1];
                        float scale_out = 1.0f, bias_out = 0.0f;
                        memcpy(&scale_out, (const float *) scale_p->op_params + 0, sizeof(float));
                        memcpy(&bias_out,  (const float *) scale_p->op_params + 1, sizeof(float));
                        bool ok = w && x && shexp && resid && hc_post->src[3] == nullptr &&
                            sig1_n->src[0] == mm_n && sig2_n->src[0] == view_p && scale_p->src[0] == sig2_n &&
                            bias_out == 0.0f && hc_post->src[0] == add_n && hc_post->src[2] == scale_p &&
                            w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                            shexp->type == GGML_TYPE_F32 && resid->type == GGML_TYPE_F32 &&
                            view_p->type == GGML_TYPE_F32 && hc_post->type == GGML_TYPE_F32 &&
                            mm_n->ne[0] == 1 && mm_n->ne[1] == match.experts->ne[2] * match.experts->ne[3] &&
                            mm_n->ne[2] == 1 && mm_n->ne[3] == 1 && w->ne[0] == match.experts->ne[0] &&
                            w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) &&
                            shexp->ne[0] == w->ne[0] && shexp->ne[1] == mm_n->ne[1] && shexp->ne[2] == 1 && shexp->ne[3] == 1 &&
                            ggml_are_same_shape(shexp, match.dst) &&
                            resid->ne[0] == w->ne[0] && resid->ne[1] == 4 && resid->ne[2] == mm_n->ne[1] && resid->ne[3] == 1 &&
                            ggml_are_same_shape(resid, hc_post) && view_p->ne[0] == 4 && view_p->ne[1] == mm_n->ne[1] &&
                            x->nb[0] == sizeof(float) && shexp->nb[0] == sizeof(float) &&
                            resid->nb[0] == sizeof(float) && hc_post->nb[0] == sizeof(float) &&
                            (reinterpret_cast<uintptr_t>(w->data) & 15) == 0 &&
                            (reinterpret_cast<uintptr_t>(x->data) & 15) == 0 &&
                            (reinterpret_cast<uintptr_t>(shexp->data) & 15) == 0 &&
                            (reinterpret_cast<uintptr_t>(match.dst->data) & 15) == 0 &&
                            (reinterpret_cast<uintptr_t>(resid->data) & 15) == 0 &&
                            (reinterpret_cast<uintptr_t>(hc_post->data) & 15) == 0 &&
                            (x->nb[1] & 15) == 0 && (shexp->nb[1] & 15) == 0 && (match.dst->nb[1] & 15) == 0 &&
                            (resid->nb[1] & 15) == 0 && (resid->nb[2] & 15) == 0 &&
                            (hc_post->nb[1] & 15) == 0 && (hc_post->nb[2] & 15) == 0 &&
                            !ggml_cuda_tensors_overlap(hc_post, w) && !ggml_cuda_tensors_overlap(hc_post, x) &&
                            !ggml_cuda_tensors_overlap(hc_post, shexp) && !ggml_cuda_tensors_overlap(hc_post, match.dst) &&
                            !ggml_cuda_tensors_overlap(hc_post, view_p) &&
                            !ggml_cuda_tensors_overlap(hc_post, match.experts) &&
                            !ggml_cuda_tensors_overlap(hc_post, match.weights) &&
                            (!ggml_cuda_tensors_overlap(hc_post, resid) ||
                             (hc_post->data == resid->data && hc_post->nb[1] == resid->nb[1] && hc_post->nb[2] == resid->nb[2]));
                        // Check internal-only use of j..j+6
                        for (int k = 0; k < 8 && ok; ++k) {
                            const ggml_tensor * nd = cgraph->nodes[j + k];
                            if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { ok = false; break; }
                            if (k == 7) continue;
                            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) { ok = false; break; }
                            int sub_uses = 0;
                            for (int jj = k + 1; jj < 8; ++jj) {
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    if (cgraph->nodes[j + jj]->src[s] == nd) sub_uses++;
                                }
                            }
                            if (sub_uses != ggml_node_get_use_count(cgraph, j + k)) ok = false;
                        }
                        // Ensure no intermediate op between i+node_count and j overwrites experts or weights
                        for (int k = i + match.node_count; k < j && ok; ++k) {
                            if (ggml_cuda_tensors_overlap(cgraph->nodes[k], match.experts) ||
                                ggml_cuda_tensors_overlap(cgraph->nodes[k], match.weights)) {
                                ok = false;
                            }
                        }
                        // If 4D-3b follows, ensure mul_norm does not overlap experts or weights
                        if (ok && j + 9 < cgraph->n_nodes &&
                            cgraph->nodes[j + 8]->op == GGML_OP_RMS_NORM &&
                            cgraph->nodes[j + 9]->op == GGML_OP_MUL) {
                            if (ggml_cuda_tensors_overlap(cgraph->nodes[j + 9], match.experts) ||
                                ggml_cuda_tensors_overlap(cgraph->nodes[j + 9], match.weights)) {
                                ok = false;
                            }
                        }
                        if (ok) {
                            rdna3_deferred_moe_red = { cgraph, match.dst, match.experts, match.weights, (int) match.experts->ne[1] };
                            rdna3_fusion_hit("WS4c2_defer_moe_red_to_shgate");
                            return match.node_count - 1;
                        }
                    }
                }
#endif
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_USE_HIP
            if (cuda_ctx->rdna3_def_gdn_gates.cg == cgraph && cuda_ctx->rdna3_def_gdn_gates.node == node) {
                fused_state_cpy.fg = {
                    cuda_ctx->rdna3_def_gdn_gates.ba,
                    cuda_ctx->rdna3_def_gdn_gates.ssm_dt,
                    cuda_ctx->rdna3_def_gdn_gates.ssm_a,
                    cuda_ctx->rdna3_def_gdn_gates.ba_stride1,
                    cuda_ctx->rdna3_def_gdn_gates.alpha_off,
                    cuda_ctx->rdna3_def_gdn_gates.beta_off,
                };
                cuda_ctx->rdna3_def_gdn_gates.clear();
                rdna3_fusion_hit("WS20A_gdn_scan_fused_gates");
            }
#endif
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // WS-4c1: Fused MoE Router GEMV ([2048, 256] F32) + topk_moe<256> (-40 launches/step)
#ifdef GGML_USE_HIP
    static const int rdna3_router_max_b = []() {
        const char * s = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
        return (!s || std::atoi(s) > 0) ? 6 : 4;
    }();
    if (node->op == GGML_OP_MUL_MAT && i + 4 < cgraph->n_nodes &&
        node->type == GGML_TYPE_F32 && node->ne[0] == 256 && node->ne[1] >= 1 && node->ne[1] <= rdna3_router_max_b &&
        node->ne[2] == 1 && node->ne[3] == 1 &&
        node->src[0] && node->src[1] &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
        node->src[0]->ne[0] == 2048 && node->src[0]->ne[1] == 256 &&
        (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i) == 1 &&
        (cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX || cgraph->nodes[i + 1]->op == GGML_OP_UNARY) &&
        cgraph->nodes[i + 1]->src[0] == node) {
        static const bool fuse_router_topk = []() {
            const char * s = std::getenv("GGML_RDNA3_FUSE_MOE_ROUTER_TOPK");
            return !s || s[0] != '0';
        }();
        if (fuse_router_topk) {
            ggml_cuda_topk_moe_args args;
            if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) &&
                !args.delayed_softmax && !args.prob_bias && args.n_groups == 0) {
                std::vector<ggml_op> ops;
                ops.reserve(13);
                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                int out_nodes[2];
                out_nodes[0] = (i + 1) + (int) ops.size() - 2;
                ggml_tensor * ids = cgraph->nodes[out_nodes[0]];
                const ggml_tensor * denom = nullptr;
                const ggml_tensor * scale = nullptr;
                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[(i + 1) + (int) ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[(i + 1) + (int) ops.size() - 1];
                }
                out_nodes[1] = (i + 1) + (int) ops.size() - 1;
                ggml_tensor * weights = cgraph->nodes[out_nodes[1]];
                const ggml_tensor * router_w = node->src[0];
                const ggml_tensor * router_x = node->src[1];
                const ggml_tensor * gating   = cgraph->nodes[i + 1];
                if (ggml_can_fuse_subgraph(cgraph, i + 1, ops.size(), ops.data(), out_nodes, 2) &&
                    ggml_cuda_should_use_topk_moe(gating, node, weights, ids) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i + 1, ops.size(), out_nodes, 2, /*may_alias=*/gating->src[0]) &&
                    !ggml_cuda_tensors_overlap(node, router_w)    && !ggml_cuda_tensors_overlap(node, router_x) &&
                    !ggml_cuda_tensors_overlap(weights, router_w) && !ggml_cuda_tensors_overlap(weights, router_x) &&
                    !ggml_cuda_tensors_overlap(ids, router_w)     && !ggml_cuda_tensors_overlap(ids, router_x)) {
                    if (ggml_cuda_op_rdna3_moe_router_topk(*cuda_ctx, router_w, router_x, node, weights, ids, denom, scale, args)) {
                        rdna3_fusion_hit("WS4c1_moe_router_topk_256");
                        return (int) ops.size();
                    }
                }
            }
        }
    }
#endif

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
#ifdef GGML_USE_HIP
                cuda_ctx->rdna3_cache.invalidate_range(glu->data, ggml_nbytes(glu));
#endif
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            bool rdna3_shexp_mmvq_glu = false;
#ifdef GGML_USE_HIP
            {
                static const bool en_shexp = []() {
                    const char * s = std::getenv("GGML_RDNA3_FUSE_SHARED_EXPERT");
                    return s && s[0] != '0';
                }();
                const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                if (en_shexp && GGML_CUDA_CC_IS_RDNA3_0(cc) && op == GGML_OP_MUL_MAT &&
                    up->ne[0] <= 1024 && up->ne[1] >= 2 && up->ne[1] <= MMVQ_MAX_BATCH_SIZE && up->ne[2] == 1 && up->ne[3] == 1 &&
                    (up->ne[0] % 32) == 0 && ggml_is_contiguous(src0) && ggml_is_contiguous(glu) &&
                    !ggml_get_src_scale(up, 0) && !ggml_get_src_scale(gate, 0) &&
                    ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) &&
                    (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && glu->type == GGML_TYPE_F32) {
                    switch (src0->type) {
                        case GGML_TYPE_Q4_0: case GGML_TYPE_Q8_0: case GGML_TYPE_Q3_K:
                        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
                        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
                            rdna3_shexp_mmvq_glu = true;
                            break;
                        default:
                            break;
                    }
                }
            }
#endif
            if (ggml_cuda_should_fuse_mul_mat_vec_q(up) || rdna3_shexp_mmvq_glu) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);
#ifdef GGML_USE_HIP
                cuda_ctx->rdna3_cache.invalidate_range(glu->data, ggml_nbytes(glu));
#endif
                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // Phase 4D-1 & 4D-2: Fuse HC pre-MLP (down Q8_0 + scale + silu; up Q6_K + DSV4_HC_PRE_GATED)
#ifdef GGML_USE_HIP
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
        static const bool en_hc_pre_mlp = []() {
            const char * s = std::getenv("GGML_RDNA3_FUSE_HC_PRE_MLP");
            return s && s[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (en_hc_pre_mlp && GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            ggml_tensor * mm_n = cgraph->nodes[i];
            // 4D-1: MUL_MAT(Q8_0 [8192,260]) + SCALE + VIEW([256,nt]) + UNARY(SILU)
            if (i + 3 < cgraph->n_nodes &&
                mm_n->src[0]->type == GGML_TYPE_Q8_0 &&
                mm_n->ne[0] >= 256 && mm_n->ne[0] <= 512 &&
                mm_n->ne[1] >= 1 && mm_n->ne[1] <= 8 && mm_n->ne[2] == 1 && mm_n->ne[3] == 1 &&
                cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 3]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 3]) == GGML_UNARY_OP_SILU) {
                ggml_tensor * scale_n = cgraph->nodes[i + 1];
                ggml_tensor * view_n  = cgraph->nodes[i + 2];
                ggml_tensor * silu_n  = cgraph->nodes[i + 3];
                float scale_val = 1.0f, bias_val = 0.0f;
                memcpy(&scale_val, (const float *) scale_n->op_params + 0, sizeof(float));
                memcpy(&bias_val,  (const float *) scale_n->op_params + 1, sizeof(float));
                int out_nodes[2] = { i + 1, i + 3 };
                if (bias_val == 0.0f &&
                    scale_n->src[0] == mm_n && view_n->src[0] == scale_n && view_n->view_offs == 0 &&
                    view_n->ne[0] == 256 && view_n->ne[1] == mm_n->ne[1] &&
                    view_n->ne[2] == 1 && view_n->ne[3] == 1 &&
                    view_n->nb[0] == sizeof(float) && view_n->nb[1] == scale_n->nb[1] &&
                    silu_n->src[0] == view_n &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY }, { i + 1, i + 3 }) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out_nodes, 2) &&
                    !ggml_cuda_tensors_overlap(scale_n, mm_n->src[1]) &&
                    !ggml_cuda_tensors_overlap(silu_n, mm_n->src[1]) &&
                    !ggml_cuda_tensors_overlap(silu_n, scale_n)) {
                    if (ggml_cuda_op_rdna3_hc_down_scale_silu_q8_0(*cuda_ctx, mm_n->src[0], mm_n->src[1], scale_n, silu_n, scale_val)) {
                        rdna3_fusion_hit("4D1_hc_down_scale_silu_q8_0");
                        return 3;
                    }
                }
            }
            // 4D-2: MUL_MAT(Q6_K or Q8_0 [256,8192]) + RESHAPE(gate) [+ optional RESHAPE(xn)] + DSV4_HC_PRE_GATED
            if ((mm_n->src[0]->type == GGML_TYPE_Q6_K || mm_n->src[0]->type == GGML_TYPE_Q8_0) &&
                mm_n->src[0]->ne[0] == 256 && mm_n->ne[0] == 8192 &&
                mm_n->ne[1] >= 1 && mm_n->ne[1] <= 8 && mm_n->ne[2] == 1 && mm_n->ne[3] == 1) {
                int hc_idx = -1;
                if (i + 2 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_PRE) {
                    hc_idx = i + 2;
                } else if (i + 3 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_PRE) {
                    hc_idx = i + 3;
                }
                if (hc_idx > 0) {
                    ggml_tensor * hc_pre  = cgraph->nodes[hc_idx];
                    const ggml_tensor * xn_3d   = hc_pre->src[0];
                    const ggml_tensor * gate_3d = hc_pre->src[1];
                    const bool gated = ggml_get_op_params_i32(hc_pre, 1) != 0;
                    const float hc_scale = ggml_get_op_params_f32(hc_pre, 0);
                    if (gated && xn_3d && gate_3d && gate_3d->op == GGML_OP_RESHAPE && gate_3d->src[0] == mm_n &&
                        ggml_node_get_use_count(cgraph, i) == 1 && (mm_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        bool sub_ok = true;
                        for (int k = i + 1; k < hc_idx; ++k) {
                            const ggml_tensor * nd = cgraph->nodes[k];
                            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, k) != 1 ||
                                (nd != gate_3d && nd != xn_3d)) {
                                sub_ok = false;
                                break;
                            }
                        }
                        if (sub_ok &&
                            !ggml_cuda_tensors_overlap(hc_pre, mm_n->src[0]) &&
                            !ggml_cuda_tensors_overlap(hc_pre, mm_n->src[1]) &&
                            !ggml_cuda_tensors_overlap(hc_pre, xn_3d)) {
                            int mmq_mode = 0;
                            if (mm_n->ne[1] >= 2 && mm_n->ne[1] <= MMQ_FEW_WMMA_NCOLS) {
                                static const int wide_b6 = []() {
                                    const char * s = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
                                    return s ? std::atoi(s) : 1;
                                }();
                                static const bool q8_few = []() {
                                    const char * s = std::getenv("GGML_RDNA3_MMQ_FEW_Q8_0");
                                    return s && s[0] != '0';
                                }();
                                for (int j = hc_idx + 1; j < cgraph->n_nodes && j <= hc_idx + 4; ++j) {
                                    const ggml_tensor * nd = cgraph->nodes[j];
                                    if (nd == hc_pre) {
                                        break;
                                    }
                                    if (nd->op == GGML_OP_MUL_MAT && nd->src[1] == hc_pre && nd->src[0]) {
                                        const ggml_type wt = nd->src[0]->type;
                                        const int64_t cols = mm_n->ne[1];
                                        if (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K) {
                                            mmq_mode = 1;
                                            break;
                                        } else if ((wt == GGML_TYPE_IQ4_NL && cols >= 5) ||
                                                   (wt == GGML_TYPE_Q6_K && cols >= (wide_b6 > 0 ? 7 : 5)) ||
                                                   (wt == GGML_TYPE_Q8_0 && cols >= (q8_few ? 2 : 7))) {
                                            mmq_mode = 2;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (mm_n->src[0]->type == GGML_TYPE_Q6_K) {
                                if (ggml_cuda_op_rdna3_hc_up_pre_q6_K(*cuda_ctx, mm_n->src[0], mm_n->src[1], xn_3d, hc_pre, hc_scale, mmq_mode)) {
                                    rdna3_fusion_hit("4D2_hc_up_pre_q6_K");
                                    return hc_idx - i;
                                }
                            } else {
                                if (ggml_cuda_op_rdna3_hc_up_pre_q8_0(*cuda_ctx, mm_n->src[0], mm_n->src[1], xn_3d, hc_pre, hc_scale, mmq_mode)) {
                                    rdna3_fusion_hit("4D2_hc_up_pre_q8_0");
                                    return hc_idx - i;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    // Fuse MUL_MAT_VEC_Q + SCALE (disabled by default: fused MMVQ increases RDNA3 VGPR pressure and regresses decode)
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_SCALE) {
        static const bool fuse_mmvq_scale = []() {
            const char * env = std::getenv("GGML_RDNA3_FUSE_MMVQ_SCALE");
            return env && env[0] == '1';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (fuse_mmvq_scale && GGML_CUDA_CC_IS_RDNA3_0(cc) &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE }, { i + 1 })) {
            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = cgraph->nodes[i + 1];
            float scale_val = 1.0f, bias_val = 0.0f;
            memcpy(&scale_val, (const float *) scale_node->op_params + 0, sizeof(float));
            memcpy(&bias_val,  (const float *) scale_node->op_params + 1, sizeof(float));
            int out_nodes[] = { i + 1 };
            if (scale_node->src[0] == mm_node && bias_val == 0.0f && scale_val != 1.0f &&
                    mm_node->ne[1] >= 1 && mm_node->ne[1] <= 8 &&
                    ggml_cuda_should_use_mmvq(mm_node->src[0]->type, cc, mm_node->src[1]->ne[1]) &&
                    (mm_node->src[1]->type == GGML_TYPE_F32 || mm_node->src[1]->type == GGML_TYPE_BF16) &&
                    mm_node->type == GGML_TYPE_F32 &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.dst_scale = scale_val;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm_node->src[0], mm_node->src[1], nullptr, scale_node, &fusion_data);
                return 1;
            }
        }
    }

#ifdef GGML_USE_HIP
    // Phase 4E-1: Sparse Attention Prep Fusions (GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1)
    {
        static const bool en_qsa_prep = []() {
            const char * s = std::getenv("GGML_RDNA3_FUSE_SPARSE_ATTN_PREP");
            return s && s[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (en_qsa_prep && GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            // 4E-1a: FILL(0.0f) + CONCAT(k_raw, pzero, dim=0) + RESHAPE + [VIEW] + SET_ROWS -> 1 kernel (-20 launches/step)
            if (node->op == GGML_OP_FILL && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_CONCAT) {
                float fill_val = 1.0f;
                memcpy(&fill_val, node->op_params, sizeof(float));
                ggml_tensor * cat_n = cgraph->nodes[i + 1];
                const int32_t cat_dim = ggml_get_op_params_i32(cat_n, 0);
                if (fill_val == 0.0f && cat_dim == 0 && cat_n->src[1] == node && cat_n->src[0] &&
                    ggml_are_same_shape(cat_n->src[0], node) &&
                    ggml_node_get_use_count(cgraph, i) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, i + 1) == 1 && (cat_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    int sr_idx = -1;
                    const ggml_tensor * cur_src = cat_n;
                    for (int k = i + 2; k < cgraph->n_nodes && k <= i + 5; ++k) {
                        ggml_tensor * nd = cgraph->nodes[k];
                        if ((nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_VIEW) && nd->src[0] == cur_src &&
                            ggml_node_get_use_count(cgraph, k) == 1 && (nd->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                            cur_src = nd;
                            continue;
                        }
                        if (nd->op == GGML_OP_VIEW) {
                            continue;
                        }
                        if (nd->op == GGML_OP_SET_ROWS && nd->src[0] == cur_src) {
                            sr_idx = k;
                        }
                        break;
                    }
                    if (sr_idx > 0) {
                        ggml_tensor * sr_n = cgraph->nodes[sr_idx];
                        if (!ggml_cuda_tensors_overlap(sr_n, cat_n->src[0]) &&
                            !ggml_cuda_tensors_overlap(sr_n, sr_n->src[1])) {
                            if (ggml_cuda_op_rdna3_qsa_pack_zero_set_rows(*cuda_ctx, cat_n->src[0], sr_n->src[1], sr_n)) {
                                rdna3_fusion_hit("4E1a_qsa_pack_zero_set_rows");
                                return sr_idx - i;
                            }
                        }
                    }
                }
            }

            // WS-18C: GET_ROWS(k_storage[Q5_0/etc], pool_cells) + RESHAPE + FILL(const_w) + LIGHTNING_INDEXER
            // Eliminates 10x k_get_rows (gather_pooled Q5_0->F32 5.8x scratch copy) and uses <=96 VGPR NT-load kernel.
            if (node->op == GGML_OP_GET_ROWS && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 2]->op == GGML_OP_FILL &&
                cgraph->nodes[i + 3]->op == GGML_OP_LIGHTNING_INDEXER) {
                static const bool en_qsa_idx_indirect = []() {
                    const char * s = std::getenv("GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0");
                    return !s || s[0] != '0';
                }();
                if (en_qsa_idx_indirect) {
                    const ggml_tensor * gr_n   = node;
                    const ggml_tensor * rsh_n  = cgraph->nodes[i + 1];
                    const ggml_tensor * fill_n = cgraph->nodes[i + 2];
                    ggml_tensor       * li_n   = cgraph->nodes[i + 3];
                    const ggml_tensor * k_src  = gr_n->src[0];
                    const ggml_tensor * k_idxs = gr_n->src[1];
                    if (rsh_n->src[0] == gr_n &&
                        li_n->src[1] == rsh_n && li_n->src[2] == fill_n &&
                        k_src && k_idxs && li_n->src[0] && li_n->src[3] &&
                        li_n->src[0]->ne[0] == 128 && li_n->src[0]->ne[1] == 4 &&
                        li_n->src[0]->ne[2] >= 1 && li_n->src[0]->ne[2] <= 8 && li_n->src[0]->ne[3] == 1 &&
                        k_src->ne[0] == 128 && k_src->ne[2] == 1 && k_src->ne[3] == 1 &&
                        k_idxs->type == GGML_TYPE_I32 && k_idxs->ne[0] == rsh_n->ne[2] &&
                        k_idxs->ne[1] == 1 && k_idxs->ne[2] == 1 && k_idxs->ne[3] == 1 &&
                        ggml_is_contiguous(k_idxs) &&
                        ggml_node_get_use_count(cgraph, i) == 1 &&
                        ggml_node_get_use_count(cgraph, i + 1) == 1 &&
                        ggml_node_get_use_count(cgraph, i + 2) == 1 &&
                        (gr_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (rsh_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (fill_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        !ggml_cuda_tensors_overlap(li_n, k_src) &&
                        !ggml_cuda_tensors_overlap(li_n, k_idxs)) {
                        float fill_val = 0.0f;
                        memcpy(&fill_val, fill_n->op_params, sizeof(float));
                        if (ggml_cuda_lightning_indexer_const_w_indirect(*cuda_ctx, li_n, k_src, k_idxs, fill_val)) {
                            rdna3_fusion_hit("WS18C_qsa_indexer_indirect");
                            return 3;
                        }
                    }
                }
            }

            // 4E-1c: FILL(weights) + LIGHTNING_INDEXER -> 1 kernel (-10 launches/step)
            if (node->op == GGML_OP_FILL &&
                ggml_node_get_use_count(cgraph, i) == 1 &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                float fill_val = 0.0f;
                memcpy(&fill_val, node->op_params, sizeof(float));
                if (i + 1 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_LIGHTNING_INDEXER &&
                    cgraph->nodes[i + 1]->src[2] == node) {
                    if (ggml_cuda_lightning_indexer_const_w(*cuda_ctx, cgraph->nodes[i + 1], fill_val)) {
                        rdna3_fusion_hit("4E1c_lightning_indexer_const_w");
                        return 1;
                    }
                } else {
                    // WS-4b2: Defer FILL(keep) -> 4E2_indexer_topk_mask (-10 launches/step)
                    static const bool en_fill_tkm_defer = []() {
                        const char * s = std::getenv("GGML_RDNA3_QSA_FILL_TKM_DEFER");
                        return !s || s[0] != '0';
                    }();
                    static const bool en_idx_topk_chk = []() {
                        const char * s = std::getenv("GGML_RDNA3_FUSE_INDEXER_TOPK");
                        return s && s[0] != '0';
                    }();
                    if (en_fill_tkm_defer && en_idx_topk_chk) {
                        const int max_j = std::min(cgraph->n_nodes - 2, i + 24);
                        for (int j = i + 1; j <= max_j; ++j) {
                            if (cgraph->nodes[j]->op == GGML_OP_TOP_K) {
                                int j2 = j + 1;
                                while (j2 < cgraph->n_nodes && cgraph->nodes[j2]->op == GGML_OP_VIEW) {
                                    ++j2;
                                }
                                if (j2 < cgraph->n_nodes &&
                                    cgraph->nodes[j2]->op == GGML_OP_TOP_K_MASK &&
                                    cgraph->nodes[j2]->src[0] == node) {
                                    const ggml_tensor * tk_n  = cgraph->nodes[j];
                                    const ggml_tensor * tkm_n = cgraph->nodes[j2];
                                    const ggml_tensor * score = tkm_n->src[2];
                                    const ggml_tensor * blocks = tkm_n->src[3];
                                    if (tkm_n->src[1] == tk_n && score && tk_n->src[0] == score &&
                                        score->type == GGML_TYPE_F32 &&
                                        (tkm_n->type == GGML_TYPE_F16 || tkm_n->type == GGML_TYPE_F32) &&
                                        node->type == tkm_n->type &&
                                        tk_n->ne[0] > 0 && score->ne[0] > 0 &&
                                        (!blocks || blocks->ne[1] == score->ne[0]) &&
                                        ggml_node_get_use_count(cgraph, j) == 1 &&
                                        (tk_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        !ggml_cuda_tensors_overlap(tkm_n, tkm_n->src[0]) &&
                                        !ggml_cuda_tensors_overlap(tkm_n, score) &&
                                        (!blocks || !ggml_cuda_tensors_overlap(tkm_n, blocks)) &&
                                        (!tkm_n->src[4] || !ggml_cuda_tensors_overlap(tkm_n, tkm_n->src[4]))) {
                                        rdna3_deferred_fill_tkm = { cgraph, tkm_n, fill_val };
                                        rdna3_fusion_hit("WS4b2_defer_fill_tkm");
                                        return -1;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // WS-4b4: Defer Vcur FWHT-64 -> SET_ROWS(Q4_0) (-10 launches/step)
            if (node->op == GGML_OP_MUL_MAT && ggml_cuda_op_mul_mat_use_fwht(node) &&
                node->ne[0] == 64 && node->type == GGML_TYPE_F32 &&
                node->src[1] && node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[1]) &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i) == 1) {
                static const bool en_v_fwht_sr = []() {
                    const char * s = std::getenv("GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS");
                    return !s || s[0] != '0';
                }();
                if (en_v_fwht_sr) {
                    const ggml_tensor * v_raw = node->src[1];
                    const int max_j = std::min(cgraph->n_nodes - 1, i + 24);
                    for (int j = i + 1; j <= max_j; ++j) {
                        const ggml_tensor * sr_n = cgraph->nodes[j];
                        if (sr_n->op == GGML_OP_SET_ROWS && sr_n->type == GGML_TYPE_Q4_0 &&
                            sr_n->src[0] && sr_n->src[0]->op == GGML_OP_VIEW && sr_n->src[0]->view_offs == 0 &&
                            sr_n->src[1] && sr_n->src[1]->type == GGML_TYPE_I64 &&
                            sr_n->ne[2] == 1 && sr_n->ne[3] == 1 && (sr_n->ne[0] % 64) == 0 &&
                            sr_n->src[1]->ne[0] == sr_n->src[0]->ne[1] &&
                            sr_n->src[1]->ne[1] == 1 && sr_n->src[1]->ne[2] == 1 &&
                            (sr_n->nb[1] % sizeof(block_q4_0)) == 0 &&
                            (sr_n->src[1]->nb[0] % sizeof(int64_t)) == 0 &&
                            ggml_nelements(v_raw) == ggml_nelements(sr_n->src[0])) {
                            const ggml_tensor * v_view = sr_n->src[0];
                            const ggml_tensor * v_resh = (v_view->src[0] && v_view->src[0]->op == GGML_OP_RESHAPE) ? v_view->src[0] : nullptr;
                            const ggml_tensor * src_chain = v_resh ? v_resh->src[0] : v_view->src[0];
                            if (src_chain == node &&
                                (v_view->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                (!v_resh || (v_resh->flags & GGML_TENSOR_FLAG_OUTPUT) == 0)) {
                                bool safe = !ggml_cuda_tensors_overlap(sr_n, v_raw) &&
                                            !ggml_cuda_tensors_overlap(sr_n, sr_n->src[1]);
                                bool found_view = false;
                                bool found_resh = (v_resh == nullptr);
                                for (int k = i + 1; k < j && safe; ++k) {
                                    const ggml_tensor * kn = cgraph->nodes[k];
                                    if (kn == v_view) {
                                        found_view = true;
                                        if (ggml_node_get_use_count(cgraph, k) != 1) {
                                            safe = false;
                                        }
                                    } else if (v_resh && kn == v_resh) {
                                        found_resh = true;
                                        if (ggml_node_get_use_count(cgraph, k) != 1) {
                                            safe = false;
                                        }
                                    }
                                    if (!ggml_cuda_is_view_or_noop(kn) &&
                                        ggml_cuda_tensors_overlap(kn, v_raw)) {
                                        safe = false;
                                    }
                                }
                                if (safe && found_view && found_resh) {
                                    rdna3_deferred_v_fwht = { cgraph, sr_n, v_raw };
                                    rdna3_fusion_hit("WS4b4_defer_v_fwht64");
                                    return -1;
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if (node->op == GGML_OP_SET_ROWS &&
                rdna3_deferred_v_fwht.cg == cgraph && rdna3_deferred_v_fwht.sr_n == node) {
                const ggml_tensor * v_raw = rdna3_deferred_v_fwht.v_raw;
                rdna3_deferred_v_fwht.sr_n = nullptr;
                const int32_t n_blk64 = (int32_t) (node->ne[0] / 64);
                const int32_t n_tok   = (int32_t) node->src[0]->ne[1];
                const int64_t idx_s0  = node->src[1]->nb[0] / sizeof(int64_t);
                const int64_t kv_s1   = node->nb[1] / sizeof(block_q4_0);
                rdna3_fwht64_set_rows_q4_0<<<dim3((uint32_t) n_blk64, (uint32_t) n_tok), 32, 0, cuda_ctx->stream()>>>(
                    static_cast<const float *>(v_raw->data),
                    static_cast<const int64_t *>(node->src[1]->data),
                    static_cast<block_q4_0 *>(node->data),
                    n_blk64, idx_s0, kv_s1);
                rdna3_fusion_hit("WS4b4_v_fwht64_set_rows_q4_0");
                return -1;
            }

            // 4E-1b: [GET_ROWS + RESHAPE] + CONT(slice0) + (kpool-1)*[VIEW+ADD] + SCALE + RMS_NORM [+ MUL] + RESHAPE + ROPE + RESHAPE + [VIEW] + SET_ROWS
            auto match_4e1b_tail = [&](int cont_idx, const ggml_tensor * rows_3d,
                    float & scale_val, const ggml_tensor * & rms_n, const ggml_tensor * & mul_w,
                    const ggml_tensor * & rope_n, ggml_tensor * & sr_n, int & end_idx) -> bool {
                const int64_t kpool = rows_3d->ne[1];
                int k = cont_idx + 1;
                const ggml_tensor * acc = cgraph->nodes[cont_idx];
                bool ok = (ggml_node_get_use_count(cgraph, cont_idx) == 1) && ((acc->flags & GGML_TENSOR_FLAG_OUTPUT) == 0);
                for (int64_t m = 1; m < kpool && ok; ++m) {
                    if (k >= cgraph->n_nodes) { ok = false; break; }
                    const ggml_tensor * sv = nullptr;
                    if (cgraph->nodes[k]->op == GGML_OP_VIEW) {
                        sv = cgraph->nodes[k];
                        if (sv->src[0] != rows_3d || sv->view_offs != (size_t) m * rows_3d->nb[1] ||
                            ggml_node_get_use_count(cgraph, k) != 1 || (sv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                            ok = false; break;
                        }
                        ++k;
                    }
                    if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_ADD) { ok = false; break; }
                    ggml_tensor * add_n = cgraph->nodes[k];
                    const ggml_tensor * other = (add_n->src[0] == acc) ? add_n->src[1]
                                              : (add_n->src[1] == acc) ? add_n->src[0] : nullptr;
                    if (!other || (sv && other != sv) ||
                        other->op != GGML_OP_VIEW || other->src[0] != rows_3d ||
                        other->view_offs != (size_t) m * rows_3d->nb[1] ||
                        ggml_node_get_use_count(cgraph, k) != 1 || (add_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                        ok = false; break;
                    }
                    acc = add_n;
                    ++k;
                }
                scale_val = 1.0f;
                float bias_val = 0.0f;
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_SCALE &&
                    cgraph->nodes[k]->src[0] == acc &&
                    ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    memcpy(&scale_val, (const float *) cgraph->nodes[k]->op_params + 0, sizeof(float));
                    memcpy(&bias_val,  (const float *) cgraph->nodes[k]->op_params + 1, sizeof(float));
                    if (bias_val != 0.0f) ok = false;
                    acc = cgraph->nodes[k++];
                } else {
                    ok = false;
                }
                rms_n = nullptr;
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_RMS_NORM &&
                    cgraph->nodes[k]->src[0] == acc &&
                    ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    rms_n = cgraph->nodes[k];
                    acc = cgraph->nodes[k++];
                } else {
                    ok = false;
                }
                mul_w = nullptr;
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_MUL &&
                    (cgraph->nodes[k]->src[0] == acc || cgraph->nodes[k]->src[1] == acc) &&
                    ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    mul_w = (cgraph->nodes[k]->src[0] == acc) ? cgraph->nodes[k]->src[1] : cgraph->nodes[k]->src[0];
                    acc = cgraph->nodes[k++];
                }
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[k]->src[0] == acc &&
                    ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    acc = cgraph->nodes[k++];
                }
                rope_n = nullptr;
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ROPE &&
                    cgraph->nodes[k]->src[0] == acc &&
                    ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    rope_n = cgraph->nodes[k];
                    acc = cgraph->nodes[k++];
                } else {
                    ok = false;
                }
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[k]->src[0] == acc &&
                    ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    acc = cgraph->nodes[k++];
                }
                while (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_VIEW) {
                    ++k;
                }
                if (ok && k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_SET_ROWS &&
                    cgraph->nodes[k]->src[0] == acc) {
                    sr_n = cgraph->nodes[k];
                    end_idx = k;
                    return true;
                }
                return false;
            };

            static const bool en_qsa_gather = []() {
                const char * s = std::getenv("GGML_RDNA3_QSA_KPOOL_FUSE_GATHER");
                return !s || s[0] != '0';
            }();
            if (en_qsa_gather && node->op == GGML_OP_GET_ROWS && i + 3 < cgraph->n_nodes &&
                node->src[0] && node->src[1] && node->src[0]->ne[0] == 128 &&
                ggml_node_get_use_count(cgraph, i) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const ggml_tensor * rows_3d = cgraph->nodes[i + 1];
                const ggml_tensor * sv0     = cgraph->nodes[i + 2];
                const ggml_tensor * cont_n  = cgraph->nodes[i + 3];
                if (rows_3d->op == GGML_OP_RESHAPE && rows_3d->src[0] == node &&
                    rows_3d->type == GGML_TYPE_F32 && rows_3d->ne[0] == 128 &&
                    rows_3d->ne[1] >= 2 && rows_3d->ne[1] <= 16 && rows_3d->ne[3] == 1 &&
                    ggml_node_get_use_count(cgraph, i + 1) == (int) rows_3d->ne[1] &&
                    (rows_3d->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    sv0->op == GGML_OP_VIEW && sv0->src[0] == rows_3d && sv0->view_offs == 0 &&
                    ggml_node_get_use_count(cgraph, i + 2) == 1 && (sv0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    cont_n->op == GGML_OP_CONT && cont_n->src[0] == sv0 &&
                    cont_n->ne[0] == 128 && cont_n->ne[1] == rows_3d->ne[2] && cont_n->ne[2] == 1) {
                    float scale_val = 1.0f;
                    const ggml_tensor * rms_n = nullptr, * mul_w = nullptr, * rope_n = nullptr;
                    ggml_tensor * sr_n = nullptr;
                    int end_idx = -1;
                    if (match_4e1b_tail(i + 3, rows_3d, scale_val, rms_n, mul_w, rope_n, sr_n, end_idx) &&
                        rdna3_tensors_column_disjoint(sr_n, node->src[0]) &&
                        !ggml_cuda_tensors_overlap(sr_n, node->src[1]) &&
                        !ggml_cuda_tensors_overlap(sr_n, rope_n->src[1]) &&
                        !ggml_cuda_tensors_overlap(sr_n, sr_n->src[1])) {
                        if (ggml_cuda_op_rdna3_qsa_kpool_gather_mean_norm_rope_set_rows(
                                *cuda_ctx, node->src[0], node->src[1],
                                (int) rows_3d->ne[1], (int) rows_3d->ne[2],
                                scale_val, rms_n, mul_w, rope_n, sr_n)) {
                            rdna3_fusion_hit("4E1b_qsa_kpool_gather_mean_norm_rope_set_rows");
                            return end_idx - i;
                        }
                    }
                }
            }

            if (node->op == GGML_OP_CONT && node->src[0] && node->src[0]->op == GGML_OP_VIEW &&
                node->src[0]->view_offs == 0 && node->src[0]->src[0]) {
                const ggml_tensor * rows_3d = node->src[0]->src[0];
                if (rows_3d->type == GGML_TYPE_F32 && rows_3d->ne[0] == 128 &&
                    rows_3d->ne[1] >= 2 && rows_3d->ne[1] <= 16 && rows_3d->ne[3] == 1 &&
                    node->ne[0] == 128 && node->ne[1] == rows_3d->ne[2] && node->ne[2] == 1) {
                    float scale_val = 1.0f;
                    const ggml_tensor * rms_n = nullptr, * mul_w = nullptr, * rope_n = nullptr;
                    ggml_tensor * sr_n = nullptr;
                    int end_idx = -1;
                    if (match_4e1b_tail(i, rows_3d, scale_val, rms_n, mul_w, rope_n, sr_n, end_idx) &&
                        !ggml_cuda_tensors_overlap(sr_n, rows_3d) &&
                        !ggml_cuda_tensors_overlap(sr_n, rope_n->src[1]) &&
                        !ggml_cuda_tensors_overlap(sr_n, sr_n->src[1])) {
                        if (ggml_cuda_op_rdna3_qsa_kpool_mean_norm_rope_set_rows(
                                *cuda_ctx, rows_3d, scale_val, rms_n, mul_w, rope_n, sr_n)) {
                            rdna3_fusion_hit("4E1b_qsa_kpool_mean_norm_rope_set_rows");
                            return end_idx - i;
                        }
                    }
                }
            }
        }
    }

    // WS-18A: Consume compact kv_rows produced by WS-18B in RDNA3 GQA=8 Q5_0/Q4_0 Sparse Flash Attention
    if (node->op == GGML_OP_FLASH_ATTN_EXT &&
        rdna3_active_sparse_fa.cg == cgraph && rdna3_active_sparse_fa.fa_n == node) {
        rdna3_active_sparse_fa.fa_n = nullptr;
        if (ggml_cuda_flash_attn_ext_rdna3_qsa_gqa8(*cuda_ctx, node)) {
            rdna3_fusion_hit("WS18A_qsa_sparse_fa_gqa8_q5_0_q4_0");
            return -1;
        }
    }

    // Phase 4E-2: Fused Indexer TOP_K + [VIEW*] + TOP_K_MASK (GGML_RDNA3_FUSE_INDEXER_TOPK=1, eliminates k_argsort + copyBufferRectAligned)
    if (node->op == GGML_OP_TOP_K) {
        int j2 = i + 1;
        while (j2 < cgraph->n_nodes && cgraph->nodes[j2]->op == GGML_OP_VIEW) {
            ++j2;
        }
        if (j2 < cgraph->n_nodes && cgraph->nodes[j2]->op == GGML_OP_TOP_K_MASK) {
            static const bool en_idx_topk = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_INDEXER_TOPK");
                return s && s[0] != '0';
            }();
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (en_idx_topk && GGML_CUDA_CC_IS_RDNA3_0(cc)) {
                ggml_tensor * tkm_n = cgraph->nodes[j2];
                if (tkm_n->src[1] == node && tkm_n->src[2] == node->src[0] &&
                    ggml_node_get_use_count(cgraph, i) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    !ggml_cuda_tensors_overlap(tkm_n, tkm_n->src[0]) &&
                    !ggml_cuda_tensors_overlap(tkm_n, tkm_n->src[2]) &&
                    (!tkm_n->src[3] || !ggml_cuda_tensors_overlap(tkm_n, tkm_n->src[3])) &&
                    (!tkm_n->src[4] || !ggml_cuda_tensors_overlap(tkm_n, tkm_n->src[4]))) {
                    const bool use_const_m = (rdna3_deferred_fill_tkm.cg == cgraph && rdna3_deferred_fill_tkm.tkm_n == tkm_n);
                    const float const_m_val = use_const_m ? rdna3_deferred_fill_tkm.val : 0.0f;
                    if (use_const_m) {
                        rdna3_deferred_fill_tkm.tkm_n = nullptr;
                    }

                    // WS-18B + WS-18A: If tkm_n is consumed solely by a long-context (>2048) QSA Q5_0/Q4_0 GQA=8
                    // FLASH_ATTN_EXT with constant 0.0f keep mask (no bias/softcap/sinks), emit compact kv_rows
                    // directly into rdna3_qsa_sparse and skip the 960 KB dense -INF mask fill completely.
                    static const bool en_sparse_topk = []() {
                        const char * s = std::getenv("GGML_RDNA3_SPARSE_TOPK_COMPACT");
                        return !s || s[0] != '0';
                    }();
                    static const bool en_sparse_fa = []() {
                        const char * s = std::getenv("GGML_RDNA3_SPARSE_FA_GQA8");
                        return !s || s[0] != '0';
                    }();
                    const bool disjoint_ok = (!tkm_n->src[3] && !tkm_n->src[4]) || ggml_get_op_params_i32(tkm_n, 0) == 1;
                    if (en_sparse_topk && en_sparse_fa && use_const_m && const_m_val == 0.0f &&
                        disjoint_ok &&
                        cuda_ctx->rdna3_qsa_sparse.base != nullptr &&
                        ggml_node_get_use_count(cgraph, j2) == 1 &&
                        (tkm_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        tkm_n->ne[1] >= 1 && tkm_n->ne[1] <= ggml_backend_cuda_context::rdna3_qsa_sparse_buf::MAX_B &&
                        tkm_n->ne[2] == 1 && tkm_n->ne[3] == 1) {
                        const ggml_tensor * matched_fa = nullptr;
                        const int max_k = std::min(cgraph->n_nodes - 1, j2 + 128);
                        for (int k = j2 + 1; k <= max_k; ++k) {
                            const ggml_tensor * kn = cgraph->nodes[k];
                            if (kn->op == GGML_OP_TOP_K_MASK) {
                                break;
                            }
                            if (kn->op == GGML_OP_FLASH_ATTN_EXT) {
                                const ggml_tensor * m = kn->src[3];
                                bool chain_ok = (m != nullptr);
                                while (chain_ok && m != tkm_n &&
                                       (m->op == GGML_OP_RESHAPE || m->op == GGML_OP_VIEW) && m->view_offs == 0) {
                                    if ((m->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                                        chain_ok = false;
                                        break;
                                    }
                                    int uses = 0;
                                    for (int u = j2 + 1; u < cgraph->n_nodes; ++u) {
                                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                            if (cgraph->nodes[u]->src[s] == m) {
                                                ++uses;
                                            }
                                        }
                                    }
                                    if (uses != 1) {
                                        chain_ok = false;
                                        break;
                                    }
                                    m = m->src[0];
                                }
                                if (chain_ok && m == tkm_n) {
                                    const ggml_tensor * Q = kn->src[0];
                                    const ggml_tensor * K = kn->src[1];
                                    const ggml_tensor * V = kn->src[2];
                                    float max_bias = 0.0f, logit_softcap = 0.0f;
                                    memcpy(&max_bias,      (const float *) kn->op_params + 1, sizeof(float));
                                    memcpy(&logit_softcap, (const float *) kn->op_params + 2, sizeof(float));
                                    if (Q && K && V && kn->type == GGML_TYPE_F32 &&
                                        Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_Q5_0 && V->type == GGML_TYPE_Q4_0 &&
                                        Q->ne[0] == 256 && K->ne[0] == 256 && V->ne[0] == 256 &&
                                        K->ne[1] > 2048 && K->ne[1] == tkm_n->ne[0] &&
                                        Q->ne[1] == tkm_n->ne[1] &&
                                        K->ne[2] > 0 && Q->ne[2] == K->ne[2] * 8 && V->ne[2] == K->ne[2] &&
                                        Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
                                        kn->src[4] == nullptr && kn->src[5] == nullptr &&
                                        max_bias == 0.0f && logit_softcap == 0.0f &&
                                        ggml_is_contiguous(kn) && Q->nb[0] == sizeof(float) &&
                                        (Q->nb[1] % 16) == 0 && (Q->nb[2] % 16) == 0) {
                                        matched_fa = kn;
                                    }
                                }
                                break;
                            }
                        }
                        if (matched_fa != nullptr) {
                            if (ggml_cuda_op_rdna3_indexer_topk_compact(*cuda_ctx, node, tkm_n)) {
                                rdna3_active_sparse_fa = { cgraph, matched_fa };
                                rdna3_fusion_hit("WS18B_qsa_topk_compact");
                                return j2 - i;
                            }
                        }
                    }

                    if (ggml_cuda_op_rdna3_indexer_topk_mask(*cuda_ctx, node, tkm_n, use_const_m, const_m_val)) {
                        rdna3_fusion_hit(use_const_m ? "WS4b2_indexer_topk_mask_const_keep" : "4E2_indexer_topk_mask");
                        return j2 - i;
                    }
                }
            }
        }
    }
#endif

    // Fuse FILL + REPEAT (e.g. Qwen4 QSA Indexer mask_all / zeros broadcast) into single vectorized fill
    if (cgraph->nodes[i]->op == GGML_OP_FILL && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_REPEAT) {
        static const bool fuse_fill_repeat = []() {
            const char * env = std::getenv("GGML_RDNA3_FUSE_FILL_REPEAT");
            return !env || env[0] != '0';
        }();
        if (fuse_fill_repeat &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_FILL, GGML_OP_REPEAT }, { i + 1 })) {
            const ggml_tensor * fill_node = cgraph->nodes[i];
            ggml_tensor *       rep_node  = cgraph->nodes[i + 1];
            if (rep_node->src[0] == fill_node &&
                fill_node->type == rep_node->type &&
                (rep_node->type == GGML_TYPE_F32 || rep_node->type == GGML_TYPE_F16) &&
                ggml_is_contiguous(rep_node)) {
                int out_nodes[] = { i + 1 };
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
                    float val = 0.0f;
                    memcpy(&val, fill_node->op_params, sizeof(float));
                    ggml_cuda_op_fill_value(*cuda_ctx, rep_node, val);
                    return 1;
                }
            }
        }
    }

#ifdef GGML_USE_HIP
    // Phase 4C-2b: Fuse MUL_MAT(shgate) + SIGMOID + MUL + ADD + VIEW + SIGMOID + SCALE + DSV4_HC_POST -> 1 kernel
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 7 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
        cgraph->nodes[i + 4]->op == GGML_OP_VIEW &&
        cgraph->nodes[i + 5]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 5]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 6]->op == GGML_OP_SCALE && cgraph->nodes[i + 7]->op == GGML_OP_DSV4_HC_POST) {
        static const bool en_shexp = []() {
            const char * s = std::getenv("GGML_RDNA3_FUSE_SHARED_EXPERT");
            return s && s[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (en_shexp && GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            // Check internal-only use of nodes i..i+6 (allowing read-only VIEW at i+4 to reference external SCALE)
            bool sub_ok = true;
            for (int k = 0; k < 8 && sub_ok; ++k) {
                const ggml_tensor * nd = cgraph->nodes[i + k];
                if ((nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    sub_ok = false;
                    break;
                }
                if (k == 7) {
                    continue;
                }
                if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    sub_ok = false;
                    break;
                }
                int sub_uses = 0;
                for (int j = k + 1; j < 8; ++j) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (cgraph->nodes[i + j]->src[s] == nd) {
                            sub_uses++;
                        }
                    }
                }
                if (sub_uses != ggml_node_get_use_count(cgraph, i + k)) {
                    sub_ok = false;
                }
            }
            if (sub_ok) {
                const ggml_tensor * mm_node   = cgraph->nodes[i + 0];
                const ggml_tensor * sig1_node = cgraph->nodes[i + 1];
                const ggml_tensor * mul_node  = cgraph->nodes[i + 2];
                const ggml_tensor * add_node  = cgraph->nodes[i + 3];
                const ggml_tensor * view_p    = cgraph->nodes[i + 4];
                const ggml_tensor * sig2_node = cgraph->nodes[i + 5];
                const ggml_tensor * scale_p   = cgraph->nodes[i + 6];
                ggml_tensor       * hc_post   = cgraph->nodes[i + 7];

                const ggml_tensor * w     = mm_node->src[0];
                const ggml_tensor * x     = mm_node->src[1];
                const ggml_tensor * shexp = (mul_node->src[0] == sig1_node) ? mul_node->src[1]
                                          : (mul_node->src[1] == sig1_node) ? mul_node->src[0] : nullptr;
                const ggml_tensor * moe   = (add_node->src[0] == mul_node)  ? add_node->src[1]
                                          : (add_node->src[1] == mul_node)  ? add_node->src[0] : nullptr;
                const ggml_tensor * resid = hc_post->src[1];
                const ggml_tensor * comb  = hc_post->src[3];
                float scale_out = 1.0f, bias_out = 0.0f;
                memcpy(&scale_out, (const float *) scale_p->op_params + 0, sizeof(float));
                memcpy(&bias_out,  (const float *) scale_p->op_params + 1, sizeof(float));

                if (sig1_node->src[0] == mm_node && shexp && moe && resid && comb == nullptr &&
                    sig2_node->src[0] == view_p && scale_p->src[0] == sig2_node && bias_out == 0.0f &&
                    hc_post->src[0] == add_node && hc_post->src[2] == scale_p &&
                    w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                    shexp->type == GGML_TYPE_F32 && moe->type == GGML_TYPE_F32 &&
                    resid->type == GGML_TYPE_F32 && view_p->type == GGML_TYPE_F32 && hc_post->type == GGML_TYPE_F32 &&
                    mm_node->ne[0] == 1 && mm_node->ne[1] >= 1 && mm_node->ne[1] <= 8 &&
                    mm_node->ne[2] == 1 && mm_node->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                    shexp->ne[0] == w->ne[0] && shexp->ne[1] == mm_node->ne[1] && shexp->ne[2] == 1 && shexp->ne[3] == 1 &&
                    ggml_are_same_shape(shexp, moe) &&
                    resid->ne[0] == w->ne[0] && resid->ne[1] == 4 && resid->ne[2] == mm_node->ne[1] && resid->ne[3] == 1 &&
                    ggml_are_same_shape(resid, hc_post) &&
                    view_p->ne[0] == 4 && view_p->ne[1] == mm_node->ne[1] &&
                    (w->ne[0] % 4) == 0 && ggml_is_contiguous(w) &&
                    x->nb[0] == sizeof(float) && shexp->nb[0] == sizeof(float) && moe->nb[0] == sizeof(float) &&
                    resid->nb[0] == sizeof(float) && hc_post->nb[0] == sizeof(float) &&
                    (reinterpret_cast<uintptr_t>(w->data)       & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(x->data)       & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(shexp->data)   & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(moe->data)     & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(resid->data)   & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(hc_post->data) & 15) == 0 &&
                    (x->nb[1] & 15) == 0 && (shexp->nb[1] & 15) == 0 && (moe->nb[1] & 15) == 0 &&
                    (resid->nb[1] & 15) == 0 && (resid->nb[2] & 15) == 0 &&
                    (hc_post->nb[1] & 15) == 0 && (hc_post->nb[2] & 15) == 0) {
                    const bool resid_safe = !ggml_cuda_tensors_overlap(hc_post, resid) ||
                        (hc_post->data == resid->data && hc_post->nb[1] == resid->nb[1] && hc_post->nb[2] == resid->nb[2]);
                    if (!ggml_cuda_tensors_overlap(hc_post, w) &&
                        !ggml_cuda_tensors_overlap(hc_post, x) &&
                        !ggml_cuda_tensors_overlap(hc_post, shexp) &&
                        !ggml_cuda_tensors_overlap(hc_post, moe) &&
                        !ggml_cuda_tensors_overlap(hc_post, view_p) &&
                        resid_safe) {
                        const bool has_deferred_moe = (rdna3_deferred_moe_red.cg == cgraph && rdna3_deferred_moe_red.moe_dst == moe);
                        const float4 * def_experts = has_deferred_moe ? static_cast<const float4 *>(rdna3_deferred_moe_red.experts->data) : nullptr;
                        const float  * def_weights = has_deferred_moe ? static_cast<const float  *>(rdna3_deferred_moe_red.weights->data) : nullptr;
                        const int      def_nexp    = has_deferred_moe ? rdna3_deferred_moe_red.n_expert_used : 0;
                        // Phase 4D-3b: Extend 4C-2b to absorb immediately following RMS_NORM + MUL(w_norm) + Q8_1 cache (35x/step)
                        static const bool en_hc_pre_mlp = []() {
                            const char * s = std::getenv("GGML_RDNA3_FUSE_HC_PRE_MLP");
                            return s && s[0] != '0';
                        }();
                        if (en_hc_pre_mlp && i + 9 < cgraph->n_nodes &&
                            cgraph->nodes[i + 8]->op == GGML_OP_RMS_NORM &&
                            cgraph->nodes[i + 9]->op == GGML_OP_MUL &&
                            w->ne[0] == 2048) {
                            ggml_tensor * rms_n = cgraph->nodes[i + 8];
                            ggml_tensor * mul_n = cgraph->nodes[i + 9];
                            const ggml_tensor * w_norm = (mul_n->src[0] == rms_n) ? mul_n->src[1]
                                                       : (mul_n->src[1] == rms_n) ? mul_n->src[0] : nullptr;
                            if (rms_n->src[0] == hc_post && w_norm &&
                                (rms_n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                (mul_n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                (rms_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                ggml_node_get_use_count(cgraph, i + 8) == 1 &&
                                w_norm->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(w_norm) && ggml_is_contiguous(mul_n) &&
                                w_norm->ne[0] == 2048 && (w_norm->ne[1] == 4 || w_norm->ne[1] == 1) &&
                                w_norm->ne[2] == 1 && w_norm->ne[3] == 1 &&
                                ggml_are_same_shape(hc_post, mul_n) &&
                                (reinterpret_cast<uintptr_t>(w_norm->data) & 15) == 0 &&
                                (reinterpret_cast<uintptr_t>(mul_n->data)  & 15) == 0 &&
                                !ggml_cuda_tensors_overlap(mul_n, hc_post) &&
                                !ggml_cuda_tensors_overlap(mul_n, w) &&
                                !ggml_cuda_tensors_overlap(mul_n, x) &&
                                !ggml_cuda_tensors_overlap(mul_n, shexp) &&
                                !ggml_cuda_tensors_overlap(mul_n, moe) &&
                                !ggml_cuda_tensors_overlap(mul_n, resid) &&
                                !ggml_cuda_tensors_overlap(mul_n, view_p) &&
                                !ggml_cuda_tensors_overlap(mul_n, w_norm)) {
                                const float eps = ggml_get_op_params_f32(rms_n, 0);
                                block_q8_1 * q8_ptr = nullptr;
                                if (cuda_ctx->rdna3_cache.enabled) {
                                    cuda_ctx->rdna3_cache.invalidate_range(hc_post->data, ggml_nbytes(hc_post));
                                    cuda_ctx->rdna3_cache.invalidate_range(mul_n->data, ggml_nbytes(mul_n));
                                    const size_t q8_bytes = size_t(mm_node->ne[1]) * 256 * sizeof(block_q8_1);
                                    q8_ptr = reinterpret_cast<block_q8_1 *>(cuda_ctx->rdna3_cache.allocate(
                                        mul_n->data, ggml_nbytes(mul_n), 8192, mm_node->ne[1],
                                        size_t(8192) * sizeof(float), uint8_t(0), q8_bytes));
                                }
                                if (has_deferred_moe) {
                                    rdna3_deferred_moe_red.moe_dst = nullptr;
                                    rdna3_shgate_hc_post_rms_norm_mul_q8_2048<true><<<dim3(4, int(mm_node->ne[1])), 512, 0, cuda_ctx->stream()>>>(
                                        static_cast<const float *>(w->data),
                                        static_cast<const float *>(x->data),
                                        static_cast<const float *>(shexp->data),
                                        static_cast<const float *>(moe->data),
                                        static_cast<const float4 *>(resid->data),
                                        static_cast<const float *>(view_p->data),
                                        static_cast<const float4 *>(w_norm->data),
                                        static_cast<float4 *>(hc_post->data),
                                        static_cast<float4 *>(mul_n->data),
                                        q8_ptr,
                                        x->nb[1] / sizeof(float),
                                        shexp->nb[1] / sizeof(float),
                                        moe->nb[1] / sizeof(float),
                                        resid->nb[1] / sizeof(float4),
                                        resid->nb[2] / sizeof(float4),
                                        view_p->nb[0] / sizeof(float),
                                        view_p->nb[1] / sizeof(float),
                                        hc_post->nb[1] / sizeof(float4),
                                        hc_post->nb[2] / sizeof(float4),
                                        int(w_norm->ne[1]),
                                        scale_out,
                                        eps,
                                        def_experts,
                                        def_weights,
                                        def_nexp);
                                    rdna3_fusion_hit("WS4c2_moe_red_shgate_hc_post_rms_norm_q8");
                                } else {
                                    rdna3_shgate_hc_post_rms_norm_mul_q8_2048<false><<<dim3(4, int(mm_node->ne[1])), 512, 0, cuda_ctx->stream()>>>(
                                        static_cast<const float *>(w->data),
                                        static_cast<const float *>(x->data),
                                        static_cast<const float *>(shexp->data),
                                        static_cast<const float *>(moe->data),
                                        static_cast<const float4 *>(resid->data),
                                        static_cast<const float *>(view_p->data),
                                        static_cast<const float4 *>(w_norm->data),
                                        static_cast<float4 *>(hc_post->data),
                                        static_cast<float4 *>(mul_n->data),
                                        q8_ptr,
                                        x->nb[1] / sizeof(float),
                                        shexp->nb[1] / sizeof(float),
                                        moe->nb[1] / sizeof(float),
                                        resid->nb[1] / sizeof(float4),
                                        resid->nb[2] / sizeof(float4),
                                        view_p->nb[0] / sizeof(float),
                                        view_p->nb[1] / sizeof(float),
                                        hc_post->nb[1] / sizeof(float4),
                                        hc_post->nb[2] / sizeof(float4),
                                        int(w_norm->ne[1]),
                                        scale_out,
                                        eps);
                                    rdna3_fusion_hit("4D3b_shgate_hc_post_rms_norm_q8");
                                }
                                return 9;
                            }
                        }
                        cuda_ctx->rdna3_cache.invalidate_range(hc_post->data, ggml_nbytes(hc_post));
                        if (has_deferred_moe) {
                            rdna3_deferred_moe_red.moe_dst = nullptr;
                            rdna3_shgate_dsv4_hc_post_f32<true><<<dim3(int(mm_node->ne[1])), 256, 0, cuda_ctx->stream()>>>(
                                static_cast<const float *>(w->data),
                                static_cast<const float *>(x->data),
                                static_cast<const float *>(shexp->data),
                                static_cast<const float *>(moe->data),
                                static_cast<const float *>(resid->data),
                                static_cast<const float *>(view_p->data),
                                static_cast<float *>(hc_post->data),
                                w->ne[0] / 4,
                                x->nb[1] / sizeof(float),
                                shexp->nb[1] / sizeof(float),
                                moe->nb[1] / sizeof(float),
                                resid->nb[1] / sizeof(float4),
                                resid->nb[2] / sizeof(float4),
                                view_p->nb[0] / sizeof(float),
                                view_p->nb[1] / sizeof(float),
                                hc_post->nb[1] / sizeof(float4),
                                hc_post->nb[2] / sizeof(float4),
                                scale_out,
                                def_experts,
                                def_weights,
                                def_nexp);
                            rdna3_fusion_hit("WS4c2_moe_red_shgate_hc_post");
                        } else {
                            rdna3_shgate_dsv4_hc_post_f32<false><<<dim3(int(mm_node->ne[1])), 256, 0, cuda_ctx->stream()>>>(
                                static_cast<const float *>(w->data),
                                static_cast<const float *>(x->data),
                                static_cast<const float *>(shexp->data),
                                static_cast<const float *>(moe->data),
                                static_cast<const float *>(resid->data),
                                static_cast<const float *>(view_p->data),
                                static_cast<float *>(hc_post->data),
                                w->ne[0] / 4,
                                x->nb[1] / sizeof(float),
                                shexp->nb[1] / sizeof(float),
                                moe->nb[1] / sizeof(float),
                                resid->nb[1] / sizeof(float4),
                                resid->nb[2] / sizeof(float4),
                                view_p->nb[0] / sizeof(float),
                                view_p->nb[1] / sizeof(float),
                                hc_post->nb[1] / sizeof(float4),
                                hc_post->nb[2] / sizeof(float4),
                                scale_out);
                        }
                        rdna3_fusion_hit("4C2b_shgate_dsv4_hc_post");
                        return 7;
                    }
                }
            }
        }
    }
#endif

    // Fuse MUL_MAT(F32, ne01==1, ne11<=8) + SIGMOID + MUL + ADD (Qwen4 shared-expert gate + scale + resid add)
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
        cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 3]->op == GGML_OP_ADD) {
        static const bool fuse_shgate_full = []() {
            const char * env = std::getenv("GGML_RDNA3_FUSE_SHGATE_FULL");
            return !env || env[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (fuse_shgate_full && GGML_CUDA_CC_IS_RDNA3_0(cc) &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
            const ggml_tensor * mm_node  = cgraph->nodes[i];
            const ggml_tensor * sig_node = cgraph->nodes[i + 1];
            const ggml_tensor * mul_node = cgraph->nodes[i + 2];
            ggml_tensor *       add_node = cgraph->nodes[i + 3];
            const ggml_tensor * w        = mm_node->src[0];
            const ggml_tensor * x        = mm_node->src[1];
            const ggml_tensor * shexp    = (mul_node->src[0] == sig_node) ? mul_node->src[1]
                                         : (mul_node->src[1] == sig_node) ? mul_node->src[0] : nullptr;
            const ggml_tensor * moe      = (add_node->src[0] == mul_node) ? add_node->src[1]
                                         : (add_node->src[1] == mul_node) ? add_node->src[0] : nullptr;
            if (sig_node->src[0] == mm_node && shexp && moe &&
                w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                shexp->type == GGML_TYPE_F32 && moe->type == GGML_TYPE_F32 && add_node->type == GGML_TYPE_F32 &&
                mm_node->ne[0] == 1 && mm_node->ne[1] >= 1 && mm_node->ne[1] <= 8 &&
                mm_node->ne[2] == 1 && mm_node->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                shexp->ne[0] == w->ne[0] && shexp->ne[1] == mm_node->ne[1] && shexp->ne[2] == 1 && shexp->ne[3] == 1 &&
                ggml_are_same_shape(shexp, moe) && ggml_are_same_shape(shexp, add_node) &&
                (w->ne[0] % 4) == 0 && ggml_is_contiguous(w) &&
                x->nb[0] == sizeof(float) && shexp->nb[0] == sizeof(float) && moe->nb[0] == sizeof(float) &&
                add_node->nb[0] == sizeof(float) &&
                (reinterpret_cast<uintptr_t>(w->data) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(x->data) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(shexp->data) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(moe->data) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(add_node->data) & 15) == 0 &&
                (x->nb[1] & 15) == 0 && (shexp->nb[1] & 15) == 0 &&
                (moe->nb[1] & 15) == 0 && (add_node->nb[1] & 15) == 0) {
                // Safe when dst either does not overlap src or aliases the exact same [H, B] layout
                // (Pass 1 reads x before __syncthreads(); Pass 2 reads shexp/moe elementwise per thread).
                auto safe_alias = [&](const ggml_tensor * src) {
                    return !ggml_cuda_tensors_overlap(add_node, src) ||
                           (add_node->data == src->data && add_node->nb[1] == src->nb[1]);
                };
                if (!ggml_cuda_tensors_overlap(add_node, w) &&
                    safe_alias(x) && safe_alias(shexp) && safe_alias(moe)) {
                    ggml_cuda_op_shgate_sigmoid_mul_add_f32(*cuda_ctx, mm_node, shexp, moe, add_node);
                    return 3;
                }
            }
        }
    }

    // Fuse MUL_MAT(F32, ne01==1, ne11<=8) + SIGMOID (Qwen4 shared-expert gate)
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID) {
        static const bool fuse_shgate = []() {
            const char * env = std::getenv("GGML_RDNA3_FUSE_SHGATE");
            return !env || env[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (fuse_shgate && GGML_CUDA_CC_IS_RDNA3_0(cc) &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY }, { i + 1 })) {
            const ggml_tensor * mm_node  = cgraph->nodes[i];
            ggml_tensor *       sig_node = cgraph->nodes[i + 1];
            const ggml_tensor * w        = mm_node->src[0];
            const ggml_tensor * x        = mm_node->src[1];
            int out_nodes[] = { i + 1 };
            if (sig_node->src[0] == mm_node &&
                    w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && sig_node->type == GGML_TYPE_F32 &&
                    mm_node->ne[0] == 1 && mm_node->ne[1] >= 1 && mm_node->ne[1] <= 8 &&
                    mm_node->ne[2] == 1 && mm_node->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                    (w->ne[0] % 4) == 0 && ggml_is_contiguous(w) &&
                    x->nb[0] == sizeof(float) && ggml_is_contiguous(sig_node) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
                ggml_cuda_op_shgate_sigmoid_f32(*cuda_ctx, mm_node, sig_node);
                return 1;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_sigmoid_mul_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

#ifdef GGML_USE_HIP
    // Phase 4D-3a: Fuse [SCALE +] SIGMOID + SCALE + DSV4_HC_POST + RMS_NORM + MUL(w_norm) + Q8_1 cache (40x/step Attn->FFN)
    if ((node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
         i + 4 < cgraph->n_nodes &&
         cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
         cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST &&
         cgraph->nodes[i + 3]->op == GGML_OP_RMS_NORM &&
         cgraph->nodes[i + 4]->op == GGML_OP_MUL) ||
        (node->op == GGML_OP_SCALE &&
         i + 5 < cgraph->n_nodes &&
         cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
         cgraph->nodes[i + 2]->op == GGML_OP_SCALE &&
         cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_POST &&
         cgraph->nodes[i + 4]->op == GGML_OP_RMS_NORM &&
         cgraph->nodes[i + 5]->op == GGML_OP_MUL)) {
        static const bool en_hc_pre_mlp = []() {
            const char * s = std::getenv("GGML_RDNA3_FUSE_HC_PRE_MLP");
            return s && s[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (en_hc_pre_mlp && GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            const int off = (node->op == GGML_OP_SCALE) ? 1 : 0;
            const ggml_tensor * scale_in  = off ? cgraph->nodes[i + 0] : nullptr;
            const ggml_tensor * sig_n     = cgraph->nodes[i + off + 0];
            const ggml_tensor * scale_out = cgraph->nodes[i + off + 1];
            ggml_tensor       * hc_post   = cgraph->nodes[i + off + 2];
            const ggml_tensor * rms_n     = cgraph->nodes[i + off + 3];
            ggml_tensor       * mul_n     = cgraph->nodes[i + off + 4];
            const ggml_tensor * post      = scale_in ? scale_in->src[0] : sig_n->src[0];
            const ggml_tensor * x_t       = hc_post->src[0];
            const ggml_tensor * resid     = hc_post->src[1];
            const ggml_tensor * comb      = hc_post->src[3];
            const ggml_tensor * w_norm    = (mul_n->src[0] == rms_n) ? mul_n->src[1]
                                          : (mul_n->src[1] == rms_n) ? mul_n->src[0] : nullptr;
            const float g_in  = scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f;
            const float b_in  = scale_in ? ggml_get_op_params_f32(scale_in, 1) : 0.0f;
            const float g_out = ggml_get_op_params_f32(scale_out, 0);
            const float b_out = ggml_get_op_params_f32(scale_out, 1);
            const float eps   = ggml_get_op_params_f32(rms_n, 0);
            bool ok = post && x_t && resid && comb == nullptr && w_norm &&
                b_in == 0.0f && b_out == 0.0f &&
                (!scale_in || sig_n->src[0] == scale_in) &&
                scale_out->src[0] == sig_n &&
                hc_post->src[2] == scale_out &&
                rms_n->src[0] == hc_post &&
                (!scale_in || (ggml_node_get_use_count(cgraph, i) == 1 && (scale_in->flags & GGML_TENSOR_FLAG_OUTPUT) == 0)) &&
                ggml_node_get_use_count(cgraph, i + off + 0) == 1 && (sig_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_node_get_use_count(cgraph, i + off + 1) == 1 && (scale_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_node_get_use_count(cgraph, i + off + 3) == 1 && (rms_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                x_t->type == GGML_TYPE_F32 && resid->type == GGML_TYPE_F32 && post->type == GGML_TYPE_F32 &&
                w_norm->type == GGML_TYPE_F32 && hc_post->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 &&
                hc_post->ne[0] == 2048 && hc_post->ne[1] == 4 &&
                hc_post->ne[2] >= 1 && hc_post->ne[2] <= 8 && hc_post->ne[3] == 1 &&
                ggml_are_same_shape(resid, hc_post) && ggml_are_same_shape(hc_post, mul_n) &&
                x_t->ne[0] == 2048 && x_t->ne[1] == hc_post->ne[2] &&
                post->ne[0] == 4 && post->ne[1] == hc_post->ne[2] &&
                w_norm->ne[0] == 2048 && (w_norm->ne[1] == 4 || w_norm->ne[1] == 1) &&
                w_norm->ne[2] == 1 && w_norm->ne[3] == 1 &&
                ggml_is_contiguous(w_norm) && ggml_is_contiguous(mul_n) &&
                x_t->nb[0] == sizeof(float) && resid->nb[0] == sizeof(float) && hc_post->nb[0] == sizeof(float) &&
                (reinterpret_cast<uintptr_t>(x_t->data)     & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(resid->data)   & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(w_norm->data)  & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(hc_post->data) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(mul_n->data)   & 15) == 0 &&
                (x_t->nb[1] & 15) == 0 && (resid->nb[1] & 15) == 0 && (resid->nb[2] & 15) == 0 &&
                (hc_post->nb[1] & 15) == 0 && (hc_post->nb[2] & 15) == 0;
            if (ok) {
                const bool resid_safe = !ggml_cuda_tensors_overlap(hc_post, resid) ||
                    (hc_post->data == resid->data && hc_post->nb[1] == resid->nb[1] && hc_post->nb[2] == resid->nb[2]);
                if (resid_safe &&
                    !ggml_cuda_tensors_overlap(hc_post, x_t) &&
                    !ggml_cuda_tensors_overlap(hc_post, post) &&
                    !ggml_cuda_tensors_overlap(hc_post, w_norm) &&
                    !ggml_cuda_tensors_overlap(mul_n, hc_post) &&
                    !ggml_cuda_tensors_overlap(mul_n, x_t) &&
                    !ggml_cuda_tensors_overlap(mul_n, resid) &&
                    !ggml_cuda_tensors_overlap(mul_n, post) &&
                    !ggml_cuda_tensors_overlap(mul_n, w_norm)) {
                    block_q8_1 * q8_ptr = nullptr;
                    if (cuda_ctx->rdna3_cache.enabled) {
                        cuda_ctx->rdna3_cache.invalidate_range(hc_post->data, ggml_nbytes(hc_post));
                        cuda_ctx->rdna3_cache.invalidate_range(mul_n->data, ggml_nbytes(mul_n));
                        const size_t q8_bytes = size_t(hc_post->ne[2]) * 256 * sizeof(block_q8_1);
                        q8_ptr = reinterpret_cast<block_q8_1 *>(cuda_ctx->rdna3_cache.allocate(
                            mul_n->data, ggml_nbytes(mul_n), 8192, hc_post->ne[2],
                            size_t(8192) * sizeof(float), uint8_t(0), q8_bytes));
                    }
                    rdna3_hc_post_rms_norm_mul_q8_2048<<<dim3(4, int(hc_post->ne[2])), 512, 0, cuda_ctx->stream()>>>(
                        static_cast<const float4 *>(x_t->data),
                        static_cast<const float4 *>(resid->data),
                        static_cast<const float *>(post->data),
                        static_cast<const float4 *>(w_norm->data),
                        static_cast<float4 *>(hc_post->data),
                        static_cast<float4 *>(mul_n->data),
                        q8_ptr,
                        x_t->nb[1] / sizeof(float4),
                        resid->nb[1] / sizeof(float4),
                        resid->nb[2] / sizeof(float4),
                        post->nb[0] / sizeof(float),
                        post->nb[1] / sizeof(float),
                        hc_post->nb[1] / sizeof(float4),
                        hc_post->nb[2] / sizeof(float4),
                        int(w_norm->ne[1]),
                        g_in, g_out, eps);
                    rdna3_fusion_hit("4D3a_hc_post_rms_norm_q8");
                    return 4 + off;
                }
            }
        }
    }
#endif
    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

#ifdef GGML_USE_HIP
    // Package 3A: Fuse HC SCALE -> [VIEW] -> UNARY(SILU) + Q8_1 cache (Qwen4 build_hc_mix, 81x/step)
    if (node->op == GGML_OP_SCALE) {
        static const bool fuse_hc_scale_silu = []() {
            const char * env = std::getenv("GGML_RDNA3_FUSE_HC_SCALE_SILU");
            return !env || env[0] != '0';
        }();
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (fuse_hc_scale_silu && GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            float scale_val = 1.0f, bias_val = 0.0f;
            memcpy(&scale_val, (const float *) node->op_params + 0, sizeof(float));
            memcpy(&bias_val,  (const float *) node->op_params + 1, sizeof(float));
            const ggml_tensor * src = node->src[0];
            if (bias_val == 0.0f && src && src->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                    src->nb[0] == sizeof(float) && ggml_is_contiguous(node) &&
                    node->ne[1] >= 1 && node->ne[1] <= 8 && node->ne[2] == 1 && node->ne[3] == 1) {
                // Case 1: SCALE [256+tail, nt] -> VIEW [256, nt] (off=0) -> UNARY(SILU) [256, nt]
                if (i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU) {
                    ggml_tensor * view_n = cgraph->nodes[i + 1];
                    ggml_tensor * silu_n = cgraph->nodes[i + 2];
                    int out_nodes[2] = { i, i + 2 };
                    if (view_n->src[0] == node && view_n->view_offs == 0 &&
                            view_n->ne[0] == 256 && view_n->ne[1] == node->ne[1] &&
                            view_n->ne[2] == 1 && view_n->ne[3] == 1 &&
                            view_n->nb[0] == sizeof(float) && view_n->nb[1] == node->nb[1] &&
                            node->ne[0] >= 256 && node->ne[0] <= 512 &&
                            silu_n->src[0] == view_n && silu_n->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(silu_n) &&
                            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY }, { i, i + 2 }) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2) &&
                            !ggml_cuda_tensors_overlap(silu_n, src) && !ggml_cuda_tensors_overlap(silu_n, node)) {
                        ggml_cuda_op_scale_silu_q8_256(*cuda_ctx, src, node, silu_n, scale_val);
                        rdna3_fusion_hit("3A_hc_scale_view_silu");
                        return 2;
                    }
                }
                // Case 2: SCALE [256, nt] -> UNARY(SILU) [256, nt] (hc_head)
                if (i + 1 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU) {
                    ggml_tensor * silu_n = cgraph->nodes[i + 1];
                    int out_nodes[1] = { i + 1 };
                    if (node->ne[0] == 256 && silu_n->src[0] == node &&
                            silu_n->type == GGML_TYPE_F32 && ggml_is_contiguous(silu_n) &&
                            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { i + 1 }) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1) &&
                            !ggml_cuda_tensors_overlap(silu_n, src)) {
                        ggml_cuda_op_scale_silu_q8_256(*cuda_ctx, src, nullptr, silu_n, scale_val);
                        rdna3_fusion_hit("3A_hc_scale_silu");
                        return 1;
                    }
                }
            }
        }
    }
#endif

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_rdna3_upstream_gdn_fuse()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
            ggml_cuda_gather_gdn_prologue(cgraph, i, params);
        }
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
#ifdef GGML_USE_HIP
        // Package 3A: keep SCALE's src alive until SILU finishes so SCALE + [VIEW] + SILU never aliases src
        if (cgraph->nodes[i]->op == GGML_OP_SCALE && cgraph->nodes[i]->src[0]) {
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 2]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU &&
                cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i] && cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1]) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 2]);
            } else if (i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
                cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 1]);
            }
        }
        // Package 3B-1: keep GDN conv cols and silu alive until k_scale finishes
        if (cgraph->nodes[i]->op == GGML_OP_CONT && i + 8 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_SSM_CONV &&
            cgraph->nodes[i + 2]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU &&
            cgraph->nodes[i + 5]->op == GGML_OP_SCALE && cgraph->nodes[i + 8]->op == GGML_OP_SCALE &&
            cgraph->nodes[i]->src[0] && cgraph->nodes[i]->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[i]->src[0]->src[0]) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0]->src[0], cgraph->nodes[i + 8]);
            params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2], cgraph->nodes[i + 8]);
            params->add_alloc_dep(params->user_data, cgraph->nodes[i + 5], cgraph->nodes[i + 8]);
        }
        // Package 3B-2: keep GDN ba and gate alive until beta_sigmoid finishes
        if (cgraph->nodes[i]->op == GGML_OP_ADD && i + 5 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SOFTPLUS &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 5]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[i + 5]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i]->src[0] && cgraph->nodes[i]->src[0]->view_src) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0]->view_src, cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2], cgraph->nodes[i + 5]);
        }
        // Package 3B-3: keep attn_out and z alive until mul1 finishes
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 5 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 4]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 5]->op == GGML_OP_MUL) {
            if (cgraph->nodes[i]->src[0]) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 5]);
            }
            if (cgraph->nodes[i + 3]->view_src) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 3]->view_src, cgraph->nodes[i + 5]);
            }
        }
        // Package 3C-1: keep kqv_src and gate_view root alive until attn_gated mul finishes
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 5 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_CONT &&
            cgraph->nodes[i + 4]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 5]->op == GGML_OP_MUL &&
            ggml_cuda_op_mul_mat_use_fwht(cgraph->nodes[i])) {
            if (cgraph->nodes[i]->src[1]) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], cgraph->nodes[i + 5]);
            }
            if (cgraph->nodes[i + 2]->view_src) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2]->view_src, cgraph->nodes[i + 5]);
            }
        }
        // Package 3C-2 (+ WS-4b3): keep RMS_NORM input alive until FWHT-256 MUL_MAT [+ SET_ROWS] finishes
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL && cgraph->nodes[i + 2]->op == GGML_OP_ROPE &&
            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 4]->op == GGML_OP_MUL_MAT &&
            ggml_cuda_op_mul_mat_use_fwht(cgraph->nodes[i + 4])) {
            if (cgraph->nodes[i]->src[0]) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 4]);
                int k = i + 5;
                if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_RESHAPE) {
                    ++k;
                }
                if (k + 1 < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_VIEW &&
                    cgraph->nodes[k + 1]->op == GGML_OP_SET_ROWS) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[k + 1]);
                }
            }
        }
        // WS-4b4: keep Vcur raw input alive across Kcur ops until SET_ROWS(Q4_0) finishes
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && ggml_cuda_op_mul_mat_use_fwht(cgraph->nodes[i]) &&
            cgraph->nodes[i]->ne[0] == 64 && cgraph->nodes[i]->src[1]) {
            ggml_tensor * v_root = cgraph->nodes[i]->src[1];
            while (v_root->view_src) {
                v_root = v_root->view_src;
            }
            const int max_j = std::min(cgraph->n_nodes - 1, i + 24);
            for (int j = i + 1; j <= max_j; ++j) {
                ggml_tensor * sr_n = cgraph->nodes[j];
                if (sr_n->op == GGML_OP_SET_ROWS && sr_n->type == GGML_TYPE_Q4_0 &&
                    sr_n->src[0] && sr_n->src[0]->op == GGML_OP_VIEW) {
                    const ggml_tensor * sc = sr_n->src[0]->src[0];
                    if (sc && sc->op == GGML_OP_RESHAPE) {
                        sc = sc->src[0];
                    }
                    if (sc == cgraph->nodes[i]) {
                        params->add_alloc_dep(params->user_data, v_root, sr_n);
                        break;
                    }
                }
            }
        }
        // Package 4C-2b: keep shgate+shexp+moe+hc_inject external inputs alive until DSV4_HC_POST finishes
        {
            static const bool en_shexp = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_SHARED_EXPERT");
                return s && s[0] != '0';
            }();
            if (en_shexp && cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 7 < cgraph->n_nodes &&
                cgraph->nodes[i]->ne[0] == 1 && cgraph->nodes[i]->ne[1] >= 1 && cgraph->nodes[i]->ne[1] <= 8 &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 4]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 5]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 5]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 6]->op == GGML_OP_SCALE && cgraph->nodes[i + 7]->op == GGML_OP_DSV4_HC_POST) {
                ggml_tensor * mm_n    = cgraph->nodes[i + 0];
                ggml_tensor * sig1_n  = cgraph->nodes[i + 1];
                ggml_tensor * mul_n   = cgraph->nodes[i + 2];
                ggml_tensor * add_n   = cgraph->nodes[i + 3];
                ggml_tensor * view_p  = cgraph->nodes[i + 4];
                ggml_tensor * hc_post = cgraph->nodes[i + 7];
                ggml_tensor * x_t     = mm_n->src[1];
                ggml_tensor * shexp_t = (mul_n->src[0] == sig1_n) ? mul_n->src[1] : mul_n->src[0];
                ggml_tensor * moe_t   = (add_n->src[0] == mul_n)  ? add_n->src[1] : add_n->src[0];
                if (x_t)     params->add_alloc_dep(params->user_data, x_t, hc_post);
                if (shexp_t) params->add_alloc_dep(params->user_data, shexp_t, hc_post);
                if (moe_t)   params->add_alloc_dep(params->user_data, moe_t, hc_post);
                if (view_p->view_src) params->add_alloc_dep(params->user_data, view_p->view_src, hc_post);
                static const bool en_hc_pre_mlp = []() {
                    const char * s = std::getenv("GGML_RDNA3_FUSE_HC_PRE_MLP");
                    return s && s[0] != '0';
                }();
                if (en_hc_pre_mlp && i + 9 < cgraph->n_nodes &&
                    cgraph->nodes[i + 8]->op == GGML_OP_RMS_NORM &&
                    cgraph->nodes[i + 9]->op == GGML_OP_MUL) {
                    ggml_tensor * mul_norm = cgraph->nodes[i + 9];
                    if (x_t)     params->add_alloc_dep(params->user_data, x_t, mul_norm);
                    if (shexp_t) params->add_alloc_dep(params->user_data, shexp_t, mul_norm);
                    if (moe_t)   params->add_alloc_dep(params->user_data, moe_t, mul_norm);
                    if (hc_post->src[1]) params->add_alloc_dep(params->user_data, hc_post->src[1], mul_norm);
                    if (view_p->view_src) params->add_alloc_dep(params->user_data, view_p->view_src, mul_norm);
                }
            }
        }
        // Package 4D: keep external inputs alive across HC pre-MLP & HC_POST+RMSNorm fusions (decode ne[1]<=8 only)
        {
            static const bool en_hc_pre_mlp = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_HC_PRE_MLP");
                return s && s[0] != '0';
            }();
            if (en_hc_pre_mlp) {
                // 4D-1: MUL_MAT(Q8_0 [8192,260]) + SCALE + VIEW + SILU
                if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
                    cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q8_0 &&
                    cgraph->nodes[i]->ne[0] >= 256 && cgraph->nodes[i]->ne[0] <= 512 &&
                    cgraph->nodes[i]->ne[1] >= 1 && cgraph->nodes[i]->ne[1] <= 8 &&
                    cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                    cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
                    cgraph->nodes[i + 3]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(cgraph->nodes[i + 3]) == GGML_UNARY_OP_SILU) {
                    if (cgraph->nodes[i]->src[1]) {
                        params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], cgraph->nodes[i + 3]);
                    }
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1], cgraph->nodes[i + 3]);
                }
                // 4D-2: MUL_MAT(Q6_K or Q8_0 [256,8192]) + RESHAPE [+ RESHAPE] + DSV4_HC_PRE
                if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT &&
                    (cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q6_K || cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q8_0) &&
                    cgraph->nodes[i]->src[0]->ne[0] == 256 && cgraph->nodes[i]->ne[0] == 8192 &&
                    cgraph->nodes[i]->ne[1] >= 1 && cgraph->nodes[i]->ne[1] <= 8) {
                    int hc_idx = -1;
                    if (i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_PRE) {
                        hc_idx = i + 2;
                    } else if (i + 3 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_PRE) {
                        hc_idx = i + 3;
                    }
                    if (hc_idx > 0 && cgraph->nodes[i]->src[1]) {
                        params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], cgraph->nodes[hc_idx]);
                    }
                }
                // 4D-3a: [SCALE +] SIGMOID + SCALE + DSV4_HC_POST + RMS_NORM + MUL
                if ((cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
                     i + 4 < cgraph->n_nodes &&
                     cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                     cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST &&
                     cgraph->nodes[i + 3]->op == GGML_OP_RMS_NORM &&
                     cgraph->nodes[i + 4]->op == GGML_OP_MUL) ||
                    (cgraph->nodes[i]->op == GGML_OP_SCALE &&
                     i + 5 < cgraph->n_nodes &&
                     cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                     cgraph->nodes[i + 2]->op == GGML_OP_SCALE &&
                     cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_POST &&
                     cgraph->nodes[i + 4]->op == GGML_OP_RMS_NORM &&
                     cgraph->nodes[i + 5]->op == GGML_OP_MUL)) {
                    const int off = (cgraph->nodes[i]->op == GGML_OP_SCALE) ? 1 : 0;
                    ggml_tensor * hc_post = cgraph->nodes[i + off + 2];
                    ggml_tensor * mul_n   = cgraph->nodes[i + off + 4];
                    ggml_tensor * post_t  = off ? cgraph->nodes[i]->src[0] : cgraph->nodes[i]->src[0];
                    if (hc_post->ne[0] == 2048 && hc_post->ne[1] == 4 && hc_post->ne[2] >= 1 && hc_post->ne[2] <= 8) {
                        if (hc_post->src[0]) params->add_alloc_dep(params->user_data, hc_post->src[0], mul_n);
                        if (hc_post->src[1]) params->add_alloc_dep(params->user_data, hc_post->src[1], mul_n);
                        if (post_t) {
                            params->add_alloc_dep(params->user_data, post_t->view_src ? post_t->view_src : post_t, mul_n);
                        }
                    }
                }
            }
        }
        // Package 4E-1: keep external inputs alive across QSA prep fusions
        {
            static const bool en_qsa_prep = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_SPARSE_ATTN_PREP");
                return s && s[0] != '0';
            }();
            if (en_qsa_prep) {
                if (cgraph->nodes[i]->op == GGML_OP_FILL && i + 3 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_CONCAT && cgraph->nodes[i + 1]->src[1] == cgraph->nodes[i]) {
                    for (int k = i + 2; k < cgraph->n_nodes && k <= i + 5; ++k) {
                        if (cgraph->nodes[k]->op == GGML_OP_SET_ROWS) {
                            if (cgraph->nodes[i + 1]->src[0]) {
                                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1]->src[0], cgraph->nodes[k]);
                            }
                            break;
                        }
                        if (cgraph->nodes[k]->op != GGML_OP_RESHAPE && cgraph->nodes[k]->op != GGML_OP_VIEW) {
                            break;
                        }
                    }
                }
                if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && i + 3 < cgraph->n_nodes &&
                    cgraph->nodes[i]->src[0] && cgraph->nodes[i]->src[1] &&
                    cgraph->nodes[i]->src[0]->ne[0] == 128 &&
                    cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i] &&
                    cgraph->nodes[i + 1]->ne[0] == 128 &&
                    cgraph->nodes[i + 1]->ne[1] >= 2 && cgraph->nodes[i + 1]->ne[1] <= 16) {
                    ggml_tensor * kg_root   = cgraph->nodes[i]->src[0]->view_src ? cgraph->nodes[i]->src[0]->view_src : cgraph->nodes[i]->src[0];
                    ggml_tensor * midx_root = cgraph->nodes[i]->src[1]->view_src ? cgraph->nodes[i]->src[1]->view_src : cgraph->nodes[i]->src[1];
                    for (int k = i + 4; k < cgraph->n_nodes && k <= i + 28; ++k) {
                        if (cgraph->nodes[k]->op == GGML_OP_SET_ROWS) {
                            params->add_alloc_dep(params->user_data, kg_root,   cgraph->nodes[k]);
                            params->add_alloc_dep(params->user_data, midx_root, cgraph->nodes[k]);
                            break;
                        }
                    }
                }
                if (cgraph->nodes[i]->op == GGML_OP_CONT && cgraph->nodes[i]->src[0] &&
                    cgraph->nodes[i]->src[0]->op == GGML_OP_VIEW && cgraph->nodes[i]->src[0]->view_offs == 0 &&
                    cgraph->nodes[i]->src[0]->src[0] && cgraph->nodes[i]->src[0]->src[0]->ne[0] == 128 &&
                    cgraph->nodes[i]->src[0]->src[0]->ne[1] >= 2 && cgraph->nodes[i]->src[0]->src[0]->ne[1] <= 16) {
                    ggml_tensor * rows_3d = cgraph->nodes[i]->src[0]->src[0];
                    ggml_tensor * rows_root = rows_3d->view_src ? rows_3d->view_src : rows_3d;
                    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 24; ++k) {
                        if (cgraph->nodes[k]->op == GGML_OP_SET_ROWS) {
                            params->add_alloc_dep(params->user_data, rows_root, cgraph->nodes[k]);
                            break;
                        }
                    }
                }
            }
        }
        // Package 4A: keep DFlash2 selector tail inputs alive until dflash2_lattice finishes
        if (i == cgraph->n_nodes - 1 && rdna3_is_dflash2_lattice_name(cgraph->nodes[i]->name)) {
            int start = i > 80 ? i - 80 : 0;
            for (int k = i - 1; k >= start; --k) {
                const ggml_tensor * nd = cgraph->nodes[k];
                if (nd->op == GGML_OP_TOP_K ||
                    (nd->op == GGML_OP_MUL_MAT && nd->src[0] && strcmp(nd->src[0]->name, "selector_hidden.weight") == 0)) {
                    start = k + 1;
                    break;
                }
            }
            const ggml_tensor * cand_n = nullptr, * logits_n = nullptr, * gate_n = nullptr;
            const ggml_tensor * anchor_src = nullptr, * next_w = nullptr, * prev_w = nullptr, * vocab_lut_t = nullptr;
            if (rdna3_find_dflash2_tail_inputs(cgraph, start, i, cand_n, logits_n, gate_n, anchor_src, next_w, prev_w, vocab_lut_t)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(cand_n), cgraph->nodes[i]);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(logits_n), cgraph->nodes[i]);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(gate_n), cgraph->nodes[i]);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(anchor_src), cgraph->nodes[i]);
                if (vocab_lut_t) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(vocab_lut_t), cgraph->nodes[i]);
                }
            }
        }
        // WS-4d: keep conv_k2 inputs (hidden, dynamic, base, res_t) alive until ADD + RMS_NORM + MUL finishes
        if (cgraph->nodes[i]->op == GGML_OP_CONT && i + 20 < cgraph->n_nodes &&
            cgraph->nodes[i + 17]->op == GGML_OP_ADD &&
            cgraph->nodes[i + 18]->op == GGML_OP_ADD &&
            cgraph->nodes[i + 19]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 20]->op == GGML_OP_MUL) {
            static const bool en_ws4d = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_DRAFT_CONV_NORM");
                return !s || s[0] != '0';
            }();
            if (en_ws4d) {
                ggml_tensor * cont_c   = cgraph->nodes[i + 0];
                ggml_tensor * base_v1  = cgraph->nodes[i + 3];
                ggml_tensor * term0    = cgraph->nodes[i + 9];
                ggml_tensor * result_n = cgraph->nodes[i + 17];
                ggml_tensor * add_n    = cgraph->nodes[i + 18];
                ggml_tensor * mul_n    = cgraph->nodes[i + 20];
                if (cont_c->src[0] && cont_c->src[0]->src[0] && cont_c->src[0]->src[0]->src[0] &&
                    base_v1->op == GGML_OP_VIEW && base_v1->view_src &&
                    term0->op == GGML_OP_MUL && term0->src[0] && term0->src[0]->src[0] && term0->src[0]->src[0]->src[0]) {
                    ggml_tensor * dynamic = cont_c->src[0]->src[0]->src[0];
                    ggml_tensor * base    = base_v1->view_src;
                    ggml_tensor * hidden  = term0->src[0]->src[0]->src[0];
                    ggml_tensor * res_t   = (add_n->src[0] == result_n) ? add_n->src[1]
                                          : (add_n->src[1] == result_n) ? add_n->src[0] : nullptr;
                    params->add_alloc_dep(params->user_data, hidden,  add_n);
                    params->add_alloc_dep(params->user_data, dynamic, add_n);
                    params->add_alloc_dep(params->user_data, base,    add_n);
                    params->add_alloc_dep(params->user_data, hidden,  mul_n);
                    params->add_alloc_dep(params->user_data, dynamic, mul_n);
                    params->add_alloc_dep(params->user_data, base,    mul_n);
                    if (res_t) {
                        params->add_alloc_dep(params->user_data, res_t, add_n);
                        params->add_alloc_dep(params->user_data, res_t, mul_n);
                    }
                }
            }
        }
#endif
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
#ifdef GGML_USE_HIP
            // WS-4c2: keep MoE experts & weights alive across shexp until shgate+hc_post (+rms_norm) finishes
            static const bool en_moe_red_shgate_opt = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_MOE_RED_SHGATE");
                return !s || s[0] != '0';
            }();
            static const bool en_shexp_opt = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_SHARED_EXPERT");
                return s && s[0] != '0';
            }();
            if (en_moe_red_shgate_opt && en_shexp_opt) {
                const int j = rdna3_find_shgate_for_moe_red(cgraph, i, match);
                if (j >= 0) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), cgraph->nodes[j + 7]);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), cgraph->nodes[j + 7]);
                    if (j + 9 < cgraph->n_nodes &&
                        cgraph->nodes[j + 8]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[j + 9]->op == GGML_OP_MUL) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), cgraph->nodes[j + 9]);
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), cgraph->nodes[j + 9]);
                    }
                }
            }
#endif
            i += match.node_count - 1;
        }

#ifdef GGML_USE_HIP
        // WS-18C: keep k_storage view and pool_cells alive across GET_ROWS+RESHAPE+FILL+LIGHTNING_INDEXER (decode ne[2] <= 8 only)
        if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 2]->op == GGML_OP_FILL &&
            cgraph->nodes[i + 3]->op == GGML_OP_LIGHTNING_INDEXER) {
            static const bool en_qsa_idx_indirect_opt = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0");
                return !s || s[0] != '0';
            }();
            if (en_qsa_idx_indirect_opt) {
                ggml_tensor * gr_n = cgraph->nodes[i];
                ggml_tensor * li_n = cgraph->nodes[i + 3];
                if (cgraph->nodes[i + 1]->src[0] == gr_n &&
                    li_n->src[1] == cgraph->nodes[i + 1] && li_n->src[2] == cgraph->nodes[i + 2] &&
                    gr_n->src[0] && gr_n->src[1] && li_n->src[0] &&
                    li_n->src[0]->ne[0] == 128 && li_n->src[0]->ne[1] == 4 &&
                    li_n->src[0]->ne[2] >= 1 && li_n->src[0]->ne[2] <= 8) {
                    params->add_alloc_dep(params->user_data, gr_n->src[0], li_n);
                    params->add_alloc_dep(params->user_data, gr_n->src[1], li_n);
                }
            }
        }

        // WS-4c1: keep router_x alive until topk_moe outputs finish, and pre-allocate atomic counter outside HIP graph capture
        static const int rdna3_router_max_b_opt = []() {
            const char * s = std::getenv("GGML_RDNA3_WIDE_VERIFY_B6");
            return (!s || std::atoi(s) > 0) ? 6 : 4;
        }();
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i]->type == GGML_TYPE_F32 &&
            cgraph->nodes[i]->ne[0] == 256 && cgraph->nodes[i]->ne[1] >= 1 && cgraph->nodes[i]->ne[1] <= rdna3_router_max_b_opt &&
            cgraph->nodes[i]->src[0] && cgraph->nodes[i]->src[1] &&
            cgraph->nodes[i]->src[0]->ne[0] == 2048 && cgraph->nodes[i]->src[0]->ne[1] == 256 &&
            (cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX || cgraph->nodes[i + 1]->op == GGML_OP_UNARY) &&
            cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
            static const bool en_router_topk = []() {
                const char * s = std::getenv("GGML_RDNA3_FUSE_MOE_ROUTER_TOPK");
                return !s || s[0] != '0';
            }();
            if (en_router_topk) {
                ggml_cuda_topk_moe_args r_args;
                if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, r_args) &&
                    !r_args.delayed_softmax && !r_args.prob_bias && r_args.n_groups == 0) {
                    int n_ops = (r_args.sqrt_softplus ? 2 : 1) + 4 + (r_args.norm ? 5 : 0) + (r_args.scale ? 1 : 0);
                    if (i + 1 + n_ops <= cgraph->n_nodes) {
                        cuda_ctx->ensure_rdna3_router_counter(cuda_ctx->device, cuda_ctx->curr_stream_no);
                        ggml_tensor * router_x = cgraph->nodes[i]->src[1];
                        ggml_tensor * ids_n    = cgraph->nodes[i + 1 + (r_args.sqrt_softplus ? 2 : 1) + 2];
                        ggml_tensor * wt_n     = cgraph->nodes[i + 1 + n_ops - 1];
                        params->add_alloc_dep(params->user_data, router_x, ids_n);
                        params->add_alloc_dep(params->user_data, router_x, wt_n);
                        add_alloc_deps(i + 1, i + 1 + n_ops);
                    }
                }
            }
        }
        // WS-20A: keep ba alive until GATED_DELTA_NET when deferring decay_gates inline
        if (!ggml_rdna3_upstream_gdn_fuse() &&
            cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET &&
            cgraph->nodes[i]->src[2] && cgraph->nodes[i]->src[2]->ne[0] == 128 &&
            cgraph->nodes[i]->src[2]->ne[2] >= 1 && cgraph->nodes[i]->src[2]->ne[2] <= 8 &&
            cgraph->nodes[i]->src[4] && cgraph->nodes[i]->src[4]->op == GGML_OP_UNARY &&
            cgraph->nodes[i]->src[4]->src[0] && cgraph->nodes[i]->src[4]->src[0]->op == GGML_OP_VIEW &&
            cgraph->nodes[i]->src[4]->src[0]->src[0]) {
            static const int en_gdn_w32_opt = []() {
                const char * s = std::getenv("GGML_RDNA3_GDN_W32_FUSED");
                return s ? std::atoi(s) : 1;
            }();
            if (en_gdn_w32_opt > 0) {
                ggml_tensor * ba_n = cgraph->nodes[i]->src[4]->src[0]->src[0];
                params->add_alloc_dep(params->user_data, ba_n, cgraph->nodes[i]);
            }
        }
#endif
        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
