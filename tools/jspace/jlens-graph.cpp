#include "jlens.h"

#include <cmath>
#include <cstdio>

// GLM-4 dense forward graph with per-block residual capture.
//
// Every op used here has a verified ggml backward path (CPU + CUDA):
//   get_rows / rms_norm / mul / add / mul_mat / rope_ext (NORM mode) /
//   repeat (GQA) / transpose+cont / soft_max_ext (max_bias=0) / swiglu_split /
//   reshape / view
// No flash attention, no kv cache, no fused gate_up GLU (split form required
// for the GLU backward case in ggml_compute_backward).

static ggml_tensor * rms_norm_mul(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// [D, Hkv, n] -> [D, H, n] with the mul_mat GQA head map (q head h uses kv head h / (H/Hkv))
static ggml_tensor * gqa_expand(ggml_context * ctx, ggml_tensor * x, int64_t n_head) {
    const int64_t D = x->ne[0], Hkv = x->ne[1], n = x->ne[2];
    ggml_tensor * x4 = ggml_reshape_4d(ctx, x, D, 1, Hkv, n);
    x4 = ggml_repeat_4d(ctx, x4, D, n_head / Hkv, Hkv, n);
    return ggml_reshape_3d(ctx, x4, D, n_head, n);
}

// one GLM-4 dense block: post-norm attention + swiglu MLP with residuals.
// dt_src mode: instead of the raw detach sources, emits the FINAL detached leaf
// values computed in-graph (rms_inv = 1/sqrt(mean(x^2)+eps), sigmoid(gate)*up,
// silu(gate), attention's q, k, v, P) so the LRP graph's leaf inputs can alias them directly —
// no separate leaf buffers, no host roundtrip. dt_one/dt_eps are [1] f32
// constant leaves (1.0, norm_eps) supplied by the caller.
// ckv: chunk mode (see jlens_upper_chunk); the block's queries are the n_tokens chunk positions and
// keys/values span ckv->k_kv. kv_out: receives the block's keys (after rope) and values, [D, Hkv, n_tokens].
static ggml_tensor * glm_block(ggml_context * ctx, const jlens_weights & m, int il, int n_tokens,
                               ggml_tensor * inpL, ggml_tensor * pos, ggml_tensor * mask,
                               bool use_flash_attn,
                               jlens_lrp_leaves * lrp = nullptr,
                               std::vector<ggml_tensor *> * dt_src = nullptr,
                               ggml_tensor * dt_one = nullptr, ggml_tensor * dt_eps = nullptr,
                               jlens_chunk_kv * ckv = nullptr, ggml_tensor ** kv_out = nullptr,
                               ggml_tensor ** mid_out = nullptr) {
    const auto & hp = m.hparams;
    const int64_t n_embd      = hp.n_embd;
    const int64_t n_head      = hp.n_head;
    const int64_t n_head_kv   = hp.n_head_kv;
    const int64_t n_embd_head = hp.n_embd_head;
    const int64_t n_ff        = hp.n_ff;
    const float   kq_scale    = 1.0f / sqrtf((float) n_embd_head);

    ggml_tensor * inpSA = inpL;

    // rms-norm site k. LRP mode applies the LN-rule (detached denominator) by
    // construction; dt_src mode emits the detached rms_inv for harvesting.
    int n_norm_site = 0;
    auto norm_site = [&](ggml_tensor * x, ggml_tensor * w) {
        if (dt_src) {
            ggml_tensor * ri = ggml_div(ctx, dt_one,
                ggml_sqrt(ctx, ggml_add(ctx, ggml_mean(ctx, ggml_sqr(ctx, x)), dt_eps)));
            char name[64];
            snprintf(name, sizeof(name), "jlens_dt_%d_rmsinv_%d", il, n_norm_site);
            ggml_set_name(ri, name);
            ggml_set_output(ri);
            dt_src->push_back(ri);
            if (n_norm_site == 0 && hp.qk_norm_true) {
                // the pre-attention norm's normalized input, for the queries' and keys' true norm derivative
                ggml_tensor * xh = ggml_mul(ctx, x, ri);
                snprintf(name, sizeof(name), "jlens_dt_%d_xhat", il);
                ggml_set_name(xh, name);
                ggml_set_output(xh);
                dt_src->push_back(xh);
            }
        }
        ggml_tensor * y;
        if (lrp) {
            y = ggml_mul(ctx, ggml_mul(ctx, x, lrp->rms_inv[n_norm_site]), w);
        } else {
            y = ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.norm_eps), w);
        }
        n_norm_site++;
        return y;
    };

    // pre-attention norm
    ggml_tensor * cur = norm_site(inpL, m.blk("blk.%d.attn_norm.weight", il));
    // the queries' and keys' copy: with qk_norm_true under the LRP rules, the norm's true derivative (see jlens.h),
    // built from leaves alone so the backward still reads no forward value. Every operand that takes a gradient has
    // its consumer's shape (the SUB backward does not reduce a broadcast operand; MEAN's backward is scalar-only)
    ggml_tensor * cur_qk = cur;
    if (lrp && hp.qk_norm_true) {
        GGML_ASSERT(lrp->xhat);
        ggml_tensor * r    = lrp->rms_inv[0];                                                      // [1, n]
        ggml_tensor * s    = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, lrp->xhat, inpL)), 1.0f / (float) n_embd);
        ggml_tensor * kap  = ggml_scale_bias(ctx, ggml_sqr(ctx, r), -hp.norm_eps, 1.0f);          // its dt value
        ggml_tensor * term = ggml_repeat(ctx, ggml_sub(ctx, ggml_mul(ctx, r, s), kap), inpL);      // [n_embd, n]
        cur_qk = ggml_sub(ctx, cur, ggml_mul(ctx, ggml_mul(ctx, lrp->xhat, term), m.blk("blk.%d.attn_norm.weight", il)));
    }

    // qkv
    ggml_tensor * q = ggml_mul_mat(ctx, m.blk("blk.%d.attn_q.weight", il), cur_qk); // [n_embd, n]
    ggml_tensor * k = ggml_mul_mat(ctx, m.blk("blk.%d.attn_k.weight", il), cur_qk); // [n_embd_head*n_head_kv, n]
    ggml_tensor * v = ggml_mul_mat(ctx, m.blk("blk.%d.attn_v.weight", il), cur);

    q = ggml_reshape_3d(ctx, q, n_embd_head, n_head,    n_tokens);
    k = ggml_reshape_3d(ctx, k, n_embd_head, n_head_kv, n_tokens);
    v = ggml_reshape_3d(ctx, v, n_embd_head, n_head_kv, n_tokens);

    // rope (NORM mode 0, partial rotation n_rot)
    q = ggml_rope_ext(ctx, q, pos, nullptr, hp.n_rot, /*mode=*/0, hp.n_ctx_train,
                      hp.rope_freq_base, /*freq_scale=*/1.0f, /*ext_factor=*/0.0f,
                      /*attn_factor=*/1.0f, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f);
    k = ggml_rope_ext(ctx, k, pos, nullptr, hp.n_rot, 0, hp.n_ctx_train,
                      hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    if (kv_out) {
        kv_out[0] = k;
        kv_out[1] = v;
    }

    // chunk mode: swap in the keys/values of all positions [0, n_kv)
    ggml_tensor * k_live = k, * v_live = v;
    if (ckv) {
        GGML_ASSERT(!use_flash_attn);
        ckv->k_live = k;
        ckv->v_live = v;
        if (ckv->now) {
            k = ckv->k_kv;
            v = ckv->v_kv;
        } else {
            // x 1: the grad that reaches the SET comes back through a permute (strided); the MUL backward
            // makes it contiguous, which the SET backward (ggml_acc) requires
            k = ggml_mul(ctx, ggml_set_1d(ctx, ckv->k_kv, k, ckv->a * ckv->k_kv->nb[2]), ckv->one);
            v = ggml_mul(ctx, ggml_set_1d(ctx, ckv->v_kv, v, ckv->a * ckv->v_kv->nb[2]), ckv->one);
        }
    }

    // GQA: ggml_mul_mat broadcasts a's head dims (b head i maps to a head i / (Hb/Ha),
    // contiguous groups) and the MUL_MAT backward handles the broadcast, so no manual
    // kv-head expansion is needed.
    ggml_tensor * kqv;
    if (use_flash_attn) {
        // forward-only path: flash attention keeps the score matrix off VRAM.
        // layout [n_embd_head, n_tokens, n_head]; k/v + mask cast to f16, q stays
        // f32 (CUDA mma kernels assert Q->type == F32; matches llama's own usage).
        // GQA (n_head_kv < n_head) handled by the kernel. No backward support.
        ggml_tensor * qp = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * kp = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        ggml_tensor * vp = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        kp = ggml_cast(ctx, kp, GGML_TYPE_F16);
        vp = ggml_cast(ctx, vp, GGML_TYPE_F16);
        ggml_tensor * fmask = ggml_cast(ctx, mask, GGML_TYPE_F16); // flash attn requires f16 mask
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, qp, kp, vp, fmask, kq_scale,
                                               /*max_bias=*/0.0f, /*logit_softcap=*/0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        // flash_attn_ext output is ALREADY permuted back to
        // [n_embd_head, n_head, n_q] (ggml.c: ne = {v->ne[0], q->ne[2], q->ne[1], ...})
        // — do NOT permute again
        kqv = ggml_reshape_2d(ctx, fa, n_embd, n_tokens);
    } else {
        // to [n_embd_head, n_tokens, n_head] layout (heads last) for batched attention matmuls
        ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * kp = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));

        // attention scores [n_kv, n_q, n_head] (k broadcast 2 -> 48 heads); the LRP graph expands around the dt ones
        GGML_ASSERT(!(lrp && ckv));
        ggml_tensor * kq = nullptr;
        if (!lrp) {
            kq = ggml_mul_mat(ctx, kp, qp);
            ggml_prec_set_acc(kq, GGML_PREC_F32); // matches llama-graph.cpp's GLM4 handling
        }

        // now mode: each query sees the frozen keys/values, except its own key/value, which is live.
        // The diagonal terms add q.(k_live - k_frozen) and p_ii (v_live - v_frozen): value ~0, but
        // the gradient reaches k_live/v_live through the query's own position only.
        const bool diag = ckv && ckv->now;
        const size_t a_off = diag ? (size_t) ckv->a : 0;
        if (diag) {
            ggml_tensor * k_fz = ggml_view_3d(ctx, ckv->k_kv, n_embd_head, n_head_kv, n_tokens,
                                              ckv->k_kv->nb[1], ckv->k_kv->nb[2], a_off * ckv->k_kv->nb[2]);
            ggml_tensor * dk = gqa_expand(ctx, ggml_sub(ctx, k_live, k_fz), n_head); // [D, H, n_q]
            ggml_tensor * s_self = ggml_sum_rows(ctx, ggml_mul(ctx, q, dk));          // [1, H, n_q]
            s_self = ggml_cont(ctx, ggml_permute(ctx, s_self, 0, 2, 1, 3));          // [1, n_q, H]
            // diagonal of kq: element (a + i, i, h), so row stride nb[1] + nb[0]
            kq = ggml_acc(ctx, kq, s_self, kq->nb[1] + kq->nb[0], kq->nb[2], kq->nb[3], a_off * kq->nb[0]);
        }
        // weighted values: [n_embd_head, n_q, n_head]
        // nb: build vt with a single permute+cont from v. A cont->transpose->cont chain
        // (or cont+mul_mat on a transposed view) makes the backward pass hand a
        // non-contiguous grad view to a CONT node, which ggml asserts against.
        ggml_tensor * vt  = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [n_kv, n_embd_head, n_head_kv]
        if (lrp) {
            // first-order expansion around the dt forward's q, k, v, P (see jlens.h): the backward reads only leaves
            ggml_tensor * s = ggml_scale(ctx, ggml_add(ctx,
                    ggml_mul_mat(ctx, lrp->kp, ggml_sub(ctx, qp, lrp->qp)),
                    ggml_mul_mat(ctx, ggml_sub(ctx, kp, lrp->kp), lrp->qp)), kq_scale);       // [n_kv, n_q, n_head]
            ggml_tensor * Pm = ggml_sum_rows(ctx, ggml_mul(ctx, s, lrp->P));                  // [1, n_q, n_head]
            // explicit repeat: the SUB backward does not reduce a broadcast operand
            ggml_tensor * P  = ggml_add(ctx, lrp->P, ggml_mul(ctx, ggml_sub(ctx, s, ggml_repeat(ctx, Pm, s)), lrp->P));
            kqv = ggml_add(ctx, ggml_mul_mat(ctx, lrp->vt, P), ggml_mul_mat(ctx, ggml_sub(ctx, vt, lrp->vt), lrp->P));
        } else {
            kq = ggml_soft_max_ext(ctx, kq, mask, kq_scale, /*max_bias=*/0.0f);
            if (dt_src) {
                // the point the LRP graph's attention is expanded around
                ggml_tensor * outs[4] = { ggml_cont(ctx, qp), kp, vt, kq };
                const char * suf[4] = { "qp", "kp", "vt", "P" };
                for (int i = 0; i < 4; ++i) {
                    char name[64];
                    snprintf(name, sizeof(name), "jlens_dt_%d_%s", il, suf[i]);
                    ggml_set_name(outs[i], name);
                    ggml_set_output(outs[i]);
                    dt_src->push_back(outs[i]);
                }
            }
            kqv = ggml_mul_mat(ctx, vt, kq);                    // [n_embd_head, n_q, n_head]
        }
        if (diag) {
            ggml_tensor * v_fz = ggml_view_3d(ctx, ckv->v_kv, n_embd_head, n_head_kv, n_tokens,
                                              ckv->v_kv->nb[1], ckv->v_kv->nb[2], a_off * ckv->v_kv->nb[2]);
            ggml_tensor * dv = gqa_expand(ctx, ggml_sub(ctx, v_live, v_fz), n_head);   // [D, H, n_q]
            dv = ggml_cont(ctx, ggml_permute(ctx, dv, 0, 2, 1, 3));                   // [D, n_q, H]
            ggml_tensor * p_ii = ggml_cont(ctx, ggml_view_3d(ctx, kq, 1, n_tokens, n_head,
                                                             kq->nb[1] + kq->nb[0], kq->nb[2], a_off * kq->nb[0]));
            kqv = ggml_add(ctx, kqv, ggml_mul(ctx, dv, p_ii));
        }

        // merge heads -> [n_embd, n_q]
        kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));       // [n_embd_head, n_head, n_q]
        kqv = ggml_reshape_2d(ctx, kqv, n_embd, n_tokens);
    }

    cur = ggml_mul_mat(ctx, m.blk("blk.%d.attn_output.weight", il), kqv);
    ggml_prec_set_acc(cur, GGML_PREC_F32); // matches llama-graph.cpp's GLM4 handling

    // post-attention norm, residual
    cur = norm_site(cur, m.blk("blk.%d.post_attention_norm.weight", il));
    ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
    if (mid_out) *mid_out = ffn_inp;

    // pre-MLP norm
    cur = norm_site(ffn_inp, m.blk("blk.%d.ffn_norm.weight", il));

    // combined gate|up projection [2*n_ff, n]; split for swiglu_split (backward needs split form)
    ggml_tensor * gate, * up;
    if (lrp) {
        // LRP: two matmuls on views of the fused weight. The backward of a view of an activation starts from
        // 0 * (the forward tensor) in ggml, which ties the backward to the forward's values; with these, nothing in
        // the LRP backward reads a forward value, so a fit can compute the backward alone
        ggml_tensor * wu = m.blk("blk.%d.ffn_up.weight", il);
        gate = ggml_mul_mat(ctx, ggml_view_2d(ctx, wu, wu->ne[0], n_ff, wu->nb[1], 0), cur);
        up   = ggml_mul_mat(ctx, ggml_view_2d(ctx, wu, wu->ne[0], n_ff, wu->nb[1], n_ff * wu->nb[1]), cur);
    } else {
        ggml_tensor * up_out = ggml_mul_mat(ctx, m.blk("blk.%d.ffn_up.weight", il), cur);
        gate = ggml_cont(ctx, ggml_view_2d(ctx, up_out, n_ff, n_tokens, up_out->nb[1], 0));
        up   = ggml_cont(ctx, ggml_view_2d(ctx, up_out, n_ff, n_tokens, up_out->nb[1], n_ff * up_out->nb[0]));
    }
    if (dt_src) {
        char name[64];
        snprintf(name, sizeof(name), "jlens_dt_%d_sigup", il);
        ggml_tensor * su = ggml_mul(ctx, ggml_sigmoid(ctx, gate), up);
        ggml_set_name(su, name); ggml_set_output(su); dt_src->push_back(su);
        snprintf(name, sizeof(name), "jlens_dt_%d_silu", il);
        ggml_tensor * sl = ggml_silu(ctx, gate);
        ggml_set_name(sl, name); ggml_set_output(sl); dt_src->push_back(sl);
    }
    if (lrp) {
        // identity + half rule by construction:
        //   y = 0.5*g*(sig*up)_leaf + 0.5*silu_leaf*u
        // autodiff gives dg = 0.5*dy*sig*u (identity rule on silu, half rule on the
        // product) and du = 0.5*dy*silu(g) (half rule). Forward value unchanged.
        ggml_tensor * a = ggml_mul(ctx, gate, lrp->sig_up);
        ggml_tensor * b = ggml_mul(ctx, lrp->silu_gate, up);
        cur = ggml_add(ctx, ggml_scale(ctx, a, 0.5f), ggml_scale(ctx, b, 0.5f));
    } else {
        cur = ggml_swiglu_split(ctx, gate, up);                      // silu(gate) * up, [n_ff, n]
    }
    cur = ggml_mul_mat(ctx, m.blk("blk.%d.ffn_down.weight", il), cur);
    ggml_prec_set_acc(cur, GGML_PREC_F32); // matches llama-graph.cpp's GLM4 handling

    // post-MLP norm, residual
    cur = norm_site(cur, m.blk("blk.%d.post_ffw_norm.weight", il));
    return ggml_add(ctx, cur, ffn_inp);
}

bool jlens_build_block(const jlens_weights & m, int il, int n_tokens, jlens_block & out) {
    const auto & hp = m.hparams;

    const int    gsize    = 512;
    const int    n_tensors= 440;
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, true);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;

    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/true);

    out.h_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
    ggml_set_name(out.h_in, "jlens_blk_h_in");
    ggml_set_input(out.h_in);

    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_blk_pos");
    ggml_set_input(out.pos);

    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(out.mask, "jlens_blk_mask");
    ggml_set_input(out.mask);

    // same param-coverage hack as the full graph; grad capture point is x
    out.zero_pad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(out.zero_pad, "jlens_blk_zero_pad");
    ggml_set_param(out.zero_pad);
    out.x = ggml_add(ctx, out.h_in, out.zero_pad);

    out.h_out = glm_block(ctx, m, il, n_tokens, out.x, out.pos, out.mask, /*use_flash_attn=*/false);
    ggml_set_name(out.h_out, "jlens_blk_h_out");
    out.h_out->flags |= GGML_TENSOR_FLAG_LOSS; // caller supplies the grad_accs seed
    ggml_build_forward_expand(out.gf, out.h_out);
    return true;
}


bool jlens_build_forward(const jlens_weights & m, int n_tokens, bool with_grad_flags, jlens_forward & out,
                         int perturb_layer, bool use_flash_attn, bool with_head,
                         const std::vector<ggml_tensor *> * lin_w) {
    if (with_grad_flags && use_flash_attn) {
        fprintf(stderr, "jlens_build_forward: flash attention has no backward path\n");
        return false;
    }
    const auto & hp = m.hparams;
    const int64_t n_embd      = hp.n_embd;
    const int64_t n_head      = hp.n_head;
    const int64_t n_head_kv   = hp.n_head_kv;
    const int64_t n_embd_head = hp.n_embd_head;
    const int64_t n_ff        = hp.n_ff;
    const float   kq_scale    = 1.0f / sqrtf((float) n_embd_head);

    // rough node count: forward ~40 ops/layer; with backward expansion the graph
    // grows to ~200 nodes/layer, so size everything generously when grads are on
    const int    gsize    = with_grad_flags ? hp.n_layer * 256 : hp.n_layer * 64;
    const int    n_tensors= with_grad_flags ? hp.n_layer * 220 : hp.n_layer * 64;
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, with_grad_flags);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;

    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/with_grad_flags);

    out.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.tokens, "jlens_tokens");
    ggml_set_input(out.tokens);

    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_pos");
    ggml_set_input(out.pos);

    // causal mask, [n_kv, n_q]
    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(out.mask, "jlens_mask");
    ggml_set_input(out.mask);

    ggml_tensor * inpL = ggml_get_rows(ctx, m.get("token_embd.weight"), out.tokens); // [n_embd, n_tokens]

    if (with_grad_flags) {
        // ggml_build_backward_expand requires a PARAM leaf and marks grads_needed by
        // forward propagation from PARAMs. A scalar zero added to the embedding output
        // makes every node in the network a "descendant of a param" without computing
        // any real weight gradients (weights are quantized anyway, which ggml refuses
        // to differentiate). The caller must set it to 0.0f before computing.
        out.zero_pad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(out.zero_pad, "jlens_zero_pad");
        ggml_set_param(out.zero_pad);
        inpL = ggml_add(ctx, inpL, out.zero_pad);
        out.inp_embd = inpL;
    }

    out.l_out.resize(hp.n_layer, nullptr);
    out.l_mid.resize(hp.n_layer, nullptr);
    out.k_out.resize(hp.n_layer, nullptr);
    out.v_out.resize(hp.n_layer, nullptr);

    for (int il = 0; il < hp.n_layer; ++il) {
        ggml_tensor * kv[2] = {};
        ggml_tensor * cur = glm_block(ctx, m, il, n_tokens, inpL, out.pos, out.mask, use_flash_attn,
                                      nullptr, nullptr, nullptr, nullptr, nullptr, kv, &out.l_mid[il]);
        out.k_out[il] = kv[0];
        out.v_out[il] = kv[1];

        {
            char name[64];
            snprintf(name, sizeof(name), "jlens_l_out_%d", il);
            ggml_set_name(cur, name);
            if (with_grad_flags && il == (int) hp.n_layer - 1) {
                // VJP seed point. ggml_set_loss() asserts scalar, but the flag is all
                // we need: the caller supplies a grad_accs entry of this shape and
                // never calls ggml_graph_reset.
                cur->flags |= GGML_TENSOR_FLAG_LOSS;
            }
            ggml_build_forward_expand(out.gf, cur);
        }

        out.l_out[il] = cur;
        if (lin_w && il < (int) lin_w->size() && (*lin_w)[il]) {
            ggml_tensor * mm = ggml_mul_mat(ctx, (*lin_w)[il], cur); // [n_lin, n_tokens]
            out.lin = out.lin ? ggml_add(ctx, out.lin, mm) : mm;
            ggml_build_forward_expand(out.gf, out.lin);
        }
        if (with_grad_flags && il == perturb_layer) {
            // additive probe input for finite-difference validation of the backward pass
            out.perturb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
            ggml_set_name(out.perturb, "jlens_perturb");
            cur = ggml_add(ctx, cur, out.perturb);
        }
        inpL = cur;
    }

    if (with_head) {
        // full-model head: rms norm + output projection, [n_vocab, n_tokens]
        ggml_tensor * normed = rms_norm_mul(ctx, inpL, m.get("output_norm.weight"), hp.norm_eps);
        out.logits = ggml_mul_mat(ctx, m.get("output.weight"), normed);
        ggml_set_name(out.logits, "jlens_logits");
        ggml_build_forward_expand(out.gf, out.logits);
        ggml_set_output(out.logits);
    } else {
        out.logits = nullptr;
        ggml_build_forward_expand(out.gf, inpL);
    }
    return true;
}

bool jlens_build_forward_steer(const jlens_weights & m, int n_tokens, int steer_layer, jlens_steer_forward & out,
                               bool per_position) {
    const auto & hp = m.hparams;
    if (steer_layer < 0 || steer_layer >= hp.n_layer) {
        fprintf(stderr, "jlens_build_forward_steer: steer_layer out of range\n");
        return false;
    }

    const int    gsize    = hp.n_layer * 256;
    const int    n_tensors= hp.n_layer * 220;
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, true);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;

    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/true);

    out.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.tokens, "jlens_tokens");
    ggml_set_input(out.tokens);

    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_pos");
    ggml_set_input(out.pos);

    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(out.mask, "jlens_mask");
    ggml_set_input(out.mask);

    out.steer = per_position ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens)
                             : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
    ggml_set_name(out.steer, "jlens_steer");
    ggml_set_param(out.steer);

    ggml_tensor * inpL = ggml_get_rows(ctx, m.get("token_embd.weight"), out.tokens);
    out.l_out.resize(hp.n_layer, nullptr);
    for (int il = 0; il < hp.n_layer; ++il) {
        ggml_tensor * cur = glm_block(ctx, m, il, n_tokens, inpL, out.pos, out.mask, /*use_flash_attn=*/false);
        char name[64];
        snprintf(name, sizeof(name), "jlens_l_out_%d", il);
        ggml_set_name(cur, name);
        out.l_out[il] = cur;
        if (il == steer_layer) {
            cur = ggml_add(ctx, cur, out.steer); // broadcast over positions (or one slot per position)
        }
        inpL = cur;
    }

    ggml_tensor * normed = rms_norm_mul(ctx, inpL, m.get("output_norm.weight"), hp.norm_eps);
    out.logits = ggml_mul_mat(ctx, m.get("output.weight"), normed);
    ggml_set_name(out.logits, "jlens_logits");
    ggml_set_output(out.logits);

    out.labels = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out.logits->ne[0], n_tokens);
    ggml_set_name(out.labels, "jlens_labels");
    ggml_set_input(out.labels);

    out.loss = ggml_cross_entropy_loss(ctx, out.logits, out.labels);
    ggml_set_name(out.loss, "jlens_loss");
    ggml_set_output(out.loss);
    out.loss->flags |= GGML_TENSOR_FLAG_LOSS;
    ggml_build_forward_expand(out.gf, out.loss);
    return true;
}

ggml_cgraph * jlens_build_head(const jlens_weights & m, ggml_context * gctx, ggml_tensor ** x_in) {
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, m.hparams.n_embd, 1);
    ggml_set_name(x, "jlens_head_x");
    ggml_set_input(x);
    *x_in = x;

    ggml_tensor * normed = rms_norm_mul(gctx, x, m.get("output_norm.weight"), m.hparams.norm_eps);
    ggml_tensor * logits = ggml_mul_mat(gctx, m.get("output.weight"), normed);
    ggml_set_name(logits, "jlens_head_logits");
    ggml_set_output(logits);

    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 8, false);
    ggml_build_forward_expand(gf, logits);
    return gf;
}

// phase 1: ordinary forward with in-graph detach transforms named + marked as
// outputs: jlens_dt_<il>_rmsinv_<k> [1, n_tokens], jlens_dt_<il>_sig /
// jlens_dt_<il>_silu / jlens_dt_<il>_up [n_ff, n_tokens].
// dt_one/dt_eps: [1] f32 constant leaves (1.0, norm_eps) owned by the caller.
bool jlens_build_forward_dt(const jlens_weights & m, int n_tokens, jlens_forward & out,
                            ggml_tensor * dt_one, ggml_tensor * dt_eps) {
    const auto & hp = m.hparams;

    const int    gsize    = hp.n_layer * 112;  // in-graph transforms add ~27 nodes/layer (+2 with qk_norm_true)
    const int    n_tensors= hp.n_layer * 112;
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, false);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;

    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/false);

    out.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.tokens, "jlens_tokens");
    ggml_set_input(out.tokens);

    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_pos");
    ggml_set_input(out.pos);

    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(out.mask, "jlens_mask");
    ggml_set_input(out.mask);

    ggml_tensor * inpL = ggml_get_rows(ctx, m.get("token_embd.weight"), out.tokens);

    std::vector<ggml_tensor *> dt_src;
    dt_src.reserve(hp.n_layer * 6);
    out.l_out.resize(hp.n_layer, nullptr);

    for (int il = 0; il < hp.n_layer; ++il) {
        const size_t dt_before = dt_src.size();
        ggml_tensor * cur = glm_block(ctx, m, il, n_tokens, inpL, out.pos, out.mask,
                                      /*use_flash_attn=*/false, /*lrp=*/nullptr, &dt_src,
                                      dt_one, dt_eps);
        // dt outputs are side branches (not ancestors of the forward), so they
        // must be explicitly expanded into the graph
        for (size_t i = dt_before; i < dt_src.size(); ++i) {
            ggml_build_forward_expand(out.gf, dt_src[i]);
        }
        char name[64];
        snprintf(name, sizeof(name), "jlens_l_out_%d", il);
        ggml_set_name(cur, name);
        ggml_build_forward_expand(out.gf, cur);
        if (il == 0) ggml_set_output(cur); // pinned for the fitter's dt self-check
        out.l_out[il] = cur;
        inpL = cur;
    }
    return true; // no head: nothing reads the dt logits
}

// phase 2: LRP-structured graph (LN-rule + identity/half rule via detached leaves);
// ordinary autodiff over it yields the R-lens backward
bool jlens_build_forward_lrp(const jlens_weights & m, int n_tokens, jlens_lrp_forward & out) {
    const auto & hp = m.hparams;

    const int    gsize    = hp.n_layer * 320; // qk_norm_true adds ~8 forward and ~12 backward nodes per block
    const int    n_tensors= hp.n_layer * 300;
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, true);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;

    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/true);

    out.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.tokens, "jlens_tokens");
    ggml_set_input(out.tokens);

    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_pos");
    ggml_set_input(out.pos);

    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(out.mask, "jlens_mask");
    ggml_set_input(out.mask);

    ggml_tensor * inpL = ggml_get_rows(ctx, m.get("token_embd.weight"), out.tokens);

    // param-coverage hack (see jlens_build_forward)
    out.zero_pad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(out.zero_pad, "jlens_zero_pad");
    ggml_set_param(out.zero_pad);
    inpL = ggml_add(ctx, inpL, out.zero_pad);
    out.inp_embd = inpL;

    out.leaves.resize(hp.n_layer);
    out.l_out.resize(hp.n_layer, nullptr);
    out.l_mid.resize(hp.n_layer, nullptr);

    for (int il = 0; il < hp.n_layer; ++il) {
        jlens_lrp_leaves & lv = out.leaves[il];
        for (int k = 0; k < 4; ++k) {
            lv.rms_inv[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
            char name[64];
            snprintf(name, sizeof(name), "jlens_lrp_%d_rms_%d", il, k);
            ggml_set_name(lv.rms_inv[k], name);
            ggml_set_input(lv.rms_inv[k]);
        }
        lv.sig_up    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_ff, n_tokens);
        lv.silu_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_ff, n_tokens);
        char name[64];
        snprintf(name, sizeof(name), "jlens_lrp_%d_sigup", il); ggml_set_name(lv.sig_up,    name); ggml_set_input(lv.sig_up);
        snprintf(name, sizeof(name), "jlens_lrp_%d_silu",  il); ggml_set_name(lv.silu_gate, name); ggml_set_input(lv.silu_gate);
        const int64_t D = hp.n_embd_head;
        lv.qp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_tokens, hp.n_head);
        lv.kp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_tokens, hp.n_head_kv);
        lv.vt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_tokens, D, hp.n_head_kv);
        lv.P  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_tokens, n_tokens, hp.n_head);
        snprintf(name, sizeof(name), "jlens_lrp_%d_qp", il); ggml_set_name(lv.qp, name); ggml_set_input(lv.qp);
        snprintf(name, sizeof(name), "jlens_lrp_%d_kp", il); ggml_set_name(lv.kp, name); ggml_set_input(lv.kp);
        snprintf(name, sizeof(name), "jlens_lrp_%d_vt", il); ggml_set_name(lv.vt, name); ggml_set_input(lv.vt);
        snprintf(name, sizeof(name), "jlens_lrp_%d_P",  il); ggml_set_name(lv.P,  name); ggml_set_input(lv.P);
        if (hp.qk_norm_true) {
            lv.xhat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
            snprintf(name, sizeof(name), "jlens_lrp_%d_xhat", il); ggml_set_name(lv.xhat, name); ggml_set_input(lv.xhat);
        }

        ggml_tensor * cur = glm_block(ctx, m, il, n_tokens, inpL, out.pos, out.mask,
                                      /*use_flash_attn=*/false, &lv, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      &out.l_mid[il]);

        snprintf(name, sizeof(name), "jlens_l_out_%d", il);
        ggml_set_name(cur, name);
        if (il == (int) hp.n_layer - 1) {
            cur->flags |= GGML_TENSOR_FLAG_LOSS; // caller supplies the grad_accs seed
        }
        ggml_build_forward_expand(out.gf, cur);
        out.l_out[il] = cur;
        inpL = cur;
    }

    return true;
}

bool jlens_build_upper_chunk(const jlens_weights & m, int slot_layer, int64_t a, int n_tokens, int64_t n_kv, int n_rows,
                             bool now_mode, jlens_upper_chunk & out, int top_layer) {
    const auto & hp = m.hparams;
    if (top_layer < 0) top_layer = (int) hp.n_layer - 1;
    const bool head = top_layer == hp.n_layer - 1;
    if (slot_layer < -1 || slot_layer >= top_layer || top_layer >= hp.n_layer || (head && (n_rows < 1 || n_rows > n_tokens)) ||
        (!head && now_mode) || a + n_tokens > n_kv) {
        fprintf(stderr, "jlens_build_upper_chunk: bad arguments\n");
        return false;
    }
    const int n_up = top_layer - slot_layer;
    const int64_t D = hp.n_embd_head, Hkv = hp.n_head_kv;

    const int    gsize    = n_up * 512 + 256;
    const int    n_tensors= n_up * 400 + 64;
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, true);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;
    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/true);

    out.h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
    ggml_set_name(out.h, "jlens_chunk_h");
    ggml_set_param(out.h);

    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_chunk_pos");
    ggml_set_input(out.pos);

    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens);
    ggml_set_name(out.mask, "jlens_chunk_mask");
    ggml_set_input(out.mask);

    out.one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(out.one, "jlens_chunk_one");

    out.k_kv.assign(n_up, nullptr);
    out.l_out.clear();
    out.v_kv.assign(n_up, nullptr);
    out.dk_in.assign(n_up, nullptr);
    out.dv_in.assign(n_up, nullptr);
    std::vector<jlens_chunk_kv> ckv(n_up);

    ggml_tensor * inpL = out.h;
    for (int u = 0; u < n_up; ++u) {
        const int il = slot_layer + 1 + u;
        char name[64];
        out.k_kv[u] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, n_kv);
        out.v_kv[u] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, n_kv);
        snprintf(name, sizeof(name), "jlens_chunk_k_%d", il); ggml_set_name(out.k_kv[u], name);
        snprintf(name, sizeof(name), "jlens_chunk_v_%d", il); ggml_set_name(out.v_kv[u], name);
        if (!now_mode) {
            ggml_set_param(out.k_kv[u]);
            ggml_set_param(out.v_kv[u]);
        }
        ckv[u].now  = now_mode;
        ckv[u].a    = a;
        ckv[u].k_kv = out.k_kv[u];
        ckv[u].v_kv = out.v_kv[u];
        ckv[u].one  = out.one;
        inpL = glm_block(ctx, m, il, n_tokens, inpL, out.pos, out.mask, /*use_flash_attn=*/false,
                         nullptr, nullptr, nullptr, nullptr, &ckv[u]);
        out.l_out.push_back(inpL);
    }

    ggml_tensor * loss;
    if (head) {
        // next-token loss on the first n_rows positions, as a sum (cross_entropy_loss is the row mean)
        ggml_tensor * x = n_rows == n_tokens ? inpL : ggml_view_2d(ctx, inpL, hp.n_embd, n_rows, inpL->nb[1], 0);
        ggml_tensor * logits = ggml_mul_mat(ctx, m.get("output.weight"), rms_norm_mul(ctx, x, m.get("output_norm.weight"), hp.norm_eps));
        out.labels = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, logits->ne[0], n_rows);
        ggml_set_name(out.labels, "jlens_chunk_labels");
        ggml_set_input(out.labels);
        loss = ggml_scale(ctx, ggml_cross_entropy_loss(ctx, logits, out.labels), (float) n_rows);
    } else {
        // gradient of the loss at the top_layer output, from the layer group above: add <g_top, h_top>
        out.g_top = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
        ggml_set_name(out.g_top, "jlens_chunk_g_top");
        loss = ggml_sum(ctx, ggml_mul(ctx, inpL, out.g_top));
    }

    if (!now_mode) {
        // gradient that later chunks sent to this chunk's keys/values: add <dk_in, k> + <dv_in, v>
        for (int u = 0; u < n_up; ++u) {
            out.dk_in[u] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, n_tokens);
            out.dv_in[u] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, n_tokens);
            loss = ggml_add(ctx, loss, ggml_sum(ctx, ggml_mul(ctx, ckv[u].k_live, out.dk_in[u])));
            loss = ggml_add(ctx, loss, ggml_sum(ctx, ggml_mul(ctx, ckv[u].v_live, out.dv_in[u])));
        }
    }
    out.loss = loss;
    ggml_set_name(out.loss, "jlens_chunk_loss");
    ggml_set_output(out.loss);
    out.loss->flags |= GGML_TENSOR_FLAG_LOSS;
    ggml_build_forward_expand(out.gf, out.loss);
    return true;
}

bool jlens_build_chunk_forward(const jlens_weights & m, int64_t a, int n_tokens, int64_t n_kv, jlens_chunk_forward & out,
                               bool with_emb_add) {
    const auto & hp = m.hparams;
    if (a + n_tokens > n_kv) {
        fprintf(stderr, "jlens_build_chunk_forward: bad arguments\n");
        return false;
    }
    const int64_t D = hp.n_embd_head, Hkv = hp.n_head_kv;
    const int    gsize    = hp.n_layer * 96 + 64;
    const int    n_tensors= hp.n_layer * 96 + 64; // block ops + leaves + the caller's copy-out nodes
    const size_t ctx_size = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, false);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;
    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/false);

    out.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(out.tokens);
    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(out.pos);
    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens);
    ggml_set_input(out.mask);
    out.one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    out.k_kv.assign(hp.n_layer, nullptr);
    out.v_kv.assign(hp.n_layer, nullptr);
    out.k_live.assign(hp.n_layer, nullptr);
    out.v_live.assign(hp.n_layer, nullptr);
    out.l_out.assign(hp.n_layer, nullptr);

    ggml_tensor * inpL = ggml_get_rows(ctx, m.get("token_embd.weight"), out.tokens);
    if (with_emb_add) {
        out.emb_add = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
        inpL = ggml_add(ctx, inpL, out.emb_add);
    }
    out.emb = inpL;
    for (int il = 0; il < hp.n_layer; ++il) {
        out.k_kv[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, n_kv);
        out.v_kv[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, n_kv);
        jlens_chunk_kv ckv;
        ckv.a    = a;
        ckv.k_kv = out.k_kv[il];
        ckv.v_kv = out.v_kv[il];
        ckv.one  = out.one;
        inpL = glm_block(ctx, m, il, n_tokens, inpL, out.pos, out.mask, /*use_flash_attn=*/false,
                         nullptr, nullptr, nullptr, nullptr, &ckv);
        out.k_live[il] = ckv.k_live;
        out.v_live[il] = ckv.v_live;
        out.l_out[il]  = inpL;
    }
    return true;
}

// one GLM-4 block, primal and forward-mode tangent together (see jlens_build_forward_tangent). x: [n_embd, n];
// dx: [n_embd, n * nb]. The primal is the R-lens graph's forward (norms as x r w with r computed as its dt graph does).
static void glm_block_tangent(ggml_context * ctx, const jlens_weights & m, int il, int n, int nb, bool lrp,
                              ggml_tensor * x, ggml_tensor * dx, ggml_tensor * pos, ggml_tensor * pos_b,
                              ggml_tensor * mask, ggml_tensor * one, ggml_tensor * eps,
                              ggml_tensor ** y_out, ggml_tensor ** dy_out, ggml_tensor ** dmid_out) {
    const auto & hp = m.hparams;
    const int64_t n_embd    = hp.n_embd;
    const int64_t n_head    = hp.n_head;
    const int64_t n_head_kv = hp.n_head_kv;
    const int64_t D         = hp.n_embd_head;
    const int64_t n_ff      = hp.n_ff;
    const float   kq_scale  = 1.0f / sqrtf((float) D);

    // rms norm site: y = rms_norm(x) w (the op the R-lens dt graph uses, so the primal, and with it the point the map
    // is linearized at, is that graph's forward bit for bit); r = 1/sqrt(mean(x^2) + eps) as the dt graph computes it.
    // Tangent: LN-rule dx r w (r held constant), or the true derivative (dx r - x r^3 mean(x dx)) w. dqk (optional):
    // the true derivative as well, for the queries and keys under hparams.qk_norm_true (the LN-rule one in *dyp)
    auto norm = [&](ggml_tensor * xp, ggml_tensor * dxp, ggml_tensor * w, ggml_tensor ** yp, ggml_tensor ** dyp,
                    ggml_tensor ** dqk = nullptr) {
        ggml_tensor * r = ggml_div(ctx, one, ggml_sqrt(ctx, ggml_add(ctx, ggml_mean(ctx, ggml_sqr(ctx, xp)), eps))); // [1, n]
        *yp = ggml_mul(ctx, ggml_rms_norm(ctx, xp, hp.norm_eps), w);
        ggml_tensor * d = ggml_mul(ctx, dxp, r); // r tiles over the directions
        auto radial = [&](ggml_tensor * dd) {
            ggml_tensor * md = ggml_mean(ctx, ggml_mul(ctx, dxp, xp));        // [1, n nb]
            ggml_tensor * s  = ggml_mul(ctx, md, ggml_mul(ctx, ggml_mul(ctx, r, r), r));
            return ggml_sub(ctx, dd, ggml_mul(ctx, ggml_repeat(ctx, xp, dxp), s));
        };
        if (!lrp) d = radial(d);
        *dyp = ggml_mul(ctx, d, w);
        if (dqk) *dqk = lrp ? ggml_mul(ctx, radial(d), w) : *dyp;
    };
    // weight matmuls on tangents: an F16 activation operand sends ggml-cuda to cuBLAS (weights dequantized), and F32
    // precision makes that an f32-input GEMM (cublasSgemm; TF32 tensor-core math, which the fork's cuBLAS handles
    // enable, like the backward's out_prod). The default path (MMQ) rounds the activations to 8-bit blocks, which the
    // tangent's small differences do not survive: 2-7% relative noise by block 5-59 (linearity test), vs ~0.05% here
    // Each column (one position of one direction) is scaled to unit rms before the f16 cast and the scale is put back
    // on the output (the matmul is linear per column): tangents span orders of magnitude (xpos seeds add up over
    // positions) and overflow f16 otherwise. Columns that are exactly zero (positions before every seeded source)
    // stay zero through the tiny floor.
    ggml_tensor * tiny = ggml_scale(ctx, eps, 1e-25f);
    auto tmm = [&](ggml_tensor * w, ggml_tensor * t) {
        ggml_tensor * r = ggml_sqrt(ctx, ggml_add(ctx, ggml_mean(ctx, ggml_sqr(ctx, t)), tiny)); // [1, cols]
        ggml_tensor * y = ggml_mul_mat(ctx, w, ggml_cast(ctx, ggml_div(ctx, t, r), GGML_TYPE_F16));
        ggml_prec_set_acc(y, GGML_PREC_F32);
        return ggml_mul(ctx, y, r);
    };
    auto rope = [&](ggml_tensor * t, ggml_tensor * p) { // linear in t for fixed positions
        return ggml_rope_ext(ctx, t, p, nullptr, hp.n_rot, /*mode=*/0, hp.n_ctx_train, hp.rope_freq_base,
                             /*freq_scale=*/1.0f, /*ext_factor=*/0.0f, /*attn_factor=*/1.0f, 32.0f, 1.0f);
    };

    ggml_tensor * cur, * dcur, * dcur_qk = nullptr;
    norm(x, dx, m.blk("blk.%d.attn_norm.weight", il), &cur, &dcur, hp.qk_norm_true ? &dcur_qk : nullptr);
    if (!dcur_qk) dcur_qk = dcur;

    ggml_tensor * wq = m.blk("blk.%d.attn_q.weight", il), * wk = m.blk("blk.%d.attn_k.weight", il), * wv = m.blk("blk.%d.attn_v.weight", il);
    ggml_tensor * q  = rope(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, cur),  D, n_head,    n), pos);
    ggml_tensor * k  = rope(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, cur),  D, n_head_kv, n), pos);
    ggml_tensor * v  =      ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, cur),  D, n_head_kv, n);
    ggml_tensor * dq = rope(ggml_reshape_3d(ctx, tmm(wq, dcur_qk), D, n_head,    n * nb), pos_b);
    ggml_tensor * dk = rope(ggml_reshape_3d(ctx, tmm(wk, dcur_qk), D, n_head_kv, n * nb), pos_b);
    ggml_tensor * dv =      ggml_reshape_3d(ctx, tmm(wv, dcur), D, n_head_kv, n * nb);

    // primal attention, exactly as glm_block (same ops and views; GQA by the mul_mat head broadcast)
    ggml_tensor * qv = ggml_permute(ctx, q, 0, 2, 1, 3);                  // [D, n, H] view
    ggml_tensor * qp = ggml_cont(ctx, qv);                                // contiguous copy for the tangent's q . dk
    ggml_tensor * kp = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [D, n, Hkv]
    ggml_tensor * kq = ggml_mul_mat(ctx, kp, qv);                         // [n_kv, n_q, H]
    ggml_prec_set_acc(kq, GGML_PREC_F32);
    ggml_tensor * P  = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [n_kv, D, Hkv]
    ggml_tensor * kqv = ggml_mul_mat(ctx, vt, P);                         // [D, n_q, H]
    kqv = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)), n_embd, n);

    // its tangent (true derivative): ds = scale (k . dq + dk . q), dP = P (ds - sum_kv P ds), d(out) = v dP + dv P
    ggml_tensor * dqp = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, dq, D, n_head, n, nb), 0, 2, 1, 3)); // [D, n, H, nb]
    ggml_tensor * dke = gqa_expand(ctx, dk, n_head);                                                               // [D, H, n nb]
    ggml_tensor * dkp = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, dke, D, n_head, n, nb), 0, 2, 1, 3)); // [D, n, H, nb]
    ggml_tensor * ds1 = ggml_mul_mat(ctx, kp, dqp);                                            // [n_kv, n_q, H, nb]
    ggml_tensor * ds2 = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, qp, dkp), 1, 0, 2, 3)); // [n_kv, n_q, H, nb]
    ggml_prec_set_acc(ds1, GGML_PREC_F32);
    ggml_tensor * ds  = ggml_scale(ctx, ggml_add(ctx, ds1, ds2), kq_scale);
    ggml_tensor * dP  = ggml_mul(ctx, ggml_sub(ctx, ds, ggml_sum_rows(ctx, ggml_mul(ctx, ds, P))), P);
    ggml_tensor * dvt = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, dv, D, n_head_kv, n, nb), 1, 2, 0, 3)); // [n_kv, D, Hkv, nb]
    ggml_tensor * dkqv = ggml_add(ctx, ggml_mul_mat(ctx, vt, dP), ggml_mul_mat(ctx, dvt, ggml_repeat(ctx, P, dP))); // [D, n_q, H, nb]
    dkqv = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, dkqv, 0, 2, 1, 3)), n_embd, n * nb);

    ggml_tensor * wo = m.blk("blk.%d.attn_output.weight", il);
    cur  = ggml_mul_mat(ctx, wo, kqv);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    dcur = tmm(wo, dkqv);

    // post-attention norm, residual
    ggml_tensor * a, * da;
    norm(cur, dcur, m.blk("blk.%d.post_attention_norm.weight", il), &a, &da);
    ggml_tensor * ffn_inp = ggml_add(ctx, a, x);
    ggml_tensor * dffn    = ggml_add(ctx, da, dx);
    *dmid_out = dffn;

    // MLP: gate|up, swiglu, down
    norm(ffn_inp, dffn, m.blk("blk.%d.ffn_norm.weight", il), &cur, &dcur);
    ggml_tensor * wu = m.blk("blk.%d.ffn_up.weight", il);
    ggml_tensor * up_out  = ggml_mul_mat(ctx, wu, cur);   // [2 n_ff, n]
    ggml_tensor * dup_out = tmm(wu, dcur);                // [2 n_ff, n nb]
    ggml_tensor * gate  = ggml_cont(ctx, ggml_view_2d(ctx, up_out,  n_ff, n,      up_out->nb[1],  0));
    ggml_tensor * up    = ggml_cont(ctx, ggml_view_2d(ctx, up_out,  n_ff, n,      up_out->nb[1],  n_ff * up_out->nb[0]));
    ggml_tensor * dgate = ggml_cont(ctx, ggml_view_2d(ctx, dup_out, n_ff, n * nb, dup_out->nb[1], 0));
    ggml_tensor * dup   = ggml_cont(ctx, ggml_view_2d(ctx, dup_out, n_ff, n * nb, dup_out->nb[1], n_ff * dup_out->nb[0]));
    ggml_tensor * sig  = ggml_sigmoid(ctx, gate);
    ggml_tensor * silu = ggml_silu(ctx, gate);
    cur = ggml_swiglu_split(ctx, gate, up);
    if (lrp) {
        // identity + half rule (the R-lens graph's 0.5 g (sig up)_detached + 0.5 silu_detached u): the transpose of
        // its backward dg = 0.5 dy sig up, du = 0.5 dy silu
        dcur = ggml_add(ctx, ggml_scale(ctx, ggml_mul(ctx, ggml_mul(ctx, dgate, sig), up), 0.5f),
                             ggml_scale(ctx, ggml_mul(ctx, dup, silu), 0.5f));
    } else {
        // d(silu(g) u) = silu'(g) u dg + silu(g) du, silu' = sig + silu - silu sig
        ggml_tensor * dsilu = ggml_add(ctx, sig, ggml_sub(ctx, silu, ggml_mul(ctx, silu, sig)));
        dcur = ggml_add(ctx, ggml_mul(ctx, ggml_mul(ctx, dgate, dsilu), up), ggml_mul(ctx, dup, silu));
    }
    ggml_tensor * wd = m.blk("blk.%d.ffn_down.weight", il);
    cur  = ggml_mul_mat(ctx, wd, cur);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    dcur = tmm(wd, dcur);

    // post-MLP norm, residual
    norm(cur, dcur, m.blk("blk.%d.post_ffw_norm.weight", il), &a, &da);
    *y_out  = ggml_add(ctx, a, ffn_inp);
    *dy_out = ggml_add(ctx, da, dffn);
}

// adjoint of one LRP block (glm_block with lrp leaves, i.e. the transpose of glm_block_tangent's LRP map) on n_batch
// cotangents gy [n_embd, nl nb] at the block output, carried only at the live positions [a, a + nl) of the n-token
// window: a cotangent at an earlier position only flows to positions before it, so the positions before the first
// seeded one never feed back (they enter as context, through the leaves), and none reaches the positions after the last.
// Gives the cotangent at the block input (gx) and at its MLP input (gmid); mlp_only stops after gmid. Every
// coefficient is a leaf.
static void glm_block_adjoint(ggml_context * ctx, const jlens_weights & m, int il, int n, int a, int nl, int nb,
                              const jlens_lrp_leaves & lv, ggml_tensor * gy, ggml_tensor * pos_b, bool mlp_only,
                              bool f16, const jlens_wT * wT, ggml_tensor ** gx_out, ggml_tensor ** gmid_out) {
    const auto & hp = m.hparams;
    const int64_t n_embd = hp.n_embd, H = hp.n_head, Hkv = hp.n_head_kv, D = hp.n_embd_head, n_ff = hp.n_ff;
    const int64_t G = H / Hkv; // q heads per kv head; q head h = h' G + g uses kv head h' (the mul_mat broadcast)
    const float kq_scale = 1.0f / sqrtf((float) D);
    const int64_t cols = (int64_t) nl * nb;
    // a [rows, n] leaf at the live positions: [rows, nl] (a contiguous column range)
    auto live = [&](ggml_tensor * t) { return ggml_view_2d(ctx, t, t->ne[0], nl, t->nb[1], (size_t) a * t->nb[1]); };
    // W^T g for a weight W [in, out] (ggml order): what the MUL_MAT backward computes, out_prod(W, g^T) [in, cols].
    // f16: each column (one position of one direction) scaled to unit rms and cast to F16, the scale put back on the
    // output (the product is linear per column), so ggml-cuda's out_prod runs an F16 tensor-core GEMM with F32
    // accumulation (2x the TF32 rate on consumer Ampere, same mantissa) and nothing overflows; all-zero columns stay
    // zero through the floor
    auto colrms = [&](ggml_tensor * g) { return ggml_sqrt(ctx, ggml_scale_bias(ctx, ggml_mean(ctx, ggml_sqr(ctx, g)), 1.0f, 1e-30f)); };
    // with wT, the transposed copy as a plain mul_mat (MMQ quantizes the activations per 32-block itself)
    auto wt = [&](ggml_tensor * w, ggml_tensor * g) {
        if (wT) {
            ggml_tensor * t = w == m.blk("blk.%d.attn_q.weight", il) ? wT->q : w == m.blk("blk.%d.attn_k.weight", il) ? wT->k :
                              w == m.blk("blk.%d.attn_v.weight", il) ? wT->v : wT->o;
            return ggml_mul_mat(ctx, t, g);
        }
        if (!f16) return ggml_out_prod(ctx, w, ggml_transpose(ctx, g));
        ggml_tensor * r = colrms(g); // [1, cols]
        ggml_tensor * h16 = ggml_cast(ctx, ggml_div(ctx, g, r), GGML_TYPE_F16);
        return ggml_mul(ctx, ggml_out_prod(ctx, w, ggml_transpose(ctx, h16)), r);
    };
    // LN-rule norm site k (y = x r w, r a leaf) is its own adjoint; r [1, nl] tiles over the directions
    auto nrm = [&](ggml_tensor * g, int k, const char * wname) {
        return ggml_mul(ctx, ggml_mul(ctx, g, live(lv.rms_inv[k])), m.blk(wname, il));
    };

    // MLP: y = ffn_inp + norm3(W_down (0.5 gate sig_up + 0.5 silu up)), gate | up = W_up norm2(ffn_inp)
    ggml_tensor * c = nrm(gy, 3, "blk.%d.post_ffw_norm.weight");
    ggml_tensor * wd = m.blk("blk.%d.ffn_down.weight", il);
    ggml_tensor * wu = m.blk("blk.%d.ffn_up.weight", il);
    ggml_tensor * wgate = ggml_view_2d(ctx, wu, wu->ne[0], n_ff, wu->nb[1], 0);
    ggml_tensor * wup   = ggml_view_2d(ctx, wu, wu->ne[0], n_ff, wu->nb[1], n_ff * wu->nb[1]);
    ggml_tensor * sig_up = live(lv.sig_up), * silu = live(lv.silu_gate);
    if (wT) {
        ggml_tensor * h = ggml_mul_mat(ctx, wT->down, c);                               // [n_ff, cols]
        c = ggml_add(ctx, ggml_mul_mat(ctx, wT->gate, ggml_mul(ctx, h, sig_up)), ggml_mul_mat(ctx, wT->up, ggml_mul(ctx, h, silu)));
        c = ggml_scale(ctx, c, 0.5f);
    } else if (f16) {
        // the [n_ff, cols] tensors dominate the elementwise traffic, so they get no scaling passes of their own:
        // W_down^T (c / r) is O(1) per column, its products with the sig_up / silu leaves go to F16 as they are, and
        // c's column scale r (with the rule's 0.5) goes back on at the end
        ggml_tensor * r = colrms(c);
        ggml_tensor * o = ggml_out_prod(ctx, wd, ggml_transpose(ctx, ggml_cast(ctx, ggml_div(ctx, c, r), GGML_TYPE_F16)));
        ggml_tensor * gg = ggml_cast(ctx, ggml_mul(ctx, o, sig_up), GGML_TYPE_F16);
        ggml_tensor * gu = ggml_cast(ctx, ggml_mul(ctx, o, silu),   GGML_TYPE_F16);
        c = ggml_add(ctx, ggml_out_prod(ctx, wgate, ggml_transpose(ctx, gg)), ggml_out_prod(ctx, wup, ggml_transpose(ctx, gu)));
        c = ggml_mul(ctx, c, ggml_scale(ctx, r, 0.5f));                                // [n_embd, cols]
    } else {
        ggml_tensor * h = wt(wd, c);                                                    // [n_ff, cols]
        ggml_tensor * gg = ggml_scale(ctx, ggml_mul(ctx, h, sig_up), 0.5f);
        ggml_tensor * gu = ggml_scale(ctx, ggml_mul(ctx, h, silu),   0.5f);
        c = ggml_add(ctx, wt(wgate, gg), wt(wup, gu));
    }
    ggml_tensor * gmid = ggml_add(ctx, gy, nrm(c, 2, "blk.%d.ffn_norm.weight"));
    *gmid_out = gmid;
    *gx_out = nullptr;
    if (mlp_only) return;

    // attention: ffn_inp = x + norm1(W_o merge(vt P + (vt - vt_d) P_d)), P = P_d + (s - sum_kv P_d s) P_d,
    // s = scale (kp_d . (q - q_d) + (k - k_d) . qp_d), q | k | v = W_q | W_k | W_v norm0(x) (q, k roped).
    // Queries and the k / v cotangents at the live positions; the sums over keys run over the whole window
    c = nrm(gmid, 1, "blk.%d.post_attention_norm.weight");
    ggml_tensor * go = wt(m.blk("blk.%d.attn_output.weight", il), c);                   // [n_embd, cols] = [D, H, nl, nb]
    go = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, go, D, H, nl, nb), 0, 2, 1, 3)); // [D, nl q, H, nb]
    ggml_tensor * P  = lv.P;                                                            // [n kv, n q, H]
    ggml_tensor * Pq = ggml_cont(ctx, ggml_view_3d(ctx, P, n, nl, H, P->nb[1], P->nb[2], (size_t) a * P->nb[1]));                    // [n, nl, H]
    ggml_tensor * Pl = ggml_cont(ctx, ggml_view_3d(ctx, P, nl, nl, H, P->nb[1], P->nb[2], (size_t) a * (P->nb[0] + P->nb[1])));      // [nl, nl, H]

    // through kqv = vt_d P + dvt P_d: gP = v_d . go (per head, all keys), gvt = sum over q and the group's heads of P_d go
    ggml_tensor * vp  = ggml_cont(ctx, ggml_transpose(ctx, lv.vt));                     // [D, n kv, Hkv]
    ggml_tensor * gP  = ggml_mul_mat(ctx, vp, go);                                      // [n kv, nl q, H, nb]
    // (q, g) as one contraction index c = q + nl g: P_d [nl kv, nl G, Hkv], go [D, nl G, Hkv, nb]
    ggml_tensor * PT  = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, Pl, nl, (int64_t) nl * G, Hkv)));     // [nl G, nl kv, Hkv]
    ggml_tensor * goT = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_4d(ctx, go, D, (int64_t) nl * G, Hkv, nb)));  // [nl G, D, Hkv, nb]
    ggml_tensor * gvt = ggml_mul_mat(ctx, PT, goT);                                     // [nl kv, D, Hkv, nb]
    // vt = permute(v [D, Hkv, n], 1, 2, 0, 3): back to [D, Hkv, nl, nb]
    ggml_tensor * gv  = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, gvt, 2, 0, 1, 3)), D * Hkv, cols);

    // through P: the linearized softmax is symmetric, gs = P_d (gP - sum_kv P_d gP) (zero where masked)
    ggml_tensor * gs = ggml_mul(ctx, ggml_sub(ctx, gP, ggml_sum_rows(ctx, ggml_mul(ctx, gP, Pq))), Pq);
    gs = ggml_scale(ctx, gs, kq_scale);                                                 // [n kv, nl q, H, nb]
    // through s: gq = kp_d gs (per head, all keys), gk = sum over q and the group's heads of qp_d gs (live keys)
    ggml_tensor * kpT = ggml_cont(ctx, ggml_transpose(ctx, lv.kp));                     // [n kv, D, Hkv]
    ggml_tensor * gqp = ggml_mul_mat(ctx, kpT, gs);                                     // [D, nl q, H, nb]
    ggml_tensor * qp  = lv.qp;                                                          // [D, n q, H]
    ggml_tensor * ql  = ggml_cont(ctx, ggml_view_3d(ctx, qp, D, nl, H, qp->nb[1], qp->nb[2], (size_t) a * qp->nb[1]));   // [D, nl, H]
    ggml_tensor * qpT = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, ql, D, (int64_t) nl * G, Hkv)));        // [nl G, D, Hkv]
    ggml_tensor * gsl = ggml_cont(ctx, ggml_view_4d(ctx, gs, nl, nl, H, nb, gs->nb[1], gs->nb[2], gs->nb[3], (size_t) a * gs->nb[0])); // live keys
    ggml_tensor * gsT = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_4d(ctx, gsl, nl, (int64_t) nl * G, Hkv, nb))); // [nl G, nl kv, Hkv, nb]
    ggml_tensor * gkp = ggml_mul_mat(ctx, qpT, gsT);                                    // [D, nl kv, Hkv, nb]

    // qp / kp = permute(q / k, 0, 2, 1, 3), then the rope adjoint (inverse rotation) at each column's position
    auto rope_back = [&](ggml_tensor * t) {
        return ggml_rope_ext_back(ctx, t, pos_b, nullptr, hp.n_rot, /*mode=*/0, hp.n_ctx_train, hp.rope_freq_base,
                                  /*freq_scale=*/1.0f, /*ext_factor=*/0.0f, /*attn_factor=*/1.0f, 32.0f, 1.0f);
    };
    ggml_tensor * gq = rope_back(ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, gqp, 0, 2, 1, 3)), D, H,   cols));
    ggml_tensor * gk = rope_back(ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, gkp, 0, 2, 1, 3)), D, Hkv, cols));
    ggml_tensor * cqk = ggml_add(ctx, wt(m.blk("blk.%d.attn_q.weight", il), ggml_reshape_2d(ctx, gq, n_embd, cols)),
                                      wt(m.blk("blk.%d.attn_k.weight", il), ggml_reshape_2d(ctx, gk, D * Hkv, cols)));
    ggml_tensor * cv  = wt(m.blk("blk.%d.attn_v.weight", il), gv);
    if (!hp.qk_norm_true) {
        *gx_out = ggml_add(ctx, gmid, nrm(ggml_add(ctx, cqk, cv), 0, "blk.%d.attn_norm.weight"));
        return;
    }
    // queries and keys through the norm's true derivative (self-adjoint): r (gw - xhat mean(xhat gw)), gw = g w;
    // values through the LN rule
    GGML_ASSERT(lv.xhat);
    ggml_tensor * xh = live(lv.xhat);                                                   // [n_embd, nl], tiles over directions
    ggml_tensor * gw = ggml_mul(ctx, cqk, m.blk("blk.%d.attn_norm.weight", il));
    ggml_tensor * mg = ggml_mean(ctx, ggml_mul(ctx, gw, xh));                           // [1, cols]
    ggml_tensor * gqk = ggml_mul(ctx, ggml_sub(ctx, gw, ggml_mul(ctx, ggml_repeat(ctx, xh, gw), mg)), live(lv.rms_inv[0]));
    *gx_out = ggml_add(ctx, ggml_add(ctx, gmid, nrm(cv, 0, "blk.%d.attn_norm.weight")), gqk);
}

bool jlens_build_adjoint(const jlens_weights & m, int n_tokens, int n_batch, int target, jlens_adjoint & out,
                         ggml_tensor * sel, bool mid, bool f16, int skip_first, const std::vector<jlens_wT> * wT) {
    const auto & hp = m.hparams;
    if (n_batch < 1 || target < 0 || target >= hp.n_layer || skip_first < 0 || skip_first > n_tokens - 2) return false;
    const int a = skip_first, nl = n_tokens - 1 - skip_first; // the live positions
    out.first = a;
    out.n_live = nl;
    const int    gsize     = (target + 1) * 176 + 64; // ~75 nodes per block (+40 with f16, +10 qk_norm_true), plus the reductions
    const int    n_tensors = (target + 1) * 192 + 64;
    const size_t ctx_size  = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, false);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;
    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/false);

    const int64_t cols = (int64_t) nl * n_batch;
    out.pos_b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cols);
    ggml_set_name(out.pos_b, "jlens_adj_pos_b");
    ggml_set_input(out.pos_b);
    out.seed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, cols);
    ggml_set_name(out.seed, "jlens_adj_seed");
    ggml_set_input(out.seed);

    out.leaves.resize(target + 1);
    for (int il = 0; il <= target; ++il) {
        jlens_lrp_leaves & lv = out.leaves[il];
        char name[64];
        for (int k = 0; k < 4; ++k) {
            lv.rms_inv[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
            snprintf(name, sizeof(name), "jlens_adj_%d_rms_%d", il, k); ggml_set_name(lv.rms_inv[k], name); ggml_set_input(lv.rms_inv[k]);
        }
        const int64_t D = hp.n_embd_head;
        lv.sig_up    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_ff, n_tokens);
        lv.silu_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_ff, n_tokens);
        lv.qp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_tokens, hp.n_head);
        lv.kp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_tokens, hp.n_head_kv);
        lv.vt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_tokens, D, hp.n_head_kv);
        lv.P  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_tokens, n_tokens, hp.n_head);
        ggml_tensor * lat[6] = { lv.sig_up, lv.silu_gate, lv.qp, lv.kp, lv.vt, lv.P };
        const char *  suf[6] = { "sigup", "silu", "qp", "kp", "vt", "P" };
        for (int k = 0; k < 6; ++k) {
            snprintf(name, sizeof(name), "jlens_adj_%d_%s", il, suf[k]); ggml_set_name(lat[k], name); ggml_set_input(lat[k]);
        }
        if (hp.qk_norm_true) {
            lv.xhat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
            snprintf(name, sizeof(name), "jlens_adj_%d_xhat", il); ggml_set_name(lv.xhat, name); ggml_set_input(lv.xhat);
        }
    }

    out.u_out.assign(target + 1, nullptr);
    out.u_mid.assign(target + 1, nullptr);
    out.red_out.assign(target + 1, nullptr);
    out.red_mid.assign(target + 1, nullptr);
    auto emit = [&](std::vector<ggml_tensor *> & u, std::vector<ggml_tensor *> & red, int il, ggml_tensor * t,
                    bool keep) {
        u[il] = t;
        if (!sel || keep) ggml_set_output(t);
        ggml_build_forward_expand(out.gf, t);
        if (sel) {
            ggml_tensor * r = ggml_out_prod(ctx, t, sel);
            ggml_set_output(r);
            ggml_build_forward_expand(out.gf, r);
            red[il] = r;
        }
    };
    ggml_tensor * g = out.seed;
    emit(out.u_out, out.red_out, target, g, true);
    for (int il = target; il >= 0; --il) {
        if (il == 0 && !mid) break; // block 0's output is the last site; its input is no lens site
        ggml_tensor * gx = nullptr, * gmid = nullptr;
        glm_block_adjoint(ctx, m, il, n_tokens, a, nl, n_batch, out.leaves[il], g, out.pos_b, /*mlp_only=*/il == 0, f16,
                          wT ? &(*wT)[il] : nullptr, &gx, &gmid);
        char name[64];
        snprintf(name, sizeof(name), "jlens_adj_mid_%d", il);
        ggml_set_name(gmid, name);
        if (mid) emit(out.u_mid, out.red_mid, il, gmid, false);
        if (il == 0) break;
        snprintf(name, sizeof(name), "jlens_adj_out_%d", il - 1);
        ggml_set_name(gx, name);
        emit(out.u_out, out.red_out, il - 1, gx, il - 1 == 0);
        g = gx;
    }
    return true;
}

bool jlens_build_forward_tangent(const jlens_weights & m, int n_tokens, int n_batch, bool lrp,
                                 ggml_tensor * one, ggml_tensor * eps, jlens_tangent_forward & out,
                                 ggml_tensor * sel, bool reduce_mid, int n_blocks) {
    const auto & hp = m.hparams;
    if (n_batch < 1) return false;
    const int    gsize     = hp.n_layer * 336; // ~180 nodes per block with the LN-rule, ~210 with true norm derivatives,
    const int    n_tensors = hp.n_layer * 336; // and room for a caller's per-block reductions
    const size_t ctx_size  = (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, false);
    struct ggml_init_params iparams = { ctx_size, nullptr, /*no_alloc=*/true };
    out.gctx = ggml_init(iparams);
    ggml_context * ctx = out.gctx;
    out.gf = ggml_new_graph_custom(ctx, gsize, /*grads=*/false);

    out.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.tokens, "jlens_tokens");
    ggml_set_input(out.tokens);
    out.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out.pos, "jlens_pos");
    ggml_set_input(out.pos);
    out.pos_b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_tokens * n_batch);
    ggml_set_name(out.pos_b, "jlens_pos_b");
    ggml_set_input(out.pos_b);
    out.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(out.mask, "jlens_mask");
    ggml_set_input(out.mask);
    out.dembd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, (int64_t) n_tokens * n_batch);
    ggml_set_name(out.dembd, "jlens_dembd");
    ggml_set_input(out.dembd);

    ggml_tensor * x  = ggml_get_rows(ctx, m.get("token_embd.weight"), out.tokens); // [n_embd, n_tokens]
    ggml_tensor * dx = out.dembd;
    if (n_blocks < 0 || n_blocks > hp.n_layer) n_blocks = (int) hp.n_layer;
    out.dl_out.resize(n_blocks, nullptr);
    out.dl_mid.resize(n_blocks, nullptr);
    for (int il = 0; il < n_blocks; ++il) {
        ggml_tensor * y, * dy, * dmid;
        glm_block_tangent(ctx, m, il, n_tokens, n_batch, lrp, x, dx, out.pos, out.pos_b, out.mask, one, eps, &y, &dy,
                          &dmid);
        char name[64];
        snprintf(name, sizeof(name), "jlens_dl_out_%d", il);
        ggml_set_name(dy, name);
        if (!sel) ggml_set_output(dy);
        ggml_build_forward_expand(out.gf, dy);
        snprintf(name, sizeof(name), "jlens_dl_mid_%d", il);
        ggml_set_name(dmid, name);
        out.dl_out[il] = dy;
        out.dl_mid[il] = dmid;
        if (sel) {
            ggml_tensor * r = ggml_out_prod(ctx, dy, sel);
            ggml_set_output(r);
            ggml_build_forward_expand(out.gf, r);
            out.red_out.push_back(r);
            if (reduce_mid) {
                r = ggml_out_prod(ctx, dmid, sel);
                ggml_set_output(r);
                ggml_build_forward_expand(out.gf, r);
                out.red_mid.push_back(r);
            }
        }
        x  = y;
        dx = dy;
    }
    return true;
}
