"""
Triton implementation for FlashInfer fused MoE (DeepSeek-V3/R1 style routing).

This file keeps only the latest multi-expert two-stage Triton implementation
(GEMM1+SwiGLU, then GEMM2+accumulation) that achieved the best speedup.
"""

import os
import torch
import triton
import triton.language as tl


HIDDEN_SIZE = 7168
INTERMEDIATE_SIZE = 2048
NUM_EXPERTS_GLOBAL = 256
NUM_LOCAL_EXPERTS = 32
TOP_K = 8
N_GROUP = 8
TOPK_GROUP = 4
BLOCK = 128
NUM_H_BLOCKS = HIDDEN_SIZE // BLOCK
NUM_I_BLOCKS = INTERMEDIATE_SIZE // BLOCK
MAX_TK_CHUNK = 2048
COUNT_BLOCK_M = 64
ROUTING_BLOCK_M = 16
LONGSEQ_THRESHOLD = 8192


@triton.jit
def _moe_routing_topk(
    logits_ptr: tl.pointer_type(tl.float32),       # [T, E]
    bias_ptr: tl.pointer_type(tl.float32),         # [E]
    topk_idx_ptr: tl.pointer_type(tl.int32),       # [T, TOP_K]
    topk_w_ptr: tl.pointer_type(tl.float32),       # [T, TOP_K]
    T,
    stride_logits_t, stride_logits_e,
    stride_bias_e,
    stride_idx_t, stride_idx_k,
    stride_w_t, stride_w_k,
    routed_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < T


    offs_e = tl.arange(0, BLOCK_E)
    logits_ptrs = logits_ptr + offs_m[:, None] * stride_logits_t + offs_e[None, :] * stride_logits_e
    logits = tl.load(logits_ptrs, mask=mask_m[:, None], other=-float("inf"), cache_modifier=".cg")

    s = tl.sigmoid(logits)
    bias = tl.load(bias_ptr + offs_e * stride_bias_e)
    s_with_bias = s + bias[None, :]

    # group top-2 scores from already loaded activations (avoid reloading logits)
    ng = tl.arange(0, N_GROUP)
    group_id = offs_e // GROUP_SIZE
    group_scores = tl.zeros((BLOCK_M, N_GROUP), dtype=tl.float32)
    for g in range(0, N_GROUP):
        in_group = group_id == g
        vals = tl.where(in_group[None, :], s_with_bias, -float("inf"))
        max1 = tl.max(vals, axis=1)
        idx1 = tl.argmax(vals, axis=1)
        mask1 = offs_e[None, :] == idx1[:, None]
        vals2 = tl.where(mask1, -float("inf"), vals)
        max2 = tl.max(vals2, axis=1)
        score = max1 + max2
        group_scores += score[:, None] * (ng[None, :] == g)

    # top-k groups (store group indices)
    k_idx_g = tl.arange(0, TOPK_GROUP)
    group_idx = tl.zeros((BLOCK_M, TOPK_GROUP), dtype=tl.int32)
    gs = group_scores
    for k in range(0, TOPK_GROUP):
        g_idx = tl.argmax(gs, axis=1)
        mask_g = ng[None, :] == g_idx[:, None]
        group_idx += g_idx[:, None] * (k_idx_g[None, :] == k)
        gs = tl.where(mask_g, -float("inf"), gs)

    # prune experts by group indices
    group_idx_b = group_idx[:, None, :]
    group_id_b = group_id[None, :, None]
    mask_e = tl.sum(group_idx_b == group_id_b, axis=2).to(tl.int1)
    s_pruned = tl.where(mask_e, s_with_bias, -float("inf"))

    # top-k experts
    k_idx = tl.arange(0, TOP_K)
    topk_idx = tl.zeros((BLOCK_M, TOP_K), dtype=tl.int32)
    topk_s = tl.zeros((BLOCK_M, TOP_K), dtype=tl.float32)
    for k in range(0, TOP_K):
        idx = tl.argmax(s_pruned, axis=1)
        one_hot = offs_e[None, :] == idx[:, None]
        s_val = tl.sum(s * one_hot, axis=1)
        topk_idx += idx[:, None] * (k_idx[None, :] == k)
        topk_s += s_val[:, None] * (k_idx[None, :] == k)
        s_pruned = tl.where(one_hot, -float("inf"), s_pruned)

    sum_s = tl.sum(topk_s, axis=1)
    denom = sum_s[:, None] + 1.0e-20
    weights = topk_s / denom * routed_scale

    out_idx_ptrs = topk_idx_ptr + offs_m[:, None] * stride_idx_t + k_idx[None, :] * stride_idx_k
    out_w_ptrs = topk_w_ptr + offs_m[:, None] * stride_w_t + k_idx[None, :] * stride_w_k
    tl.store(out_idx_ptrs, topk_idx, mask=mask_m[:, None])
    tl.store(out_w_ptrs, weights, mask=mask_m[:, None])


@triton.jit
def _moe_count_tokens(
    topk_idx_ptr: tl.pointer_type(tl.int32),       # [T, TOP_K]
    counts_ptr: tl.pointer_type(tl.int32),         # [E_local]
    T,
    stride_idx_t, stride_idx_k,
    local_start,
    BLOCK_M: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < T

    for k in range(0, TOP_K):
        idx = tl.load(topk_idx_ptr + offs_m * stride_idx_t + k * stride_idx_k, mask=mask_m, other=-1)
        le = idx - local_start
        mask = mask_m & (le >= 0) & (le < NUM_LOCAL_EXPERTS)
        tl.atomic_add(counts_ptr + le, 1, mask=mask)


@triton.jit
def _moe_scatter_tokens(
    topk_idx_ptr: tl.pointer_type(tl.int32),       # [T, TOP_K]
    topk_w_ptr: tl.pointer_type(tl.float32),       # [T, TOP_K]
    tok_out_ptr: tl.pointer_type(tl.int32),        # [E_local, max_Tk]
    w_out_ptr: tl.pointer_type(tl.float32),        # [E_local, max_Tk]
    write_ptr: tl.pointer_type(tl.int32),          # [E_local]
    T,
    stride_idx_t, stride_idx_k,
    stride_w_t, stride_w_k,
    stride_tok_e, stride_tok_t,
    stride_wtok_e, stride_wtok_t,
    local_start,
    max_Tk,
    BLOCK_M: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < T

    for k in range(0, TOP_K):
        idx = tl.load(topk_idx_ptr + offs_m * stride_idx_t + k * stride_idx_k, mask=mask_m, other=-1)
        w = tl.load(topk_w_ptr + offs_m * stride_w_t + k * stride_w_k, mask=mask_m, other=0.0)
        le = idx - local_start
        mask = mask_m & (le >= 0) & (le < NUM_LOCAL_EXPERTS)
        pos = tl.atomic_add(write_ptr + le, 1, mask=mask)
        out_pos = pos
        mask2 = mask & (out_pos < max_Tk)
        tok_ptrs = tok_out_ptr + le * stride_tok_e + out_pos * stride_tok_t
        w_ptrs = w_out_ptr + le * stride_wtok_e + out_pos * stride_wtok_t
        tl.store(tok_ptrs, offs_m, mask=mask2)
        tl.store(w_ptrs, w, mask=mask2)


@triton.jit
def _moe_le_gemm1_swiglu(
    a_fp8_ptr: tl.pointer_type(tl.float8e4nv),     # [T, H]
    a_scale_ptr: tl.pointer_type(tl.float32),      # [T, H_blocks]
    T, H, I,
    tok_idx_ptr: tl.pointer_type(tl.int32),        # [E_active, max_Tk]
    max_Tk,
    expert_idx_ptr: tl.pointer_type(tl.int32),     # [E_active]
    w13_ptr: tl.pointer_type(tl.float8e4nv),       # [E_local, 2I, H]
    s13_ptr: tl.pointer_type(tl.float32),          # [E_local, num_gemm1_out_blocks, num_hidden_blocks]
    c_ptr: tl.pointer_type(tl.float32),            # [E_active, max_Tk, I]
    stride_a_t, stride_a_h,
    stride_a_scale_t, stride_a_scale_hb,
    stride_tok_e, stride_tok_t,
    stride_exp_e,
    stride_w13_e, stride_w13_o, stride_w13_h,
    stride_s13_e, stride_s13_o, stride_s13_hb,
    stride_c_e, stride_c_t, stride_c_i,
    NUM_H_BLOCKS: tl.constexpr,
    NUM_I_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_e = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < max_Tk
    tok_idx = tl.load(tok_idx_ptr + pid_e * stride_tok_e + offs_m * stride_tok_t, mask=mask_m, other=-1)
    valid_m = mask_m & (tok_idx >= 0)
    tok_idx_safe = tl.where(valid_m, tok_idx, 0)

    expert = tl.load(expert_idx_ptr + pid_e * stride_exp_e).to(tl.int32)

    i1_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = i1_offs < I
    i2_offs = I + i1_offs

    u1 = tl.zeros((BLOCK_M, BLOCK_I), dtype=tl.float32)
    u2 = tl.zeros((BLOCK_M, BLOCK_I), dtype=tl.float32)
    w13_base = w13_ptr + expert * stride_w13_e

    for kb in range(0, NUM_H_BLOCKS):
        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = k_offs < H

        a_ptrs = a_fp8_ptr + (tok_idx_safe[:, None] * stride_a_t) + (k_offs[None, :] * stride_a_h)
        a_fp8 = tl.load(a_ptrs, mask=(valid_m[:, None] & mask_k[None, :]), other=0.0, cache_modifier=".cg")
        a_scale = tl.load(
            a_scale_ptr + tok_idx_safe * stride_a_scale_t + kb * stride_a_scale_hb,
            mask=valid_m,
            other=0.0,
            cache_modifier=".cg",
        )

        w13_block1 = tl.make_block_ptr(
            base=w13_base,
            shape=(2 * I, H),
            strides=(stride_w13_o, stride_w13_h),
            offsets=(pid_i * BLOCK_I, kb * BLOCK_K),
            block_shape=(BLOCK_I, BLOCK_K),
            order=(1, 0),
        )
        w13_1_fp8 = tl.load(w13_block1)
        s13_1 = tl.load(s13_ptr + expert * stride_s13_e + pid_i * stride_s13_o + kb * stride_s13_hb)

        w13_block2 = tl.make_block_ptr(
            base=w13_base,
            shape=(2 * I, H),
            strides=(stride_w13_o, stride_w13_h),
            offsets=(I + pid_i * BLOCK_I, kb * BLOCK_K),
            block_shape=(BLOCK_I, BLOCK_K),
            order=(1, 0),
        )
        w13_2_fp8 = tl.load(w13_block2)
        s13_2 = tl.load(
            s13_ptr + expert * stride_s13_e + (NUM_I_BLOCKS + pid_i) * stride_s13_o + kb * stride_s13_hb
        )

        scale_1 = a_scale[:, None] * s13_1
        scale_2 = a_scale[:, None] * s13_2
        u1 += tl.dot(a_fp8, tl.trans(w13_1_fp8), out_dtype=tl.float32) * scale_1
        u2 += tl.dot(a_fp8, tl.trans(w13_2_fp8), out_dtype=tl.float32) * scale_2

    silu_u2 = u2 / (1.0 + tl.exp(-u2))
    c_blk = silu_u2 * u1

    c_ptrs = c_ptr + pid_e * stride_c_e + offs_m[:, None] * stride_c_t + i1_offs[None, :] * stride_c_i
    tl.store(c_ptrs, c_blk, mask=(valid_m[:, None] & mask_i[None, :]))


@triton.jit
def _moe_le_gemm2_accum(
    c_ptr: tl.pointer_type(tl.float32),            # [E_active, max_Tk, I]
    T, H, I,
    tok_idx_ptr: tl.pointer_type(tl.int32),        # [E_active, max_Tk]
    w_tok_ptr: tl.pointer_type(tl.float32),        # [E_active, max_Tk]
    max_Tk,
    expert_idx_ptr: tl.pointer_type(tl.int32),     # [E_active]
    w2_ptr: tl.pointer_type(tl.float8e4nv),        # [E_local, H, I]
    s2_ptr: tl.pointer_type(tl.float32),           # [E_local, num_hidden_blocks, num_intermediate_blocks]
    out_ptr: tl.pointer_type(tl.float32),          # [T, H]
    stride_c_e, stride_c_t, stride_c_i,
    stride_tok_e, stride_tok_t,
    stride_wtok_e, stride_wtok_t,
    stride_exp_e,
    stride_w2_e, stride_w2_h, stride_w2_i,
    stride_s2_e, stride_s2_hb, stride_s2_ib,
    stride_out_t, stride_out_h,
    NUM_H_BLOCKS: tl.constexpr,
    NUM_I_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < max_Tk
    tok_idx = tl.load(tok_idx_ptr + pid_e * stride_tok_e + offs_m * stride_tok_t, mask=mask_m, other=-1, cache_modifier=".cg")
    valid_m = mask_m & (tok_idx >= 0)
    tok_idx_safe = tl.where(valid_m, tok_idx, 0)
    w_tok = tl.load(w_tok_ptr + pid_e * stride_wtok_e + offs_m * stride_wtok_t, mask=valid_m, other=0.0, cache_modifier=".cg")

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < H

    expert = tl.load(expert_idx_ptr + pid_e * stride_exp_e).to(tl.int32)

    out_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    other_w2_fp8 = tl.zeros((BLOCK_N, BLOCK_I), dtype=tl.float8e4nv)

    for ib in range(0, NUM_I_BLOCKS):
        i_offs = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = i_offs < I

        c_ptrs = c_ptr + pid_e * stride_c_e + offs_m[:, None] * stride_c_t + i_offs[None, :] * stride_c_i
        c = tl.load(c_ptrs, mask=(valid_m[:, None] & mask_i[None, :]), other=0.0, eviction_policy="evict_last")

        w2_ptrs = (
            w2_ptr
            + expert * stride_w2_e
            + (offs_n[:, None] * stride_w2_h)
            + (i_offs[None, :] * stride_w2_i)
        )
        w2_fp8 = tl.load(
            w2_ptrs,
            mask=(mask_n[:, None] & mask_i[None, :]),
            other=other_w2_fp8,
        )
        # weight scales are stored per 128-column block; map the narrower BLOCK_N tile back
        scale_hb = (pid_n * BLOCK_N) // 128
        tiles_per_scale = 128 // BLOCK_I
        ib_scale = ib // tiles_per_scale
        s2 = tl.load(s2_ptr + expert * stride_s2_e + scale_hb * stride_s2_hb + ib_scale * stride_s2_ib)
        w2 = w2_fp8.to(tl.float32) * s2
        out_acc += tl.dot(c, tl.trans(w2), input_precision="tf32")

    out_acc = out_acc * w_tok[:, None]

    out_ptrs = out_ptr + (tok_idx_safe[:, None] * stride_out_t) + (offs_n[None, :] * stride_out_h)
    tl.atomic_add(out_ptrs, out_acc, mask=(valid_m[:, None] & mask_n[None, :]))


# Long-sequence path fused into this file (originally kernel_longseq.py)
@triton.jit
def _longseq_moe_gemm1_fp8_kernel(
    A_ptr, stride_am, stride_ak,
    AS_ptr, stride_ast, stride_asb,
    W_ptr, stride_we, stride_wn, stride_wk,
    WS_ptr, stride_wse, stride_wsn, stride_wsk,
    Out_ptr, stride_om, stride_on,
    ExpertBnd_ptr,
    M_total, K: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)

    e_start = tl.load(ExpertBnd_ptr + pid_e)
    e_end = tl.load(ExpertBnd_ptr + pid_e + 1)

    if e_end <= e_start:
        return

    tile_m_start = e_start + pid_m * BLOCK_M
    if tile_m_start >= e_end:
        return

    offs_m = tile_m_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < e_end
    n_mask = offs_n < N

    sn_idx = offs_n // 128

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in tl.range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        sk = k_start // 128

        a_fp8 = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=m_mask[:, None], other=0.0
        )

        w_fp8 = tl.load(
            W_ptr + pid_e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None], other=0.0
        )

        # Native FP8 tensor cores
        partial = tl.dot(a_fp8.to(tl.float8e4nv), tl.trans(w_fp8.to(tl.float8e4nv)), out_dtype=tl.float32)

        # A block scales [BLOCK_M]
        a_scale = tl.load(
            AS_ptr + offs_m * stride_ast + sk * stride_asb,
            mask=m_mask, other=1.0
        ).to(tl.float32)

        # W block scales [BLOCK_N]
        w_scale = tl.load(
            WS_ptr + pid_e * stride_wse + sn_idx * stride_wsn + sk * stride_wsk,
            mask=n_mask, other=1.0
        ).to(tl.float32)

        acc = acc + partial * (a_scale[:, None] * w_scale[None, :])

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc, mask=out_mask
    )


@triton.jit
def _longseq_swiglu_fp8quant_kernel(
    G1_ptr,
    Out_fp8_ptr,
    Out_scale_ptr,  # [M_total, I//128] output scales
    M, I: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """SwiGLU + quantize output to FP8 for GEMM2."""
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = (offs_m[:, None] < M) & (offs_i[None, :] < I)

    up = tl.load(G1_ptr + offs_m[:, None] * (2 * I) + offs_i[None, :],
                 mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(G1_ptr + offs_m[:, None] * (2 * I) + I + offs_i[None, :],
                   mask=mask, other=0.0).to(tl.float32)

    result = gate * tl.sigmoid(gate) * up  # [BLOCK_M, BLOCK_I]

    # Store as float32 (FP8 quantization done separately for simplicity)
    tl.store(Out_fp8_ptr + offs_m[:, None] * I + offs_i[None, :], result, mask=mask)


@triton.jit
def _longseq_moe_gemm2_fp8_kernel(
    A_ptr, stride_am, stride_ak,      # [M_total, K] float32
    AS_ptr, stride_ast, stride_asb,   # [M_total, K//128] float32 scales
    W_ptr, stride_we, stride_wn, stride_wk,
    WS_ptr, stride_wse, stride_wsn, stride_wsk,
    Out_ptr, stride_om, stride_on,
    ExpertBnd_ptr,
    M_total, K: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)

    e_start = tl.load(ExpertBnd_ptr + pid_e)
    e_end = tl.load(ExpertBnd_ptr + pid_e + 1)

    if e_end <= e_start:
        return

    tile_m_start = e_start + pid_m * BLOCK_M
    if tile_m_start >= e_end:
        return

    offs_m = tile_m_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < e_end
    n_mask = offs_n < N

    sn_idx = offs_n // 128
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in tl.range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        sk = k_start // 128

        # Load A float32
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=m_mask[:, None], other=0.0
        ).to(tl.float32)

        # Load W FP8
        w_fp8 = tl.load(
            W_ptr + pid_e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None], other=0.0
        )

        # Load A scales [BLOCK_M]
        a_scale = tl.load(
            AS_ptr + offs_m * stride_ast + sk * stride_asb,
            mask=m_mask, other=1.0
        ).to(tl.float32)

        # Load W scales [BLOCK_N]
        w_scale = tl.load(
            WS_ptr + pid_e * stride_wse + sn_idx * stride_wsn + sk * stride_wsk,
            mask=n_mask, other=1.0
        ).to(tl.float32)

        # Quantize A block to FP8 for tensor cores
        # Find per-block max for quantization
        a_abs_max = tl.max(tl.abs(a))
        fp8_max = 448.0  # max for float8_e4m3fn
        q_scale = a_abs_max / fp8_max + 1e-12
        a_fp8 = (a / q_scale).to(tl.float8e4nv)

        w_f32_scaled = w_fp8.to(tl.float32)
        # Re-encode W as FP8 (it already is, just cast)
        w_fp8_cast = w_f32_scaled.to(tl.float8e4nv)

        partial = tl.dot(a_fp8, tl.trans(w_fp8_cast), out_dtype=tl.float32)

        combined_scale = q_scale * a_scale[:, None] * w_scale[None, :]
        acc = acc + partial * combined_scale

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc, mask=out_mask
    )


@triton.jit
def _longseq_moe_gemm2_f32_fp8_kernel(
    A_ptr, stride_am, stride_ak,      # [M_total, K] float32
    W_ptr, stride_we, stride_wn, stride_wk,
    WS_ptr, stride_wse, stride_wsn, stride_wsk,
    Out_ptr, stride_om, stride_on,
    ExpertBnd_ptr,
    M_total, K: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """GEMM2: float32 A @ fp8 W (no FP8 tensor cores, using tf32)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)

    e_start = tl.load(ExpertBnd_ptr + pid_e)
    e_end = tl.load(ExpertBnd_ptr + pid_e + 1)

    if e_end <= e_start:
        return

    tile_m_start = e_start + pid_m * BLOCK_M
    if tile_m_start >= e_end:
        return

    offs_m = tile_m_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < e_end
    n_mask = offs_n < N

    sn_idx = offs_n // 128
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in tl.range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        sk = k_start // 128

        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=m_mask[:, None], other=0.0
        ).to(tl.float32)

        w_fp8 = tl.load(
            W_ptr + pid_e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None], other=0.0
        )
        w_f32 = w_fp8.to(tl.float32)

        w_scale = tl.load(
            WS_ptr + pid_e * stride_wse + sn_idx * stride_wsn + sk * stride_wsk,
            mask=n_mask, other=1.0
        ).to(tl.float32)

        partial = tl.dot(a, tl.trans(w_f32), out_dtype=tl.float32)
        acc = acc + partial * w_scale[None, :]

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc, mask=out_mask
    )


@triton.jit
def _longseq_swiglu_kernel(
    G1_ptr,
    Out_ptr,
    M, I: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = (offs_m[:, None] < M) & (offs_i[None, :] < I)

    up = tl.load(G1_ptr + offs_m[:, None] * (2 * I) + offs_i[None, :],
                 mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(G1_ptr + offs_m[:, None] * (2 * I) + I + offs_i[None, :],
                   mask=mask, other=0.0).to(tl.float32)

    result = gate * tl.sigmoid(gate) * up
    tl.store(Out_ptr + offs_m[:, None] * I + offs_i[None, :], result, mask=mask)


@triton.jit
def _longseq_weighted_scatter_kernel(
    G2_ptr, stride_gm, stride_gn,         # [M_total, H]
    Weights_ptr,                            # [M_total]
    TokIdx_ptr,                             # [M_total]
    Out_ptr, stride_om, stride_on,          # [T, H]
    M_total, H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Apply weights and scatter-add to output."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H

    tok_id = tl.load(TokIdx_ptr + pid_m).to(tl.int64)
    w = tl.load(Weights_ptr + pid_m).to(tl.float32)

    g = tl.load(G2_ptr + pid_m * stride_gm + offs_h * stride_gn, mask=h_mask, other=0.0).to(tl.float32)
    weighted = g * w

    # atomic add to output
    tl.atomic_add(Out_ptr + tok_id * stride_om + offs_h * stride_on, weighted, mask=h_mask)


@torch.no_grad()
def _run_longseq(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    local_expert_offset: int,
    routed_scaling_factor: float,
):
    original_device = hidden_states.device

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    def to_cuda(t):
        return t.cuda() if t.device.type != 'cuda' else t

    routing_logits = to_cuda(routing_logits)
    routing_bias = to_cuda(routing_bias)
    hidden_states = to_cuda(hidden_states)
    hidden_states_scale = to_cuda(hidden_states_scale)
    gemm1_weights = to_cuda(gemm1_weights)
    gemm1_weights_scale = to_cuda(gemm1_weights_scale)
    gemm2_weights = to_cuda(gemm2_weights)
    gemm2_weights_scale = to_cuda(gemm2_weights_scale)

    device = torch.device('cuda')

    H = 7168
    I_size = 2048
    BLOCK = 128
    E_local = gemm1_weights.shape[0]
    E_global = routing_logits.shape[1]
    T = routing_logits.shape[0]
    TOP_K = 8
    N_GROUP = 8
    TOPK_GROUP = 4
    local_start = int(local_expert_offset)

    num_hidden_blocks = H // BLOCK      # 56
    num_inter_blocks = I_size // BLOCK  # 16

    # === Routing (PyTorch) ===
    logits = routing_logits.float()
    bias = routing_bias.float().reshape(-1)

    s = torch.sigmoid(logits)
    s_with_bias = s + bias

    group_size = E_global // N_GROUP  # 32
    s_wb_grouped = s_with_bias.view(T, N_GROUP, group_size)

    top2_vals, _ = torch.topk(s_wb_grouped, k=2, dim=2, largest=True, sorted=False)
    group_scores = top2_vals.sum(dim=2)

    _, group_idx = torch.topk(group_scores, k=TOPK_GROUP, dim=1, largest=True, sorted=False)
    group_mask = torch.zeros(T, N_GROUP, device=device, dtype=torch.float32)
    group_mask.scatter_(1, group_idx, 1.0)

    score_mask = group_mask.unsqueeze(2).expand(T, N_GROUP, group_size).reshape(T, E_global)

    neg_inf = torch.finfo(torch.float32).min
    scores_pruned = s_with_bias.masked_fill(score_mask == 0, neg_inf)
    _, topk_idx = torch.topk(scores_pruned, k=TOP_K, dim=1, largest=True, sorted=False)

    M_mask = torch.zeros(T, E_global, device=device, dtype=torch.float32)
    M_mask.scatter_(1, topk_idx, 1.0)
    weights_unnorm = s * M_mask
    weights_sum = weights_unnorm.sum(dim=1, keepdim=True) + 1e-20
    weights = (weights_unnorm / weights_sum) * routed_scaling_factor

    # === Token-expert mapping ===
    local_end = local_start + E_local
    valid_mask = (topk_idx >= local_start) & (topk_idx < local_end)

    if not valid_mask.any():
        result = torch.zeros(T, H, dtype=torch.bfloat16, device=device)
        if original_device.type != 'cuda':
            result = result.to(original_device)
        return result

    token_indices, k_positions = torch.where(valid_mask)
    global_expert_ids = topk_idx[token_indices, k_positions]
    local_expert_ids = (global_expert_ids - local_start).to(torch.int64)
    expert_weights_vals = weights[token_indices, global_expert_ids].float()

    # Sort by local expert id for grouped GEMM
    sort_order = torch.argsort(local_expert_ids, stable=True)
    token_indices_sorted = token_indices[sort_order].to(torch.int64)
    local_expert_ids_sorted = local_expert_ids[sort_order]
    expert_weights_sorted = expert_weights_vals[sort_order]

    M_total = int(token_indices_sorted.shape[0])

    # Expert boundaries
    expert_range = torch.arange(E_local + 1, dtype=torch.int64, device=device)
    expert_boundaries = torch.searchsorted(local_expert_ids_sorted.to(torch.int64), expert_range)

    # Gather FP8 hidden states [M_total, H]
    hidden_states_c = hidden_states.contiguous()
    A_gathered = hidden_states_c[token_indices_sorted].contiguous()

    # Pre-transpose A scales: [H//128, T] -> [T, H//128]
    AS_t = hidden_states_scale.t().contiguous()  # [T, 56]
    # Gather scales for selected tokens [M_total, 56]
    A_scales_gathered = AS_t[token_indices_sorted].contiguous()

    # === GEMM1: FP8 × FP8 -> float32, [M_total, 4096] ===
    G1_out = torch.empty(M_total, 2 * I_size, dtype=torch.float32, device=device)

    BLOCK_M1 = 32
    BLOCK_N1 = 256
    BLOCK_K1 = 128

    max_tiles_m1 = triton.cdiv(M_total, BLOCK_M1) + 1
    grid1 = (max_tiles_m1, triton.cdiv(2 * I_size, BLOCK_N1), E_local)

    _longseq_moe_gemm1_fp8_kernel[grid1](
        A_gathered, A_gathered.stride(0), A_gathered.stride(1),
        A_scales_gathered, A_scales_gathered.stride(0), A_scales_gathered.stride(1),
        gemm1_weights, gemm1_weights.stride(0), gemm1_weights.stride(1), gemm1_weights.stride(2),
        gemm1_weights_scale, gemm1_weights_scale.stride(0), gemm1_weights_scale.stride(1), gemm1_weights_scale.stride(2),
        G1_out, G1_out.stride(0), G1_out.stride(1),
        expert_boundaries,
        M_total, H, 2 * I_size,
        BLOCK_M=BLOCK_M1,
        BLOCK_N=BLOCK_N1,
        BLOCK_K=BLOCK_K1,
    )

    # === SwiGLU: [M_total, 4096] -> [M_total, 2048] ===
    C = torch.empty(M_total, I_size, dtype=torch.float32, device=device)

    BLOCK_M_SWI = 32
    BLOCK_I_SWI = 512
    swiglu_grid = (triton.cdiv(M_total, BLOCK_M_SWI), triton.cdiv(I_size, BLOCK_I_SWI))
    _longseq_swiglu_kernel[swiglu_grid](
        G1_out, C,
        M_total, I_size,
        BLOCK_M=BLOCK_M_SWI,
        BLOCK_I=BLOCK_I_SWI,
    )
    del G1_out

    # === GEMM2: float32 @ FP8 -> float32, [M_total, 7168] ===
    G2_out = torch.empty(M_total, H, dtype=torch.float32, device=device)

    BLOCK_M2 = 32
    BLOCK_N2 = 256
    BLOCK_K2 = 128

    max_tiles_m2 = triton.cdiv(M_total, BLOCK_M2) + 1
    grid2 = (max_tiles_m2, triton.cdiv(H, BLOCK_N2), E_local)

    _longseq_moe_gemm2_f32_fp8_kernel[grid2](
        C, C.stride(0), C.stride(1),
        gemm2_weights, gemm2_weights.stride(0), gemm2_weights.stride(1), gemm2_weights.stride(2),
        gemm2_weights_scale, gemm2_weights_scale.stride(0), gemm2_weights_scale.stride(1), gemm2_weights_scale.stride(2),
        G2_out, G2_out.stride(0), G2_out.stride(1),
        expert_boundaries,
        M_total, I_size, H,
        BLOCK_M=BLOCK_M2,
        BLOCK_N=BLOCK_N2,
        BLOCK_K=BLOCK_K2,
    )
    del C

    # === Weighted accumulation ===
    output = torch.zeros(T, H, dtype=torch.float32, device=device)
    if M_total > 0:
        G2_weighted = G2_out * expert_weights_sorted.unsqueeze(1)
        output.index_add_(0, token_indices_sorted, G2_weighted)
    del G2_out

    result = output.to(torch.bfloat16)

    if original_device.type != 'cuda':
        result = result.to(original_device)

    return result


def _ensure_cuda(*tensors):
    if not torch.cuda.is_available():
        for t in tensors:
            if isinstance(t, torch.Tensor) and t.is_cuda:
                raise RuntimeError("CUDA inputs provided but CUDA is reported unavailable.")
        raise RuntimeError("CUDA is required to run this kernel; no CUDA device available.")
    return torch.device("cuda")


def _check_cuda_and_move(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if t.device.type == "cuda":
        return t
    if device.type != "cuda":
        raise RuntimeError("CUDA is required to run this kernel; no CUDA device available.")
    return t.to(device, non_blocking=True)


@torch.no_grad()
def run(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    local_expert_offset: int,
    routed_scaling_factor: float,
):
    T = int(routing_logits.shape[0])
    if T >= LONGSEQ_THRESHOLD:
        return _run_longseq(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            local_expert_offset,
            routed_scaling_factor,
        )

    device = _ensure_cuda(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
    )
    orig_device = routing_logits.device

    routing_logits_cu = _check_cuda_and_move(routing_logits, device).contiguous()
    routing_bias_cu = _check_cuda_and_move(routing_bias.to(torch.float32), device).contiguous()
    hidden_states_cu = _check_cuda_and_move(hidden_states, device).contiguous()
    hidden_states_scale_cu = _check_cuda_and_move(hidden_states_scale, device).contiguous()
    gemm1_weights_cu = _check_cuda_and_move(gemm1_weights, device).contiguous()
    gemm1_weights_scale_cu = _check_cuda_and_move(gemm1_weights_scale, device).contiguous()
    gemm2_weights_cu = _check_cuda_and_move(gemm2_weights, device).contiguous()
    gemm2_weights_scale_cu = _check_cuda_and_move(gemm2_weights_scale, device).contiguous()

    logits = routing_logits_cu.to(torch.float32).contiguous()
    bias = routing_bias_cu.to(torch.float32).reshape(-1).contiguous()

    topk_idx = torch.empty((T, TOP_K), dtype=torch.int32, device=device)
    topk_w = torch.empty((T, TOP_K), dtype=torch.float32, device=device)

    grid = (triton.cdiv(T, ROUTING_BLOCK_M),)
    _moe_routing_topk[grid](
        logits,
        bias,
        topk_idx,
        topk_w,
        T,
        logits.stride(0),
        logits.stride(1),
        bias.stride(0),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_w.stride(0),
        topk_w.stride(1),
        float(routed_scaling_factor),
        BLOCK_M=ROUTING_BLOCK_M,
        BLOCK_E=NUM_EXPERTS_GLOBAL,
        GROUP_SIZE=NUM_EXPERTS_GLOBAL // N_GROUP,
        N_GROUP=N_GROUP,
        TOPK_GROUP=TOPK_GROUP,
        TOP_K=TOP_K,
        num_warps=4,
        num_stages=2,
    )

    out_accum = torch.zeros((T, HIDDEN_SIZE), dtype=torch.float32, device=device)

    A_scale = hidden_states_scale_cu.to(torch.float32)
    A_scale_TH = A_scale.permute(1, 0).contiguous()

    local_start = int(local_expert_offset)
    counts = torch.zeros((NUM_LOCAL_EXPERTS,), dtype=torch.int32, device=device)
    grid = (triton.cdiv(T, COUNT_BLOCK_M),)
    _moe_count_tokens[grid](
        topk_idx,
        counts,
        T,
        topk_idx.stride(0),
        topk_idx.stride(1),
        local_start,
        BLOCK_M=COUNT_BLOCK_M,
        TOP_K=TOP_K,
        NUM_LOCAL_EXPERTS=NUM_LOCAL_EXPERTS,
        num_warps=4,
        num_stages=1,
    )

    max_Tk = int(counts.max().item())
    if max_Tk == 0:
        out_bf16 = out_accum.to(torch.bfloat16)
        if orig_device.type != "cuda":
            out_bf16 = out_bf16.cpu()
        return out_bf16

    tok_idx_pad = torch.full(
        (NUM_LOCAL_EXPERTS, max_Tk), -1, dtype=torch.int32, device=device
    )
    w_tok_pad = torch.zeros((NUM_LOCAL_EXPERTS, max_Tk), dtype=torch.float32, device=device)
    write_offsets = torch.zeros_like(counts)
    _moe_scatter_tokens[grid](
        topk_idx,
        topk_w,
        tok_idx_pad,
        w_tok_pad,
        write_offsets,
        T,
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_w.stride(0),
        topk_w.stride(1),
        tok_idx_pad.stride(0),
        tok_idx_pad.stride(1),
        w_tok_pad.stride(0),
        w_tok_pad.stride(1),
        local_start,
        max_Tk,
        BLOCK_M=COUNT_BLOCK_M,
        TOP_K=TOP_K,
        NUM_LOCAL_EXPERTS=NUM_LOCAL_EXPERTS,
        num_warps=4,
        num_stages=1,
    )

    expert_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(1).to(torch.int32)
    if expert_ids.numel() == 0:
        out_bf16 = out_accum.to(torch.bfloat16)
        if orig_device.type != "cuda":
            out_bf16 = out_bf16.cpu()
        return out_bf16

    E_active = int(expert_ids.numel())
    expert_ids_i64 = expert_ids.to(torch.int64)
    tok_idx_pad = tok_idx_pad.index_select(0, expert_ids_i64)
    w_tok_pad = w_tok_pad.index_select(0, expert_ids_i64)

    expert_idx = expert_ids.contiguous()

    stride_a_t = hidden_states_cu.stride(0)
    stride_a_h = hidden_states_cu.stride(1)
    stride_a_scale_t = A_scale_TH.stride(0)
    stride_a_scale_hb = A_scale_TH.stride(1)
    stride_exp_e = expert_idx.stride(0)
    stride_w13_e = gemm1_weights_cu.stride(0)
    stride_w13_o = gemm1_weights_cu.stride(1)
    stride_w13_h = gemm1_weights_cu.stride(2)
    stride_s13_e = gemm1_weights_scale_cu.stride(0)
    stride_s13_o = gemm1_weights_scale_cu.stride(1)
    stride_s13_hb = gemm1_weights_scale_cu.stride(2)
    stride_w2_e = gemm2_weights_cu.stride(0)
    stride_w2_h = gemm2_weights_cu.stride(1)
    stride_w2_i = gemm2_weights_cu.stride(2)
    stride_s2_e = gemm2_weights_scale_cu.stride(0)
    stride_s2_hb = gemm2_weights_scale_cu.stride(1)
    stride_s2_ib = gemm2_weights_scale_cu.stride(2)
    stride_out_t = out_accum.stride(0)
    stride_out_h = out_accum.stride(1)


    c_buf = torch.empty(
        (E_active, min(MAX_TK_CHUNK, max_Tk), INTERMEDIATE_SIZE),
        dtype=torch.float32,
        device=device,
    )

    for chunk_start in range(0, max_Tk, MAX_TK_CHUNK):
        chunk_len = min(MAX_TK_CHUNK, max_Tk - chunk_start)
        tok_idx_chunk = tok_idx_pad[:, chunk_start:chunk_start + chunk_len]
        w_tok_chunk = w_tok_pad[:, chunk_start:chunk_start + chunk_len]
        c_chunk = c_buf[:, :chunk_len, :]

        if chunk_len >= 128:
            BLOCK_M_G1 = 128
            BLOCK_M_G2 = 64
            num_warps_g1 = 8
            num_warps_g2 = 4
            num_stages_g1 = 3
            num_stages_g2 = 3
        elif chunk_len >= 64:
            BLOCK_M_G1 = 64
            BLOCK_M_G2 = 64
            num_warps_g1 = 8
            num_warps_g2 = 4
            num_stages_g1 = 3
            num_stages_g2 = 2
        else:
            BLOCK_M_G1 = 32
            BLOCK_M_G2 = 32
            num_warps_g1 = 4
            num_warps_g2 = 4
            num_stages_g1 = 2
            num_stages_g2 = 2

        # GEMM1 tiling (unchanged K/I to keep scale blocks aligned)
        BLOCK_K_G1 = 128
        BLOCK_I_G1 = 128
        # GEMM2: keep 128-col tile to match scale blocks, increase I tile for better compute
        BLOCK_N_G2 = 128
        BLOCK_I_G2 = 64
        stride_tok_e = tok_idx_chunk.stride(0)
        stride_tok_t = tok_idx_chunk.stride(1)
        stride_wtok_e = w_tok_chunk.stride(0)
        stride_wtok_t = w_tok_chunk.stride(1)
        stride_c_e = c_buf.stride(0)
        stride_c_t = c_buf.stride(1)
        stride_c_i = c_buf.stride(2)

        grid_m_g1 = (chunk_len + BLOCK_M_G1 - 1) // BLOCK_M_G1
        grid_m_g2 = (chunk_len + BLOCK_M_G2 - 1) // BLOCK_M_G2
        grid_i = (INTERMEDIATE_SIZE + BLOCK_I_G1 - 1) // BLOCK_I_G1
        grid_n = (HIDDEN_SIZE + BLOCK_N_G2 - 1) // BLOCK_N_G2
        num_i_blocks_g2 = (INTERMEDIATE_SIZE + BLOCK_I_G2 - 1) // BLOCK_I_G2

        _moe_le_gemm1_swiglu[(grid_m_g1, grid_i, E_active)](
            hidden_states_cu,
            A_scale_TH,
            T, HIDDEN_SIZE, INTERMEDIATE_SIZE,
            tok_idx_chunk,
            chunk_len,
            expert_idx,
            gemm1_weights_cu,
            gemm1_weights_scale_cu,
            c_chunk,
            stride_a_t, stride_a_h,
            stride_a_scale_t, stride_a_scale_hb,
            stride_tok_e, stride_tok_t,
            stride_exp_e,
            stride_w13_e, stride_w13_o, stride_w13_h,
            stride_s13_e, stride_s13_o, stride_s13_hb,
            stride_c_e, stride_c_t, stride_c_i,
            NUM_H_BLOCKS, NUM_I_BLOCKS,
            BLOCK_M_G1, BLOCK_K_G1, BLOCK_I_G1,
            num_warps=num_warps_g1,
            num_stages=num_stages_g1,
        )
        _moe_le_gemm2_accum[(grid_m_g2, grid_n, E_active)](
            c_chunk,
            T, HIDDEN_SIZE, INTERMEDIATE_SIZE,
            tok_idx_chunk,
            w_tok_chunk,
            chunk_len,
            expert_idx,
            gemm2_weights_cu,
            gemm2_weights_scale_cu,
            out_accum,
            stride_c_e, stride_c_t, stride_c_i,
            stride_tok_e, stride_tok_t,
            stride_wtok_e, stride_wtok_t,
            stride_exp_e,
            stride_w2_e, stride_w2_h, stride_w2_i,
            stride_s2_e, stride_s2_hb, stride_s2_ib,
            stride_out_t, stride_out_h,
            NUM_H_BLOCKS, num_i_blocks_g2,
            BLOCK_M_G2, BLOCK_N_G2, BLOCK_I_G2,
            num_warps=num_warps_g2,
            num_stages=num_stages_g2,
        )

    out_bf16 = out_accum.to(torch.bfloat16)
    if orig_device.type != "cuda":
        out_bf16 = out_bf16.cpu()
    return out_bf16


kernel = run
