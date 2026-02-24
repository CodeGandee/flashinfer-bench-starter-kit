"""
Reference-based implementations for MLSys 2026 FlashInfer sparse-attention track.

The contest dataset currently includes two verified definitions for the track:
- sparse attention (stage: attention)
- top-k indexer (stage: indexer)

This file provides a single entry point that can serve both definitions, so the
same starter-kit fork can be used to benchmark the full track via flashinfer_bench.
"""

from __future__ import annotations

import math

import torch


def _dequant_fp8_kv_cache(k_index_cache_fp8: torch.Tensor) -> torch.Tensor:
    """Dequantize FP8 KV cache from deep_gemm format to float32.

    Input: [num_pages, page_size, 1, 132] int8 (interpreted as uint8)
           Layout per page: [fp8_data (page_size * 128 bytes), scales (page_size * 4 bytes)]
    Output: [num_pages, page_size, 128] float32
    """

    # View as uint8 for correct byte interpretation.
    k_index_cache_fp8 = k_index_cache_fp8.view(torch.uint8)
    num_pages, page_size, _num_heads, head_dim_sf = k_index_cache_fp8.shape
    head_dim = head_dim_sf - 4  # 128

    kv_flat = k_index_cache_fp8.view(num_pages, page_size * head_dim_sf)

    fp8_bytes = kv_flat[:, : page_size * head_dim].contiguous()
    fp8_tensor = fp8_bytes.view(num_pages, page_size, head_dim).view(torch.float8_e4m3fn)
    fp8_float = fp8_tensor.to(torch.float32)

    scale_bytes = kv_flat[:, page_size * head_dim :].contiguous()
    scale = scale_bytes.view(num_pages, page_size, 4).view(torch.float32)

    return fp8_float * scale


@torch.no_grad()
def _reference_topk_indexer(
    q_index_fp8: torch.Tensor,
    k_index_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
) -> torch.Tensor:
    batch_size, num_index_heads, index_head_dim = q_index_fp8.shape
    _num_pages, page_size, _, _ = k_index_cache_fp8.shape
    topk = 2048

    # Check constants.
    assert num_index_heads == 64
    assert index_head_dim == 128
    assert page_size == 64

    device = q_index_fp8.device

    q = q_index_fp8.to(torch.float32)
    K_all = _dequant_fp8_kv_cache(k_index_cache_fp8)

    topk_indices = torch.full((batch_size, topk), -1, dtype=torch.int32, device=device)
    max_num_pages = block_table.shape[1]

    for b in range(batch_size):
        seq_len = int(seq_lens[b].item())

        if seq_len == 0:
            continue

        num_pages_for_seq = (seq_len + page_size - 1) // page_size
        assert num_pages_for_seq <= max_num_pages
        page_indices = block_table[b, :num_pages_for_seq].to(torch.long)

        K_paged = K_all[page_indices]  # [num_pages_for_seq, page_size, head_dim]
        K = K_paged.reshape(-1, index_head_dim)[:seq_len]  # [seq_len, head_dim]

        q_b = q[b]  # [num_heads, head_dim]

        scores = q_b @ K.T  # [num_heads, seq_len]
        scores_relu = torch.relu(scores)

        w = weights[b]
        weighted_scores = scores_relu * w[:, None]
        final_scores = weighted_scores.sum(dim=0)  # [seq_len]

        actual_topk = min(topk, seq_len)
        _, topk_idx = torch.topk(final_scores, actual_topk)

        page_idx_per_token = topk_idx // page_size
        offset_per_token = topk_idx % page_size
        global_page_idx = page_indices[page_idx_per_token]
        topk_tokens = global_page_idx * page_size + offset_per_token

        topk_indices[b, :actual_topk] = topk_tokens.to(torch.int32)

    return topk_indices


@torch.no_grad()
def _reference_sparse_attention(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    sparse_indices: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    # Check constants.
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 64
    assert topk == 2048

    # Check constraints.
    assert sparse_indices.shape[0] == num_tokens
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device

    # Flatten paged KV cache to token-level: [num_pages, page_size, dim] -> [num_pages * page_size, dim]
    Kc_all = ckv_cache.reshape(-1, head_dim_ckv).to(torch.float32)
    Kp_all = kpe_cache.reshape(-1, head_dim_kpe).to(torch.float32)

    output = torch.zeros(
        (num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.full(
        (num_tokens, num_qo_heads), -float("inf"), dtype=torch.float32, device=device
    )

    for t in range(num_tokens):
        indices = sparse_indices[t]  # [topk]

        # Handle padding: -1 indicates invalid indices.
        valid_mask = indices != -1
        valid_indices = indices[valid_mask]

        if valid_indices.numel() == 0:
            output[t].zero_()
            continue

        tok_idx = valid_indices.to(torch.long)

        Kc = Kc_all[tok_idx]
        Kp = Kp_all[tok_idx]
        qn = q_nope[t].to(torch.float32)
        qp = q_pe[t].to(torch.float32)

        logits = (qn @ Kc.T) + (qp @ Kp.T)
        logits_scaled = logits * sm_scale

        lse[t] = torch.logsumexp(logits_scaled, dim=-1) / math.log(2.0)

        attn = torch.softmax(logits_scaled, dim=-1)
        out = attn @ Kc
        output[t] = out.to(torch.bfloat16)

    return output, lse


def kernel(*args):  # noqa: ANN001
    """Single entry point used for both indexer + attention definitions."""

    # Sparse attention:
    # - value-returning: 6 inputs
    # - DPS: 6 inputs + 2 outputs
    if len(args) == 8:
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, out, lse = args
        ref_out, ref_lse = _reference_sparse_attention(
            q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale
        )
        if not isinstance(out, torch.Tensor) or not isinstance(lse, torch.Tensor):
            raise TypeError("Expected output tensors for DPS sparse attention call")
        out.copy_(ref_out)
        lse.copy_(ref_lse)
        return None

    if len(args) == 6 and not isinstance(args[-1], torch.Tensor):
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale = args
        return _reference_sparse_attention(
            q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale
        )

    # Top-k indexer:
    # - value-returning: 5 inputs
    # - DPS: 5 inputs + 1 output
    if len(args) == 6 and isinstance(args[-1], torch.Tensor):
        q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table, out = args
        ref_out = _reference_topk_indexer(
            q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table
        )
        out.copy_(ref_out)
        return None

    if len(args) == 5:
        q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table = args
        topk_indices = _reference_topk_indexer(
            q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table
        )
        return (topk_indices,)

    raise TypeError(f"Unsupported call signature for sparse-attn kernel: {len(args)} args")
