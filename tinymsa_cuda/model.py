"""
TinyMSA Model — GPU-optimised Memory Sparse Attention Transformer.

What changed from tinymsa/model.py
===================================

1. compute_within_doc_pos()  [NEW standalone fn]
   Vectorised O(B·L) computation of each token's 0-based position within
   its document, using a cummax boundary trick.  No Python loops.

2. MemorySparseAttention._pool_doc_kv  [REPLACED]
   Original: Python loops  over batch × doc × chunks  (graph break for compile)
   CUDA:     scatter_add   — one fused CUDA kernel, fully torch.compile-able.
   Requires within_doc_pos (precomputed once in TinyMSA.forward).

3. MemorySparseAttention._aggregate_to_docs  [REPLACED]
   Original: Python loop over doc IDs
   CUDA:     scatter_reduce_ with reduce='amax'

4. MemorySparseAttention._routing_loss  [REPLACED]
   Original: Python loop over batch items → list of cross_entropy calls
   CUDA:     single F.cross_entropy on valid slice (no Python loop)

5. TinyMSA.forward  [EXTENDED]
   Precomputes within_doc_pos once and passes it to all MSA blocks.
   API is otherwise identical to the original.

All other components (RMSNorm, FeedForward, StandardAttention,
TransformerBlock, inference methods) are unchanged.

Reference: Memory Sparse Attention, EverMind AI (arxiv 2603.23516)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple

from .config import MSAConfig


# ─── Utility: vectorised within-document position ────────────────────────────

def compute_within_doc_pos(doc_ids: torch.Tensor) -> torch.Tensor:
    """
    For every token, compute its 0-based position within its document.

    Example:
        doc_ids          = [1, 1, 1, 2, 2, 0, 0]
        within_doc_pos   = [0, 1, 2, 0, 1, 0, 1]   ← query positions are irrelevant

    Algorithm (no Python loops, fully compileable):
        boundary[i]   = True  when doc_ids[i] != doc_ids[i-1]  (or i==0)
        boundary_pos  = global position where boundary=True, else 0
        last_boundary = cummax(boundary_pos)     ← "when did my doc segment start?"
        within_pos    = global_pos - last_boundary

    Args:
        doc_ids: [B, L]  long tensor
    Returns:
        within_doc_pos: [B, L]  long tensor
    """
    B, L = doc_ids.shape
    device = doc_ids.device

    global_pos = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

    # True at the first token of every document segment (or the very first token)
    boundary = torch.cat([
        torch.ones(B, 1, dtype=torch.bool, device=device),
        doc_ids[:, 1:] != doc_ids[:, :-1],
    ], dim=1)  # [B, L]

    # At boundary positions, record the global position; elsewhere 0
    boundary_pos = (boundary.long() * global_pos)   # [B, L]

    # For each position, the start of the current doc segment
    last_boundary = torch.cummax(boundary_pos, dim=1).values  # [B, L]

    return global_pos - last_boundary   # [B, L]


# ─── Building blocks (unchanged) ─────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class FeedForward(nn.Module):
    """SwiGLU feed-forward (unchanged)."""
    def __init__(self, config: MSAConfig):
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up   = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down = nn.Linear(config.ffn_hidden, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class StandardAttention(nn.Module):
    """Vanilla multi-head attention for early layers (unchanged)."""
    def __init__(self, config: MSAConfig):
        super().__init__()
        self.n_heads  = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model  = config.d_model

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.drop_p = config.dropout

    def forward(self, x, doc_ids, within_doc_pos=None, attn_mask=None, gold_doc_id=None):
        B, L, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        Q = self.q_proj(x).view(B, L, H, Dh).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, Dh).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, Dh).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.o_proj(out), None


# ─── Memory Sparse Attention (CUDA-optimised) ────────────────────────────────

class MemorySparseAttention(nn.Module):
    """
    Memory Sparse Attention layer with fully vectorised pooling.

    Changes from tinymsa/model.py:
      _pool_doc_kv        → scatter_add (no Python loops)
      _aggregate_to_docs  → scatter_reduce 'amax'
      _routing_loss       → single F.cross_entropy (no batch loop)
      forward             → accepts within_doc_pos
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.n_heads    = config.n_heads
        self.head_dim   = config.d_model // config.n_heads
        self.d_model    = config.d_model
        self.pool_size  = config.pool_size
        self.top_k_docs = config.top_k_docs
        self.max_doc_id = config.max_num_docs    # static → no .item() in hot path
        self.max_chunks = config.max_chunks      # static upper-bound

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.drop_p = config.dropout

    # ── KV Compression (vectorised) ───────────────────────────────────────────

    def _pool_doc_kv(
        self,
        K: torch.Tensor,              # [B, H, L, Dh]
        V: torch.Tensor,              # [B, H, L, Dh]
        doc_ids: torch.Tensor,        # [B, L]
        within_doc_pos: torch.Tensor, # [B, L]  precomputed by TinyMSA.forward
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Vectorised KV pooling via scatter_add — no Python loops.

        Algorithm
        ---------
        1.  local_chunk = within_doc_pos // pool_size
            → each token's chunk index within its document.

        2.  For each (batch, doc), compute cumulative chunk offsets so that
            every (batch, doc) gets a unique, non-overlapping range of global
            chunk indices.  Uses scatter_add + cumsum; no .item() calls.

        3.  scatter_add K and V into pooled_K / pooled_V, then divide by
            per-chunk token count to get the mean.

        4.  Query tokens (doc_id == 0) are excluded via an is_doc mask that
            zeroes their contribution before the scatter.

        Returns: (pooled_K, pooled_V, chunk_doc_ids, chunk_mask)
          pooled_K / pooled_V : [B, max_chunks, H, Dh]
          chunk_doc_ids        : [B, max_chunks]  which doc each chunk belongs to
          chunk_mask           : [B, max_chunks]  True for non-empty chunks
        """
        B, H, L, Dh = K.shape
        device = K.device
        max_doc_id = self.max_doc_id
        max_chunks = self.max_chunks

        is_doc = (doc_ids > 0)                       # [B, L]
        local_chunk = within_doc_pos // self.pool_size  # [B, L]

        # ── Step 1: count tokens per document ────────────────────────────────
        # tokens_per_doc[b, d] = number of tokens with doc_id == d in sample b
        tokens_per_doc = torch.zeros(B, max_doc_id + 1, dtype=torch.long, device=device)
        tokens_per_doc.scatter_add_(1,
            doc_ids.clamp(0, max_doc_id),
            torch.ones_like(doc_ids))

        # ── Step 2: chunks per doc, then cumulative chunk offsets ─────────────
        chunks_per_doc = (tokens_per_doc + self.pool_size - 1) // self.pool_size
        chunks_per_doc[:, 0] = 0    # query/pad tokens (doc_id=0) own no chunks

        doc_chunk_start = torch.zeros_like(chunks_per_doc)
        doc_chunk_start[:, 1:] = chunks_per_doc[:, :-1].cumsum(dim=1)
        # doc_chunk_start[b, d] = first global chunk index belonging to doc d in sample b

        # ── Step 3: global chunk index per token ─────────────────────────────
        chunk_offset = doc_chunk_start.gather(1, doc_ids.clamp(0, max_doc_id))  # [B, L]
        global_chunk = (chunk_offset + local_chunk).clamp(0, max_chunks - 1)    # [B, L]

        # Query tokens are routed to slot 0 (harmless: their K/V contribution
        # is zeroed by is_doc below, and their count contribution is also 0).
        safe_chunk = global_chunk   # already clamped; query tokens land on 0

        # ── Step 4: scatter K and V ───────────────────────────────────────────
        K_r = K.permute(0, 2, 1, 3)   # [B, L, H, Dh]
        V_r = V.permute(0, 2, 1, 3)

        # Zero out non-doc token contributions before scatter
        mask_4d = is_doc.unsqueeze(-1).unsqueeze(-1).to(K_r.dtype)   # [B, L, 1, 1]
        K_doc   = K_r * mask_4d
        V_doc   = V_r * mask_4d

        idx = safe_chunk.unsqueeze(-1).unsqueeze(-1).expand(B, L, H, Dh)

        pooled_K = K_r.new_zeros(B, max_chunks, H, Dh)
        pooled_V = V_r.new_zeros(B, max_chunks, H, Dh)
        pooled_K.scatter_add_(1, idx, K_doc)
        pooled_V.scatter_add_(1, idx, V_doc)

        # Per-chunk token count (for averaging)
        count = torch.zeros(B, max_chunks, dtype=K.dtype, device=device)
        count.scatter_add_(1, safe_chunk, is_doc.to(K.dtype))
        count_safe = count.clamp(min=1).unsqueeze(-1).unsqueeze(-1)   # [B, C, 1, 1]
        pooled_K = pooled_K / count_safe
        pooled_V = pooled_V / count_safe

        # ── Step 5: chunk → doc_id mapping ───────────────────────────────────
        # All tokens in the same chunk share the same doc_id, so scatter is
        # idempotent for doc tokens.  We route query tokens to an extended
        # discard slot (index max_chunks) so they don't corrupt real chunks.
        chunk_doc_ids_ext = doc_ids.new_zeros(B, max_chunks + 1)
        discard_slot = torch.full_like(global_chunk, max_chunks)
        safe_chunk_for_did = torch.where(is_doc, global_chunk, discard_slot)
        chunk_doc_ids_ext.scatter_(1, safe_chunk_for_did,
                                   doc_ids.masked_fill(~is_doc, 0))
        chunk_doc_ids = chunk_doc_ids_ext[:, :max_chunks]

        chunk_mask = count > 0   # [B, max_chunks]

        return pooled_K, pooled_V, chunk_doc_ids, chunk_mask

    # ── Routing Scores (unchanged) ────────────────────────────────────────────

    def _compute_routing_scores(
        self,
        Q: torch.Tensor,            # [B, H, L, Dh]
        pooled_K: torch.Tensor,     # [B, C, H, Dh]
        query_mask: torch.Tensor,   # [B, L]
        chunk_mask: torch.Tensor,   # [B, C]
    ) -> torch.Tensor:
        """
        Dot-product Q × pooled_K, max over heads, mean over valid query tokens.
        Returns chunk_scores: [B, C].
        (Implementation identical to the original.)
        """
        scale = self.head_dim ** -0.5
        K_T   = pooled_K.permute(0, 2, 3, 1)                     # [B, H, Dh, C]
        scores = torch.matmul(Q, K_T) * scale                     # [B, H, L, C]

        q_valid = query_mask.unsqueeze(1).unsqueeze(-1)            # [B, 1, L, 1]
        c_valid = chunk_mask.unsqueeze(1).unsqueeze(2)             # [B, 1, 1, C]
        scores  = scores.masked_fill(~(q_valid & c_valid), float('-inf'))
        scores  = scores.max(dim=1).values                         # [B, L, C]

        n_q = query_mask.float().sum(dim=1, keepdim=True).clamp(min=1)
        score_sum = scores.masked_fill(~query_mask.unsqueeze(-1), 0.0).sum(dim=1)
        return (score_sum / n_q).masked_fill(~chunk_mask, float('-inf'))  # [B, C]

    # ── Doc Score Aggregation (vectorised) ───────────────────────────────────

    def _aggregate_to_docs(
        self,
        chunk_scores: torch.Tensor,    # [B, C]
        chunk_doc_ids: torch.Tensor,   # [B, C]
        chunk_mask: torch.Tensor,      # [B, C]
        max_doc_id: int = None,
    ) -> torch.Tensor:
        """
        Aggregate per-chunk scores to per-document scores via max.

        CUDA version uses scatter_reduce_ with reduce='amax' instead of
        a Python loop over doc IDs.

        Returns doc_scores: [B, max_doc_id+1]  (-inf for non-existent docs)
        """
        if max_doc_id is None:
            max_doc_id = self.max_doc_id

        # Route doc_id=0 (query) chunks to -inf BEFORE the scatter so column 0
        # stays -inf naturally.  This avoids a second in-place op after
        # scatter_reduce_ which would increment the tensor version and break autograd.
        is_real_doc     = (chunk_doc_ids > 0) & chunk_mask
        filtered_scores = chunk_scores.masked_fill(~is_real_doc, float('-inf'))

        doc_scores = chunk_scores.new_full((chunk_scores.shape[0], max_doc_id + 1), float('-inf'))

        try:
            # Single in-place scatter_reduce — no follow-up in-place writes needed.
            # include_self=True: initial -inf is in the amax, so columns receiving
            # no chunks (including col 0) keep their -inf value.
            doc_scores.scatter_reduce_(
                1, chunk_doc_ids.clamp(0, max_doc_id),
                filtered_scores, reduce='amax', include_self=True,
            )
        except (AttributeError, TypeError):
            # Fallback for PyTorch < 2.0
            for d in range(1, max_doc_id + 1):
                mask_d = (chunk_doc_ids == d) & chunk_mask
                if mask_d.any():
                    doc_scores[:, d] = chunk_scores.masked_fill(~mask_d, float('-inf')).max(dim=1).values

        return doc_scores   # col 0 is -inf (initialised + only received -inf)

    # ── Routing Loss (vectorised) ─────────────────────────────────────────────

    def _routing_loss(
        self,
        doc_scores: torch.Tensor,   # [B, max_doc_id+1]
        gold_doc_id: torch.Tensor,  # [B]  1-based
    ) -> torch.Tensor:
        """
        InfoNCE routing loss.

        CUDA version eliminates the per-sample Python loop:
          • Slice off the dummy doc-0 column → [B, max_doc_id]
          • Convert gold from 1-based to 0-based
          • Single F.cross_entropy call on all valid samples at once

        F.cross_entropy handles -inf logits correctly (they become 0 in softmax),
        so missing documents are automatically excluded from the denominator.
        """
        scores = doc_scores[:, 1:]                        # [B, D]  (D = max_doc_id)
        target = (gold_doc_id - 1).clamp(min=0)           # [B]  0-based
        valid  = (gold_doc_id > 0) & (target < scores.shape[1])
        if not valid.any():
            return doc_scores.new_tensor(0.0)
        return F.cross_entropy(scores[valid], target[valid])

    # ── Training forward ──────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        within_doc_pos: Optional[torch.Tensor] = None,   # NEW: precomputed
        attn_mask: Optional[torch.Tensor] = None,
        gold_doc_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Training forward pass.

        within_doc_pos:
          Precomputed by TinyMSA.forward() via compute_within_doc_pos().
          If None, falls back to computing it here (for standalone use).
        """
        B, L, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        if within_doc_pos is None:
            within_doc_pos = compute_within_doc_pos(doc_ids)

        Q = self.q_proj(x).view(B, L, H, Dh).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, Dh).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, Dh).transpose(1, 2)

        # Routing supervision (training only)
        routing_loss = None
        if self.training and gold_doc_id is not None:
            pooled_K, _, chunk_doc_ids, chunk_mask = self._pool_doc_kv(K, V, doc_ids, within_doc_pos)
            query_mask   = (doc_ids == 0)
            chunk_scores = self._compute_routing_scores(Q, pooled_K, query_mask, chunk_mask)
            doc_scores   = self._aggregate_to_docs(chunk_scores, chunk_doc_ids, chunk_mask)
            routing_loss = self._routing_loss(doc_scores, gold_doc_id)

        # Full attention (for correct LM loss gradients)
        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.o_proj(out), routing_loss

    # ── Inference helper (unchanged) ─────────────────────────────────────────

    @torch.no_grad()
    def get_routing_scores(
        self,
        x_docs: torch.Tensor,
        doc_ids: torch.Tensor,
        x_query: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H, Dh = self.n_heads, self.head_dim
        B = 1

        K_doc = self.k_proj(x_docs).view(B, x_docs.shape[1], H, Dh).transpose(1, 2)
        V_doc = self.v_proj(x_docs).view(B, x_docs.shape[1], H, Dh).transpose(1, 2)
        Q_qry = self.q_proj(x_query).view(B, x_query.shape[1], H, Dh).transpose(1, 2)

        within_doc_pos = compute_within_doc_pos(doc_ids)
        pooled_K, _, chunk_doc_ids, chunk_mask = self._pool_doc_kv(
            K_doc, V_doc, doc_ids, within_doc_pos
        )

        query_mask   = torch.ones(B, x_query.shape[1], dtype=torch.bool, device=x_query.device)
        chunk_scores = self._compute_routing_scores(Q_qry, pooled_K, query_mask, chunk_mask)
        doc_scores   = self._aggregate_to_docs(chunk_scores, chunk_doc_ids, chunk_mask)

        return doc_scores, chunk_doc_ids, chunk_mask


# ─── Transformer Block ────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, config: MSAConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_msa    = (layer_idx >= config.msa_layer_start)

        self.attn  = MemorySparseAttention(config) if self.is_msa else StandardAttention(config)
        self.ffn   = FeedForward(config)
        self.norm1 = RMSNorm(config.d_model)
        self.norm2 = RMSNorm(config.d_model)

    def forward(self, x, doc_ids, within_doc_pos=None, attn_mask=None, gold_doc_id=None):
        attn_out, routing_loss = self.attn(
            self.norm1(x), doc_ids, within_doc_pos,
            attn_mask=attn_mask, gold_doc_id=gold_doc_id,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, routing_loss


# ─── Full Model ───────────────────────────────────────────────────────────────

class TinyMSA(nn.Module):
    """
    TinyMSA with vectorised MSA layers.

    API identical to tinymsa/model.py except:
      - forward() precomputes within_doc_pos once and passes it to all layers
      - All MSA layers use scatter_add pooling (torch.compile-friendly)
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.config   = config
        self.tok_emb  = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.pos_emb  = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)

        self.blocks  = nn.ModuleList([TransformerBlock(config, i) for i in range(config.n_layers)])
        self.norm    = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight   # weight tying

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ── Training forward ──────────────────────────────────────────────────────

    def forward(
        self,
        input_ids:           torch.Tensor,
        doc_ids:             torch.Tensor,
        positions:           torch.Tensor,
        attn_mask:           Optional[torch.Tensor] = None,
        gold_doc_id:         Optional[torch.Tensor] = None,
        labels:              Optional[torch.Tensor] = None,
        routing_loss_weight: float = 0.1,
    ) -> Dict:
        B, L = input_ids.shape

        # Precompute within_doc_pos ONCE for the whole forward pass.
        # All MSA blocks receive it rather than recomputing it independently.
        within_doc_pos = compute_within_doc_pos(doc_ids)   # [B, L]

        pos_clamped = positions.clamp(0, self.config.max_seq_len - 1)
        x = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(pos_clamped))

        total_r_loss, n_r = None, 0
        for block in self.blocks:
            x, r_loss = block(x, doc_ids, within_doc_pos,
                              attn_mask=attn_mask, gold_doc_id=gold_doc_id)
            if r_loss is not None:
                total_r_loss = r_loss if total_r_loss is None else total_r_loss + r_loss
                n_r += 1

        logits = self.lm_head(self.norm(x))   # [B, L, V]
        result = {"logits": logits}

        if labels is not None:
            lm_loss = F.cross_entropy(
                logits[:, :-1].contiguous().view(-1, self.config.vocab_size),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
            result["lm_loss"] = lm_loss

            if total_r_loss is not None and n_r > 0:
                avg_r = total_r_loss / n_r
                result["routing_loss"] = avg_r
                result["loss"] = lm_loss + routing_loss_weight * avg_r
            else:
                result["routing_loss"] = logits.new_tensor(0.0)
                result["loss"] = lm_loss

        return result

    # ── Inference (identical to tinymsa/model.py) ─────────────────────────────

    def _encode(self, input_ids, doc_ids, positions, attn_mask=None):
        pos_c = positions.clamp(0, self.config.max_seq_len - 1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos_c)
        within = compute_within_doc_pos(doc_ids)
        for block in self.blocks:
            x, _ = block(x, doc_ids, within, attn_mask=attn_mask)
        return self.norm(x)

    @torch.no_grad()
    def route_documents(
        self,
        doc_input_ids, doc_doc_ids, doc_positions, doc_attn_mask,
        q_input_ids, q_positions,
    ) -> Tuple[List[int], torch.Tensor]:
        device = doc_input_ids.device
        H, Dh  = self.config.n_heads, self.config.d_model // self.config.n_heads
        B      = 1

        pos_c = doc_positions.clamp(0, self.config.max_seq_len - 1)
        x = self.tok_emb(doc_input_ids) + self.pos_emb(pos_c)
        within_doc = compute_within_doc_pos(doc_doc_ids)

        first_msa = None
        for block in self.blocks:
            if block.is_msa:
                first_msa = block
                break
            x, _ = block(x, doc_doc_ids, within_doc, attn_mask=doc_attn_mask)

        if first_msa is None:
            max_id = int(doc_doc_ids.max().item())
            return list(range(1, max_id + 1)), None

        q_pos_c = q_positions.clamp(0, self.config.max_seq_len - 1)
        xq      = self.tok_emb(q_input_ids) + self.pos_emb(q_pos_c)
        within_q = compute_within_doc_pos(torch.zeros_like(q_input_ids))
        for block in self.blocks:
            if block.is_msa:
                break
            xq, _ = block(xq, torch.zeros_like(q_input_ids), within_q)

        x_norm  = first_msa.norm1(x)
        xq_norm = first_msa.norm1(xq)
        doc_scores, _, _ = first_msa.attn.get_routing_scores(x_norm, doc_doc_ids, xq_norm)

        max_doc_id = int(doc_doc_ids.max().item())
        valid_docs = [d for d in range(1, max_doc_id + 1)
                      if doc_scores[0, d].item() > float('-inf')]
        k = min(self.config.top_k_docs, len(valid_docs))
        if k == 0:
            return valid_docs, doc_scores

        scores_v = torch.tensor([doc_scores[0, d].item() for d in valid_docs])
        top_k_l  = torch.topk(scores_v, k=k).indices
        selected = sorted([valid_docs[i] for i in top_k_l.tolist()])
        return selected, doc_scores

    @torch.no_grad()
    def generate(
        self,
        input_ids, doc_ids, positions,
        max_new_tokens=32, temperature=0.8, top_k=40, eos_id=2,
    ) -> List[int]:
        from .dataset import build_doc_aware_mask

        cur_ids, cur_did, cur_pos = input_ids, doc_ids, positions
        generated = []

        for _ in range(max_new_tokens):
            L = cur_ids.shape[1]
            bool_mask = build_doc_aware_mask(cur_did)
            mask_f = torch.zeros(1, 1, L, L, device=cur_ids.device)
            mask_f.masked_fill_(~bool_mask.unsqueeze(1), float('-inf'))

            pos_c   = cur_pos.clamp(0, self.config.max_seq_len - 1)
            within  = compute_within_doc_pos(cur_did)
            x = self.tok_emb(cur_ids) + self.pos_emb(pos_c)
            for block in self.blocks:
                x, _ = block(x, cur_did, within, attn_mask=mask_f)
            logits = self.lm_head(self.norm(x))[:, -1, :]

            if temperature > 0:
                logits = logits / temperature
                if top_k > 0:
                    tv, _ = torch.topk(logits, top_k, dim=-1)
                    logits[logits < tv[:, -1:]] = float('-inf')
                next_tok = torch.multinomial(F.softmax(logits, dim=-1), 1)
            else:
                next_tok = logits.argmax(-1, keepdim=True)

            tok = next_tok.item()
            if tok == eos_id:
                break
            generated.append(tok)

            next_pos = cur_pos[:, -1:] + 1
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            cur_did = torch.cat([cur_did,
                                  torch.zeros(1, 1, dtype=torch.long, device=cur_ids.device)], dim=1)
            cur_pos = torch.cat([cur_pos, next_pos], dim=1)

        return generated
