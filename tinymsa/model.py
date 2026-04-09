"""
TinyMSA Model — Simplified Memory Sparse Attention Transformer.

This file is the educational heart of the project.
It demonstrates the three core innovations from MSA-main in ~300 lines:

  1. KV Compression (MemorySparseAttention._pool_doc_kv)
     Each document's key/value cache is compressed by average-pooling every
     `pool_size` consecutive tokens into a single representative vector.
     Compression ratio: pool_size:1 (default 8:1).

  2. Neural Routing (MemorySparseAttention._compute_routing_scores)
     The query's Q states are compared against compressed document K states
     to produce a relevance score per document. Top-K documents are selected.
     This routing is learned end-to-end via an auxiliary InfoNCE-style loss.

  3. Three-Stage Inference (TinyMSA.route_documents + generate)
     Stage 1 — Prefill:  Encode all N documents, build pooled KV.
     Stage 2 — Route:    Score each document; pick top-K.
     Stage 3 — Generate: Auto-regressive generation attending only to top-K docs.

Intentional simplifications vs MSA-main:
  - No flash-attn (uses torch F.scaled_dot_product_attention)
  - No GQA / RoPE (uses learned positional embeddings per document)
  - Single-GPU only
  - Python loops for pooling (readable; vectorizable for production)

Reference: Memory Sparse Attention, EverMind AI (arxiv 2603.23516)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple

from .config import MSAConfig


# ─── Building blocks ──────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Qwen3 / LLaMA style)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class FeedForward(nn.Module):
    """SwiGLU feed-forward network (gate × up → down)."""

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up   = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down = nn.Linear(config.ffn_hidden, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


# ─── Standard Attention ───────────────────────────────────────────────────────

class StandardAttention(nn.Module):
    """
    Vanilla multi-head attention (used for early layers).
    Accepts the same interface as MemorySparseAttention so blocks are swappable.
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model = config.d_model

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.drop_p = config.dropout

    def forward(
        self,
        x: torch.Tensor,                           # [B, L, D]
        doc_ids: torch.Tensor,                     # [B, L] — unused here
        attn_mask: Optional[torch.Tensor] = None,  # [B, 1, L, L]
        gold_doc_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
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
        return self.o_proj(out), None   # (output, routing_loss=None)


# ─── Memory Sparse Attention ─────────────────────────────────────────────────

class MemorySparseAttention(nn.Module):
    """
    Memory Sparse Attention layer.

    During TRAINING:
      • Runs full attention (uses the doc-aware mask from the dataset).
      • Simultaneously computes routing scores via pooled document keys.
      • Returns an auxiliary routing loss that trains the router to assign
        high scores to the document containing the answer.

    During INFERENCE:
      • Stage 1: pool_doc_kv() compresses each doc's KV cache.
      • Stage 2: route() scores each document via the compressed keys.
      • Stage 3: Standard attention over only the top-K selected docs.
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.n_heads  = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model  = config.d_model
        self.pool_size  = config.pool_size
        self.top_k_docs = config.top_k_docs

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.drop_p = config.dropout

    # ── KV Compression ────────────────────────────────────────────────────────

    def _pool_doc_kv(
        self,
        K: torch.Tensor,        # [B, H, L, Dh]
        V: torch.Tensor,        # [B, H, L, Dh]
        doc_ids: torch.Tensor,  # [B, L]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Average-pool document K and V into fixed-size chunks.

        Algorithm:
          For each sample in the batch:
            For each document (doc_id > 0):
              Split its tokens into consecutive chunks of `pool_size`.
              Compute mean(K) and mean(V) per chunk.

        This compresses N document tokens into ≤ ceil(N/pool_size) vectors,
        giving a compact representation for efficient routing.

        Returns:
          pooled_K:      [B, max_chunks, H, Dh]
          pooled_V:      [B, max_chunks, H, Dh]
          chunk_doc_ids: [B, max_chunks]  — which document each chunk belongs to
          chunk_mask:    [B, max_chunks]  bool — True for valid (non-padded) chunks
        """
        B, H, L, Dh = K.shape
        device = K.device

        batch_pK, batch_pV, batch_did = [], [], []
        max_chunks = 0

        for b in range(B):
            pK, pV, pd = [], [], []
            unique_docs = doc_ids[b][doc_ids[b] > 0].unique(sorted=True)

            for doc_id in unique_docs:
                tok_mask = (doc_ids[b] == doc_id)         # [L]
                K_doc = K[b, :, tok_mask, :]              # [H, n, Dh]
                V_doc = V[b, :, tok_mask, :]
                n = K_doc.shape[1]

                for start in range(0, n, self.pool_size):
                    end = min(start + self.pool_size, n)
                    pK.append(K_doc[:, start:end, :].mean(dim=1))  # [H, Dh]
                    pV.append(V_doc[:, start:end, :].mean(dim=1))
                    pd.append(doc_id)

            if pK:
                batch_pK.append(torch.stack(pK, dim=0))   # [nc, H, Dh]
                batch_pV.append(torch.stack(pV, dim=0))
                batch_did.append(torch.stack(pd))          # [nc]
                max_chunks = max(max_chunks, len(pK))
            else:
                batch_pK.append(None)
                batch_pV.append(None)
                batch_did.append(None)

        # Pad to max_chunks
        pooled_K      = K.new_zeros(B, max_chunks, H, Dh)
        pooled_V      = V.new_zeros(B, max_chunks, H, Dh)
        chunk_doc_ids = doc_ids.new_zeros(B, max_chunks)
        chunk_mask    = torch.zeros(B, max_chunks, dtype=torch.bool, device=device)

        for b in range(B):
            if batch_pK[b] is not None:
                nc = batch_pK[b].shape[0]
                pooled_K[b, :nc]      = batch_pK[b]
                pooled_V[b, :nc]      = batch_pV[b]
                chunk_doc_ids[b, :nc] = batch_did[b]
                chunk_mask[b, :nc]    = True

        return pooled_K, pooled_V, chunk_doc_ids, chunk_mask

    # ── Routing Scores ────────────────────────────────────────────────────────

    def _compute_routing_scores(
        self,
        Q: torch.Tensor,            # [B, H, L, Dh]
        pooled_K: torch.Tensor,     # [B, C, H, Dh]  compressed doc keys
        query_mask: torch.Tensor,   # [B, L]  True for question/answer tokens
        chunk_mask: torch.Tensor,   # [B, C]  True for valid chunks
    ) -> torch.Tensor:
        """
        Compute how relevant each document chunk is to the query.

        Steps:
          1. Dot-product: Q [B,H,L,Dh] × pooled_K^T [B,H,Dh,C] → [B,H,L,C]
          2. Max over attention heads  → [B, L, C]
          3. Mean over valid query positions → [B, C]

        Returns:
          scores: [B, C]  — relevance score per chunk (-inf for invalid chunks)
        """
        scale = self.head_dim ** -0.5
        # [B, H, Dh, C]
        K_T = pooled_K.permute(0, 2, 3, 1)
        # [B, H, L, C]
        scores = torch.matmul(Q, K_T) * scale

        q_valid = query_mask.unsqueeze(1).unsqueeze(-1)  # [B, 1, L, 1]
        c_valid = chunk_mask.unsqueeze(1).unsqueeze(2)   # [B, 1, 1, C]
        scores  = scores.masked_fill(~(q_valid & c_valid), float('-inf'))

        scores = scores.max(dim=1).values  # max over heads → [B, L, C]

        # Mean over valid query tokens
        n_q = query_mask.float().sum(dim=1, keepdim=True).clamp(min=1)  # [B, 1]
        score_sum = scores.masked_fill(~query_mask.unsqueeze(-1), 0.0).sum(dim=1)
        scores_out = (score_sum / n_q).masked_fill(~chunk_mask, float('-inf'))

        return scores_out   # [B, C]

    def _aggregate_to_docs(
        self,
        chunk_scores: torch.Tensor,    # [B, C]
        chunk_doc_ids: torch.Tensor,   # [B, C]
        chunk_mask: torch.Tensor,      # [B, C]
        max_doc_id: int,
    ) -> torch.Tensor:
        """
        Aggregate per-chunk scores to per-document scores via max.

        Returns:
          doc_scores: [B, max_doc_id+1]  (-inf for non-existent documents)
        """
        B = chunk_scores.shape[0]
        doc_scores = chunk_scores.new_full((B, max_doc_id + 1), float('-inf'))

        for d in range(1, max_doc_id + 1):
            doc_mask = (chunk_doc_ids == d) & chunk_mask   # [B, C]
            if doc_mask.any():
                doc_scores[:, d] = chunk_scores.masked_fill(~doc_mask, float('-inf')).max(dim=1).values

        return doc_scores   # doc_scores[:, 0] is always -inf (not a real doc)

    # ── Routing Loss ──────────────────────────────────────────────────────────

    def _routing_loss(
        self,
        doc_scores: torch.Tensor,   # [B, max_doc+1]
        gold_doc_id: torch.Tensor,  # [B]
    ) -> torch.Tensor:
        """
        InfoNCE-style routing loss.

        The model should rank the gold document highest among all documents.
        Implemented as cross-entropy over valid document scores.

        This loss trains the router end-to-end: gradients flow back through
        chunk_scores → pooled_K → K (k_proj weights) and through Q (q_proj).
        """
        losses = []
        for b in range(doc_scores.shape[0]):
            valid = doc_scores[b] > float('-inf')
            if valid.sum() < 2:
                continue
            scores      = doc_scores[b][valid]              # [n_valid]
            valid_idxs  = valid.nonzero(as_tuple=False).squeeze(1)
            gold        = gold_doc_id[b].item()
            gold_pos    = (valid_idxs == gold).nonzero(as_tuple=False)
            if gold_pos.numel() == 0:
                continue
            target = gold_pos[0, 0]
            losses.append(F.cross_entropy(scores.unsqueeze(0), target.unsqueeze(0)))

        if not losses:
            return doc_scores.new_tensor(0.0)
        return torch.stack(losses).mean()

    # ── Training forward ──────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        gold_doc_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Training forward pass.

        Runs FULL attention (for correct LM loss gradients) and simultaneously
        computes routing scores for the auxiliary routing loss.

        The routing loss does NOT restrict what the attention attends to —
        it purely trains the router network to predict the correct document.
        At inference time, the trained router enables true sparse attention.
        """
        B, L, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        Q = self.q_proj(x).view(B, L, H, Dh).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, Dh).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, Dh).transpose(1, 2)

        # ── Routing (training supervision) ──
        routing_loss = None
        if self.training and gold_doc_id is not None:
            pooled_K, _, chunk_doc_ids, chunk_mask = self._pool_doc_kv(K, V, doc_ids)
            query_mask   = (doc_ids == 0)                       # [B, L]
            chunk_scores = self._compute_routing_scores(Q, pooled_K, query_mask, chunk_mask)
            max_doc_id   = int(doc_ids.max().item())
            doc_scores   = self._aggregate_to_docs(chunk_scores, chunk_doc_ids, chunk_mask, max_doc_id)
            routing_loss = self._routing_loss(doc_scores, gold_doc_id)

        # ── Full attention (LM loss) ──
        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.o_proj(out), routing_loss

    # ── Inference utilities ───────────────────────────────────────────────────

    @torch.no_grad()
    def get_routing_scores(
        self,
        x_docs: torch.Tensor,    # [1, L_doc, D]  — encoded document tokens
        doc_ids: torch.Tensor,   # [1, L_doc]
        x_query: torch.Tensor,   # [1, L_q, D]    — encoded query tokens
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inference Stage 2 helper: compute per-document relevance scores.

        Returns:
          doc_scores:    [1, max_doc_id+1]
          chunk_doc_ids: [1, C]
          chunk_mask:    [1, C]
        """
        H, Dh = self.n_heads, self.head_dim
        L_doc, L_q = x_docs.shape[1], x_query.shape[1]
        B = 1

        K_doc = self.k_proj(x_docs).view(B, L_doc, H, Dh).transpose(1, 2)
        V_doc = self.v_proj(x_docs).view(B, L_doc, H, Dh).transpose(1, 2)
        Q_qry = self.q_proj(x_query).view(B, L_q, H, Dh).transpose(1, 2)

        pooled_K, _, chunk_doc_ids, chunk_mask = self._pool_doc_kv(K_doc, V_doc, doc_ids)

        # All query tokens contribute to scoring
        query_mask   = torch.ones(B, L_q, dtype=torch.bool, device=x_query.device)
        chunk_scores = self._compute_routing_scores(Q_qry, pooled_K, query_mask, chunk_mask)

        max_doc_id = int(doc_ids.max().item())
        doc_scores = self._aggregate_to_docs(chunk_scores, chunk_doc_ids, chunk_mask, max_doc_id)

        return doc_scores, chunk_doc_ids, chunk_mask


# ─── Transformer Block ────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One transformer layer: pre-norm attention + pre-norm FFN.

    Layer index determines attention type:
      idx < msa_layer_start  →  StandardAttention  (full attention, no routing)
      idx >= msa_layer_start →  MemorySparseAttention  (routing-aware)
    """

    def __init__(self, config: MSAConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_msa = (layer_idx >= config.msa_layer_start)

        self.attn  = MemorySparseAttention(config) if self.is_msa else StandardAttention(config)
        self.ffn   = FeedForward(config)
        self.norm1 = RMSNorm(config.d_model)
        self.norm2 = RMSNorm(config.d_model)

    def forward(self, x, doc_ids, attn_mask=None, gold_doc_id=None):
        attn_out, routing_loss = self.attn(
            self.norm1(x), doc_ids, attn_mask=attn_mask, gold_doc_id=gold_doc_id
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, routing_loss


# ─── Full Model ───────────────────────────────────────────────────────────────

class TinyMSA(nn.Module):
    """
    Tiny Memory Sparse Attention language model.

    Architecture (default ~9M parameters):
      Token embedding + per-document positional embedding
      Layers 0-2: StandardAttention blocks
      Layers 3-5: MemorySparseAttention blocks
      Final RMSNorm + LM head (weight-tied to embeddings)

    Training:
      Loss = LM cross-entropy + routing_loss_weight × routing_loss
      The routing loss teaches layers 3-5 to score documents correctly.

    Inference:
      1. route_documents(docs, question) → top-K doc indices + scores
      2. generate(docs, question) → (answer_text, selected_doc_ids)
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.n_layers)
        ])
        self.norm    = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: token embedding ↔ LM head
        self.lm_head.weight = self.tok_emb.weight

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
        input_ids: torch.Tensor,                    # [B, L]
        doc_ids: torch.Tensor,                      # [B, L]
        positions: torch.Tensor,                    # [B, L]  per-doc positions
        attn_mask: Optional[torch.Tensor] = None,   # [B, 1, L, L]
        gold_doc_id: Optional[torch.Tensor] = None, # [B]
        labels: Optional[torch.Tensor] = None,      # [B, L]
        routing_loss_weight: float = 0.1,
    ) -> Dict:
        B, L = input_ids.shape

        pos_clamped = positions.clamp(0, self.config.max_seq_len - 1)
        x = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(pos_clamped))

        total_r_loss, n_r = None, 0
        for block in self.blocks:
            x, r_loss = block(x, doc_ids, attn_mask=attn_mask, gold_doc_id=gold_doc_id)
            if r_loss is not None:
                total_r_loss = r_loss if total_r_loss is None else total_r_loss + r_loss
                n_r += 1

        logits = self.lm_head(self.norm(x))    # [B, L, V]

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

    # ── Inference ─────────────────────────────────────────────────────────────

    def _encode(
        self,
        input_ids: torch.Tensor,   # [1, L]
        doc_ids: torch.Tensor,     # [1, L]
        positions: torch.Tensor,   # [1, L]
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for a single sequence (no loss computation)."""
        pos_c = positions.clamp(0, self.config.max_seq_len - 1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos_c)
        for block in self.blocks:
            x, _ = block(x, doc_ids, attn_mask=attn_mask)
        return self.norm(x)

    @torch.no_grad()
    def route_documents(
        self,
        doc_input_ids: torch.Tensor,   # [1, L_doc]
        doc_doc_ids: torch.Tensor,     # [1, L_doc]
        doc_positions: torch.Tensor,   # [1, L_doc]
        doc_attn_mask: torch.Tensor,   # [1, 1, L_doc, L_doc]
        q_input_ids: torch.Tensor,     # [1, L_q]
        q_positions: torch.Tensor,     # [1, L_q]
    ) -> Tuple[List[int], torch.Tensor]:
        """
        Stage 1+2: Encode documents and route to the top-K most relevant ones.

        Returns:
          selected_doc_ids: list of selected document indices (1-based)
          doc_scores:       [1, max_doc_id+1] raw routing scores
        """
        device = doc_input_ids.device

        # Encode documents up to (but not including) the first MSA layer
        pos_c = doc_positions.clamp(0, self.config.max_seq_len - 1)
        x = self.tok_emb(doc_input_ids) + self.pos_emb(pos_c)

        first_msa_block = None
        for block in self.blocks:
            if block.is_msa:
                first_msa_block = block
                break
            x, _ = block(x, doc_doc_ids, attn_mask=doc_attn_mask)

        if first_msa_block is None:
            max_id = int(doc_doc_ids.max().item())
            return list(range(1, max_id + 1)), None

        # Encode query through the same early layers
        q_pos_c = q_positions.clamp(0, self.config.max_seq_len - 1)
        xq = self.tok_emb(q_input_ids) + self.pos_emb(q_pos_c)
        for block in self.blocks:
            if block.is_msa:
                break
            xq, _ = block(xq, torch.zeros_like(q_input_ids), attn_mask=None)

        # Use first MSA layer's router to score documents
        x_norm  = first_msa_block.norm1(x)
        xq_norm = first_msa_block.norm1(xq)
        doc_scores, _, _ = first_msa_block.attn.get_routing_scores(x_norm, doc_doc_ids, xq_norm)

        # Select top-K
        max_doc_id = int(doc_doc_ids.max().item())
        valid_docs = [d for d in range(1, max_doc_id + 1)
                      if doc_scores[0, d].item() > float('-inf')]
        k = min(self.config.top_k_docs, len(valid_docs))
        if k == 0:
            return valid_docs, doc_scores

        scores_valid = torch.tensor([doc_scores[0, d].item() for d in valid_docs])
        top_k_local  = torch.topk(scores_valid, k=k).indices
        selected = sorted([valid_docs[i] for i in top_k_local.tolist()])
        return selected, doc_scores

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,    # [1, L_ctx]  already assembled context
        doc_ids: torch.Tensor,      # [1, L_ctx]
        positions: torch.Tensor,    # [1, L_ctx]
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int = 2,
    ) -> List[int]:
        """
        Auto-regressive generation with the given context.
        Returns list of generated token IDs (excluding EOS).
        """
        from .dataset import build_doc_aware_mask

        cur_ids = input_ids
        cur_did = doc_ids
        cur_pos = positions
        generated = []

        for _ in range(max_new_tokens):
            L = cur_ids.shape[1]
            # Rebuild mask each step (simple approach for educational clarity)
            bool_mask = build_doc_aware_mask(cur_did)              # [1, L, L]
            mask_f = torch.zeros(1, 1, L, L, device=cur_ids.device)
            mask_f.masked_fill_(~bool_mask.unsqueeze(1), float('-inf'))

            pos_c = cur_pos.clamp(0, self.config.max_seq_len - 1)
            x = self.tok_emb(cur_ids) + self.pos_emb(pos_c)
            for block in self.blocks:
                x, _ = block(x, cur_did, attn_mask=mask_f)
            logits = self.lm_head(self.norm(x))[:, -1, :]   # [1, V]

            if temperature > 0:
                logits = logits / temperature
                if top_k > 0:
                    topk_vals, _ = torch.topk(logits, top_k, dim=-1)
                    logits[logits < topk_vals[:, -1:]] = float('-inf')
                next_tok = torch.multinomial(F.softmax(logits, dim=-1), 1)
            else:
                next_tok = logits.argmax(-1, keepdim=True)

            tok = next_tok.item()
            if tok == eos_id:
                break
            generated.append(tok)

            # Append the new token
            next_pos = cur_pos[:, -1:] + 1
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            cur_did = torch.cat([cur_did, torch.zeros(1, 1, dtype=torch.long, device=cur_ids.device)], dim=1)
            cur_pos = torch.cat([cur_pos, next_pos], dim=1)

        return generated
