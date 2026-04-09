"""
TinyMSA Inference — 3-stage MSA pipeline.

Demonstrates the core MSA inference design in a clear, runnable way:

  Stage 1 — Prefill:
    Encode all N documents independently. Each document's tokens attend only
    within their own document (no cross-doc contamination). Compute and store
    the pooled KV cache (compressed representation for routing).

  Stage 2 — Route:
    Use the question's query states to score each document's compressed KV.
    Select the top-K most relevant documents. Print which were chosen.

  Stage 3 — Generate:
    Build a new context from [selected_doc_tokens + question + [A]].
    Run standard auto-regressive generation attending to this sparse context.

    Key insight: instead of attending to ALL N documents, we only load
    top-K documents into the KV context, saving memory and compute.

Usage:
  python -m tinymsa chat                    # interactive
  python -m tinymsa chat --prompt "..."     # single turn
"""
import json
import dataclasses
from pathlib import Path
from typing import List, Optional

import torch

from .config import MSAConfig
from .model import TinyMSA
from .dataset import build_doc_aware_mask

CKPT_DIR = Path("checkpoints")
DATA_DIR  = Path("data")


class TinyMSAInference:
    """
    Wraps TinyMSA for multi-document QA inference.

    Example:
        inf = TinyMSAInference.load()
        answer, selected = inf.answer(
            docs=["Alice is 34 …", "Bob is 28 …", ...],
            question="What is Alice's pet?",
        )
        print(answer)          # "Alice's pet is a cat."
        print(selected)        # [1]  ← correctly routed to doc 1
    """

    def __init__(self, model: TinyMSA, tokenizer, config: MSAConfig):
        self.model     = model
        self.tokenizer = tokenizer
        self.config    = config
        self.vocab     = tokenizer.get_vocab()
        self.device    = next(model.parameters()).device

    # ── Loading ───────────────────────────────────────────────────────────────

    @classmethod
    def load(
        cls,
        ckpt_path: str = None,
        tokenizer_path: str = None,
        config_path: str = None,
        device: str = None,
    ):
        from tokenizers import Tokenizer

        ckpt_path      = ckpt_path      or str(CKPT_DIR / "best_model.pt")
        tokenizer_path = tokenizer_path or str(DATA_DIR  / "tokenizer.json")
        config_path    = config_path    or str(DATA_DIR  / "config.json")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load config
        with open(config_path) as f:
            cfg = MSAConfig(**json.load(f))

        # Load tokenizer
        tokenizer = Tokenizer.from_file(tokenizer_path)

        # Load model
        model = TinyMSA(cfg).to(device)
        ckpt  = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        n = model.param_count()
        print(f"Loaded TinyMSA ({n/1e6:.1f}M params) from {ckpt_path}")
        return cls(model, tokenizer, cfg)

    # ── Tokenization helpers ──────────────────────────────────────────────────

    def _build_doc_tensors(self, docs: List[str]):
        """Tokenize all documents into parallel arrays."""
        vocab = self.vocab
        doc_start = vocab["[DOC]"]
        doc_end   = vocab["[/DOC]"]
        max_content = self.config.max_doc_tokens - 2

        input_ids, doc_ids, positions = [], [], []
        for i, doc_text in enumerate(docs):
            content = self.tokenizer.encode(doc_text).ids[:max_content]
            toks    = [doc_start] + content + [doc_end]
            input_ids.extend(toks)
            doc_ids.extend([i + 1] * len(toks))
            positions.extend(list(range(len(toks))))

        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        did = torch.tensor([doc_ids],   dtype=torch.long, device=self.device)
        pos = torch.tensor([positions], dtype=torch.long, device=self.device)
        return ids, did, pos

    def _build_doc_attn_mask(self, doc_did: torch.Tensor) -> torch.Tensor:
        """Build the doc-parallel attention mask (no cross-doc attention)."""
        L = doc_did.shape[1]
        bool_mask = build_doc_aware_mask(doc_did)           # [1, L, L]
        mask_f    = torch.zeros(1, 1, L, L, device=self.device)
        mask_f.masked_fill_(~bool_mask.unsqueeze(1), float('-inf'))
        return mask_f

    def _build_query_tensors(self, question: str):
        """Tokenize the question."""
        q_id     = self.vocab["[Q]"]
        q_tokens = self.tokenizer.encode(question).ids[:24]
        toks     = [q_id] + q_tokens
        ids = torch.tensor([toks], dtype=torch.long, device=self.device)
        pos = torch.tensor([list(range(len(toks)))], dtype=torch.long, device=self.device)
        return ids, pos

    def _build_context(
        self,
        doc_ids_t: torch.Tensor,    # [1, L_doc]
        doc_did:   torch.Tensor,    # [1, L_doc]
        doc_pos:   torch.Tensor,    # [1, L_doc]
        q_ids:     torch.Tensor,    # [1, L_q]
        q_pos:     torch.Tensor,    # [1, L_q]
        selected_doc_ids: List[int],
    ):
        """
        Assemble: [selected_doc_tokens] + [question_tokens] + [[A] token].
        This is the sparse context — only selected documents are included.
        """
        vocab = self.vocab
        a_id  = vocab["[A]"]
        L_doc = doc_ids_t.shape[1]

        # Mask for selected documents
        sel_mask = torch.zeros(L_doc, dtype=torch.bool, device=self.device)
        for d in selected_doc_ids:
            sel_mask |= (doc_did[0] == d)

        sel_ids = doc_ids_t[0][sel_mask]
        sel_did = doc_did[0][sel_mask]
        sel_pos = doc_pos[0][sel_mask]

        # Append [Q] question tokens
        combined_ids = torch.cat([sel_ids, q_ids[0]])
        combined_did = torch.cat([sel_did,
                                   torch.zeros(q_ids.shape[1], dtype=torch.long, device=self.device)])
        combined_pos = torch.cat([sel_pos, q_pos[0]])

        # Append [A] token
        a_tok = torch.tensor([a_id], dtype=torch.long, device=self.device)
        combined_ids = torch.cat([combined_ids, a_tok])
        combined_did = torch.cat([combined_did, torch.zeros(1, dtype=torch.long, device=self.device)])
        combined_pos = torch.cat([combined_pos,
                                   torch.tensor([q_pos[0, -1].item() + 1],
                                                dtype=torch.long, device=self.device)])

        return (
            combined_ids.unsqueeze(0),  # [1, L_ctx]
            combined_did.unsqueeze(0),
            combined_pos.unsqueeze(0),
        )

    # ── Main inference ────────────────────────────────────────────────────────

    @torch.no_grad()
    def answer(
        self,
        docs: List[str],
        question: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 1,
        verbose: bool = True,
    ) -> tuple:
        """
        Answer a question given a list of documents.

        Args:
          docs            — list of document strings
          question        — question string
          max_new_tokens  — max generation tokens
          temperature     — sampling temperature (0 = greedy)
          verbose         — print routing information

        Returns:
          (answer_text, selected_doc_ids)
        """
        # ── Stage 1: Prefill ──────────────────────────────────────────────────
        doc_ids_t, doc_did, doc_pos = self._build_doc_tensors(docs)
        doc_mask = self._build_doc_attn_mask(doc_did)
        q_ids, q_pos = self._build_query_tensors(question)

        if verbose:
            print(f"\n[Stage 1] Prefill: encoded {len(docs)} documents "
                  f"({doc_ids_t.shape[1]} tokens total)")

        # ── Stage 2: Route ────────────────────────────────────────────────────
        selected_doc_ids, doc_scores = self.model.route_documents(
            doc_ids_t, doc_did, doc_pos, doc_mask, q_ids, q_pos
        )

        if verbose:
            print(f"[Stage 2] Routing: top-{self.config.top_k_docs} documents selected")
            if doc_scores is not None:
                max_doc = int(doc_did.max().item())
                for d in range(1, max_doc + 1):
                    score = doc_scores[0, d].item()
                    marker = " ← selected" if d in selected_doc_ids else ""
                    score_str = f"{score:.3f}" if score > float('-inf') else "-inf"
                    doc_preview = docs[d - 1][:50].replace('\n', ' ')
                    print(f"  Doc {d} (score={score_str}): {doc_preview}…{marker}")

        # ── Stage 3: Sparse Generation ────────────────────────────────────────
        ctx_ids, ctx_did, ctx_pos = self._build_context(
            doc_ids_t, doc_did, doc_pos, q_ids, q_pos, selected_doc_ids
        )

        if verbose:
            total_toks = doc_ids_t.shape[1]
            sparse_toks = ctx_ids.shape[1]
            print(f"[Stage 3] Sparse generation: "
                  f"context reduced from {total_toks} → {sparse_toks} tokens "
                  f"({100*sparse_toks/total_toks:.0f}% of full context)")

        generated_ids = self.model.generate(
            ctx_ids, ctx_did, ctx_pos,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=self.vocab.get("[EOS]", 2),
        )
        answer_text = self.tokenizer.decode(generated_ids)

        return answer_text, selected_doc_ids

    # ── Interactive chat ──────────────────────────────────────────────────────

    def chat(self, prompt: Optional[str] = None):
        """
        Interactive multi-document QA demo.

        In interactive mode, you enter 8 document texts one by one,
        then ask questions. Shows the routing decision for each question.
        """
        from .generate_data import make_sample, person_to_doc, QUESTION_TYPES

        import random

        print("\n" + "=" * 60)
        print("TinyMSA — Memory Sparse Attention Demo")
        print("=" * 60)
        print(f"Model: {self.model.param_count()/1e6:.1f}M params | "
              f"top_k_docs={self.config.top_k_docs} | pool_size={self.config.pool_size}")
        print("=" * 60)

        if prompt:
            # Single-turn: auto-generate a sample and answer the given question
            sample = make_sample(self.config.max_num_docs)
            docs = sample["docs"]
            print("\nAuto-generated documents:")
            for i, d in enumerate(docs, 1):
                print(f"  [{i}] {d[:80]}…")
            print(f"\nQuestion: {prompt}")
            ans, sel = self.answer(docs, prompt, verbose=True)
            print(f"\nAnswer: {ans}")
            return

        # Interactive: let user supply or auto-generate docs
        while True:
            print("\nOptions:")
            print("  [a] Auto-generate a random QA sample")
            print("  [q] Quit")
            choice = input("Choice: ").strip().lower()

            if choice == "q":
                break

            if choice == "a":
                sample = make_sample(self.config.max_num_docs)
                docs     = sample["docs"]
                question = sample["question"]
                gold_doc = sample["gold_doc_id"]
                gold_ans = sample["answer"]

                print(f"\nDocuments ({len(docs)} total):")
                for i, d in enumerate(docs, 1):
                    print(f"  [Doc {i}] {d}")

                print(f"\nQuestion: {question}")
                print(f"Gold doc: {gold_doc} | Gold answer: {gold_ans}")

                predicted, selected = self.answer(docs, question, verbose=True)
                print(f"\nPredicted: {predicted}")
                correct = gold_doc in selected
                print(f"Routing {'✓ correct' if correct else '✗ wrong'} "
                      f"(selected={selected}, gold={gold_doc})")
