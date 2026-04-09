# TinyMSA

**A minimal, educational implementation of Memory Sparse Attention (MSA).**

Built in the spirit of [GuppyLM](../guppylm-main) — complete pipeline, from-scratch, single file per concept — but implementing the core ideas from [MSA-main](../MSA-main) (EverMind AI, arXiv 2603.23516).

---

## What This Demonstrates

MSA-main handles **100M token** contexts on 2×A800 GPUs by combining three ideas.  
TinyMSA teaches all three in ~500 lines of pure PyTorch:

| Concept | MSA-main | TinyMSA |
|---------|----------|---------|
| KV Compression | average-pool chunks of 64 tokens | pool_size=8, Python loops |
| Neural Routing | Q×pooled-K cosine sim, top-K docs | same, without flash-attn |
| Sparse Attention | only top-K docs in flash-attn | only top-K docs in F.sdpa |
| Auxiliary Loss | InfoNCE over doc scores | cross-entropy over doc scores |
| Position Encoding | document-level RoPE | learned pos embeddings, reset per doc |
| Scale | 3B params, 100M tokens | ~9M params, 8 docs × 40 tokens |

---

## Quick Start

```bash
pip install torch tokenizers tqdm
```

```bash
# Step 1: Generate 40K synthetic QA samples + train BPE tokenizer (~30s)
python -m tinymsa prepare

# Step 2: Train the model (~10 min on GPU, ~30 min on CPU)
python -m tinymsa train

# Step 3: Interactive demo
python -m tinymsa chat
```

---

## The Task

Each training sample has **8 person-profile documents** and a question about one person:

```
[DOC] Alice is 34 years old. Alice works as a pilot. Alice has a cat as a pet.
      Alice lives in London. Alice's hobby is painting. [/DOC]
[DOC] Bob is 28 years old. Bob works as a chef. Bob has a dog as a pet.
      Bob lives in Paris. Bob's hobby is cycling. [/DOC]
... (6 more documents)
[Q] What is Alice's pet? [A] Alice's pet is a cat.
```

The model must:
1. **Route** to the relevant document (Doc 1 for Alice questions)
2. **Generate** the correct answer from that document

---

## Three-Stage Inference

```
Stage 1 — Prefill
  Encode all 8 documents independently.
  Each doc attends only within itself (no cross-doc contamination).
  Compress each doc's KV cache: every 8 tokens → 1 pooled vector.

Stage 2 — Route
  Use the question's Q states to score each document's pooled K.
  Select top-2 most relevant documents.
  Print: Doc 1 (score=0.832) ← selected
         Doc 3 (score=0.241)
         ... (6 more, not selected)

Stage 3 — Sparse Generation
  Build context: [selected_doc_tokens + question + [A]]
  Run standard auto-regressive generation attending to this sparse context.
  Context: 320 tokens → 90 tokens (28% of full context)
```

---

## Architecture

```
TinyMSA (~9M parameters)
├── Token embedding (4096 × 256)
├── Positional embedding (384 × 256)  — resets per document
│
├── Layer 0: StandardAttention        — full attention, no routing
├── Layer 1: StandardAttention
├── Layer 2: StandardAttention
│
├── Layer 3: MemorySparseAttention    ← routing starts here
├── Layer 4: MemorySparseAttention
├── Layer 5: MemorySparseAttention
│
└── RMSNorm + LM head (tied with embedding)
```

Each `MemorySparseAttention` layer:
- Training: full attention + auxiliary routing loss
- Inference: pools doc KV, routes, sparse attention over top-K

---

## Training

```
Loss = LM loss + 0.1 × routing loss

LM loss:      cross-entropy over answer tokens (standard next-token prediction)
Routing loss: cross-entropy over document scores
              (gold document should rank highest among all 8)

Optimizer:    AdamW, lr=3e-4, warmup 200 steps, cosine decay to 3e-5
```

---

## File Structure

```
tinymsa/
├── config.py        — MSAConfig, TrainConfig dataclasses
├── generate_data.py — synthetic multi-doc QA (person profiles, 5 question types)
├── prepare_data.py  — BPE tokenizer training + dataset encoding
├── dataset.py       — TinyMSADataset, build_doc_aware_mask, collate_fn
├── model.py         — StandardAttention, MemorySparseAttention, TinyMSA
├── train.py         — training loop (LM + routing loss)
├── inference.py     — 3-stage inference + interactive chat
└── __main__.py      — CLI entry point
```

---

## Key Code Locations

| What | Where |
|------|-------|
| KV pooling | `model.py` `MemorySparseAttention._pool_doc_kv()` |
| Routing scores | `model.py` `MemorySparseAttention._compute_routing_scores()` |
| Routing loss | `model.py` `MemorySparseAttention._routing_loss()` |
| Doc-aware attention mask | `dataset.py` `build_doc_aware_mask()` |
| 3-stage inference | `inference.py` `TinyMSAInference.answer()` |

---

## vs GuppyLM

| | GuppyLM | TinyMSA |
|-|---------|---------|
| Task | Roleplay as a fish | Multi-document QA |
| Architecture | Vanilla Transformer | Transformer + MSA layers |
| Key innovation | Educational simplicity | KV compression + routing |
| Params | 8.7M | ~9M |
| Training time | ~5 min (T4) | ~10 min (T4) |
| Key file | `model.py` 200 lines | `model.py` 350 lines |

---

## Reference

- [Memory Sparse Attention](https://arxiv.org/abs/2603.23516), EverMind AI
- [GuppyLM](https://github.com/arman-bd/guppylm) — structural inspiration
