# TinyMSA

**A minimal, educational implementation of Memory Sparse Attention (MSA) in pure PyTorch.**

Built in the spirit of [GuppyLM](https://github.com/karpathy/nanoGPT) — one file per concept, no framework magic, every line readable — but implementing the core innovations from [Memory Sparse Attention](https://arxiv.org/abs/2603.23516) (EverMind AI, arXiv 2603.23516).

The repository contains two packages:

| Package | Purpose |
|---------|---------|
| `tinymsa/` | Reference implementation — readable Python, CPU/GPU |
| `tinymsa_cuda/` | GPU-optimised version — vectorised scatter ops, `torch.compile`, bf16 |

---

## Background: What is MSA?

Standard Transformers scale attention cost as O(L²) in context length. For 100M-token documents this is infeasible. MSA-main solves this with three chained ideas:

```
Documents (N × tokens)
        ↓
  KV Compression          compress each document's KV cache
  (pool_size : 1)         by average-pooling every pool_size tokens → 1 vector

        ↓
  Neural Routing          score each compressed document against the query
  (Q × pooled-K)          via dot-product; select top-K most relevant

        ↓
  Sparse Attention         full attention only over the top-K selected documents
  (top-K docs)             context window: N × tokens → K × tokens

        ↓
  Auxiliary Loss           InfoNCE / cross-entropy over routing scores
  (trained end-to-end)     forces the router to rank the gold document highest
```

TinyMSA teaches all three ideas in ~500 lines, on a toy task where the correct behaviour (routing to the right document) is perfectly measurable.

---

## The Task

Every training sample contains **8 person-profile documents** and one question about a specific attribute of one person. The model must route to the right document and generate the answer.

```
[DOC] Alice is 34 years old. Alice works as a pilot. Alice has a cat as a pet.
      Alice lives in London. Alice's hobby is painting. [/DOC]
[DOC] Bob is 28 years old. Bob works as a chef. Bob has a dog as a pet.
      Bob lives in Paris. Bob's hobby is cycling. [/DOC]
[DOC] Charlie is 41 years old. Charlie works as a doctor. ... [/DOC]
... × 5 more documents ...

[Q] What is Alice's pet? [A] Alice's pet is a cat.
```

Five question types (pet / city / job / age / hobby) × 40,000 samples gives a rich routing signal. Routing accuracy is perfectly measurable: did the model assign the highest score to Doc 1?

---

## Quick Start

```bash
pip install torch tokenizers tqdm
```

```bash
# 1. Generate 40K synthetic QA samples + train BPE tokenizer  (~30 s)
python -m tinymsa prepare

# 2. Train the model  (~10 min on GPU, ~60 min on CPU)
python -m tinymsa train

# 3. Interactive demo — auto-generates samples, shows routing decisions
python -m tinymsa chat

# 4. Architecture summary
python -m tinymsa info

# 5. Smoke test (no data needed)
python -m tinymsa quicktest
```

### GPU-optimised training

```bash
# Uses bfloat16, torch.compile, fused AdamW, gradient accumulation
python -m tinymsa_cuda train

# Or via the entry-point script (with CLI flags)
python train_cuda.py --steps 10000 --batch 32 --accum 2 --dtype bfloat16

# Benchmark: loop-based pooling vs scatter_add
python -m tinymsa_cuda benchmark --n 500

# Smoke test
python -m tinymsa_cuda quicktest
```

---

## Architecture

```
TinyMSA  (~9 M parameters, default config)
─────────────────────────────────────────────────────────
Token embedding      4096 × 256      vocab_size × d_model
Positional embedding  384 × 256      resets to 0 at each document boundary

Layer 0  StandardAttention           full causal attention, no routing
Layer 1  StandardAttention
Layer 2  StandardAttention

Layer 3  MemorySparseAttention  ──┐  routing starts here
Layer 4  MemorySparseAttention    │  all three layers supervise routing
Layer 5  MemorySparseAttention  ──┘

RMSNorm  +  LM head  (weight-tied to token embedding)
─────────────────────────────────────────────────────────
```

**Why split early / late layers?**
Early layers (0–2) build token-level representations without routing pressure.
Late layers (3–5) have access to rich features and can learn to route meaningfully.
This mirrors the MSA-main design choice.

### MemorySparseAttention layer

```
                    ┌──────── Training ────────────────────────────────────┐
                    │                                                       │
  x [B, L, D] ──→  QKV projections                                        │
                    │                                                       │
                    ├──→ _pool_doc_kv()          compress docs KV          │
                    │    each pool_size=8 tokens → 1 pooled vector        │
                    │                                                       │
                    ├──→ _compute_routing_scores()   Q × pooled-K         │
                    │    per-chunk relevance scores [B, C]                 │
                    │                                                       │
                    ├──→ _aggregate_to_docs()       max over chunks        │
                    │    per-document scores [B, N_docs]                  │
                    │                                                       │
                    ├──→ _routing_loss()            CE(scores, gold_doc)   │
                    │    auxiliary loss: gold doc should rank highest      │
                    │                                                       │
                    └──→ full F.sdpa attention ──→ output [B, L, D]        │
                         (correct LM gradients)                            │
                    └──────────────────────────────────────────────────────┘

                    ┌──────── Inference ───────────────────────────────────┐
                    │  Stage 1:  pool_doc_kv()  → compressed KV cache     │
                    │  Stage 2:  route()        → top-K doc indices       │
                    │  Stage 3:  sparse F.sdpa  → attend only top-K docs  │
                    └──────────────────────────────────────────────────────┘
```

---

## Three-Stage Inference

```
Stage 1 — Prefill
  Encode all 8 documents independently in parallel.
  Each document attends only within itself (no cross-document contamination).
  Compress each document's KV cache:
    doc tokens (e.g. 38) → pooled chunks  ceil(38 / pool_size) = 5 vectors

  Attention mask layout (doc1: 3 tokens, doc2: 3 tokens, query: 2 tokens):

       0  1  2  3  4  5  6  7
     ┌──────────────────────────┐
   0 │ 1                        │  doc1[0] sees only itself
   1 │ 1  1                     │  doc1[1] sees doc1[0,1]
   2 │ 1  1  1                  │  doc1[2] sees doc1[0,1,2]
   3 │          1               │  doc2[0] sees only itself  ← reset!
   4 │          1  1            │
   5 │          1  1  1         │
   6 │ 1  1  1  1  1  1  1     │  query[0] sees ALL previous tokens
   7 │ 1  1  1  1  1  1  1  1  │  query[1] sees ALL previous tokens
     └──────────────────────────┘

Stage 2 — Route
  Encode the question through layers 0–2 (standard attention).
  Use layer 3's router: Q_query × pooled-K_docs → scores per document.
  Select top-2 (top_k_docs=2) highest-scoring documents.

  Output:
    Doc 1 (score= 0.832) ← selected   ✓ correct document
    Doc 3 (score= 0.241)
    Doc 5 (score= 0.187)
    Doc 2 (score=-0.034)
    ...

Stage 3 — Sparse Generation
  Assemble sparse context: [selected_doc_tokens] + [Q tokens] + [[A]]
  Context length: 8 docs × 40 tokens = 320  →  2 docs × 40 + query = ~90 tokens
                  (28% of full context, no information loss for the answer)
  Standard auto-regressive generation from [A] token.
```

---

## Training

```
Loss = LM loss  +  routing_loss_weight × routing loss

LM loss:      cross-entropy over answer tokens (next-token prediction)
              labels[:, 1:] vs logits[:, :-1], padding masked with -100

Routing loss: cross-entropy over per-document scores
              the gold document must rank highest among all N documents
              computed at every MSA layer; averaged across layers

Optimizer:    AdamW  lr=3e-4  β=(0.9, 0.95)  wd=0.1
Schedule:     linear warmup 200 steps  →  cosine decay to 3e-5
Batch size:   16
Max steps:    10,000
```

**Why training uses full attention but inference uses sparse attention:**
During training, full attention ensures correct LM loss gradients (the model sees the full context). The routing loss trains the router simultaneously. At inference, the trained router is reliable enough to select the correct documents before attending.

---

## Data Pipeline

```
generate_data.py  →  40K train + 2K eval raw samples
                      8 person profiles × 5 question types

prepare_data.py   →  Step 1: train BPE tokenizer (vocab 4096) on raw text
                      Step 2: encode each sample into parallel arrays:
                        input_ids  [L]      token IDs
                        doc_ids    [L]      0=query, 1–8=documents
                        positions  [L]      per-document position (resets at boundaries)
                        gold_doc_id         which document holds the answer

                      Output: data/train.jsonl  data/eval.jsonl  data/tokenizer.json
```

**Position encoding:**
Positions reset to 0 at each document boundary. Doc 1 tokens get positions 0…37, Doc 2 tokens get positions 0…37 again, etc. This is a minimal analogue of MSA-main's document-level RoPE — the model can use absolute position within a document but not the document's global offset.

---

## `tinymsa_cuda/` — GPU-Optimised Version

The reference `tinymsa/` uses Python loops for document pooling, which prevents `torch.compile` from fusing kernels. `tinymsa_cuda/` replaces every hot loop with tensor operations and adds training-level CUDA optimisations.

### Vectorised `_pool_doc_kv`

**Original (Python loops):**
```
for b in range(B):          # batch loop
  for doc_id in unique_docs:
    for chunk in chunks:    # slice, mean
      ...
```

**CUDA (scatter_add — one kernel):**
```
1. compute_within_doc_pos(doc_ids)
   Each token's 0-based offset within its document.
   Algorithm: boundary = (doc_ids[:, i] != doc_ids[:, i-1])
              last_boundary = cummax(boundary_pos along L)
              within_pos = global_pos - last_boundary
   Fully vectorised, O(B·L), no Python loops.

2. local_chunk = within_pos // pool_size

3. doc_chunk_start = cumsum(chunks_per_doc, dim=1)
   Non-overlapping global chunk index per (batch, doc).

4. global_chunk = doc_chunk_start[doc_id] + local_chunk
   Maps every token to its unique pooled chunk slot.

5. pooled_K.scatter_add_(1, global_chunk, K_doc)
   pooled_V.scatter_add_(1, global_chunk, V_doc)
   Single fused CUDA kernel. No Python loops.

6. pooled_K /= count_per_chunk   (mean pooling)
```

Smoke-tested: loop and scatter produce identical results (atol=1e-5).

### Other vectorisations

| Function | Original | CUDA version |
|---|---|---|
| `_pool_doc_kv` | Python loops B × D × C | `scatter_add_` |
| `_aggregate_to_docs` | Python loop over doc IDs | `scatter_reduce_` amax |
| `_routing_loss` | Python loop, list of CE calls | single `F.cross_entropy` |
| `compute_within_doc_pos` | N/A (new) | boundary `cummax` trick |

### Training optimisations (`tinymsa_cuda/train.py`)

| Optimisation | Detail |
|---|---|
| **TF32** (auto) | `allow_tf32=True` — free 2–3× matmul throughput on Ampere+ (RTX 30xx/40xx, A100) |
| **bfloat16** | `torch.autocast(dtype=torch.bfloat16)` — halves bandwidth; no `GradScaler` needed (bf16 has fp32 exponent range) |
| **`torch.compile`** | `mode='reduce-overhead'` — fuses kernels, removes Python dispatch overhead |
| **Fused AdamW** | `torch.optim.AdamW(fused=True)` — single CUDA kernel for the entire parameter update |
| **Gradient accumulation** | `grad_accum_steps` micro-batches before `optimizer.step()` — larger effective batch without extra GPU memory |
| **`pin_memory` DataLoader** | `num_workers=4`, `persistent_workers=True`, `prefetch_factor=2` — CPU data prep overlaps GPU compute |
| **`zero_grad(set_to_none=True)`** | Frees gradient tensors instead of zeroing — saves memory and a bandwidth pass |

---

## File Structure

```
Tiny_MSA/
│
├── tinymsa/                     Reference implementation
│   ├── config.py                MSAConfig, TrainConfig dataclasses
│   ├── generate_data.py         Synthetic multi-doc QA generator
│   │                            (40 names × 20 jobs × 8 pets × 25 cities × 18 hobbies)
│   ├── prepare_data.py          BPE tokenizer + JSONL encoder
│   ├── dataset.py               TinyMSADataset, build_doc_aware_mask, collate_fn
│   ├── model.py                 RMSNorm, FeedForward, StandardAttention,
│   │                            MemorySparseAttention, TinyMSA
│   ├── train.py                 Training loop (LM + routing loss, AMP)
│   ├── inference.py             3-stage inference, TinyMSAInference.answer()
│   └── __main__.py              CLI: prepare / train / chat / info / quicktest
│
├── tinymsa_cuda/                GPU-optimised version
│   ├── config.py                MSAConfig + CUDATrainConfig
│   │                            (dtype, compile_model, grad_accum_steps, num_workers)
│   ├── model.py                 Vectorised MSA (scatter_add pooling, scatter_reduce routing)
│   │                            + compute_within_doc_pos()
│   ├── dataset.py               Same format; pin_memory DataLoader
│   ├── train.py                 bf16 autocast, torch.compile, fused AdamW, grad accum
│   └── __main__.py              CLI: train / quicktest / info / benchmark
│
├── train_cuda.py                Entry-point script with CLI flags
│                                (--steps, --batch, --accum, --dtype, --no-compile)
├── requirements.txt
└── README.md
```

---

## Key Code Locations

| What to read | File | What you will learn |
|---|---|---|
| KV pooling (readable) | `tinymsa/model.py` `_pool_doc_kv` | How pool_size:1 compression works |
| KV pooling (fast) | `tinymsa_cuda/model.py` `_pool_doc_kv` | Vectorised scatter_add implementation |
| `compute_within_doc_pos` | `tinymsa_cuda/model.py` | Boundary cummax trick |
| Routing scores | `tinymsa/model.py` `_compute_routing_scores` | Q × pooled-K dot-product scoring |
| Routing loss | `tinymsa/model.py` `_routing_loss` | InfoNCE-style CE loss |
| Doc-aware mask | `tinymsa/dataset.py` `build_doc_aware_mask` | Independent doc attention |
| 3-stage inference | `tinymsa/inference.py` `answer()` | Prefill → route → sparse generate |
| CUDA training loop | `tinymsa_cuda/train.py` | bf16, compile, fused AdamW, grad accum |

---

## MSA-main vs TinyMSA

| | MSA-main | TinyMSA |
|---|---|---|
| Scale | 3B parameters | ~9M parameters |
| Context | 100M tokens | 8 docs × 40 tokens (≈380 tokens) |
| KV compression | pool_size=64, flash-attn | pool_size=8, F.sdpa |
| Position encoding | Document-level RoPE | Learned embeddings, reset per doc |
| Routing | Cosine similarity | Dot-product (same idea) |
| Sparse attention | Flash-attn over top-K | F.sdpa over top-K |
| Routing loss | InfoNCE | Cross-entropy (equivalent for uniform negatives) |
| Hardware | 2 × A800 | 1 × any GPU (or CPU) |
| Purpose | Production efficiency | Educational clarity |

---

## Configuration Reference

**`MSAConfig`** (both packages, identical):

| Parameter | Default | Meaning |
|---|---|---|
| `vocab_size` | 4096 | BPE vocabulary size |
| `max_seq_len` | 384 | Maximum total tokens per sample |
| `max_doc_tokens` | 40 | Maximum tokens per document (incl. [DOC]/[/DOC]) |
| `max_num_docs` | 8 | Documents per sample |
| `d_model` | 256 | Hidden dimension |
| `n_layers` | 6 | Transformer layers |
| `n_heads` | 4 | Attention heads (head_dim = 64) |
| `ffn_hidden` | 512 | SwiGLU FFN hidden size |
| `pool_size` | 8 | Tokens per pooled chunk |
| `top_k_docs` | 2 | Documents selected at inference |
| `msa_layer_start` | 3 | First layer to use MemorySparseAttention |

**`CUDATrainConfig`** (tinymsa_cuda only):

| Parameter | Default | Meaning |
|---|---|---|
| `dtype` | `'bfloat16'` | Mixed-precision dtype |
| `compile_model` | `True` | Wrap with `torch.compile` |
| `grad_accum_steps` | `1` | Gradient accumulation steps |
| `num_workers` | `4` | DataLoader worker processes |
| `prefetch_factor` | `2` | Batches prefetched per worker |

---

## Reference

- **Paper**: [Memory Sparse Attention](https://arxiv.org/abs/2603.23516), EverMind AI (2025)
- **Concepts**: [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- **PyTorch docs**: [`torch.compile`](https://pytorch.org/docs/stable/torch.compile.html), [`scatter_reduce`](https://pytorch.org/docs/stable/generated/torch.Tensor.scatter_reduce_.html)
