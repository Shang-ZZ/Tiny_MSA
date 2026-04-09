"""
TinyMSA configuration dataclasses.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class MSAConfig:
    """
    Tiny MSA model architecture configuration.

    Design choices (intentionally minimal for clarity):
    - Small d_model=256, n_layers=6 (first 3 standard attn, last 3 MSA)
    - pool_size=8: every 8 document tokens are compressed into 1 pooled vector
    - top_k_docs=2: during inference, only attend to the 2 most relevant documents
    - Learned positional embeddings, reset per document (document-level positions)
    """
    vocab_size: int = 4096
    max_seq_len: int = 384        # max total tokens in one forward pass
    max_doc_tokens: int = 40      # max tokens per document (incl. [DOC]/[/DOC])
    max_num_docs: int = 8         # documents per sample

    d_model: int = 256            # hidden dimension
    n_layers: int = 6             # transformer layers
    n_heads: int = 4              # attention heads (head_dim = 64)
    ffn_hidden: int = 512         # feed-forward hidden dimension

    pool_size: int = 8            # KV pooling chunk size (compress N→1)
    top_k_docs: int = 2           # top-K documents selected during inference
    msa_layer_start: int = 3      # layers [msa_layer_start, n_layers) use MSA

    dropout: float = 0.1

    # Special token IDs (must match tokenizer)
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    doc_start_id: int = 3         # [DOC]  — start of a document
    doc_end_id: int = 4           # [/DOC] — end of a document
    q_id: int = 5                 # [Q]    — start of question
    a_id: int = 6                 # [A]    — start of answer


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    batch_size: int = 16
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    max_steps: int = 10000
    warmup_steps: int = 200
    eval_interval: int = 200
    checkpoint_interval: int = 500
    grad_clip: float = 1.0
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)

    # Auxiliary routing loss weight: total_loss = lm_loss + w * routing_loss
    routing_loss_weight: float = 0.1
