"""
Configuration dataclasses for TinyMSA CUDA.

MSAConfig is identical to tinymsa/config.py.
CUDATrainConfig extends TrainConfig with GPU-specific settings.
"""
import math
from dataclasses import dataclass


@dataclass
class MSAConfig:
    """
    TinyMSA model architecture configuration.
    Identical to tinymsa/config.py — kept local so this package is self-contained.
    """
    vocab_size:      int   = 4096
    max_seq_len:     int   = 384
    max_doc_tokens:  int   = 40
    max_num_docs:    int   = 8

    d_model:         int   = 256
    n_layers:        int   = 6
    n_heads:         int   = 4
    ffn_hidden:      int   = 512

    pool_size:       int   = 8
    top_k_docs:      int   = 2
    msa_layer_start: int   = 3

    dropout:         float = 0.1

    pad_id:          int   = 0
    bos_id:          int   = 1
    eos_id:          int   = 2
    doc_start_id:    int   = 3
    doc_end_id:      int   = 4
    q_id:            int   = 5
    a_id:            int   = 6

    @property
    def max_chunks(self) -> int:
        """Maximum possible pooled chunks across all docs in one sample.
        Used as a static upper-bound so _pool_doc_kv never calls .item()
        (which would break torch.compile full-graph mode).
        """
        return self.max_num_docs * math.ceil(self.max_doc_tokens / self.pool_size)


@dataclass
class CUDATrainConfig:
    """
    Extended training config with GPU-specific knobs.

    New vs base TrainConfig
    -----------------------
    dtype            : mixed-precision dtype  ('bfloat16' | 'float16' | 'float32')
    compile_model    : wrap model with torch.compile()
    grad_accum_steps : accumulate gradients over N micro-batches before stepping
    num_workers      : DataLoader worker processes
    prefetch_factor  : per-worker prefetch queue depth
    """
    # Identical to TrainConfig ─────────────────────────────────────────────
    batch_size:           int   = 16
    learning_rate:        float = 3e-4
    min_lr:               float = 3e-5
    max_steps:            int   = 10_000
    warmup_steps:         int   = 200
    eval_interval:        int   = 200
    checkpoint_interval:  int   = 500
    grad_clip:            float = 1.0
    weight_decay:         float = 0.1
    betas:                tuple = (0.9, 0.95)
    routing_loss_weight:  float = 0.1

    # CUDA-specific ────────────────────────────────────────────────────────
    dtype:                str   = 'bfloat16'   # recommended for Ampere+ GPUs
    compile_model:        bool  = True
    grad_accum_steps:     int   = 1            # effective batch = batch_size * grad_accum_steps
    num_workers:          int   = 4
    prefetch_factor:      int   = 2
