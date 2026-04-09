"""
TinyMSA CUDA — GPU-optimised Memory Sparse Attention.

Key differences from tinymsa/:
  - _pool_doc_kv: Python loops → scatter_add (fully torch.compile-able)
  - _aggregate_to_docs: loop → scatter_reduce with 'amax'
  - _routing_loss: batch loop → single F.cross_entropy call
  - Training: bfloat16 autocast, torch.compile, fused AdamW,
              gradient accumulation, pin_memory DataLoader
"""
from .config import MSAConfig, CUDATrainConfig
from .model import TinyMSA, compute_within_doc_pos
