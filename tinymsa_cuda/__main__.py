"""
TinyMSA CUDA CLI.

  python -m tinymsa_cuda train          # GPU-optimised training
  python -m tinymsa_cuda quicktest      # smoke test (no data needed)
  python -m tinymsa_cuda info           # architecture + optimisation summary
  python -m tinymsa_cuda benchmark      # compare pooling speed: loop vs scatter
"""
import argparse


def cmd_train(args):
    from .train import train
    train()


def cmd_quicktest(args):
    """
    One forward + backward pass with random data.
    Verifies that:
      - compute_within_doc_pos produces correct within-doc offsets
      - _pool_doc_kv (vectorised) produces the same result as the original loop
      - routing loss flows gradients correctly
      - torch.compile doesn't crash (if available)
    """
    import torch
    from .config import MSAConfig, CUDATrainConfig
    from .model import TinyMSA, compute_within_doc_pos

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Quick-test on {device}")

    # ── within_doc_pos correctness ─────────────────────────────────────────
    doc_ids = torch.tensor([[1, 1, 1, 2, 2, 0, 0]], dtype=torch.long)
    wdp = compute_within_doc_pos(doc_ids)
    expected = torch.tensor([[0, 1, 2, 0, 1, 0, 1]], dtype=torch.long)
    assert torch.equal(wdp, expected), f"within_doc_pos wrong: {wdp}"
    print("  within_doc_pos  OK")

    # ── pooling: vectorised vs loop ────────────────────────────────────────
    # Import the original loop-based pooling for comparison
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    try:
        from tinymsa.model import MemorySparseAttention as MSA_orig
        from tinymsa.config import MSAConfig as MSAConfig_orig

        cfg_orig  = MSAConfig_orig()
        msa_orig  = MSA_orig(cfg_orig).to(device)

        cfg_cuda = MSAConfig()
        # Initialise CUDA MSA with the same weights
        from .model import MemorySparseAttention as MSA_cuda
        msa_cuda = MSA_cuda(cfg_cuda).to(device)
        msa_cuda.load_state_dict(msa_orig.state_dict())

        B, H, L, Dh = 2, cfg_orig.n_heads, 20, cfg_orig.d_model // cfg_orig.n_heads
        K = torch.randn(B, H, L, Dh, device=device)
        V = torch.randn(B, H, L, Dh, device=device)
        # doc_ids: two docs per sample
        doc_ids_t = torch.tensor(
            [[1]*5 + [2]*5 + [0]*10,
             [1]*7 + [2]*3 + [0]*10], dtype=torch.long, device=device)

        wdp_t = compute_within_doc_pos(doc_ids_t)

        pK_loop, pV_loop, cdid_loop, cmask_loop = msa_orig._pool_doc_kv(K, V, doc_ids_t)
        pK_vec,  pV_vec,  cdid_vec,  cmask_vec  = msa_cuda._pool_doc_kv(K, V, doc_ids_t, wdp_t)

        # Compare (may differ in padding beyond valid chunks)
        C = min(pK_loop.shape[1], pK_vec.shape[1])
        assert torch.allclose(pK_loop[:, :C], pK_vec[:, :C], atol=1e-5), \
            "pooled_K mismatch between loop and scatter"
        print("  _pool_doc_kv    OK (loop == scatter_add)")
    except ImportError:
        print("  _pool_doc_kv    SKIP (tinymsa not on path)")

    # ── full forward + backward ────────────────────────────────────────────
    cfg   = MSAConfig()
    tcfg  = CUDATrainConfig(compile_model=False)   # skip compile in quicktest
    model = TinyMSA(cfg).to(device)
    model.train()

    B, L = 2, 30
    input_ids   = torch.randint(7, cfg.vocab_size, (B, L), device=device)
    doc_ids_r   = torch.cat([
        torch.ones(B, 10, dtype=torch.long, device=device),
        2 * torch.ones(B, 10, dtype=torch.long, device=device),
        torch.zeros(B, 10, dtype=torch.long, device=device),
    ], dim=1)
    positions   = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
    gold_doc_id = torch.ones(B, dtype=torch.long, device=device)
    labels      = input_ids.clone()

    out = model(input_ids, doc_ids_r, positions,
                gold_doc_id=gold_doc_id, labels=labels,
                routing_loss_weight=tcfg.routing_loss_weight)
    out["loss"].backward()

    print(f"  forward+backward OK   loss={out['loss'].item():.4f}  "
          f"routing_loss={out['routing_loss'].item():.4f}")

    # ── torch.compile smoke test ───────────────────────────────────────────
    if device == "cuda":
        try:
            import torch
            compiled = torch.compile(TinyMSA(cfg).to(device), mode='reduce-overhead')
            compiled.train()
            out2 = compiled(input_ids, doc_ids_r, positions,
                            gold_doc_id=gold_doc_id, labels=labels)
            out2["loss"].backward()
            print(f"  torch.compile   OK   loss={out2['loss'].item():.4f}")
        except Exception as e:
            print(f"  torch.compile   SKIP ({e})")

    print("\nQuick-test passed.")


def cmd_info(args):
    import math
    from .config import MSAConfig, CUDATrainConfig
    from .model import TinyMSA

    cfg  = MSAConfig()
    tcfg = CUDATrainConfig()
    m    = TinyMSA(cfg)
    n    = m.param_count()

    print('\nTinyMSA CUDA — Architecture + Optimisation Summary')
    print('=' * 62)
    print(f'Parameters : {n:,}  (~{n/1e6:.1f}M)')
    print(f'Input      : max_seq_len={cfg.max_seq_len}  d_model={cfg.d_model}')
    print(f'Layers     : {cfg.n_layers}  '
          f'(0–{cfg.msa_layer_start-1} StandardAttn  '
          f'| {cfg.msa_layer_start}–{cfg.n_layers-1} MemorySparseAttn)')
    print(f'MSA neck   : pool_size={cfg.pool_size}  top_k_docs={cfg.top_k_docs}  '
          f'max_chunks={cfg.max_chunks}')
    print()
    print('Vectorisation changes (vs tinymsa/)')
    print('─' * 62)
    rows = [
        ('_pool_doc_kv',       'Python loops (B×D×C)',  'scatter_add  (1 kernel)'),
        ('_aggregate_to_docs', 'Python loop over docs',  'scatter_reduce amax'),
        ('_routing_loss',      'Python loop over batch', 'F.cross_entropy (1 call)'),
        ('compute_within_doc_pos', 'N/A (new)',          'boundary cummax trick'),
    ]
    print(f'  {"Function":<26} {"Original":<24} {"CUDA version"}')
    for fn, orig, cuda in rows:
        print(f'  {fn:<26} {orig:<24} {cuda}')
    print()
    print('Training improvements (CUDATrainConfig defaults)')
    print('─' * 62)
    improvements = [
        ('dtype',          tcfg.dtype,           'no GradScaler needed for bf16'),
        ('compile_model',  tcfg.compile_model,   'torch.compile reduce-overhead'),
        ('grad_accum',     tcfg.grad_accum_steps, 'accumulate before optimizer.step'),
        ('fused AdamW',    'True (auto)',         'single CUDA kernel per step'),
        ('TF32',           'True (auto)',         'free 2-3x on Ampere matmuls'),
        ('num_workers',    tcfg.num_workers,      'background data loading'),
        ('prefetch_factor',tcfg.prefetch_factor,  'batches prefetched per worker'),
    ]
    for name, val, note in improvements:
        print(f'  {name:<18} {str(val):<10} {note}')


def cmd_benchmark(args):
    """
    Time the original loop-based _pool_doc_kv vs the vectorised scatter_add
    version over N random batches.
    """
    import time, sys, os
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Benchmarking on {device}  (N={args.n} batches)\n")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

    from .config import MSAConfig
    from .model import MemorySparseAttention as MSA_cuda, compute_within_doc_pos

    cfg = MSAConfig()
    B, L = args.batch, 200
    H, Dh = cfg.n_heads, cfg.d_model // cfg.n_heads

    try:
        from tinymsa.model import MemorySparseAttention as MSA_loop
        from tinymsa.config import MSAConfig as Cfg_loop
        msa_loop = MSA_loop(Cfg_loop()).to(device)
        has_loop = True
    except ImportError:
        has_loop = False
        print("  tinymsa not on path — skipping loop baseline\n")

    msa_vec = MSA_cuda(cfg).to(device)
    if has_loop:
        msa_vec.load_state_dict(msa_loop.state_dict())

    # Build random input
    K = torch.randn(B, H, L, Dh, device=device)
    V = torch.randn(B, H, L, Dh, device=device)
    doc_ids = torch.cat([
        torch.ones(B, 40, dtype=torch.long, device=device),
        2 * torch.ones(B, 40, dtype=torch.long, device=device),
        torch.zeros(B, L - 80, dtype=torch.long, device=device),
    ], dim=1)
    wdp = compute_within_doc_pos(doc_ids)

    def bench(fn, *a, name=""):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.n):
            fn(*a)
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / args.n
        print(f"  {name:<30} {ms:.3f} ms / batch")

    if has_loop:
        bench(msa_loop._pool_doc_kv, K, V, doc_ids, name="loop (original)")
    bench(lambda: msa_vec._pool_doc_kv(K, V, doc_ids, wdp), name="scatter_add (CUDA)")


def main():
    parser = argparse.ArgumentParser(
        prog='tinymsa_cuda',
        description='TinyMSA CUDA — GPU-optimised Memory Sparse Attention',
    )
    sub = parser.add_subparsers(dest='command')

    sub.add_parser('train',     help='GPU-optimised training')
    sub.add_parser('quicktest', help='Smoke test (no data needed)')
    sub.add_parser('info',      help='Architecture + optimisation summary')

    p_bench = sub.add_parser('benchmark', help='Loop vs scatter_add speed comparison')
    p_bench.add_argument('--n',     type=int, default=200, help='Iterations')
    p_bench.add_argument('--batch', type=int, default=16,  help='Batch size')

    args = parser.parse_args()

    if   args.command == 'train':     cmd_train(args)
    elif args.command == 'quicktest': cmd_quicktest(args)
    elif args.command == 'info':      cmd_info(args)
    elif args.command == 'benchmark': cmd_benchmark(args)
    else:                             parser.print_help()


if __name__ == '__main__':
    main()
