"""
CUDA-optimised training loop for TinyMSA.

Improvements over tinymsa/train.py
====================================
  1. TF32 (Ampere+)
     torch.backends.cuda.matmul.allow_tf32 = True
     Free 2–3× throughput on matmuls on RTX 30/40xx with no code change.

  2. Bfloat16 mixed precision
     torch.autocast(device_type='cuda', dtype=torch.bfloat16)
     bf16 has the same exponent range as fp32, so GradScaler is NOT needed
     (unlike fp16).  Halves memory bandwidth on Ampere+.

  3. torch.compile
     torch.compile(model, mode='reduce-overhead')
     Fuses kernels and eliminates Python dispatch overhead.  Requires
     PyTorch 2.0+.  The first few steps are slower (compilation); steady
     state is significantly faster.

  4. Fused AdamW
     torch.optim.AdamW(..., fused=True)
     Runs the entire AdamW update in a single CUDA kernel.  Requires
     PyTorch 2.0+ and CUDA.

  5. Gradient accumulation
     Accumulate gradients for `grad_accum_steps` micro-batches before
     stepping the optimizer.  Effective batch = batch_size × grad_accum_steps
     without changing GPU memory footprint per step.

  6. Better DataLoader
     pin_memory=True, num_workers=N, persistent_workers=True, prefetch_factor=2
     Keeps CPU data preparation ahead of GPU compute.

  7. zero_grad(set_to_none=True)
     Frees gradient tensors entirely instead of zeroing them, saving memory
     and a memory-bandwidth pass.

Run:
  python -m tinymsa_cuda train         # uses defaults from CUDATrainConfig
  python train_cuda.py                 # entry-point script at repo root
"""
import os
import json
import time
import math
import contextlib
import dataclasses
from pathlib import Path

import torch
import torch.nn as nn

from .config import MSAConfig, CUDATrainConfig
from .model import TinyMSA
from .dataset import get_dataloader

CKPT_DIR = Path("checkpoints_cuda")


# ─── LR schedule ──────────────────────────────────────────────────────────────

def get_lr(step: int, cfg: CUDATrainConfig) -> float:
    """Linear warmup then cosine decay (same formula as tinymsa/train.py)."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * step / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (cfg.learning_rate - cfg.min_lr)


# ─── Evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, dtype, model_cfg: MSAConfig, train_cfg: CUDATrainConfig):
    model.eval()
    total_loss, total_lm, total_rt, n = 0.0, 0.0, 0.0, 0

    for batch in loader:
        input_ids, doc_ids, positions, attn_mask, gold_doc_ids, labels = [
            x.to(device, non_blocking=True) for x in batch
        ]
        with torch.autocast(device_type=device, dtype=dtype, enabled=(device == 'cuda')):
            out = model(
                input_ids, doc_ids, positions,
                attn_mask=attn_mask,
                gold_doc_id=gold_doc_ids,
                labels=labels,
                routing_loss_weight=train_cfg.routing_loss_weight,
            )
        total_loss += out["loss"].item()
        total_lm   += out["lm_loss"].item()
        total_rt   += out.get("routing_loss", torch.tensor(0.0)).item()
        n += 1

    model.train()
    denom = max(n, 1)
    return {"loss": total_loss/denom, "lm_loss": total_lm/denom, "routing_loss": total_rt/denom}


# ─── Main training loop ────────────────────────────────────────────────────────

def train(model_cfg: MSAConfig = None, train_cfg: CUDATrainConfig = None, out_dir: str = None):
    # ── Config ────────────────────────────────────────────────────────────────
    if model_cfg is None:
        cfg_path = Path("data/config.json")
        model_cfg = MSAConfig(**json.load(open(cfg_path))) if cfg_path.exists() else MSAConfig()
    if train_cfg is None:
        train_cfg = CUDATrainConfig()

    ckpt_dir = Path(out_dir) if out_dir else CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Device and dtype ──────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
        # TF32: free throughput on Ampere+ (RTX 30xx / 40xx / A100 etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    dtype_map = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}
    dtype = dtype_map.get(train_cfg.dtype, torch.bfloat16) if device == 'cuda' else torch.float32

    print(f"Device : {device}")
    print(f"dtype  : {dtype}")
    print(f"TF32   : {device == 'cuda'}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TinyMSA(model_cfg).to(device)
    n_params = model.param_count()
    print(f"Params : {n_params:,}  (~{n_params/1e6:.1f}M)")
    print(f"Layers : 0–{model_cfg.msa_layer_start-1} StandardAttn  "
          f"| {model_cfg.msa_layer_start}–{model_cfg.n_layers-1} MemorySparseAttn")
    print(f"Pooling: pool_size={model_cfg.pool_size}  top_k_docs={model_cfg.top_k_docs}  "
          f"max_chunks={model_cfg.max_chunks}")

    # torch.compile: fuses kernels, eliminates Python dispatch overhead.
    # mode='reduce-overhead' is best for training (faster compile, good runtime).
    # skip_dynamo_on_falsy_inputs avoids recompilation for variable-length batches.
    if train_cfg.compile_model and device == 'cuda':
        print("Compiling model with torch.compile (mode='reduce-overhead') …")
        try:
            model = torch.compile(model, mode='reduce-overhead')
            print("  torch.compile OK")
        except Exception as e:
            print(f"  torch.compile skipped: {e}")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    # fused=True: runs AdamW update in a single CUDA kernel (PyTorch 2.0+)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.learning_rate,
            betas=train_cfg.betas,
            weight_decay=train_cfg.weight_decay,
            fused=(device == 'cuda'),
        )
        if device == 'cuda':
            print("Optimizer: AdamW (fused=True)")
    except TypeError:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.learning_rate,
            betas=train_cfg.betas,
            weight_decay=train_cfg.weight_decay,
        )
        print("Optimizer: AdamW (fused not available)")

    # ── Data ──────────────────────────────────────────────────────────────────
    nw = train_cfg.num_workers if device == 'cuda' else 0
    pf = train_cfg.prefetch_factor if nw > 0 else None
    train_loader = get_dataloader(
        "data/train.jsonl", train_cfg.batch_size,
        pad_id=model_cfg.pad_id, shuffle=True,
        num_workers=nw, prefetch_factor=pf,
    )
    eval_loader = get_dataloader(
        "data/eval.jsonl", train_cfg.batch_size,
        pad_id=model_cfg.pad_id, shuffle=False,
        num_workers=nw, prefetch_factor=pf,
    )
    print(f"Data   : {len(train_loader.dataset):,} train  "
          f"| {len(eval_loader.dataset):,} eval  "
          f"| num_workers={nw}")

    # ── Effective batch size ───────────────────────────────────────────────────
    eff_bs = train_cfg.batch_size * train_cfg.grad_accum_steps
    print(f"Batch  : {train_cfg.batch_size} × {train_cfg.grad_accum_steps} accum "
          f"= {eff_bs} effective")
    print(f"\nTraining for {train_cfg.max_steps} optimizer steps …\n")

    # ── Training loop ─────────────────────────────────────────────────────────
    step          = 0           # optimizer steps
    micro_step    = 0           # total forward passes
    best_eval     = float("inf")
    rolling_loss, rolling_lm, rolling_rt = [], [], []
    WINDOW = 100
    t0     = time.time()

    model.train()
    data_iter = iter(train_loader)

    while step < train_cfg.max_steps:
        # ── LR update (per optimizer step) ────────────────────────────────────
        lr = get_lr(step, train_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # ── Gradient accumulation inner loop ──────────────────────────────────
        accum_loss = 0.0
        accum_lm   = 0.0
        accum_rt   = 0.0

        for acc_i in range(train_cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            input_ids, doc_ids, positions, attn_mask, gold_doc_ids, labels = [
                x.to(device, non_blocking=True) for x in batch
            ]

            # bfloat16 autocast — no GradScaler needed (bf16 doesn't underflow)
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == 'cuda')):
                out = model(
                    input_ids, doc_ids, positions,
                    attn_mask=attn_mask,
                    gold_doc_id=gold_doc_ids,
                    labels=labels,
                    routing_loss_weight=train_cfg.routing_loss_weight,
                )

            # Scale loss by accumulation steps so gradients are averaged
            loss = out["loss"] / train_cfg.grad_accum_steps
            loss.backward()

            accum_loss += out["loss"].item()
            accum_lm   += out["lm_loss"].item()
            accum_rt   += out.get("routing_loss", torch.tensor(0.0)).item()
            micro_step += 1

        # ── Optimizer step ────────────────────────────────────────────────────
        nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)   # free gradient tensors entirely
        step += 1

        avg_loss = accum_loss / train_cfg.grad_accum_steps
        avg_lm   = accum_lm   / train_cfg.grad_accum_steps
        avg_rt   = accum_rt   / train_cfg.grad_accum_steps

        rolling_loss.append(avg_loss); rolling_lm.append(avg_lm); rolling_rt.append(avg_rt)
        if len(rolling_loss) > WINDOW:
            rolling_loss.pop(0); rolling_lm.pop(0); rolling_rt.pop(0)

        # ── Evaluation ────────────────────────────────────────────────────────
        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
            elapsed = time.time() - t0
            tr = {"loss":   sum(rolling_loss) / len(rolling_loss),
                  "lm":     sum(rolling_lm)   / len(rolling_lm),
                  "router": sum(rolling_rt)   / len(rolling_rt)}
            ev = evaluate(model, eval_loader, device, dtype, model_cfg, train_cfg)

            print(
                f"step {step:5d}/{train_cfg.max_steps} | "
                f"lr={lr:.2e} | "
                f"train {tr['loss']:.4f} (lm={tr['lm']:.4f} rt={tr['router']:.4f}) | "
                f"eval {ev['loss']:.4f} (lm={ev['lm_loss']:.4f} rt={ev['routing_loss']:.4f}) | "
                f"{elapsed:.0f}s"
            )

            if ev["loss"] < best_eval:
                best_eval = ev["loss"]
                # Unwrap compiled model for saving
                raw = model._orig_mod if hasattr(model, '_orig_mod') else model
                torch.save(
                    {"model_state": raw.state_dict(), "step": step, "eval_loss": best_eval},
                    ckpt_dir / "best_model.pt",
                )
                print(f"  ✓ Best model saved (eval_loss={best_eval:.4f})")

        # ── Periodic checkpoint ────────────────────────────────────────────────
        if step % train_cfg.checkpoint_interval == 0:
            raw = model._orig_mod if hasattr(model, '_orig_mod') else model
            torch.save(
                {"model_state": raw.state_dict(), "step": step},
                ckpt_dir / f"ckpt_{step:06d}.pt",
            )

    with open(ckpt_dir / "config.json", "w") as f:
        json.dump(dataclasses.asdict(model_cfg), f, indent=2)

    total_time = time.time() - t0
    print(f"\nDone in {total_time:.0f}s.  Best eval loss: {best_eval:.4f}")
    print(f"Checkpoint: {(ckpt_dir / 'best_model.pt').resolve()}")
