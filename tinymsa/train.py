"""
Training loop for TinyMSA.

Follows GuppyLM's clean training structure:
  - AdamW optimizer
  - Linear warmup + cosine decay LR schedule
  - Mixed precision (AMP) on CUDA
  - Periodic evaluation, best-model checkpointing
  - Separate tracking of LM loss and routing loss

Run: python -m tinymsa train
"""
import os
import json
import time
import math
import dataclasses
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

from .config import MSAConfig, TrainConfig
from .model import TinyMSA
from .dataset import get_dataloader

CKPT_DIR = Path("checkpoints")


# ─── LR schedule ──────────────────────────────────────────────────────────────

def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup then cosine decay."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * step / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + cosine * (cfg.learning_rate - cfg.min_lr)


# ─── Evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: TinyMSA, loader, device, model_cfg: MSAConfig, train_cfg: TrainConfig):
    model.eval()
    total_loss, n = 0.0, 0
    total_lm, total_rt = 0.0, 0.0

    for batch in loader:
        input_ids, doc_ids, positions, attn_mask, gold_doc_ids, labels = [
            x.to(device) for x in batch
        ]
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
    return {
        "loss":         total_loss / max(n, 1),
        "lm_loss":      total_lm   / max(n, 1),
        "routing_loss": total_rt   / max(n, 1),
    }


# ─── Main training loop ────────────────────────────────────────────────────────

def train(model_cfg: MSAConfig = None, train_cfg: TrainConfig = None):
    # ── Load config ──
    if model_cfg is None:
        cfg_path = Path("data/config.json")
        if cfg_path.exists():
            with open(cfg_path) as f:
                model_cfg = MSAConfig(**json.load(f))
        else:
            model_cfg = MSAConfig()

    if train_cfg is None:
        train_cfg = TrainConfig()

    # ── Device ──
    device = (
        "cuda"  if torch.cuda.is_available() else
        "mps"   if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")

    # ── Model ──
    model = TinyMSA(model_cfg).to(device)
    n_params = model.param_count()
    print(f"Model parameters: {n_params:,}  (~{n_params/1e6:.1f}M)")
    print(f"  Layers 0–{model_cfg.msa_layer_start-1}: StandardAttention")
    print(f"  Layers {model_cfg.msa_layer_start}–{model_cfg.n_layers-1}: MemorySparseAttention")
    print(f"  pool_size={model_cfg.pool_size}, top_k_docs={model_cfg.top_k_docs}")

    # ── Data ──
    train_loader = get_dataloader("data/train.jsonl", train_cfg.batch_size,
                                  pad_id=model_cfg.pad_id, shuffle=True)
    eval_loader  = get_dataloader("data/eval.jsonl",  train_cfg.batch_size,
                                  pad_id=model_cfg.pad_id, shuffle=False)

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=train_cfg.betas,
        weight_decay=train_cfg.weight_decay,
    )

    scaler = GradScaler() if device == "cuda" else None
    CKPT_DIR.mkdir(exist_ok=True)

    # ── Training ──
    step = 0
    best_eval_loss = float("inf")
    t0 = time.time()

    # Rolling average for smooth loss display
    rolling_loss, rolling_lm, rolling_rt = [], [], []
    WINDOW = 100

    model.train()
    data_iter = iter(train_loader)

    print(f"\nTraining for {train_cfg.max_steps} steps …\n")

    while step < train_cfg.max_steps:
        # Cycle through data
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        input_ids, doc_ids, positions, attn_mask, gold_doc_ids, labels = [
            x.to(device) for x in batch
        ]

        # LR update
        lr = get_lr(step, train_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Forward
        optimizer.zero_grad()
        if scaler is not None:
            with autocast():
                out = model(
                    input_ids, doc_ids, positions,
                    attn_mask=attn_mask,
                    gold_doc_id=gold_doc_ids,
                    labels=labels,
                    routing_loss_weight=train_cfg.routing_loss_weight,
                )
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(
                input_ids, doc_ids, positions,
                attn_mask=attn_mask,
                gold_doc_id=gold_doc_ids,
                labels=labels,
                routing_loss_weight=train_cfg.routing_loss_weight,
            )
            out["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

        rolling_loss.append(out["loss"].item())
        rolling_lm.append(out["lm_loss"].item())
        rolling_rt.append(out.get("routing_loss", torch.tensor(0.0)).item())
        if len(rolling_loss) > WINDOW:
            rolling_loss.pop(0); rolling_lm.pop(0); rolling_rt.pop(0)

        step += 1

        # ── Eval ──
        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
            elapsed = time.time() - t0
            train_stats = {
                "loss":   sum(rolling_loss) / len(rolling_loss),
                "lm":     sum(rolling_lm)   / len(rolling_lm),
                "router": sum(rolling_rt)   / len(rolling_rt),
            }
            eval_stats = evaluate(model, eval_loader, device, model_cfg, train_cfg)

            print(
                f"step {step:5d}/{train_cfg.max_steps} | "
                f"lr={lr:.2e} | "
                f"train loss={train_stats['loss']:.4f} "
                f"(lm={train_stats['lm']:.4f}, rt={train_stats['router']:.4f}) | "
                f"eval loss={eval_stats['loss']:.4f} "
                f"(lm={eval_stats['lm_loss']:.4f}, rt={eval_stats['routing_loss']:.4f}) | "
                f"{elapsed:.0f}s"
            )

            if eval_stats["loss"] < best_eval_loss:
                best_eval_loss = eval_stats["loss"]
                torch.save(
                    {"model_state": model.state_dict(), "step": step, "eval_loss": best_eval_loss},
                    CKPT_DIR / "best_model.pt",
                )
                print(f"  ✓ Best model saved (eval_loss={best_eval_loss:.4f})")

        # ── Checkpoint ──
        if step % train_cfg.checkpoint_interval == 0:
            torch.save(
                {"model_state": model.state_dict(), "step": step},
                CKPT_DIR / f"ckpt_{step:06d}.pt",
            )

    # Save config alongside checkpoint
    with open(CKPT_DIR / "config.json", "w") as f:
        json.dump(dataclasses.asdict(model_cfg), f, indent=2)

    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time:.0f}s.  Best eval loss: {best_eval_loss:.4f}")
    print(f"Checkpoint: {(CKPT_DIR / 'best_model.pt').resolve()}")
