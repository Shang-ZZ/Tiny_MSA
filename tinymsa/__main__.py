"""
TinyMSA CLI entry point.

Usage:
  python -m tinymsa prepare            # generate data + train tokenizer
  python -m tinymsa train              # train the model
  python -m tinymsa chat               # interactive demo
  python -m tinymsa chat --prompt "…"  # single-turn inference
  python -m tinymsa info               # show model architecture
"""
import argparse
import sys


def cmd_prepare(args):
    from .prepare_data import prepare
    prepare(
        n_train=getattr(args, "n_train", 40000),
        n_eval=getattr(args, "n_eval", 2000),
        num_docs=getattr(args, "num_docs", 8),
        vocab_size=getattr(args, "vocab_size", 4096),
    )


def cmd_train(args):
    from .train import train
    train()


def cmd_chat(args):
    from .inference import TinyMSAInference
    inf = TinyMSAInference.load()
    inf.chat(prompt=getattr(args, "prompt", None))


def cmd_info(args):
    import json
    from pathlib import Path
    from .config import MSAConfig
    from .model import TinyMSA

    cfg_path = Path("data/config.json")
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = MSAConfig(**json.load(f))
    else:
        cfg = MSAConfig()

    model = TinyMSA(cfg)
    n = model.param_count()

    print("\nTinyMSA Architecture")
    print("=" * 50)
    print(f"Parameters:   {n:,}  (~{n/1e6:.1f}M)")
    print(f"d_model:      {cfg.d_model}")
    print(f"n_layers:     {cfg.n_layers}")
    print(f"n_heads:      {cfg.n_heads}  (head_dim={cfg.d_model//cfg.n_heads})")
    print(f"ffn_hidden:   {cfg.ffn_hidden}")
    print(f"vocab_size:   {cfg.vocab_size}")
    print(f"max_seq_len:  {cfg.max_seq_len}")
    print()
    print("Attention layers:")
    for i in range(cfg.n_layers):
        kind = "MemorySparseAttention" if i >= cfg.msa_layer_start else "StandardAttention    "
        print(f"  Layer {i}: {kind}")
    print()
    print("MSA hyperparameters:")
    print(f"  pool_size:    {cfg.pool_size}  (compress every {cfg.pool_size} tokens → 1 vector)")
    print(f"  top_k_docs:   {cfg.top_k_docs}  (select top-{cfg.top_k_docs} documents at inference)")
    print(f"  max_num_docs: {cfg.max_num_docs}")


def main():
    parser = argparse.ArgumentParser(
        prog="tinymsa",
        description="TinyMSA — Memory Sparse Attention in 500 lines",
    )
    sub = parser.add_subparsers(dest="command")

    # prepare
    p_prep = sub.add_parser("prepare", help="Generate data and train tokenizer")
    p_prep.add_argument("--n-train",   type=int, default=40000)
    p_prep.add_argument("--n-eval",    type=int, default=2000)
    p_prep.add_argument("--num-docs",  type=int, default=8)
    p_prep.add_argument("--vocab-size", type=int, default=4096)

    # train
    sub.add_parser("train", help="Train the model")

    # chat
    p_chat = sub.add_parser("chat", help="Interactive inference demo")
    p_chat.add_argument("--prompt", type=str, default=None,
                        help="Single-turn question (skips interactive mode)")

    # info
    sub.add_parser("info", help="Show model architecture")

    args = parser.parse_args()

    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "info":
        cmd_info(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
