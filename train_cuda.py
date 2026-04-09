"""
Entry-point for TinyMSA CUDA training.

Usage:
    python train_cuda.py                      # defaults
    python train_cuda.py --steps 5000         # shorter run
    python train_cuda.py --no-compile         # skip torch.compile
    python train_cuda.py --dtype float16      # use fp16 instead of bf16

Prerequisite: generate training data first (same data as tinymsa):
    python -m tinymsa prepare_data
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(__file__))

from tinymsa_cuda.config import MSAConfig, CUDATrainConfig
from tinymsa_cuda.train import train

parser = argparse.ArgumentParser(description="TinyMSA CUDA training")
parser.add_argument('--steps',       type=int,   default=10_000)
parser.add_argument('--batch',       type=int,   default=16)
parser.add_argument('--lr',          type=float, default=3e-4)
parser.add_argument('--accum',       type=int,   default=1,   help='gradient accumulation steps')
parser.add_argument('--dtype',       type=str,   default='bfloat16', choices=['bfloat16','float16','float32'])
parser.add_argument('--no-compile',  action='store_true',             help='skip torch.compile')
parser.add_argument('--workers',     type=int,   default=4)
parser.add_argument('--out',         type=str,   default='checkpoints_cuda')
args = parser.parse_args()

model_cfg = MSAConfig()

train_cfg = CUDATrainConfig(
    max_steps        = args.steps,
    batch_size       = args.batch,
    learning_rate    = args.lr,
    grad_accum_steps = args.accum,
    dtype            = args.dtype,
    compile_model    = not args.no_compile,
    num_workers      = args.workers,
)

print('TinyMSA CUDA Training')
print('=' * 60)
print(f'Steps     : {train_cfg.max_steps}')
print(f'Batch     : {train_cfg.batch_size} × {train_cfg.grad_accum_steps} accum '
      f'= {train_cfg.batch_size * train_cfg.grad_accum_steps} effective')
print(f'dtype     : {train_cfg.dtype}')
print(f'compile   : {train_cfg.compile_model}')
print(f'workers   : {train_cfg.num_workers}')
print(f'out       : {args.out}')
print()

train(model_cfg=model_cfg, train_cfg=train_cfg, out_dir=args.out)
