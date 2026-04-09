"""
Data preparation: BPE tokenizer training + dataset encoding.

Follows GuppyLM's approach: train a BPE tokenizer from scratch on the
synthetic data, then encode every sample into token IDs + metadata tensors.

Output files (in data/):
  tokenizer.json  — BPE tokenizer with special tokens
  train.jsonl     — encoded training samples
  eval.jsonl      — encoded eval samples
  config.json     — MSAConfig used (for reproducibility)
"""
import json
import dataclasses
from pathlib import Path

from tokenizers import Tokenizer, trainers
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

from .generate_data import generate_dataset, format_sample_as_text
from .config import MSAConfig

DATA_DIR = Path("data")

SPECIAL_TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[DOC]", "[/DOC]", "[Q]", "[A]"]
# IDs match MSAConfig defaults: PAD=0, BOS=1, EOS=2, DOC=3, /DOC=4, Q=5, A=6


# ─── Tokenizer ────────────────────────────────────────────────────────────────

def train_tokenizer(texts, vocab_size: int = 4096, save_path: str = "data/tokenizer.json"):
    """Train a byte-level BPE tokenizer on the given text corpus."""
    tokenizer = Tokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)
    actual_vocab = tokenizer.get_vocab_size()
    print(f"Tokenizer saved → {save_path}  (vocab_size={actual_vocab})")
    return tokenizer


# ─── Sample encoding ─────────────────────────────────────────────────────────

def encode_sample(sample: dict, tokenizer, config: MSAConfig) -> dict:
    """
    Encode one sample into parallel arrays.

    input_ids  — token IDs, shape [L]
    doc_ids    — which document each token belongs to (0=query/answer, 1-N=docs)
    positions  — per-document position index (resets to 0 at each document boundary)
    gold_doc_id — which document (1-based) contains the answer

    Key design: positions reset for every document.
    This is the lightweight analogue of MSA-main's document-level RoPE.
    """
    vocab = tokenizer.get_vocab()
    bos_id       = vocab["[BOS]"]
    doc_start_id = vocab["[DOC]"]
    doc_end_id   = vocab["[/DOC]"]
    q_id         = vocab["[Q]"]
    a_id         = vocab["[A]"]
    eos_id       = vocab["[EOS]"]

    input_ids = [bos_id]
    doc_ids   = [0]
    positions = [0]

    # Encode each document
    max_content = config.max_doc_tokens - 2  # reserve space for [DOC] and [/DOC]
    for i, doc_text in enumerate(sample["docs"]):
        content_ids = tokenizer.encode(doc_text).ids[:max_content]
        tokens = [doc_start_id] + content_ids + [doc_end_id]

        input_ids.extend(tokens)
        doc_ids.extend([i + 1] * len(tokens))      # doc_id is 1-based
        positions.extend(list(range(len(tokens))))  # positions reset per doc

    # Encode question
    q_tokens = tokenizer.encode(sample["question"]).ids[:24]
    input_ids.extend([q_id] + q_tokens)
    doc_ids.extend([0] * (1 + len(q_tokens)))
    positions.extend(list(range(1 + len(q_tokens))))

    # Encode answer + EOS
    a_tokens = tokenizer.encode(sample["answer"]).ids[:24]
    input_ids.extend([a_id] + a_tokens + [eos_id])
    doc_ids.extend([0] * (1 + len(a_tokens) + 1))
    positions.extend(list(range(1 + len(a_tokens) + 1)))

    return {
        "input_ids":   input_ids,
        "doc_ids":     doc_ids,
        "positions":   positions,
        "gold_doc_id": sample["gold_doc_id"],
    }


# ─── Full pipeline ────────────────────────────────────────────────────────────

def prepare(
    n_train:   int = 40000,
    n_eval:    int = 2000,
    num_docs:  int = 8,
    vocab_size: int = 4096,
):
    """Run the full data preparation pipeline."""
    DATA_DIR.mkdir(exist_ok=True)

    print("=" * 50)
    print("Step 1/3  Generating synthetic dataset …")
    train_samples, eval_samples = generate_dataset(n_train, n_eval, num_docs)
    print(f"  Generated {len(train_samples)} train + {len(eval_samples)} eval samples")

    print("\nStep 2/3  Training BPE tokenizer …")
    texts = [format_sample_as_text(s) for s in train_samples]
    tokenizer = train_tokenizer(texts, vocab_size=vocab_size,
                                save_path=str(DATA_DIR / "tokenizer.json"))

    # Verify special token IDs match MSAConfig defaults
    voc = tokenizer.get_vocab()
    assert voc["[PAD]"] == 0 and voc["[BOS]"] == 1 and voc["[EOS]"] == 2, \
        "Special token IDs don't match MSAConfig! Re-check SPECIAL_TOKENS order."

    config = MSAConfig(vocab_size=tokenizer.get_vocab_size())

    print("\nStep 3/3  Encoding samples …")
    for split, samples, fname in [
        ("train", train_samples, "train.jsonl"),
        ("eval",  eval_samples,  "eval.jsonl"),
    ]:
        encoded = [encode_sample(s, tokenizer, config) for s in samples]
        with open(DATA_DIR / fname, "w") as f:
            for item in encoded:
                f.write(json.dumps(item) + "\n")
        lengths = [len(e["input_ids"]) for e in encoded]
        print(f"  {split}: {len(encoded)} samples, "
              f"seq_len min={min(lengths)} max={max(lengths)} avg={sum(lengths)//len(lengths)}")

    # Save config for downstream use
    with open(DATA_DIR / "config.json", "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    print(f"\nAll files saved to {DATA_DIR.resolve()}/")
    return tokenizer, config
