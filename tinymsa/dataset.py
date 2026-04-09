"""
Dataset and DataLoader utilities.

Key concept: build_doc_aware_mask
    Document tokens encode independently (no cross-doc attention).
    Query/answer tokens can attend to ALL previous tokens.
    This forces each document to be self-contained while letting the
    query "look back" at any document — which is exactly what MSA needs.

    Visual for [doc1(3 toks), doc2(3 toks), query(2 toks)]:

         0  1  2  3  4  5  6  7      ← token position
       ┌─────────────────────────┐
     0 │ 1                       │   doc1[0] sees only itself
     1 │ 1  1                    │   doc1[1] sees doc1[0,1]
     2 │ 1  1  1                 │   doc1[2] sees doc1[0,1,2]
     3 │          1              │   doc2[0] sees only itself (reset!)
     4 │          1  1           │   doc2[1] sees doc2[0,1]
     5 │          1  1  1        │   doc2[2] sees doc2[0,1,2]
     6 │ 1  1  1  1  1  1  1    │   query[0] sees ALL previous tokens
     7 │ 1  1  1  1  1  1  1  1 │   query[1] sees ALL previous tokens
       └─────────────────────────┘
"""
import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple


class TinyMSADataset(Dataset):
    def __init__(self, path: str, max_len: int = None):
        self.samples = []
        with open(path) as f:
            for line in f:
                self.samples.append(json.loads(line))
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ids = s["input_ids"]
        dids = s["doc_ids"]
        pos  = s["positions"]
        gold = s["gold_doc_id"]

        if self.max_len:
            ids  = ids[:self.max_len]
            dids = dids[:self.max_len]
            pos  = pos[:self.max_len]

        return (
            torch.tensor(ids,  dtype=torch.long),
            torch.tensor(dids, dtype=torch.long),
            torch.tensor(pos,  dtype=torch.long),
            gold,
        )


def build_doc_aware_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """
    Build the document-parallel attention mask.

    Rules:
    - Doc tokens (doc_id > 0): causal attention WITHIN their document only.
    - Query/answer tokens (doc_id == 0): full causal attention over everything.

    Args:
        doc_ids: [B, L]
    Returns:
        mask: [B, L, L] bool — True means "this pair can attend to each other"
    """
    B, L = doc_ids.shape
    device = doc_ids.device

    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))  # [L, L]

    di = doc_ids.unsqueeze(2)   # [B, L, 1]
    dj = doc_ids.unsqueeze(1)   # [B, 1, L]
    same_doc = (di == dj) & (di > 0)   # [B, L, L]  — same non-zero doc ID

    is_query = (doc_ids == 0).unsqueeze(2)  # [B, L, 1]  — is position i a query token?

    doc_mask   = same_doc & causal.unsqueeze(0)          # [B, L, L]
    query_mask = causal.unsqueeze(0).expand(B, -1, -1)   # [B, L, L]

    return torch.where(is_query, query_mask, doc_mask)   # [B, L, L]


def collate_fn(batch, pad_id: int = 0) -> Tuple:
    """
    Pad sequences to batch max length, build attention mask, build labels.
    """
    ids_list, dids_list, pos_list, gold_list = zip(*batch)

    max_len = max(x.shape[0] for x in ids_list)
    B = len(ids_list)

    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    doc_ids   = torch.zeros(B, max_len, dtype=torch.long)
    positions = torch.zeros(B, max_len, dtype=torch.long)

    for i, (ids, dids, pos) in enumerate(zip(ids_list, dids_list, pos_list)):
        L = ids.shape[0]
        input_ids[i, :L] = ids
        doc_ids[i, :L]   = dids
        positions[i, :L] = pos

    pad_mask = (input_ids != pad_id)   # [B, L] — True for real tokens

    # Doc-aware boolean mask [B, L, L]
    bool_mask = build_doc_aware_mask(doc_ids)
    bool_mask = bool_mask & pad_mask.unsqueeze(1)   # zero out padded key positions

    # Convert to additive float mask for F.scaled_dot_product_attention
    # Shape [B, 1, L, L] — broadcasts over heads
    attn_mask = torch.zeros(B, 1, max_len, max_len)
    attn_mask.masked_fill_(~bool_mask.unsqueeze(1), float('-inf'))

    gold_doc_ids = torch.tensor(gold_list, dtype=torch.long)

    # Labels: copy of input_ids; mask padding positions with -100
    labels = input_ids.clone()
    labels[~pad_mask] = -100

    return input_ids, doc_ids, positions, attn_mask, gold_doc_ids, labels


def get_dataloader(
    path: str,
    batch_size: int,
    pad_id: int = 0,
    max_len: int = None,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TinyMSADataset(path, max_len=max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, pad_id=pad_id),
        pin_memory=True,
        drop_last=False,
    )
