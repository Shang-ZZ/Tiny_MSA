"""
Dataset and DataLoader utilities for TinyMSA CUDA.

Differences from tinymsa/dataset.py
-------------------------------------
  - DataLoader uses pin_memory=True, num_workers>0, prefetch_factor>0
    for overlap of CPU data prep and GPU compute.
  - These are passed via CUDATrainConfig (num_workers, prefetch_factor).
  - build_doc_aware_mask and collate_fn are otherwise identical.

Note: within_doc_pos is computed inside the model (compute_within_doc_pos),
not in the DataLoader — this keeps the data format identical to tinymsa/
so the same .jsonl files can be used directly.
"""
import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple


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
        s    = self.samples[idx]
        ids  = s["input_ids"]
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
    Document-parallel causal attention mask.
    Doc tokens: causal attention within their own document only.
    Query tokens (doc_id==0): full causal attention over everything.

    Args:  doc_ids [B, L]
    Returns: mask [B, L, L] bool
    """
    B, L = doc_ids.shape
    device = doc_ids.device

    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))

    di       = doc_ids.unsqueeze(2)
    dj       = doc_ids.unsqueeze(1)
    same_doc = (di == dj) & (di > 0)

    is_query = (doc_ids == 0).unsqueeze(2)
    doc_mask   = same_doc & causal.unsqueeze(0)
    query_mask = causal.unsqueeze(0).expand(B, -1, -1)

    return torch.where(is_query, query_mask, doc_mask)


def collate_fn(batch, pad_id: int = 0) -> Tuple:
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

    pad_mask  = (input_ids != pad_id)
    bool_mask = build_doc_aware_mask(doc_ids)
    bool_mask = bool_mask & pad_mask.unsqueeze(1)

    attn_mask = torch.zeros(B, 1, max_len, max_len)
    attn_mask.masked_fill_(~bool_mask.unsqueeze(1), float('-inf'))

    gold_doc_ids = torch.tensor(gold_list, dtype=torch.long)

    labels = input_ids.clone()
    labels[~pad_mask] = -100

    return input_ids, doc_ids, positions, attn_mask, gold_doc_ids, labels


def get_dataloader(
    path: str,
    batch_size: int,
    pad_id: int = 0,
    max_len: int = None,
    shuffle: bool = True,
    num_workers: int = 0,
    prefetch_factor: int = None,
) -> DataLoader:
    """
    Build a DataLoader with optional multi-process prefetching.

    num_workers > 0 enables background data loading to overlap with GPU compute.
    prefetch_factor controls how many batches each worker pre-loads into a queue.
    Both require pin_memory=True for fast host→device transfers.
    """
    dataset = TinyMSADataset(path, max_len=max_len)

    # prefetch_factor is only valid when num_workers > 0
    pf_kw = {}
    if num_workers > 0 and prefetch_factor is not None:
        pf_kw['prefetch_factor'] = prefetch_factor

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, pad_id=pad_id),
        pin_memory=(num_workers > 0),          # fast GPU transfers when using workers
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),  # keep workers alive between epochs
        drop_last=False,
        **pf_kw,
    )
