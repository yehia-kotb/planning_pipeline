"""Torch dataset and collate function for Ω."""
from __future__ import annotations

import math

import torch
from torch.utils.data import Dataset

from common.schema import read_jsonl


def load_split(processed_dir: str, split: str) -> list[dict]:
    return list(read_jsonl(f"{processed_dir}/{split}.jsonl"))


class OmegaDataset(Dataset):
    def __init__(self, rows, tokenizer, K, max_len, max_stmt_len):
        self.rows, self.tok, self.K = rows, tokenizer, K
        self.max_len, self.max_stmt_len = max_len, max_stmt_len
        self.eos = tokenizer.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ids = self.tok(r["text"], truncation=True, max_length=self.max_len)["input_ids"]
        attr = [math.log1p(a) if a is not None else 0.0 for a in r["attr"]]
        mask = [1.0 if (a is not None and y) else 0.0 for a, y in zip(r["attr"], r["y"])]
        stmts = []
        for k, s in r["statements"].items():
            t = self.tok(s, add_special_tokens=False, truncation=True, max_length=self.max_stmt_len - 1)["input_ids"]
            stmts.append((int(k), t))
        return {"ids": ids, "y": r["y"], "attr": attr, "attr_mask": mask, "stmts": stmts}


def collate(batch, pad_id=0, eos_id=1, bos_id=0):
    B, L = len(batch), max(len(b["ids"]) for b in batch)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, b in enumerate(batch):
        input_ids[i, :len(b["ids"])] = torch.tensor(b["ids"])
        att[i, :len(b["ids"])] = 1

    gb, gk, seqs = [], [], []
    for i, b in enumerate(batch):
        for k, t in b["stmts"]:
            gb.append(i), gk.append(k), seqs.append(t)
    T = max((len(s) for s in seqs), default=0) + 1
    gen_in = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    gen_out = torch.full((len(seqs), T), -100, dtype=torch.long)
    for j, s in enumerate(seqs):
        gen_in[j, 0] = bos_id
        gen_in[j, 1:len(s) + 1] = torch.tensor(s, dtype=torch.long)
        gen_out[j, :len(s)] = torch.tensor(s, dtype=torch.long)
        gen_out[j, len(s)] = eos_id

    return {
        "input_ids": input_ids, "attention_mask": att,
        "y": torch.tensor([b["y"] for b in batch], dtype=torch.float),
        "attr": torch.tensor([b["attr"] for b in batch], dtype=torch.float),
        "attr_mask": torch.tensor([b["attr_mask"] for b in batch], dtype=torch.float),
        "gen_b": torch.tensor(gb, dtype=torch.long), "gen_k": torch.tensor(gk, dtype=torch.long),
        "gen_in": gen_in, "gen_out": gen_out,
    }
