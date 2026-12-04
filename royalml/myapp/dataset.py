"""
Dataset & DataLoader for Malayalam Q&A chatbot.
Expects a JSON file with a list of objects:
  [{"question": "...", "answer": "..."}, ...]
"""

import json
from pathlib import Path
from typing import List, Tuple, Dict, Any

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import MalayalamTokenizer


# ─────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────
class MalayalamQADataset(Dataset):
    """
    Each sample is formatted as:
      BOS + <question tokens> + SEP + <answer tokens> + EOS

    During training the model predicts the next token at every
    position (language-model style). Loss is computed only on
    the answer portion (after SEP) to teach the model to answer.
    """

    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: MalayalamTokenizer,
        max_len: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples: List[Dict[str, Any]] = []

        for item in data:
            question = item["question"].strip()
            answer   = item["answer"].strip()

            q_ids = tokenizer.encode(question)
            a_ids = tokenizer.encode(answer)

            # Full sequence: BOS q SEP a EOS
            full_ids = (
                [tokenizer.bos_id]
                + q_ids
                + [tokenizer.sep_id]
                + a_ids
                + [tokenizer.eos_id]
            )

            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]

            sep_pos = full_ids.index(tokenizer.sep_id) if tokenizer.sep_id in full_ids else -1

            # Create loss mask: 1 only on answer tokens (after SEP)
            loss_mask = [0] * len(full_ids)
            if sep_pos != -1:
                for i in range(sep_pos + 1, len(full_ids)):
                    loss_mask[i] = 1

            self.samples.append(
                {
                    "input_ids":  full_ids[:-1],   # all but last
                    "target_ids": full_ids[1:],    # shifted right
                    "loss_mask":  loss_mask[1:],
                    "question":   question,
                    "answer":     answer,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


# ─────────────────────────────────────────────
#  Collate function
# ─────────────────────────────────────────────
def collate_fn(batch: List[Dict], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in batch)

    input_ids  = []
    target_ids = []
    loss_masks = []
    questions  = []
    answers    = []

    for item in batch:
        length = len(item["input_ids"])
        pad_len = max_len - length

        input_ids.append(item["input_ids"]  + [pad_id] * pad_len)
        target_ids.append(item["target_ids"] + [pad_id] * pad_len)
        loss_masks.append(item["loss_mask"]  + [0]      * pad_len)
        questions.append(item["question"])
        answers.append(item["answer"])

    return {
        "input_ids":  torch.tensor(input_ids,  dtype=torch.long),
        "target_ids": torch.tensor(target_ids, dtype=torch.long),
        "loss_mask":  torch.tensor(loss_masks, dtype=torch.float),
        "questions":  questions,
        "answers":    answers,
    }


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def load_json_dataset(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Normalize keys to lowercase
    normalized = []
    for item in data:
        normalized.append(
            {
                "question": item.get("question", item.get("Question", "")),
                "answer":   item.get("answer",   item.get("Answer",   "")),
            }
        )
    print(f"[Dataset] Loaded {len(normalized)} Q&A pairs from {path}")
    return normalized


def build_dataloaders(
    data_path: str,
    tokenizer: MalayalamTokenizer,
    batch_size: int = 16,
    max_len: int = 256,
    val_split: float = 0.1,
) -> Tuple[DataLoader, DataLoader]:
    data = load_json_dataset(data_path)

    split = int(len(data) * (1 - val_split))
    train_data = data[:split]
    val_data   = data[split:]

    train_ds = MalayalamQADataset(train_data, tokenizer, max_len)
    val_ds   = MalayalamQADataset(val_data,   tokenizer, max_len)

    _collate = lambda b: collate_fn(b, tokenizer.pad_id)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=_collate, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=_collate, num_workers=0, pin_memory=False
    )

    print(f"[Dataset] Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_loader, val_loader
