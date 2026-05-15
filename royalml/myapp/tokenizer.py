"""
Malayalam Tokenizer — character-level BPE-style tokenizer
built from scratch (no external tokenizer libraries required).
Works correctly with Unicode Malayalam script (U+0D00–U+0D7F).
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
#  Special tokens
# ─────────────────────────────────────────────
PAD_TOKEN   = "<pad>"
UNK_TOKEN   = "<unk>"
BOS_TOKEN   = "<bos>"
EOS_TOKEN   = "<eos>"
SEP_TOKEN   = "<sep>"   # separates question and answer during training
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, SEP_TOKEN]


class MalayalamTokenizer:
    """
    Character-level tokenizer with vocabulary built from the dataset.
    Supports Malayalam Unicode characters natively.
    Vocabulary is saved / loaded from JSON for reproducibility.
    """

    def __init__(self):
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self._built = False

        # Pre-register specials
        for tok in SPECIAL_TOKENS:
            self._add_token(tok)

    # ── Internal helpers ──────────────────────

    def _add_token(self, token: str) -> int:
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token
        return self.token2id[token]

    @staticmethod
    def _split_chars(text: str) -> List[str]:
        """
        Split text into meaningful units.
        Malayalam conjuncts (akshara) are kept together using
        grapheme cluster logic: consonant + optional virama + next consonant.
        For simplicity we use a regex that captures:
          - Malayalam grapheme clusters (base + optional matras/signs)
          - ASCII words
          - Punctuation / spaces as single chars
        """
        # Matches Malayalam akshara clusters or single non-ML chars
        pattern = re.compile(
            r"[\u0D00-\u0D7F][\u0D3E-\u0D4E\u0D55-\u0D56\u0D62-\u0D63\u0D02\u0D03\u0D4D]*"
            r"|[a-zA-Z0-9]+"
            r"|."
        )
        return pattern.findall(text)

    # ── Build vocabulary ──────────────────────

    def build_vocab(self, texts: List[str], min_freq: int = 1) -> None:
        """Build vocabulary from a list of texts."""
        counter: Counter = Counter()
        for text in texts:
            tokens = self._split_chars(text.strip())
            counter.update(tokens)

        for token, freq in sorted(counter.items(), key=lambda x: -x[1]):
            if freq >= min_freq:
                self._add_token(token)

        self._built = True
        print(f"[Tokenizer] Vocabulary size: {len(self.token2id)}")

    # ── Encode / Decode ───────────────────────

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        tokens = self._split_chars(text.strip())
        ids = [self.token2id.get(t, self.token2id[UNK_TOKEN]) for t in tokens]
        if add_bos:
            ids = [self.token2id[BOS_TOKEN]] + ids
        if add_eos:
            ids = ids + [self.token2id[EOS_TOKEN]]
        if max_length:
            ids = ids[:max_length]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        specials = set(SPECIAL_TOKENS)
        chars = []
        for i in ids:
            tok = self.id2token.get(i, UNK_TOKEN)
            if skip_special and tok in specials:
                continue
            chars.append(tok)
        return "".join(chars)

    def pad(self, ids: List[int], max_length: int) -> List[int]:
        pad_id = self.token2id[PAD_TOKEN]
        return ids + [pad_id] * (max_length - len(ids))

    # ── Persistence ───────────────────────────

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"token2id": self.token2id}, f, ensure_ascii=False, indent=2)
        print(f"[Tokenizer] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "MalayalamTokenizer":
        tok = cls.__new__(cls)
        tok.token2id = {}
        tok.id2token = {}
        tok._built = True
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for token, idx in data["token2id"].items():
            tok.token2id[token] = idx
            tok.id2token[idx] = token
        print(f"[Tokenizer] Loaded vocab size: {len(tok.token2id)} from {path}")
        return tok

    # ── Properties ────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self.token2id)

    @property
    def pad_id(self) -> int:
        return self.token2id[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token2id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token2id[EOS_TOKEN]

    @property
    def sep_id(self) -> int:
        return self.token2id[SEP_TOKEN]
