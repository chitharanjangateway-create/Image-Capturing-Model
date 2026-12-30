"""Word-level tokenizer with clean normalization, vocabulary serialization, and ID encoding."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[.,!?]")


class WordTokenizer:
    """Reproducible caption tokenizer supporting special tokens and JSON save/load."""

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    def __init__(self, vocab: Dict[str, int] | None = None) -> None:
        if vocab is None:
            self.token_to_id = {
                self.PAD_TOKEN: 0,
                self.BOS_TOKEN: 1,
                self.EOS_TOKEN: 2,
                self.UNK_TOKEN: 3,
            }
        else:
            self.token_to_id = dict(vocab)
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token_to_id)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return TOKEN_PATTERN.findall(text.lower().strip())

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1, max_vocab: int = 15000) -> "WordTokenizer":
        counter: Counter[str] = Counter()
        for t in texts:
            counter.update(cls.tokenize(t))
        vocab: Dict[str, int] = {
            cls.PAD_TOKEN: 0,
            cls.BOS_TOKEN: 1,
            cls.EOS_TOKEN: 2,
            cls.UNK_TOKEN: 3,
        }
        for word, freq in counter.most_common():
            if freq < min_freq or len(vocab) >= max_vocab:
                break
            if word not in vocab:
                vocab[word] = len(vocab)
        return cls(vocab)

    def encode_caption(self, text: str, max_len: int = 28) -> List[int]:
        """Encodes caption as [<bos>, w1, w2, ..., <eos>, <pad>...]."""
        toks = self.tokenize(text)[: max_len - 2]
        ids = [self.bos_id] + [self.token_to_id.get(w, self.unk_id) for w in toks] + [self.eos_id]
        if len(ids) < max_len:
            ids.extend([self.pad_id] * (max_len - len(ids)))
        return ids[:max_len]

    def encode_tags(self, tags: List[str], max_tags: int = 12) -> tuple[List[int], List[bool]]:
        toks: List[str] = []
        for t in tags:
            toks.extend(self.tokenize(t))
        toks = toks[:max_tags]
        ids = [self.token_to_id.get(w, self.unk_id) for w in toks]
        mask = [True] * len(ids)
        while len(ids) < max_tags:
            ids.append(self.pad_id)
            mask.append(False)
        return ids[:max_tags], mask[:max_tags]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        words: List[str] = []
        for i in ids:
            idx = int(i)
            if idx == self.eos_id and skip_special:
                break
            if skip_special and idx in (self.pad_id, self.bos_id):
                continue
            tok = self.id_to_token.get(idx, self.UNK_TOKEN)
            if skip_special and tok == self.UNK_TOKEN:
                continue
            words.append(tok)
        text = " ".join(words)
        text = re.sub(r"\s+([.,!?])", r"\1", text)
        return text.strip()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.token_to_id, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        vocab = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab)
