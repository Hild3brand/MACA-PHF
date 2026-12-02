import re
from collections import Counter

PAD, UNK, CLS = "[PAD]", "[UNK]", "[CLS]"
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str):
    return _TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, max_size: int = 10000, min_freq: int = 1):
        self.max_size, self.min_freq = max_size, min_freq
        self.itos = [PAD, UNK, CLS]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @property
    def pad_id(self): return self.stoi[PAD]
    @property
    def unk_id(self): return self.stoi[UNK]
    @property
    def cls_id(self): return self.stoi[CLS]
    def __len__(self): return len(self.itos)

    def build(self, texts):
        """Bangun vocab HANYA dari data train (hindari leakage)."""
        counter = Counter(tok for t in texts for tok in tokenize(t))
        for tok, freq in counter.most_common(self.max_size - len(self.itos)):
            if freq >= self.min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
        return self

    def encode(self, text: str, max_len: int = 128):
        ids = [self.cls_id] + [self.stoi.get(t, self.unk_id) for t in tokenize(text)]
        return ids[:max_len]