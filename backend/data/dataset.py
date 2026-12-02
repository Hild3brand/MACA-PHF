import torch
from torch.utils.data import Dataset


class TextClsDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=128):
        self.items = [(vocab.encode(t, max_len), y) for t, y in zip(texts, labels)]

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def make_collate(pad_id: int):
    def collate(batch):
        max_t = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), max_t), pad_id, dtype=torch.long)
        pad_mask = torch.zeros((len(batch), max_t), dtype=torch.bool)  # True = token valid
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            pad_mask[i, :len(ids)] = True
        return input_ids, pad_mask, labels
    return collate