import torch.nn as nn
from .encoder import TransformerEncoder


class BasicTransformerClassifier(nn.Module):
    """[CLS] -> Transformer encoder -> h_CLS -> Linear -> logits (softmax ada di loss)."""
    def __init__(self, vocab_size, n_classes=6, pad_id=0, **enc_kwargs):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, pad_id=pad_id, **enc_kwargs)
        self.classifier = nn.Linear(self.encoder.d_model, n_classes)

    def forward(self, input_ids, pad_mask, attn_bias=None):
        h, _ = self.encoder(input_ids, pad_mask, attn_bias)
        return self.classifier(h[:, 0])  # h_CLS