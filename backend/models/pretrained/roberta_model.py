import torch.nn as nn
from transformers import AutoModel
import torch


class XLMRClassifier(nn.Module):
    """[CLS] (<s>) -> XLM-R encoder -> h_CLS -> Dropout -> Linear -> logits.

    freeze_encoder    : True  -> hanya head yang dilatih (transfer learning 'frozen')
    freeze_embeddings : True  -> (saat fine-tune) embedding dibekukan agar hemat
                                 RAM/waktu di CPU; embedding XLM-R ±192M parameter.
    """
    def __init__(self, model_name="FacebookAI/xlm-roberta-base", n_classes=6,
                 freeze_encoder=False, freeze_embeddings=False, dropout=0.1):
        super().__init__()
        self.freeze_encoder = freeze_encoder
        self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, n_classes)

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        elif freeze_embeddings:
            for p in self.encoder.embeddings.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:      # encoder beku -> tanpa dropout
            self.encoder.eval()
        return self

    def forward(self, input_ids, attention_mask, attn_bias=None):
        mask = attention_mask.long()
        if self.freeze_encoder:
            with torch.no_grad():
                out = self.encoder(input_ids=input_ids, attention_mask=mask)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=mask)
        h_cls = out.last_hidden_state[:, 0]
        return self.classifier(self.drop(h_cls))