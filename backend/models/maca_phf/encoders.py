import torch.nn as nn

from backend.models.basic_transformer.encoder import TransformerEncoder


class TextEncoder(nn.Module):
    """Teks tiap interaksi -> h_text (B, T, d). Memakai encoder scratch (bisa diganti XLM-R nanti)."""
    def __init__(self, vocab_size, pad_id, d_model=64, n_heads=4, n_layers=2,
                 d_ff=128, max_tokens=48, dropout=0.1):
        super().__init__()
        self.enc = TransformerEncoder(vocab_size, d_model=d_model, n_heads=n_heads,
                                      n_layers=n_layers, d_ff=d_ff, max_len=max_tokens,
                                      dropout=dropout, pad_id=pad_id)

    def forward(self, input_ids, tok_mask):
        B, T, L = input_ids.shape
        h, _ = self.enc(input_ids.reshape(B * T, L), tok_mask.reshape(B * T, L))
        return h[:, 0].reshape(B, T, -1)  # [CLS] tiap interaksi


class FeatureEncoder(nn.Module):
    """Dipakai untuk chart (fitur Vega-Lite), behavior, dan time."""
    def __init__(self, in_dim, d_model=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )

    def forward(self, x):
        return self.net(x)


class ContextEncoder(nn.Module):
    """Topik + tingkat kesulitan + jenis tugas -> h_context (B, d)."""
    def __init__(self, d_model=64, n_topics=6, n_difficulties=3, n_tasks=3):
        super().__init__()
        self.topic = nn.Embedding(n_topics, d_model)
        self.difficulty = nn.Embedding(n_difficulties, d_model)
        self.task = nn.Embedding(n_tasks, d_model)
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU())

    def forward(self, topic, difficulty, task):
        return self.proj(self.topic(topic) + self.difficulty(difficulty) + self.task(task))