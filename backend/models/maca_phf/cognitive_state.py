import torch
import torch.nn as nn


class CognitiveStateUpdater(nn.Module):
    """z_t = sigmoid(W_z [h_t^AG || z_{t-1}] + b_z),  z_0 = 0."""
    def __init__(self, d_model, d_state=32):
        super().__init__()
        self.d_state = d_state
        self.lin = nn.Linear(d_model + d_state, d_state)

    def init_state(self, batch_size, device):
        return torch.zeros(batch_size, self.d_state, device=device)

    def forward(self, h_ag, z_prev):
        return torch.sigmoid(self.lin(torch.cat([h_ag, z_prev], dim=-1)))