import torch
import torch.nn as nn
import math

class InformerValueEmbedding(nn.Module):
    """
    Replacement for Informer's DataEmbedding.
    Keeps value projection + positional encoding
    Removes calendar/time encoding (not meaningful for simulations).
    """

    def __init__(self, c_in, d_model, dropout=0.1, max_len=5000):
        super().__init__()

        # value projection
        self.value_embedding = nn.Linear(c_in, d_model)

        # positional encoding (same idea as Transformer)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B,T,D]
        x = self.value_embedding(x)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
