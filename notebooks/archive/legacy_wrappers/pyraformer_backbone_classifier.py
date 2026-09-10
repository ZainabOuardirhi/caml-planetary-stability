import torch
import torch.nn as nn
import sys

# make package visible
if "/path/to/CAML/Pyraformer" not in sys.path:
    sys.path.insert(0, "/path/to/CAML/Pyraformer")

from pyraformer.embed import DataEmbedding
from pyraformer.Layers import EncoderLayer, Conv_Construct


class PyraformerClassifier(nn.Module):

    def __init__(self, input_dim, seq_len=32, d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1):
        super().__init__()

        self.seq_len = seq_len

        # embedding
        self.embedding = DataEmbedding(input_dim, d_model, dropout)

        # PYRAMID CONSTRUCTION (THIS IS THE CORE OF PYRAFORMER)
        self.pyramid = Conv_Construct(
            d_model=d_model,
            window_size=[2,2,2],
            d_inner=d_ff
        )

        # encoder layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                d_inner=d_ff,
                n_head=n_heads,
                d_k=d_model//n_heads,
                d_v=d_model//n_heads,
                dropout=dropout,
                normalize_before=False
            )
            for _ in range(e_layers)
        ])

        # classifier
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, key_padding_mask=None):

        B, T, D = x.shape

        # dummy time features
        x_mark = torch.zeros(B, T, 4, device=x.device)

        # embedding
        x = self.embedding(x, x_mark)

        # build pyramid
        x = self.pyramid(x)

        # encoder
        for layer in self.encoder_layers:
            x, _ = layer(x)

        # pooling
        x = x.transpose(1,2)
        pooled = self.pool(x).squeeze(-1)

        # classification
        logit = self.classifier(pooled).squeeze(1)

        return logit
