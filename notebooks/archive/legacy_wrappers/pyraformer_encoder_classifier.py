import sys
import torch
import torch.nn as nn

# make repo visible
PYRA_ROOT = "/path/to/CAML/Pyraformer/pyraformer"
if PYRA_ROOT not in sys.path:
    sys.path.insert(0, PYRA_ROOT)

# import ONLY the real building blocks
from pyraformer.embed import DataEmbedding
from pyraformer.Layers import Encoder
from pyraformer.SubLayers import EncoderLayer
from pyraformer.graph_attention import GraphSelfAttention



class PyraformerClassifier(nn.Module):

    def __init__(self, input_dim, seq_len=32, d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1):
        super().__init__()

        self.seq_len = seq_len

        # ---- embedding ----
        self.embedding = DataEmbedding(input_dim, d_model, dropout)

        # ---- pyramidal encoder ----
        self.encoder = Encoder(
            [
                EncoderLayer(
                    GraphSelfAttention(
                        d_model,
                        n_heads
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout
                )
                for _ in range(e_layers)
            ]
        )

        # ---- classification head ----
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, key_padding_mask=None):

        B, T, D = x.shape

        # dummy time features
        x_mark = torch.zeros(B, T, 4, device=x.device)

        # embedding
        enc = self.embedding(x, x_mark)

        # encoder
        enc = self.encoder(enc)

        # pooling
        enc = enc.transpose(1, 2)
        pooled = self.pool(enc).squeeze(-1)

        logit = self.classifier(pooled).squeeze(1)

        return logit
