from Informer2020.models.attn import ProbAttention, AttentionLayer
from Informer2020.models.encoder import Encoder, EncoderLayer
from Informer2020.models.embed import DataEmbedding

import torch
import torch.nn as nn


class InformerClassifier(nn.Module):

    def __init__(self, input_dim, d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1):
        super().__init__()

        # Informer embedding
        self.embedding = DataEmbedding(
            c_in=input_dim,
            d_model=d_model,
            embed_type='fixed',   # IMPORTANT
            freq='h',             # dummy (we will fake time features)
            dropout=dropout
        )

        # ProbSparse attention
        attn = ProbAttention(False, factor=5, attention_dropout=dropout, output_attention=False)

        # encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(attn, d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation="gelu"
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # classification head
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, key_padding_mask=None):

        # x: [B,T,D]
        B, T, _ = x.shape
        device = x.device

        # ---- THIS IS THE CRITICAL PART ----
        # Informer REQUIRES time features (x_mark)
        # We fake them (all zeros)
        x_mark = torch.zeros(B, T, 4, device=device)

        # embedding
        enc_out = self.embedding(x, x_mark)

        # encoder
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        # pooling
        enc_out = enc_out.transpose(1, 2)   # [B,D,T]
        pooled = self.pool(enc_out).squeeze(-1)

        logit = self.classifier(pooled).squeeze(1)

        return logit
