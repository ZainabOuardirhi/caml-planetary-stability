# autoformer_classifier.py

import torch
import torch.nn as nn
import torch.nn.functional as F

# Autoformer components
from Autoformer.layers.Autoformer_EncDec import Encoder, EncoderLayer
from Autoformer.layers.Embed import DataEmbedding_wo_pos
from Autoformer.layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from Autoformer.layers.Autoformer_EncDec import series_decomp



class AutoformerClassifier(nn.Module):
    """
    Autoformer encoder adapted for sequence classification.
    Input  : [B, T, D]
    Output : [B]  (logit for BCEWithLogitsLoss)
    """

    def __init__(
        self,
        input_dim,
        d_model=128,
        n_heads=4,
        e_layers=2,
        d_ff=256,
        moving_avg=25,
        dropout=0.1,
    ):
        super().__init__()

        # --- Autoformer embedding (NO positional encoding in Autoformer) ---
        self.enc_embedding = DataEmbedding_wo_pos(
            c_in=input_dim,
            d_model=d_model,
            dropout=dropout
        )

        # --- Auto-correlation attention ---
        def build_autocorr():
            return AutoCorrelationLayer(
                AutoCorrelation(
                    False,
                    factor=5,
                    attention_dropout=dropout,
                    output_attention=False
                ),
                d_model,
                n_heads
            )

        # --- Encoder layers ---
        self.encoder = Encoder(
            [
                EncoderLayer(
                    build_autocorr(),
                    d_model,
                    d_ff,
                    moving_avg=moving_avg,
                    dropout=dropout,
                    activation="gelu"
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # --- Classification head ---
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(d_model, 1)

    # ---------------------------------------------------------

    def masked_mean(self, x, mask):
        """
        x    : [B,T,D]
        mask : [B,T] True = PAD
        """
        mask = (~mask).float()            # valid = 1
        mask = mask.unsqueeze(-1)         # [B,T,1]

        summed = (x * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)

        return summed / denom

    # ---------------------------------------------------------

    def forward(self, x, key_padding_mask=None):
        """
        x: [B,T,D]
        key_padding_mask: [B,T] (True = PAD)
        """

        # Autoformer requires a time feature tensor.
        # We do NOT have timestamps → create dummy zeros.
        B, T, _ = x.shape
        x_mark = torch.zeros(B, T, 4, device=x.device)

        # embedding
        enc_out = self.enc_embedding(x, x_mark)

        # encoder
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        # ---- Temporal pooling ----
        if key_padding_mask is not None:
            pooled = self.masked_mean(enc_out, key_padding_mask)
        else:
            pooled = enc_out.mean(dim=1)

        # classification
        logit = self.classifier(pooled).squeeze(1)

        return logit
