import torch
import torch.nn as nn

# FEDformer components
from FEDformer.layers.Embed import DataEmbedding_wo_pos
from FEDformer.layers.Autoformer_EncDec import Encoder, EncoderLayer, my_Layernorm
from FEDformer.layers.AutoCorrelation import AutoCorrelationLayer
from FEDformer.layers.FourierCorrelation import FourierBlock


class FEDformerClassifier(nn.Module):

    def __init__(
        self,
        input_dim,
        seq_len=32,
        d_model=128,
        n_heads=8,
        e_layers=2,
        d_ff=256,
        dropout=0.1,
        modes=32,
        mode_select_method="random",
    ):
        super().__init__()

        self.n_heads = n_heads
        self.seq_len = seq_len
        self.d_model = d_model

        # ---- embedding ----
        self.enc_embedding = DataEmbedding_wo_pos(
            input_dim,
            d_model,
            dropout=dropout
        )

        # ---- Fourier attention block (CORE) ----
        encoder_self_att = FourierBlock(
            in_channels=d_model,
            out_channels=d_model,
            seq_len=seq_len,
            modes=modes,
            mode_select_method=mode_select_method
        )

        # ---- encoder ----
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        encoder_self_att,
                        d_model,
                        n_heads
                    ),
                    d_model,
                    d_ff,
                    moving_avg=25,
                    dropout=dropout,
                    activation="gelu"
                )
                for _ in range(e_layers)
            ],
            norm_layer=my_Layernorm(d_model)
        )

        # FEDformer uses FFT -> ComplexHalf breaks under AMP
        self.disable_amp = True

        # ---- classifier head ----
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, key_padding_mask=None):
        """
        x: [B, T, D]
        key_padding_mask: [B, T] with True = PAD (same convention as your pipeline)
        """

        # FEDformer uses FFT -> force fp32, disable autocast inside forward
        with torch.amp.autocast("cuda", enabled=False):
            x = x.float()
            B, T, D = x.shape

            # FEDformer expects time features; we provide dummy marks (safe)
            x_mark = torch.zeros(B, T, 4, device=x.device, dtype=x.dtype)

            # embedding
            enc_out = self.enc_embedding(x, x_mark)

            # encoder
            enc_out, _ = self.encoder(enc_out, attn_mask=None)  # [B,T,d_model]

            # ---- pooling (mask-aware mean) ----
            if key_padding_mask is not None:
                valid = (~key_padding_mask).unsqueeze(-1).to(enc_out.dtype)  # [B,T,1]
                denom = valid.sum(dim=1).clamp(min=1.0)                      # [B,1]
                pooled = (enc_out * valid).sum(dim=1) / denom                # [B,d_model]
            else:
                pooled = enc_out.mean(dim=1)                                 # [B,d_model]

            logit = self.classifier(pooled).squeeze(1)  # [B]
            return logit
