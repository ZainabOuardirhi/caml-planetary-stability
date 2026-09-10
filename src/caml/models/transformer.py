import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)


class EncoderLayerWithAttention(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_key_padding_mask=None):
        attn_out, attn = self.self_attn(
            src,
            src,
            src,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        src = self.norm1(src + self.dropout1(attn_out))
        ffn = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ffn))
        return src, attn


class StabilityTransformerWithAttention(nn.Module):
    def __init__(
        self,
        input_dim=23,
        model_dim=128,
        n_heads=4,
        n_layers=4,
        ff_dim=256,
        p_drop=0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, model_dim)
        self.pos_enc = PositionalEncoding(model_dim)
        self.layers = nn.ModuleList(
            [
                EncoderLayerWithAttention(
                    model_dim,
                    n_heads,
                    dim_feedforward=ff_dim,
                    dropout=p_drop,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, 1)

    def forward(self, x, key_padding_mask=None, return_attn=False):
        h = self.pos_enc(self.in_proj(x))
        attn_all = []

        for layer in self.layers:
            h, attn = layer(h, src_key_padding_mask=key_padding_mask)
            if return_attn:
                attn_all.append(attn)

        if key_padding_mask is None:
            pooled = h.mean(dim=1)
        else:
            valid = (~key_padding_mask).unsqueeze(-1).float()
            denom = valid.sum(dim=1).clamp_min(1.0)
            pooled = (h * valid).sum(dim=1) / denom

        logits = self.head(self.norm(pooled)).squeeze(-1)

        if return_attn:
            return logits, attn_all
        return logits


class StabilityTransformer(nn.Module):
    def __init__(
        self,
        input_dim=23,
        model_dim=128,
        n_heads=4,
        n_layers=4,
        ff_dim=256,
        p_drop=0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, model_dim)
        self.pos_enc = PositionalEncoding(model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=p_drop,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, 1)

    def forward(self, x, key_padding_mask=None):
        h = self.pos_enc(self.in_proj(x))
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)

        if key_padding_mask is None:
            pooled = h.mean(dim=1)
        else:
            valid = (~key_padding_mask).unsqueeze(-1).float()
            pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        return self.head(self.norm(pooled)).squeeze(-1)


StabilityTransformerWithAttn = StabilityTransformerWithAttention
