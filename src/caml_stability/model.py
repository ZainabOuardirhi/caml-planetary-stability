import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)].unsqueeze(0)


class EncoderLayerWithAttn(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.act = F.gelu if activation == "gelu" else F.relu

    def forward(self, src, src_key_padding_mask=None):
        attn_out, attn_w = self.self_attn(
            src,
            src,
            src,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        src = self.norm1(src + self.dropout1(attn_out))
        ffn = self.linear2(self.dropout(self.act(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ffn))
        return src, attn_w


class StabilityTransformerWithAttn(nn.Module):
    def __init__(
        self,
        input_dim: int = 23,
        model_dim: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ff_dim: int = 256,
        p_drop: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, model_dim)
        self.pos_enc = PositionalEncoding(model_dim)
        self.layers = nn.ModuleList(
            [
                EncoderLayerWithAttn(
                    d_model=model_dim,
                    nhead=n_heads,
                    dim_feedforward=ff_dim,
                    dropout=p_drop,
                    activation="gelu",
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
            h, attn_w = layer(
                h,
                src_key_padding_mask=key_padding_mask,
            )
            if return_attn:
                attn_all.append(attn_w)

        if key_padding_mask is not None:
            valid = (~key_padding_mask).unsqueeze(-1).float()
            denom = valid.sum(dim=1).clamp_min(1.0)
            pooled = (h * valid).sum(dim=1) / denom
        else:
            pooled = h.mean(dim=1)

        pooled = self.norm(pooled)
        logits = self.head(pooled).squeeze(1)

        if not return_attn:
            return logits

        attn_last = attn_all[-1]
        importance = attn_last.mean(dim=1).mean(dim=1)

        if key_padding_mask is not None:
            importance = importance.masked_fill(key_padding_mask, 0.0)

        return logits, attn_all, importance
