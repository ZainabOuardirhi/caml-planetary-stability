import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x, mask):
    if mask is None:
        return x.mean(dim=1)
    valid = (~mask).unsqueeze(-1).to(x.dtype)
    return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class TCNClassifier(nn.Module):
    def __init__(self, input_dim, hidden=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, key_padding_mask=None):
        h = self.net(x.transpose(1, 2)).transpose(1, 2)
        pooled = masked_mean(h, key_padding_mask)
        return self.head(pooled).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, input_dim, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, key_padding_mask=None):
        h, _ = self.gru(x)
        pooled = masked_mean(h, key_padding_mask)
        return self.head(pooled).squeeze(-1)


class InceptionBlock(nn.Module):
    def __init__(self, input_dim, channels=32):
        super().__init__()
        self.b1 = nn.Conv1d(input_dim, channels, kernel_size=3, padding=1)
        self.b2 = nn.Conv1d(input_dim, channels, kernel_size=5, padding=2)
        self.b3 = nn.Conv1d(input_dim, channels, kernel_size=9, padding=4)
        self.proj = nn.Conv1d(channels * 3, channels * 3, kernel_size=1)

    def forward(self, x):
        h = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return F.gelu(self.proj(h))


class InceptionTimeClassifier(nn.Module):
    def __init__(self, input_dim, channels=32, dropout=0.1):
        super().__init__()
        self.block1 = InceptionBlock(input_dim, channels)
        self.block2 = InceptionBlock(channels * 3, channels)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels * 3, 1)

    def forward(self, x, key_padding_mask=None):
        h = self.block1(x.transpose(1, 2))
        h = self.block2(h).transpose(1, 2)
        h = self.dropout(h)
        pooled = masked_mean(h, key_padding_mask)
        return self.head(pooled).squeeze(-1)
