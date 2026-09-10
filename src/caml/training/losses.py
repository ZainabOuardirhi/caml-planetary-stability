import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        loss = self.alpha * (1.0 - pt).pow(self.gamma) * bce
        return loss.mean()


def weighted_bce(pos_weight=None, device=None):
    if pos_weight is None:
        return nn.BCEWithLogitsLoss()
    weight = torch.tensor(float(pos_weight), device=device)
    return nn.BCEWithLogitsLoss(pos_weight=weight)
