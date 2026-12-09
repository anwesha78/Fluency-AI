"""Losses for class-imbalanced stuttering classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017).

    Scales cross-entropy by (1 - p_t)^gamma, so confidently-correct (mostly
    NoStutteredWords) clips contribute little and hard, rare clips dominate.
    alpha: optional per-class weights, as in weighted cross-entropy.
    """

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits, target):
        log_p = F.log_softmax(logits.float(), dim=1)
        log_pt = log_p.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - log_pt.exp()) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def build_loss(name, class_weights=None, gamma=2.0, label_smoothing=0.0):
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma=gamma)
    if name == "weighted_focal":
        return FocalLoss(gamma=gamma, alpha=class_weights)
    raise ValueError(f"unknown loss {name}")
