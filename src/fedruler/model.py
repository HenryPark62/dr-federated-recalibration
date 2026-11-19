"""Backbone + head, ordered cutpoints, and the cumulative-logit (ordinal) likelihood.

Ordinal output for site k:  P(y <= j | x, k) = sigmoid(theta_j^(k) - f_w(x)),  j = 0..3
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 5


class Net(nn.Module):
    """timm backbone with a 5-logit head (loss='ce') or a 1-D severity score head (loss='ordinal')."""

    def __init__(self, name, loss="ce", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, NUM_CLASSES if loss == "ce" else 1)
        self.loss = loss

    def forward(self, x):
        out = self.head(self.backbone(x))
        return out if self.loss == "ce" else out.squeeze(1)


class Cutpoints(nn.Module):
    """Four strictly increasing cutpoints: theta_0 = base, theta_j = theta_{j-1} + softplus(raw_j)."""

    def __init__(self, init=(-1.5, -0.5, 0.5, 1.5)):
        super().__init__()
        init = torch.tensor(init, dtype=torch.float32)
        gaps = init[1:] - init[:-1]
        self.base = nn.Parameter(init[:1].clone())
        self.raw = nn.Parameter(torch.log(torch.expm1(gaps)))  # inverse softplus

    def forward(self):
        return torch.cat([self.base, self.base + torch.cumsum(F.softplus(self.raw), 0)])

    @torch.no_grad()
    def set_theta(self, theta):
        theta = torch.as_tensor(theta, dtype=torch.float32, device=self.base.device)
        gaps = (theta[1:] - theta[:-1]).clamp_min(1e-4)
        self.base.copy_(theta[:1])
        self.raw.copy_(torch.log(torch.expm1(gaps)))


def class_probs(f, theta):
    """f: (B,) scores, theta: (4,) cutpoints -> (B,5) class probabilities (float32)."""
    cum = torch.sigmoid(theta.float()[None, :] - f.float()[:, None])          # P(y <= j)
    p = torch.cat([cum[:, :1], cum[:, 1:] - cum[:, :-1], 1 - cum[:, -1:]], 1)
    return p.clamp_min(1e-7)


def ordinal_nll(f, theta, y):
    return F.nll_loss(torch.log(class_probs(f, theta)), y)


def ordinal_predict(f, theta):
    """Grade = number of cutpoints the score exceeds."""
    return (f.float()[:, None] > theta.float()[None, :]).sum(1)
