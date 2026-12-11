"""Υ: 4-layer dependency classifier (paper Section V-C, Fig. dependency classifier).

    x_ij -> [Linear 512 -> BN -> ReLU -> Dropout]
         -> [Linear 256 -> BN -> ReLU -> Dropout]
         -> [Linear 128 ->      ReLU -> Dropout]
         -> Linear C  (softmax in the loss)

Loss: class-weighted cross-entropy + μ Σ_l ||W^(l)||_F^2   (paper Eq. for L(W_Υ)).
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class UpsilonMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden=(512, 256, 128), bn_layers=2, dropout=0.3):
        super().__init__()
        layers, d = [], d_in
        for l, h in enumerate(hidden):
            layers.append(nn.Linear(d, h))
            if l < bn_layers:
                layers.append(nn.BatchNorm1d(h))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.out(self.body(x))

    def weight_matrices(self):
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]


def upsilon_loss(model, logits, y, class_weights, mu):
    ce = F.cross_entropy(logits, y, weight=class_weights)
    l2 = sum((W ** 2).sum() for W in model.weight_matrices())
    return ce + mu * l2, ce.item()


def n_dense_params(d_in, n_classes, hidden=(512, 256, 128)):
    """Dense-layer parameters excluding BatchNorm (the 558,597 in the paper
    for d_in=768, C=5)."""
    dims = [d_in, *hidden, n_classes]
    return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
