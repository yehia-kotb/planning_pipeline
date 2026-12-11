"""ℵ: two-layer GAT criticality regressor (paper Section V-D, Fig. gat2_module).

  Layer 1: GAT, 4 heads x 64, concatenated, ELU      -> 256
  Layer 2: GAT, 2 heads x 16, averaged,     ELU      -> 32
  Output : Linear(32 -> 1), sigmoid                  -> y_hat in [0, 1]

Direction matters for criticality (it depends on what comes AFTER a task),
but GATConv only aggregates along edge direction. Each edge is therefore
added in both directions with an edge attribute [forward, backward, FS, SS,
FF, SF], so attention can treat predecessors and successors differently.
`arch: mlp` keeps everything except message passing (the graph ablation).

`skip: true` (default) also feeds each node's own input features to the output
layer. Attention averages a node with its neighbours, which blurs strong
per-node signals such as planned criticality; the skip connection lets the
GAT add neighbourhood information ON TOP of them. Set `skip: false` for the
architecture exactly as drawn in the paper, and report the difference as an
ablation.

`residual: true` (python -m aleph.train --residual) starts from the planned
schedule: logit(y_hat) = logit(CPM-on-plan criticality) + correction, where
the correction is what the GAT learns. The output layer starts at zero, so
before training the model IS the CPM baseline; training (with early stopping
on validation projects, which also scores the untrained state) can only move
it where that helps. The network learns how execution deviates from the plan,
instead of re-deriving longest paths, which message passing cannot do exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

EDGE_DIM = 6


class AlephGAT(nn.Module):
    def __init__(self, d_in: int, cfg: dict):
        super().__init__()
        h1, k1, h2, k2, p = cfg["hidden1"], cfg["heads1"], cfg["hidden2"], cfg["heads2"], cfg["dropout"]
        self.arch, self.p = cfg["arch"], p
        if self.arch == "gat":
            self.l1 = GATConv(d_in, h1, heads=k1, concat=True, edge_dim=EDGE_DIM, negative_slope=0.2, dropout=p)
            self.extra = nn.ModuleList(GATConv(h1 * k1, h1, heads=k1, concat=True, edge_dim=EDGE_DIM, dropout=p)
                                       for _ in range(cfg.get("extra_layers", 0)))
            self.l2 = GATConv(h1 * k1, h2, heads=k2, concat=False, edge_dim=EDGE_DIM, negative_slope=0.2, dropout=p)
        else:
            self.l1 = nn.Linear(d_in, h1 * k1)
            self.extra = nn.ModuleList(nn.Linear(h1 * k1, h1 * k1) for _ in range(cfg.get("extra_layers", 0)))
            self.l2 = nn.Linear(h1 * k1, h2)
        self.skip = cfg.get("skip", True)
        self.out = nn.Linear(h2 + (d_in if self.skip else 0), 1)
        self.residual = cfg.get("residual", False)
        self._init_uniform()
        if self.residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def _init_uniform(self):
        # Paper: "Initial weights ... drawn from a uniform distribution U(-a, a)" (Glorot).
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x, edge_index, edge_attr, prior=None):
        x0 = x
        x = F.dropout(x, self.p, self.training)
        if self.arch == "gat":
            x = F.elu(self.l1(x, edge_index, edge_attr))
            for l in self.extra:
                x = F.elu(l(F.dropout(x, self.p, self.training), edge_index, edge_attr))
            x = F.elu(self.l2(F.dropout(x, self.p, self.training), edge_index, edge_attr))
        else:
            x = F.elu(self.l1(x))
            for l in self.extra:
                x = F.elu(l(F.dropout(x, self.p, self.training)))
            x = F.elu(self.l2(F.dropout(x, self.p, self.training)))
        if self.skip:
            x = torch.cat([x, x0], -1)
        out = self.out(x).squeeze(-1)             # logits; sigmoid applied in loss / predict
        if self.residual:
            p = prior.clamp(0.02, 0.98)
            out = out + torch.log(p / (1 - p))
        return out


def listnet(scores, y, batch, tau=0.1):
    """ListNet ranking loss inside each project: cross-entropy between the
    softmax of true and predicted criticality over that project's activities."""
    from torch_geometric.utils import softmax
    pt = softmax(y / tau, batch)
    pp = softmax(scores / tau, batch)
    n_graphs = int(batch.max()) + 1
    return -(pt * torch.log(pp + 1e-9)).sum() / n_graphs


def aleph_loss(logits, y, kind: str, batch=None, rank_weight: float = 0.1):
    """mse | bce | mse_rank (MSE + rank_weight * per-project ListNet)."""
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logits, y)
    s = torch.sigmoid(logits)
    loss = F.mse_loss(s, y)
    if kind == "mse_rank":
        if batch is None:
            batch = torch.zeros_like(y, dtype=torch.long)
        loss = loss + rank_weight * listnet(s, y, batch)
    return loss
