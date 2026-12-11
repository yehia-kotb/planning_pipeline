"""Θ + Φ: bipartite GAT that predicts the outcome of employee u on new task v
(paper Section V-E/V-F, Fig. gat1_module).

  x (block layout: [employee features | task features | type flag])
  -> Linear to 16-d           == the paper's per-type projections (the blocks
                                 are disjoint, so one Linear acts as two)
  -> GAT 4 heads x 64, concat, ReLU      -> 256
  -> GAT 1 head  x 64                    -> 64
  Edge scorer: [h_u || h_v || e'_uv] -> 64, LeakyReLU(0.01), Dropout(0.2) -> targets

Θ (employee encoder) is the employee projection plus the message passing over
the employee's past tasks; it is trained jointly with Φ (no experience labels
exist in Jira/TAWOS, see README).

Message passing runs over HISTORY edges (employee <-> past task, with the past
outcome as edge feature); new tasks have no edges yet, so their
representation is their projected features. `arch: mlp` removes message
passing: employees are then represented by their aggregate features only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .features import EDGE_DIM


class PerfGAT(nn.Module):
    def __init__(self, d_in: int, d_pair: int, n_targets: int, cfg: dict):
        super().__init__()
        p, k1, h1, h2 = cfg["dropout"], cfg["heads1"], cfg["hidden1"], cfg["hidden2"]
        self.arch, self.skip, self.p = cfg["arch"], cfg.get("skip", True), p
        self.proj = nn.Linear(d_in, cfg["proj_dim"])
        if self.arch == "gat":
            self.g1 = GATConv(cfg["proj_dim"], h1, heads=k1, concat=True, edge_dim=EDGE_DIM)
            self.g2 = GATConv(h1 * k1, h2, heads=1, concat=False, edge_dim=EDGE_DIM)
        else:
            self.g1 = nn.Linear(cfg["proj_dim"], h1 * k1)
            self.g2 = nn.Linear(h1 * k1, h2)
        d_node = h2 + (cfg["proj_dim"] if self.skip else 0)
        self.s1 = nn.Linear(2 * d_node + d_pair, cfg["scorer_hidden"])
        self.s2 = nn.Linear(cfg["scorer_hidden"], n_targets)

    def node_repr(self, x, edge_index, edge_attr):
        h0 = self.proj(x)
        if self.arch == "gat":
            h = F.relu(self.g1(h0, edge_index, edge_attr))
            h = self.g2(F.dropout(h, self.p, self.training), edge_index, edge_attr)
        else:
            h = self.g2(F.dropout(F.relu(self.g1(h0)), self.p, self.training))
        return torch.cat([h, h0], -1) if self.skip else h

    def forward(self, b):
        h = self.node_repr(b.x, b.edge_index, b.edge_attr)
        r = torch.cat([h[b.pair_u], h[b.pair_v], b.pair_feat], -1)
        g = F.dropout(F.leaky_relu(self.s1(r), 0.01), self.p, self.training)
        return self.s2(g)
