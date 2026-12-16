"""Student model: z^s_i = g_phi_s(f_theta_s(X, A)) with a GCN / GAT / GraphSAGE encoder."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


def _conv(backbone: str, in_dim: int, out_dim: int, dropout: float) -> nn.Module:
    if backbone == "gcn":
        return GCNConv(in_dim, out_dim)
    if backbone == "gat":
        return GATConv(in_dim, out_dim, heads=1, concat=False, dropout=dropout)
    if backbone == "graphsage":
        return SAGEConv(in_dim, out_dim)
    raise ValueError(f"Unsupported backbone: {backbone}. Choose from 'gcn', 'gat', 'graphsage'.")


class StudentGNN(nn.Module):
    """Two-layer GNN encoder f_theta_s followed by a linear classifier g_phi_s."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, backbone: str = "gcn", dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([_conv(backbone, input_dim, hidden_dim, dropout)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim)])
        self.convs.append(_conv(backbone, hidden_dim, hidden_dim, dropout))
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index):
        h = self.convs[0](x, edge_index)
        h = F.dropout(F.relu(self.bns[0](h)), p=self.dropout, training=self.training)
        return self.classifier(self.convs[1](h, edge_index))
