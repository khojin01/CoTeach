"""GNN teacher: DGI-pretrained GCN encoder + MLP classifier trained on the k-shot nodes."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNEncoder(nn.Module):
    """Two-layer GCN encoder (GCN -> BN -> ReLU -> dropout -> GCN)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GCNConv(input_dim, hidden_dim)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim)])
        self.convs.append(GCNConv(hidden_dim, output_dim))

    def forward(self, x, edge_index):
        x = self.convs[0](x, edge_index)
        x = F.dropout(F.relu(self.bns[0](x)), p=self.dropout, training=self.training)
        return self.convs[1](x, edge_index)


class DGI(nn.Module):
    """Deep Graph Infomax: discriminate node embeddings of the graph vs. a feature-shuffled graph."""

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, dropout: float = 0.5):
        super().__init__()
        self.encoder = GCNEncoder(input_dim, hidden_dim, embedding_dim, dropout)
        # Bilinear discriminator s(h, c) = (W h) . c
        self.disc_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def loss(self, x, edge_index) -> torch.Tensor:
        pos = self.encoder(x, edge_index)
        summary = torch.sigmoid(pos.mean(dim=0))
        neg = self.encoder(x[torch.randperm(x.size(0), device=x.device)], edge_index)
        summary = summary.unsqueeze(0).expand(pos.size(0), -1)
        pos_scores = (self.disc_proj(pos) * summary).sum(dim=-1)
        neg_scores = (self.disc_proj(neg) * summary).sum(dim=-1)
        return F.binary_cross_entropy_with_logits(pos_scores, torch.ones_like(pos_scores)) + \
            F.binary_cross_entropy_with_logits(neg_scores, torch.zeros_like(neg_scores))

    @torch.no_grad()
    def embed(self, x, edge_index) -> torch.Tensor:
        self.eval()
        return F.normalize(self.encoder(x, edge_index), p=2, dim=-1)


class GNNTeacher:
    """f_theta_g (DGI encoder) followed by g_phi_g (2-layer MLP) trained with CE on the k-shot nodes."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embedding_dim: int,
        num_classes: int,
        lr: float,
        weight_decay: float,
        head_hidden_dim: int,
        head_epochs: int,
        head_lr: float,
        device: str,
    ):
        self.device = torch.device(device)
        self.num_classes = int(num_classes)
        self.hidden_dim, self.embedding_dim = int(hidden_dim), int(embedding_dim)
        self.head_hidden_dim, self.head_epochs, self.head_lr = int(head_hidden_dim), int(head_epochs), float(head_lr)
        self.dgi = DGI(input_dim, hidden_dim, embedding_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.dgi.parameters(), lr=lr, weight_decay=weight_decay)

    def fit_ssl(self, x: torch.Tensor, edge_index: torch.Tensor, epochs: int) -> torch.Tensor:
        """Train DGI (mixed precision on CUDA) and return the frozen, L2-normalized node embeddings."""
        x, edge_index = x.to(self.device), edge_index.to(self.device)
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        for epoch in range(epochs):
            self.dgi.train()
            self.optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = self.dgi.loss(x, edge_index)
            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()
            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(f"[GNN Teacher] DGI epoch {epoch + 1}/{epochs} | loss={loss.item():.4f}")
        return self.dgi.embed(x, edge_index).detach()

    def fit_head(self, embeddings: torch.Tensor, labels: torch.Tensor, k_shot_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Train the MLP classifier on the k-shot nodes; c^g_i is the top-1 softmax probability."""
        inputs = embeddings.detach().to(self.device)
        labels = labels.to(self.device).long()
        k_shot_mask = k_shot_mask.to(self.device).bool()
        head = nn.Sequential(
            nn.Linear(inputs.size(-1), self.head_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.head_hidden_dim, self.num_classes),
        ).to(self.device)
        optimizer = torch.optim.Adam(head.parameters(), lr=self.head_lr)
        for _ in range(self.head_epochs):
            optimizer.zero_grad()
            F.cross_entropy(head(inputs)[k_shot_mask], labels[k_shot_mask]).backward()
            optimizer.step()
        with torch.no_grad():
            logits = head(inputs)
            probs = F.softmax(logits, dim=-1)
        return {"probs": probs, "predictions": logits.argmax(dim=-1), "confidences": probs.max(dim=-1).values}
