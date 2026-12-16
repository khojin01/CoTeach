"""CoTeach training: GNN teacher -> seed-node selection -> LLM teacher -> student distillation."""

from __future__ import annotations

import hashlib
import os
from typing import Dict

import torch

from gnn_student.dual_teacher_student import StudentGNN
from gnn_student.losses import ce_loss, kd_loss
from gnn_teacher.dual_teacher_gnn_teacher import GNNTeacher
from llm_teacher.dual_teacher_llm import DualTeacherLLM
from pipeline.dual_teacher_data import REPO_ROOT, select_seed_nodes, set_seed, torch_load

TEACHER_MODES = ("dual", "gnn_only", "llm_only")


def quantile_threshold(conf: torch.Tensor, base_mask: torch.Tensor, q: float) -> float:
    """gamma_g: the q-quantile of the finite GNN confidences on `base_mask` (inf if none)."""
    valid = base_mask.bool() & torch.isfinite(conf)
    if not valid.any():
        return float("inf")
    values = conf[valid].float()
    return float(torch.quantile(values, torch.tensor(q, device=values.device)).item())


class DualTeacherTrainer:
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        student_backbone: str = "gcn",
        teacher_mode: str = "dual",
        alpha: float = 0.6,
        gnn_confidence_quantile: float = 0.5,
        llm_confidence_threshold: float = 0.5,
        query_ratio: float = 0.1,
        query_num_clusters: int = 0,
        gnn_teacher_hidden_dim: int = 256,
        gnn_teacher_embedding_dim: int = 768,
        gnn_teacher_epochs: int = 300,
        gnn_teacher_lr: float = 1e-3,
        gnn_logit_hidden_dim: int = 256,
        gnn_logit_epochs: int = 200,
        gnn_logit_lr: float = 1e-3,
        student_hidden_dim: int = 256,
        student_epochs: int = 200,
        student_lr: float = 1e-3,
        weight_decay: float = 5e-4,
        distill_temperature: float = 1.0,
        llm_model: str = "gpt-3.5-turbo",
        llm_temperature: float = 0.0,
        llm_max_output_tokens: int = 400,
        device: str = "cpu",
    ):
        if teacher_mode not in TEACHER_MODES:
            raise ValueError(f"teacher_mode must be one of {TEACHER_MODES}")
        if not 0.0 <= gnn_confidence_quantile <= 1.0 or not 0.0 <= query_ratio <= 1.0:
            raise ValueError("gnn_confidence_quantile and query_ratio must be in [0, 1].")
        self.device = torch.device(device)
        self.num_classes = int(num_classes)
        self.teacher_mode = teacher_mode
        self.alpha = float(alpha)
        self.gnn_q = float(gnn_confidence_quantile)
        self.llm_threshold = float(llm_confidence_threshold)
        self.query_ratio = float(query_ratio)
        self.query_num_clusters = int(query_num_clusters)
        self.gnn_teacher_epochs = int(gnn_teacher_epochs)
        self.student_epochs = int(student_epochs)
        self.distill_temperature = float(distill_temperature)
        self.llm_kwargs = dict(model_name=llm_model, temperature=llm_temperature, max_output_tokens=llm_max_output_tokens)
        self.gnn_hparams = dict(
            hidden=gnn_teacher_hidden_dim, emb=gnn_teacher_embedding_dim, epochs=gnn_teacher_epochs,
            lr=gnn_teacher_lr, wd=weight_decay, head_hidden=gnn_logit_hidden_dim, head_epochs=gnn_logit_epochs,
            head_lr=gnn_logit_lr,
        )
        self.input_dim = int(input_dim)
        self.student_kwargs = dict(hidden_dim=student_hidden_dim, backbone=student_backbone)
        self.student_lr, self.weight_decay = float(student_lr), float(weight_decay)

    # ------------------------------------------------------------------ GNN teacher
    def _gnn_cache_path(self, data, dataset_name: str, seed: int) -> str:
        cache_dir = os.environ.get("DUAL_TEACHER_GNN_CACHE_DIR") or os.path.join(REPO_ROOT, "datasets", "gnn_teacher_cache")
        os.makedirs(cache_dir, exist_ok=True)
        masks = torch.stack([data.train_mask, data.k_shot_mask, data.val_mask, data.test_mask]).cpu().to(torch.uint8)
        key = hashlib.md5(masks.numpy().tobytes() + repr(sorted(self.gnn_hparams.items())).encode()).hexdigest()[:12]
        name = f"{dataset_name}_seed{seed}_k{int(data.k_shot_mask.sum())}_{key}.pt"
        return os.path.join(cache_dir, name)

    def _run_gnn_teacher(self, data, dataset_name: str, seed: int) -> Dict[str, torch.Tensor]:
        cache_path = self._gnn_cache_path(data, dataset_name, seed)
        if os.path.exists(cache_path):
            print(f"[GNN Teacher] Loaded cache: {cache_path}")
            return {k: v.to(self.device) for k, v in torch_load(cache_path).items()}
        h = self.gnn_hparams
        teacher = GNNTeacher(
            input_dim=self.input_dim, hidden_dim=h["hidden"], embedding_dim=h["emb"], num_classes=self.num_classes,
            lr=h["lr"], weight_decay=h["wd"], head_hidden_dim=h["head_hidden"], head_epochs=h["head_epochs"],
            head_lr=h["head_lr"], device=str(self.device),
        )
        embeddings = teacher.fit_ssl(data.x, data.edge_index, self.gnn_teacher_epochs)
        outputs = teacher.fit_head(embeddings, data.y, data.k_shot_mask)
        torch.save({k: v.detach().cpu() for k, v in outputs.items()}, cache_path)
        print(f"[GNN Teacher] Saved cache: {cache_path}")
        return outputs

    def _empty_outputs(self, num_nodes: int) -> Dict[str, torch.Tensor]:
        return {
            "probs": torch.full((num_nodes, self.num_classes), 1.0 / self.num_classes, device=self.device),
            "predictions": torch.zeros(num_nodes, dtype=torch.long, device=self.device),
            "confidences": torch.full((num_nodes,), float("-inf"), device=self.device),
            "valid_query_mask": torch.zeros(num_nodes, dtype=torch.bool, device=self.device),
            "valid_prob_mask": torch.zeros(num_nodes, dtype=torch.bool, device=self.device),
        }

    # ------------------------------------------------------------------ seed nodes for the LLM teacher
    def _select_queries(self, data, gnn_conf: torch.Tensor, seed: int) -> torch.Tensor:
        """Dual: cluster-based seed nodes from V_R (low GNN confidence). LLM-only: from the whole train split."""
        train_mask = data.train_mask.cpu().bool()
        if self.teacher_mode == "dual":
            candidates = train_mask & ~data.k_shot_mask.cpu().bool()
            gnn_conf = gnn_conf.detach().cpu()
            threshold = quantile_threshold(gnn_conf.to(self.device), candidates.to(self.device), self.gnn_q)
            candidates = candidates & (gnn_conf < threshold)
        else:
            candidates = train_mask
        candidate_idx = torch.where(candidates)[0]
        budget = int(candidate_idx.numel() * self.query_ratio)
        if self.query_ratio > 0.0 and budget == 0 and candidate_idx.numel() > 0:
            budget = 1
        query_idx = select_seed_nodes(data, candidate_idx, budget, seed, self.query_num_clusters)
        query_mask = torch.zeros(int(data.num_nodes), dtype=torch.bool)
        query_mask[query_idx] = True
        print(f"[Query] {int(query_mask.sum())} seed nodes selected from {candidate_idx.numel()} candidates")
        return query_mask

    # ------------------------------------------------------------------ teacher node sets
    def _teacher_masks(self, data, gnn, llm):
        train_mask = data.train_mask.to(self.device).bool()
        gnn_conf = gnn["confidences"].to(self.device).float()
        threshold = quantile_threshold(gnn_conf, train_mask, self.gnn_q)
        v_gnn = train_mask & torch.isfinite(gnn_conf) & (gnn_conf >= threshold)
        llm_conf = llm["confidences"].to(self.device).float()
        v_llm = (
            train_mask & data.query_mask.to(self.device).bool()
            & llm["valid_query_mask"].to(self.device).bool() & llm["valid_prob_mask"].to(self.device).bool()
            & (llm_conf >= self.llm_threshold)
        )
        if self.teacher_mode == "dual":
            v_llm = v_llm & ~v_gnn  # GNN-confident nodes are taught by the GNN teacher
        elif self.teacher_mode == "gnn_only":
            v_llm = torch.zeros_like(v_llm)
        else:
            v_gnn = torch.zeros_like(v_gnn)
        return v_gnn, v_llm

    # ------------------------------------------------------------------ main loop
    def run(self, data, dataset_name: str, seed: int) -> Dict[str, float]:
        num_nodes = int(data.num_nodes)
        if self.teacher_mode != "llm_only":
            gnn = self._run_gnn_teacher(data, dataset_name, seed)
        else:
            gnn = self._empty_outputs(num_nodes)

        if self.teacher_mode != "gnn_only":
            data.query_mask = self._select_queries(data, gnn["confidences"], seed)
            cache_dir = os.environ.get("LLM_CACHE_DIR") or os.path.join(REPO_ROOT, "datasets", "llm_cache")
            llm_teacher = DualTeacherLLM(dataset_name, data.label_names, cache_dir=cache_dir, **self.llm_kwargs)
            llm = llm_teacher.query(data, output_path=None, write_logs=False)
            llm = {k: llm[k] for k in ("predictions", "confidences", "probs", "valid_query_mask", "valid_prob_mask")}
        else:
            llm = self._empty_outputs(num_nodes)

        v_gnn, v_llm = self._teacher_masks(data, gnn, llm)
        graph = data.to(self.device)
        gnn_probs, gnn_pred = gnn["probs"].to(self.device), gnn["predictions"].to(self.device).long()
        llm_probs, llm_pred = llm["probs"].to(self.device), llm["predictions"].to(self.device).long().clamp_min(0)
        w_gnn = gnn["confidences"].to(self.device).float().clamp_min(0.0)
        w_llm = llm["confidences"].to(self.device).float().clamp_min(0.0)
        n_gnn, n_llm = v_gnn.float().sum(), v_llm.float().sum()
        s_gnn, s_llm = n_gnn / (n_gnn + n_llm).clamp_min(1.0), n_llm / (n_gnn + n_llm).clamp_min(1.0)
        T = self.distill_temperature

        # Re-seed so the student run does not depend on whether the GNN teacher came from the cache.
        set_seed(seed)
        self.student = StudentGNN(self.input_dim, num_classes=self.num_classes, **self.student_kwargs).to(self.device)
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=self.student_lr, weight_decay=self.weight_decay)
        for epoch in range(self.student_epochs):
            self.student.train()
            self.optimizer.zero_grad()
            logits = self.student(graph.x, graph.edge_index)
            # Eq. (5); each teacher term is also scaled by its share of supervised nodes.
            loss_gnn = kd_loss(logits, gnn_probs, v_gnn, w_gnn, T) + ce_loss(logits, gnn_pred, v_gnn, w_gnn)
            loss_llm = kd_loss(logits, llm_probs, v_llm, w_llm, T) + ce_loss(logits, llm_pred, v_llm, w_llm)
            if v_gnn.any() or v_llm.any():
                loss = self.alpha * s_gnn * loss_gnn + (1.0 - self.alpha) * s_llm * loss_llm
            else:
                loss = logits.sum() * 0.0
            loss.backward()
            self.optimizer.step()
            if (epoch + 1) % 25 == 0 or epoch == 0:
                print(
                    f"[Student] Epoch {epoch + 1}/{self.student_epochs} | Total={loss.item():.4f} | "
                    f"GNN={loss_gnn.item():.4f} | LLM={loss_llm.item():.4f}"
                )

        self.student.eval()
        with torch.no_grad():
            pred = self.student(graph.x, graph.edge_index).argmax(dim=-1)
        labels = graph.y

        def acc(pred_, mask):
            mask = mask.to(self.device).bool()
            return float((pred_[mask] == labels[mask]).float().mean().item()) if mask.any() else 0.0

        return {
            "val_acc": acc(pred, graph.val_mask),
            "test_acc": acc(pred, graph.test_mask),
            "num_queries": int(graph.query_mask.sum().item()),
            "gnn_kept": int(v_gnn.sum().item()),
            "llm_kept": int(v_llm.sum().item()),
            # Teacher pseudo-label accuracy on their node sets (diagnostics only; ground truth is not used in training).
            "gnn_kept_acc": acc(gnn_pred, v_gnn),
            "llm_kept_acc": acc(llm_pred, v_llm),
        }
