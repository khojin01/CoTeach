"""CoTeach: confidence-aware dual-teacher learning for few-shot node classification on TAGs."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.dual_teacher_data import apply_split, load_dataset, set_seed  # noqa: E402
from pipeline.dual_teacher_trainer import TEACHER_MODES, DualTeacherTrainer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="CoTeach")
    p.add_argument("--dataset", default="cora", choices=["cora", "citeseer", "pubmed", "wikics"])
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--k_shot", type=int, default=3, help="labeled nodes per class (k >= 1)")
    p.add_argument("--train_ratio", type=float, default=0.6)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--teacher_mode", default="dual", choices=list(TEACHER_MODES))
    p.add_argument("--student_backbone", default="gcn", choices=["gcn", "gat", "graphsage"])

    # Routing / supervision (paper notation in brackets)
    p.add_argument("--alpha", type=float, default=0.6, help="[alpha] weight of the GNN-teacher loss")
    p.add_argument("--gnn_confidence_quantile", type=float, default=0.5,
                   help="[gamma_g] quantile of GNN confidence on the train split used as the threshold")
    p.add_argument("--llm_confidence_threshold", type=float, default=0.5, help="[gamma_l]")
    p.add_argument("--query_ratio", type=float, default=0.1, help="ratio of V_R queried to the LLM (seed nodes)")
    p.add_argument("--query_num_clusters", type=int, default=0, help="k-means clusters for seed nodes (0 = #classes)")

    # GNN teacher: DGI encoder + MLP head
    p.add_argument("--gnn_teacher_hidden_dim", type=int, default=256)
    p.add_argument("--gnn_teacher_embedding_dim", type=int, default=768)
    p.add_argument("--gnn_teacher_epochs", type=int, default=300)
    p.add_argument("--gnn_teacher_lr", type=float, default=1e-3)
    p.add_argument("--gnn_logit_hidden_dim", type=int, default=256)
    p.add_argument("--gnn_logit_epochs", type=int, default=200)
    p.add_argument("--gnn_logit_lr", type=float, default=1e-3)

    # Student
    p.add_argument("--student_hidden_dim", type=int, default=256)
    p.add_argument("--student_epochs", type=int, default=200)
    p.add_argument("--student_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--distill_temperature", type=float, default=1.0)

    # LLM teacher and text encoder
    p.add_argument("--llm_model", default="gpt-3.5-turbo")
    p.add_argument("--llm_temperature", type=float, default=0.0)
    p.add_argument("--llm_max_output_tokens", type=int, default=400)
    p.add_argument("--text_embedding_model", default="all-mpnet-base-v2")

    p.add_argument("--output_dir", default="", help="if set, metrics are written to <output_dir>/metrics.json")
    return p.parse_args()


def main():
    args = parse_args()
    if args.k_shot < 1:
        raise ValueError("CoTeach is few-shot: --k_shot must be >= 1 (the GNN teacher head is trained on k-shot nodes).")
    set_seed(args.seed)

    data, dataset_name = load_dataset(args.dataset, args.device, args.text_embedding_model)
    data = apply_split(data, k_shot=args.k_shot, seed=args.seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    print(
        f"[CoTeach] {dataset_name} | mode={args.teacher_mode} | student={args.student_backbone} | k={args.k_shot} | "
        f"seed={args.seed} | train={int(data.train_mask.sum())} (k-shot={int(data.k_shot_mask.sum())}) "
        f"val={int(data.val_mask.sum())} test={int(data.test_mask.sum())}"
    )

    trainer = DualTeacherTrainer(
        input_dim=int(data.x.size(-1)),
        num_classes=len(data.label_names),
        student_backbone=args.student_backbone,
        teacher_mode=args.teacher_mode,
        alpha=args.alpha,
        gnn_confidence_quantile=args.gnn_confidence_quantile,
        llm_confidence_threshold=args.llm_confidence_threshold,
        query_ratio=args.query_ratio,
        query_num_clusters=args.query_num_clusters,
        gnn_teacher_hidden_dim=args.gnn_teacher_hidden_dim,
        gnn_teacher_embedding_dim=args.gnn_teacher_embedding_dim,
        gnn_teacher_epochs=args.gnn_teacher_epochs,
        gnn_teacher_lr=args.gnn_teacher_lr,
        gnn_logit_hidden_dim=args.gnn_logit_hidden_dim,
        gnn_logit_epochs=args.gnn_logit_epochs,
        gnn_logit_lr=args.gnn_logit_lr,
        student_hidden_dim=args.student_hidden_dim,
        student_epochs=args.student_epochs,
        student_lr=args.student_lr,
        weight_decay=args.weight_decay,
        distill_temperature=args.distill_temperature,
        llm_model=args.llm_model,
        llm_temperature=args.llm_temperature,
        llm_max_output_tokens=args.llm_max_output_tokens,
        device=args.device,
    )
    metrics = trainer.run(data, dataset_name, seed=args.seed)
    print(
        f"[Teachers] queries={metrics['num_queries']} | V_GNN={metrics['gnn_kept']} (acc {metrics['gnn_kept_acc']:.4f}) "
        f"| V_LLM={metrics['llm_kept']} (acc {metrics['llm_kept_acc']:.4f})"
    )
    print(f"val acc: {metrics['val_acc']:.4f}  | test acc: {metrics['test_acc']:.4f}")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
            json.dump({"args": vars(args), "metrics": metrics}, handle, indent=2)


if __name__ == "__main__":
    main()
