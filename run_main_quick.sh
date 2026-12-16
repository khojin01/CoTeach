#!/usr/bin/env bash
# Usage: ./run_main_quick.sh [dataset] [backbone] [k_shot] [query_ratio] [alpha] [gnn_quantile] [llm_threshold] [seed]
set -euo pipefail

DATASET="${1:-cora}"   # cora | citeseer | pubmed | wikics
BACKBONE="${2:-gcn}"   # gcn | gat | graphsage
K_SHOT="${3:-3}"       # 1 | 3 | 5 | 7 | 10
QR="${4:-0.1}"         # query ratio over V_R
ALPHA="${5:-0.6}"      # alpha
GNN_Q="${6:-0.5}"      # gamma_g (quantile of GNN confidence)
LLM_THR="${7:-0.5}"    # gamma_l
SEED="${8:-43}"

export LLM_CACHE_STRICT_PROMPT_KEY="${LLM_CACHE_STRICT_PROMPT_KEY:-0}"

python src/main_dual_teacher_ssl.py \
  --dataset "$DATASET" \
  --student_backbone "$BACKBONE" \
  --k_shot "$K_SHOT" \
  --query_ratio "$QR" \
  --alpha "$ALPHA" \
  --gnn_confidence_quantile "$GNN_Q" \
  --llm_confidence_threshold "$LLM_THR" \
  --seed "$SEED" \
  --llm_model "${LLM_MODEL:-gpt-4o-mini}"
