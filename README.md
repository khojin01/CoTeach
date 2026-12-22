# CoTeach: Confidence-Aware Dual-Teacher Learning

This repository contains the implementation of **CoTeach**, a confidence-aware dual-teacher framework for few-shot node classification on text-attributed graphs.

CoTeach asks a simple question: **who should teach each node?** For nodes where graph structure is reliable, a GNN teacher provides supervision. For nodes where graph structure is uncertain, an LLM teacher provides semantic supervision from node text.

<img width="1302" height="425" alt="image" src="./Framework.png" />

## Method Overview

CoTeach has three main components:

1. **GNN Teacher**
   - Learns structure-aware node representations with **Deep Graph Infomax (DGI)** (2-layer GCN encoder).
   - Trains a two-layer MLP classifier on top of the frozen embeddings using the k-shot nodes.
   - Produces a pseudo-label, class probability distribution, and confidence score (top-1 probability) for each node.
   - Nodes whose confidence is at least `gamma_g` form `V_GNN`; the remaining train nodes form `V_R`.

2. **LLM Teacher**
   - Queries only seed nodes of `V_R`: the candidates are clustered with k-means on the SBERT node features and the nodes closest to the cluster centroids are selected first (budget = `query_ratio * |V_R|`).
   - Receives node text and candidate label names, and predicts a class probability distribution in JSON format.
   - Keeps only predictions whose confidence exceeds the LLM confidence threshold `gamma_l` (`V_LLM`).

3. **Student GNN**
   - Supports `GCN`, `GAT`, and `GraphSAGE` backbones on SBERT (`all-mpnet-base-v2`) node features.
   - Learns from both teachers using hard pseudo-label supervision and soft probability distillation.

## Objective

```text
L = alpha * (CE_GNN + KD_GNN) + (1 - alpha) * (CE_LLM + KD_LLM)
```

Implementation details that are not spelled out in the paper:

- `gamma_g` is given as a **quantile** (`--gnn_confidence_quantile`) of the GNN confidences on the train split
  (for the query pool, on the train split without the k-shot nodes).
- A node in both `V_GNN` and `V_LLM` is taught by the GNN teacher only.
- Each per-node loss is weighted by the teacher's confidence (normalized to mean 1), and each teacher term is
  additionally scaled by its share of supervised nodes, `|V_T| / (|V_GNN| + |V_LLM|)`.
- The LLM teacher is queried only on train-split nodes; validation/test nodes are never sent to the LLM.

## Repository Structure

```text
src/
  main_dual_teacher_ssl.py         # CLI entrypoint
  pipeline/
    dual_teacher_data.py           # dataset loading, SBERT features, split, seed-node selection
    dual_teacher_trainer.py        # GNN teacher -> seed nodes -> LLM teacher -> student
  gnn_teacher/
    dual_teacher_gnn_teacher.py    # DGI encoder + MLP head
  llm_teacher/
    dual_teacher_llm.py            # LLM querying, parsing, and response cache
  gnn_student/
    dual_teacher_student.py        # student GNN (GCN / GAT / GraphSAGE)
    losses.py                      # CE and KL distillation losses
  llm_prompts.py                   # prompt template and label names
  llm_api_config.py                # OpenAI client and API key lookup

run_main_quick.sh                  # quick CoTeach run
```

## Datasets

Download the datasets from
https://drive.google.com/drive/folders/1aWCshxG__Sj8hUBL1zcVeYDh0Gs--CpH?usp=drive_link
and put them under `datasets/`:

```text
datasets/cora.pt
datasets/citeseer.pt
datasets/pubmed.pt
datasets/wikics.pt
```

The following caches are created under `datasets/` at run time:

| Directory | Contents | Override |
|---|---|---|
| `text_embed_cache/` | SBERT node features | – |
| `gnn_teacher_cache/` | GNN-teacher outputs per (dataset, seed, split, teacher hyperparameters) | `DUAL_TEACHER_GNN_CACHE_DIR` |
| `llm_cache/` | one JSON response per (dataset, LLM, node) | `LLM_CACHE_DIR` |

Cached LLM responses are reused, so a node is sent to the API only once per LLM.
With `LLM_CACHE_STRICT_PROMPT_KEY=1` (the code default) a cached response is reused only if its prompt is identical;
`run_main_quick.sh` sets it to `0`.

## Environment

The dependency versions in `requirements.txt` match the local Python 3.13.9
environment. Create a new environment from the repository root.

```bash
conda create -n coteach python=3.13 pip -y
conda activate coteach
```

Choose one PyTorch build for your machine. The local GPU setup uses CUDA 12.8.

```bash
# NVIDIA GPU with a CUDA 12.8-compatible driver
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# CPU only (use this command instead of the GPU command)
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies, including PyTorch Geometric, and check for conflicts.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

For OpenAI-based LLM teacher calls, set an API key:

```bash
export OPENAI_API_KEY="your-api-key"
```

The code also checks `OPENAI_KEY` and `config.yaml`.

## Quick Run

Run from the repository root:

```bash
# dataset backbone k_shot query_ratio alpha gamma_g(quantile) gamma_l seed
./run_main_quick.sh cora gcn 3 0.1 0.6 0.5 0.5 43
```

Ablations (paper EQ2) use `--teacher_mode gnn_only` or `--teacher_mode llm_only`
(LLM-only queries seed nodes from the whole train split).
Pass `--output_dir <dir>` to save the arguments and metrics as `<dir>/metrics.json`.
See `python src/main_dual_teacher_ssl.py --help` for all options.
