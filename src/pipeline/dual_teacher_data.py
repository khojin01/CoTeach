"""Dataset loading, SBERT node features, train/val/test + k-shot split, and seed-node selection."""

from __future__ import annotations

import os
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from llm_prompts import get_dataset_metadata

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASETS = ("cora", "citeseer", "pubmed", "wikics")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location="cpu")


# ----------------------------------------------------------------------------- node text
def split_title_abstract(raw_text: str) -> Tuple[str, str]:
    """Split a raw TAG text into (title, abstract)."""
    text = (raw_text or "").strip()
    if not text:
        return "Untitled", "No abstract available."
    for separator in (" : ", ":\n", ": "):
        if separator in text:
            title, abstract = text.split(separator, 1)
            return title.strip() or "Untitled", abstract.strip() or "No abstract available."
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        return lines[0], " ".join(lines[1:])
    return text[:160], text


def _label_names(data, dataset_name: str) -> List[str]:
    for attr in ("label_names", "label_name", "category_names"):
        values = getattr(data, attr, None)
        if isinstance(values, (list, tuple)) and len(values) > 0:
            return [str(v) for v in values]
    return [str(v) for v in get_dataset_metadata(dataset_name)["label_names"]]


def _sbert_features(texts: List[str], dataset_name: str, model_name: str, device: str) -> torch.Tensor:
    """SBERT embeddings of the node texts, cached under datasets/text_embed_cache/."""
    cache_dir = os.path.join(REPO_ROOT, "datasets", "text_embed_cache", dataset_name)
    cache_path = os.path.join(cache_dir, f"text_embed_{model_name}_dimdefault.pt")
    if os.path.exists(cache_path):
        cached = torch_load(cache_path)
        if isinstance(cached, dict) and int(cached.get("num_nodes", -1)) == len(texts):
            print(f"[TextEmbed] Loaded cache: {cache_path}")
            return cached["embeddings"].float().clone()

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device if torch.cuda.is_available() else "cpu")
    texts = [t if isinstance(t, str) and t.strip() else "No reasoning provided" for t in texts]
    x = model.encode(texts, convert_to_tensor=True, batch_size=32, show_progress_bar=len(texts) > 100)
    x = x.detach().float().cpu().clone()
    os.makedirs(cache_dir, exist_ok=True)
    torch.save({"embeddings": x, "num_nodes": len(texts), "model_name": model_name}, cache_path)
    print(f"[TextEmbed] Saved cache: {cache_path}")
    return x


def load_dataset(dataset_name: str, device: str, text_embedding_model: str = "all-mpnet-base-v2"):
    """Load `datasets/<name>.pt` and use SBERT embeddings of the node texts as node features."""
    name = dataset_name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Supported: {list(DATASETS)}")
    data = torch_load(os.path.join(REPO_ROOT, "datasets", f"{name}.pt"))

    parts = [split_title_abstract(str(t)) for t in list(getattr(data, "raw_texts", []))]
    data.title_texts = [title for title, _ in parts]
    data.abstract_texts = [abstract for _, abstract in parts]
    data.raw_texts = [f"Title: {title}\nAbstract: {abstract}" for title, abstract in parts]
    data.label_names = _label_names(data, name)
    data.x = _sbert_features(data.raw_texts, name, text_embedding_model, device)
    return data, name


# ----------------------------------------------------------------------------- split
def apply_split(data, k_shot: int, seed: int, train_ratio: float = 0.6, val_ratio: float = 0.2):
    """Random train/val/test split, then k labeled nodes per class sampled from the train split.

    Sets `train_mask` (the whole train split), `val_mask`, `test_mask`, `k_shot_mask`, and an empty
    `query_mask` (filled by the trainer).
    """
    num_nodes = int(data.num_nodes)
    num_train, num_val = int(num_nodes * train_ratio), int(num_nodes * val_ratio)
    num_test = num_nodes - num_train - num_val
    if min(num_train, num_val, num_test) <= 0:
        raise ValueError("Invalid train/val/test ratios.")

    perm = torch.randperm(num_nodes, generator=torch.Generator().manual_seed(seed + 17))
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask[perm[:num_val]] = True
    test_mask[perm[num_val:num_val + num_test]] = True
    train_mask = ~(val_mask | test_mask)

    k_shot_mask = torch.zeros(num_nodes, dtype=torch.bool)
    rng = torch.Generator().manual_seed(seed + 13)
    train_idx = torch.where(train_mask)[0]
    train_labels = data.y.cpu()[train_idx]
    for cls in torch.unique(train_labels).tolist():
        cls_idx = train_idx[train_labels == int(cls)]
        order = torch.randperm(int(cls_idx.numel()), generator=rng)
        k_shot_mask[cls_idx[order[: min(int(k_shot), int(cls_idx.numel()))]]] = True

    data.train_mask, data.val_mask, data.test_mask, data.k_shot_mask = train_mask, val_mask, test_mask, k_shot_mask
    data.query_mask = torch.zeros(num_nodes, dtype=torch.bool)
    return data


# ----------------------------------------------------------------------------- seed nodes
def select_seed_nodes(data, candidates: torch.Tensor, budget: int, seed: int, num_clusters: int = 0) -> torch.Tensor:
    """Cluster the candidates' node features with k-means and pick seed nodes for the LLM teacher.

    The node closest to each cluster centroid is taken first; the rest of the budget is split over
    clusters in proportion to cluster size and filled with random members of each cluster.
    """
    if budget <= 0 or candidates.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    if int(candidates.numel()) <= budget:
        return candidates.clone()

    features = F.normalize(data.x.detach().cpu().float(), p=2, dim=-1)[candidates]
    if num_clusters is None or int(num_clusters) <= 0:
        num_clusters = len(torch.unique(data.y.cpu()))  # number of classes
    num_clusters = max(1, min(int(num_clusters), int(candidates.numel())))

    kmeans = KMeans(n_clusters=num_clusters, init="k-means++", random_state=seed, n_init=10)
    assignments = torch.tensor(kmeans.fit_predict(features.numpy()), dtype=torch.long)
    centers = torch.tensor(kmeans.cluster_centers_, dtype=features.dtype)

    members, sizes, centroid_nodes = [], [], []
    for c in range(num_clusters):
        local = torch.where(assignments == c)[0]
        members.append(local)
        sizes.append(int(local.numel()))
        dist = torch.norm(features[local] - centers[c].unsqueeze(0), dim=1)
        centroid_nodes.append(local[torch.argsort(dist)[0]])

    selected = set(int(i.item()) for i in centroid_nodes if i.numel() != 0)
    if len(selected) >= budget:
        return candidates[torch.tensor(list(selected)[:budget], dtype=torch.long)]

    # Size-proportional quotas for the remaining budget, adjusted to sum exactly to it.
    remaining = budget - len(selected)
    total_size = max(1, sum(sizes))
    quotas = [int(round(remaining * (size / total_size))) for size in sizes]
    quota_sum = sum(quotas)
    if quota_sum < remaining:
        order = sorted(range(num_clusters), key=lambda i: sizes[i], reverse=True)
        ptr = 0
        while quota_sum < remaining:
            quotas[order[ptr % len(order)]] += 1
            quota_sum += 1
            ptr += 1
    elif quota_sum > remaining:
        order = sorted(range(num_clusters), key=lambda i: quotas[i], reverse=True)
        ptr = 0
        while quota_sum > remaining:
            idx = order[ptr % len(order)]
            if quotas[idx] > 0:
                quotas[idx] -= 1
                quota_sum -= 1
            ptr += 1

    extra = []
    for c in range(num_clusters):
        local = members[c]
        if local.numel() == 0:
            continue
        order = torch.randperm(local.numel(), generator=torch.Generator().manual_seed(seed + 101 + c)).tolist()
        ranked = [int(local[o].item()) for o in order if int(local[o].item()) not in selected]
        chosen = ranked[: min(quotas[c], len(ranked))]
        selected.update(chosen)
        extra.extend(chosen)

    if len(selected) < budget:  # fill from the nodes closest to the global mean
        dist = torch.norm(features - features.mean(dim=0, keepdim=True), dim=1)
        for idx in torch.argsort(1.0 / (1.0 + dist), descending=True).tolist():
            selected.add(int(idx))
            if len(selected) >= budget:
                break

    final, seen = [], set()
    for idx in [int(i.item()) for i in centroid_nodes if i.numel() != 0] + extra:
        if idx not in seen:
            final.append(idx)
            seen.add(idx)
    for idx in sorted(selected):
        if len(final) >= budget:
            break
        if idx not in seen:
            final.append(idx)
            seen.add(idx)
    return candidates[torch.tensor(final[:budget], dtype=torch.long)]
