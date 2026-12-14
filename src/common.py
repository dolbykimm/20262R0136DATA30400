import csv
import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data" / "raw" / "project_release"))
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT / "outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
TOP_K = 10


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_all():
    return load_json("catalog.json"), load_json("train_gold.json"), load_json("test_queries.json")


def item_text(it, max_desc=2000):
    parts = [it.get("title") or "", it.get("store") or "", it.get("features") or "", (it.get("description") or "")[:max_desc]]
    return " . ".join(p for p in parts if p)


def query_text(q, max_per_review=None):
    texts = [r["text"] for r in q["reviews"]]
    if max_per_review:
        texts = [t[:max_per_review] for t in texts]
    return " ".join(texts)


def split_train(train, n_val=2000, seed=SEED):
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    val_idx = set(idx[:n_val])
    tr = [q for i, q in enumerate(train) if i not in val_idx]
    va = [q for i, q in enumerate(train) if i in val_idx]
    return tr, va


def recall_at_k(ranked_ids, gold_ids, k=TOP_K):
    return float(np.mean([g in r[:k] for r, g in zip(ranked_ids, gold_ids)]))


def write_submission(path, query_ids, ranked_ids, catalog_ids):
    cat = set(catalog_ids)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)])
        for qid, r in zip(query_ids, ranked_ids):
            r = list(dict.fromkeys(r))[:TOP_K]
            assert len(r) == TOP_K and all(x in cat for x in r), qid
            w.writerow([qid] + r)
