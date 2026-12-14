import argparse
import pickle

import bm25s
import numpy as np
import Stemmer

from common import OUT_DIR, SEED, item_text, load_all, query_text, recall_at_k, set_seed, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--k1", type=float, default=1.2)
ap.add_argument("--b", type=float, default=0.75)
ap.add_argument("--depth", type=int, default=200, help="candidates kept for later reranking")
args = ap.parse_args()

set_seed(SEED)
catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog])
id2idx = {c: i for i, c in enumerate(cat_ids)}
tr, va = split_train(train)

stemmer = Stemmer.Stemmer("english")
tok = lambda texts: bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
retriever = bm25s.BM25(k1=args.k1, b=args.b)
retriever.index(tok([item_text(it) for it in catalog]), show_progress=False)


def search(queries, mask=None, k=args.depth):
    qtok = tok([query_text(q) for q in queries])
    kk = k if mask is None else min(len(cat_ids), k + int((~mask).sum()))
    kk = min(kk, len(cat_ids))
    docs, scores = retriever.retrieve(qtok, k=kk, show_progress=False, n_threads=-1)
    if mask is not None:
        out_d, out_s = [], []
        for d, s in zip(docs, scores):
            keep = mask[d]
            out_d.append(d[keep][:k]); out_s.append(s[keep][:k])
        docs, scores = np.stack(out_d), np.stack(out_s)
    return docs, scores


gold = [q["item_id"] for q in va]
seen_tr = np.zeros(len(cat_ids), bool)
seen_tr[[id2idx[q["item_id"]] for q in tr]] = True
seen_all = np.zeros(len(cat_ids), bool)
seen_all[[id2idx[q["item_id"]] for q in train]] = True

results = {}
for pool, mask in (("full", None), ("unseen", ~seen_tr)):
    d, s = search(va, mask, k=args.depth)
    ranked = [list(cat_ids[row]) for row in d]
    results[pool] = {f"R@{k}": recall_at_k(ranked, gold, k) for k in (1, 10, 50, 100, 200)}
    print(f"[val {pool}] k1={args.k1} b={args.b}", {k: round(v, 4) for k, v in results[pool].items()})
    with open(OUT_DIR / f"bm25_val_{pool}.pkl", "wb") as f:
        pickle.dump({"query_ids": [q["query_id"] for q in va], "cand": d, "score": s}, f)

for pool, mask in (("full", None), ("unseen", ~seen_all)):
    d, s = search(test, mask, k=args.depth)
    with open(OUT_DIR / f"bm25_test_{pool}.pkl", "wb") as f:
        pickle.dump({"query_ids": [q["query_id"] for q in test], "cand": d, "score": s}, f)
    write_submission(OUT_DIR / f"sub_bm25_{pool}.csv", [q["query_id"] for q in test],
                     [list(cat_ids[row[:10]]) for row in d], cat_ids)
    print("wrote", OUT_DIR / f"sub_bm25_{pool}.csv")
