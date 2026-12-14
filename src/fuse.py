import argparse
import pickle
from collections import defaultdict

import numpy as np

from common import OUT_DIR, load_all, recall_at_k, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--weights", nargs="+", type=float)
ap.add_argument("--pool", default="unseen")
ap.add_argument("--k", type=int, default=60)
ap.add_argument("--depth", type=int, default=100)
ap.add_argument("--out", default="fused")
args = ap.parse_args()
w = args.weights or [1.0] * len(args.runs)

catalog, train, _ = load_all()
cat_ids = np.array([it["item_id"] for it in catalog])
gold = {q["query_id"]: q["item_id"] for q in train}


def fuse(split):
    runs = [pickle.load(open(OUT_DIR / f"{r}_{split}_{args.pool}.pkl", "rb")) for r in args.runs]
    qids = runs[0]["query_ids"]
    for r in runs[1:]:
        assert r["query_ids"] == qids
    cand = []
    for qi in range(len(qids)):
        sc = defaultdict(float)
        for wi, r in zip(w, runs):
            for rank, c in enumerate(r["cand"][qi]):
                sc[int(c)] += wi / (args.k + rank + 1)
        top = sorted(sc, key=sc.get, reverse=True)[: args.depth]
        cand.append(top)
    return qids, np.array(cand)


qids, cand = fuse("val")
ranked = [list(cat_ids[c]) for c in cand]
print(args.runs, w, {f"R@{k}": round(recall_at_k(ranked, [gold[q] for q in qids], k), 4) for k in (1, 10, 50, 100)})
pickle.dump({"query_ids": qids, "cand": cand}, open(OUT_DIR / f"{args.out}_val_{args.pool}.pkl", "wb"))
qids, cand = fuse("test")
pickle.dump({"query_ids": qids, "cand": cand}, open(OUT_DIR / f"{args.out}_test_{args.pool}.pkl", "wb"))
write_submission(OUT_DIR / f"sub_{args.out}_{args.pool}.csv", qids, [list(cat_ids[c[:10]]) for c in cand], cat_ids)
