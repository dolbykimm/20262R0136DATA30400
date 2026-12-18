import pickle
import random
import re
from collections import defaultdict

import numpy as np

from common import OUT_DIR, SEED, load_all, split_train

catalog, train, _ = load_all()
tr, _ = split_train(train, n_val=min(2000, len(train) // 5))
ids = [it["item_id"] for it in catalog]
id2idx = {c: i for i, c in enumerate(ids)}
norm = lambda s: re.sub(r"\W+", " ", (s or "").lower()).strip()
title = [norm(it.get("title")) for it in catalog]
by_store = defaultdict(list)
for i, it in enumerate(catalog):
    if it.get("store"):
        by_store[it["store"]].append(i)

with open(OUT_DIR / "mbl_v3_train_cands.pkl", "rb") as f:
    mb = pickle.load(f)
row = {q: i for i, q in enumerate(mb["query_ids"])}
rng = random.Random(SEED)
qids, cands, n_store, n_dup = [], [], 0, 0
for q in tr:
    g = id2idx[q["item_id"]]
    ok = lambda c: c != g and not (title[g] and title[c] == title[g])
    mined = [int(c) for c in mb["cand"][row[q["query_id"]]] if c < len(ids)]
    neg = [c for c in mined if c != g][:30]
    keep = [c for c in neg if ok(c)]
    n_dup += len(neg) - len(keep)
    st = [c for c in by_store.get(catalog[g].get("store"), []) if ok(c) and c not in keep]
    st = rng.sample(st, k=min(10, len(st)))
    n_store += len(st)
    qids.append(q["query_id"])
    cands.append(keep + st)
D = max(len(c) for c in cands)
arr = np.full((len(cands), D), len(ids), np.int64)
for i, c in enumerate(cands):
    arr[i, :len(c)] = c
with open(OUT_DIR / "hnr27neg_train_cands.pkl", "wb") as f:
    pickle.dump({"query_ids": qids, "cand": arr, "score": np.zeros(arr.shape, np.float32)}, f)
print(f"tr queries {len(qids)}  mean negs {np.mean([len(c) for c in cands]):.1f}  same-store {n_store / len(qids):.2f}/q  "
      f"title-dup dropped {n_dup / len(qids):.3f}/q", flush=True)
