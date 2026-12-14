import argparse
import pickle

import bm25s
import numpy as np
import Stemmer

from common import OUT_DIR, load_all, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=300)
args = ap.parse_args()

catalog, train, test = load_all()
id2idx = {it["item_id"]: i for i, it in enumerate(catalog)}
tr, va = split_train(train)
stem = Stemmer.Stemmer("english")
tok = lambda texts: bm25s.tokenize(texts, stopwords="en", stemmer=stem, show_progress=False)
rec_items = np.array([id2idx[q["item_id"]] for q in train])
ret = bm25s.BM25()
ret.index(tok([" ".join(r["text"] for r in q["reviews"]) for q in train]), show_progress=False)
out = {}
for name, qs in (("val", va), ("tr", tr), ("test", test)):
    res, sc = ret.retrieve(tok([" ".join(r["text"] for r in q["reviews"]) for q in qs]), k=args.k, show_progress=False, n_threads=8)
    for q, rr, ss in zip(qs, res, sc):
        d = {int(rec_items[j]): float(s) for j, s in zip(rr, ss)}
        if name in ("val", "tr"):
            d.pop(id2idx[q["item_id"]], None)
        out[q["query_id"]] = d
    print(name, len(qs), "median top score", float(np.median(sc[:, 0])), flush=True)
pickle.dump(out, open(OUT_DIR / "qq_bm25.pkl", "wb"))
