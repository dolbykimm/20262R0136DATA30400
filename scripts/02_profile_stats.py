import collections
import hashlib
import json
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "project_release"
load = lambda n: json.loads((RAW / n).read_text(encoding="utf-8"))
cat, tr, te = load("catalog.json"), load("train_gold.json"), load("test_queries.json")
tax = (RAW / "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()


def pct(a, qs=(50, 90, 99)):
    a = np.asarray(a)
    return f"mean={a.mean():.0f} " + " ".join(f"p{q}={np.percentile(a, q):.0f}" for q in qs) + f" max={a.max()}"


print("=== catalog")
for f in ("title", "store", "features", "description"):
    lens = [len(x.get(f) or "") for x in cat]
    print(f"  {f}: empty={sum(l == 0 for l in lens)} len {pct(lens)}")
ids = [x["item_id"] for x in cat]
print("  unique ids:", len(set(ids)), "| dup titles:", len(cat) - len({x["title"] for x in cat}))
print("  stores:", len({x["store"] for x in cat}))

print("=== train")
tr_items = [q["item_id"] for q in tr]
print("  unique items:", len(set(tr_items)), "of", len(tr), "| all in catalog:", set(tr_items) <= set(ids))
paths = collections.Counter(q["category_path"] for q in tr)
print("  distinct category paths:", len(paths), "| all in taxonomy:", set(paths) <= set(tax))
print("  top1 path share: %.3f, paths with <5 queries: %d" % (paths.most_common(1)[0][1] / len(tr), sum(v < 5 for v in paths.values())))
print("  depth distribution:", collections.Counter(p.count(">") + 1 for p in paths.elements()))

for name, data in (("train", tr), ("test", te)):
    texts = [r["text"] for q in data for r in q["reviews"]]
    print(f"=== {name} reviews: n={len(texts)} len {pct([len(t) for t in texts])}")
    print("  len==1000 (truncated?):", sum(len(t) == 1000 for t in texts), "| empty:", sum(not t.strip() for t in texts))
    print("  rating:", sorted(collections.Counter(r["rating"] for q in data for r in q["reviews"]).items()))
    ts = np.array([r["timestamp"] for q in data for r in q["reviews"]])
    print("  timestamp range:", ts.min(), ts.max())

h = lambda t: hashlib.md5(t.strip().lower().encode()).hexdigest()
trh = collections.Counter(h(r["text"]) for q in tr for r in q["reviews"])
teh = collections.Counter(h(r["text"]) for q in te for r in q["reviews"])
print("=== overlap")
print("  identical review texts shared train/test:", len(set(trh) & set(teh)))
print("  test queries with >=1 review identical to a train review:",
      sum(any(h(r["text"]) in trh for r in q["reviews"]) for q in te))
print("  test query ids overlap train:", len({q['query_id'] for q in te} & {q['query_id'] for q in tr}))
print("  catalog items never in train:", len(set(ids) - set(tr_items)))
