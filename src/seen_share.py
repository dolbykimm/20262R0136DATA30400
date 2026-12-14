import argparse, json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import OUT_DIR, load_all, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--seen", nargs="+", default=["sceL"]); ap.add_argument("--unseen", nargs="+", default=["celL"])
ap.add_argument("--out", default=str(OUT_DIR / "safe" / "seen_share.json"))
a = ap.parse_args()
sig = lambda x: 1 / (1 + np.exp(-x))

catalog, train, test = load_all()
id2idx = {it["item_id"]: i for i, it in enumerate(catalog)}
tr, va = split_train(train); gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
qv = [q["query_id"] for q in va]; qt = [q["query_id"] for q in test]
del catalog, train, test, tr, va


def f(s):
    s = np.sort(np.asarray(s, float))[::-1][:19]; lse = np.log(np.exp(s - s[0]).sum()) + s[0]
    return [s[0], lse, s[0] - s[1], s[:5].mean(), np.log1p(np.exp(lse))]


def lists(tags, split, side):
    acc = {}
    for t in tags:
        d = pickle.load(open(OUT_DIR / f"{t}_{split}_{side}_ce.pkl", "rb"))
        for q, c, e in zip(d["query_ids"], d["cand"], d["ce"]):
            c = np.asarray(c); e = np.asarray(e, float); v = c >= 0; acc.setdefault(q, []).append(dict(zip(c[v].tolist(), e[v])))
    out = {}
    for q, L in acc.items():
        ks = [k for k in L[0] if all(k in d for d in L[1:])]
        out[q] = (np.array(ks), np.array([np.mean([d[k] for d in L]) for k in ks]))
    return out


rv = pickle.load(open(OUT_DIR / "stack_full5_val_full.pkl", "rb"))["query_ids"]
rt = pickle.load(open(OUT_DIR / "stack_full5_test_full.pkl", "rb"))["query_ids"]
assert sorted(rv) == sorted(qv) and sorted(rt) == sorted(qt)
qv, qt = list(rv), list(rt)
UVl, UTl = lists(a.unseen, "val", "unseen"), lists(a.unseen, "test", "unseen")
SVl, STl = lists(a.seen, "val", "seen"), lists(a.seen, "test", "seen")
UT = np.array([f(UTl[q][1]) for q in qt])
rows, y, grp = [], [], []
for q in qv:
    c, ce = UVl[q]; g = c == gold[q]
    rows.append(f(ce[~g])); y.append(1); grp.append(q)
    rows.append(f(ce[np.r_[np.where(g)[0], np.argsort(-np.where(g, -np.inf, ce))[:18]]] if g.any() else ce)); y.append(0); grp.append(q)
UX, y, grp = np.array(rows), np.array(y), np.array(grp)

mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
LUv = np.zeros(len(y))
for trn, tst in GroupKFold(5).split(UX, y, grp):
    LUv[tst] = mk().fit(UX[trn], y[trn]).decision_function(UX[tst])
gT = sig(mk().fit(UX, y).decision_function(UT)); gV = sig(LUv)
gS, gU = gV[y == 1].mean(), gV[y == 0].mean()
J1 = (gT.mean() - gU) / (gS - gU)

tail = lambda L, qs: np.array([np.sort(L[q][1])[::-1][2:19].mean() for q in qs])
zV, zT = tail(SVl, qv), tail(STl, qt); zrow = np.repeat(zV, 2)
Z = lambda z: np.column_stack([z, z ** 2])
g1 = LinearRegression().fit(Z(zrow[y == 1]), gV[y == 1]).predict(Z(zT))
g0 = LinearRegression().fit(Z(zrow[y == 0]), gV[y == 0]).predict(Z(zT))
J1c = (gT.mean() - g0.mean()) / (g1.mean() - g0.mean())
p_hat = round(float(J1c), 3)

items = np.unique(grp); ix = {q: np.where(grp == q)[0] for q in items}; rng = np.random.default_rng(2); bs = []
for _ in range(500):
    b = np.concatenate([ix[q] for q in items[rng.integers(0, len(items), len(items))]]); yb, gb, zb = y[b], gV[b], zrow[b]
    h1 = LinearRegression().fit(Z(zb[yb == 1]), gb[yb == 1]).predict(Z(zT)); h0 = LinearRegression().fit(Z(zb[yb == 0]), gb[yb == 0]).predict(Z(zT))
    bs.append((gT.mean() - h0.mean()) / (h1.mean() - h0.mean()))
print(f"seen {a.seen} unseen {a.unseen}: val {len(qv)} test {len(qt)}; S/U mean g {gS:.3f}/{gU:.3f}")
print(f"J1 {J1:.3f}; J1c {J1c:.4f} -> p_hat {p_hat}; val-query bootstrap of J1c (labelled side only) 95% [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
if not 0.2 <= p_hat <= 0.8:
    sys.exit(f"ABORT: p_hat {p_hat} outside [0.2, 0.8]")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({"p_hat": p_hat, "J1c": float(J1c), "J1": float(J1), "boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "seen": a.seen, "unseen": a.unseen}, open(a.out, "x"), indent=1)
print(f"wrote {a.out}")
