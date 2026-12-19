import argparse, os, pickle, json
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import OUT_DIR, load_all, split_train
ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--seen", nargs="+", required=True)
ap.add_argument("--width", type=int, required=True); ap.add_argument("--p", type=float, default=0.466); ap.add_argument("--save", action="store_true")
a = ap.parse_args()
catalog, train, test = load_all(); tr, va = split_train(train)
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}; del catalog
seen_val = np.zeros(len(cat_ids), bool); seen_val[[id2idx[q["item_id"]] for q in tr]] = True
seen_test = np.zeros(len(cat_ids), bool); seen_test[[id2idx[q["item_id"]] for q in train]] = True
DAY = 86400e3
rec_ts = {id2idx[q["item_id"]]: np.array([r["timestamp"] for r in q["reviews"]], float) / DAY for q in train}
qmap = {q["query_id"]: q for q in va + test}
ld = lambda run, split: pickle.load(open(OUT_DIR / f"{run}_{split}_full.pkl", "rb"))
def d_feat(run, seen):
    out = np.zeros(len(run["cand"]))
    for i, (c, s) in enumerate(zip(run["cand"], run["score"])):
        s = np.asarray(s, float); s = (s - s.mean()) / (s.std() + 1e-9); m = seen[np.asarray(c)]
        out[i] = (s[m].max() if m.any() else s.min() - 1) - (s[~m].max() if (~m).any() else s.min() - 1)
    return out
def t_feat(run, seen, k=3):
    F = np.zeros((len(run["cand"]), 3 * k))
    for i, (qid, c) in enumerate(zip(run["query_ids"], run["cand"])):
        a_ = np.array([r["timestamp"] for r in qmap[qid]["reviews"]], float) / DAY
        sc = [int(x) for x in c if seen[x]][:k]; row = []
        for j in range(k):
            if j < len(sc):
                b = rec_ts[sc[j]]
                row += [np.log1p(np.abs(a_[:, None] - b[None, :]).min()), np.log1p(abs(np.median(a_) - np.median(b))), np.mean((a_ >= b.min()) & (a_ <= b.max()))]
            else:
                row += [9.0, 9.0, 0.0]
        F[i] = row
    return F
runs = {r: (ld(r, "val"), ld(r, "test")) for r in ("mbl_v3", "stack_full5")}
qv, qt = runs["mbl_v3"][0]["query_ids"], runs["mbl_v3"][1]["query_ids"]
for r, (x, y) in runs.items():
    assert x["query_ids"] == qv and y["query_ids"] == qt
Dv = np.stack([d_feat(runs[r][0], seen_val) for r in runs], 1); Dt = np.stack([d_feat(runs[r][1], seen_test) for r in runs], 1)
Tv, Tt = t_feat(runs["mbl_v3"][0], seen_val), t_feat(runs["mbl_v3"][1], seen_test)
rng = np.random.default_rng(2028)
def f3(e):
    o = np.argsort(-e); return [e[o[0]], e[o[0]] - e[o[1]], float(o[0])]
def sce(path_tpl, split, qids, seen):
    d = pickle.load(open(OUT_DIR / path_tpl.format(split=split), "rb")); row = {q: i for i, q in enumerate(d["query_ids"])}
    X, P, nval = np.zeros((len(qids), 3)), np.zeros((len(qids), 3)), []
    for i, q in enumerate(qids):
        c = np.asarray(d["cand"][row[q]]); e = np.asarray(d["ce"][row[q]], float)
        v = (c >= 0) & (e > -1e3); c, e = c[v][:a.width], e[v][:a.width]
        assert seen[c].all(), "seen-CE list holds a non-seen column"
        nval.append(len(e)); X[i] = f3(e)
        rest = np.delete(np.arange(len(e)), np.argmax(e)); sub = rng.choice(rest, max(2, len(e) // 2), replace=False); rng.shuffle(sub)
        P[i] = f3(e[sub])
    return X, P, np.array(nval)
XV, XT, PV, PT = [], [], [], []
for s in a.seen:
    tag, tpl = s.split("=")
    xv, pv, nv = sce(tpl, "val", qv, seen_val); xt, pt, nt = sce(tpl, "test", qt, seen_test)
    print(f"{tag}: width val mean {nv.mean():.2f} min {nv.min()} | test mean {nt.mean():.2f} min {nt.min()}; "
          f"max-CE median val {np.median(xv[:, 0]):.3f} test {np.median(xt[:, 0]):.3f}; rank-of-max mean val {xv[:, 2].mean():.2f} test {xt[:, 2].mean():.2f}", flush=True)
    XV.append(xv); XT.append(xt); PV.append(pv); PT.append(pt)
XV, XT, PV, PT = map(np.hstack, (XV, XT, PV, PT))
Nv, Nt = len(qv), len(qt); y = np.r_[np.zeros(Nv), np.ones(Nt)]
def oof(Xv, Xt):
    X = np.vstack([Xv, Xt]); c = np.zeros(len(y))
    for seed in range(3):
        for trn, tst in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=1.0, random_state=seed)
            m.fit(X[trn], y[trn]); c[tst] += m.predict_proba(X[tst])[:, 1] / 3
    return c
C = {"B": oof(np.hstack([Dv, Tv]), np.hstack([Dt, Tt])), "B+X": oof(np.hstack([Dv, Tv, XV]), np.hstack([Dt, Tt, XT])),
     "B+P": oof(np.hstack([Dv, Tv, PV]), np.hstack([Dt, Tt, PT])), "X only": oof(XV, XT)}
A = {k: roc_auc_score(y, v) for k, v in C.items()}
for k, v in A.items():
    print(f"[{a.stage}] {k:7s} val-vs-test AUC {v:.4f}  implied S-vs-U AUC {(v - 0.5 * (1 - a.p)) / a.p:.4f}", flush=True)
br = np.random.default_rng(0); iv, it = np.arange(Nv), np.arange(Nv, Nv + Nt); d1, d2 = [], []
for _ in range(1000):
    b = np.r_[br.choice(iv, Nv), br.choice(it, Nt)]; yb = y[b]
    ab = {k: roc_auc_score(yb, C[k][b]) for k in ("B", "B+X", "B+P")}; d1.append(ab["B+X"] - ab["B"]); d2.append(ab["B+X"] - ab["B+P"])
g1, g2 = A["B+X"] - A["B"], A["B+X"] - A["B+P"]
ok = g1 >= 0.015 and g2 >= 0.012
print(f"[{a.stage}] rule dAUC(B+X - B) {g1:+.4f} (>= +0.015; boot SE {np.std(d1):.4f})  dAUC(B+X - B+P) {g2:+.4f} (>= +0.012; boot SE {np.std(d2):.4f}) "
      f"placebo gain {A['B+P'] - A['B']:+.4f}, AUC {'PASS' if ok else 'FAIL'}", flush=True)
if a.save:
    ct = np.clip(C["B+X"][Nv:], 1e-4, 1 - 1e-4); post = np.clip(1 - (1 - a.p) * (Nt / Nv) * (1 - ct) / ct, 0, 1)
    np.save(OUT_DIR / f"mixtS2_{a.stage}_post.npy", post); print(f"saved post mean {post.mean():.3f}")
json.dump({k: float(v) for k, v in A.items()} | {"pass": bool(ok)}, open(OUT_DIR / f"auc_{a.stage}.json", "w"), indent=1)
