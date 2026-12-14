import argparse
import json
import pickle
from collections import Counter

import lightgbm as lgb
import numpy as np

from common import OUT_DIR, item_text, load_all, recall_at_k, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--cands", default="fused_v2")
ap.add_argument("--ce", nargs="+", default=["rerank_v1_on_v2"], help="CE tags; first one defines the candidate set")
ap.add_argument("--cat_test", default=None, help="optional different cat tag for the test split (e.g. a --full_train one)")
ap.add_argument("--cat", default=None, help="tag of cat_{tag}.npz from category_feat.py (optional category features)")
ap.add_argument("--runs", nargs="+", default=["bm25", "modernbert_v1", "modernbert_v2"])
ap.add_argument("--pool", default="unseen")
ap.add_argument("--depth", type=int, default=100)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="stack_v1")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--n_estimators", type=int, default=500)
ap.add_argument("--lr", type=float, default=0.03)
args = ap.parse_args()

catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog])
id2idx = {c: i for i, c in enumerate(cat_ids)}
gold = {q["query_id"]: q["item_id"] for q in train}

store_cnt = Counter((it.get("store") or "") for it in catalog)
store_pop = np.array([store_cnt[it.get("store") or ""] for it in catalog], np.float32)
doc_len = np.array([len(item_text(it)) for it in catalog], np.float32)


def lp(name):
    with open(OUT_DIR / name, "rb") as f:
        return pickle.load(f)


_CAT = {}


def catdata(split):
    tag = args.cat_test if (split == "test" and args.cat_test) else args.cat
    if tag not in _CAT:
        _CAT[tag] = c = {}
        z = np.load(OUT_DIR / f"cat_{tag}.npz", allow_pickle=False)
        assert list(z["item_ids"]) == list(cat_ids), "cat npz item order differs from catalog"
        c["item_leaf_p"], c["item_top_p"] = z["item_leaf_p"], z["item_top_p"]
        c["item_leaf_argmax"] = c["item_leaf_p"].argmax(1)
        c["item_leaf_max"] = c["item_leaf_p"].astype(np.float32).max(1)
        c["qrow"] = {}
        for sp in ("val", "test"):
            c[f"{sp}_query_leaf_p"], c[f"{sp}_query_top_p"] = z[f"{sp}_query_leaf_p"], z[f"{sp}_query_top_p"]
            c["qrow"][sp] = {str(q): i for i, q in enumerate(z[f"{sp}_query_ids"])}
    return _CAT[tag]


def build(split):
    ce = lp(f"{args.ce[0]}_{split}_{args.pool}_ce.pkl")
    qids = list(ce["query_ids"])
    cand = np.asarray(ce["cand"])[:, :args.depth]
    cev = np.asarray(ce["ce"], np.float32)[:, :args.depth]
    Q, N = cand.shape
    feats, names = [], []

    def add(n, a):
        names.append(n)
        feats.append(np.asarray(a, np.float32))

    add("ce", cev)
    add("ce_z", (cev - cev.mean(1, keepdims=True)) / (cev.std(1, keepdims=True) + 1e-6))
    add("ce_rank", np.argsort(np.argsort(-cev, 1, kind="stable"), 1))
    for tag in args.ce[1:]:
        ce2 = lp(f"{tag}_{split}_{args.pool}_ce.pkl")
        row2 = {q: i for i, q in enumerate(ce2["query_ids"])}
        c2, s2 = np.asarray(ce2["cand"]), np.asarray(ce2["ce"], np.float32)
        v2 = np.zeros((Q, N), np.float32)
        z2 = np.zeros((Q, N), np.float32)
        r2 = np.zeros((Q, N), np.float32)
        for qi, q in enumerate(qids):
            ri = row2[q]
            sc = s2[ri]
            z = (sc - sc.mean()) / (sc.std() + 1e-6)
            pos = {int(c): j for j, c in enumerate(c2[ri])}
            rk = np.empty(len(sc), np.float32)
            rk[np.argsort(-sc, kind="stable")] = np.arange(len(sc))
            miss_z = float(z.min()) - 1.0
            for j, c in enumerate(cand[qi]):
                p = pos.get(int(c))
                if p is None:
                    v2[qi, j], z2[qi, j], r2[qi, j] = miss_z * (sc.std() + 1e-6) + sc.mean(), miss_z, len(sc)
                else:
                    v2[qi, j], z2[qi, j], r2[qi, j] = sc[p], z[p], rk[p]
        add(f"ce_{tag}", v2)
        add(f"ce_z_{tag}", z2)
        add(f"ce_rank_{tag}", r2)
    fused = lp(f"{args.cands}_{split}_{args.pool}.pkl")
    frow = {q: i for i, q in enumerate(fused["query_ids"])}
    fr = np.full((Q, N), N + 1, np.float32)
    for qi, q in enumerate(qids):
        pos = {int(c): j for j, c in enumerate(np.asarray(fused["cand"])[frow[q]])}
        for j, c in enumerate(cand[qi]):
            fr[qi, j] = pos.get(int(c), N) + 1
    add("fused_rank", fr)
    nret = np.zeros((Q, N), np.float32)
    for r in args.runs:
        run = lp(f"{r}_{split}_{args.pool}.pkl")
        row = {q: i for i, q in enumerate(run["query_ids"])}
        rc, rs = np.asarray(run["cand"]), np.asarray(run["score"], np.float32)
        D = rc.shape[1]
        rank = np.full((Q, N), D + 1, np.float32)
        score = np.zeros((Q, N), np.float32)
        gap = np.zeros((Q, N), np.float32)
        for qi, q in enumerate(qids):
            ri = row[q]
            pos = {int(c): j for j, c in enumerate(rc[ri])}
            sc = rs[ri]
            lo, hi = float(sc.min()), float(sc.max())
            miss = lo - (1e-3 + 0.01 * (hi - lo))
            for j, c in enumerate(cand[qi]):
                p = pos.get(int(c))
                if p is None:
                    rank[qi, j] = D + 1
                    score[qi, j] = miss
                else:
                    rank[qi, j] = p + 1
                    score[qi, j] = sc[p]
                    nret[qi, j] += 1
            gap[qi] = score[qi] - hi
        add(f"{r}_rank", rank)
        add(f"{r}_score", score)
        add(f"{r}_gap", gap)
    add("doc_len", doc_len[cand])
    add("store_pop", store_pop[cand])
    add("n_runs", nret)
    if args.cat:
        cz = catdata(split)
        qrow = cz["qrow"][split]
        qi_idx = np.array([qrow[q] for q in qids])
        ql, qt = cz[f"{split}_query_leaf_p"][qi_idx].astype(np.float32), cz[f"{split}_query_top_p"][qi_idx].astype(np.float32)
        il, it_ = cz["item_leaf_p"], cz["item_top_p"]
        leaf_dot = np.zeros((Q, N), np.float32)
        top_dot = np.zeros((Q, N), np.float32)
        at_q = np.zeros((Q, N), np.float32)
        for qi in range(Q):
            ilc = il[cand[qi]].astype(np.float32)
            leaf_dot[qi] = ilc @ ql[qi]
            top_dot[qi] = it_[cand[qi]].astype(np.float32) @ qt[qi]
            at_q[qi] = ilc[:, int(ql[qi].argmax())]
        i_arg = cz["item_leaf_argmax"][cand]
        add("cat_leaf_dot", leaf_dot)
        add("cat_top_dot", top_dot)
        add("cat_leaf_match", (i_arg == ql.argmax(1)[:, None]).astype(np.float32))
        add("cat_item_p_at_qleaf", at_q)
        add("cat_item_conf", cz["item_leaf_max"][cand])
    return qids, cand, np.stack(feats, -1), names


def combine_order(cand, ce, alpha):
    z = (ce - ce.mean(1, keepdims=True)) / (ce.std(1, keepdims=True) + 1e-6)
    prior = 1.0 / (np.arange(cand.shape[1]) + 10.0)
    prior = (prior - prior.mean()) / prior.std()
    return np.take_along_axis(cand, np.argsort(-(z + alpha * prior), axis=1), 1)


def by_score(cand, s):
    return np.take_along_axis(cand, np.argsort(-s, 1, kind="stable"), 1)


def r10(order, g):
    return recall_at_k([list(cat_ids[c]) for c in order], g)


def fit(Xtr, ytr, Xva=None, yva=None, n_est=None):
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=n_est or args.n_estimators, learning_rate=args.lr,
                       num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       reg_lambda=5.0, lambdarank_truncation_level=20, random_state=args.seed, verbose=-1, n_jobs=-1)
    N, Ft = Xtr.shape[1], Xtr.shape[-1]
    kw = dict(group=[N] * Xtr.shape[0])
    if Xva is not None:
        kw.update(eval_set=[(Xva.reshape(-1, Ft), yva.reshape(-1))], eval_group=[[N] * Xva.shape[0]], eval_at=[10],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    m.fit(Xtr.reshape(-1, Ft), ytr.reshape(-1), **kw)
    return m


def predict(m, X):
    return m.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])


alphas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
qids, cand, X, names = build("val")
Q, N, F = X.shape
g = [gold[q] for q in qids]
gi = np.array([id2idx[x] for x in g])
y = (cand == gi[:, None]).astype(np.int32)
cev = X[:, :, 0]
print(f"val: {Q} queries, depth {N}, {F} features; gold in candidates: {y.any(1).mean():.4f} (R@{N} ceiling)")

rng = np.random.RandomState(args.seed)
folds = np.array_split(rng.permutation(Q), args.folds)
res = {k: [] for k in ("first-stage fused", "CE-only", "CE+prior combine", "LambdaMART")}
best_its, imps, alphas_chosen = [], [], []
oof = np.zeros((Q, N), np.float32)
for k, te in enumerate(folds):
    tr = np.concatenate([f for j, f in enumerate(folds) if j != k])
    sc = {a: r10(combine_order(cand[tr], cev[tr], a), [g[i] for i in tr]) for a in alphas}
    a_best = max(sc, key=sc.get)
    alphas_chosen.append(a_best)
    inner = rng.permutation(tr)
    nv = len(inner) // 5
    iva, itr = inner[:nv], inner[nv:]
    m = fit(X[itr], y[itr], X[iva], y[iva])
    best_its.append(m.best_iteration_ or args.n_estimators)
    imps.append(m.booster_.feature_importance("gain"))
    gt = [g[i] for i in te]
    res["first-stage fused"].append(r10(cand[te], gt))
    res["CE-only"].append(r10(by_score(cand[te], cev[te]), gt))
    res["CE+prior combine"].append(r10(combine_order(cand[te], cev[te], a_best), gt))
    oof[te] = predict(m, X[te])
    res["LambdaMART"].append(r10(by_score(cand[te], oof[te]), gt))
    print(f"fold {k}: " + "  ".join(f"{n}={v[-1]:.4f}" for n, v in res.items()) + f"  (alpha={a_best}, best_iter={best_its[-1]})")

print("\n=== 5-fold CV R@10 (mean +- std over folds) ===")
for n, v in res.items():
    print(f"{n:20s} {np.mean(v):.4f} +- {np.std(v):.4f}   per-fold {[round(x, 4) for x in v]}")
imp = np.mean(imps, 0)
imp = imp / (imp.sum() + 1e-12)
print("\nfeature importance (gain share, mean over folds):")
for n, v in sorted(zip(names, imp), key=lambda t: -t[1]):
    print(f"  {n:22s} {v:.4f}")
with open(OUT_DIR / f"{args.out}_feature_importance.json", "w") as f:
    json.dump({"features": names, "gain_share": [float(v) for v in imp], "cv": {n: [float(x) for x in v] for n, v in res.items()},
               "best_iters": [int(b) for b in best_its], "alphas": alphas_chosen}, f, indent=1)

cv_ltr, cv_base = np.mean(res["LambdaMART"]), np.mean(res["CE+prior combine"])
if cv_ltr > cv_base:
    print(f"\nDECISION: LambdaMART {cv_ltr:.4f} > combine {cv_base:.4f} -> writing submission")
    n_final = max(50, int(np.median(best_its) * 1.15))
    final = fit(X, y, n_est=n_final)
    tq, tcand, tX, tnames = build("test")
    assert tnames == names
    tsc = predict(final, tX)
    order = by_score(tcand, tsc)
    for sp, qq, cc, ss in (("val", qids, cand, oof), ("test", tq, tcand, tsc)):
        o = np.argsort(-ss, 1, kind="stable")
        pickle.dump({"query_ids": list(qq), "cand": np.take_along_axis(cc, o, 1), "score": np.take_along_axis(ss, o, 1)},
                    open(OUT_DIR / f"{args.out}_{sp}_{args.pool}.pkl", "wb"))
    print(f"saved run pkls {args.out}_{{val,test}}_{args.pool}.pkl (val = out-of-fold)")
    out = OUT_DIR / f"sub_{args.out}_{args.pool}.csv"
    write_submission(out, tq, [list(cat_ids[c[:10]]) for c in order], cat_ids)
    print(f"wrote {out} ({len(tq)} queries, n_estimators={n_final})")
else:
    print(f"\nDECISION: LambdaMART {cv_ltr:.4f} <= combine {cv_base:.4f} -> NOT writing submission")
