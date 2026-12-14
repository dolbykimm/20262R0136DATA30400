import argparse
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import OUT_DIR, load_all, recall_at_k, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--score_runs", nargs="+", default=["mbl_v3"])
ap.add_argument("--rank_run", default="stack_full5")
ap.add_argument("--seen_run", default=None)
ap.add_argument("--p", type=float, required=True)
ap.add_argument("--rs10", type=float, default=0.835)
ap.add_argument("--feats", nargs="+", default=["d", "d+time"])
ap.add_argument("--t_run", default=None, help="run whose top seen candidates give the rich time features (time10)")
ap.add_argument("--t_k", type=int, default=10)
ap.add_argument("--qq", default=None, help="qq_embed tag: adds review-review cosine features (qq) and a placebo (rand)")
ap.add_argument("--sce", nargs="*", default=[], help="seen_ce.py tags: per-query features from the seen-item CE scores (feature string token 'sce')")
ap.add_argument("--out", default="mixt")
args = ap.parse_args()

catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog])
id2idx = {c: i for i, c in enumerate(cat_ids)}
tr, va = split_train(train)
seen_val = np.zeros(len(cat_ids), bool); seen_val[[id2idx[q["item_id"]] for q in tr]] = True
seen_test = np.zeros(len(cat_ids), bool); seen_test[[id2idx[q["item_id"]] for q in train]] = True
DAY = 86400e3
rec_ts = {id2idx[q["item_id"]]: np.array([r["timestamp"] for r in q["reviews"]], float) / DAY for q in train}
qmap = {q["query_id"]: q for q in va + test}
ld = lambda run, split: pickle.load(open(OUT_DIR / f"{run}_{split}_full.pkl", "rb"))


def d_feat(run, seen):
    out = np.zeros(len(run["cand"]))
    for i, (c, s) in enumerate(zip(run["cand"], run["score"])):
        s = np.asarray(s, float); s = (s - s.mean()) / (s.std() + 1e-9)
        m = seen[np.asarray(c)]
        out[i] = (s[m].max() if m.any() else s.min() - 1) - (s[~m].max() if (~m).any() else s.min() - 1)
    return out


def t_feat(run, seen, k=3):
    F = np.zeros((len(run["cand"]), 3 * k))
    for i, (qid, c) in enumerate(zip(run["query_ids"], run["cand"])):
        a = np.array([r["timestamp"] for r in qmap[qid]["reviews"]], float) / DAY
        sc = [int(x) for x in c if seen[x]][:k]
        row = []
        for j in range(k):
            if j < len(sc):
                b = rec_ts[sc[j]]
                row += [np.log1p(np.abs(a[:, None] - b[None, :]).min()), np.log1p(abs(np.median(a) - np.median(b))),
                        np.mean((a >= b.min()) & (a <= b.max()))]
            else:
                row += [9.0, 9.0, 0.0]
        F[i] = row
    return F


def t_feat_rich(run, seen, k):
    F = np.zeros((len(run["cand"]), 3 * k + 4))
    for i, (qid, c, s) in enumerate(zip(run["query_ids"], run["cand"], run["score"])):
        a = np.array([r["timestamp"] for r in qmap[qid]["reviews"]], float) / DAY
        c = np.asarray(c); s = np.asarray(s, float); z = (s - s.mean()) / (s.std() + 1e-9)
        idx = np.where(seen[c])[0][:k]
        row, gs, ins_ = [], [], []
        for j in range(k):
            if j < len(idx):
                b = rec_ts[int(c[idx[j]])]
                g = np.log1p(np.abs(a[:, None] - b[None, :]).min()); ins = np.mean((a >= b.min()) & (a <= b.max()))
                row += [g, ins, z[idx[j]]]; gs.append(g); ins_.append(ins)
            else:
                row += [9.0, 0.0, -5.0]
        gs, ins_ = np.array(gs + [9.0]), np.array(ins_ + [0.0])
        row += [gs.min(), ins_.max(), float(np.sum((ins_ > 0.2) & (gs < np.log1p(30)))), float(len(idx))]
        F[i] = row
    return F


runs = {r: (ld(r, "val"), ld(r, "test")) for r in args.score_runs}
qv, qt = runs[args.score_runs[0]][0]["query_ids"], runs[args.score_runs[0]][1]["query_ids"]
for r, (a, b) in runs.items():
    assert a["query_ids"] == qv and b["query_ids"] == qt, f"query order differs in {r}"
Dv = np.stack([d_feat(runs[r][0], seen_val) for r in args.score_runs], 1)
Dt = np.stack([d_feat(runs[r][1], seen_test) for r in args.score_runs], 1)
Tv, Tt = t_feat(runs[args.score_runs[0]][0], seen_val), t_feat(runs[args.score_runs[0]][1], seen_test)
Nv, Nt = len(qv), len(qt)
if args.t_run:
    tv_, tt_ = ld(args.t_run, "val"), ld(args.t_run, "test")
    vrow = {q: i for i, q in enumerate(tv_["query_ids"])}; trow = {q: i for i, q in enumerate(tt_["query_ids"])}
    sub = lambda r, rows, qs: {"query_ids": list(qs), "cand": [r["cand"][rows[q]] for q in qs], "score": [r["score"][rows[q]] for q in qs]}
    Rv, Rt = t_feat_rich(sub(tv_, vrow, qv), seen_val, args.t_k), t_feat_rich(sub(tt_, trow, qt), seen_test, args.t_k)
print(f"val {Nv} test {Nt}; median time feats (closest pair log-days, top-1 seen cand): val {np.median(Tv[:, 0]):.3f} test {np.median(Tt[:, 0]):.3f}")

if args.qq:
    E_tr = np.load(OUT_DIR / f"{args.qq}_qemb_train.npy").astype(np.float32)
    E_te = np.load(OUT_DIR / f"{args.qq}_qemb_test.npy").astype(np.float32)
    QE = {q["query_id"]: E_tr[i] for i, q in enumerate(train)}; QE.update({q["query_id"]: E_te[i] for i, q in enumerate(test)})
    REC = {id2idx[q["item_id"]]: E_tr[i] for i, q in enumerate(train)}
    tr_items = np.array(sorted(id2idx[q["item_id"]] for q in tr))
    rng_p = np.random.default_rng(123)

    def qq_feat(run, seen, k=10):
        F = np.zeros((len(run["cand"]), 5)); P_ = np.zeros((len(run["cand"]), 2))
        for i, (qid, c) in enumerate(zip(run["query_ids"], run["cand"])):
            e = QE[qid]
            sc = [int(x) for x in c if seen[x]][:k]
            cs = np.array([e @ REC[x] for x in sc] + [-1.0] * (k - len(sc)))
            F[i] = [cs[0], cs[1], cs[2], cs.max(), np.sort(cs)[-1] - np.sort(cs)[-2]]
            rr = rng_p.choice(tr_items, 10, replace=False)
            cr = np.array([e @ REC[x] for x in rr]); P_[i] = [cr.mean(), cr.max()]
        return F, P_

    Qv, PQv = qq_feat(runs[args.score_runs[0]][0], seen_val)
    Qt, PQt = qq_feat(runs[args.score_runs[0]][1], seen_test)
    print(f"qq median cos top-1 seen: val {np.median(Qv[:, 0]):.4f} test {np.median(Qt[:, 0]):.4f}; random records mean: val {np.median(PQv[:, 0]):.4f} test {np.median(PQt[:, 0]):.4f}")

def sce_feat(tag, split, qids):
    d = pickle.load(open(OUT_DIR / f"{tag}_{split}_seen_ce.pkl", "rb"))
    row = {q: i for i, q in enumerate(d["query_ids"])}
    F = np.zeros((len(qids), 4))
    for i, q in enumerate(qids):
        e = np.asarray(d["ce"][row[q]], float); e = np.sort(e[e > -1e3])[::-1]
        if len(e) < 3:
            e = np.r_[e, np.full(3 - len(e), e.min() if len(e) else 0.0)]
        F[i] = [e[0], e[0] - e[1], e[0] - np.median(e[:10]), e[:3].mean()]
    return F


if args.sce:
    Sv = np.hstack([sce_feat(t, "val", qv) for t in args.sce]); St = np.hstack([sce_feat(t, "test", qt) for t in args.sce])
    print(f"sce top-1 score median: val {np.median(Sv[:, 0]):.3f} test {np.median(St[:, 0]):.3f}; "
          f"test share above val 99th pct {np.mean(St[:, 0] > np.percentile(Sv[:, 0], 99)):.3f}")

gold = {q["query_id"]: q["item_id"] for q in train}
rv = ld(args.rank_run, "val")
g = [gold[q] for q in rv["query_ids"]]
ru = np.array([0.0] + [recall_at_k([[cat_ids[x] for x in c if not seen_val[x]] for c in rv["cand"]], g, k) for k in range(1, 11)])
rs = ru / ru[10] * args.rs10
print("Ru(k):", np.round(ru, 3).tolist())
rt = ld(args.rank_run, "test")
assert rt["query_ids"] == qt
if args.seen_run:
    ss_ = ld(args.seen_run, "test"); srow = {q: i for i, q in enumerate(ss_["query_ids"])}
    seen_cands = [ss_["cand"][srow[q]] for q in qt]
else:
    seen_cands = list(rt["cand"])

for fs in args.feats:
    keep = [j for j in range(Rv.shape[1]) if not ("nz" in fs and j < 3 * args.t_k and j % 3 == 2)] if args.t_run else []
    Xv = np.hstack(([Dv] if not fs.startswith("only") else []) + ([Tv] if "time" in fs else []) + ([Rv[:, keep]] if "rich" in fs else [])
                   + ([Qv] if "qq" in fs else []) + ([PQv] if "rand" in fs else []) + ([Sv] if "sce" in fs else []))
    Xt = np.hstack(([Dt] if not fs.startswith("only") else []) + ([Tt] if "time" in fs else []) + ([Rt[:, keep]] if "rich" in fs else [])
                   + ([Qt] if "qq" in fs else []) + ([PQt] if "rand" in fs else []) + ([St] if "sce" in fs else []))
    X = np.vstack([Xv, Xt]); y = np.r_[np.zeros(Nv), np.ones(Nt)]
    c = np.zeros(len(y))
    for seed in range(3):
        for trn, tst in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                                               min_samples_leaf=80, l2_regularization=1.0, random_state=seed)
            m.fit(X[trn], y[trn])
            c[tst] += m.predict_proba(X[tst])[:, 1] / 3
    auc = roc_auc_score(y, c)
    ct = np.clip(c[Nv:], 1e-4, 1 - 1e-4)
    post = np.clip(1 - (1 - args.p) * (Nt / Nv) * (1 - ct) / ct, 0, 1)
    cv_ = np.clip(c[:Nv], 1e-4, 1 - 1e-4)
    pv = np.clip(1 - (1 - args.p) * (Nt / Nv) * (1 - cv_) / cv_, 0, 1)
    print(f"[{fs}] val-vs-test AUC {auc:.4f}; test mean P(seen) {post.mean():.3f} (prior {args.p}), share>0.5 {(post > 0.5).mean():.3f}, "
          f">0.9 {(post > 0.9).mean():.3f}; val mean P(seen) {pv.mean():.3f}")
    rows, ks_all, exp = [], [], []
    for cc, sc_, pq in zip(rt["cand"], seen_cands, post):
        s_list = [int(x) for x in sc_ if seen_test[x]]
        u_list = [int(x) for x in cc if not seen_test[x]]
        vals = [pq * rs[k] + (1 - pq) * ru[10 - k] for k in range(11)]
        ks = int(np.argmax(vals)); exp.append(vals[ks])
        pick = s_list[:ks] + u_list[:10 - ks]
        for x in s_list[ks:] + u_list[10 - ks:]:
            if len(pick) >= 10:
                break
            pick.append(x)
        ks_all.append(ks); rows.append(list(cat_ids[pick[:10]]))
    print(f"  mean seen/row {np.mean(ks_all):.2f}, all-seen {np.mean(np.array(ks_all) == 10):.3f}, all-unseen {np.mean(np.array(ks_all) == 0):.3f}, "
          f"model-implied R@10 {np.mean(exp):.4f}")
    np.save(OUT_DIR / f"{args.out}_{fs.replace('+', '_')}_post.npy", post)
    write_submission(OUT_DIR / f"sub_{args.out}_{fs.replace('+', '_')}.csv", qt, rows, cat_ids)
