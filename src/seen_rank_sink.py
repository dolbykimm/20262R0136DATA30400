import argparse
import os
import pickle
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from common import OUT_DIR, load_all, recall_at_k, split_train, write_submission
SCR = OUT_DIR / "seen_rank"
SCR = Path(os.environ.get("SCR_DIR", SCR))
SCR.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--post", required=True)
ap.add_argument("--rank_run", default="stack_full5")
ap.add_argument("--seen_run", default="stack_full3")
ap.add_argument("--pi_c", type=float, nargs="+", default=[0.3])
ap.add_argument("--rs10", type=float, default=0.835)
ap.add_argument("--lr_min", type=float, default=0.1)
ap.add_argument("--lr_max", type=float, default=10.0)
ap.add_argument("--alpha", type=float, nargs="+", default=[1.0], help="tempering: log LR * alpha")
ap.add_argument("--check_run", default="mbl_x", help="independent run (not inside --seen_run) for the agreement check")
ap.add_argument("--lr_model", choices=["cells", "gbdt"], default="cells")
ap.add_argument("--qq", nargs="*", default=None, help="tag of qq_embed.py embeddings: adds review-review cosine to the pair features (gbdt only)")
ap.add_argument("--no_time", action="store_true", help="gbdt pair features without the time features (qq only)")
ap.add_argument("--lr_ranks", type=int, default=1, help="gbdt: fit the time ratio on seen candidates at ranks 1..K with the rank as a feature")
ap.add_argument("--qq_bm25", action="store_true", help="add lexical q-q BM25 (qq_bm25.pkl) to the pair features")
ap.add_argument("--meta2", action="store_true", help="seen_rank: add seen_rank_meta2 review-set distribution agreement features")
ap.add_argument("--meta", action="store_true", help="add review-metadata similarity (rating, helpful votes, verified, length) to the pair features")
ap.add_argument("--null_tr", action="store_true", help="add wrong pairs from the 18k training-split queries (mbl_v3_train_cands, own item removed, pool = all train items) to the null set")
ap.add_argument("--unseen_ce", default=None, help="tag of ce_large.py output: reorder the unseen top-n by z(rank_run) + beta*z(ce)")
ap.add_argument("--beta", type=float, default=0.5)
ap.add_argument("--seen_ce", nargs="*", default=[], help="seen_ce.py tags: add gamma * z(mean of their per-query z-scores) to the seen-part key")
ap.add_argument("--gamma", type=float, nargs="+", default=[1.0])
ap.add_argument("--out", default="seent")
ap.add_argument("--sink_tau", type=float, nargs="+", default=[0.0])
ap.add_argument("--sink_pw", type=float, default=1.0)
ap.add_argument("--sink_alloc", action="store_true")
ap.add_argument("--sink_unseen", type=float, default=0.0, help="also put unseen CE candidates in the Sinkhorn with this softmax temperature")
ap.add_argument("--s_out", type=float, default=0.0, help="share of seen mass kept unconstrained (seen gold outside the list)")
ap.add_argument("--post_sharp", type=float, default=1.0, help="post <- sigmoid(s * logit(post))")
ap.add_argument("--u_out", type=float, default=0.1, help="share of unseen mass kept as an unconstrained dummy (gold outside top-n)")
ap.add_argument("--sink_shuffle", type=int, default=-1)
ap.add_argument("--dump", default=None, help="pickle per-query lists/post/keys for seen_rank_alloc.py")
args = ap.parse_args()

catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
tr, va = split_train(train)
sv = np.zeros(len(cat_ids), bool); sv[[id2idx[q["item_id"]] for q in tr]] = True
st = np.zeros(len(cat_ids), bool); st[[id2idx[q["item_id"]] for q in train]] = True
DAY = 86400e3
rec = {id2idx[q["item_id"]]: np.array([r["timestamp"] for r in q["reviews"]], float) / DAY for q in train}
qmap = {q["query_id"]: q for q in train + test}
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
ld = lambda run, split: pickle.load(open(OUT_DIR / f"{run}_{split}_full.pkl", "rb"))
G_EDGES = [1, 7, 30, 90, 365]
I_EDGES = [0.2, 0.6]


_cache = {}


def cell(qid, item):
    k = (qid, item)
    if k in _cache:
        return _cache[k]
    _cache[k] = _cell(qid, item)
    return _cache[k]


def _cell(qid, item):
    a = np.array([r["timestamp"] for r in qmap[qid]["reviews"]], float) / DAY
    b = rec[item]
    g = np.abs(a[:, None] - b[None, :]).min()
    ins = np.mean((a >= b.min()) & (a <= b.max()))
    return np.searchsorted(G_EDGES, g, side="right") * (len(I_EDGES) + 1) + np.searchsorted(I_EDGES, ins, side="left")


NC = (len(G_EDGES) + 1) * (len(I_EDGES) + 1)


def top_seen_cells(run, seen):
    out = []
    for qid, c in zip(run["query_ids"], run["cand"]):
        s = [int(x) for x in c if seen[x]]
        if s:
            out.append(cell(qid, s[0]))
    return np.bincount(out, minlength=NC) + 1.0


vrun, trun = ld(args.seen_run, "val"), ld(args.seen_run, "test")
f0 = top_seen_cells(vrun, sv); f0 /= f0.sum()
fm = top_seen_cells(trun, st); fm /= fm.sum()
print("cell  f_wrong(val)  f_test")
for k in range(NC):
    print(f"{k:3d}  g-bin {k // 3} ins-bin {k % 3}  {f0[k]:.3f}  {fm[k]:.3f}")
print(f"lower bound on pi_c (assuming f_correct=0 in some cell): {1 - (fm / f0).min():.3f}")

def zs(s):
    s = np.asarray(s, float); return (s - s.mean()) / (s.std() + 1e-9)

vz = [zs(s) for s in vrun["score"]]
vg = [np.where(np.asarray(c) == gold[q])[0] for q, c in zip(vrun["query_ids"], vrun["cand"])]
best_tau, best_ll = 1.0, -np.inf
for tau in np.arange(0.5, 8.01, 0.25):
    ll = []
    for z, gi in zip(vz, vg):
        if len(gi):
            l = tau * z; ll.append(l[gi[0]] - (np.log(np.exp(l - l.max()).sum()) + l.max()))
    if np.mean(ll) > best_ll:
        best_tau, best_ll = tau, np.mean(ll)
print(f"tau {best_tau:.2f} (val mean log-lik {best_ll:.3f} on queries with the answer in the pool)")

SCE = {}
for _t in args.seen_ce:
    _d = pickle.load(open(OUT_DIR / f"{_t}_test_seen_ce.pkl", "rb"))
    for q, c, e in zip(_d["query_ids"], _d["cand"], _d["ce"]):
        v = c >= 0
        if v.sum() < 2:
            continue
        z = (e[v] - e[v].mean()) / (e[v].std() + 1e-9)
        dd = SCE.setdefault(q, {})
        for x, zz in zip(c[v], z):
            dd[int(x)] = dd.get(int(x), 0.0) + zz / len(args.seen_ce)
if SCE:
    print(f"seen CE {args.seen_ce}: {len(SCE)} test queries")


def sce_vec(q, items):
    d = SCE.get(q)
    if not d:
        return np.zeros(len(items))
    lo = min(d.values()) - 1.0
    return np.array([d.get(int(x), lo) for x in items])


UCE = None
if args.unseen_ce:
    _u = pickle.load(open(OUT_DIR / f"{args.unseen_ce}_test_unseen_ce.pkl", "rb"))
    UCE = {q: (c[c >= 0], b[c >= 0], e[c >= 0]) for q, c, b, e in zip(_u["query_ids"], _u["cand"], _u["base"], _u["ce"])}
    print(f"unseen CE {args.unseen_ce}: {len(UCE)} test queries, beta {args.beta}")

post = np.load(OUT_DIR / args.post)
if args.post_sharp != 1.0:
    _lp = np.log(np.clip(post, 1e-6, 1 - 1e-6) / np.clip(1 - post, 1e-6, 1)); post = 1 / (1 + np.exp(-args.post_sharp * _lp))
rv = ld(args.rank_run, "val")
g = [cat_ids[gold[q]] for q in rv["query_ids"]]
_vl = [[int(x) for x in c if not sv[x]] for c in rv["cand"]]
if args.unseen_ce:
    _v = pickle.load(open(OUT_DIR / f"{args.unseen_ce}_val_unseen_ce.pkl", "rb"))
    _vm = {q: (c[c >= 0], b[c >= 0], e[c >= 0]) for q, c, b, e in zip(_v["query_ids"], _v["cand"], _v["base"], _v["ce"])}
    for _i, _q in enumerate(rv["query_ids"]):
        uc, ub, ue = _vm[_q]
        _us = set(int(x) for x in uc); assert len(_us) == len(uc)
        _vl[_i] = [int(uc[j]) for j in np.argsort(-(zs(ub) + args.beta * zs(ue)), kind="stable")] + [x for x in _vl[_i] if x not in _us]
ru = np.array([0.0] + [recall_at_k([[cat_ids[x] for x in c] for c in _vl], g, k) for k in range(1, 11)])
print("val unseen R@1..10:", np.round(ru[1:], 4).tolist())
rs = ru / ru[10] * args.rs10
rt = ld(args.rank_run, "test")
srow = {q: i for i, q in enumerate(trun["query_ids"])}
assert len(post) == len(rt["query_ids"])

base_seen = {}
for q in rt["query_ids"]:
    i = srow[q]; base_seen[q] = [int(x) for x in trun["cand"][i] if st[x]]

if args.check_run != "time":
    chk = ld(args.check_run, "test"); crow = {q: i for i, q in enumerate(chk["query_ids"])}


def chk_score(q, item):
    if args.check_run == "time":
        a = np.array([r["timestamp"] for r in qmap[q]["reviews"]], float) / DAY
        return -float(np.abs(a[:, None] - rec[item][None, :]).min())
    i = crow[q]; w = np.where(np.asarray(chk["cand"][i]) == item)[0]
    return float(chk["score"][i][w[0]]) if len(w) else -1e9


pw = {}
for r_ in range(1, 30):
    w_ = l_ = 0
    for q in rt["query_ids"]:
        b = base_seen[q]
        if len(b) > r_:
            a1, a2 = chk_score(q, b[r_]), chk_score(q, b[0])
            if a1 > -1e8 and a2 > -1e8:
                w_ += a1 > a2; l_ += a1 < a2
    pw[r_] = w_ / max(1, w_ + l_)
print("placebo win rate by base rank (2..10): " + " ".join(f"{pw[r]:.3f}" for r in range(1, 10)))

QE = None
if args.qq:
    QE, REC_E = [], []
    for tag in args.qq:
        E_tr = np.load(OUT_DIR / f"{tag}_qemb_train.npy").astype(np.float32)
        E_te = np.load(OUT_DIR / f"{tag}_qemb_test.npy").astype(np.float32)
        d_ = {q["query_id"]: E_tr[i] for i, q in enumerate(train)}
        d_.update({q["query_id"]: E_te[i] for i, q in enumerate(test)})
        QE.append(d_); REC_E.append({id2idx[q["item_id"]]: E_tr[i] for i, q in enumerate(train)})


def _meta(q):
    rs = q["reviews"]
    rt_ = np.array([r["rating"] for r in rs], float)
    return np.array([rt_.mean(), rt_.std(), np.mean([bool(r["verified_purchase"]) for r in rs]),
                     np.mean([np.log1p(r["helpful_vote"]) for r in rs]), np.mean([np.log1p(len(r["text"])) for r in rs])])


META = {}
if args.meta:
    META = {q["query_id"]: _meta(q) for q in va + test}
    META_REC = {id2idx[q["item_id"]]: _meta(q) for q in train}

if args.meta2:
    from seen_rank_meta2 import meta2, summ
    SUMQ = {q["query_id"]: summ(q["reviews"]) for q in va + test}
    SUMR = {id2idx[q["item_id"]]: summ(q["reviews"]) for q in train}
QB = pickle.load(open(OUT_DIR / "qq_bm25.pkl", "rb")) if args.qq_bm25 else None


def pfeat(qid, item):
    f = _pfeat_time(qid, item) if not args.no_time else []
    if QE is not None:
        f = f + [float(QE[j][qid] @ REC_E[j][item]) for j in range(len(QE))]
    if args.meta:
        f = f + list(np.abs(META[qid] - META_REC[item]))
    if args.meta2:
        f = f + meta2(SUMQ[qid], SUMR[item])
    if QB is not None:
        d = QB[qid]; top = max(d.values()) if d else 1.0
        sc = d.get(item, 0.0)
        f = f + [sc, sc / (top + 1e-9)]
    return f


def _pfeat_time(qid, item):
    a = np.array([r["timestamp"] for r in qmap[qid]["reviews"]], float) / DAY
    b = rec[item]
    lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
    return [np.log1p(np.abs(a[:, None] - b[None, :]).min()), np.mean((a >= b.min()) & (a <= b.max())),
            np.log1p(abs(np.median(a) - np.median(b))), np.log1p(b.max() - b.min()), np.log1p(a.max() - a.min()),
            max(0.0, hi - lo) / (max(a.max(), b.max()) - min(a.min(), b.min()) + 1.0), np.mean((b >= a.min()) & (b <= a.max()))]


def rank_pairs(run, seen, K):
    out = []
    for qid, c in zip(run["query_ids"], run["cand"]):
        s_ = [int(x) for x in c if seen[x]][:K]
        out += [(qid, x, r + 1) for r, x in enumerate(s_)]
    return out


K_ = args.lr_ranks
q_r = np.diff(ru)[:K_] * args.rs10 / ru[10]
PI_SCALE = q_r / q_r[0]
gb_ratio = {}
if args.lr_model == "gbdt":
    from sklearn.ensemble import HistGradientBoostingClassifier
    vp = rank_pairs(vrun, sv, K_)
    if args.null_tr:
        tcp = pickle.load(open(OUT_DIR / "mbl_v3_train_cands.pkl", "rb"))
        trq = {q["query_id"]: id2idx[q["item_id"]] for q in tr}
        n0 = len(vp)
        for qid, c in zip(tcp["query_ids"], tcp["cand"]):
            if qid not in trq:
                continue
            s_ = [int(x) for x in c if st[x] and int(x) != trq[qid]][:K_]
            vp += [(qid, x, r + 1) for r, x in enumerate(s_)]
        print(f"null pairs: val {n0} + training-split {len(vp) - n0}")
    tp_ = rank_pairs(trun, st, K_)
    feat = lambda p_: pfeat(p_[0], p_[1]) + ([float(p_[2])] if K_ > 1 else [])
    Xv_ = np.array([feat(p_) for p_ in vp]); Rv_ = np.array([p_[2] for p_ in vp])
    Xt_ = np.array([feat(p_) for p_ in tp_]); Rt_ = np.array([p_[2] for p_ in tp_])
    tq = list(trun["query_ids"]); fold_q = np.arange(len(tq)) % 5
    rng_ = np.random.default_rng(0); rng_.shuffle(fold_q)
    fq = dict(zip(tq, fold_q)); fold = np.array([fq[p_[0]] for p_ in tp_])
    for f in range(5):
        tr_idx = np.where(fold != f)[0]
        X = np.vstack([Xv_, Xt_[tr_idx]]); y = np.r_[np.zeros(len(Xv_)), np.ones(len(tr_idx))]
        R = np.r_[Rv_, Rt_[tr_idx]]
        w = np.zeros(len(y))
        for r in range(1, K_ + 1):
            for cl in (0, 1):
                mk = (R == r) & (y == cl)
                w[mk] = 1.0 / max(1, mk.sum())
        w *= len(y) / w.sum()
        mdl = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=100,
                                             l2_regularization=1.0, random_state=f).fit(X, y, sample_weight=w)
        for qi in np.where(fold_q == f)[0]:
            gb_ratio[tq[qi]] = mdl
    est = []
    for r in range(1, K_ + 1):
        mk = Rt_ == r
        cc = np.zeros(mk.sum()); idx = np.where(mk)[0]
        for f in range(5):
            sel = idx[fold[idx] == f]
            mdl_f = gb_ratio[tq[np.where(fold_q == f)[0][0]]]
            cc[np.isin(idx, sel)] = mdl_f.predict_proba(Xt_[sel])[:, 1]
        ratio = cc / (1 - cc + 1e-9)
        est.append([np.quantile(ratio, qq_) for qq_ in (0.02, 0.05, 0.1)] + [ratio.mean()])
    est = np.array(est)
    print("ratio quantiles q2/q5/q10/mean by rank: " + " | ".join(f"r{r+1}: " + "/".join(f"{x:.3f}" for x in est[r]) for r in range(K_)))
    print("implied pi_r = 1 - q5: " + " ".join(f"{1 - est[r, 1]:.3f}" for r in range(K_)))
    print(f"gbdt LR: {len(Xv_)} val wrong pairs vs {len(Xt_)} test pairs, seen ranks 1..{K_}, pi scale by rank {np.round(PI_SCALE, 3).tolist()}")


def lr_vec(q, sc, pi_c, LRcells):
    if args.lr_model == "cells":
        return [LRcells[cell(q, int(x))] for x in sc]
    k = (q, pi_c, len(sc))
    if k not in _lrcache:
        rk = np.minimum(np.arange(1, len(sc) + 1), K_)
        X = np.array([pfeat(q, int(x)) + ([float(r)] if K_ > 1 else []) for x, r in zip(sc, rk)])
        c = gb_ratio[q].predict_proba(X)[:, 1]
        r = c / (1 - c + 1e-9)
        pi = pi_c * PI_SCALE[rk - 1]
        _lrcache[k] = np.clip((r - (1 - pi)) / pi, args.lr_min, args.lr_max)
    return _lrcache[k]


_lrcache = {}
for pi_c in args.pi_c:
  fc = np.clip(fm - (1 - pi_c) * f0, 1e-4, None); fc /= fc.sum()
  LR = np.clip(fc / f0, args.lr_min, args.lr_max)
  print(f"pi_c {pi_c}: LR per cell " + " ".join(f"{x:.2f}" for x in LR))
  for alpha, GAMMA in [(a_, g_) for a_ in args.alpha for g_ in (args.gamma if SCE else [0.0])]:
    KEYS = {}; COMP = {}
    for q, cc, pq in zip(rt["query_ids"], rt["cand"], post):
        i = srow[q]
        c = np.asarray(trun["cand"][i]); z = zs(trun["score"][i])
        m = st[c]
        sc = c[m]; zm = z[m]
        if GAMMA > 0 and q in SCE and m.any():
            ext = np.array([x for x in SCE[q] if x not in set(sc.tolist())], dtype=sc.dtype)
            if len(ext):
                sc = np.r_[sc, ext]; zm = np.r_[zm, np.full(len(ext), zm.min() - 0.5)]
        key = best_tau * zm + alpha * np.log(lr_vec(q, sc, pi_c, LR)) + GAMMA * sce_vec(q, sc) if m.any() else np.array([])
        KEYS[q] = (sc, key, pq)
        if m.any(): COMP[q] = dict(sc=sc.copy(), z=zm.copy(), llr=np.log(lr_vec(q, sc, pi_c, LR)), sce=sce_vec(q, sc), nstack=int(m.sum()))
    noSink_top = {q: (int(v[0][np.argmax(v[1])]) if len(v[1]) else -1) for q, v in KEYS.items()}
    noSink_order = {q: [int(x) for x in v[0][np.argsort(-v[1], kind="stable")]] for q, v in KEYS.items()}
    pickle.dump(noSink_order, open(SCR / "nosink_order.pkl", "wb"))
    for STAU in args.sink_tau:
      PEN = {}; PNEW = {}
      if STAU > 0:
        qs_ = list(KEYS); flat_i = []; flat_j = []; flat_p = []
        for qi, q in enumerate(qs_):
            sc, key, pq = KEYS[q]
            if len(key) == 0: continue
            l = STAU * (key - key.max()); e = np.exp(l); e /= e.sum()
            flat_i.append(np.full(len(sc), qi)); flat_j.append(sc.astype(int)); flat_p.append(e * pq * (1 - args.s_out))
        if args.sink_unseen > 0:
            for qi, q in enumerate(qs_):
                if q not in UCE: continue
                uc, ub, ue = UCE[q]; ku = zs(ub) + args.beta * zs(ue)
                l = args.sink_unseen * (ku - ku.max()); e = np.exp(l); e /= e.sum()
                flat_i.append(np.full(len(uc), qi)); flat_j.append(uc.astype(int)); flat_p.append(e * (1 - KEYS[q][2]) * (1 - args.u_out))
            dummy = np.array([(1 - KEYS[q][2]) * (args.u_out if q in UCE else 1.0) for q in qs_])
        else:
            dummy = np.array([1 - KEYS[q][2] for q in qs_])
        sdum = np.array([KEYS[q][2] * args.s_out if len(KEYS[q][1]) else 0.0 for q in qs_])
        dummy = dummy + sdum
        fi = np.concatenate(flat_i); fj = np.concatenate(flat_j); fp = np.concatenate(flat_p)
        cf = np.ones(len(cat_ids))
        for it in range(60):
            a = fp * cf[fj]
            rsum = np.bincount(fi, a, minlength=len(qs_)) + dummy
            a = a / rsum[fi]
            cs = np.bincount(fj, a, minlength=len(cat_ids))
            cf = np.minimum(1.0, cf * np.minimum(1.0, 1.0 / np.maximum(cs, 1e-12)) ** args.sink_pw)
        print(f"  sink tau {STAU}: max col {cs.max():.3f}, items penalised {(cf < 0.99).sum()}, mean seen mass {np.mean(1 - dummy / rsum):.3f} (prior {np.mean(1 - dummy):.3f})")
        seen_mass = np.zeros(len(qs_))
        for qi, q in enumerate(qs_):
            sc_ = KEYS[q][0]
            if len(sc_): seen_mass[qi] = 0.0
        _a = fp * cf[fj]; _isseen = st[fj].astype(bool)
        seen_mass = np.bincount(fi[_isseen], _a[_isseen], minlength=len(qs_))
        _rs = np.bincount(fi, _a, minlength=len(qs_)) + dummy
        for qi, q in enumerate(qs_): PNEW[q] = (seen_mass[qi] + sdum[qi]) / _rs[qi]
        pickle.dump({"pnew": PNEW, "p0": {q: KEYS[q][2] for q in qs_}}, open(SCR / f"pnew_s{STAU}{'P'+str(args.sink_shuffle) if args.sink_shuffle >= 0 else ''}.pkl", "wb"))
        if args.sink_shuffle >= 0:
            used = np.unique(fj); rng_s = np.random.default_rng(args.sink_shuffle)
            cf[used] = cf[used][rng_s.permutation(len(used))]
            print("  PLACEBO: cf shuffled across candidate items", flush=True)
      DUMP = {}
      rows, ks_all, top1_changed, top5_changed, win, lose, exp_w = [], [], 0, 0, 0, 0, []
      jw = {"time": [0, 0, []], "mbl": [0, 0, []]}
      for q, cc, pq in zip(rt["query_ids"], rt["cand"], post):
        sc, key, _ = KEYS[q]
        if STAU > 0 and len(key):
            key = key + np.log(cf[sc.astype(int)]) / STAU
            if args.sink_alloc: pq = PNEW[q]
        s_list = [int(x) for x in sc[np.argsort(-key, kind="stable")]]
        o_ = noSink_order[q]
        if s_list and s_list[0] != o_[0]:
            r_ = o_.index(s_list[0])
            for jn, fn in (("time", None), ("mbl", None)):
                if jn == "time":
                    a_ = np.array([r["timestamp"] for r in qmap[q]["reviews"]], float) / DAY
                    nv, ov = -np.abs(a_[:, None] - rec[s_list[0]][None, :]).min(), -np.abs(a_[:, None] - rec[o_[0]][None, :]).min()
                else:
                    nv, ov = chk_score(q, s_list[0]), chk_score(q, o_[0])
                    if nv <= -1e8 or ov <= -1e8: continue
                if nv != ov:
                    jw[jn][0] += nv > ov; jw[jn][1] += nv < ov; jw[jn][2].append(r_)
        b = base_seen[q]
        if s_list and b and s_list[0] != b[0]:
            top1_changed += 1
            new_s, old_s = chk_score(q, s_list[0]), chk_score(q, b[0])
            if new_s <= -1e8 or old_s <= -1e8:
                pass
            else:
              win += new_s > old_s; lose += new_s < old_s
              if new_s != old_s:
                exp_w.append(pw.get(b.index(s_list[0]), 0.0))
        top5_changed += len(set(s_list[:5]) ^ set(b[:5])) > 0
        u_list = [int(x) for x in cc if not st[x]]
        if UCE is not None and q in UCE:
            uc, ub, ue = UCE[q]
            _us = set(int(x) for x in uc); assert len(_us) == len(uc), q
            ku = zs(ub) + args.beta * zs(ue)
            if STAU > 0 and args.sink_unseen > 0:
                ku = ku + np.log(cf[uc.astype(int)]) / args.sink_unseen
            o = np.argsort(-ku, kind="stable")
            u_list = [int(uc[j]) for j in o] + [x for x in u_list if x not in _us]
        ks = int(np.argmax([pq * rs[k] + (1 - pq) * ru[10 - k] for k in range(11)]))
        pick = s_list[:ks] + u_list[:10 - ks]
        for x in s_list[ks:] + u_list[10 - ks:]:
            if len(pick) >= 10:
                break
            pick.append(x)
        ks_all.append(ks); rows.append(list(cat_ids[pick[:10]]))
        if args.dump:
            _ku_f = ku if (UCE is not None and q in UCE) else None
            _sk = key[np.argsort(-key, kind="stable")] if len(key) else np.array([])
            DUMP[q] = dict(s_list=s_list[:60], u_list=u_list[:60], pq=float(pq), ks=ks, ku=_ku_f, ku_o=(o if _ku_f is not None else None), skey=_sk[:60])
      n = len(rows)
      print(f"  alpha {alpha} gamma {GAMMA}: seen top-1 changed {top1_changed / n:.3f}, top-5 set changed {top5_changed / n:.3f}; "
            f"{args.check_run} prefers new top-1 {win} vs old {lose} ({win / max(1, win + lose):.3f}; placebo expectation {np.mean(exp_w) if exp_w else 0:.3f}), mean seen/row {np.mean(ks_all):.2f}", flush=True)
      write_submission(SCR / f"sub_{args.out}_pi{pi_c}_a{alpha}_g{GAMMA}_s{STAU}{'A' if args.sink_alloc else ''}{'U'+str(args.sink_unseen) if args.sink_unseen > 0 else ''}{'S'+str(args.s_out) if args.s_out > 0 else ''}{'H'+str(args.post_sharp) if args.post_sharp != 1.0 else ''}{'P'+str(args.sink_shuffle) if args.sink_shuffle >= 0 else ''}.csv", rt["query_ids"], rows, cat_ids)
      if args.dump:
          pickle.dump({"comp": COMP, "cf": cf if STAU > 0 else None, "stau": STAU, "best_tau": best_tau, "alpha": alpha, "gamma": GAMMA}, open(SCR / ("comp_" + args.dump), "wb"))
          pickle.dump({"q": DUMP, "rs": rs, "ru": ru, "qids": list(rt["query_ids"]), "stau": STAU, "beta": args.beta}, open(SCR / args.dump, "wb"))
      for jn, (w_, l_, rr) in jw.items():
          print(f"    judge {jn}: sink top-1 vs no-sink top-1: new {w_} vs old {l_} ({w_ / max(1, w_ + l_):.3f})" + (f" placebo(time, by no-sink rank) see below" if jn == "time" else ""), flush=True)
      if jw["time"][2]:
          pt = {}
          for r_ in sorted(set(jw["time"][2])):
              ww = ll = 0
              for q2, o2 in noSink_order.items():
                  if len(o2) > r_:
                      a_ = np.array([r["timestamp"] for r in qmap[q2]["reviews"]], float) / DAY
                      g1 = np.abs(a_[:, None] - rec[o2[r_]][None, :]).min(); g0 = np.abs(a_[:, None] - rec[o2[0]][None, :]).min()
                      ww += g1 < g0; ll += g1 > g0
              pt[r_] = ww / max(1, ww + ll)
          print(f"    time placebo expectation {np.mean([pt[r] for r in jw['time'][2]]):.3f}", flush=True)
